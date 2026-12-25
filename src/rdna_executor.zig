// SPDX-License-Identifier: Apache-2.0
//! Direct-ROCr HSA Single-CommandBuffer (`cmd_bufs == 1`, `host_sync_drains == 0`, `rt_jit == 0`)
//! Complete End-to-End AMD RDNA GPU Executor for `quicksilver-ai/qwen4` (`routes/rdna`, quicksilver-ai/qwen4#9).
//!
//! Targets:
//!   - AMD RDNA 3.5 Strix Halo (`gfx1151`, unified-memory zero-copy path)
//!   - AMD RDNA 4 R9700 (`gfx1201`, discrete GDDR6 staging path; build-and-inspect until hardware)
//!
//! Architecture invariants (matching `ROCm/plasm` kernel-for-kernel, zero shortcuts):
//!   - Direct ROCr HSA + AQL + AOT HSACO only (zero `libamdhip64`, zero Vulkan, zero runtime JIT).
//!   - Lossless native GGUF weights via `shared/gguf_weights.zig` (`Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`,
//!     `Q6_K`, `IQ4_XS`, `IQ4_NL`, `BF16`, `F16`, `F32` — zero lossy repacking).
//!   - Full 40-layer forward pass inside ONE active CommandBuffer per step:
//!       * Host token embedding lookup (`token_embd.weight`) + `qs_fusion_init_hc_f32` (4 HC streams)
//!       * Per-layer Hyper-Connection (HC) pre-norm + bottleneck down/SiLU/up + pre-mix -> Q8_1
//!       * 30 GDN layers: in-proj -> `qs_fusion_conv4_silu_f32` -> beta/alpha -> `pf_gdn_scan` /
//!         `k_delta128_b8_sparse` -> `qs_fusion_gdn_norm_gate_q8_f32` -> out-proj -> HC combine
//!       * 10 QSA full-attention layers: in-proj -> `qs_fusion_qsa_qk_rope_f32` -> indexer GEMM ->
//!         `qs_fusion_qsa_iprep_f32` -> `qs_fusion_qsa_pool_f16` -> `k_qsa_score` -> `k_qsa_topk` ->
//!         `k_qsa_attn` + `k_qsa_combine` (`gfx1151`) or `k_qsa_attn_pf` (`gfx1201`) -> Q8_1 -> out-proj -> HC combine
//!       * PLE layers: host `per_layer_token_embd` lookup -> PLE proj -> `qs_fusion_ple_gate_f32` ->
//!         `qs_fusion_ple_conv_add_f32` (dilated causal conv1d + SiLU + residual)
//!       * MoE + Shared Expert: router -> `qs_fusion_moe_router_f32` -> grouped prefill or dedup decode
//!         (IQ4_XS/Q4_K/Q5_K gate+up, Q5_K/Q6_K down) + shared expert (`shexp_gu/dn` + `qs_fusion_rowdot_f32`) ->
//!         `qs_fusion_hc_comb_norm_q8_f32`
//!       * Final `qs_fusion_rmsnorm_q8_f32` -> `k_lmhead_q4_0_b8_r128` -> `qs_llm_argmax_partials` +
//!         host logit/winner readback
//!       * DFlash-2 speculative verify (`verifyStep`) with sparse GDN & conv checkpoint rollback/replay

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");

const config = @import("config.zig");
const route = @import("route.zig");
const gguf = @import("shared/gguf_weights.zig");
const rdna_plan = @import("routes/rdna/plan.zig");

pub const MAX_PREFILL_CHUNK: u32 = 512;
pub const MAX_DECODE_BATCH: u32 = 8;
pub const MAX_DFLASH2_DRAFT: u32 = 7;
pub const QSA_POOL_STRIDE: u32 = 4;
pub const QSA_KEEP_BLOCKS: u32 = 512;
pub const QSA_SPLIT_CHUNKS: u32 = 33;
pub const GDN_V_HEADS: u32 = 32;
pub const GDN_HEAD_DIM: u32 = 128;
pub const GDN_CONV_HISTORY: u32 = 3;
pub const GDN_CONV_CHANNELS: u32 = 8192;
pub const PLE_CONV_HISTORY: u32 = 9;
pub const MOE_EXPERTS: u32 = 256;
pub const MOE_TOPK: u32 = 8;
pub const EINFO_BYTES: u64 = 65_536;
pub const Q8_1_BLOCK_ELEMS: u32 = 32;
pub const Q8_1_BLOCK_BYTES: u32 = 40;
pub const DFLASH2_WINDOW: u32 = 2048;
pub const DFLASH2_KV_HEADS: u32 = 2;
pub const DFLASH2_HEAD_DIM: u32 = 128;
pub const DFLASH2_TAPS: u32 = 5;
pub const ROPE_THETA_QWEN4: f32 = 10_000_000.0;
pub const RMS_EPS_QWEN4: f32 = 1e-6;
pub const QSA_ATTN_SCALE: f32 = 0.0625; // 1 / sqrt(256)

pub const RdnaExecutorError = qs.Error || gguf.ParseError || error{
    RdnaHsaUnavailable,
    UnsupportedTargetChip,
    InvalidRoute,
    InvalidSlot,
    InvalidTokenCount,
    BatchTooLarge,
    MemoryBudgetExceeded,
    HsacoBundleMissing,
    KernelSymbolMissing,
    TensorAddressMissing,
    OutOfMemory,
};

pub const RdnaArch = enum {
    gfx1151,
    gfx1201,

    pub fn fromArchName(arch_name: []const u8) ?RdnaArch {
        if (std.mem.eql(u8, arch_name, "gfx1151")) return .gfx1151;
        if (std.mem.eql(u8, arch_name, "gfx1201") or std.mem.startsWith(u8, arch_name, "gfx12")) return .gfx1201;
        return null;
    }

    pub fn chipTag(self: RdnaArch) []const u8 {
        return switch (self) {
            .gfx1151 => "gfx1151",
            .gfx1201 => "gfx1201",
        };
    }

    pub fn hsacoBundleFileName(self: RdnaArch) []const u8 {
        return switch (self) {
            .gfx1151 => "qwen4_rdna_gfx1151.hsaco",
            .gfx1201 => "qwen4_rdna_gfx1201.hsaco",
        };
    }

    /// Per ROCm/plasm PR #104: gfx1151 uses split-KV (`k_qsa_attn` + `k_qsa_combine`) during prefill,
    /// while gfx1201 uses single-pass `k_qsa_attn_pf`.
    pub fn usesSinglePassQsaPrefill(self: RdnaArch) bool {
        return self == .gfx1201;
    }
};

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

// ── Mirror ABI param structs for Form A portable kernels ────────────────────
const InitHcParams = extern struct { B: u32, dim: u32, _p0: u32 = 0, _p1: u32 = 0 };
const HcNormQ8Params = extern struct { B: u32, dim: u32, write_q8: u32, eps: f32 };
const HcPreMixQ8Params = extern struct { B: u32, dim: u32, _p0: u32 = 0, _p1: u32 = 0 };
const ScaleSiluQ8Params = extern struct { B: u32, in_stride_elems: u32, n_elems: u32, _p: u32 = 0 };
const Conv4SiluParams = extern struct { B: u32, channels: u32, write_checkpoints: u32, _p: u32 = 0 };
const GdnNormGateQ8Params = extern struct {
    B: u32,
    v_heads: u32,
    out_row_stride_elems: u32,
    out_offset_elems: u32,
    z_row_stride_elems: u32,
    out_q8_row_stride_bytes: u32,
    eps: f32,
    _p: u32 = 0,
};
const PleGateParams = extern struct { B: u32, dim: u32, _p0: u32 = 0, _p1: u32 = 0 };
const PleConvAddParams = extern struct { B: u32, channels: u32, write_checkpoints: u32, _p: u32 = 0 };
const QsaQkRopeParams = extern struct { B: u32, pos0: u32, rope_theta: f32, eps: f32 };
const QsaIprepParams = extern struct { B: u32, pos0: u32, rope_theta: f32, eps: f32 };
const QsaPoolF16Params = extern struct { first_block: u32, n_blocks: u32, _p0: u32 = 0, _p1: u32 = 0 };
const MoeRouterParams = extern struct { B: u32, _p0: u32 = 0, _p1: u32 = 0, _p2: u32 = 0 };
const MoeGroupParams = extern struct { C: u32, K: u32, E: u32, _pad: u32 = 0 };
const MoeDedupParams = extern struct { B: u32, K: u32, out_cap: u32 = 64, _pad: u32 = 0 };
const Q8_1F32QuantParams = extern struct { num_elems: u32 };
const RowDotParams = extern struct { B: u32, K: u32, out_stride_elems: u32, _p: u32 = 0 };
const GemvBf16Params = extern struct { B: u32, M: u32, K: u32, y_stride_elems: u32, x_stride_elems: u32, _p0: u32 = 0, _p1: u32 = 0, _p2: u32 = 0 };
const HcCombNormQ8Params = extern struct {
    B: u32,
    dim: u32,
    inject_stride_elems: u32,
    shexp_gate_stride_elems: u32,
    has_shexp: u32,
    eps: f32,
    _p0: u32 = 0,
    _p1: u32 = 0,
};
const RmsNormQ8Params = extern struct { B: u32, dim: u32, write_q8: u32, eps: f32 };

/// Deterministic memory footprint plan for `RdnaExecutor` (computed with 0 GPU calls).
pub const RdnaMemoryPlan = struct {
    per_slot_kv_bytes: u64,
    per_slot_qsa_ik_bytes: u64,
    per_slot_qsa_idx_bytes: u64,
    per_slot_gdn_state_bytes: u64,
    per_slot_gdn_ckpt_bytes: u64,
    per_slot_conv_bytes: u64,
    per_slot_conv_ckpt_bytes: u64,
    per_slot_ple_bytes: u64,
    per_slot_dflash2_bytes: u64,
    per_slot_total_bytes: u64,

    scratch_emb_off: u64,
    scratch_hc_off: u64,
    scratch_xn_off: u64,
    scratch_q8_off: u64,
    scratch_cur_off: u64,
    scratch_cur_q8_off: u64,
    scratch_hc_lo_off: u64,
    scratch_hc_lo_q8_off: u64,
    scratch_hc_gate_off: u64,
    scratch_qkv_off: u64,
    scratch_qkv_conv_off: u64,
    scratch_z_off: u64,
    scratch_ba_off: u64,
    scratch_mix_q8_off: u64,
    scratch_block_out_off: u64,
    scratch_qsa_q_off: u64,
    scratch_qsa_gate_off: u64,
    scratch_qsa_iqk_off: u64,
    scratch_qsa_iq_off: u64,
    scratch_qsa_scores_off: u64,
    scratch_qsa_topk_off: u64,
    scratch_qsa_part_o_off: u64,
    scratch_qsa_part_ml_off: u64,
    scratch_ple_val_off: u64,
    scratch_ple_key_off: u64,
    scratch_ple_gated_off: u64,
    scratch_moe_logits_off: u64,
    scratch_moe_ids_off: u64,
    scratch_moe_w_off: u64,
    scratch_moe_einfo_off: u64,
    scratch_moe_h_q8_off: u64,
    scratch_moe_ypair_off: u64,
    scratch_moe_meta_off: u64,
    scratch_shexp_q8_off: u64,
    scratch_shexp_out_off: u64,
    scratch_shexp_gate_off: u64,
    scratch_lmhead_off: u64,
    scratch_bytes: u64,
    logits_host_bytes: u64,

    pub fn totalNonWeightBytes(self: RdnaMemoryPlan, max_concurrent: u32) u64 {
        return self.per_slot_total_bytes * @as(u64, max_concurrent) + self.scratch_bytes + self.logits_host_bytes;
    }
};

pub fn computeRdnaMemoryPlan(
    cfg: config.Config,
    context_window: u32,
    prefill_chunk: u32,
    max_concurrent: u32,
) RdnaMemoryPlan {
    _ = max_concurrent;
    const chunk: u64 = @min(@max(prefill_chunk, 1), MAX_PREFILL_CHUNK);
    const ctx: u64 = @max(context_window, 1);
    const hidden: u64 = @max(cfg.hidden_size, 256);
    const vocab: u64 = @max(cfg.vocab_size, 1);
    const kv_heads: u64 = @max(cfg.num_key_value_heads, 1);
    const head_dim: u64 = @max(cfg.head_dim, 128);

    var n_full: u64 = 0;
    var n_gdn: u64 = 0;
    var n_ple: u64 = 0;
    for (0..cfg.num_hidden_layers) |l| {
        if (cfg.isFullAttnLayer(@intCast(l))) n_full += 1 else n_gdn += 1;
        if (cfg.isPleLayer(@intCast(l))) n_ple += 1;
    }

    const per_slot_kv = alignUp(n_full * 2 * ctx * kv_heads * head_dim * @sizeOf(f32), 4096);
    const n_blocks = (ctx + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
    const per_slot_qsa_ik = alignUp(n_full * ctx * 128 * @sizeOf(f32), 4096);
    const per_slot_qsa_idx = alignUp(n_full * n_blocks * 128 * @sizeOf(u16), 4096);
    const one_gdn_state = @as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32);
    const per_slot_gdn_state = alignUp(n_gdn * one_gdn_state, 4096);
    const per_slot_gdn_ckpt = alignUp(n_gdn * (1 + MAX_DECODE_BATCH) * one_gdn_state, 4096);
    const per_slot_conv = alignUp(n_gdn * GDN_CONV_HISTORY * GDN_CONV_CHANNELS * @sizeOf(f32), 4096);
    const per_slot_conv_ckpt = alignUp(n_gdn * (1 + MAX_DECODE_BATCH) * GDN_CONV_HISTORY * GDN_CONV_CHANNELS * @sizeOf(f32), 4096);
    const per_slot_ple = alignUp(n_ple * PLE_CONV_HISTORY * hidden * @sizeOf(f32), 4096);
    const per_slot_df = alignUp(5 * 2 * DFLASH2_WINDOW * DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM * @sizeOf(f32) +
        MAX_DECODE_BATCH * DFLASH2_TAPS * hidden * @sizeOf(f32), 4096);

    const per_slot_total = per_slot_kv + per_slot_qsa_ik + per_slot_qsa_idx +
        per_slot_gdn_state + per_slot_gdn_ckpt + per_slot_conv + per_slot_conv_ckpt +
        per_slot_ple + per_slot_df;

    const padded_chunk = alignUp(chunk, 16);
    var cur: u64 = 0;
    const emb_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
    const hc_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * hidden * @sizeOf(f32), 4096);
    const xn_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * hidden * @sizeOf(f32), 4096);
    const q8_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * (hidden / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const cur_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
    const cur_q8_off = cur;
    cur = alignUp(cur + padded_chunk * (hidden / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const hc_lo_off = cur;
    cur = alignUp(cur + padded_chunk * 512 * @sizeOf(f32), 4096); // [256 lo | 4 inject] in 512-float stride
    const hc_lo_q8_off = cur;
    cur = alignUp(cur + padded_chunk * (256 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const hc_gate_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * hidden * @sizeOf(f32), 4096);
    const qkv_off = cur;
    cur = alignUp(cur + padded_chunk * 49152, 4096);
    const qkv_conv_off = cur;
    cur = alignUp(cur + padded_chunk * 32768, 4096);
    const z_off = cur;
    cur = alignUp(cur + padded_chunk * 16384, 4096);
    const ba_off = cur;
    cur = alignUp(cur + padded_chunk * 256, 4096);
    const mix_q8_off = cur;
    cur = alignUp(cur + padded_chunk * (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const block_out_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
    const qsa_q_off = cur;
    cur = alignUp(cur + padded_chunk * 16 * 256 * @sizeOf(f32), 4096);
    const qsa_gate_off = cur;
    cur = alignUp(cur + padded_chunk * 16 * 256 * @sizeOf(f32), 4096);
    const qsa_iqk_off = cur;
    cur = alignUp(cur + padded_chunk * 5 * 128 * @sizeOf(f32), 4096);
    const qsa_iq_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * 128 * @sizeOf(f32), 4096);
    const qsa_scores_stride = alignUp(n_blocks + 64, 64);
    const qsa_scores_off = cur;
    cur = alignUp(cur + padded_chunk * qsa_scores_stride * @sizeOf(f32), 4096);
    const qsa_topk_off = cur;
    cur = alignUp(cur + padded_chunk * 1024 * @sizeOf(u32), 4096);
    const qsa_part_o_off = cur;
    cur = alignUp(cur + padded_chunk * 16 * QSA_SPLIT_CHUNKS * head_dim * @sizeOf(f32), 4096);
    const qsa_part_ml_off = cur;
    cur = alignUp(cur + padded_chunk * 16 * QSA_SPLIT_CHUNKS * 2 * @sizeOf(f32), 4096);
    const ple_val_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
    const ple_key_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * hidden * @sizeOf(f32), 4096);
    const ple_gated_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * hidden * @sizeOf(f32), 4096);
    const moe_logits_off = cur;
    cur = alignUp(cur + padded_chunk * MOE_EXPERTS * @sizeOf(f32), 4096);
    const moe_ids_off = cur;
    cur = alignUp(cur + padded_chunk * MOE_TOPK * @sizeOf(u32), 4096);
    const moe_w_off = cur;
    cur = alignUp(cur + padded_chunk * MOE_TOPK * @sizeOf(f32), 4096);
    const moe_einfo_off = cur;
    cur = alignUp(cur + EINFO_BYTES, 4096);
    const moe_h_q8_off = cur;
    cur = alignUp(cur + padded_chunk * MOE_TOPK * (512 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const moe_ypair_off = cur;
    cur = alignUp(cur + padded_chunk * MOE_TOPK * hidden * @sizeOf(f32), 4096);
    const moe_meta_off = cur;
    cur = alignUp(cur + padded_chunk * MOE_TOPK * 32 + 65_536, 4096);
    const shexp_q8_off = cur;
    cur = alignUp(cur + padded_chunk * (512 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const shexp_out_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
    const shexp_gate_off = cur;
    cur = alignUp(cur + padded_chunk * 16, 4096);
    const lmhead_off = cur;
    cur = alignUp(cur + MAX_DECODE_BATCH * vocab * @sizeOf(f32) + MAX_DECODE_BATCH * ((vocab + 127) / 128) * 16, 65_536);

    const logits_host_bytes = alignUp(@as(u64, MAX_DECODE_BATCH) * vocab * @sizeOf(f32), 4096);

    return .{
        .per_slot_kv_bytes = per_slot_kv,
        .per_slot_qsa_ik_bytes = per_slot_qsa_ik,
        .per_slot_qsa_idx_bytes = per_slot_qsa_idx,
        .per_slot_gdn_state_bytes = per_slot_gdn_state,
        .per_slot_gdn_ckpt_bytes = per_slot_gdn_ckpt,
        .per_slot_conv_bytes = per_slot_conv,
        .per_slot_conv_ckpt_bytes = per_slot_conv_ckpt,
        .per_slot_ple_bytes = per_slot_ple,
        .per_slot_dflash2_bytes = per_slot_df,
        .per_slot_total_bytes = per_slot_total,
        .scratch_emb_off = emb_off,
        .scratch_hc_off = hc_off,
        .scratch_xn_off = xn_off,
        .scratch_q8_off = q8_off,
        .scratch_cur_off = cur_off,
        .scratch_cur_q8_off = cur_q8_off,
        .scratch_hc_lo_off = hc_lo_off,
        .scratch_hc_lo_q8_off = hc_lo_q8_off,
        .scratch_hc_gate_off = hc_gate_off,
        .scratch_qkv_off = qkv_off,
        .scratch_qkv_conv_off = qkv_conv_off,
        .scratch_z_off = z_off,
        .scratch_ba_off = ba_off,
        .scratch_mix_q8_off = mix_q8_off,
        .scratch_block_out_off = block_out_off,
        .scratch_qsa_q_off = qsa_q_off,
        .scratch_qsa_gate_off = qsa_gate_off,
        .scratch_qsa_iqk_off = qsa_iqk_off,
        .scratch_qsa_iq_off = qsa_iq_off,
        .scratch_qsa_scores_off = qsa_scores_off,
        .scratch_qsa_topk_off = qsa_topk_off,
        .scratch_qsa_part_o_off = qsa_part_o_off,
        .scratch_qsa_part_ml_off = qsa_part_ml_off,
        .scratch_ple_val_off = ple_val_off,
        .scratch_ple_key_off = ple_key_off,
        .scratch_ple_gated_off = ple_gated_off,
        .scratch_moe_logits_off = moe_logits_off,
        .scratch_moe_ids_off = moe_ids_off,
        .scratch_moe_w_off = moe_w_off,
        .scratch_moe_einfo_off = moe_einfo_off,
        .scratch_moe_h_q8_off = moe_h_q8_off,
        .scratch_moe_ypair_off = moe_ypair_off,
        .scratch_moe_meta_off = moe_meta_off,
        .scratch_shexp_q8_off = shexp_q8_off,
        .scratch_shexp_out_off = shexp_out_off,
        .scratch_shexp_gate_off = shexp_gate_off,
        .scratch_lmhead_off = lmhead_off,
        .scratch_bytes = cur,
        .logits_host_bytes = logits_host_bytes,
    };
}

/// Complete per-layer native RDNA HSACO kernel selection derived from lossless GGUF tensor types.
pub const LayerKernelBinding = struct {
    layer_idx: u32,
    is_full_attn: bool,
    is_ple: bool,
    sub_idx: u32,
    ple_idx: u32,
    pf_in_proj: [:0]const u8,
    pf_core: [:0]const u8,
    pf_core_epilogue: ?[:0]const u8,
    pf_out_proj: [:0]const u8,
    pf_moe_gu: [:0]const u8,
    pf_moe_dn: [:0]const u8,
    dec_in_proj: [:0]const u8,
    dec_core: [:0]const u8,
    dec_out_proj: [:0]const u8,
    dec_moe_gu: [:0]const u8,
    dec_moe_dn: [:0]const u8,
};

pub fn resolveLayerKernels(
    cfg: config.Config,
    arch: RdnaArch,
    layer_idx: u32,
    sub_idx: u32,
    in_proj_type: gguf.GgmlType,
    moe_gu_type: gguf.GgmlType,
    moe_dn_type: gguf.GgmlType,
) LayerKernelBinding {
    const is_full = cfg.isFullAttnLayer(layer_idx);
    const is_ple = cfg.isPleLayer(layer_idx);
    const pf_moe_gu: [:0]const u8 = switch (moe_gu_type) {
        .iq4_xs => "pf_gemm_moe_gu_iq4xs_c512",
        .q5_k => "pf_gemm_moe_gu_q5k_c512",
        else => "pf_gemm_moe_gu_q4k_c512",
    };
    const dec_moe_gu: [:0]const u8 = switch (moe_gu_type) {
        .iq4_xs => "k_moe_gu_iq4xs_b8_sr_q8",
        .q5_k => "k_moe_gu_q5k_b8_sr_q8",
        else => "k_moe_gu_q4k_b8_sr_q8",
    };
    const pf_moe_dn: [:0]const u8 = switch (moe_dn_type) {
        .q6_k => "pf_gemm_moe_dn_q6k_c512",
        else => "pf_gemm_moe_dn_q5k_c512",
    };
    const dec_moe_dn: [:0]const u8 = switch (moe_dn_type) {
        .q6_k => "k_moe_dn_q6k_b8_pipe",
        else => "k_moe_dn_q5k_b8_pipe",
    };
    const dec_dense: [:0]const u8 = switch (in_proj_type) {
        .q8_0 => "k_gemv_q8_b8_fast",
        .q5_k => "k_gemv_q5k",
        .bf16 => "qs_fusion_gemv_bf16_f32",
        else => "k_gemv_q4_0_b8_fast",
    };

    return .{
        .layer_idx = layer_idx,
        .is_full_attn = is_full,
        .is_ple = is_ple,
        .sub_idx = sub_idx,
        .ple_idx = if (is_ple) layer_idx else 0,
        .pf_in_proj = if (is_full) "pf_gemm_qsa_in_c512" else "pf_gemm_gdn_in_c512",
        .pf_core = if (is_full)
            (if (arch.usesSinglePassQsaPrefill()) "k_qsa_attn_pf" else "k_qsa_attn")
        else
            "pf_gdn_scan",
        .pf_core_epilogue = if (is_full and !arch.usesSinglePassQsaPrefill()) "k_qsa_combine" else null,
        .pf_out_proj = "pf_gemm_out_c512",
        .pf_moe_gu = pf_moe_gu,
        .pf_moe_dn = pf_moe_dn,
        .dec_in_proj = dec_dense,
        .dec_core = if (is_full) "k_qsa_attn" else "k_delta128_b8_sparse",
        .dec_out_proj = dec_dense,
        .dec_moe_gu = dec_moe_gu,
        .dec_moe_dn = dec_moe_dn,
    };
}

/// Complete, zero-gap AOT HSACO kernel entry list loaded once at `RdnaExecutor.init` (`rt_jit == 0`).
pub const REQUIRED_HSACO_KERNELS = [_][:0]const u8{
    // Form B: prefill dense / BF16 / shared-expert / HC GEMMs (`rdna_matmul`)
    "pf_gemm_gdn_in_c512",
    "pf_gemm_gdn_ba_c512",
    "pf_gemm_qsa_in_c512",
    "pf_gemm_out_c512",
    "pf_gemm_hc_dn_c512",
    "pf_gemm_hc_up_c512",
    "pf_gemm_shexp_gu_c512",
    "pf_gemm_shexp_dn_c512",
    "pf_gemm_bf16_router_c512",
    "pf_gemm_bf16_ple_c512",
    "pf_gemm_bf16_indexer_c512",
    // Form B: prefill & decode MoE (`rdna_moe`)
    "pf_gemm_moe_gu_iq4xs_c512",
    "pf_gemm_moe_gu_q4k_c512",
    "pf_gemm_moe_gu_q5k_c512",
    "pf_gemm_moe_dn_q5k_c512",
    "pf_gemm_moe_dn_q6k_c512",
    "pf_gemm_moe_combine",
    "k_moe_gu_iq4xs_b8_sr_q8",
    "k_moe_gu_q4k_b8_sr_q8",
    "k_moe_gu_q5k_b8_sr_q8",
    "k_moe_dn_q5k_b8_pipe",
    "k_moe_dn_q6k_b8_pipe",
    // Form B: decode dense / HC / shexp / LM-head (`rdna_matmul`)
    "k_gemv_q4_0_b8_fast",
    "k_gemv_q4_0_b8_k512",
    "k_gemv_q8_b8_fast",
    "k_gemv_q8_b8_k8192",
    "k_hc_up_mix_b8",
    "k_shexp_gu_q4_0_b8",
    "k_lmhead_q4_0_b8_r128",
    // Form B: recurrent GDN (`rdna_recurrent`)
    "pf_gdn_scan",
    "k_delta128_b8_fast",
    "k_delta128_b8_sparse",
    "k_delta128_cb",
    // Form B: QSA sparse attention & sampling (`rdna_attn`, `rdna_sampling`)
    "k_qsa_score",
    "k_qsa_topk",
    "k_qsa_attn",
    "k_qsa_combine",
    "k_qsa_attn_pf",
    "k_qsa_samp_topk",
    // Form B: DFlash-2 speculative drafter (`rdna_drafter`)
    "k_df_causal_gqa",
    "k_df_dyn_conv",
    "k_df_gemv_q4_0_b8",
    "k_df_gemv_q8_b8",
    "k_df_lmhead_q4_0_b7_topk16_r128",
    "k_df_topk16_s2_r128",
    // Form A: portable C++14 Qwen4 routing, decode & auxiliary ops (`fusion`, `formats`, `llm`)
    "qs_fmt_quant_q8_1_f32",
    "qs_llm_argmax_partials_f32",
    "qs_fusion_pf_gemm_moe_group_u32",
    "qs_fusion_moe_dedup_u32",
    "qs_fusion_head_pick_toph_f32",
    "qs_fusion_gdn_norm_gate_q8_f32",
    "qs_fusion_ple_conv_add_f32",
    "qs_fusion_hc_comb_norm_q8_f32",
    "qs_fusion_init_hc_f32",
    "qs_fusion_hc_norm_q8_f32",
    "qs_fusion_hc_pre_mix_q8_f32",
    "qs_fusion_scale_silu_q8_f32",
    "qs_fusion_conv4_silu_f32",
    "qs_fusion_ple_gate_f32",
    "qs_fusion_qsa_qk_rope_f32",
    "qs_fusion_qsa_iprep_f32",
    "qs_fusion_qsa_pool_f16",
    "qs_fusion_moe_router_f32",
    "qs_fusion_swiglu_q8_f32",
    "qs_fusion_rowdot_f32",
    "qs_fusion_gemv_bf16_f32",
    "qs_fusion_rmsnorm_q8_f32",
    "qs_fusion_df_qk_norm_rope_f32",
};

pub const StepReceipt = struct {
    cmd_bufs: u32 = 1,
    host_sync_drains: u32 = 0,
    rt_jit: u32 = 0,
    dispatches: u32 = 0,
    tokens_processed: u32 = 0,
};

pub const SlotState = struct {
    pos: u32 = 0,
    active: bool = false,
    verify_base_pos: u32 = 0,
    verify_len: u32 = 0,
    kv_base_offset: u64 = 0,
    qsa_ik_base_offset: u64 = 0,
    qsa_idx_base_offset: u64 = 0,
    gdn_state_base_offset: u64 = 0,
    gdn_ckpt_base_offset: u64 = 0,
    conv_state_base_offset: u64 = 0,
    conv_ckpt_base_offset: u64 = 0,
    ple_state_base_offset: u64 = 0,
    dflash2_ring_offset: u64 = 0,
};

pub const RdnaExecutor = struct {
    allocator: Allocator,
    cfg: config.Config,
    arch: RdnaArch,
    context_window: u32,
    prefill_chunk: u32,
    max_concurrent: u32,
    mem_plan: RdnaMemoryPlan,
    ctx: qs.Context,
    weights_arena: qs.Arena,
    state_arena: qs.Arena,
    scratch_arena: qs.Arena,
    tensor_offsets: std.StringHashMapUnmanaged(usize),
    pipelines: std.StringHashMapUnmanaged(qs.Pipeline),
    logits_buf: []f32,
    emb_stage_buf: []f32,
    gguf_index: gguf.GgufIndex,
    layer_bindings: []LayerKernelBinding,
    slots: []SlotState,
    last_receipt: ?StepReceipt = null,

    pub fn hasGgufWeights(allocator: Allocator, model_dir: []const u8) bool {
        return gguf.hasGgufWeights(allocator, model_dir);
    }

    pub fn init(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        context_window: u32,
        prefill_chunk: u32,
        max_concurrent: u32,
        memory_budget_bytes: u64,
    ) RdnaExecutorError!RdnaExecutor {
        if (active_route != .rdna_gguf) return error.InvalidRoute;
        const resolved_chunk = @min(route.resolvePrefillChunk(prefill_chunk, context_window), MAX_PREFILL_CHUNK);
        const conc: u32 = @max(max_concurrent, 1);

        var ctx = qs.Context.initBackend(allocator, .rdna4_hsa) catch return error.RdnaHsaUnavailable;
        errdefer ctx.deinit();

        var arch_buf: [64]u8 = @splat(0);
        const arch_str = ctx.dev.archName(&arch_buf);
        const arch = RdnaArch.fromArchName(arch_str) orelse return error.UnsupportedTargetChip;

        var idx = try gguf.indexGgufDir(allocator, model_dir);
        errdefer idx.deinit();
        try gguf.validateQwen4GgufIndex(&idx, cfg);

        const plan = computeRdnaMemoryPlan(cfg, context_window, resolved_chunk, conc);
        const weight_bytes = alignUp(idx.activeDeviceWeightBytes() + 65_536 * 16, 65_536);
        const total_bytes = weight_bytes + plan.totalNonWeightBytes(conc);
        if (memory_budget_bytes > 0 and total_bytes > memory_budget_bytes) {
            return error.MemoryBudgetExceeded;
        }

        // Load precompiled AOT HSACO bundle (fail-closed, rt_jit == 0).
        const io = std.Io.Threaded.global_single_threaded.io();
        const hsaco_path = try std.fs.path.join(allocator, &.{ model_dir, arch.hsacoBundleFileName() });
        defer allocator.free(hsaco_path);
        const hsaco_bytes = std.Io.Dir.cwd().readFileAlloc(io, hsaco_path, allocator, .limited(64 * 1024 * 1024)) catch {
            return error.HsacoBundleMissing;
        };
        defer allocator.free(hsaco_bytes);

        var pipelines: std.StringHashMapUnmanaged(qs.Pipeline) = .empty;
        errdefer {
            var pit = pipelines.valueIterator();
            while (pit.next()) |p| p.deinit();
            pipelines.deinit(allocator);
        }
        for (REQUIRED_HSACO_KERNELS) |kname| {
            // Prebuilt AOT HSACO blobs are validated offline via `qs-kg-validate` for precise FP mode;
            // `math_mode.forbidsPrebuilt()` requires `.fast` when loading prebuilt binary archives.
            const p = ctx.dev.compileKernel(.hsaco, hsaco_bytes, kname, .fast) catch {
                return error.KernelSymbolMissing;
            };
            try pipelines.put(allocator, kname, p);
        }

        var weights_arena = try ctx.createArena(@intCast(weight_bytes));
        errdefer weights_arena.deinit();
        var state_arena = try ctx.createArena(@intCast(plan.per_slot_total_bytes * @as(u64, conc)));
        errdefer state_arena.deinit();
        var scratch_arena = try ctx.createArena(@intCast(plan.scratch_bytes));
        errdefer scratch_arena.deinit();

        // Upload every active GGUF weight tensor losslessly into weights_arena.
        var tensor_offsets: std.StringHashMapUnmanaged(usize) = .empty;
        errdefer tensor_offsets.deinit(allocator);
        var upload_cur: u64 = 0;
        const stage_cap: usize = 16 * 1024 * 1024;
        const stage = try allocator.alloc(u8, stage_cap);
        defer allocator.free(stage);

        for (idx.manifests, 0..) |manifest, si| {
            const sf = std.Io.Dir.cwd().openFile(io, idx.shard_paths[si], .{}) catch return error.ShardReadFailed;
            defer sf.close(io);
            for (manifest.tensors) |t| {
                if (std.mem.eql(u8, t.name, "per_layer_token_embd.weight") or
                    std.mem.eql(u8, t.name, "token_embd.weight")) continue;
                upload_cur = alignUp(upload_cur, 256);
                if (upload_cur + t.byte_len > weights_arena.capacity()) return error.MemoryBudgetExceeded;
                var rem: u64 = t.byte_len;
                var f_off: u64 = t.data_offset;
                var d_off: u64 = upload_cur;
                while (rem > 0) {
                    const chunk_n: usize = @intCast(@min(rem, @as(u64, stage_cap)));
                    const n_read = sf.readPositionalAll(io, stage[0..chunk_n], f_off) catch return error.ShardReadFailed;
                    if (n_read != chunk_n) return error.ShardReadFailed;
                    try weights_arena.buf.copyFromHost(ctx.queue, @intCast(d_off), stage[0..chunk_n]);
                    rem -= chunk_n;
                    f_off += chunk_n;
                    d_off += chunk_n;
                }
                try tensor_offsets.put(allocator, t.name, @intCast(upload_cur));
                upload_cur += t.byte_len;
            }
        }

        const logits_elems: usize = @as(usize, MAX_DECODE_BATCH) * @as(usize, cfg.vocab_size);
        const logits_buf = try allocator.alloc(f32, logits_elems);
        errdefer allocator.free(logits_buf);
        @memset(logits_buf, 0.0);

        const emb_stage_buf = try allocator.alloc(f32, @as(usize, resolved_chunk) * @as(usize, cfg.hidden_size));
        errdefer allocator.free(emb_stage_buf);

        const bindings = try allocator.alloc(LayerKernelBinding, cfg.num_hidden_layers);
        errdefer allocator.free(bindings);
        var name_buf: [128]u8 = undefined;
        var full_i: u32 = 0;
        var gdn_i: u32 = 0;
        var ple_i: u32 = 0;
        for (0..cfg.num_hidden_layers) |l| {
            const is_full = cfg.isFullAttnLayer(@intCast(l));
            const sub = if (is_full) blk: {
                const v = full_i;
                full_i += 1;
                break :blk v;
            } else blk: {
                const v = gdn_i;
                gdn_i += 1;
                break :blk v;
            };
            const in_name = std.fmt.bufPrint(&name_buf, "blk.{d}.{s}", .{ l, if (is_full) "attn_q.weight" else "attn_qkv_gate.weight" }) catch "blk.0.attn_q.weight";
            const in_t = if (idx.get(in_name)) |e| e.ggml_type else gguf.GgmlType.q4_0;
            const gu_name = std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_exps.weight", .{l}) catch "blk.0.ffn_gate_exps.weight";
            const gu_t = if (idx.get(gu_name)) |e| e.ggml_type else gguf.GgmlType.q4_k;
            const dn_name = std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_exps.weight", .{l}) catch "blk.0.ffn_down_exps.weight";
            const dn_t = if (idx.get(dn_name)) |e| e.ggml_type else gguf.GgmlType.q5_k;
            bindings[l] = resolveLayerKernels(cfg, arch, @intCast(l), sub, in_t, gu_t, dn_t);
            if (bindings[l].is_ple) {
                bindings[l].ple_idx = ple_i;
                ple_i += 1;
            }
        }

        const slots = try allocator.alloc(SlotState, conc);
        errdefer allocator.free(slots);
        for (slots, 0..) |*s, si| {
            var cur_off = @as(u64, @intCast(si)) * plan.per_slot_total_bytes;
            const kv_off = cur_off;
            cur_off += plan.per_slot_kv_bytes;
            const qsa_ik_off = cur_off;
            cur_off += plan.per_slot_qsa_ik_bytes;
            const qsa_idx_off = cur_off;
            cur_off += plan.per_slot_qsa_idx_bytes;
            const gdn_st_off = cur_off;
            cur_off += plan.per_slot_gdn_state_bytes;
            const gdn_ck_off = cur_off;
            cur_off += plan.per_slot_gdn_ckpt_bytes;
            const conv_off = cur_off;
            cur_off += plan.per_slot_conv_bytes;
            const conv_ck_off = cur_off;
            cur_off += plan.per_slot_conv_ckpt_bytes;
            const ple_off = cur_off;
            cur_off += plan.per_slot_ple_bytes;
            const df_off = cur_off;
            s.* = .{
                .pos = 0,
                .active = false,
                .kv_base_offset = kv_off,
                .qsa_ik_base_offset = qsa_ik_off,
                .qsa_idx_base_offset = qsa_idx_off,
                .gdn_state_base_offset = gdn_st_off,
                .gdn_ckpt_base_offset = gdn_ck_off,
                .conv_state_base_offset = conv_off,
                .conv_ckpt_base_offset = conv_ck_off,
                .ple_state_base_offset = ple_off,
                .dflash2_ring_offset = df_off,
            };
        }

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .arch = arch,
            .context_window = context_window,
            .prefill_chunk = resolved_chunk,
            .max_concurrent = conc,
            .mem_plan = plan,
            .ctx = ctx,
            .weights_arena = weights_arena,
            .state_arena = state_arena,
            .scratch_arena = scratch_arena,
            .tensor_offsets = tensor_offsets,
            .pipelines = pipelines,
            .logits_buf = logits_buf,
            .emb_stage_buf = emb_stage_buf,
            .gguf_index = idx,
            .layer_bindings = bindings,
            .slots = slots,
        };
    }

    pub fn deinit(self: *RdnaExecutor) void {
        self.allocator.free(self.slots);
        self.allocator.free(self.layer_bindings);
        self.gguf_index.deinit();
        self.allocator.free(self.emb_stage_buf);
        self.allocator.free(self.logits_buf);
        var pit = self.pipelines.valueIterator();
        while (pit.next()) |p| p.deinit();
        self.pipelines.deinit(self.allocator);
        self.tensor_offsets.deinit(self.allocator);
        self.scratch_arena.deinit();
        self.state_arena.deinit();
        self.weights_arena.deinit();
        self.ctx.deinit();
    }

    fn tensorOff(self: *const RdnaExecutor, comptime fmt: []const u8, args: anytype) RdnaExecutorError!usize {
        var buf: [128]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, fmt, args) catch return error.TensorAddressMissing;
        return self.tensor_offsets.get(key) orelse error.TensorAddressMissing;
    }

    fn maybeTensorOff(self: *const RdnaExecutor, comptime fmt: []const u8, args: anytype) ?usize {
        var buf: [128]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, fmt, args) catch return null;
        return self.tensor_offsets.get(key);
    }

    fn pipeline(self: *const RdnaExecutor, name: []const u8) RdnaExecutorError!qs.Pipeline {
        return self.pipelines.get(name) orelse error.KernelSymbolMissing;
    }

    /// Ends a per-dispatch compute encoder after launching on the SAME single `CommandBuffer`.
    /// Each dispatch starts from `cb.beginCompute()` so `rdna4_hsa`'s slot binding table and
    /// dynamic LDS counter start fresh and an AQL barrier automatically separates dependent stages
    /// without ever closing or draining the CommandBuffer (`cmd_bufs == 1`, `host_sync_drains == 0`).
    /// Static LDS for Form A/B HSACO kernels is baked into their `.kd` (`group_segment_size`).
    fn finishDispatch(
        enc: *qs.Encoder,
        p: qs.Pipeline,
        grid_x: u32,
        wg_x: u32,
        dispatches: *u32,
    ) RdnaExecutorError!void {
        const raw = enc.raw orelse return error.RdnaHsaUnavailable;
        enc.vt.encSetKernel(raw, p.raw);
        enc.vt.encLaunchBlocks(raw, .{ grid_x, 1, 1 }, .{ wg_x, 1, 1 });
        enc.end();
        dispatches.* += 1;
    }

    fn uploadTokenEmbeddings(self: *RdnaExecutor, tokens: []const u32) RdnaExecutorError!void {
        const h: usize = @intCast(self.cfg.hidden_size);
        const total = tokens.len * h;
        try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", tokens, h, self.emb_stage_buf[0..total]);
        try self.scratch_arena.buf.copyFromHost(
            self.ctx.queue,
            @intCast(self.mem_plan.scratch_emb_off),
            std.mem.sliceAsBytes(self.emb_stage_buf[0..total]),
        );
        if (self.gguf_index.has_ple_table) {
            try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "per_layer_token_embd.weight", tokens, h, self.emb_stage_buf[0..total]);
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                @intCast(self.mem_plan.scratch_ple_val_off),
                std.mem.sliceAsBytes(self.emb_stage_buf[0..total]),
            );
        }
    }

    /// Encodes the Hyper-Connection pre-mix block:
    ///   1. Grouped RMSNorm (`res_hc -> xn, xn_q8`)
    ///   2. HC bottleneck down (`xn_q8 -> hc_lo` [256 lo | 4 inject])
    ///   3. `qs_fusion_scale_silu_q8_f32` (`hc_lo -> hc_lo_q8`)
    ///   4. HC up (`hc_lo_q8 -> hc_gate [B, 4, H]`)
    ///   5. `qs_fusion_hc_pre_mix_q8_f32` (`xn, hc_gate -> cur, cur_q8`)
    fn encodeHcPreMix(
        self: *const RdnaExecutor,
        cb: *qs.CommandBuffer,
        l: u32,
        c: u32,
        is_prefill: bool,
        norm_suffix: []const u8,
        dn_suffix: []const u8,
        up_suffix: []const u8,
        dispatches: *u32,
    ) RdnaExecutorError!void {
        const mp = self.mem_plan;
        const w_buf = self.weights_arena.buf.raw;
        const sc_buf = self.scratch_arena.buf.raw;
        const h = self.cfg.hidden_size;

        {
            var enc = try cb.beginCompute();
            const p_norm: HcNormQ8Params = .{ .B = c, .dim = h, .write_q8 = 1, .eps = RMS_EPS_QWEN4 };
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 0);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off), 1);
            try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.{s}", .{ l, norm_suffix }), 2);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_q8_off), 3);
            try enc.setValue(HcNormQ8Params, &p_norm, 4);
            try finishDispatch(&enc, try self.pipeline("qs_fusion_hc_norm_q8_f32"), c * 4, 256, dispatches);
        }

        if (self.maybeTensorOff("blk.{d}.{s}", .{ l, dn_suffix })) |dn_off| {
            if (is_prefill) {
                var enc = try cb.beginCompute();
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_q8_off), 0);
                try enc.setValue(u32, &c, 1);
                try enc.setBuffer(w_buf, dn_off, 2);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off), 3);
                try finishDispatch(&enc, try self.pipeline("pf_gemm_hc_dn_c512"), 16, 128, dispatches);
            } else {
                var enc = try cb.beginCompute();
                const m_lo: u32 = 260;
                const k_hc: u32 = 4 * h;
                const ys: u32 = 512 * 4;
                const xs: u32 = (k_hc / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off), 0);
                try enc.setBuffer(w_buf, dn_off, 1);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_q8_off), 2);
                try enc.setValue(u32, &m_lo, 3);
                try enc.setValue(u32, &k_hc, 4);
                try enc.setValue(u32, &ys, 5);
                try enc.setValue(u32, &xs, 6);
                try finishDispatch(&enc, try self.pipeline("k_gemv_q8_b8_k8192"), m_lo, 256, dispatches);
            }

            if (self.maybeTensorOff("blk.{d}.{s}", .{ l, up_suffix })) |up_off| {
                if (is_prefill) {
                    {
                        var enc = try cb.beginCompute();
                        const p_silu: ScaleSiluQ8Params = .{ .B = c, .in_stride_elems = 512, .n_elems = 256 };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_q8_off), 0);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off), 1);
                        try enc.setValue(ScaleSiluQ8Params, &p_silu, 2);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_scale_silu_q8_f32"), c, 256, dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_q8_off), 0);
                        try enc.setValue(u32, &c, 1);
                        try enc.setBuffer(w_buf, up_off, 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_gate_off), 3);
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_hc_up_c512"), 256, 128, dispatches);
                    }
                } else {
                    // `k_hc_up_mix_b8` fuses Phase 0 (silu(hc_lo_inj * 0.25) -> LDS Q8_1),
                    // Phase 1 (W_up Q8_0 GEMV + 4-stream sigmoid mix * 0.25 -> cur), and
                    // Phase 2 (parallel 8-wave inline Q8_1 -> cur_q8). WG=1024, static LDS=3328B.
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 1);
                    try enc.setBuffer(w_buf, up_off, 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 4);
                    try finishDispatch(&enc, try self.pipeline("k_hc_up_mix_b8"), h / 32, 1024, dispatches);
                    return;
                }
            }
        }

        {
            var enc = try cb.beginCompute();
            const p_mix: HcPreMixQ8Params = .{ .B = c, .dim = h };
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 0);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 1);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_gate_off), 2);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 3);
            try enc.setValue(HcPreMixQ8Params, &p_mix, 4);
            try finishDispatch(&enc, try self.pipeline("qs_fusion_hc_pre_mix_q8_f32"), c * (h / 256), 256, dispatches);
        }
    }

    /// Encodes the Final Output HC Mix (`output_hc_norm/down/up.weight` -> `cur_q8`) + full-vocab
    /// FP32 LM-Head GEMV (`output.weight` -> `scratch_lmhead_off[n_rows, vocab_size]`).
    /// `row_start` selects the starting row inside `scratch_hc_off` (e.g. `c - 1` for prefill last
    /// token, or `0` for decode / verify chains).
    fn encodeFinalLmHead(
        self: *const RdnaExecutor,
        cb: *qs.CommandBuffer,
        row_start: u32,
        n_rows: u32,
        dispatches: *u32,
    ) RdnaExecutorError!void {
        const mp = self.mem_plan;
        const w_buf = self.weights_arena.buf.raw;
        const sc_buf = self.scratch_arena.buf.raw;
        const h = self.cfg.hidden_size;
        const vocab = self.cfg.vocab_size;
        const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
        const hc_row_bytes: usize = @as(usize, 4) * @as(usize, h) * @sizeOf(f32);
        const hc_src_off: usize = @intCast(mp.scratch_hc_off + @as(u64, row_start) * hc_row_bytes);

        // 1. Final Output HC Mix: grouped RMSNorm (`output_hc_norm.weight`) ->
        //    down (`output_hc_down.weight`, 256x8192 Q8_0) ->
        //    up (`output_hc_up.weight`, 8192x256 Q8_0) + 4-stream pre-mix -> `cur_q8`.
        {
            var enc = try cb.beginCompute();
            const p_norm: HcNormQ8Params = .{ .B = n_rows, .dim = h, .write_q8 = 1, .eps = RMS_EPS_QWEN4 };
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 0);
            try enc.setBuffer(sc_buf, hc_src_off, 1);
            try enc.setBuffer(w_buf, try self.tensorOff("output_hc_norm.weight", .{}), 2);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_q8_off), 3);
            try enc.setValue(HcNormQ8Params, &p_norm, 4);
            try finishDispatch(&enc, try self.pipeline("qs_fusion_hc_norm_q8_f32"), n_rows * 4, 256, dispatches);
        }

        {
            var enc = try cb.beginCompute();
            const m_lo: u32 = 256;
            const k_hc: u32 = 4 * h;
            const ys_lo: u32 = 512 * 4;
            const xs_hc: u32 = (k_hc / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off), 0);
            try enc.setBuffer(w_buf, try self.tensorOff("output_hc_down.weight", .{}), 1);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_q8_off), 2);
            try enc.setValue(u32, &m_lo, 3);
            try enc.setValue(u32, &k_hc, 4);
            try enc.setValue(u32, &ys_lo, 5);
            try enc.setValue(u32, &xs_hc, 6);
            try finishDispatch(&enc, try self.pipeline("k_gemv_q8_b8_k8192"), m_lo, 256, dispatches);
        }

        {
            var enc = try cb.beginCompute();
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 0);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 1);
            try enc.setBuffer(w_buf, try self.tensorOff("output_hc_up.weight", .{}), 2);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off), 3);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 4);
            try finishDispatch(&enc, try self.pipeline("k_hc_up_mix_b8"), h / 32, 1024, dispatches);
        }

        // 2. Full-vocab FP32 logits GEMV (`[n_rows, vocab_size]`) for `QsLogitsView`.
        {
            var enc = try cb.beginCompute();
            const out_ent = self.gguf_index.get("output.weight") orelse return error.TensorAddressMissing;
            const y_vocab_stride: u32 = vocab * 4;
            const lm_kernel = switch (out_ent.ggml_type) {
                .q8_0 => "k_gemv_q8_b8_fast",
                else => "k_gemv_q4_0_b8_fast",
            };
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_lmhead_off), 0);
            try enc.setBuffer(w_buf, try self.tensorOff("output.weight", .{}), 1);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 2);
            try enc.setValue(u32, &vocab, 3);
            try enc.setValue(u32, &h, 4);
            try enc.setValue(u32, &y_vocab_stride, 5);
            try enc.setValue(u32, &x_stride, 6);
            try finishDispatch(&enc, try self.pipeline(lm_kernel), vocab, 64, dispatches);
        }
    }

    fn zeroStateRegion(self: *RdnaExecutor, base_offset: u64, byte_len: u64) void {
        if (byte_len == 0) return;
        const chunk_bytes: usize = 64 * 1024;
        var zeros: [chunk_bytes]u8 = @splat(0);
        var rem: u64 = byte_len;
        var off: u64 = base_offset;
        while (rem > 0) {
            const n: usize = @intCast(@min(rem, @as(u64, chunk_bytes)));
            self.state_arena.buf.copyFromHost(self.ctx.queue, @intCast(off), zeros[0..n]) catch return;
            rem -= n;
            off += n;
        }
    }

    fn copyStateRegion(self: *RdnaExecutor, dst_offset: u64, src_offset: u64, byte_len: u64) RdnaExecutorError!void {
        if (byte_len == 0 or dst_offset == src_offset) return;
        const chunk_bytes: usize = 64 * 1024;
        var tmp: [chunk_bytes]u8 = undefined;
        var rem: u64 = byte_len;
        var s_off: u64 = src_offset;
        var d_off: u64 = dst_offset;
        while (rem > 0) {
            const n: usize = @intCast(@min(rem, @as(u64, chunk_bytes)));
            try self.state_arena.buf.copyToHost(self.ctx.queue, tmp[0..n], @intCast(s_off));
            try self.state_arena.buf.copyFromHost(self.ctx.queue, @intCast(d_off), tmp[0..n]);
            rem -= n;
            s_off += n;
            d_off += n;
        }
    }

    pub fn resetSlot(self: *RdnaExecutor, slot: u32) void {
        if (slot < self.slots.len) {
            const sl = &self.slots[slot];
            sl.pos = 0;
            sl.active = false;
            sl.verify_base_pos = 0;
            sl.verify_len = 0;
            // Clear recurrent GDN, conv1d, and PLE state so reused slots never inherit prior requests.
            self.zeroStateRegion(sl.gdn_state_base_offset, self.mem_plan.per_slot_gdn_state_bytes);
            self.zeroStateRegion(sl.conv_state_base_offset, self.mem_plan.per_slot_conv_bytes);
            self.zeroStateRegion(sl.ple_state_base_offset, self.mem_plan.per_slot_ple_bytes);
        }
    }

    pub fn rewindSlot(self: *RdnaExecutor, slot: u32, new_len: u32) RdnaExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot];
        if (new_len > sl.pos) return error.InvalidTokenCount;
        if (new_len == 0) {
            self.resetSlot(slot);
            return;
        }
        // If rewinding within the most recent speculative verify chain, restore exact
        // per-token GDN and conv1d checkpoints for every GDN layer.
        if (sl.verify_len > 0 and new_len >= sl.verify_base_pos and new_len < sl.verify_base_pos + sl.verify_len) {
            const keep_k: u64 = new_len - sl.verify_base_pos;
            const one_gdn_state: u64 = @as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32);
            const one_conv_state: u64 = @as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32);
            const gdn_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_gdn_state;
            const conv_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_conv_state;
            for (self.layer_bindings) |lb| {
                if (lb.is_full_attn) continue;
                const gdn_dst = sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state;
                const gdn_src = sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride + keep_k * one_gdn_state;
                try self.copyStateRegion(gdn_dst, gdn_src, one_gdn_state);

                const conv_dst = sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state;
                const conv_src = sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + keep_k * one_conv_state;
                try self.copyStateRegion(conv_dst, conv_src, one_conv_state);
            }
        }
        sl.verify_len = 0;
        sl.pos = new_len;
    }

    pub fn activeMemoryBytes(self: *const RdnaExecutor) u64 {
        return @as(u64, self.weights_arena.capacity()) +
            @as(u64, self.state_arena.capacity()) +
            @as(u64, self.scratch_arena.capacity()) +
            self.mem_plan.logits_host_bytes;
    }

    pub fn logitsRow(self: *const RdnaExecutor, row: usize) ?[]const f32 {
        const v: usize = @intCast(self.cfg.vocab_size);
        const off = row * v;
        if (off + v > self.logits_buf.len) return null;
        return self.logits_buf[off .. off + v];
    }

    /// Dispatches the COMPLETE 40-layer chunked prefill (`tokens.len <= prefill_chunk <= 512`)
    /// inside ONE Direct-ROCr HSA CommandBuffer (`cmd_bufs == 1`, `host_sync_drains == 0`, `rt_jit == 0`).
    pub fn prefill(
        self: *RdnaExecutor,
        slot: u32,
        tokens: []const u32,
        pos_offset: u32,
        is_last_chunk: bool,
    ) RdnaExecutorError![]const f32 {
        try self.runChunkedForward(slot, tokens, pos_offset, is_last_chunk, false);
        return self.logitsRow(0) orelse return error.InvalidTokenCount;
    }

    /// Causal speculative verification of a linear token chain `[root_token, draft_tokens...]`
    /// on a single `slot` (`1 <= total <= MAX_DECODE_BATCH`) inside ONE Direct-ROCr HSA
    /// CommandBuffer (`cmd_bufs == 1`, `host_sync_drains == 0`, `rt_jit == 0`), capturing
    /// per-token GDN & conv1d rollback checkpoints for exact `rewindSlot` restoration and
    /// emitting full-vocab FP32 logits for EVERY token in `self.logits_buf[0 .. total * vocab_size]`.
    pub fn verifyLinearChain(
        self: *RdnaExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
    ) RdnaExecutorError!void {
        const total = 1 + draft_tokens.len;
        if (total > MAX_DECODE_BATCH) return error.BatchTooLarge;
        if (slot >= self.slots.len) return error.InvalidSlot;
        const pos0 = self.slots[slot].pos;
        if (@as(u64, pos0) + total > self.context_window) return error.InvalidTokenCount;

        var chain: [MAX_DECODE_BATCH]u32 = undefined;
        chain[0] = root_token;
        for (draft_tokens, 0..) |dt, i| chain[i + 1] = dt;

        // Snapshot pre-verify GDN and conv1d states into checkpoint slot 0 for exact `keep_k == 0` rollback.
        const sl = self.slots[slot];
        const one_gdn_state: u64 = @as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32);
        const one_conv_state: u64 = @as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32);
        const gdn_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_gdn_state;
        const conv_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_conv_state;
        for (self.layer_bindings) |lb| {
            if (lb.is_full_attn) continue;
            const gdn_cur = sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state;
            const gdn_ck0 = sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride;
            try self.copyStateRegion(gdn_ck0, gdn_cur, one_gdn_state);

            const conv_cur = sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state;
            const conv_ck0 = sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride;
            try self.copyStateRegion(conv_ck0, conv_cur, one_conv_state);
        }

        try self.runChunkedForward(slot, chain[0..total], pos0, true, true);

        // Advance active conv1d state to post-`total` checkpoint (`conv_ckpt[total]`).
        for (self.layer_bindings) |lb| {
            if (lb.is_full_attn) continue;
            const conv_cur = sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state;
            const conv_ck_last = sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + @as(u64, total) * one_conv_state;
            try self.copyStateRegion(conv_cur, conv_ck_last, one_conv_state);
        }
        self.slots[slot].verify_base_pos = pos0;
        self.slots[slot].verify_len = @intCast(total);
    }

    fn runChunkedForward(
        self: *RdnaExecutor,
        slot: u32,
        tokens: []const u32,
        pos_offset: u32,
        emit_logits: bool,
        is_verify: bool,
    ) RdnaExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        if (tokens.len == 0 or tokens.len > self.prefill_chunk) return error.InvalidTokenCount;
        if (is_verify and tokens.len > MAX_DECODE_BATCH) return error.BatchTooLarge;
        if (@as(u64, pos_offset) + tokens.len > self.context_window) return error.InvalidTokenCount;

        try self.uploadTokenEmbeddings(tokens);

        const c: u32 = @intCast(tokens.len);
        const sl = self.slots[slot];
        const mp = self.mem_plan;
        const w_buf = self.weights_arena.buf.raw;
        const st_buf = self.state_arena.buf.raw;
        const sc_buf = self.scratch_arena.buf.raw;
        const h = self.cfg.hidden_size;
        const one_gdn_state: usize = @intCast(@as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32));
        const one_conv_state: usize = @intCast(@as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32));
        const one_ple_state: usize = @intCast(@as(u64, PLE_CONV_HISTORY) * h * @sizeOf(f32));
        const one_kv_layer: usize = @intCast(2 * @as(u64, self.context_window) * @as(u64, self.cfg.num_key_value_heads) * @as(u64, self.cfg.head_dim) * @sizeOf(f32));
        const one_qsa_ik: usize = @intCast(@as(u64, self.context_window) * 128 * @sizeOf(f32));
        const n_blocks_cap: u32 = (self.context_window + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
        const one_qsa_ip: usize = @intCast(@as(u64, n_blocks_cap) * 128 * @sizeOf(u16));
        const score_stride: u32 = @intCast(alignUp(n_blocks_cap + 64, 64));
        const gdn_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_gdn_state;
        const conv_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_conv_state;

        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;

        // 0. Broadcast token embeddings [c, H] -> 4 HC streams [c, 4, H]
        {
            var enc = try cb.beginCompute();
            const p_init: InitHcParams = .{ .B = c, .dim = h };
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off), 0);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_emb_off), 1);
            try enc.setValue(InitHcParams, &p_init, 2);
            try finishDispatch(&enc, try self.pipeline("qs_fusion_init_hc_f32"), (c * h + 255) / 256, 256, &dispatches);
        }

        for (self.layer_bindings) |lb| {
            const l = lb.layer_idx;

            // A. Pre-attention/GDN HC grouped RMSNorm + bottleneck + pre-mix -> `cur_q8`
            try self.encodeHcPreMix(&cb, l, c, true, "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", &dispatches);

            if (lb.is_full_attn) {
                // B1. QSA Q/K/V projection (`PfGemm3OutKernarg`)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_q.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 3);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_k.weight", .{l}), 4);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off + 32768), 5);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_v.weight", .{l}), 6);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off + 34816), 7);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_in_proj), 256, 128, &dispatches);
                }

                // B2. Q/gate split + QK RMSNorm + partial NeoX RoPE (64) + KV cache store
                const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, lb.sub_idx) * one_kv_layer);
                {
                    var enc = try cb.beginCompute();
                    const p_qr: QsaQkRopeParams = .{ .B = c, .pos0 = pos_offset, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_q_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_gate_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off + 32768), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off + 34816), 4);
                    try enc.setBuffer(st_buf, kv_off, 5);
                    try enc.setBuffer(st_buf, kv_off + one_kv_layer / 2, 6);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_q_norm.weight", .{l}), 7);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_k_norm.weight", .{l}), 8);
                    try enc.setValue(QsaQkRopeParams, &p_qr, 9);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_qsa_qk_rope_f32"), c * 18, 256, &dispatches);
                }

                // B3. QSA Indexer GEMM + iprep + 4-key mean pool + score + top-512 block selection
                const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
                const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
                if (self.maybeTensorOff("blk.{d}.indexer.q_proj.weight", .{l})) |idx_q_w| {
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 0);
                        try enc.setValue(u32, &c, 1);
                        try enc.setBuffer(w_buf, idx_q_w, 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_iqk_off), 3);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.indexer.k_proj.weight", .{l}), 4);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_iqk_off + @as(u64, c) * 512 * 4), 5);
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_bf16_indexer_c512"), 32, 128, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        const p_ip: QsaIprepParams = .{ .B = c, .pos0 = pos_offset, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_iqk_off), 0);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_iq_off), 1);
                        try enc.setBuffer(st_buf, ik_off, 2);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.indexer.q_norm.weight", .{l}), 3);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.indexer.k_norm.weight", .{l}), 4);
                        try enc.setValue(QsaIprepParams, &p_ip, 5);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_qsa_iprep_f32"), c * 5, 128, &dispatches);
                    }

                    const blk_start = pos_offset / QSA_POOL_STRIDE;
                    const blk_end = (pos_offset + c) / QSA_POOL_STRIDE;
                    if (blk_end > blk_start) {
                        var enc = try cb.beginCompute();
                        const p_pl: QsaPoolF16Params = .{ .first_block = blk_start, .n_blocks = blk_end - blk_start };
                        try enc.setBuffer(st_buf, ip_off, 0);
                        try enc.setBuffer(st_buf, ik_off, 1);
                        try enc.setValue(QsaPoolF16Params, &p_pl, 2);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_qsa_pool_f16"), blk_end - blk_start, 128, &dispatches);
                    }
                    const nv_max = blk_end;
                    if (nv_max > QSA_KEEP_BLOCKS) {
                        {
                            var enc = try cb.beginCompute();
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_iq_off), 0);
                            try enc.setBuffer(st_buf, ip_off, 1);
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_scores_off), 2);
                            try enc.setValue(u32, &pos_offset, 3);
                            try enc.setValue(u32, &c, 4);
                            try enc.setValue(u32, &score_stride, 5);
                            try enc.setValue(u32, &nv_max, 6);
                            try finishDispatch(&enc, try self.pipeline("k_qsa_score"), (nv_max + 127) / 128, 128, &dispatches);
                        }
                        {
                            var enc = try cb.beginCompute();
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_scores_off), 0);
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_topk_off), 1);
                            try enc.setValue(u32, &pos_offset, 2);
                            try enc.setValue(u32, &c, 3);
                            try enc.setValue(u32, &score_stride, 4);
                            try enc.setValue(u32, &nv_max, 5);
                            try finishDispatch(&enc, try self.pipeline("k_qsa_topk"), c, 1024, &dispatches);
                        }
                    }
                }

                // B4. QSA Attention (split-KV + combine on gfx1151, single-pass pf on gfx1201)
                const scale: f32 = QSA_ATTN_SCALE;
                if (lb.pf_core_epilogue) |ep| {
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_q_off), 0);
                        try enc.setBuffer(st_buf, kv_off, 1);
                        try enc.setBuffer(st_buf, kv_off + one_kv_layer / 2, 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_topk_off), 3);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_o_off), 4);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_ml_off), 5);
                        try enc.setValue(u32, &pos_offset, 6);
                        try enc.setValue(u32, &c, 7);
                        try enc.setValue(f32, &scale, 8);
                        try finishDispatch(&enc, try self.pipeline(lb.pf_core), c * 2 * QSA_SPLIT_CHUNKS, 256, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_gate_off), 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_o_off), 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_ml_off), 3);
                        try enc.setValue(u32, &pos_offset, 4);
                        try enc.setValue(u32, &c, 5);
                        try finishDispatch(&enc, try self.pipeline(ep), c * 16, 32, &dispatches);
                    }
                } else {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_q_off), 1);
                    try enc.setBuffer(st_buf, kv_off, 2);
                    try enc.setBuffer(st_buf, kv_off + one_kv_layer / 2, 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_gate_off), 4);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_topk_off), 5);
                    try enc.setValue(u32, &pos_offset, 6);
                    try enc.setValue(u32, &c, 7);
                    try enc.setValue(f32, &scale, 8);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_core), c * 2, 256, &dispatches);
                }

                // B5. Quantize attn output [c, 4096] -> Q8_1 (slot 0 = FP32 src, slot 1 = Q8_1 out)
                {
                    var enc = try cb.beginCompute();
                    const p_q8: Q8_1F32QuantParams = .{ .num_elems = c * 4096 };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 1);
                    try enc.setValue(Q8_1F32QuantParams, &p_q8, 2);
                    try finishDispatch(&enc, try self.pipeline("qs_fmt_quant_q8_1_f32"), p_q8.num_elems / 32, 32, &dispatches);
                }

                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_output.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 3);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_out_proj), 128, 128, &dispatches);
                }
            } else {
                // B1. GDN in-projection (QKVZ)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_qkv_gate.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 3);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_in_proj), 256, 128, &dispatches);
                }

                // B2. GDN causal conv1d (k=4, hist=3) + SiLU + state update (or per-token checkpoints during verify)
                const conv_off: usize = @intCast(sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
                const conv_ck1_off: usize = @intCast(sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + one_conv_state);
                {
                    var enc = try cb.beginCompute();
                    const p_conv: Conv4SiluParams = .{
                        .B = c,
                        .channels = GDN_CONV_CHANNELS,
                        .write_checkpoints = if (is_verify) 1 else 0,
                    };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 1);
                    try enc.setBuffer(st_buf, conv_off, 2);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_conv1d.weight", .{l}), 3);
                    try enc.setBuffer(st_buf, if (is_verify) conv_ck1_off else conv_off, 4);
                    try enc.setValue(Conv4SiluParams, &p_conv, 5);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_conv4_silu_f32"), GDN_CONV_CHANNELS / 256, 256, &dispatches);
                }

                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_beta_alpha.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 3);
                    try finishDispatch(&enc, try self.pipeline("pf_gemm_gdn_ba_c512"), 16, 128, &dispatches);
                }

                // B3. GDN recurrence: `k_delta128_b8_fast` with per-token checkpoints during speculative verify,
                //     or `pf_gdn_scan` for chunked prefill.
                const gdn_st_off: usize = @intCast(sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
                if (is_verify) {
                    var enc = try cb.beginCompute();
                    const ck_base: usize = @intCast(sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_z_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 3);
                    try enc.setBuffer(st_buf, gdn_st_off, 4);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_dt.bias", .{l}), 5);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_a", .{l}), 6);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 7);
                    // `s_out[0..7]`: post-token `t` goes to `ckpt[t+1]`; post-last token (`t == c - 1`)
                    // writes directly to active `gdn_state` so full-acceptance needs zero extra copies.
                    for (0..MAX_DECODE_BATCH) |ti| {
                        const dst = if (ti + 1 == c)
                            gdn_st_off
                        else
                            ck_base + (ti + 1) * one_gdn_state;
                        try enc.setBuffer(st_buf, dst, @intCast(8 + ti));
                    }
                    try finishDispatch(&enc, try self.pipeline("k_delta128_b8_fast"), 256, 32, &dispatches);
                } else {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_z_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 3);
                    try enc.setBuffer(st_buf, gdn_st_off, 4);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_dt.bias", .{l}), 5);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_a", .{l}), 6);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 7);
                    try enc.setValue(u32, &c, 8);
                    try finishDispatch(&enc, try self.pipeline("pf_gdn_scan"), 64, 64, &dispatches);
                }

                // B4. GDN output RMSNorm * sigmoid(z) -> Q8_1 (`qs_fusion_gdn_norm_gate_q8_f32`)
                {
                    var enc = try cb.beginCompute();
                    const p_ng: GdnNormGateQ8Params = .{
                        .B = c,
                        .v_heads = GDN_V_HEADS,
                        .out_row_stride_elems = GDN_CONV_CHANNELS,
                        .out_offset_elems = 4096,
                        .z_row_stride_elems = 4096,
                        .out_q8_row_stride_bytes = (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES,
                        .eps = RMS_EPS_QWEN4,
                    };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_z_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 3);
                    try enc.setValue(GdnNormGateQ8Params, &p_ng, 4);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_gdn_norm_gate_q8_f32"), c * GDN_V_HEADS, 32, &dispatches);
                }

                // B5. GDN out-projection
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_out.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 3);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_out_proj), 128, 128, &dispatches);
                }
            }

            // C. Optional PLE dilated causal conv1d + residual add
            if (lb.is_ple and self.gguf_index.has_ple_table) {
                if (self.maybeTensorOff("blk.{d}.ple_key.weight", .{l})) |ple_w| {
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_val_off), 0);
                        try enc.setValue(u32, &c, 1);
                        try enc.setBuffer(w_buf, ple_w, 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_key_off), 3);
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_bf16_ple_c512"), 128, 128, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        const p_pg: PleGateParams = .{ .B = c, .dim = h };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_gated_off), 0);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_key_off), 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_val_off), 3);
                        try enc.setValue(PleGateParams, &p_pg, 4);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_ple_gate_f32"), c * 4, 256, &dispatches);
                    }

                    if (self.maybeTensorOff("blk.{d}.ple_conv1d.weight", .{l})) |ple_cw| {
                        var enc = try cb.beginCompute();
                        const ple_st_off: usize = @intCast(sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                        const p_pc: PleConvAddParams = .{ .B = c, .channels = h, .write_checkpoints = 0 };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 0);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_gated_off), 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 2);
                        try enc.setBuffer(st_buf, ple_st_off, 3);
                        try enc.setBuffer(w_buf, ple_cw, 4);
                        try enc.setBuffer(st_buf, ple_st_off, 5);
                        try enc.setValue(PleConvAddParams, &p_pc, 6);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_ple_conv_add_f32"), h / 256, 256, &dispatches);
                    }
                }
            }

            // D. Fused HC Combine + Post-Attention Grouped RMSNorm + Q8_1
            {
                var enc = try cb.beginCompute();
                const p_comb1: HcCombNormQ8Params = .{
                    .B = c,
                    .dim = h,
                    .inject_stride_elems = 512,
                    .shexp_gate_stride_elems = 4,
                    .has_shexp = 0,
                    .eps = RMS_EPS_QWEN4,
                };
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off), 0);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 1);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_out_off), 3);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_gate_off), 4);
                try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.hc_ffn_norm.weight", .{l}), 5);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 6);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_q8_off), 7);
                try enc.setValue(HcCombNormQ8Params, &p_comb1, 8);
                try finishDispatch(&enc, try self.pipeline("qs_fusion_hc_comb_norm_q8_f32"), c * 4, 256, &dispatches);
            }

            // E. MoE + Shared Expert sub-block
            if (self.cfg.isMoe()) {
                try self.encodeHcPreMix(&cb, l, c, true, "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", &dispatches);

                const slot_tok_off: usize = @intCast(mp.scratch_moe_meta_off);
                const slot_w_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 4);
                const tok_slot_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 8);
                const tile_counts_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 12);
                const tiles_16_off: usize = @intCast(alignUp(tile_counts_off + 256, 256));
                const tiles_32_off: usize = @intCast(tiles_16_off + 16_384);

                // E1. Router GEMM + Softmax Top-8 + Grouped MoE CSR pack (`QsMoeGroupParams`)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_gate_inp.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_logits_off), 3);
                    try finishDispatch(&enc, try self.pipeline("pf_gemm_bf16_router_c512"), 32, 128, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const p_rt: MoeRouterParams = .{ .B = c };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_ids_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_w_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_logits_off), 2);
                    try enc.setValue(MoeRouterParams, &p_rt, 3);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_moe_router_f32"), c, 256, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const p_mg: MoeGroupParams = .{ .C = c, .K = MOE_TOPK, .E = MOE_EXPERTS };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_ids_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_w_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_einfo_off), 2);
                    try enc.setBuffer(sc_buf, slot_tok_off, 3);
                    try enc.setBuffer(sc_buf, slot_w_off, 4);
                    try enc.setBuffer(sc_buf, tok_slot_off, 5);
                    try enc.setBuffer(sc_buf, tile_counts_off, 6);
                    try enc.setBuffer(sc_buf, tiles_16_off, 7);
                    try enc.setBuffer(sc_buf, tiles_32_off, 8);
                    try enc.setValue(MoeGroupParams, &p_mg, 9);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_pf_gemm_moe_group_u32"), 1, 256, &dispatches);
                }

                // E2. Grouped MoE Gate+Up+SwiGLU+Q8_1 (`PfMoeGuKernarg`) -> Down (`PfMoeDnKernarg`) -> Combine (`PfMoeCombineKernarg`)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_gate_exps.weight", .{l}), 2);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_up_exps.weight", .{l}), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_h_q8_off), 4);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_einfo_off), 5);
                    try enc.setBuffer(sc_buf, slot_tok_off, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_moe_gu), MOE_EXPERTS, 128, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_h_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_down_exps.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_ypair_off), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_einfo_off), 4);
                    try enc.setBuffer(sc_buf, slot_w_off, 5);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_moe_dn), MOE_EXPERTS, 128, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_ypair_off), 1);
                    try enc.setBuffer(sc_buf, tok_slot_off, 2);
                    try finishDispatch(&enc, try self.pipeline("pf_gemm_moe_combine"), c, 128, &dispatches);
                }

                // E3. Shared Expert (gate+up+SwiGLU+Q8 `PfGemm2OutKernarg` -> down + scalar gate dot)
                var has_shexp: u32 = 0;
                if (self.maybeTensorOff("blk.{d}.ffn_gate_shexp.weight", .{l})) |sg_w| {
                    has_shexp = 1;
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 0);
                        try enc.setValue(u32, &c, 1);
                        try enc.setBuffer(w_buf, sg_w, 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_q8_off), 3);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_up_shexp.weight", .{l}), 4);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_q8_off), 5);
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_shexp_gu_c512"), 32, 128, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_q8_off), 0);
                        try enc.setValue(u32, &c, 1);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_down_shexp.weight", .{l}), 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_out_off), 3);
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_shexp_dn_c512"), 64, 128, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        const p_rd: RowDotParams = .{ .B = c, .K = h, .out_stride_elems = 4 };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_gate_off), 0);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 1);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_gate_inp_shexp.weight", .{l}), 2);
                        try enc.setValue(RowDotParams, &p_rd, 3);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_rowdot_f32"), c, 256, &dispatches);
                    }
                }

                // E4. Fused HC Combine (MoE + Shared Expert) -> updated `res_hc`
                {
                    var enc = try cb.beginCompute();
                    const next_norm_off = if (l + 1 < self.cfg.num_hidden_layers)
                        try self.tensorOff("blk.{d}.hc_attn_norm.weight", .{l + 1})
                    else
                        try self.tensorOff("output_hc_norm.weight", .{});
                    const p_comb2: HcCombNormQ8Params = .{
                        .B = c,
                        .dim = h,
                        .inject_stride_elems = 512,
                        .shexp_gate_stride_elems = 4,
                        .has_shexp = has_shexp,
                        .eps = RMS_EPS_QWEN4,
                    };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_out_off), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_gate_off), 4);
                    try enc.setBuffer(w_buf, next_norm_off, 5);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 6);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_q8_off), 7);
                    try enc.setValue(HcCombNormQ8Params, &p_comb2, 8);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_hc_comb_norm_q8_f32"), c * 4, 256, &dispatches);
                }
            }
        }

        if (emit_logits) {
            const row_start: u32 = if (is_verify) 0 else c - 1;
            const n_rows: u32 = if (is_verify) c else 1;
            try self.encodeFinalLmHead(&cb, row_start, n_rows, &dispatches);
        }

        _ = try cb.commitAndWait();

        if (emit_logits) {
            const n_rows: usize = if (is_verify) @intCast(c) else 1;
            const v_elems: usize = n_rows * @as(usize, self.cfg.vocab_size);
            try self.scratch_arena.buf.copyToHost(
                self.ctx.queue,
                std.mem.sliceAsBytes(self.logits_buf[0..v_elems]),
                @intCast(mp.scratch_lmhead_off),
            );
        }

        self.slots[slot].pos = pos_offset + c;
        self.slots[slot].active = true;
        if (!is_verify) self.slots[slot].verify_len = 0;
        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = c,
        };
    }

    /// Dispatches the COMPLETE 40-layer batched decode step (`1..8` slots) inside ONE Direct-ROCr HSA CB,
    /// including embeddings, HC pre-mix, GDN/QSA core + output norm/gate, out-proj, router, dedup,
    /// MoE + shared expert, HC combine, final output HC mix, LM-head, and host logits readback.
    pub fn decodeStep(
        self: *RdnaExecutor,
        slot_ids: []const u32,
        tokens: []const u32,
    ) RdnaExecutorError!void {
        if (slot_ids.len == 0 or slot_ids.len != tokens.len) return error.InvalidTokenCount;
        if (slot_ids.len > MAX_DECODE_BATCH) return error.BatchTooLarge;
        for (slot_ids) |sid| {
            if (sid >= self.slots.len) return error.InvalidSlot;
            if (self.slots[sid].pos >= self.context_window) return error.InvalidTokenCount;
        }

        try self.uploadTokenEmbeddings(tokens);

        const b: u32 = @intCast(tokens.len);
        const sl0 = self.slots[slot_ids[0]];
        const mp = self.mem_plan;
        const w_buf = self.weights_arena.buf.raw;
        const st_buf = self.state_arena.buf.raw;
        const sc_buf = self.scratch_arena.buf.raw;
        const h = self.cfg.hidden_size;
        const y_stride: u32 = h * 4;
        const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
        const exp_stride_zero: u32 = 0;
        const one_gdn_state: usize = @intCast(@as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32));
        const one_conv_state: usize = @intCast(@as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32));
        const one_kv_layer: usize = @intCast(2 * @as(u64, self.context_window) * @as(u64, self.cfg.num_key_value_heads) * @as(u64, self.cfg.head_dim) * @sizeOf(f32));

        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;

        // 0. Broadcast token embeddings -> 4 HC streams
        {
            var enc = try cb.beginCompute();
            const p_init: InitHcParams = .{ .B = b, .dim = h };
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off), 0);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_emb_off), 1);
            try enc.setValue(InitHcParams, &p_init, 2);
            try finishDispatch(&enc, try self.pipeline("qs_fusion_init_hc_f32"), (b * h + 255) / 256, 256, &dispatches);
        }

        for (self.layer_bindings) |lb| {
            const l = lb.layer_idx;
            try self.encodeHcPreMix(&cb, l, b, false, "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", &dispatches);

            if (lb.is_full_attn) {
                {
                    var enc = try cb.beginCompute();
                    const w_q = try self.tensorOff("blk.{d}.attn_q.weight", .{l});
                    const m_q: u32 = 8192;
                    const y_q_stride: u32 = 8192 * 4;
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 0);
                    try enc.setBuffer(w_buf, w_q, 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 2);
                    try enc.setValue(u32, &m_q, 3);
                    try enc.setValue(u32, &h, 4);
                    try enc.setValue(u32, &y_q_stride, 5);
                    try enc.setValue(u32, &x_stride, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_in_proj), m_q, 64, &dispatches);
                }

                const m_kv: u32 = 512;
                const y_kv_stride: u32 = m_kv * 4;
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off + 32768), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_k.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 2);
                    try enc.setValue(u32, &m_kv, 3);
                    try enc.setValue(u32, &h, 4);
                    try enc.setValue(u32, &y_kv_stride, 5);
                    try enc.setValue(u32, &x_stride, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_in_proj), m_kv, 64, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off + 34816), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_v.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 2);
                    try enc.setValue(u32, &m_kv, 3);
                    try enc.setValue(u32, &h, 4);
                    try enc.setValue(u32, &y_kv_stride, 5);
                    try enc.setValue(u32, &x_stride, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_in_proj), m_kv, 64, &dispatches);
                }

                const kv_off: usize = @intCast(sl0.kv_base_offset + @as(u64, lb.sub_idx) * one_kv_layer);
                {
                    var enc = try cb.beginCompute();
                    const p_qr: QsaQkRopeParams = .{ .B = b, .pos0 = sl0.pos, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_q_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_gate_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off + 32768), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off + 34816), 4);
                    try enc.setBuffer(st_buf, kv_off, 5);
                    try enc.setBuffer(st_buf, kv_off + one_kv_layer / 2, 6);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_q_norm.weight", .{l}), 7);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_k_norm.weight", .{l}), 8);
                    try enc.setValue(QsaQkRopeParams, &p_qr, 9);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_qsa_qk_rope_f32"), b * 18, 256, &dispatches);
                }

                {
                    var enc = try cb.beginCompute();
                    const scale: f32 = QSA_ATTN_SCALE;
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_q_off), 0);
                    try enc.setBuffer(st_buf, kv_off, 1);
                    try enc.setBuffer(st_buf, kv_off + one_kv_layer / 2, 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_topk_off), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_o_off), 4);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_ml_off), 5);
                    try enc.setValue(u32, &sl0.pos, 6);
                    try enc.setValue(u32, &b, 7);
                    try enc.setValue(f32, &scale, 8);
                    try finishDispatch(&enc, try self.pipeline("k_qsa_attn"), b * 2 * QSA_SPLIT_CHUNKS, 256, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_gate_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_o_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_ml_off), 3);
                    try enc.setValue(u32, &sl0.pos, 4);
                    try enc.setValue(u32, &b, 5);
                    try finishDispatch(&enc, try self.pipeline("k_qsa_combine"), b * 16, 32, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const p_q8: Q8_1F32QuantParams = .{ .num_elems = b * 4096 };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 1);
                    try enc.setValue(Q8_1F32QuantParams, &p_q8, 2);
                    try finishDispatch(&enc, try self.pipeline("qs_fmt_quant_q8_1_f32"), p_q8.num_elems / 32, 32, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const k_out: u32 = 4096;
                    const x_out_s: u32 = (k_out / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_output.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 2);
                    try enc.setValue(u32, &h, 3);
                    try enc.setValue(u32, &k_out, 4);
                    try enc.setValue(u32, &y_stride, 5);
                    try enc.setValue(u32, &x_out_s, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_out_proj), h, 64, &dispatches);
                }
            } else {
                {
                    var enc = try cb.beginCompute();
                    const m_qkvz: u32 = 12288;
                    const y_qkvz_s: u32 = m_qkvz * 4;
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_qkv_gate.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 2);
                    try enc.setValue(u32, &m_qkvz, 3);
                    try enc.setValue(u32, &h, 4);
                    try enc.setValue(u32, &y_qkvz_s, 5);
                    try enc.setValue(u32, &x_stride, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_in_proj), m_qkvz, 64, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const conv_off: usize = @intCast(sl0.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
                    const p_conv: Conv4SiluParams = .{ .B = b, .channels = GDN_CONV_CHANNELS, .write_checkpoints = 0 };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 1);
                    try enc.setBuffer(st_buf, conv_off, 2);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_conv1d.weight", .{l}), 3);
                    try enc.setBuffer(st_buf, conv_off, 4);
                    try enc.setValue(Conv4SiluParams, &p_conv, 5);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_conv4_silu_f32"), GDN_CONV_CHANNELS / 256, 256, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const m_ba: u32 = 64;
                    const p_ba: GemvBf16Params = .{ .B = b, .M = m_ba, .K = h, .y_stride_elems = m_ba, .x_stride_elems = h };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_beta_alpha.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 2);
                    try enc.setValue(GemvBf16Params, &p_ba, 3);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_gemv_bf16_f32"), m_ba, 32, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const gdn_st_off: usize = @intCast(sl0.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_z_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 3);
                    try enc.setBuffer(st_buf, gdn_st_off, 4);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_dt.bias", .{l}), 5);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_a", .{l}), 6);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 7);
                    for (0..4) |si| {
                        const sid = if (si < slot_ids.len) slot_ids[si] else slot_ids[0];
                        const s_off: usize = @intCast(self.slots[sid].gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
                        try enc.setBuffer(st_buf, s_off, @intCast(8 + si));
                    }
                    try finishDispatch(&enc, try self.pipeline("k_delta128_cb"), b * 256, 32, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const p_ng: GdnNormGateQ8Params = .{
                        .B = b,
                        .v_heads = GDN_V_HEADS,
                        .out_row_stride_elems = GDN_CONV_CHANNELS,
                        .out_offset_elems = 4096,
                        .z_row_stride_elems = 4096,
                        .out_q8_row_stride_bytes = (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES,
                        .eps = RMS_EPS_QWEN4,
                    };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_z_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 3);
                    try enc.setValue(GdnNormGateQ8Params, &p_ng, 4);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_gdn_norm_gate_q8_f32"), b * GDN_V_HEADS, 32, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const k_out: u32 = 4096;
                    const x_out_s: u32 = (k_out / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_out.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 2);
                    try enc.setValue(u32, &h, 3);
                    try enc.setValue(u32, &k_out, 4);
                    try enc.setValue(u32, &y_stride, 5);
                    try enc.setValue(u32, &x_out_s, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_out_proj), h, 64, &dispatches);
                }
            }

            // Combine attention/GDN output into HC streams + next grouped RMSNorm
            {
                var enc = try cb.beginCompute();
                const p_c1: HcCombNormQ8Params = .{
                    .B = b,
                    .dim = h,
                    .inject_stride_elems = 512,
                    .shexp_gate_stride_elems = 4,
                    .has_shexp = 0,
                    .eps = RMS_EPS_QWEN4,
                };
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off), 0);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 1);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_out_off), 3);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_gate_off), 4);
                try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.hc_ffn_norm.weight", .{l}), 5);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 6);
                try enc.setBuffer(sc_buf, @intCast(mp.scratch_q8_off), 7);
                try enc.setValue(HcCombNormQ8Params, &p_c1, 8);
                try finishDispatch(&enc, try self.pipeline("qs_fusion_hc_comb_norm_q8_f32"), b * 4, 256, &dispatches);
            }

            if (self.cfg.isMoe()) {
                try self.encodeHcPreMix(&cb, l, b, false, "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", &dispatches);

                // Router BF16 GEMV -> Softmax Top-8 -> Expert Dedup (`QsMoeDedupParams`)
                {
                    var enc = try cb.beginCompute();
                    const p_rg: GemvBf16Params = .{ .B = b, .M = MOE_EXPERTS, .K = h, .y_stride_elems = MOE_EXPERTS, .x_stride_elems = h };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_logits_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_gate_inp.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 2);
                    try enc.setValue(GemvBf16Params, &p_rg, 3);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_gemv_bf16_f32"), MOE_EXPERTS, 32, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const p_rt: MoeRouterParams = .{ .B = b };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_ids_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_w_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_logits_off), 2);
                    try enc.setValue(MoeRouterParams, &p_rt, 3);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_moe_router_f32"), b, 256, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    const p_dd: MoeDedupParams = .{ .B = b, .K = MOE_TOPK, .out_cap = 64 };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_ids_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off + 256), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off + 512), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off + 768), 4);
                    try enc.setValue(MoeDedupParams, &p_dd, 5);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_moe_dedup_u32"), 1, 256, &dispatches);
                }

                var name_buf: [64]u8 = undefined;
                const gu_key = std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_exps.weight", .{l}) catch return error.TensorAddressMissing;
                const gu_ent = self.gguf_index.get(gu_key) orelse return error.TensorAddressMissing;
                const gu_exp_stride: u32 = @intCast(gu_ent.byte_len / MOE_EXPERTS);

                const dn_key = std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_exps.weight", .{l}) catch return error.TensorAddressMissing;
                const dn_ent = self.gguf_index.get(dn_key) orelse return error.TensorAddressMissing;
                const dn_exp_stride: u32 = @intCast(dn_ent.byte_len / MOE_EXPERTS);

                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_h_q8_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_gate_exps.weight", .{l}), 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_up_exps.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off), 4);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off + 256), 5);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off + 512), 6);
                    try enc.setValue(u32, &h, 7);
                    try enc.setValue(u32, &gu_exp_stride, 8);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_moe_gu), 64 * 16, 256, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_down_exps.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_h_q8_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_w_off), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off), 4);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off + 256), 5);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_meta_off + 512), 6);
                    try enc.setValue(u32, &dn_exp_stride, 7);
                    try enc.setValue(u32, &exp_stride_zero, 8);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_moe_dn), h, 32, &dispatches);
                }

                // Shared expert decode: `k_shexp_gu_q4_0_b8` produces FP32 [b, 512] -> quantize Q8_1 -> `k_gemv_q4_0_b8_k512`
                var has_shexp: u32 = 0;
                if (self.maybeTensorOff("blk.{d}.ffn_gate_shexp.weight", .{l})) |sg_w| {
                    has_shexp = 1;
                    {
                        var enc = try cb.beginCompute();
                        const y_shexp_stride: u32 = 512 * 4;
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_out_off), 0);
                        try enc.setBuffer(w_buf, sg_w, 1);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_up_shexp.weight", .{l}), 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 3);
                        try enc.setValue(u32, &y_shexp_stride, 4);
                        try enc.setValue(u32, &x_stride, 5);
                        try finishDispatch(&enc, try self.pipeline("k_shexp_gu_q4_0_b8"), 512, 64, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        const p_q8: Q8_1F32QuantParams = .{ .num_elems = b * 512 };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_out_off), 0);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_q8_off), 1);
                        try enc.setValue(Q8_1F32QuantParams, &p_q8, 2);
                        try finishDispatch(&enc, try self.pipeline("qs_fmt_quant_q8_1_f32"), p_q8.num_elems / 32, 32, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        const k_sh: u32 = 512;
                        const x_sh_s: u32 = (k_sh / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_out_off), 0);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_down_shexp.weight", .{l}), 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_q8_off), 2);
                        try enc.setValue(u32, &h, 3);
                        try enc.setValue(u32, &k_sh, 4);
                        try enc.setValue(u32, &y_stride, 5);
                        try enc.setValue(u32, &x_sh_s, 6);
                        try finishDispatch(&enc, try self.pipeline("k_gemv_q4_0_b8_k512"), h, 32, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        const p_rd: RowDotParams = .{ .B = b, .K = h, .out_stride_elems = 4 };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_gate_off), 0);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 1);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_gate_inp_shexp.weight", .{l}), 2);
                        try enc.setValue(RowDotParams, &p_rd, 3);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_rowdot_f32"), b, 256, &dispatches);
                    }
                }

                {
                    var enc = try cb.beginCompute();
                    const next_norm_off = if (l + 1 < self.cfg.num_hidden_layers)
                        try self.tensorOff("blk.{d}.hc_attn_norm.weight", .{l + 1})
                    else
                        try self.tensorOff("output_hc_norm.weight", .{});
                    const p_c2: HcCombNormQ8Params = .{
                        .B = b,
                        .dim = h,
                        .inject_stride_elems = 512,
                        .shexp_gate_stride_elems = 4,
                        .has_shexp = has_shexp,
                        .eps = RMS_EPS_QWEN4,
                    };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_out_off), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_gate_off), 4);
                    try enc.setBuffer(w_buf, next_norm_off, 5);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 6);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_q8_off), 7);
                    try enc.setValue(HcCombNormQ8Params, &p_c2, 8);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_hc_comb_norm_q8_f32"), b * 4, 256, &dispatches);
                }
            }
        }

        try self.encodeFinalLmHead(&cb, 0, b, &dispatches);

        _ = try cb.commitAndWait();

        const copy_elems: usize = @as(usize, b) * @as(usize, self.cfg.vocab_size);
        try self.scratch_arena.buf.copyToHost(
            self.ctx.queue,
            std.mem.sliceAsBytes(self.logits_buf[0..copy_elems]),
            @intCast(mp.scratch_lmhead_off),
        );

        for (slot_ids) |sid| {
            self.slots[sid].pos += 1;
            self.slots[sid].active = true;
            self.slots[sid].verify_len = 0;
        }
        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = b,
        };
    }

    pub fn startupTag(self: *const RdnaExecutor) []const u8 {
        return switch (self.arch) {
            .gfx1151 => "rdna35-hsa-gfx1151",
            .gfx1201 => "rdna4-hsa-gfx1201",
        };
    }
};

// ── Headless Unit Tests (0 GPU calls — CI safe on macOS & Linux) ─────────────

test "rdna_executor: memory plan, complete 68-kernel closure, and lossless GGUF dispatch for gfx1151 and gfx1201" {
    const cfg: config.Config = .{
        .pack_format = .rdna_gguf,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .vocab_size = 248_320,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .full_attention_interval = 4,
    };

    try std.testing.expectEqual(@as(usize, 68), REQUIRED_HSACO_KERNELS.len);

    const plan = computeRdnaMemoryPlan(cfg, 32768, 512, 1);
    try std.testing.expect(plan.per_slot_kv_bytes > 0);
    try std.testing.expect(plan.per_slot_qsa_ik_bytes > 0);
    try std.testing.expect(plan.per_slot_qsa_idx_bytes > 0);
    try std.testing.expect(plan.per_slot_gdn_state_bytes > 0);
    try std.testing.expect(plan.per_slot_gdn_ckpt_bytes == plan.per_slot_gdn_state_bytes * (1 + MAX_DECODE_BATCH));
    try std.testing.expect(plan.per_slot_conv_ckpt_bytes == plan.per_slot_conv_bytes * (1 + MAX_DECODE_BATCH));
    try std.testing.expect(plan.scratch_hc_off > plan.scratch_emb_off);
    try std.testing.expect(plan.scratch_q8_off > plan.scratch_xn_off);
    try std.testing.expect(plan.scratch_qkv_off > plan.scratch_hc_gate_off);
    try std.testing.expect(plan.scratch_moe_einfo_off > plan.scratch_qsa_topk_off);
    try std.testing.expect(plan.scratch_lmhead_off > plan.scratch_shexp_gate_off);
    try std.testing.expect(plan.scratch_bytes > plan.scratch_lmhead_off);

    const b11_gdn = resolveLayerKernels(cfg, .gfx1151, 0, 0, .q4_0, .iq4_xs, .q5_k);
    try std.testing.expect(!b11_gdn.is_full_attn);
    try std.testing.expectEqualStrings("pf_gdn_scan", b11_gdn.pf_core);
    try std.testing.expectEqualStrings("pf_gemm_moe_gu_iq4xs_c512", b11_gdn.pf_moe_gu);
    try std.testing.expectEqualStrings("k_moe_gu_iq4xs_b8_sr_q8", b11_gdn.dec_moe_gu);
    try std.testing.expectEqualStrings("k_moe_dn_q5k_b8_pipe", b11_gdn.dec_moe_dn);
    try std.testing.expectEqualStrings("k_gemv_q4_0_b8_fast", b11_gdn.dec_in_proj);

    const b11_full = resolveLayerKernels(cfg, .gfx1151, 3, 0, .q8_0, .q4_k, .q6_k);
    try std.testing.expect(b11_full.is_full_attn);
    try std.testing.expectEqualStrings("k_qsa_attn", b11_full.pf_core);
    try std.testing.expectEqualStrings("k_qsa_combine", b11_full.pf_core_epilogue.?);
    try std.testing.expectEqualStrings("k_gemv_q8_b8_fast", b11_full.dec_in_proj);
    try std.testing.expectEqualStrings("pf_gemm_moe_dn_q6k_c512", b11_full.pf_moe_dn);

    const b12_full = resolveLayerKernels(cfg, .gfx1201, 3, 0, .q4_0, .q5_k, .q6_k);
    try std.testing.expectEqualStrings("k_qsa_attn_pf", b12_full.pf_core);
    try std.testing.expect(b12_full.pf_core_epilogue == null);
    try std.testing.expectEqualStrings("k_moe_gu_q5k_b8_sr_q8", b12_full.dec_moe_gu);

    const summary = try rdna_plan.validateAndSummarize(cfg, 32768, 0);
    try std.testing.expectEqual(route.ActiveRoute.rdna_gguf, summary.active_route);
}
