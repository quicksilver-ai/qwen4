// SPDX-License-Identifier: Apache-2.0
//! Direct-ROCr HSA Single-CommandBuffer (`cmd_bufs == 1`, `rt_jit == 0`)
//! Complete End-to-End AMD RDNA GPU Executor for `quicksilver-ai/qwen4` (`routes/rdna`, quicksilver-ai/qwen4#9).
//!
//! Targets:
//!   - AMD RDNA 3.5 Strix Halo (`gfx1151`, unified-memory zero-copy path)
//!   - AMD RDNA 4 R9700 (`gfx1201`, discrete GDDR6 staging path; build-and-inspect until hardware)
//!
//! Architecture invariants (matching `ROCm/plasm` kernel-for-kernel, zero shortcuts):
//!   - Direct ROCr HSA + AQL + AOT HSACO only (zero `libamdhip64`, zero Vulkan, zero runtime JIT).
//!   - Lossless native GGUF weights via `shared/gguf_weights.zig` and single-owner fail-closed
//!     `(TensorRole, WeightFormat)` -> kernel binding in `routes/rdna/plan.zig`.
//!   - Full 40-layer forward pass inside ONE active CommandBuffer per step:
//!       * Exact `PREFILL_MATMUL_SPECS` `grid_wg` for every prefill GEMM (`E1`)
//!       * `pf_gemm_moe_combine` `wg_x = 256` (`E2`) and `einfo + {0x800, 0x1000, 0x3000}` tile lists (`E3`)
//!       * Non-overlapping QSA Q/K/V scratch regions (`E4`)
//!       * GDN `[c][12288]` QKVZ strided per-token `conv4_silu` + `z_in = qkv_off + 32768`, `z_row_stride = 12288` (`E5`)
//!       * Interleaved `[c][640]` indexer layout (`y1 = iqk_off + 2048`) (`E6`)
//!       * Complete PLE across prefill (`<=8` micro-chunks), checkpointed verify + `rewindSlot`, and decode (`E7`)
//!       * Multi-slot decode (`1..4` slots matching `k_delta128_cb`) with per-slot `B=1` stateful isolation (`E8`)
//!       * Full decode QSA indexer GEMV + per-slot `iprep`/`pool`/`score`/`topk` (`E9`)
//!       * Consistent Q8_0 `ssm_beta_alpha.weight` in both prefill and decode (`E10`)
//!       * Fail-closed role-format binding & `rewindSlot` outside verify window (`E11`, `N1`, `N2`)

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const op_contract = qs.op_contract;

const config = @import("config.zig");
const route = @import("route.zig");
const route_types = @import("routes/types.zig");
const fallback_guard = @import("shared/fallback_guard.zig");
const gguf = @import("shared/gguf_weights.zig");
const gpu_device = @import("shared/gpu_device.zig");
const pack_fs = @import("shared/pack_fs.zig");
const rdna_plan = @import("routes/rdna/plan.zig");
const forward_dataflow = @import("routes/forward_dataflow.zig");
pub const PromptLogitsSink = forward_dataflow.PromptLogitsSink;
pub const rdna_contracts = @import("rdna_contracts.zig");

pub const MAX_PREFILL_CHUNK: u32 = rdna_plan.MAX_PREFILL_CHUNK;
pub const MAX_DECODE_BATCH: u32 = rdna_plan.MAX_DECODE_BATCH; // verify chain capacity (`k_delta128_b8_fast`)
pub const MAX_CB_DECODE_SLOTS: u32 = 4; // independent continuous-batching slots (`k_delta128_cb` `s_slot[4]`)
pub const MAX_DFLASH2_DRAFT: u32 = 7;
pub const QSA_POOL_STRIDE: u32 = rdna_plan.QSA_POOL_STRIDE;
pub const QSA_KEEP_BLOCKS: u32 = 512;
pub const QSA_SPLIT_CHUNKS: u32 = 33;
pub const GDN_V_HEADS: u32 = rdna_plan.GDN_V_HEADS;
pub const GDN_HEAD_DIM: u32 = rdna_plan.GDN_HEAD_DIM;
pub const GDN_CONV_HISTORY: u32 = rdna_plan.GDN_CONV_HISTORY;
pub const GDN_CONV_CHANNELS: u32 = rdna_plan.GDN_CONV_CHANNELS;
pub const GDN_QKVZ_ROW_ELEMS: u32 = 12288; // [8192 QKV | 4096 Z]
pub const GDN_QKVZ_ROW_BYTES: u64 = GDN_QKVZ_ROW_ELEMS * @sizeOf(f32); // 49,152 B
pub const GDN_Z_OFFSET_BYTES: u64 = GDN_CONV_CHANNELS * @sizeOf(f32); // 32,768 B
pub const PLE_CONV_HISTORY: u32 = rdna_plan.PLE_CONV_HISTORY;
pub const PLE_CONV_MAX_B: u32 = 8; // `qs_fusion_ple_conv_add_f32` hard contract `1 <= B <= 8`
pub const MOE_EXPERTS: u32 = rdna_plan.SUPPORTED_MOE_EXPERTS;
pub const MOE_TOPK: u32 = rdna_plan.SUPPORTED_MOE_TOPK;
pub const EINFO_BYTES: u64 = rdna_plan.EINFO_BYTES;
/// Exact `einfo` sub-region offsets read by `pf_gemm_moe_{gu,dn}_*_c512` (`E3`).
pub const EINFO_TILE_COUNTS_OFF: u64 = 0x800; // `tile_counts[0]` at +0x800, `tile_counts[1]` at +0x804
pub const EINFO_TILES_16_OFF: u64 = 0x1000;
pub const EINFO_TILES_32_OFF: u64 = 0x3000;
/// Exact interleaved QSA indexer row layout (`ldy_elems = 640`, `2560 B/row`; `E6`).
pub const INDEXER_ROW_ELEMS: u32 = 640;
pub const INDEXER_K_BYTE_OFF: u64 = 512 * @sizeOf(f32); // +2048 B inside each [640] row
pub const Q8_1_BLOCK_ELEMS: u32 = 32;
pub const Q8_1_BLOCK_BYTES: u32 = 40;
pub const DFLASH2_WINDOW: u32 = rdna_plan.DFLASH2_WINDOW;
pub const DFLASH2_KV_HEADS: u32 = rdna_plan.DFLASH2_KV_HEADS;
pub const DFLASH2_HEAD_DIM: u32 = rdna_plan.DFLASH2_HEAD_DIM;
pub const DFLASH2_TAPS: u32 = rdna_plan.DFLASH2_TAPS;
pub const ROPE_THETA_QWEN4: f32 = 10_000_000.0;
pub const RMS_EPS_QWEN4: f32 = 1e-6;
pub const QSA_ATTN_SCALE: f32 = 0.0625; // 1 / sqrt(256)

/// Exact `grid_wg` values from `quicksilver/packages/groups/rdna_matmul/root.zig::PREFILL_MATMUL_SPECS` (`E1`)
/// and `pf_gemm_moe_combine` workgroup size (`E2`).
pub const PrefillLaunchSpec = struct {
    pub const hc_dn_grid: u32 = 80;
    pub const hc_up_grid: u32 = 2048;
    pub const qsa_in_grid: u32 = 1152;
    pub const indexer_grid: u32 = 160;
    pub const out_grid: u32 = 256;
    pub const gdn_in_grid: u32 = 1536;
    pub const gdn_ba_grid: u32 = 16;
    pub const ple_grid: u32 = 2560;
    pub const router_grid: u32 = 64;
    pub const shexp_gu_grid: u32 = 128;
    pub const shexp_dn_grid: u32 = 256;
    pub const gemm_wg: u32 = 128;
    pub const moe_combine_wg: u32 = 256; // 256 threads x 8 floats = 2048 hidden dims (`E2`)
};

pub const RdnaExecutorError = qs.Error || gguf.ParseError || route_types.ValidationError || error{
    RdnaHsaUnavailable,
    UnsupportedTargetChip,
    InvalidRoute,
    InvalidSlot,
    InvalidTokenCount,
    BatchTooLarge,
    RewindOutOfVerifyWindow,
    HsacoBundleMissing,
    HsacoBundleReadFailed,
    KernelSymbolMissing,
    TensorAddressMissing,
    NonFiniteLogits,
    PromptLogitsSinkFailed,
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

// ── Single-owner generated ABI param structs from `quickgroup_fusion` ───────
const InitHcParams = fusion.rdna_qwen4_aux_ref.InitHcParams;
const HcNormQ8Params = fusion.rdna_qwen4_aux_ref.HcNormQ8Params;
const HcPreMixQ8Params = fusion.rdna_qwen4_aux_ref.HcPreMixQ8Params;
const ScaleSiluQ8Params = fusion.rdna_qwen4_aux_ref.ScaleSiluQ8Params;
const Conv4SiluParams = fusion.rdna_qwen4_aux_ref.Conv4SiluParams;
const GdnNormGateQ8Params = fusion.rdna_decode_ops_ref.GdnNormGateQ8Params;
const PleGateParams = fusion.rdna_qwen4_aux_ref.PleGateParams;
const PleConvAddParams = fusion.rdna_decode_ops_ref.PleConvAddParams;
const QsaQkRopeParams = fusion.rdna_qwen4_aux_ref.QsaQkRopeParams;
const QsaIprepParams = fusion.rdna_qwen4_aux_ref.QsaIprepParams;
const QsaPoolF16Params = fusion.rdna_qwen4_aux_ref.QsaPoolF16Params;
const MoeRouterParams = fusion.rdna_qwen4_aux_ref.MoeRouterParams;
const MoeGroupParams = fusion.rdna_routing_ref.MoeGroupParams;
const MoeDedupParams = fusion.rdna_routing_ref.MoeDedupParams;
const RowDotParams = fusion.rdna_qwen4_aux_ref.RowDotParams;
const GemvBf16Params = fusion.rdna_qwen4_aux_ref.GemvBf16Params;
const HcCombNormQ8Params = fusion.rdna_decode_ops_ref.HcCombNormQ8Params;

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
    per_slot_ple_ckpt_bytes: u64,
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
    // GDN scratch (`[c][12288]` QKVZ and `[c][8192]` post-conv QKV)
    scratch_qkv_off: u64,
    scratch_qkv_conv_off: u64,
    scratch_ba_off: u64,
    scratch_mix_q8_off: u64,
    scratch_block_out_off: u64,
    // Non-overlapping QSA Q/K/V projection scratch (`E4`)
    scratch_qsa_qfull_off: u64,
    scratch_qsa_k_off: u64,
    scratch_qsa_v_off: u64,
    scratch_qsa_q_off: u64,
    scratch_qsa_gate_off: u64,
    scratch_qsa_iqk_off: u64,
    scratch_qsa_iq_off: u64,
    scratch_qsa_scores_off: u64,
    scratch_qsa_topk_off: u64,
    scratch_qsa_part_o_off: u64,
    scratch_qsa_part_ml_off: u64,
    // Non-overlapping PLE scratch (`scratch_ple_emb_off` -> `pf_gemm_bf16_ple_c512` -> `key`, `val`)
    scratch_ple_emb_off: u64,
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

    /// Ordered start offsets of all 40 disjoint scratch regions plus the sentinel `scratch_bytes`.
    pub fn scratchRegionBoundaries(self: RdnaMemoryPlan) [41]u64 {
        return .{
            self.scratch_emb_off,
            self.scratch_hc_off,
            self.scratch_xn_off,
            self.scratch_q8_off,
            self.scratch_cur_off,
            self.scratch_cur_q8_off,
            self.scratch_hc_lo_off,
            self.scratch_hc_lo_q8_off,
            self.scratch_hc_gate_off,
            self.scratch_qkv_off,
            self.scratch_qkv_conv_off,
            self.scratch_ba_off,
            self.scratch_mix_q8_off,
            self.scratch_block_out_off,
            self.scratch_qsa_qfull_off,
            self.scratch_qsa_k_off,
            self.scratch_qsa_v_off,
            self.scratch_qsa_q_off,
            self.scratch_qsa_gate_off,
            self.scratch_qsa_iqk_off,
            self.scratch_qsa_iq_off,
            self.scratch_qsa_scores_off,
            self.scratch_qsa_topk_off,
            self.scratch_qsa_part_o_off,
            self.scratch_qsa_part_ml_off,
            self.scratch_ple_emb_off,
            self.scratch_ple_val_off,
            self.scratch_ple_key_off,
            self.scratch_ple_gated_off,
            self.scratch_moe_logits_off,
            self.scratch_moe_ids_off,
            self.scratch_moe_w_off,
            self.scratch_moe_einfo_off,
            self.scratch_moe_h_q8_off,
            self.scratch_moe_ypair_off,
            self.scratch_moe_meta_off,
            self.scratch_shexp_q8_off,
            self.scratch_shexp_out_off,
            self.scratch_shexp_gate_off,
            self.scratch_lmhead_off,
            self.scratch_bytes,
        };
    }

    /// Exact remaining byte length of the single scratch region containing `off` (#108).
    /// Returns 0 if `off` is outside `[0, scratch_bytes)` so validation fails closed.
    pub fn scratchRegionRemaining(self: RdnaMemoryPlan, off: u64) u64 {
        const starts = self.scratchRegionBoundaries();
        for (0..starts.len - 1) |i| {
            if (off >= starts[i] and off < starts[i + 1]) {
                return starts[i + 1] - off;
            }
        }
        return 0;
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
    const head_dim: u64 = @max(cfg.head_dim, 128);
    const n_blocks = (ctx + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;

    const slot = rdna_plan.computeRdnaSlotLayout(cfg, context_window);
    const per_slot_kv = slot.kv_bytes;
    const per_slot_qsa_ik = slot.qsa_ik_bytes;
    const per_slot_qsa_idx = slot.qsa_idx_bytes;
    const per_slot_gdn_state = slot.gdn_state_bytes;
    const per_slot_gdn_ckpt = slot.gdn_ckpt_bytes;
    const per_slot_conv = slot.conv_bytes;
    const per_slot_conv_ckpt = slot.conv_ckpt_bytes;
    const per_slot_ple = slot.ple_bytes;
    const per_slot_ple_ckpt = slot.ple_ckpt_bytes;
    const per_slot_df = slot.dflash2_bytes;
    const per_slot_total = slot.total_bytes;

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
    cur = alignUp(cur + padded_chunk * GDN_QKVZ_ROW_BYTES, 4096);
    // Single-owner contract reach sizing for `qkv_conv` (`pf_gdn_scan` ceil16 rows, #108).
    const qkv_conv_off = cur;
    cur = alignUp(cur + (rdna_contracts.pfGdnScanQkvConvReachBytes(padded_chunk) catch unreachable), 4096);
    const ba_off = cur;
    cur = alignUp(cur + padded_chunk * 256, 4096);
    const mix_q8_off = cur;
    cur = alignUp(cur + padded_chunk * (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const block_out_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
    // Separate non-overlapping QSA Q/K/V scratch (`E4`):
    const qsa_qfull_off = cur;
    cur = alignUp(cur + padded_chunk * 8192 * @sizeOf(f32), 4096);
    const qsa_k_off = cur;
    cur = alignUp(cur + padded_chunk * 512 * @sizeOf(f32), 4096);
    const qsa_v_off = cur;
    cur = alignUp(cur + padded_chunk * 512 * @sizeOf(f32), 4096);
    const qsa_q_off = cur;
    cur = alignUp(cur + padded_chunk * 16 * 256 * @sizeOf(f32), 4096);
    const qsa_gate_off = cur;
    cur = alignUp(cur + padded_chunk * 16 * 256 * @sizeOf(f32), 4096);
    const qsa_iqk_off = cur;
    cur = alignUp(cur + padded_chunk * INDEXER_ROW_ELEMS * @sizeOf(f32), 4096);
    const qsa_iq_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * 128 * @sizeOf(f32), 4096);
    // Single-owner contract reach sizing for `qsa_scores` and `qsa_part_ml` (#108).
    const qsa_scores_stride = rdna_contracts.qsaScoresRowStride(n_blocks);
    const qsa_scores_off = cur;
    cur = alignUp(cur + (rdna_contracts.qsaTopkScoresReachBytes(padded_chunk, qsa_scores_stride, qsa_scores_stride) catch unreachable), 4096);
    const qsa_topk_off = cur;
    cur = alignUp(cur + padded_chunk * 1024 * @sizeOf(u32), 4096);
    const qsa_part_o_off = cur;
    cur = alignUp(cur + padded_chunk * 16 * QSA_SPLIT_CHUNKS * head_dim * @sizeOf(f32), 4096);
    const qsa_part_ml_off = cur;
    cur = alignUp(cur + (rdna_contracts.qsaCombinePartMlReachBytes(padded_chunk) catch unreachable), 4096);
    const ple_emb_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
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
    cur = alignUp(cur + padded_chunk * MOE_TOPK * 16 + 4096, 4096);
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
        .per_slot_ple_ckpt_bytes = per_slot_ple_ckpt,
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
        .scratch_ba_off = ba_off,
        .scratch_mix_q8_off = mix_q8_off,
        .scratch_block_out_off = block_out_off,
        .scratch_qsa_qfull_off = qsa_qfull_off,
        .scratch_qsa_k_off = qsa_k_off,
        .scratch_qsa_v_off = qsa_v_off,
        .scratch_qsa_q_off = qsa_q_off,
        .scratch_qsa_gate_off = qsa_gate_off,
        .scratch_qsa_iqk_off = qsa_iqk_off,
        .scratch_qsa_iq_off = qsa_iq_off,
        .scratch_qsa_scores_off = qsa_scores_off,
        .scratch_qsa_topk_off = qsa_topk_off,
        .scratch_qsa_part_o_off = qsa_part_o_off,
        .scratch_qsa_part_ml_off = qsa_part_ml_off,
        .scratch_ple_emb_off = ple_emb_off,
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

/// Complete per-layer native RDNA HSACO kernel selection derived fail-closed from actual
/// GGUF tensor types via `routes/rdna/plan.zig::resolveRoleKernel` (`E11`, `X3`).
pub const LayerTensorTypes = struct {
    hc_attn_dn: gguf.GgmlType = .q8_0,
    hc_attn_up: gguf.GgmlType = .q8_0,
    hc_ffn_dn: gguf.GgmlType = .q8_0,
    hc_ffn_up: gguf.GgmlType = .q8_0,
    in_proj: gguf.GgmlType = .q4_0,
    out_proj: gguf.GgmlType = .q4_0,
    gdn_ba: gguf.GgmlType = .q8_0,
    indexer: gguf.GgmlType = .bf16,
    ple: gguf.GgmlType = .bf16,
    router: gguf.GgmlType = .bf16,
    moe_gu: gguf.GgmlType = .q4_k,
    moe_dn: gguf.GgmlType = .q5_k,
    shexp_gu: gguf.GgmlType = .q4_0,
    shexp_dn: gguf.GgmlType = .q4_0,
};

pub const LayerKernelBinding = struct {
    layer_idx: u32,
    is_full_attn: bool,
    is_ple: bool,
    sub_idx: u32,
    ple_idx: u32,
    pf_hc_attn_dn: [:0]const u8,
    dec_hc_attn_dn: [:0]const u8,
    pf_hc_attn_up: [:0]const u8,
    dec_hc_attn_up: [:0]const u8,
    pf_hc_ffn_dn: [:0]const u8,
    dec_hc_ffn_dn: [:0]const u8,
    pf_hc_ffn_up: [:0]const u8,
    dec_hc_ffn_up: [:0]const u8,
    pf_in_proj: [:0]const u8,
    pf_core: [:0]const u8,
    pf_core_epilogue: ?[:0]const u8,
    pf_out_proj: [:0]const u8,
    pf_gdn_ba: [:0]const u8,
    pf_indexer: [:0]const u8,
    dec_indexer: [:0]const u8,
    pf_ple: [:0]const u8,
    dec_ple: [:0]const u8,
    pf_router: [:0]const u8,
    dec_router: [:0]const u8,
    pf_moe_gu: [:0]const u8,
    pf_moe_gu_tiles: rdna_plan.MoeTileList,
    pf_moe_dn: [:0]const u8,
    pf_moe_dn_tiles: rdna_plan.MoeTileList,
    pf_shexp_gu: [:0]const u8,
    dec_shexp_gu: [:0]const u8,
    pf_shexp_dn: [:0]const u8,
    dec_shexp_dn: [:0]const u8,
    dec_in_proj: [:0]const u8,
    dec_core: [:0]const u8,
    dec_out_proj: [:0]const u8,
    dec_gdn_ba: [:0]const u8,
    dec_moe_gu: [:0]const u8,
    dec_moe_dn: [:0]const u8,
};

pub const FinalKernelBinding = struct {
    dec_hc_dn: [:0]const u8,
    dec_hc_up: [:0]const u8,
    dec_lm_head: [:0]const u8,
};

fn resolveRoleChecked(role: rdna_plan.TensorRole, gt: gguf.GgmlType) RdnaExecutorError!rdna_plan.RoleKernelPair {
    const wf = gt.toRdnaWeightFormat() orelse return error.UnsupportedGgmlType;
    return rdna_plan.resolveRoleKernel(role, wf) orelse error.UnsupportedGgmlType;
}

pub fn resolveFinalKernels(
    hc_dn_type: gguf.GgmlType,
    hc_up_type: gguf.GgmlType,
    lm_head_type: gguf.GgmlType,
) RdnaExecutorError!FinalKernelBinding {
    const hc_dn = try resolveRoleChecked(.hc_dn, hc_dn_type);
    const hc_up = try resolveRoleChecked(.hc_up, hc_up_type);
    const lm = try resolveRoleChecked(.lm_head, lm_head_type);
    return .{
        .dec_hc_dn = hc_dn.decode,
        .dec_hc_up = hc_up.decode,
        .dec_lm_head = lm.decode,
    };
}

pub fn resolveLayerKernels(
    cfg: config.Config,
    arch: RdnaArch,
    layer_idx: u32,
    sub_idx: u32,
    t: LayerTensorTypes,
) RdnaExecutorError!LayerKernelBinding {
    const is_full = cfg.isFullAttnLayer(layer_idx);
    const is_ple = cfg.isPleLayer(layer_idx);

    const hc_attn_dn = try resolveRoleChecked(.hc_dn, t.hc_attn_dn);
    const hc_attn_up = try resolveRoleChecked(.hc_up, t.hc_attn_up);
    const hc_ffn_dn = try resolveRoleChecked(.hc_dn, t.hc_ffn_dn);
    const hc_ffn_up = try resolveRoleChecked(.hc_up, t.hc_ffn_up);
    const in_pair = try resolveRoleChecked(if (is_full) .qsa_q else .gdn_in, t.in_proj);
    const out_pair = try resolveRoleChecked(if (is_full) .qsa_out else .gdn_out, t.out_proj);
    const ba_pair = if (is_full)
        try resolveRoleChecked(.gdn_ba, .q8_0)
    else
        try resolveRoleChecked(.gdn_ba, t.gdn_ba);
    const idx_pair = try resolveRoleChecked(.indexer_q, t.indexer);
    const ple_pair = try resolveRoleChecked(.ple_key, t.ple);
    const router_pair = try resolveRoleChecked(.router, t.router);
    const gu_pair = try resolveRoleChecked(.moe_gu, t.moe_gu);
    const dn_pair = try resolveRoleChecked(.moe_dn, t.moe_dn);
    if (gu_pair.pf_moe_tile_list == .none or dn_pair.pf_moe_tile_list == .none) {
        return error.UnsupportedGgmlType;
    }
    const sh_gu_pair = try resolveRoleChecked(.shexp_gu, t.shexp_gu);
    const sh_dn_pair = try resolveRoleChecked(.shexp_dn, t.shexp_dn);

    return .{
        .layer_idx = layer_idx,
        .is_full_attn = is_full,
        .is_ple = is_ple,
        .sub_idx = sub_idx,
        .ple_idx = if (is_ple) layer_idx else 0,
        .pf_hc_attn_dn = hc_attn_dn.prefill,
        .dec_hc_attn_dn = hc_attn_dn.decode,
        .pf_hc_attn_up = hc_attn_up.prefill,
        .dec_hc_attn_up = hc_attn_up.decode,
        .pf_hc_ffn_dn = hc_ffn_dn.prefill,
        .dec_hc_ffn_dn = hc_ffn_dn.decode,
        .pf_hc_ffn_up = hc_ffn_up.prefill,
        .dec_hc_ffn_up = hc_ffn_up.decode,
        .pf_in_proj = in_pair.prefill,
        .pf_core = if (is_full)
            (if (arch.usesSinglePassQsaPrefill()) "k_qsa_attn_pf" else "k_qsa_attn")
        else
            "pf_gdn_scan",
        .pf_core_epilogue = if (is_full and !arch.usesSinglePassQsaPrefill()) "k_qsa_combine" else null,
        .pf_out_proj = out_pair.prefill,
        .pf_gdn_ba = ba_pair.prefill,
        .pf_indexer = idx_pair.prefill,
        .dec_indexer = idx_pair.decode,
        .pf_ple = ple_pair.prefill,
        .dec_ple = ple_pair.decode,
        .pf_router = router_pair.prefill,
        .dec_router = router_pair.decode,
        .pf_moe_gu = gu_pair.prefill,
        .pf_moe_gu_tiles = gu_pair.pf_moe_tile_list,
        .pf_moe_dn = dn_pair.prefill,
        .pf_moe_dn_tiles = dn_pair.pf_moe_tile_list,
        .pf_shexp_gu = sh_gu_pair.prefill,
        .dec_shexp_gu = sh_gu_pair.decode,
        .pf_shexp_dn = sh_dn_pair.prefill,
        .dec_shexp_dn = sh_dn_pair.decode,
        .dec_in_proj = in_pair.decode,
        .dec_core = if (is_full) "k_qsa_attn" else "k_delta128_cb",
        .dec_out_proj = out_pair.decode,
        .dec_gdn_ba = ba_pair.decode,
        .dec_moe_gu = gu_pair.decode,
        .dec_moe_dn = dn_pair.decode,
    };
}

/// Fail-closed concurrency check (`X1`): `decodeStep` handles `1..MAX_DECODE_BATCH` (8) active
/// slots (`k_delta128_cb` dispatches in groups of 4, all b8 GEMVs handle 8); open refuses > 8.
pub fn validateConcurrency(max_concurrent: u32) RdnaExecutorError!u32 {
    if (max_concurrent > MAX_DECODE_BATCH) return error.BatchTooLarge;
    return @max(max_concurrent, 1);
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
    ple_ckpt_base_offset: u64 = 0,
    dflash2_ring_offset: u64 = 0,
};

/// Pure headless geometry helpers shared between live HSA dispatch and CPU unit tests so
/// every grid, workgroup, buffer offset, stride, and micro-chunk plan is tested directly.
pub const DispatchGeometry = struct {
    /// Micro-chunk count for `qs_fusion_ple_conv_add_f32` (`1 <= sub_b <= 8`, `E7`).
    pub fn pleChunkCount(c: u32) u32 {
        return (c + PLE_CONV_MAX_B - 1) / PLE_CONV_MAX_B;
    }

    /// Byte offsets for QSA Q/K/V scratch regions for `c` tokens (`E4` non-overlap check).
    pub fn qsaScratchRanges(mp: RdnaMemoryPlan, c: u32) struct {
        q_start: u64,
        q_end: u64,
        k_start: u64,
        k_end: u64,
        v_start: u64,
        v_end: u64,
    } {
        const cu: u64 = c;
        return .{
            .q_start = mp.scratch_qsa_qfull_off,
            .q_end = mp.scratch_qsa_qfull_off + cu * 8192 * @sizeOf(f32),
            .k_start = mp.scratch_qsa_k_off,
            .k_end = mp.scratch_qsa_k_off + cu * 512 * @sizeOf(f32),
            .v_start = mp.scratch_qsa_v_off,
            .v_end = mp.scratch_qsa_v_off + cu * 512 * @sizeOf(f32),
        };
    }

    /// Byte offsets for `qs_fusion_pf_gemm_moe_group_u32` tile lists inside `einfo` (`E3`).
    pub fn moeTileListOffsets(mp: RdnaMemoryPlan) struct {
        tile_counts: u64,
        tiles_16: u64,
        tiles_32: u64,
    } {
        return .{
            .tile_counts = mp.scratch_moe_einfo_off + EINFO_TILE_COUNTS_OFF,
            .tiles_16 = mp.scratch_moe_einfo_off + EINFO_TILES_16_OFF,
            .tiles_32 = mp.scratch_moe_einfo_off + EINFO_TILES_32_OFF,
        };
    }

    /// Byte offsets for interleaved `[c][640]` QSA indexer Q (`+0`) and K (`+2048`) outputs (`E6`).
    pub fn indexerOutputOffsets(mp: RdnaMemoryPlan) struct { q_off: u64, k_off: u64, row_bytes: u64 } {
        return .{
            .q_off = mp.scratch_qsa_iqk_off,
            .k_off = mp.scratch_qsa_iqk_off + INDEXER_K_BYTE_OFF,
            .row_bytes = INDEXER_ROW_ELEMS * @sizeOf(f32),
        };
    }

    /// Per-token GDN conv4 input (`[c][12288]`) & output (`[c][8192]`) byte offsets and Z gate pointer (`E5`).
    pub fn gdnTokenOffsets(mp: RdnaMemoryPlan, t: u32) struct { qkv_in: u64, qkv_conv_out: u64, z_base: u64, z_stride_elems: u32 } {
        return .{
            .qkv_in = mp.scratch_qkv_off + @as(u64, t) * GDN_QKVZ_ROW_BYTES,
            .qkv_conv_out = mp.scratch_qkv_conv_off + @as(u64, t) * GDN_CONV_CHANNELS * @sizeOf(f32),
            .z_base = mp.scratch_qkv_off + GDN_Z_OFFSET_BYTES,
            .z_stride_elems = GDN_QKVZ_ROW_ELEMS,
        };
    }

    /// Exact safe upper-bound tile count for `c * MOE_TOPK` routed slots grouped into the
    /// tile list walked by the chosen kernel (`tiles_16`: `einfo+0x1000`, count at `+0x800`;
    /// `tiles_32`: `einfo+0x3000`, count at `+0x804`; single owner in `routes/rdna/plan.zig`, #120).
    pub fn pfMoeMaxTiles(c: u32, tile_list: rdna_plan.MoeTileList) u32 {
        return rdna_plan.pfMoeMaxTiles(c, tile_list);
    }

    /// Exact safe upper-bound grid for `pf_gemm_moe_gu_*_c512`:
    /// `tgid_x & 7` selects 1 of 8 N-tiles (`64 cols x 8 = 512`), `tgid_x >> 3` indexes the
    /// tile list declared on `resolveRoleKernel(.moe_gu, fmt)` (`tiles_32` for iq4_xs/q4_k,
    /// `tiles_16` for q5_k). Unused tail tiles early-exit on GPU with 0 host sync.
    pub fn pfMoeGuGrid(c: u32, tile_list: rdna_plan.MoeTileList) u32 {
        return pfMoeMaxTiles(c, tile_list) * 8;
    }

    /// Exact safe upper-bound grid for `pf_gemm_moe_dn_*_c512`:
    /// `tgid_x & 31` selects 1 of 32 N-tiles (`64 cols x 32 = 2048`), `tgid_x >> 5` indexes
    /// the tile list declared on `resolveRoleKernel(.moe_dn, fmt)` (`tiles_16`).
    /// Unused tail tiles early-exit on GPU with 0 host sync.
    pub fn pfMoeDnGrid(c: u32, tile_list: rdna_plan.MoeTileList) u32 {
        return pfMoeMaxTiles(c, tile_list) * 32;
    }

    /// `k_gemv_q4_0_b8_k512` computes 2 rows per Wave32 (`row_in_wave = lane >> 4`), so `h / 2` WGs cover `h` rows.
    pub fn decodeShexpDnGrid(h: u32) u32 {
        return h / 2;
    }

    /// Fail-closed rewind policy (`N1`): returns checkpoint offset `keep_k` when `new_len` lies inside
    /// an active verify window, `null` for `new_len == 0` / `new_len == sl.pos`, or `error.RewindOutOfVerifyWindow`.
    pub fn validateRewindTarget(sl: SlotState, new_len: u32) RdnaExecutorError!?u32 {
        if (new_len > sl.pos) return error.InvalidTokenCount;
        if (new_len == sl.pos or new_len == 0) return null;
        if (sl.verify_len == 0 or new_len < sl.verify_base_pos or new_len >= sl.verify_base_pos + sl.verify_len) {
            return error.RewindOutOfVerifyWindow;
        }
        return new_len - sl.verify_base_pos;
    }
};

pub const BufKind = rdna_contracts.BufKind;

/// Exact device offset and byte length of a weight tensor inside `weights_arena` (#108).
pub const TensorRegion = struct {
    off: usize,
    len: u64,
};

/// Pure headless dispatch context shared by both live HSA execution (`LiveHsaSink`) and
/// CI recording tests (`RecordingSink`, `X4`) so the exact same encoder paths run in both.
pub const DispatchContext = struct {
    cfg: config.Config,
    arch: RdnaArch,
    context_window: u32,
    prefill_chunk: u32,
    mem_plan: RdnaMemoryPlan,
    tensor_offsets: *const std.StringHashMapUnmanaged(usize),
    gguf_index: *const gguf.GgufIndex,
    layer_bindings: []const LayerKernelBinding,
    final_binding: FinalKernelBinding,
    slots: []const SlotState,

    pub fn tensorRegion(self: *const DispatchContext, comptime fmt: []const u8, args: anytype) RdnaExecutorError!TensorRegion {
        var buf: [128]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, fmt, args) catch return error.TensorAddressMissing;
        const off = self.tensor_offsets.get(key) orelse return error.TensorAddressMissing;
        const ent = self.gguf_index.get(key) orelse return error.TensorAddressMissing;
        return .{ .off = off, .len = ent.byte_len };
    }

    pub fn maybeTensorRegion(self: *const DispatchContext, comptime fmt: []const u8, args: anytype) ?TensorRegion {
        var buf: [128]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, fmt, args) catch return null;
        const off = self.tensor_offsets.get(key) orelse return null;
        const ent = self.gguf_index.get(key) orelse return null;
        return .{ .off = off, .len = ent.byte_len };
    }

    /// Exact remaining byte length of the single per-slot, per-layer state sub-region
    /// containing `off` (K/V half, QSA ik/idx, GDN state/ckpt, conv state/ckpt, PLE state/ckpt, #108).
    pub fn stateRegionRemaining(self: *const DispatchContext, off: u64) u64 {
        const mp = self.mem_plan;
        if (mp.per_slot_total_bytes == 0 or self.slots.len == 0) return 0;
        const slot_idx = off / mp.per_slot_total_bytes;
        if (slot_idx >= self.slots.len) return 0;
        var rel = off % mp.per_slot_total_bytes;

        const layout = rdna_plan.computeRdnaSlotLayout(self.cfg, self.context_window);
        const ctx: u64 = @max(self.context_window, 1);
        const hidden: u64 = @max(self.cfg.hidden_size, 256);
        const kv_heads: u64 = @max(self.cfg.num_key_value_heads, 1);
        const head_dim: u64 = @max(self.cfg.head_dim, 128);
        const n_blocks: u64 = (ctx + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;

        // 1. KV cache: per-layer K half and V half are strictly isolated.
        if (rel < mp.per_slot_kv_bytes) {
            const one_kv_half: u64 = ctx * kv_heads * head_dim * @sizeOf(f32);
            const active = @as(u64, layout.full_attn_layers) * 2 * one_kv_half;
            if (rel >= active or one_kv_half == 0) return 0;
            return one_kv_half - (rel % one_kv_half);
        }
        rel -= mp.per_slot_kv_bytes;

        // 2. QSA indexer K cache: per-layer isolated.
        if (rel < mp.per_slot_qsa_ik_bytes) {
            const one_ik: u64 = ctx * 128 * @sizeOf(f32);
            const active = @as(u64, layout.full_attn_layers) * one_ik;
            if (rel >= active or one_ik == 0) return 0;
            return one_ik - (rel % one_ik);
        }
        rel -= mp.per_slot_qsa_ik_bytes;

        // 3. QSA pooled F16 indexer cache: per-layer isolated.
        if (rel < mp.per_slot_qsa_idx_bytes) {
            const one_ip: u64 = n_blocks * 128 * @sizeOf(u16);
            const active = @as(u64, layout.full_attn_layers) * one_ip;
            if (rel >= active or one_ip == 0) return 0;
            return one_ip - (rel % one_ip);
        }
        rel -= mp.per_slot_qsa_idx_bytes;

        // 4. GDN live state: per-layer isolated 2 MiB slice.
        const one_gdn: u64 = @as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32);
        if (rel < mp.per_slot_gdn_state_bytes) {
            const active = @as(u64, layout.gdn_layers) * one_gdn;
            if (rel >= active) return 0;
            return one_gdn - (rel % one_gdn);
        }
        rel -= mp.per_slot_gdn_state_bytes;

        // 5. GDN checkpoints: per-checkpoint-slot isolated 2 MiB slice.
        if (rel < mp.per_slot_gdn_ckpt_bytes) {
            const active = @as(u64, layout.gdn_layers) * (1 + MAX_DECODE_BATCH) * one_gdn;
            if (rel >= active) return 0;
            return one_gdn - (rel % one_gdn);
        }
        rel -= mp.per_slot_gdn_ckpt_bytes;

        // 6. GDN conv1d live state: per-layer isolated.
        const one_conv: u64 = @as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32);
        if (rel < mp.per_slot_conv_bytes) {
            const active = @as(u64, layout.gdn_layers) * one_conv;
            if (rel >= active) return 0;
            return one_conv - (rel % one_conv);
        }
        rel -= mp.per_slot_conv_bytes;

        // 7. GDN conv1d checkpoints: per-layer checkpoint window.
        if (rel < mp.per_slot_conv_ckpt_bytes) {
            const layer_ck = (1 + MAX_DECODE_BATCH) * one_conv;
            const active = @as(u64, layout.gdn_layers) * layer_ck;
            if (rel >= active) return 0;
            return layer_ck - (rel % layer_ck);
        }
        rel -= mp.per_slot_conv_ckpt_bytes;

        // 8. PLE conv1d live state: per-layer isolated.
        const one_ple: u64 = @as(u64, PLE_CONV_HISTORY) * (4 * hidden) * @sizeOf(f32);
        if (rel < mp.per_slot_ple_bytes) {
            const active = @as(u64, layout.ple_layers) * one_ple;
            if (rel >= active) return 0;
            return one_ple - (rel % one_ple);
        }
        rel -= mp.per_slot_ple_bytes;

        // 9. PLE conv1d checkpoints: per-layer checkpoint window.
        if (rel < mp.per_slot_ple_ckpt_bytes) {
            const layer_ck = (1 + MAX_DECODE_BATCH) * one_ple;
            const active = @as(u64, layout.ple_layers) * layer_ck;
            if (rel >= active) return 0;
            return layer_ck - (rel % layer_ck);
        }
        rel -= mp.per_slot_ple_ckpt_bytes;

        // 10. DFlash-2 slot state.
        if (rel < mp.per_slot_dflash2_bytes) {
            return mp.per_slot_dflash2_bytes - rel;
        }
        return 0;
    }
};

pub fn initSlotStates(plan: RdnaMemoryPlan, slots: []SlotState) void {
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
        const ple_ck_off = cur_off;
        cur_off += plan.per_slot_ple_ckpt_bytes;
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
            .ple_ckpt_base_offset = ple_ck_off,
            .dflash2_ring_offset = df_off,
        };
    }
}

/// Fail-closed slot state reset helper (`X2`): zeroes GDN, conv1d, and PLE state BEFORE marking
/// the slot clean; any copy failure aborts without touching slot metadata.
pub fn resetSlotWith(
    slots: []SlotState,
    plan: RdnaMemoryPlan,
    slot: u32,
    zero_ctx: anytype,
    comptime zeroFn: fn (@TypeOf(zero_ctx), u64, u64) RdnaExecutorError!void,
) RdnaExecutorError!void {
    if (slot >= slots.len) return error.InvalidSlot;
    const sl = &slots[slot];
    try zeroFn(zero_ctx, sl.gdn_state_base_offset, plan.per_slot_gdn_state_bytes);
    try zeroFn(zero_ctx, sl.conv_state_base_offset, plan.per_slot_conv_bytes);
    try zeroFn(zero_ctx, sl.ple_state_base_offset, plan.per_slot_ple_bytes);
    sl.pos = 0;
    sl.active = false;
    sl.verify_base_pos = 0;
    sl.verify_len = 0;
}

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
    final_binding: FinalKernelBinding,
    slots: []SlotState,
    last_receipt: ?StepReceipt = null,

    /// Minimum element capacity for `emb_stage_buf`: must accommodate BOTH prefill chunks
    /// (`resolved_chunk`) and decode/verify batches (`MAX_DECODE_BATCH`, #69 P0-1).
    pub fn embStageBufElems(resolved_chunk: u32, hidden_size: u32) usize {
        return @max(@as(usize, resolved_chunk), @as(usize, MAX_DECODE_BATCH)) * @as(usize, hidden_size);
    }

    /// Single-owner load sizing shared between `planLoadBytes` and `init` (#69 B1).
    pub const RdnaLoadSizing = struct {
        plan: RdnaMemoryPlan,
        weight_bytes: u64,
        total_bytes: u64,
    };

    pub fn computeLoadSizing(
        idx: *const gguf.GgufIndex,
        cfg: config.Config,
        context_window: u32,
        resolved_chunk: u32,
        conc: u32,
    ) RdnaExecutorError!RdnaLoadSizing {
        const plan = computeRdnaMemoryPlan(cfg, context_window, resolved_chunk, conc);
        const aligned_weights = try idx.alignedDeviceWeightBytes(256);
        const weight_bytes = alignUp(@max(aligned_weights, 65_536), 65_536);
        const total_bytes = std.math.add(u64, weight_bytes, plan.totalNonWeightBytes(conc)) catch return error.IntegerOverflow;
        return .{
            .plan = plan,
            .weight_bytes = weight_bytes,
            .total_bytes = total_bytes,
        };
    }

    /// Single-owner load-time byte planner matching `RdnaExecutor.init` (#69 P0-3).
    pub fn planLoadBytes(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        context_window: u32,
        prefill_chunk: u32,
        max_concurrent: u32,
    ) RdnaExecutorError!u64 {
        _ = try rdna_plan.validateAndSummarize(cfg, context_window, 0);
        const resolved_chunk = @min(route.resolvePrefillChunk(prefill_chunk, context_window), MAX_PREFILL_CHUNK);
        const conc: u32 = try validateConcurrency(max_concurrent);

        var idx = try gguf.indexGgufDir(allocator, model_dir);
        defer idx.deinit();
        try gguf.validateQwen4GgufIndex(&idx, cfg);

        return (try computeLoadSizing(&idx, cfg, context_window, resolved_chunk, conc)).total_bytes;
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
        _ = try rdna_plan.validateAndSummarize(cfg, context_window, 0);
        const resolved_chunk = @min(route.resolvePrefillChunk(prefill_chunk, context_window), MAX_PREFILL_CHUNK);
        const conc: u32 = try validateConcurrency(max_concurrent);

        var ctx = try gpu_device.openRdnaContext(allocator);
        errdefer ctx.deinit();

        var arch_buf: [64]u8 = @splat(0);
        const arch_str = ctx.dev.archName(&arch_buf);
        const arch = RdnaArch.fromArchName(arch_str) orelse return error.UnsupportedTargetChip;

        var idx = try gguf.indexGgufDir(allocator, model_dir);
        errdefer idx.deinit();
        try gguf.validateQwen4GgufIndex(&idx, cfg);

        const sizing = try computeLoadSizing(&idx, cfg, context_window, resolved_chunk, conc);
        const plan = sizing.plan;
        const weight_bytes = sizing.weight_bytes;
        if (memory_budget_bytes > 0 and sizing.total_bytes > memory_budget_bytes) {
            return error.MemoryBudgetExceeded;
        }

        // Load precompiled AOT HSACO bundle (fail-closed, rt_jit == 0).
        const pack: *const pack_fs.ModelPack = if (idx.pack) |*p| p else return error.HsacoBundleMissing;
        const hsaco_opt = pack.readOptional(allocator, arch.hsacoBundleFileName(), 64 * 1024 * 1024) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.HsacoBundleReadFailed,
        };
        const hsaco_bytes = hsaco_opt orelse return error.HsacoBundleMissing;
        defer allocator.free(hsaco_bytes);

        var pipelines: std.StringHashMapUnmanaged(qs.Pipeline) = .empty;
        errdefer {
            var pit = pipelines.valueIterator();
            while (pit.next()) |p| p.deinit();
            pipelines.deinit(allocator);
        }
        for (REQUIRED_HSACO_KERNELS) |kname| {
            var p = ctx.dev.compileKernel(.hsaco, hsaco_bytes, kname, .fast) catch {
                return error.KernelSymbolMissing;
            };
            errdefer p.deinit();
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
            var shard = try idx.openShard(si);
            defer shard.close();
            for (manifest.tensors) |t| {
                if (gguf.isHostResidentTensor(t.name)) continue;
                upload_cur = alignUp(upload_cur, 256);
                if (upload_cur + t.byte_len > weights_arena.capacity()) return error.MemoryBudgetExceeded;
                var rem: u64 = t.byte_len;
                var f_off: u64 = t.data_offset;
                var d_off: u64 = upload_cur;
                while (rem > 0) {
                    const chunk_n: usize = @intCast(@min(rem, @as(u64, stage_cap)));
                    shard.readAt(f_off, stage[0..chunk_n]) catch return error.ShardReadFailed;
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

        const emb_stage_buf = try allocator.alloc(f32, embStageBufElems(resolved_chunk, cfg.hidden_size));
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
            const reqType = struct {
                fn get(ix: *const gguf.GgufIndex, nb: *[128]u8, comptime fmt: []const u8, args: anytype) RdnaExecutorError!gguf.GgmlType {
                    const nm = std.fmt.bufPrint(nb, fmt, args) catch return error.TensorAddressMissing;
                    return (ix.get(nm) orelse return error.MissingRequiredTensor).ggml_type;
                }
                fn opt(ix: *const gguf.GgufIndex, nb: *[128]u8, comptime fmt: []const u8, args: anytype, fallback: gguf.GgmlType) gguf.GgmlType {
                    const nm = std.fmt.bufPrint(nb, fmt, args) catch return fallback;
                    return if (ix.get(nm)) |ent| ent.ggml_type else fallback;
                }
            };
            const l_types: LayerTensorTypes = .{
                .hc_attn_dn = try reqType.get(&idx, &name_buf, "blk.{d}.hc_attn_down_inject.weight", .{l}),
                .hc_attn_up = try reqType.get(&idx, &name_buf, "blk.{d}.hc_attn_up.weight", .{l}),
                .hc_ffn_dn = try reqType.get(&idx, &name_buf, "blk.{d}.hc_ffn_down_inject.weight", .{l}),
                .hc_ffn_up = try reqType.get(&idx, &name_buf, "blk.{d}.hc_ffn_up.weight", .{l}),
                .in_proj = try reqType.get(&idx, &name_buf, "blk.{d}.{s}", .{ l, if (is_full) "attn_q.weight" else "attn_qkv_gate.weight" }),
                .out_proj = try reqType.get(&idx, &name_buf, "blk.{d}.{s}", .{ l, if (is_full) "attn_output.weight" else "ssm_out.weight" }),
                .gdn_ba = if (is_full) .q8_0 else try reqType.get(&idx, &name_buf, "blk.{d}.ssm_beta_alpha.weight", .{l}),
                .indexer = reqType.opt(&idx, &name_buf, "blk.{d}.indexer.q_proj.weight", .{l}, .bf16),
                .ple = reqType.opt(&idx, &name_buf, "blk.{d}.ple_key.weight", .{l}, .bf16),
                .router = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_gate_inp.weight", .{l}) else .bf16,
                .moe_gu = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_gate_exps.weight", .{l}) else .q4_k,
                .moe_dn = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_down_exps.weight", .{l}) else .q5_k,
                .shexp_gu = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_gate_shexp.weight", .{l}) else .q4_0,
                .shexp_dn = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_down_shexp.weight", .{l}) else .q4_0,
            };
            bindings[l] = try resolveLayerKernels(cfg, arch, @intCast(l), sub, l_types);
            if (bindings[l].is_ple) {
                bindings[l].ple_idx = ple_i;
                ple_i += 1;
            }
        }

        const out_hc_dn_t = (idx.get("output_hc_down.weight") orelse return error.MissingRequiredTensor).ggml_type;
        const out_hc_up_t = (idx.get("output_hc_up.weight") orelse return error.MissingRequiredTensor).ggml_type;
        const lm_head_t = (idx.get("output.weight") orelse return error.MissingRequiredTensor).ggml_type;
        const final_binding = try resolveFinalKernels(out_hc_dn_t, out_hc_up_t, lm_head_t);

        const slots = try allocator.alloc(SlotState, conc);
        errdefer allocator.free(slots);
        initSlotStates(plan, slots);

        var audit_buf: [256]u8 = undefined;
        std.debug.print(
            "{s}\n",
            .{formatRouteAuditLine(&audit_buf, active_route, resolved_chunk, lm_head_t, fallback_guard.fallbackDebugMode())},
        );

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
            .final_binding = final_binding,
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

    fn pipeline(self: *const RdnaExecutor, name: []const u8) RdnaExecutorError!qs.Pipeline {
        return self.pipelines.get(name) orelse error.KernelSymbolMissing;
    }

    fn arenaBounds(self: *const RdnaExecutor) rdna_contracts.ArenaBounds {
        return .{
            .weights_id = @intFromPtr(self.weights_arena.buf.raw),
            .weights_cap = self.weights_arena.capacity(),
            .state_id = @intFromPtr(self.state_arena.buf.raw),
            .state_cap = self.state_arena.capacity(),
            .scratch_id = @intFromPtr(self.scratch_arena.buf.raw),
            .scratch_cap = self.scratch_arena.capacity(),
        };
    }

    fn finishDispatch(
        exec: *const RdnaExecutor,
        enc: *qs.Encoder,
        name: []const u8,
        p: qs.Pipeline,
        slots: *const [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot,
        grid_x: u32,
        wg_x: u32,
        dispatches: *u32,
    ) RdnaExecutorError!void {
        const val = try rdna_contracts.validateDispatch(name, exec.arenaBounds(), slots, grid_x, wg_x);
        const ticket = val.ticket();
        try enc.bindPipeline(ticket, p);
        try enc.launchThreadgroups(ticket, .{ grid_x, 1, 1 }, .{ wg_x, 1, 1 });
        enc.end();
        dispatches.* += 1;
    }

    fn uploadTokenEmbeddings(self: *RdnaExecutor, tokens: []const u32) RdnaExecutorError!void {
        const h: usize = @intCast(self.cfg.hidden_size);
        const total = tokens.len * h;
        if (total > self.emb_stage_buf.len) return error.InvalidTokenCount;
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
                @intCast(self.mem_plan.scratch_ple_emb_off),
                std.mem.sliceAsBytes(self.emb_stage_buf[0..total]),
            );
        }
    }

    fn dispatchContext(self: *const RdnaExecutor) DispatchContext {
        return .{
            .cfg = self.cfg,
            .arch = self.arch,
            .context_window = self.context_window,
            .prefill_chunk = self.prefill_chunk,
            .mem_plan = self.mem_plan,
            .tensor_offsets = &self.tensor_offsets,
            .gguf_index = &self.gguf_index,
            .layer_bindings = self.layer_bindings,
            .final_binding = self.final_binding,
            .slots = self.slots,
        };
    }

    const LiveHsaSink = struct {
        exec: *const RdnaExecutor,
        dctx: *const DispatchContext,
        cb: *qs.CommandBuffer,
        dispatches: *u32,
        active_enc: ?qs.Encoder = null,

        pub fn deinit(self: *LiveHsaSink) void {
            if (self.active_enc) |*e| {
                e.end();
                self.active_enc = null;
            }
        }

        const Enc = struct {
            sink: *LiveHsaSink,
            slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{}),

            pub fn setBuf(self: *Enc, kind: BufKind, off: usize, slot: u32) RdnaExecutorError!void {
                if (slot >= rdna_contracts.MAX_SLOTS or kind == .weights) return error.InvalidShape;
                const raw_buf = switch (kind) {
                    .weights => unreachable,
                    .state => self.sink.exec.state_arena.buf.raw,
                    .scratch => self.sink.exec.scratch_arena.buf.raw,
                };
                const region_len: u64 = switch (kind) {
                    .weights => unreachable,
                    .state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                    .scratch => self.sink.dctx.mem_plan.scratchRegionRemaining(@intCast(off)),
                };
                self.slots[slot] = rdna_contracts.BoundSlot.buffer(kind, @intCast(off), region_len);
                try self.sink.active_enc.?.setBuffer(raw_buf, off, slot);
            }

            pub fn setWeight(self: *Enc, w: TensorRegion, slot: u32) RdnaExecutorError!void {
                if (slot >= rdna_contracts.MAX_SLOTS) return error.InvalidShape;
                self.slots[slot] = rdna_contracts.BoundSlot.buffer(.weights, @intCast(w.off), w.len);
                try self.sink.active_enc.?.setBuffer(self.sink.exec.weights_arena.buf.raw, w.off, slot);
            }

            pub fn setVal(self: *Enc, comptime T: type, ptr: *const T, slot: u32) RdnaExecutorError!void {
                if (slot >= rdna_contracts.MAX_SLOTS) return error.InvalidShape;
                self.slots[slot] = rdna_contracts.BoundSlot.value(T, ptr);
                try self.sink.active_enc.?.setValue(T, ptr, slot);
            }

            pub fn launch(self: *Enc, name: []const u8, grid_x: u32, wg_x: u32) RdnaExecutorError!void {
                const p = try self.sink.exec.pipeline(name);
                try RdnaExecutor.finishDispatch(self.sink.exec, &self.sink.active_enc.?, name, p, &self.slots, grid_x, wg_x, self.sink.dispatches);
                self.sink.active_enc = null;
            }
        };

        pub fn begin(self: *LiveHsaSink) RdnaExecutorError!Enc {
            self.deinit();
            self.active_enc = try self.cb.beginCompute();
            return .{ .sink = self };
        }
    };

    fn zeroStateRegion(self: *RdnaExecutor, base_offset: u64, byte_len: u64) RdnaExecutorError!void {
        if (byte_len == 0) return;
        const chunk_bytes: usize = 64 * 1024;
        var zeros: [chunk_bytes]u8 = @splat(0);
        var rem: u64 = byte_len;
        var off: u64 = base_offset;
        while (rem > 0) {
            const n: usize = @intCast(@min(rem, @as(u64, chunk_bytes)));
            try self.state_arena.buf.copyFromHost(self.ctx.queue, @intCast(off), zeros[0..n]);
            rem -= n;
            off += n;
        }
    }

    fn copyStateRegion(self: *RdnaExecutor, dst_offset: u64, src_offset: u64, byte_len: u64, drains: *u32) RdnaExecutorError!void {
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
        drains.* += 1;
    }

    /// Fail-closed slot reset (`X2`): zeroes GDN, conv1d, and PLE state and propagates any HSA copy error.
    pub fn resetSlot(self: *RdnaExecutor, slot: u32) RdnaExecutorError!void {
        try resetSlotWith(self.slots, self.mem_plan, slot, self, RdnaExecutor.zeroStateRegion);
    }

    /// Fail-closed slot rewind (`N1`, `E7`):
    /// - `new_len == 0`: full slot reset (zeros GDN, conv1d, and PLE state).
    /// - `new_len` inside `[verify_base_pos, verify_base_pos + verify_len)`: restores exact
    ///   per-token GDN, conv1d, AND PLE checkpoints for every layer.
    /// - Any other `new_len != sl.pos`: refuses fail-closed with `error.RewindOutOfVerifyWindow`.
    pub fn rewindSlot(self: *RdnaExecutor, slot: u32, new_len: u32) RdnaExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot];
        const maybe_keep = try DispatchGeometry.validateRewindTarget(sl.*, new_len);
        if (new_len == sl.pos) return;
        if (new_len == 0) {
            try self.zeroStateRegion(sl.gdn_state_base_offset, self.mem_plan.per_slot_gdn_state_bytes);
            try self.zeroStateRegion(sl.conv_state_base_offset, self.mem_plan.per_slot_conv_bytes);
            try self.zeroStateRegion(sl.ple_state_base_offset, self.mem_plan.per_slot_ple_bytes);
            sl.pos = 0;
            sl.active = false;
            sl.verify_base_pos = 0;
            sl.verify_len = 0;
            return;
        }
        const keep_k: u64 = maybe_keep orelse return error.RewindOutOfVerifyWindow;
        const h: u64 = self.cfg.hidden_size;
        const one_gdn_state: u64 = @as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32);
        const one_conv_state: u64 = @as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32);
        const one_ple_state: u64 = @as(u64, PLE_CONV_HISTORY) * (4 * h) * @sizeOf(f32);
        const gdn_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_gdn_state;
        const conv_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_conv_state;
        const ple_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_ple_state;
        var drains: u32 = 0;
        for (self.layer_bindings) |lb| {
            if (!lb.is_full_attn) {
                const gdn_dst = sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state;
                const gdn_src = sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride + keep_k * one_gdn_state;
                try self.copyStateRegion(gdn_dst, gdn_src, one_gdn_state, &drains);

                const conv_dst = sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state;
                const conv_src = sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + keep_k * one_conv_state;
                try self.copyStateRegion(conv_dst, conv_src, one_conv_state, &drains);
            }
            if (lb.is_ple and self.gguf_index.has_ple_table) {
                const ple_dst = sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state;
                const ple_src = sl.ple_ckpt_base_offset + @as(u64, lb.ple_idx) * ple_layer_ckpt_stride + keep_k * one_ple_state;
                try self.copyStateRegion(ple_dst, ple_src, one_ple_state, &drains);
            }
        }
        sl.verify_len = 0;
        sl.pos = new_len;
    }

    pub fn nonSlotMemoryBytes(self: *const RdnaExecutor) u64 {
        return @as(u64, self.weights_arena.capacity()) +
            @as(u64, self.scratch_arena.capacity()) +
            self.mem_plan.logits_host_bytes;
    }

    pub fn logitsRow(self: *const RdnaExecutor, row: usize) ?[]const f32 {
        const v: usize = @intCast(self.cfg.vocab_size);
        const off = row * v;
        if (off + v > self.logits_buf.len) return null;
        return self.logits_buf[off .. off + v];
    }

    pub fn prefillSubChunkLen(remaining: usize, max_chunk: u32) usize {
        const cap: usize = @max(@min(max_chunk, MAX_PREFILL_CHUNK), 1);
        return @min(remaining, cap);
    }

    pub fn prefillAllLogitsStripeLen(remaining: u32) u32 {
        return @min(remaining, MAX_DECODE_BATCH);
    }

    /// Diagnostic all-rows prefill for KLD prompt-logits dumping (`--prompt-logits-dump`):
    /// runs each prefill sub-chunk (`<= self.prefill_chunk`) through the exact same trunk
    /// (`encodeChunkedForwardWith(..., emit_logits = false, is_verify = false)`), then streams
    /// `encodeFinalLmHeadWith` in stripes of up to `MAX_DECODE_BATCH` (8) rows reusing the
    /// existing `scratch_lmhead_off` and `self.logits_buf` (zero extra GPU arena bytes, zero
    /// new kernels, zero overhead on normal `prefill()` / `decodeStep()`).
    pub fn prefillAllLogits(
        self: *RdnaExecutor,
        slot: u32,
        tokens: []const u32,
        pos_offset: u32,
        row_sink: PromptLogitsSink,
    ) RdnaExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        if (tokens.len == 0) return error.InvalidTokenCount;
        if (@as(u64, pos_offset) + tokens.len > self.context_window) return error.InvalidTokenCount;

        const mp = self.mem_plan;
        const vocab: usize = @intCast(self.cfg.vocab_size);
        var off: usize = 0;
        var total_dispatches: u32 = 0;
        var total_cmd_bufs: u32 = 0;

        while (off < tokens.len) {
            const step = prefillSubChunkLen(tokens.len - off, self.prefill_chunk);
            const c: u32 = @intCast(step);
            const chunk_pos: u32 = pos_offset + @as(u32, @intCast(off));

            try self.uploadTokenEmbeddings(tokens[off .. off + step]);

            {
                var cb = try self.ctx.beginCommandBuffer(false);
                defer cb.release();
                var dispatches: u32 = 0;
                const dctx = self.dispatchContext();
                var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
                defer sink.deinit();
                try encodeChunkedForwardWith(&dctx, &sink, slot, c, chunk_pos, false, false);
                _ = try cb.commitAndWait();
                total_dispatches += dispatches;
                total_cmd_bufs += 1;
            }

            var r0: u32 = 0;
            while (r0 < c) {
                const batch: u32 = prefillAllLogitsStripeLen(c - r0);
                {
                    var cb = try self.ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var dispatches: u32 = 0;
                    const dctx = self.dispatchContext();
                    var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
                    defer sink.deinit();
                    try encodeFinalLmHeadWith(&dctx, &sink, r0, batch);
                    _ = try cb.commitAndWait();
                    total_dispatches += dispatches;
                    total_cmd_bufs += 1;
                }

                const v_elems: usize = @as(usize, batch) * vocab;
                const row_logits = self.logits_buf[0..v_elems];
                try self.scratch_arena.buf.copyToHost(
                    self.ctx.queue,
                    std.mem.sliceAsBytes(row_logits),
                    @intCast(mp.scratch_lmhead_off),
                );
                for (row_logits) |v| {
                    if (!std.math.isFinite(v)) return error.NonFiniteLogits;
                }
                row_sink.on_rows(row_sink.ctx, off + @as(usize, r0), @as(usize, batch), row_logits) catch {
                    return error.PromptLogitsSinkFailed;
                };
                r0 += batch;
            }

            self.slots[slot].pos = chunk_pos + c;
            self.slots[slot].active = true;
            self.slots[slot].verify_len = 0;
            off += step;
        }

        self.last_receipt = .{
            .cmd_bufs = total_cmd_bufs,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = total_dispatches,
            .tokens_processed = @intCast(tokens.len),
        };
    }

    pub fn prefill(
        self: *RdnaExecutor,
        slot: u32,
        tokens: []const u32,
        pos_offset: u32,
        is_last_chunk: bool,
    ) RdnaExecutorError![]const f32 {
        if (slot >= self.slots.len) return error.InvalidSlot;
        if (tokens.len == 0) return error.InvalidTokenCount;
        if (@as(u64, pos_offset) + tokens.len > self.context_window) return error.InvalidTokenCount;

        var off: usize = 0;
        var total_dispatches: u32 = 0;
        var total_cmd_bufs: u32 = 0;
        var total_drains: u32 = 0;
        while (off < tokens.len) {
            const step = prefillSubChunkLen(tokens.len - off, self.prefill_chunk);
            const emit = is_last_chunk and (off + step == tokens.len);
            try self.runChunkedForward(
                slot,
                tokens[off .. off + step],
                pos_offset + @as(u32, @intCast(off)),
                emit,
                false,
                0,
            );
            if (self.last_receipt) |rc| {
                total_dispatches += rc.dispatches;
                total_cmd_bufs += rc.cmd_bufs;
                total_drains += rc.host_sync_drains;
            }
            off += step;
        }
        self.last_receipt = .{
            .cmd_bufs = total_cmd_bufs,
            .host_sync_drains = total_drains,
            .rt_jit = 0,
            .dispatches = total_dispatches,
            .tokens_processed = @intCast(tokens.len),
        };
        return self.logitsRow(0) orelse return error.InvalidTokenCount;
    }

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

        const sl = self.slots[slot];
        const h: u64 = self.cfg.hidden_size;
        const one_gdn_state: u64 = @as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32);
        const one_conv_state: u64 = @as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32);
        const one_ple_state: u64 = @as(u64, PLE_CONV_HISTORY) * (4 * h) * @sizeOf(f32);
        const gdn_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_gdn_state;
        const conv_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_conv_state;
        const ple_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_ple_state;
        var host_drains: u32 = 0;

        for (self.layer_bindings) |lb| {
            if (!lb.is_full_attn) {
                const gdn_cur = sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state;
                const gdn_ck0 = sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride;
                try self.copyStateRegion(gdn_ck0, gdn_cur, one_gdn_state, &host_drains);

                const conv_cur = sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state;
                const conv_ck0 = sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride;
                try self.copyStateRegion(conv_ck0, conv_cur, one_conv_state, &host_drains);
            }
            if (lb.is_ple and self.gguf_index.has_ple_table) {
                const ple_cur = sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state;
                const ple_ck0 = sl.ple_ckpt_base_offset + @as(u64, lb.ple_idx) * ple_layer_ckpt_stride;
                try self.copyStateRegion(ple_ck0, ple_cur, one_ple_state, &host_drains);
            }
        }

        try self.runChunkedForward(slot, chain[0..total], pos0, true, true, host_drains);

        // Advance active conv1d and PLE state to post-`total` checkpoints (`ckpt[total]`).
        var post_drains: u32 = 0;
        for (self.layer_bindings) |lb| {
            if (!lb.is_full_attn) {
                const conv_cur = sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state;
                const conv_ck_last = sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + @as(u64, total) * one_conv_state;
                try self.copyStateRegion(conv_cur, conv_ck_last, one_conv_state, &post_drains);
            }
            if (lb.is_ple and self.gguf_index.has_ple_table) {
                const ple_cur = sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state;
                const ple_ck_last = sl.ple_ckpt_base_offset + @as(u64, lb.ple_idx) * ple_layer_ckpt_stride + @as(u64, total) * one_ple_state;
                try self.copyStateRegion(ple_cur, ple_ck_last, one_ple_state, &post_drains);
            }
        }
        if (self.last_receipt) |*rc| rc.host_sync_drains += post_drains;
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
        prior_host_drains: u32,
    ) RdnaExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        if (tokens.len == 0 or tokens.len > self.prefill_chunk) return error.InvalidTokenCount;
        if (is_verify and tokens.len > MAX_DECODE_BATCH) return error.BatchTooLarge;
        if (@as(u64, pos_offset) + tokens.len > self.context_window) return error.InvalidTokenCount;

        try self.uploadTokenEmbeddings(tokens);

        const c: u32 = @intCast(tokens.len);
        const mp = self.mem_plan;
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, slot, c, pos_offset, emit_logits, is_verify);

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
            .host_sync_drains = prior_host_drains,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = c,
        };
    }

    /// Dispatches the COMPLETE 40-layer continuous-batching decode step (`1..MAX_DECODE_BATCH` (8)
    /// independent slots: `k_delta128_cb` runs in groups of 4 while all `b8` GEMVs handle all `b`
    /// tokens in a single pass; `X1`) inside ONE Direct-ROCr HSA CB (`cmd_bufs == 1`, `host_sync_drains == 0`).
    /// Weight-bound GEMVs run batched across all `b` slots; every stateful per-slot op (QSA RoPE/KV,
    /// QSA indexer `iprep`/pool/score/topk, QSA attn/combine, GDN conv1d, PLE conv1d) runs per-slot
    /// with `B = 1` using each slot's own state and position (`E7`, `E8`, `E9`, `E10`).
    pub fn decodeStep(
        self: *RdnaExecutor,
        slot_ids: []const u32,
        tokens: []const u32,
    ) RdnaExecutorError!void {
        if (slot_ids.len == 0 or slot_ids.len != tokens.len) return error.InvalidTokenCount;
        if (slot_ids.len > MAX_DECODE_BATCH) return error.BatchTooLarge;
        for (slot_ids, 0..) |sid, i| {
            if (sid >= self.slots.len) return error.InvalidSlot;
            if (self.slots[sid].pos >= self.context_window) return error.InvalidTokenCount;
            for (slot_ids[i + 1 ..]) |other| {
                if (other == sid) return error.InvalidSlot;
            }
        }

        try self.uploadTokenEmbeddings(tokens);

        const b: u32 = @intCast(tokens.len);
        const mp = self.mem_plan;
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try encodeDecodeStepWith(&dctx, &sink, slot_ids);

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

// ── Shared Zero-Overhead Generic Encoders (Live HSA + Headless CI Recording) ──

pub fn encodeHcPreMixWith(
    dctx: *const DispatchContext,
    sink: anytype,
    l: u32,
    c: u32,
    is_prefill: bool,
    norm_suffix: []const u8,
    dn_suffix: []const u8,
    up_suffix: []const u8,
    dn_kernel: [:0]const u8,
    up_kernel: [:0]const u8,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;

    {
        var enc = try sink.begin();
        const p_norm: HcNormQ8Params = .{ .B = c, .dim = h, .write_q8 = 1, .eps = RMS_EPS_QWEN4 };
        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 1);
        try enc.setWeight(try dctx.tensorRegion("blk.{d}.{s}", .{ l, norm_suffix }), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
        try enc.setVal(HcNormQ8Params, &p_norm, 4);
        try enc.launch("qs_fusion_hc_norm_q8_f32", c * 4, 256);
    }

    if (dctx.maybeTensorRegion("blk.{d}.{s}", .{ l, dn_suffix })) |dn_w| {
        if (is_prefill) {
            var enc = try sink.begin();
            try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 0);
            try enc.setVal(u32, &c, 1);
            try enc.setWeight(dn_w, 2);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 3);
            try enc.launch(dn_kernel, PrefillLaunchSpec.hc_dn_grid, PrefillLaunchSpec.gemm_wg);
        } else {
            var enc = try sink.begin();
            const m_lo: u32 = 260;
            const k_hc: u32 = 4 * h;
            const ys: u32 = 512 * 4;
            const xs: u32 = (k_hc / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 0);
            try enc.setWeight(dn_w, 1);
            try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 2);
            try enc.setVal(u32, &m_lo, 3);
            try enc.setVal(u32, &k_hc, 4);
            try enc.setVal(u32, &ys, 5);
            try enc.setVal(u32, &xs, 6);
            try enc.launch(dn_kernel, m_lo, 256);
        }

        if (dctx.maybeTensorRegion("blk.{d}.{s}", .{ l, up_suffix })) |up_w| {
            if (is_prefill) {
                {
                    var enc = try sink.begin();
                    const p_silu: ScaleSiluQ8Params = .{ .B = c, .in_stride_elems = 512, .n_elems = 256 };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 1);
                    try enc.setVal(ScaleSiluQ8Params, &p_silu, 2);
                    try enc.launch("qs_fusion_scale_silu_q8_f32", c, 256);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(up_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_gate_off), 3);
                    try enc.launch(up_kernel, PrefillLaunchSpec.hc_up_grid, PrefillLaunchSpec.gemm_wg);
                }
            } else {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 1);
                try enc.setWeight(up_w, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 4);
                try enc.launch(up_kernel, h / 32, 1024);
                return;
            }
        }
    }

    {
        var enc = try sink.begin();
        const p_mix: HcPreMixQ8Params = .{ .B = c, .dim = h };
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_gate_off), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
        try enc.setVal(HcPreMixQ8Params, &p_mix, 4);
        try enc.launch("qs_fusion_hc_pre_mix_q8_f32", c * (h / 256), 256);
    }
}

pub fn encodeFinalLmHeadWith(
    dctx: *const DispatchContext,
    sink: anytype,
    row_start: u32,
    n_rows: u32,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const vocab = dctx.cfg.vocab_size;
    const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
    const hc_row_bytes: usize = @as(usize, 4) * @as(usize, h) * @sizeOf(f32);
    const hc_src_off: usize = @intCast(mp.scratch_hc_off + @as(u64, row_start) * hc_row_bytes);

    {
        var enc = try sink.begin();
        const p_norm: HcNormQ8Params = .{ .B = n_rows, .dim = h, .write_q8 = 1, .eps = RMS_EPS_QWEN4 };
        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 0);
        try enc.setBuf(.scratch, hc_src_off, 1);
        try enc.setWeight(try dctx.tensorRegion("output_hc_norm.weight", .{}), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
        try enc.setVal(HcNormQ8Params, &p_norm, 4);
        try enc.launch("qs_fusion_hc_norm_q8_f32", n_rows * 4, 256);
    }

    {
        var enc = try sink.begin();
        const m_lo: u32 = 256;
        const k_hc: u32 = 4 * h;
        const ys_lo: u32 = 512 * 4;
        const xs_hc: u32 = (k_hc / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 0);
        try enc.setWeight(try dctx.tensorRegion("output_hc_down.weight", .{}), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 2);
        try enc.setVal(u32, &m_lo, 3);
        try enc.setVal(u32, &k_hc, 4);
        try enc.setVal(u32, &ys_lo, 5);
        try enc.setVal(u32, &xs_hc, 6);
        try enc.launch(dctx.final_binding.dec_hc_dn, m_lo, 256);
    }

    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 1);
        try enc.setWeight(try dctx.tensorRegion("output_hc_up.weight", .{}), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 3);
        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 4);
        try enc.launch(dctx.final_binding.dec_hc_up, h / 32, 1024);
    }

    {
        var enc = try sink.begin();
        const y_vocab_stride: u32 = vocab * 4;
        try enc.setBuf(.scratch, @intCast(mp.scratch_lmhead_off), 0);
        try enc.setWeight(try dctx.tensorRegion("output.weight", .{}), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 2);
        try enc.setVal(u32, &vocab, 3);
        try enc.setVal(u32, &h, 4);
        try enc.setVal(u32, &y_vocab_stride, 5);
        try enc.setVal(u32, &x_stride, 6);
        try enc.launch(dctx.final_binding.dec_lm_head, vocab, 64);
    }
}

pub fn encodeChunkedForwardWith(
    dctx: *const DispatchContext,
    sink: anytype,
    slot: u32,
    c: u32,
    pos_offset: u32,
    emit_logits: bool,
    is_verify: bool,
) RdnaExecutorError!void {
    if (slot >= dctx.slots.len) return error.InvalidSlot;
    if (c == 0 or c > dctx.prefill_chunk) return error.InvalidTokenCount;
    if (is_verify and c > MAX_DECODE_BATCH) return error.BatchTooLarge;
    if (@as(u64, pos_offset) + c > dctx.context_window) return error.InvalidTokenCount;
    // Refuse QSA sparse budget > 2048 before any launch of the step (#108).
    if (dctx.cfg.qsa.budget > rdna_plan.MAX_QSA_SPARSE_BUDGET) return error.InvalidShape;

    const sl = dctx.slots[slot];
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const ple_channels: u32 = 4 * h;
    const one_gdn_state: usize = @intCast(@as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32));
    const one_conv_state: usize = @intCast(@as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32));
    const one_ple_state: usize = @intCast(@as(u64, PLE_CONV_HISTORY) * ple_channels * @sizeOf(f32));
    const one_kv_layer: usize = @intCast(2 * @as(u64, dctx.context_window) * @as(u64, dctx.cfg.num_key_value_heads) * @as(u64, dctx.cfg.head_dim) * @sizeOf(f32));
    const one_qsa_ik: usize = @intCast(@as(u64, dctx.context_window) * 128 * @sizeOf(f32));
    const n_blocks_cap: u32 = (dctx.context_window + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
    const one_qsa_ip: usize = @intCast(@as(u64, n_blocks_cap) * 128 * @sizeOf(u16));
    const score_stride: u32 = @intCast(rdna_contracts.qsaScoresRowStride(n_blocks_cap));
    const gdn_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_gdn_state;
    const conv_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_conv_state;
    const ple_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_ple_state;
    const idx_offs = DispatchGeometry.indexerOutputOffsets(mp);
    const tile_offs = DispatchGeometry.moeTileListOffsets(mp);

    // 0. Broadcast token embeddings [c, H] -> 4 HC streams [c, 4, H]
    {
        var enc = try sink.begin();
        const p_init: InitHcParams = .{ .B = c, .dim = h };
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_emb_off), 1);
        try enc.setVal(InitHcParams, &p_init, 2);
        try enc.launch("qs_fusion_init_hc_f32", (c * h + 255) / 256, 256);
    }

    for (dctx.layer_bindings) |lb| {
        const l = lb.layer_idx;

        // A. Pre-attention/GDN HC grouped RMSNorm + bottleneck + pre-mix -> `cur_q8`
        try encodeHcPreMixWith(
            dctx,
            sink,
            l,
            c,
            true,
            "hc_attn_norm.weight",
            "hc_attn_down_inject.weight",
            "hc_attn_up.weight",
            lb.pf_hc_attn_dn,
            lb.pf_hc_attn_up,
        );

        if (lb.is_full_attn) {
            // B1. QSA Q/K/V projection (`PfGemm3OutKernarg`, non-overlapping Q/K/V buffers `E4`, grid 1152 `E1`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_q.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 3);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_k.weight", .{l}), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 5);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_v.weight", .{l}), 6);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 7);
                try enc.launch(lb.pf_in_proj, PrefillLaunchSpec.qsa_in_grid, PrefillLaunchSpec.gemm_wg);
            }

            // B2. Q/gate split + QK RMSNorm + partial NeoX RoPE (64) + KV cache store
            const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, lb.sub_idx) * one_kv_layer);
            {
                var enc = try sink.begin();
                const p_qr: QsaQkRopeParams = .{ .B = c, .pos0 = pos_offset, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 4);
                try enc.setBuf(.state, kv_off, 5);
                try enc.setBuf(.state, kv_off + one_kv_layer / 2, 6);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_q_norm.weight", .{l}), 7);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_k_norm.weight", .{l}), 8);
                try enc.setVal(QsaQkRopeParams, &p_qr, 9);
                try enc.launch("qs_fusion_qsa_qk_rope_f32", c * 18, 256);
            }

            // B3. QSA Indexer GEMM (grid 160 `E1`, interleaved y1 = iqk_off + 2048 `E6`) + iprep + pool + score + top-512
            const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
            const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
            if (dctx.maybeTensorRegion("blk.{d}.indexer.q_proj.weight", .{l})) |idx_q_w| {
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(idx_q_w, 2);
                    try enc.setBuf(.scratch, @intCast(idx_offs.q_off), 3);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.indexer.k_proj.weight", .{l}), 4);
                    try enc.setBuf(.scratch, @intCast(idx_offs.k_off), 5);
                    try enc.launch(lb.pf_indexer, PrefillLaunchSpec.indexer_grid, PrefillLaunchSpec.gemm_wg);
                }
                {
                    var enc = try sink.begin();
                    const p_ip: QsaIprepParams = .{ .B = c, .pos0 = pos_offset, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iqk_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_off), 1);
                    try enc.setBuf(.state, ik_off, 2);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.indexer.q_norm.weight", .{l}), 3);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.indexer.k_norm.weight", .{l}), 4);
                    try enc.setVal(QsaIprepParams, &p_ip, 5);
                    try enc.launch("qs_fusion_qsa_iprep_f32", c * 5, 128);
                }

                const blk_start = pos_offset / QSA_POOL_STRIDE;
                const blk_end = (pos_offset + c) / QSA_POOL_STRIDE;
                if (blk_end > blk_start) {
                    var enc = try sink.begin();
                    const p_pl: QsaPoolF16Params = .{ .first_block = blk_start, .n_blocks = blk_end - blk_start };
                    try enc.setBuf(.state, ip_off, 0);
                    try enc.setBuf(.state, ik_off, 1);
                    try enc.setVal(QsaPoolF16Params, &p_pl, 2);
                    try enc.launch("qs_fusion_qsa_pool_f16", blk_end - blk_start, 128);
                }
                const nv_max = blk_end;
                if (nv_max > QSA_KEEP_BLOCKS) {
                    {
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_off), 0);
                        try enc.setBuf(.state, ip_off, 1);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 2);
                        try enc.setVal(u32, &pos_offset, 3);
                        try enc.setVal(u32, &c, 4);
                        try enc.setVal(u32, &score_stride, 5);
                        try enc.setVal(u32, &nv_max, 6);
                        try enc.launch("k_qsa_score", (nv_max + 127) / 128, 128);
                    }
                    {
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 1);
                        try enc.setVal(u32, &pos_offset, 2);
                        try enc.setVal(u32, &c, 3);
                        try enc.setVal(u32, &score_stride, 4);
                        try enc.setVal(u32, &nv_max, 5);
                        try enc.launch("k_qsa_topk", c, 1024);
                    }
                }
            }

            // B4. QSA Attention (split-KV + combine on gfx1151, single-pass pf on gfx1201)
            const scale: f32 = QSA_ATTN_SCALE;
            if (lb.pf_core_epilogue) |ep| {
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 0);
                    try enc.setBuf(.state, kv_off, 1);
                    try enc.setBuf(.state, kv_off + one_kv_layer / 2, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 3);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_o_off), 4);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_ml_off), 5);
                    try enc.setVal(u32, &pos_offset, 6);
                    try enc.setVal(u32, &c, 7);
                    try enc.setVal(f32, &scale, 8);
                    try enc.launch(lb.pf_core, c * 2 * QSA_SPLIT_CHUNKS, 256);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_o_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_ml_off), 3);
                    try enc.setVal(u32, &pos_offset, 4);
                    try enc.setVal(u32, &c, 5);
                    try enc.launch(ep, c * 16, 32);
                }
            } else {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 1);
                try enc.setBuf(.state, kv_off, 2);
                try enc.setBuf(.state, kv_off + one_kv_layer / 2, 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 5);
                try enc.setVal(u32, &pos_offset, 6);
                try enc.setVal(u32, &c, 7);
                try enc.setVal(f32, &scale, 8);
                try enc.launch(lb.pf_core, c * 2, 256);
            }

            // B5. Quantize attn output [c, 4096] -> Q8_1
            {
                var enc = try sink.begin();
                const q8_num_elems: u32 = c * 4096;
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 1);
                try enc.setVal(u32, &q8_num_elems, 2);
                try enc.launch("qs_fmt_quant_q8_1_f32", q8_num_elems / 32, 32);
            }

            // B6. QSA out-projection (`pf_gemm_out_c512`, grid 256 `E1`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_output.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 3);
                try enc.launch(lb.pf_out_proj, PrefillLaunchSpec.out_grid, PrefillLaunchSpec.gemm_wg);
            }
        } else {
            // B1. GDN in-projection (QKVZ `[c][12288]`, grid 1536 `E1`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_qkv_gate.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 3);
                try enc.launch(lb.pf_in_proj, PrefillLaunchSpec.gdn_in_grid, PrefillLaunchSpec.gemm_wg);
            }

            // B2. GDN causal conv1d (k=4, hist=3) + SiLU in ONE dispatch over strided `[c][12288]` QKVZ -> packed `[c][8192]` (`E5`, `A2`)
            const conv_off: usize = @intCast(sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
            const conv_ck1_off: usize = @intCast(sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + one_conv_state);
            const conv_w = try dctx.tensorRegion("blk.{d}.ssm_conv1d.weight", .{l});
            {
                var enc = try sink.begin();
                const p_conv: Conv4SiluParams = .{
                    .B = c,
                    .channels = GDN_CONV_CHANNELS,
                    .write_checkpoints = if (is_verify) 1 else 0,
                    .in_row_stride = GDN_QKVZ_ROW_ELEMS,
                    .out_row_stride = GDN_CONV_CHANNELS,
                };
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 1);
                try enc.setBuf(.state, conv_off, 2);
                try enc.setWeight(conv_w, 3);
                try enc.setBuf(.state, if (is_verify) conv_ck1_off else conv_off, 4);
                try enc.setVal(Conv4SiluParams, &p_conv, 5);
                try enc.launch("qs_fusion_conv4_silu_f32", GDN_CONV_CHANNELS / 256, 256);
            }

            // B2b. GDN beta/alpha (`pf_gemm_gdn_ba_c512`, Q8_0, grid 16)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_beta_alpha.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                try enc.launch(lb.pf_gdn_ba, PrefillLaunchSpec.gdn_ba_grid, PrefillLaunchSpec.gemm_wg);
            }

            // B3. GDN recurrence (`k_delta128_b8_fast` with per-token checkpoints during verify, `pf_gdn_scan` during prefill)
            const gdn_st_off: usize = @intCast(sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
            const gdn_z = DispatchGeometry.gdnTokenOffsets(mp, 0);
            if (is_verify) {
                var enc = try sink.begin();
                const ck_base: usize = @intCast(sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 1);
                try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                try enc.setBuf(.state, gdn_st_off, 4);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_dt.bias", .{l}), 5);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_a", .{l}), 6);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_norm.weight", .{l}), 7);
                for (0..MAX_DECODE_BATCH) |ti| {
                    const dst = if (ti + 1 == c)
                        gdn_st_off
                    else
                        ck_base + (ti + 1) * one_gdn_state;
                    try enc.setBuf(.state, dst, @intCast(8 + ti));
                }
                try enc.launch("k_delta128_b8_fast", 256, 32);
            } else {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 1);
                try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                try enc.setBuf(.state, gdn_st_off, 4);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_dt.bias", .{l}), 5);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_a", .{l}), 6);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_norm.weight", .{l}), 7);
                try enc.setVal(u32, &c, 8);
                try enc.launch(lb.pf_core, 64, 64);
            }

            // B4. GDN output RMSNorm * sigmoid(z) -> Q8_1 reading `z` from `qkv_off + 32768` at stride `12288` (`E5`)
            {
                var enc = try sink.begin();
                const p_ng: GdnNormGateQ8Params = .{
                    .B = c,
                    .v_heads = GDN_V_HEADS,
                    .out_row_stride_elems = GDN_CONV_CHANNELS,
                    .out_offset_elems = 4096,
                    .z_row_stride_elems = gdn_z.z_stride_elems,
                    .out_q8_row_stride_bytes = (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES,
                    .eps = RMS_EPS_QWEN4,
                    ._pad = 0,
                };
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_norm.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 3);
                try enc.setVal(GdnNormGateQ8Params, &p_ng, 4);
                try enc.launch("qs_fusion_gdn_norm_gate_q8_f32", c * GDN_V_HEADS, 32);
            }

            // B5. GDN out-projection (`pf_gemm_out_c512`, grid 256 `E1`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_out.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 3);
                try enc.launch(lb.pf_out_proj, PrefillLaunchSpec.out_grid, PrefillLaunchSpec.gemm_wg);
            }
        }

        // C. Optional PLE (2-output `lb.pf_ple` grid 2560 `E1`, micro-chunked `<=8` / checkpointed `E7`)
        if (lb.is_ple and dctx.gguf_index.has_ple_table) {
            if (dctx.maybeTensorRegion("blk.{d}.ple_key.weight", .{l})) |ple_k_w| {
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_emb_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(ple_k_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 3);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.ple_value.weight", .{l}), 4);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 5);
                    try enc.launch(lb.pf_ple, PrefillLaunchSpec.ple_grid, PrefillLaunchSpec.gemm_wg);
                }
                {
                    var enc = try sink.begin();
                    const p_pg: PleGateParams = .{ .B = c, .dim = h };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 3);
                    try enc.setVal(PleGateParams, &p_pg, 4);
                    try enc.launch("qs_fusion_ple_gate_f32", c * 4, 256);
                }

                if (dctx.maybeTensorRegion("blk.{d}.ple_conv1d.weight", .{l})) |ple_cw| {
                    const ple_st_off: usize = @intCast(sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                    const ple_ck1_off: usize = @intCast(sl.ple_ckpt_base_offset + @as(u64, lb.ple_idx) * ple_layer_ckpt_stride + one_ple_state);
                    const row_bytes: usize = @as(usize, ple_channels) * @sizeOf(f32);
                    if (is_verify) {
                        var enc = try sink.begin();
                        const p_pc: PleConvAddParams = .{ .B = c, .channels = ple_channels, .write_checkpoints = 1, ._pad = 0 };
                        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 1);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 2);
                        try enc.setBuf(.state, ple_st_off, 3);
                        try enc.setWeight(ple_cw, 4);
                        try enc.setBuf(.state, ple_ck1_off, 5);
                        try enc.setVal(PleConvAddParams, &p_pc, 6);
                        try enc.launch("qs_fusion_ple_conv_add_f32", ple_channels / 256, 256);
                    } else {
                        var t0: u32 = 0;
                        while (t0 < c) : (t0 += PLE_CONV_MAX_B) {
                            const sub_b: u32 = @min(PLE_CONV_MAX_B, c - t0);
                            const byte_shift: usize = @as(usize, t0) * row_bytes;
                            var enc = try sink.begin();
                            const p_pc: PleConvAddParams = .{ .B = sub_b, .channels = ple_channels, .write_checkpoints = 0, ._pad = 0 };
                            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off + byte_shift), 0);
                            try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off + byte_shift), 1);
                            try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off + byte_shift), 2);
                            try enc.setBuf(.state, ple_st_off, 3);
                            try enc.setWeight(ple_cw, 4);
                            try enc.setBuf(.state, ple_st_off, 5);
                            try enc.setVal(PleConvAddParams, &p_pc, 6);
                            try enc.launch("qs_fusion_ple_conv_add_f32", ple_channels / 256, 256);
                        }
                    }
                }
            }
        }

        // D. Fused HC Combine + Post-Attention Grouped RMSNorm + Q8_1
        {
            var enc = try sink.begin();
            const p_comb1: HcCombNormQ8Params = .{
                .B = c,
                .dim = h,
                .inject_stride_elems = 512,
                .shexp_gate_stride_elems = 4,
                .has_shexp = 0,
                .eps = RMS_EPS_QWEN4,
                ._pad0 = 0,
                ._pad1 = 0,
            };
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
            try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 4);
            try enc.setWeight(try dctx.tensorRegion("blk.{d}.hc_ffn_norm.weight", .{l}), 5);
            try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 6);
            try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
            try enc.setVal(HcCombNormQ8Params, &p_comb1, 8);
            try enc.launch("qs_fusion_hc_comb_norm_q8_f32", c * 4, 256);
        }

        // E. MoE + Shared Expert sub-block
        if (dctx.cfg.isMoe()) {
            try encodeHcPreMixWith(
                dctx,
                sink,
                l,
                c,
                true,
                "hc_ffn_norm.weight",
                "hc_ffn_down_inject.weight",
                "hc_ffn_up.weight",
                lb.pf_hc_ffn_dn,
                lb.pf_hc_ffn_up,
            );

            const slot_tok_off: usize = @intCast(mp.scratch_moe_meta_off);
            const slot_w_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 4);
            const tok_slot_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 8);

            // E1. Router GEMM (grid 64 `E1`) + Softmax Top-8 + Grouped MoE CSR pack (tile lists inside `einfo` `E3`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_gate_inp.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 3);
                try enc.launch(lb.pf_router, PrefillLaunchSpec.router_grid, PrefillLaunchSpec.gemm_wg);
            }
            {
                var enc = try sink.begin();
                const p_rt: MoeRouterParams = .{ .B = c };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 2);
                try enc.setVal(MoeRouterParams, &p_rt, 3);
                try enc.launch("qs_fusion_moe_router_f32", c, 256);
            }
            {
                var enc = try sink.begin();
                const p_mg: MoeGroupParams = .{ .C = c, .K = MOE_TOPK, .E = MOE_EXPERTS, ._pad = 0 };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 2);
                try enc.setBuf(.scratch, slot_tok_off, 3);
                try enc.setBuf(.scratch, slot_w_off, 4);
                try enc.setBuf(.scratch, tok_slot_off, 5);
                try enc.setBuf(.scratch, @intCast(tile_offs.tile_counts), 6);
                try enc.setBuf(.scratch, @intCast(tile_offs.tiles_16), 7);
                try enc.setBuf(.scratch, @intCast(tile_offs.tiles_32), 8);
                try enc.setVal(MoeGroupParams, &p_mg, 9);
                try enc.launch("qs_fusion_pf_gemm_moe_group_u32", 1, 256);
            }

            // E2. Grouped MoE Gate+Up -> Down -> Combine (`wg_x = 256` `E2`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_gate_exps.weight", .{l}), 2);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_up_exps.weight", .{l}), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 5);
                try enc.setBuf(.scratch, slot_tok_off, 6);
                try enc.launch(lb.pf_moe_gu, DispatchGeometry.pfMoeGuGrid(c, lb.pf_moe_gu_tiles), 128);
            }
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_down_exps.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 4);
                try enc.setBuf(.scratch, slot_w_off, 5);
                try enc.launch(lb.pf_moe_dn, DispatchGeometry.pfMoeDnGrid(c, lb.pf_moe_dn_tiles), 128);
            }
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 1);
                try enc.setBuf(.scratch, tok_slot_off, 2);
                try enc.launch("pf_gemm_moe_combine", c, PrefillLaunchSpec.moe_combine_wg);
            }

            // E3. Shared Expert (table-driven `lb.pf_shexp_gu`/`lb.pf_shexp_dn`, grids 128 / 256 `E1`, `X3`)
            var has_shexp: u32 = 0;
            if (dctx.maybeTensorRegion("blk.{d}.ffn_gate_shexp.weight", .{l})) |sg_w| {
                has_shexp = 1;
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(sg_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 3);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_up_shexp.weight", .{l}), 4);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 5);
                    try enc.launch(lb.pf_shexp_gu, PrefillLaunchSpec.shexp_gu_grid, PrefillLaunchSpec.gemm_wg);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_down_shexp.weight", .{l}), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
                    try enc.launch(lb.pf_shexp_dn, PrefillLaunchSpec.shexp_dn_grid, PrefillLaunchSpec.gemm_wg);
                }
                {
                    var enc = try sink.begin();
                    const p_rd: RowDotParams = .{ .B = c, .K = h, .out_stride_elems = 4 };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 1);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_gate_inp_shexp.weight", .{l}), 2);
                    try enc.setVal(RowDotParams, &p_rd, 3);
                    try enc.launch("qs_fusion_rowdot_f32", c, 256);
                }
            }

            // E4. Fused HC Combine (MoE + Shared Expert) -> updated `res_hc`
            {
                var enc = try sink.begin();
                const next_norm_w = if (l + 1 < dctx.cfg.num_hidden_layers)
                    try dctx.tensorRegion("blk.{d}.hc_attn_norm.weight", .{l + 1})
                else
                    try dctx.tensorRegion("output_hc_norm.weight", .{});
                const p_comb2: HcCombNormQ8Params = .{
                    .B = c,
                    .dim = h,
                    .inject_stride_elems = 512,
                    .shexp_gate_stride_elems = 4,
                    .has_shexp = has_shexp,
                    .eps = RMS_EPS_QWEN4,
                    ._pad0 = 0,
                    ._pad1 = 0,
                };
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 4);
                try enc.setWeight(next_norm_w, 5);
                try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 6);
                try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
                try enc.setVal(HcCombNormQ8Params, &p_comb2, 8);
                try enc.launch("qs_fusion_hc_comb_norm_q8_f32", c * 4, 256);
            }
        }
    }

    if (emit_logits) {
        const row_start: u32 = if (is_verify) 0 else c - 1;
        const n_rows: u32 = if (is_verify) c else 1;
        try encodeFinalLmHeadWith(dctx, sink, row_start, n_rows);
    }
}

pub fn encodeDecodeStepWith(
    dctx: *const DispatchContext,
    sink: anytype,
    slot_ids: []const u32,
) RdnaExecutorError!void {
    if (slot_ids.len == 0) return error.InvalidTokenCount;
    if (slot_ids.len > MAX_DECODE_BATCH) return error.BatchTooLarge;
    // Refuse QSA sparse budget > 2048 before any launch of the step (#108).
    if (dctx.cfg.qsa.budget > rdna_plan.MAX_QSA_SPARSE_BUDGET) return error.InvalidShape;
    for (slot_ids, 0..) |sid, i| {
        if (sid >= dctx.slots.len) return error.InvalidSlot;
        if (dctx.slots[sid].pos >= dctx.context_window) return error.InvalidTokenCount;
        for (slot_ids[i + 1 ..]) |other| {
            if (other == sid) return error.InvalidSlot;
        }
    }

    const b: u32 = @intCast(slot_ids.len);
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const ple_channels: u32 = 4 * h;
    const y_stride: u32 = h * 4;
    const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
    const exp_stride_zero: u32 = 0;
    const one_gdn_state: usize = @intCast(@as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32));
    const one_conv_state: usize = @intCast(@as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32));
    const one_ple_state: usize = @intCast(@as(u64, PLE_CONV_HISTORY) * ple_channels * @sizeOf(f32));
    const one_kv_layer: usize = @intCast(2 * @as(u64, dctx.context_window) * @as(u64, dctx.cfg.num_key_value_heads) * @as(u64, dctx.cfg.head_dim) * @sizeOf(f32));
    const one_qsa_ik: usize = @intCast(@as(u64, dctx.context_window) * 128 * @sizeOf(f32));
    const n_blocks_cap: u32 = (dctx.context_window + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
    const one_qsa_ip: usize = @intCast(@as(u64, n_blocks_cap) * 128 * @sizeOf(u16));
    const score_stride: u32 = @intCast(rdna_contracts.qsaScoresRowStride(n_blocks_cap));
    const idx_offs = DispatchGeometry.indexerOutputOffsets(mp);
    const one_tok: u32 = 1;

    // 0. Broadcast token embeddings -> 4 HC streams
    {
        var enc = try sink.begin();
        const p_init: InitHcParams = .{ .B = b, .dim = h };
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_emb_off), 1);
        try enc.setVal(InitHcParams, &p_init, 2);
        try enc.launch("qs_fusion_init_hc_f32", (b * h + 255) / 256, 256);
    }

    for (dctx.layer_bindings) |lb| {
        const l = lb.layer_idx;
        try encodeHcPreMixWith(
            dctx,
            sink,
            l,
            b,
            false,
            "hc_attn_norm.weight",
            "hc_attn_down_inject.weight",
            "hc_attn_up.weight",
            lb.dec_hc_attn_dn,
            lb.dec_hc_attn_up,
        );

        if (lb.is_full_attn) {
            // Batched Q/K/V GEMVs into non-overlapping scratch regions (`E4`)
            {
                var enc = try sink.begin();
                const m_q: u32 = 8192;
                const y_q_stride: u32 = m_q * 4;
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 0);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_q.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 2);
                try enc.setVal(u32, &m_q, 3);
                try enc.setVal(u32, &h, 4);
                try enc.setVal(u32, &y_q_stride, 5);
                try enc.setVal(u32, &x_stride, 6);
                try enc.launch(lb.dec_in_proj, m_q, 64);
            }
            const m_kv: u32 = 512;
            const y_kv_stride: u32 = m_kv * 4;
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 0);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_k.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 2);
                try enc.setVal(u32, &m_kv, 3);
                try enc.setVal(u32, &h, 4);
                try enc.setVal(u32, &y_kv_stride, 5);
                try enc.setVal(u32, &x_stride, 6);
                try enc.launch(lb.dec_in_proj, m_kv, 64);
            }
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 0);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_v.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 2);
                try enc.setVal(u32, &m_kv, 3);
                try enc.setVal(u32, &h, 4);
                try enc.setVal(u32, &y_kv_stride, 5);
                try enc.setVal(u32, &x_stride, 6);
                try enc.launch(lb.dec_in_proj, m_kv, 64);
            }

            // Batched QSA Indexer Q/K BF16 GEMVs (`E9`, `X3`) -> interleaved `[b][640]`
            const idx_q_opt = dctx.maybeTensorRegion("blk.{d}.indexer.q_proj.weight", .{l});
            const has_indexer = idx_q_opt != null;
            if (idx_q_opt) |idx_q_w| {
                {
                    var enc = try sink.begin();
                    const p_iq: GemvBf16Params = .{ .B = b, .M = 512, .K = h, .y_stride_elems = INDEXER_ROW_ELEMS, .x_stride_elems = h };
                    try enc.setBuf(.scratch, @intCast(idx_offs.q_off), 0);
                    try enc.setWeight(idx_q_w, 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                    try enc.setVal(GemvBf16Params, &p_iq, 3);
                    try enc.launch(lb.dec_indexer, 512, 32);
                }
                {
                    var enc = try sink.begin();
                    const p_ik: GemvBf16Params = .{ .B = b, .M = 128, .K = h, .y_stride_elems = INDEXER_ROW_ELEMS, .x_stride_elems = h };
                    try enc.setBuf(.scratch, @intCast(idx_offs.k_off), 0);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.indexer.k_proj.weight", .{l}), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                    try enc.setVal(GemvBf16Params, &p_ik, 3);
                    try enc.launch(lb.dec_indexer, 128, 32);
                }
            }

            // Per-slot isolated stateful QSA RoPE/KV, indexer iprep/pool/score/topk, attn & combine (`E8`, `E9`)
            const qn_w = try dctx.tensorRegion("blk.{d}.attn_q_norm.weight", .{l});
            const kn_w = try dctx.tensorRegion("blk.{d}.attn_k_norm.weight", .{l});
            const iqn_w: ?TensorRegion = if (has_indexer) try dctx.tensorRegion("blk.{d}.indexer.q_norm.weight", .{l}) else null;
            const ikn_w: ?TensorRegion = if (has_indexer) try dctx.tensorRegion("blk.{d}.indexer.k_norm.weight", .{l}) else null;
            const scale: f32 = QSA_ATTN_SCALE;

            for (slot_ids, 0..) |sid, si| {
                const sl = dctx.slots[sid];
                const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, lb.sub_idx) * one_kv_layer);
                const q_row_off: usize = @intCast(mp.scratch_qsa_q_off + @as(u64, si) * 4096 * @sizeOf(f32));
                const g_row_off: usize = @intCast(mp.scratch_qsa_gate_off + @as(u64, si) * 4096 * @sizeOf(f32));
                const qf_row_off: usize = @intCast(mp.scratch_qsa_qfull_off + @as(u64, si) * 8192 * @sizeOf(f32));
                const k_row_off: usize = @intCast(mp.scratch_qsa_k_off + @as(u64, si) * 512 * @sizeOf(f32));
                const v_row_off: usize = @intCast(mp.scratch_qsa_v_off + @as(u64, si) * 512 * @sizeOf(f32));
                const out_row_off: usize = @intCast(mp.scratch_qkv_conv_off + @as(u64, si) * 4096 * @sizeOf(f32));
                const topk_row_off: usize = @intCast(mp.scratch_qsa_topk_off + @as(u64, si) * 1024 * @sizeOf(u32));

                {
                    var enc = try sink.begin();
                    const p_qr: QsaQkRopeParams = .{ .B = 1, .pos0 = sl.pos, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                    try enc.setBuf(.scratch, q_row_off, 0);
                    try enc.setBuf(.scratch, g_row_off, 1);
                    try enc.setBuf(.scratch, qf_row_off, 2);
                    try enc.setBuf(.scratch, k_row_off, 3);
                    try enc.setBuf(.scratch, v_row_off, 4);
                    try enc.setBuf(.state, kv_off, 5);
                    try enc.setBuf(.state, kv_off + one_kv_layer / 2, 6);
                    try enc.setWeight(qn_w, 7);
                    try enc.setWeight(kn_w, 8);
                    try enc.setVal(QsaQkRopeParams, &p_qr, 9);
                    try enc.launch("qs_fusion_qsa_qk_rope_f32", 18, 256);
                }

                if (has_indexer) {
                    const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
                    const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
                    const iqk_row_off: usize = @intCast(mp.scratch_qsa_iqk_off + @as(u64, si) * idx_offs.row_bytes);
                    const iq_row_off: usize = @intCast(mp.scratch_qsa_iq_off + @as(u64, si) * 512 * @sizeOf(f32));
                    const sc_row_off: usize = @intCast(mp.scratch_qsa_scores_off + @as(u64, si) * score_stride * @sizeOf(f32));

                    {
                        var enc = try sink.begin();
                        const p_ip: QsaIprepParams = .{ .B = 1, .pos0 = sl.pos, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                        try enc.setBuf(.scratch, iqk_row_off, 0);
                        try enc.setBuf(.scratch, iq_row_off, 1);
                        try enc.setBuf(.state, ik_off, 2);
                        try enc.setWeight(iqn_w.?, 3);
                        try enc.setWeight(ikn_w.?, 4);
                        try enc.setVal(QsaIprepParams, &p_ip, 5);
                        try enc.launch("qs_fusion_qsa_iprep_f32", 5, 128);
                    }

                    if ((sl.pos + 1) % QSA_POOL_STRIDE == 0) {
                        var enc = try sink.begin();
                        const blk_idx = sl.pos / QSA_POOL_STRIDE;
                        const p_pl: QsaPoolF16Params = .{ .first_block = blk_idx, .n_blocks = 1 };
                        try enc.setBuf(.state, ip_off, 0);
                        try enc.setBuf(.state, ik_off, 1);
                        try enc.setVal(QsaPoolF16Params, &p_pl, 2);
                        try enc.launch("qs_fusion_qsa_pool_f16", 1, 128);
                    }

                    const nv_max = (sl.pos + 1) / QSA_POOL_STRIDE;
                    if (nv_max > QSA_KEEP_BLOCKS) {
                        {
                            var enc = try sink.begin();
                            try enc.setBuf(.scratch, iq_row_off, 0);
                            try enc.setBuf(.state, ip_off, 1);
                            try enc.setBuf(.scratch, sc_row_off, 2);
                            try enc.setVal(u32, &sl.pos, 3);
                            try enc.setVal(u32, &one_tok, 4);
                            try enc.setVal(u32, &score_stride, 5);
                            try enc.setVal(u32, &nv_max, 6);
                            try enc.launch("k_qsa_score", (nv_max + 127) / 128, 128);
                        }
                        {
                            var enc = try sink.begin();
                            try enc.setBuf(.scratch, sc_row_off, 0);
                            try enc.setBuf(.scratch, topk_row_off, 1);
                            try enc.setVal(u32, &sl.pos, 2);
                            try enc.setVal(u32, &one_tok, 3);
                            try enc.setVal(u32, &score_stride, 4);
                            try enc.setVal(u32, &nv_max, 5);
                            try enc.launch("k_qsa_topk", 1, 1024);
                        }
                    }
                }

                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, q_row_off, 0);
                    try enc.setBuf(.state, kv_off, 1);
                    try enc.setBuf(.state, kv_off + one_kv_layer / 2, 2);
                    try enc.setBuf(.scratch, topk_row_off, 3);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_o_off), 4);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_ml_off), 5);
                    try enc.setVal(u32, &sl.pos, 6);
                    try enc.setVal(u32, &one_tok, 7);
                    try enc.setVal(f32, &scale, 8);
                    try enc.launch(lb.dec_core, 2 * QSA_SPLIT_CHUNKS, 256);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, out_row_off, 0);
                    try enc.setBuf(.scratch, g_row_off, 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_o_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_ml_off), 3);
                    try enc.setVal(u32, &sl.pos, 4);
                    try enc.setVal(u32, &one_tok, 5);
                    try enc.launch("k_qsa_combine", 16, 32);
                }
            }

            {
                var enc = try sink.begin();
                const q8_num_elems: u32 = b * 4096;
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 1);
                try enc.setVal(u32, &q8_num_elems, 2);
                try enc.launch("qs_fmt_quant_q8_1_f32", q8_num_elems / 32, 32);
            }
            {
                var enc = try sink.begin();
                const k_out: u32 = 4096;
                const x_out_s: u32 = (k_out / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 0);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_output.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 2);
                try enc.setVal(u32, &h, 3);
                try enc.setVal(u32, &k_out, 4);
                try enc.setVal(u32, &y_stride, 5);
                try enc.setVal(u32, &x_out_s, 6);
                try enc.launch(lb.dec_out_proj, h, 64);
            }
        } else {
            // Batched GDN in-proj QKVZ `[b][12288]`
            {
                var enc = try sink.begin();
                const m_qkvz: u32 = GDN_QKVZ_ROW_ELEMS;
                const y_qkvz_s: u32 = @intCast(GDN_QKVZ_ROW_BYTES);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 0);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.attn_qkv_gate.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 2);
                try enc.setVal(u32, &m_qkvz, 3);
                try enc.setVal(u32, &h, 4);
                try enc.setVal(u32, &y_qkvz_s, 5);
                try enc.setVal(u32, &x_stride, 6);
                try enc.launch(lb.dec_in_proj, m_qkvz, 64);
            }

            // Per-slot isolated conv1d (`B = 1` per slot `si`, strided `[b][12288]` -> packed `[b][8192]`; `E5`, `E8`)
            const conv_w = try dctx.tensorRegion("blk.{d}.ssm_conv1d.weight", .{l});
            for (slot_ids, 0..) |sid, si| {
                var enc = try sink.begin();
                const tok_offs = DispatchGeometry.gdnTokenOffsets(mp, @intCast(si));
                const conv_off: usize = @intCast(dctx.slots[sid].conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
                const p_conv: Conv4SiluParams = .{
                    .B = 1,
                    .channels = GDN_CONV_CHANNELS,
                    .write_checkpoints = 0,
                    .in_row_stride = GDN_QKVZ_ROW_ELEMS,
                    .out_row_stride = GDN_CONV_CHANNELS,
                };
                try enc.setBuf(.scratch, @intCast(tok_offs.qkv_conv_out), 0);
                try enc.setBuf(.scratch, @intCast(tok_offs.qkv_in), 1);
                try enc.setBuf(.state, conv_off, 2);
                try enc.setWeight(conv_w, 3);
                try enc.setBuf(.state, conv_off, 4);
                try enc.setVal(Conv4SiluParams, &p_conv, 5);
                try enc.launch("qs_fusion_conv4_silu_f32", GDN_CONV_CHANNELS / 256, 256);
            }

            // Batched GDN beta/alpha (`Q8_0`, table-driven `lb.dec_gdn_ba`; `E10`, `X3`)
            {
                var enc = try sink.begin();
                const m_ba: u32 = 64;
                const y_ba_s: u32 = m_ba * 4;
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 0);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_beta_alpha.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 2);
                try enc.setVal(u32, &m_ba, 3);
                try enc.setVal(u32, &h, 4);
                try enc.setVal(u32, &y_ba_s, 5);
                try enc.setVal(u32, &x_stride, 6);
                try enc.launch(lb.dec_gdn_ba, m_ba, 64);
            }

            // Multi-slot continuous-batching GDN step (`k_delta128_cb` dispatched in groups of up to 4 slots; `X1`)
            const gdn_z = DispatchGeometry.gdnTokenOffsets(mp, 0);
            const dt_bias_w = try dctx.tensorRegion("blk.{d}.ssm_dt.bias", .{l});
            const ssm_a_w = try dctx.tensorRegion("blk.{d}.ssm_a", .{l});
            const ssm_norm_w = try dctx.tensorRegion("blk.{d}.ssm_norm.weight", .{l});
            const mix_q8_row_bytes: u64 = (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
            var g0: usize = 0;
            while (g0 < slot_ids.len) : (g0 += MAX_CB_DECODE_SLOTS) {
                const sub_b: u32 = @intCast(@min(@as(usize, MAX_CB_DECODE_SLOTS), slot_ids.len - g0));
                const g_mix_q8: usize = @intCast(mp.scratch_mix_q8_off + @as(u64, g0) * mix_q8_row_bytes);
                const g_qkv_conv: usize = @intCast(mp.scratch_qkv_conv_off + @as(u64, g0) * GDN_CONV_CHANNELS * @sizeOf(f32));
                const g_z_off: usize = @intCast(gdn_z.z_base + @as(u64, g0) * GDN_QKVZ_ROW_BYTES);
                const g_ba_off: usize = @intCast(mp.scratch_ba_off + @as(u64, g0) * 64 * @sizeOf(f32));
                const s0_off: usize = @intCast(dctx.slots[slot_ids[g0]].gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);

                var enc = try sink.begin();
                try enc.setBuf(.scratch, g_mix_q8, 0);
                try enc.setBuf(.scratch, g_qkv_conv, 1);
                try enc.setBuf(.scratch, g_z_off, 2);
                try enc.setBuf(.scratch, g_ba_off, 3);
                try enc.setBuf(.state, s0_off, 4);
                try enc.setWeight(dt_bias_w, 5);
                try enc.setWeight(ssm_a_w, 6);
                try enc.setWeight(ssm_norm_w, 7);
                for (0..MAX_CB_DECODE_SLOTS) |si| {
                    const sid = if (si < sub_b) slot_ids[g0 + si] else slot_ids[g0];
                    const s_off: usize = @intCast(dctx.slots[sid].gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
                    try enc.setBuf(.state, s_off, @intCast(8 + si));
                }
                try enc.launch(lb.dec_core, sub_b * 256, 32);
            }

            {
                var enc = try sink.begin();
                const p_ng: GdnNormGateQ8Params = .{
                    .B = b,
                    .v_heads = GDN_V_HEADS,
                    .out_row_stride_elems = GDN_CONV_CHANNELS,
                    .out_offset_elems = 4096,
                    .z_row_stride_elems = gdn_z.z_stride_elems,
                    .out_q8_row_stride_bytes = @intCast(mix_q8_row_bytes),
                    .eps = RMS_EPS_QWEN4,
                    ._pad = 0,
                };
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setWeight(ssm_norm_w, 1);
                try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 3);
                try enc.setVal(GdnNormGateQ8Params, &p_ng, 4);
                try enc.launch("qs_fusion_gdn_norm_gate_q8_f32", b * GDN_V_HEADS, 32);
            }
            {
                var enc = try sink.begin();
                const k_out: u32 = 4096;
                const x_out_s: u32 = (k_out / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 0);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ssm_out.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 2);
                try enc.setVal(u32, &h, 3);
                try enc.setVal(u32, &k_out, 4);
                try enc.setVal(u32, &y_stride, 5);
                try enc.setVal(u32, &x_out_s, 6);
                try enc.launch(lb.dec_out_proj, h, 64);
            }
        }

        // Optional PLE step in decode (`E7`, per-slot isolated `ple_conv_add` `E8`, table-driven `lb.dec_ple` `X3`)
        if (lb.is_ple and dctx.gguf_index.has_ple_table) {
            if (dctx.maybeTensorRegion("blk.{d}.ple_key.weight", .{l})) |ple_k_w| {
                {
                    var enc = try sink.begin();
                    const p_pk: GemvBf16Params = .{ .B = b, .M = ple_channels, .K = h, .y_stride_elems = ple_channels, .x_stride_elems = h };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 0);
                    try enc.setWeight(ple_k_w, 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_emb_off), 2);
                    try enc.setVal(GemvBf16Params, &p_pk, 3);
                    try enc.launch(lb.dec_ple, ple_channels, 32);
                }
                {
                    var enc = try sink.begin();
                    const p_pv: GemvBf16Params = .{ .B = b, .M = h, .K = h, .y_stride_elems = h, .x_stride_elems = h };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 0);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.ple_value.weight", .{l}), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_emb_off), 2);
                    try enc.setVal(GemvBf16Params, &p_pv, 3);
                    try enc.launch(lb.dec_ple, h, 32);
                }
                {
                    var enc = try sink.begin();
                    const p_pg: PleGateParams = .{ .B = b, .dim = h };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 3);
                    try enc.setVal(PleGateParams, &p_pg, 4);
                    try enc.launch("qs_fusion_ple_gate_f32", b * 4, 256);
                }
                if (dctx.maybeTensorRegion("blk.{d}.ple_conv1d.weight", .{l})) |ple_cw| {
                    const row_bytes: usize = @as(usize, ple_channels) * @sizeOf(f32);
                    for (slot_ids, 0..) |sid, si| {
                        var enc = try sink.begin();
                        const ple_st_off: usize = @intCast(dctx.slots[sid].ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                        const shift: usize = si * row_bytes;
                        const p_pc: PleConvAddParams = .{ .B = 1, .channels = ple_channels, .write_checkpoints = 0, ._pad = 0 };
                        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off + shift), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off + shift), 1);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off + shift), 2);
                        try enc.setBuf(.state, ple_st_off, 3);
                        try enc.setWeight(ple_cw, 4);
                        try enc.setBuf(.state, ple_st_off, 5);
                        try enc.setVal(PleConvAddParams, &p_pc, 6);
                        try enc.launch("qs_fusion_ple_conv_add_f32", ple_channels / 256, 256);
                    }
                }
            }
        }

        // Combine attention/GDN output into HC streams + next grouped RMSNorm
        {
            var enc = try sink.begin();
            const p_c1: HcCombNormQ8Params = .{
                .B = b,
                .dim = h,
                .inject_stride_elems = 512,
                .shexp_gate_stride_elems = 4,
                .has_shexp = 0,
                .eps = RMS_EPS_QWEN4,
                ._pad0 = 0,
                ._pad1 = 0,
            };
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
            try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 4);
            try enc.setWeight(try dctx.tensorRegion("blk.{d}.hc_ffn_norm.weight", .{l}), 5);
            try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 6);
            try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
            try enc.setVal(HcCombNormQ8Params, &p_c1, 8);
            try enc.launch("qs_fusion_hc_comb_norm_q8_f32", b * 4, 256);
        }

        if (dctx.cfg.isMoe()) {
            try encodeHcPreMixWith(
                dctx,
                sink,
                l,
                b,
                false,
                "hc_ffn_norm.weight",
                "hc_ffn_down_inject.weight",
                "hc_ffn_up.weight",
                lb.dec_hc_ffn_dn,
                lb.dec_hc_ffn_up,
            );

            {
                var enc = try sink.begin();
                const p_rg: GemvBf16Params = .{ .B = b, .M = MOE_EXPERTS, .K = h, .y_stride_elems = MOE_EXPERTS, .x_stride_elems = h };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 0);
                try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_gate_inp.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                try enc.setVal(GemvBf16Params, &p_rg, 3);
                try enc.launch(lb.dec_router, MOE_EXPERTS, 32);
            }
            {
                var enc = try sink.begin();
                const p_rt: MoeRouterParams = .{ .B = b };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 2);
                try enc.setVal(MoeRouterParams, &p_rt, 3);
                try enc.launch("qs_fusion_moe_router_f32", b, 256);
            }
            {
                var enc = try sink.begin();
                const p_dd: MoeDedupParams = .{ .B = b, .K = MOE_TOPK, .out_cap = 64, ._pad = 0 };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 256), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 512), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 768), 4);
                try enc.setVal(MoeDedupParams, &p_dd, 5);
                try enc.launch("qs_fusion_moe_dedup_u32", 1, 32);
            }

            const gu_gate_w = try dctx.tensorRegion("blk.{d}.ffn_gate_exps.weight", .{l});
            const gu_up_w = try dctx.tensorRegion("blk.{d}.ffn_up_exps.weight", .{l});
            const dn_w = try dctx.tensorRegion("blk.{d}.ffn_down_exps.weight", .{l});
            const gu_exp_stride: u32 = @intCast(gu_gate_w.len / MOE_EXPERTS);
            const dn_exp_stride: u32 = @intCast(dn_w.len / MOE_EXPERTS);

            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 0);
                try enc.setWeight(gu_gate_w, 1);
                try enc.setWeight(gu_up_w, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 256), 5);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 512), 6);
                try enc.setVal(u32, &h, 7);
                try enc.setVal(u32, &gu_exp_stride, 8);
                try enc.launch(lb.dec_moe_gu, 64 * 16, 256);
            }
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 0);
                try enc.setWeight(dn_w, 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 256), 5);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 512), 6);
                try enc.setVal(u32, &dn_exp_stride, 7);
                try enc.setVal(u32, &exp_stride_zero, 8);
                try enc.launch(lb.dec_moe_dn, h, 32);
            }

            var has_shexp: u32 = 0;
            if (dctx.maybeTensorRegion("blk.{d}.ffn_gate_shexp.weight", .{l})) |sg_w| {
                has_shexp = 1;
                {
                    var enc = try sink.begin();
                    const y_shexp_stride: u32 = 512 * 4;
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 0);
                    try enc.setWeight(sg_w, 1);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_up_shexp.weight", .{l}), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
                    try enc.setVal(u32, &y_shexp_stride, 4);
                    try enc.setVal(u32, &x_stride, 5);
                    try enc.launch(lb.dec_shexp_gu, 512, 64);
                }
                {
                    var enc = try sink.begin();
                    const q8_num_elems: u32 = b * 512;
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 1);
                    try enc.setVal(u32, &q8_num_elems, 2);
                    try enc.launch("qs_fmt_quant_q8_1_f32", q8_num_elems / 32, 32);
                }
                {
                    var enc = try sink.begin();
                    const k_sh: u32 = 512;
                    const x_sh_s: u32 = (k_sh / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 0);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_down_shexp.weight", .{l}), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 2);
                    try enc.setVal(u32, &h, 3);
                    try enc.setVal(u32, &k_sh, 4);
                    try enc.setVal(u32, &y_stride, 5);
                    try enc.setVal(u32, &x_sh_s, 6);
                    try enc.launch(lb.dec_shexp_dn, DispatchGeometry.decodeShexpDnGrid(h), 32);
                }
                {
                    var enc = try sink.begin();
                    const p_rd: RowDotParams = .{ .B = b, .K = h, .out_stride_elems = 4 };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 1);
                    try enc.setWeight(try dctx.tensorRegion("blk.{d}.ffn_gate_inp_shexp.weight", .{l}), 2);
                    try enc.setVal(RowDotParams, &p_rd, 3);
                    try enc.launch("qs_fusion_rowdot_f32", b, 256);
                }
            }

            {
                var enc = try sink.begin();
                const next_norm_w = if (l + 1 < dctx.cfg.num_hidden_layers)
                    try dctx.tensorRegion("blk.{d}.hc_attn_norm.weight", .{l + 1})
                else
                    try dctx.tensorRegion("output_hc_norm.weight", .{});
                const p_c2: HcCombNormQ8Params = .{
                    .B = b,
                    .dim = h,
                    .inject_stride_elems = 512,
                    .shexp_gate_stride_elems = 4,
                    .has_shexp = has_shexp,
                    .eps = RMS_EPS_QWEN4,
                    ._pad0 = 0,
                    ._pad1 = 0,
                };
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 4);
                try enc.setWeight(next_norm_w, 5);
                try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 6);
                try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
                try enc.setVal(HcCombNormQ8Params, &p_c2, 8);
                try enc.launch("qs_fusion_hc_comb_norm_q8_f32", b * 4, 256);
            }
        }
    }

    try encodeFinalLmHeadWith(dctx, sink, 0, b);
}

// ── Headless Unit Tests (0 GPU calls — CI safe on macOS & Linux) ─────────────

const RecordedBuf = struct {
    kind: BufKind,
    off: usize,
    kernarg_off: usize,
};

const RecordedDispatch = struct {
    kernel: []const u8,
    grid_x: u32,
    wg_x: u32,
    kernarg: [160]u8 = @splat(0),
    kernarg_len: usize = 0,
    buf_slots: [16]?RecordedBuf = @splat(null),

    fn readU32(self: *const RecordedDispatch, byte_off: usize) u32 {
        return std.mem.readInt(u32, self.kernarg[byte_off..][0..4], .little);
    }
};

const RecordingSink = struct {
    allocator: Allocator,
    dctx: *const DispatchContext,
    arenas: rdna_contracts.ArenaBounds,
    records: std.ArrayList(RecordedDispatch) = .empty,

    const Enc = struct {
        sink: *RecordingSink,
        slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{}),

        pub fn setBuf(self: *Enc, kind: BufKind, off: usize, slot: u32) RdnaExecutorError!void {
            if (slot >= rdna_contracts.MAX_SLOTS or kind == .weights) return error.InvalidShape;
            const region_len: u64 = switch (kind) {
                .weights => unreachable,
                .state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                .scratch => self.sink.dctx.mem_plan.scratchRegionRemaining(@intCast(off)),
            };
            self.slots[slot] = rdna_contracts.BoundSlot.buffer(kind, @intCast(off), region_len);
        }

        pub fn setWeight(self: *Enc, w: TensorRegion, slot: u32) RdnaExecutorError!void {
            if (slot >= rdna_contracts.MAX_SLOTS) return error.InvalidShape;
            self.slots[slot] = rdna_contracts.BoundSlot.buffer(.weights, @intCast(w.off), w.len);
        }

        pub fn setVal(self: *Enc, comptime T: type, ptr: *const T, slot: u32) RdnaExecutorError!void {
            if (slot >= rdna_contracts.MAX_SLOTS) return error.InvalidShape;
            self.slots[slot] = rdna_contracts.BoundSlot.value(T, ptr);
        }

        pub fn launch(self: *Enc, name: []const u8, grid_x: u32, wg_x: u32) RdnaExecutorError!void {
            // Every dispatched kernel name MUST be in REQUIRED_HSACO_KERNELS.
            var found = false;
            for (REQUIRED_HSACO_KERNELS) |req| {
                if (std.mem.eql(u8, req, name)) {
                    found = true;
                    break;
                }
            }
            if (!found) return error.KernelSymbolMissing;

            // Validate every bound buffer offset, byte extent, alignment, writeability, and overlap
            // through the EXACT same per-kernel op_contract validator used by LiveHsaSink (#108).
            const val = try rdna_contracts.validateDispatch(name, self.sink.arenas, &self.slots, grid_x, wg_x);
            try op_contract.checkBind(val.ticket(), op_contract.pipelineKernelId(name));

            var rec: RecordedDispatch = .{ .kernel = name, .grid_x = grid_x, .wg_x = wg_x };
            var max_slot_plus1: usize = 0;
            for (self.slots, 0..) |s, i| if (s.bound) {
                max_slot_plus1 = i + 1;
            };
            var cur: usize = 0;
            for (0..max_slot_plus1) |i| {
                const s = self.slots[i];
                if (!s.bound) return error.InvalidShape;
                const al: usize = if (s.is_buf or s.len >= 8) 8 else if (s.len >= 4) 4 else if (s.len >= 2) 2 else 1;
                cur = std.mem.alignForward(usize, cur, al);
                if (cur + s.len > rec.kernarg.len) return error.InvalidShape;
                if (s.is_buf) {
                    const addr: u64 = (@as(u64, @intFromEnum(s.kind) + 1) << 40) | s.off;
                    std.mem.writeInt(u64, rec.kernarg[cur..][0..8], addr, .little);
                    rec.buf_slots[i] = .{ .kind = s.kind, .off = @intCast(s.off), .kernarg_off = cur };
                } else {
                    @memcpy(rec.kernarg[cur .. cur + s.len], s.bytes[0..s.len]);
                }
                cur += s.len;
            }
            rec.kernarg_len = cur;
            try self.sink.records.append(self.sink.allocator, rec);
        }
    };

    pub fn deinit(self: *RecordingSink) void {
        self.records.deinit(self.allocator);
    }

    pub fn begin(self: *RecordingSink) RdnaExecutorError!Enc {
        return .{ .sink = self };
    }
};

fn buildSyntheticDispatchFixture(
    allocator: Allocator,
    arch: RdnaArch,
    n_slots: u32,
) !struct {
    cfg: config.Config,
    arch: RdnaArch,
    mp: RdnaMemoryPlan,
    weights_cap: u64,
    idx: gguf.GgufIndex,
    offsets: std.StringHashMapUnmanaged(usize),
    bindings: []LayerKernelBinding,
    final_binding: FinalKernelBinding,
    slots: []SlotState,

    fn deinit(self: *@This(), a: Allocator) void {
        a.free(self.slots);
        a.free(self.bindings);
        self.offsets.deinit(a);
        var it = self.idx.tensors.keyIterator();
        while (it.next()) |k| a.free(k.*);
        self.idx.tensors.deinit(a);
    }

    fn arenas(self: *const @This()) rdna_contracts.ArenaBounds {
        return .{
            .weights_id = 0x1000,
            .weights_cap = self.weights_cap,
            .state_id = 0x2000,
            .state_cap = self.mp.per_slot_total_bytes * self.slots.len,
            .scratch_id = 0x3000,
            .scratch_cap = self.mp.scratch_bytes,
        };
    }

    fn dctx(self: *const @This()) DispatchContext {
        return .{
            .cfg = self.cfg,
            .arch = self.arch,
            .context_window = 4096,
            .prefill_chunk = 512,
            .mem_plan = self.mp,
            .tensor_offsets = &self.offsets,
            .gguf_index = &self.idx,
            .layer_bindings = self.bindings,
            .final_binding = self.final_binding,
            .slots = self.slots,
        };
    }
} {
    const cfg: config.Config = .{
        .pack_format = .rdna_gguf,
        .hidden_size = 2048,
        .num_hidden_layers = 2,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .vocab_size = 248_320,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .full_attention_interval = 2, // l=0 GDN, l=1 Full-Attn QSA + PLE
        .has_ple = true,
    };
    const mp = computeRdnaMemoryPlan(cfg, 4096, 512, n_slots);

    var idx: gguf.GgufIndex = .{
        .allocator = allocator,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .has_ple_table = true,
        .has_mtp_tensors = false,
        .has_dflash2_tensors = false,
    };
    var offsets: std.StringHashMapUnmanaged(usize) = .empty;
    var next_off: u64 = 4096;

    const add = struct {
        fn put(a: Allocator, ix: *gguf.GgufIndex, offs: *std.StringHashMapUnmanaged(usize), cur: *u64, name: []const u8, gt: gguf.GgmlType, byte_len: u64) !void {
            const dup = try a.dupe(u8, name);
            try ix.tensors.put(a, dup, .{
                .name = dup,
                .n_dims = 2,
                .dims = .{ 2048, 256, 1, 1 },
                .ggml_type = gt,
                .data_offset = 0,
                .byte_len = byte_len,
                .shard_index = 0,
            });
            cur.* = alignUp(cur.*, 256);
            try offs.put(a, dup, @intCast(cur.*));
            cur.* += byte_len;
        }
    }.put;

    try add(allocator, &idx, &offsets, &next_off, "token_embd.weight", .q5_k, 1024);
    try add(allocator, &idx, &offsets, &next_off, "per_layer_token_embd.weight", .q5_k, 1024);
    try add(allocator, &idx, &offsets, &next_off, "output_hc_norm.weight", .f32, 8192 * 4);
    try add(allocator, &idx, &offsets, &next_off, "output_hc_down.weight", .q8_0, 256 * 256 * 34);
    try add(allocator, &idx, &offsets, &next_off, "output_hc_up.weight", .q8_0, 8192 * 8 * 34);
    try add(allocator, &idx, &offsets, &next_off, "output.weight", .q4_0, 248_320 * 64 * 18);

    var nb: [128]u8 = undefined;
    for (0..2) |l| {
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_norm.weight", .{l}), .f32, 8192 * 4);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_down_inject.weight", .{l}), .q8_0, 260 * 256 * 34);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_up.weight", .{l}), .q8_0, 8192 * 8 * 34);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_norm.weight", .{l}), .f32, 8192 * 4);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_down_inject.weight", .{l}), .q8_0, 260 * 256 * 34);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_up.weight", .{l}), .q8_0, 8192 * 8 * 34);
        if (l == 0) {
            try add(allocator, &idx, &offsets, &next_off, "blk.0.attn_qkv_gate.weight", .q4_0, 12288 * 64 * 18);
            try add(allocator, &idx, &offsets, &next_off, "blk.0.ssm_beta_alpha.weight", .q8_0, 64 * 64 * 34);
            try add(allocator, &idx, &offsets, &next_off, "blk.0.ssm_conv1d.weight", .f32, 4 * 8192 * 4);
            try add(allocator, &idx, &offsets, &next_off, "blk.0.ssm_out.weight", .q4_0, 2048 * 128 * 18);
            try add(allocator, &idx, &offsets, &next_off, "blk.0.ssm_dt.bias", .f32, 32 * 4);
            try add(allocator, &idx, &offsets, &next_off, "blk.0.ssm_a", .f32, 32 * 4);
            try add(allocator, &idx, &offsets, &next_off, "blk.0.ssm_norm.weight", .f32, 128 * 4);
        } else {
            try add(allocator, &idx, &offsets, &next_off, "blk.1.attn_q.weight", .q4_0, 8192 * 64 * 18);
            try add(allocator, &idx, &offsets, &next_off, "blk.1.attn_k.weight", .q4_0, 512 * 64 * 18);
            try add(allocator, &idx, &offsets, &next_off, "blk.1.attn_v.weight", .q4_0, 512 * 64 * 18);
            try add(allocator, &idx, &offsets, &next_off, "blk.1.attn_output.weight", .q4_0, 2048 * 128 * 18);
            try add(allocator, &idx, &offsets, &next_off, "blk.1.attn_q_norm.weight", .f32, 256 * 4);
            try add(allocator, &idx, &offsets, &next_off, "blk.1.attn_k_norm.weight", .f32, 256 * 4);
            try add(allocator, &idx, &offsets, &next_off, "blk.1.indexer.q_proj.weight", .bf16, 512 * 2048 * 2);
            try add(allocator, &idx, &offsets, &next_off, "blk.1.indexer.k_proj.weight", .bf16, 128 * 2048 * 2);
            try add(allocator, &idx, &offsets, &next_off, "blk.1.indexer.q_norm.weight", .f32, 128 * 4);
            try add(allocator, &idx, &offsets, &next_off, "blk.1.indexer.k_norm.weight", .f32, 128 * 4);
        }
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ple_key.weight", .{l}), .bf16, 8192 * 2048 * 2);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ple_value.weight", .{l}), .bf16, 2048 * 2048 * 2);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ple_conv1d.weight", .{l}), .f16, 4 * 8192 * 2);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{l}), .bf16, 256 * 2048 * 2);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_exps.weight", .{l}), if (l == 0) .iq4_xs else .q4_k, if (l == 0) 256 * 557_056 else 256 * 589_824);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_exps.weight", .{l}), if (l == 0) .iq4_xs else .q4_k, if (l == 0) 256 * 557_056 else 256 * 589_824);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_exps.weight", .{l}), if (l == 0) .q5_k else .q6_k, if (l == 0) 256 * 720_896 else 256 * 860_160);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), .f32, 2048 * 4);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_shexp.weight", .{l}), .q4_0, 512 * 64 * 18);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_shexp.weight", .{l}), .q4_0, 512 * 64 * 18);
        try add(allocator, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_shexp.weight", .{l}), .q4_0, 2048 * 16 * 18);
    }

    const bindings = try allocator.alloc(LayerKernelBinding, 2);
    bindings[0] = try resolveLayerKernels(cfg, arch, 0, 0, .{ .moe_gu = .iq4_xs, .moe_dn = .q5_k });
    bindings[1] = try resolveLayerKernels(cfg, arch, 1, 0, .{ .moe_gu = .q4_k, .moe_dn = .q6_k });
    bindings[1].ple_idx = 0;
    const final_binding = try resolveFinalKernels(.q8_0, .q8_0, .q4_0);

    const slots = try allocator.alloc(SlotState, n_slots);
    initSlotStates(mp, slots);

    return .{
        .cfg = cfg,
        .arch = arch,
        .mp = mp,
        .weights_cap = alignUp(next_off, 65_536),
        .idx = idx,
        .offsets = offsets,
        .bindings = bindings,
        .final_binding = final_binding,
        .slots = slots,
    };
}

test "rdna_executor: memory plan, 68-kernel closure, and fail-closed E1-E11/N1/X1-X3 contracts" {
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
    const plan = computeRdnaMemoryPlan(cfg, 32768, 512, 2);

    // #69 P0-1: embStageBufElems must accommodate MAX_DECODE_BATCH=8 even when prefill_chunk < 8.
    try std.testing.expectEqual(@as(usize, MAX_DECODE_BATCH) * 2048, RdnaExecutor.embStageBufElems(1, 2048));
    try std.testing.expectEqual(@as(usize, MAX_DECODE_BATCH) * 2048, RdnaExecutor.embStageBufElems(4, 2048));
    try std.testing.expectEqual(@as(usize, 512) * 2048, RdnaExecutor.embStageBufElems(512, 2048));

    // #69 P0-2: prefillSubChunkLen clamps to MAX_PREFILL_CHUNK and slices >512 cleanly.
    try std.testing.expectEqual(@as(usize, 512), RdnaExecutor.prefillSubChunkLen(1100, 2048));
    try std.testing.expectEqual(@as(usize, 512), RdnaExecutor.prefillSubChunkLen(588, 2048));
    try std.testing.expectEqual(@as(usize, 76), RdnaExecutor.prefillSubChunkLen(76, 2048));

    // #69 P0-3: single-owner slot budget in routes/rdna/plan.zig matches computeRdnaMemoryPlan exactly.
    const route_budget = rdna_plan.estimateRdnaSlotBudget(cfg, 32768);
    try std.testing.expectEqual(plan.per_slot_total_bytes, route_budget.totalBytes());
    try std.testing.expectEqual(plan.per_slot_kv_bytes, route_budget.kv_cache_bytes);

    // X1: concurrency cap matches MAX_DECODE_BATCH = 8 (refuses > 8 at open).
    try std.testing.expectEqual(@as(u32, 1), try validateConcurrency(0));
    try std.testing.expectEqual(@as(u32, 8), try validateConcurrency(8));
    try std.testing.expectError(error.BatchTooLarge, validateConcurrency(9));

    // X2: resetSlotWith propagates HSA zeroing errors without mutating slot state.
    var test_slots: [2]SlotState = undefined;
    initSlotStates(plan, &test_slots);
    test_slots[0].pos = 42;
    test_slots[0].active = true;
    const FailZero = struct {
        fn zero(_: u8, _: u64, _: u64) RdnaExecutorError!void {
            return error.RdnaHsaUnavailable;
        }
    };
    try std.testing.expectError(error.RdnaHsaUnavailable, resetSlotWith(&test_slots, plan, 0, @as(u8, 0), FailZero.zero));
    try std.testing.expectEqual(@as(u32, 42), test_slots[0].pos);
    try std.testing.expect(test_slots[0].active);

    // X3 & E10-E11: every weight-consuming role resolves strictly from GGUF tensor types and fails closed.
    const l0_q5k = try resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .moe_gu = .q5_k, .moe_dn = .q6_k });
    try std.testing.expectEqualStrings("pf_gemm_moe_gu_q5k_c512", l0_q5k.pf_moe_gu);
    try std.testing.expectEqualStrings("pf_gemm_moe_dn_q6k_c512", l0_q5k.pf_moe_dn);
    try std.testing.expectEqualStrings("k_gemv_q8_b8_fast", l0_q5k.dec_gdn_ba);
    const l20_iq4 = try resolveLayerKernels(cfg, .gfx1151, 20, 0, .{ .moe_gu = .iq4_xs, .moe_dn = .q5_k });
    try std.testing.expectEqualStrings("pf_gemm_moe_gu_iq4xs_c512", l20_iq4.pf_moe_gu);
    try std.testing.expectEqualStrings("pf_gemm_moe_dn_q5k_c512", l20_iq4.pf_moe_dn);

    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .gdn_ba = .bf16 }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 3, 0, .{ .in_proj = .q5_k }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .hc_attn_dn = .q4_0 }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .hc_ffn_up = .bf16 }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .router = .q8_0 }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .shexp_dn = .q6_k }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveFinalKernels(.q8_0, .q8_0, .q6_k));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveFinalKernels(.q4_0, .q8_0, .q4_0));

    // N1: Fail-closed rewindSlot window enforcement.
    const sl_idle: SlotState = .{ .pos = 10, .active = true, .verify_base_pos = 0, .verify_len = 0 };
    try std.testing.expectEqual(@as(?u32, null), try DispatchGeometry.validateRewindTarget(sl_idle, 0));
    try std.testing.expectError(error.RewindOutOfVerifyWindow, DispatchGeometry.validateRewindTarget(sl_idle, 7));
    const sl_ver: SlotState = .{ .pos = 14, .active = true, .verify_base_pos = 10, .verify_len = 4 };
    try std.testing.expectEqual(@as(?u32, 3), try DispatchGeometry.validateRewindTarget(sl_ver, 13));
    try std.testing.expectError(error.RewindOutOfVerifyWindow, DispatchGeometry.validateRewindTarget(sl_ver, 9));
}

test "rdna_executor: X4 recording encoder proves real prefill c=3, PLE c=12 micro-chunks, verify c=4, and decode B=2/B=5" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 5);
    defer fx.deinit(a);
    const mp = fx.mp;

    // 1. REAL PREFILL c = 3 (GDN l=0 + Full-Attn QSA l=1 + PLE + Indexer + MoE + Shexp + LM Head)
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 3, 0, true, false);

        const findFirst = struct {
            fn f(recs: []const RecordedDispatch, name: []const u8) ?*const RecordedDispatch {
                for (recs) |*r| if (std.mem.eql(u8, r.kernel, name)) return r;
                return null;
            }
        }.f;

        // Verify exact grids, WG sizes, non-overlapping buffer offsets, and packed HSA kernargs!
        const r_hc_dn = findFirst(sink.records.items, "pf_gemm_hc_dn_c512").?;
        try std.testing.expectEqual(@as(u32, 80), r_hc_dn.grid_x);
        try std.testing.expectEqual(@as(u32, 128), r_hc_dn.wg_x);
        try std.testing.expectEqual(@as(u32, 3), r_hc_dn.readU32(0x08));

        const r_hc_up = findFirst(sink.records.items, "pf_gemm_hc_up_c512").?;
        try std.testing.expectEqual(@as(u32, 2048), r_hc_up.grid_x);

        const r_gdn_in = findFirst(sink.records.items, "pf_gemm_gdn_in_c512").?;
        try std.testing.expectEqual(@as(u32, 1536), r_gdn_in.grid_x);

        // E5 + A2: single-dispatch conv4_silu with B=3, channels=8192, in_row_stride=12288, out_row_stride=8192
        const r_conv = findFirst(sink.records.items, "qs_fusion_conv4_silu_f32").?;
        try std.testing.expectEqual(@as(u32, 32), r_conv.grid_x);
        try std.testing.expectEqual(@as(u32, 256), r_conv.wg_x);
        try std.testing.expectEqual(@as(usize, 40 + 32), r_conv.kernarg_len);
        try std.testing.expectEqual(@as(u32, 3), r_conv.readU32(40)); // B
        try std.testing.expectEqual(@as(u32, 8192), r_conv.readU32(44)); // channels
        try std.testing.expectEqual(@as(u32, 0), r_conv.readU32(48)); // write_checkpoints
        try std.testing.expectEqual(@as(u32, 12288), r_conv.readU32(52)); // in_row_stride
        try std.testing.expectEqual(@as(u32, 8192), r_conv.readU32(56)); // out_row_stride

        const r_gdn_ba = findFirst(sink.records.items, "pf_gemm_gdn_ba_c512").?;
        try std.testing.expectEqual(@as(u32, 16), r_gdn_ba.grid_x);

        const r_gdn = findFirst(sink.records.items, "pf_gdn_scan").?;
        try std.testing.expectEqual(@as(u32, 64), r_gdn.grid_x);
        try std.testing.expectEqual(@as(u32, 64), r_gdn.wg_x);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_qkv_off + 32_768)), r_gdn.buf_slots[2].?.off);

        // E1 + E7: 2-output 6-slot PLE GEMM (grid 2560, kernarg offsets 0x00, 0x08, 0x10, 0x18, 0x20, 0x28)
        const r_ple = findFirst(sink.records.items, "pf_gemm_bf16_ple_c512").?;
        try std.testing.expectEqual(@as(u32, 2560), r_ple.grid_x);
        try std.testing.expectEqual(@as(usize, 0x18), r_ple.buf_slots[3].?.kernarg_off);
        try std.testing.expectEqual(@as(usize, 0x28), r_ple.buf_slots[5].?.kernarg_off);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_ple_key_off)), r_ple.buf_slots[3].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_ple_val_off)), r_ple.buf_slots[5].?.off);

        // E3: MoE group tile lists inside einfo+{0x800, 0x1000, 0x3000}, gu grid=192, dn grid=768, combine wg=256
        const r_mg = findFirst(sink.records.items, "qs_fusion_pf_gemm_moe_group_u32").?;
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_moe_einfo_off + 0x800)), r_mg.buf_slots[6].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_moe_einfo_off + 0x1000)), r_mg.buf_slots[7].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_moe_einfo_off + 0x3000)), r_mg.buf_slots[8].?.off);

        const r_mgu = findFirst(sink.records.items, "pf_gemm_moe_gu_iq4xs_c512").?;
        try std.testing.expectEqual(@as(u32, 192), r_mgu.grid_x);
        try std.testing.expectEqual(@as(u32, 128), r_mgu.wg_x);
        const r_mdn = findFirst(sink.records.items, "pf_gemm_moe_dn_q5k_c512").?;
        try std.testing.expectEqual(@as(u32, 768), r_mdn.grid_x);
        const r_mcb = findFirst(sink.records.items, "pf_gemm_moe_combine").?;
        try std.testing.expectEqual(@as(u32, 3), r_mcb.grid_x);
        try std.testing.expectEqual(@as(u32, 256), r_mcb.wg_x);

        // E4: QSA Q/K/V scratch ranges strictly non-overlapping for c=3
        const r_qsa_in = findFirst(sink.records.items, "pf_gemm_qsa_in_c512").?;
        try std.testing.expectEqual(@as(u32, 1152), r_qsa_in.grid_x);
        const q_off = r_qsa_in.buf_slots[3].?.off;
        const k_off = r_qsa_in.buf_slots[5].?.off;
        const v_off = r_qsa_in.buf_slots[7].?.off;
        try std.testing.expect(q_off + 3 * 8192 * 4 <= k_off);
        try std.testing.expect(k_off + 3 * 512 * 4 <= v_off);

        const r_qk = findFirst(sink.records.items, "qs_fusion_qsa_qk_rope_f32").?;
        try std.testing.expectEqual(@as(u32, 3 * 18), r_qk.grid_x);
        try std.testing.expectEqual(@as(u32, 256), r_qk.wg_x);

        // E6: Indexer K output sits at iqk_off + 2048 inside [c][640]
        const r_idx = findFirst(sink.records.items, "pf_gemm_bf16_indexer_c512").?;
        try std.testing.expectEqual(@as(u32, 160), r_idx.grid_x);
        try std.testing.expectEqual(r_idx.buf_slots[3].?.off + 2048, r_idx.buf_slots[5].?.off);

        // Shared expert grids (128 / 256)
        try std.testing.expectEqual(@as(u32, 128), findFirst(sink.records.items, "pf_gemm_shexp_gu_c512").?.grid_x);
        try std.testing.expectEqual(@as(u32, 256), findFirst(sink.records.items, "pf_gemm_shexp_dn_c512").?.grid_x);
    }

    // 2. REAL PREFILL c = 12 PLE micro-chunking (2 dispatches per PLE layer: B=8 @ +0, B=4 @ +8*8192*4)
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 12, 0, false, false);

        var ple_recs: [8]*const RecordedDispatch = undefined;
        var n_ple: usize = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "qs_fusion_ple_conv_add_f32")) {
                ple_recs[n_ple] = r;
                n_ple += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 2), n_ple); // 1 PLE layer (l=1) x 2 micro-chunks
        try std.testing.expectEqual(@as(u32, 8), ple_recs[0].readU32(48)); // sub_b = 8
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_hc_off)), ple_recs[0].buf_slots[0].?.off);
        try std.testing.expectEqual(@as(u32, 4), ple_recs[1].readU32(48)); // sub_b = 4
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_hc_off + 8 * 8192 * 4)), ple_recs[1].buf_slots[0].?.off);
    }

    // 3. REAL VERIFY c = 4 (checkpoints enabled on conv4, k_delta128_b8_fast, ple_conv_add)
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 4, 16, true, true);
        var saw_b8 = false;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "qs_fusion_conv4_silu_f32")) {
                try std.testing.expectEqual(@as(u32, 1), r.readU32(48)); // write_checkpoints = 1
            }
            if (std.mem.eql(u8, r.kernel, "k_delta128_b8_fast")) {
                saw_b8 = true;
                try std.testing.expectEqual(@as(u32, 256), r.grid_x);
                try std.testing.expectEqual(@as(usize, @intCast(fx.slots[0].gdn_state_base_offset)), r.buf_slots[8 + 3].?.off);
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_ple_conv_add_f32")) {
                try std.testing.expectEqual(@as(u32, 4), r.readU32(48));
                try std.testing.expectEqual(@as(u32, 1), r.readU32(56)); // write_checkpoints = 1
            }
        }
        try std.testing.expect(saw_b8);
    }

    // 4. REAL MULTI-SLOT DECODE B = 2 (slot 0 @ pos=17, slot 1 @ pos=2060 -> nv_max=515 > 512 triggers score+topk on slot 1 ONLY!)
    {
        fx.slots[0].pos = 17;
        fx.slots[1].pos = 2060;
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeDecodeStepWith(&dctx, &sink, &.{ 0, 1 });

        var n_qsa_rope: usize = 0;
        var rope_kv0: usize = 0;
        var rope_kv1: usize = 0;
        var n_score: usize = 0;
        var n_topk: usize = 0;
        var n_conv: usize = 0;
        var conv_st0: usize = 0;
        var conv_st1: usize = 0;
        var saw_ba_q8 = false;
        var saw_shexp_dn = false;
        var saw_cb = false;
        var saw_dedup = false;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "qs_fusion_qsa_qk_rope_f32")) {
                if (n_qsa_rope == 0) rope_kv0 = r.buf_slots[5].?.off else rope_kv1 = r.buf_slots[5].?.off;
                n_qsa_rope += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_qsa_score")) {
                n_score += 1;
                try std.testing.expectEqual(@as(u32, 2060), r.readU32(24)); // slot 1 pos ONLY
            }
            if (std.mem.eql(u8, r.kernel, "k_qsa_topk")) n_topk += 1;
            if (std.mem.eql(u8, r.kernel, "qs_fusion_conv4_silu_f32")) {
                if (n_conv == 0) conv_st0 = r.buf_slots[2].?.off else conv_st1 = r.buf_slots[2].?.off;
                n_conv += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_fast")) saw_ba_q8 = true;
            if (std.mem.eql(u8, r.kernel, "k_gemv_q4_0_b8_k512")) {
                saw_shexp_dn = true;
                try std.testing.expectEqual(@as(u32, 1024), r.grid_x);
                try std.testing.expectEqual(@as(u32, 32), r.wg_x);
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_moe_dedup_u32")) {
                saw_dedup = true;
                try std.testing.expectEqual(@as(u32, 1), r.grid_x);
                try std.testing.expectEqual(@as(u32, 32), r.wg_x);
            }
            if (std.mem.eql(u8, r.kernel, "k_delta128_cb")) {
                saw_cb = true;
                try std.testing.expectEqual(@as(u32, 2 * 256), r.grid_x);
                try std.testing.expect(r.buf_slots[8].?.off != r.buf_slots[9].?.off);
            }
        }
        try std.testing.expectEqual(@as(usize, 2), n_qsa_rope);
        try std.testing.expect(rope_kv0 != rope_kv1);
        try std.testing.expectEqual(@as(usize, 1), n_score);
        try std.testing.expectEqual(@as(usize, 1), n_topk);
        try std.testing.expectEqual(@as(usize, 2), n_conv);
        try std.testing.expect(conv_st0 != conv_st1);
        try std.testing.expect(saw_ba_q8);
        try std.testing.expect(saw_shexp_dn);
        try std.testing.expect(saw_dedup);
        try std.testing.expect(saw_cb);

        // Duplicate slot_ids MUST be refused fail-closed.
        try std.testing.expectError(error.InvalidSlot, encodeDecodeStepWith(&dctx, &sink, &.{ 1, 1 }));
    }

    // 5. X1: REAL DECODE B = 5 dispatches k_delta128_cb in 2 groups (slots 0..3 @ +0, slot 4 @ +4 rows)
    {
        for (fx.slots, 0..) |*s, i| s.pos = @intCast(10 + i);
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeDecodeStepWith(&dctx, &sink, &.{ 0, 1, 2, 3, 4 });

        var cb_recs: [4]*const RecordedDispatch = undefined;
        var n_cb: usize = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_delta128_cb")) {
                cb_recs[n_cb] = r;
                n_cb += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 2), n_cb);
        try std.testing.expectEqual(@as(u32, 4 * 256), cb_recs[0].grid_x);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_qkv_conv_off)), cb_recs[0].buf_slots[1].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_ba_off)), cb_recs[0].buf_slots[3].?.off);
        try std.testing.expectEqual(@as(u32, 1 * 256), cb_recs[1].grid_x);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_qkv_conv_off + 4 * 8192 * 4)), cb_recs[1].buf_slots[1].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_qkv_off + 32_768 + 4 * 12288 * 4)), cb_recs[1].buf_slots[2].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(mp.scratch_ba_off + 4 * 64 * 4)), cb_recs[1].buf_slots[3].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(fx.slots[4].gdn_state_base_offset)), cb_recs[1].buf_slots[8].?.off);
    }
}

test "rdna_executor: per-kernel op_contract validates gfx1201 single-pass QSA prefill and refuses undersized arenas" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1201, 2);
    defer fx.deinit(a);
    const dctx = fx.dctx();

    // Positive: gfx1201 single-pass k_qsa_attn_pf prefill passes every per-kernel contract.
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 4, 0, true, false);
        var saw_attn_pf = false;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_qsa_attn_pf")) saw_attn_pf = true;
        }
        try std.testing.expect(saw_attn_pf);
    }

    // Negative 1: undersized scratch arena fails closed before dispatch.
    {
        var bad = fx.arenas();
        bad.scratch_cap = fx.mp.scratch_lmhead_off + 1024;
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = bad };
        defer sink.deinit();
        try std.testing.expectError(error.InvalidShape, encodeChunkedForwardWith(&dctx, &sink, 0, 4, 0, true, false));
    }

    // Negative 2: undersized weights arena fails closed before dispatch.
    {
        var bad = fx.arenas();
        bad.weights_cap = 1024;
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = bad };
        defer sink.deinit();
        try std.testing.expectError(error.InvalidShape, encodeDecodeStepWith(&dctx, &sink, &.{0}));
    }

    // Negative 3: undersized state arena fails closed before dispatch.
    {
        var bad = fx.arenas();
        bad.state_cap = 4096;
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = bad };
        defer sink.deinit();
        try std.testing.expectError(error.InvalidShape, encodeDecodeStepWith(&dctx, &sink, &.{0}));
    }
}

/// Format the single-line `qwen4[route_audit]` startup record matching `MetalExecutor.init`
/// (`src/metal_executor.zig:1644`), always reporting `rt_jit=0` (AOT HSACO only).
pub fn formatRouteAuditLine(
    buf: []u8,
    active_route: route.ActiveRoute,
    prefill_chunk: u32,
    lm_head_type: gguf.GgmlType,
    fallback_mode: fallback_guard.FallbackDebugMode,
) []const u8 {
    return std.fmt.bufPrint(
        buf,
        "qwen4[route_audit]: route={s} prefill_chunk={d} prefill_router=bf16 trunk_moe=rdna_gguf mtp_moe=off dflash2=off lm_head={s} q2_lm_head=off fallback_debug={s} rt_jit=0",
        .{
            @tagName(active_route),
            prefill_chunk,
            @tagName(lm_head_type),
            @tagName(fallback_mode),
        },
    ) catch "qwen4[route_audit]: route=rdna_gguf rt_jit=0";
}

test "rdna_executor: #120 Q5_K gate/up grid walks tiles_16 with zero dropped or duplicated slots" {
    const a = std.testing.allocator;

    // 1. Single-owner table declares exact tile list walked by every prefill MoE kernel.
    try std.testing.expectEqual(rdna_plan.MoeTileList.tiles_32, rdna_plan.resolveRoleKernel(.moe_gu, .iq4_xs).?.pf_moe_tile_list);
    try std.testing.expectEqual(rdna_plan.MoeTileList.tiles_32, rdna_plan.resolveRoleKernel(.moe_gu, .q4_k).?.pf_moe_tile_list);
    try std.testing.expectEqual(rdna_plan.MoeTileList.tiles_16, rdna_plan.resolveRoleKernel(.moe_gu, .q5_k).?.pf_moe_tile_list);
    try std.testing.expectEqual(rdna_plan.MoeTileList.tiles_16, rdna_plan.resolveRoleKernel(.moe_dn, .q5_k).?.pf_moe_tile_list);
    try std.testing.expectEqual(rdna_plan.MoeTileList.tiles_16, rdna_plan.resolveRoleKernel(.moe_dn, .q6_k).?.pf_moe_tile_list);

    // 2. Adversarial c=512 routing (240 experts x 17 slots + 1 expert x 16 = 4096 slots -> 481 tiles_16;
    //    plus extreme 255 experts x 1 slot + 1 expert x 3841 = 496 tiles_16):
    //    every routed (slot, n_tile) pair is executed EXACTLY once under Q5_K's grid (was 98 tiles short under tiles_32).
    const c: u32 = 512;
    const n_slots: usize = c * MOE_TOPK;
    const q5_tiles = rdna_plan.resolveRoleKernel(.moe_gu, .q5_k).?.pf_moe_tile_list;
    const q4_tiles = rdna_plan.resolveRoleKernel(.moe_gu, .q4_k).?.pf_moe_tile_list;
    const grid_q5 = DispatchGeometry.pfMoeGuGrid(c, q5_tiles);
    const grid_q4 = DispatchGeometry.pfMoeGuGrid(c, q4_tiles);
    try std.testing.expectEqual(@as(u32, 511 * 8), grid_q5);
    try std.testing.expectEqual(@as(u32, 383 * 8), grid_q4);

    const cases = [_]struct { expert_counts: [MOE_EXPERTS]u32, expect_tiles16: u32 }{
        blk: {
            var counts: [MOE_EXPERTS]u32 = @splat(0);
            for (0..240) |e| counts[e] = 17;
            counts[240] = 16;
            break :blk .{ .expert_counts = counts, .expect_tiles16 = 481 };
        },
        blk: {
            var counts: [MOE_EXPERTS]u32 = @splat(0);
            for (0..255) |e| counts[e] = 1;
            counts[255] = 3841;
            break :blk .{ .expert_counts = counts, .expect_tiles16 = 496 };
        },
    };
    const TileDesc = struct { start: u32, len: u32 };
    var tiles16: [512]TileDesc = undefined;
    var slot_hits = try a.alloc(u8, n_slots * 8);
    defer a.free(slot_hits);
    for (cases) |tc| {
        var n_tiles: u32 = 0;
        var slot_cursor: u32 = 0;
        for (tc.expert_counts) |cnt| {
            var rem = cnt;
            while (rem > 0) {
                const take: u32 = @min(rem, 16);
                tiles16[n_tiles] = .{ .start = slot_cursor, .len = take };
                n_tiles += 1;
                slot_cursor += take;
                rem -= take;
            }
        }
        try std.testing.expectEqual(@as(u32, n_slots), slot_cursor);
        try std.testing.expectEqual(tc.expect_tiles16, n_tiles);
        // Proves old tiles_32 grid (383) left out tiles; new Q5_K grid covers all n_tiles.
        try std.testing.expect(grid_q4 / 8 < n_tiles);
        try std.testing.expect(grid_q5 / 8 >= n_tiles);

        @memset(slot_hits, 0);
        for (0..grid_q5) |tgid| {
            const tile_idx: u32 = @intCast(tgid >> 3);
            const n_tile: usize = tgid & 7;
            if (tile_idx >= n_tiles) continue; // GPU early-exit on unused tail tile
            const td = tiles16[tile_idx];
            for (0..td.len) |row| {
                slot_hits[(@as(usize, td.start) + row) * 8 + n_tile] += 1;
            }
        }
        for (slot_hits) |h| try std.testing.expectEqual(@as(u8, 1), h);
    }

    // 3. End-to-end RecordingSink check at c=512: l=0 (iq4_xs) launches 383*8, l=1 (q5_k) launches 511*8,
    //    and a second pass with l=1 (q4_k) launches 383*8.
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 2);
    defer fx.deinit(a);
    // Re-size l=1 gate/up weight views to exact Q5_K tensor sizes (non-overlapping) when binding Q5_K.
    const q5k_bytes: u64 = 256 * 720_896;
    const saved_gate_off = fx.offsets.get("blk.1.ffn_gate_exps.weight").?;
    const saved_up_off = fx.offsets.get("blk.1.ffn_up_exps.weight").?;
    const saved_gate_len = fx.idx.tensors.get("blk.1.ffn_gate_exps.weight").?.byte_len;
    const saved_up_len = fx.idx.tensors.get("blk.1.ffn_up_exps.weight").?.byte_len;
    const q5k_gate_off: usize = @intCast(alignUp(fx.weights_cap, 256));
    const q5k_up_off: usize = @intCast(alignUp(@as(u64, q5k_gate_off) + q5k_bytes, 256));
    fx.weights_cap = alignUp(@as(u64, q5k_up_off) + q5k_bytes, 65_536);
    fx.offsets.getPtr("blk.1.ffn_gate_exps.weight").?.* = q5k_gate_off;
    fx.offsets.getPtr("blk.1.ffn_up_exps.weight").?.* = q5k_up_off;
    fx.idx.tensors.getPtr("blk.1.ffn_gate_exps.weight").?.byte_len = q5k_bytes;
    fx.idx.tensors.getPtr("blk.1.ffn_up_exps.weight").?.byte_len = q5k_bytes;

    fx.bindings[1] = try resolveLayerKernels(fx.cfg, .gfx1151, 1, 0, .{
        .moe_gu = .q5_k,
        .moe_dn = .q6_k,
    });
    const dctx = fx.dctx();
    var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
    defer sink.deinit();
    try encodeChunkedForwardWith(&dctx, &sink, 0, c, 0, false, false);

    var saw_iq4xs: ?u32 = null;
    var saw_q5k: ?u32 = null;
    for (sink.records.items) |*r| {
        if (std.mem.eql(u8, r.kernel, "pf_gemm_moe_gu_iq4xs_c512")) saw_iq4xs = r.grid_x;
        if (std.mem.eql(u8, r.kernel, "pf_gemm_moe_gu_q5k_c512")) saw_q5k = r.grid_x;
    }
    try std.testing.expectEqual(@as(?u32, 383 * 8), saw_iq4xs);
    try std.testing.expectEqual(@as(?u32, 511 * 8), saw_q5k);

    fx.offsets.getPtr("blk.1.ffn_gate_exps.weight").?.* = saved_gate_off;
    fx.offsets.getPtr("blk.1.ffn_up_exps.weight").?.* = saved_up_off;
    fx.idx.tensors.getPtr("blk.1.ffn_gate_exps.weight").?.byte_len = saved_gate_len;
    fx.idx.tensors.getPtr("blk.1.ffn_up_exps.weight").?.byte_len = saved_up_len;
    fx.bindings[1] = try resolveLayerKernels(fx.cfg, .gfx1151, 1, 0, .{
        .moe_gu = .q4_k,
        .moe_dn = .q6_k,
    });
    var sink_q4: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
    defer sink_q4.deinit();
    try encodeChunkedForwardWith(&dctx, &sink_q4, 0, c, 0, false, false);
    var saw_q4k: ?u32 = null;
    for (sink_q4.records.items) |*r| {
        if (std.mem.eql(u8, r.kernel, "pf_gemm_moe_gu_q4k_c512")) saw_q4k = r.grid_x;
    }
    try std.testing.expectEqual(@as(?u32, 383 * 8), saw_q4k);
}

test "rdna_executor: prefillAllLogits striped LM head encoding passes op_contract with 0 extra arena bytes" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 2);
    defer fx.deinit(a);
    const dctx = fx.dctx();
    const c: u32 = 19; // 8 + 8 + 3 stripes (exercises full stripes + partial tail)
    const hc_row_bytes: usize = @as(usize, 4) * @as(usize, fx.cfg.hidden_size) * @sizeOf(f32);

    // 1. Trunk pass with emit_logits=false dispatches zero final LM-head GEMVs.
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, c, 0, false, false);
        for (sink.records.items) |*r| {
            try std.testing.expect(!std.mem.eql(u8, r.kernel, fx.final_binding.dec_lm_head));
        }
    }

    // 2. Striped LM-head passes (8 + 8 + 3) pass per-kernel op_contract using unchanged fx.arenas()
    //    (0 extra GPU arena bytes, 0 new kernels).
    const want_r0 = [_]u32{ 0, 8, 16 };
    const want_batch = [_]u32{ 8, 8, 3 };
    var r0: u32 = 0;
    var stripe_idx: usize = 0;
    while (r0 < c) : (stripe_idx += 1) {
        const batch = RdnaExecutor.prefillAllLogitsStripeLen(c - r0);
        try std.testing.expectEqual(want_r0[stripe_idx], r0);
        try std.testing.expectEqual(want_batch[stripe_idx], batch);

        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeFinalLmHeadWith(&dctx, &sink, r0, batch);
        try std.testing.expectEqual(@as(usize, 4), sink.records.items.len);

        // Slot 1 of qs_fusion_hc_norm_q8_f32 reads scratch_hc_off + r0 * hc_row_bytes.
        const norm_rec = &sink.records.items[0];
        try std.testing.expectEqualStrings("qs_fusion_hc_norm_q8_f32", norm_rec.kernel);
        try std.testing.expectEqual(batch * 4, norm_rec.grid_x);
        try std.testing.expectEqual(
            @as(usize, @intCast(fx.mp.scratch_hc_off)) + @as(usize, r0) * hc_row_bytes,
            norm_rec.buf_slots[1].?.off,
        );

        // Final LM-head GEMV writes into unchanged scratch_lmhead_off.
        const lm_rec = &sink.records.items[3];
        try std.testing.expectEqualStrings(fx.final_binding.dec_lm_head, lm_rec.kernel);
        try std.testing.expectEqual(@as(usize, @intCast(fx.mp.scratch_lmhead_off)), lm_rec.buf_slots[0].?.off);
        r0 += batch;
    }
    try std.testing.expectEqual(@as(usize, 3), stripe_idx);
}

test "rdna_executor: #108 scratch region sizing fits c=512 part_ml with zero bleed and refuses sparse budget > 2048 before launch 0" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 2);
    defer fx.deinit(a);
    const mp = fx.mp;

    // 1. All 40 scratch region boundaries are strictly increasing and end at scratch_bytes.
    const bounds = mp.scratchRegionBoundaries();
    try std.testing.expectEqual(mp.scratch_bytes, bounds[bounds.len - 1]);
    for (0..bounds.len - 1) |i| {
        try std.testing.expect(bounds[i] < bounds[i + 1]);
    }

    // 2. Single-owner planner sizing fits c=512 k_qsa_combine part_ml strictly before scratch_ple_emb_off.
    const part_ml_region = mp.scratch_ple_emb_off - mp.scratch_qsa_part_ml_off;
    try std.testing.expect(part_ml_region >= try rdna_contracts.qsaCombinePartMlReachBytes(512));
    try std.testing.expectEqual(part_ml_region, mp.scratchRegionRemaining(mp.scratch_qsa_part_ml_off));

    // 3. Full c=512 prefill passes every view-region contract (including k_qsa_combine at c=512).
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 512, 0, false, false);
        var saw_combine = false;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_qsa_combine")) saw_combine = true;
        }
        try std.testing.expect(saw_combine);
    }

    // 4. QSA sparse budget > 2048 is refused BEFORE launch 0 in both prefill and decode encoders.
    fx.cfg.qsa.budget = rdna_plan.MAX_QSA_SPARSE_BUDGET + 1;
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try std.testing.expectError(error.InvalidShape, encodeChunkedForwardWith(&dctx, &sink, 0, 4, 0, false, false));
        try std.testing.expectEqual(@as(usize, 0), sink.records.items.len);
    }
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try std.testing.expectError(error.InvalidShape, encodeDecodeStepWith(&dctx, &sink, &.{0}));
        try std.testing.expectEqual(@as(usize, 0), sink.records.items.len);
    }
}

test "rdna_executor: formatRouteAuditLine matches Metal route_audit contract with rt_jit=0" {
    var buf: [256]u8 = undefined;
    const line = formatRouteAuditLine(&buf, .rdna_gguf, 512, .q4_0, .off);
    try std.testing.expectEqualStrings(
        "qwen4[route_audit]: route=rdna_gguf prefill_chunk=512 prefill_router=bf16 trunk_moe=rdna_gguf mtp_moe=off dflash2=off lm_head=q4_0 q2_lm_head=off fallback_debug=off rt_jit=0",
        line,
    );
}
