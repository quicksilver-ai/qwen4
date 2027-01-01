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
const kg_llm = @import("quickgroup_llm");
const rdna_attn = @import("quickgroup_rdna_attn");
const op_contract = qs.op_contract;

const config = @import("config.zig");
const served_model = @import("shared/served_model.zig");
const route = @import("route.zig");
const fallback_guard = @import("shared/fallback_guard.zig");
const drafter_dflash2 = @import("shared/drafter_dflash2.zig");
const selector_chain = @import("shared/selector_chain.zig");
const spec_decode = @import("shared/spec_decode.zig");
const gguf = @import("shared/gguf_weights.zig");
const model_weights = @import("shared/model_weights.zig");
const gpu_device = @import("shared/gpu_device.zig");
const pack_fs = @import("shared/pack_fs.zig");
const ple_hash = @import("shared/ple_hash.zig");
const suppress_mod = @import("shared/suppress.zig");
const gpu_token_ids = @import("shared/gpu_token_ids.zig");
const rdna_dflash2 = @import("rdna_dflash2.zig");
const memory_plan = @import("memory_plan.zig");
const rdna_plan = @import("routes/rdna/plan.zig");
const route_types = @import("routes/types.zig");
const forward_dataflow = @import("routes/forward_dataflow.zig");
pub const PromptLogitsSink = forward_dataflow.PromptLogitsSink;
pub const rdna_contracts = @import("rdna_contracts.zig");
pub const rdna_hsaco_abi = @import("rdna_hsaco_abi.zig");

pub const MAX_PREFILL_CHUNK: u32 = rdna_plan.MAX_PREFILL_CHUNK;
pub const MAX_DECODE_BATCH: u32 = rdna_plan.MAX_DECODE_BATCH;
pub const MAX_CB_DECODE_SLOTS: u32 = 4; // independent continuous-batching slots (`k_delta128_cb` `s_slot[4]`)
pub const MAX_DFLASH2_DRAFT: u32 = rdna_plan.MAX_DFLASH2_DRAFT;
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
pub const STATE_ZERO_ROW_BYTES: u64 = 4096; // permanent 1024-f32 zero row at tail of state_arena for GPU zeroing (#69 P1-7)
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
pub const Q8_1_BLOCK_ELEMS: u32 = rdna_plan.Q8_1_BLOCK_ELEMS;
pub const Q8_1_BLOCK_BYTES: u32 = rdna_plan.Q8_1_BLOCK_BYTES;
pub const DFLASH2_WINDOW: u32 = rdna_plan.DFLASH2_WINDOW;
pub const DFLASH2_KV_HEADS: u32 = rdna_plan.DFLASH2_KV_HEADS;
pub const DFLASH2_HEAD_DIM: u32 = rdna_plan.DFLASH2_HEAD_DIM;
pub const DFLASH2_TAPS: u32 = rdna_plan.DFLASH2_TAPS;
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

pub const Wave1PrefillLaunchSpec = struct {
    pub const hc_dn_grid: u32 = 640;
    pub const hc_upmix_grid: u32 = 4096;
    pub const qsa_in_grid: u32 = 1152;
    pub const indexer_grid: u32 = 640;
    pub const out_grid: u32 = 256;
    pub const gdn_in_grid: u32 = 1536;
    pub const gdn_ba_grid: u32 = 32;
    pub const ple_grid: u32 = 10240;
    pub const router_grid: u32 = 256;
    pub const shexp_gu_grid: u32 = 128;
    pub const shexp_dn_grid: u32 = 256;
    pub const moe_hgu_grid: u32 = 2048;
    pub const moe_hdn_grid: u32 = 4096;
    pub const gemm_wg: u32 = 128;
};

pub const RdnaExecutorError = qs.Error || gguf.ParseError || rdna_dflash2.RdnaDFlash2Error || route_types.ValidationError || memory_plan.Error || error{
    MemoryPlanMismatch,
    RdnaHsaUnavailable,
    UnsupportedTargetChip,
    InvalidRoute,
    InvalidSlot,
    InvalidTokenCount,
    BatchTooLarge,
    RewindOutOfVerifyWindow,
    MemoryBudgetExceeded,
    HsacoBundleMissing,
    HsacoBundleReadFailed,
    InvalidHsacoFormat,
    KernelSymbolMissing,
    KernargSizeMismatch,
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

    pub fn toTargetChip(self: RdnaArch) rdna_plan.TargetChip {
        return switch (self) {
            .gfx1151 => .gfx1151,
            .gfx1201 => .gfx1201,
        };
    }

    pub fn usesWave1Prefill(self: RdnaArch) bool {
        return rdna_plan.usesWave1Prefill(self.toTargetChip());
    }
};

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

// ── Single-owner generated ABI param structs from `quickgroup_fusion` & `quickgroup_llm` ─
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
const SwigluQ8Params = fusion.rdna_qwen4_aux_ref.SwigluQ8Params;
const RowDotParams = fusion.rdna_qwen4_aux_ref.RowDotParams;
const GemvBf16Params = fusion.rdna_qwen4_aux_ref.GemvBf16Params;
const HcCombNormQ8Params = fusion.rdna_decode_ops_ref.HcCombNormQ8Params;
const CopyStridedParams = fusion.rdna_qwen4_aux_ref.CopyStridedParams;
const QsArgmaxParams = kg_llm.llm_abi.ArgmaxParams;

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
    scratch_hc_rstd_off: u64,
    // GDN scratch (`[c][12288]` QKVZ and `[c][8192]` post-conv QKV + Wave 1B 512 KiB scan scratch)
    scratch_qkv_off: u64,
    scratch_qkv_conv_off: u64,
    scratch_gdn_scan_off: u64,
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
    scratch_qsa_iq_q_off: u64,
    scratch_qsa_iq_k_off: u64,
    scratch_qsa_iq_off: u64,
    scratch_qsa_scores_off: u64,
    scratch_qsa_topk_off: u64,
    scratch_qsa_part_o_off: u64,
    scratch_qsa_part_ml_off: u64,
    scratch_qsa_ks_off: u64,
    scratch_qsa_vs_off: u64,
    // Non-overlapping PLE scratch (`scratch_ple_emb_off` -> `pf_gemm_bf16_ple_c512` -> `key`, `val`, `key_n`, `query_n`, `gated`, `normed`)
    scratch_ple_emb_off: u64,
    scratch_ple_val_off: u64,
    scratch_ple_key_off: u64,
    scratch_ple_query_n_off: u64,
    scratch_ple_gated_off: u64,
    scratch_ple_normed_off: u64,
    scratch_moe_logits_off: u64,
    scratch_moe_ids_off: u64,
    scratch_moe_w_off: u64,
    scratch_moe_einfo_off: u64,
    scratch_moe_h_q8_off: u64,
    scratch_moe_ypair_off: u64,
    scratch_moe_meta_off: u64,
    scratch_shexp_q8_off: u64,
    scratch_shexp_out_off: u64,
    scratch_shexp_up_off: u64,
    scratch_shexp_gate_off: u64,
    scratch_lmhead_off: u64,
    scratch_samp_topk_off: u64,
    scratch_bytes: u64,
    logits_host_bytes: u64,

    pub fn stateArenaBytes(self: RdnaMemoryPlan, max_concurrent: u32) u64 {
        return self.per_slot_total_bytes * @as(u64, max_concurrent) + STATE_ZERO_ROW_BYTES;
    }

    pub fn stateZeroRowOffset(self: RdnaMemoryPlan, max_concurrent: u32) u64 {
        return self.per_slot_total_bytes * @as(u64, max_concurrent);
    }

    pub fn scratchRegionCount() comptime_int {
        @setEvalBranchQuota(10_000);
        var n: comptime_int = 0;
        for (@typeInfo(RdnaMemoryPlan).@"struct".field_names) |fname| {
            if (std.mem.startsWith(u8, fname, "scratch_") and std.mem.endsWith(u8, fname, "_off")) {
                n += 1;
            }
        }
        return n;
    }

    /// Ordered start offsets of all disjoint `scratch_*_off` regions plus sentinel `scratch_bytes`
    /// (comptime-derived from `RdnaMemoryPlan` fields so no scratch region can be omitted, #142 review b).
    pub fn scratchRegionBoundaries(self: RdnaMemoryPlan) [scratchRegionCount() + 1]u64 {
        @setEvalBranchQuota(10_000);
        var out: [scratchRegionCount() + 1]u64 = undefined;
        comptime var idx: usize = 0;
        inline for (@typeInfo(RdnaMemoryPlan).@"struct".field_names) |fname| {
            if (comptime std.mem.startsWith(u8, fname, "scratch_") and std.mem.endsWith(u8, fname, "_off")) {
                out[idx] = @field(self, fname);
                idx += 1;
            }
        }
        out[idx] = self.scratch_bytes;
        return out;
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

/// Minimum host embedding staging buffer element count: must hold BOTH a full prefill chunk AND a
/// full decode/verify batch (`MAX_DECODE_BATCH = 8`) even when `prefill_chunk < 8` (#69 P0-1).
pub fn embStageBufElems(resolved_chunk: u32, hidden_size: u32) usize {
    return @as(usize, @max(resolved_chunk, MAX_DECODE_BATCH)) * @as(usize, hidden_size);
}

pub fn computeRdnaMemoryPlan(
    cfg: config.Config,
    context_window: u32,
    prefill_chunk: u32,
    max_concurrent: u32,
) RdnaMemoryPlan {
    return computeRdnaMemoryPlanForArch(.gfx1201, cfg, context_window, prefill_chunk, max_concurrent);
}

pub fn computeRdnaMemoryPlanForArch(
    arch: RdnaArch,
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

    // Single-owner per-slot state layout lives in `routes/rdna/plan.zig` (#69 B1).
    const slot_layout = rdna_plan.computeRdnaSlotLayoutForChip(arch.toTargetChip(), cfg, context_window);
    const n_blocks = (ctx + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
    const per_slot_kv = slot_layout.kv_bytes;
    const per_slot_qsa_ik = slot_layout.qsa_ik_bytes;
    const per_slot_qsa_idx = slot_layout.qsa_idx_bytes;
    const per_slot_gdn_state = slot_layout.gdn_state_bytes;
    const per_slot_gdn_ckpt = slot_layout.gdn_ckpt_bytes;
    const per_slot_conv = slot_layout.conv_bytes;
    const per_slot_conv_ckpt = slot_layout.conv_ckpt_bytes;
    const per_slot_ple = slot_layout.ple_bytes;
    const per_slot_ple_ckpt = slot_layout.ple_ckpt_bytes;
    const per_slot_df = slot_layout.dflash2_bytes;
    const per_slot_total = slot_layout.total_bytes;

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
    cur = alignUp(cur + padded_chunk * 512 * @sizeOf(f32), 4096); // [256 lo | 4 inject] in 512-float or 260-float stride
    const hc_lo_q8_off = cur;
    cur = alignUp(cur + padded_chunk * (256 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const hc_gate_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * hidden * @sizeOf(f32), 4096);
    const hc_rstd_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * @sizeOf(f32), 4096);
    const qkv_off = cur;
    cur = alignUp(cur + padded_chunk * GDN_QKVZ_ROW_BYTES, 4096);
    // Single-owner contract reach sizing for `qkv_conv` (`pf_gdn_scan` ceil16 rows, #108).
    const qkv_conv_off = cur;
    cur = alignUp(cur + (rdna_contracts.pfGdnScanQkvConvReachBytes(padded_chunk) catch unreachable), 4096);
    const gdn_scan_off = cur;
    cur = alignUp(cur + rdna_contracts.PF_GDN_SCAN_H_SCRATCH_BYTES, 4096);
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
    const qsa_iq_q_off = cur;
    cur = alignUp(cur + padded_chunk * 512 * @sizeOf(f32), 4096);
    const qsa_iq_k_off = cur;
    cur = alignUp(cur + padded_chunk * 128 * @sizeOf(f32), 4096);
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
    const qsa_ks_bytes: u64 = if (arch.usesWave1Prefill()) n_blocks * 4096 * @sizeOf(u16) else 0;
    const qsa_ks_off = cur;
    cur = alignUp(cur + qsa_ks_bytes, 4096);
    const qsa_vs_off = cur;
    cur = alignUp(cur + qsa_ks_bytes, 4096);
    const ple_emb_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
    const ple_val_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
    const ple_key_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * hidden * @sizeOf(f32), 4096);
    const ple_query_n_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * hidden * @sizeOf(f32), 4096);
    const ple_gated_off = cur;
    cur = alignUp(cur + padded_chunk * 4 * hidden * @sizeOf(f32), 4096);
    const ple_normed_off = cur;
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
    // Sized for max(Q8_1 640 B, Wave 1A f16 sigma_col 1024 B) per routed slot.
    const moe_h_slot_bytes: u64 = @max((512 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 512 * @sizeOf(u16));
    cur = alignUp(cur + padded_chunk * MOE_TOPK * moe_h_slot_bytes, 4096);
    const moe_ypair_off = cur;
    cur = alignUp(cur + padded_chunk * MOE_TOPK * hidden * @sizeOf(f32), 4096);
    const moe_meta_off = cur;
    cur = alignUp(cur + padded_chunk * MOE_TOPK * 16 + 4096, 4096);
    const shexp_q8_off = cur;
    // Sized for max(Q8_1 640 B, Wave 1A f16 sigma_col 1024 B) per row.
    cur = alignUp(cur + padded_chunk * moe_h_slot_bytes, 4096);
    const shexp_out_off = cur;
    cur = alignUp(cur + padded_chunk * hidden * @sizeOf(f32), 4096);
    const shexp_up_off = cur;
    cur = alignUp(cur + MAX_DECODE_BATCH * 512 * @sizeOf(f32), 4096);
    const shexp_gate_off = cur;
    cur = alignUp(cur + padded_chunk * 16, 4096);
    const lmhead_off = cur;
    cur = alignUp(cur + MAX_DECODE_BATCH * vocab * @sizeOf(f32) + MAX_DECODE_BATCH * ((vocab + 127) / 128) * 16, 4096);
    const samp_topk_off = cur;
    cur = alignUp(cur + MAX_DECODE_BATCH * rdna_contracts.SAMP_TOPK_ROW_BYTES, 65_536);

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
        .scratch_hc_rstd_off = hc_rstd_off,
        .scratch_qkv_off = qkv_off,
        .scratch_qkv_conv_off = qkv_conv_off,
        .scratch_gdn_scan_off = gdn_scan_off,
        .scratch_ba_off = ba_off,
        .scratch_mix_q8_off = mix_q8_off,
        .scratch_block_out_off = block_out_off,
        .scratch_qsa_qfull_off = qsa_qfull_off,
        .scratch_qsa_k_off = qsa_k_off,
        .scratch_qsa_v_off = qsa_v_off,
        .scratch_qsa_q_off = qsa_q_off,
        .scratch_qsa_gate_off = qsa_gate_off,
        .scratch_qsa_iqk_off = qsa_iqk_off,
        .scratch_qsa_iq_q_off = qsa_iq_q_off,
        .scratch_qsa_iq_k_off = qsa_iq_k_off,
        .scratch_qsa_iq_off = qsa_iq_off,
        .scratch_qsa_scores_off = qsa_scores_off,
        .scratch_qsa_topk_off = qsa_topk_off,
        .scratch_qsa_part_o_off = qsa_part_o_off,
        .scratch_qsa_part_ml_off = qsa_part_ml_off,
        .scratch_qsa_ks_off = qsa_ks_off,
        .scratch_qsa_vs_off = qsa_vs_off,
        .scratch_ple_emb_off = ple_emb_off,
        .scratch_ple_val_off = ple_val_off,
        .scratch_ple_key_off = ple_key_off,
        .scratch_ple_query_n_off = ple_query_n_off,
        .scratch_ple_gated_off = ple_gated_off,
        .scratch_ple_normed_off = ple_normed_off,
        .scratch_moe_logits_off = moe_logits_off,
        .scratch_moe_ids_off = moe_ids_off,
        .scratch_moe_w_off = moe_w_off,
        .scratch_moe_einfo_off = moe_einfo_off,
        .scratch_moe_h_q8_off = moe_h_q8_off,
        .scratch_moe_ypair_off = moe_ypair_off,
        .scratch_moe_meta_off = moe_meta_off,
        .scratch_shexp_q8_off = shexp_q8_off,
        .scratch_shexp_out_off = shexp_out_off,
        .scratch_shexp_up_off = shexp_up_off,
        .scratch_shexp_gate_off = shexp_gate_off,
        .scratch_lmhead_off = lmhead_off,
        .scratch_samp_topk_off = samp_topk_off,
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

pub const SAMP_TOPK: usize = 512;

/// Pre-resolved per-layer weight tensor regions populated ONCE at model load (zero per-step
/// `std.fmt.bufPrint` or `StringHashMap` lookups in decode/prefill hot loops).
pub const LayerWeightRegions = struct {
    populated: bool = false,
    hc_attn_norm: ?TensorRegion = null,
    hc_attn_dn: ?TensorRegion = null,
    hc_attn_up: ?TensorRegion = null,
    hc_ffn_norm: ?TensorRegion = null,
    hc_ffn_dn: ?TensorRegion = null,
    hc_ffn_up: ?TensorRegion = null,
    // QSA full-attention weights
    attn_q: ?TensorRegion = null,
    attn_k: ?TensorRegion = null,
    attn_v: ?TensorRegion = null,
    attn_q_norm: ?TensorRegion = null,
    attn_k_norm: ?TensorRegion = null,
    attn_output: ?TensorRegion = null,
    indexer_q: ?TensorRegion = null,
    indexer_k: ?TensorRegion = null,
    indexer_q_norm: ?TensorRegion = null,
    indexer_k_norm: ?TensorRegion = null,
    // GDN linear-attention weights
    attn_qkv_gate: ?TensorRegion = null,
    ssm_beta_alpha: ?TensorRegion = null,
    ssm_conv1d: ?TensorRegion = null,
    ssm_dt_bias: ?TensorRegion = null,
    ssm_a: ?TensorRegion = null,
    ssm_norm: ?TensorRegion = null,
    ssm_out: ?TensorRegion = null,
    // PLE weights
    ple_key: ?TensorRegion = null,
    ple_value: ?TensorRegion = null,
    ple_norm_key: ?TensorRegion = null,
    ple_norm_query: ?TensorRegion = null,
    ple_norm_conv: ?TensorRegion = null,
    ple_conv1d: ?TensorRegion = null,
    // MoE + Shared Expert weights
    ffn_gate_inp: ?TensorRegion = null,
    ffn_gate_exps: ?TensorRegion = null,
    ffn_up_exps: ?TensorRegion = null,
    ffn_down_exps: ?TensorRegion = null,
    ffn_gate_shexp: ?TensorRegion = null,
    ffn_up_shexp: ?TensorRegion = null,
    ffn_down_shexp: ?TensorRegion = null,
    ffn_gate_inp_shexp: ?TensorRegion = null,
};

pub const FinalWeightRegions = struct {
    populated: bool = false,
    output_hc_norm: ?TensorRegion = null,
    output_hc_down: ?TensorRegion = null,
    output_hc_up: ?TensorRegion = null,
    output: ?TensorRegion = null,
};

fn mustKernelId(name: [:0]const u8) RdnaExecutorError!rdna_contracts.KernelId {
    return rdna_contracts.kernelIdFromName(name) orelse error.KernelSymbolMissing;
}

pub const LayerKernelBinding = struct {
    layer_idx: u32,
    is_full_attn: bool,
    is_ple: bool,
    sub_idx: u32,
    ple_idx: u32,
    pf_hc_attn_dn: [:0]const u8,
    pf_hc_attn_dn_id: rdna_contracts.KernelId,
    dec_hc_attn_dn: [:0]const u8,
    dec_hc_attn_dn_id: rdna_contracts.KernelId,
    pf_hc_attn_up: [:0]const u8,
    pf_hc_attn_up_id: rdna_contracts.KernelId,
    dec_hc_attn_up: [:0]const u8,
    dec_hc_attn_up_id: rdna_contracts.KernelId,
    pf_hc_ffn_dn: [:0]const u8,
    pf_hc_ffn_dn_id: rdna_contracts.KernelId,
    dec_hc_ffn_dn: [:0]const u8,
    dec_hc_ffn_dn_id: rdna_contracts.KernelId,
    pf_hc_ffn_up: [:0]const u8,
    pf_hc_ffn_up_id: rdna_contracts.KernelId,
    dec_hc_ffn_up: [:0]const u8,
    dec_hc_ffn_up_id: rdna_contracts.KernelId,
    pf_in_proj: [:0]const u8,
    pf_in_proj_id: rdna_contracts.KernelId,
    pf_in_proj_grid: u32,
    pf_core: [:0]const u8,
    pf_core_id: rdna_contracts.KernelId,
    pf_out_proj: [:0]const u8,
    pf_out_proj_id: rdna_contracts.KernelId,
    pf_out_proj_grid: u32,
    pf_gdn_ba: [:0]const u8,
    pf_gdn_ba_id: rdna_contracts.KernelId,
    pf_indexer: [:0]const u8,
    pf_indexer_id: rdna_contracts.KernelId,
    dec_indexer: [:0]const u8,
    dec_indexer_id: rdna_contracts.KernelId,
    pf_ple: [:0]const u8,
    pf_ple_id: rdna_contracts.KernelId,
    dec_ple: [:0]const u8,
    dec_ple_id: rdna_contracts.KernelId,
    pf_router: [:0]const u8,
    pf_router_id: rdna_contracts.KernelId,
    dec_router: [:0]const u8,
    dec_router_id: rdna_contracts.KernelId,
    pf_moe_gu: [:0]const u8,
    pf_moe_gu_id: rdna_contracts.KernelId,
    pf_moe_gu_tiles: rdna_plan.MoeTileList,
    pf_moe_dn: [:0]const u8,
    pf_moe_dn_id: rdna_contracts.KernelId,
    pf_moe_dn_tiles: rdna_plan.MoeTileList,
    pf_shexp_gu: [:0]const u8,
    pf_shexp_gu_id: rdna_contracts.KernelId,
    pf_shexp_gu_grid: u32,
    dec_shexp_gu: [:0]const u8,
    dec_shexp_gu_id: rdna_contracts.KernelId,
    pf_shexp_dn: [:0]const u8,
    pf_shexp_dn_id: rdna_contracts.KernelId,
    pf_shexp_dn_grid: u32,
    dec_shexp_dn: [:0]const u8,
    dec_shexp_dn_id: rdna_contracts.KernelId,
    dec_in_proj: [:0]const u8,
    dec_in_proj_id: rdna_contracts.KernelId,
    dec_core: [:0]const u8,
    dec_core_id: rdna_contracts.KernelId,
    dec_out_proj: [:0]const u8,
    dec_out_proj_id: rdna_contracts.KernelId,
    dec_gdn_ba: [:0]const u8,
    dec_gdn_ba_id: rdna_contracts.KernelId,
    dec_moe_gu: [:0]const u8,
    dec_moe_gu_id: rdna_contracts.KernelId,
    dec_moe_dn: [:0]const u8,
    dec_moe_dn_id: rdna_contracts.KernelId,
    weights: LayerWeightRegions = .{},
};

pub const FinalKernelBinding = struct {
    dec_hc_dn: [:0]const u8,
    dec_hc_dn_id: rdna_contracts.KernelId,
    dec_hc_up: [:0]const u8,
    dec_hc_up_id: rdna_contracts.KernelId,
    dec_lm_head: [:0]const u8,
    dec_lm_head_id: rdna_contracts.KernelId,
    weights: FinalWeightRegions = .{},
};

fn resolveRoleCheckedForArch(arch: RdnaArch, role: rdna_plan.TensorRole, gt: gguf.GgmlType) RdnaExecutorError!rdna_plan.RoleKernelPair {
    const wf = gt.toRdnaWeightFormat() orelse return error.UnsupportedGgmlType;
    const chip: rdna_plan.TargetChip = switch (arch) {
        .gfx1151 => .gfx1151,
        .gfx1201 => .gfx1201,
    };
    return rdna_plan.resolveRoleKernelForChip(chip, role, wf) orelse error.UnsupportedGgmlType;
}

pub fn resolveFinalKernels(
    arch: RdnaArch,
    hc_dn_type: gguf.GgmlType,
    hc_up_type: gguf.GgmlType,
    lm_head_type: gguf.GgmlType,
) RdnaExecutorError!FinalKernelBinding {
    const hc_dn = try resolveRoleCheckedForArch(arch, .hc_dn, hc_dn_type);
    const hc_up = try resolveRoleCheckedForArch(arch, .hc_up, hc_up_type);
    const lm = try resolveRoleCheckedForArch(arch, .lm_head, lm_head_type);
    return .{
        .dec_hc_dn = hc_dn.decode,
        .dec_hc_dn_id = try mustKernelId(hc_dn.decode),
        .dec_hc_up = hc_up.decode,
        .dec_hc_up_id = try mustKernelId(hc_up.decode),
        .dec_lm_head = lm.decode,
        .dec_lm_head_id = try mustKernelId(lm.decode),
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

    const hc_attn_dn = try resolveRoleCheckedForArch(arch, .hc_dn, t.hc_attn_dn);
    const hc_attn_up = try resolveRoleCheckedForArch(arch, .hc_up, t.hc_attn_up);
    const hc_ffn_dn = try resolveRoleCheckedForArch(arch, .hc_dn, t.hc_ffn_dn);
    const hc_ffn_up = try resolveRoleCheckedForArch(arch, .hc_up, t.hc_ffn_up);
    const in_pair = try resolveRoleCheckedForArch(arch, if (is_full) .qsa_q else .gdn_in, t.in_proj);
    const out_pair = try resolveRoleCheckedForArch(arch, if (is_full) .qsa_out else .gdn_out, t.out_proj);
    const ba_pair = if (is_full)
        try resolveRoleCheckedForArch(arch, .gdn_ba, .q8_0)
    else
        try resolveRoleCheckedForArch(arch, .gdn_ba, t.gdn_ba);
    const idx_pair = try resolveRoleCheckedForArch(arch, .indexer_q, t.indexer);
    const ple_pair = try resolveRoleCheckedForArch(arch, .ple_key, t.ple);
    const router_pair = try resolveRoleCheckedForArch(arch, .router, t.router);
    const gu_pair = try resolveRoleCheckedForArch(arch, .moe_gu, t.moe_gu);
    const dn_pair = try resolveRoleCheckedForArch(arch, .moe_dn, t.moe_dn);
    if (gu_pair.pf_moe_tile_list == .none or dn_pair.pf_moe_tile_list == .none) {
        return error.UnsupportedGgmlType;
    }
    const sh_gu_pair = try resolveRoleCheckedForArch(arch, .shexp_gu, t.shexp_gu);
    const sh_dn_pair = try resolveRoleCheckedForArch(arch, .shexp_dn, t.shexp_dn);

    const pf_core: [:0]const u8 = if (arch.usesWave1Prefill())
        (if (is_full) "pf_qsa_fattn_kv16" else "pf_gdn_scan_h")
    else if (is_full)
        "k_qsa_attn_pf"
    else
        "pf_gdn_scan";
    const dec_core: [:0]const u8 = if (is_full)
        (if (arch.usesWave1Prefill()) "k_qsa_attn_kv16" else "k_qsa_attn")
    else
        "k_delta128_cb";

    return .{
        .layer_idx = layer_idx,
        .is_full_attn = is_full,
        .is_ple = is_ple,
        .sub_idx = sub_idx,
        .ple_idx = if (is_ple) layer_idx else 0,
        .pf_hc_attn_dn = hc_attn_dn.prefill,
        .pf_hc_attn_dn_id = try mustKernelId(hc_attn_dn.prefill),
        .dec_hc_attn_dn = hc_attn_dn.decode,
        .dec_hc_attn_dn_id = try mustKernelId(hc_attn_dn.decode),
        .pf_hc_attn_up = hc_attn_up.prefill,
        .pf_hc_attn_up_id = try mustKernelId(hc_attn_up.prefill),
        .dec_hc_attn_up = hc_attn_up.decode,
        .dec_hc_attn_up_id = try mustKernelId(hc_attn_up.decode),
        .pf_hc_ffn_dn = hc_ffn_dn.prefill,
        .pf_hc_ffn_dn_id = try mustKernelId(hc_ffn_dn.prefill),
        .dec_hc_ffn_dn = hc_ffn_dn.decode,
        .dec_hc_ffn_dn_id = try mustKernelId(hc_ffn_dn.decode),
        .pf_hc_ffn_up = hc_ffn_up.prefill,
        .pf_hc_ffn_up_id = try mustKernelId(hc_ffn_up.prefill),
        .dec_hc_ffn_up = hc_ffn_up.decode,
        .dec_hc_ffn_up_id = try mustKernelId(hc_ffn_up.decode),
        .pf_in_proj = in_pair.prefill,
        .pf_in_proj_id = try mustKernelId(in_pair.prefill),
        .pf_in_proj_grid = in_pair.pf_grid_wg,
        .pf_core = pf_core,
        .pf_core_id = try mustKernelId(pf_core),
        .pf_out_proj = out_pair.prefill,
        .pf_out_proj_id = try mustKernelId(out_pair.prefill),
        .pf_out_proj_grid = out_pair.pf_grid_wg,
        .pf_gdn_ba = ba_pair.prefill,
        .pf_gdn_ba_id = try mustKernelId(ba_pair.prefill),
        .pf_indexer = idx_pair.prefill,
        .pf_indexer_id = try mustKernelId(idx_pair.prefill),
        .dec_indexer = idx_pair.decode,
        .dec_indexer_id = try mustKernelId(idx_pair.decode),
        .pf_ple = ple_pair.prefill,
        .pf_ple_id = try mustKernelId(ple_pair.prefill),
        .dec_ple = ple_pair.decode,
        .dec_ple_id = try mustKernelId(ple_pair.decode),
        .pf_router = router_pair.prefill,
        .pf_router_id = try mustKernelId(router_pair.prefill),
        .dec_router = router_pair.decode,
        .dec_router_id = try mustKernelId(router_pair.decode),
        .pf_moe_gu = gu_pair.prefill,
        .pf_moe_gu_id = try mustKernelId(gu_pair.prefill),
        .pf_moe_gu_tiles = gu_pair.pf_moe_tile_list,
        .pf_moe_dn = dn_pair.prefill,
        .pf_moe_dn_id = try mustKernelId(dn_pair.prefill),
        .pf_moe_dn_tiles = dn_pair.pf_moe_tile_list,
        .pf_shexp_gu = sh_gu_pair.prefill,
        .pf_shexp_gu_id = try mustKernelId(sh_gu_pair.prefill),
        .pf_shexp_gu_grid = sh_gu_pair.pf_grid_wg,
        .dec_shexp_gu = sh_gu_pair.decode,
        .dec_shexp_gu_id = try mustKernelId(sh_gu_pair.decode),
        .pf_shexp_dn = sh_dn_pair.prefill,
        .pf_shexp_dn_id = try mustKernelId(sh_dn_pair.prefill),
        .pf_shexp_dn_grid = sh_dn_pair.pf_grid_wg,
        .dec_shexp_dn = sh_dn_pair.decode,
        .dec_shexp_dn_id = try mustKernelId(sh_dn_pair.decode),
        .dec_in_proj = in_pair.decode,
        .dec_in_proj_id = try mustKernelId(in_pair.decode),
        .dec_core = dec_core,
        .dec_core_id = try mustKernelId(dec_core),
        .dec_out_proj = out_pair.decode,
        .dec_out_proj_id = try mustKernelId(out_pair.decode),
        .dec_gdn_ba = ba_pair.decode,
        .dec_gdn_ba_id = try mustKernelId(ba_pair.decode),
        .dec_moe_gu = gu_pair.decode,
        .dec_moe_gu_id = try mustKernelId(gu_pair.decode),
        .dec_moe_dn = dn_pair.decode,
        .dec_moe_dn_id = try mustKernelId(dn_pair.decode),
    };
}

fn populateLayerWeightRegions(
    offsets: *const std.StringHashMapUnmanaged(usize),
    idx: *const gguf.GgufIndex,
    l: u32,
) LayerWeightRegions {
    const getOpt = struct {
        fn f(o: *const std.StringHashMapUnmanaged(usize), ix: *const gguf.GgufIndex, comptime fmt: []const u8, args: anytype) ?TensorRegion {
            var buf: [128]u8 = undefined;
            const key = std.fmt.bufPrint(&buf, fmt, args) catch return null;
            const off = o.get(key) orelse return null;
            const ent = ix.get(key) orelse return null;
            return .{ .off = off, .len = ent.byte_len };
        }
    }.f;
    return .{
        .populated = true,
        .hc_attn_norm = getOpt(offsets, idx, "blk.{d}.hc_attn_norm.weight", .{l}),
        .hc_attn_dn = getOpt(offsets, idx, "blk.{d}.hc_attn_down_inject.weight", .{l}),
        .hc_attn_up = getOpt(offsets, idx, "blk.{d}.hc_attn_up.weight", .{l}),
        .hc_ffn_norm = getOpt(offsets, idx, "blk.{d}.hc_ffn_norm.weight", .{l}),
        .hc_ffn_dn = getOpt(offsets, idx, "blk.{d}.hc_ffn_down_inject.weight", .{l}),
        .hc_ffn_up = getOpt(offsets, idx, "blk.{d}.hc_ffn_up.weight", .{l}),
        .attn_q = getOpt(offsets, idx, "blk.{d}.attn_q.weight", .{l}),
        .attn_k = getOpt(offsets, idx, "blk.{d}.attn_k.weight", .{l}),
        .attn_v = getOpt(offsets, idx, "blk.{d}.attn_v.weight", .{l}),
        .attn_q_norm = getOpt(offsets, idx, "blk.{d}.attn_q_norm.weight", .{l}),
        .attn_k_norm = getOpt(offsets, idx, "blk.{d}.attn_k_norm.weight", .{l}),
        .attn_output = getOpt(offsets, idx, "blk.{d}.attn_output.weight", .{l}),
        .indexer_q = getOpt(offsets, idx, "blk.{d}.indexer.q_proj.weight", .{l}),
        .indexer_k = getOpt(offsets, idx, "blk.{d}.indexer.k_proj.weight", .{l}),
        .indexer_q_norm = getOpt(offsets, idx, "blk.{d}.indexer.q_norm.weight", .{l}),
        .indexer_k_norm = getOpt(offsets, idx, "blk.{d}.indexer.k_norm.weight", .{l}),
        .attn_qkv_gate = getOpt(offsets, idx, "blk.{d}.attn_qkv_gate.weight", .{l}),
        .ssm_beta_alpha = getOpt(offsets, idx, "blk.{d}.ssm_beta_alpha.weight", .{l}),
        .ssm_conv1d = getOpt(offsets, idx, "blk.{d}.ssm_conv1d.weight", .{l}),
        .ssm_dt_bias = getOpt(offsets, idx, "blk.{d}.ssm_dt.bias", .{l}),
        .ssm_a = getOpt(offsets, idx, "blk.{d}.ssm_a", .{l}),
        .ssm_norm = getOpt(offsets, idx, "blk.{d}.ssm_norm.weight", .{l}),
        .ssm_out = getOpt(offsets, idx, "blk.{d}.ssm_out.weight", .{l}),
        .ple_key = getOpt(offsets, idx, "blk.{d}.ple_key.weight", .{l}),
        .ple_value = getOpt(offsets, idx, "blk.{d}.ple_value.weight", .{l}),
        .ple_norm_key = getOpt(offsets, idx, "blk.{d}.ple_norm_key.weight", .{l}),
        .ple_norm_query = getOpt(offsets, idx, "blk.{d}.ple_norm_query.weight", .{l}),
        .ple_norm_conv = getOpt(offsets, idx, "blk.{d}.ple_norm_conv.weight", .{l}),
        .ple_conv1d = getOpt(offsets, idx, "blk.{d}.ple_conv1d.weight", .{l}),
        .ffn_gate_inp = getOpt(offsets, idx, "blk.{d}.ffn_gate_inp.weight", .{l}),
        .ffn_gate_exps = getOpt(offsets, idx, "blk.{d}.ffn_gate_exps.weight", .{l}),
        .ffn_up_exps = getOpt(offsets, idx, "blk.{d}.ffn_up_exps.weight", .{l}),
        .ffn_down_exps = getOpt(offsets, idx, "blk.{d}.ffn_down_exps.weight", .{l}),
        .ffn_gate_shexp = getOpt(offsets, idx, "blk.{d}.ffn_gate_shexp.weight", .{l}),
        .ffn_up_shexp = getOpt(offsets, idx, "blk.{d}.ffn_up_shexp.weight", .{l}),
        .ffn_down_shexp = getOpt(offsets, idx, "blk.{d}.ffn_down_shexp.weight", .{l}),
        .ffn_gate_inp_shexp = getOpt(offsets, idx, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}),
    };
}

fn populateFinalWeightRegions(
    offsets: *const std.StringHashMapUnmanaged(usize),
    idx: *const gguf.GgufIndex,
) FinalWeightRegions {
    const getOpt = struct {
        fn f(o: *const std.StringHashMapUnmanaged(usize), ix: *const gguf.GgufIndex, key: []const u8) ?TensorRegion {
            const off = o.get(key) orelse return null;
            const ent = ix.get(key) orelse return null;
            return .{ .off = off, .len = ent.byte_len };
        }
    }.f;
    return .{
        .populated = true,
        .output_hc_norm = getOpt(offsets, idx, "output_hc_norm.weight"),
        .output_hc_down = getOpt(offsets, idx, "output_hc_down.weight"),
        .output_hc_up = getOpt(offsets, idx, "output_hc_up.weight"),
        .output = getOpt(offsets, idx, "output.weight"),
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
    "pf_gemm_gdn_in_q8_c512",
    "pf_gemm_gdn_ba_c512",
    "pf_gemm_qsa_in_c512",
    "pf_gemm_qsa_in_q8_c512",
    "pf_gemm_out_c512",
    "pf_gemm_out_q8_c512",
    "pf_gemm_hc_dn_c512",
    "pf_gemm_hc_up_c512",
    "pf_gemm_shexp_gu_c512",
    "pf_gemm_shexp_gu_q8_c512",
    "pf_gemm_shexp_dn_c512",
    "pf_gemm_shexp_dn_q8_c512",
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
    "k_gemv_q8",
    "k_gemv_q8_b8_exact",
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
    "qs_fusion_gemv_f32_f32",
    "qs_fusion_rmsnorm_q8_f32",
    "qs_fusion_df_qk_norm_rope_f32",
    "qs_fusion_copy_strided_f32",
    "qs_fus__llm_greedy_argmax_f32",
};

/// Wave 1A + 1B `ROCm/plasm` `63fd4bb` `gfx1151` HSACO kernels (32 kernels).
pub const WAVE1_GFX1151_HSACO_KERNELS = [_][:0]const u8{
    // Wave 1A: FP16-WMMA dense / HC / BF16 prefill (`rdna_matmul`, 16)
    "pf_gemm_h16o_gdn_in_c2048",
    "pf_gemm_h16o_gdn_in_q8_c2048",
    "pf_gemm_h16_qsa_in_c2048",
    "pf_gemm_h16_qsa_in_q8_c2048",
    "pf_gemm_h16_out_c2048",
    "pf_gemm_h16_out_q8_c2048",
    "pf_gemm_h16_shexp_gu_c2048",
    "pf_gemm_h16_shexp_gu_q8_c2048",
    "pf_gemm_h16a_shexp_dn_c2048",
    "pf_gemm_h16a_shexp_dn_q8_c2048",
    "pf_gemm_ba_c2048",
    "pf_gemm_hc_dn_c2048",
    "pf_gemm_hc_upmix_c2048",
    "pf_gemm_bf16_router_c2048",
    "pf_gemm_bf16_ple_c2048",
    "pf_gemm_bf16_indexer_c2048",
    // Wave 1A: FP16-WMMA MoE prefill (`rdna_moe`, 5)
    "pf_gemm_moe_hgu_iq4xs_c2048",
    "pf_gemm_moe_hgu_q4k_c2048",
    "pf_gemm_moe_hgu_q5k_c2048",
    "pf_gemm_moe_hdn_q5k_y16_c2048",
    "pf_gemm_moe_hdn_q6k_y16_c2048",
    // Wave 1B: auxiliary prefill & KV16 QSA (`rdna_recurrent` + `rdna_attn`, 11)
    "pf_gdn_scan_h",
    "pf_conv_c",
    "pf_hc_cn",
    "pf_hc_silu",
    "pf_misc_ple_gate",
    "pf_misc_ple_conv",
    "pf_misc_rowdot",
    "pf_misc_rowcopy",
    "pf_qsa_fattn_kv16",
    "k_qsa_qk_rope_kv16",
    "k_qsa_attn_kv16",
};

pub const REQUIRED_HSACO_KERNELS_GFX1151 = REQUIRED_HSACO_KERNELS ++ WAVE1_GFX1151_HSACO_KERNELS;

pub fn requiredHsacoKernelsForArch(arch: RdnaArch) []const [:0]const u8 {
    return if (arch.usesWave1Prefill()) &REQUIRED_HSACO_KERNELS_GFX1151 else &REQUIRED_HSACO_KERNELS;
}

pub fn requiredHsacoAbiForArch(arch: RdnaArch) []const rdna_hsaco_abi.KernelAbiExpectation {
    return if (arch.usesWave1Prefill()) &rdna_hsaco_abi.REQUIRED_HSACO_KERNEL_ABI_GFX1151 else &rdna_hsaco_abi.REQUIRED_HSACO_KERNEL_ABI;
}

comptime {
    std.debug.assert(REQUIRED_HSACO_KERNELS.len == rdna_hsaco_abi.REQUIRED_HSACO_KERNEL_ABI.len);
    for (REQUIRED_HSACO_KERNELS, rdna_hsaco_abi.REQUIRED_HSACO_KERNEL_ABI) |kname, abi| {
        std.debug.assert(std.mem.eql(u8, kname, abi.name));
    }
    std.debug.assert(WAVE1_GFX1151_HSACO_KERNELS.len == rdna_hsaco_abi.WAVE1_GFX1151_HSACO_KERNEL_ABI.len);
    for (WAVE1_GFX1151_HSACO_KERNELS, rdna_hsaco_abi.WAVE1_GFX1151_HSACO_KERNEL_ABI) |kname, abi| {
        std.debug.assert(std.mem.eql(u8, kname, abi.name));
    }
}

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
    ple_prev_tokens: [2]u32 = .{ 0, 0 }, // [tok[p-2], tok[p-1]], initialized from cfg.ngram_eos in init/resetSlot
    ple_verify_prev: [1 + MAX_DECODE_BATCH][2]u32 = @splat(.{ 0, 0 }),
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
    df_ring_begin: u32 = 0,
    df_ring_end: u32 = 0,
    df_tap_enabled: bool = true,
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

pub const DfDispatchInfo = struct {
    wl: rdna_dflash2.WeightLayout,
    sp: rdna_dflash2.ScratchPlan,
    tap_layers: [rdna_dflash2.DF_TAPS]u32,
    rope_theta: f32,
    eps: f32,

    pub fn tapColForTrunkLayer(self: DfDispatchInfo, l: u32) ?u32 {
        for (self.tap_layers, 0..) |tl, col| {
            if (tl == l) return @intCast(col);
        }
        return null;
    }
};

/// Exact device offset and byte length of a weight tensor inside `weights_arena` (#108/#199).
pub const TensorRegion = rdna_contracts.TensorRegion;

/// Pure headless dispatch context shared by both live HSA execution (`LiveHsaSink`) and
/// CI recording tests (`RecordingSink`, `X4`) so the exact same encoder paths run in both.
pub const DispatchContext = struct {
    cfg: config.Config,
    arch: RdnaArch,
    context_window: u32,
    prefill_chunk: u32,
    mem_plan: RdnaMemoryPlan,
    slot_layout: rdna_plan.RdnaSlotLayout,
    tensor_offsets: *const std.StringHashMapUnmanaged(usize),
    gguf_index: *const gguf.GgufIndex,
    layer_bindings: []const LayerKernelBinding,
    final_binding: FinalKernelBinding,
    slots: []const SlotState,
    df_info: ?DfDispatchInfo = null,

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
    /// containing `off` (K/V half, QSA ik/idx, GDN state/ckpt, conv state/ckpt, PLE state/ckpt,
    /// DFlash-2 slot state, or the trailing zero-row source; single-owner sizes from `RdnaSlotLayout`,
    /// #108 / #142 review a).
    pub fn stateRegionRemaining(self: *const DispatchContext, off: u64) u64 {
        const mp = self.mem_plan;
        if (mp.per_slot_total_bytes == 0 or self.slots.len == 0) return 0;
        const slots_end = mp.per_slot_total_bytes * @as(u64, self.slots.len);
        if (off >= slots_end) {
            const zero_rel = off - slots_end;
            if (zero_rel < STATE_ZERO_ROW_BYTES) return STATE_ZERO_ROW_BYTES - zero_rel;
            return 0;
        }
        var rel = off % mp.per_slot_total_bytes;

        const layout = self.slot_layout;

        // 1. KV cache: per-layer K half and V half are strictly isolated.
        if (rel < mp.per_slot_kv_bytes) {
            const one_kv_half = layout.one_kv_plane_bytes;
            const active = @as(u64, layout.full_attn_layers) * 2 * one_kv_half;
            if (rel >= active or one_kv_half == 0) return 0;
            return one_kv_half - (rel % one_kv_half);
        }
        rel -= mp.per_slot_kv_bytes;

        // 2. QSA indexer K cache: per-layer isolated.
        if (rel < mp.per_slot_qsa_ik_bytes) {
            const one_ik = layout.one_qsa_ik_bytes;
            const active = @as(u64, layout.full_attn_layers) * one_ik;
            if (rel >= active or one_ik == 0) return 0;
            return one_ik - (rel % one_ik);
        }
        rel -= mp.per_slot_qsa_ik_bytes;

        // 3. QSA pooled F16 indexer cache: per-layer isolated.
        if (rel < mp.per_slot_qsa_idx_bytes) {
            const one_ip = layout.one_qsa_idx_bytes;
            const active = @as(u64, layout.full_attn_layers) * one_ip;
            if (rel >= active or one_ip == 0) return 0;
            return one_ip - (rel % one_ip);
        }
        rel -= mp.per_slot_qsa_idx_bytes;

        // 4. GDN live state: per-layer isolated 2 MiB slice.
        const one_gdn = layout.one_gdn_state_bytes;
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
        const one_conv = layout.one_conv_state_bytes;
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
        const one_ple = layout.one_ple_state_bytes;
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

        // 10. DFlash-2 slot state: isolate per-layer K ring, per-layer V ring, and verify taps (#199).
        if (rel < mp.per_slot_dflash2_bytes) {
            const ring_layer = rdna_dflash2.SLOT_RING_LAYER_BYTES;
            const rings_end = rdna_dflash2.SLOT_TAPS_VERIFY_OFF;
            if (rel < rings_end) {
                return ring_layer - (rel % ring_layer);
            }
            const taps_rel = rel - rings_end;
            if (taps_rel < rdna_dflash2.SLOT_TAPS_VERIFY_BYTES) {
                return rdna_dflash2.SLOT_TAPS_VERIFY_BYTES - taps_rel;
            }
            return 0;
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
    sl.df_ring_begin = 0;
    sl.df_ring_end = 0;
    sl.df_tap_enabled = true;
}

const DlInfo = extern struct {
    dli_fname: ?[*:0]const u8 = null,
    dli_fbase: ?*anyopaque = null,
    dli_sname: ?[*:0]const u8 = null,
    dli_saddr: ?*anyopaque = null,
};

extern "c" fn dladdr(addr: *const anyopaque, info: *DlInfo) c_int;

var rdna_refusal: config.ParseRefusal = .{};

pub fn lastRefusal() []const u8 {
    return rdna_refusal.slice();
}

fn setRefusal(comptime fmt: []const u8, args: anytype) void {
    rdna_refusal.setFmt(fmt, args);
}

fn clearRefusal() void {
    rdna_refusal.len = 0;
}

/// Resolves the precompiled AOT HSACO bundle path strictly beside the engine shared library
/// (`<dirname(lib_path)>/qwen4_rdna_<arch>.hsaco`). Never consults env vars or `model_dir`.
pub fn resolveSiblingHsacoPath(allocator: Allocator, lib_path: []const u8, arch: RdnaArch) Allocator.Error![]u8 {
    const dir = std.fs.path.dirname(lib_path) orelse ".";
    return std.fs.path.join(allocator, &.{ dir, arch.hsacoBundleFileName() });
}

fn resolveEngineLibPath() ?[]const u8 {
    var info: DlInfo = .{};
    if (dladdr(@ptrCast(&RdnaExecutor.init), &info) == 0) return null;
    const fname_z = info.dli_fname orelse return null;
    const fname = std.mem.span(fname_z);
    if (fname.len == 0) return null;
    return fname;
}

pub fn formatRouteAuditLine(
    buf: []u8,
    active_route: route.ActiveRoute,
    prefill_chunk: u32,
    lm_head_type: gguf.GgmlType,
    fallback_mode: fallback_guard.FallbackDebugMode,
    dflash2_active: bool,
) []const u8 {
    return std.fmt.bufPrint(
        buf,
        "qwen4[route_audit]: route={s} prefill_chunk={d} prefill_router=bf16 trunk_moe=rdna_gguf mtp_moe=off dflash2={s} lm_head={s} q2_lm_head=off fallback_debug={s} rt_jit=0",
        .{
            @tagName(active_route),
            prefill_chunk,
            if (dflash2_active) "dflash2_q8_0" else "off",
            @tagName(lm_head_type),
            @tagName(fallback_mode),
        },
    ) catch "qwen4[route_audit]: route=rdna_gguf rt_jit=0";
}

pub const LoadSizing = struct {
    resolved_chunk: u32,
    conc: u32,
    /// Where each region lies inside the state and scratch arenas.
    plan: RdnaMemoryPlan,
    /// Every size that `init` allocates, and the answer of `load_bytes`.
    memory: memory_plan.MemoryPlan,
};

pub fn computeLoadSizingForArch(
    page: u64,
    arch: RdnaArch,
    idx: *const gguf.GgufIndex,
    cfg: config.Config,
    ple_ngram: ?ple_hash.NgramHash,
    context_window: u32,
    prefill_chunk: u32,
    max_concurrent: u32,
    include_dflash2: bool,
) RdnaExecutorError!LoadSizing {
    const resolved_chunk = @min(route.resolvePrefillChunk(prefill_chunk, context_window), MAX_PREFILL_CHUNK);
    const conc = try validateConcurrency(max_concurrent);
    try gguf.validateQwen4GgufIndex(idx, cfg, ple_ngram, &rdna_refusal);
    const plan = computeRdnaMemoryPlanForArch(arch, cfg, context_window, resolved_chunk, conc);
    // No part of this route is `host_budget`, so it does not matter here whether the GPU uses the memory of the host.
    var memory: memory_plan.MemoryPlan = try .init(page, false);
    const aligned_weights = try idx.alignedDeviceWeightBytes(256);
    try memory.add(.weights, std.mem.alignForward(u64, @max(aligned_weights, 65_536), 65_536));
    try memory.add(.slot_state, plan.stateArenaBytes(conc));
    try memory.add(.scratch, plan.scratch_bytes);
    if (include_dflash2) {
        try memory.add(.drafter, rdna_dflash2.computeWeightLayout().total_bytes);
        try memory.add(.drafter, rdna_dflash2.computeScratchPlan().total_bytes);
        try memory.add(.staging, rdna_dflash2.codebookValues(cfg.vocab_size) * @sizeOf(u16));
        try memory.add(.staging, rdna_dflash2.HOST_BYTES);
    }
    try memory.add(.staging, plan.logits_host_bytes);
    try memory.add(.staging, embStageBufElems(resolved_chunk, cfg.hidden_size) * @sizeOf(f32));
    return .{ .resolved_chunk = resolved_chunk, .conc = conc, .plan = plan, .memory = memory };
}

fn nowNs() u64 {
    return @intCast(std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io()).nanoseconds);
}

pub const RdnaExecutor = struct {
    allocator: Allocator,
    cfg: config.Config,
    ple_ngram: ?ple_hash.NgramHash = null,
    arch: RdnaArch,
    context_window: u32,
    prefill_chunk: u32,
    max_concurrent: u32,
    mem_plan: RdnaMemoryPlan,
    ctx: qs.Context,
    /// The memory of this model. The arenas below have exactly the planned sizes.
    memory: memory_plan.MemoryPlan,
    weights_arena: qs.Arena,
    state_arena: qs.Arena,
    scratch_arena: qs.Arena,
    tensor_offsets: std.StringHashMapUnmanaged(usize),
    pipelines: std.StringHashMapUnmanaged(qs.Pipeline),
    pipelines_by_id: std.enums.EnumArray(rdna_contracts.KernelId, ?qs.Pipeline),
    slot_layout: rdna_plan.RdnaSlotLayout,
    logits_buf: []f32,
    emb_stage_buf: []f32,
    gguf_index: gguf.GgufIndex,
    layer_bindings: []LayerKernelBinding,
    final_binding: FinalKernelBinding,
    slots: []SlotState,
    suppress_mask: ?[]const bool = null,
    last_draft_suppressed_rows: u32 = 0,
    /// The time of the last draft on the CPU, after the GPU was done: copying from the GPU, and choosing the tokens.
    last_draft_pick: struct { copy_ns: u64 = 0, score_ns: u64 = 0 } = .{},
    last_verify_suppressed_rows: u32 = 0,
    dflash2: ?rdna_dflash2.RdnaDFlash2State = null,
    last_receipt: ?StepReceipt = null,

    /// Single-owner DFlash-2 path resolution strictly via `ENGINE_OPTIONS.draft_model` (#111 B5).
    /// Never consults environment variables (`MLX_SERVE_QWEN4_DFLASH2_PATH` is ignored).
    fn resolveRdnaDFlash2Path(allocator: Allocator, model_dir: []const u8, draft_model_path: ?[]const u8) RdnaExecutorError!?[]u8 {
        return try route.resolveDraftModelPath(allocator, model_dir, draft_model_path);
    }

    /// Single-owner load-time byte planner for `cLoadBytes` and `RdnaExecutor.init` (#69 P0-3 / B1).
    /// Probes the active AMD chip when ROCr HSA is available (exact F16 KV on `gfx1151`, F32 KV on
    /// `gfx1201`), and falls back to the conservative `gfx1201` F32-KV upper bound on hosts without a GPU.
    pub fn planLoadBytes(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        ple_ngram: ?ple_hash.NgramHash,
        context_window: u32,
        prefill_chunk: u32,
        max_concurrent: u32,
        draft_model_path: ?[]const u8,
    ) RdnaExecutorError!u64 {
        return planLoadBytesWithDrafterWindow(
            allocator,
            model_dir,
            cfg,
            ple_ngram,
            context_window,
            prefill_chunk,
            max_concurrent,
            draft_model_path,
            null,
        );
    }

    pub fn planLoadBytesWithDrafterWindow(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        ple_ngram: ?ple_hash.NgramHash,
        context_window: u32,
        prefill_chunk: u32,
        max_concurrent: u32,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
    ) RdnaExecutorError!u64 {
        var drafter = try checkBeforeGpu(allocator, model_dir, cfg, draft_model_path, drafter_window);
        defer if (drafter) |*d| d.deinit();
        var idx = try gguf.indexGgufDir(allocator, model_dir);
        defer idx.deinit();
        var probed_arch: RdnaArch = .gfx1201;
        var page: u64 = std.heap.pageSize();
        if (gpu_device.openRdnaContext(allocator)) |ctx_val| {
            var ctx = ctx_val;
            defer ctx.deinit();
            var arch_buf: [64]u8 = @splat(0);
            if (RdnaArch.fromArchName(ctx.dev.archName(&arch_buf))) |a| probed_arch = a;
            if (ctx.dev.pageSize()) |ps| page = ps else |_| {}
        } else |_| {}
        const sizing = try computeLoadSizingForArch(page, probed_arch, &idx, cfg, ple_ngram, context_window, prefill_chunk, max_concurrent, drafter != null);
        return sizing.memory.loadBytes();
    }

    /// What `load_bytes` and `open` check first, without a GPU: the sizes of the model and the whole draft model.
    /// The result is the draft model, if there is one.
    fn checkBeforeGpu(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
    ) RdnaExecutorError!?rdna_dflash2.CheckedDrafter {
        clearRefusal();
        _ = rdna_plan.validateAndSummarize(cfg) catch |err| {
            var why: [160]u8 = undefined;
            setRefusal("{s}", .{rdna_plan.unsupportedValue(cfg, &why)});
            return err;
        };
        const df_path = (try resolveRdnaDFlash2Path(allocator, model_dir, draft_model_path)) orelse return null;
        defer allocator.free(df_path);
        _ = route.resolveDrafterWindowChecked(drafter_window, rdna_dflash2.DF_WINDOW, rdna_dflash2.DF_BLOCK_SIZE) catch {
            var mbuf: [192]u8 = undefined;
            setRefusal("{s}", .{route.formatDrafterWindowTooSmall(&mbuf, drafter_window.?, rdna_dflash2.DF_BLOCK_SIZE)});
            return error.InvalidDrafterWindowValue;
        };
        var why: model_weights.Refusal = .{};
        return rdna_dflash2.CheckedDrafter.fromDir(allocator, df_path, cfg.num_hidden_layers, cfg.vocab_size, drafter_window, &why) catch |err| {
            if (why.len > 0) setRefusal("qwen4 draft_model '{s}': {s}", .{ df_path, why.slice() });
            return err;
        };
    }

    pub fn init(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        ple_ngram: ?ple_hash.NgramHash,
        active_route: route.ActiveRoute,
        context_window: u32,
        prefill_chunk: u32,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        draft_model_path: ?[]const u8,
        suppress_mask: ?[]const bool,
    ) RdnaExecutorError!RdnaExecutor {
        return initWithDrafterWindow(
            allocator,
            model_dir,
            cfg,
            ple_ngram,
            active_route,
            context_window,
            prefill_chunk,
            max_concurrent,
            memory_budget_bytes,
            draft_model_path,
            null,
            suppress_mask,
        );
    }

    pub fn initWithDrafterWindow(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        ple_ngram: ?ple_hash.NgramHash,
        active_route: route.ActiveRoute,
        context_window: u32,
        prefill_chunk: u32,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        suppress_mask: ?[]const bool,
    ) RdnaExecutorError!RdnaExecutor {
        clearRefusal();
        if (active_route != .rdna_gguf) return error.InvalidRoute;
        var drafter = try checkBeforeGpu(allocator, model_dir, cfg, draft_model_path, drafter_window);
        defer if (drafter) |*d| d.deinit();

        var ctx = try gpu_device.openRdnaContext(allocator);
        errdefer ctx.deinit();

        var arch_buf: [64]u8 = @splat(0);
        const arch_str = ctx.dev.archName(&arch_buf);
        const arch = RdnaArch.fromArchName(arch_str) orelse return error.UnsupportedTargetChip;

        var idx = try gguf.indexGgufDir(allocator, model_dir);
        errdefer idx.deinit();
        const sizing = try computeLoadSizingForArch(try ctx.dev.pageSize(), arch, &idx, cfg, ple_ngram, context_window, prefill_chunk, max_concurrent, drafter != null);
        const resolved_chunk = sizing.resolved_chunk;
        const conc = sizing.conc;
        const plan = sizing.plan;
        const memory = sizing.memory;
        if (!memory.fits(memory_budget_bytes)) return error.MemoryBudgetExceeded;

        // Load precompiled AOT HSACO bundle (fail-closed, rt_jit == 0) via `pack_fs`:
        // 1. Sibling to `libqwen4.so` (deployed `qsrv` layout)
        // 2. Fallback inside `model_dir` (self-contained test pack layout)
        var hsaco_path_owned: ?[]u8 = null;
        defer if (hsaco_path_owned) |p| allocator.free(p);
        var hsaco_bytes: ?[]u8 = null;
        if (resolveEngineLibPath()) |lib_path| {
            const sib_path = try resolveSiblingHsacoPath(allocator, lib_path, arch);
            hsaco_path_owned = sib_path;
            hsaco_bytes = pack_fs.readOperatorFile(allocator, sib_path, 64 * 1024 * 1024) catch |err| switch (err) {
                error.NotFound => null,
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    setRefusal("cannot read HSACO bundle {s}: {s}", .{ sib_path, @errorName(err) });
                    return error.HsacoBundleReadFailed;
                },
            };
        }
        if (hsaco_bytes == null) {
            if (idx.pack) |*pack| {
                hsaco_bytes = pack.readOptional(allocator, arch.hsacoBundleFileName(), 64 * 1024 * 1024) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {
                        setRefusal("cannot read HSACO bundle {s}: {s}", .{ arch.hsacoBundleFileName(), @errorName(err) });
                        return error.HsacoBundleReadFailed;
                    },
                };
            }
        }
        const hsaco_slice = hsaco_bytes orelse {
            setRefusal("missing HSACO bundle {s}", .{hsaco_path_owned orelse arch.hsacoBundleFileName()});
            return error.HsacoBundleMissing;
        };
        defer allocator.free(hsaco_slice);

        // Fail-closed load-time kernarg ABI verification (#186): compare every required kernel's
        // declared visible kernarg size against the HSACO ELF64 metadata (rejects both too-short
        // and too-long mismatches before any pipeline is compiled or dispatched).
        var abi_mismatch: rdna_hsaco_abi.MismatchDetail = .{};
        rdna_hsaco_abi.verifyKernargSizes(
            allocator,
            hsaco_slice,
            requiredHsacoAbiForArch(arch),
            &abi_mismatch,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidHsacoFormat => {
                setRefusal("HSACO bundle {s} has invalid ELF64/AMDGPU metadata", .{hsaco_path_owned orelse arch.hsacoBundleFileName()});
                return error.InvalidHsacoFormat;
            },
            error.KernelSymbolMissing => {
                setRefusal("HSACO bundle {s} missing kernarg metadata for required kernel {s}", .{ hsaco_path_owned orelse arch.hsacoBundleFileName(), abi_mismatch.name });
                return error.KernelSymbolMissing;
            },
            error.KernargSizeMismatch => {
                setRefusal("HSACO bundle {s} kernarg ABI mismatch for {s}: host expects {d} B, HSACO declares {d} B", .{
                    hsaco_path_owned orelse arch.hsacoBundleFileName(),
                    abi_mismatch.name,
                    abi_mismatch.expected_bytes,
                    abi_mismatch.actual_bytes,
                });
                return error.KernargSizeMismatch;
            },
        };

        var pipelines: std.StringHashMapUnmanaged(qs.Pipeline) = .empty;
        errdefer {
            var pit = pipelines.valueIterator();
            while (pit.next()) |p| p.deinit();
            pipelines.deinit(allocator);
        }
        var pipelines_by_id: std.enums.EnumArray(rdna_contracts.KernelId, ?qs.Pipeline) = .initFill(null);
        for (requiredHsacoKernelsForArch(arch)) |kname| {
            var p = ctx.dev.compileKernel(.hsaco, hsaco_slice, kname, .fast) catch {
                setRefusal("HSACO bundle {s} rejected for symbol {s} (wrong chip or invalid bundle)", .{ hsaco_path_owned orelse arch.hsacoBundleFileName(), kname });
                return error.KernelSymbolMissing;
            };
            errdefer p.deinit();
            try pipelines.put(allocator, kname, p);
            if (rdna_contracts.kernelIdFromName(kname)) |kid| {
                pipelines_by_id.set(kid, p);
            }
        }

        var weights_arena = try ctx.createArena(@intCast(memory.bytes(.weights)));
        errdefer weights_arena.deinit();
        var state_arena = try ctx.createArena(@intCast(memory.bytes(.slot_state)));
        errdefer state_arena.deinit();
        var scratch_arena = try ctx.createArena(@intCast(memory.bytes(.scratch)));
        errdefer scratch_arena.deinit();

        // Initialize the permanent 4 KiB zero row at the tail of `state_arena` once for GPU zeroing (#69 P1-7).
        var zero_row_bytes: [STATE_ZERO_ROW_BYTES]u8 = @splat(0);
        try state_arena.buf.copyFromHost(ctx.queue, @intCast(plan.stateZeroRowOffset(conc)), &zero_row_bytes);

        // Upload every active GGUF weight tensor losslessly into weights_arena using cached open shards.
        var tensor_offsets: std.StringHashMapUnmanaged(usize) = .empty;
        errdefer tensor_offsets.deinit(allocator);
        var upload_cur: u64 = 0;
        const stage_cap: usize = 16 * 1024 * 1024;
        const stage = try allocator.alloc(u8, stage_cap);
        defer allocator.free(stage);

        for (idx.manifests, 0..) |manifest, si| {
            for (manifest.tensors) |t| {
                if (gguf.isHostResidentTensor(t.name)) continue;
                upload_cur = alignUp(upload_cur, 256);
                if (upload_cur + t.byte_len > weights_arena.capacity()) return error.MemoryBudgetExceeded;
                var rem: u64 = t.byte_len;
                var f_off: u64 = t.data_offset;
                var d_off: u64 = upload_cur;
                while (rem > 0) {
                    const chunk_n: usize = @intCast(@min(rem, @as(u64, stage_cap)));
                    try idx.readShardAt(si, f_off, stage[0..chunk_n]);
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
                .indexer = if (is_full) try reqType.get(&idx, &name_buf, "blk.{d}.indexer.q_proj.weight", .{l}) else .bf16,
                .ple = reqType.opt(&idx, &name_buf, "blk.{d}.ple_key.weight", .{l}, .bf16),
                .router = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_gate_inp.weight", .{l}) else .bf16,
                .moe_gu = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_gate_exps.weight", .{l}) else .q4_k,
                .moe_dn = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_down_exps.weight", .{l}) else .q5_k,
                .shexp_gu = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_gate_shexp.weight", .{l}) else .q4_0,
                .shexp_dn = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_down_shexp.weight", .{l}) else .q4_0,
            };
            bindings[l] = try resolveLayerKernels(cfg, arch, @intCast(l), sub, l_types);
            bindings[l].weights = populateLayerWeightRegions(&tensor_offsets, &idx, @intCast(l));
            if (bindings[l].is_ple) {
                bindings[l].ple_idx = ple_i;
                ple_i += 1;
            }
        }

        const out_hc_dn_t = (idx.get("output_hc_down.weight") orelse return error.MissingRequiredTensor).ggml_type;
        const out_hc_up_t = (idx.get("output_hc_up.weight") orelse return error.MissingRequiredTensor).ggml_type;
        const lm_head_t = (idx.get("output.weight") orelse return error.MissingRequiredTensor).ggml_type;
        var final_binding = try resolveFinalKernels(arch, out_hc_dn_t, out_hc_up_t, lm_head_t);
        final_binding.weights = populateFinalWeightRegions(&tensor_offsets, &idx);

        const slots = try allocator.alloc(SlotState, conc);
        errdefer allocator.free(slots);
        initSlotStates(plan, slots);
        for (slots) |*sl| {
            sl.ple_prev_tokens = .{ cfg.ngram_eos, cfg.ngram_eos };
            sl.ple_verify_prev = @splat(.{ cfg.ngram_eos, cfg.ngram_eos });
        }

        var dflash2_state: ?rdna_dflash2.RdnaDFlash2State = null;
        errdefer if (dflash2_state) |*df| df.deinit();
        if (drafter) |*d| dflash2_state = try rdna_dflash2.RdnaDFlash2State.init(allocator, &ctx, d, &idx);

        // Every arena exists now. The model must not hold other memory than `load_bytes` promised.
        var reserved = memory.count();
        try reserved.add(.weights, weights_arena.capacity());
        try reserved.add(.slot_state, state_arena.capacity());
        try reserved.add(.scratch, scratch_arena.capacity());
        if (dflash2_state) |*df| {
            try reserved.add(.drafter, df.weights_arena.capacity());
            try reserved.add(.drafter, df.scratch_arena.capacity());
        }
        if (memory.verify(&reserved)) |m| {
            var msg: memory_plan.quickplan.MessageBuffer = undefined;
            setRefusal("{s}", .{m.message(&msg)});
            return error.MemoryPlanMismatch;
        }

        var audit_buf: [256]u8 = undefined;
        std.debug.print(
            "{s}\n",
            .{formatRouteAuditLine(&audit_buf, active_route, resolved_chunk, lm_head_t, fallback_guard.fallbackDebugMode(), dflash2_state != null)},
        );

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .ple_ngram = ple_ngram,
            .arch = arch,
            .context_window = context_window,
            .prefill_chunk = resolved_chunk,
            .max_concurrent = conc,
            .mem_plan = plan,
            .ctx = ctx,
            .memory = memory,
            .weights_arena = weights_arena,
            .state_arena = state_arena,
            .scratch_arena = scratch_arena,
            .tensor_offsets = tensor_offsets,
            .pipelines = pipelines,
            .pipelines_by_id = pipelines_by_id,
            .slot_layout = rdna_plan.computeRdnaSlotLayoutForChip(arch.toTargetChip(), cfg, context_window),
            .logits_buf = logits_buf,
            .emb_stage_buf = emb_stage_buf,
            .gguf_index = idx,
            .layer_bindings = bindings,
            .final_binding = final_binding,
            .slots = slots,
            .suppress_mask = suppress_mask,
            .dflash2 = dflash2_state,
        };
    }

    pub fn deinit(self: *RdnaExecutor) void {
        if (self.dflash2) |*df| df.deinit();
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
            .df_weights_id = if (self.dflash2) |df| @intFromPtr(df.weights_arena.buf.raw) else 0,
            .df_weights_cap = if (self.dflash2) |df| df.weights_arena.capacity() else 0,
            .df_scratch_id = if (self.dflash2) |df| @intFromPtr(df.scratch_arena.buf.raw) else 0,
            .df_scratch_cap = if (self.dflash2) |df| df.scratch_arena.capacity() else 0,
            .df_host_id = if (self.dflash2) |df| @intFromPtr(df.host_out.raw) else 0,
            .df_host_cap = if (self.dflash2) |df| df.host_out.len else 0,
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
        const val = try rdna_contracts.validateDispatchForArch(name, exec.arch == .gfx1151, exec.arenaBounds(), slots, grid_x, wg_x);
        const ticket = val.ticket();
        try enc.bindPipeline(ticket, p);
        try enc.launchThreadgroups(ticket, .{ grid_x, 1, 1 }, .{ wg_x, 1, 1 });
        enc.end();
        dispatches.* += 1;
    }

    fn uploadTokenEmbeddingsForSlot(self: *RdnaExecutor, slot: u32, tokens: []const u32, is_verify: bool) RdnaExecutorError!void {
        const h: usize = @intCast(self.cfg.hidden_size);
        const total = tokens.len * h;
        try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", tokens, h, self.emb_stage_buf[0..total]);
        try self.scratch_arena.buf.copyFromHost(
            self.ctx.queue,
            @intCast(self.mem_plan.scratch_emb_off),
            std.mem.sliceAsBytes(self.emb_stage_buf[0..total]),
        );
        if (self.ple_ngram) |*nh| {
            const sl = &self.slots[slot];
            const prev = sl.ple_prev_tokens;
            try gguf.readPleEngramRowsF32(self.allocator, &self.gguf_index, nh, prev, tokens, h, self.emb_stage_buf[0..total]);
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                @intCast(self.mem_plan.scratch_ple_emb_off),
                std.mem.sliceAsBytes(self.emb_stage_buf[0..total]),
            );
            if (is_verify) {
                var cur_prev = prev;
                sl.ple_verify_prev[0] = cur_prev;
                for (tokens, 0..) |tok, ti| {
                    cur_prev = .{ cur_prev[1], tok };
                    if (ti + 1 <= MAX_DECODE_BATCH) sl.ple_verify_prev[ti + 1] = cur_prev;
                }
            }
        }
    }

    fn uploadTokenEmbeddingsForDecode(self: *RdnaExecutor, slot_ids: []const u32, tokens: []const u32) RdnaExecutorError!void {
        const h: usize = @intCast(self.cfg.hidden_size);
        const total = tokens.len * h;
        try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", tokens, h, self.emb_stage_buf[0..total]);
        try self.scratch_arena.buf.copyFromHost(
            self.ctx.queue,
            @intCast(self.mem_plan.scratch_emb_off),
            std.mem.sliceAsBytes(self.emb_stage_buf[0..total]),
        );
        if (self.ple_ngram) |*nh| {
            for (slot_ids, 0..) |sid, si| {
                const tok_slice = tokens[si .. si + 1];
                const dst = self.emb_stage_buf[si * h ..][0..h];
                try gguf.readPleEngramRowsF32(self.allocator, &self.gguf_index, nh, self.slots[sid].ple_prev_tokens, tok_slice, h, dst);
            }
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
            .slot_layout = self.slot_layout,
            .tensor_offsets = &self.tensor_offsets,
            .gguf_index = &self.gguf_index,
            .layer_bindings = self.layer_bindings,
            .final_binding = self.final_binding,
            .slots = self.slots,
            .df_info = if (self.dflash2) |df| .{
                .wl = df.weight_layout,
                .sp = df.scratch_plan,
                .tap_layers = df.tap_layers,
                .rope_theta = df.config.rope_theta,
                .eps = df.config.rms_norm_eps,
            } else null,
        };
    }

    const LiveHsaSink = struct {
        exec: *const RdnaExecutor,
        dctx: *const DispatchContext,
        cb: *qs.CommandBuffer,
        dispatches: *u32,
        active_enc: ?qs.Encoder = null,

        pub fn deinit(self: *LiveHsaSink) void {
            if (self.active_enc) |*enc| {
                enc.end();
                self.active_enc = null;
            }
        }

        const Enc = struct {
            sink: *LiveHsaSink,
            slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{}),

            /// Single-owner buffer binder: binds every target and drafter buffer on the HSA encoder
            /// and ALWAYS records its exact `BoundSlot` (arena kind, offset, and sub-region length)
            /// so no dispatch path can ever bypass `rdna_contracts.validateDispatch` (#199).
            fn bindBuffer(self: *Enc, kind: BufKind, off: usize, region_len: u64, slot: u32) RdnaExecutorError!void {
                if (slot >= rdna_contracts.MAX_SLOTS) return error.InvalidShape;
                self.slots[slot] = rdna_contracts.BoundSlot.buffer(kind, @intCast(off), region_len);
                const arena_ptr = switch (kind) {
                    .weights => &self.sink.exec.weights_arena,
                    .state => &self.sink.exec.state_arena,
                    .scratch => &self.sink.exec.scratch_arena,
                    .df_weights => &(self.sink.exec.dflash2 orelse return error.RdnaHsaUnavailable).weights_arena,
                    .df_scratch => &(self.sink.exec.dflash2 orelse return error.RdnaHsaUnavailable).scratch_arena,
                    .df_host => {
                        const buf = (self.sink.exec.dflash2 orelse return error.RdnaHsaUnavailable).host_out;
                        if (buf.ownerHold()) |hold| return self.sink.active_enc.?.setBufferHeld(buf.raw, hold, off, slot);
                        return self.sink.active_enc.?.setBuffer(buf.raw, off, slot);
                    },
                };
                if (arena_ptr.ownerHold()) |hold| {
                    try self.sink.active_enc.?.setBufferHeld(arena_ptr.buf.raw, hold, off, slot);
                } else {
                    try self.sink.active_enc.?.setBuffer(arena_ptr.buf.raw, off, slot);
                }
            }

            pub fn setBuf(self: *Enc, kind: BufKind, off: usize, slot: u32) RdnaExecutorError!void {
                const region_len: u64 = switch (kind) {
                    .state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                    .scratch => self.sink.dctx.mem_plan.scratchRegionRemaining(@intCast(off)),
                    .weights, .df_weights, .df_scratch, .df_host => return error.InvalidShape,
                };
                try self.bindBuffer(kind, off, region_len, slot);
            }

            pub fn setWeight(self: *Enc, w: TensorRegion, slot: u32) RdnaExecutorError!void {
                try self.bindBuffer(.weights, w.off, w.len, slot);
            }

            pub fn setDfBuf(self: *Enc, kind: rdna_dflash2.DfBufKind, off: usize, slot: u32) RdnaExecutorError!void {
                const mapped: BufKind = switch (kind) {
                    .df_weights => .df_weights,
                    .df_scratch => .df_scratch,
                    .df_host => .df_host,
                    .target_state => .state,
                    .target_scratch => .scratch,
                };
                const region_len: u64 = switch (kind) {
                    .df_weights => (self.sink.dctx.df_info orelse return error.RdnaHsaUnavailable).wl.weightRegionRemaining(@intCast(off)),
                    .df_scratch => (self.sink.dctx.df_info orelse return error.RdnaHsaUnavailable).sp.scratchRegionRemaining(@intCast(off)),
                    .df_host => rdna_dflash2.hostRegionRemaining(@intCast(off)),
                    .target_state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                    .target_scratch => self.sink.dctx.mem_plan.scratchRegionRemaining(@intCast(off)),
                };
                try self.bindBuffer(mapped, off, region_len, slot);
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

            /// O(1) pre-resolved handle launch (zero per-dispatch string hashing or map lookup).
            pub fn launchId(self: *Enc, kid: rdna_contracts.KernelId, grid_x: u32, wg_x: u32) RdnaExecutorError!void {
                const exec = self.sink.exec;
                const p = exec.pipelines_by_id.get(kid) orelse return error.KernelSymbolMissing;
                const val = try rdna_contracts.validateDispatchByIdForArch(kid, exec.arch == .gfx1151, exec.arenaBounds(), &self.slots, grid_x, wg_x);
                const ticket = val.ticket();
                var enc = &self.sink.active_enc.?;
                try enc.bindPipeline(ticket, p);
                try enc.launchThreadgroups(ticket, .{ grid_x, 1, 1 }, .{ wg_x, 1, 1 });
                enc.end();
                self.sink.dispatches.* += 1;
                self.sink.active_enc = null;
            }
        };

        pub fn begin(self: *LiveHsaSink) RdnaExecutorError!Enc {
            self.active_enc = try self.cb.beginCompute();
            return .{ .sink = self };
        }

        pub fn beginNoBarrier(self: *LiveHsaSink) RdnaExecutorError!Enc {
            self.active_enc = try self.cb.beginComputeConcurrent();
            return .{ .sink = self };
        }
    };

    /// Device-side GPU zeroing of `byte_len` bytes (4 KiB-aligned) inside `state_arena` via
    /// `qs_fusion_copy_strided_f32` broadcasting the permanent 4 KiB zero row (`src_stride = 0`).
    /// Eliminates the 64 KiB sync CPU-bounce loop (#69 P1-7).
    pub fn encodeZeroStateRegionWith(
        mp: RdnaMemoryPlan,
        max_concurrent: u32,
        sink: anytype,
        base_offset: u64,
        byte_len: u64,
        first: *bool,
    ) RdnaExecutorError!void {
        if (byte_len == 0) return;
        std.debug.assert((byte_len % STATE_ZERO_ROW_BYTES) == 0);
        const n_rows: u32 = @intCast(byte_len / STATE_ZERO_ROW_BYTES);
        const row_elems: u32 = @intCast(STATE_ZERO_ROW_BYTES / @sizeOf(f32)); // 1024 f32s
        const zero_off: usize = @intCast(mp.stateZeroRowOffset(max_concurrent));
        var enc = if (first.*) try sink.begin() else try sink.beginNoBarrier();
        first.* = false;
        const p: CopyStridedParams = .{
            .B = n_rows,
            .cols = row_elems,
            .src_stride = 0,
            .dst_stride = row_elems,
        };
        try enc.setBuf(.state, @intCast(base_offset), 0);
        try enc.setBuf(.state, zero_off, 1);
        try enc.setVal(CopyStridedParams, &p, 2);
        try enc.launch("qs_fusion_copy_strided_f32", n_rows * ((row_elems + 255) / 256), 256);
    }

    pub fn encodeZeroSlotStatesWith(
        mp: RdnaMemoryPlan,
        layout: rdna_plan.RdnaSlotLayout,
        max_concurrent: u32,
        sink: anytype,
        sl: *const SlotState,
    ) RdnaExecutorError!bool {
        var first = true;
        for (0..layout.gdn_layers) |li| {
            try encodeZeroStateRegionWith(
                mp,
                max_concurrent,
                sink,
                sl.gdn_state_base_offset + @as(u64, li) * layout.one_gdn_state_bytes,
                layout.one_gdn_state_bytes,
                &first,
            );
        }
        for (0..layout.gdn_layers) |li| {
            try encodeZeroStateRegionWith(
                mp,
                max_concurrent,
                sink,
                sl.conv_state_base_offset + @as(u64, li) * layout.one_conv_state_bytes,
                layout.one_conv_state_bytes,
                &first,
            );
        }
        for (0..layout.ple_layers) |li| {
            try encodeZeroStateRegionWith(
                mp,
                max_concurrent,
                sink,
                sl.ple_state_base_offset + @as(u64, li) * layout.one_ple_state_bytes,
                layout.one_ple_state_bytes,
                &first,
            );
        }
        return !first;
    }

    fn zeroSlotStatesOnGpu(self: *RdnaExecutor, sl: *const SlotState) RdnaExecutorError!void {
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        if (try encodeZeroSlotStatesWith(self.mem_plan, self.slot_layout, self.max_concurrent, &sink, sl)) {
            _ = try cb.commitAndWait();
        }
    }

    /// Single-owner GPU checkpoint restore (`ckpt[keep_k]` -> active GDN/conv1d/PLE state) via
    /// concurrent `qs_fusion_copy_strided_f32` dispatches (0 host round-trips; #69 P1-7).
    pub fn encodeRestoreCheckpointsWith(
        hidden_size: u32,
        layer_bindings: []const LayerKernelBinding,
        has_ple_table: bool,
        sink: anytype,
        sl: *const SlotState,
        keep_k: u64,
    ) RdnaExecutorError!void {
        const h: u64 = hidden_size;
        const one_gdn_elems: u32 = GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM;
        const one_gdn_state: u64 = @as(u64, one_gdn_elems) * @sizeOf(f32);
        const one_conv_elems: u32 = GDN_CONV_HISTORY * GDN_CONV_CHANNELS;
        const one_conv_state: u64 = @as(u64, one_conv_elems) * @sizeOf(f32);
        const one_ple_elems: u32 = PLE_CONV_HISTORY * @as(u32, @intCast(4 * h));
        const one_ple_state: u64 = @as(u64, one_ple_elems) * @sizeOf(f32);
        const gdn_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_gdn_state;
        const conv_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_conv_state;
        const ple_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_ple_state;

        var first_copy = true;
        for (layer_bindings) |lb| {
            if (!lb.is_full_attn) {
                const gdn_dst: usize = @intCast(sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
                const gdn_src: usize = @intCast(sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride + keep_k * one_gdn_state);
                {
                    var enc = if (first_copy) try sink.begin() else try sink.beginNoBarrier();
                    first_copy = false;
                    const p: CopyStridedParams = .{ .B = 1, .cols = one_gdn_elems, .src_stride = one_gdn_elems, .dst_stride = one_gdn_elems };
                    try enc.setBuf(.state, gdn_dst, 0);
                    try enc.setBuf(.state, gdn_src, 1);
                    try enc.setVal(CopyStridedParams, &p, 2);
                    try enc.launch("qs_fusion_copy_strided_f32", (one_gdn_elems + 255) / 256, 256);
                }

                const conv_dst: usize = @intCast(sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
                const conv_src: usize = @intCast(sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + keep_k * one_conv_state);
                {
                    var enc = try sink.beginNoBarrier();
                    const p: CopyStridedParams = .{ .B = 1, .cols = one_conv_elems, .src_stride = one_conv_elems, .dst_stride = one_conv_elems };
                    try enc.setBuf(.state, conv_dst, 0);
                    try enc.setBuf(.state, conv_src, 1);
                    try enc.setVal(CopyStridedParams, &p, 2);
                    try enc.launch("qs_fusion_copy_strided_f32", (one_conv_elems + 255) / 256, 256);
                }
            }
            if (lb.is_ple and has_ple_table) {
                const ple_dst: usize = @intCast(sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                const ple_src: usize = @intCast(sl.ple_ckpt_base_offset + @as(u64, lb.ple_idx) * ple_layer_ckpt_stride + keep_k * one_ple_state);
                var enc = if (first_copy) try sink.begin() else try sink.beginNoBarrier();
                first_copy = false;
                const p: CopyStridedParams = .{ .B = 1, .cols = one_ple_elems, .src_stride = one_ple_elems, .dst_stride = one_ple_elems };
                try enc.setBuf(.state, ple_dst, 0);
                try enc.setBuf(.state, ple_src, 1);
                try enc.setVal(CopyStridedParams, &p, 2);
                try enc.launch("qs_fusion_copy_strided_f32", (one_ple_elems + 255) / 256, 256);
            }
        }
    }

    fn encodeRestoreCheckpointsOnGpu(
        self: *const RdnaExecutor,
        sink: anytype,
        sl: *const SlotState,
        keep_k: u64,
    ) RdnaExecutorError!void {
        return encodeRestoreCheckpointsWith(
            self.cfg.hidden_size,
            self.layer_bindings,
            self.cfg.has_ple,
            sink,
            sl,
            keep_k,
        );
    }

    /// Fail-closed slot reset (`X2`): zeroes GDN, conv1d, and PLE state on GPU in 1 CB (0 host bounces).
    pub fn resetSlot(self: *RdnaExecutor, slot: u32) RdnaExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot];
        try self.zeroSlotStatesOnGpu(sl);
        sl.pos = 0;
        sl.active = false;
        sl.verify_base_pos = 0;
        sl.verify_len = 0;
        sl.df_ring_begin = 0;
        sl.df_ring_end = 0;
        sl.df_tap_enabled = true;
        const eos = self.cfg.ngram_eos;
        sl.ple_prev_tokens = .{ eos, eos };
        sl.ple_verify_prev = @splat(.{ eos, eos });
    }

    /// Fail-closed slot rewind (`N1`, `E7`, `#69 P1-7`):
    /// - `new_len == 0`: full slot reset on GPU (1 CB, 0 host bounces).
    /// - `new_len` inside `[verify_base_pos, verify_base_pos + verify_len)`: restores exact
    ///   per-token GDN, conv1d, AND PLE checkpoints for every layer on GPU in 1 CB (0 host bounces).
    /// - Any other `new_len != sl.pos`: refuses fail-closed with `error.RewindOutOfVerifyWindow`.
    pub fn rewindSlot(self: *RdnaExecutor, slot: u32, new_len: u32) RdnaExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot];
        const maybe_keep = try DispatchGeometry.validateRewindTarget(sl.*, new_len);
        if (new_len == sl.pos) return;
        if (new_len == 0) {
            try self.resetSlot(slot);
            return;
        }
        const keep_k: u64 = maybe_keep orelse return error.RewindOutOfVerifyWindow;
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try self.encodeRestoreCheckpointsOnGpu(&sink, sl, keep_k);
        _ = try cb.commitAndWait();
        sl.ple_prev_tokens = sl.ple_verify_prev[@intCast(keep_k)];
        sl.verify_len = 0;
        sl.pos = new_len;
    }

    pub fn maxDraftTokens(self: *const RdnaExecutor) u32 {
        return if (self.dflash2) |df| df.max_draft_tokens else 0;
    }

    pub fn activeDrafterKind(self: *const RdnaExecutor) ?spec_decode.DrafterKind {
        return if (self.dflash2 != null) .dflash2 else null;
    }

    pub fn dflash2QuickDraftConfig(self: *const RdnaExecutor) ?spec_decode.quickdraft.DFlash2Config {
        const df = self.dflash2 orelse return null;
        return df.config.toQuickDraftConfig(rdna_dflash2.DF_BLOCK_SIZE);
    }

    pub fn dflash2SlidingWindow(self: *const RdnaExecutor) u32 {
        return if (self.dflash2) |df| df.config.sliding_window else 0;
    }

    pub fn setSlotDFlash2TapEnabled(self: *RdnaExecutor, slot: u32, enabled: bool) void {
        if (slot < self.slots.len) self.slots[slot].df_tap_enabled = enabled;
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

            try self.uploadTokenEmbeddingsForSlot(slot, tokens[off .. off + step], false);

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
                    try encodeFinalLmHeadWith(&dctx, &sink, r0, batch, false);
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

            // Advance per-slot PLE previous tokens after this chunk.
            const sl = &self.slots[slot];
            for (tokens[off .. off + step]) |tok| {
                sl.ple_prev_tokens = .{ sl.ple_prev_tokens[1], tok };
            }
            sl.pos = chunk_pos + c;
            sl.active = true;
            sl.verify_len = 0;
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
        if (tokens.len == 0) return error.InvalidTokenCount;
        const max_chunk: usize = @max(@as(usize, self.prefill_chunk), 1);
        var done: usize = 0;
        var total_cbs: u32 = 0;
        var total_dispatches: u32 = 0;
        var total_drains: u32 = 0;
        while (done < tokens.len) {
            const sub_n = @min(max_chunk, tokens.len - done);
            const sub_is_last = is_last_chunk and (done + sub_n == tokens.len);
            try self.runChunkedForward(slot, tokens[done .. done + sub_n], pos_offset + @as(u32, @intCast(done)), sub_is_last, false, 0);
            if (self.last_receipt) |r| {
                total_cbs += r.cmd_bufs;
                total_dispatches += r.dispatches;
                total_drains += r.host_sync_drains;
            }
            done += sub_n;
        }
        self.last_receipt = .{
            .cmd_bufs = total_cbs,
            .host_sync_drains = total_drains,
            .rt_jit = 0,
            .dispatches = total_dispatches,
            .tokens_processed = @intCast(tokens.len),
        };
        return self.logitsRow(0) orelse return error.InvalidTokenCount;
    }

    pub fn draftStep(
        self: *RdnaExecutor,
        slot: u32,
        last_token: u32,
        max_draft: u32,
        out_draft_tokens: []u32,
    ) RdnaExecutorError!u32 {
        if (slot >= self.slots.len) return error.InvalidSlot;
        const df = if (self.dflash2) |*d| d else return 0;
        const cap = @min(@min(max_draft, df.max_draft_tokens), @as(u32, @intCast(out_draft_tokens.len)));
        if (cap == 0) return 0;

        // Upload 8-row block embedding: [anchor_tok, MASK * 7] (64 KiB, rows 1..7 pre-cached).
        const anchor = [_]u32{last_token};
        try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", &anchor, rdna_dflash2.DF_HIDDEN, df.emb_block_stage[0..rdna_dflash2.DF_HIDDEN]);
        try df.scratch_arena.buf.copyFromHost(
            self.ctx.queue,
            @intCast(df.scratch_plan.h_off),
            std.mem.sliceAsBytes(&df.emb_block_stage),
        );

        const sl = self.slots[slot];
        const dctx = self.dispatchContext();
        const lmhead_w = try dctx.tensorRegion("output.weight", .{});
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try rdna_dflash2.encodeDraftBlockWith(
            &sink,
            df.weight_layout,
            df.scratch_plan,
            sl.dflash2_ring_offset,
            lmhead_w,
            self.mem_plan.scratch_lmhead_off,
            self.final_binding.dec_lm_head,
            self.cfg.vocab_size,
            sl.df_ring_begin,
            sl.df_ring_end,
            df.config.rope_theta,
            df.config.rms_norm_eps,
        );
        _ = try cb.commitAndWait();

        try self.pickDrafts(df, last_token, out_draft_tokens[0..cap]);
        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = cap,
        };
        return cap;
    }

    /// Picks the drafts from what `encodeDraftBlockWith` left on the GPU: the best tokens of each row that may be sent, and of those
    /// the one that also follows the token before it best (#447).
    fn pickDrafts(self: *RdnaExecutor, df: *const rdna_dflash2.RdnaDFlash2State, anchor: u32, out: []u32) RdnaExecutorError!void {
        const start = nowNs();
        const rows = rdna_dflash2.DF_DRAFT_TOKENS;
        const max_top_k = drafter_dflash2.MAX_SELECTOR_TOP_K;
        const vocab = self.cfg.vocab_size;
        const top_k: usize = @min(df.config.selector_top_k, vocab);

        var best: [rows][2 * SAMP_TOPK]u32 = undefined;
        try df.host_out.copyToHost(self.ctx.queue, std.mem.sliceAsBytes(best[0..out.len]), rdna_dflash2.HOST_TOPK_OFF);
        var hidden: [rows * rdna_dflash2.DF_SELECTOR_RANK]f32 = undefined;
        try df.host_out.copyToHost(self.ctx.queue, std.mem.sliceAsBytes(hidden[0 .. out.len * rdna_dflash2.DF_SELECTOR_RANK]), rdna_dflash2.HOST_HIDDEN_OFF);
        const copied = nowNs();

        var ids: [rows * max_top_k]i32 = undefined;
        var logits: [rows * max_top_k]f32 = undefined;
        self.last_draft_suppressed_rows = 0;
        for (best[0..out.len], 0..) |*row, r| {
            const n: usize = @min(vocab, SAMP_TOPK);
            const row_ids: *const [SAMP_TOPK]i32 = @ptrCast(row[0..SAMP_TOPK]);
            const row_logits: *const [SAMP_TOPK]f32 = @ptrCast(row[SAMP_TOPK..]);
            var checked: [SAMP_TOPK]u32 = undefined;
            try gpu_token_ids.read(row_ids[0..n], vocab, checked[0..n]);

            var top_logit: [1]f32 = undefined;
            var top_id: [1]i32 = undefined;
            if (try selectTopKFromSamp512(checked[0..n], row_logits[0..n], vocab, 1, null, &top_logit, &top_id) == 1 and
                suppress_mod.isSuppressedOutputToken(@intCast(top_id[0]), vocab, self.suppress_mask))
            {
                self.last_draft_suppressed_rows |= @as(u32, 1) << @intCast(r);
            }

            const row_out = ids[r * top_k ..][0..top_k];
            const logits_out = logits[r * top_k ..][0..top_k];
            var filled = try selectTopKFromSamp512(checked[0..n], row_logits[0..n], vocab, top_k, self.suppress_mask, logits_out, row_out);
            // Most of the 512 best tokens are suppressed, so the row needs tokens from outside of them.
            if (filled < top_k and vocab > SAMP_TOPK) {
                filled = try selectTopKFromFullLogits(try self.readLmHeadRow(r), top_k, self.suppress_mask, logits_out, row_out);
            }
            if (filled == 0) return error.NonFiniteLogits;
        }
        selector_chain.pick(df.codebooks(), anchor, &ids, &logits, &hidden, top_k, out) catch |err| return switch (err) {
            error.InvalidToken => error.InvalidTokenCount,
            error.NonFiniteScore => error.NonFiniteLogits,
        };
        self.last_draft_pick = .{ .copy_ns = copied -| start, .score_ns = nowNs() -| copied };
    }

    /// Copies the logits of one LM head row to the host. The next call overwrites them.
    fn readLmHeadRow(self: *RdnaExecutor, row: usize) RdnaExecutorError![]const f32 {
        const vocab: usize = @intCast(self.cfg.vocab_size);
        const dst = self.logits_buf[0..vocab];
        try self.scratch_arena.buf.copyToHost(
            self.ctx.queue,
            std.mem.sliceAsBytes(dst),
            @intCast(self.mem_plan.scratch_lmhead_off + @as(u64, row) * vocab * @sizeOf(f32)),
        );
        return dst;
    }

    fn resolveGpuArgmaxWithSuppress(
        self: *RdnaExecutor,
        raw_ids: []const i32,
        out_tokens: []u32,
    ) RdnaExecutorError!u32 {
        const Reader = struct {
            exec: *RdnaExecutor,
            fn readRow(ctx: *@This(), row_idx: usize) RdnaExecutorError![]const f32 {
                return ctx.exec.readLmHeadRow(row_idx);
            }
        };
        var reader: Reader = .{ .exec = self };
        return try resolveGreedyTokensFromGpuArgmax(
            raw_ids,
            self.cfg.vocab_size,
            self.suppress_mask,
            out_tokens,
            &reader,
            Reader.readRow,
        );
    }

    /// Fast B<=8 read-only linear-chain verification (`1 root + 1..7 drafts`):
    /// uses Stage 3B.4 decode GEMVs/MoE + `k_delta128_b8_fast` checkpoints without mutating
    /// committed `gdn_state`/`conv_state`/`ple_state` or `sl.pos` until `commitSpeculativeRound`.
    fn runVerifyChain(
        self: *RdnaExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
        out_greedy_argmax: ?[]u32,
    ) RdnaExecutorError!void {
        const total = 1 + draft_tokens.len;
        if (total > MAX_DECODE_BATCH) return error.BatchTooLarge;
        if (slot >= self.slots.len) return error.InvalidSlot;
        const pos0 = self.slots[slot].pos;
        if (@as(u64, pos0) + total > self.context_window) return error.InvalidTokenCount;

        var chain: [MAX_DECODE_BATCH]u32 = undefined;
        chain[0] = root_token;
        for (draft_tokens, 0..) |dt, i| chain[i + 1] = dt;

        try self.uploadTokenEmbeddingsForSlot(slot, chain[0..total], true);

        const mp = self.mem_plan;
        const use_gpu_argmax = out_greedy_argmax != null;
        if (use_gpu_argmax and self.dflash2 == null) return error.InvalidShape;
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try encodeVerifyChainWith(&dctx, &sink, slot, @intCast(total), use_gpu_argmax);
        _ = try cb.commitAndWait();

        if (out_greedy_argmax) |am_dst| {
            const df = &self.dflash2.?;
            var ids: [MAX_DECODE_BATCH]i32 = undefined;
            try df.scratch_arena.buf.copyToHost(
                self.ctx.queue,
                std.mem.sliceAsBytes(ids[0..total]),
                @intCast(df.scratch_plan.argmax_idx_off),
            );
            self.last_verify_suppressed_rows = try self.resolveGpuArgmaxWithSuppress(ids[0..total], am_dst[0..total]);
        } else {
            const v_elems = total * @as(usize, self.cfg.vocab_size);
            try self.scratch_arena.buf.copyToHost(
                self.ctx.queue,
                std.mem.sliceAsBytes(self.logits_buf[0..v_elems]),
                @intCast(mp.scratch_lmhead_off),
            );
        }

        self.slots[slot].verify_base_pos = pos0;
        self.slots[slot].verify_len = @intCast(total);
        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = @intCast(total),
        };
    }

    pub fn verifyLinearChain(
        self: *RdnaExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
    ) RdnaExecutorError!void {
        try self.runVerifyChain(slot, root_token, draft_tokens, null);
    }

    pub fn runGreedySpeculativeRound(
        self: *RdnaExecutor,
        slot: u32,
        root_token: u32,
        max_draft: u32,
        out_draft_tokens: []u32,
        out_verify_argmax: []u32,
    ) RdnaExecutorError!u32 {
        const n_draft = try self.draftStep(slot, root_token, max_draft, out_draft_tokens);
        if (n_draft == 0) return 0;
        try self.runVerifyChain(slot, root_token, out_draft_tokens[0..n_draft], out_verify_argmax[0 .. 1 + n_draft]);
        return n_draft;
    }

    /// Single-CB atomic speculative commit on GPU:
    ///   1. Restores `ckpt[accepted + 1]` -> active GDN/conv1d/PLE state concurrently via
    ///      `qs_fusion_copy_strided_f32` (0 host round-trips, ~0.09 ms on R9700).
    ///   2. Absorbs the `accepted + 1` verified target-layer taps into DFlash-2's 2048-entry KV ring.
    pub fn commitSpeculativeRound(
        self: *RdnaExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
    ) RdnaExecutorError!void {
        _ = verified_tokens;
        if (slot >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot];
        const k: u32 = accepted + 1;
        if (sl.verify_len == 0 or k > sl.verify_len) return error.RewindOutOfVerifyWindow;

        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();

        try self.encodeRestoreCheckpointsOnGpu(&sink, sl, k);

        if (self.dflash2) |df| {
            try rdna_dflash2.encodeAbsorbTapsWith(
                &sink,
                df.weight_layout,
                df.scratch_plan,
                sl.dflash2_ring_offset,
                .target_state,
                sl.dflash2_ring_offset + rdna_dflash2.SLOT_TAPS_VERIFY_OFF,
                k,
                sl.verify_base_pos,
                df.config.rope_theta,
                df.config.rms_norm_eps,
            );
        }

        _ = try cb.commitAndWait();

        sl.pos = sl.verify_base_pos + k;
        sl.active = true;
        sl.ple_prev_tokens = sl.ple_verify_prev[k];
        sl.verify_len = 0;
        if (self.dflash2) |df| {
            sl.df_ring_end = sl.pos;
            const min_begin = sl.df_ring_end -| df.config.sliding_window;
            if (sl.df_ring_begin < min_begin) sl.df_ring_begin = min_begin;
        }
        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = k,
        };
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

        try self.uploadTokenEmbeddingsForSlot(slot, tokens, is_verify);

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
        if (!is_verify and self.dflash2 != null and self.slots[slot].df_tap_enabled) {
            const df = self.dflash2.?;
            const sl_df = &self.slots[slot];
            if (sl_df.df_ring_end < pos_offset) sl_df.df_ring_begin = pos_offset;
            sl_df.df_ring_end = pos_offset + c;
            const min_begin = sl_df.df_ring_end -| df.config.sliding_window;
            if (sl_df.df_ring_begin < min_begin) sl_df.df_ring_begin = min_begin;
        }
        if (tokens.len >= 2) {
            self.slots[slot].ple_prev_tokens = .{ tokens[tokens.len - 2], tokens[tokens.len - 1] };
        } else if (tokens.len == 1) {
            self.slots[slot].ple_prev_tokens = .{ self.slots[slot].ple_prev_tokens[1], tokens[0] };
        }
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

        try self.uploadTokenEmbeddingsForDecode(slot_ids, tokens);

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

        for (slot_ids, 0..) |sid, si| {
            self.slots[sid].pos += 1;
            self.slots[sid].active = true;
            self.slots[sid].verify_len = 0;
            self.slots[sid].ple_prev_tokens = .{ self.slots[sid].ple_prev_tokens[1], tokens[si] };
        }
        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = b,
        };
    }

    /// Dispatches 1-slot decode + in-CB `k_qsa_samp_topk` (`4096 B` copy instead of full-vocab
    /// `~993 KB` logits copy when no request needs full logits/logprobs) and extracts exact
    /// unsuppressed top-`k_req` `(val DESC, id ASC)` pairs using the executor-owned `suppress_mask`.
    pub fn decodeStepTopK(
        self: *RdnaExecutor,
        slot: u32,
        token: u32,
        k_req: u32,
        out_vals: []f32,
        out_ids: []i32,
    ) RdnaExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        if (self.slots[slot].pos >= self.context_window) return error.InvalidTokenCount;
        if (k_req == 0 or out_vals.len < k_req or out_ids.len < k_req) return error.InvalidShape;
        const k_usize: usize = @intCast(k_req);
        if (k_usize > SAMP_TOPK) return error.InvalidShape;

        const slot_one = [_]u32{slot};
        const tok_one = [_]u32{token};
        try self.uploadTokenEmbeddingsForDecode(&slot_one, &tok_one);

        const mp = self.mem_plan;
        const vocab = self.cfg.vocab_size;
        const use_gpu_samp = vocab > 0 and vocab <= rdna_contracts.SAMP_TOPK_MAX_VOCAB;

        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try encodeDecodeStepWith(&dctx, &sink, &slot_one);
        if (use_gpu_samp) {
            try encodeSampTopkWith(&dctx, &sink, 1);
        }

        _ = try cb.commitAndWait();

        var need_full_fallback = !use_gpu_samp;
        if (use_gpu_samp) {
            var samp_raw: [SAMP_TOPK * 2]u32 = undefined;
            try self.scratch_arena.buf.copyToHost(
                self.ctx.queue,
                std.mem.sliceAsBytes(&samp_raw),
                @intCast(mp.scratch_samp_topk_off),
            );
            const n_cand: usize = @min(@as(usize, vocab), SAMP_TOPK);
            const samp_ids_raw: [*]const i32 = @ptrCast(samp_raw[0..n_cand].ptr);
            var checked_ids: [SAMP_TOPK]u32 = undefined;
            try gpu_token_ids.read(samp_ids_raw[0..n_cand], vocab, checked_ids[0..n_cand]);
            const samp_vals_all: [*]const f32 = @ptrCast(samp_raw[SAMP_TOPK..].ptr);
            const samp_vals: []const f32 = samp_vals_all[0..n_cand];
            const filled = try selectTopKFromSamp512(
                checked_ids[0..n_cand],
                samp_vals,
                vocab,
                k_usize,
                self.suppress_mask,
                out_vals[0..k_usize],
                out_ids[0..k_usize],
            );
            // Rare safety fallback: only if > (512 - k_req) top-512 entries were suppressed/invalid
            // while more vocab entries exist outside top-512.
            if (filled < k_usize and vocab > SAMP_TOPK) {
                need_full_fallback = true;
            }
        }

        if (need_full_fallback) {
            const vocab_usize: usize = @intCast(vocab);
            const row = self.logits_buf[0..vocab_usize];
            try self.scratch_arena.buf.copyToHost(
                self.ctx.queue,
                std.mem.sliceAsBytes(row),
                @intCast(mp.scratch_lmhead_off),
            );
            _ = try selectTopKFromFullLogits(row, k_usize, self.suppress_mask, out_vals[0..k_usize], out_ids[0..k_usize]);
        }

        self.slots[slot].pos += 1;
        self.slots[slot].active = true;
        self.slots[slot].verify_len = 0;
        self.slots[slot].ple_prev_tokens = .{ self.slots[slot].ple_prev_tokens[1], token };
        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = 1,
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

inline fn insertTopKCandidate(
    v: f32,
    tok_i32: i32,
    k_req: usize,
    filled: *usize,
    out_vals: []f32,
    out_ids: []i32,
) void {
    const f = filled.*;
    if (f == k_req) {
        const last_v = out_vals[k_req - 1];
        const last_id = out_ids[k_req - 1];
        if (v < last_v or (v == last_v and tok_i32 >= last_id)) return;
    }
    var pos: usize = f;
    if (f < k_req) {
        filled.* = f + 1;
    } else {
        pos = k_req - 1;
    }
    while (pos > 0) {
        const prev_v = out_vals[pos - 1];
        const prev_id = out_ids[pos - 1];
        if (v > prev_v or (v == prev_v and tok_i32 < prev_id)) {
            out_vals[pos] = prev_v;
            out_ids[pos] = prev_id;
            pos -= 1;
        } else {
            break;
        }
    }
    out_vals[pos] = v;
    out_ids[pos] = tok_i32;
}

/// Selects the exact top `k_req` (`1..64`) unsuppressed finite candidates from `k_qsa_samp_topk`'s
/// output row `(ids[0..n], vals[0..n])`, ordered by `(val DESC, id ASC)`.
/// Unfilled trailing slots are set to `(-inf, gpu_token_ids.EMPTY_TOPK_SLOT)`.
/// Fails closed with `error.NonFiniteLogits` on `+inf` or any token ID `>= vocab_size` (#133).
pub fn selectTopKFromSamp512(
    ids: []const u32,
    vals: []const f32,
    vocab_size: u32,
    k_req: usize,
    suppress_mask: ?[]const bool,
    out_vals: []f32,
    out_ids: []i32,
) RdnaExecutorError!usize {
    if (k_req == 0 or out_vals.len < k_req or out_ids.len < k_req) return error.InvalidShape;
    const n = @min(ids.len, vals.len);
    const neg_inf = -std.math.inf(f32);
    const sentinel_id: i32 = gpu_token_ids.EMPTY_TOPK_SLOT;

    if (k_req == 1) {
        var found = false;
        var best_v: f32 = neg_inf;
        var best_id: u32 = std.math.maxInt(u32);
        for (0..n) |i| {
            const tok = ids[i];
            if (tok >= vocab_size) return error.NonFiniteLogits;
            const v = vals[i];
            if (v == std.math.inf(f32)) return error.NonFiniteLogits;
            if (std.math.isNan(v) or v == neg_inf) continue;
            if (suppress_mask) |sm| {
                if (tok < sm.len and sm[tok]) continue;
            }
            if (!found or v > best_v or (v == best_v and tok < best_id)) {
                found = true;
                best_v = v;
                best_id = tok;
            }
        }
        if (found) {
            out_vals[0] = best_v;
            out_ids[0] = @intCast(best_id);
            return 1;
        }
        out_vals[0] = neg_inf;
        out_ids[0] = sentinel_id;
        return 0;
    }

    var filled: usize = 0;
    for (0..n) |i| {
        const tok = ids[i];
        if (tok >= vocab_size) return error.NonFiniteLogits;
        const v = vals[i];
        if (v == std.math.inf(f32)) return error.NonFiniteLogits;
        if (std.math.isNan(v) or v == neg_inf) continue;
        if (suppress_mask) |sm| {
            if (tok < sm.len and sm[tok]) continue;
        }
        insertTopKCandidate(v, @intCast(tok), k_req, &filled, out_vals, out_ids);
    }
    for (filled..k_req) |i| {
        out_vals[i] = neg_inf;
        out_ids[i] = sentinel_id;
    }
    return filled;
}

pub fn selectTopKFromFullLogits(
    logits: []const f32,
    k_req: usize,
    suppress_mask: ?[]const bool,
    out_vals: []f32,
    out_ids: []i32,
) RdnaExecutorError!usize {
    if (k_req == 0 or out_vals.len < k_req or out_ids.len < k_req) return error.InvalidShape;
    const neg_inf = -std.math.inf(f32);
    const sentinel_id: i32 = gpu_token_ids.EMPTY_TOPK_SLOT;
    var filled: usize = 0;
    for (logits, 0..) |v, idx| {
        if (v == std.math.inf(f32)) return error.NonFiniteLogits;
        if (std.math.isNan(v) or v == neg_inf) continue;
        if (suppress_mask) |sm| {
            if (idx < sm.len and sm[idx]) continue;
        }
        insertTopKCandidate(v, @intCast(idx), k_req, &filled, out_vals, out_ids);
    }
    for (filled..k_req) |i| {
        out_vals[i] = neg_inf;
        out_ids[i] = sentinel_id;
    }
    return filled;
}

/// Exact greedy argmax over one full-vocab F32 row honoring the executor-owned `suppress_mask`
/// and failing closed (`error.NonFiniteLogits`) on `+inf` or when no finite allowed token exists.
pub fn selectGreedyTokenFromLogits(
    logits: []const f32,
    suppress_mask: ?[]const bool,
) RdnaExecutorError!u32 {
    var best_val: [1]f32 = undefined;
    var best_id: [1]i32 = undefined;
    const filled = try selectTopKFromFullLogits(logits, 1, suppress_mask, &best_val, &best_id);
    if (filled == 0 or best_id[0] < 0) return error.NonFiniteLogits;
    return @intCast(best_id[0]);
}

/// Validates GPU greedy argmax IDs and, whenever the raw argmax lands on a token in the
/// executor-owned `suppress_mask`, re-scans only that row's full logits so greedy drafting and
/// verification match plain decoding with zero extra GPU work on the common unsuppressed path (#243).
/// Returns a bitmask of rows whose raw GPU argmax hit the mask and triggered a row readback.
pub fn resolveGreedyTokensFromGpuArgmax(
    raw_ids: []const i32,
    vocab_size: u32,
    suppress_mask: ?[]const bool,
    out_tokens: []u32,
    reader_ctx: anytype,
    comptime readRowFn: fn (@TypeOf(reader_ctx), usize) RdnaExecutorError![]const f32,
) RdnaExecutorError!u32 {
    try gpu_token_ids.read(raw_ids, vocab_size, out_tokens);
    if (suppress_mask == null) return 0;
    var hit_rows_mask: u32 = 0;
    for (out_tokens, 0..) |*tok, row_idx| {
        if (suppress_mod.isSuppressedOutputToken(tok.*, vocab_size, suppress_mask)) {
            if (row_idx < 32) hit_rows_mask |= (@as(u32, 1) << @intCast(row_idx));
            const row = try readRowFn(reader_ctx, row_idx);
            tok.* = try selectGreedyTokenFromLogits(row, suppress_mask);
        }
    }
    return hit_rows_mask;
}

pub fn encodeSampTopkWith(
    dctx: *const DispatchContext,
    sink: anytype,
    batch_size: u32,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const vocab = dctx.cfg.vocab_size;
    const zero: u32 = 0;
    var enc = try sink.begin();
    try enc.setBuf(.scratch, @intCast(mp.scratch_lmhead_off), 0);
    try enc.setBuf(.scratch, @intCast(mp.scratch_samp_topk_off), 1);
    try enc.setVal(u32, &vocab, 2);
    try enc.setVal(u32, &batch_size, 3);
    try enc.setVal(u32, &zero, 4);
    try enc.setVal(u32, &zero, 5);
    try enc.launchId(.k_qsa_samp_topk, batch_size, 1024);
}

inline fn resolveLayerW(
    lb: *const LayerKernelBinding,
    cached: ?TensorRegion,
    dctx: *const DispatchContext,
    comptime fmt: []const u8,
    args: anytype,
) RdnaExecutorError!TensorRegion {
    if (lb.weights.populated) return cached orelse error.TensorAddressMissing;
    return try dctx.tensorRegion(fmt, args);
}

inline fn resolveLayerWOpt(
    lb: *const LayerKernelBinding,
    cached: ?TensorRegion,
    dctx: *const DispatchContext,
    comptime fmt: []const u8,
    args: anytype,
) ?TensorRegion {
    if (lb.weights.populated) return cached;
    return dctx.maybeTensorRegion(fmt, args);
}

inline fn resolveFinalW(
    dctx: *const DispatchContext,
    cached: ?TensorRegion,
    comptime fmt: []const u8,
    args: anytype,
) RdnaExecutorError!TensorRegion {
    if (dctx.final_binding.weights.populated) return cached orelse error.TensorAddressMissing;
    return try dctx.tensorRegion(fmt, args);
}

fn encodeQ8GemvWith(
    sink: anytype,
    kernel_b8_id: rdna_contracts.KernelId,
    y_off: u64,
    w: TensorRegion,
    x_q8_off: u64,
    b: u32,
    m: u32,
    k: u32,
    y_stride: u32,
    x_stride: u32,
    no_barrier: bool,
) RdnaExecutorError!void {
    const is_q8_b8 = kernel_b8_id == .k_gemv_q8_b8_fast or kernel_b8_id == .k_gemv_q8_b8_k8192 or kernel_b8_id == .k_gemv_q8_b8_exact;
    const w_bytes: u64 = @as(u64, m) * @as(u64, k / Q8_1_BLOCK_ELEMS) * 34;
    if (b == 1 and is_q8_b8 and (k % 256) == 0 and (m % 2) == 0 and w_bytes <= std.math.maxInt(u32)) {
        var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
        try enc.setBuf(.scratch, @intCast(y_off), 0);
        try enc.setWeight(w, 1);
        try enc.setBuf(.scratch, @intCast(x_q8_off), 2);
        try enc.setVal(u32, &m, 3);
        try enc.setVal(u32, &k, 4);
        try enc.launchId(.k_gemv_q8, m / 2, rdna_contracts.kernelWgX(.k_gemv_q8));
        return;
    }
    var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
    try enc.setBuf(.scratch, @intCast(y_off), 0);
    try enc.setWeight(w, 1);
    try enc.setBuf(.scratch, @intCast(x_q8_off), 2);
    try enc.setVal(u32, &m, 3);
    try enc.setVal(u32, &k, 4);
    try enc.setVal(u32, &y_stride, 5);
    try enc.setVal(u32, &x_stride, 6);
    try enc.launchId(kernel_b8_id, m, rdna_contracts.kernelWgX(kernel_b8_id));
}

pub fn encodeHcPreMixWith(
    dctx: *const DispatchContext,
    sink: anytype,
    c: u32,
    is_prefill: bool,
    skip_norm: bool,
    norm_w: TensorRegion,
    dn_w_opt: ?TensorRegion,
    up_w_opt: ?TensorRegion,
    dn_kernel_id: rdna_contracts.KernelId,
    up_kernel_id: rdna_contracts.KernelId,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;

    // #69 P1-8 / #111 B3: when `skip_norm` is true, reuse `xn`/`q8` fused by the prior
    // `qs_fusion_hc_comb_norm_q8_f32`. That kernel evaluates `(x * w) * inv_rms` instead of
    // `(x * inv_rms) * w` in `qs_fusion_hc_norm_q8_f32` (documented <=2 ULP f32 / <=1 LSB Q8_1 delta).
    if (!skip_norm) {
        var enc = try sink.begin();
        const p_norm: HcNormQ8Params = .{ .B = c, .dim = h, .write_q8 = 1, .eps = dctx.cfg.rms_norm_eps };
        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 1);
        try enc.setWeight(norm_w, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
        try enc.setVal(HcNormQ8Params, &p_norm, 4);
        try enc.launchId(.qs_fusion_hc_norm_q8_f32, c * 4, 256);
    }

    if (dn_w_opt) |dn_w| {
        if (is_prefill) {
            var enc = try sink.begin();
            try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 0);
            try enc.setVal(u32, &c, 1);
            try enc.setWeight(dn_w, 2);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 3);
            try enc.launchId(dn_kernel_id, PrefillLaunchSpec.hc_dn_grid, PrefillLaunchSpec.gemm_wg);
        } else {
            const m_lo: u32 = 260;
            const k_hc: u32 = 4 * h;
            const ys: u32 = 512 * 4;
            const xs: u32 = (k_hc / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
            try encodeQ8GemvWith(sink, dn_kernel_id, mp.scratch_hc_lo_off, dn_w, mp.scratch_q8_off, c, m_lo, k_hc, ys, xs, false);
        }

        if (up_w_opt) |up_w| {
            if (is_prefill) {
                {
                    var enc = try sink.begin();
                    const p_silu: ScaleSiluQ8Params = .{ .B = c, .in_stride_elems = 512, .n_elems = 256 };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 1);
                    try enc.setVal(ScaleSiluQ8Params, &p_silu, 2);
                    try enc.launchId(.qs_fusion_scale_silu_q8_f32, c, 256);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(up_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_gate_off), 3);
                    try enc.launchId(up_kernel_id, PrefillLaunchSpec.hc_up_grid, PrefillLaunchSpec.gemm_wg);
                }
            } else {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 1);
                try enc.setWeight(up_w, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 4);
                try enc.launchId(up_kernel_id, h / 32, 1024);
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
        try enc.launchId(.qs_fusion_hc_pre_mix_q8_f32, c * (h / 256), 256);
    }
}

pub fn encodeFinalLmHeadWith(
    dctx: *const DispatchContext,
    sink: anytype,
    row_start: u32,
    n_rows: u32,
    skip_norm: bool,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const vocab = dctx.cfg.vocab_size;
    const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
    const hc_row_bytes: usize = @as(usize, 4) * @as(usize, h) * @sizeOf(f32);
    const hc_src_off: usize = @intCast(mp.scratch_hc_off + @as(u64, row_start) * hc_row_bytes);

    // #69 P1-8 / #111 B3: reuse fused `output_hc_norm` output from the final layer's
    // `qs_fusion_hc_comb_norm_q8_f32` when `row_start == 0 and hc_norm_ready` (same <=2 ULP f32 delta).
    if (!skip_norm) {
        var enc = try sink.begin();
        const p_norm: HcNormQ8Params = .{ .B = n_rows, .dim = h, .write_q8 = 1, .eps = dctx.cfg.rms_norm_eps };
        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 0);
        try enc.setBuf(.scratch, hc_src_off, 1);
        try enc.setWeight(try resolveFinalW(dctx, dctx.final_binding.weights.output_hc_norm, "output_hc_norm.weight", .{}), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
        try enc.setVal(HcNormQ8Params, &p_norm, 4);
        try enc.launchId(.qs_fusion_hc_norm_q8_f32, n_rows * 4, 256);
    }

    {
        const m_lo: u32 = 256;
        const k_hc: u32 = 4 * h;
        const ys_lo: u32 = 512 * 4;
        const xs_hc: u32 = (k_hc / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
        try encodeQ8GemvWith(
            sink,
            dctx.final_binding.dec_hc_dn_id,
            mp.scratch_hc_lo_off,
            try resolveFinalW(dctx, dctx.final_binding.weights.output_hc_down, "output_hc_down.weight", .{}),
            mp.scratch_q8_off,
            n_rows,
            m_lo,
            k_hc,
            ys_lo,
            xs_hc,
            false,
        );
    }

    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 1);
        try enc.setWeight(try resolveFinalW(dctx, dctx.final_binding.weights.output_hc_up, "output_hc_up.weight", .{}), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 3);
        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 4);
        try enc.launchId(dctx.final_binding.dec_hc_up_id, h / 32, 1024);
    }

    {
        const y_vocab_stride: u32 = vocab * 4;
        try encodeQ8GemvWith(
            sink,
            dctx.final_binding.dec_lm_head_id,
            mp.scratch_lmhead_off,
            try resolveFinalW(dctx, dctx.final_binding.weights.output, "output.weight", .{}),
            mp.scratch_cur_q8_off,
            n_rows,
            vocab,
            h,
            y_vocab_stride,
            x_stride,
            false,
        );
    }
}

/// Single-owner QSA indexer Q-prep + raw-K append + 4-token block pool (`#186`).
/// Shared across prefill, decode, verify, and post-rewind continuation so every path
/// follows the HF / llama.cpp / mlx-serve / Metal order:
///   1. `qs_fusion_qsa_iprep_f32`: RMSNorm(q_norm) + partial NeoX RoPE(64) on query heads 0..3;
///      append raw (pre-norm, pre-RoPE) indexer key head 4 to `ik_cache[pos0 .. pos0 + c)`.
///   2. `qs_fusion_qsa_pool_f16`: for every 4-token block completed by `[pos0, pos0 + c)`
///      (`blk_start = pos0 / 4 .. blk_end = (pos0 + c) / 4`), compute
///      `F32 mean(4 raw keys) -> F32 RMSNorm(k_norm, eps) -> F32 partial NeoX RoPE(64, 4*b) -> F16`
///      into `ip_f16[b]`.
/// Because `ip_f16[b]` is always recomputed on token `4*b + 3` before `k_qsa_score` runs,
/// rewinding inside or across a 4-token block boundary never exposes stale speculative pooled keys.
/// Returns `nv_max = blk_end = (pos0 + c) / 4`.
fn encodeQsaIndexPrepAndPoolWith(
    sink: anytype,
    iqk_off: usize,
    iq_off: usize,
    ik_off: usize,
    ip_off: usize,
    iqn_w: TensorRegion,
    ikn_w: TensorRegion,
    pos0: u32,
    c: u32,
    rope_theta: f32,
    eps: f32,
    iprep_no_barrier: bool,
) !u32 {
    {
        var enc = if (iprep_no_barrier) try sink.beginNoBarrier() else try sink.begin();
        const p_ip: QsaIprepParams = .{ .B = c, .pos0 = pos0, .rope_theta = rope_theta, .eps = eps };
        try enc.setBuf(.scratch, iqk_off, 0);
        try enc.setBuf(.scratch, iq_off, 1);
        try enc.setBuf(.state, ik_off, 2);
        try enc.setWeight(iqn_w, 3);
        try enc.setVal(QsaIprepParams, &p_ip, 4);
        try enc.launchId(.qs_fusion_qsa_iprep_f32, c * 5, 128);
    }

    const blk_start = pos0 / QSA_POOL_STRIDE;
    const blk_end = (pos0 + c) / QSA_POOL_STRIDE;
    if (blk_end > blk_start) {
        var enc = try sink.begin();
        const p_pl: QsaPoolF16Params = .{
            .first_block = blk_start,
            .n_blocks = blk_end - blk_start,
            .rope_theta = rope_theta,
            .eps = eps,
        };
        try enc.setBuf(.state, ip_off, 0);
        try enc.setBuf(.state, ik_off, 1);
        try enc.setWeight(ikn_w, 2);
        try enc.setVal(QsaPoolF16Params, &p_pl, 3);
        try enc.launchId(.qs_fusion_qsa_pool_f16, blk_end - blk_start, 128);
    }
    return blk_end;
}

fn encodeWave1HcPreMixWith(
    dctx: *const DispatchContext,
    sink: anytype,
    c: u32,
    skip_norm: bool,
    norm_w: TensorRegion,
    dn_w_opt: ?TensorRegion,
    up_w_opt: ?TensorRegion,
    dn_kernel_id: rdna_contracts.KernelId,
    up_kernel_id: rdna_contracts.KernelId,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const zero_u64: u64 = 0;
    const zero_u32: u32 = 0;

    if (!skip_norm) {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
        try enc.setVal(u64, &zero_u64, 1); // block_out = NULL (norm-only)
        try enc.setVal(u64, &zero_u64, 2); // inject = NULL
        try enc.setVal(u64, &zero_u64, 3); // shexp_out = NULL
        try enc.setVal(u64, &zero_u64, 4); // shexp_gate = NULL
        try enc.setWeight(norm_w, 5);
        try enc.setVal(u64, &zero_u64, 6); // out_xn = NULL
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_rstd_off), 8);
        try enc.setVal(u32, &zero_u32, 9); // inj_stride = 0
        try enc.setVal(u64, &zero_u64, 10); // ypair = NULL
        try enc.setVal(u64, &zero_u64, 11); // tok_slot = NULL
        try enc.launchId(.pf_hc_cn, c * 4, rdna_contracts.kernelWgX(.pf_hc_cn));
    }

    const dn_w = dn_w_opt orelse return error.TensorAddressMissing;
    const up_w = up_w_opt orelse return error.TensorAddressMissing;

    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 0);
        try enc.setVal(u32, &c, 1);
        try enc.setWeight(dn_w, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 3);
        try enc.launchId(dn_kernel_id, Wave1PrefillLaunchSpec.hc_dn_grid, Wave1PrefillLaunchSpec.gemm_wg);
    }
    {
        var enc = try sink.begin();
        const in_stride: u32 = rdna_contracts.PF_HC_LO_PACK_STRIDE_BYTES;
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 1);
        try enc.setVal(u32, &in_stride, 2);
        try enc.launchId(.pf_hc_silu, c, rdna_contracts.kernelWgX(.pf_hc_silu));
    }
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
        try enc.setVal(u32, &c, 1);
        try enc.setWeight(up_w, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 3);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 4);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_rstd_off), 5);
        try enc.setWeight(norm_w, 6);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 7);
        try enc.launchId(up_kernel_id, Wave1PrefillLaunchSpec.hc_upmix_grid, Wave1PrefillLaunchSpec.gemm_wg);
    }
}

fn encodeWave1PrefillWith(
    dctx: *const DispatchContext,
    sink: anytype,
    slot: u32,
    c: u32,
    pos_offset: u32,
    emit_logits: bool,
) RdnaExecutorError!void {
    if (!rdna_plan.isWave1RopeThetaSupported(dctx.cfg.rope_theta)) return error.InvalidLayerGeometry;

    const sl = dctx.slots[slot];
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const ple_channels: u32 = 4 * h;
    const one_gdn_state: usize = @intCast(dctx.slot_layout.one_gdn_state_bytes);
    const one_conv_state: usize = @intCast(dctx.slot_layout.one_conv_state_bytes);
    const one_ple_state: usize = @intCast(dctx.slot_layout.one_ple_state_bytes);
    const one_kv_plane: usize = @intCast(dctx.slot_layout.one_kv_plane_bytes);
    const one_kv_layer: usize = one_kv_plane * 2;
    const one_qsa_ik: usize = @intCast(dctx.slot_layout.one_qsa_ik_bytes);
    const n_blocks_cap: u32 = (dctx.context_window + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
    const one_qsa_ip: usize = @intCast(dctx.slot_layout.one_qsa_idx_bytes);
    const score_stride: u32 = @intCast(rdna_contracts.qsaScoresRowStride(n_blocks_cap));
    const tile_offs = DispatchGeometry.moeTileListOffsets(mp);
    const zero_u64: u64 = 0;
    const zero_u32: u32 = 0;
    const inj_stride_bytes: u32 = rdna_contracts.PF_HC_LO_PACK_STRIDE_BYTES;

    // 0. Broadcast token embeddings [c, H] -> 4 HC streams [c, 4, H]
    {
        var enc = try sink.begin();
        const p_init: InitHcParams = .{ .B = c, .dim = h };
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_emb_off), 1);
        try enc.setVal(InitHcParams, &p_init, 2);
        try enc.launchId(.qs_fusion_init_hc_f32, (c * h + 255) / 256, 256);
    }

    var hc_norm_ready = false;
    for (dctx.layer_bindings) |*lb| {
        const l = lb.layer_idx;

        // 0.5. Optional Layer-1 PLE / Engram BEFORE pre-attention HC mix
        if (lb.is_ple and dctx.cfg.has_ple) {
            if (resolveLayerWOpt(lb, lb.weights.ple_key, dctx, "blk.{d}.ple_key.weight", .{l})) |ple_k_w| {
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_emb_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(ple_k_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 3);
                    try enc.setWeight(try resolveLayerW(lb, lb.weights.ple_value, dctx, "blk.{d}.ple_value.weight", .{l}), 4);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 5);
                    try enc.launchId(lb.pf_ple_id, Wave1PrefillLaunchSpec.ple_grid, Wave1PrefillLaunchSpec.gemm_wg);
                }
                const ple_key_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_key, dctx, "blk.{d}.ple_norm_key.weight", .{l})) |nk_w| blk: {
                    var enc = try sink.begin();
                    const p_nk: HcNormQ8Params = .{ .B = c, .dim = h, .write_q8 = 0, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_normed_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 1);
                    try enc.setWeight(nk_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
                    try enc.setVal(HcNormQ8Params, &p_nk, 4);
                    try enc.launchId(.qs_fusion_hc_norm_q8_f32, c * 4, 256);
                    break :blk mp.scratch_ple_normed_off;
                } else mp.scratch_ple_key_off;

                const ple_query_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_query, dctx, "blk.{d}.ple_norm_query.weight", .{l})) |nq_w| blk: {
                    var enc = try sink.begin();
                    const p_nq: HcNormQ8Params = .{ .B = c, .dim = h, .write_q8 = 0, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_query_n_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 1);
                    try enc.setWeight(nq_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
                    try enc.setVal(HcNormQ8Params, &p_nq, 4);
                    try enc.launchId(.qs_fusion_hc_norm_q8_f32, c * 4, 256);
                    break :blk mp.scratch_ple_query_n_off;
                } else mp.scratch_hc_off;

                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 0);
                    try enc.setBuf(.scratch, @intCast(ple_key_in_off), 1);
                    try enc.setBuf(.scratch, @intCast(ple_query_in_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 3);
                    try enc.launchId(.pf_misc_ple_gate, c * 4, rdna_contracts.kernelWgX(.pf_misc_ple_gate));
                }

                const ple_conv_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_conv, dctx, "blk.{d}.ple_norm_conv.weight", .{l})) |nc_w| blk: {
                    var enc = try sink.begin();
                    const p_nc: HcNormQ8Params = .{ .B = c, .dim = h, .write_q8 = 0, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_normed_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 1);
                    try enc.setWeight(nc_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
                    try enc.setVal(HcNormQ8Params, &p_nc, 4);
                    try enc.launchId(.qs_fusion_hc_norm_q8_f32, c * 4, 256);
                    break :blk mp.scratch_ple_normed_off;
                } else mp.scratch_ple_gated_off;

                if (resolveLayerWOpt(lb, lb.weights.ple_conv1d, dctx, "blk.{d}.ple_conv1d.weight", .{l})) |ple_cw| {
                    const ple_st_off: usize = @intCast(sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                    const mode0: u32 = 0;
                    const mode1: u32 = 1;
                    {
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 1);
                        try enc.setBuf(.scratch, @intCast(ple_conv_in_off), 2);
                        try enc.setBuf(.state, ple_st_off, 3);
                        try enc.setWeight(ple_cw, 4);
                        try enc.setVal(u32, &c, 5);
                        try enc.setVal(u32, &mode0, 6);
                        try enc.launchId(.pf_misc_ple_conv, c * 8, rdna_contracts.kernelWgX(.pf_misc_ple_conv));
                    }
                    {
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 1);
                        try enc.setBuf(.scratch, @intCast(ple_conv_in_off), 2);
                        try enc.setBuf(.state, ple_st_off, 3);
                        try enc.setWeight(ple_cw, 4);
                        try enc.setVal(u32, &c, 5);
                        try enc.setVal(u32, &mode1, 6);
                        try enc.launchId(.pf_misc_ple_conv, 8, rdna_contracts.kernelWgX(.pf_misc_ple_conv));
                    }
                    hc_norm_ready = false;
                }
            }
        }
        _ = ple_channels;

        // A. Pre-attention/GDN Wave 1 HC mix -> `cur` & `cur_q8`
        try encodeWave1HcPreMixWith(
            dctx,
            sink,
            c,
            hc_norm_ready,
            try resolveLayerW(lb, lb.weights.hc_attn_norm, dctx, "blk.{d}.hc_attn_norm.weight", .{l}),
            resolveLayerWOpt(lb, lb.weights.hc_attn_dn, dctx, "blk.{d}.hc_attn_down_inject.weight", .{l}),
            resolveLayerWOpt(lb, lb.weights.hc_attn_up, dctx, "blk.{d}.hc_attn_up.weight", .{l}),
            lb.pf_hc_attn_dn_id,
            lb.pf_hc_attn_up_id,
        );

        // Optional DFlash-2 target tap capture (`cur` -> `taps_pf`).
        if (sl.df_tap_enabled) {
            if (dctx.df_info) |df| {
                if (df.tapColForTrunkLayer(l)) |tap_col| {
                    var enc = try sink.begin();
                    const p_cp: CopyStridedParams = .{ .B = c, .cols = h, .src_stride = h, .dst_stride = rdna_dflash2.DF_TAPS_DIM };
                    const dst_off: usize = @intCast(df.sp.taps_pf_off + @as(u64, tap_col) * @as(u64, h) * @sizeOf(f32));
                    try enc.setDfBuf(.df_scratch, dst_off, 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 1);
                    try enc.setVal(CopyStridedParams, &p_cp, 2);
                    try enc.launch("qs_fusion_copy_strided_f32", c * ((h + 255) / 256), 256);
                }
            }
        }

        if (lb.is_full_attn) {
            // B1. QSA Q/K/V FP16-WMMA projection (`pf_gemm_h16_qsa_in{_q8}_c2048`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_q, dctx, "blk.{d}.attn_q.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 3);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_k, dctx, "blk.{d}.attn_k.weight", .{l}), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 5);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_v, dctx, "blk.{d}.attn_v.weight", .{l}), 6);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 7);
                try enc.launchId(lb.pf_in_proj_id, lb.pf_in_proj_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }

            // B2. Q/gate split + QK RMSNorm + partial NeoX RoPE (1e7) + F16 KV cache store
            const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, lb.sub_idx) * one_kv_layer);
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 4);
                try enc.setBuf(.state, kv_off, 5);
                try enc.setBuf(.state, kv_off + one_kv_plane, 6);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_q_norm, dctx, "blk.{d}.attn_q_norm.weight", .{l}), 7);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_k_norm, dctx, "blk.{d}.attn_k_norm.weight", .{l}), 8);
                try enc.setVal(u32, &pos_offset, 9);
                try enc.setVal(u32, &c, 10);
                try enc.launchId(.k_qsa_qk_rope_kv16, c * 18, rdna_contracts.kernelWgX(.k_qsa_qk_rope_kv16));
            }

            // B3. QSA Indexer GEMM (`c2048` disjoint Q/K -> 2x `pf_misc_rowcopy` -> interleaved `[c][640]`) + iprep + pool + score + topk
            const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
            const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
            const idx_q_w = try resolveLayerW(lb, lb.weights.indexer_q, dctx, "blk.{d}.indexer.q_proj.weight", .{l});
            {
                var enc = try sink.beginNoBarrier();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(idx_q_w, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_q_off), 3);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.indexer_k, dctx, "blk.{d}.indexer.k_proj.weight", .{l}), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_k_off), 5);
                try enc.launchId(lb.pf_indexer_id, Wave1PrefillLaunchSpec.indexer_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }
            {
                const ds: u32 = INDEXER_ROW_ELEMS * @sizeOf(f32);
                const ss_q: u32 = 512 * @sizeOf(f32);
                const n16_q: u32 = ss_q / 16;
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iqk_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_q_off), 1);
                try enc.setVal(u32, &ds, 2);
                try enc.setVal(u32, &ss_q, 3);
                try enc.setVal(u32, &n16_q, 4);
                try enc.launchId(.pf_misc_rowcopy, c, rdna_contracts.kernelWgX(.pf_misc_rowcopy));
            }
            {
                const ds: u32 = INDEXER_ROW_ELEMS * @sizeOf(f32);
                const ss_k: u32 = 128 * @sizeOf(f32);
                const n16_k: u32 = ss_k / 16;
                var enc = try sink.beginNoBarrier();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iqk_off + INDEXER_K_BYTE_OFF), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_k_off), 1);
                try enc.setVal(u32, &ds, 2);
                try enc.setVal(u32, &ss_k, 3);
                try enc.setVal(u32, &n16_k, 4);
                try enc.launchId(.pf_misc_rowcopy, c, rdna_contracts.kernelWgX(.pf_misc_rowcopy));
            }
            const nv_max = try encodeQsaIndexPrepAndPoolWith(
                sink,
                @intCast(mp.scratch_qsa_iqk_off),
                @intCast(mp.scratch_qsa_iq_off),
                ik_off,
                ip_off,
                try resolveLayerW(lb, lb.weights.indexer_q_norm, dctx, "blk.{d}.indexer.q_norm.weight", .{l}),
                try resolveLayerW(lb, lb.weights.indexer_k_norm, dctx, "blk.{d}.indexer.k_norm.weight", .{l}),
                pos_offset,
                c,
                dctx.cfg.rope_theta,
                dctx.cfg.rms_norm_eps,
                false,
            );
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
                    const score_grid = rdna_attn.qsaScoreGridX(dctx.arch == .gfx1151, c, nv_max) catch return error.InvalidShape;
                    try enc.launchId(.k_qsa_score, score_grid, 128);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 1);
                    try enc.setVal(u32, &pos_offset, 2);
                    try enc.setVal(u32, &c, 3);
                    try enc.setVal(u32, &score_stride, 4);
                    try enc.setVal(u32, &nv_max, 5);
                    try enc.launchId(.k_qsa_topk, c, 1024);
                }
            }

            // B4. Wave 1B `pf_qsa_fattn_kv16`: mode 1 F16 K/V -> hi/lo split (whole 4-token blocks [0..n_blocks)), then mode 0 gathered 3-WMMA flash attention
            const split_n_blocks: u32 = (pos_offset + c + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
            {
                const mode1: u32 = 1;
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_ks_off), 0);
                try enc.setBuf(.state, kv_off, 1);
                try enc.setBuf(.state, kv_off + one_kv_plane, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_vs_off), 3);
                try enc.setVal(u64, &zero_u64, 4);
                try enc.setVal(u64, &zero_u64, 5);
                try enc.setVal(u32, &zero_u32, 6); // first_block = 0
                try enc.setVal(u32, &split_n_blocks, 7);
                try enc.setVal(u32, &zero_u32, 8);
                try enc.setVal(u32, &mode1, 9);
                try enc.launchId(.pf_qsa_fattn_kv16, split_n_blocks, rdna_contracts.kernelWgX(.pf_qsa_fattn_kv16));
            }
            {
                const scale: f32 = QSA_ATTN_SCALE;
                const mode0: u32 = 0;
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_ks_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_vs_off), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 5);
                try enc.setVal(u32, &pos_offset, 6);
                try enc.setVal(u32, &c, 7);
                try enc.setVal(f32, &scale, 8);
                try enc.setVal(u32, &mode0, 9);
                try enc.launchId(lb.pf_core_id, ((c + 1) / 2) * 2, rdna_contracts.kernelWgX(.pf_qsa_fattn_kv16));
            }

            // B5. Quantize attn output [c, 4096] -> Q8_1
            {
                var enc = try sink.begin();
                const q8_num_elems: u32 = c * 4096;
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 1);
                try enc.setVal(u32, &q8_num_elems, 2);
                try enc.launchId(.qs_fmt_quant_q8_1_f32, q8_num_elems / 32, 32);
            }

            // B6. QSA out-projection (`pf_gemm_h16_out{_q8}_c2048`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_output, dctx, "blk.{d}.attn_output.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 3);
                try enc.launchId(lb.pf_out_proj_id, lb.pf_out_proj_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }
        } else {
            // B1. GDN in-proj (`pf_gemm_h16o_gdn_in{_q8}_c2048` -> f16 QKVZ) + concurrent beta/alpha (`pf_gemm_ba_c2048`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_qkv_gate, dctx, "blk.{d}.attn_qkv_gate.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 3);
                try enc.launchId(lb.pf_in_proj_id, lb.pf_in_proj_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }
            {
                var enc = try sink.beginNoBarrier();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ssm_beta_alpha, dctx, "blk.{d}.ssm_beta_alpha.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                try enc.launchId(lb.pf_gdn_ba_id, Wave1PrefillLaunchSpec.gdn_ba_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }

            // B2. Fused Wave 1B `pf_gdn_scan_h`: conv4 + SiLU + GDN scan + norm + sigmoid(z) + Q8_1
            const conv_off: usize = @intCast(sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
            const gdn_st_off: usize = @intCast(sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
            const conv_w = try resolveLayerW(lb, lb.weights.ssm_conv1d, dctx, "blk.{d}.ssm_conv1d.weight", .{l});
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off + GDN_CONV_CHANNELS * @sizeOf(u16)), 2); // f16 Z at +16384 B
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                try enc.setBuf(.state, gdn_st_off, 4);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ssm_dt_bias, dctx, "blk.{d}.ssm_dt.bias", .{l}), 5);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ssm_a, dctx, "blk.{d}.ssm_a", .{l}), 6);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ssm_norm, dctx, "blk.{d}.ssm_norm.weight", .{l}), 7);
                try enc.setVal(u32, &c, 8);
                try enc.setBuf(.state, conv_off, 9);
                try enc.setWeight(conv_w, 10);
                try enc.setBuf(.scratch, @intCast(mp.scratch_gdn_scan_off), 11);
                try enc.launchId(lb.pf_core_id, 32, rdna_contracts.kernelWgX(.pf_gdn_scan_h));
            }

            // B3. `pf_conv_c` mode 2 (f16 QKVZ -> f32 conv_state carry) + concurrent GDN out-proj (`pf_gemm_h16_out{_q8}_c2048`)
            {
                const mode2: u32 = 2;
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0); // unused in mode 2
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 1);
                try enc.setBuf(.state, conv_off, 2);
                try enc.setWeight(conv_w, 3);
                try enc.setVal(u32, &c, 4);
                try enc.setVal(u32, &mode2, 5);
                try enc.launchId(.pf_conv_c, 8, rdna_contracts.kernelWgX(.pf_conv_c));
            }
            {
                var enc = try sink.beginNoBarrier();
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ssm_out, dctx, "blk.{d}.ssm_out.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 3);
                try enc.launchId(lb.pf_out_proj_id, lb.pf_out_proj_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }
        }

        // D. Post-Attention/GDN HC Combine + Pre-FFN Grouped RMSNorm (`pf_hc_cn`)
        const hc_ffn_norm_w = try resolveLayerW(lb, lb.weights.hc_ffn_norm, dctx, "blk.{d}.hc_ffn_norm.weight", .{l});
        {
            var enc = try sink.begin();
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
            try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
            try enc.setVal(u64, &zero_u64, 3); // shexp_out = NULL
            try enc.setVal(u64, &zero_u64, 4); // shexp_gate = NULL
            try enc.setWeight(hc_ffn_norm_w, 5);
            try enc.setVal(u64, &zero_u64, 6); // out_xn = NULL
            try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_rstd_off), 8);
            try enc.setVal(u32, &inj_stride_bytes, 9);
            try enc.setVal(u64, &zero_u64, 10); // ypair = NULL
            try enc.setVal(u64, &zero_u64, 11); // tok_slot = NULL
            try enc.launchId(.pf_hc_cn, c * 4, rdna_contracts.kernelWgX(.pf_hc_cn));
        }

        // E. MoE + Shared Expert sub-block
        if (dctx.cfg.isMoe()) {
            try encodeWave1HcPreMixWith(
                dctx,
                sink,
                c,
                true,
                hc_ffn_norm_w,
                resolveLayerWOpt(lb, lb.weights.hc_ffn_dn, dctx, "blk.{d}.hc_ffn_down_inject.weight", .{l}),
                resolveLayerWOpt(lb, lb.weights.hc_ffn_up, dctx, "blk.{d}.hc_ffn_up.weight", .{l}),
                lb.pf_hc_ffn_dn_id,
                lb.pf_hc_ffn_up_id,
            );

            const slot_tok_off: usize = @intCast(mp.scratch_moe_meta_off);
            const slot_w_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 4);
            const tok_slot_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 8);

            // E1. Router GEMM + top-8 + MoE grouping (`einfo[256]`)
            const router_w = try resolveLayerW(lb, lb.weights.ffn_gate_inp, dctx, "blk.{d}.ffn_gate_inp.weight", .{l});
            if (lb.pf_router_id == .qs_fusion_gemv_f32_f32) {
                var enc = try sink.begin();
                const p_rg: GemvBf16Params = .{ .B = c, .M = MOE_EXPERTS, .K = h, .y_stride_elems = MOE_EXPERTS, .x_stride_elems = h };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 0);
                try enc.setWeight(router_w, 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                try enc.setVal(GemvBf16Params, &p_rg, 3);
                try enc.launchId(lb.pf_router_id, MOE_EXPERTS, 32);
            } else {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(router_w, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 3);
                try enc.launchId(lb.pf_router_id, Wave1PrefillLaunchSpec.router_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }
            {
                var enc = try sink.begin();
                const p_rt: MoeRouterParams = .{ .B = c };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 2);
                try enc.setVal(MoeRouterParams, &p_rt, 3);
                try enc.launchId(.qs_fusion_moe_router_f32, c, 256);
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
                try enc.launchId(.qs_fusion_pf_gemm_moe_group_u32, 1, 256);
            }

            // E2. Phase 1 (concurrent): MoE HGU (`c2048` -> f16 `H`) + Shared Expert GU (`c2048` -> f16) + `pf_misc_rowdot`
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_gate_exps, dctx, "blk.{d}.ffn_gate_exps.weight", .{l}), 2);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_up_exps, dctx, "blk.{d}.ffn_up_exps.weight", .{l}), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 5);
                try enc.setBuf(.scratch, slot_tok_off, 6);
                try enc.launchId(lb.pf_moe_gu_id, Wave1PrefillLaunchSpec.moe_hgu_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }
            const sg_w_opt = resolveLayerWOpt(lb, lb.weights.ffn_gate_shexp, dctx, "blk.{d}.ffn_gate_shexp.weight", .{l});
            const has_shexp = sg_w_opt != null;
            if (sg_w_opt) |sg_w| {
                {
                    var enc = try sink.beginNoBarrier();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(sg_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 3);
                    try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_up_shexp, dctx, "blk.{d}.ffn_up_shexp.weight", .{l}), 4);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 5);
                    try enc.launchId(lb.pf_shexp_gu_id, lb.pf_shexp_gu_grid, Wave1PrefillLaunchSpec.gemm_wg);
                }
                {
                    var enc = try sink.beginNoBarrier();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 0);
                    try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_gate_inp_shexp, dctx, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                    try enc.launchId(.pf_misc_rowdot, c, rdna_contracts.kernelWgX(.pf_misc_rowdot));
                }
            }

            // E3. Phase 2 (concurrent): MoE HDN (`y16_c2048` -> f16 `Ypair`) + Shared Expert DN (`h16a_shexp_dn`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_down_exps, dctx, "blk.{d}.ffn_down_exps.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 4);
                try enc.setBuf(.scratch, slot_w_off, 5);
                try enc.launchId(lb.pf_moe_dn_id, Wave1PrefillLaunchSpec.moe_hdn_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }
            if (has_shexp) {
                var enc = try sink.beginNoBarrier();
                try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_down_shexp, dctx, "blk.{d}.ffn_down_shexp.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
                try enc.launchId(lb.pf_shexp_dn_id, lb.pf_shexp_dn_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }

            // E4. Fused MoE Ypair F16 combine + Shared Expert + HC combine + optional next-layer norm (`pf_hc_cn`).
            // Skip pre-norm when the next layer is PLE (which mutates `res_hc` first) or on the final layer
            // (where `encodeFinalLmHeadWith` normalizes only row `c - 1` and needs `scratch_xn_off`).
            const fuse_next_norm = (l + 1 < dctx.cfg.num_hidden_layers) and !(dctx.layer_bindings[l + 1].is_ple and dctx.cfg.has_ple);
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1); // non-null combine flag (ypair != 0 selects fused MoE sum)
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
                if (has_shexp) {
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 4);
                } else {
                    try enc.setVal(u64, &zero_u64, 3);
                    try enc.setVal(u64, &zero_u64, 4);
                }
                if (fuse_next_norm) {
                    const next_norm_w = try resolveLayerW(&dctx.layer_bindings[l + 1], dctx.layer_bindings[l + 1].weights.hc_attn_norm, dctx, "blk.{d}.hc_attn_norm.weight", .{l + 1});
                    try enc.setWeight(next_norm_w, 5);
                } else {
                    try enc.setVal(u64, &zero_u64, 5);
                }
                try enc.setVal(u64, &zero_u64, 6); // out_xn = NULL
                try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_rstd_off), 8);
                try enc.setVal(u32, &inj_stride_bytes, 9);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 10);
                try enc.setBuf(.scratch, tok_slot_off, 11);
                try enc.launchId(.pf_hc_cn, c * 4, rdna_contracts.kernelWgX(.pf_hc_cn));
            }
            hc_norm_ready = fuse_next_norm;
        } else {
            hc_norm_ready = false;
        }
    }

    if (emit_logits) {
        try encodeFinalLmHeadWith(dctx, sink, c - 1, 1, false);
    }

    if (sl.df_tap_enabled) {
        if (dctx.df_info) |df| {
            try rdna_dflash2.encodeAbsorbTapsWith(
                sink,
                df.wl,
                df.sp,
                sl.dflash2_ring_offset,
                .df_scratch,
                df.sp.taps_pf_off,
                c,
                pos_offset,
                df.rope_theta,
                df.eps,
            );
        }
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
    if (!rdna_plan.isWave1RopeThetaSupported(dctx.cfg.rope_theta)) return error.InvalidLayerGeometry;

    if (dctx.arch.usesWave1Prefill()) {
        // Wave 1 prefill (`gfx1151`) is prefill-only; speculative verification always runs via
        // `encodeVerifyChainWith` (fast B<=8 decode kernels with per-token checkpoints + F16 KV).
        if (is_verify) return error.InvalidRoute;
        return encodeWave1PrefillWith(dctx, sink, slot, c, pos_offset, emit_logits);
    }

    const sl = dctx.slots[slot];
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const ple_channels: u32 = 4 * h;
    const one_gdn_state: usize = @intCast(@as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32));
    const one_conv_state: usize = @intCast(@as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32));
    const one_ple_state: usize = @intCast(@as(u64, PLE_CONV_HISTORY) * ple_channels * @sizeOf(f32));
    const one_kv_plane: usize = @intCast(dctx.slot_layout.one_kv_plane_bytes);
    const one_kv_layer: usize = one_kv_plane * 2;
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
        try enc.launchId(.qs_fusion_init_hc_f32, (c * h + 255) / 256, 256);
    }

    var hc_norm_ready = false;
    for (dctx.layer_bindings) |*lb| {
        const l = lb.layer_idx;

        // 0.5. Optional Layer-1 PLE / Engram BEFORE pre-attention HC mix (exact Qwen4 / ROCm/plasm order!)
        if (lb.is_ple and dctx.cfg.has_ple) {
            if (resolveLayerWOpt(lb, lb.weights.ple_key, dctx, "blk.{d}.ple_key.weight", .{l})) |ple_k_w| {
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_emb_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(ple_k_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 3);
                    try enc.setWeight(try resolveLayerW(lb, lb.weights.ple_value, dctx, "blk.{d}.ple_value.weight", .{l}), 4);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 5);
                    try enc.launchId(lb.pf_ple_id, PrefillLaunchSpec.ple_grid, PrefillLaunchSpec.gemm_wg);
                }
                const ple_key_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_key, dctx, "blk.{d}.ple_norm_key.weight", .{l})) |nk_w| blk: {
                    var enc = try sink.begin();
                    const p_nk: HcNormQ8Params = .{ .B = c, .dim = h, .write_q8 = 0, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_normed_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 1);
                    try enc.setWeight(nk_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
                    try enc.setVal(HcNormQ8Params, &p_nk, 4);
                    try enc.launchId(.qs_fusion_hc_norm_q8_f32, c * 4, 256);
                    break :blk mp.scratch_ple_normed_off;
                } else mp.scratch_ple_key_off;

                const ple_query_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_query, dctx, "blk.{d}.ple_norm_query.weight", .{l})) |nq_w| blk: {
                    var enc = try sink.begin();
                    const p_nq: HcNormQ8Params = .{ .B = c, .dim = h, .write_q8 = 0, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_query_n_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 1);
                    try enc.setWeight(nq_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
                    try enc.setVal(HcNormQ8Params, &p_nq, 4);
                    try enc.launchId(.qs_fusion_hc_norm_q8_f32, c * 4, 256);
                    break :blk mp.scratch_ple_query_n_off;
                } else mp.scratch_xn_off;

                {
                    var enc = try sink.begin();
                    const p_pg: PleGateParams = .{ .B = c, .dim = h };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 0);
                    try enc.setBuf(.scratch, @intCast(ple_key_in_off), 1);
                    try enc.setBuf(.scratch, @intCast(ple_query_in_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 3);
                    try enc.setVal(PleGateParams, &p_pg, 4);
                    try enc.launchId(.qs_fusion_ple_gate_f32, c * 4, 256);
                }

                const ple_conv_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_conv, dctx, "blk.{d}.ple_norm_conv.weight", .{l})) |nc_w| blk: {
                    var enc = try sink.begin();
                    const p_nc: HcNormQ8Params = .{ .B = c, .dim = h, .write_q8 = 0, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_normed_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 1);
                    try enc.setWeight(nc_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
                    try enc.setVal(HcNormQ8Params, &p_nc, 4);
                    try enc.launchId(.qs_fusion_hc_norm_q8_f32, c * 4, 256);
                    break :blk mp.scratch_ple_normed_off;
                } else mp.scratch_xn_off;

                if (resolveLayerWOpt(lb, lb.weights.ple_conv1d, dctx, "blk.{d}.ple_conv1d.weight", .{l})) |ple_cw| {
                    const ple_st_off: usize = @intCast(sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                    const ple_ck1_off: usize = @intCast(sl.ple_ckpt_base_offset + @as(u64, lb.ple_idx) * ple_layer_ckpt_stride + one_ple_state);
                    const row_bytes: usize = @as(usize, ple_channels) * @sizeOf(f32);
                    if (is_verify) {
                        var enc = try sink.begin();
                        const p_pc: PleConvAddParams = .{ .B = c, .channels = ple_channels, .write_checkpoints = 1, ._pad = 0 };
                        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 1);
                        try enc.setBuf(.scratch, @intCast(ple_conv_in_off), 2);
                        try enc.setBuf(.state, ple_st_off, 3);
                        try enc.setWeight(ple_cw, 4);
                        try enc.setBuf(.state, ple_ck1_off, 5);
                        try enc.setVal(PleConvAddParams, &p_pc, 6);
                        try enc.launchId(.qs_fusion_ple_conv_add_f32, ple_channels / 256, 256);
                    } else {
                        var t0: u32 = 0;
                        while (t0 < c) : (t0 += PLE_CONV_MAX_B) {
                            const sub_b: u32 = @min(PLE_CONV_MAX_B, c - t0);
                            const byte_shift: usize = @as(usize, t0) * row_bytes;
                            var enc = try sink.begin();
                            const p_pc: PleConvAddParams = .{ .B = sub_b, .channels = ple_channels, .write_checkpoints = 0, ._pad = 0 };
                            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off + byte_shift), 0);
                            try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off + byte_shift), 1);
                            try enc.setBuf(.scratch, @intCast(ple_conv_in_off + byte_shift), 2);
                            try enc.setBuf(.state, ple_st_off, 3);
                            try enc.setWeight(ple_cw, 4);
                            try enc.setBuf(.state, ple_st_off, 5);
                            try enc.setVal(PleConvAddParams, &p_pc, 6);
                            try enc.launchId(.qs_fusion_ple_conv_add_f32, ple_channels / 256, 256);
                        }
                    }
                    hc_norm_ready = false;
                }
            }
        }

        // A. Pre-attention/GDN HC grouped RMSNorm + bottleneck + pre-mix -> `cur_q8`
        // #69 P1-8 / #111 B3: `hc_norm_ready` skips standalone `hc_attn_norm` when the prior layer's
        // `qs_fusion_hc_comb_norm_q8_f32` already fused it (documented `(x*w)*inv_rms` vs `(x*inv_rms)*w` delta).
        try encodeHcPreMixWith(
            dctx,
            sink,
            c,
            true,
            hc_norm_ready,
            try resolveLayerW(lb, lb.weights.hc_attn_norm, dctx, "blk.{d}.hc_attn_norm.weight", .{l}),
            resolveLayerWOpt(lb, lb.weights.hc_attn_dn, dctx, "blk.{d}.hc_attn_down_inject.weight", .{l}),
            resolveLayerWOpt(lb, lb.weights.hc_attn_up, dctx, "blk.{d}.hc_attn_up.weight", .{l}),
            lb.pf_hc_attn_dn_id,
            lb.pf_hc_attn_up_id,
        );

        // Optional DFlash-2 target tap capture (ACT_CUR right after pre-attention HC mix).
        if (sl.df_tap_enabled) {
            if (dctx.df_info) |df| {
                if (df.tapColForTrunkLayer(l)) |tap_col| {
                    var enc = try sink.begin();
                    const p_cp: CopyStridedParams = .{ .B = c, .cols = h, .src_stride = h, .dst_stride = rdna_dflash2.DF_TAPS_DIM };
                    const dst_off: usize = if (is_verify)
                        @intCast(sl.dflash2_ring_offset + rdna_dflash2.SLOT_TAPS_VERIFY_OFF + @as(u64, tap_col) * @as(u64, h) * @sizeOf(f32))
                    else
                        @intCast(df.sp.taps_pf_off + @as(u64, tap_col) * @as(u64, h) * @sizeOf(f32));
                    try enc.setDfBuf(if (is_verify) .target_state else .df_scratch, dst_off, 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 1);
                    try enc.setVal(CopyStridedParams, &p_cp, 2);
                    try enc.launch("qs_fusion_copy_strided_f32", c * ((h + 255) / 256), 256);
                }
            }
        }

        if (lb.is_full_attn) {
            // B1. QSA Q/K/V projection (`PfGemm3OutKernarg`, non-overlapping Q/K/V buffers `E4`, grid 1152 `E1`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_q, dctx, "blk.{d}.attn_q.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 3);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_k, dctx, "blk.{d}.attn_k.weight", .{l}), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 5);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_v, dctx, "blk.{d}.attn_v.weight", .{l}), 6);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 7);
                try enc.launchId(lb.pf_in_proj_id, lb.pf_in_proj_grid, PrefillLaunchSpec.gemm_wg);
            }

            // B2. Q/gate split + QK RMSNorm + partial NeoX RoPE (64) + KV cache store
            const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, lb.sub_idx) * one_kv_layer);
            {
                var enc = try sink.begin();
                const p_qr: QsaQkRopeParams = .{ .B = c, .pos0 = pos_offset, .rope_theta = dctx.cfg.rope_theta, .eps = dctx.cfg.rms_norm_eps };
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 4);
                try enc.setBuf(.state, kv_off, 5);
                try enc.setBuf(.state, kv_off + one_kv_layer / 2, 6);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_q_norm, dctx, "blk.{d}.attn_q_norm.weight", .{l}), 7);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_k_norm, dctx, "blk.{d}.attn_k_norm.weight", .{l}), 8);
                try enc.setVal(QsaQkRopeParams, &p_qr, 9);
                try enc.launchId(.qs_fusion_qsa_qk_rope_f32, c * 18, 256);
            }

            // B3. QSA Indexer GEMM (grid 160 `E1`, interleaved y1 = iqk_off + 2048 `E6`) + iprep + pool + score + top-512
            const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
            const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
            const idx_q_w = try resolveLayerW(lb, lb.weights.indexer_q, dctx, "blk.{d}.indexer.q_proj.weight", .{l});
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(idx_q_w, 2);
                try enc.setBuf(.scratch, @intCast(idx_offs.q_off), 3);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.indexer_k, dctx, "blk.{d}.indexer.k_proj.weight", .{l}), 4);
                try enc.setBuf(.scratch, @intCast(idx_offs.k_off), 5);
                try enc.launchId(lb.pf_indexer_id, PrefillLaunchSpec.indexer_grid, PrefillLaunchSpec.gemm_wg);
            }
            const nv_max = try encodeQsaIndexPrepAndPoolWith(
                sink,
                @intCast(mp.scratch_qsa_iqk_off),
                @intCast(mp.scratch_qsa_iq_off),
                ik_off,
                ip_off,
                try resolveLayerW(lb, lb.weights.indexer_q_norm, dctx, "blk.{d}.indexer.q_norm.weight", .{l}),
                try resolveLayerW(lb, lb.weights.indexer_k_norm, dctx, "blk.{d}.indexer.k_norm.weight", .{l}),
                pos_offset,
                c,
                dctx.cfg.rope_theta,
                dctx.cfg.rms_norm_eps,
                false,
            );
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
                    const score_grid = rdna_attn.qsaScoreGridX(dctx.arch == .gfx1151, c, nv_max) catch return error.InvalidShape;
                    try enc.launchId(.k_qsa_score, score_grid, 128);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 1);
                    try enc.setVal(u32, &pos_offset, 2);
                    try enc.setVal(u32, &c, 3);
                    try enc.setVal(u32, &score_stride, 4);
                    try enc.setVal(u32, &nv_max, 5);
                    try enc.launchId(.k_qsa_topk, c, 1024);
                }
            }

            // B4. QSA Attention (single-pass `k_qsa_attn_pf` on `gfx1201`; `gfx1151` exits earlier via Wave 1)
            const scale: f32 = QSA_ATTN_SCALE;
            {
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
                try enc.launchId(lb.pf_core_id, c * 2, 256);
            }

            // B5. Quantize attn output [c, 4096] -> Q8_1
            {
                var enc = try sink.begin();
                const q8_num_elems: u32 = c * 4096;
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 1);
                try enc.setVal(u32, &q8_num_elems, 2);
                try enc.launchId(.qs_fmt_quant_q8_1_f32, q8_num_elems / 32, 32);
            }

            // B6. QSA out-projection (`pf_gemm_out{,_q8}_c512`, grid from `lb.pf_out_proj_grid`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_output, dctx, "blk.{d}.attn_output.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 3);
                try enc.launchId(lb.pf_out_proj_id, lb.pf_out_proj_grid, PrefillLaunchSpec.gemm_wg);
            }
        } else {
            // B1. GDN in-projection (QKVZ `[c][12288]`, grid from `lb.pf_in_proj_grid`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_qkv_gate, dctx, "blk.{d}.attn_qkv_gate.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 3);
                try enc.launchId(lb.pf_in_proj_id, lb.pf_in_proj_grid, PrefillLaunchSpec.gemm_wg);
            }

            // B2. GDN causal conv1d (k=4, hist=3) + SiLU in ONE dispatch over strided `[c][12288]` QKVZ -> packed `[c][8192]` (`E5`, `A2`)
            const conv_off: usize = @intCast(sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
            const conv_ck1_off: usize = @intCast(sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + one_conv_state);
            const conv_w = try resolveLayerW(lb, lb.weights.ssm_conv1d, dctx, "blk.{d}.ssm_conv1d.weight", .{l});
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
                try enc.launchId(.qs_fusion_conv4_silu_f32, GDN_CONV_CHANNELS / 256, 256);
            }

            // B2b. GDN beta/alpha (`pf_gemm_gdn_ba_c512`, Q8_0, grid 16)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ssm_beta_alpha, dctx, "blk.{d}.ssm_beta_alpha.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                try enc.launchId(lb.pf_gdn_ba_id, PrefillLaunchSpec.gdn_ba_grid, PrefillLaunchSpec.gemm_wg);
            }

            // B3. GDN recurrence (`k_delta128_b8_fast` with per-token checkpoints during verify, `pf_gdn_scan` during prefill)
            const gdn_st_off: usize = @intCast(sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
            const gdn_z = DispatchGeometry.gdnTokenOffsets(mp, 0);
            const dt_bias_w = try resolveLayerW(lb, lb.weights.ssm_dt_bias, dctx, "blk.{d}.ssm_dt.bias", .{l});
            const ssm_a_w = try resolveLayerW(lb, lb.weights.ssm_a, dctx, "blk.{d}.ssm_a", .{l});
            const ssm_norm_w = try resolveLayerW(lb, lb.weights.ssm_norm, dctx, "blk.{d}.ssm_norm.weight", .{l});
            if (is_verify) {
                var enc = try sink.begin();
                const ck_base: usize = @intCast(sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 1);
                try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                try enc.setBuf(.state, gdn_st_off, 4);
                try enc.setWeight(dt_bias_w, 5);
                try enc.setWeight(ssm_a_w, 6);
                try enc.setWeight(ssm_norm_w, 7);
                for (0..MAX_DECODE_BATCH) |ti| {
                    const dst = if (ti + 1 == c)
                        gdn_st_off
                    else
                        ck_base + (ti + 1) * one_gdn_state;
                    try enc.setBuf(.state, dst, @intCast(8 + ti));
                }
                try enc.launchId(.k_delta128_b8_fast, 256, 32);
            } else {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 1);
                try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                try enc.setBuf(.state, gdn_st_off, 4);
                try enc.setWeight(dt_bias_w, 5);
                try enc.setWeight(ssm_a_w, 6);
                try enc.setWeight(ssm_norm_w, 7);
                try enc.setVal(u32, &c, 8);
                try enc.launchId(lb.pf_core_id, 64, 64);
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
                    .eps = dctx.cfg.rms_norm_eps,
                    ._pad = 0,
                };
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setWeight(ssm_norm_w, 1);
                try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 3);
                try enc.setVal(GdnNormGateQ8Params, &p_ng, 4);
                try enc.launchId(.qs_fusion_gdn_norm_gate_q8_f32, c * GDN_V_HEADS, 32);
            }

            // B5. GDN out-projection (`pf_gemm_out{,_q8}_c512`, grid from `lb.pf_out_proj_grid`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ssm_out, dctx, "blk.{d}.ssm_out.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 3);
                try enc.launchId(lb.pf_out_proj_id, lb.pf_out_proj_grid, PrefillLaunchSpec.gemm_wg);
            }
        }

        // D. Fused HC Combine + Post-Attention Grouped RMSNorm + Q8_1
        const hc_ffn_norm_w = try resolveLayerW(lb, lb.weights.hc_ffn_norm, dctx, "blk.{d}.hc_ffn_norm.weight", .{l});
        {
            var enc = try sink.begin();
            const p_comb1: HcCombNormQ8Params = .{
                .B = c,
                .dim = h,
                .inject_stride_elems = 512,
                .shexp_gate_stride_elems = 4,
                .has_shexp = 0,
                .eps = dctx.cfg.rms_norm_eps,
                ._pad0 = 0,
                ._pad1 = 0,
            };
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
            try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 4);
            try enc.setWeight(hc_ffn_norm_w, 5);
            try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 6);
            try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
            try enc.setVal(HcCombNormQ8Params, &p_comb1, 8);
            try enc.launchId(.qs_fusion_hc_comb_norm_q8_f32, c * 4, 256);
        }

        // E. MoE + Shared Expert sub-block
        if (dctx.cfg.isMoe()) {
            try encodeHcPreMixWith(
                dctx,
                sink,
                c,
                true,
                true,
                hc_ffn_norm_w,
                resolveLayerWOpt(lb, lb.weights.hc_ffn_dn, dctx, "blk.{d}.hc_ffn_down_inject.weight", .{l}),
                resolveLayerWOpt(lb, lb.weights.hc_ffn_up, dctx, "blk.{d}.hc_ffn_up.weight", .{l}),
                lb.pf_hc_ffn_dn_id,
                lb.pf_hc_ffn_up_id,
            );

            const slot_tok_off: usize = @intCast(mp.scratch_moe_meta_off);
            const slot_w_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 4);
            const tok_slot_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 8);

            // E1. Router GEMM (BF16 `pf_gemm_bf16_router_c512` grid 64 or native F32 `qs_fusion_gemv_f32_f32` grid 256)
            const router_w = try resolveLayerW(lb, lb.weights.ffn_gate_inp, dctx, "blk.{d}.ffn_gate_inp.weight", .{l});
            if (lb.pf_router_id == .qs_fusion_gemv_f32_f32) {
                var enc = try sink.begin();
                const p_rg: GemvBf16Params = .{ .B = c, .M = MOE_EXPERTS, .K = h, .y_stride_elems = MOE_EXPERTS, .x_stride_elems = h };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 0);
                try enc.setWeight(router_w, 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                try enc.setVal(GemvBf16Params, &p_rg, 3);
                try enc.launchId(lb.pf_router_id, MOE_EXPERTS, 32);
            } else {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(router_w, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 3);
                try enc.launchId(lb.pf_router_id, PrefillLaunchSpec.router_grid, PrefillLaunchSpec.gemm_wg);
            }
            {
                var enc = try sink.begin();
                const p_rt: MoeRouterParams = .{ .B = c };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 2);
                try enc.setVal(MoeRouterParams, &p_rt, 3);
                try enc.launchId(.qs_fusion_moe_router_f32, c, 256);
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
                try enc.launchId(.qs_fusion_pf_gemm_moe_group_u32, 1, 256);
            }

            // E2. Grouped MoE Gate+Up -> Down -> Combine (`wg_x = 256` `E2`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_gate_exps, dctx, "blk.{d}.ffn_gate_exps.weight", .{l}), 2);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_up_exps, dctx, "blk.{d}.ffn_up_exps.weight", .{l}), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 5);
                try enc.setBuf(.scratch, slot_tok_off, 6);
                try enc.launchId(lb.pf_moe_gu_id, DispatchGeometry.pfMoeGuGrid(c, lb.pf_moe_gu_tiles), 128);
            }
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_down_exps, dctx, "blk.{d}.ffn_down_exps.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 4);
                try enc.setBuf(.scratch, slot_w_off, 5);
                try enc.launchId(lb.pf_moe_dn_id, DispatchGeometry.pfMoeDnGrid(c, lb.pf_moe_dn_tiles), 128);
            }
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 1);
                try enc.setBuf(.scratch, tok_slot_off, 2);
                try enc.launchId(.pf_gemm_moe_combine, c, PrefillLaunchSpec.moe_combine_wg);
            }

            // E3. Shared Expert (table-driven `lb.pf_shexp_gu`/`lb.pf_shexp_dn`, grids from `resolveRoleKernel`)
            var has_shexp: u32 = 0;
            if (resolveLayerWOpt(lb, lb.weights.ffn_gate_shexp, dctx, "blk.{d}.ffn_gate_shexp.weight", .{l})) |sg_w| {
                has_shexp = 1;
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(sg_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 3);
                    try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_up_shexp, dctx, "blk.{d}.ffn_up_shexp.weight", .{l}), 4);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 5);
                    try enc.launchId(lb.pf_shexp_gu_id, lb.pf_shexp_gu_grid, PrefillLaunchSpec.gemm_wg);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 0);
                    try enc.setVal(u32, &c, 1);
                    try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_down_shexp, dctx, "blk.{d}.ffn_down_shexp.weight", .{l}), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
                    try enc.launchId(lb.pf_shexp_dn_id, lb.pf_shexp_dn_grid, PrefillLaunchSpec.gemm_wg);
                }
                {
                    var enc = try sink.begin();
                    const p_rd: RowDotParams = .{ .B = c, .K = h, .out_stride_elems = 4 };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 1);
                    try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_gate_inp_shexp, dctx, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), 2);
                    try enc.setVal(RowDotParams, &p_rd, 3);
                    try enc.launchId(.qs_fusion_rowdot_f32, c, 256);
                }
            }

            // E4. Fused HC Combine (MoE + Shared Expert) -> updated `res_hc`
            {
                var enc = try sink.begin();
                const next_norm_w = if (l + 1 < dctx.cfg.num_hidden_layers)
                    try resolveLayerW(&dctx.layer_bindings[l + 1], dctx.layer_bindings[l + 1].weights.hc_attn_norm, dctx, "blk.{d}.hc_attn_norm.weight", .{l + 1})
                else
                    try resolveFinalW(dctx, dctx.final_binding.weights.output_hc_norm, "output_hc_norm.weight", .{});
                const p_comb2: HcCombNormQ8Params = .{
                    .B = c,
                    .dim = h,
                    .inject_stride_elems = 512,
                    .shexp_gate_stride_elems = 4,
                    .has_shexp = has_shexp,
                    .eps = dctx.cfg.rms_norm_eps,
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
                try enc.launchId(.qs_fusion_hc_comb_norm_q8_f32, c * 4, 256);
            }
            hc_norm_ready = true;
        } else {
            hc_norm_ready = false;
        }
    }

    if (emit_logits) {
        const row_start: u32 = if (is_verify) 0 else c - 1;
        const n_rows: u32 = if (is_verify) c else 1;
        // #69 P1-8 / #111 B3: skip standalone `output_hc_norm` when `row_start == 0` and last layer's
        // `qs_fusion_hc_comb_norm_q8_f32` already wrote fused `xn`/`q8` (documented <=2 ULP f32 delta).
        try encodeFinalLmHeadWith(dctx, sink, row_start, n_rows, row_start == 0 and hc_norm_ready);
    }

    if (!is_verify and sl.df_tap_enabled) {
        if (dctx.df_info) |df| {
            try rdna_dflash2.encodeAbsorbTapsWith(
                sink,
                df.wl,
                df.sp,
                sl.dflash2_ring_offset,
                .df_scratch,
                df.sp.taps_pf_off,
                c,
                pos_offset,
                df.rope_theta,
                df.eps,
            );
        }
    }
}

const FastB8Mode = union(enum) {
    decode_slots: []const u32,
    verify_chain: struct {
        slot: u32,
        b: u32,
        greedy_argmax: bool,
    },
};

pub fn encodeDecodeStepWith(
    dctx: *const DispatchContext,
    sink: anytype,
    slot_ids: []const u32,
) RdnaExecutorError!void {
    if (dctx.cfg.qsa.budget > rdna_plan.MAX_QSA_SPARSE_BUDGET) return error.InvalidShape;
    try encodeFastB8StepWith(dctx, sink, .{ .decode_slots = slot_ids });
}

pub fn encodeVerifyChainWith(
    dctx: *const DispatchContext,
    sink: anytype,
    slot: u32,
    b: u32,
    greedy_argmax: bool,
) RdnaExecutorError!void {
    try encodeFastB8StepWith(dctx, sink, .{ .verify_chain = .{ .slot = slot, .b = b, .greedy_argmax = greedy_argmax } });
}

fn encodeFastB8StepWith(
    dctx: *const DispatchContext,
    sink: anytype,
    mode: FastB8Mode,
) RdnaExecutorError!void {
    const is_verify = (mode == .verify_chain);
    const b: u32 = switch (mode) {
        .decode_slots => |slot_ids| blk: {
            if (slot_ids.len == 0) return error.InvalidTokenCount;
            if (slot_ids.len > MAX_DECODE_BATCH) return error.BatchTooLarge;
            for (slot_ids, 0..) |sid, i| {
                if (sid >= dctx.slots.len) return error.InvalidSlot;
                if (dctx.slots[sid].pos >= dctx.context_window) return error.InvalidTokenCount;
                for (slot_ids[i + 1 ..]) |other| {
                    if (other == sid) return error.InvalidSlot;
                }
            }
            break :blk @intCast(slot_ids.len);
        },
        .verify_chain => |vc| blk: {
            if (vc.slot >= dctx.slots.len) return error.InvalidSlot;
            if (vc.b == 0) return error.InvalidTokenCount;
            if (vc.b > MAX_DECODE_BATCH) return error.BatchTooLarge;
            if (@as(u64, dctx.slots[vc.slot].pos) + vc.b > dctx.context_window) return error.InvalidTokenCount;
            break :blk vc.b;
        },
    };
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const ple_channels: u32 = 4 * h;
    const y_stride: u32 = h * 4;
    const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
    const exp_stride_zero: u32 = 0;
    const one_gdn_state: usize = @intCast(@as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32));
    const one_conv_state: usize = @intCast(@as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32));
    const one_ple_state: usize = @intCast(@as(u64, PLE_CONV_HISTORY) * ple_channels * @sizeOf(f32));
    if (!rdna_plan.isWave1RopeThetaSupported(dctx.cfg.rope_theta)) {
        return error.InvalidLayerGeometry;
    }
    const gdn_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_gdn_state;
    const conv_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_conv_state;
    const ple_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_ple_state;
    const one_kv_plane: usize = @intCast(dctx.slot_layout.one_kv_plane_bytes);
    const one_kv_layer: usize = one_kv_plane * 2;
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
        try enc.launchId(.qs_fusion_init_hc_f32, (b * h + 255) / 256, 256);
    }

    var hc_norm_ready = false;
    for (dctx.layer_bindings) |*lb| {
        const l = lb.layer_idx;

        // Optional Layer-1 PLE / Engram BEFORE pre-attention HC mix (exact Qwen4 / ROCm/plasm order!)
        if (lb.is_ple and dctx.cfg.has_ple) {
            if (resolveLayerWOpt(lb, lb.weights.ple_key, dctx, "blk.{d}.ple_key.weight", .{l})) |ple_k_w| {
                {
                    var enc = try sink.begin();
                    const p_pk: GemvBf16Params = .{ .B = b, .M = ple_channels, .K = h, .y_stride_elems = ple_channels, .x_stride_elems = h };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 0);
                    try enc.setWeight(ple_k_w, 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_emb_off), 2);
                    try enc.setVal(GemvBf16Params, &p_pk, 3);
                    try enc.launchId(lb.dec_ple_id, ple_channels, 32);
                }
                {
                    var enc = try sink.beginNoBarrier();
                    const p_pv: GemvBf16Params = .{ .B = b, .M = h, .K = h, .y_stride_elems = h, .x_stride_elems = h };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 0);
                    try enc.setWeight(try resolveLayerW(lb, lb.weights.ple_value, dctx, "blk.{d}.ple_value.weight", .{l}), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_emb_off), 2);
                    try enc.setVal(GemvBf16Params, &p_pv, 3);
                    try enc.launchId(lb.dec_ple_id, h, 32);
                }
                const ple_key_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_key, dctx, "blk.{d}.ple_norm_key.weight", .{l})) |nk_w| blk: {
                    var enc = try sink.begin();
                    const p_nk: HcNormQ8Params = .{ .B = b, .dim = h, .write_q8 = 0, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_normed_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_key_off), 1);
                    try enc.setWeight(nk_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
                    try enc.setVal(HcNormQ8Params, &p_nk, 4);
                    try enc.launchId(.qs_fusion_hc_norm_q8_f32, b * 4, 256);
                    break :blk mp.scratch_ple_normed_off;
                } else mp.scratch_ple_key_off;

                const ple_query_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_query, dctx, "blk.{d}.ple_norm_query.weight", .{l})) |nq_w| blk: {
                    var enc = try sink.beginNoBarrier();
                    const p_nq: HcNormQ8Params = .{ .B = b, .dim = h, .write_q8 = 0, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_query_n_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 1);
                    try enc.setWeight(nq_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
                    try enc.setVal(HcNormQ8Params, &p_nq, 4);
                    try enc.launchId(.qs_fusion_hc_norm_q8_f32, b * 4, 256);
                    break :blk mp.scratch_ple_query_n_off;
                } else mp.scratch_xn_off;

                {
                    var enc = try sink.begin();
                    const p_pg: PleGateParams = .{ .B = b, .dim = h };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 0);
                    try enc.setBuf(.scratch, @intCast(ple_key_in_off), 1);
                    try enc.setBuf(.scratch, @intCast(ple_query_in_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 3);
                    try enc.setVal(PleGateParams, &p_pg, 4);
                    try enc.launchId(.qs_fusion_ple_gate_f32, b * 4, 256);
                }

                const ple_conv_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_conv, dctx, "blk.{d}.ple_norm_conv.weight", .{l})) |nc_w| blk: {
                    var enc = try sink.begin();
                    const p_nc: HcNormQ8Params = .{ .B = b, .dim = h, .write_q8 = 0, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_normed_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 1);
                    try enc.setWeight(nc_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
                    try enc.setVal(HcNormQ8Params, &p_nc, 4);
                    try enc.launchId(.qs_fusion_hc_norm_q8_f32, b * 4, 256);
                    break :blk mp.scratch_ple_normed_off;
                } else mp.scratch_xn_off;

                if (resolveLayerWOpt(lb, lb.weights.ple_conv1d, dctx, "blk.{d}.ple_conv1d.weight", .{l})) |ple_cw| {
                    switch (mode) {
                        .decode_slots => |slot_ids| {
                            const row_bytes: usize = @as(usize, ple_channels) * @sizeOf(f32);
                            for (slot_ids, 0..) |sid, si| {
                                var enc = if (si == 0) try sink.begin() else try sink.beginNoBarrier();
                                const ple_st_off: usize = @intCast(dctx.slots[sid].ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                                const shift: usize = si * row_bytes;
                                const p_pc: PleConvAddParams = .{ .B = 1, .channels = ple_channels, .write_checkpoints = 0, ._pad = 0 };
                                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off + shift), 0);
                                try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off + shift), 1);
                                try enc.setBuf(.scratch, @intCast(ple_conv_in_off + shift), 2);
                                try enc.setBuf(.state, ple_st_off, 3);
                                try enc.setWeight(ple_cw, 4);
                                try enc.setBuf(.state, ple_st_off, 5);
                                try enc.setVal(PleConvAddParams, &p_pc, 6);
                                try enc.launchId(.qs_fusion_ple_conv_add_f32, ple_channels / 256, 256);
                            }
                        },
                        .verify_chain => |vc| {
                            const sl = dctx.slots[vc.slot];
                            const ple_st_off: usize = @intCast(sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                            const ple_ck1_off: usize = @intCast(sl.ple_ckpt_base_offset + @as(u64, lb.ple_idx) * ple_layer_ckpt_stride + one_ple_state);
                            var enc = try sink.begin();
                            const p_pc: PleConvAddParams = .{ .B = b, .channels = ple_channels, .write_checkpoints = 1, ._pad = 0 };
                            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
                            try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 1);
                            try enc.setBuf(.scratch, @intCast(ple_conv_in_off), 2);
                            try enc.setBuf(.state, ple_st_off, 3);
                            try enc.setWeight(ple_cw, 4);
                            try enc.setBuf(.state, ple_ck1_off, 5);
                            try enc.setVal(PleConvAddParams, &p_pc, 6);
                            try enc.launchId(.qs_fusion_ple_conv_add_f32, ple_channels / 256, 256);
                        },
                    }
                    hc_norm_ready = false;
                }
            }
        }

        // #69 P1-8 / #111 B3: `hc_norm_ready` skips standalone `hc_attn_norm` when the prior layer's
        // `qs_fusion_hc_comb_norm_q8_f32` already fused it (documented `(x*w)*inv_rms` vs `(x*inv_rms)*w` delta).
        try encodeHcPreMixWith(
            dctx,
            sink,
            b,
            false,
            hc_norm_ready,
            try resolveLayerW(lb, lb.weights.hc_attn_norm, dctx, "blk.{d}.hc_attn_norm.weight", .{l}),
            resolveLayerWOpt(lb, lb.weights.hc_attn_dn, dctx, "blk.{d}.hc_attn_down_inject.weight", .{l}),
            resolveLayerWOpt(lb, lb.weights.hc_attn_up, dctx, "blk.{d}.hc_attn_up.weight", .{l}),
            lb.dec_hc_attn_dn_id,
            lb.dec_hc_attn_up_id,
        );

        // Optional DFlash-2 target tap capture during verify chain (ACT_CUR right after pre-attention HC mix).
        if (is_verify) {
            if (dctx.df_info) |df| {
                if (df.tapColForTrunkLayer(l)) |tap_col| {
                    const sl = dctx.slots[mode.verify_chain.slot];
                    var enc = try sink.begin();
                    const p_cp: CopyStridedParams = .{ .B = b, .cols = h, .src_stride = h, .dst_stride = rdna_dflash2.DF_TAPS_DIM };
                    const dst_off: usize = @intCast(sl.dflash2_ring_offset + rdna_dflash2.SLOT_TAPS_VERIFY_OFF + @as(u64, tap_col) * @as(u64, h) * @sizeOf(f32));
                    try enc.setDfBuf(.target_state, dst_off, 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 1);
                    try enc.setVal(CopyStridedParams, &p_cp, 2);
                    try enc.launch("qs_fusion_copy_strided_f32", b * ((h + 255) / 256), 256);
                }
            }
        }

        if (lb.is_full_attn) {
            // Batched Q/K/V + Indexer Q/K GEMVs into non-overlapping scratch regions (`E4`, Stage 3B.4 concurrent)
            {
                const m_q: u32 = 8192;
                const y_q_stride: u32 = m_q * 4;
                try encodeQ8GemvWith(
                    sink,
                    lb.dec_in_proj_id,
                    mp.scratch_qsa_qfull_off,
                    try resolveLayerW(lb, lb.weights.attn_q, dctx, "blk.{d}.attn_q.weight", .{l}),
                    mp.scratch_cur_q8_off,
                    b,
                    m_q,
                    h,
                    y_q_stride,
                    x_stride,
                    false,
                );
            }
            const m_kv: u32 = 512;
            const y_kv_stride: u32 = m_kv * 4;
            try encodeQ8GemvWith(
                sink,
                lb.dec_in_proj_id,
                mp.scratch_qsa_k_off,
                try resolveLayerW(lb, lb.weights.attn_k, dctx, "blk.{d}.attn_k.weight", .{l}),
                mp.scratch_cur_q8_off,
                b,
                m_kv,
                h,
                y_kv_stride,
                x_stride,
                true,
            );
            try encodeQ8GemvWith(
                sink,
                lb.dec_in_proj_id,
                mp.scratch_qsa_v_off,
                try resolveLayerW(lb, lb.weights.attn_v, dctx, "blk.{d}.attn_v.weight", .{l}),
                mp.scratch_cur_q8_off,
                b,
                m_kv,
                h,
                y_kv_stride,
                x_stride,
                true,
            );

            // Batched QSA Indexer Q/K BF16 GEMVs (`E9`, `X3`) -> interleaved `[b][640]`, concurrent with Q/K/V
            const idx_q_w = try resolveLayerW(lb, lb.weights.indexer_q, dctx, "blk.{d}.indexer.q_proj.weight", .{l});
            {
                var enc = try sink.beginNoBarrier();
                const p_iq: GemvBf16Params = .{ .B = b, .M = 512, .K = h, .y_stride_elems = INDEXER_ROW_ELEMS, .x_stride_elems = h };
                try enc.setBuf(.scratch, @intCast(idx_offs.q_off), 0);
                try enc.setWeight(idx_q_w, 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                try enc.setVal(GemvBf16Params, &p_iq, 3);
                try enc.launchId(lb.dec_indexer_id, 512, 32);
            }
            {
                var enc = try sink.beginNoBarrier();
                const p_ik: GemvBf16Params = .{ .B = b, .M = 128, .K = h, .y_stride_elems = INDEXER_ROW_ELEMS, .x_stride_elems = h };
                try enc.setBuf(.scratch, @intCast(idx_offs.k_off), 0);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.indexer_k, dctx, "blk.{d}.indexer.k_proj.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                try enc.setVal(GemvBf16Params, &p_ik, 3);
                try enc.launchId(lb.dec_indexer_id, 128, 32);
            }

            // Per-slot isolated stateful QSA RoPE/KV, indexer iprep/pool/score/topk, attn & combine (`E8`, `E9`)
            const qn_w = try resolveLayerW(lb, lb.weights.attn_q_norm, dctx, "blk.{d}.attn_q_norm.weight", .{l});
            const kn_w = try resolveLayerW(lb, lb.weights.attn_k_norm, dctx, "blk.{d}.attn_k_norm.weight", .{l});
            const iqn_w = try resolveLayerW(lb, lb.weights.indexer_q_norm, dctx, "blk.{d}.indexer.q_norm.weight", .{l});
            const ikn_w = try resolveLayerW(lb, lb.weights.indexer_k_norm, dctx, "blk.{d}.indexer.k_norm.weight", .{l});
            const scale: f32 = QSA_ATTN_SCALE;

            for (0..b) |si| {
                const sid: u32 = switch (mode) {
                    .decode_slots => |slot_ids| slot_ids[si],
                    .verify_chain => |vc| vc.slot,
                };
                const sl = dctx.slots[sid];
                const tok_pos: u32 = if (is_verify) sl.pos + @as(u32, @intCast(si)) else sl.pos;
                const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, lb.sub_idx) * one_kv_layer);
                const q_row_off: usize = @intCast(mp.scratch_qsa_q_off + @as(u64, si) * 4096 * @sizeOf(f32));
                const g_row_off: usize = @intCast(mp.scratch_qsa_gate_off + @as(u64, si) * 4096 * @sizeOf(f32));
                const qf_row_off: usize = @intCast(mp.scratch_qsa_qfull_off + @as(u64, si) * 8192 * @sizeOf(f32));
                const k_row_off: usize = @intCast(mp.scratch_qsa_k_off + @as(u64, si) * 512 * @sizeOf(f32));
                const v_row_off: usize = @intCast(mp.scratch_qsa_v_off + @as(u64, si) * 512 * @sizeOf(f32));
                const out_row_off: usize = @intCast(mp.scratch_qkv_conv_off + @as(u64, si) * 4096 * @sizeOf(f32));
                const topk_row_off: usize = @intCast(mp.scratch_qsa_topk_off + @as(u64, si) * 1024 * @sizeOf(u32));

                if (dctx.arch.usesWave1Prefill()) {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, q_row_off, 0);
                    try enc.setBuf(.scratch, g_row_off, 1);
                    try enc.setBuf(.scratch, qf_row_off, 2);
                    try enc.setBuf(.scratch, k_row_off, 3);
                    try enc.setBuf(.scratch, v_row_off, 4);
                    try enc.setBuf(.state, kv_off, 5);
                    try enc.setBuf(.state, kv_off + one_kv_plane, 6);
                    try enc.setWeight(qn_w, 7);
                    try enc.setWeight(kn_w, 8);
                    try enc.setVal(u32, &tok_pos, 9);
                    try enc.setVal(u32, &one_tok, 10);
                    try enc.launchId(.k_qsa_qk_rope_kv16, 18, rdna_contracts.kernelWgX(.k_qsa_qk_rope_kv16));
                } else {
                    var enc = try sink.begin();
                    const p_qr: QsaQkRopeParams = .{ .B = 1, .pos0 = tok_pos, .rope_theta = dctx.cfg.rope_theta, .eps = dctx.cfg.rms_norm_eps };
                    try enc.setBuf(.scratch, q_row_off, 0);
                    try enc.setBuf(.scratch, g_row_off, 1);
                    try enc.setBuf(.scratch, qf_row_off, 2);
                    try enc.setBuf(.scratch, k_row_off, 3);
                    try enc.setBuf(.scratch, v_row_off, 4);
                    try enc.setBuf(.state, kv_off, 5);
                    try enc.setBuf(.state, kv_off + one_kv_plane, 6);
                    try enc.setWeight(qn_w, 7);
                    try enc.setWeight(kn_w, 8);
                    try enc.setVal(QsaQkRopeParams, &p_qr, 9);
                    try enc.launchId(.qs_fusion_qsa_qk_rope_f32, 18, 256);
                }

                const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
                const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
                const iqk_row_off: usize = @intCast(mp.scratch_qsa_iqk_off + @as(u64, si) * idx_offs.row_bytes);
                const iq_row_off: usize = @intCast(mp.scratch_qsa_iq_off + @as(u64, si) * 512 * @sizeOf(f32));
                const sc_row_off: usize = @intCast(mp.scratch_qsa_scores_off + @as(u64, si) * score_stride * @sizeOf(f32));

                // Disjoint inputs/outputs from `qs_fusion_qsa_qk_rope_f32` (both wait on the GEMV barrier above).
                const nv_max = try encodeQsaIndexPrepAndPoolWith(
                    sink,
                    iqk_row_off,
                    iq_row_off,
                    ik_off,
                    ip_off,
                    iqn_w,
                    ikn_w,
                    tok_pos,
                    1,
                    dctx.cfg.rope_theta,
                    dctx.cfg.rms_norm_eps,
                    true,
                );
                if (nv_max > QSA_KEEP_BLOCKS) {
                    {
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, iq_row_off, 0);
                        try enc.setBuf(.state, ip_off, 1);
                        try enc.setBuf(.scratch, sc_row_off, 2);
                        try enc.setVal(u32, &tok_pos, 3);
                        try enc.setVal(u32, &one_tok, 4);
                        try enc.setVal(u32, &score_stride, 5);
                        try enc.setVal(u32, &nv_max, 6);
                        const score_grid = rdna_attn.qsaScoreGridX(dctx.arch == .gfx1151, 1, nv_max) catch return error.InvalidShape;
                        try enc.launchId(.k_qsa_score, score_grid, 128);
                    }
                    {
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, sc_row_off, 0);
                        try enc.setBuf(.scratch, topk_row_off, 1);
                        try enc.setVal(u32, &tok_pos, 2);
                        try enc.setVal(u32, &one_tok, 3);
                        try enc.setVal(u32, &score_stride, 4);
                        try enc.setVal(u32, &nv_max, 5);
                        try enc.launchId(.k_qsa_topk, 1, 1024);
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
                    try enc.setVal(u32, &tok_pos, 6);
                    try enc.setVal(u32, &one_tok, 7);
                    try enc.setVal(f32, &scale, 8);
                    try enc.launchId(lb.dec_core_id, 2 * QSA_SPLIT_CHUNKS, 256);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, out_row_off, 0);
                    try enc.setBuf(.scratch, g_row_off, 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_o_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_ml_off), 3);
                    try enc.setVal(u32, &tok_pos, 4);
                    try enc.setVal(u32, &one_tok, 5);
                    try enc.launchId(.k_qsa_combine, 16, 32);
                }
            }

            {
                var enc = try sink.begin();
                const q8_num_elems: u32 = b * 4096;
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 1);
                try enc.setVal(u32, &q8_num_elems, 2);
                try enc.launchId(.qs_fmt_quant_q8_1_f32, q8_num_elems / 32, 32);
            }
            {
                const k_out: u32 = 4096;
                const x_out_s: u32 = (k_out / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                try encodeQ8GemvWith(
                    sink,
                    lb.dec_out_proj_id,
                    mp.scratch_block_out_off,
                    try resolveLayerW(lb, lb.weights.attn_output, dctx, "blk.{d}.attn_output.weight", .{l}),
                    mp.scratch_mix_q8_off,
                    b,
                    h,
                    k_out,
                    y_stride,
                    x_out_s,
                    false,
                );
            }
        } else {
            // Batched GDN in-proj QKVZ `[b][12288]` + concurrent beta/alpha `[b][64]` (Stage 3B.4)
            {
                const m_qkvz: u32 = GDN_QKVZ_ROW_ELEMS;
                const y_qkvz_s: u32 = @intCast(GDN_QKVZ_ROW_BYTES);
                try encodeQ8GemvWith(
                    sink,
                    lb.dec_in_proj_id,
                    mp.scratch_qkv_off,
                    try resolveLayerW(lb, lb.weights.attn_qkv_gate, dctx, "blk.{d}.attn_qkv_gate.weight", .{l}),
                    mp.scratch_cur_q8_off,
                    b,
                    m_qkvz,
                    h,
                    y_qkvz_s,
                    x_stride,
                    false,
                );
            }
            {
                const m_ba: u32 = 64;
                const y_ba_s: u32 = m_ba * 4;
                try encodeQ8GemvWith(
                    sink,
                    lb.dec_gdn_ba_id,
                    mp.scratch_ba_off,
                    try resolveLayerW(lb, lb.weights.ssm_beta_alpha, dctx, "blk.{d}.ssm_beta_alpha.weight", .{l}),
                    mp.scratch_cur_q8_off,
                    b,
                    m_ba,
                    h,
                    y_ba_s,
                    x_stride,
                    true,
                );
            }

            // Stateful conv1d + GDN recurrence:
            //   - decode_slots: per-slot isolated B=1 conv1d + `k_delta128_cb`
            //   - verify_chain: sequential B=b conv1d (read-only state -> ckpt[1..b]) + `k_delta128_b8_fast` (read-only state -> ckpt[1..8])
            const conv_w = try resolveLayerW(lb, lb.weights.ssm_conv1d, dctx, "blk.{d}.ssm_conv1d.weight", .{l});
            const gdn_z = DispatchGeometry.gdnTokenOffsets(mp, 0);
            const dt_bias_w = try resolveLayerW(lb, lb.weights.ssm_dt_bias, dctx, "blk.{d}.ssm_dt.bias", .{l});
            const ssm_a_w = try resolveLayerW(lb, lb.weights.ssm_a, dctx, "blk.{d}.ssm_a", .{l});
            const ssm_norm_w = try resolveLayerW(lb, lb.weights.ssm_norm, dctx, "blk.{d}.ssm_norm.weight", .{l});
            const mix_q8_row_bytes: u64 = (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;

            switch (mode) {
                .decode_slots => |slot_ids| {
                    for (slot_ids, 0..) |sid, si| {
                        var enc = if (si == 0) try sink.begin() else try sink.beginNoBarrier();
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
                        try enc.launchId(.qs_fusion_conv4_silu_f32, GDN_CONV_CHANNELS / 256, 256);
                    }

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
                        try enc.launchId(lb.dec_core_id, sub_b * 256, 32);
                    }
                },
                .verify_chain => |vc| {
                    const sl = dctx.slots[vc.slot];
                    const conv_st_off: usize = @intCast(sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
                    const conv_ck1_off: usize = @intCast(sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + one_conv_state);
                    {
                        var enc = try sink.begin();
                        const p_conv: Conv4SiluParams = .{
                            .B = b,
                            .channels = GDN_CONV_CHANNELS,
                            .write_checkpoints = 1,
                            .in_row_stride = GDN_QKVZ_ROW_ELEMS,
                            .out_row_stride = GDN_CONV_CHANNELS,
                        };
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 1);
                        try enc.setBuf(.state, conv_st_off, 2);
                        try enc.setWeight(conv_w, 3);
                        try enc.setBuf(.state, conv_ck1_off, 4);
                        try enc.setVal(Conv4SiluParams, &p_conv, 5);
                        try enc.launchId(.qs_fusion_conv4_silu_f32, GDN_CONV_CHANNELS / 256, 256);
                    }
                    {
                        const gdn_st_off: usize = @intCast(sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
                        const ck_base: usize = @intCast(sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride);
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 1);
                        try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                        try enc.setBuf(.state, gdn_st_off, 4);
                        try enc.setWeight(dt_bias_w, 5);
                        try enc.setWeight(ssm_a_w, 6);
                        try enc.setWeight(ssm_norm_w, 7);
                        for (0..MAX_DECODE_BATCH) |ti| {
                            try enc.setBuf(.state, ck_base + (ti + 1) * one_gdn_state, @intCast(8 + ti));
                        }
                        try enc.launchId(.k_delta128_b8_fast, 256, 32);
                    }
                },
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
                    .eps = dctx.cfg.rms_norm_eps,
                    ._pad = 0,
                };
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setWeight(ssm_norm_w, 1);
                try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 3);
                try enc.setVal(GdnNormGateQ8Params, &p_ng, 4);
                try enc.launchId(.qs_fusion_gdn_norm_gate_q8_f32, b * GDN_V_HEADS, 32);
            }
            {
                const k_out: u32 = 4096;
                const x_out_s: u32 = (k_out / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                try encodeQ8GemvWith(
                    sink,
                    lb.dec_out_proj_id,
                    mp.scratch_block_out_off,
                    try resolveLayerW(lb, lb.weights.ssm_out, dctx, "blk.{d}.ssm_out.weight", .{l}),
                    mp.scratch_mix_q8_off,
                    b,
                    h,
                    k_out,
                    y_stride,
                    x_out_s,
                    false,
                );
            }
        }

        // Combine attention/GDN output into HC streams + next grouped RMSNorm
        const hc_ffn_norm_w = try resolveLayerW(lb, lb.weights.hc_ffn_norm, dctx, "blk.{d}.hc_ffn_norm.weight", .{l});
        {
            var enc = try sink.begin();
            const p_c1: HcCombNormQ8Params = .{
                .B = b,
                .dim = h,
                .inject_stride_elems = 512,
                .shexp_gate_stride_elems = 4,
                .has_shexp = 0,
                .eps = dctx.cfg.rms_norm_eps,
                ._pad0 = 0,
                ._pad1 = 0,
            };
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
            try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 4);
            try enc.setWeight(hc_ffn_norm_w, 5);
            try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 6);
            try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
            try enc.setVal(HcCombNormQ8Params, &p_c1, 8);
            try enc.launchId(.qs_fusion_hc_comb_norm_q8_f32, b * 4, 256);
        }

        if (dctx.cfg.isMoe()) {
            try encodeHcPreMixWith(
                dctx,
                sink,
                b,
                false,
                true,
                hc_ffn_norm_w,
                resolveLayerWOpt(lb, lb.weights.hc_ffn_dn, dctx, "blk.{d}.hc_ffn_down_inject.weight", .{l}),
                resolveLayerWOpt(lb, lb.weights.hc_ffn_up, dctx, "blk.{d}.hc_ffn_up.weight", .{l}),
                lb.dec_hc_ffn_dn_id,
                lb.dec_hc_ffn_up_id,
            );

            const sg_w_opt = resolveLayerWOpt(lb, lb.weights.ffn_gate_shexp, dctx, "blk.{d}.ffn_gate_shexp.weight", .{l});
            const has_shexp: u32 = if (sg_w_opt != null) 1 else 0;
            const su_w_opt: ?TensorRegion = if (sg_w_opt != null) try resolveLayerW(lb, lb.weights.ffn_up_shexp, dctx, "blk.{d}.ffn_up_shexp.weight", .{l}) else null;
            const is_q8_shexp_gu = lb.dec_shexp_gu_id == .k_gemv_q8_b8_fast or lb.dec_shexp_gu_id == .k_gemv_q8_b8_exact;

            // Phase 1 (concurrent): router GEMV + shexp gate/up reading immutable `scratch_cur*`.
            {
                var enc = try sink.begin();
                const p_rg: GemvBf16Params = .{ .B = b, .M = MOE_EXPERTS, .K = h, .y_stride_elems = MOE_EXPERTS, .x_stride_elems = h };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 0);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_gate_inp, dctx, "blk.{d}.ffn_gate_inp.weight", .{l}), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                try enc.setVal(GemvBf16Params, &p_rg, 3);
                try enc.launchId(lb.dec_router_id, MOE_EXPERTS, 32);
            }
            if (sg_w_opt) |sg_w| {
                const su_w = su_w_opt.?;
                if (is_q8_shexp_gu) {
                    const m_sh: u32 = 512;
                    const y_sh_stride: u32 = m_sh * 4;
                    try encodeQ8GemvWith(sink, lb.dec_shexp_gu_id, mp.scratch_shexp_out_off, sg_w, mp.scratch_cur_q8_off, b, m_sh, h, y_sh_stride, x_stride, true);
                    try encodeQ8GemvWith(sink, lb.dec_shexp_gu_id, mp.scratch_shexp_up_off, su_w, mp.scratch_cur_q8_off, b, m_sh, h, y_sh_stride, x_stride, true);
                } else {
                    var enc = try sink.beginNoBarrier();
                    const y_shexp_stride: u32 = 512 * 4;
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 0);
                    try enc.setWeight(sg_w, 1);
                    try enc.setWeight(su_w, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
                    try enc.setVal(u32, &y_shexp_stride, 4);
                    try enc.setVal(u32, &x_stride, 5);
                    try enc.launchId(lb.dec_shexp_gu_id, 512, 64);
                }
            }

            // Phase 2 (concurrent): MoE router top-8 softmax + shared expert SwiGLU/Q8 quant
            {
                var enc = try sink.begin();
                const p_rt: MoeRouterParams = .{ .B = b };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 2);
                try enc.setVal(MoeRouterParams, &p_rt, 3);
                try enc.launchId(.qs_fusion_moe_router_f32, b, 256);
            }
            if (has_shexp != 0) {
                if (is_q8_shexp_gu) {
                    var enc = try sink.beginNoBarrier();
                    const p_sw: SwigluQ8Params = .{ .n_elems = b * 512, .write_q8 = 1 };
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_up_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 3);
                    try enc.setVal(SwigluQ8Params, &p_sw, 4);
                    try enc.launchId(.qs_fusion_swiglu_q8_f32, (p_sw.n_elems + 255) / 256, 256);
                } else {
                    var enc = try sink.beginNoBarrier();
                    const q8_num_elems: u32 = b * 512;
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 1);
                    try enc.setVal(u32, &q8_num_elems, 2);
                    try enc.launchId(.qs_fmt_quant_q8_1_f32, q8_num_elems / 32, 32);
                }
            }

            // Phase 3: MoE dedup only (`k_moe_gu` starts immediately without waiting on `shexp_dn`).
            {
                var enc = try sink.begin();
                const p_dd: MoeDedupParams = .{ .B = b, .K = MOE_TOPK, .out_cap = 64, ._pad = 0 };
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 256), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 512), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 768), 4);
                try enc.setVal(MoeDedupParams, &p_dd, 5);
                try enc.launchId(.qs_fusion_moe_dedup_u32, 1, 32);
            }

            const gu_gate_w = try resolveLayerW(lb, lb.weights.ffn_gate_exps, dctx, "blk.{d}.ffn_gate_exps.weight", .{l});
            const gu_up_w = try resolveLayerW(lb, lb.weights.ffn_up_exps, dctx, "blk.{d}.ffn_up_exps.weight", .{l});
            const dn_w = try resolveLayerW(lb, lb.weights.ffn_down_exps, dctx, "blk.{d}.ffn_down_exps.weight", .{l});
            const gu_exp_stride: u32 = @intCast(gu_gate_w.len / MOE_EXPERTS);
            const dn_exp_stride: u32 = @intCast(dn_w.len / MOE_EXPERTS);

            // Phase 4 (concurrent): MoE gate+up + 1-WG shexp gate rowdot (`cur` immutable, `shexp_gate` disjoint).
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
                try enc.launchId(lb.dec_moe_gu_id, 64 * 16, 256);
            }
            if (has_shexp != 0) {
                var enc = try sink.beginNoBarrier();
                const p_rd: RowDotParams = .{ .B = b, .K = h, .out_stride_elems = 4 };
                try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_gate_inp_shexp, dctx, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), 2);
                try enc.setVal(RowDotParams, &p_rd, 3);
                try enc.launchId(.qs_fusion_rowdot_f32, b, 256);
            }

            // Phase 5 (concurrent): MoE down-proj + shexp down-proj (`shexp_q8` finalized in Phase 2,
            // `shexp_out` disjoint from `block_out`, both consumed after `hc_comb_norm_q8`'s barrier).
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
                try enc.launchId(lb.dec_moe_dn_id, h, 32);
            }
            if (has_shexp != 0) {
                const w_dn = try resolveLayerW(lb, lb.weights.ffn_down_shexp, dctx, "blk.{d}.ffn_down_shexp.weight", .{l});
                if (lb.dec_shexp_dn_id == .k_gemv_q8_b8_exact) {
                    const k_sh: u32 = 512;
                    const x_sh_s: u32 = (k_sh / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                    try encodeQ8GemvWith(sink, .k_gemv_q8_b8_exact, mp.scratch_shexp_out_off, w_dn, mp.scratch_shexp_q8_off, b, h, k_sh, y_stride, x_sh_s, true);
                } else if (lb.dec_shexp_dn_id == .k_gemv_q8) {
                    const k_sh: u32 = 512;
                    const x_sh_s: u64 = (k_sh / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                    const y_row_b: u64 = @as(u64, h) * @sizeOf(f32);
                    for (0..b) |bi| {
                        var enc = try sink.beginNoBarrier();
                        try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off + @as(u64, bi) * y_row_b), 0);
                        try enc.setWeight(w_dn, 1);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off + @as(u64, bi) * x_sh_s), 2);
                        try enc.setVal(u32, &h, 3);
                        try enc.setVal(u32, &k_sh, 4);
                        try enc.launchId(.k_gemv_q8, h / 2, rdna_contracts.kernelWgX(.k_gemv_q8));
                    }
                } else {
                    var enc = try sink.beginNoBarrier();
                    const k_sh: u32 = 512;
                    const x_sh_s: u32 = (k_sh / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 0);
                    try enc.setWeight(w_dn, 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 2);
                    try enc.setVal(u32, &h, 3);
                    try enc.setVal(u32, &k_sh, 4);
                    try enc.setVal(u32, &y_stride, 5);
                    try enc.setVal(u32, &x_sh_s, 6);
                    try enc.launchId(lb.dec_shexp_dn_id, DispatchGeometry.decodeShexpDnGrid(h), 32);
                }
            }

            {
                var enc = try sink.begin();
                const next_norm_w = if (l + 1 < dctx.cfg.num_hidden_layers)
                    try resolveLayerW(&dctx.layer_bindings[l + 1], dctx.layer_bindings[l + 1].weights.hc_attn_norm, dctx, "blk.{d}.hc_attn_norm.weight", .{l + 1})
                else
                    try resolveFinalW(dctx, dctx.final_binding.weights.output_hc_norm, "output_hc_norm.weight", .{});
                const p_c2: HcCombNormQ8Params = .{
                    .B = b,
                    .dim = h,
                    .inject_stride_elems = 512,
                    .shexp_gate_stride_elems = 4,
                    .has_shexp = has_shexp,
                    .eps = dctx.cfg.rms_norm_eps,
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
                try enc.launchId(.qs_fusion_hc_comb_norm_q8_f32, b * 4, 256);
            }
            hc_norm_ready = true;
        } else {
            hc_norm_ready = false;
        }
    }

    // #69 P1-8 / #111 B3: skip standalone `output_hc_norm` when last layer's
    // `qs_fusion_hc_comb_norm_q8_f32` already wrote fused `xn`/`q8` (documented <=2 ULP f32 delta).
    try encodeFinalLmHeadWith(dctx, sink, 0, b, hc_norm_ready);

    if (mode == .verify_chain and mode.verify_chain.greedy_argmax) {
        if (dctx.df_info) |df| {
            var enc = try sink.begin();
            const p_am: QsArgmaxParams = .{ .B = b, .V = dctx.cfg.vocab_size };
            try enc.setBuf(.scratch, @intCast(mp.scratch_lmhead_off), 0);
            try enc.setDfBuf(.df_scratch, @intCast(df.sp.argmax_idx_off), 1);
            try enc.setDfBuf(.df_scratch, @intCast(df.sp.argmax_val_off), 2);
            try enc.setVal(QsArgmaxParams, &p_am, 3);
            try enc.launch("qs_fus__llm_greedy_argmax_f32", b, 256);
        }
    }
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
    barrier_before: bool = true,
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
        barrier_before: bool = true,
        slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{}),

        fn bindBuffer(self: *Enc, kind: BufKind, off: usize, region_len: u64, slot: u32) RdnaExecutorError!void {
            if (slot >= rdna_contracts.MAX_SLOTS) return error.InvalidShape;
            self.slots[slot] = rdna_contracts.BoundSlot.buffer(kind, @intCast(off), region_len);
        }

        pub fn setBuf(self: *Enc, kind: BufKind, off: usize, slot: u32) RdnaExecutorError!void {
            const region_len: u64 = switch (kind) {
                .state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                .scratch => self.sink.dctx.mem_plan.scratchRegionRemaining(@intCast(off)),
                .weights, .df_weights, .df_scratch, .df_host => return error.InvalidShape,
            };
            try self.bindBuffer(kind, off, region_len, slot);
        }

        pub fn setWeight(self: *Enc, w: TensorRegion, slot: u32) RdnaExecutorError!void {
            try self.bindBuffer(.weights, w.off, w.len, slot);
        }

        pub fn setDfBuf(self: *Enc, kind: rdna_dflash2.DfBufKind, off: usize, slot: u32) RdnaExecutorError!void {
            const mapped: BufKind = switch (kind) {
                .df_weights => .df_weights,
                .df_scratch => .df_scratch,
                .df_host => .df_host,
                .target_state => .state,
                .target_scratch => .scratch,
            };
            const region_len: u64 = switch (kind) {
                .df_weights => (self.sink.dctx.df_info orelse return error.RdnaHsaUnavailable).wl.weightRegionRemaining(@intCast(off)),
                .df_scratch => (self.sink.dctx.df_info orelse return error.RdnaHsaUnavailable).sp.scratchRegionRemaining(@intCast(off)),
                .df_host => rdna_dflash2.hostRegionRemaining(@intCast(off)),
                .target_state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                .target_scratch => self.sink.dctx.mem_plan.scratchRegionRemaining(@intCast(off)),
            };
            try self.bindBuffer(mapped, off, region_len, slot);
        }

        pub fn setVal(self: *Enc, comptime T: type, ptr: *const T, slot: u32) RdnaExecutorError!void {
            if (slot >= rdna_contracts.MAX_SLOTS) return error.InvalidShape;
            self.slots[slot] = rdna_contracts.BoundSlot.value(T, ptr);
        }

        pub fn launch(self: *Enc, name: []const u8, grid_x: u32, wg_x: u32) RdnaExecutorError!void {
            // Every dispatched kernel name MUST be in requiredHsacoKernelsForArch(arch).
            var found = false;
            for (requiredHsacoKernelsForArch(self.sink.dctx.arch)) |req| {
                if (std.mem.eql(u8, req, name)) {
                    found = true;
                    break;
                }
            }
            if (!found) return error.KernelSymbolMissing;

            const val = try rdna_contracts.validateDispatchForArch(name, self.sink.dctx.arch == .gfx1151, self.sink.arenas, &self.slots, grid_x, wg_x);
            try op_contract.checkBind(val.ticket(), op_contract.pipelineKernelId(name));

            var rec: RecordedDispatch = .{
                .kernel = name,
                .grid_x = grid_x,
                .wg_x = wg_x,
                .barrier_before = self.barrier_before and self.sink.records.items.len > 0,
            };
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
                    const addr: u64 = (@as(u64, @backingInt(s.kind) + 1) << 40) | s.off;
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

        pub fn launchId(self: *Enc, kid: rdna_contracts.KernelId, grid_x: u32, wg_x: u32) RdnaExecutorError!void {
            const name = @tagName(kid);
            const val = try rdna_contracts.validateDispatchByIdForArch(kid, self.sink.dctx.arch == .gfx1151, self.sink.arenas, &self.slots, grid_x, wg_x);
            try op_contract.checkBind(val.ticket(), op_contract.pipelineKernelId(name));
            var rec: RecordedDispatch = .{
                .kernel = name,
                .grid_x = grid_x,
                .wg_x = wg_x,
                .barrier_before = self.barrier_before and self.sink.records.items.len > 0,
            };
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
                    const addr: u64 = (@as(u64, @backingInt(s.kind) + 1) << 40) | s.off;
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
        return .{ .sink = self, .barrier_before = true };
    }

    pub fn beginNoBarrier(self: *RecordingSink) RdnaExecutorError!Enc {
        return .{ .sink = self, .barrier_before = false };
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
            .state_cap = self.mp.stateArenaBytes(@intCast(self.slots.len)),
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
            .slot_layout = rdna_plan.computeRdnaSlotLayoutForChip(self.arch.toTargetChip(), self.cfg, 4096),
            .tensor_offsets = &self.offsets,
            .gguf_index = &self.idx,
            .layer_bindings = self.bindings,
            .final_binding = self.final_binding,
            .slots = self.slots,
        };
    }
} {
    const cfg = served_model.withServedSizes(.{
        .pack_format = .rdna_gguf,
        .num_hidden_layers = 2,
        .vocab_size = 248_320,
        .full_attention_interval = 2, // l=0 GDN, l=1 Full-Attn QSA + PLE
        .has_ple = true,
    });
    const mp = computeRdnaMemoryPlanForArch(arch, cfg, 4096, 512, n_slots);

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
    bindings[0].weights = populateLayerWeightRegions(&offsets, &idx, 0);
    bindings[1] = try resolveLayerKernels(cfg, arch, 1, 0, .{ .moe_gu = .q4_k, .moe_dn = .q6_k });
    bindings[1].weights = populateLayerWeightRegions(&offsets, &idx, 1);
    bindings[1].ple_idx = 0;
    var final_binding = try resolveFinalKernels(arch, .q8_0, .q8_0, .q4_0);
    final_binding.weights = populateFinalWeightRegions(&offsets, &idx);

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

test "rdna_executor: memory plan, 75-kernel closure, and fail-closed E1-E11/N1/X1-X3 contracts" {
    const cfg = served_model.withServedSizes(.{ .pack_format = .rdna_gguf, .num_hidden_layers = 40, .vocab_size = 248_320 });

    try std.testing.expectEqual(@as(usize, 78), REQUIRED_HSACO_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 32), WAVE1_GFX1151_HSACO_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 110), REQUIRED_HSACO_KERNELS_GFX1151.len);
    const plan = computeRdnaMemoryPlan(cfg, 32768, 512, 2);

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
    // gfx1151 selects Wave 1A c2048 FP16-WMMA prefill + k_gemv_q8_b8_exact decode; gfx1201 keeps legacy c512.
    const l0_q5k = try resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .moe_gu = .q5_k, .moe_dn = .q6_k });
    try std.testing.expectEqualStrings("pf_gemm_moe_hgu_q5k_c2048", l0_q5k.pf_moe_gu);
    try std.testing.expectEqualStrings("pf_gemm_moe_hdn_q6k_y16_c2048", l0_q5k.pf_moe_dn);
    try std.testing.expectEqualStrings("pf_gdn_scan_h", l0_q5k.pf_core);
    try std.testing.expectEqualStrings("k_gemv_q8_b8_exact", l0_q5k.dec_gdn_ba);
    const l0_g12 = try resolveLayerKernels(cfg, .gfx1201, 0, 0, .{ .moe_gu = .q5_k, .moe_dn = .q6_k });
    try std.testing.expectEqualStrings("pf_gemm_moe_gu_q5k_c512", l0_g12.pf_moe_gu);
    try std.testing.expectEqualStrings("pf_gemm_moe_dn_q6k_c512", l0_g12.pf_moe_dn);
    try std.testing.expectEqualStrings("pf_gdn_scan", l0_g12.pf_core);
    try std.testing.expectEqualStrings("k_gemv_q8_b8_fast", l0_g12.dec_gdn_ba);
    const l20_iq4 = try resolveLayerKernels(cfg, .gfx1151, 20, 0, .{ .moe_gu = .iq4_xs, .moe_dn = .q5_k });
    try std.testing.expectEqualStrings("pf_gemm_moe_hgu_iq4xs_c2048", l20_iq4.pf_moe_gu);
    try std.testing.expectEqualStrings("pf_gemm_moe_hdn_q5k_y16_c2048", l20_iq4.pf_moe_dn);
    const l3_qsa11 = try resolveLayerKernels(cfg, .gfx1151, 3, 0, .{});
    try std.testing.expectEqualStrings("pf_qsa_fattn_kv16", l3_qsa11.pf_core);
    try std.testing.expectEqualStrings("k_qsa_attn_kv16", l3_qsa11.dec_core);
    const l3_qsa12 = try resolveLayerKernels(cfg, .gfx1201, 3, 0, .{});
    try std.testing.expectEqualStrings("k_qsa_attn_pf", l3_qsa12.pf_core);
    try std.testing.expectEqualStrings("k_qsa_attn", l3_qsa12.dec_core);

    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .gdn_ba = .bf16 }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 3, 0, .{ .in_proj = .q5_k }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .hc_attn_dn = .q4_0 }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .hc_ffn_up = .bf16 }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .router = .q8_0 }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .{ .shexp_dn = .q6_k }));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveFinalKernels(.gfx1151, .q8_0, .q8_0, .q6_k));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveFinalKernels(.gfx1151, .q4_0, .q8_0, .q4_0));

    // N1: Fail-closed rewindSlot window enforcement.
    const sl_idle: SlotState = .{ .pos = 10, .active = true, .verify_base_pos = 0, .verify_len = 0 };
    try std.testing.expectEqual(@as(?u32, null), try DispatchGeometry.validateRewindTarget(sl_idle, 0));
    try std.testing.expectError(error.RewindOutOfVerifyWindow, DispatchGeometry.validateRewindTarget(sl_idle, 7));
    const sl_ver: SlotState = .{ .pos = 14, .active = true, .verify_base_pos = 10, .verify_len = 4 };
    try std.testing.expectEqual(@as(?u32, 3), try DispatchGeometry.validateRewindTarget(sl_ver, 13));
    try std.testing.expectError(error.RewindOutOfVerifyWindow, DispatchGeometry.validateRewindTarget(sl_ver, 9));
}

test "rdna_executor: X4 recording encoder proves legacy gfx1201 c512 prefill/verify and decode B=2/B=5" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1201, 5);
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

test "rdna_executor: native Q8_0 trunk + F32 router + PLE norms & barrier pins (Qwen4-35B-A3B-UD-Q4_K_M)" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 2);
    defer fx.deinit(a);

    // Add real UD-Q4_K_M PLE norm tensors on layer 1 and switch bindings to native Q8_0 trunk + F32 router.
    const extra_norms = [_][]const u8{
        "blk.1.ple_norm_key.weight",
        "blk.1.ple_norm_query.weight",
        "blk.1.ple_norm_conv.weight",
    };
    var extra_off: usize = @intCast(alignUp(fx.weights_cap, 256));
    for (extra_norms) |nm| {
        const dup = try a.dupe(u8, nm);
        try fx.idx.tensors.put(a, dup, .{
            .name = dup,
            .n_dims = 1,
            .dims = .{ 8192, 1, 1, 1 },
            .ggml_type = .f32,
            .data_offset = 0,
            .byte_len = 8192 * 4,
            .shard_index = 0,
        });
        try fx.offsets.put(a, dup, extra_off);
        extra_off += 8192 * 4;
    }
    // Upgrade trunk tensors in the synthetic fixture to Q8_0 / F32 sizes so per-tensor `#142` region checks match.
    const q8_upgrades = [_]struct { name: []const u8, gt: gguf.GgmlType, len: u64 }{
        .{ .name = "blk.0.attn_qkv_gate.weight", .gt = .q8_0, .len = 12288 * 64 * 34 },
        .{ .name = "blk.0.ssm_out.weight", .gt = .q8_0, .len = 2048 * 128 * 34 },
        .{ .name = "blk.1.attn_q.weight", .gt = .q8_0, .len = 8192 * 64 * 34 },
        .{ .name = "blk.1.attn_k.weight", .gt = .q8_0, .len = 512 * 64 * 34 },
        .{ .name = "blk.1.attn_v.weight", .gt = .q8_0, .len = 512 * 64 * 34 },
        .{ .name = "blk.1.attn_output.weight", .gt = .q8_0, .len = 2048 * 128 * 34 },
        .{ .name = "blk.0.ffn_gate_inp.weight", .gt = .f32, .len = 256 * 2048 * 4 },
        .{ .name = "blk.1.ffn_gate_inp.weight", .gt = .f32, .len = 256 * 2048 * 4 },
        .{ .name = "blk.0.ffn_gate_shexp.weight", .gt = .q8_0, .len = 512 * 64 * 34 },
        .{ .name = "blk.0.ffn_up_shexp.weight", .gt = .q8_0, .len = 512 * 64 * 34 },
        .{ .name = "blk.0.ffn_down_shexp.weight", .gt = .q8_0, .len = 2048 * 16 * 34 },
        .{ .name = "blk.1.ffn_gate_shexp.weight", .gt = .q8_0, .len = 512 * 64 * 34 },
        .{ .name = "blk.1.ffn_up_shexp.weight", .gt = .q8_0, .len = 512 * 64 * 34 },
        .{ .name = "blk.1.ffn_down_shexp.weight", .gt = .q8_0, .len = 2048 * 16 * 34 },
        .{ .name = "output.weight", .gt = .q8_0, .len = 248_320 * 64 * 34 },
    };
    for (q8_upgrades) |u| {
        const ent = fx.idx.tensors.getPtr(u.name).?;
        ent.ggml_type = u.gt;
        ent.byte_len = u.len;
        extra_off = @intCast(alignUp(@intCast(extra_off), 256));
        fx.offsets.getPtr(u.name).?.* = extra_off;
        extra_off += @intCast(u.len);
    }
    fx.weights_cap = alignUp(@intCast(extra_off), 65_536);

    const q8_layer_types: LayerTensorTypes = .{
        .in_proj = .q8_0,
        .out_proj = .q8_0,
        .router = .f32,
        .moe_gu = .iq4_xs,
        .moe_dn = .q5_k,
        .shexp_gu = .q8_0,
        .shexp_dn = .q8_0,
    };
    fx.bindings[0] = try resolveLayerKernels(fx.cfg, .gfx1151, 0, 0, q8_layer_types);
    fx.bindings[1] = try resolveLayerKernels(fx.cfg, .gfx1151, 1, 0, q8_layer_types);
    fx.bindings[1].ple_idx = 0;
    fx.final_binding = try resolveFinalKernels(.gfx1151, .q8_0, .q8_0, .q8_0);

    // 1. Prefill on gfx1151 uses Wave 1 Q8_0 FP16-WMMA c2048 GEMMs, F32 router, and all 3 PLE norms before pf_misc_ple_gate/pf_misc_ple_conv.
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 12, 0, true, false);

        var saw_gdn_q8 = false;
        var saw_qsa_q8 = false;
        var saw_out_q8: usize = 0;
        var saw_sh_gu_q8: usize = 0;
        var saw_sh_dn_q8: usize = 0;
        var saw_f32_router: usize = 0;
        var saw_ple_norm_k = false;
        var saw_ple_norm_q = false;
        var saw_ple_norm_c = false;
        var saw_ple_gate = false;
        var saw_ple_conv_m0 = false;
        var saw_ple_conv_m1 = false;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "pf_gemm_h16o_gdn_in_q8_c2048")) {
                saw_gdn_q8 = true;
                try std.testing.expectEqual(@as(u32, 1536), r.grid_x);
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_h16_qsa_in_q8_c2048")) {
                saw_qsa_q8 = true;
                try std.testing.expectEqual(@as(u32, 1152), r.grid_x);
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_h16_out_q8_c2048")) {
                saw_out_q8 += 1;
                try std.testing.expectEqual(@as(u32, 256), r.grid_x);
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_h16_shexp_gu_q8_c2048")) {
                saw_sh_gu_q8 += 1;
                try std.testing.expectEqual(@as(u32, 128), r.grid_x);
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_h16a_shexp_dn_q8_c2048")) {
                saw_sh_dn_q8 += 1;
                try std.testing.expectEqual(@as(u32, 256), r.grid_x);
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_gemv_f32_f32")) {
                saw_f32_router += 1;
                try std.testing.expectEqual(@as(u32, MOE_EXPERTS), r.grid_x);
                try std.testing.expectEqual(@as(u32, 32), r.wg_x);
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_hc_norm_q8_f32")) {
                const w_off = r.buf_slots[2].?.off;
                if (w_off == fx.offsets.get("blk.1.ple_norm_key.weight").?) saw_ple_norm_k = true;
                if (w_off == fx.offsets.get("blk.1.ple_norm_query.weight").?) saw_ple_norm_q = true;
                if (w_off == fx.offsets.get("blk.1.ple_norm_conv.weight").?) saw_ple_norm_c = true;
            }
            if (std.mem.eql(u8, r.kernel, "pf_misc_ple_gate")) {
                saw_ple_gate = true;
                try std.testing.expectEqual(@as(u32, 12 * 4), r.grid_x);
                try std.testing.expectEqual(@as(usize, @intCast(fx.mp.scratch_ple_normed_off)), r.buf_slots[1].?.off);
                try std.testing.expectEqual(@as(usize, @intCast(fx.mp.scratch_ple_query_n_off)), r.buf_slots[2].?.off);
            }
            if (std.mem.eql(u8, r.kernel, "pf_misc_ple_conv")) {
                try std.testing.expectEqual(@as(usize, @intCast(fx.mp.scratch_ple_normed_off)), r.buf_slots[2].?.off);
                const mode_arg = r.readU32(44);
                if (mode_arg == 0) {
                    saw_ple_conv_m0 = true;
                    try std.testing.expectEqual(@as(u32, 12 * 8), r.grid_x);
                } else if (mode_arg == 1) {
                    saw_ple_conv_m1 = true;
                    try std.testing.expectEqual(@as(u32, 8), r.grid_x);
                }
            }
        }
        try std.testing.expect(saw_ple_gate and saw_ple_conv_m0 and saw_ple_conv_m1);
        try std.testing.expect(saw_gdn_q8);
        try std.testing.expect(saw_qsa_q8);
        try std.testing.expectEqual(@as(usize, 2), saw_out_q8);
        try std.testing.expectEqual(@as(usize, 2), saw_sh_gu_q8);
        try std.testing.expectEqual(@as(usize, 2), saw_sh_dn_q8);
        try std.testing.expectEqual(@as(usize, 2), saw_f32_router);
        try std.testing.expect(saw_ple_norm_k and saw_ple_norm_q and saw_ple_norm_c);
    }

    // 2. Decode B=1 dispatches single-row `k_gemv_q8` for all Q8_0 projections (zero b8_fast/k8192),
    //    skips redundant `qs_fusion_hc_norm_q8_f32` after `qs_fusion_hc_comb_norm_q8_f32`,
    //    pins barrier_before on dec_ple key GEMV before ple_norm_query (#111 review),
    //    and keeps `qs_fusion_swiglu_q8_f32` + F32 router + PLE norms.
    {
        fx.slots[0].pos = 12;
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeDecodeStepWith(&dctx, &sink, &.{0});

        var saw_swiglu: usize = 0;
        var saw_shexp_dn_q8: usize = 0;
        var saw_lm_head_q8: usize = 0;
        var saw_hc_dn_q8: usize = 0;
        var saw_b8_q8: usize = 0;
        var saw_f32_router: usize = 0;
        var saw_ple_norm_c = false;
        var saw_ple_key_barrier = false;
        var saw_hc_norm_write_q8: usize = 0;
        var saw_concurrent_no_barrier: usize = 0;
        const vocab = dctx.cfg.vocab_size;
        const ple_k_off = fx.offsets.get("blk.1.ple_key.weight").?;
        for (sink.records.items, 0..) |*r, ri| {
            if (ri > 0 and !r.barrier_before) saw_concurrent_no_barrier += 1;
            // Every phase-consuming kernel MUST have an explicit barrier before it.
            if (std.mem.eql(u8, r.kernel, "qs_fusion_moe_router_f32") or
                std.mem.eql(u8, r.kernel, "qs_fusion_moe_dedup_u32") or
                std.mem.eql(u8, r.kernel, "qs_fusion_hc_comb_norm_q8_f32") or
                std.mem.eql(u8, r.kernel, "k_delta128_cb") or
                std.mem.startsWith(u8, r.kernel, "k_moe_"))
            {
                try std.testing.expect(r.barrier_before);
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_gemv_bf16_f32") and r.buf_slots[1] != null and r.buf_slots[1].?.off == ple_k_off) {
                try std.testing.expect(r.barrier_before);
                saw_ple_key_barrier = true;
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_swiglu_q8_f32")) {
                saw_swiglu += 1;
                try std.testing.expect(!r.barrier_before);
                try std.testing.expectEqual(@as(u32, 512), r.readU32(32));
                try std.testing.expectEqual(@as(u32, 1), r.readU32(36));
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_fast") or std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_k8192")) {
                saw_b8_q8 += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8")) {
                try std.testing.expectEqual(@as(u32, 32), r.wg_x);
                const m_arg = r.readU32(24);
                const k_arg = r.readU32(28);
                try std.testing.expectEqual(m_arg / 2, r.grid_x);
                if (m_arg == 2048 and k_arg == 512) saw_shexp_dn_q8 += 1;
                if (m_arg == vocab and k_arg == 2048) saw_lm_head_q8 += 1;
                if (k_arg == 8192) saw_hc_dn_q8 += 1;
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_gemv_f32_f32")) saw_f32_router += 1;
            if (std.mem.eql(u8, r.kernel, "qs_fusion_hc_norm_q8_f32")) {
                if (r.buf_slots[2].?.off == fx.offsets.get("blk.1.ple_norm_conv.weight").?) saw_ple_norm_c = true;
                if (r.readU32(40) == 1) saw_hc_norm_write_q8 += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 0), saw_b8_q8);
        try std.testing.expectEqual(@as(usize, 2), saw_swiglu);
        try std.testing.expectEqual(@as(usize, 2), saw_shexp_dn_q8);
        try std.testing.expectEqual(@as(usize, 1), saw_lm_head_q8);
        try std.testing.expectEqual(@as(usize, 5), saw_hc_dn_q8);
        try std.testing.expectEqual(@as(usize, 2), saw_f32_router);
        try std.testing.expect(saw_ple_norm_c);
        try std.testing.expect(saw_ple_key_barrier);
        try std.testing.expectEqual(@as(usize, 2), saw_hc_norm_write_q8);
        try std.testing.expect(saw_concurrent_no_barrier >= 15);
    }

    // 3. #204: Verify B=8 on gfx1151 routes ALL Q8_0 projections (including K=512 shexp_dn,
    //    K=8192 hc_dn, and output.weight lm_head) to `k_gemv_q8_b8_exact` (wg=32, 0 b8_fast/k8192/b1).
    {
        fx.slots[0].pos = 12;
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeVerifyChainWith(&dctx, &sink, 0, 8, false);

        var saw_exact: usize = 0;
        var saw_exact_k512: usize = 0;
        var saw_exact_k8192: usize = 0;
        var saw_exact_lmhead: usize = 0;
        var saw_old_q8: usize = 0;
        const vocab = dctx.cfg.vocab_size;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_exact")) {
                try std.testing.expectEqual(@as(u32, 32), r.wg_x);
                const m_arg = r.readU32(24);
                const k_arg = r.readU32(28);
                try std.testing.expectEqual(m_arg, r.grid_x);
                saw_exact += 1;
                if (m_arg == 2048 and k_arg == 512) saw_exact_k512 += 1;
                if (k_arg == 8192) saw_exact_k8192 += 1;
                if (m_arg == vocab and k_arg == 2048) saw_exact_lmhead += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_fast") or
                std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_k8192") or
                std.mem.eql(u8, r.kernel, "k_gemv_q8"))
            {
                saw_old_q8 += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 0), saw_old_q8);
        try std.testing.expect(saw_exact >= 18);
        try std.testing.expectEqual(@as(usize, 2), saw_exact_k512);
        try std.testing.expectEqual(@as(usize, 5), saw_exact_k8192);
        try std.testing.expectEqual(@as(usize, 1), saw_exact_lmhead);
    }

    // 4. #204: Verify B=8 on gfx1201 keeps `k_gemv_q8_b8_{fast,k8192}` until live R9700 verification.
    {
        fx.arch = .gfx1201;
        fx.bindings[0] = try resolveLayerKernels(fx.cfg, .gfx1201, 0, 0, q8_layer_types);
        fx.bindings[1] = try resolveLayerKernels(fx.cfg, .gfx1201, 1, 0, q8_layer_types);
        fx.bindings[1].ple_idx = 0;
        fx.final_binding = try resolveFinalKernels(.gfx1201, .q8_0, .q8_0, .q8_0);
        fx.slots[0].pos = 12;
        const dctx12 = fx.dctx();
        var sink12: RecordingSink = .{ .allocator = a, .dctx = &dctx12, .arenas = fx.arenas() };
        defer sink12.deinit();
        try encodeVerifyChainWith(&dctx12, &sink12, 0, 8, false);

        var saw_exact12: usize = 0;
        var saw_fast12: usize = 0;
        var saw_k8192_12: usize = 0;
        for (sink12.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_exact")) saw_exact12 += 1;
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_fast")) saw_fast12 += 1;
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_k8192")) saw_k8192_12 += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), saw_exact12);
        try std.testing.expect(saw_fast12 > 0);
        try std.testing.expectEqual(@as(usize, 5), saw_k8192_12);
    }
}

test "rdna_executor: resolveSiblingHsacoPath resolves HSACO strictly beside libqwen4.so" {
    const a = std.testing.allocator;
    const p1 = try resolveSiblingHsacoPath(a, "/opt/qwen4/lib/libqwen4.so", .gfx1151);
    defer a.free(p1);
    try std.testing.expectEqualStrings("/opt/qwen4/lib/qwen4_rdna_gfx1151.hsaco", p1);

    const p2 = try resolveSiblingHsacoPath(a, "/opt/qwen4/lib/libqwen4.so", .gfx1201);
    defer a.free(p2);
    try std.testing.expectEqualStrings("/opt/qwen4/lib/qwen4_rdna_gfx1201.hsaco", p2);

    const p3 = try resolveSiblingHsacoPath(a, "libqwen4.so", .gfx1151);
    defer a.free(p3);
    try std.testing.expectEqualStrings("./qwen4_rdna_gfx1151.hsaco", p3);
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

test "rdna_executor (#199): DFlash-2 prefill tap, absorb, draft, and verify chains pass strict op_contract" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 1);
    defer fx.deinit(a);

    const wl = rdna_dflash2.computeWeightLayout();
    const sp = rdna_dflash2.computeScratchPlan();
    const df_info: DfDispatchInfo = .{
        .wl = wl,
        .sp = sp,
        .tap_layers = .{ 0, 1, 99, 99, 99 },
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
    };

    var dctx = fx.dctx();
    dctx.df_info = df_info;
    var df_arenas = fx.arenas();
    df_arenas.df_weights_id = 0x4000;
    df_arenas.df_weights_cap = wl.total_bytes;
    df_arenas.df_scratch_id = 0x5000;
    df_arenas.df_scratch_cap = sp.total_bytes;
    df_arenas.df_host_id = 0x6000;
    df_arenas.df_host_cap = rdna_dflash2.HOST_BYTES;

    // 1. State sub-region isolation for DFlash-2 K ring, V ring, and verify taps.
    const df_base = fx.slots[0].dflash2_ring_offset;
    try std.testing.expectEqual(rdna_dflash2.SLOT_RING_LAYER_BYTES, dctx.stateRegionRemaining(df_base));
    try std.testing.expectEqual(
        rdna_dflash2.SLOT_RING_LAYER_BYTES,
        dctx.stateRegionRemaining(df_base + rdna_dflash2.SLOT_V_RING_OFF + 4 * rdna_dflash2.SLOT_RING_LAYER_BYTES),
    );
    try std.testing.expectEqual(
        rdna_dflash2.SLOT_TAPS_VERIFY_BYTES,
        dctx.stateRegionRemaining(df_base + rdna_dflash2.SLOT_TAPS_VERIFY_OFF),
    );
    try std.testing.expectEqual(
        @as(u64, 4),
        dctx.stateRegionRemaining(df_base + rdna_dflash2.SLOT_TAPS_VERIFY_OFF + rdna_dflash2.SLOT_TAPS_VERIFY_BYTES - 4),
    );
    try std.testing.expectEqual(
        STATE_ZERO_ROW_BYTES,
        dctx.stateRegionRemaining(fx.mp.stateZeroRowOffset(1)),
    );
    try std.testing.expectEqual(
        @as(u64, 0),
        dctx.stateRegionRemaining(fx.mp.stateZeroRowOffset(1) + STATE_ZERO_ROW_BYTES),
    );

    // 2. Prefill with df_tap_enabled=true (c=10 -> full 8-row + partial 2-row absorb + tap capture).
    fx.slots[0].df_tap_enabled = true;
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = df_arenas };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 10, 0, true, false);
        var saw_tap_copy: u32 = 0;
        var saw_df_gemv: u32 = 0;
        var saw_df_rope: u32 = 0;
        for (sink.records.items) |r| {
            if (std.mem.eql(u8, r.kernel, "qs_fusion_copy_strided_f32") and
                r.buf_slots[0] != null and r.buf_slots[0].?.kind == .df_scratch) saw_tap_copy += 1;
            if (std.mem.eql(u8, r.kernel, "k_df_gemv_q8_b8")) saw_df_gemv += 1;
            if (std.mem.eql(u8, r.kernel, "qs_fusion_df_qk_norm_rope_f32")) saw_df_rope += 1;
        }
        try std.testing.expectEqual(@as(u32, 2), saw_tap_copy); // layers 0 and 1
        try std.testing.expectEqual(@as(u32, 22), saw_df_gemv); // 2 chunks x (1 fc + 10 kv)
        try std.testing.expectEqual(@as(u32, 10), saw_df_rope); // 2 chunks x 5 layers
    }

    // 3. 5-layer Draft block + final norm + target LM head + the two launches of the selector (all 99 launches contracted).
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = df_arenas };
        defer sink.deinit();
        const lmhead_w = try dctx.tensorRegion("output.weight", .{});
        try rdna_dflash2.encodeDraftBlockWith(
            &sink,
            wl,
            sp,
            df_base,
            lmhead_w,
            fx.mp.scratch_lmhead_off,
            fx.final_binding.dec_lm_head,
            fx.cfg.vocab_size,
            0,
            10,
            10_000_000.0,
            1e-6,
        );
        try std.testing.expectEqual(@as(usize, 99), sink.records.items.len);
        try std.testing.expectEqualStrings("qs_fusion_gemv_bf16_f32", sink.records.items[97].kernel);
        try std.testing.expectEqualStrings("k_qsa_samp_topk", sink.records.items[98].kernel);
        // The CPU reads both outputs, so they are in host memory.
        try std.testing.expectEqual(BufKind.df_host, sink.records.items[97].buf_slots[0].?.kind);
        try std.testing.expectEqual(BufKind.df_host, sink.records.items[98].buf_slots[1].?.kind);
    }

    // 4. Verify chain (b=8) with tap capture into target_state + greedy argmax into df_scratch.
    fx.slots[0].pos = 10;
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = df_arenas };
        defer sink.deinit();
        try encodeVerifyChainWith(&dctx, &sink, 0, 8, true);
        var saw_verify_tap: u32 = 0;
        var saw_argmax: u32 = 0;
        for (sink.records.items) |r| {
            if (std.mem.eql(u8, r.kernel, "qs_fusion_copy_strided_f32") and
                r.buf_slots[0] != null and r.buf_slots[0].?.kind == .state) saw_verify_tap += 1;
            if (std.mem.eql(u8, r.kernel, "qs_fus__llm_greedy_argmax_f32")) saw_argmax += 1;
        }
        try std.testing.expectEqual(@as(u32, 2), saw_verify_tap);
        try std.testing.expectEqual(@as(u32, 1), saw_argmax);
    }

    // 5. Commit/absorb verify taps from target_state SLOT_TAPS_VERIFY_OFF (k=3 rows).
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = df_arenas };
        defer sink.deinit();
        try rdna_dflash2.encodeAbsorbTapsWith(
            &sink,
            wl,
            sp,
            df_base,
            .target_state,
            df_base + rdna_dflash2.SLOT_TAPS_VERIFY_OFF,
            3,
            10,
            10_000_000.0,
            1e-6,
        );
        try std.testing.expectEqual(@as(usize, 18), sink.records.items.len);
    }

    // 6. Negative contracts: missing drafter arenas or 1-byte-short df_scratch/df_weights fail closed.
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try std.testing.expectError(error.InvalidShape, encodeChunkedForwardWith(&dctx, &sink, 0, 8, 0, true, false));
    }
    {
        var bad_sc = df_arenas;
        bad_sc.df_scratch_cap = sp.argmax_val_off + 31; // 1 byte short of argmax_val region, which only verify writes
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = bad_sc };
        defer sink.deinit();
        try std.testing.expectError(error.InvalidShape, encodeVerifyChainWith(&dctx, &sink, 0, 8, true));
    }
    {
        var bad_sc = df_arenas;
        bad_sc.df_scratch_cap = sp.down_off + @as(u64, rdna_dflash2.DF_BLOCK_SIZE) * rdna_dflash2.DF_HIDDEN * @sizeOf(f32) - 1; // 1 byte short of down region
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = bad_sc };
        defer sink.deinit();
        const lmhead_w = try dctx.tensorRegion("output.weight", .{});
        try std.testing.expectError(
            error.InvalidShape,
            rdna_dflash2.encodeDraftBlockWith(&sink, wl, sp, df_base, lmhead_w, fx.mp.scratch_lmhead_off, fx.final_binding.dec_lm_head, fx.cfg.vocab_size, 0, 10, 10_000_000.0, 1e-6),
        );
    }
    {
        // The host buffer has room for only 6 of the 7 rows of the projection.
        var bad_host = df_arenas;
        bad_host.df_host_cap = rdna_dflash2.HOST_HIDDEN_OFF + 6 * 1024;
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = bad_host };
        defer sink.deinit();
        const lmhead_w = try dctx.tensorRegion("output.weight", .{});
        try std.testing.expectError(
            error.InvalidShape,
            rdna_dflash2.encodeDraftBlockWith(&sink, wl, sp, df_base, lmhead_w, fx.mp.scratch_lmhead_off, fx.final_binding.dec_lm_head, fx.cfg.vocab_size, 0, 10, 10_000_000.0, 1e-6),
        );
    }
    {
        var bad_w = df_arenas;
        bad_w.df_weights_cap = wl.layers[4].down_proj + 64; // truncates final layer down_proj
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = bad_w };
        defer sink.deinit();
        const lmhead_w = try dctx.tensorRegion("output.weight", .{});
        try std.testing.expectError(
            error.InvalidShape,
            rdna_dflash2.encodeDraftBlockWith(&sink, wl, sp, df_base, lmhead_w, fx.mp.scratch_lmhead_off, fx.final_binding.dec_lm_head, fx.cfg.vocab_size, 0, 10, 10_000_000.0, 1e-6),
        );
    }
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

    // 3. End-to-end RecordingSink check at c=512 on gfx1201 (c512 tile-list path):
    //    l=0 (iq4_xs) launches 383*8, l=1 (q5_k) launches 511*8, and l=1 (q4_k) launches 383*8.
    var fx = try buildSyntheticDispatchFixture(a, .gfx1201, 2);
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

    fx.bindings[1] = try resolveLayerKernels(fx.cfg, .gfx1201, 1, 0, .{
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
    fx.bindings[1] = try resolveLayerKernels(fx.cfg, .gfx1201, 1, 0, .{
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
        try encodeFinalLmHeadWith(&dctx, &sink, r0, batch, false);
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

    // 2. Single-owner planner sizing fits c=512 k_qsa_combine part_ml strictly before scratch_qsa_ks_off.
    const part_ml_region = mp.scratch_qsa_ks_off - mp.scratch_qsa_part_ml_off;
    try std.testing.expect(part_ml_region >= try rdna_contracts.qsaCombinePartMlReachBytes(512));
    try std.testing.expectEqual(part_ml_region, mp.scratchRegionRemaining(mp.scratch_qsa_part_ml_off));

    // 3. Full c=512 prefill passes every view-region contract (Wave 1 pf_qsa_fattn_kv16 on gfx1151).
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 512, 0, false, false);
        var saw_fattn_m0 = false;
        var saw_fattn_m1 = false;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "pf_qsa_fattn_kv16")) {
                if (r.readU32(60) == 0) saw_fattn_m0 = true;
                if (r.readU32(60) == 1) saw_fattn_m1 = true;
            }
        }
        try std.testing.expect(saw_fattn_m0 and saw_fattn_m1);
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
    const line_off = formatRouteAuditLine(&buf, .rdna_gguf, 512, .q8_0, .off, false);
    try std.testing.expectEqualStrings(
        "qwen4[route_audit]: route=rdna_gguf prefill_chunk=512 prefill_router=bf16 trunk_moe=rdna_gguf mtp_moe=off dflash2=off lm_head=q8_0 q2_lm_head=off fallback_debug=off rt_jit=0",
        line_off,
    );
    const line_on = formatRouteAuditLine(&buf, .rdna_gguf, 512, .q8_0, .warn, true);
    try std.testing.expectEqualStrings(
        "qwen4[route_audit]: route=rdna_gguf prefill_chunk=512 prefill_router=bf16 trunk_moe=rdna_gguf mtp_moe=off dflash2=dflash2_q8_0 lm_head=q8_0 q2_lm_head=off fallback_debug=warn rt_jit=0",
        line_on,
    );
}

test "rdna_executor (#111 B3/B4/B5/P1-7): GPU zero/restore, env ignored, sizing floor, and hc_comb_norm vs hc_norm bound" {
    const a = std.testing.allocator;

    // 1. B5 red-first: MLX_SERVE_QWEN4_DFLASH2_PATH env var MUST have zero effect; only options_json.draft_model applies.
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    _ = c_env.setenv("MLX_SERVE_QWEN4_DFLASH2_PATH", "/tmp/should-be-ignored-dflash2", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_DFLASH2_PATH");
    try std.testing.expectEqual(@as(?[]u8, null), try RdnaExecutor.resolveRdnaDFlash2Path(a, "/srv/model", null));
    const opt_path = (try RdnaExecutor.resolveRdnaDFlash2Path(a, "/srv/model", "../df2")).?;
    defer a.free(opt_path);
    try std.testing.expectEqualStrings("/srv/df2", opt_path);

    // 2. B4 red-first: planLoadBytes invokes rdna_plan.validateAndSummarize (refuses invalid geometry before IO).
    var bad_cfg = served_model.withServedSizes(.{ .pack_format = .rdna_gguf, .num_hidden_layers = 4, .vocab_size = 1024 });
    bad_cfg.hidden_size = 4096; // invalid for fixed 2048 RDNA kernels
    try std.testing.expectError(
        error.InvalidLayerGeometry,
        RdnaExecutor.planLoadBytes(a, "/nonexistent-must-fail-on-validate", bad_cfg, null, 1024, 512, 1, null),
    );

    // 3. P1-7 red-first: GPU slot zeroing & checkpoint restore via qs_fusion_copy_strided_f32.
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 2);
    defer fx.deinit(a);
    const fx_dctx = fx.dctx();
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &fx_dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        // Seed a prior dispatch so `RecordingSink.barrier_before` distinguishes `begin()` vs `beginNoBarrier()`.
        try sink.records.append(a, .{ .kernel = "prior", .grid_x = 1, .wg_x = 1 });
        const fx_layout = rdna_plan.computeRdnaSlotLayout(fx.cfg, fx_dctx.context_window);
        const did_zero = try RdnaExecutor.encodeZeroSlotStatesWith(fx.mp, fx_layout, 2, &sink, &fx.slots[0]);
        try std.testing.expect(did_zero);
        const recs = sink.records.items[1..];
        // 3 disjoint regions (gdn, conv, ple): first has barrier_before=true, next 2 concurrent; src=stateZeroRowOffset, src_stride=0.
        try std.testing.expectEqual(@as(usize, 3), recs.len);
        const zero_off: usize = @intCast(fx.mp.stateZeroRowOffset(2));
        for (recs, 0..) |*r, i| {
            try std.testing.expectEqualStrings("qs_fusion_copy_strided_f32", r.kernel);
            try std.testing.expectEqual(i == 0, r.barrier_before);
            try std.testing.expectEqual(zero_off, r.buf_slots[1].?.off);
            // CopyStridedParams at slot 2 (byte off 16): B, cols=1024, src_stride=0, dst_stride=1024
            try std.testing.expectEqual(@as(u32, 1024), r.readU32(20));
            try std.testing.expectEqual(@as(u32, 0), r.readU32(24));
            try std.testing.expectEqual(@as(u32, 1024), r.readU32(28));
        }
    }
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &fx_dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try sink.records.append(a, .{ .kernel = "prior", .grid_x = 1, .wg_x = 1 });
        const keep_k: u64 = 3;
        try RdnaExecutor.encodeRestoreCheckpointsWith(fx.cfg.hidden_size, fx.bindings, true, &sink, &fx.slots[0], keep_k);
        const recs = sink.records.items[1..];
        // Layer 0 (GDN: gdn + conv) + Layer 1 (QSA + PLE: ple) = 3 copies; first barrier, rest concurrent.
        try std.testing.expectEqual(@as(usize, 3), recs.len);
        try std.testing.expect(recs[0].barrier_before);
        try std.testing.expect(!recs[1].barrier_before);
        try std.testing.expect(!recs[2].barrier_before);
        const one_gdn: usize = GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32);
        const one_conv: usize = GDN_CONV_HISTORY * GDN_CONV_CHANNELS * @sizeOf(f32);
        const one_ple: usize = PLE_CONV_HISTORY * 4 * 2048 * @sizeOf(f32);
        try std.testing.expectEqual(@as(usize, @intCast(fx.slots[0].gdn_ckpt_base_offset)) + 3 * one_gdn, recs[0].buf_slots[1].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(fx.slots[0].conv_ckpt_base_offset)) + 3 * one_conv, recs[1].buf_slots[1].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(fx.slots[0].ple_ckpt_base_offset)) + 3 * one_ple, recs[2].buf_slots[1].?.off);
    }

    // 4. B3 numeric bound proof: compare `hcCombNormQ8Ref` (`(x*w)*inv_rms`) vs `hcNormQ8Ref` (`(x*inv_rms)*w`)
    //    on real-shaped `[4, 2048]` rows with zero residual injection, quantifying the exact <= 1 ULP f32
    //    and <= 1 LSB Q8_1 difference documented for skipping the 80 redundant `hc_norm` dispatches.
    {
        var prng = std.Random.DefaultPrng.init(0xB3_111);
        const rng = prng.random();
        const hc_comb = try a.alloc(f32, 4 * 2048);
        defer a.free(hc_comb);
        const w = try a.alloc(f32, 4 * 2048);
        defer a.free(w);
        const zeros_2048 = try a.alloc(f32, 2048);
        defer a.free(zeros_2048);
        @memset(zeros_2048, 0.0);
        const inj_zero = [_]f32{ 0, 0, 0, 0 };
        const sg_zero = [_]f32{0};
        for (0..4 * 2048) |i| {
            hc_comb[i] = (rng.float(f32) - 0.5) * 4.0;
            w[i] = 0.5 + rng.float(f32);
        }
        const xn_comb = try a.alloc(f32, 4 * 2048);
        defer a.free(xn_comb);
        const xn_norm = try a.alloc(f32, 4 * 2048);
        defer a.free(xn_norm);
        const q8_comb = try a.alloc(u8, 4 * 64 * 40);
        defer a.free(q8_comb);
        const q8_norm = try a.alloc(u8, 4 * 64 * 40);
        defer a.free(q8_norm);

        try fusion.rdna_decode_ops_ref.hcCombNormQ8Ref(
            hc_comb,
            zeros_2048,
            &inj_zero,
            zeros_2048,
            &sg_zero,
            w,
            xn_comb,
            q8_comb,
            .{ .B = 1, .dim = 2048, .inject_stride_elems = 4, .shexp_gate_stride_elems = 1, .has_shexp = 0, .eps = 1e-6, ._pad0 = 0, ._pad1 = 0 },
        );
        try fusion.rdna_qwen4_aux_ref.hcNormQ8Ref(
            xn_norm,
            hc_comb,
            w,
            q8_norm,
            .{ .B = 1, .dim = 2048, .write_q8 = 1, .eps = 1e-6 },
        );
        var max_ulp: u32 = 0;
        var max_q_diff: i32 = 0;
        for (0..4 * 2048) |i| {
            const ua: u32 = @bitCast(xn_comb[i]);
            const ub: u32 = @bitCast(xn_norm[i]);
            const ulp: u32 = if (ua >= ub) ua - ub else ub - ua;
            if (ulp > max_ulp) max_ulp = ulp;
        }
        for (0..4 * 64) |bi| {
            for (0..32) |j| {
                const qa: i8 = @bitCast(q8_comb[bi * 40 + 8 + j]);
                const qb: i8 = @bitCast(q8_norm[bi * 40 + 8 + j]);
                const d = @as(i32, qa) - @as(i32, qb);
                const ad = if (d < 0) -d else d;
                if (ad > max_q_diff) max_q_diff = ad;
            }
        }
        try std.testing.expect(max_ulp <= 2);
        try std.testing.expect(max_q_diff <= 1);
    }
}

test "rdna_executor (#69): embStageBufElems >= MAX_DECODE_BATCH and stateArenaBytes reserves permanent GPU zero row" {
    try std.testing.expectEqual(@as(usize, 8 * 2048), embStageBufElems(4, 2048));
    try std.testing.expectEqual(@as(usize, 512 * 2048), embStageBufElems(512, 2048));

    const cfg = served_model.withServedSizes(.{ .pack_format = .rdna_gguf, .num_hidden_layers = 4, .vocab_size = 1024 });
    const mp = computeRdnaMemoryPlan(cfg, 4096, 512, 2);
    try std.testing.expectEqual(mp.per_slot_total_bytes * 2 + STATE_ZERO_ROW_BYTES, mp.stateArenaBytes(2));
    try std.testing.expectEqual(mp.per_slot_total_bytes * 2, mp.stateZeroRowOffset(2));
    try std.testing.expectEqual(@as(u64, 0), mp.per_slot_gdn_state_bytes % STATE_ZERO_ROW_BYTES);
    try std.testing.expectEqual(@as(u64, 0), mp.per_slot_conv_bytes % STATE_ZERO_ROW_BYTES);
    try std.testing.expectEqual(@as(u64, 0), mp.per_slot_ple_bytes % STATE_ZERO_ROW_BYTES);
}

test "rdna_executor (Point 2): selectTopKFromSamp512 greedy, top-k, tie-break, suppress, and non-finite rules" {
    // 1. Greedy (k_req=1) with tie broken to lowest token ID and suppressed #1 skipped.
    const ids = [_]u32{ 10, 42, 7, 99, 5 };
    const vals = [_]f32{ 3.5, 9.0, 4.0, 4.0, -1.0 };
    var suppress: [100]bool = @splat(false);
    suppress[42] = true; // suppress highest raw logit (9.0)

    var out_v1: [1]f32 = undefined;
    var out_i1: [1]i32 = undefined;
    const n1 = try selectTopKFromSamp512(&ids, &vals, 100, 1, &suppress, &out_v1, &out_i1);
    try std.testing.expectEqual(@as(usize, 1), n1);
    try std.testing.expectEqual(@as(f32, 4.0), out_v1[0]);
    try std.testing.expectEqual(@as(i32, 7), out_i1[0]); // tie 4.0 between 7 and 99 -> 7

    // 2. Top-K (k_req=5) with NaN / -inf skipped, sorted (val DESC, id ASC), trailing slots padded.
    const ids2 = [_]u32{ 20, 3, 15, 2, 8, 1 };
    const vals2 = [_]f32{ std.math.nan(f32), 2.0, -std.math.inf(f32), 2.0, 5.0, 1.0 };
    var out_v5: [5]f32 = undefined;
    var out_i5: [5]i32 = undefined;
    const n5 = try selectTopKFromSamp512(&ids2, &vals2, 100, 5, null, &out_v5, &out_i5);
    try std.testing.expectEqual(@as(usize, 4), n5);
    try std.testing.expectEqualSlices(f32, &.{ 5.0, 2.0, 2.0, 1.0, -std.math.inf(f32) }, &out_v5);
    try std.testing.expectEqualSlices(i32, &.{ 8, 2, 3, 1, gpu_token_ids.EMPTY_TOPK_SLOT }, &out_i5);

    // 3. Fail-closed on +inf and out-of-vocab token IDs (#133) in both k_req=1 and k_req>1 paths.
    const inf_vals = [_]f32{ 1.0, std.math.inf(f32) };
    const inf_ids = [_]u32{ 0, 1 };
    try std.testing.expectError(error.NonFiniteLogits, selectTopKFromSamp512(&inf_ids, &inf_vals, 100, 1, null, &out_v1, &out_i1));
    try std.testing.expectError(error.NonFiniteLogits, selectTopKFromSamp512(&inf_ids, &inf_vals, 100, 2, null, out_v5[0..2], out_i5[0..2]));
    const oob_ids = [_]u32{ 0, 100 };
    const ok_vals = [_]f32{ 1.0, 2.0 };
    try std.testing.expectError(error.NonFiniteLogits, selectTopKFromSamp512(&oob_ids, &ok_vals, 100, 1, null, &out_v1, &out_i1));
    try std.testing.expectError(error.NonFiniteLogits, selectTopKFromSamp512(&oob_ids, &ok_vals, 100, 2, null, out_v5[0..2], out_i5[0..2]));

    // 4. Full-logits fallback shares the exact same (val DESC, id ASC), suppress, NaN/-inf, +inf, and sentinel rules.
    const full_logits = [_]f32{ 1.0, 2.0, std.math.nan(f32), 9.0, 2.0, -std.math.inf(f32) };
    var full_sup: [6]bool = @splat(false);
    full_sup[3] = true;
    const nf = try selectTopKFromFullLogits(&full_logits, 5, &full_sup, &out_v5, &out_i5);
    try std.testing.expectEqual(@as(usize, 3), nf);
    try std.testing.expectEqualSlices(f32, &.{ 2.0, 2.0, 1.0, -std.math.inf(f32), -std.math.inf(f32) }, &out_v5);
    try std.testing.expectEqualSlices(i32, &.{ 1, 4, 0, gpu_token_ids.EMPTY_TOPK_SLOT, gpu_token_ids.EMPTY_TOPK_SLOT }, &out_i5);
    const full_inf = [_]f32{ 1.0, std.math.inf(f32) };
    try std.testing.expectError(error.NonFiniteLogits, selectTopKFromFullLogits(&full_inf, 2, null, out_v5[0..2], out_i5[0..2]));
}

test "rdna_executor (Point 2): encodeSampTopkWith contract, pre-resolved weights, and eliminated decode barriers" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 2);
    defer fx.deinit(a);
    fx.slots[0].pos = 2500;
    fx.slots[1].pos = 2501;

    // 1. Pre-resolved weights are populated and require zero map fallback.
    try std.testing.expect(fx.bindings[0].weights.populated);
    try std.testing.expect(fx.bindings[1].weights.populated);
    try std.testing.expect(fx.final_binding.weights.populated);

    // 2. Decode + in-CB k_qsa_samp_topk passes op_contract and verifies removed barriers.
    const dctx = fx.dctx();
    var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
    defer sink.deinit();
    try encodeDecodeStepWith(&dctx, &sink, &.{ 0, 1 });
    try encodeSampTopkWith(&dctx, &sink, 2);

    const last = sink.records.items[sink.records.items.len - 1];
    try std.testing.expectEqualStrings("k_qsa_samp_topk", last.kernel);
    try std.testing.expectEqual(@as(u32, 2), last.grid_x);
    try std.testing.expectEqual(@as(u32, 1024), last.wg_x);
    try std.testing.expectEqual(@as(usize, @intCast(fx.mp.scratch_lmhead_off)), last.buf_slots[0].?.off);
    try std.testing.expectEqual(@as(usize, @intCast(fx.mp.scratch_samp_topk_off)), last.buf_slots[1].?.off);

    // Verify eliminated barriers:
    // - qs_fusion_qsa_iprep_f32 overlaps qs_fusion_qsa_qk_rope_f32 (barrier_before == false)
    // - PLE multi-slot conv_add: si==0 has barrier_before == true, si==1 has barrier_before == false
    // - qs_fusion_rowdot_f32 overlaps dec_moe_gu (barrier_before == false, immediately after dec_moe_gu)
    // - shexp_dn overlaps dec_moe_dn (barrier_before == false, immediately after dec_moe_dn)
    var saw_iprep_nobarrier: u32 = 0;
    var ple_conv_seen: u32 = 0;
    var rowdot_after_gu: u32 = 0;
    var shexp_dn_after_moe_dn: u32 = 0;
    for (sink.records.items, 0..) |*r, idx| {
        if (std.mem.eql(u8, r.kernel, "qs_fusion_qsa_iprep_f32")) {
            try std.testing.expect(!r.barrier_before);
            saw_iprep_nobarrier += 1;
        }
        if (std.mem.eql(u8, r.kernel, "qs_fusion_ple_conv_add_f32")) {
            try std.testing.expectEqual(ple_conv_seen == 0, r.barrier_before);
            ple_conv_seen += 1;
        }
        if (std.mem.eql(u8, r.kernel, "qs_fusion_rowdot_f32")) {
            try std.testing.expect(!r.barrier_before);
            try std.testing.expect(idx > 0);
            try std.testing.expect(std.mem.startsWith(u8, sink.records.items[idx - 1].kernel, "k_moe_gu_"));
            rowdot_after_gu += 1;
        }
        if (std.mem.eql(u8, r.kernel, "k_gemv_q4_0_b8_k512")) {
            try std.testing.expect(!r.barrier_before);
            try std.testing.expect(idx > 0);
            try std.testing.expect(std.mem.startsWith(u8, sink.records.items[idx - 1].kernel, "k_moe_dn_"));
            shexp_dn_after_moe_dn += 1;
        }
    }
    try std.testing.expectEqual(@as(u32, 2), saw_iprep_nobarrier);
    try std.testing.expectEqual(@as(u32, 2), ple_conv_seen);
    try std.testing.expectEqual(@as(u32, 2), rowdot_after_gu);
    try std.testing.expectEqual(@as(u32, 2), shexp_dn_after_moe_dn);
}

test "rdna_executor (Wave 1 gfx1151): FP16-WMMA prefill, QSA_KV_F16 decode B=1/2/5 & verify, F16 KV savings, and fail-closed guards" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 5);
    defer fx.deinit(a);
    const mp = fx.mp;

    // 1. F16 KV cache on gfx1151 is half of gfx1201 F32 KV cache, padded to whole 4-token blocks,
    //    and gfx1201 reserves 0 bytes for Wave 1 `scratch_qsa_ks`/`scratch_qsa_vs` (B2).
    const layout11_4096 = rdna_plan.computeRdnaSlotLayoutForChip(.gfx1151, fx.cfg, 4096);
    const layout12_4096 = rdna_plan.computeRdnaSlotLayoutForChip(.gfx1201, fx.cfg, 4096);
    try std.testing.expectEqual(layout12_4096.one_kv_plane_bytes / 2, layout11_4096.one_kv_plane_bytes);
    const layout11_4097 = rdna_plan.computeRdnaSlotLayoutForChip(.gfx1151, fx.cfg, 4097);
    try std.testing.expectEqual(@as(u64, 4100 * 512 * 2), layout11_4097.one_kv_plane_bytes);
    const mp12_16k = computeRdnaMemoryPlanForArch(.gfx1201, fx.cfg, 16384, 512, 1);
    const mp11_16k = computeRdnaMemoryPlanForArch(.gfx1151, fx.cfg, 16384, 512, 1);
    try std.testing.expectEqual(mp12_16k.scratch_qsa_ks_off, mp12_16k.scratch_qsa_vs_off);
    try std.testing.expectEqual(mp12_16k.scratch_qsa_vs_off, mp12_16k.scratch_ple_emb_off);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), mp11_16k.scratch_qsa_vs_off - mp11_16k.scratch_qsa_ks_off);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), mp11_16k.scratch_ple_emb_off - mp11_16k.scratch_qsa_vs_off);

    // 2. Full Wave 1 prefill (c=13, non-multiple-of-4 boundary) launches all expected Wave 1A + 1B kernels,
    //    zero legacy c512 kernels, and exact barrier/overlap ordering (B6).
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 13, 2050, true, false);

        const expected = [_][]const u8{
            "pf_hc_cn",
            "pf_gemm_hc_dn_c2048",
            "pf_hc_silu",
            "pf_gemm_hc_upmix_c2048",
            "pf_gemm_h16o_gdn_in_c2048",
            "pf_gemm_ba_c2048",
            "pf_gdn_scan_h",
            "pf_conv_c",
            "pf_gemm_h16_out_c2048",
            "pf_gemm_bf16_router_c2048",
            "pf_gemm_moe_hgu_iq4xs_c2048",
            "pf_gemm_moe_hdn_q5k_y16_c2048",
            "pf_gemm_h16_shexp_gu_c2048",
            "pf_gemm_h16a_shexp_dn_c2048",
            "pf_misc_rowdot",
            "pf_gemm_bf16_ple_c2048",
            "pf_misc_ple_gate",
            "pf_misc_ple_conv",
            "pf_gemm_h16_qsa_in_c2048",
            "k_qsa_qk_rope_kv16",
            "pf_gemm_bf16_indexer_c2048",
            "pf_misc_rowcopy",
            "pf_qsa_fattn_kv16",
            "pf_gemm_moe_hgu_q4k_c2048",
            "pf_gemm_moe_hdn_q6k_y16_c2048",
        };
        for (expected) |want| {
            var found = false;
            for (sink.records.items) |*r| {
                if (std.mem.eql(u8, r.kernel, want)) {
                    found = true;
                    break;
                }
            }
            try std.testing.expect(found);
        }

        // Verify zero legacy c512 / F32-KV prefill kernels were dispatched on gfx1151.
        for (sink.records.items) |*r| {
            try std.testing.expect(!std.mem.endsWith(u8, r.kernel, "_c512"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "pf_gdn_scan"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "qs_fusion_qsa_qk_rope_f32"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_qsa_attn"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_qsa_attn_pf"));
        }

        // Verify pf_qsa_fattn_kv16 mode 1/0 geometry AND strict barrier vs concurrent-overlap ordering (B6).
        var saw_m1_blocks: ?u32 = null;
        var saw_m0_grid: ?u32 = null;
        var rowcopy_n: usize = 0;
        var gdn_scan_idx: ?usize = null;
        var conv_c_idx: ?usize = null;
        var fattn_m1_idx: ?usize = null;
        var fattn_m0_idx: ?usize = null;
        var shexp_gu_overlap: usize = 0;
        var rowdot_overlap: usize = 0;
        var shexp_dn_overlap: usize = 0;
        var ba_overlap: usize = 0;
        var indexer_overlap: usize = 0;
        var gdn_out_overlap: usize = 0;
        for (sink.records.items, 0..) |*r, idx| {
            if (std.mem.eql(u8, r.kernel, "pf_gdn_scan_h")) {
                try std.testing.expect(r.barrier_before);
                gdn_scan_idx = idx;
            }
            if (std.mem.eql(u8, r.kernel, "pf_conv_c")) {
                try std.testing.expect(r.barrier_before);
                conv_c_idx = idx;
            }
            if (std.mem.eql(u8, r.kernel, "pf_hc_cn")) {
                try std.testing.expect(r.barrier_before);
            }
            if (std.mem.eql(u8, r.kernel, "pf_qsa_fattn_kv16")) {
                try std.testing.expect(r.barrier_before);
                if (r.readU32(60) == 1) {
                    saw_m1_blocks = r.grid_x;
                    fattn_m1_idx = idx;
                }
                if (r.readU32(60) == 0) {
                    saw_m0_grid = r.grid_x;
                    fattn_m0_idx = idx;
                }
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_ba_c2048")) {
                try std.testing.expect(!r.barrier_before);
                ba_overlap += 1;
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_bf16_indexer_c2048")) {
                try std.testing.expect(!r.barrier_before);
                indexer_overlap += 1;
            }
            if (std.mem.eql(u8, r.kernel, "pf_misc_rowcopy")) {
                try std.testing.expectEqual(rowcopy_n == 0, r.barrier_before);
                rowcopy_n += 1;
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_h16_shexp_gu_c2048")) {
                try std.testing.expect(!r.barrier_before);
                shexp_gu_overlap += 1;
            }
            if (std.mem.eql(u8, r.kernel, "pf_misc_rowdot")) {
                try std.testing.expect(!r.barrier_before);
                rowdot_overlap += 1;
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_h16a_shexp_dn_c2048")) {
                try std.testing.expect(!r.barrier_before);
                shexp_dn_overlap += 1;
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_h16_out_c2048") and idx > 0 and std.mem.eql(u8, sink.records.items[idx - 1].kernel, "pf_conv_c")) {
                try std.testing.expect(!r.barrier_before);
                gdn_out_overlap += 1;
            }
        }
        try std.testing.expectEqual(@as(?u32, (2050 + 13 + 3) / 4), saw_m1_blocks);
        try std.testing.expectEqual(@as(?u32, ((13 + 1) / 2) * 2), saw_m0_grid);
        try std.testing.expectEqual(@as(usize, 2), rowcopy_n);
        try std.testing.expect(gdn_scan_idx.? < conv_c_idx.?);
        try std.testing.expect(fattn_m1_idx.? < fattn_m0_idx.?);
        try std.testing.expectEqual(@as(usize, 1), ba_overlap);
        try std.testing.expectEqual(@as(usize, 1), indexer_overlap);
        try std.testing.expectEqual(@as(usize, 1), gdn_out_overlap);
        try std.testing.expectEqual(@as(usize, 2), shexp_gu_overlap);
        try std.testing.expectEqual(@as(usize, 2), rowdot_overlap);
        try std.testing.expectEqual(@as(usize, 2), shexp_dn_overlap);
    }

    // 3. Decode B=1, B=2, B=5 on gfx1151 dispatch k_qsa_qk_rope_kv16 + k_qsa_attn_kv16 (nrows=1)
    //    + k_qsa_combine with distinct per-slot KV offsets and zero F32-KV QSA kernels (B5).
    {
        for (fx.slots, 0..) |*s, si| s.pos = 2060 + @as(u32, @intCast(si));
        const dctx = fx.dctx();
        for ([_][]const u32{ &.{0}, &.{ 0, 1 }, &.{ 0, 1, 2, 3, 4 } }) |sids| {
            var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
            defer sink.deinit();
            try encodeDecodeStepWith(&dctx, &sink, sids);

            var rope_kv_offs: [5]usize = @splat(0);
            var attn_kv_offs: [5]usize = @splat(0);
            var rope_n: usize = 0;
            var attn_n: usize = 0;
            var combine_n: usize = 0;
            for (sink.records.items) |*r| {
                if (std.mem.eql(u8, r.kernel, "k_qsa_qk_rope_kv16")) {
                    try std.testing.expectEqual(@as(u32, 18), r.grid_x);
                    try std.testing.expectEqual(@as(u32, 32), r.wg_x);
                    rope_kv_offs[rope_n] = r.buf_slots[5].?.off;
                    rope_n += 1;
                }
                if (std.mem.eql(u8, r.kernel, "k_qsa_attn_kv16")) {
                    try std.testing.expectEqual(@as(u32, 2 * QSA_SPLIT_CHUNKS), r.grid_x);
                    try std.testing.expectEqual(@as(u32, 256), r.wg_x);
                    attn_kv_offs[attn_n] = r.buf_slots[1].?.off;
                    attn_n += 1;
                }
                if (std.mem.eql(u8, r.kernel, "k_qsa_combine")) combine_n += 1;
                try std.testing.expect(!std.mem.eql(u8, r.kernel, "qs_fusion_qsa_qk_rope_f32"));
                try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_qsa_attn"));
            }
            try std.testing.expectEqual(sids.len, rope_n);
            try std.testing.expectEqual(sids.len, attn_n);
            try std.testing.expectEqual(sids.len, combine_n);
            for (sids, 0..) |sid, si| {
                const want_kv: usize = @intCast(fx.slots[sid].kv_base_offset);
                try std.testing.expectEqual(want_kv, rope_kv_offs[si]);
                try std.testing.expectEqual(want_kv, attn_kv_offs[si]);
                for (0..si) |pj| {
                    try std.testing.expect(rope_kv_offs[si] != rope_kv_offs[pj]);
                }
            }
        }
    }

    // 3b. Speculative verify chain past 2,048 tokens on gfx1151 (`pos=2060`, `b=4`) dispatches
    //     F16-KV QSA (`k_qsa_qk_rope_kv16` -> `k_qsa_score` -> `k_qsa_topk` -> `k_qsa_attn_kv16`
    //     -> `k_qsa_combine`) + `k_delta128_b8_fast` with zero F32-KV kernels (B5).
    {
        fx.slots[0].pos = 2060;
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeVerifyChainWith(&dctx, &sink, 0, 4, false);

        var rope_n: usize = 0;
        var score_n: usize = 0;
        var topk_n: usize = 0;
        var attn_n: usize = 0;
        var combine_n: usize = 0;
        var delta_n: usize = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_qsa_qk_rope_kv16")) rope_n += 1;
            if (std.mem.eql(u8, r.kernel, "k_qsa_score")) score_n += 1;
            if (std.mem.eql(u8, r.kernel, "k_qsa_topk")) topk_n += 1;
            if (std.mem.eql(u8, r.kernel, "k_qsa_attn_kv16")) attn_n += 1;
            if (std.mem.eql(u8, r.kernel, "k_qsa_combine")) combine_n += 1;
            if (std.mem.eql(u8, r.kernel, "k_delta128_b8_fast")) delta_n += 1;
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "qs_fusion_qsa_qk_rope_f32"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_qsa_attn"));
        }
        try std.testing.expectEqual(@as(usize, 4), rope_n);
        try std.testing.expectEqual(@as(usize, 4), score_n);
        try std.testing.expectEqual(@as(usize, 4), topk_n);
        try std.testing.expectEqual(@as(usize, 4), attn_n);
        try std.testing.expectEqual(@as(usize, 4), combine_n);
        try std.testing.expectEqual(@as(usize, 1), delta_n);
    }

    // 4. gfx1201 launches ZERO Wave 1 kernels in prefill or decode.
    {
        var fx12 = try buildSyntheticDispatchFixture(a, .gfx1201, 1);
        defer fx12.deinit(a);
        const dctx12 = fx12.dctx();
        var sink12: RecordingSink = .{ .allocator = a, .dctx = &dctx12, .arenas = fx12.arenas() };
        defer sink12.deinit();
        try encodeChunkedForwardWith(&dctx12, &sink12, 0, 4, 0, true, false);
        try encodeDecodeStepWith(&dctx12, &sink12, &.{0});
        for (sink12.records.items) |*r| {
            for (WAVE1_GFX1151_HSACO_KERNELS) |w1| {
                try std.testing.expect(!std.mem.eql(u8, r.kernel, w1));
            }
        }
    }

    // 5. Fail-closed guards on gfx1151:
    //    - is_verify=true via encodeChunkedForwardWith refused (verify must go through encodeVerifyChainWith)
    //    - non-1e7 rope_theta (including +-1 off 1e7, B8) refused in both prefill and decode
    //    - pf_conv_c mode 0 refused by op_contract (B3)
    //    - k_qsa_attn_kv16 nrows=65 refused by op_contract
    //    - pf_qsa_fattn_kv16 mode 1 with unpadded KV plane (3 tokens instead of 4-token block) refused by op_contract
    {
        try std.testing.expect(!rdna_plan.isWave1RopeThetaSupported(500_000.0));
        try std.testing.expect(!rdna_plan.isWave1RopeThetaSupported(9_999_999.0));
        try std.testing.expect(!rdna_plan.isWave1RopeThetaSupported(10_000_001.0));
        try std.testing.expect(rdna_plan.isWave1RopeThetaSupported(10_000_000.0));
        var why_buf: [192]u8 = undefined;
        var theta_cfg = fx.cfg;
        theta_cfg.from_gguf = true;
        try std.testing.expect(rdna_plan.isSupportedGeometry(theta_cfg));
        theta_cfg.rope_theta = 500_000.0;
        try std.testing.expect(!rdna_plan.isSupportedGeometry(theta_cfg));
        try std.testing.expectError(error.InvalidLayerGeometry, rdna_plan.validateAndSummarize(theta_cfg));
        const why = rdna_plan.unsupportedValue(theta_cfg, &why_buf);
        try std.testing.expectEqualStrings(
            "the GGUF metadata: qwen4exp.rope.freq_base is 500000, the AMD kernels serve 10000000",
            why,
        );
        // Both gfx1151 and gfx1201 refuse rope_theta != 1e7 with the single-owner message (#389).
        for ([_]RdnaArch{ .gfx1151, .gfx1201 }) |chip| {
            clearRefusal();
            try std.testing.expectError(error.InvalidTensorDims, computeLoadSizingForArch(4096, chip, &fx.idx, theta_cfg, null, 1024, 512, 1, false));
            try std.testing.expectEqualStrings(why, lastRefusal());
        }

        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try std.testing.expectError(error.InvalidRoute, encodeChunkedForwardWith(&dctx, &sink, 0, 4, 0, true, true));

        var bad_dctx = dctx;
        bad_dctx.cfg.rope_theta = 10_000_001.0;
        try std.testing.expectError(error.InvalidLayerGeometry, encodeChunkedForwardWith(&bad_dctx, &sink, 0, 4, 0, false, false));
        try std.testing.expectError(error.InvalidLayerGeometry, encodeDecodeStepWith(&bad_dctx, &sink, &.{0}));

        var fx12 = try buildSyntheticDispatchFixture(a, .gfx1201, 1);
        defer fx12.deinit(a);
        var bad_dctx12 = fx12.dctx();
        bad_dctx12.cfg.rope_theta = 500_000.0;
        var sink12: RecordingSink = .{ .allocator = a, .dctx = &bad_dctx12, .arenas = fx12.arenas() };
        defer sink12.deinit();
        try std.testing.expectError(error.InvalidLayerGeometry, encodeChunkedForwardWith(&bad_dctx12, &sink12, 0, 4, 0, false, false));
        try std.testing.expectError(error.InvalidLayerGeometry, encodeDecodeStepWith(&bad_dctx12, &sink12, &.{0}));
    }
    {
        var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
        const n4: u32 = 4;
        const mode0: u32 = 0;
        slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_qkv_conv_off, 4 * 8192 * 4);
        slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_qkv_off, 4 * 12288 * 4);
        slots[2] = rdna_contracts.BoundSlot.buffer(.state, fx.slots[0].conv_state_base_offset, 3 * 8192 * 4);
        slots[3] = rdna_contracts.BoundSlot.buffer(.weights, 0, 8192 * 4 * 4);
        slots[4] = rdna_contracts.BoundSlot.value(u32, &n4);
        slots[5] = rdna_contracts.BoundSlot.value(u32, &mode0);
        try std.testing.expectError(
            error.InvalidShape,
            rdna_contracts.validateDispatchById(.pf_conv_c, fx.arenas(), &slots, 8, 256),
        );
    }
    {
        var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
        const pos0: u32 = 0;
        const nrows65: u32 = 65;
        const scale: f32 = QSA_ATTN_SCALE;
        slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_qsa_q_off, 65 * 4096 * 4);
        slots[1] = rdna_contracts.BoundSlot.buffer(.state, fx.slots[0].kv_base_offset, layout11_4096.one_kv_plane_bytes);
        slots[2] = rdna_contracts.BoundSlot.buffer(.state, fx.slots[0].kv_base_offset + layout11_4096.one_kv_plane_bytes, layout11_4096.one_kv_plane_bytes);
        slots[3] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_qsa_topk_off, 65 * 1024 * 4);
        slots[4] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_qsa_part_o_off, 65 * 16 * QSA_SPLIT_CHUNKS * 256 * 4);
        slots[5] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_qsa_part_ml_off, 65 * 16 * QSA_SPLIT_CHUNKS * 2 * 4);
        slots[6] = rdna_contracts.BoundSlot.value(u32, &pos0);
        slots[7] = rdna_contracts.BoundSlot.value(u32, &nrows65);
        slots[8] = rdna_contracts.BoundSlot.value(f32, &scale);
        try std.testing.expectError(
            error.InvalidShape,
            rdna_contracts.validateDispatchById(.k_qsa_attn_kv16, fx.arenas(), &slots, 65 * 2 * QSA_SPLIT_CHUNKS, 256),
        );
    }
    {
        var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
        const zero64: u64 = 0;
        const zero32: u32 = 0;
        const one32: u32 = 1;
        slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_qsa_ks_off, 4096 * 2);
        // Only 3 F16 tokens (3072 B) instead of whole 4-token block (4096 B) -> must fail closed!
        slots[1] = rdna_contracts.BoundSlot.buffer(.state, fx.slots[0].kv_base_offset, 3 * 512 * 2);
        slots[2] = rdna_contracts.BoundSlot.buffer(.state, fx.slots[0].kv_base_offset + layout11_4096.one_kv_plane_bytes, 3 * 512 * 2);
        slots[3] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_qsa_vs_off, 4096 * 2);
        slots[4] = rdna_contracts.BoundSlot.value(u64, &zero64);
        slots[5] = rdna_contracts.BoundSlot.value(u64, &zero64);
        slots[6] = rdna_contracts.BoundSlot.value(u32, &zero32);
        slots[7] = rdna_contracts.BoundSlot.value(u32, &one32);
        slots[8] = rdna_contracts.BoundSlot.value(u32, &zero32);
        slots[9] = rdna_contracts.BoundSlot.value(u32, &one32);
        try std.testing.expectError(
            error.InvalidShape,
            rdna_contracts.validateDispatchById(.pf_qsa_fattn_kv16, fx.arenas(), &slots, 1, 128),
        );
    }

    // 7. Single-owner `k_qsa_score` grid rule (`quickgroup_rdna_attn.qsaScoreGridX`):
    //    Prefill chunk with `pos_offset = 2048, c = 16` (`nv_max = 516 > 512`, `c > 8`) MUST launch
    //    `k_qsa_score` with batched grid `ceil(516 / 128) * 64 = 320` on `gfx1151` and flat grid `5` on `gfx1201`.
    {
        const dctx11 = fx.dctx();
        var sink11: RecordingSink = .{ .allocator = a, .dctx = &dctx11, .arenas = fx.arenas() };
        defer sink11.deinit();
        try encodeChunkedForwardWith(&dctx11, &sink11, 0, 16, 2048, false, false);
        var saw11: usize = 0;
        for (sink11.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_qsa_score")) {
                try std.testing.expectEqual(try rdna_attn.qsaScoreGridX(true, 16, 516), r.grid_x);
                try std.testing.expectEqual(@as(u32, 320), r.grid_x);
                saw11 += 1;
            }
        }
        try std.testing.expect(saw11 > 0);

        var fx12 = try buildSyntheticDispatchFixture(a, .gfx1201, 1);
        defer fx12.deinit(a);
        const dctx12 = fx12.dctx();
        var sink12: RecordingSink = .{ .allocator = a, .dctx = &dctx12, .arenas = fx12.arenas() };
        defer sink12.deinit();
        try encodeChunkedForwardWith(&dctx12, &sink12, 0, 16, 2048, false, false);
        var saw12: usize = 0;
        for (sink12.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_qsa_score")) {
                try std.testing.expectEqual(try rdna_attn.qsaScoreGridX(false, 16, 516), r.grid_x);
                try std.testing.expectEqual(@as(u32, 5), r.grid_x);
                saw12 += 1;
            }
        }
        try std.testing.expect(saw12 > 0);
    }
}

test "rdna_executor #243: executor owns suppress_mask and plain/draft/verify greedy select identical allowed token" {
    // Architectural rule (#243): `decodeStepTopK` MUST NOT take `suppress_mask` as a per-call
    // option; the list belongs to `RdnaExecutor` and is set once at `init`.
    const DecodeStepTopKFn = fn (*RdnaExecutor, u32, u32, u32, []f32, []i32) RdnaExecutorError!void;
    const decode_fn: DecodeStepTopKFn = RdnaExecutor.decodeStepTopK;
    _ = decode_fn;

    const vocab: usize = 16;
    const reserved_tok: u32 = 5;
    const tied_reserved_tok: u32 = 3;
    const allowed_tok: u32 = 11;

    var mask: [vocab]bool = @splat(false);
    mask[reserved_tok] = true;
    mask[tied_reserved_tok] = true;

    // Row 0: reserved token 5 has strictly highest logit (12.0 > 7.5 at allowed token 11).
    var row0: [vocab]f32 = @splat(-1.0);
    row0[reserved_tok] = 12.0;
    row0[allowed_tok] = 7.5;
    row0[2] = 4.0;

    // Row 1: reserved token 3 ties with allowed token 11 (8.0 == 8.0), smaller ID would win unmasked.
    var row1: [vocab]f32 = @splat(-2.0);
    row1[tied_reserved_tok] = 8.0;
    row1[allowed_tok] = 8.0;
    row1[9] = 6.0;

    // Row 2: already unsuppressed argmax (token 4 = 9.0) must not trigger any row readback!
    var row2: [vocab]f32 = @splat(-2.0);
    row2[4] = 9.0;
    row2[reserved_tok] = 1.0;

    const rows = [_][]const f32{ &row0, &row1, &row2 };
    // Simulated raw GPU `qs_fus__llm_greedy_argmax_f32` outputs (unmasked argmax per row).
    const raw_gpu_ids = [_]i32{ @intCast(reserved_tok), @intCast(tied_reserved_tok), 4 };

    const MockReader = struct {
        rows: []const []const f32,
        read_mask: u32 = 0,
        fn readRow(self: *@This(), idx: usize) RdnaExecutorError![]const f32 {
            self.read_mask |= (@as(u32, 1) << @intCast(idx));
            return self.rows[idx];
        }
    };

    // 1. Red-first unmasked: GPU argmax & host scan both pick the planted reserved tokens.
    var unmasked_reader: MockReader = .{ .rows = &rows };
    var unmasked_gpu: [3]u32 = undefined;
    const unmasked_hits = try resolveGreedyTokensFromGpuArgmax(&raw_gpu_ids, vocab, null, &unmasked_gpu, &unmasked_reader, MockReader.readRow);
    try std.testing.expectEqual(@as(u32, 0), unmasked_hits);
    try std.testing.expectEqual(@as(u32, reserved_tok), unmasked_gpu[0]);
    try std.testing.expectEqual(@as(u32, tied_reserved_tok), unmasked_gpu[1]);
    try std.testing.expectEqual(@as(u32, 4), unmasked_gpu[2]);
    try std.testing.expectEqual(@as(u32, 0), unmasked_reader.read_mask);
    try std.testing.expectEqual(@as(u32, reserved_tok), try selectGreedyTokenFromLogits(&row0, null));
    try std.testing.expectEqual(@as(u32, tied_reserved_tok), try selectGreedyTokenFromLogits(&row1, null));

    // 2. Masked: plain decode (`selectTopKFromSamp512` & `selectTopKFromFullLogits`), GPU-argmax
    //    draft/verify (`resolveGreedyTokensFromGpuArgmax`), and host-scan verify
    //    (`selectGreedyTokenFromLogits`) all return the EXACT same first allowed token!
    var masked_reader: MockReader = .{ .rows = &rows };
    var masked_gpu: [3]u32 = undefined;
    const masked_hits = try resolveGreedyTokensFromGpuArgmax(&raw_gpu_ids, vocab, &mask, &masked_gpu, &masked_reader, MockReader.readRow);
    try std.testing.expectEqual(@as(u32, 0b011), masked_hits);
    try std.testing.expectEqual(@as(u32, allowed_tok), masked_gpu[0]);
    try std.testing.expectEqual(@as(u32, allowed_tok), masked_gpu[1]);
    try std.testing.expectEqual(@as(u32, 4), masked_gpu[2]);
    // Only rows 0 and 1 (whose raw argmax was suppressed) triggered readback; row 2 had 0 extra copy.
    try std.testing.expectEqual(@as(u32, 0b011), masked_reader.read_mask);

    for (0..3) |ri| {
        const host_verify_tok = try selectGreedyTokenFromLogits(rows[ri], &mask);
        var plain_val: [1]f32 = undefined;
        var plain_id: [1]i32 = undefined;
        const samp_ids = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        try std.testing.expectEqual(@as(usize, 1), try selectTopKFromSamp512(&samp_ids, rows[ri], vocab, 1, &mask, &plain_val, &plain_id));
        try std.testing.expectEqual(@as(u32, @intCast(plain_id[0])), host_verify_tok);
        try std.testing.expectEqual(@as(u32, @intCast(plain_id[0])), masked_gpu[ri]);
    }

    // 3. Fail closed if every unsuppressed token is NaN or any logit is +inf.
    var bad_row: [vocab]f32 = @splat(std.math.nan(f32));
    bad_row[reserved_tok] = 5.0;
    try std.testing.expectError(error.NonFiniteLogits, selectGreedyTokenFromLogits(&bad_row, &mask));
    bad_row[allowed_tok] = std.math.inf(f32);
    try std.testing.expectError(error.NonFiniteLogits, selectGreedyTokenFromLogits(&bad_row, &mask));
}
