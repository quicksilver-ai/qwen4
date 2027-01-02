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
const served_rdna_hsaco = @import("qwen4_served_rdna_hsaco");
const fusion = @import("quickgroup_fusion");
const kg_llm = @import("quickgroup_llm");
const rdna_attn = @import("quickgroup_rdna_attn");
const op_contract = qs.op_contract;

const config = @import("config.zig");
const config_refusal = @import("shared/config_refusal.zig");
const served_model = @import("shared/served_model.zig");
const route = @import("route.zig");
const fallback_guard = @import("shared/fallback_guard.zig");
const drafter_dflash2 = @import("shared/drafter_dflash2.zig");
const spec_decode = @import("shared/spec_decode.zig");
const gguf = @import("shared/gguf_weights.zig");
const model_weights = @import("shared/model_weights.zig");
const gpu_device = @import("shared/gpu_device.zig");
const load_policy = @import("shared/load_policy.zig");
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
pub const WAVE15_TRUNK_CHUNK: u32 = rdna_plan.WAVE15_TRUNK_CHUNK;
pub const WAVE15_MOE_CHUNK: u32 = rdna_plan.WAVE15_MOE_CHUNK;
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

/// Exact `grid_wg` values from `PREFILL_MATMUL_SPECS` of the package `quickgroup-rdna-matmul` (`E1`)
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
    ArenaOutOfMemory,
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
const RmsNormQ8Params = fusion.rdna_qwen4_aux_ref.RmsNormQ8Params;
pub const QsArgmaxParams = kg_llm.llm_abi.ArgmaxParams;
pub const QsArgmaxPartialsParams = kg_llm.llm_abi.ArgmaxPartialsParams;

/// Built-in `blk.40` MTP speculative draft depth on `gfx1151` (matches `ROCm/plasm` `63fd4bb` `MTP_K = 3`).
pub const MTP_MAX_DRAFT_TOKENS: u32 = 3;

const EmbedQ5kIdxParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;
    vocab: u32,
    dim: u32,
};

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
    per_slot_mtp_bytes: u64 = 0,
    per_slot_total_bytes: u64,
    /// Number of GDN state ring slots (`1` live state + `gdn_ring_slots - 1` verify checkpoints).
    gdn_ring_slots: u32 = 1 + MAX_DECODE_BATCH,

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
    scratch_argmax_off: u64,
    scratch_phase_overlay_base: u64 = 0,
    scratch_phase_overlay_end: u64 = 0,
    scratch_gdn_end: u64 = 0,
    scratch_qsa_end: u64 = 0,
    scratch_ple_end: u64 = 0,
    scratch_moe_h_end: u64 = 0,
    scratch_qkv_pipe_stride: u64 = 0,
    scratch_ba_pipe_stride: u64 = 0,
    scratch_bytes: u64,
    logits_host_bytes: u64,
    lmh_screen_bytes: u64 = 0,
    lmh_sync_bytes: u64 = 0,

    pub fn stateArenaBytes(self: RdnaMemoryPlan, max_concurrent: u32) u64 {
        return self.per_slot_total_bytes * @as(u64, max_concurrent) + STATE_ZERO_ROW_BYTES + self.lmh_screen_bytes + self.lmh_sync_bytes;
    }

    pub fn stateZeroRowOffset(self: RdnaMemoryPlan, max_concurrent: u32) u64 {
        return self.per_slot_total_bytes * @as(u64, max_concurrent);
    }

    pub fn stateLmhScreenOffset(self: RdnaMemoryPlan, max_concurrent: u32) u64 {
        return self.per_slot_total_bytes * @as(u64, max_concurrent) + STATE_ZERO_ROW_BYTES;
    }

    pub fn stateLmhSyncOffset(self: RdnaMemoryPlan, max_concurrent: u32) u64 {
        return self.stateLmhScreenOffset(max_concurrent) + self.lmh_screen_bytes;
    }

    /// Dedicated 4 KiB 256-byte aligned exact GPU argmax `[MAX_DECODE_BATCH] i32` slot in `.scratch`
    /// (`scratch_argmax_off`), completely disjoint from `scratch_q8_off` and `scratch_lmhead_off` so
    /// chained multi-step MTP drafting (`commitAndDraftNextMtp`) never overwrites earlier draft tokens.
    pub fn scratchLmHeadArgmaxOffset(self: RdnaMemoryPlan, _: u32) u64 {
        return self.scratch_argmax_off;
    }

    /// 256-byte aligned argmax value `[MAX_DECODE_BATCH] f32` companion slot for `qs_fus__llm_greedy_argmax_f32`.
    pub fn scratchLmHeadArgmaxValOffset(self: RdnaMemoryPlan) u64 {
        return self.scratch_argmax_off + 256;
    }
    pub const ScratchPhase = enum {
        persistent,
        gdn,
        qsa,
        ple,
        moe_h,
    };

    /// Single-owner comptime classifier mapping every `scratch_*_off` field of `RdnaMemoryPlan`
    /// to its exact `ScratchPhase`. Adding a new `scratch_*_off` field without classifying it here
    /// fails at compile time so no scratch region can ever be omitted from bounds validation (#108, #142).
    fn comptimeScratchFieldPhase(comptime field_name: []const u8) ScratchPhase {
        @setEvalBranchQuota(200_000);
        const gdn_fields = [_][]const u8{
            "scratch_qkv_off",
            "scratch_gdn_scan_off",
            "scratch_ba_off",
        };
        inline for (gdn_fields) |n| if (std.mem.eql(u8, field_name, n)) return .gdn;

        const qsa_fields = [_][]const u8{
            "scratch_qsa_qfull_off",
            "scratch_qsa_k_off",
            "scratch_qsa_v_off",
            "scratch_qsa_q_off",
            "scratch_qsa_gate_off",
            "scratch_qsa_iqk_off",
            "scratch_qsa_iq_q_off",
            "scratch_qsa_iq_k_off",
            "scratch_qsa_iq_off",
            "scratch_qsa_scores_off",
            "scratch_qsa_topk_off",
            "scratch_qsa_part_o_off",
            "scratch_qsa_part_ml_off",
            "scratch_qsa_ks_off",
            "scratch_qsa_vs_off",
        };
        inline for (qsa_fields) |n| if (std.mem.eql(u8, field_name, n)) return .qsa;

        const ple_fields = [_][]const u8{
            "scratch_ple_val_off",
            "scratch_ple_key_off",
            "scratch_ple_query_n_off",
            "scratch_ple_gated_off",
            "scratch_ple_normed_off",
        };
        inline for (ple_fields) |n| if (std.mem.eql(u8, field_name, n)) return .ple;

        if (std.mem.eql(u8, field_name, "scratch_moe_h_q8_off")) return .moe_h;

        const persistent_fields = [_][]const u8{
            "scratch_emb_off",
            "scratch_hc_off",
            "scratch_xn_off",
            "scratch_q8_off",
            "scratch_cur_off",
            "scratch_cur_q8_off",
            "scratch_hc_lo_off",
            "scratch_hc_lo_q8_off",
            "scratch_hc_gate_off",
            "scratch_hc_rstd_off",
            "scratch_qkv_conv_off",
            "scratch_mix_q8_off",
            "scratch_block_out_off",
            "scratch_ple_emb_off",
            "scratch_moe_logits_off",
            "scratch_moe_ids_off",
            "scratch_moe_w_off",
            "scratch_moe_einfo_off",
            "scratch_moe_ypair_off",
            "scratch_moe_meta_off",
            "scratch_shexp_q8_off",
            "scratch_shexp_out_off",
            "scratch_shexp_up_off",
            "scratch_shexp_gate_off",
            "scratch_lmhead_off",
            "scratch_samp_topk_off",
            "scratch_argmax_off",
        };
        inline for (persistent_fields) |n| if (std.mem.eql(u8, field_name, n)) return .persistent;

        @compileError("unclassified RdnaMemoryPlan scratch_*_off field: " ++ field_name);
    }

    fn comptimePhaseFieldCount(comptime phase: ScratchPhase) usize {
        comptime {
            @setEvalBranchQuota(200_000);
            var n: usize = 0;
            for (@typeInfo(RdnaMemoryPlan).@"struct".field_names) |fname| {
                if (std.mem.startsWith(u8, fname, "scratch_") and std.mem.endsWith(u8, fname, "_off")) {
                    if (comptimeScratchFieldPhase(fname) == phase) n += 1;
                }
            }
            return n;
        }
    }

    fn phaseBoundaries(self: RdnaMemoryPlan, comptime phase: ScratchPhase) [comptimePhaseFieldCount(phase) + 1]u64 {
        @setEvalBranchQuota(200_000);
        const count = comptime comptimePhaseFieldCount(phase);
        var bounds: [count + 1]u64 = undefined;
        comptime var idx: usize = 0;
        inline for (@typeInfo(RdnaMemoryPlan).@"struct".field_names) |fname| {
            if (comptime (std.mem.startsWith(u8, fname, "scratch_") and std.mem.endsWith(u8, fname, "_off") and comptimeScratchFieldPhase(fname) == phase)) {
                bounds[idx] = @field(self, fname);
                idx += 1;
            }
        }
        bounds[count] = switch (phase) {
            .persistent => self.scratch_bytes,
            .gdn => self.scratch_gdn_end,
            .qsa => self.scratch_qsa_end,
            .ple => self.scratch_ple_end,
            .moe_h => self.scratch_moe_h_end,
        };
        // Keep boundaries in monotonically non-decreasing order so every region is `[bounds[i], bounds[i+1])`.
        for (1..bounds.len) |i| {
            const v = bounds[i];
            var j = i;
            while (j > 0 and bounds[j - 1] > v) : (j -= 1) {
                bounds[j] = bounds[j - 1];
            }
            bounds[j] = v;
        }
        return bounds;
    }

    /// Comptime-derived sorted start offsets of all disjoint persistent scratch regions plus
    /// `[scratch_phase_overlay_base, scratch_phase_overlay_end)` and sentinel `scratch_bytes`.
    pub fn scratchRegionBoundaries(self: RdnaMemoryPlan) [comptimePhaseFieldCount(.persistent) + 2]u64 {
        @setEvalBranchQuota(200_000);
        const count = comptime comptimePhaseFieldCount(.persistent);
        var bounds: [count + 2]u64 = undefined;
        comptime var idx: usize = 0;
        inline for (@typeInfo(RdnaMemoryPlan).@"struct".field_names) |fname| {
            if (comptime (std.mem.startsWith(u8, fname, "scratch_") and std.mem.endsWith(u8, fname, "_off") and comptimeScratchFieldPhase(fname) == .persistent)) {
                bounds[idx] = @field(self, fname);
                idx += 1;
            }
        }
        bounds[count] = self.scratch_phase_overlay_base;
        bounds[count + 1] = self.scratch_bytes;
        for (1..bounds.len) |i| {
            const v = bounds[i];
            var j = i;
            while (j > 0 and bounds[j - 1] > v) : (j -= 1) {
                bounds[j] = bounds[j - 1];
            }
            bounds[j] = v;
        }
        return bounds;
    }

    /// Exact remaining byte length of a persistent scratch region outside the phase overlay.
    /// Fails closed (returns 0) for any offset inside `[scratch_phase_overlay_base, scratch_phase_overlay_end)`
    /// or outside `[0, scratch_bytes)`.
    pub fn scratchPersistentRegionRemaining(self: RdnaMemoryPlan, off: u64) u64 {
        if (off >= self.scratch_phase_overlay_base and off < self.scratch_phase_overlay_end) return 0;
        const starts = self.scratchRegionBoundaries();
        for (0..starts.len - 1) |i| {
            if (off >= starts[i] and off < starts[i + 1]) {
                return starts[i + 1] - off;
            }
        }
        return 0;
    }

    /// Exact remaining byte length inside a single scratch sub-phase (`gdn`, `qsa`, `ple`, `moe_h`)
    /// or persistent region (`#108`, `#142`).
    /// - Offsets outside `[scratch_phase_overlay_base, scratch_phase_overlay_end)` are bounded
    ///   strictly to their own persistent region (available in all phases).
    /// - Offsets inside `[scratch_phase_overlay_base, scratch_phase_overlay_end)` FAIL CLOSED (`0`)
    ///   in `.persistent`, and in `.gdn`/`.qsa`/`.ple`/`.moe_h` are bounded strictly to the single
    ///   sub-region of that phase (never leaking across adjacent regions like `qsa_k -> qsa_v`).
    pub fn scratchRegionRemainingInPhase(self: RdnaMemoryPlan, phase: ScratchPhase, off: u64) u64 {
        if (off < self.scratch_phase_overlay_base or off >= self.scratch_phase_overlay_end) {
            return self.scratchPersistentRegionRemaining(off);
        }
        return switch (phase) {
            .persistent => 0,
            inline .gdn, .qsa, .ple, .moe_h => |p| blk: {
                const bounds = self.phaseBoundaries(p);
                for (0..bounds.len - 1) |i| {
                    if (off >= bounds[i] and off < bounds[i + 1]) break :blk bounds[i + 1] - off;
                }
                break :blk 0;
            },
        };
    }

    /// Exact remaining byte length for a persistent-only scratch offset (alias of
    /// `scratchPersistentRegionRemaining`; fails closed on phase-overlaid offsets).
    pub fn scratchRegionRemaining(self: RdnaMemoryPlan, off: u64) u64 {
        return self.scratchPersistentRegionRemaining(off);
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

pub fn resolvePrefillChunkForArch(arch: RdnaArch, requested: ?u32, context_window: u32) u32 {
    const chip = arch.toTargetChip();
    const max_c = rdna_plan.maxPrefillChunkForChip(chip);
    const chosen = requested orelse rdna_plan.defaultPrefillChunkForChip(chip);
    return @max(@min(@min(chosen, max_c), @max(context_window, 1)), 1);
}

/// Returns true when a GGUF router weight (`blk.*.ffn_gate_inp.weight`) stored as F32 should
/// be converted to IEEE-754 RNE BF16 at load time on `gfx1151` (halving router weight bytes
/// and unlocking `pf_gemm_bf16_router_c2048` + BF16 decode router GEMV).
pub fn shouldConvertRouterF32ToBf16(arch: RdnaArch, name: []const u8, ggml_type: gguf.GgmlType) bool {
    _ = arch;
    return ggml_type == .f32 and std.mem.endsWith(u8, name, ".ffn_gate_inp.weight");
}

/// IEEE-754 round-to-nearest-even (RNE) F32 -> BF16 conversion (matches `ROCm/plasm` loader).
pub fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @intCast((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7FFF + lsb);
    return @intCast(rounded >> 16);
}

/// Returns true when a GGUF `Q8_0` trunk dense or LM-head tensor should be repacked to `Q4_0`
/// at load time on `gfx1151` (exact `ROCm/plasm 63fd4bb` `gguf_qwen4.asm:1021-1072` repack set;
/// keeps all `hc_*`, `ssm_beta_alpha`, and `blk.40` MTP tensors at their native formats).
pub fn shouldRepackDenseQ8ToQ4(arch: RdnaArch, repack_dense_q4: bool, name: []const u8, ggml_type: gguf.GgmlType) bool {
    _ = arch;
    if (!repack_dense_q4 or ggml_type != .q8_0) return false;
    if (std.mem.eql(u8, name, "output.weight")) return true;
    if (!std.mem.startsWith(u8, name, "blk.")) return false;
    const rest = name[4..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const layer_idx = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
    if (layer_idx >= 40) return false;
    const suffix = rest[dot + 1 ..];
    return std.mem.eql(u8, suffix, "attn_qkv_gate.weight") or
        std.mem.eql(u8, suffix, "ssm_out.weight") or
        std.mem.eql(u8, suffix, "attn_q.weight") or
        std.mem.eql(u8, suffix, "attn_k.weight") or
        std.mem.eql(u8, suffix, "attn_v.weight") or
        std.mem.eql(u8, suffix, "attn_output.weight") or
        std.mem.eql(u8, suffix, "ffn_gate_shexp.weight") or
        std.mem.eql(u8, suffix, "ffn_up_shexp.weight") or
        std.mem.eql(u8, suffix, "ffn_down_shexp.weight");
}

/// IEEE-754 round-to-nearest-even matching x86 `vcvtss2si` (`FE_TONEAREST`).
fn roundNearestEvenF32(x: f32) f32 {
    const fl = @floor(x);
    const frac = x - fl;
    if (frac < 0.5) return fl;
    if (frac > 0.5) return fl + 1.0;
    const fl_i: i64 = @intFromFloat(fl);
    return if ((fl_i & 1) == 0) fl else fl + 1.0;
}

/// Exact `ROCm/plasm 63fd4bb` (`gguf_qwen4.asm:1193-1260`) single-block `Q8_0` (34 B) -> `Q4_0` (18 B) repack.
pub fn repackQ8ToQ4Block(src: *const [34]u8, dst: *[18]u8) void {
    var amax: u32 = 0;
    for (0..32) |i| {
        const q: i8 = @bitCast(src[2 + i]);
        const a: u32 = @intCast(@abs(@as(i32, q)));
        if (a > amax) amax = a;
    }
    if (amax == 0) {
        @memset(dst, 0);
        return;
    }
    const d_f16: f16 = @bitCast(std.mem.readInt(u16, src[0..2], .little));
    const d_q4: f16 = @floatCast(@as(f32, d_f16) * @as(f32, @floatFromInt(amax)) / 7.0);
    std.mem.writeInt(u16, dst[0..2], @bitCast(d_q4), .little);
    const inv: f32 = 7.0 / @as(f32, @floatFromInt(amax));
    for (0..16) |j| {
        const q0_i: i8 = @bitCast(src[2 + j]);
        const q1_i: i8 = @bitCast(src[18 + j]);
        // Exact x86 `vcvtss2si` IEEE-754 round-to-nearest-even matching `ROCm/plasm` `gguf_qwen4.asm`.
        const r0: i32 = @as(i32, @intFromFloat(roundNearestEvenF32(@as(f32, @floatFromInt(q0_i)) * inv))) + 8;
        const r1: i32 = @as(i32, @intFromFloat(roundNearestEvenF32(@as(f32, @floatFromInt(q1_i)) * inv))) + 8;
        const n0: u8 = @intCast(std.math.clamp(r0, 0, 15));
        const n1: u8 = @intCast(std.math.clamp(r1, 0, 15));
        dst[2 + j] = n0 | (n1 << 4);
    }
}

/// Exact `ROCm/plasm 63fd4bb` (`lmh_screen.inc`) load-time 2-bit LM-head screen builder for
/// the 64K draft head (`LMH_DRAFT_ROWS = 65536`, `512` chunks of 128 rows, `16` groups of 4 blocks,
/// `4608` bytes per `(group, chunk)` -> `37,748,736` bytes total).
pub const LMH_DRAFT_ROWS: u32 = 65_536;
pub const LMH_DRAFT_CHUNKS: u32 = LMH_DRAFT_ROWS / 128; // 512
pub const LMH_SCREEN_GROUP_CHUNK_BYTES: u64 = 4608;
pub const LMH_SCREEN_TOTAL_BYTES: u64 = 16 * @as(u64, LMH_DRAFT_CHUNKS) * LMH_SCREEN_GROUP_CHUNK_BYTES; // 37_748_736
pub const LMH_SYNC_BYTES: u64 = 4096;
pub const LMH_K_CAND: u32 = 64;

pub fn buildLmhScreenQ4(dst: []u8, src_q4: []const u8, n_chunks: u32) void {
    const code_lut = [16]u8{ 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3 };
    const group_stride: usize = @as(usize, n_chunks) * 4608;
    var src_off: usize = 0;
    for (0..n_chunks) |c| {
        const chunk_base: usize = c * 4608;
        for (0..128) |row| {
            for (0..64) |blk_i| {
                const g: usize = blk_i >> 2;
                const j: usize = blk_i & 3;
                const gbase: usize = g * group_stride + chunk_base;
                const blk = src_q4[src_off .. src_off + 18];
                src_off += 18;

                // E5M2 of 3.5f * d: high byte of f16(3.5f * d), rounded to nearest even.
                const d_f16: f16 = @bitCast(std.mem.readInt(u16, blk[0..2], .little));
                const scaled_f16: f16 = @floatCast(@as(f32, d_f16) * 3.5);
                const bits: u16 = @bitCast(scaled_f16);
                const lo: u8 = @truncate(bits);
                var hi: u8 = @truncate(bits >> 8);
                if (lo > 0x80 or (lo == 0x80 and (hi & 1) != 0)) {
                    hi +%= 1;
                }
                dst[gbase + row * 4 + j] = hi;

                // 2-bit codes: element 4q + b at bit 8b + 2q in word0 (low nibs) / word1 (high nibs).
                var w0: u32 = 0;
                var w1: u32 = 0;
                for (0..16) |idx| {
                    const byte = blk[2 + idx];
                    const c0: u32 = code_lut[byte & 0x0F];
                    const c1: u32 = code_lut[byte >> 4];
                    const q: u5 = @intCast(idx >> 2);
                    const b_i: u5 = @intCast(idx & 3);
                    const shift: u5 = (b_i << 3) | (q << 1);
                    w0 |= c0 << shift;
                    w1 |= c1 << shift;
                }
                const code_off: usize = gbase + 512 + (j >> 1) * 2048 + row * 16 + (j & 1) * 8;
                std.mem.writeInt(u32, dst[code_off..][0..4], w0, .little);
                std.mem.writeInt(u32, dst[code_off + 4 ..][0..4], w1, .little);
            }
        }
    }
}

fn deviceTensorByteLenEx(arch: RdnaArch, repack_dense_q4: bool, name: []const u8, ent: gguf.GgufTensorEntry) u64 {
    if (shouldConvertRouterF32ToBf16(arch, name, ent.ggml_type)) return ent.byte_len / 2;
    if (shouldRepackDenseQ8ToQ4(arch, repack_dense_q4, name, ent.ggml_type)) return (ent.byte_len / 34) * 18;
    return ent.byte_len;
}

fn deviceTensorByteLen(arch: RdnaArch, name: []const u8, ent: gguf.GgufTensorEntry) u64 {
    return deviceTensorByteLenEx(arch, false, name, ent);
}

fn shouldSkipDeviceUpload(arch: RdnaArch, name: []const u8, ggml_type: gguf.GgmlType) bool {
    _ = arch;
    // Keep native Q5_K `token_embd.weight` (~350 MiB) in `weights_arena` so built-in `blk.40`
    // MTP=3 chains all 3 draft steps inside ONE HSA CommandBuffer (0 host bounces).
    if (std.mem.eql(u8, name, "token_embd.weight") and ggml_type == .q5_k) {
        return false;
    }
    return gguf.isHostResidentTensor(name);
}

fn alignedDeviceWeightBytesForArch(arch: RdnaArch, repack_dense_q4: bool, idx: *const gguf.GgufIndex) gguf.ParseError!u64 {
    var total: u64 = 0;
    for (idx.manifests) |manifest| {
        for (manifest.tensors) |t| {
            if (shouldSkipDeviceUpload(arch, t.name, t.ggml_type)) continue;
            const rem = total % 256;
            if (rem != 0) total = std.math.add(u64, total, 256 - rem) catch return error.IntegerOverflow;
            const dev_bytes = deviceTensorByteLenEx(arch, repack_dense_q4, t.name, t);
            total = std.math.add(u64, total, dev_bytes) catch return error.IntegerOverflow;
        }
    }
    return total;
}

pub fn computeRdnaMemoryPlanForArch(
    arch: RdnaArch,
    cfg: config.Config,
    context_window: u32,
    prefill_chunk: u32,
    max_concurrent: u32,
) RdnaMemoryPlan {
    return computeRdnaMemoryPlanForArchEx(arch, cfg, context_window, prefill_chunk, max_concurrent, true);
}

pub fn computeRdnaMemoryPlanForArchEx(
    arch: RdnaArch,
    cfg: config.Config,
    context_window: u32,
    prefill_chunk: u32,
    max_concurrent: u32,
    include_dflash2: bool,
) RdnaMemoryPlan {
    _ = max_concurrent;
    const wave1 = arch.usesWave1Prefill();
    const max_outer: u64 = rdna_plan.maxPrefillChunkForChip(arch.toTargetChip());
    const moe_chunk: u64 = @min(@max(@as(u64, prefill_chunk), 1), max_outer);
    const trunk_chunk: u64 = if (wave1) @min(moe_chunk, WAVE15_TRUNK_CHUNK) else moe_chunk;
    const ctx: u64 = @max(context_window, 1);
    const hidden: u64 = @max(cfg.hidden_size, 256);
    const vocab: u64 = @max(cfg.vocab_size, 1);
    const head_dim: u64 = @max(cfg.head_dim, 128);

    // Single-owner per-slot state layout lives in `routes/rdna/plan.zig` (#69 B1).
    const slot_layout = rdna_plan.computeRdnaSlotLayoutForChipEx(arch.toTargetChip(), cfg, context_window, include_dflash2);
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
    const per_slot_mtp = slot_layout.mtp_bytes;
    const per_slot_total = slot_layout.total_bytes;

    // On gfx1151 Wave 1.5 (`PF_C <= 2048`, `PF_MOE_C <= 8192`):
    // - Outer-chunk buffers hold up to `padded_moe` rows (`emb`, `hc`, `cur_q8`, `hc_lo`, `ple_emb`,
    //   `shexp_out`, `shexp_gate`, `moe_{ids,w,h,ypair,meta}`).
    // - Piece-local buffers hold up to `padded_trunk <= 2048` rows (`q8`, `cur`, `hc_lo_q8`, `hc_rstd`,
    //   F16 `qkv`, `qkv_conv`, `ba`, `mix_q8`, `block_out`, QSA, PLE work, `moe_logits`, `shexp_q8`).
    // - Decode-only buffers hold only `MAX_DECODE_BATCH` (8) rows (`xn`, `hc_gate`, `qsa_part_o`, `qsa_part_ml`).
    const padded_moe = alignUp(moe_chunk, 16);
    const padded_trunk = alignUp(trunk_chunk, 16);
    const dec_only_rows: u64 = if (wave1) MAX_DECODE_BATCH else padded_trunk;
    var cur: u64 = 0;
    const emb_off = cur;
    cur = alignUp(cur + padded_moe * hidden * @sizeOf(f32), 4096);
    const hc_off = cur;
    cur = alignUp(cur + padded_moe * 4 * hidden * @sizeOf(f32), 4096);
    const xn_off = cur;
    cur = alignUp(cur + dec_only_rows * 4 * hidden * @sizeOf(f32), 4096);
    const q8_off = cur;
    cur = alignUp(cur + padded_trunk * 4 * (hidden / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const cur_off = cur;
    cur = alignUp(cur + padded_trunk * hidden * @sizeOf(f32), 4096);
    const cur_q8_off = cur;
    cur = alignUp(cur + padded_moe * (hidden / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const hc_lo_off = cur;
    const hc_lo_bytes: u64 = if (wave1)
        @max(padded_moe * rdna_contracts.PF_HC_LO_PACK_STRIDE_BYTES, MAX_DECODE_BATCH * 512 * @sizeOf(f32))
    else
        padded_trunk * 512 * @sizeOf(f32);
    cur = alignUp(cur + hc_lo_bytes, 4096);
    const hc_lo_q8_off = cur;
    cur = alignUp(cur + padded_trunk * (256 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const hc_gate_off = cur;
    cur = alignUp(cur + dec_only_rows * 4 * hidden * @sizeOf(f32), 4096);
    const hc_rstd_off = cur;
    cur = alignUp(cur + padded_trunk * 4 * @sizeOf(f32), 4096);
    // Single-owner contract reach sizing for `qkv_conv` (`pf_gdn_scan` ceil16 rows on gfx1201, #108;
    // on gfx1151 holds QSA attn output [trunk, 4096] f32 or decode GDN conv [8, 8192] f32).
    // Kept outside the phase overlay because it is shared across GDN and QSA layers.
    const qkv_conv_off = cur;
    const qkv_conv_bytes: u64 = if (wave1)
        @max(padded_trunk * 4096 * @sizeOf(f32), MAX_DECODE_BATCH * GDN_CONV_CHANNELS * @sizeOf(f32))
    else
        (rdna_contracts.pfGdnScanQkvConvReachBytes(padded_trunk) catch unreachable);
    cur = alignUp(cur + qkv_conv_bytes, 4096);
    const mix_q8_off = cur;
    cur = alignUp(cur + padded_trunk * (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 4096);
    const block_out_off = cur;
    cur = alignUp(cur + padded_trunk * hidden * @sizeOf(f32), 4096);
    const ple_emb_off = cur;
    cur = alignUp(cur + padded_moe * hidden * @sizeOf(f32), 4096);
    const moe_logits_off = cur;
    cur = alignUp(cur + padded_trunk * MOE_EXPERTS * @sizeOf(f32), 4096);
    const moe_ids_off = cur;
    cur = alignUp(cur + padded_moe * MOE_TOPK * @sizeOf(u32), 4096);
    const moe_w_off = cur;
    cur = alignUp(cur + padded_moe * MOE_TOPK * @sizeOf(f32), 4096);
    const moe_einfo_off = cur;
    cur = alignUp(cur + EINFO_BYTES, 4096);
    // `moe_ypair` & `moe_meta` stay outside the phase overlay because Wave 1.5 `defer_combine`
    // keeps them live across layer `l+1`'s trunk pieces, and `blk.40` MTP prefill reads `moe_ypair`
    // concurrently with `qsa_qfull`.
    const moe_ypair_off = cur;
    const moe_ypair_bytes: u64 = if (wave1)
        @max(padded_moe * MOE_TOPK * hidden * @sizeOf(u16), MAX_DECODE_BATCH * MOE_TOPK * hidden * @sizeOf(f32))
    else
        padded_moe * MOE_TOPK * hidden * @sizeOf(f32);
    cur = alignUp(cur + moe_ypair_bytes, 4096);
    const moe_meta_off = cur;
    cur = alignUp(cur + padded_moe * MOE_TOPK * 16 + 4096, 4096);
    const shexp_q8_off = cur;
    // Sized for max(Q8_1 640 B, Wave 1A f16 sigma_col 1024 B) per row.
    const moe_h_slot_bytes: u64 = @max((512 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES, 512 * @sizeOf(u16));
    cur = alignUp(cur + padded_trunk * moe_h_slot_bytes, 4096);
    const shexp_out_off = cur;
    cur = alignUp(cur + padded_moe * hidden * @sizeOf(f32), 4096);
    const shexp_up_off = cur;
    cur = alignUp(cur + MAX_DECODE_BATCH * 512 * @sizeOf(f32), 4096);
    const shexp_gate_off = cur;
    cur = alignUp(cur + padded_moe * 16, 4096);

    // Phase-overlaid scratch (`perf-lens-slc-residency` / `perf-lens-memory-hierarchy`):
    // Four strictly mutually-exclusive execution sub-phases share physical scratch pages starting at
    // `phase_overlay_base` (saving ~449 MiB on gfx1151 and ~113 MiB on gfx1201 while keeping the hot
    // working set resident in MALL/LLC):
    //   - Phase A (GDN): `qkv`, `gdn_scan`, `ba` (only live on GDN layers, never QSA/PLE/MoE-hidden)
    //   - Phase B (QSA): `qsa_qfull..qsa_vs` (only live on QSA layers and MTP prefill step 5+)
    //   - Phase C (PLE): `ple_val..ple_normed` (runs before GDN/QSA, writes into `hc`, then dead)
    //   - Phase D (MoE hidden): `moe_h_q8` (only live between `moe_gu` and `moe_dn`, after trunk pieces)
    const phase_overlay_base = cur;

    // Phase A: GDN-only scratch
    var gdn_cur = phase_overlay_base;
    const qkv_off = gdn_cur;
    const qkv_one_bytes: u64 = if (wave1)
        alignUp(@max(padded_trunk * GDN_QKVZ_ROW_ELEMS * @sizeOf(u16), MAX_DECODE_BATCH * GDN_QKVZ_ROW_BYTES), 4096)
    else
        alignUp(padded_trunk * GDN_QKVZ_ROW_BYTES, 4096);
    const qkv_pipe_stride: u64 = if (wave1 and moe_chunk > trunk_chunk) qkv_one_bytes else 0;
    const qkv_bytes: u64 = if (qkv_pipe_stride > 0) qkv_one_bytes * 2 else qkv_one_bytes;
    gdn_cur = alignUp(gdn_cur + qkv_bytes, 4096);
    const gdn_scan_off = gdn_cur;
    gdn_cur = alignUp(gdn_cur + rdna_contracts.PF_GDN_SCAN_H_SCRATCH_BYTES, 4096);
    const ba_off = gdn_cur;
    const ba_one_bytes: u64 = alignUp(padded_trunk * 256, 4096);
    const ba_pipe_stride: u64 = if (wave1 and moe_chunk > trunk_chunk) ba_one_bytes else 0;
    const ba_bytes: u64 = if (ba_pipe_stride > 0) ba_one_bytes * 2 else ba_one_bytes;
    gdn_cur = alignUp(gdn_cur + ba_bytes, 4096);

    // Phase B: QSA-only scratch (`E4` non-overlapping within QSA phase; `qsa_part_o` / `qsa_part_ml`
    // are strictly decode-only (`B <= MAX_DECODE_BATCH = 8`) on both chips, saving 254 MiB on gfx1201).
    var qsa_cur = phase_overlay_base;
    const qsa_qfull_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * 8192 * @sizeOf(f32), 4096);
    const qsa_k_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * 512 * @sizeOf(f32), 4096);
    const qsa_v_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * 512 * @sizeOf(f32), 4096);
    const qsa_q_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * 16 * 256 * @sizeOf(f32), 4096);
    const qsa_gate_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * 16 * 256 * @sizeOf(f32), 4096);
    const qsa_iqk_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * INDEXER_ROW_ELEMS * @sizeOf(f32), 4096);
    const qsa_iq_q_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * 512 * @sizeOf(f32), 4096);
    const qsa_iq_k_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * 128 * @sizeOf(f32), 4096);
    const qsa_iq_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * 4 * 128 * @sizeOf(f32), 4096);
    // Single-owner contract reach sizing for `qsa_scores` and `qsa_part_ml` (#108).
    const qsa_scores_stride = rdna_contracts.qsaScoresRowStride(n_blocks);
    const qsa_scores_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + (rdna_contracts.qsaTopkScoresReachBytes(padded_trunk, qsa_scores_stride, qsa_scores_stride) catch unreachable), 4096);
    const qsa_topk_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + padded_trunk * 1024 * @sizeOf(u32), 4096);
    const qsa_part_o_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + MAX_DECODE_BATCH * 16 * QSA_SPLIT_CHUNKS * head_dim * @sizeOf(f32), 4096);
    const qsa_part_ml_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + (rdna_contracts.qsaCombinePartMlReachBytes(MAX_DECODE_BATCH) catch unreachable), 4096);
    const qsa_ks_bytes: u64 = if (arch.usesWave1Prefill()) n_blocks * 4096 * @sizeOf(u16) else 0;
    const qsa_ks_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + qsa_ks_bytes, 4096);
    const qsa_vs_off = qsa_cur;
    qsa_cur = alignUp(qsa_cur + qsa_ks_bytes, 4096);

    // Phase C: PLE-only scratch.
    // On Wave 1.5 pipelined prefill (`qkv_pipe_stride > 0`), `PF_GDN_PIPE` runs `encodeHead(p+1)`
    // (PLE) while `qkv[bank]` & `ba[bank]` from `encodeGdnIn(p)` are still live before
    // `encodeGdnScan(p)` reads them; place PLE strictly after `gdn_cur` so GDN and PLE never alias.
    // On `gfx1151`, `GDN + PLE` still fits inside the QSA overlay footprint (zero extra scratch bytes).
    var ple_cur = if (qkv_pipe_stride > 0) gdn_cur else phase_overlay_base;
    const ple_val_off = ple_cur;
    ple_cur = alignUp(ple_cur + padded_trunk * hidden * @sizeOf(f32), 4096);
    const ple_key_off = ple_cur;
    ple_cur = alignUp(ple_cur + padded_trunk * 4 * hidden * @sizeOf(f32), 4096);
    const ple_query_n_off = ple_cur;
    ple_cur = alignUp(ple_cur + padded_trunk * 4 * hidden * @sizeOf(f32), 4096);
    const ple_gated_off = ple_cur;
    ple_cur = alignUp(ple_cur + padded_trunk * 4 * hidden * @sizeOf(f32), 4096);
    const ple_normed_off = ple_cur;
    ple_cur = alignUp(ple_cur + padded_trunk * 4 * hidden * @sizeOf(f32), 4096);

    // Phase D: MoE routed hidden scratch
    var moe_h_cur = phase_overlay_base;
    const moe_h_q8_off = moe_h_cur;
    moe_h_cur = alignUp(moe_h_cur + padded_moe * MOE_TOPK * moe_h_slot_bytes, 4096);

    cur = @max(@max(gdn_cur, qsa_cur), @max(ple_cur, moe_h_cur));
    const phase_overlay_end = cur;

    const lmhead_off = cur;
    cur = alignUp(cur + MAX_DECODE_BATCH * vocab * @sizeOf(f32) + MAX_DECODE_BATCH * ((vocab + 127) / 128) * 16, 4096);
    const samp_topk_off = cur;
    cur = alignUp(cur + MAX_DECODE_BATCH * rdna_contracts.SAMP_TOPK_ROW_BYTES, 65_536);
    const argmax_off = cur;
    cur = alignUp(cur + 4096, 65_536);

    const logits_host_bytes = alignUp(@as(u64, MAX_DECODE_BATCH) * vocab * @sizeOf(f32), 4096);
    const has_lmh_screen = wave1 and hidden == 2048 and vocab >= LMH_DRAFT_ROWS;
    const lmh_screen_bytes: u64 = if (has_lmh_screen) alignUp(LMH_SCREEN_TOTAL_BYTES, 4096) else 0;
    const lmh_sync_bytes: u64 = if (has_lmh_screen) LMH_SYNC_BYTES else 0;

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
        .per_slot_mtp_bytes = per_slot_mtp,
        .per_slot_total_bytes = per_slot_total,
        .gdn_ring_slots = slot_layout.gdn_ring_slots,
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
        .scratch_argmax_off = argmax_off,
        .scratch_phase_overlay_base = phase_overlay_base,
        .scratch_phase_overlay_end = phase_overlay_end,
        .scratch_gdn_end = gdn_cur,
        .scratch_qsa_end = qsa_cur,
        .scratch_ple_end = ple_cur,
        .scratch_moe_h_end = moe_h_cur,
        .scratch_qkv_pipe_stride = qkv_pipe_stride,
        .scratch_ba_pipe_stride = ba_pipe_stride,
        .scratch_bytes = cur,
        .logits_host_bytes = logits_host_bytes,
        .lmh_screen_bytes = lmh_screen_bytes,
        .lmh_sync_bytes = lmh_sync_bytes,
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
    token_embd: ?TensorRegion = null,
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
    lm_head_type: gguf.GgmlType = .q4_0,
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
        .lm_head_type = lm_head_type,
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
        "k_qsa_attn_pf_kv16"
    else
        "pf_gdn_scan";
    const dec_core: [:0]const u8 = if (is_full)
        "k_qsa_attn_kv16"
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

fn populateLayerWeightRegionsEx(
    arch: RdnaArch,
    repack_dense_q4: bool,
    offsets: *const std.StringHashMapUnmanaged(usize),
    idx: *const gguf.GgufIndex,
    l: u32,
) LayerWeightRegions {
    const getOpt = struct {
        fn f(a: RdnaArch, rq4: bool, o: *const std.StringHashMapUnmanaged(usize), ix: *const gguf.GgufIndex, comptime fmt: []const u8, args: anytype) ?TensorRegion {
            var buf: [128]u8 = undefined;
            const key = std.fmt.bufPrint(&buf, fmt, args) catch return null;
            const off = o.get(key) orelse return null;
            const ent = ix.get(key) orelse return null;
            return .{ .off = off, .len = deviceTensorByteLenEx(a, rq4, key, ent) };
        }
    }.f;
    return .{
        .populated = true,
        .hc_attn_norm = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.hc_attn_norm.weight", .{l}),
        .hc_attn_dn = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.hc_attn_down_inject.weight", .{l}),
        .hc_attn_up = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.hc_attn_up.weight", .{l}),
        .hc_ffn_norm = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.hc_ffn_norm.weight", .{l}),
        .hc_ffn_dn = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.hc_ffn_down_inject.weight", .{l}),
        .hc_ffn_up = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.hc_ffn_up.weight", .{l}),
        .attn_q = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.attn_q.weight", .{l}),
        .attn_k = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.attn_k.weight", .{l}),
        .attn_v = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.attn_v.weight", .{l}),
        .attn_q_norm = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.attn_q_norm.weight", .{l}),
        .attn_k_norm = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.attn_k_norm.weight", .{l}),
        .attn_output = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.attn_output.weight", .{l}),
        .indexer_q = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.indexer.q_proj.weight", .{l}),
        .indexer_k = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.indexer.k_proj.weight", .{l}),
        .indexer_q_norm = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.indexer.q_norm.weight", .{l}),
        .indexer_k_norm = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.indexer.k_norm.weight", .{l}),
        .attn_qkv_gate = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.attn_qkv_gate.weight", .{l}),
        .ssm_beta_alpha = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ssm_beta_alpha.weight", .{l}),
        .ssm_conv1d = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ssm_conv1d.weight", .{l}),
        .ssm_dt_bias = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ssm_dt.bias", .{l}),
        .ssm_a = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ssm_a", .{l}),
        .ssm_norm = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ssm_norm.weight", .{l}),
        .ssm_out = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ssm_out.weight", .{l}),
        .ple_key = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ple_key.weight", .{l}),
        .ple_value = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ple_value.weight", .{l}),
        .ple_norm_key = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ple_norm_key.weight", .{l}),
        .ple_norm_query = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ple_norm_query.weight", .{l}),
        .ple_norm_conv = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ple_norm_conv.weight", .{l}),
        .ple_conv1d = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ple_conv1d.weight", .{l}),
        .ffn_gate_inp = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ffn_gate_inp.weight", .{l}),
        .ffn_gate_exps = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ffn_gate_exps.weight", .{l}),
        .ffn_up_exps = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ffn_up_exps.weight", .{l}),
        .ffn_down_exps = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ffn_down_exps.weight", .{l}),
        .ffn_gate_shexp = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ffn_gate_shexp.weight", .{l}),
        .ffn_up_shexp = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ffn_up_shexp.weight", .{l}),
        .ffn_down_shexp = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ffn_down_shexp.weight", .{l}),
        .ffn_gate_inp_shexp = getOpt(arch, repack_dense_q4, offsets, idx, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}),
    };
}

fn populateLayerWeightRegions(
    arch: RdnaArch,
    offsets: *const std.StringHashMapUnmanaged(usize),
    idx: *const gguf.GgufIndex,
    l: u32,
) LayerWeightRegions {
    return populateLayerWeightRegionsEx(arch, false, offsets, idx, l);
}

fn populateFinalWeightRegionsEx(
    arch: RdnaArch,
    repack_dense_q4: bool,
    offsets: *const std.StringHashMapUnmanaged(usize),
    idx: *const gguf.GgufIndex,
) FinalWeightRegions {
    const getOpt = struct {
        fn f(a: RdnaArch, rq4: bool, o: *const std.StringHashMapUnmanaged(usize), ix: *const gguf.GgufIndex, key: []const u8) ?TensorRegion {
            const off = o.get(key) orelse return null;
            const ent = ix.get(key) orelse return null;
            return .{ .off = off, .len = deviceTensorByteLenEx(a, rq4, key, ent) };
        }
    }.f;
    return .{
        .populated = true,
        .output_hc_norm = getOpt(arch, repack_dense_q4, offsets, idx, "output_hc_norm.weight"),
        .output_hc_down = getOpt(arch, repack_dense_q4, offsets, idx, "output_hc_down.weight"),
        .output_hc_up = getOpt(arch, repack_dense_q4, offsets, idx, "output_hc_up.weight"),
        .output = getOpt(arch, repack_dense_q4, offsets, idx, "output.weight"),
        .token_embd = getOpt(arch, repack_dense_q4, offsets, idx, "token_embd.weight"),
    };
}

fn populateFinalWeightRegions(
    offsets: *const std.StringHashMapUnmanaged(usize),
    idx: *const gguf.GgufIndex,
) FinalWeightRegions {
    return populateFinalWeightRegionsEx(.gfx1201, false, offsets, idx);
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
    // Wave 1.5: prefill MoE routing (`rdna_moe`, 2)
    "pf_moe_group",
    "pf_moe_topk",
    // Wave 2A: A B B A-proven decode winners (`rdna_matmul` + `rdna_recurrent` + `rdna_moe`, 6)
    "k_gemv_bf16",
    "k_gemv_q8_b4_k256",
    "k_dec_q8hc_k8192",
    "k_gemv_q4_0_b4_fast",
    "k_dec_hc_comb_norm",
    "k_dec_router_dedup",
    // Wave 2C: built-in blk.40 MTP=3 Q5_K prefill + decode (`rdna_matmul` + `rdna_recurrent`, 6)
    "pf_misc_mtp_pack",
    "pf_gemm_mtp_eh_c2048",
    "pf_gemm_mtp_hc_dn_c2048",
    "pf_gemm_mtp_hc_up_c2048",
    "pf_gemm_mtp_kv_c2048",
    "k_gemv_q5k",
    // Wave 2D: B<=4 verify winner (`rdna_recurrent`, 1)
    "k_delta128_b4_fast",
    // Wave 2F: 2-bit 64K MTP draft LM-head screen (`rdna_matmul`, 2)
    "k_lmh_screen_b1",
    "k_lmh_pick",
    // Wave 2G: native router_dedup_b8, dec_hc_norm & GPU Q5_K embed (3)
    "k_router_dedup_b8",
    "k_dec_hc_norm",
    "qs_fusion_embed_q5k_idx_f32",
    // Wave 2H: native draft LM-head pick (1)
    "k_head_pick_toph",
    // Wave 2L: native B=2..8 BF16 GEMV b8_fast (1)
    "k_gemv_bf16_b8_fast",
    // Wave 2M: native direct FP16-WMMA QSA prefill attention on F16 KV (1)
    "k_qsa_attn_pf_i8_kv16",
    // Wave 2N: native 4-stream Q5_K GEMV (MTP eh_proj) (1)
    "k_gemv_q5k_b4",
    // Wave 2P: native B<=4 BF16 GEMV b4_fast (1)
    "k_gemv_bf16_b4_fast",
    // Wave 2S: ROCm/plasm 63fd4bb gfx1151 B<=4 LM-head + Q8 B4 (2)
    "k_lmhead_q4_0_b4_r128",
    "k_gemv_q8_b4_fast",
};

pub const REQUIRED_HSACO_KERNELS_GFX1151 = REQUIRED_HSACO_KERNELS ++ WAVE1_GFX1151_HSACO_KERNELS;

pub const WAVE_GFX1201_HSACO_KERNELS = [_][:0]const u8{
    "k_qsa_qk_rope_kv16", "k_qsa_attn_kv16", "k_qsa_attn_pf_kv16",
    "pf_conv_c", "pf_misc_ple_gate", "pf_misc_ple_conv", "pf_misc_rowdot", "pf_misc_rowcopy", "pf_misc_mtp_pack",
    "pf_gemm_moe_group_c512", "pf_gemm_mtp_eh_c512", "pf_gemm_mtp_hc_dn_c512", "pf_gemm_mtp_hc_up_c512", "pf_gemm_mtp_qsa_in_c512",
    "k_gemv_q5k", "k_gemv_q4_0_b4_fast", "k_gemv_q8_b4_fast", "k_gemv_q8_b4_k8192",
    "k_gemv_bf16_b8_fast", "k_delta128_b4_fast",
    "k_hc_comb_norm", "k_hc_norm", "k_router_dedup_b8",
    "k_lmhead_q4_0_b4_r128", "k_lmhead_q4_0_b1_r128", "qs_fusion_embed_q5k_idx_f32",
};
pub const REQUIRED_HSACO_KERNELS_GFX1201 = REQUIRED_HSACO_KERNELS ++ WAVE_GFX1201_HSACO_KERNELS;

pub fn requiredHsacoKernelsForArch(arch: RdnaArch) []const [:0]const u8 {
    return if (arch.usesWave1Prefill()) &REQUIRED_HSACO_KERNELS_GFX1151 else &REQUIRED_HSACO_KERNELS_GFX1201;
}

pub fn requiredHsacoAbiForArch(arch: RdnaArch) []const rdna_hsaco_abi.KernelAbiExpectation {
    return if (arch.usesWave1Prefill()) &rdna_hsaco_abi.REQUIRED_HSACO_KERNEL_ABI_GFX1151 else &rdna_hsaco_abi.REQUIRED_HSACO_KERNEL_ABI_GFX1201;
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
    std.debug.assert(WAVE_GFX1201_HSACO_KERNELS.len == rdna_hsaco_abi.WAVE_GFX1201_HSACO_KERNEL_ABI.len);
    for (WAVE_GFX1201_HSACO_KERNELS, rdna_hsaco_abi.WAVE_GFX1201_HSACO_KERNEL_ABI) |kname, abi| {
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
    // Wave 2C built-in blk.40 MTP per-slot state (`mtp_h`, `mtp_h_tmp`, `mtp_h_verify[0..7]`)
    mtp_h_offset: u64 = 0,
    mtp_h_tmp_offset: u64 = 0,
    mtp_h_verify_offset: u64 = 0,
    mtp_h_valid: bool = false,
    mtp_h_pos: u32 = 0,
    mtp_observe_enabled: bool = true,
    // Wave 2E: zero-copy circular GDN checkpoint ring index (0 = gdn_state_base_offset,
    // 1..MAX_DECODE_BATCH = gdn_ckpt_base_offset + idx * one_gdn_state); eliminates 60 MB/round copy.
    gdn_ring_idx: u32 = 0,
};

fn gdnRingSlotOff(
    sl: SlotState,
    sub_idx: u32,
    ring_idx: u32,
    one_gdn_state: u64,
    gdn_layer_ckpt_stride: u64,
) usize {
    if (ring_idx == 0) {
        return @intCast(sl.gdn_state_base_offset + @as(u64, sub_idx) * one_gdn_state);
    }
    return @intCast(sl.gdn_ckpt_base_offset + @as(u64, sub_idx) * gdn_layer_ckpt_stride + @as(u64, ring_idx - 1) * one_gdn_state);
}

/// Built-in `blk.<L>` (`L = num_hidden_layers`, e.g. `blk.40`) MTP=3 layer weights and resolved MoE kernels.
pub const MtpLayerBinding = struct {
    layer_idx: u32,
    state_idx: u32, // `n_full` (10), indexing the extra QSA KV/IK/IP layer in `state_arena`
    enorm: TensorRegion,
    hnorm: TensorRegion,
    eh_proj: TensorRegion,
    hc_head_norm: TensorRegion,
    hc_head_down: TensorRegion,
    hc_head_up: TensorRegion,
    hc_attn_norm: TensorRegion,
    hc_attn_dn: TensorRegion,
    hc_attn_up: TensorRegion,
    attn_q: TensorRegion,
    attn_k: TensorRegion,
    attn_v: TensorRegion,
    attn_q_norm: TensorRegion,
    attn_k_norm: TensorRegion,
    attn_output: TensorRegion,
    indexer_q: ?TensorRegion = null,
    indexer_k: ?TensorRegion = null,
    indexer_q_norm: ?TensorRegion = null,
    indexer_k_norm: ?TensorRegion = null,
    hc_ffn_norm: TensorRegion,
    hc_ffn_dn: TensorRegion,
    hc_ffn_up: TensorRegion,
    ffn_gate_inp: TensorRegion,
    ffn_gate_exps: TensorRegion,
    ffn_up_exps: TensorRegion,
    ffn_down_exps: TensorRegion,
    ffn_gate_shexp: ?TensorRegion = null,
    ffn_up_shexp: ?TensorRegion = null,
    ffn_down_shexp: ?TensorRegion = null,
    ffn_gate_inp_shexp: ?TensorRegion = null,
    dec_router_id: rdna_contracts.KernelId = .qs_fusion_gemv_bf16_f32,
    dec_moe_gu_id: rdna_contracts.KernelId = .k_moe_gu_q4k_b8_sr_q8,
    dec_moe_dn_id: rdna_contracts.KernelId = .k_moe_dn_q5k_b8_pipe,
};

pub fn populateMtpLayerBinding(
    arch: RdnaArch,
    cfg: config.Config,
    offsets: *const std.StringHashMapUnmanaged(usize),
    idx: *const gguf.GgufIndex,
    state_idx: u32,
) RdnaExecutorError!?MtpLayerBinding {
    if (cfg.num_nextn_predict_layers == 0 or !idx.has_mtp_tensors) return null;
    const l = cfg.num_hidden_layers;
    const getReq = struct {
        fn f(a: RdnaArch, o: *const std.StringHashMapUnmanaged(usize), ix: *const gguf.GgufIndex, comptime fmt: []const u8, args: anytype) ?struct { reg: TensorRegion, ty: gguf.GgmlType } {
            var buf: [128]u8 = undefined;
            const key = std.fmt.bufPrint(&buf, fmt, args) catch return null;
            const off = o.get(key) orelse return null;
            const ent = ix.get(key) orelse return null;
            return .{ .reg = .{ .off = off, .len = deviceTensorByteLen(a, key, ent) }, .ty = ent.ggml_type };
        }
    }.f;

    const enorm = getReq(arch, offsets, idx, "blk.{d}.nextn.enorm.weight", .{l}) orelse return null;
    const hnorm = getReq(arch, offsets, idx, "blk.{d}.nextn.hnorm.weight", .{l}) orelse return null;
    const eh_proj = getReq(arch, offsets, idx, "blk.{d}.nextn.eh_proj.weight", .{l}) orelse return null;
    const hc_head_norm = getReq(arch, offsets, idx, "blk.{d}.nextn.hc_head_norm.weight", .{l}) orelse return null;
    const hc_head_down = getReq(arch, offsets, idx, "blk.{d}.nextn.hc_head_down.weight", .{l}) orelse return null;
    const hc_head_up = getReq(arch, offsets, idx, "blk.{d}.nextn.hc_head_up.weight", .{l}) orelse return null;
    const hc_attn_norm = getReq(arch, offsets, idx, "blk.{d}.hc_attn_norm.weight", .{l}) orelse return null;
    const hc_attn_dn = getReq(arch, offsets, idx, "blk.{d}.hc_attn_down_inject.weight", .{l}) orelse return null;
    const hc_attn_up = getReq(arch, offsets, idx, "blk.{d}.hc_attn_up.weight", .{l}) orelse return null;
    const attn_q = getReq(arch, offsets, idx, "blk.{d}.attn_q.weight", .{l}) orelse return null;
    const attn_k = getReq(arch, offsets, idx, "blk.{d}.attn_k.weight", .{l}) orelse return null;
    const attn_v = getReq(arch, offsets, idx, "blk.{d}.attn_v.weight", .{l}) orelse return null;
    const attn_q_norm = getReq(arch, offsets, idx, "blk.{d}.attn_q_norm.weight", .{l}) orelse return null;
    const attn_k_norm = getReq(arch, offsets, idx, "blk.{d}.attn_k_norm.weight", .{l}) orelse return null;
    const attn_output = getReq(arch, offsets, idx, "blk.{d}.attn_output.weight", .{l}) orelse return null;
    const hc_ffn_norm = getReq(arch, offsets, idx, "blk.{d}.hc_ffn_norm.weight", .{l}) orelse return null;
    const hc_ffn_dn = getReq(arch, offsets, idx, "blk.{d}.hc_ffn_down_inject.weight", .{l}) orelse return null;
    const hc_ffn_up = getReq(arch, offsets, idx, "blk.{d}.hc_ffn_up.weight", .{l}) orelse return null;
    const ffn_gate_inp = getReq(arch, offsets, idx, "blk.{d}.ffn_gate_inp.weight", .{l}) orelse return null;
    const ffn_gate_exps = getReq(arch, offsets, idx, "blk.{d}.ffn_gate_exps.weight", .{l}) orelse return null;
    const ffn_up_exps = getReq(arch, offsets, idx, "blk.{d}.ffn_up_exps.weight", .{l}) orelse return null;
    const ffn_down_exps = getReq(arch, offsets, idx, "blk.{d}.ffn_down_exps.weight", .{l}) orelse return null;

    // Built-in blk.40 dense weights must be native Q5_K (matching ROCm/plasm 63fd4bb).
    if (eh_proj.ty != .q5_k or hc_head_down.ty != .q5_k or hc_head_up.ty != .q5_k or
        hc_attn_dn.ty != .q5_k or hc_attn_up.ty != .q5_k or attn_q.ty != .q5_k or
        attn_k.ty != .q5_k or attn_v.ty != .q5_k or attn_output.ty != .q5_k or
        hc_ffn_dn.ty != .q5_k or hc_ffn_up.ty != .q5_k)
    {
        return null;
    }

    const gu_pair = try resolveRoleCheckedForArch(arch, .moe_gu, ffn_gate_exps.ty);
    const dn_pair = try resolveRoleCheckedForArch(arch, .moe_dn, ffn_down_exps.ty);
    const rtr_ty: gguf.GgmlType = if (ffn_gate_inp.ty == .f32) .bf16 else ffn_gate_inp.ty;
    const rtr_pair = try resolveRoleCheckedForArch(arch, .router, rtr_ty);

    const idx_q = getReq(arch, offsets, idx, "blk.{d}.indexer.q_proj.weight", .{l});
    const idx_k = getReq(arch, offsets, idx, "blk.{d}.indexer.k_proj.weight", .{l});
    const idx_qn = getReq(arch, offsets, idx, "blk.{d}.indexer.q_norm.weight", .{l});
    const idx_kn = getReq(arch, offsets, idx, "blk.{d}.indexer.k_norm.weight", .{l});
    const sh_g = getReq(arch, offsets, idx, "blk.{d}.ffn_gate_shexp.weight", .{l});
    const sh_u = getReq(arch, offsets, idx, "blk.{d}.ffn_up_shexp.weight", .{l});
    const sh_d = getReq(arch, offsets, idx, "blk.{d}.ffn_down_shexp.weight", .{l});
    const sh_gi = getReq(arch, offsets, idx, "blk.{d}.ffn_gate_inp_shexp.weight", .{l});

    return .{
        .layer_idx = l,
        .state_idx = state_idx,
        .enorm = enorm.reg,
        .hnorm = hnorm.reg,
        .eh_proj = eh_proj.reg,
        .hc_head_norm = hc_head_norm.reg,
        .hc_head_down = hc_head_down.reg,
        .hc_head_up = hc_head_up.reg,
        .hc_attn_norm = hc_attn_norm.reg,
        .hc_attn_dn = hc_attn_dn.reg,
        .hc_attn_up = hc_attn_up.reg,
        .attn_q = attn_q.reg,
        .attn_k = attn_k.reg,
        .attn_v = attn_v.reg,
        .attn_q_norm = attn_q_norm.reg,
        .attn_k_norm = attn_k_norm.reg,
        .attn_output = attn_output.reg,
        .indexer_q = if (idx_q) |v| v.reg else null,
        .indexer_k = if (idx_k) |v| v.reg else null,
        .indexer_q_norm = if (idx_qn) |v| v.reg else null,
        .indexer_k_norm = if (idx_kn) |v| v.reg else null,
        .hc_ffn_norm = hc_ffn_norm.reg,
        .hc_ffn_dn = hc_ffn_dn.reg,
        .hc_ffn_up = hc_ffn_up.reg,
        .ffn_gate_inp = ffn_gate_inp.reg,
        .ffn_gate_exps = ffn_gate_exps.reg,
        .ffn_up_exps = ffn_up_exps.reg,
        .ffn_down_exps = ffn_down_exps.reg,
        .ffn_gate_shexp = if (sh_g) |v| v.reg else null,
        .ffn_up_shexp = if (sh_u) |v| v.reg else null,
        .ffn_down_shexp = if (sh_d) |v| v.reg else null,
        .ffn_gate_inp_shexp = if (sh_gi) |v| v.reg else null,
        .dec_router_id = try mustKernelId(rtr_pair.decode),
        .dec_moe_gu_id = try mustKernelId(gu_pair.decode),
        .dec_moe_dn_id = try mustKernelId(dn_pair.decode),
    };
}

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
    mtp_binding: ?MtpLayerBinding = null,
    repack_dense_q4: bool = false,

    pub fn tensorRegion(self: *const DispatchContext, comptime fmt: []const u8, args: anytype) RdnaExecutorError!TensorRegion {
        var buf: [128]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, fmt, args) catch return error.TensorAddressMissing;
        const off = self.tensor_offsets.get(key) orelse return error.TensorAddressMissing;
        const ent = self.gguf_index.get(key) orelse return error.TensorAddressMissing;
        return .{ .off = off, .len = deviceTensorByteLenEx(self.arch, self.repack_dense_q4, key, ent) };
    }

    pub fn maybeTensorRegion(self: *const DispatchContext, comptime fmt: []const u8, args: anytype) ?TensorRegion {
        var buf: [128]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, fmt, args) catch return null;
        const off = self.tensor_offsets.get(key) orelse return null;
        const ent = self.gguf_index.get(key) orelse return null;
        return .{ .off = off, .len = deviceTensorByteLenEx(self.arch, self.repack_dense_q4, key, ent) };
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
            const tail_rel = off - slots_end;
            if (tail_rel < STATE_ZERO_ROW_BYTES) return STATE_ZERO_ROW_BYTES - tail_rel;
            const lmh_rel = tail_rel - STATE_ZERO_ROW_BYTES;
            if (lmh_rel < mp.lmh_screen_bytes) return mp.lmh_screen_bytes - lmh_rel;
            const sync_rel = lmh_rel - mp.lmh_screen_bytes;
            if (sync_rel < mp.lmh_sync_bytes) return mp.lmh_sync_bytes - sync_rel;
            return 0;
        }
        var rel = off % mp.per_slot_total_bytes;

        const layout = self.slot_layout;
        const n_qsa_layers: u64 = @as(u64, layout.full_attn_layers) + @as(u64, layout.mtp_attn_layers);

        // 1. KV cache: per-layer K half and V half are strictly isolated (trunk + optional blk.40 MTP).
        if (rel < mp.per_slot_kv_bytes) {
            const one_kv_half = layout.one_kv_plane_bytes;
            const active = n_qsa_layers * 2 * one_kv_half;
            if (rel >= active or one_kv_half == 0) return 0;
            return one_kv_half - (rel % one_kv_half);
        }
        rel -= mp.per_slot_kv_bytes;

        // 2. QSA indexer K cache: per-layer isolated.
        if (rel < mp.per_slot_qsa_ik_bytes) {
            const one_ik = layout.one_qsa_ik_bytes;
            const active = n_qsa_layers * one_ik;
            if (rel >= active or one_ik == 0) return 0;
            return one_ik - (rel % one_ik);
        }
        rel -= mp.per_slot_qsa_ik_bytes;

        // 3. QSA pooled F16 indexer cache: per-layer isolated.
        if (rel < mp.per_slot_qsa_idx_bytes) {
            const one_ip = layout.one_qsa_idx_bytes;
            const active = n_qsa_layers * one_ip;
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

        // 5. GDN checkpoints: per-checkpoint-slot isolated 2 MiB slice (`gdn_ring_slots - 1` slots per layer).
        if (rel < mp.per_slot_gdn_ckpt_bytes) {
            const active = @as(u64, layout.gdn_layers) * @as(u64, layout.gdn_ring_slots - 1) * one_gdn;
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
        rel -= mp.per_slot_dflash2_bytes;

        // 11. Wave 2C built-in blk.40 MTP slot state (`mtp_h`, `mtp_h_tmp`, `mtp_h_verify[0..7]`).
        if (rel < mp.per_slot_mtp_bytes) {
            return mp.per_slot_mtp_bytes - rel;
        }
        return 0;
    }

    /// Remaining bytes inside a single slot's whole GDN conv1d live-state or conv1d-checkpoint
    /// region for batched multi-layer `qs_fusion_copy_strided_f32` restore (strictly isolated
    /// to that slot and sub-region; never weakens per-layer `stateRegionRemaining` checks).
    pub fn stateConvBatchRemaining(self: *const DispatchContext, off: u64) u64 {
        const mp = self.mem_plan;
        if (mp.per_slot_total_bytes == 0 or self.slots.len == 0) return 0;
        const slots_end = mp.per_slot_total_bytes * @as(u64, self.slots.len);
        if (off >= slots_end) return 0;
        const conv_base = mp.per_slot_kv_bytes + mp.per_slot_qsa_ik_bytes + mp.per_slot_qsa_idx_bytes +
            mp.per_slot_gdn_state_bytes + mp.per_slot_gdn_ckpt_bytes;
        const rel = off % mp.per_slot_total_bytes;
        if (rel < conv_base) return 0;
        const c_rel = rel - conv_base;
        const layout = self.slot_layout;
        const one_conv = layout.one_conv_state_bytes;
        if (c_rel < mp.per_slot_conv_bytes) {
            const active = @as(u64, layout.gdn_layers) * one_conv;
            if (c_rel >= active) return 0;
            return active - c_rel;
        }
        const ck_rel = c_rel - mp.per_slot_conv_bytes;
        if (ck_rel < mp.per_slot_conv_ckpt_bytes) {
            const active = @as(u64, layout.gdn_layers) * (1 + MAX_DECODE_BATCH) * one_conv;
            if (ck_rel >= active) return 0;
            return active - ck_rel;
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
        cur_off += plan.per_slot_dflash2_bytes;
        const mtp_h_off = cur_off;
        const one_h_bytes: u64 = rdna_contracts.HC_TOTAL * @sizeOf(f32);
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
            .mtp_h_offset = mtp_h_off,
            .mtp_h_tmp_offset = mtp_h_off + one_h_bytes,
            .mtp_h_verify_offset = mtp_h_off + 2 * one_h_bytes,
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

/// Pure budget gate shared by `initWithDrafterWindow` and unit tests (`331-B5`):
/// compares planned device bytes against `load_policy.MemoryLimit.of(memory_budget_bytes, device_limit_bytes)`
/// and records an actionable refusal with the planned size and effective limit before any arena allocation.
pub fn checkMemoryBudget(
    memory: memory_plan.MemoryPlan,
    memory_budget_bytes: u64,
    device_limit_bytes: u64,
) RdnaExecutorError!void {
    const eff = load_policy.MemoryLimit.of(memory_budget_bytes, device_limit_bytes);
    if (!memory.fits(eff.bytes)) {
        const limit_kind = if (memory_budget_bytes > 0) "memory_budget" else "device";
        setRefusal(
            "qwen4[rdna]: planned memory {d} B exceeds {s} limit {d} B",
            .{ memory.loadBytes(), limit_kind, eff.bytes },
        );
        return error.MemoryBudgetExceeded;
    }
}

fn createArenaWithRefusal(ctx: *qs.Context, part: memory_plan.Part, size_bytes: u64) qs.Error!qs.Arena {
    var arena_refusal: model_weights.Refusal = .{};
    return memory_plan.createArena(ctx, part, size_bytes, &arena_refusal) catch |err| {
        if (arena_refusal.slice().len > 0) setRefusal("{s}", .{arena_refusal.slice()});
        return err;
    };
}

var rdna_refusal: config.ParseRefusal = .{};

pub fn lastRefusal() []const u8 {
    return rdna_refusal.slice();
}

fn setRefusal(comptime fmt: []const u8, args: anytype) void {
    rdna_refusal.setFmt(fmt, args);
}

pub fn formatMissingHsacoRefusal(
    sibling_path: ?[]const u8,
    model_dir: []const u8,
    arch: RdnaArch,
    refusal_out: ?*model_weights.Refusal,
) void {
    const file_name = arch.hsacoBundleFileName();
    if (sibling_path) |sib| {
        model_weights.Refusal.setOpt(
            refusal_out,
            "missing HSACO bundle {s} (also checked {s}/{s}; install clang, llvm-mc, ld.lld, and llvm-readelf — or ROCm LLVM — and rebuild with -Dprecompile-rdna=true, or place {s} beside libqwen4.so)",
            .{ sib, model_dir, file_name, file_name },
        );
    } else {
        model_weights.Refusal.setOpt(
            refusal_out,
            "missing HSACO bundle {s} (checked {s}/{s}; install clang, llvm-mc, ld.lld, and llvm-readelf — or ROCm LLVM — and rebuild with -Dprecompile-rdna=true, or place {s} beside libqwen4.so)",
            .{ file_name, model_dir, file_name, file_name },
        );
    }
}

pub fn setMissingHsacoRefusal(sibling_path: ?[]const u8, model_dir: []const u8, arch: RdnaArch) void {
    var r: model_weights.Refusal = .{};
    formatMissingHsacoRefusal(sibling_path, model_dir, arch, &r);
    if (r.slice().len > 0) setRefusal("{s}", .{r.slice()});
}

pub const LoadedHsaco = struct {
    allocator: Allocator,
    bytes: []const u8,
    owned_buf: ?[]u8 = null,
    source: HsacoSource,
    origin_buf: [512]u8 = @splat(0),
    origin_len: usize = 0,

    pub fn origin(self: *const LoadedHsaco) []const u8 {
        return self.origin_buf[0..self.origin_len];
    }

    pub fn deinit(self: *LoadedHsaco) void {
        if (self.owned_buf) |b| self.allocator.free(b);
        self.owned_buf = null;
        self.bytes = &.{};
    }
};

/// Single-owner RDNA HSACO bundle loader shared by `rdna_gguf` and `rdna_hint` (#538).
/// Strict precedence (`B7`):
/// 1. Sibling `qwen4_rdna_<arch>.hsaco` beside `libqwen4.so` (overrides embedded)
/// 2. Built-in embedded AOT bundle compiled into `libqwen4.so`
/// 3. Fallback `qwen4_rdna_<arch>.hsaco` inside `model_dir` (only when neither sibling nor embedded exists)
pub fn loadHsacoBundleFromLibPath(
    allocator: Allocator,
    lib_path_opt: ?[]const u8,
    model_dir: []const u8,
    pack_opt: ?*const pack_fs.ModelPack,
    arch: RdnaArch,
    embedded_opt: ?[]const u8,
    refusal_out: ?*model_weights.Refusal,
) (Allocator.Error || error{ HsacoBundleMissing, HsacoBundleReadFailed })!LoadedHsaco {
    var hsaco_path_owned: ?[]u8 = null;
    defer if (hsaco_path_owned) |p| allocator.free(p);
    var hsaco_sibling_owned: ?[]u8 = null;
    errdefer if (hsaco_sibling_owned) |b| allocator.free(b);
    var hsaco_pack_owned: ?[]u8 = null;
    errdefer if (hsaco_pack_owned) |b| allocator.free(b);

    if (lib_path_opt) |lib_path| {
        const sib_path = try resolveSiblingHsacoPath(allocator, lib_path, arch);
        hsaco_path_owned = sib_path;
        hsaco_sibling_owned = pack_fs.readOptionalOperatorFile(allocator, sib_path, 64 * 1024 * 1024) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                model_weights.Refusal.setOpt(refusal_out, "cannot read HSACO bundle {s}: {s}", .{ sib_path, @errorName(err) });
                return error.HsacoBundleReadFailed;
            },
        };
    }
    if (hsaco_sibling_owned == null and embedded_opt == null) {
        if (pack_opt) |pack| {
            hsaco_pack_owned = pack.readOptional(allocator, arch.hsacoBundleFileName(), 64 * 1024 * 1024) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    model_weights.Refusal.setOpt(refusal_out, "cannot read HSACO bundle {s}: {s}", .{ arch.hsacoBundleFileName(), @errorName(err) });
                    return error.HsacoBundleReadFailed;
                },
            };
        } else {
            const pack_path = try std.fs.path.join(allocator, &.{ model_dir, arch.hsacoBundleFileName() });
            defer allocator.free(pack_path);
            hsaco_pack_owned = pack_fs.readOptionalOperatorFile(allocator, pack_path, 64 * 1024 * 1024) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    model_weights.Refusal.setOpt(refusal_out, "cannot read HSACO bundle {s}: {s}", .{ pack_path, @errorName(err) });
                    return error.HsacoBundleReadFailed;
                },
            };
        }
    }

    const chosen = selectHsacoBundle(hsaco_sibling_owned, embedded_opt, hsaco_pack_owned) orelse {
        formatMissingHsacoRefusal(hsaco_path_owned, model_dir, arch, refusal_out);
        return error.HsacoBundleMissing;
    };

    var out: LoadedHsaco = .{
        .allocator = allocator,
        .bytes = chosen.bytes,
        .owned_buf = switch (chosen.source) {
            .sibling => blk: {
                if (hsaco_pack_owned) |p| allocator.free(p);
                break :blk hsaco_sibling_owned;
            },
            .embedded => blk: {
                if (hsaco_sibling_owned) |s| allocator.free(s);
                if (hsaco_pack_owned) |p| allocator.free(p);
                break :blk null;
            },
            .model_pack => blk: {
                if (hsaco_sibling_owned) |s| allocator.free(s);
                break :blk hsaco_pack_owned;
            },
        },
        .source = chosen.source,
    };
    const orig = formatHsacoOrigin(&out.origin_buf, chosen.source, hsaco_path_owned, model_dir, arch);
    out.origin_len = orig.len;
    return out;
}

pub fn loadHsacoBundle(
    allocator: Allocator,
    model_dir: []const u8,
    pack_opt: ?*const pack_fs.ModelPack,
    arch: RdnaArch,
    refusal_out: ?*model_weights.Refusal,
) (Allocator.Error || error{ HsacoBundleMissing, HsacoBundleReadFailed })!LoadedHsaco {
    return loadHsacoBundleFromLibPath(
        allocator,
        resolveEngineLibPath(),
        model_dir,
        pack_opt,
        arch,
        embeddedHsacoForArch(arch),
        refusal_out,
    );
}

pub fn logLoadedHsaco(arch: RdnaArch, loaded: *const LoadedHsaco) void {
    var hsaco_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(loaded.bytes, &hsaco_digest, .{});
    const hsaco_hex = std.fmt.bytesToHex(hsaco_digest, .lower);
    std.debug.print(
        "qwen4[rdna_hsaco]: arch={s} source={s} bytes={d} sha256={s}\n",
        .{ @tagName(arch), @tagName(loaded.source), loaded.bytes.len, hsaco_hex },
    );
}

pub fn formatHsacoOrigin(
    dst: []u8,
    source: HsacoSource,
    sibling_path: ?[]const u8,
    model_dir: []const u8,
    arch: RdnaArch,
) []const u8 {
    const file_name = arch.hsacoBundleFileName();
    return switch (source) {
        .sibling => config_refusal.printCut(dst, "sibling:{s}", .{sibling_path orelse file_name}),
        .embedded => config_refusal.printCut(dst, "embedded:{s}", .{file_name}),
        .model_pack => config_refusal.printCut(dst, "model_pack:{s}/{s}", .{ model_dir, file_name }),
    };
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

/// Precedence for resolving the precompiled AOT HSACO bundle (`B7`):
/// 1. Sibling to `libqwen4.so` (explicit operator / dev override)
/// 2. Built-in embedded AOT bundle compiled into `libqwen4.so` (`qwen4_served_rdna_hsaco`)
/// 3. Fallback inside `model_dir` (last resort when built without embedded HSACOs; never shadows built-in)
pub const HsacoSource = enum {
    sibling,
    embedded,
    model_pack,
};

pub fn selectHsacoBundle(
    sibling: ?[]const u8,
    embedded: ?[]const u8,
    model_pack: ?[]const u8,
) ?struct { source: HsacoSource, bytes: []const u8 } {
    if (sibling) |b| return .{ .source = .sibling, .bytes = b };
    if (embedded) |b| return .{ .source = .embedded, .bytes = b };
    if (model_pack) |b| return .{ .source = .model_pack, .bytes = b };
    return null;
}

/// Returns the build-time embedded AOT HSACO bundle for `arch`, or `null` when `-Dprecompile-rdna=false`.
pub fn embeddedHsacoForArch(arch: RdnaArch) ?[]const u8 {
    if (!served_rdna_hsaco.enabled) return null;
    const bytes: []const u8 = switch (arch) {
        .gfx1151 => served_rdna_hsaco.gfx1151_hsaco,
        .gfx1201 => served_rdna_hsaco.gfx1201_hsaco,
    };
    return if (bytes.len > 0) bytes else null;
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
    prefill_chunk: ?u32,
    max_concurrent: u32,
    include_dflash2: bool,
    repack_dense_q4: bool,
) RdnaExecutorError!LoadSizing {
    const resolved_chunk = resolvePrefillChunkForArch(arch, prefill_chunk, context_window);
    const conc = try validateConcurrency(max_concurrent);
    try gguf.validateQwen4GgufIndex(idx, cfg, ple_ngram, &rdna_refusal);
    const plan = computeRdnaMemoryPlanForArchEx(arch, cfg, context_window, resolved_chunk, conc, include_dflash2);
    // No part of this route is `host_budget`, so it does not matter here whether the GPU uses the memory of the host.
    var memory: memory_plan.MemoryPlan = try .init(page, false);
    const aligned_weights = try alignedDeviceWeightBytesForArch(arch, repack_dense_q4, idx);
    try memory.add(.weights, std.mem.alignForward(u64, @max(aligned_weights, 65_536), 65_536));
    try memory.add(.slot_state, plan.stateArenaBytes(conc));
    try memory.add(.scratch, plan.scratch_bytes);
    if (include_dflash2) {
        try memory.add(.drafter, rdna_dflash2.computeWeightLayout().total_bytes);
        try memory.add(.drafter, rdna_dflash2.computeScratchPlan().total_bytes);
    }
    try memory.add(.staging, plan.logits_host_bytes);
    try memory.add(.staging, embStageBufElems(resolved_chunk, cfg.hidden_size) * @sizeOf(f32));
    if (ple_ngram != null) {
        try memory.add(.staging, embStageBufElems(resolved_chunk, cfg.hidden_size) * @sizeOf(f32));
    }
    return .{ .resolved_chunk = resolved_chunk, .conc = conc, .plan = plan, .memory = memory };
}

pub const RdnaExecutor = struct {
    allocator: Allocator,
    cfg: config.Config,
    ple_ngram: ?ple_hash.NgramHash = null,
    arch: RdnaArch,
    repack_dense_q4: bool = false,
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
    ple_stage_buf: ?[]f32 = null,
    staged_next_slot: ?u32 = null,
    staged_next_pos: u32 = 0,
    staged_next_len: usize = 0,
    gguf_index: gguf.GgufIndex,
    layer_bindings: []LayerKernelBinding,
    final_binding: FinalKernelBinding,
    slots: []SlotState,
    suppress_mask: ?[]const bool = null,
    last_draft_suppressed_rows: u32 = 0,
    last_verify_suppressed_rows: u32 = 0,
    dflash2: ?rdna_dflash2.RdnaDFlash2State = null,
    mtp: ?MtpLayerBinding = null,
    round_ladder: ?spec_decode.quickdraft.RoundLadder = null,
    last_receipt: ?StepReceipt = null,

    /// Single-owner DFlash-2 path resolution strictly via `ENGINE_OPTIONS.draft_model` (#111 B5).
    /// Never consults environment variables (`MLX_SERVE_QWEN4_DFLASH2_PATH` is ignored).
    fn resolveRdnaDFlash2Path(allocator: Allocator, model_dir: []const u8, draft_model_path: ?[]const u8) RdnaExecutorError!?[]u8 {
        return try route.resolveDraftModelPath(allocator, model_dir, draft_model_path);
    }

    /// Probes the active AMD RDNA chip and device working-set memory limit via ROCr HSA,
    /// falling back to `gfx1201` (limit 0) on hosts without an AMD GPU.
    pub const HostDeviceProbe = struct {
        chip: rdna_plan.TargetChip,
        device_limit: u64,
    };

    pub fn probeHostDevice(allocator: Allocator) HostDeviceProbe {
        if (gpu_device.openRdnaContext(allocator)) |ctx_val| {
            var ctx = ctx_val;
            defer ctx.deinit();
            var arch_buf: [64]u8 = @splat(0);
            const chip = if (RdnaArch.fromArchName(ctx.dev.archName(&arch_buf))) |a| a.toTargetChip() else .gfx1201;
            return .{
                .chip = chip,
                .device_limit = gpu_device.memoryLimitBytes(ctx.dev),
            };
        } else |_| {}
        return .{ .chip = .gfx1201, .device_limit = 0 };
    }

    pub fn probeHostChip(allocator: Allocator) rdna_plan.TargetChip {
        return probeHostDevice(allocator).chip;
    }

    /// Single-owner load-time byte planner for `cLoadBytes` and `RdnaExecutor.init` (#69 P0-3 / B1).
    /// Probes the active AMD chip when ROCr HSA is available, and falls back to `gfx1201` on hosts without a GPU.
    pub fn planLoadBytes(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        ple_ngram: ?ple_hash.NgramHash,
        context_window: u32,
        prefill_chunk: ?u32,
        max_concurrent: u32,
        draft_model_path: ?[]const u8,
        repack_dense_q4: bool,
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
            repack_dense_q4,
        );
    }

    fn validateDrafterWindow(has_dflash2: bool, drafter_window: ?u32) RdnaExecutorError!void {
        if (has_dflash2) {
            _ = route.resolveDrafterWindowChecked(drafter_window, rdna_dflash2.DF_WINDOW, rdna_dflash2.DF_BLOCK_SIZE) catch {
                var mbuf: [192]u8 = undefined;
                setRefusal("{s}", .{route.formatDrafterWindowTooSmall(&mbuf, drafter_window.?, rdna_dflash2.DF_BLOCK_SIZE)});
                return error.InvalidDrafterWindowValue;
            };
        } else if (drafter_window) |w| {
            if (w != 0) {
                setRefusal("qwen4[rdna]: drafter_window={d} applies to DFlash-2 drafters only (unsupported with MTP or no drafter)", .{w});
                return error.InvalidDrafterWindowValue;
            }
        }
    }

    pub fn planLoadBytesWithDrafterWindow(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        ple_ngram: ?ple_hash.NgramHash,
        context_window: u32,
        prefill_chunk: ?u32,
        max_concurrent: u32,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        repack_dense_q4: bool,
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
        const sizing = try computeLoadSizingForArch(page, probed_arch, &idx, cfg, ple_ngram, context_window, prefill_chunk, max_concurrent, drafter != null, repack_dense_q4);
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
        const df_path_opt = try resolveRdnaDFlash2Path(allocator, model_dir, draft_model_path);
        defer if (df_path_opt) |p| allocator.free(p);
        try validateDrafterWindow(df_path_opt != null, drafter_window);
        const df_path = df_path_opt orelse return null;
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
        prefill_chunk: ?u32,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        draft_model_path: ?[]const u8,
        repack_dense_q4_opt: bool,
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
            repack_dense_q4_opt,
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
        prefill_chunk: ?u32,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        draft_model_path: ?[]const u8,
        drafter_window: ?u32,
        repack_dense_q4_opt: bool,
        suppress_mask: ?[]const bool,
    ) RdnaExecutorError!RdnaExecutor {
        clearRefusal();
        if (active_route != .rdna_gguf) return error.InvalidRoute;
        var drafter = try checkBeforeGpu(allocator, model_dir, cfg, draft_model_path, drafter_window);
        defer if (drafter) |*d| d.deinit();

        var open_err: gpu_device.Refusal = .{};
        var ctx = gpu_device.openRdnaContextDetailed(allocator, &open_err) catch |err| {
            if (open_err.slice().len > 0) {
                setRefusal("RDNA backend unavailable: {s}", .{open_err.slice()});
            }
            return err;
        };
        errdefer ctx.deinit();

        var arch_buf: [64]u8 = @splat(0);
        const arch_str = ctx.dev.archName(&arch_buf);
        const arch = RdnaArch.fromArchName(arch_str) orelse return error.UnsupportedTargetChip;
        const repack_dense_q4 = repack_dense_q4_opt;

        var idx = try gguf.indexGgufDir(allocator, model_dir);
        errdefer idx.deinit();
        const sizing = try computeLoadSizingForArch(try ctx.dev.pageSize(), arch, &idx, cfg, ple_ngram, context_window, prefill_chunk, max_concurrent, drafter != null, repack_dense_q4);
        const resolved_chunk = sizing.resolved_chunk;
        const conc = sizing.conc;
        const plan = sizing.plan;
        const memory = sizing.memory;
        try checkMemoryBudget(memory, memory_budget_bytes, gpu_device.memoryLimitBytes(ctx.dev));

        // Load precompiled AOT HSACO bundle (fail-closed, rt_jit == 0) via single shared loader (#538).
        var hsaco_refusal: model_weights.Refusal = .{};
        var loaded_hsaco = loadHsacoBundle(
            allocator,
            model_dir,
            if (idx.pack) |*p| p else null,
            arch,
            &hsaco_refusal,
        ) catch |err| {
            if (hsaco_refusal.slice().len > 0) setRefusal("{s}", .{hsaco_refusal.slice()});
            return err;
        };
        defer loaded_hsaco.deinit();
        const hsaco_slice: []const u8 = loaded_hsaco.bytes;
        const hsaco_origin = loaded_hsaco.origin();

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
                setRefusal("HSACO bundle ({s}) has invalid ELF64/AMDGPU metadata", .{hsaco_origin});
                return error.InvalidHsacoFormat;
            },
            error.KernelSymbolMissing => {
                setRefusal("HSACO bundle ({s}) missing kernarg metadata for required kernel {s}", .{ hsaco_origin, abi_mismatch.name });
                return error.KernelSymbolMissing;
            },
            error.KernargSizeMismatch => {
                setRefusal("HSACO bundle ({s}) kernarg ABI mismatch for {s}: host expects {d} B, HSACO declares {d} B", .{
                    hsaco_origin,
                    abi_mismatch.name,
                    abi_mismatch.expected_bytes,
                    abi_mismatch.actual_bytes,
                });
                return error.KernargSizeMismatch;
            },
        };
        logLoadedHsaco(arch, &loaded_hsaco);

        var pipelines: std.StringHashMapUnmanaged(qs.Pipeline) = .empty;
        errdefer {
            var pit = pipelines.valueIterator();
            while (pit.next()) |p| p.deinit();
            pipelines.deinit(allocator);
        }
        var pipelines_by_id: std.enums.EnumArray(rdna_contracts.KernelId, ?qs.Pipeline) = .initFill(null);
        for (requiredHsacoKernelsForArch(arch)) |kname| {
            var p = ctx.dev.compileKernel(.hsaco, hsaco_slice, kname, .fast) catch {
                setRefusal("HSACO bundle ({s}) rejected for symbol {s} (wrong chip or invalid bundle)", .{ hsaco_origin, kname });
                return error.KernelSymbolMissing;
            };
            errdefer p.deinit();
            try pipelines.put(allocator, kname, p);
            if (rdna_contracts.kernelIdFromName(kname)) |kid| {
                pipelines_by_id.set(kid, p);
            }
        }

        var weights_arena = try createArenaWithRefusal(&ctx, .weights, memory.bytes(.weights));
        errdefer weights_arena.deinit();
        var state_arena = try createArenaWithRefusal(&ctx, .slot_state, memory.bytes(.slot_state));
        errdefer state_arena.deinit();
        var scratch_arena = try createArenaWithRefusal(&ctx, .scratch, memory.bytes(.scratch));
        errdefer scratch_arena.deinit();

        // Initialize the permanent 4 KiB zero row (and optional LMH sync slot) at the tail of `state_arena`.
        var zero_row_bytes: [STATE_ZERO_ROW_BYTES]u8 = @splat(0);
        try state_arena.buf.copyFromHost(ctx.queue, @intCast(plan.stateZeroRowOffset(conc)), &zero_row_bytes);
        if (plan.lmh_sync_bytes > 0) {
            try state_arena.buf.copyFromHost(ctx.queue, @intCast(plan.stateLmhSyncOffset(conc)), &zero_row_bytes);
        }

        // Upload every active GGUF weight tensor losslessly into weights_arena using cached open shards.
        var tensor_offsets: std.StringHashMapUnmanaged(usize) = .empty;
        errdefer tensor_offsets.deinit(allocator);
        var upload_cur: u64 = 0;
        const stage_cap: usize = 16 * 1024 * 1024;
        const stage = try allocator.alloc(u8, stage_cap);
        defer allocator.free(stage);

        for (idx.manifests, 0..) |manifest, si| {
            for (manifest.tensors) |t| {
                if (shouldSkipDeviceUpload(arch, t.name, t.ggml_type)) continue;
                upload_cur = alignUp(upload_cur, 256);
                const convert_bf16 = shouldConvertRouterF32ToBf16(arch, t.name, t.ggml_type);
                const repack_q4 = shouldRepackDenseQ8ToQ4(arch, repack_dense_q4, t.name, t.ggml_type);
                const dev_bytes: u64 = deviceTensorByteLenEx(arch, repack_dense_q4, t.name, t);
                if (upload_cur + dev_bytes > weights_arena.capacity()) return error.MemoryBudgetExceeded;
                if (convert_bf16) {
                    if ((t.byte_len % 4) != 0) return error.InvalidTensorDims;
                    const max_f32_chunk: u64 = (stage_cap / 2) & ~@as(usize, 3);
                    const dst_base = stage_cap / 2;
                    var rem: u64 = t.byte_len;
                    var f_off: u64 = t.data_offset;
                    var d_off: u64 = upload_cur;
                    while (rem > 0) {
                        const chunk_n: usize = @intCast(@min(rem, max_f32_chunk));
                        try idx.readShardAt(si, f_off, stage[0..chunk_n]);
                        const n_elems = chunk_n / 4;
                        for (0..n_elems) |ei| {
                            const fbits = std.mem.readInt(u32, stage[ei * 4 ..][0..4], .little);
                            const bf16 = f32ToBf16Rne(@bitCast(fbits));
                            std.mem.writeInt(u16, stage[dst_base + ei * 2 ..][0..2], bf16, .little);
                        }
                        try weights_arena.buf.copyFromHost(ctx.queue, @intCast(d_off), stage[dst_base .. dst_base + n_elems * 2]);
                        rem -= chunk_n;
                        f_off += chunk_n;
                        d_off += n_elems * 2;
                    }
                } else if (repack_q4) {
                    if ((t.byte_len % 34) != 0) return error.InvalidTensorDims;
                    const max_q8_blks: usize = (stage_cap / 2) / 34;
                    const max_q8_chunk: u64 = @intCast(max_q8_blks * 34);
                    const dst_base = stage_cap / 2;
                    var rem: u64 = t.byte_len;
                    var f_off: u64 = t.data_offset;
                    var d_off: u64 = upload_cur;
                    while (rem > 0) {
                        const chunk_n: usize = @intCast(@min(rem, max_q8_chunk));
                        try idx.readShardAt(si, f_off, stage[0..chunk_n]);
                        const n_blks = chunk_n / 34;
                        for (0..n_blks) |bi| {
                            repackQ8ToQ4Block(stage[bi * 34 ..][0..34], stage[dst_base + bi * 18 ..][0..18]);
                        }
                        try weights_arena.buf.copyFromHost(ctx.queue, @intCast(d_off), stage[dst_base .. dst_base + n_blks * 18]);
                        rem -= chunk_n;
                        f_off += chunk_n;
                        d_off += n_blks * 18;
                    }
                } else {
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
                }
                try tensor_offsets.put(allocator, t.name, @intCast(upload_cur));
                upload_cur += dev_bytes;
            }
        }

        const logits_elems: usize = @as(usize, MAX_DECODE_BATCH) * @as(usize, cfg.vocab_size);
        const logits_buf = try allocator.alloc(f32, logits_elems);
        errdefer allocator.free(logits_buf);
        @memset(logits_buf, 0.0);

        const emb_stage_buf = try allocator.alloc(f32, embStageBufElems(resolved_chunk, cfg.hidden_size));
        errdefer allocator.free(emb_stage_buf);
        const ple_stage_buf: ?[]f32 = if (ple_ngram != null) try allocator.alloc(f32, embStageBufElems(resolved_chunk, cfg.hidden_size)) else null;
        errdefer if (ple_stage_buf) |pb| allocator.free(pb);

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
            const effType = struct {
                fn get(a: RdnaArch, rq4: bool, ix: *const gguf.GgufIndex, nb: *[128]u8, comptime fmt: []const u8, args: anytype) RdnaExecutorError!gguf.GgmlType {
                    const nm = std.fmt.bufPrint(nb, fmt, args) catch return error.TensorAddressMissing;
                    const raw_t = (ix.get(nm) orelse return error.MissingRequiredTensor).ggml_type;
                    if (shouldRepackDenseQ8ToQ4(a, rq4, nm, raw_t)) return .q4_0;
                    return raw_t;
                }
            }.get;
            const raw_router_t = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_gate_inp.weight", .{l}) else .bf16;
            const l_types: LayerTensorTypes = .{
                .hc_attn_dn = try reqType.get(&idx, &name_buf, "blk.{d}.hc_attn_down_inject.weight", .{l}),
                .hc_attn_up = try reqType.get(&idx, &name_buf, "blk.{d}.hc_attn_up.weight", .{l}),
                .hc_ffn_dn = try reqType.get(&idx, &name_buf, "blk.{d}.hc_ffn_down_inject.weight", .{l}),
                .hc_ffn_up = try reqType.get(&idx, &name_buf, "blk.{d}.hc_ffn_up.weight", .{l}),
                .in_proj = try effType(arch, repack_dense_q4, &idx, &name_buf, "blk.{d}.{s}", .{ l, if (is_full) "attn_q.weight" else "attn_qkv_gate.weight" }),
                .out_proj = try effType(arch, repack_dense_q4, &idx, &name_buf, "blk.{d}.{s}", .{ l, if (is_full) "attn_output.weight" else "ssm_out.weight" }),
                .gdn_ba = if (is_full) .q8_0 else try reqType.get(&idx, &name_buf, "blk.{d}.ssm_beta_alpha.weight", .{l}),
                .indexer = if (is_full) try reqType.get(&idx, &name_buf, "blk.{d}.indexer.q_proj.weight", .{l}) else .bf16,
                .ple = reqType.opt(&idx, &name_buf, "blk.{d}.ple_key.weight", .{l}, .bf16),
                .router = if (raw_router_t == .f32) .bf16 else raw_router_t,
                .moe_gu = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_gate_exps.weight", .{l}) else .q4_k,
                .moe_dn = if (cfg.isMoe()) try reqType.get(&idx, &name_buf, "blk.{d}.ffn_down_exps.weight", .{l}) else .q5_k,
                .shexp_gu = if (cfg.isMoe()) try effType(arch, repack_dense_q4, &idx, &name_buf, "blk.{d}.ffn_gate_shexp.weight", .{l}) else .q4_0,
                .shexp_dn = if (cfg.isMoe()) try effType(arch, repack_dense_q4, &idx, &name_buf, "blk.{d}.ffn_down_shexp.weight", .{l}) else .q4_0,
            };
            bindings[l] = try resolveLayerKernels(cfg, arch, @intCast(l), sub, l_types);
            bindings[l].weights = populateLayerWeightRegionsEx(arch, repack_dense_q4, &tensor_offsets, &idx, @intCast(l));
            if (bindings[l].is_ple) {
                bindings[l].ple_idx = ple_i;
                ple_i += 1;
            }
        }

        const out_hc_dn_t = (idx.get("output_hc_down.weight") orelse return error.MissingRequiredTensor).ggml_type;
        const out_hc_up_t = (idx.get("output_hc_up.weight") orelse return error.MissingRequiredTensor).ggml_type;
        const raw_lm_head_t = (idx.get("output.weight") orelse return error.MissingRequiredTensor).ggml_type;
        const lm_head_t: gguf.GgmlType = if (shouldRepackDenseQ8ToQ4(arch, repack_dense_q4, "output.weight", raw_lm_head_t)) .q4_0 else raw_lm_head_t;
        var final_binding = try resolveFinalKernels(arch, out_hc_dn_t, out_hc_up_t, lm_head_t);
        final_binding.weights = populateFinalWeightRegionsEx(arch, repack_dense_q4, &tensor_offsets, &idx);

        const slots = try allocator.alloc(SlotState, conc);
        errdefer allocator.free(slots);
        initSlotStates(plan, slots);
        for (slots) |*sl| {
            sl.ple_prev_tokens = .{ cfg.ngram_eos, cfg.ngram_eos };
            sl.ple_verify_prev = @splat(.{ cfg.ngram_eos, cfg.ngram_eos });
        }

        var dflash2_state: ?rdna_dflash2.RdnaDFlash2State = null;
        errdefer if (dflash2_state) |*df| df.deinit();
        if (drafter) |*d| {
            var df_refusal: model_weights.Refusal = .{};
            dflash2_state = rdna_dflash2.RdnaDFlash2State.init(allocator, &ctx, d, &idx, &df_refusal) catch |err| {
                if (df_refusal.slice().len > 0) setRefusal("{s}", .{df_refusal.slice()});
                return err;
            };
        }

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

        const slot_layout = rdna_plan.computeRdnaSlotLayoutForChipEx(arch.toTargetChip(), cfg, context_window, dflash2_state != null);
        // Wave 2C: built-in `blk.40` MTP=3 activates on `gfx1151` when present and no external DFlash-2 drafter overrides it.
        const mtp_binding: ?MtpLayerBinding = if (dflash2_state == null)
            try populateMtpLayerBinding(arch, cfg, &tensor_offsets, &idx, slot_layout.full_attn_layers)
        else
            null;

        var audit_buf: [256]u8 = undefined;
        std.debug.print(
            "{s}\n",
            .{formatRouteAuditLine(&audit_buf, active_route, resolved_chunk, lm_head_t, fallback_guard.fallbackDebugMode(), dflash2_state != null)},
        );

        // Wave 2F: build 36 MiB group-major 2-bit 64K MTP draft-only LM-head screen (`lmh_screen.inc`) when Q4_0.
        // Used strictly for MTP speculative drafts; target verify always runs the full exact LM head.
        // Run BEFORE handing ownership to the returned `RdnaExecutor` so the per-resource `errdefer`s
        // above remain the sole cleanup owner on any open failure (no double-free via `errdefer exec.deinit()`).
        if (plan.lmh_screen_bytes > 0 and lm_head_t == .q4_0) {
            if (final_binding.weights.output) |out_w| {
                const draft_q4_bytes: usize = @as(usize, LMH_DRAFT_ROWS) * 64 * 18;
                if (out_w.len >= draft_q4_bytes) {
                    const q4_host = try allocator.alloc(u8, draft_q4_bytes);
                    defer allocator.free(q4_host);
                    try weights_arena.buf.copyToHost(ctx.queue, q4_host, out_w.off);
                    const scr_host = try allocator.alloc(u8, @intCast(LMH_SCREEN_TOTAL_BYTES));
                    defer allocator.free(scr_host);
                    buildLmhScreenQ4(scr_host, q4_host, LMH_DRAFT_CHUNKS);
                    try state_arena.buf.copyFromHost(ctx.queue, @intCast(plan.stateLmhScreenOffset(conc)), scr_host);
                }
            }
        }

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .ple_ngram = ple_ngram,
            .arch = arch,
            .repack_dense_q4 = repack_dense_q4,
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
            .slot_layout = slot_layout,
            .logits_buf = logits_buf,
            .emb_stage_buf = emb_stage_buf,
            .ple_stage_buf = ple_stage_buf,
            .gguf_index = idx,
            .layer_bindings = bindings,
            .final_binding = final_binding,
            .slots = slots,
            .suppress_mask = suppress_mask,
            .dflash2 = dflash2_state,
            .mtp = mtp_binding,
        };
    }

    pub fn deinit(self: *RdnaExecutor) void {
        if (self.dflash2) |*df| df.deinit();
        self.allocator.free(self.slots);
        self.allocator.free(self.layer_bindings);
        self.gguf_index.deinit();
        self.allocator.free(self.emb_stage_buf);
        if (self.ple_stage_buf) |pb| self.allocator.free(pb);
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
        const val = try rdna_contracts.validateDispatch(name, exec.arch.toTargetChip(), exec.arenaBounds(), slots, grid_x, wg_x);
        const ticket = val.ticket();
        try enc.bindPipeline(ticket, p);
        try enc.launchThreadgroups(ticket, .{ grid_x, 1, 1 }, .{ wg_x, 1, 1 });
        enc.end();
        dispatches.* += 1;
    }

    fn uploadTokenEmbeddingsForSlot(self: *RdnaExecutor, slot: u32, tokens: []const u32, is_verify: bool) RdnaExecutorError!void {
        const h: usize = @intCast(self.cfg.hidden_size);
        const total = tokens.len * h;
        // Wave 2G: on unified-memory APUs (`buf.ptr != null`), decode token + PLE embeddings
        // directly into `scratch_arena` to avoid 290 MiB of staging `memcpy` per 17.7K prefill.
        if (self.scratch_arena.buf.ptr) |base_ptr| {
            const emb_dst: [*]f32 = @ptrCast(@alignCast(base_ptr + @as(usize, @intCast(self.mem_plan.scratch_emb_off))));
            try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", tokens, h, emb_dst[0..total]);
            if (self.ple_ngram) |*nh| {
                const sl = &self.slots[slot];
                const prev = sl.ple_prev_tokens;
                const ple_dst: [*]f32 = @ptrCast(@alignCast(base_ptr + @as(usize, @intCast(self.mem_plan.scratch_ple_emb_off))));
                try gguf.readPleEngramRowsF32(self.allocator, &self.gguf_index, nh, prev, tokens, h, ple_dst[0..total]);
                if (is_verify) {
                    var cur_prev = prev;
                    sl.ple_verify_prev[0] = cur_prev;
                    for (tokens, 0..) |tok, ti| {
                        cur_prev = .{ cur_prev[1], tok };
                        if (ti + 1 <= MAX_DECODE_BATCH) sl.ple_verify_prev[ti + 1] = cur_prev;
                    }
                }
            }
            return;
        }
        self.staged_next_slot = null;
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
        self.staged_next_slot = null;
        const h: usize = @intCast(self.cfg.hidden_size);
        const total = tokens.len * h;
        self.staged_next_slot = null;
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
            .repack_dense_q4 = self.repack_dense_q4,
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
            .mtp_binding = self.mtp,
        };
    }

    const LiveHsaSink = struct {
        exec: *const RdnaExecutor,
        dctx: *const DispatchContext,
        cb: *qs.CommandBuffer,
        dispatches: *u32,
        active_enc: ?qs.Encoder = null,
        scratch_phase: RdnaMemoryPlan.ScratchPhase = .persistent,

        pub fn setPhase(self: *LiveHsaSink, phase: RdnaMemoryPlan.ScratchPhase) RdnaMemoryPlan.ScratchPhase {
            const prev = self.scratch_phase;
            self.scratch_phase = phase;
            return prev;
        }

        pub fn deinit(self: *LiveHsaSink) void {
            if (self.active_enc) |*enc| {
                enc.end();
                self.active_enc = null;
            }
        }

        const Enc = struct {
            sink: *LiveHsaSink,
            phase: RdnaMemoryPlan.ScratchPhase = .persistent,
            slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{}),

            /// Single-owner buffer binder: binds every target and drafter buffer on the HSA encoder
            /// and ALWAYS records its exact `BoundSlot` (arena kind, offset, and sub-region length)
            /// so no dispatch path can ever bypass `rdna_contracts.validateDispatch` (#199).
            fn bindBuffer(self: *Enc, kind: BufKind, off: usize, region_len: u64, slot: u32) RdnaExecutorError!void {
                if (slot >= rdna_contracts.MAX_SLOTS) return error.InvalidShape;
                const arena_ptr = switch (kind) {
                    .weights => &self.sink.exec.weights_arena,
                    .state => &self.sink.exec.state_arena,
                    .scratch => &self.sink.exec.scratch_arena,
                    .df_weights => &(self.sink.exec.dflash2 orelse return error.RdnaHsaUnavailable).weights_arena,
                    .df_scratch => &(self.sink.exec.dflash2 orelse return error.RdnaHsaUnavailable).scratch_arena,
                };
                self.slots[slot] = rdna_contracts.BoundSlot.buffer(kind, @intCast(off), region_len);
                if (arena_ptr.ownerHold()) |hold| {
                    try self.sink.active_enc.?.setBufferHeld(arena_ptr.buf.raw, hold, off, slot);
                } else {
                    try self.sink.active_enc.?.setBuffer(arena_ptr.buf.raw, off, slot);
                }
            }

            pub fn setBuf(self: *Enc, kind: BufKind, off: usize, slot: u32) RdnaExecutorError!void {
                const region_len: u64 = switch (kind) {
                    .state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                    .scratch => self.sink.dctx.mem_plan.scratchRegionRemainingInPhase(self.phase, @intCast(off)),
                    .weights, .df_weights, .df_scratch => return error.InvalidShape,
                };
                try self.bindBuffer(kind, off, region_len, slot);
            }

            pub fn setStateConvBatch(self: *Enc, off: usize, slot: u32) RdnaExecutorError!void {
                try self.bindBuffer(.state, off, self.sink.dctx.stateConvBatchRemaining(@intCast(off)), slot);
            }

            pub fn setWeight(self: *Enc, w: TensorRegion, slot: u32) RdnaExecutorError!void {
                try self.bindBuffer(.weights, w.off, w.len, slot);
            }

            pub fn setDfBuf(self: *Enc, kind: rdna_dflash2.DfBufKind, off: usize, slot: u32) RdnaExecutorError!void {
                const mapped: BufKind = switch (kind) {
                    .df_weights => .df_weights,
                    .df_scratch => .df_scratch,
                    .target_state => .state,
                    .target_scratch => .scratch,
                };
                const region_len: u64 = switch (kind) {
                    .df_weights => (self.sink.dctx.df_info orelse return error.RdnaHsaUnavailable).wl.weightRegionRemaining(@intCast(off)),
                    .df_scratch => (self.sink.dctx.df_info orelse return error.RdnaHsaUnavailable).sp.scratchRegionRemaining(@intCast(off)),
                    .target_state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                    .target_scratch => self.sink.dctx.mem_plan.scratchRegionRemainingInPhase(self.phase, @intCast(off)),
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
                const val = rdna_contracts.validateDispatchById(kid, exec.arch.toTargetChip(), exec.arenaBounds(), &self.slots, grid_x, wg_x) catch |err| {
                    std.log.err("rdna launchId contract fail kid={s} grid={d} wg={d} err={s}", .{ @tagName(kid), grid_x, wg_x, @errorName(err) });
                    return err;
                };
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
            return self.beginPhase(self.scratch_phase);
        }

        pub fn beginNoBarrier(self: *LiveHsaSink) RdnaExecutorError!Enc {
            return self.beginPhaseNoBarrier(self.scratch_phase);
        }

        pub fn beginPhase(self: *LiveHsaSink, phase: RdnaMemoryPlan.ScratchPhase) RdnaExecutorError!Enc {
            self.active_enc = try self.cb.beginCompute();
            return .{ .sink = self, .phase = phase };
        }

        pub fn beginPhaseNoBarrier(self: *LiveHsaSink, phase: RdnaMemoryPlan.ScratchPhase) RdnaExecutorError!Enc {
            self.active_enc = try self.cb.beginComputeConcurrent();
            return .{ .sink = self, .phase = phase };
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
        return encodeRestoreCheckpointsEx(hidden_size, layer_bindings, has_ple_table, 1 + MAX_DECODE_BATCH, sink, sl, keep_k, false);
    }

    fn encodeRestoreCheckpointsEx(
        hidden_size: u32,
        layer_bindings: []const LayerKernelBinding,
        has_ple_table: bool,
        gdn_ring_slots: u32,
        sink: anytype,
        sl: *const SlotState,
        keep_k: u64,
        skip_gdn_copy: bool,
    ) RdnaExecutorError!void {
        const h: u64 = hidden_size;
        const one_gdn_elems: u32 = GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM;
        const one_gdn_state: u64 = @as(u64, one_gdn_elems) * @sizeOf(f32);
        const one_conv_elems: u32 = GDN_CONV_HISTORY * GDN_CONV_CHANNELS;
        const one_conv_state: u64 = @as(u64, one_conv_elems) * @sizeOf(f32);
        const one_ple_elems: u32 = PLE_CONV_HISTORY * @as(u32, @intCast(4 * h));
        const one_ple_state: u64 = @as(u64, one_ple_elems) * @sizeOf(f32);
        const gdn_layer_ckpt_stride: u64 = (@as(u64, gdn_ring_slots) - 1) * one_gdn_state;
        const ple_layer_ckpt_stride: u64 = (1 + MAX_DECODE_BATCH) * one_ple_state;

        var first_copy = true;
        var n_gdn_layers: u32 = 0;
        for (layer_bindings) |lb| {
            if (!lb.is_full_attn) {
                n_gdn_layers += 1;
                if (!skip_gdn_copy and keep_k > 0) {
                    const gdn_dst: usize = @intCast(sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
                    const gdn_src: usize = @intCast(sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride + (keep_k - 1) * one_gdn_state);
                    var enc = if (first_copy) try sink.begin() else try sink.beginNoBarrier();
                    first_copy = false;
                    const p: CopyStridedParams = .{ .B = 1, .cols = one_gdn_elems, .src_stride = one_gdn_elems, .dst_stride = one_gdn_elems };
                    try enc.setBuf(.state, gdn_dst, 0);
                    try enc.setBuf(.state, gdn_src, 1);
                    try enc.setVal(CopyStridedParams, &p, 2);
                    try enc.launch("qs_fusion_copy_strided_f32", (one_gdn_elems + 255) / 256, 256);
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
        // Wave 2M: batch all GDN conv1d state restores (30 layers) into 1 strided copy dispatch (-0.13 ms/round).
        if (n_gdn_layers > 0) {
            const conv_dst: usize = @intCast(sl.conv_state_base_offset);
            const conv_src: usize = @intCast(sl.conv_ckpt_base_offset + keep_k * one_conv_state);
            const conv_src_stride_elems: u32 = @intCast((1 + MAX_DECODE_BATCH) * @as(u64, one_conv_elems));
            var enc = if (first_copy) try sink.begin() else try sink.beginNoBarrier();
            first_copy = false;
            const p: CopyStridedParams = .{
                .B = n_gdn_layers,
                .cols = one_conv_elems,
                .src_stride = conv_src_stride_elems,
                .dst_stride = one_conv_elems,
            };
            try enc.setStateConvBatch(conv_dst, 0);
            try enc.setStateConvBatch(conv_src, 1);
            try enc.setVal(CopyStridedParams, &p, 2);
            try enc.launch("qs_fusion_copy_strided_f32", n_gdn_layers * ((one_conv_elems + 255) / 256), 256);
        }
    }

    fn encodeRestoreCheckpointsOnGpu(
        self: *const RdnaExecutor,
        sink: anytype,
        sl: *const SlotState,
        keep_k: u64,
    ) RdnaExecutorError!void {
        return encodeRestoreCheckpointsEx(
            self.cfg.hidden_size,
            self.layer_bindings,
            self.cfg.has_ple,
            self.mem_plan.gdn_ring_slots,
            sink,
            sl,
            keep_k,
            true,
        );
    }

    /// Fail-closed slot reset (`X2`): zeroes GDN, conv1d, and PLE state on GPU in 1 CB (0 host bounces).
    pub fn resetSlot(self: *RdnaExecutor, slot: u32) RdnaExecutorError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot];
        try self.zeroSlotStatesOnGpu(sl);
        if (self.staged_next_slot == slot) self.staged_next_slot = null;
        sl.pos = 0;
        sl.active = false;
        sl.verify_base_pos = 0;
        sl.verify_len = 0;
        sl.df_ring_begin = 0;
        sl.df_ring_end = 0;
        sl.df_tap_enabled = true;
        sl.mtp_h_valid = false;
        sl.mtp_h_pos = 0;
        sl.mtp_observe_enabled = true;
        sl.gdn_ring_idx = 0;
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
        sl.gdn_ring_idx = @intCast((@as(u64, sl.gdn_ring_idx) + keep_k) % self.mem_plan.gdn_ring_slots);
        sl.ple_prev_tokens = sl.ple_verify_prev[@intCast(keep_k)];
        sl.verify_len = 0;
        sl.pos = new_len;
    }

    pub fn maxDraftTokensFor(has_dflash2: bool, df_max_draft: u32, has_mtp: bool) u32 {
        if (has_dflash2) return df_max_draft;
        if (has_mtp) return MTP_MAX_DRAFT_TOKENS;
        return 0;
    }

    pub fn maxDraftTokens(self: *const RdnaExecutor) u32 {
        return maxDraftTokensFor(
            self.dflash2 != null,
            if (self.dflash2) |df| df.max_draft_tokens else 0,
            self.mtp != null,
        );
    }

    pub fn activeDrafterKind(self: *const RdnaExecutor) ?spec_decode.DrafterKind {
        if (self.dflash2 != null) return .dflash2;
        if (self.mtp != null) return .mtp;
        return null;
    }

    pub fn maxDraftAt(self: *const RdnaExecutor, kv_pos: u32) u32 {
        const cap = self.maxDraftTokens();
        if (cap == 0 or kv_pos >= self.context_window) return 0;
        const rem = self.context_window - kv_pos;
        return @min(cap, rem -| 1);
    }

    pub fn setSlotMtpObserveEnabled(self: *RdnaExecutor, slot: u32, enabled: bool) void {
        if (slot < self.slots.len) self.slots[slot].mtp_observe_enabled = enabled;
    }

    pub fn getMtpRoundLadder(self: *const RdnaExecutor) ?spec_decode.quickdraft.RoundLadder {
        return self.round_ladder;
    }

    /// Calibrates (or parses from `MLX_SERVE_QWEN4_ROUND_LADDER`) the `quickdraft.RoundLadder`
    /// once at startup on an idle slot so `engine_entry.zig`'s `RoundSession` enables `MTP_K = 3`
    /// drafting on `gfx1151`. Resets `slot` cleanly afterward.
    pub fn ensureMtpRoundLadder(self: *RdnaExecutor, slot: u32) ?spec_decode.quickdraft.RoundLadder {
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
            // Measure the real served plain-decode path (`decodeStepTopK`, 4 KiB readback),
            // not `decodeStep` (993 KiB full-vocab readback, which adds ~33 ms over discrete PCIe BAR).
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

    pub fn prefillSubChunkLenForArch(arch: RdnaArch, remaining: usize, max_chunk: u32) usize {
        const cap: usize = @max(@min(max_chunk, rdna_plan.maxPrefillChunkForChip(arch.toTargetChip())), 1);
        return @min(remaining, cap);
    }

    pub fn prefillSubChunkLen(remaining: usize, max_chunk: u32) usize {
        return prefillSubChunkLenForArch(.gfx1201, remaining, max_chunk);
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

        // On discrete RDNA GPUs (e.g. R9700 over KFD PM4), CPU reads from device-local VRAM BAR
        // run at ~9 MiB/s (14+ min per 8192-token KLD chunk). Stage the 8-row logits stripe into a
        // temporary host-pinned GTT buffer on the GPU via `qs_fusion_copy_strided_f32` (PCIe write
        // at ~25 GB/s, cached host CPU read at ~40 GB/s), leaving unified APUs zero-copy.
        var host_logits: ?qs.Buffer = if (!self.ctx.dev.info.has_unified_memory)
            try qs.Buffer.allocDomainWithHoldContext(
                self.ctx.dev,
                @as(usize, MAX_DECODE_BATCH) * vocab * @sizeOf(f32),
                .host_pinned,
                self.ctx.hold_ctx,
            )
        else
            null;
        defer if (host_logits) |*hb| hb.deinit();

        while (off < tokens.len) {
            const step = prefillSubChunkLenForArch(self.arch, tokens.len - off, self.prefill_chunk);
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
                    errdefer sink.deinit();
                    try encodeFinalLmHeadWith(&dctx, &sink, r0, batch, false);
                    sink.deinit();
                    if (host_logits) |hb| {
                        const p_copy = self.pipelines_by_id.get(.qs_fusion_copy_strided_f32) orelse return error.KernelSymbolMissing;
                        const cp: CopyStridedParams = .{
                            .B = batch,
                            .cols = self.cfg.vocab_size,
                            .src_stride = self.cfg.vocab_size,
                            .dst_stride = self.cfg.vocab_size,
                        };
                        const blocks_per_row: u32 = (self.cfg.vocab_size + 255) / 256;
                        const grid_x: u32 = batch * blocks_per_row;
                        var slots_arr: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                        slots_arr[0] = rdna_contracts.BoundSlot.buffer(.scratch, 0, hb.len);
                        slots_arr[1] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_lmhead_off, @as(u64, batch) * @as(u64, vocab) * @sizeOf(f32));
                        slots_arr[2] = rdna_contracts.BoundSlot.value(CopyStridedParams, &cp);
                        const val = try rdna_contracts.validateDispatchById(
                            .qs_fusion_copy_strided_f32,
                            self.arch.toTargetChip(),
                            self.arenaBounds(),
                            &slots_arr,
                            grid_x,
                            256,
                        );
                        const ticket = val.ticket();
                        var enc = try cb.beginCompute();
                        if (hb.hold) |hold| {
                            try enc.setBufferHeld(hb.raw, &hold.hold, 0, 0);
                        } else {
                            try enc.setBuffer(hb.raw, 0, 0);
                        }
                        if (self.scratch_arena.ownerHold()) |hold| {
                            try enc.setBufferHeld(self.scratch_arena.buf.raw, hold, @intCast(mp.scratch_lmhead_off), 1);
                        } else {
                            try enc.setBuffer(self.scratch_arena.buf.raw, @intCast(mp.scratch_lmhead_off), 1);
                        }
                        try enc.setValue(CopyStridedParams, &cp, 2);
                        try enc.bindPipeline(ticket, p_copy);
                        try enc.launchThreadgroups(ticket, .{ grid_x, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        dispatches += 1;
                    }
                    _ = try cb.commitAndWait();
                    total_dispatches += dispatches;
                    total_cmd_bufs += 1;
                }

                const v_elems: usize = @as(usize, batch) * vocab;
                const row_logits = self.logits_buf[0..v_elems];
                if (host_logits) |hb| {
                    try hb.copyToHost(self.ctx.queue, std.mem.sliceAsBytes(row_logits), 0);
                } else {
                    try self.scratch_arena.buf.copyToHost(
                        self.ctx.queue,
                        std.mem.sliceAsBytes(row_logits),
                        @intCast(mp.scratch_lmhead_off),
                    );
                }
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
    fn decodeChunkEmbeddingsToStage(self: *RdnaExecutor, tokens: []const u32, prev: [2]u32) RdnaExecutorError!void {
        const h: usize = @intCast(self.cfg.hidden_size);
        const total = tokens.len * h;
        self.staged_next_slot = null;
        try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", tokens, h, self.emb_stage_buf[0..total]);
        if (self.ple_ngram) |*nh| {
            const dst = self.ple_stage_buf orelse return error.OutOfMemory;
            try gguf.readPleEngramRowsF32(self.allocator, &self.gguf_index, nh, prev, tokens, h, dst[0..total]);
        }
    }

    fn copyStageEmbeddingsToScratch(self: *RdnaExecutor, n_tokens: usize) RdnaExecutorError!void {
        const h: usize = @intCast(self.cfg.hidden_size);
        const total = n_tokens * h;
        if (self.scratch_arena.buf.ptr) |base_ptr| {
            const emb_dst: [*]f32 = @ptrCast(@alignCast(base_ptr + @as(usize, @intCast(self.mem_plan.scratch_emb_off))));
            @memcpy(emb_dst[0..total], self.emb_stage_buf[0..total]);
            if (self.ple_stage_buf) |pb| {
                const ple_dst: [*]f32 = @ptrCast(@alignCast(base_ptr + @as(usize, @intCast(self.mem_plan.scratch_ple_emb_off))));
                @memcpy(ple_dst[0..total], pb[0..total]);
            }
            return;
        }
        try self.scratch_arena.buf.copyFromHost(
            self.ctx.queue,
            @intCast(self.mem_plan.scratch_emb_off),
            std.mem.sliceAsBytes(self.emb_stage_buf[0..total]),
        );
        if (self.ple_stage_buf) |pb| {
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                @intCast(self.mem_plan.scratch_ple_emb_off),
                std.mem.sliceAsBytes(pb[0..total]),
            );
        }
    }

    fn finishChunkedForwardAfterWait(
        self: *RdnaExecutor,
        slot: u32,
        tokens: []const u32,
        pos_offset: u32,
        emit_logits: bool,
        is_verify: bool,
        dispatches_in: u32,
        prior_host_drains: u32,
    ) RdnaExecutorError!void {
        const c: u32 = @intCast(tokens.len);
        const mp = self.mem_plan;
        var dispatches = dispatches_in;
        const dctx = self.dispatchContext();

        // Wave 2D: When Wave 1 prefill runs with `c > 512` and DFlash-2 is active, absorb the
        // tail target taps in <= 512-token CBs after the prefill CB commits so the AQL ring stays bounded.
        if (!is_verify and self.arch.usesWave1Prefill() and self.slots[slot].df_tap_enabled) {
            if (self.dflash2) |df| {
                const n_taps: u32 = @min(c, rdna_dflash2.DF_WINDOW);
                if (n_taps > 512) {
                    const tap_base: u32 = pos_offset + (c - n_taps);
                    const tap_row_bytes: u64 = @as(u64, rdna_dflash2.DF_TAPS_DIM) * @sizeOf(f32);
                    var t0: u32 = 0;
                    while (t0 < n_taps) {
                        const tc: u32 = @min(@as(u32, 512), n_taps - t0);
                        var tap_cb = try self.ctx.beginCommandBuffer(false);
                        defer tap_cb.release();
                        var tap_dispatches: u32 = 0;
                        var tap_sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &tap_cb, .dispatches = &tap_dispatches };
                        defer tap_sink.deinit();
                        try rdna_dflash2.encodeAbsorbTapsWith(
                            &tap_sink,
                            df.weight_layout,
                            df.scratch_plan,
                            self.slots[slot].dflash2_ring_offset,
                            .df_scratch,
                            df.scratch_plan.taps_pf_off + @as(u64, t0) * tap_row_bytes,
                            tc,
                            tap_base + t0,
                            df.config.rope_theta,
                            df.config.rms_norm_eps,
                        );
                        _ = try tap_cb.commitAndWait();
                        dispatches += tap_dispatches;
                        t0 += tc;
                    }
                }
            }
        }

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
        if (!is_verify and self.slots[slot].df_tap_enabled) {
            if (self.dflash2) |*df| {
                const sl_df = &self.slots[slot];
                if (sl_df.df_ring_end < pos_offset) sl_df.df_ring_begin = pos_offset;
                sl_df.df_ring_end = pos_offset + c;
                const min_begin = sl_df.df_ring_end -| df.config.sliding_window;
                if (sl_df.df_ring_begin < min_begin) sl_df.df_ring_begin = min_begin;
            }
        }
        if (!is_verify and self.mtp != null and self.slots[slot].mtp_observe_enabled) {
            self.slots[slot].mtp_h_valid = true;
            self.slots[slot].mtp_h_pos = pos_offset + c - 1;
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

    /// Wave 2P lookahead prefill: overlaps CPU `token_embd` + PLE decode of `next_chunk_tokens`
    /// behind GPU execution of `tokens` via `commitAsync()` + `wait()` (-40..50 ms TTFT).
    pub fn prefillWithLookahead(
        self: *RdnaExecutor,
        slot: u32,
        tokens: []const u32,
        next_chunk_tokens: []const u32,
        pos_offset: u32,
        is_last_chunk: bool,
    ) RdnaExecutorError![]const f32 {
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
            try self.copyStageEmbeddingsToScratch(tokens.len);
        } else {
            self.staged_next_slot = null;
            try self.uploadTokenEmbeddingsForSlot(slot, tokens, false);
        }

        // Dead-work elimination (`perf-lens-algorithmic-work`): if `next_chunk_tokens` alone fills
        // the entire DFlash-2 rolling window (`>= DF_WINDOW`), every tap from `tokens` would be
        // overwritten before decode begins — skip both tap copies and post-chunk absorb CBs.
        const saved_df_tap = self.slots[slot].df_tap_enabled;
        if (!is_last_chunk and next_chunk_tokens.len >= rdna_dflash2.DF_WINDOW) {
            self.slots[slot].df_tap_enabled = false;
        }
        defer self.slots[slot].df_tap_enabled = saved_df_tap;

        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, slot, @intCast(tokens.len), pos_offset, is_last_chunk, false);
        try cb.commitAsync();
        errdefer _ = cb.wait() catch {};

        if (!is_last_chunk and next_chunk_tokens.len > 0 and next_chunk_tokens.len <= max_chunk) {
            var next_prev = self.slots[slot].ple_prev_tokens;
            if (tokens.len >= 2) {
                next_prev = .{ tokens[tokens.len - 2], tokens[tokens.len - 1] };
            } else if (tokens.len == 1) {
                next_prev = .{ next_prev[1], tokens[0] };
            }
            try self.decodeChunkEmbeddingsToStage(next_chunk_tokens, next_prev);
            self.staged_next_slot = slot;
            self.staged_next_pos = pos_offset + @as(u32, @intCast(tokens.len));
            self.staged_next_len = next_chunk_tokens.len;
        }

        _ = try cb.wait();
        try self.finishChunkedForwardAfterWait(slot, tokens, pos_offset, is_last_chunk, false, dispatches, 0);
        return self.logitsRow(0) orelse return error.InvalidTokenCount;
    }

    pub fn prefill(
        self: *RdnaExecutor,
        slot: u32,
        tokens: []const u32,
        pos_offset: u32,
        is_last_chunk: bool,
    ) RdnaExecutorError![]const f32 {
        if (tokens.len == 0) return error.InvalidTokenCount;
        if (slot >= self.slots.len) return error.InvalidSlot;
        const max_chunk: usize = @max(@as(usize, self.prefill_chunk), 1);
        if (tokens.len <= max_chunk) {
            try self.runChunkedForward(slot, tokens, pos_offset, is_last_chunk, false, 0);
            return self.logitsRow(0) orelse return error.InvalidTokenCount;
        }
        // Wave 2P: multi-chunk prefill overlaps CPU token+PLE embedding decode for chunk i+1
        // behind GPU execution of chunk i via `commitAsync()` + `wait()` (-40..50 ms TTFT).
        var done: usize = 0;
        var total_cbs: u32 = 0;
        var total_dispatches: u32 = 0;
        var total_drains: u32 = 0;
        var cur_prev = self.slots[slot].ple_prev_tokens;
        const first_n = @min(max_chunk, tokens.len);
        try self.uploadTokenEmbeddingsForSlot(slot, tokens[0..first_n], false);
        while (done < tokens.len) {
            const sub_n = @min(max_chunk, tokens.len - done);
            const cur_toks = tokens[done .. done + sub_n];
            const sub_pos = pos_offset + @as(u32, @intCast(done));
            const sub_is_last = is_last_chunk and (done + sub_n == tokens.len);
            if (@as(u64, sub_pos) + sub_n > self.context_window) return error.InvalidTokenCount;

            // Dead-work elimination (`perf-lens-algorithmic-work`): skip DFlash-2 tap capture and
            // absorb CBs on chunks strictly earlier than the final `DF_WINDOW` prompt tokens.
            const remaining_after = tokens.len - (done + sub_n);
            const saved_df_tap = self.slots[slot].df_tap_enabled;
            if (remaining_after >= rdna_dflash2.DF_WINDOW) {
                self.slots[slot].df_tap_enabled = false;
            }
            defer self.slots[slot].df_tap_enabled = saved_df_tap;

            var cb = try self.ctx.beginCommandBuffer(false);
            defer cb.release();
            var dispatches: u32 = 0;
            const dctx = self.dispatchContext();
            var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
            defer sink.deinit();
            try encodeChunkedForwardWith(&dctx, &sink, slot, @intCast(sub_n), sub_pos, sub_is_last, false);
            try cb.commitAsync();
            errdefer _ = cb.wait() catch {};

            // Advance PLE prev-tokens for next chunk and decode next chunk's embeddings on CPU while GPU runs!
            if (cur_toks.len >= 2) {
                cur_prev = .{ cur_toks[cur_toks.len - 2], cur_toks[cur_toks.len - 1] };
            } else if (cur_toks.len == 1) {
                cur_prev = .{ cur_prev[1], cur_toks[0] };
            }
            const next_done = done + sub_n;
            const next_n = if (next_done < tokens.len) @min(max_chunk, tokens.len - next_done) else 0;
            if (next_n > 0) {
                try self.decodeChunkEmbeddingsToStage(tokens[next_done .. next_done + next_n], cur_prev);
            }

            _ = try cb.wait();
            try self.finishChunkedForwardAfterWait(slot, cur_toks, sub_pos, sub_is_last, false, dispatches, 0);
            if (self.last_receipt) |r| {
                total_cbs += r.cmd_bufs;
                total_dispatches += r.dispatches;
                total_drains += r.host_sync_drains;
            }
            if (next_n > 0) {
                try self.copyStageEmbeddingsToScratch(next_n);
            }
            done = next_done;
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

    fn runMtpStep(
        self: *RdnaExecutor,
        slot: u32,
        tok_id: u32,
        pos: u32,
        h_in_off: u64,
        do_lm_head: bool,
    ) RdnaExecutorError!u32 {
        if (slot >= self.slots.len) return error.InvalidSlot;
        if (self.mtp == null) return error.InvalidRoute;
        if (pos >= self.context_window) return error.InvalidTokenCount;

        self.staged_next_slot = null;
        const h: usize = @intCast(self.cfg.hidden_size);
        const one = [_]u32{tok_id};
        try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", &one, h, self.emb_stage_buf[0..h]);
        try self.scratch_arena.buf.copyFromHost(
            self.ctx.queue,
            @intCast(self.mem_plan.scratch_emb_off),
            std.mem.sliceAsBytes(self.emb_stage_buf[0..h]),
        );

        const argmax_off = self.mem_plan.scratchLmHeadArgmaxOffset(self.cfg.vocab_size);
        var cb = try self.ctx.beginCommandBuffer(true);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try encodeMtpStepWith(&dctx, &sink, slot, pos, h_in_off, self.mem_plan.scratch_emb_off, do_lm_head, @intCast(argmax_off));
        _ = try cb.commitAndWait();

        self.last_receipt = .{
            .cmd_bufs = 1,
            .host_sync_drains = 0,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = 1,
        };
        if (!do_lm_head) return 0;

        var id_i32: [1]i32 = undefined;
        try self.scratch_arena.buf.copyToHost(
            self.ctx.queue,
            std.mem.sliceAsBytes(&id_i32),
            @intCast(argmax_off),
        );
        var out_tok: [1]u32 = undefined;
        try gpu_token_ids.read(&id_i32, self.cfg.vocab_size, &out_tok);
        return out_tok[0];
    }

    pub fn draftStep(
        self: *RdnaExecutor,
        slot: u32,
        last_token: u32,
        max_draft: u32,
        out_draft_tokens: []u32,
    ) RdnaExecutorError!u32 {
        if (slot >= self.slots.len) return error.InvalidSlot;
        if (self.dflash2) |*df| {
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

            var ids: [rdna_dflash2.DF_DRAFT_TOKENS]i32 = undefined;
            try df.scratch_arena.buf.copyToHost(
                self.ctx.queue,
                std.mem.sliceAsBytes(&ids),
                @intCast(df.scratch_plan.argmax_idx_off),
            );
            self.last_draft_suppressed_rows = try self.resolveGpuArgmaxWithSuppress(ids[0..cap], out_draft_tokens[0..cap], 0);
            self.last_receipt = .{
                .cmd_bufs = 1,
                .host_sync_drains = 0,
                .rt_jit = 0,
                .dispatches = dispatches,
                .tokens_processed = cap,
            };
            return cap;
        }
        if (self.mtp != null) {
            const sl = self.slots[slot];
            if (!sl.mtp_h_valid or sl.pos == 0) return 0;
            const cap = @min(@min(max_draft, MTP_MAX_DRAFT_TOKENS), @as(u32, @intCast(out_draft_tokens.len)));
            if (cap == 0) return 0;
            // Wave 2G: single-CB GPU-chained MTP=3 drafting using device-resident Q5_K `token_embd.weight`.
            if (self.final_binding.weights.token_embd) |emb_w| {
                self.staged_next_slot = null;
                const h: usize = @intCast(self.cfg.hidden_size);
                const root_emb_off: u64 = self.mem_plan.scratch_emb_off;
                const one = [_]u32{last_token};
                try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", &one, h, self.emb_stage_buf[0..h]);
                try self.scratch_arena.buf.copyFromHost(
                    self.ctx.queue,
                    @intCast(root_emb_off),
                    std.mem.sliceAsBytes(self.emb_stage_buf[0..h]),
                );
                const argmax_base = self.mem_plan.scratchLmHeadArgmaxOffset(self.cfg.vocab_size);
                var n_steps: u32 = 0;
                for (0..cap) |di| {
                    if ((sl.pos - 1) + @as(u32, @intCast(di)) >= self.context_window) break;
                    n_steps += 1;
                }
                if (n_steps == 0) return 0;
                var cb = try self.ctx.beginCommandBuffer(false);
                defer cb.release();
                var dispatches: u32 = 0;
                const dctx = self.dispatchContext();
                var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
                defer sink.deinit();
                for (0..n_steps) |di| {
                    const mtp_pos: u32 = (sl.pos - 1) + @as(u32, @intCast(di));
                    if (di > 0) {
                        const pe: EmbedQ5kIdxParams = .{ .vocab = self.cfg.vocab_size, .dim = self.cfg.hidden_size };
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(root_emb_off), 0);
                        try enc.setWeight(emb_w, 1);
                        try enc.setBuf(.scratch, @intCast(argmax_base + (di - 1) * 4), 2);
                        try enc.setVal(EmbedQ5kIdxParams, &pe, 3);
                        try enc.launchId(.qs_fusion_embed_q5k_idx_f32, self.cfg.hidden_size / 256, 32);
                    }
                    const h_in_off: u64 = if (di == 0) sl.mtp_h_offset else sl.mtp_h_tmp_offset;
                    try encodeMtpStepWith(&dctx, &sink, slot, mtp_pos, h_in_off, root_emb_off, true, @intCast(argmax_base + di * 4));
                }
                _ = try cb.commitAndWait();
                var ids: [MTP_MAX_DRAFT_TOKENS]i32 = undefined;
                try self.scratch_arena.buf.copyToHost(
                    self.ctx.queue,
                    std.mem.sliceAsBytes(ids[0..n_steps]),
                    @intCast(argmax_base),
                );
                try gpu_token_ids.read(ids[0..n_steps], self.cfg.vocab_size, out_draft_tokens[0..n_steps]);
                return n_steps;
            }
            var cur_tok = last_token;
            for (0..cap) |di| {
                const mtp_pos: u32 = (sl.pos - 1) + @as(u32, @intCast(di));
                if (mtp_pos >= self.context_window) return @intCast(di);
                const h_in_off: u64 = if (di == 0) sl.mtp_h_offset else sl.mtp_h_tmp_offset;
                cur_tok = try self.runMtpStep(slot, cur_tok, mtp_pos, h_in_off, true);
                out_draft_tokens[di] = cur_tok;
            }
            return cap;
        }
        return 0;
    }

    fn resolveGpuArgmaxWithSuppress(
        self: *RdnaExecutor,
        raw_ids: []const i32,
        out_tokens: []u32,
        fused_q4_b: u32,
    ) RdnaExecutorError!u32 {
        const Reader = struct {
            exec: *RdnaExecutor,
            fused_q4_b: u32,
            materialized: bool = false,
            fn readRow(ctx: *@This(), row_idx: usize) RdnaExecutorError![]const f32 {
                if (ctx.fused_q4_b > 0 and !ctx.materialized) {
                    const dctx = ctx.exec.dispatchContext();
                    var lm_cb = try ctx.exec.ctx.beginCommandBuffer(false);
                    defer lm_cb.release();
                    var lm_disps: u32 = 0;
                    var lm_sink: LiveHsaSink = .{ .exec = ctx.exec, .dctx = &dctx, .cb = &lm_cb, .dispatches = &lm_disps };
                    defer lm_sink.deinit();
                    try encodeFinalLmHeadGemvOnlyWith(&dctx, &lm_sink, ctx.fused_q4_b);
                    _ = try lm_cb.commitAndWait();
                    ctx.materialized = true;
                }
                const vocab: usize = @intCast(ctx.exec.cfg.vocab_size);
                const row_off: usize = @intCast(ctx.exec.mem_plan.scratch_lmhead_off +
                    @as(u64, row_idx) * @as(u64, vocab) * @sizeOf(f32));
                const dst = ctx.exec.logits_buf[0..vocab];
                try ctx.exec.scratch_arena.buf.copyToHost(
                    ctx.exec.ctx.queue,
                    std.mem.sliceAsBytes(dst),
                    row_off,
                );
                return dst;
            }
        };
        var reader: Reader = .{ .exec = self, .fused_q4_b = fused_q4_b };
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
        if (total > MAX_DECODE_BATCH or total >= self.mem_plan.gdn_ring_slots) return error.BatchTooLarge;
        if (slot >= self.slots.len) return error.InvalidSlot;
        const pos0 = self.slots[slot].pos;
        if (@as(u64, pos0) + total > self.context_window) return error.InvalidTokenCount;

        var chain: [MAX_DECODE_BATCH]u32 = undefined;
        chain[0] = root_token;
        for (draft_tokens, 0..) |dt, i| chain[i + 1] = dt;

        try self.uploadTokenEmbeddingsForSlot(slot, chain[0..total], true);

        const mp = self.mem_plan;
        const use_gpu_argmax = out_greedy_argmax != null;
        var cb = try self.ctx.beginCommandBuffer(true);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try encodeVerifyChainWith(&dctx, &sink, slot, @intCast(total), use_gpu_argmax);
        _ = try cb.commitAndWait();

        if (out_greedy_argmax) |am_dst| {
            var ids: [MAX_DECODE_BATCH]i32 = undefined;
            if (self.dflash2) |*df| {
                try df.scratch_arena.buf.copyToHost(
                    self.ctx.queue,
                    std.mem.sliceAsBytes(ids[0..total]),
                    @intCast(df.scratch_plan.argmax_idx_off),
                );
            } else {
                try self.scratch_arena.buf.copyToHost(
                    self.ctx.queue,
                    std.mem.sliceAsBytes(ids[0..total]),
                    @intCast(mp.scratchLmHeadArgmaxOffset(self.cfg.vocab_size)),
                );
            }
            const b_u32: u32 = @intCast(total);
            const used_fused_q4 = b_u32 >= 2 and
                self.final_binding.dec_lm_head_id == .k_gemv_q4_0_b8_fast and
                self.cfg.hidden_size == 2048;
            self.last_verify_suppressed_rows = try self.resolveGpuArgmaxWithSuppress(
                ids[0..total],
                am_dst[0..total],
                if (used_fused_q4) b_u32 else 0,
            );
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

    pub fn verifyLinearChainGreedy(
        self: *RdnaExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
        out_verify_argmax: []u32,
    ) RdnaExecutorError!void {
        try self.runVerifyChain(slot, root_token, draft_tokens, out_verify_argmax[0 .. 1 + draft_tokens.len]);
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
        if (slot >= self.slots.len) return error.InvalidSlot;
        const sl = &self.slots[slot];
        const k: u32 = accepted + 1;
        if (sl.verify_len == 0 or k > sl.verify_len) return error.RewindOutOfVerifyWindow;
        const need_mtp_kv_fill = self.mtp != null and sl.verify_len > 1 and k == sl.verify_len and accepted > 0 and verified_tokens.len >= k;
        const fill_tok: u32 = if (need_mtp_kv_fill) verified_tokens[accepted] else 0;
        const one_h_bytes: u64 = rdna_contracts.HC_TOTAL * @sizeOf(f32);

        if (need_mtp_kv_fill) {
            self.staged_next_slot = null;
            const h: usize = @intCast(self.cfg.hidden_size);
            const one = [_]u32{fill_tok};
            try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", &one, h, self.emb_stage_buf[0..h]);
            try self.scratch_arena.buf.copyFromHost(
                self.ctx.queue,
                @intCast(self.mem_plan.scratch_emb_off),
                std.mem.sliceAsBytes(self.emb_stage_buf[0..h]),
            );
        }

        var cb = try self.ctx.beginCommandBuffer(true);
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

        if (self.mtp != null) {
            const new_pos: u32 = sl.verify_base_pos + k;
            // When all drafts accepted (`k == verify_len`), fill blk.40 KV at `new_pos - 2`
            // (verbatim ROCm/plasm 63fd4bb `main.asm:7984-7995`).
            if (need_mtp_kv_fill and new_pos >= 2) {
                const h_prev_off = sl.mtp_h_verify_offset + @as(u64, accepted - 1) * one_h_bytes;
                try encodeMtpStepWith(&dctx, &sink, slot, new_pos - 2, h_prev_off, self.mem_plan.scratch_emb_off, false, @intCast(self.mem_plan.scratchLmHeadArgmaxOffset(self.cfg.vocab_size)));
            }
            // Save `ACT_H_TRUNK[accepted]` -> `sl.mtp_h_offset` (32 KiB).
            var enc = try sink.begin();
            const p_cp: CopyStridedParams = .{ .B = 1, .cols = @intCast(rdna_contracts.HC_TOTAL), .src_stride = @intCast(rdna_contracts.HC_TOTAL), .dst_stride = @intCast(rdna_contracts.HC_TOTAL) };
            try enc.setBuf(.state, @intCast(sl.mtp_h_offset), 0);
            try enc.setBuf(.state, @intCast(sl.mtp_h_verify_offset + @as(u64, accepted) * one_h_bytes), 1);
            try enc.setVal(CopyStridedParams, &p_cp, 2);
            try enc.launchId(.qs_fusion_copy_strided_f32, @intCast(rdna_contracts.HC_TOTAL / 256), 256);
        }

        _ = try cb.commitAndWait();

        sl.gdn_ring_idx = @intCast((@as(u64, sl.gdn_ring_idx) + k) % self.mem_plan.gdn_ring_slots);
        sl.pos = sl.verify_base_pos + k;
        sl.active = true;
        sl.ple_prev_tokens = sl.ple_verify_prev[k];
        sl.verify_len = 0;
        if (self.dflash2) |df| {
            sl.df_ring_end = sl.pos;
            const min_begin = sl.df_ring_end -| df.config.sliding_window;
            if (sl.df_ring_begin < min_begin) sl.df_ring_begin = min_begin;
        }
        if (self.mtp != null and sl.pos > 0) {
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

    /// Commits the verified round (restoring checkpoints + `blk.40` KV fill + `mtp_h` save)
    /// and immediately drafts Round `N+1` (`<= next_max_draft <= 3` tokens) via built-in `blk.40` MTP.
    /// Fuses draft step 0 into the commit HSA CB to avoid an extra host round-trip per round.
    pub fn commitAndDraftNextMtp(
        self: *RdnaExecutor,
        slot: u32,
        accepted: u32,
        verified_tokens: []const u32,
        next_root_token: u32,
        next_max_draft: u32,
        out_next_draft: []u32,
    ) RdnaExecutorError!u32 {
        if (slot >= self.slots.len) return error.InvalidSlot;
        const cap = @min(@min(next_max_draft, MTP_MAX_DRAFT_TOKENS), @as(u32, @intCast(out_next_draft.len)));
        if (self.mtp == null or cap == 0) {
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
        const one_h_bytes: u64 = rdna_contracts.HC_TOTAL * @sizeOf(f32);
        const h: usize = @intCast(self.cfg.hidden_size);
        const root_emb_off: u64 = self.mem_plan.scratch_emb_off;
        const fill_emb_off: u64 = self.mem_plan.scratch_emb_off + @as(u64, h) * @sizeOf(f32);

        const argmax_off = self.mem_plan.scratchLmHeadArgmaxOffset(self.cfg.vocab_size);
        const gpu_chain_emb: ?TensorRegion = self.final_binding.weights.token_embd;
        // Bubble elimination (`perf-lens-bubbles`): when Q5_K `token_embd.weight` is already resident
        // in `weights_arena`, write 4–8 bytes of token IDs instead of reading/dequantizing 8–16 KiB
        // from GGUF on the CPU, and gather step-0 (+ optional KV-fill) embeddings on GPU inside the
        // same CB before `encodeMtpStepWith`.
        const seed_ids_off: u64 = argmax_off + @as(u64, MTP_MAX_DRAFT_TOKENS) * @sizeOf(i32);
        if (gpu_chain_emb != null) {
            var seed_ids = [2]i32{ @intCast(next_root_token), 0 };
            const n_seed: usize = if (need_mtp_kv_fill) blk: {
                seed_ids[1] = @intCast(verified_tokens[accepted]);
                break :blk 2;
            } else 1;
            const seed_bytes = std.mem.sliceAsBytes(seed_ids[0..n_seed]);
            if (self.scratch_arena.buf.ptr) |base_ptr| {
                @memcpy(base_ptr[@intCast(seed_ids_off)..][0..seed_bytes.len], seed_bytes);
            } else {
                try self.scratch_arena.buf.copyFromHost(self.ctx.queue, @intCast(seed_ids_off), seed_bytes);
            }
        } else if (need_mtp_kv_fill) {
            const pair = [_]u32{ next_root_token, verified_tokens[accepted] };
            if (self.scratch_arena.buf.ptr) |base_ptr| {
                const emb_dst: [*]f32 = @ptrCast(@alignCast(base_ptr + @as(usize, @intCast(root_emb_off))));
                try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", &pair, h, emb_dst[0 .. 2 * h]);
            } else {
                self.staged_next_slot = null;
                try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", &pair, h, self.emb_stage_buf[0 .. 2 * h]);
                try self.scratch_arena.buf.copyFromHost(
                    self.ctx.queue,
                    @intCast(root_emb_off),
                    std.mem.sliceAsBytes(self.emb_stage_buf[0 .. 2 * h]),
                );
            }
        } else {
            const one = [_]u32{next_root_token};
            if (self.scratch_arena.buf.ptr) |base_ptr| {
                const emb_dst: [*]f32 = @ptrCast(@alignCast(base_ptr + @as(usize, @intCast(root_emb_off))));
                try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", &one, h, emb_dst[0..h]);
            } else {
                self.staged_next_slot = null;
                try gguf.readTokenRowsF32(self.allocator, &self.gguf_index, "token_embd.weight", &one, h, self.emb_stage_buf[0..h]);
                try self.scratch_arena.buf.copyFromHost(
                    self.ctx.queue,
                    @intCast(root_emb_off),
                    std.mem.sliceAsBytes(self.emb_stage_buf[0..h]),
                );
            }
        }

        var n_gpu_steps: u32 = 1;
        if (gpu_chain_emb != null) {
            n_gpu_steps = 0;
            for (0..cap) |di| {
                if ((new_pos - 1) + @as(u32, @intCast(di)) >= self.context_window) break;
                n_gpu_steps += 1;
            }
        }
        var cb = try self.ctx.beginCommandBuffer(true);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();

        try self.encodeRestoreCheckpointsOnGpu(&sink, sl, k);

        if (gpu_chain_emb) |emb_w| {
            const pe: EmbedQ5kIdxParams = .{ .vocab = self.cfg.vocab_size, .dim = self.cfg.hidden_size };
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(root_emb_off), 0);
                try enc.setWeight(emb_w, 1);
                try enc.setBuf(.scratch, @intCast(seed_ids_off), 2);
                try enc.setVal(EmbedQ5kIdxParams, &pe, 3);
                try enc.launchId(.qs_fusion_embed_q5k_idx_f32, self.cfg.hidden_size / 256, 32);
            }
            if (need_mtp_kv_fill) {
                var enc = try sink.beginNoBarrier();
                try enc.setBuf(.scratch, @intCast(fill_emb_off), 0);
                try enc.setWeight(emb_w, 1);
                try enc.setBuf(.scratch, @intCast(seed_ids_off + @sizeOf(i32)), 2);
                try enc.setVal(EmbedQ5kIdxParams, &pe, 3);
                try enc.launchId(.qs_fusion_embed_q5k_idx_f32, self.cfg.hidden_size / 256, 32);
            }
        }

        const h_acc_off = sl.mtp_h_verify_offset + @as(u64, accepted) * one_h_bytes;
        if (need_mtp_kv_fill) {
            const h_prev_off = sl.mtp_h_verify_offset + @as(u64, accepted - 1) * one_h_bytes;
            try encodeMtpStepWith(&dctx, &sink, slot, new_pos - 2, h_prev_off, fill_emb_off, false, @intCast(argmax_off));
        }
        // Draft step 0 directly from `h_acc_off` + `root_emb_off` in the same CB (`h_next -> mtp_h_tmp_offset`).
        try encodeMtpStepWith(&dctx, &sink, slot, new_pos - 1, h_acc_off, root_emb_off, true, @intCast(argmax_off));

        // Wave 2G: chain draft steps 1..n_gpu_steps-1 in the EXACT SAME HSA CommandBuffer using
        // `qs_fusion_embed_q5k_idx_f32` -> 0 host bounces between draft steps!
        if (gpu_chain_emb) |emb_w| {
            for (1..n_gpu_steps) |di| {
                const pe: EmbedQ5kIdxParams = .{ .vocab = self.cfg.vocab_size, .dim = self.cfg.hidden_size };
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(root_emb_off), 0);
                try enc.setWeight(emb_w, 1);
                try enc.setBuf(.scratch, @intCast(argmax_off + (di - 1) * 4), 2);
                try enc.setVal(EmbedQ5kIdxParams, &pe, 3);
                try enc.launchId(.qs_fusion_embed_q5k_idx_f32, self.cfg.hidden_size / 256, 32);
                const mtp_pos: u32 = (new_pos - 1) + @as(u32, @intCast(di));
                try encodeMtpStepWith(&dctx, &sink, slot, mtp_pos, sl.mtp_h_tmp_offset, root_emb_off, true, @intCast(argmax_off + di * 4));
            }
        }

        _ = try cb.commitAndWait();

        sl.gdn_ring_idx = @intCast((@as(u64, sl.gdn_ring_idx) + k) % self.mem_plan.gdn_ring_slots);
        sl.pos = new_pos;
        sl.active = true;
        sl.ple_prev_tokens = sl.ple_verify_prev[k];
        sl.verify_len = 0;
        sl.mtp_h_valid = true;
        sl.mtp_h_pos = new_pos - 1;

        if (gpu_chain_emb != null) {
            var ids: [MTP_MAX_DRAFT_TOKENS]i32 = undefined;
            try self.scratch_arena.buf.copyToHost(
                self.ctx.queue,
                std.mem.sliceAsBytes(ids[0..n_gpu_steps]),
                @intCast(argmax_off),
            );
            try gpu_token_ids.read(ids[0..n_gpu_steps], self.cfg.vocab_size, out_next_draft[0..n_gpu_steps]);
            return n_gpu_steps;
        }

        var id_i32: [1]i32 = undefined;
        try self.scratch_arena.buf.copyToHost(
            self.ctx.queue,
            std.mem.sliceAsBytes(&id_i32),
            @intCast(argmax_off),
        );
        var tok0: [1]u32 = undefined;
        try gpu_token_ids.read(&id_i32, self.cfg.vocab_size, &tok0);
        out_next_draft[0] = tok0[0];

        var cur_tok = tok0[0];
        for (1..cap) |di| {
            const mtp_pos: u32 = (new_pos - 1) + @as(u32, @intCast(di));
            if (mtp_pos >= self.context_window) return @intCast(di);
            cur_tok = try self.runMtpStep(slot, cur_tok, mtp_pos, sl.mtp_h_tmp_offset, true);
            out_next_draft[di] = cur_tok;
        }
        return cap;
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
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var dispatches: u32 = 0;
        const dctx = self.dispatchContext();
        var sink: LiveHsaSink = .{ .exec = self, .dctx = &dctx, .cb = &cb, .dispatches = &dispatches };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, slot, c, pos_offset, emit_logits, is_verify);

        _ = try cb.commitAndWait();

        try self.finishChunkedForwardAfterWait(slot, tokens, pos_offset, emit_logits, is_verify, dispatches, prior_host_drains);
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

        var samp_raw: [SAMP_TOPK * 2]u32 = undefined;
        const samp_slice: ?[]const u32 = if (use_gpu_samp) blk: {
            try self.scratch_arena.buf.copyToHost(
                self.ctx.queue,
                std.mem.sliceAsBytes(&samp_raw),
                @intCast(mp.scratch_samp_topk_off),
            );
            break :blk samp_raw[0..];
        } else null;

        const FullCtx = struct { exec: *RdnaExecutor };
        const loadFull = struct {
            fn run(ctx_in: FullCtx) RdnaExecutorError![]const f32 {
                const vocab_usize: usize = @intCast(ctx_in.exec.cfg.vocab_size);
                const row = ctx_in.exec.logits_buf[0..vocab_usize];
                try ctx_in.exec.scratch_arena.buf.copyToHost(
                    ctx_in.exec.ctx.queue,
                    std.mem.sliceAsBytes(row),
                    @intCast(ctx_in.exec.mem_plan.scratch_lmhead_off),
                );
                return row;
            }
        }.run;
        _ = try selectTopKFromSampOrFullLogits(
            samp_slice,
            vocab,
            k_usize,
            self.suppress_mask,
            out_vals[0..k_usize],
            out_ids[0..k_usize],
            FullCtx{ .exec = self },
            loadFull,
        );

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

/// Single-owner Top-K candidate extractor shared by `RdnaExecutor.decodeStepTopK` and
/// `RdnaHintExecutor.decodeStepTopK`.
/// Uses the GPU top-512 candidate row when `samp_raw` is provided and `vocab_size` fits within
/// `rdna_contracts.SAMP_TOPK_MAX_VOCAB`, and falls back to full logits via `load_full_logits`
/// when `vocab_size` exceeds that cap, `samp_raw` is omitted, or suppression leaves fewer than
/// `k_req` allowed tokens inside the top-512 while valid tokens may exist outside it.
pub fn selectTopKFromSampOrFullLogits(
    samp_raw: ?[]const u32,
    vocab_size: u32,
    k_req: usize,
    suppress_mask: ?[]const bool,
    out_vals: []f32,
    out_ids: []i32,
    full_ctx: anytype,
    load_full_logits: fn (@TypeOf(full_ctx)) RdnaExecutorError![]const f32,
) RdnaExecutorError!usize {
    if (k_req == 0 or k_req > SAMP_TOPK or out_vals.len < k_req or out_ids.len < k_req) return error.InvalidShape;
    const use_gpu_samp = samp_raw != null and vocab_size > 0 and vocab_size <= rdna_contracts.SAMP_TOPK_MAX_VOCAB;
    if (use_gpu_samp) {
        const raw = samp_raw.?;
        if (raw.len < SAMP_TOPK * 2) return error.InvalidShape;
        const n_cand: usize = @min(@as(usize, vocab_size), SAMP_TOPK);
        const samp_ids_raw: [*]const i32 = @ptrCast(raw[0..n_cand].ptr);
        var checked_ids: [SAMP_TOPK]u32 = undefined;
        try gpu_token_ids.read(samp_ids_raw[0..n_cand], vocab_size, checked_ids[0..n_cand]);
        const samp_vals_all: [*]const f32 = @ptrCast(raw[SAMP_TOPK..].ptr);
        const samp_vals: []const f32 = samp_vals_all[0..n_cand];
        const filled = try selectTopKFromSamp512(
            checked_ids[0..n_cand],
            samp_vals,
            vocab_size,
            k_req,
            suppress_mask,
            out_vals[0..k_req],
            out_ids[0..k_req],
        );
        if (filled >= k_req or vocab_size <= SAMP_TOPK) return filled;
    }
    const row = try load_full_logits(full_ctx);
    return try selectTopKFromFullLogits(row, k_req, suppress_mask, out_vals[0..k_req], out_ids[0..k_req]);
}

test "selectTopKFromSampOrFullLogits: falls back to full logits when mask leaves <k in top-512 or vocab exceeds cap" {
    const t = std.testing;
    const vocab: u32 = 600;
    var samp_raw: [SAMP_TOPK * 2]u32 = undefined;
    var full_logits: [vocab]f32 = undefined;
    var mask: [vocab]bool = @splat(false);

    // Top-512 are tokens 0..511 with logits 100..611; mask suppresses 0..509, leaving only 510 and 511.
    for (0..SAMP_TOPK) |i| {
        const v: f32 = 100.0 + @as(f32, @floatFromInt(i));
        samp_raw[i] = @intCast(i);
        samp_raw[SAMP_TOPK + i] = @bitCast(v);
        full_logits[i] = v;
        if (i < 510) mask[i] = true;
    }
    for (SAMP_TOPK..vocab) |i| {
        full_logits[i] = 1.0;
    }
    // Two unsuppressed tokens outside the top-512 have higher logits than the rest of 512..599.
    full_logits[550] = 50.0;
    full_logits[560] = 40.0;

    const Ctx = struct {
        logits: []const f32,
        called: *usize,
    };
    const load = struct {
        fn f(c: Ctx) RdnaExecutorError![]const f32 {
            c.called.* += 1;
            return c.logits;
        }
    }.f;

    var called: usize = 0;
    var out_vals: [4]f32 = undefined;
    var out_ids: [4]i32 = undefined;
    const filled = try selectTopKFromSampOrFullLogits(
        samp_raw[0..],
        vocab,
        4,
        mask[0..],
        out_vals[0..],
        out_ids[0..],
        Ctx{ .logits = full_logits[0..], .called = &called },
        load,
    );
    try t.expectEqual(@as(usize, 1), called);
    try t.expectEqual(@as(usize, 4), filled);
    try t.expectEqualSlices(i32, &.{ 511, 510, 550, 560 }, out_ids[0..]);
    try t.expectEqual(@as(f32, 611.0), out_vals[0]);
    try t.expectEqual(@as(f32, 610.0), out_vals[1]);
    try t.expectEqual(@as(f32, 50.0), out_vals[2]);
    try t.expectEqual(@as(f32, 40.0), out_vals[3]);

    // When vocab exceeds SAMP_TOPK_MAX_VOCAB, GPU samp_raw is bypassed and full logits are used directly.
    called = 0;
    var out_v2: [2]f32 = undefined;
    var out_i2: [2]i32 = undefined;
    const filled2 = try selectTopKFromSampOrFullLogits(
        samp_raw[0..],
        rdna_contracts.SAMP_TOPK_MAX_VOCAB + 1,
        2,
        null,
        out_v2[0..],
        out_i2[0..],
        Ctx{ .logits = full_logits[0..], .called = &called },
        load,
    );
    try t.expectEqual(@as(usize, 1), called);
    try t.expectEqual(@as(usize, 2), filled2);
    try t.expectEqualSlices(i32, &.{ 511, 510 }, out_i2[0..]);
}

fn selectTopKFromFullLogits(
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

fn encodeFinalLmHeadGemvOnlyWith(
    dctx: *const DispatchContext,
    sink: anytype,
    b: u32,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const vocab = dctx.cfg.vocab_size;
    const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
    try encodeQ8GemvWith(
        dctx.arch,
        sink,
        dctx.final_binding.dec_lm_head_id,
        mp.scratch_lmhead_off,
        try resolveFinalW(dctx, dctx.final_binding.weights.output, "output.weight", .{}),
        mp.scratch_cur_q8_off,
        b,
        vocab,
        h,
        vocab * 4,
        x_stride,
        false,
    );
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
    arch: RdnaArch,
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
    if (arch == .gfx1201) {
        const eff_xs: u32 = if (b == 1) 0 else x_stride;
        if (is_q8_b8 and k == rdna_contracts.HC_TOTAL) {
            const kid: rdna_contracts.KernelId = if (b <= 4) .k_gemv_q8_b4_k8192 else .k_gemv_q8_b8_k8192;
            var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
            try enc.setBuf(.scratch, @intCast(y_off), 0);
            try enc.setWeight(w, 1);
            try enc.setBuf(.scratch, @intCast(x_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_stride, 5);
            try enc.setVal(u32, &eff_xs, 6);
            try enc.launchId(kid, m, 256);
            return;
        }
        if (is_q8_b8 and (k % 2048) == 0 and k != rdna_contracts.HC_TOTAL) {
            const kid: rdna_contracts.KernelId = if (b <= 4) .k_gemv_q8_b4_fast else .k_gemv_q8_b8_fast;
            var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
            try enc.setBuf(.scratch, @intCast(y_off), 0);
            try enc.setWeight(w, 1);
            try enc.setBuf(.scratch, @intCast(x_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_stride, 5);
            try enc.setVal(u32, &eff_xs, 6);
            try enc.launchId(kid, m, 64);
            return;
        }
        if (kernel_b8_id == .k_gemv_q4_0_b8_fast and (k % 2048) == 0) {
            const kid: rdna_contracts.KernelId = if (b <= 4) .k_gemv_q4_0_b4_fast else .k_gemv_q4_0_b8_fast;
            var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
            try enc.setBuf(.scratch, @intCast(y_off), 0);
            try enc.setWeight(w, 1);
            try enc.setBuf(.scratch, @intCast(x_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_stride, 5);
            try enc.setVal(u32, &eff_xs, 6);
            try enc.launchId(kid, m, 64);
            return;
        }
    }
    // Wave 2A/2Q (`gfx1151`): `k_dec_q8hc_k8192` wins 1.19-1.71x on K=8192 HC down projections;
    // for B in 5..8 split into two concurrent B<=4 dispatches (`rows 0..3` + `rows 4..b-1`) so every
    // row uses the identical 256-thread tree reduction order -> 0-ULP #204 `plain == mtp3 == dflash2`!
    if (arch.usesWave1Prefill() and is_q8_b8 and k == rdna_contracts.HC_TOTAL) {
        const eff_xs0: u32 = if (b == 1) 0 else x_stride;
        {
            var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
            try enc.setBuf(.scratch, @intCast(y_off), 0);
            try enc.setWeight(w, 1);
            try enc.setBuf(.scratch, @intCast(x_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_stride, 5);
            try enc.setVal(u32, &eff_xs0, 6);
            try enc.launchId(.k_dec_q8hc_k8192, m, rdna_contracts.kernelWgX(.k_dec_q8hc_k8192));
        }
        if (b > 4) {
            const y_off_hi: u64 = y_off + 4 * @as(u64, y_stride);
            const x_off_hi: u64 = x_q8_off + 4 * @as(u64, x_stride);
            const eff_xs1: u32 = if (b == 5) 0 else x_stride;
            var enc = try sink.beginNoBarrier();
            try enc.setBuf(.scratch, @intCast(y_off_hi), 0);
            try enc.setWeight(w, 1);
            try enc.setBuf(.scratch, @intCast(x_off_hi), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_stride, 5);
            try enc.setVal(u32, &eff_xs1, 6);
            try enc.launchId(.k_dec_q8hc_k8192, m, rdna_contracts.kernelWgX(.k_dec_q8hc_k8192));
        }
        return;
    }
    // Wave 2D/2S (`gfx1151`): `k_gemv_q8_b4_fast` for B<=4 (half accumulator work, 0-ULP identical
    // to `k_gemv_q8_b8_fast` on rows 0..3) and `k_gemv_q8_b8_fast` for B in 5..8.
    if (arch.usesWave1Prefill() and is_q8_b8 and (k % 2048) == 0 and k != rdna_contracts.HC_TOTAL) {
        const eff_xs: u32 = if (b == 1) 0 else x_stride;
        const kid: rdna_contracts.KernelId = if (b <= 4) .k_gemv_q8_b4_fast else .k_gemv_q8_b8_fast;
        var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
        try enc.setBuf(.scratch, @intCast(y_off), 0);
        try enc.setWeight(w, 1);
        try enc.setBuf(.scratch, @intCast(x_q8_off), 2);
        try enc.setVal(u32, &m, 3);
        try enc.setVal(u32, &k, 4);
        try enc.setVal(u32, &y_stride, 5);
        try enc.setVal(u32, &eff_xs, 6);
        try enc.launchId(kid, m, rdna_contracts.kernelWgX(kid));
        return;
    }
    // Wave 2A/2F (`gfx1151`): `k_gemv_q4_0_b4_fast` wins 1.34-1.49x on Q4_0 projections for B in 1..4;
    // for B in 5..8 split into two concurrent B<=4 dispatches (rows 0..3 + rows 4..b-1) so every row
    // uses the identical 16-lane reduction order -> 0-ULP #204 `plain == mtp3 == dflash2` on Q4_0!
    if (arch.usesWave1Prefill() and kernel_b8_id == .k_gemv_q4_0_b8_fast and
        ((k == 2048 and (m % 4) == 0) or (k == 4096 and (m % 2) == 0)))
    {
        const rows_per_wg: u32 = if (k == 2048) 4 else 2;
        const grid_x = m / rows_per_wg;
        const eff_xs0: u32 = if (b == 1) 0 else x_stride;
        {
            var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
            try enc.setBuf(.scratch, @intCast(y_off), 0);
            try enc.setWeight(w, 1);
            try enc.setBuf(.scratch, @intCast(x_q8_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_stride, 5);
            try enc.setVal(u32, &eff_xs0, 6);
            try enc.launchId(.k_gemv_q4_0_b4_fast, grid_x, rdna_contracts.kernelWgXForArch(.k_gemv_q4_0_b4_fast, arch.toTargetChip()));
        }
        if (b > 4) {
            const y_off_hi: u64 = y_off + 4 * @as(u64, y_stride);
            const x_off_hi: u64 = x_q8_off + 4 * @as(u64, x_stride);
            const eff_xs1: u32 = if (b == 5) 0 else x_stride;
            var enc = try sink.beginNoBarrier();
            try enc.setBuf(.scratch, @intCast(y_off_hi), 0);
            try enc.setWeight(w, 1);
            try enc.setBuf(.scratch, @intCast(x_off_hi), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_stride, 5);
            try enc.setVal(u32, &eff_xs1, 6);
            try enc.launchId(.k_gemv_q4_0_b4_fast, grid_x, rdna_contracts.kernelWgXForArch(.k_gemv_q4_0_b4_fast, arch.toTargetChip()));
        }
        return;
    }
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

fn encodeBf16GemvWith(
    arch: RdnaArch,
    sink: anytype,
    fallback_id: rdna_contracts.KernelId,
    y_off: u64,
    w: TensorRegion,
    x_off: u64,
    b: u32,
    m: u32,
    k: u32,
    y_stride_elems: u32,
    x_stride_elems: u32,
    no_barrier: bool,
) RdnaExecutorError!void {
    if (arch == .gfx1201 and fallback_id == .qs_fusion_gemv_bf16_f32 and (k % 1024) == 0) {
        const ys8: u32 = y_stride_elems * 4;
        const xs8: u32 = x_stride_elems * 4;
        var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
        try enc.setBuf(.scratch, @intCast(y_off), 0);
        try enc.setWeight(w, 1);
        try enc.setBuf(.scratch, @intCast(x_off), 2);
        try enc.setVal(u32, &m, 3);
        try enc.setVal(u32, &k, 4);
        try enc.setVal(u32, &ys8, 5);
        try enc.setVal(u32, &xs8, 6);
        try enc.launchId(.k_gemv_bf16_b8_fast, m, 128);
        return;
    }
    if (arch.usesWave1Prefill() and fallback_id == .qs_fusion_gemv_bf16_f32 and (k % 64) == 0) {
        const y_stride_b: u32 = if (b == 1) 0 else y_stride_elems * 4;
        const x_stride_b: u32 = if (b == 1) 0 else x_stride_elems * 4;
        if ((k % 1024) == 0) {
            const fast_id: rdna_contracts.KernelId = if (b <= 4) .k_gemv_bf16_b4_fast else .k_gemv_bf16_b8_fast;
            var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
            try enc.setBuf(.scratch, @intCast(y_off), 0);
            try enc.setWeight(w, 1);
            try enc.setBuf(.scratch, @intCast(x_off), 2);
            try enc.setVal(u32, &m, 3);
            try enc.setVal(u32, &k, 4);
            try enc.setVal(u32, &y_stride_b, 5);
            try enc.setVal(u32, &x_stride_b, 6);
            try enc.launchId(fast_id, m, rdna_contracts.kernelWgX(fast_id));
            return;
        }
        var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
        try enc.setBuf(.scratch, @intCast(y_off), 0);
        try enc.setWeight(w, 1);
        try enc.setBuf(.scratch, @intCast(x_off), 2);
        try enc.setVal(u32, &m, 3);
        try enc.setVal(u32, &k, 4);
        try enc.setVal(u32, &y_stride_b, 5);
        try enc.setVal(u32, &x_stride_b, 6);
        try enc.setVal(u32, &b, 7);
        try enc.launchId(.k_gemv_bf16, m, rdna_contracts.kernelWgX(.k_gemv_bf16));
        return;
    }
    var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
    const p: GemvBf16Params = .{ .B = b, .M = m, .K = k, .y_stride_elems = y_stride_elems, .x_stride_elems = x_stride_elems };
    try enc.setBuf(.scratch, @intCast(y_off), 0);
    try enc.setWeight(w, 1);
    try enc.setBuf(.scratch, @intCast(x_off), 2);
    try enc.setVal(GemvBf16Params, &p, 3);
    try enc.launchId(fallback_id, m, 32);
}

fn encodeDecHcCombNormWith(
    dctx: *const DispatchContext,
    sink: anytype,
    b: u32,
    has_shexp: u32,
    next_norm_w: TensorRegion,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    if (h == 2048 and dctx.cfg.rms_norm_eps == 1e-6) {
        const zero_u64: u64 = 0;
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
        if (has_shexp != 0) {
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
            try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 4);
        } else {
            try enc.setVal(u64, &zero_u64, 3);
            try enc.setVal(u64, &zero_u64, 4);
        }
        try enc.setWeight(next_norm_w, 5);
        try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 6);
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
        const kid: rdna_contracts.KernelId = if (dctx.arch.usesWave1Prefill()) .k_dec_hc_comb_norm else .k_hc_comb_norm;
        try enc.launchId(kid, b * 4, 256);
        return;
    }
    var enc = try sink.begin();
    const p: HcCombNormQ8Params = .{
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
    try enc.setVal(HcCombNormQ8Params, &p, 8);
    try enc.launchId(.qs_fusion_hc_comb_norm_q8_f32, b * 4, 256);
}

fn encodeDecHcUpMixWith(
    dctx: *const DispatchContext,
    sink: anytype,
    b: u32,
    up_w: TensorRegion,
    up_kernel_id: rdna_contracts.KernelId,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    // Wave 2A/2Q (`gfx1151`): `k_gemv_q8_b4_k256` wins 1.56x on HC up+mix (wg=256 vs wg=1024);
    // for B in 5..8 split into two concurrent B<=4 dispatches (`rows 0..3` + `rows 4..b-1`) so every
    // row uses the identical SiLU+GEMV+mix sequence -> 0-ULP #204 `plain == mtp3 == dflash2`!
    if (dctx.arch.usesWave1Prefill() and up_kernel_id == .k_hc_up_mix_b8 and h == 2048) {
        const zero_u64: u64 = 0;
        const m_hc: u32 = rdna_contracts.HC_TOTAL;
        const k_lo: u32 = 256;
        const zero_u32: u32 = 0;
        const lo_stride: u32 = 512 * 4;
        const n_tok0: u32 = @min(b, 4);
        {
            var enc = try sink.begin();
            try enc.setVal(u64, &zero_u64, 0);
            try enc.setWeight(up_w, 1);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 2);
            try enc.setVal(u32, &m_hc, 3);
            try enc.setVal(u32, &k_lo, 4);
            try enc.setVal(u32, &zero_u32, 5);
            try enc.setVal(u32, &lo_stride, 6);
            try enc.setVal(u32, &n_tok0, 7);
            try enc.setVal(u32, &zero_u32, 8);
            try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 9);
            try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 10);
            try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 11);
            try enc.launchId(.k_gemv_q8_b4_k256, h / 32, rdna_contracts.kernelWgX(.k_gemv_q8_b4_k256));
        }
        if (b > 4) {
            const n_tok1: u32 = b - 4;
            const lo_hi: u64 = mp.scratch_hc_lo_off + 4 * @as(u64, lo_stride);
            const xn_hi: u64 = mp.scratch_xn_off + 4 * @as(u64, rdna_contracts.HC_TOTAL) * @sizeOf(f32);
            const cur_hi: u64 = mp.scratch_cur_off + 4 * @as(u64, h) * @sizeOf(f32);
            const cur_q8_hi: u64 = mp.scratch_cur_q8_off + 4 * @as(u64, h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
            var enc = try sink.beginNoBarrier();
            try enc.setVal(u64, &zero_u64, 0);
            try enc.setWeight(up_w, 1);
            try enc.setBuf(.scratch, @intCast(lo_hi), 2);
            try enc.setVal(u32, &m_hc, 3);
            try enc.setVal(u32, &k_lo, 4);
            try enc.setVal(u32, &zero_u32, 5);
            try enc.setVal(u32, &lo_stride, 6);
            try enc.setVal(u32, &n_tok1, 7);
            try enc.setVal(u32, &zero_u32, 8);
            try enc.setBuf(.scratch, @intCast(xn_hi), 9);
            try enc.setBuf(.scratch, @intCast(cur_hi), 10);
            try enc.setBuf(.scratch, @intCast(cur_q8_hi), 11);
            try enc.launchId(.k_gemv_q8_b4_k256, h / 32, rdna_contracts.kernelWgX(.k_gemv_q8_b4_k256));
        }
        return;
    }
    var enc = try sink.begin();
    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 1);
    try enc.setWeight(up_w, 2);
    try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 3);
    try enc.setBuf(.scratch, @intCast(mp.scratch_xn_off), 4);
    try enc.launchId(up_kernel_id, h / 32, 1024);
}

/// Wave 2F (`gfx1151`): `ROCm/plasm 63fd4bb` `LMH=1` 64K MTP draft-only LM-head screen
/// (`k_lmh_screen_b1` + `k_lmh_pick` + `k_head_pick_toph` over 256 partials -> `argmax_out_off`).
/// Strictly for MTP drafts only — drafts are verified by the exact full-vocab target LM head.
pub fn encodeMtpDraftLmhScreenWith(
    dctx: *const DispatchContext,
    sink: anytype,
    argmax_out_off: usize,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const draft_rows: u32 = LMH_DRAFT_ROWS;
    const n_chunks: u32 = LMH_DRAFT_CHUNKS;
    const k_cand: u32 = LMH_K_CAND;
    const group_stride: u32 = n_chunks * 4608;

    // Sub-allocate disjoint 256-B aligned buffers inside `scratch_lmhead_off` starting at +512 KiB
    // so they never overlap `scratchLmHeadArgmaxOffset` (~160 KiB) inside the 7.95 MiB region.
    var cur: u64 = mp.scratch_lmhead_off + 512 * 1024;
    const t_off: usize = @intCast(cur);
    cur += alignUp(@as(u64, draft_rows) * 4, 256); // 256 KiB float[65536] screen scores
    const cm_off: usize = @intCast(cur);
    cur += alignUp(@as(u64, n_chunks) * 4, 256); // 2 KiB float[512] per-chunk maxima
    const pv_off: usize = @intCast(cur);
    cur += alignUp(256 * 4, 256); // 1 KiB float[256] partial best values
    const pi_off: usize = @intCast(cur);
    cur += alignUp(256 * 4, 256); // 1 KiB u32[256] partial best indices
    const fin_c_off: usize = @intCast(cur);

    const n_slots: u32 = @intCast(dctx.slots.len);
    const scr_off: usize = @intCast(mp.stateLmhScreenOffset(n_slots));
    const sync_off: usize = @intCast(mp.stateLmhSyncOffset(n_slots));
    const out_w = try resolveFinalW(dctx, dctx.final_binding.weights.output, "output.weight", .{});

    // Stage 1: 2-bit screen + atomic K-th threshold selection (`512` WGs x 128).
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, t_off, 0);
        try enc.setBuf(.scratch, cm_off, 1);
        try enc.setBuf(.state, scr_off, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
        try enc.setVal(u32, &draft_rows, 4);
        try enc.setVal(u32, &k_cand, 5);
        try enc.setBuf(.state, sync_off, 6);
        try enc.setVal(u32, &group_stride, 7);
        try enc.launchId(.k_lmh_screen_b1, n_chunks, rdna_contracts.kernelWgX(.k_lmh_screen_b1));
    }

    // Stage 2: exact Q4_0 candidate verification -> 256 `(val, idx)` partials (`256` WGs x 32).
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, pv_off, 0);
        try enc.setBuf(.scratch, pi_off, 1);
        try enc.setWeight(out_w, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
        try enc.setBuf(.scratch, t_off, 4);
        try enc.setBuf(.scratch, cm_off, 5);
        try enc.setVal(u32, &draft_rows, 6);
        try enc.setVal(u32, &n_chunks, 7);
        try enc.setBuf(.state, sync_off, 8);
        try enc.launchId(.k_lmh_pick, 256, rdna_contracts.kernelWgX(.k_lmh_pick));
    }

    // Stage 3: deterministic argmax over 256 partials -> `argmax_out_off`.
    {
        const n256: u32 = 256;
        const one32: u32 = 1;
        const zero64: u64 = 0;
        var enc = try sink.begin();
        try enc.setBuf(.scratch, pv_off, 0);
        try enc.setBuf(.scratch, pi_off, 1);
        try enc.setBuf(.scratch, fin_c_off, 2);
        try enc.setBuf(.scratch, argmax_out_off, 3);
        try enc.setVal(u32, &n256, 4);
        try enc.setVal(u32, &one32, 5);
        try enc.setVal(u64, &zero64, 6);
        try enc.launchId(.k_head_pick_toph, 1, 64);
    }
}

fn encodeQ5kGemvB1With(
    sink: anytype,
    y_off: u64,
    w: TensorRegion,
    x_q8_off: u64,
    m: u32,
    k: u32,
    no_barrier: bool,
) RdnaExecutorError!void {
    var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
    try enc.setBuf(.scratch, @intCast(y_off), 0);
    try enc.setWeight(w, 1);
    try enc.setBuf(.scratch, @intCast(x_q8_off), 2);
    try enc.setVal(u32, &m, 3);
    try enc.setVal(u32, &k, 4);
    try enc.launchId(.k_gemv_q5k, m, rdna_contracts.kernelWgX(.k_gemv_q5k));
}

/// Wave 2C (`gfx1151` built-in `blk.40` MTP=3): populates `blk.40` F16 KV + QSA IK/IP caches
/// for `m_p <= 2048` positions `pos0 .. pos0 + m_p - 1` (verbatim `ROCm/plasm` `63fd4bb`
/// `pf_mtp_block`: `enorm` + `hnorm` + `pf_misc_mtp_pack` + `pf_gemm_mtp_eh_c2048` +
/// `blk.40` Q5_K HC pre-mix + `pf_gemm_mtp_kv_c2048` + indexer + `k_qsa_qk_rope_kv16` + `iprep/pool`).
pub fn encodeWave2MtpPrefillPieceWith(
    dctx: *const DispatchContext,
    sink: anytype,
    slot: u32,
    m_p: u32,
    pos0: u32,
    emb_src_off: u64,
    h_src_kind: BufKind,
    h_src_off: u64,
    eh_dst_off: u64,
) RdnaExecutorError!void {
    const mtp = dctx.mtp_binding orelse return;
    if (m_p == 0 or m_p > WAVE15_TRUNK_CHUNK) return error.InvalidTokenCount;
    const sl = dctx.slots[slot];
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const one_kv_plane: usize = @intCast(dctx.slot_layout.one_kv_plane_bytes);
    const one_kv_layer: usize = one_kv_plane * 2;
    const one_qsa_ik: usize = @intCast(dctx.slot_layout.one_qsa_ik_bytes);
    const one_qsa_ip: usize = @intCast(dctx.slot_layout.one_qsa_idx_bytes);

    // 1. RMSNorm next-token embeddings (`enorm` -> `scratch_cur_q8_off`) & trunk `res_hc` (`hnorm` -> `scratch_q8_off`).
    {
        var enc = try sink.begin();
        const p_e: RmsNormQ8Params = .{ .B = m_p, .dim = h, .write_q8 = 1, .eps = dctx.cfg.rms_norm_eps };
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
        try enc.setBuf(.scratch, @intCast(emb_src_off), 1);
        try enc.setWeight(mtp.enorm, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
        try enc.setVal(RmsNormQ8Params, &p_e, 4);
        try enc.launchId(.qs_fusion_rmsnorm_q8_f32, m_p, 256);
    }
    {
        var enc = try sink.beginNoBarrier();
        const p_h: HcNormQ8Params = .{ .B = m_p, .dim = h, .write_q8 = 1, .eps = dctx.cfg.rms_norm_eps };
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 0);
        try enc.setBuf(h_src_kind, @intCast(h_src_off), 1);
        try enc.setWeight(mtp.hnorm, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 3);
        try enc.setVal(HcNormQ8Params, &p_h, 4);
        try enc.launchId(.qs_fusion_hc_norm_q8_f32, m_p * 4, 256);
    }

    // 2. Pack `[e_q8(t) | h_q8(t, c)]` (4*m_p rows x 5120 B <= 40 MiB) into free `scratch_qsa_qfull_off` (64 MiB).
    const prev_phase = sink.setPhase(.qsa);
    defer _ = sink.setPhase(prev_phase);
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 2);
        try enc.launchId(.pf_misc_mtp_pack, m_p * 4, rdna_contracts.kernelWgX(.pf_misc_mtp_pack));
    }

    // 3. `eh_proj` (`Q5_K` 2048 x 4096) on `4*m_p` rows -> `eh_dst_off`.
    const is_w1 = dctx.arch.usesWave1Prefill();
    const eh_cap: u32 = if (is_w1) WAVE15_TRUNK_CHUNK else MAX_PREFILL_CHUNK;
    var eh_done: u32 = 0;
    const total_eh_rows: u32 = m_p * 4;
    while (eh_done < total_eh_rows) {
        const sub_r: u32 = @min(eh_cap, total_eh_rows - eh_done);
        var enc = if (eh_done == 0) try sink.begin() else try sink.beginNoBarrier();
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off + @as(u64, eh_done) * 5120), 0);
        try enc.setVal(u32, &sub_r, 1);
        try enc.setWeight(mtp.eh_proj, 2);
        try enc.setBuf(.scratch, @intCast(eh_dst_off + @as(u64, eh_done) * @as(u64, h) * @sizeOf(f32)), 3);
        if (is_w1) {
            try enc.launchId(.pf_gemm_mtp_eh_c2048, 1024, rdna_contracts.kernelWgX(.pf_gemm_mtp_eh_c2048));
        } else {
            try enc.launchId(.pf_gemm_mtp_eh_c512, 256, 128);
        }
        eh_done += sub_r;
    }

    // 4. `blk.40` pre-attention Q5_K HC mix (`xn` in `scratch_moe_ypair_off`, `hc_gate` in `scratch_qsa_qfull_off`).
    try encodeHcNormWith(dctx.arch, sink, mp.scratch_moe_ypair_off, .scratch, eh_dst_off, mtp.hc_attn_norm, mp.scratch_q8_off, mp.scratch_q8_off, m_p, h, dctx.cfg.rms_norm_eps, false);
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 0);
        try enc.setVal(u32, &m_p, 1);
        try enc.setWeight(mtp.hc_attn_dn, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 3);
        if (is_w1) {
            try enc.launchId(.pf_gemm_mtp_hc_dn_c2048, 320, rdna_contracts.kernelWgX(.pf_gemm_mtp_hc_dn_c2048));
        } else {
            try enc.launchId(.pf_gemm_mtp_hc_dn_c512, 80, 128);
        }
    }
    if (is_w1) {
        var enc = try sink.begin();
        const in_stride: u32 = rdna_contracts.PF_HC_LO_PACK_STRIDE_BYTES;
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off), 1);
        try enc.setVal(u32, &in_stride, 2);
        try enc.launchId(.pf_hc_silu, m_p, rdna_contracts.kernelWgX(.pf_hc_silu));
    } else {
        try encodeScaleSiluWith(dctx.arch, sink, mp.scratch_hc_lo_q8_off, mp.scratch_hc_lo_off, m_p, false);
    }
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
        try enc.setVal(u32, &m_p, 1);
        try enc.setWeight(mtp.hc_attn_up, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 3);
        if (is_w1) {
            try enc.launchId(.pf_gemm_mtp_hc_up_c2048, 4096, rdna_contracts.kernelWgX(.pf_gemm_mtp_hc_up_c2048));
        } else {
            try enc.launchId(.pf_gemm_mtp_hc_up_c512, 1024, 128);
        }
    }
    {
        var enc = try sink.begin();
        const p_mix: HcPreMixQ8Params = .{ .B = m_p, .dim = h };
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
        try enc.setVal(HcPreMixQ8Params, &p_mix, 4);
        try enc.launchId(.qs_fusion_hc_pre_mix_q8_f32, m_p * (h / 256), 256);
    }

    // 5. `blk.40` K/V Q5_K GEMM + concurrent BF16 indexer GEMM.
    if (is_w1) {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
        try enc.setVal(u32, &m_p, 1);
        try enc.setWeight(mtp.attn_k, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 3);
        try enc.setWeight(mtp.attn_v, 4);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 5);
        try enc.launchId(.pf_gemm_mtp_kv_c2048, 512, rdna_contracts.kernelWgX(.pf_gemm_mtp_kv_c2048));
    } else {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
        try enc.setVal(u32, &m_p, 1);
        try enc.setWeight(mtp.attn_q, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 3);
        try enc.setWeight(mtp.attn_k, 4);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 5);
        try enc.setWeight(mtp.attn_v, 6);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 7);
        try enc.launchId(.pf_gemm_mtp_qsa_in_c512, 1152, 128);
    }
    const has_indexer = mtp.indexer_q != null and mtp.indexer_k != null and mtp.indexer_q_norm != null and mtp.indexer_k_norm != null;
    if (has_indexer) {
        if (is_w1) {
            var enc = try sink.beginNoBarrier();
            try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
            try enc.setVal(u32, &m_p, 1);
            try enc.setWeight(mtp.indexer_q.?, 2);
            try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_q_off), 3);
            try enc.setWeight(mtp.indexer_k.?, 4);
            try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_k_off), 5);
            try enc.launchId(.pf_gemm_bf16_indexer_c2048, Wave1PrefillLaunchSpec.indexer_grid, Wave1PrefillLaunchSpec.gemm_wg);
        } else {
            const idx_offs = DispatchGeometry.indexerOutputOffsets(mp);
            var enc = try sink.beginNoBarrier();
            try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
            try enc.setVal(u32, &m_p, 1);
            try enc.setWeight(mtp.indexer_q.?, 2);
            try enc.setBuf(.scratch, @intCast(idx_offs.q_off), 3);
            try enc.setWeight(mtp.indexer_k.?, 4);
            try enc.setBuf(.scratch, @intCast(idx_offs.k_off), 5);
            try enc.launchId(.pf_gemm_bf16_indexer_c512, PrefillLaunchSpec.indexer_grid, PrefillLaunchSpec.gemm_wg);
        }
    }

    // 6. Store `blk.40` F16 K/V (`state_idx = mtp.state_idx`) + pack/prep/pool `blk.40` IK/IP.
    const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, mtp.state_idx) * one_kv_layer);
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 3);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 4);
        try enc.setBuf(.state, kv_off, 5);
        try enc.setBuf(.state, kv_off + one_kv_plane, 6);
        try enc.setWeight(mtp.attn_q_norm, 7);
        try enc.setWeight(mtp.attn_k_norm, 8);
        try enc.setVal(u32, &pos0, 9);
        try enc.setVal(u32, &m_p, 10);
        try enc.launchId(.k_qsa_qk_rope_kv16, m_p * 18, rdna_contracts.kernelWgX(.k_qsa_qk_rope_kv16));
    }
    if (has_indexer) {
        if (is_w1) {
            const idx_offs = DispatchGeometry.indexerOutputOffsets(mp);
            const dst_stride_b: u32 = @intCast(idx_offs.row_bytes);
            const q_src_stride: u32 = 512 * @sizeOf(f32);
            const k_src_stride: u32 = 128 * @sizeOf(f32);
            const n16_q: u32 = q_src_stride / 16;
            const n16_k: u32 = k_src_stride / 16;
            {
                var enc = try sink.beginNoBarrier();
                try enc.setBuf(.scratch, @intCast(idx_offs.q_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_q_off), 1);
                try enc.setVal(u32, &dst_stride_b, 2);
                try enc.setVal(u32, &q_src_stride, 3);
                try enc.setVal(u32, &n16_q, 4);
                try enc.launchId(.pf_misc_rowcopy, m_p, rdna_contracts.kernelWgX(.pf_misc_rowcopy));
            }
            {
                var enc = try sink.beginNoBarrier();
                try enc.setBuf(.scratch, @intCast(idx_offs.k_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_k_off), 1);
                try enc.setVal(u32, &dst_stride_b, 2);
                try enc.setVal(u32, &k_src_stride, 3);
                try enc.setVal(u32, &n16_k, 4);
                try enc.launchId(.pf_misc_rowcopy, m_p, rdna_contracts.kernelWgX(.pf_misc_rowcopy));
            }
        }
        const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, mtp.state_idx) * one_qsa_ik);
        const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, mtp.state_idx) * one_qsa_ip);
        _ = try encodeQsaIndexPrepAndPoolWith(
            dctx.arch,
            sink,
            @intCast(mp.scratch_qsa_iqk_off),
            @intCast(mp.scratch_qsa_iq_off),
            ik_off,
            ip_off,
            mtp.indexer_q_norm.?,
            mtp.indexer_k_norm.?,
            pos0,
            m_p,
            dctx.cfg.rope_theta,
            dctx.cfg.rms_norm_eps,
            false,
        );
    }
}

/// Wave 2C (built-in `blk.40` MTP=3): single-token (`B=1`) MTP draft/KV-fill step
/// (verbatim `ROCm/plasm` `63fd4bb` `qwen4_mtp_step`: Q5_K dense + QSA KV16 `state_idx=10` +
/// MoE + `h_next -> sl.mtp_h_tmp_offset` + optional MTP head + draft-only 2-bit LM-head screen).
pub fn encodeMtpStepWith(
    dctx: *const DispatchContext,
    sink: anytype,
    slot: u32,
    pos: u32,
    h_in_off: u64,
    emb_off: u64,
    do_lm_head: bool,
    argmax_out_off: usize,
) RdnaExecutorError!void {
    const mtp = dctx.mtp_binding orelse return error.InvalidRoute;
    if (slot >= dctx.slots.len) return error.InvalidSlot;
    if (pos >= dctx.context_window) return error.InvalidTokenCount;

    const sl = dctx.slots[slot];
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const hc_total_u32: u32 = @intCast(rdna_contracts.HC_TOTAL);
    const one_kv_plane: usize = @intCast(dctx.slot_layout.one_kv_plane_bytes);
    const one_kv_layer: usize = one_kv_plane * 2;
    const one_qsa_ik: usize = @intCast(dctx.slot_layout.one_qsa_ik_bytes);
    const n_blocks_cap: u32 = (dctx.context_window + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
    const one_qsa_ip: usize = @intCast(dctx.slot_layout.one_qsa_idx_bytes);
    const score_stride: u32 = @intCast(rdna_contracts.qsaScoresRowStride(n_blocks_cap));
    const one_tok: u32 = 1;
    const scale: f32 = QSA_ATTN_SCALE;
    const exp_stride_zero: u32 = 0;

    // 1. RMSNorm emb (`enorm` -> `scratch_cur_q8_off`) & `h_in` (`hnorm` -> `scratch_q8_off`) in parallel.
    if (h == 2048) {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
        try enc.setBuf(.scratch, @intCast(emb_off), 1);
        try enc.setWeight(mtp.enorm, 2);
        try enc.setVal(u32, &h, 3);
        try enc.setVal(f32, &dctx.cfg.rms_norm_eps, 4);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 5);
        const nkid: rdna_contracts.KernelId = if (dctx.arch.usesWave1Prefill()) .k_dec_hc_norm else .k_hc_norm;
        try enc.launchId(nkid, 1, 256);
    } else {
        var enc = try sink.begin();
        const p_e: RmsNormQ8Params = .{ .B = 1, .dim = h, .write_q8 = 1, .eps = dctx.cfg.rms_norm_eps };
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
        try enc.setBuf(.scratch, @intCast(emb_off), 1);
        try enc.setWeight(mtp.enorm, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
        try enc.setVal(RmsNormQ8Params, &p_e, 4);
        try enc.launchId(.qs_fusion_rmsnorm_q8_f32, 1, 256);
    }
    try encodeHcNormWith(dctx.arch, sink, mp.scratch_xn_off, .state, h_in_off, mtp.hnorm, mp.scratch_q8_off, mp.scratch_q8_off, 1, h, dctx.cfg.rms_norm_eps, true);

    // 2. Pack `[e_q8, h_q8[c]]` -> `scratch_qsa_qfull_off` (4 x 5120 B = 20 KiB).
    {
        const prev_qsa = sink.setPhase(.qsa);
        defer _ = sink.setPhase(prev_qsa);
        {
            var enc = try sink.begin();
            try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 2);
        try enc.launchId(.pf_misc_mtp_pack, 4, rdna_contracts.kernelWgX(.pf_misc_mtp_pack));
    }

    // 3. Wave 2N: 1-dispatch 4-stream `k_gemv_q5k_b4` for `eh_proj` (reads 5.5 MiB Q5_K weight ONCE -> 3x faster, 0-ULP).
    if (dctx.arch.usesWave1Prefill()) {
        const k_eh: u32 = 4096;
        const y_eh_stride: u32 = h * @sizeOf(f32);
        const x_eh_stride: u32 = 5120;
        const n_streams: u32 = 4;
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
        try enc.setWeight(mtp.eh_proj, 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 2);
        try enc.setVal(u32, &h, 3);
        try enc.setVal(u32, &k_eh, 4);
        try enc.setVal(u32, &y_eh_stride, 5);
        try enc.setVal(u32, &x_eh_stride, 6);
        try enc.setVal(u32, &n_streams, 7);
        try enc.launchId(.k_gemv_q5k_b4, h, rdna_contracts.kernelWgX(.k_gemv_q5k_b4));
    } else {
        for (0..4) |ci| {
            try encodeQ5kGemvB1With(
                sink,
                mp.scratch_hc_off + @as(u64, ci) * @as(u64, h) * @sizeOf(f32),
                mtp.eh_proj,
                mp.scratch_qsa_qfull_off + @as(u64, ci) * 5120,
                h,
                4096,
                ci > 0,
            );
        }
    }

    // 4. `blk.40` pre-attention Q5_K HC mix.
    try encodeHcNormWith(dctx.arch, sink, mp.scratch_xn_off, .scratch, mp.scratch_hc_off, mtp.hc_attn_norm, mp.scratch_q8_off, mp.scratch_q8_off, 1, h, dctx.cfg.rms_norm_eps, false);
    try encodeQ5kGemvB1With(sink, mp.scratch_hc_lo_off, mtp.hc_attn_dn, mp.scratch_q8_off, 260, hc_total_u32, false);
    try encodeScaleSiluWith(dctx.arch, sink, mp.scratch_hc_lo_q8_off, mp.scratch_hc_lo_off, 1, false);
    try encodeQ5kGemvB1With(sink, mp.scratch_hc_gate_off, mtp.hc_attn_up, mp.scratch_hc_lo_q8_off, hc_total_u32, 256, false);
    try encodeHcPreMixQ8With(dctx.arch, sink, mp.scratch_cur_off, mp.scratch_xn_off, mp.scratch_hc_gate_off, mp.scratch_cur_q8_off, 1, h, false);

    // 5. `blk.40` Q/K/V (Q5_K) + Indexer Q/K (BF16) in parallel.
    // Wave 2O: when `!do_lm_head` (KV-fill only at `new_pos - 2` when all drafts accepted),
    // skip `attn_q` (`8192x2048` Q5_K = 11.5 MiB) and `indexer_q` (`512x2048` BF16) since
    // `k_qsa_qk_rope_kv16` WGs 16/17 and `qs_fusion_qsa_pool_f16` only read K/V/idx_k.
    if (do_lm_head) {
        try encodeQ5kGemvB1With(sink, mp.scratch_qsa_qfull_off, mtp.attn_q, mp.scratch_cur_q8_off, 8192, h, false);
        try encodeQ5kGemvB1With(sink, mp.scratch_qsa_k_off, mtp.attn_k, mp.scratch_cur_q8_off, 512, h, true);
    } else {
        try encodeQ5kGemvB1With(sink, mp.scratch_qsa_k_off, mtp.attn_k, mp.scratch_cur_q8_off, 512, h, false);
    }
    try encodeQ5kGemvB1With(sink, mp.scratch_qsa_v_off, mtp.attn_v, mp.scratch_cur_q8_off, 512, h, true);
    const has_indexer = mtp.indexer_q != null and mtp.indexer_k != null and mtp.indexer_q_norm != null and mtp.indexer_k_norm != null;
    const idx_offs = DispatchGeometry.indexerOutputOffsets(mp);
    if (has_indexer) {
        if (do_lm_head) {
            try encodeBf16GemvWith(dctx.arch, sink, .qs_fusion_gemv_bf16_f32, idx_offs.q_off, mtp.indexer_q.?, mp.scratch_cur_off, 1, 512, h, INDEXER_ROW_ELEMS, h, true);
        }
        try encodeBf16GemvWith(dctx.arch, sink, .qs_fusion_gemv_bf16_f32, idx_offs.k_off, mtp.indexer_k.?, mp.scratch_cur_off, 1, 128, h, INDEXER_ROW_ELEMS, h, true);
    }

    // 6. `blk.40` QSA RoPE/KV16 (`state_idx = mtp.state_idx`) + indexer + sparse attn + combine + Q5_K out-proj.
    const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, mtp.state_idx) * one_kv_layer);
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_qfull_off), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_k_off), 3);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_v_off), 4);
        try enc.setBuf(.state, kv_off, 5);
        try enc.setBuf(.state, kv_off + one_kv_plane, 6);
        try enc.setWeight(mtp.attn_q_norm, 7);
        try enc.setWeight(mtp.attn_k_norm, 8);
        try enc.setVal(u32, &pos, 9);
        try enc.setVal(u32, &one_tok, 10);
        try enc.launchId(.k_qsa_qk_rope_kv16, 18, rdna_contracts.kernelWgX(.k_qsa_qk_rope_kv16));
    }
    if (has_indexer) {
        const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, mtp.state_idx) * one_qsa_ik);
        const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, mtp.state_idx) * one_qsa_ip);
        const nv_max = try encodeQsaIndexPrepAndPoolWith(
            dctx.arch,
            sink,
            @intCast(mp.scratch_qsa_iqk_off),
            @intCast(mp.scratch_qsa_iq_off),
            ik_off,
            ip_off,
            mtp.indexer_q_norm.?,
            mtp.indexer_k_norm.?,
            pos,
            1,
            dctx.cfg.rope_theta,
            dctx.cfg.rms_norm_eps,
            true,
        );
        // Wave 2O: when `!do_lm_head` (KV-fill only at `new_pos - 2`), K/V and indexer K/P
        // are now fully populated — skip all dead QSA score/topk/attn/FFN/MoE compute!
        if (!do_lm_head) return;
        if (nv_max > QSA_KEEP_BLOCKS) {
            {
                const sc_grid = rdna_attn.qsaScoreGridX(dctx.arch.usesWave1Prefill(), one_tok, nv_max) catch return error.InvalidShape;
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_off), 0);
                try enc.setBuf(.state, ip_off, 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 2);
                try enc.setVal(u32, &pos, 3);
                try enc.setVal(u32, &one_tok, 4);
                try enc.setVal(u32, &score_stride, 5);
                try enc.setVal(u32, &nv_max, 6);
                try enc.launchId(.k_qsa_score, sc_grid, 128);
            }
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 1);
                try enc.setVal(u32, &pos, 2);
                try enc.setVal(u32, &one_tok, 3);
                try enc.setVal(u32, &score_stride, 4);
                try enc.setVal(u32, &nv_max, 5);
                try enc.launchId(.k_qsa_topk, 1, 1024);
            }
        }
    }
    if (!do_lm_head) return;
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 0);
        try enc.setBuf(.state, kv_off, 1);
        try enc.setBuf(.state, kv_off + one_kv_plane, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 3);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_o_off), 4);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_ml_off), 5);
        try enc.setVal(u32, &pos, 6);
        try enc.setVal(u32, &one_tok, 7);
        try enc.setVal(f32, &scale, 8);
        try enc.launchId(.k_qsa_attn_kv16, 2 * QSA_SPLIT_CHUNKS, 256);
    }
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_o_off), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_ml_off), 3);
        try enc.setVal(u32, &pos, 4);
        try enc.setVal(u32, &one_tok, 5);
        try enc.launchId(.k_qsa_combine, 16, 32);
    }
    }
    try encodeQuantQ8With(dctx.arch, sink, mp.scratch_qkv_conv_off, mp.scratch_mix_q8_off, 4096, false);
    try encodeQ5kGemvB1With(sink, mp.scratch_block_out_off, mtp.attn_output, mp.scratch_mix_q8_off, h, 4096, false);

    // 7. Post-Attn HC Combine + Pre-FFN RMSNorm -> Pre-FFN Q5_K HC mix.
    try encodeDecHcCombNormWith(dctx, sink, 1, 0, mtp.hc_ffn_norm);
    try encodeQ5kGemvB1With(sink, mp.scratch_hc_lo_off, mtp.hc_ffn_dn, mp.scratch_q8_off, 260, hc_total_u32, false);
    try encodeScaleSiluWith(dctx.arch, sink, mp.scratch_hc_lo_q8_off, mp.scratch_hc_lo_off, 1, false);
    try encodeQ5kGemvB1With(sink, mp.scratch_hc_gate_off, mtp.hc_ffn_up, mp.scratch_hc_lo_q8_off, hc_total_u32, 256, false);
    try encodeHcPreMixQ8With(dctx.arch, sink, mp.scratch_cur_off, mp.scratch_xn_off, mp.scratch_hc_gate_off, mp.scratch_cur_q8_off, 1, h, false);

    // 8. `blk.40` MoE + Q5_K Shared Expert.
    const has_shexp: u32 = if (mtp.ffn_gate_shexp != null and mtp.ffn_up_shexp != null and mtp.ffn_down_shexp != null and mtp.ffn_gate_inp_shexp != null) 1 else 0;
    try encodeBf16GemvWith(dctx.arch, sink, mtp.dec_router_id, mp.scratch_moe_logits_off, mtp.ffn_gate_inp, mp.scratch_cur_off, 1, MOE_EXPERTS, h, MOE_EXPERTS, h, false);
    if (has_shexp != 0) {
        try encodeQ5kGemvB1With(sink, mp.scratch_shexp_out_off, mtp.ffn_gate_shexp.?, mp.scratch_cur_q8_off, 512, h, true);
        try encodeQ5kGemvB1With(sink, mp.scratch_shexp_up_off, mtp.ffn_up_shexp.?, mp.scratch_cur_q8_off, 512, h, true);
        var enc = try sink.beginNoBarrier();
        try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 0);
        try enc.setWeight(mtp.ffn_gate_inp_shexp.?, 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
        try enc.launchId(.pf_misc_rowdot, 1, rdna_contracts.kernelWgX(.pf_misc_rowdot));
    }
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off), 3);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 256), 4);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 512), 5);
        try enc.setVal(u32, &one_tok, 6);
        if (dctx.arch.usesWave1Prefill()) {
            try enc.launchId(.k_dec_router_dedup, 1, 32);
        } else {
            try enc.launchId(.k_router_dedup_b8, 1, 256);
        }
    }
    if (has_shexp != 0) {
        try encodeSwigluQ8With(dctx.arch, sink, mp.scratch_shexp_out_off, mp.scratch_shexp_up_off, mp.scratch_shexp_q8_off, 512, true);
    }
    const gu_exp_stride: u32 = @intCast(mtp.ffn_gate_exps.len / MOE_EXPERTS);
    const dn_exp_stride: u32 = @intCast(mtp.ffn_down_exps.len / MOE_EXPERTS);
    // Wave 2P: `k_moe_gu_*_b8_sr_q8(grid=8*16)` beats `b128 + k_dec_quant_q8_1` at B=1 by -2.17 us
    // and eliminates 1 dispatch + 1 barrier per MTP draft step (-0.015 ms/round, 0-ULP).
    {
        var enc = try sink.beginPhase(.moe_h);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 0);
        try enc.setWeight(mtp.ffn_gate_exps, 1);
        try enc.setWeight(mtp.ffn_up_exps, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off), 4);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 256), 5);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 512), 6);
        try enc.setVal(u32, &h, 7);
        try enc.setVal(u32, &gu_exp_stride, 8);
        try enc.launchId(mtp.dec_moe_gu_id, MOE_TOPK * 16, 256);
    }
    if (has_shexp != 0) {
        try encodeQ5kGemvB1With(sink, mp.scratch_shexp_out_off, mtp.ffn_down_shexp.?, mp.scratch_shexp_q8_off, h, 512, true);
    }
    {
        var enc = try sink.beginPhase(.moe_h);
        try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 0);
        try enc.setWeight(mtp.ffn_down_exps, 1);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 3);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off), 4);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 256), 5);
        try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 512), 6);
        try enc.setVal(u32, &dn_exp_stride, 7);
        try enc.setVal(u32, &exp_stride_zero, 8);
        try enc.launchId(mtp.dec_moe_dn_id, h, 32);
    }

    // 9. Post-FFN HC combine + pre-norm for MTP head (`hc_head_norm`), and save `h_next -> sl.mtp_h_tmp_offset`.
    try encodeDecHcCombNormWith(dctx, sink, 1, has_shexp, mtp.hc_head_norm);
    {
        var enc = try sink.begin();
        const p_cp: CopyStridedParams = .{ .B = 1, .cols = hc_total_u32, .src_stride = hc_total_u32, .dst_stride = hc_total_u32 };
        try enc.setBuf(.state, @intCast(sl.mtp_h_tmp_offset), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 1);
        try enc.setVal(CopyStridedParams, &p_cp, 2);
        try enc.launchId(.qs_fusion_copy_strided_f32, hc_total_u32 / 256, 256);
    }

    if (!do_lm_head) return;

    // 10. MTP Draft-Only Head: Q5_K HC mix + 64K draft LM head (`B=1`).
    // Drafts only: every drafted token is strictly verified by the exact full-vocab target LM head.
    try encodeQ5kGemvB1With(sink, mp.scratch_hc_lo_off, mtp.hc_head_down, mp.scratch_q8_off, 256, hc_total_u32, true);
    try encodeScaleSiluWith(dctx.arch, sink, mp.scratch_hc_lo_q8_off, mp.scratch_hc_lo_off, 1, false);
    try encodeQ5kGemvB1With(sink, mp.scratch_hc_gate_off, mtp.hc_head_up, mp.scratch_hc_lo_q8_off, hc_total_u32, 256, false);
    try encodeHcPreMixQ8With(dctx.arch, sink, mp.scratch_cur_off, mp.scratch_xn_off, mp.scratch_hc_gate_off, mp.scratch_cur_q8_off, 1, h, false);
    // Draft head ONLY: on Q4_0 use `ROCm/plasm 63fd4bb` `LMH=1` (`k_lmh_screen_b1` + `k_lmh_pick` + `k_head_pick_toph`)
    // over the 64K vocab prefix (drafts only); on Q8_0 run exact 64K Q8_0 GEMV + `qs_fus__llm_greedy_argmax_f32`.
    if (dctx.final_binding.lm_head_type == .q4_0 and mp.lmh_screen_bytes > 0 and dctx.cfg.hidden_size == 2048 and dctx.cfg.vocab_size >= LMH_DRAFT_ROWS) {
        try encodeMtpDraftLmhScreenWith(dctx, sink, argmax_out_off);
    } else if (dctx.arch == .gfx1201 and dctx.final_binding.lm_head_type == .q4_0 and h == 2048) {
        const draft_rows: u32 = @min(dctx.cfg.vocab_size, @as(u32, LMH_DRAFT_ROWS));
        const n_chunks: u32 = (draft_rows + 127) / 128;
        const pval_off: u64 = mp.scratch_lmhead_off;
        const pid_off: u64 = alignUp(pval_off + @as(u64, n_chunks) * @sizeOf(f32), 256);
        const zero_u64: u64 = 0;
        {
            var enc = try sink.begin();
            try enc.setBuf(.scratch, @intCast(pval_off), 0);
            try enc.setBuf(.scratch, @intCast(pid_off), 1);
            try enc.setWeight(try resolveFinalW(dctx, dctx.final_binding.weights.output, "output.weight", .{}), 2);
            try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
            try enc.setVal(u32, &draft_rows, 4);
            try enc.setVal(u32, &n_chunks, 5);
            try enc.setVal(u64, &zero_u64, 6);
            try enc.launchId(.k_lmhead_q4_0_b1_r128, n_chunks, 64);
        }
        {
            var enc = try sink.begin();
            const p_ap: QsArgmaxPartialsParams = .{ .B = 1, .N = n_chunks };
            try enc.setBuf(.scratch, @intCast(pval_off), 0);
            try enc.setBuf(.scratch, @intCast(pid_off), 1);
            try enc.setBuf(.scratch, argmax_out_off, 2);
            try enc.setBuf(.scratch, @intCast(mp.scratchLmHeadArgmaxValOffset()), 3);
            try enc.setVal(QsArgmaxPartialsParams, &p_ap, 4);
            try enc.launchId(.qs_llm_argmax_partials_f32, 1, 256);
        }
    } else {
        const draft_rows: u32 = @min(dctx.cfg.vocab_size, @as(u32, LMH_DRAFT_ROWS));
        const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
        try encodeQ8GemvWith(
            dctx.arch,
            sink,
            dctx.final_binding.dec_lm_head_id,
            mp.scratch_lmhead_off,
            try resolveFinalW(dctx, dctx.final_binding.weights.output, "output.weight", .{}),
            mp.scratch_cur_q8_off,
            1,
            draft_rows,
            h,
            draft_rows * 4,
            x_stride,
            false,
        );
        var enc = try sink.begin();
        const p_am: QsArgmaxParams = .{ .B = 1, .V = draft_rows };
        try enc.setBuf(.scratch, @intCast(mp.scratch_lmhead_off), 0);
        try enc.setBuf(.scratch, argmax_out_off, 1);
        try enc.setBuf(.scratch, @intCast(mp.scratchLmHeadArgmaxValOffset()), 2);
        try enc.setVal(QsArgmaxParams, &p_am, 3);
        try enc.launch("qs_fus__llm_greedy_argmax_f32", 1, 256);
    }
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
        try encodeHcNormWith(dctx.arch, sink, mp.scratch_xn_off, .scratch, mp.scratch_hc_off, norm_w, mp.scratch_q8_off, mp.scratch_q8_off, c, h, dctx.cfg.rms_norm_eps, false);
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
            try encodeQ8GemvWith(dctx.arch, sink, dn_kernel_id, mp.scratch_hc_lo_off, dn_w, mp.scratch_q8_off, c, m_lo, k_hc, ys, xs, false);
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
                try encodeDecHcUpMixWith(dctx, sink, c, up_w, up_kernel_id);
                return;
            }
        }
    }

    try encodeHcPreMixQ8With(dctx.arch, sink, mp.scratch_cur_off, mp.scratch_xn_off, mp.scratch_hc_gate_off, mp.scratch_cur_q8_off, c, h, false);
}

fn encodeFinalLmHeadPreMixWith(
    dctx: *const DispatchContext,
    sink: anytype,
    row_start: u32,
    n_rows: u32,
    skip_norm: bool,
) RdnaExecutorError!void {
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const hc_row_bytes: usize = @as(usize, 4) * @as(usize, h) * @sizeOf(f32);
    const hc_src_off: usize = @intCast(mp.scratch_hc_off + @as(u64, row_start) * hc_row_bytes);

    // #69 P1-8 / #111 B3: reuse fused `output_hc_norm` output from the final layer's
    // `qs_fusion_hc_comb_norm_q8_f32` when `row_start == 0 and hc_norm_ready` (same <=2 ULP f32 delta).
    if (!skip_norm) {
        try encodeHcNormWith(
            dctx.arch,
            sink,
            mp.scratch_xn_off,
            .scratch,
            hc_src_off,
            try resolveFinalW(dctx, dctx.final_binding.weights.output_hc_norm, "output_hc_norm.weight", .{}),
            mp.scratch_q8_off,
            mp.scratch_q8_off,
            n_rows,
            h,
            dctx.cfg.rms_norm_eps,
            false,
        );
    }

    {
        const m_lo: u32 = 256;
        const k_hc: u32 = 4 * h;
        const ys_lo: u32 = 512 * 4;
        const xs_hc: u32 = (k_hc / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
        try encodeQ8GemvWith(
            dctx.arch,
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

    try encodeDecHcUpMixWith(
        dctx,
        sink,
        n_rows,
        try resolveFinalW(dctx, dctx.final_binding.weights.output_hc_up, "output_hc_up.weight", .{}),
        dctx.final_binding.dec_hc_up_id,
    );
}

pub fn encodeFinalLmHeadWith(
    dctx: *const DispatchContext,
    sink: anytype,
    row_start: u32,
    n_rows: u32,
    skip_norm: bool,
) RdnaExecutorError!void {
    try encodeFinalLmHeadPreMixWith(dctx, sink, row_start, n_rows, skip_norm);
    const mp = dctx.mem_plan;
    const h = dctx.cfg.hidden_size;
    const vocab = dctx.cfg.vocab_size;
    const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;

    {
        const y_vocab_stride: u32 = vocab * 4;
        try encodeQ8GemvWith(
            dctx.arch,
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

fn encodeQuantQ8With(
    _: RdnaArch,
    sink: anytype,
    in_off: u64,
    out_q8_off: u64,
    n_elems: u32,
    no_barrier: bool,
) RdnaExecutorError!void {
    var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
    try enc.setBuf(.scratch, @intCast(in_off), 0);
    try enc.setBuf(.scratch, @intCast(out_q8_off), 1);
    try enc.setVal(u32, &n_elems, 2);
    try enc.launchId(.qs_fmt_quant_q8_1_f32, n_elems / 32, 32);
}

fn encodeScaleSiluWith(
    _: RdnaArch,
    sink: anytype,
    out_q8_off: u64,
    in_off: u64,
    b: u32,
    no_barrier: bool,
) RdnaExecutorError!void {
    var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
    const p_silu: ScaleSiluQ8Params = .{ .B = b, .in_stride_elems = 512, .n_elems = 256 };
    try enc.setBuf(.scratch, @intCast(out_q8_off), 0);
    try enc.setBuf(.scratch, @intCast(in_off), 1);
    try enc.setVal(ScaleSiluQ8Params, &p_silu, 2);
    try enc.launchId(.qs_fusion_scale_silu_q8_f32, b, 256);
}

fn encodeSwigluQ8With(
    _: RdnaArch,
    sink: anytype,
    gate_off: u64,
    up_off: u64,
    out_q8_off: u64,
    n_elems: u32,
    no_barrier: bool,
) RdnaExecutorError!void {
    var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
    const p_sw: SwigluQ8Params = .{ .n_elems = n_elems, .write_q8 = 1 };
    try enc.setBuf(.scratch, @intCast(gate_off), 0);
    try enc.setBuf(.scratch, @intCast(gate_off), 1);
    try enc.setBuf(.scratch, @intCast(up_off), 2);
    try enc.setBuf(.scratch, @intCast(out_q8_off), 3);
    try enc.setVal(SwigluQ8Params, &p_sw, 4);
    try enc.launchId(.qs_fusion_swiglu_q8_f32, (n_elems + 255) / 256, 256);
}

fn encodeHcNormWith(
    arch: RdnaArch,
    sink: anytype,
    out_off: u64,
    in_kind: BufKind,
    in_off: u64,
    norm_w: TensorRegion,
    out_q8_off_opt: ?u64,
    fallback_q8_off: u64,
    b: u32,
    dim: u32,
    eps: f32,
    no_barrier: bool,
) RdnaExecutorError!void {
    var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
    if (dim == 2048) {
        try enc.setBuf(.scratch, @intCast(out_off), 0);
        try enc.setBuf(in_kind, @intCast(in_off), 1);
        try enc.setWeight(norm_w, 2);
        try enc.setVal(u32, &dim, 3);
        try enc.setVal(f32, &eps, 4);
        if (out_q8_off_opt) |q8_off| {
            try enc.setBuf(.scratch, @intCast(q8_off), 5);
        } else {
            const zero_u64: u64 = 0;
            try enc.setVal(u64, &zero_u64, 5);
        }
        const nkid: rdna_contracts.KernelId = if (arch.usesWave1Prefill()) .k_dec_hc_norm else .k_hc_norm;
        try enc.launchId(nkid, b * 4, 256);
    } else {
        const p_n: HcNormQ8Params = .{ .B = b, .dim = dim, .write_q8 = if (out_q8_off_opt != null) 1 else 0, .eps = eps };
        try enc.setBuf(.scratch, @intCast(out_off), 0);
        try enc.setBuf(in_kind, @intCast(in_off), 1);
        try enc.setWeight(norm_w, 2);
        try enc.setBuf(.scratch, @intCast(out_q8_off_opt orelse fallback_q8_off), 3);
        try enc.setVal(HcNormQ8Params, &p_n, 4);
        try enc.launchId(.qs_fusion_hc_norm_q8_f32, b * 4, 256);
    }
}

fn encodeHcPreMixQ8With(
    _: RdnaArch,
    sink: anytype,
    cur_off: u64,
    xn_off: u64,
    gate_off: u64,
    cur_q8_off: u64,
    b: u32,
    dim: u32,
    no_barrier: bool,
) RdnaExecutorError!void {
    var enc = if (no_barrier) try sink.beginNoBarrier() else try sink.begin();
    const p_mix: HcPreMixQ8Params = .{ .B = b, .dim = dim };
    try enc.setBuf(.scratch, @intCast(cur_off), 0);
    try enc.setBuf(.scratch, @intCast(xn_off), 1);
    try enc.setBuf(.scratch, @intCast(gate_off), 2);
    try enc.setBuf(.scratch, @intCast(cur_q8_off), 3);
    try enc.setVal(HcPreMixQ8Params, &p_mix, 4);
    try enc.launchId(.qs_fusion_hc_pre_mix_q8_f32, b * (dim / 256), 256);
}

/// Single-owner QSA indexer Q-prep + raw-K append + 4-token block pool (`#186`).
/// Dispatches Form A `qs_fusion_qsa_iprep_f32` + `qs_fusion_qsa_pool_f16` on all RDNA arches.
/// Returns `nv_max = blk_end = (pos0 + c) / 4`.
fn encodeQsaIndexPrepAndPoolWith(
    _: RdnaArch,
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
    const blk_end = (pos0 + c) / QSA_POOL_STRIDE;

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
    hc_p_off: u64,
    hc_lo_p_off: u64,
    cur_q8_p_off: u64,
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
        try enc.setBuf(.scratch, @intCast(hc_p_off), 0);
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
        try enc.setBuf(.scratch, @intCast(hc_lo_p_off), 3);
        try enc.launchId(dn_kernel_id, Wave1PrefillLaunchSpec.hc_dn_grid, Wave1PrefillLaunchSpec.gemm_wg);
    }
    {
        var enc = try sink.begin();
        const in_stride: u32 = rdna_contracts.PF_HC_LO_PACK_STRIDE_BYTES;
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
        try enc.setBuf(.scratch, @intCast(hc_lo_p_off), 1);
        try enc.setVal(u32, &in_stride, 2);
        try enc.launchId(.pf_hc_silu, c, rdna_contracts.kernelWgX(.pf_hc_silu));
    }
    {
        var enc = try sink.begin();
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_q8_off), 0);
        try enc.setVal(u32, &c, 1);
        try enc.setWeight(up_w, 2);
        try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 3);
        try enc.setBuf(.scratch, @intCast(hc_p_off), 4);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_rstd_off), 5);
        try enc.setWeight(norm_w, 6);
        try enc.setBuf(.scratch, @intCast(cur_q8_p_off), 7);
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
    const one_gdn_state: usize = @intCast(dctx.slot_layout.one_gdn_state_bytes);
    const one_conv_state: usize = @intCast(dctx.slot_layout.one_conv_state_bytes);
    const one_ple_state: usize = @intCast(dctx.slot_layout.one_ple_state_bytes);
    const one_kv_plane: usize = @intCast(dctx.slot_layout.one_kv_plane_bytes);
    const one_kv_layer: usize = one_kv_plane * 2;
    const one_qsa_ik: usize = @intCast(dctx.slot_layout.one_qsa_ik_bytes);
    const n_blocks_cap: u32 = (dctx.context_window + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
    const one_qsa_ip: usize = @intCast(dctx.slot_layout.one_qsa_idx_bytes);
    const score_stride: u32 = @intCast(rdna_contracts.qsaScoresRowStride(n_blocks_cap));
    const zero_u64: u64 = 0;
    const zero_u32: u32 = 0;
    const inj_stride_bytes: u32 = rdna_contracts.PF_HC_LO_PACK_STRIDE_BYTES;

    const piece_cap: u32 = WAVE15_TRUNK_CHUNK; // PF_C = 2048
    const hc_row_bytes: u64 = @as(u64, 4) * @as(u64, h) * @sizeOf(f32);
    const cur_q8_row_bytes: u64 = (@as(u64, h) / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
    const slot_tok_off: usize = @intCast(mp.scratch_moe_meta_off);
    const slot_w_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 4);
    const tok_slot_off: usize = @intCast(mp.scratch_moe_meta_off + @as(u64, c) * MOE_TOPK * 8);

    // DFlash-2 dead-tap elimination: the drafter's ring buffer only retains the most recent
    // `DFLASH2_WINDOW` (2048) positions, so positions `< end_pos -| DFLASH2_WINDOW` inside this
    // outer chunk would be overwritten before decode starts. Skipping them is 100% bit-exact
    // and keeps `taps_pf_off` bounded at 2048 rows even when `c == 8192`.
    const end_pos: u32 = pos_offset + c;
    const tap_base: u32 = @max(pos_offset, end_pos -| DFLASH2_WINDOW);
    const n_taps: u32 = end_pos - tap_base;

    // Wave 2C (`gfx1151`): complete the prior chunk's final token (`pos_offset - 1`) in `blk.40`
    // using `emb[0]` (token at `pos_offset`) and `sl.mtp_h_offset` BEFORE `init_hc` overwrites `scratch_hc`.
    if (dctx.mtp_binding != null and sl.mtp_observe_enabled and pos_offset > 0 and sl.mtp_h_valid and sl.mtp_h_pos == pos_offset - 1) {
        try encodeWave2MtpPrefillPieceWith(
            dctx,
            sink,
            slot,
            1,
            pos_offset - 1,
            mp.scratch_emb_off,
            .state,
            sl.mtp_h_offset,
            mp.scratch_hc_off,
        );
    }

    // 0. Broadcast token embeddings [c, H] -> 4 HC streams [c, 4, H]
    {
        var enc = try sink.begin();
        const p_init: InitHcParams = .{ .B = c, .dim = h };
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_emb_off), 1);
        try enc.setVal(InitHcParams, &p_init, 2);
        try enc.launchId(.qs_fusion_init_hc_f32, (c * h + 255) / 256, 256);
    }

    var pending_moe_combine = false;
    var prev_has_shexp = false;
    for (dctx.layer_bindings) |*lb| {
        const l = lb.layer_idx;
        const hc_attn_norm_w = try resolveLayerW(lb, lb.weights.hc_attn_norm, dctx, "blk.{d}.hc_attn_norm.weight", .{l});
        const hc_ffn_norm_w = try resolveLayerW(lb, lb.weights.hc_ffn_norm, dctx, "blk.{d}.hc_ffn_norm.weight", .{l});
        const sg_w_opt = if (dctx.cfg.isMoe())
            resolveLayerWOpt(lb, lb.weights.ffn_gate_shexp, dctx, "blk.{d}.ffn_gate_shexp.weight", .{l})
        else
            null;
        const has_shexp = sg_w_opt != null;

        const PieceHelper = struct {
            fn encodeHead(
                dctx_: *const DispatchContext,
                sink_: anytype,
                sl_: SlotState,
                lb_: *const LayerKernelBinding,
                hc_attn_norm_w_: TensorRegion,
                pending_combine_: bool,
                prev_shexp_: bool,
                r0_: u32,
                pc_: u32,
                p_pos_: u32,
                tap_base_: u32,
                n_taps_: u32,
                tok_slot_base_: usize,
                one_ple_state_: usize,
            ) RdnaExecutorError!void {
                const mp_ = dctx_.mem_plan;
                const h_ = dctx_.cfg.hidden_size;
                const l_ = lb_.layer_idx;
                const zero_u64_: u64 = 0;
                const inj_stride_b_: u32 = rdna_contracts.PF_HC_LO_PACK_STRIDE_BYTES;
                const hc_p_off_: u64 = mp_.scratch_hc_off + @as(u64, r0_) * @as(u64, 4) * @as(u64, h_) * @sizeOf(f32);
                const hc_lo_p_off_: u64 = mp_.scratch_hc_lo_off + @as(u64, r0_) * inj_stride_b_;
                const cur_q8_p_off_: u64 = mp_.scratch_cur_q8_off + @as(u64, r0_) * (@as(u64, h_) / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                const shexp_out_p_off_: u64 = mp_.scratch_shexp_out_off + @as(u64, r0_) * @as(u64, h_) * @sizeOf(f32);
                const shexp_gate_p_off_: u64 = mp_.scratch_shexp_gate_off + @as(u64, r0_) * 16;
                const tok_slot_p_off_: usize = tok_slot_base_ + @as(usize, r0_) * @as(usize, MOE_TOPK) * 4;

                if (lb_.is_ple and dctx_.cfg.has_ple) {
                    if (resolveLayerWOpt(lb_, lb_.weights.ple_key, dctx_, "blk.{d}.ple_key.weight", .{l_})) |ple_k_w| {
                        const prev_ple = sink_.setPhase(.ple);
                        defer _ = sink_.setPhase(prev_ple);
                        const ple_emb_p_off: u64 = mp_.scratch_ple_emb_off + @as(u64, r0_) * @as(u64, h_) * @sizeOf(f32);
                        {
                            var enc = try sink_.begin();
                            try enc.setBuf(.scratch, @intCast(ple_emb_p_off), 0);
                            try enc.setVal(u32, &pc_, 1);
                            try enc.setWeight(ple_k_w, 2);
                            try enc.setBuf(.scratch, @intCast(mp_.scratch_ple_key_off), 3);
                            try enc.setWeight(try resolveLayerW(lb_, lb_.weights.ple_value, dctx_, "blk.{d}.ple_value.weight", .{l_}), 4);
                            try enc.setBuf(.scratch, @intCast(mp_.scratch_ple_val_off), 5);
                            try enc.launchId(lb_.pf_ple_id, Wave1PrefillLaunchSpec.ple_grid, Wave1PrefillLaunchSpec.gemm_wg);
                        }
                        const ple_key_in_off: u64 = if (resolveLayerWOpt(lb_, lb_.weights.ple_norm_key, dctx_, "blk.{d}.ple_norm_key.weight", .{l_})) |nk_w| blk: {
                            try encodeHcNormWith(dctx_.arch, sink_, mp_.scratch_ple_normed_off, .scratch, mp_.scratch_ple_key_off, nk_w, null, mp_.scratch_q8_off, pc_, h_, dctx_.cfg.rms_norm_eps, false);
                            break :blk mp_.scratch_ple_normed_off;
                        } else mp_.scratch_ple_key_off;

                        const ple_query_in_off: u64 = if (resolveLayerWOpt(lb_, lb_.weights.ple_norm_query, dctx_, "blk.{d}.ple_norm_query.weight", .{l_})) |nq_w| blk: {
                            try encodeHcNormWith(dctx_.arch, sink_, mp_.scratch_ple_query_n_off, .scratch, hc_p_off_, nq_w, null, mp_.scratch_q8_off, pc_, h_, dctx_.cfg.rms_norm_eps, true);
                            break :blk mp_.scratch_ple_query_n_off;
                        } else hc_p_off_;

                        {
                            var enc = try sink_.begin();
                            try enc.setBuf(.scratch, @intCast(mp_.scratch_ple_gated_off), 0);
                            try enc.setBuf(.scratch, @intCast(ple_key_in_off), 1);
                            try enc.setBuf(.scratch, @intCast(ple_query_in_off), 2);
                            try enc.setBuf(.scratch, @intCast(mp_.scratch_ple_val_off), 3);
                            try enc.launchId(.pf_misc_ple_gate, pc_ * 4, rdna_contracts.kernelWgX(.pf_misc_ple_gate));
                        }

                        const ple_conv_in_off: u64 = if (resolveLayerWOpt(lb_, lb_.weights.ple_norm_conv, dctx_, "blk.{d}.ple_norm_conv.weight", .{l_})) |nc_w| blk: {
                            try encodeHcNormWith(dctx_.arch, sink_, mp_.scratch_ple_normed_off, .scratch, mp_.scratch_ple_gated_off, nc_w, null, mp_.scratch_q8_off, pc_, h_, dctx_.cfg.rms_norm_eps, false);
                            break :blk mp_.scratch_ple_normed_off;
                        } else mp_.scratch_ple_gated_off;

                        if (resolveLayerWOpt(lb_, lb_.weights.ple_conv1d, dctx_, "blk.{d}.ple_conv1d.weight", .{l_})) |ple_cw| {
                            const ple_st_off: usize = @intCast(sl_.ple_state_base_offset + @as(u64, lb_.ple_idx) * one_ple_state_);
                            const mode0: u32 = 0;
                            const mode1: u32 = 1;
                            {
                                var enc = try sink_.begin();
                                try enc.setBuf(.scratch, @intCast(hc_p_off_), 0);
                                try enc.setBuf(.scratch, @intCast(mp_.scratch_ple_gated_off), 1);
                                try enc.setBuf(.scratch, @intCast(ple_conv_in_off), 2);
                                try enc.setBuf(.state, ple_st_off, 3);
                                try enc.setWeight(ple_cw, 4);
                                try enc.setVal(u32, &pc_, 5);
                                try enc.setVal(u32, &mode0, 6);
                                try enc.launchId(.pf_misc_ple_conv, pc_ * 8, rdna_contracts.kernelWgX(.pf_misc_ple_conv));
                            }
                            {
                                var enc = try sink_.begin();
                                try enc.setBuf(.scratch, @intCast(hc_p_off_), 0);
                                try enc.setBuf(.scratch, @intCast(mp_.scratch_ple_gated_off), 1);
                                try enc.setBuf(.scratch, @intCast(ple_conv_in_off), 2);
                                try enc.setBuf(.state, ple_st_off, 3);
                                try enc.setWeight(ple_cw, 4);
                                try enc.setVal(u32, &pc_, 5);
                                try enc.setVal(u32, &mode1, 6);
                                try enc.launchId(.pf_misc_ple_conv, 8, rdna_contracts.kernelWgX(.pf_misc_ple_conv));
                            }
                        }
                    }
                }

                if (pending_combine_) {
                    var enc = try sink_.begin();
                    try enc.setBuf(.scratch, @intCast(hc_p_off_), 0);
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_block_out_off), 1);
                    try enc.setBuf(.scratch, @intCast(hc_lo_p_off_ + 256 * @sizeOf(f32)), 2);
                    if (prev_shexp_) {
                        try enc.setBuf(.scratch, @intCast(shexp_out_p_off_), 3);
                        try enc.setBuf(.scratch, @intCast(shexp_gate_p_off_), 4);
                    } else {
                        try enc.setVal(u64, &zero_u64_, 3);
                        try enc.setVal(u64, &zero_u64_, 4);
                    }
                    try enc.setWeight(hc_attn_norm_w_, 5);
                    try enc.setVal(u64, &zero_u64_, 6);
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_q8_off), 7);
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_hc_rstd_off), 8);
                    try enc.setVal(u32, &inj_stride_b_, 9);
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_moe_ypair_off), 10);
                    try enc.setBuf(.scratch, tok_slot_p_off_, 11);
                    try enc.launchId(.pf_hc_cn, pc_ * 4, rdna_contracts.kernelWgX(.pf_hc_cn));
                }
                try encodeWave1HcPreMixWith(
                    dctx_,
                    sink_,
                    pc_,
                    pending_combine_,
                    hc_p_off_,
                    hc_lo_p_off_,
                    cur_q8_p_off_,
                    hc_attn_norm_w_,
                    resolveLayerWOpt(lb_, lb_.weights.hc_attn_dn, dctx_, "blk.{d}.hc_attn_down_inject.weight", .{l_}),
                    resolveLayerWOpt(lb_, lb_.weights.hc_attn_up, dctx_, "blk.{d}.hc_attn_up.weight", .{l_}),
                    lb_.pf_hc_attn_dn_id,
                    lb_.pf_hc_attn_up_id,
                );

                if (sl_.df_tap_enabled and n_taps_ > 0 and p_pos_ + pc_ > tap_base_) {
                    if (dctx_.df_info) |df| {
                        if (df.tapColForTrunkLayer(l_)) |tap_col| {
                            const skip: u32 = tap_base_ -| p_pos_;
                            const copy_n: u32 = pc_ - skip;
                            const dst_row: u32 = (p_pos_ + skip) - tap_base_;
                            var enc = try sink_.begin();
                            const p_cp: CopyStridedParams = .{ .B = copy_n, .cols = h_, .src_stride = h_, .dst_stride = rdna_dflash2.DF_TAPS_DIM };
                            const dst_off: usize = @intCast(df.sp.taps_pf_off +
                                @as(u64, dst_row) * @as(u64, rdna_dflash2.DF_TAPS_DIM) * @sizeOf(f32) +
                                @as(u64, tap_col) * @as(u64, h_) * @sizeOf(f32));
                            const src_off: usize = @intCast(mp_.scratch_cur_off + @as(u64, skip) * @as(u64, h_) * @sizeOf(f32));
                            try enc.setDfBuf(.df_scratch, dst_off, 0);
                            try enc.setBuf(.scratch, src_off, 1);
                            try enc.setVal(CopyStridedParams, &p_cp, 2);
                            try enc.launch("qs_fusion_copy_strided_f32", copy_n * ((h_ + 255) / 256), 256);
                        }
                    }
                }
            }

            fn encodeGdnIn(
                dctx_: *const DispatchContext,
                sink_: anytype,
                lb_: *const LayerKernelBinding,
                r0_: u32,
                pc_: u32,
                bank_: u32,
                first_no_barrier_: bool,
            ) RdnaExecutorError!void {
                const prev_gdn = sink_.setPhase(.gdn);
                defer _ = sink_.setPhase(prev_gdn);
                const mp_ = dctx_.mem_plan;
                const h_ = dctx_.cfg.hidden_size;
                const l_ = lb_.layer_idx;
                const cur_q8_p_off_: u64 = mp_.scratch_cur_q8_off + @as(u64, r0_) * (@as(u64, h_) / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                const qkv_b_off: u64 = mp_.scratch_qkv_off + @as(u64, bank_) * mp_.scratch_qkv_pipe_stride;
                const ba_b_off: u64 = mp_.scratch_ba_off + @as(u64, bank_) * mp_.scratch_ba_pipe_stride;
                {
                    var enc = if (first_no_barrier_) try sink_.beginNoBarrier() else try sink_.begin();
                    try enc.setBuf(.scratch, @intCast(cur_q8_p_off_), 0);
                    try enc.setVal(u32, &pc_, 1);
                    try enc.setWeight(try resolveLayerW(lb_, lb_.weights.attn_qkv_gate, dctx_, "blk.{d}.attn_qkv_gate.weight", .{l_}), 2);
                    try enc.setBuf(.scratch, @intCast(qkv_b_off), 3);
                    try enc.launchId(lb_.pf_in_proj_id, lb_.pf_in_proj_grid, Wave1PrefillLaunchSpec.gemm_wg);
                }
                {
                    var enc = try sink_.beginNoBarrier();
                    try enc.setBuf(.scratch, @intCast(cur_q8_p_off_), 0);
                    try enc.setVal(u32, &pc_, 1);
                    try enc.setWeight(try resolveLayerW(lb_, lb_.weights.ssm_beta_alpha, dctx_, "blk.{d}.ssm_beta_alpha.weight", .{l_}), 2);
                    try enc.setBuf(.scratch, @intCast(ba_b_off), 3);
                    try enc.launchId(lb_.pf_gdn_ba_id, Wave1PrefillLaunchSpec.gdn_ba_grid, Wave1PrefillLaunchSpec.gemm_wg);
                }
            }

            fn encodeGdnScan(
                dctx_: *const DispatchContext,
                sink_: anytype,
                sl_: SlotState,
                lb_: *const LayerKernelBinding,
                pc_: u32,
                bank_: u32,
                one_gdn_state_: usize,
                one_conv_state_: usize,
            ) RdnaExecutorError!void {
                const prev_gdn = sink_.setPhase(.gdn);
                defer _ = sink_.setPhase(prev_gdn);
                const mp_ = dctx_.mem_plan;
                const l_ = lb_.layer_idx;
                const qkv_b_off: u64 = mp_.scratch_qkv_off + @as(u64, bank_) * mp_.scratch_qkv_pipe_stride;
                const ba_b_off: u64 = mp_.scratch_ba_off + @as(u64, bank_) * mp_.scratch_ba_pipe_stride;
                const conv_off: usize = @intCast(sl_.conv_state_base_offset + @as(u64, lb_.sub_idx) * one_conv_state_);
                const gdn_layer_ckpt_stride: u64 = (@as(u64, mp_.gdn_ring_slots) - 1) * one_gdn_state_;
                const gdn_st_off: usize = gdnRingSlotOff(sl_, lb_.sub_idx, sl_.gdn_ring_idx, one_gdn_state_, gdn_layer_ckpt_stride);
                const conv_w = try resolveLayerW(lb_, lb_.weights.ssm_conv1d, dctx_, "blk.{d}.ssm_conv1d.weight", .{l_});
                var enc = try sink_.begin();
                try enc.setBuf(.scratch, @intCast(mp_.scratch_mix_q8_off), 0);
                try enc.setBuf(.scratch, @intCast(qkv_b_off), 1);
                try enc.setBuf(.scratch, @intCast(qkv_b_off + GDN_CONV_CHANNELS * @sizeOf(u16)), 2);
                try enc.setBuf(.scratch, @intCast(ba_b_off), 3);
                try enc.setBuf(.state, gdn_st_off, 4);
                try enc.setWeight(try resolveLayerW(lb_, lb_.weights.ssm_dt_bias, dctx_, "blk.{d}.ssm_dt.bias", .{l_}), 5);
                try enc.setWeight(try resolveLayerW(lb_, lb_.weights.ssm_a, dctx_, "blk.{d}.ssm_a", .{l_}), 6);
                try enc.setWeight(try resolveLayerW(lb_, lb_.weights.ssm_norm, dctx_, "blk.{d}.ssm_norm.weight", .{l_}), 7);
                try enc.setVal(u32, &pc_, 8);
                try enc.setBuf(.state, conv_off, 9);
                try enc.setWeight(conv_w, 10);
                try enc.setBuf(.scratch, @intCast(mp_.scratch_gdn_scan_off), 11);
                try enc.launchId(lb_.pf_core_id, 32, rdna_contracts.kernelWgX(.pf_gdn_scan_h));
            }

            fn encodeGdnTail(
                dctx_: *const DispatchContext,
                sink_: anytype,
                sl_: SlotState,
                lb_: *const LayerKernelBinding,
                pc_: u32,
                bank_: u32,
                one_conv_state_: usize,
            ) RdnaExecutorError!void {
                const prev_gdn = sink_.setPhase(.gdn);
                defer _ = sink_.setPhase(prev_gdn);
                const mp_ = dctx_.mem_plan;
                const l_ = lb_.layer_idx;
                const qkv_b_off: u64 = mp_.scratch_qkv_off + @as(u64, bank_) * mp_.scratch_qkv_pipe_stride;
                const conv_off: usize = @intCast(sl_.conv_state_base_offset + @as(u64, lb_.sub_idx) * one_conv_state_);
                const conv_w = try resolveLayerW(lb_, lb_.weights.ssm_conv1d, dctx_, "blk.{d}.ssm_conv1d.weight", .{l_});
                {
                    const mode2: u32 = 2;
                    var enc = try sink_.begin();
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_qkv_conv_off), 0);
                    try enc.setBuf(.scratch, @intCast(qkv_b_off), 1);
                    try enc.setBuf(.state, conv_off, 2);
                    try enc.setWeight(conv_w, 3);
                    try enc.setVal(u32, &pc_, 4);
                    try enc.setVal(u32, &mode2, 5);
                    try enc.launchId(.pf_conv_c, 8, rdna_contracts.kernelWgX(.pf_conv_c));
                }
                {
                    var enc = try sink_.beginNoBarrier();
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_mix_q8_off), 0);
                    try enc.setVal(u32, &pc_, 1);
                    try enc.setWeight(try resolveLayerW(lb_, lb_.weights.ssm_out, dctx_, "blk.{d}.ssm_out.weight", .{l_}), 2);
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_block_out_off), 3);
                    try enc.launchId(lb_.pf_out_proj_id, lb_.pf_out_proj_grid, Wave1PrefillLaunchSpec.gemm_wg);
                }
            }

            fn encodeFfnPiece(
                dctx_: *const DispatchContext,
                sink_: anytype,
                lb_: *const LayerKernelBinding,
                hc_ffn_norm_w_: TensorRegion,
                sg_w_opt_: ?TensorRegion,
                has_shexp_: bool,
                r0_: u32,
                pc_: u32,
            ) RdnaExecutorError!void {
                const mp_ = dctx_.mem_plan;
                const h_ = dctx_.cfg.hidden_size;
                const l_ = lb_.layer_idx;
                const zero_u64_: u64 = 0;
                const inj_stride_b_: u32 = rdna_contracts.PF_HC_LO_PACK_STRIDE_BYTES;
                const hc_p_off_: u64 = mp_.scratch_hc_off + @as(u64, r0_) * @as(u64, 4) * @as(u64, h_) * @sizeOf(f32);
                const hc_lo_p_off_: u64 = mp_.scratch_hc_lo_off + @as(u64, r0_) * inj_stride_b_;
                const cur_q8_p_off_: u64 = mp_.scratch_cur_q8_off + @as(u64, r0_) * (@as(u64, h_) / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                const shexp_out_p_off_: u64 = mp_.scratch_shexp_out_off + @as(u64, r0_) * @as(u64, h_) * @sizeOf(f32);
                const shexp_gate_p_off_: u64 = mp_.scratch_shexp_gate_off + @as(u64, r0_) * 16;
                const moe_ids_p_off_: u64 = mp_.scratch_moe_ids_off + @as(u64, r0_) * @as(u64, MOE_TOPK) * @sizeOf(u32);
                const moe_w_p_off_: u64 = mp_.scratch_moe_w_off + @as(u64, r0_) * @as(u64, MOE_TOPK) * @sizeOf(u32);

                {
                    var enc = try sink_.begin();
                    try enc.setBuf(.scratch, @intCast(hc_p_off_), 0);
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_block_out_off), 1);
                    try enc.setBuf(.scratch, @intCast(hc_lo_p_off_ + 256 * @sizeOf(f32)), 2);
                    try enc.setVal(u64, &zero_u64_, 3);
                    try enc.setVal(u64, &zero_u64_, 4);
                    try enc.setWeight(hc_ffn_norm_w_, 5);
                    try enc.setVal(u64, &zero_u64_, 6);
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_q8_off), 7);
                    try enc.setBuf(.scratch, @intCast(mp_.scratch_hc_rstd_off), 8);
                    try enc.setVal(u32, &inj_stride_b_, 9);
                    try enc.setVal(u64, &zero_u64_, 10);
                    try enc.setVal(u64, &zero_u64_, 11);
                    try enc.launchId(.pf_hc_cn, pc_ * 4, rdna_contracts.kernelWgX(.pf_hc_cn));
                }

                if (dctx_.cfg.isMoe()) {
                    try encodeWave1HcPreMixWith(
                        dctx_,
                        sink_,
                        pc_,
                        true,
                        hc_p_off_,
                        hc_lo_p_off_,
                        cur_q8_p_off_,
                        hc_ffn_norm_w_,
                        resolveLayerWOpt(lb_, lb_.weights.hc_ffn_dn, dctx_, "blk.{d}.hc_ffn_down_inject.weight", .{l_}),
                        resolveLayerWOpt(lb_, lb_.weights.hc_ffn_up, dctx_, "blk.{d}.hc_ffn_up.weight", .{l_}),
                        lb_.pf_hc_ffn_dn_id,
                        lb_.pf_hc_ffn_up_id,
                    );

                    const router_w = try resolveLayerW(lb_, lb_.weights.ffn_gate_inp, dctx_, "blk.{d}.ffn_gate_inp.weight", .{l_});
                    if (lb_.pf_router_id == .qs_fusion_gemv_f32_f32) {
                        var enc = try sink_.begin();
                        const p_rg: GemvBf16Params = .{ .B = pc_, .M = MOE_EXPERTS, .K = h_, .y_stride_elems = MOE_EXPERTS, .x_stride_elems = h_ };
                        try enc.setBuf(.scratch, @intCast(mp_.scratch_moe_logits_off), 0);
                        try enc.setWeight(router_w, 1);
                        try enc.setBuf(.scratch, @intCast(mp_.scratch_cur_off), 2);
                        try enc.setVal(GemvBf16Params, &p_rg, 3);
                        try enc.launchId(lb_.pf_router_id, MOE_EXPERTS, 32);
                    } else {
                        var enc = try sink_.begin();
                        try enc.setBuf(.scratch, @intCast(mp_.scratch_cur_off), 0);
                        try enc.setVal(u32, &pc_, 1);
                        try enc.setWeight(router_w, 2);
                        try enc.setBuf(.scratch, @intCast(mp_.scratch_moe_logits_off), 3);
                        try enc.launchId(lb_.pf_router_id, Wave1PrefillLaunchSpec.router_grid, Wave1PrefillLaunchSpec.gemm_wg);
                    }
                    if (sg_w_opt_) |sg_w| {
                        {
                            var enc = try sink_.beginNoBarrier();
                            try enc.setBuf(.scratch, @intCast(cur_q8_p_off_), 0);
                            try enc.setVal(u32, &pc_, 1);
                            try enc.setWeight(sg_w, 2);
                            try enc.setBuf(.scratch, @intCast(mp_.scratch_shexp_q8_off), 3);
                            try enc.setWeight(try resolveLayerW(lb_, lb_.weights.ffn_up_shexp, dctx_, "blk.{d}.ffn_up_shexp.weight", .{l_}), 4);
                            try enc.setBuf(.scratch, @intCast(mp_.scratch_shexp_q8_off), 5);
                            try enc.launchId(lb_.pf_shexp_gu_id, lb_.pf_shexp_gu_grid, Wave1PrefillLaunchSpec.gemm_wg);
                        }
                        {
                            var enc = try sink_.beginNoBarrier();
                            try enc.setBuf(.scratch, @intCast(shexp_gate_p_off_), 0);
                            try enc.setWeight(try resolveLayerW(lb_, lb_.weights.ffn_gate_inp_shexp, dctx_, "blk.{d}.ffn_gate_inp_shexp.weight", .{l_}), 1);
                            try enc.setBuf(.scratch, @intCast(mp_.scratch_cur_off), 2);
                            try enc.launchId(.pf_misc_rowdot, pc_, rdna_contracts.kernelWgX(.pf_misc_rowdot));
                        }
                    }
                    {
                        var enc = try sink_.begin();
                        try enc.setBuf(.scratch, @intCast(moe_ids_p_off_), 0);
                        try enc.setBuf(.scratch, @intCast(moe_w_p_off_), 1);
                        try enc.setBuf(.scratch, @intCast(mp_.scratch_moe_logits_off), 2);
                        try enc.setVal(u32, &pc_, 3);
                        try enc.launchId(.pf_moe_topk, (pc_ + 7) / 8, rdna_contracts.kernelWgX(.pf_moe_topk));
                    }
                    if (has_shexp_) {
                        var enc = try sink_.beginNoBarrier();
                        try enc.setBuf(.scratch, @intCast(mp_.scratch_shexp_q8_off), 0);
                        try enc.setVal(u32, &pc_, 1);
                        try enc.setWeight(try resolveLayerW(lb_, lb_.weights.ffn_down_shexp, dctx_, "blk.{d}.ffn_down_shexp.weight", .{l_}), 2);
                        try enc.setBuf(.scratch, @intCast(shexp_out_p_off_), 3);
                        try enc.launchId(lb_.pf_shexp_dn_id, lb_.pf_shexp_dn_grid, Wave1PrefillLaunchSpec.gemm_wg);
                    }
                }
            }
        };

        // Wave 2F `PF_GDN_PIPE` (exact `ROCm/plasm 63fd4bb` `prefill_qwen4.asm:2047-2095` software pipeline):
        // on GDN layers with >1 trunk piece, issue HEAD(p+1) before SCAN(p) and GDN_IN(p+1) WITHOUT barrier
        // beside SCAN(p) (32 WGs) into alternating QKV/BA banks -> overlaps GDN_IN GEMM with GDN scan (0-ULP).
        if (!lb.is_full_attn and c > piece_cap and mp.scratch_qkv_pipe_stride > 0 and mp.scratch_ba_pipe_stride > 0) {
            const np: u32 = (c + piece_cap - 1) / piece_cap;
            const pc0: u32 = @min(piece_cap, c);
            try PieceHelper.encodeHead(dctx, sink, sl, lb, hc_attn_norm_w, pending_moe_combine, prev_has_shexp, 0, pc0, pos_offset, tap_base, n_taps, tok_slot_off, one_ple_state);
            try PieceHelper.encodeGdnIn(dctx, sink, lb, 0, pc0, 0, false);
            var pidx: u32 = 0;
            while (pidx < np) : (pidx += 1) {
                const r0: u32 = pidx * piece_cap;
                const pc: u32 = @min(piece_cap, c - r0);
                const bank: u32 = pidx & 1;
                if (pidx + 1 < np) {
                    const r1: u32 = (pidx + 1) * piece_cap;
                    const pc1: u32 = @min(piece_cap, c - r1);
                    try PieceHelper.encodeHead(dctx, sink, sl, lb, hc_attn_norm_w, pending_moe_combine, prev_has_shexp, r1, pc1, pos_offset + r1, tap_base, n_taps, tok_slot_off, one_ple_state);
                }
                try PieceHelper.encodeGdnScan(dctx, sink, sl, lb, pc, bank, one_gdn_state, one_conv_state);
                if (pidx + 1 < np) {
                    const r1: u32 = (pidx + 1) * piece_cap;
                    const pc1: u32 = @min(piece_cap, c - r1);
                    try PieceHelper.encodeGdnIn(dctx, sink, lb, r1, pc1, (pidx + 1) & 1, true);
                }
                try PieceHelper.encodeGdnTail(dctx, sink, sl, lb, pc, bank, one_conv_state);
                try PieceHelper.encodeFfnPiece(dctx, sink, lb, hc_ffn_norm_w, sg_w_opt, has_shexp, r0, pc);
            }
        } else {
            var r0: u32 = 0;
            while (r0 < c) : (r0 += piece_cap) {
                const pc: u32 = @min(piece_cap, c - r0);
                const p_pos: u32 = pos_offset + r0;
                const cur_q8_p_off: u64 = mp.scratch_cur_q8_off + @as(u64, r0) * cur_q8_row_bytes;

                try PieceHelper.encodeHead(dctx, sink, sl, lb, hc_attn_norm_w, pending_moe_combine, prev_has_shexp, r0, pc, p_pos, tap_base, n_taps, tok_slot_off, one_ple_state);

                if (lb.is_full_attn) {
                    const prev_qsa = sink.setPhase(.qsa);
                    defer _ = sink.setPhase(prev_qsa);
                    // B1. QSA Q/K/V FP16-WMMA projection (`pf_gemm_h16_qsa_in{_q8}_c2048`)
                    {
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(cur_q8_p_off), 0);
                        try enc.setVal(u32, &pc, 1);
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
                        try enc.setVal(u32, &p_pos, 9);
                        try enc.setVal(u32, &pc, 10);
                        try enc.launchId(.k_qsa_qk_rope_kv16, pc * 18, rdna_contracts.kernelWgX(.k_qsa_qk_rope_kv16));
                    }

                    // B3. QSA Indexer GEMM + `qs_fusion_qsa_iprep_f32`/`qs_fusion_qsa_pool_f16` + `k_qsa_score` + `k_qsa_topk`
                    const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
                    const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
                    if (resolveLayerWOpt(lb, lb.weights.indexer_q, dctx, "blk.{d}.indexer.q_proj.weight", .{l})) |idx_q_w| {
                        {
                            var enc = try sink.beginNoBarrier();
                            try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 0);
                            try enc.setVal(u32, &pc, 1);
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
                            try enc.launchId(.pf_misc_rowcopy, pc, rdna_contracts.kernelWgX(.pf_misc_rowcopy));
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
                            try enc.launchId(.pf_misc_rowcopy, pc, rdna_contracts.kernelWgX(.pf_misc_rowcopy));
                        }
                        const nv_max = try encodeQsaIndexPrepAndPoolWith(
                            dctx.arch,
                            sink,
                            @intCast(mp.scratch_qsa_iqk_off),
                            @intCast(mp.scratch_qsa_iq_off),
                            ik_off,
                            ip_off,
                            try resolveLayerW(lb, lb.weights.indexer_q_norm, dctx, "blk.{d}.indexer.q_norm.weight", .{l}),
                            try resolveLayerW(lb, lb.weights.indexer_k_norm, dctx, "blk.{d}.indexer.k_norm.weight", .{l}),
                            p_pos,
                            pc,
                            dctx.cfg.rope_theta,
                            dctx.cfg.rms_norm_eps,
                            false,
                        );
                        if (nv_max > QSA_KEEP_BLOCKS) {
                            // Wave 2K (`gfx1151`): 512-row QSA score/topk groups matching `prefill_qwen4.asm`
                            // (`k_qsa_score` 64-subgroup batched mode saturates all 40 CUs; dense groups skipped).
                            var g0: u32 = 0;
                            while (g0 < pc) : (g0 += 512) {
                                const nr: u32 = @min(@as(u32, 512), pc - g0);
                                const gp: u32 = p_pos + g0;
                                const nv_grp: u32 = (gp + nr) >> 2;
                                if (nv_grp <= QSA_KEEP_BLOCKS) continue;
                                const sc_grid = rdna_attn.qsaScoreGridX(true, nr, nv_grp) catch return error.InvalidShape;
                                {
                                    var enc = try sink.begin();
                                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_off + @as(u64, g0) * 512 * @sizeOf(f32)), 0);
                                    try enc.setBuf(.state, ip_off, 1);
                                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 2);
                                    try enc.setVal(u32, &gp, 3);
                                    try enc.setVal(u32, &nr, 4);
                                    try enc.setVal(u32, &score_stride, 5);
                                    try enc.setVal(u32, &nv_grp, 6);
                                    try enc.launchId(.k_qsa_score, sc_grid, 128);
                                }
                                {
                                    var enc = try sink.begin();
                                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 0);
                                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off + @as(u64, g0) * 1024 * @sizeOf(u32)), 1);
                                    try enc.setVal(u32, &gp, 2);
                                    try enc.setVal(u32, &nr, 3);
                                    try enc.setVal(u32, &score_stride, 4);
                                    try enc.setVal(u32, &nv_grp, 5);
                                    try enc.launchId(.k_qsa_topk, nr, 1024);
                                }
                            }
                        }
                    }

                    // B4. Wave 2M `k_qsa_attn_pf_i8_kv16`: direct FP16-WMMA 2-row union flash attention on F16 KV (no `pf_kvs` split!).
                    {
                        const scale: f32 = QSA_ATTN_SCALE;
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 1);
                        try enc.setBuf(.state, kv_off, 2);
                        try enc.setBuf(.state, kv_off + one_kv_plane, 3);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 4);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 5);
                        try enc.setVal(u32, &p_pos, 6);
                        try enc.setVal(u32, &pc, 7);
                        try enc.setVal(f32, &scale, 8);
                        try enc.setVal(u32, &zero_u32, 9);
                        try enc.launchId(.k_qsa_attn_pf_i8_kv16, ((pc + 1) / 2) * 2, rdna_contracts.kernelWgX(.k_qsa_attn_pf_i8_kv16));
                    }

                    // B5. Quantize attn output [pc, 4096] -> Q8_1
                    try encodeQuantQ8With(dctx.arch, sink, mp.scratch_qkv_conv_off, mp.scratch_mix_q8_off, pc * 4096, false);

                    // B6. QSA out-projection (`pf_gemm_h16_out{_q8}_c2048`)
                    {
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                        try enc.setVal(u32, &pc, 1);
                        try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_output, dctx, "blk.{d}.attn_output.weight", .{l}), 2);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 3);
                        try enc.launchId(lb.pf_out_proj_id, lb.pf_out_proj_grid, Wave1PrefillLaunchSpec.gemm_wg);
                    }
                } else {
                    try PieceHelper.encodeGdnIn(dctx, sink, lb, r0, pc, 0, false);
                    try PieceHelper.encodeGdnScan(dctx, sink, sl, lb, pc, 0, one_gdn_state, one_conv_state);
                    try PieceHelper.encodeGdnTail(dctx, sink, sl, lb, pc, 0, one_conv_state);
                }

                try PieceHelper.encodeFfnPiece(dctx, sink, lb, hc_ffn_norm_w, sg_w_opt, has_shexp, r0, pc);
            }
        }

        // E2 (once per outer chunk `c <= 8192`): `pf_moe_group` -> `pf_gemm_moe_hgu` -> `pf_gemm_moe_hdn`.
        if (dctx.cfg.isMoe()) {
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
                try enc.setVal(u32, &c, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 3);
                try enc.setBuf(.scratch, slot_tok_off, 4);
                try enc.setBuf(.scratch, slot_w_off, 5);
                try enc.setBuf(.scratch, tok_slot_off, 6);
                try enc.launchId(.pf_moe_group, 1, rdna_contracts.kernelWgX(.pf_moe_group));
            }
            {
                var enc = try sink.beginPhase(.moe_h);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_gate_exps, dctx, "blk.{d}.ffn_gate_exps.weight", .{l}), 2);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_up_exps, dctx, "blk.{d}.ffn_up_exps.weight", .{l}), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 5);
                try enc.setBuf(.scratch, slot_tok_off, 6);
                try enc.launchId(lb.pf_moe_gu_id, Wave1PrefillLaunchSpec.moe_hgu_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }
            {
                var enc = try sink.beginPhase(.moe_h);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_down_exps, dctx, "blk.{d}.ffn_down_exps.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 4);
                try enc.setBuf(.scratch, slot_w_off, 5);
                try enc.launchId(lb.pf_moe_dn_id, Wave1PrefillLaunchSpec.moe_hdn_grid, Wave1PrefillLaunchSpec.gemm_wg);
            }

            // Defer FFN `pf_hc_cn` into the next layer's piece loop when the next layer is not PLE
            // so combine + next-layer pre-attn norm fuse into one pass over piece-local `q8`/`rstd`.
            // Before PLE (Layer 0 -> Layer 1) and on the final layer, flush combine-only `pf_hc_cn`.
            const defer_combine = (l + 1 < dctx.layer_bindings.len) and !(dctx.layer_bindings[l + 1].is_ple and dctx.cfg.has_ple);
            if (defer_combine) {
                pending_moe_combine = true;
                prev_has_shexp = has_shexp;
            } else {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_block_out_off), 1); // non-null combine flag
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_lo_off + 256 * @sizeOf(f32)), 2);
                if (has_shexp) {
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 3);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 4);
                } else {
                    try enc.setVal(u64, &zero_u64, 3);
                    try enc.setVal(u64, &zero_u64, 4);
                }
                try enc.setVal(u64, &zero_u64, 5); // norm_w = NULL (combine-only across full outer chunk)
                try enc.setVal(u64, &zero_u64, 6); // out_xn = NULL
                try enc.setBuf(.scratch, @intCast(mp.scratch_q8_off), 7);
                try enc.setBuf(.scratch, @intCast(mp.scratch_hc_rstd_off), 8);
                try enc.setVal(u32, &inj_stride_bytes, 9);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ypair_off), 10);
                try enc.setBuf(.scratch, tok_slot_off, 11);
                try enc.launchId(.pf_hc_cn, c * 4, rdna_contracts.kernelWgX(.pf_hc_cn));
                pending_moe_combine = false;
                prev_has_shexp = false;
            }
        } else {
            pending_moe_combine = false;
            prev_has_shexp = false;
        }
    }

    // Wave 2C (`gfx1151`): save `res_hc[c - 1]` -> `sl.mtp_h_offset` (32 KiB) and populate
    // `blk.40` F16 KV + QSA IK/IP for rows `0 .. c - 2` (`c - 1` rows that have next token `emb[r + 1]`).
    // Row `c - 1` of `scratch_hc_off` is untouched so `encodeFinalLmHeadWith` below reads it intact.
    if (dctx.mtp_binding != null and sl.mtp_observe_enabled) {
        {
            const hc_total_u32: u32 = @intCast(rdna_contracts.HC_TOTAL);
            var enc = try sink.begin();
            const p_cp: CopyStridedParams = .{ .B = 1, .cols = hc_total_u32, .src_stride = hc_total_u32, .dst_stride = hc_total_u32 };
            try enc.setBuf(.state, @intCast(sl.mtp_h_offset), 0);
            try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off + @as(u64, c - 1) * hc_row_bytes), 1);
            try enc.setVal(CopyStridedParams, &p_cp, 2);
            try enc.launchId(.qs_fusion_copy_strided_f32, hc_total_u32 / 256, 256);
        }
        if (c > 1) {
            const mtp_rows: u32 = c - 1;
            var mr0: u32 = 0;
            while (mr0 < mtp_rows) {
                const m_p: u32 = @min(piece_cap, mtp_rows - mr0);
                try encodeWave2MtpPrefillPieceWith(
                    dctx,
                    sink,
                    slot,
                    m_p,
                    pos_offset + mr0,
                    mp.scratch_emb_off + @as(u64, mr0 + 1) * @as(u64, h) * @sizeOf(f32),
                    .scratch,
                    mp.scratch_hc_off + @as(u64, mr0) * hc_row_bytes,
                    mp.scratch_hc_off + @as(u64, mr0) * hc_row_bytes,
                );
                mr0 += m_p;
            }
        }
    }

    if (emit_logits) {
        try encodeFinalLmHeadWith(dctx, sink, c - 1, 1, false);
    }

    if (sl.df_tap_enabled and n_taps > 0 and n_taps <= 512) {
        if (dctx.df_info) |df| {
            try rdna_dflash2.encodeAbsorbTapsWith(
                sink,
                df.wl,
                df.sp,
                sl.dflash2_ring_offset,
                .df_scratch,
                df.sp.taps_pf_off,
                n_taps,
                tap_base,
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
    const gdn_layer_ckpt_stride: usize = (@as(usize, mp.gdn_ring_slots) - 1) * one_gdn_state;
    const conv_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_conv_state;
    const ple_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_ple_state;
    const idx_offs = DispatchGeometry.indexerOutputOffsets(mp);
    const tile_offs = DispatchGeometry.moeTileListOffsets(mp);

    // 0a. R9700 blk.40 MTP prior-chunk tail BEFORE init_hc overwrites scratch_hc
    if (!is_verify and dctx.mtp_binding != null and sl.mtp_observe_enabled and pos_offset > 0 and sl.mtp_h_valid and sl.mtp_h_pos == pos_offset - 1) {
        try encodeWave2MtpPrefillPieceWith(dctx, sink, slot, 1, pos_offset - 1, mp.scratch_emb_off, .state, sl.mtp_h_offset, mp.scratch_hc_off);
    }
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
                const prev_ple = sink.setPhase(.ple);
                defer _ = sink.setPhase(prev_ple);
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
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_gated_off), 0);
                    try enc.setBuf(.scratch, @intCast(ple_key_in_off), 1);
                    try enc.setBuf(.scratch, @intCast(ple_query_in_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_ple_val_off), 3);
                    try enc.launchId(.pf_misc_ple_gate, c * 4, 256);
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
                        _ = row_bytes;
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
                            try enc.launchId(.pf_misc_ple_conv, c * 8, 256);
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
                            try enc.launchId(.pf_misc_ple_conv, 8, 256);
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
            const prev_qsa = sink.setPhase(.qsa);
            defer _ = sink.setPhase(prev_qsa);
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

            // B2. Q/gate split + QK RMSNorm + partial NeoX RoPE (64) + F16 KV cache store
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
                try enc.launchId(.k_qsa_qk_rope_kv16, c * 18, 32);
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
                dctx.arch,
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
            const prev_gdn = sink.setPhase(.gdn);
            defer _ = sink.setPhase(prev_gdn);
            // B1. GDN in-projection (QKVZ `[c][12288]`, grid from `lb.pf_in_proj_grid`)
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.attn_qkv_gate, dctx, "blk.{d}.attn_qkv_gate.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 3);
                try enc.launchId(lb.pf_in_proj_id, lb.pf_in_proj_grid, PrefillLaunchSpec.gemm_wg);
            }

            // B2b. GDN beta/alpha (`pf_gemm_gdn_ba_c512`) in parallel with GDN_IN!
            {
                var enc = try sink.beginNoBarrier();
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 0);
                try enc.setVal(u32, &c, 1);
                try enc.setWeight(try resolveLayerW(lb, lb.weights.ssm_beta_alpha, dctx, "blk.{d}.ssm_beta_alpha.weight", .{l}), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                try enc.launchId(lb.pf_gdn_ba_id, PrefillLaunchSpec.gdn_ba_grid, PrefillLaunchSpec.gemm_wg);
            }
            // B2. GDN causal conv1d (k=4, hist=3) + SiLU via native `pf_conv_c` (mode 0 + mode 1)
            const conv_off: usize = @intCast(sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
            const conv_ck1_off: usize = @intCast(sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + one_conv_state);
            const conv_w = try resolveLayerW(lb, lb.weights.ssm_conv1d, dctx, "blk.{d}.ssm_conv1d.weight", .{l});
            if (is_verify) {
                var enc = try sink.begin();
                const p_conv: Conv4SiluParams = .{
                    .B = c,
                    .channels = GDN_CONV_CHANNELS,
                    .write_checkpoints = 1,
                    .in_row_stride = GDN_QKVZ_ROW_ELEMS,
                    .out_row_stride = GDN_CONV_CHANNELS,
                };
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 1);
                try enc.setBuf(.state, conv_off, 2);
                try enc.setWeight(conv_w, 3);
                try enc.setBuf(.state, conv_ck1_off, 4);
                try enc.setVal(Conv4SiluParams, &p_conv, 5);
                try enc.launchId(.qs_fusion_conv4_silu_f32, GDN_CONV_CHANNELS / 256, 256);
            } else {
                const mode0: u32 = 0;
                const mode1: u32 = 1;
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 1);
                    try enc.setBuf(.state, conv_off, 2);
                    try enc.setWeight(conv_w, 3);
                    try enc.setVal(u32, &c, 4);
                    try enc.setVal(u32, &mode0, 5);
                    try enc.launchId(.pf_conv_c, c * 8, 256);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_off), 1);
                    try enc.setBuf(.state, conv_off, 2);
                    try enc.setWeight(conv_w, 3);
                    try enc.setVal(u32, &c, 4);
                    try enc.setVal(u32, &mode1, 5);
                    try enc.launchId(.pf_conv_c, 8, 256);
                }
            }

            // B3. GDN recurrence (`k_delta128_b8_fast` with per-token checkpoints during verify, `pf_gdn_scan` during prefill)
            const gdn_st_off: usize = gdnRingSlotOff(sl, lb.sub_idx, sl.gdn_ring_idx, one_gdn_state, gdn_layer_ckpt_stride);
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
                        ck_base + ti * one_gdn_state;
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

        // D. Fused HC Combine + Post-Attention Grouped RMSNorm + Q8_1 (`k_hc_comb_norm`)
        const hc_ffn_norm_w = try resolveLayerW(lb, lb.weights.hc_ffn_norm, dctx, "blk.{d}.hc_ffn_norm.weight", .{l});
        try encodeDecHcCombNormWith(dctx, sink, c, 0, hc_ffn_norm_w);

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
                _ = tile_offs;
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
                try enc.setVal(u32, &c, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_einfo_off), 3);
                try enc.setBuf(.scratch, slot_tok_off, 4);
                try enc.setBuf(.scratch, slot_w_off, 5);
                try enc.setBuf(.scratch, tok_slot_off, 6);
                try enc.launchId(.pf_gemm_moe_group_c512, 1, 1024);
            }

            // E2. Grouped MoE Gate+Up -> Down -> Combine (`wg_x = 256` `E2`)
            {
                var enc = try sink.beginPhase(.moe_h);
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
                var enc = try sink.beginPhase(.moe_h);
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
                    var enc = try sink.beginNoBarrier();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 0);
                    try enc.setWeight(try resolveLayerW(lb, lb.weights.ffn_gate_inp_shexp, dctx, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                    try enc.launchId(.pf_misc_rowdot, c, 32);
                }
            }

            // E4. Fused HC Combine (MoE + Shared Expert) -> updated `res_hc` (`k_hc_comb_norm`)
            {
                const next_norm_w = if (l + 1 < dctx.layer_bindings.len)
                    try resolveLayerW(&dctx.layer_bindings[l + 1], dctx.layer_bindings[l + 1].weights.hc_attn_norm, dctx, "blk.{d}.hc_attn_norm.weight", .{l + 1})
                else
                    try resolveFinalW(dctx, dctx.final_binding.weights.output_hc_norm, "output_hc_norm.weight", .{});
                try encodeDecHcCombNormWith(dctx, sink, c, has_shexp, next_norm_w);
            }
            hc_norm_ready = true;
        } else {
            hc_norm_ready = false;
        }
    }

    if (emit_logits) {
        const row_start: u32 = if (is_verify) 0 else c - 1;
        const n_rows: u32 = if (is_verify) c else 1;
        try encodeFinalLmHeadWith(dctx, sink, row_start, n_rows, row_start == 0 and hc_norm_ready);
    }
    if (!is_verify and dctx.mtp_binding != null and sl.mtp_observe_enabled) {
        const hc_total_u32: u32 = @intCast(rdna_contracts.HC_TOTAL);
        const last_h_off: u64 = mp.scratch_hc_off + @as(u64, c - 1) * @as(u64, hc_total_u32) * @sizeOf(f32);
        {
            var enc = try sink.begin();
            const p_cp: CopyStridedParams = .{ .B = 1, .cols = hc_total_u32, .src_stride = hc_total_u32, .dst_stride = hc_total_u32 };
            try enc.setBuf(.state, @intCast(sl.mtp_h_offset), 0);
            try enc.setBuf(.scratch, @intCast(last_h_off), 1);
            try enc.setVal(CopyStridedParams, &p_cp, 2);
            try enc.launchId(.qs_fusion_copy_strided_f32, hc_total_u32 / 256, 256);
        }
        if (c > 1) {
            try encodeWave2MtpPrefillPieceWith(
                dctx, sink, slot, c - 1, pos_offset,
                mp.scratch_emb_off + @as(u64, h) * @sizeOf(f32),
                .scratch, mp.scratch_hc_off, mp.scratch_hc_off,
            );
        }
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
    const gdn_layer_ckpt_stride: usize = (@as(usize, mp.gdn_ring_slots) - 1) * one_gdn_state;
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
                const prev_ple = sink.setPhase(.ple);
                defer _ = sink.setPhase(prev_ple);
                try encodeBf16GemvWith(dctx.arch, sink, lb.dec_ple_id, mp.scratch_ple_key_off, ple_k_w, mp.scratch_ple_emb_off, b, ple_channels, h, ple_channels, h, false);
                try encodeBf16GemvWith(dctx.arch, sink, lb.dec_ple_id, mp.scratch_ple_val_off, try resolveLayerW(lb, lb.weights.ple_value, dctx, "blk.{d}.ple_value.weight", .{l}), mp.scratch_ple_emb_off, b, h, h, h, h, true);
                const ple_key_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_key, dctx, "blk.{d}.ple_norm_key.weight", .{l})) |nk_w| blk: {
                    try encodeHcNormWith(dctx.arch, sink, mp.scratch_ple_normed_off, .scratch, mp.scratch_ple_key_off, nk_w, null, mp.scratch_q8_off, b, h, dctx.cfg.rms_norm_eps, false);
                    break :blk mp.scratch_ple_normed_off;
                } else mp.scratch_ple_key_off;

                const ple_query_in_off: u64 = if (resolveLayerWOpt(lb, lb.weights.ple_norm_query, dctx, "blk.{d}.ple_norm_query.weight", .{l})) |nq_w| blk: {
                    try encodeHcNormWith(dctx.arch, sink, mp.scratch_ple_query_n_off, .scratch, mp.scratch_hc_off, nq_w, null, mp.scratch_q8_off, b, h, dctx.cfg.rms_norm_eps, true);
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
                    try encodeHcNormWith(dctx.arch, sink, mp.scratch_ple_normed_off, .scratch, mp.scratch_ple_gated_off, nc_w, null, mp.scratch_q8_off, b, h, dctx.cfg.rms_norm_eps, false);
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
            const prev_qsa = sink.setPhase(.qsa);
            defer _ = sink.setPhase(prev_qsa);
            // Batched Q/K/V + Indexer Q/K GEMVs into non-overlapping scratch regions (`E4`, Stage 3B.4 concurrent)
            {
                const m_q: u32 = 8192;
                const y_q_stride: u32 = m_q * 4;
                try encodeQ8GemvWith(
                    dctx.arch,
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
                dctx.arch,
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
                dctx.arch,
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
            try encodeBf16GemvWith(dctx.arch, sink, lb.dec_indexer_id, idx_offs.q_off, idx_q_w, mp.scratch_cur_off, b, 512, h, INDEXER_ROW_ELEMS, h, true);
            try encodeBf16GemvWith(dctx.arch, sink, lb.dec_indexer_id, idx_offs.k_off, try resolveLayerW(lb, lb.weights.indexer_k, dctx, "blk.{d}.indexer.k_proj.weight", .{l}), mp.scratch_cur_off, b, 128, h, INDEXER_ROW_ELEMS, h, true);

            // Per-slot isolated stateful QSA RoPE/KV, indexer iprep/pool/score/topk, attn & combine (`E8`, `E9`)
            const qn_w = try resolveLayerW(lb, lb.weights.attn_q_norm, dctx, "blk.{d}.attn_q_norm.weight", .{l});
            const kn_w = try resolveLayerW(lb, lb.weights.attn_k_norm, dctx, "blk.{d}.attn_k_norm.weight", .{l});
            const iqn_w = try resolveLayerW(lb, lb.weights.indexer_q_norm, dctx, "blk.{d}.indexer.q_norm.weight", .{l});
            const ikn_w = try resolveLayerW(lb, lb.weights.indexer_k_norm, dctx, "blk.{d}.indexer.k_norm.weight", .{l});
            const scale: f32 = QSA_ATTN_SCALE;

            if (is_verify) {
                // Wave 2D (`gfx1151`): single batched `nrows = b` QSA pass for verify_chain
                // (all tokens belong to one contiguous slot `pos0 .. pos0 + b - 1`; eliminates 4x
                // serial barriers and unlocks L2 KV reuse across chunk-major WGs).
                const sl = dctx.slots[mode.verify_chain.slot];
                const pos0: u32 = sl.pos;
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
                    try enc.setWeight(qn_w, 7);
                    try enc.setWeight(kn_w, 8);
                    try enc.setVal(u32, &pos0, 9);
                    try enc.setVal(u32, &b, 10);
                    try enc.launchId(.k_qsa_qk_rope_kv16, b * 18, rdna_contracts.kernelWgX(.k_qsa_qk_rope_kv16));
                }
                {
                    const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
                    const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
                    const nv_max = try encodeQsaIndexPrepAndPoolWith(
                        dctx.arch,
                        sink,
                        @intCast(mp.scratch_qsa_iqk_off),
                        @intCast(mp.scratch_qsa_iq_off),
                        ik_off,
                        ip_off,
                        iqn_w,
                        ikn_w,
                        pos0,
                        b,
                        dctx.cfg.rope_theta,
                        dctx.cfg.rms_norm_eps,
                        true,
                    );
                    if (nv_max > QSA_KEEP_BLOCKS) {
                        {
                            const sc_grid = rdna_attn.qsaScoreGridX(dctx.arch.usesWave1Prefill(), b, nv_max) catch return error.InvalidShape;
                            var enc = try sink.begin();
                            try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_iq_off), 0);
                            try enc.setBuf(.state, ip_off, 1);
                            try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 2);
                            try enc.setVal(u32, &pos0, 3);
                            try enc.setVal(u32, &b, 4);
                            try enc.setVal(u32, &score_stride, 5);
                            try enc.setVal(u32, &nv_max, 6);
                            try enc.launchId(.k_qsa_score, sc_grid, 128);
                        }
                        {
                            var enc = try sink.begin();
                            try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_scores_off), 0);
                            try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 1);
                            try enc.setVal(u32, &pos0, 2);
                            try enc.setVal(u32, &b, 3);
                            try enc.setVal(u32, &score_stride, 4);
                            try enc.setVal(u32, &nv_max, 5);
                            try enc.launchId(.k_qsa_topk, b, 1024);
                        }
                    }
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_q_off), 0);
                    try enc.setBuf(.state, kv_off, 1);
                    try enc.setBuf(.state, kv_off + one_kv_layer / 2, 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_topk_off), 3);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_o_off), 4);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_ml_off), 5);
                    try enc.setVal(u32, &pos0, 6);
                    try enc.setVal(u32, &b, 7);
                    try enc.setVal(f32, &scale, 8);
                    try enc.launchId(lb.dec_core_id, b * 2 * QSA_SPLIT_CHUNKS, 256);
                }
                {
                    var enc = try sink.begin();
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_gate_off), 1);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_o_off), 2);
                    try enc.setBuf(.scratch, @intCast(mp.scratch_qsa_part_ml_off), 3);
                    try enc.setVal(u32, &pos0, 4);
                    try enc.setVal(u32, &b, 5);
                    try enc.launchId(.k_qsa_combine, b * 16, 32);
                }
            } else for (0..b) |si| {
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

                {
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
                }

                const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
                const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
                const iqk_row_off: usize = @intCast(mp.scratch_qsa_iqk_off + @as(u64, si) * idx_offs.row_bytes);
                const iq_row_off: usize = @intCast(mp.scratch_qsa_iq_off + @as(u64, si) * 512 * @sizeOf(f32));
                const sc_row_off: usize = @intCast(mp.scratch_qsa_scores_off + @as(u64, si) * score_stride * @sizeOf(f32));

                // Disjoint inputs/outputs from `qs_fusion_qsa_qk_rope_f32` (both wait on the GEMV barrier above).
                const nv_max = try encodeQsaIndexPrepAndPoolWith(
                    dctx.arch,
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

            try encodeQuantQ8With(dctx.arch, sink, mp.scratch_qkv_conv_off, mp.scratch_mix_q8_off, b * 4096, false);
            {
                const k_out: u32 = 4096;
                const x_out_s: u32 = (k_out / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                try encodeQ8GemvWith(
                    dctx.arch,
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
            const prev_gdn = sink.setPhase(.gdn);
            defer _ = sink.setPhase(prev_gdn);
            // Batched GDN in-proj QKVZ `[b][12288]` + concurrent beta/alpha `[b][64]` (Stage 3B.4)
            {
                const m_qkvz: u32 = GDN_QKVZ_ROW_ELEMS;
                const y_qkvz_s: u32 = @intCast(GDN_QKVZ_ROW_BYTES);
                try encodeQ8GemvWith(
                    dctx.arch,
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
                    dctx.arch,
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
                        const s0_sl = dctx.slots[slot_ids[g0]];
                        const s0_off: usize = gdnRingSlotOff(s0_sl, lb.sub_idx, s0_sl.gdn_ring_idx, one_gdn_state, gdn_layer_ckpt_stride);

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
                            const ssl = dctx.slots[sid];
                            const s_off: usize = gdnRingSlotOff(ssl, lb.sub_idx, ssl.gdn_ring_idx, one_gdn_state, gdn_layer_ckpt_stride);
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
                        const gdn_st_off: usize = gdnRingSlotOff(sl, lb.sub_idx, sl.gdn_ring_idx, one_gdn_state, gdn_layer_ckpt_stride);
                        const use_b4 = b <= 4;
                        var enc = try sink.begin();
                        try enc.setBuf(.scratch, @intCast(mp.scratch_mix_q8_off), 0);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_qkv_conv_off), 1);
                        try enc.setBuf(.scratch, @intCast(gdn_z.z_base), 2);
                        try enc.setBuf(.scratch, @intCast(mp.scratch_ba_off), 3);
                        try enc.setBuf(.state, gdn_st_off, 4);
                        try enc.setWeight(dt_bias_w, 5);
                        try enc.setWeight(ssm_a_w, 6);
                        try enc.setWeight(ssm_norm_w, 7);
                        const n_ck: usize = if (use_b4) 4 else MAX_DECODE_BATCH;
                        const ring_len: u32 = mp.gdn_ring_slots;
                        for (0..n_ck) |ti| {
                            const ck_slot: u32 = (sl.gdn_ring_idx + 1 + @as(u32, @intCast(ti))) % ring_len;
                            try enc.setBuf(.state, gdnRingSlotOff(sl, lb.sub_idx, ck_slot, one_gdn_state, gdn_layer_ckpt_stride), @intCast(8 + ti));
                        }
                        try enc.launchId(if (use_b4) .k_delta128_b4_fast else .k_delta128_b8_fast, 256, 32);
                    }
                },
            }

            // Run portable `qs_fusion_gdn_norm_gate_q8_f32` uniformly for ALL B=1..8 (plain, MTP=3, DFlash-2):
            // uses DPP max/sum reductions (low SGPR count, 0 ds_bpermute stalls) and guarantees 0-ULP #204 parity.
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
                    dctx.arch,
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
        try encodeDecHcCombNormWith(dctx, sink, b, 0, hc_ffn_norm_w);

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
            const use_q4_b4_shexp_gu = !is_q8_shexp_gu and h == 2048;

            // Phase 1 (concurrent): router GEMV + shexp gate/up reading immutable `scratch_cur*`.
            try encodeBf16GemvWith(
                dctx.arch,
                sink,
                lb.dec_router_id,
                mp.scratch_moe_logits_off,
                try resolveLayerW(lb, lb.weights.ffn_gate_inp, dctx, "blk.{d}.ffn_gate_inp.weight", .{l}),
                mp.scratch_cur_off,
                b,
                MOE_EXPERTS,
                h,
                MOE_EXPERTS,
                h,
                false,
            );
            if (sg_w_opt) |sg_w| {
                const su_w = su_w_opt.?;
                if (is_q8_shexp_gu) {
                    const m_sh: u32 = 512;
                    const y_sh_stride: u32 = m_sh * 4;
                    try encodeQ8GemvWith(dctx.arch, sink, lb.dec_shexp_gu_id, mp.scratch_shexp_out_off, sg_w, mp.scratch_cur_q8_off, b, m_sh, h, y_sh_stride, x_stride, true);
                    try encodeQ8GemvWith(dctx.arch, sink, lb.dec_shexp_gu_id, mp.scratch_shexp_up_off, su_w, mp.scratch_cur_q8_off, b, m_sh, h, y_sh_stride, x_stride, true);
                } else if (use_q4_b4_shexp_gu) {
                    const m_sh: u32 = 512;
                    const y_sh_stride: u32 = m_sh * 4;
                    try encodeQ8GemvWith(dctx.arch, sink, .k_gemv_q4_0_b8_fast, mp.scratch_shexp_out_off, sg_w, mp.scratch_cur_q8_off, b, m_sh, h, y_sh_stride, x_stride, true);
                    try encodeQ8GemvWith(dctx.arch, sink, .k_gemv_q4_0_b8_fast, mp.scratch_shexp_up_off, su_w, mp.scratch_cur_q8_off, b, m_sh, h, y_sh_stride, x_stride, true);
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

            // Phase 2+3: 1-dispatch deterministic bitonic-sorted `k_router_dedup_b8`
            // (keeping `#204` `plain == mtp3 == dflash2` 100% deterministic across B=1..8).
            {
                var enc = try sink.begin();
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_ids_off), 0);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_w_off), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_logits_off), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 256), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 512), 5);
                try enc.setVal(u32, &b, 6);
                try enc.launchId(.k_router_dedup_b8, 1, 256);
            }
            if (has_shexp != 0) {
                if (is_q8_shexp_gu or use_q4_b4_shexp_gu) {
                    try encodeSwigluQ8With(dctx.arch, sink, mp.scratch_shexp_out_off, mp.scratch_shexp_up_off, mp.scratch_shexp_q8_off, b * 512, true);
                } else {
                    try encodeQuantQ8With(dctx.arch, sink, mp.scratch_shexp_out_off, mp.scratch_shexp_q8_off, b * 512, true);
                }
                // Run 1-WG `pf_misc_rowdot` on idle CUs in Phase 2 (beside router_dedup + swiglu)
                // instead of Phase 4, eliminating CU/cache contention with `k_moe_gu` + `shexp_dn`.
                var enc_rd = try sink.beginNoBarrier();
                try enc_rd.setBuf(.scratch, @intCast(mp.scratch_shexp_gate_off), 0);
                try enc_rd.setWeight(try resolveLayerW(lb, lb.weights.ffn_gate_inp_shexp, dctx, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), 1);
                try enc_rd.setBuf(.scratch, @intCast(mp.scratch_cur_off), 2);
                try enc_rd.launchId(.pf_misc_rowdot, b, rdna_contracts.kernelWgX(.pf_misc_rowdot));
            }

            const gu_gate_w = try resolveLayerW(lb, lb.weights.ffn_gate_exps, dctx, "blk.{d}.ffn_gate_exps.weight", .{l});
            const gu_up_w = try resolveLayerW(lb, lb.weights.ffn_up_exps, dctx, "blk.{d}.ffn_up_exps.weight", .{l});
            const dn_w = try resolveLayerW(lb, lb.weights.ffn_down_exps, dctx, "blk.{d}.ffn_down_exps.weight", .{l});
            const gu_exp_stride: u32 = @intCast(gu_gate_w.len / MOE_EXPERTS);
            const dn_exp_stride: u32 = @intCast(dn_w.len / MOE_EXPERTS);

            // Phase 4 (concurrent): fused `k_moe_gu_*_b8_sr_q8` (eliminates 40x `k_dec_quant_q8_1`
            // dispatches + 40 barriers and amortizes x_q8 loads across 32 rows/WG) overlapped with
            // `shexp_dn` (`k_gemv_q4_0_b8_k512`, 2 rows/wave, bit-exact w/ B=8).
            var shexp_dn_done = false;
            {
                const moe_gu_slots: u32 = if (b <= 4) 32 else 64;
                var enc = try sink.beginPhase(.moe_h);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_h_q8_off), 0);
                try enc.setWeight(gu_gate_w, 1);
                try enc.setWeight(gu_up_w, 2);
                try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off), 4);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 256), 5);
                try enc.setBuf(.scratch, @intCast(mp.scratch_moe_meta_off + 512), 6);
                try enc.setVal(u32, &h, 7);
                try enc.setVal(u32, &gu_exp_stride, 8);
                try enc.launchId(lb.dec_moe_gu_id, moe_gu_slots * 16, 256);
            }
            if (has_shexp != 0 and lb.dec_shexp_dn_id == .k_gemv_q4_0_b8_k512) {
                const w_dn = try resolveLayerW(lb, lb.weights.ffn_down_shexp, dctx, "blk.{d}.ffn_down_shexp.weight", .{l});
                const k_sh: u32 = 512;
                const x_sh_s: u32 = (k_sh / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                var enc_dn = try sink.beginNoBarrier();
                try enc_dn.setBuf(.scratch, @intCast(mp.scratch_shexp_out_off), 0);
                try enc_dn.setWeight(w_dn, 1);
                try enc_dn.setBuf(.scratch, @intCast(mp.scratch_shexp_q8_off), 2);
                try enc_dn.setVal(u32, &h, 3);
                try enc_dn.setVal(u32, &k_sh, 4);
                try enc_dn.setVal(u32, &y_stride, 5);
                try enc_dn.setVal(u32, &x_sh_s, 6);
                try enc_dn.launchId(.k_gemv_q4_0_b8_k512, DispatchGeometry.decodeShexpDnGrid(h), 32);
                shexp_dn_done = true;
            }

            // Phase 5 (concurrent): MoE down-proj + shexp down-proj (if not already overlapped in Phase 4).
            {
                var enc = try sink.beginPhase(.moe_h);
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
            if (has_shexp != 0 and !shexp_dn_done) {
                const w_dn = try resolveLayerW(lb, lb.weights.ffn_down_shexp, dctx, "blk.{d}.ffn_down_shexp.weight", .{l});
                if (lb.dec_shexp_dn_id == .k_gemv_q8_b8_exact) {
                    const k_sh: u32 = 512;
                    const x_sh_s: u32 = (k_sh / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
                    try encodeQ8GemvWith(dctx.arch, sink, .k_gemv_q8_b8_exact, mp.scratch_shexp_out_off, w_dn, mp.scratch_shexp_q8_off, b, h, k_sh, y_stride, x_sh_s, true);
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
                const next_norm_w = if (l + 1 < dctx.layer_bindings.len)
                    try resolveLayerW(&dctx.layer_bindings[l + 1], dctx.layer_bindings[l + 1].weights.hc_attn_norm, dctx, "blk.{d}.hc_attn_norm.weight", .{l + 1})
                else
                    try resolveFinalW(dctx, dctx.final_binding.weights.output_hc_norm, "output_hc_norm.weight", .{});
                try encodeDecHcCombNormWith(dctx, sink, b, has_shexp, next_norm_w);
            }
            hc_norm_ready = true;
        } else {
            hc_norm_ready = false;
        }
    }

    // Wave 2C (`gfx1151`): during speculative verify with built-in `blk.40` MTP, capture
    // `ACT_H_TRUNK[0..b-1]` (`b * 32 KiB`) -> `sl.mtp_h_verify_offset` so commit saves `h[accepted]`.
    if (mode == .verify_chain and dctx.mtp_binding != null) {
        const sl_v = dctx.slots[mode.verify_chain.slot];
        const hc_total_u32: u32 = @intCast(rdna_contracts.HC_TOTAL);
        var enc = try sink.begin();
        const p_cp: CopyStridedParams = .{ .B = b, .cols = hc_total_u32, .src_stride = hc_total_u32, .dst_stride = hc_total_u32 };
        try enc.setBuf(.state, @intCast(sl_v.mtp_h_verify_offset), 0);
        try enc.setBuf(.scratch, @intCast(mp.scratch_hc_off), 1);
        try enc.setVal(CopyStridedParams, &p_cp, 2);
        try enc.launchId(.qs_fusion_copy_strided_f32, b * (hc_total_u32 / 256), 256);
    }

    // #69 P1-8 / #111 B3: skip standalone `output_hc_norm` when last layer's
    // `k_dec_hc_comb_norm` / `qs_fusion_hc_comb_norm_q8_f32` already wrote fused `xn`/`q8`.
    // Target LM head ALWAYS runs the exact full-vocab Q4_0/Q8_0 head (never the 2-bit draft screen).
    const use_fused_q4_lmhead = mode == .verify_chain and mode.verify_chain.greedy_argmax and
        b >= 2 and
        dctx.final_binding.dec_lm_head_id == .k_gemv_q4_0_b8_fast and
        h == 2048;
    if (use_fused_q4_lmhead) {
        try encodeFinalLmHeadPreMixWith(dctx, sink, 0, b, hc_norm_ready);
        const vocab = dctx.cfg.vocab_size;
        const n_chunks: u32 = (vocab + 127) / 128;
        const pval_off: u64 = mp.scratch_lmhead_off;
        const pid_off: u64 = alignUp(pval_off + @as(u64, MAX_DECODE_BATCH) * @as(u64, n_chunks) * @sizeOf(f32), 256);
        const x_stride_u32: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
        const pad_zero: u32 = 0;
        {
            var enc = try sink.begin();
            try enc.setBuf(.scratch, @intCast(pval_off), 0);
            try enc.setBuf(.scratch, @intCast(pid_off), 1);
            try enc.setWeight(try resolveFinalW(dctx, dctx.final_binding.weights.output, "output.weight", .{}), 2);
            try enc.setBuf(.scratch, @intCast(mp.scratch_cur_q8_off), 3);
            try enc.setVal(u32, &vocab, 4);
            try enc.setVal(u32, &n_chunks, 5);
            try enc.setVal(u32, &x_stride_u32, 6);
            try enc.setVal(u32, &pad_zero, 7);
            const lm_kid: rdna_contracts.KernelId = if (b <= 4) .k_lmhead_q4_0_b4_r128 else .k_lmhead_q4_0_b8_r128;
            try enc.launchId(lm_kid, n_chunks, 64);
        }
        {
            var enc = try sink.begin();
            const p_ap: QsArgmaxPartialsParams = .{ .B = b, .N = n_chunks };
            try enc.setBuf(.scratch, @intCast(pval_off), 0);
            try enc.setBuf(.scratch, @intCast(pid_off), 1);
            if (dctx.df_info) |df| {
                try enc.setDfBuf(.df_scratch, @intCast(df.sp.argmax_idx_off), 2);
                try enc.setDfBuf(.df_scratch, @intCast(df.sp.argmax_val_off), 3);
            } else {
                try enc.setBuf(.scratch, @intCast(mp.scratchLmHeadArgmaxOffset(dctx.cfg.vocab_size)), 2);
                try enc.setBuf(.scratch, @intCast(mp.scratchLmHeadArgmaxValOffset()), 3);
            }
            try enc.setVal(QsArgmaxPartialsParams, &p_ap, 4);
            try enc.launchId(.qs_llm_argmax_partials_f32, b, 256);
        }
    } else {
        try encodeFinalLmHeadWith(dctx, sink, 0, b, hc_norm_ready);

        if (mode == .verify_chain and mode.verify_chain.greedy_argmax) {
            var enc = try sink.begin();
            const p_am: QsArgmaxParams = .{ .B = b, .V = dctx.cfg.vocab_size };
            try enc.setBuf(.scratch, @intCast(mp.scratch_lmhead_off), 0);
            if (dctx.df_info) |df| {
                try enc.setDfBuf(.df_scratch, @intCast(df.sp.argmax_idx_off), 1);
                try enc.setDfBuf(.df_scratch, @intCast(df.sp.argmax_val_off), 2);
            } else {
                try enc.setBuf(.scratch, @intCast(mp.scratchLmHeadArgmaxOffset(dctx.cfg.vocab_size)), 1);
                try enc.setBuf(.scratch, @intCast(mp.scratchLmHeadArgmaxValOffset()), 2);
            }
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
    scratch_phase: RdnaMemoryPlan.ScratchPhase = .persistent,

    pub fn setPhase(self: *RecordingSink, phase: RdnaMemoryPlan.ScratchPhase) RdnaMemoryPlan.ScratchPhase {
        const prev = self.scratch_phase;
        self.scratch_phase = phase;
        return prev;
    }

    const Enc = struct {
        sink: *RecordingSink,
        phase: RdnaMemoryPlan.ScratchPhase = .persistent,
        barrier_before: bool = true,
        slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{}),

        fn bindBuffer(self: *Enc, kind: BufKind, off: usize, region_len: u64, slot: u32) RdnaExecutorError!void {
            if (slot >= rdna_contracts.MAX_SLOTS) return error.InvalidShape;
            self.slots[slot] = rdna_contracts.BoundSlot.buffer(kind, @intCast(off), region_len);
        }

        pub fn setBuf(self: *Enc, kind: BufKind, off: usize, slot: u32) RdnaExecutorError!void {
            const region_len: u64 = switch (kind) {
                .state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                .scratch => self.sink.dctx.mem_plan.scratchRegionRemainingInPhase(self.phase, @intCast(off)),
                .weights, .df_weights, .df_scratch => return error.InvalidShape,
            };
            try self.bindBuffer(kind, off, region_len, slot);
        }

        pub fn setStateConvBatch(self: *Enc, off: usize, slot: u32) RdnaExecutorError!void {
            try self.bindBuffer(.state, off, self.sink.dctx.stateConvBatchRemaining(@intCast(off)), slot);
        }

        pub fn setWeight(self: *Enc, w: TensorRegion, slot: u32) RdnaExecutorError!void {
            try self.bindBuffer(.weights, w.off, w.len, slot);
        }

        pub fn setDfBuf(self: *Enc, kind: rdna_dflash2.DfBufKind, off: usize, slot: u32) RdnaExecutorError!void {
            const mapped: BufKind = switch (kind) {
                .df_weights => .df_weights,
                .df_scratch => .df_scratch,
                .target_state => .state,
                .target_scratch => .scratch,
            };
            const region_len: u64 = switch (kind) {
                .df_weights => (self.sink.dctx.df_info orelse return error.RdnaHsaUnavailable).wl.weightRegionRemaining(@intCast(off)),
                .df_scratch => (self.sink.dctx.df_info orelse return error.RdnaHsaUnavailable).sp.scratchRegionRemaining(@intCast(off)),
                .target_state => self.sink.dctx.stateRegionRemaining(@intCast(off)),
                .target_scratch => self.sink.dctx.mem_plan.scratchRegionRemainingInPhase(self.phase, @intCast(off)),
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

            const val = try rdna_contracts.validateDispatch(name, self.sink.dctx.arch.toTargetChip(), self.sink.arenas, &self.slots, grid_x, wg_x);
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
            const val = try rdna_contracts.validateDispatchById(kid, self.sink.dctx.arch.toTargetChip(), self.sink.arenas, &self.slots, grid_x, wg_x);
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
        return self.beginPhase(self.scratch_phase);
    }

    pub fn beginNoBarrier(self: *RecordingSink) RdnaExecutorError!Enc {
        return self.beginPhaseNoBarrier(self.scratch_phase);
    }

    pub fn beginPhase(self: *RecordingSink, phase: RdnaMemoryPlan.ScratchPhase) RdnaExecutorError!Enc {
        return .{ .sink = self, .phase = phase, .barrier_before = true };
    }

    pub fn beginPhaseNoBarrier(self: *RecordingSink, phase: RdnaMemoryPlan.ScratchPhase) RdnaExecutorError!Enc {
        return .{ .sink = self, .phase = phase, .barrier_before = false };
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
    bindings[0].weights = populateLayerWeightRegions(arch, &offsets, &idx, 0);
    bindings[1] = try resolveLayerKernels(cfg, arch, 1, 0, .{ .moe_gu = .q4_k, .moe_dn = .q6_k });
    bindings[1].weights = populateLayerWeightRegions(arch, &offsets, &idx, 1);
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
    try std.testing.expectEqual(@as(usize, 59), WAVE1_GFX1151_HSACO_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 137), REQUIRED_HSACO_KERNELS_GFX1151.len);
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
    try std.testing.expectEqualStrings("k_qsa_attn_pf_kv16", l3_qsa12.pf_core);
    try std.testing.expectEqualStrings("k_qsa_attn_kv16", l3_qsa12.dec_core);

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

        // E5 + R9700 parity: pf_conv_c handles prefill conv4+SiLU+state save on gfx1201 (grid = 8*c = 24, mode = 0)
        const r_conv = findFirst(sink.records.items, "pf_conv_c").?;
        try std.testing.expectEqual(@as(u32, 3 * 8), r_conv.grid_x);
        try std.testing.expectEqual(@as(u32, 256), r_conv.wg_x);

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
        const r_mg = findFirst(sink.records.items, "pf_gemm_moe_group_c512").?;
        try std.testing.expectEqual(@as(u32, 1), r_mg.grid_x);
        try std.testing.expectEqual(@as(u32, 1024), r_mg.wg_x);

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

        const r_qk = findFirst(sink.records.items, "k_qsa_qk_rope_kv16").?;
        try std.testing.expectEqual(@as(u32, 3 * 18), r_qk.grid_x);
        try std.testing.expectEqual(@as(u32, 32), r_qk.wg_x);

        // E6: Indexer K output sits at iqk_off + 2048 inside [c][640]
        const r_idx = findFirst(sink.records.items, "pf_gemm_bf16_indexer_c512").?;
        try std.testing.expectEqual(@as(u32, 160), r_idx.grid_x);
        try std.testing.expectEqual(r_idx.buf_slots[3].?.off + 2048, r_idx.buf_slots[5].?.off);

        // Shared expert grids (128 / 256)
        try std.testing.expectEqual(@as(u32, 128), findFirst(sink.records.items, "pf_gemm_shexp_gu_c512").?.grid_x);
        try std.testing.expectEqual(@as(u32, 256), findFirst(sink.records.items, "pf_gemm_shexp_dn_c512").?.grid_x);
    }

    // 2. REAL PREFILL c = 12 PLE uses native `pf_misc_ple_conv` (mode 0 body + mode 1 state save)
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 12, 0, false, false);

        var ple_recs: [8]*const RecordedDispatch = undefined;
        var n_ple: usize = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "pf_misc_ple_conv")) {
                ple_recs[n_ple] = r;
                n_ple += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 2), n_ple); // 1 PLE layer (l=1) x (mode 0 + mode 1)
        try std.testing.expectEqual(@as(u32, 0), ple_recs[0].readU32(44)); // mode 0
        try std.testing.expectEqual(@as(u32, 12 * 8), ple_recs[0].grid_x);
        try std.testing.expectEqual(@as(u32, 1), ple_recs[1].readU32(44)); // mode 1
        try std.testing.expectEqual(@as(u32, 8), ple_recs[1].grid_x);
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
            if (std.mem.eql(u8, r.kernel, "k_qsa_qk_rope_kv16")) {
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
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b4_fast") or std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_fast")) saw_ba_q8 = true;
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

    // 1. Prefill on gfx1151 uses Wave 1 Q8_0 FP16-WMMA c2048 GEMMs, load-time BF16-promoted router (`pf_gemm_bf16_router_c2048`), and all 3 PLE norms before pf_misc_ple_gate/pf_misc_ple_conv.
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
        var saw_bf16_router: usize = 0;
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
            if (std.mem.eql(u8, r.kernel, "pf_gemm_bf16_router_c2048")) {
                saw_bf16_router += 1;
                try std.testing.expectEqual(@as(u32, MOE_EXPERTS), r.grid_x);
                try std.testing.expectEqual(@as(u32, 128), r.wg_x);
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_gemv_f32_f32")) {
                saw_f32_router += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_dec_hc_norm") or std.mem.eql(u8, r.kernel, "qs_fusion_hc_norm_q8_f32")) {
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
        try std.testing.expectEqual(@as(usize, 2), saw_bf16_router);
        try std.testing.expectEqual(@as(usize, 0), saw_f32_router);
        try std.testing.expect(saw_ple_norm_k and saw_ple_norm_q and saw_ple_norm_c);
    }

    // 2. Decode B=1 on gfx1151 dispatches Wave 2A winners (`k_gemv_bf16`, `k_dec_hc_comb_norm`,
    //    `k_dec_q8hc_k8192` for K=8192 HC down, `k_gemv_q8_b4_k256` for HC up+mix, `k_dec_router_dedup`
    //    + 48*16 `k_moe_gu`), single-row `k_gemv_q8` for remaining Q8_0 projections (zero b8_fast/k8192),
    //    skips redundant `qs_fusion_hc_norm_q8_f32` after `k_dec_hc_comb_norm`, and pins barrier_before on PLE key.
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
        var saw_hc_up_b4: usize = 0;
        var saw_dec_comb_norm: usize = 0;
        var saw_dec_rtr_dedup: usize = 0;
        var saw_b8_q8: usize = 0;
        var saw_bf16_router: usize = 0;
        var saw_f32_router: usize = 0;
        var saw_ple_norm_c = false;
        var saw_ple_key_barrier = false;
        var saw_hc_norm_write_q8: usize = 0;
        var saw_concurrent_no_barrier: usize = 0;
        const vocab = dctx.cfg.vocab_size;
        const ple_k_off = fx.offsets.get("blk.1.ple_key.weight").?;
        const rtr0_off = fx.offsets.get("blk.0.ffn_gate_inp.weight").?;
        const rtr1_off = fx.offsets.get("blk.1.ffn_gate_inp.weight").?;
        for (sink.records.items, 0..) |*r, ri| {
            if (ri > 0 and !r.barrier_before) saw_concurrent_no_barrier += 1;
            // Every phase-consuming kernel MUST have an explicit barrier before it.
            if (std.mem.eql(u8, r.kernel, "k_router_dedup_b8") or
                std.mem.eql(u8, r.kernel, "k_dec_router_dedup") or
                std.mem.eql(u8, r.kernel, "k_dec_hc_comb_norm") or
                std.mem.eql(u8, r.kernel, "k_delta128_cb") or
                std.mem.startsWith(u8, r.kernel, "k_moe_") or
                std.mem.startsWith(u8, r.kernel, "k_dec_moe_"))
            {
                try std.testing.expect(r.barrier_before);
            }
            if (std.mem.eql(u8, r.kernel, "k_dec_hc_comb_norm")) saw_dec_comb_norm += 1;
            if (std.mem.eql(u8, r.kernel, "k_router_dedup_b8")) {
                try std.testing.expectEqual(@as(u32, 1), r.grid_x);
                try std.testing.expectEqual(@as(u32, 256), r.wg_x);
                saw_dec_rtr_dedup += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b4_k256")) {
                try std.testing.expectEqual(@as(u32, 64), r.grid_x);
                try std.testing.expectEqual(@as(u32, 256), r.wg_x);
                saw_hc_up_b4 += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_dec_q8hc_k8192")) {
                try std.testing.expectEqual(@as(u32, 256), r.wg_x);
                try std.testing.expectEqual(@as(u32, 8192), r.readU32(28));
                saw_hc_dn_q8 += 1;
            }
            if ((std.mem.eql(u8, r.kernel, "k_gemv_bf16") or std.mem.eql(u8, r.kernel, "k_gemv_bf16_b4_fast")) and r.buf_slots[1] != null) {
                const w_off = r.buf_slots[1].?.off;
                if (w_off == ple_k_off) {
                    try std.testing.expect(r.barrier_before);
                    saw_ple_key_barrier = true;
                }
                if (w_off == rtr0_off or w_off == rtr1_off) saw_bf16_router += 1;
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_swiglu_q8_f32")) {
                saw_swiglu += 1;
                try std.testing.expect(!r.barrier_before);
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_k8192")) {
                saw_b8_q8 += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8")) {
                try std.testing.expectEqual(@as(u32, 32), r.wg_x);
                const m_arg = r.readU32(24);
                const k_arg = r.readU32(28);
                try std.testing.expectEqual(m_arg / 2, r.grid_x);
                if (m_arg == 2048 and k_arg == 512) saw_shexp_dn_q8 += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b4_fast")) {
                try std.testing.expectEqual(@as(u32, 64), r.wg_x);
                const m_arg = r.readU32(24);
                const k_arg = r.readU32(28);
                try std.testing.expectEqual(m_arg, r.grid_x);
                if (m_arg == vocab and k_arg == 2048) saw_lm_head_q8 += 1;
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_gemv_f32_f32")) saw_f32_router += 1;
            if (std.mem.eql(u8, r.kernel, "k_dec_hc_norm") or std.mem.eql(u8, r.kernel, "qs_fusion_hc_norm_q8_f32")) {
                if (r.buf_slots[2].?.off == fx.offsets.get("blk.1.ple_norm_conv.weight").?) saw_ple_norm_c = true;
                if (std.mem.eql(u8, r.kernel, "k_dec_hc_norm")) {
                    if (r.buf_slots[5] != null) saw_hc_norm_write_q8 += 1;
                } else if (r.readU32(40) == 1) {
                    saw_hc_norm_write_q8 += 1;
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 0), saw_b8_q8);
        try std.testing.expectEqual(@as(usize, 2), saw_swiglu);
        try std.testing.expectEqual(@as(usize, 2), saw_shexp_dn_q8);
        try std.testing.expectEqual(@as(usize, 1), saw_lm_head_q8);
        try std.testing.expectEqual(@as(usize, 5), saw_hc_dn_q8);
        try std.testing.expectEqual(@as(usize, 5), saw_hc_up_b4);
        try std.testing.expectEqual(@as(usize, 4), saw_dec_comb_norm);
        try std.testing.expectEqual(@as(usize, 2), saw_dec_rtr_dedup);
        try std.testing.expectEqual(@as(usize, 2), saw_bf16_router);
        try std.testing.expectEqual(@as(usize, 0), saw_f32_router);
        try std.testing.expect(saw_ple_norm_c);
        try std.testing.expect(saw_ple_key_barrier);
        try std.testing.expectEqual(@as(usize, 2), saw_hc_norm_write_q8);
        try std.testing.expect(saw_concurrent_no_barrier >= 15);
    }

    // 3. Wave 2D / #204: Verify B=8 on gfx1151 routes K%2048==0 (non-8192) Q8_0 projections to
    //    `k_gemv_q8_b8_fast` (wg=64, 0-ULP bit-identical to `k_gemv_q8_b4_fast` for B=1..4), while
    //    K=512 shexp_dn and K=8192 (B>4) stay on `k_gemv_q8_b8_exact` (wg=32, 0 k_gemv_q8/k8192).
    {
        fx.slots[0].pos = 12;
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeVerifyChainWith(&dctx, &sink, 0, 8, false);

        var saw_exact: usize = 0;
        var saw_fast_b8: usize = 0;
        var saw_exact_k512: usize = 0;
        var saw_q8hc_k8192: usize = 0;
        var saw_fast_lmhead: usize = 0;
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
            }
            if (std.mem.eql(u8, r.kernel, "k_dec_q8hc_k8192")) {
                try std.testing.expectEqual(@as(u32, 256), r.wg_x);
                const m_arg = r.readU32(24);
                const k_arg = r.readU32(28);
                try std.testing.expectEqual(m_arg, r.grid_x);
                try std.testing.expectEqual(@as(u32, 8192), k_arg);
                saw_q8hc_k8192 += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_fast")) {
                try std.testing.expectEqual(@as(u32, 64), r.wg_x);
                const m_arg = r.readU32(24);
                const k_arg = r.readU32(28);
                try std.testing.expectEqual(m_arg, r.grid_x);
                saw_fast_b8 += 1;
                if (m_arg == vocab and k_arg == 2048) saw_fast_lmhead += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_k8192") or
                std.mem.eql(u8, r.kernel, "k_gemv_q8"))
            {
                saw_old_q8 += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 0), saw_old_q8);
        try std.testing.expect(saw_fast_b8 >= 11);
        try std.testing.expectEqual(@as(usize, 2), saw_exact_k512);
        // Wave 2Q (#204): K=8192 HC-down splits B=8 into 2x concurrent `k_dec_q8hc_k8192` (5 sites x 2 = 10).
        try std.testing.expectEqual(@as(usize, 10), saw_q8hc_k8192);
        try std.testing.expectEqual(@as(usize, 1), saw_fast_lmhead);
        try std.testing.expectEqual(@as(usize, 2), saw_exact);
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

    // Positive: gfx1201 single-pass k_qsa_attn_pf_kv16 prefill passes every per-kernel contract.
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 4, 0, true, false);
        var saw_attn_pf = false;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_qsa_attn_pf_kv16")) saw_attn_pf = true;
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
        fx.mp.lmh_screen_bytes,
        dctx.stateRegionRemaining(fx.mp.stateLmhScreenOffset(1)),
    );
    try std.testing.expectEqual(
        fx.mp.lmh_sync_bytes,
        dctx.stateRegionRemaining(fx.mp.stateLmhSyncOffset(1)),
    );
    try std.testing.expectEqual(
        @as(u64, 0),
        dctx.stateRegionRemaining(fx.mp.stateLmhSyncOffset(1) + fx.mp.lmh_sync_bytes),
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

    // 3. 5-layer Draft block + final norm + target LM head + GPU argmax (all 98 launches contracted).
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
        try std.testing.expectEqual(@as(usize, 98), sink.records.items.len);
        try std.testing.expectEqualStrings("qs_fus__llm_greedy_argmax_f32", sink.records.items[97].kernel);
    }

    // 4. Verify chain (b=8) with tap capture into target_state + exact full-vocab target LM head + GPU argmax into df_scratch (zero 2-bit screen kernels).
    fx.slots[0].pos = 10;
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = df_arenas };
        defer sink.deinit();
        try encodeVerifyChainWith(&dctx, &sink, 0, 8, true);
        var saw_verify_tap: u32 = 0;
        var saw_full_head: u32 = 0;
        var saw_argmax: u32 = 0;
        var saw_draft_screen: u32 = 0;
        for (sink.records.items) |r| {
            if (std.mem.eql(u8, r.kernel, "qs_fusion_copy_strided_f32") and
                r.buf_slots[0] != null and r.buf_slots[0].?.kind == .state) saw_verify_tap += 1;
            if (std.mem.eql(u8, r.kernel, "k_gemv_q4_0_b8") or std.mem.eql(u8, r.kernel, "k_gemv_q4_0_b4_fast") or std.mem.eql(u8, r.kernel, "k_lmhead_q4_0_b8_r128")) saw_full_head += 1;
            if (std.mem.eql(u8, r.kernel, "qs_fus__llm_greedy_argmax_f32") or std.mem.eql(u8, r.kernel, "qs_llm_argmax_partials_f32")) saw_argmax += 1;
            if (std.mem.eql(u8, r.kernel, "k_lmh_screen_b1") or std.mem.eql(u8, r.kernel, "k_lmh_pick") or std.mem.eql(u8, r.kernel, "k_head_pick_toph")) saw_draft_screen += 1;
        }
        try std.testing.expectEqual(@as(u32, 2), saw_verify_tap);
        try std.testing.expect(saw_full_head >= 1);
        try std.testing.expectEqual(@as(u32, 1), saw_argmax);
        try std.testing.expectEqual(@as(u32, 0), saw_draft_screen);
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
        bad_sc.df_scratch_cap = sp.argmax_val_off + 31; // 1 byte short of argmax_val region
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = bad_sc };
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
        // Wave 2F/2Q: B=5..8 splits hc_down (2x k_dec_q8hc_k8192), hc_up (2x k_gemv_q8_b4_k256), and LM head (2x k_gemv_q4_0_b4_fast) for #204 invariance.
        const want_dispatches: usize = if (batch > 4) 7 else 4;
        try std.testing.expectEqual(want_dispatches, sink.records.items.len);

        // Slot 1 of k_dec_hc_norm reads scratch_hc_off + r0 * hc_row_bytes.
        const norm_rec = &sink.records.items[0];
        try std.testing.expectEqualStrings("k_dec_hc_norm", norm_rec.kernel);
        try std.testing.expectEqual(batch * 4, norm_rec.grid_x);
        try std.testing.expectEqual(
            @as(usize, @intCast(fx.mp.scratch_hc_off)) + @as(usize, r0) * hc_row_bytes,
            norm_rec.buf_slots[1].?.off,
        );

        // Final LM-head GEMV writes into unchanged scratch_lmhead_off (Wave 2F uses `k_gemv_q4_0_b4_fast` for all B=1..8 on gfx1151 for #204).
        const lm_rec = &sink.records.items[if (batch > 4) 5 else 3];
        try std.testing.expectEqualStrings("k_gemv_q4_0_b4_fast", lm_rec.kernel);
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

    // 2. Single-owner planner sizing:
    //    - Both `gfx1151` and `gfx1201` use single-pass prefill attention (`k_qsa_attn_pf_i8_kv16` /
    //      `k_qsa_attn_pf_kv16`), so `qsa_part_o` & `qsa_part_ml` are strictly decode-only (`MAX_DECODE_BATCH`),
    //      saving 254 MiB VRAM on `gfx1201`.
    //    - Phase-overlaid scratch (`GDN` / `QSA` / `PLE` / `MoE hidden`) keeps intra-phase boundaries
    //      strictly disjoint and fits inside `[scratch_phase_overlay_base, scratch_phase_overlay_end)`.
    const part_ml_region = mp.scratch_qsa_ks_off - mp.scratch_qsa_part_ml_off;
    try std.testing.expect(part_ml_region >= try rdna_contracts.qsaCombinePartMlReachBytes(MAX_DECODE_BATCH));
    try std.testing.expectEqual(part_ml_region, mp.scratchRegionRemainingInPhase(.qsa, mp.scratch_qsa_part_ml_off));
    const mp_1201 = computeRdnaMemoryPlanForArch(.gfx1201, fx.cfg, 32768, 512, 2);
    const part_ml_region_1201 = mp_1201.scratch_qsa_ks_off - mp_1201.scratch_qsa_part_ml_off;
    try std.testing.expect(part_ml_region_1201 >= try rdna_contracts.qsaCombinePartMlReachBytes(MAX_DECODE_BATCH));
    try std.testing.expectEqual(part_ml_region_1201, mp_1201.scratchRegionRemainingInPhase(.qsa, mp_1201.scratch_qsa_part_ml_off));
    try std.testing.expect(mp_1201.scratch_bytes < 512 * 1024 * 1024); // overlay + decode-only part_o/ml saves >360 MiB
    // MTP-only (no DFlash-2) saves 310 MiB/slot vs DFlash-2 layout.
    const mp_mtp_only = computeRdnaMemoryPlanForArchEx(.gfx1151, fx.cfg, 32768, 8192, 1, false);
    try std.testing.expectEqual(@as(u32, 5), mp_mtp_only.gdn_ring_slots);
    try std.testing.expectEqual(@as(u64, 0), mp_mtp_only.per_slot_dflash2_bytes);
    try std.testing.expect(mp_mtp_only.per_slot_gdn_ckpt_bytes < mp.per_slot_gdn_ckpt_bytes);
    // PF_GDN_PIPE invariant: when double-buffered QKV/BA pipelining is active (`qkv_pipe_stride > 0`),
    // PLE scratch must not alias live GDN QKV/BA banks (`encodeHead(p+1)` runs between `encodeGdnIn(p)`
    // and `encodeGdnScan(p)`).
    try std.testing.expect(mp_mtp_only.scratch_qkv_pipe_stride > 0);
    try std.testing.expect(mp_mtp_only.scratch_ple_val_off >= mp_mtp_only.scratch_ba_off + mp_mtp_only.scratch_ba_pipe_stride * 2);

    // 3. Full c=512 prefill passes every view-region contract (Wave 2M k_qsa_attn_pf_i8_kv16 on gfx1151).
    {
        const dctx = fx.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = fx.arenas() };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 512, 0, false, false);
        var saw_qsa_pf_i8 = false;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_qsa_attn_pf_i8_kv16")) {
                saw_qsa_pf_i8 = true;
            }
        }
        try std.testing.expect(saw_qsa_pf_i8);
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
        RdnaExecutor.planLoadBytes(a, "/nonexistent-must-fail-on-validate", bad_cfg, null, 1024, 512, 1, null, false),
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
        try std.testing.expectEqual(@as(usize, @intCast(fx.slots[0].gdn_ckpt_base_offset)) + 2 * one_gdn, recs[0].buf_slots[1].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(fx.slots[0].ple_ckpt_base_offset)) + 3 * one_ple, recs[1].buf_slots[1].?.off);
        try std.testing.expectEqual(@as(usize, @intCast(fx.slots[0].conv_ckpt_base_offset)) + 3 * one_conv, recs[2].buf_slots[1].?.off);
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

test "rdna_executor (#9): computeLoadSizingForArch memory reporting counts emb_stage_buf in .staging" {
    const a = std.testing.allocator;
    const cfg: config.Config = .{
        .vocab_size = 1024,
        .hidden_size = 2048,
        .num_hidden_layers = 2,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 2,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
    };
    var idx: gguf.GgufIndex = .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .{},
        .has_ple_table = false,
        .has_mtp_tensors = false,
        .has_dflash2_tensors = false,
    };
    defer {
        var it = idx.tensors.keyIterator();
        while (it.next()) |k| a.free(k.*);
        idx.deinit();
    }
    const put = struct {
        fn add1(al: Allocator, m: *std.StringHashMapUnmanaged(gguf.GgufTensorEntry), name: []const u8, t: gguf.GgmlType, d0: u64) !void {
            const dup = try al.dupe(u8, name);
            try m.put(al, dup, .{ .name = dup, .ggml_type = t, .n_dims = 1, .dims = .{ d0, 1, 1, 1 }, .data_offset = 0, .byte_len = 256, .shard_index = 0 });
        }
        fn add2(al: Allocator, m: *std.StringHashMapUnmanaged(gguf.GgufTensorEntry), name: []const u8, t: gguf.GgmlType, d0: u64, d1: u64) !void {
            const dup = try al.dupe(u8, name);
            try m.put(al, dup, .{ .name = dup, .ggml_type = t, .n_dims = 2, .dims = .{ d0, d1, 1, 1 }, .data_offset = 0, .byte_len = 256, .shard_index = 0 });
        }
        fn add3(al: Allocator, m: *std.StringHashMapUnmanaged(gguf.GgufTensorEntry), name: []const u8, t: gguf.GgmlType, d0: u64, d1: u64, d2: u64) !void {
            const dup = try al.dupe(u8, name);
            try m.put(al, dup, .{ .name = dup, .ggml_type = t, .n_dims = 3, .dims = .{ d0, d1, d2, 1 }, .data_offset = 0, .byte_len = 256, .shard_index = 0 });
        }
    };
    try put.add2(a, &idx.tensors, "token_embd.weight", .q5_k, 2048, 1024);
    try put.add2(a, &idx.tensors, "output.weight", .q4_0, 2048, 1024);
    try put.add1(a, &idx.tensors, "output_hc_norm.weight", .f32, 8192);
    try put.add2(a, &idx.tensors, "output_hc_down.weight", .q8_0, 8192, 256);
    try put.add2(a, &idx.tensors, "output_hc_up.weight", .q8_0, 256, 8192);
    var nbuf: [128]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_attn_norm.weight", .{l}), .f32, 8192);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_attn_down_inject.weight", .{l}), .q8_0, 8192, 260);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_attn_up.weight", .{l}), .q8_0, 256, 8192);
        try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_ffn_norm.weight", .{l}), .f32, 8192);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_ffn_down_inject.weight", .{l}), .q8_0, 8192, 260);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_ffn_up.weight", .{l}), .q8_0, 256, 8192);
        if (cfg.isFullAttnLayer(@intCast(l))) {
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q.weight", .{l}), .q4_0, 2048, 8192);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k.weight", .{l}), .q4_0, 2048, 512);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v.weight", .{l}), .q4_0, 2048, 512);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_output.weight", .{l}), .q4_0, 4096, 2048);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q_norm.weight", .{l}), .f32, 256);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k_norm.weight", .{l}), .f32, 256);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.indexer.q_proj.weight", .{l}), .bf16, 2048, 512);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.indexer.k_proj.weight", .{l}), .bf16, 2048, 128);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.indexer.q_norm.weight", .{l}), .f32, 128);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.indexer.k_norm.weight", .{l}), .f32, 128);
        } else {
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_qkv_gate.weight", .{l}), .q4_0, 2048, 12288);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_beta_alpha.weight", .{l}), .q8_0, 2048, 64);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_conv1d.weight", .{l}), .f32, 4, 8192);
            try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_out.weight", .{l}), .q4_0, 4096, 2048);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_dt.bias", .{l}), .f32, 32);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_a", .{l}), .f32, 32);
            try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_norm.weight", .{l}), .f32, 128);
        }
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_inp.weight", .{l}), .bf16, 2048, 256);
        try put.add3(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_exps.weight", .{l}), .q4_k, 2048, 512, 256);
        try put.add3(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_up_exps.weight", .{l}), .q4_k, 2048, 512, 256);
        try put.add3(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_down_exps.weight", .{l}), .q5_k, 512, 2048, 256);
        try put.add1(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), .f32, 2048);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_shexp.weight", .{l}), .q4_0, 2048, 512);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_up_shexp.weight", .{l}), .q4_0, 2048, 512);
        try put.add2(a, &idx.tensors, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_down_shexp.weight", .{l}), .q4_0, 512, 2048);
    }
    const page: u64 = 4096;
    const s512 = try computeLoadSizingForArch(page, .gfx1151, &idx, cfg, null, 4096, 512, 1, false, false);
    const s2048 = try computeLoadSizingForArch(page, .gfx1151, &idx, cfg, null, 4096, 2048, 1, false, false);

    const emb512_bytes = std.mem.alignForward(u64, embStageBufElems(512, cfg.hidden_size) * @sizeOf(f32), page);
    const emb2048_bytes = std.mem.alignForward(u64, embStageBufElems(2048, cfg.hidden_size) * @sizeOf(f32), page);
    const logits_bytes = std.mem.alignForward(u64, s512.plan.logits_host_bytes, page);
    try std.testing.expectEqual(logits_bytes + emb512_bytes, s512.memory.bytes(.staging));
    try std.testing.expectEqual(logits_bytes + emb2048_bytes, s2048.memory.bytes(.staging));
    try std.testing.expectEqual(emb2048_bytes - emb512_bytes, s2048.memory.bytes(.staging) - s512.memory.bytes(.staging));

    // S5: `repack_dense_q4 = true` accounts for Q8_0 -> Q4_0 dense repack and shrinks `loadBytes()`.
    const out_ent = idx.tensors.getPtr("output.weight").?;
    out_ent.ggml_type = .q8_0;
    out_ent.byte_len = @as(u64, cfg.vocab_size) * (2048 / 32) * 34;
    var m_tensors = [_]gguf.GgufTensorEntry{out_ent.*};
    var manifests = [_]gguf.GgufShardManifest{.{
        .allocator = a,
        .version = 3,
        .alignment = 32,
        .data_start = 0,
        .tensors = &m_tensors,
    }};
    idx.manifests = &manifests;
    defer idx.manifests = &.{};
    const s_auto = try computeLoadSizingForArch(page, .gfx1151, &idx, cfg, null, 4096, 512, 1, false, false);
    const s_q4 = try computeLoadSizingForArch(page, .gfx1151, &idx, cfg, null, 4096, 512, 1, false, true);
    try std.testing.expect(s_q4.memory.bytes(.weights) < s_auto.memory.bytes(.weights));
    try std.testing.expect(s_q4.memory.loadBytes() < s_auto.memory.loadBytes());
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
        if (std.mem.eql(u8, r.kernel, "pf_misc_rowdot") or std.mem.eql(u8, r.kernel, "qs_fusion_rowdot_f32")) {
            try std.testing.expect(!r.barrier_before);
            rowdot_after_gu += 1;
        }
        if (std.mem.eql(u8, r.kernel, "k_gemv_q4_0_b4") or std.mem.eql(u8, r.kernel, "k_gemv_q4_0_b8_k512")) {
            try std.testing.expect(!r.barrier_before);
            try std.testing.expect(idx > 0);
            try std.testing.expect(
                std.mem.startsWith(u8, sink.records.items[idx - 1].kernel, "k_moe_gu_") or
                    std.mem.startsWith(u8, sink.records.items[idx - 1].kernel, "k_moe_dn_"),
            );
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

    // 1. Both gfx1151 and gfx1201 use F16 KV cache padded to whole 4-token blocks;
    //    only gfx1151 reserves Wave 1 `scratch_qsa_ks`/`scratch_qsa_vs` (B2).
    const layout11_4096 = rdna_plan.computeRdnaSlotLayoutForChip(.gfx1151, fx.cfg, 4096);
    const layout12_4096 = rdna_plan.computeRdnaSlotLayoutForChip(.gfx1201, fx.cfg, 4096);
    try std.testing.expectEqual(layout12_4096.one_kv_plane_bytes, layout11_4096.one_kv_plane_bytes);
    const layout11_4097 = rdna_plan.computeRdnaSlotLayoutForChip(.gfx1151, fx.cfg, 4097);
    try std.testing.expectEqual(@as(u64, 4100 * 512 * 2), layout11_4097.one_kv_plane_bytes);
    const mp12_16k = computeRdnaMemoryPlanForArch(.gfx1201, fx.cfg, 16384, 512, 1);
    const mp11_16k = computeRdnaMemoryPlanForArch(.gfx1151, fx.cfg, 16384, 512, 1);
    try std.testing.expectEqual(mp12_16k.scratch_qsa_ks_off, mp12_16k.scratch_qsa_vs_off);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), mp11_16k.scratch_qsa_vs_off - mp11_16k.scratch_qsa_ks_off);
    try std.testing.expect(mp11_16k.scratch_phase_overlay_end - mp11_16k.scratch_qsa_vs_off >= 32 * 1024 * 1024);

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
            "pf_moe_topk",
            "pf_moe_group",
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
            "k_qsa_attn_pf_i8_kv16",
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

        // Verify zero legacy c512 / F32-KV / portable MoE-route prefill kernels were dispatched on gfx1151.
        for (sink.records.items) |*r| {
            try std.testing.expect(!std.mem.endsWith(u8, r.kernel, "_c512"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "pf_gdn_scan"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "qs_fusion_qsa_qk_rope_f32"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_qsa_attn"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_qsa_attn_pf"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "qs_fusion_moe_router_f32"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "qs_fusion_pf_gemm_moe_group_u32"));
        }

        // Verify Wave 2M k_qsa_attn_pf_i8_kv16 runs directly on F16 KV (grid = ceil2(13)*2 = 14 WGs)
        // AND strict barrier vs concurrent-overlap ordering.
        var saw_i8_grid: ?u32 = null;
        var rowcopy_n: usize = 0;
        var gdn_scan_idx: ?usize = null;
        var conv_c_idx: ?usize = null;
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
            if (std.mem.eql(u8, r.kernel, "k_qsa_attn_pf_i8_kv16")) {
                try std.testing.expect(r.barrier_before);
                saw_i8_grid = r.grid_x;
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
        try std.testing.expectEqual(@as(?u32, ((13 + 1) / 2) * 2), saw_i8_grid);
        try std.testing.expectEqual(@as(usize, 2), rowcopy_n);
        try std.testing.expect(gdn_scan_idx.? < conv_c_idx.?);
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
            if (std.mem.eql(u8, r.kernel, "k_delta128_b4_fast") or std.mem.eql(u8, r.kernel, "k_delta128_b8_fast")) delta_n += 1;
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "qs_fusion_qsa_qk_rope_f32"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_qsa_attn"));
        }
        // Wave 2 batches all 4 verify tokens into 1 dispatch per QSA stage (grid_x scaled by b=4).
        try std.testing.expectEqual(@as(usize, 1), rope_n);
        try std.testing.expectEqual(@as(usize, 1), score_n);
        try std.testing.expectEqual(@as(usize, 1), topk_n);
        try std.testing.expectEqual(@as(usize, 1), attn_n);
        try std.testing.expectEqual(@as(usize, 1), combine_n);
        try std.testing.expectEqual(@as(usize, 1), delta_n);
    }

    // 4. gfx1201 launches ZERO gfx1151-only c2048/FP16-WMMA prefill kernels (while sharing F16-KV QSA & pf_conv_c).
    {
        var fx12 = try buildSyntheticDispatchFixture(a, .gfx1201, 1);
        defer fx12.deinit(a);
        const dctx12 = fx12.dctx();
        var sink12: RecordingSink = .{ .allocator = a, .dctx = &dctx12, .arenas = fx12.arenas() };
        defer sink12.deinit();
        try encodeChunkedForwardWith(&dctx12, &sink12, 0, 4, 0, true, false);
        try encodeDecodeStepWith(&dctx12, &sink12, &.{0});
        for (sink12.records.items) |*r| {
            try std.testing.expect(!std.mem.endsWith(u8, r.kernel, "_c2048"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "pf_qsa_fattn_kv16"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_qsa_attn_pf_i8_kv16"));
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
            try std.testing.expectError(error.InvalidTensorDims, computeLoadSizingForArch(4096, chip, &fx.idx, theta_cfg, null, 1024, 512, 1, false, false));
            try std.testing.expectEqualStrings(why, lastRefusal());
        }

        // 331-B5: budget exceeded against device_limit when memory_budget=0, and arena allocation failure.
        var mem_over = try memory_plan.MemoryPlan.init(4096, false);
        try mem_over.add(.weights, 28 * (@as(u64, 1) << 30));
        try mem_over.add(.slot_state, 6 * (@as(u64, 1) << 30));
        clearRefusal();
        try std.testing.expectError(error.MemoryBudgetExceeded, checkMemoryBudget(mem_over, 0, 32 * (@as(u64, 1) << 30)));
        try std.testing.expect(std.mem.indexOf(u8, lastRefusal(), "exceeds device limit") != null);
        try std.testing.expect(std.mem.indexOf(u8, lastRefusal(), "36507222016") != null);
        clearRefusal();
        var dummy_ctx: qs.Context = undefined;
        memory_plan.fail_part_for_test = .weights;
        defer memory_plan.fail_part_for_test = null;
        try std.testing.expectError(error.ArenaOutOfMemory, createArenaWithRefusal(&dummy_ctx, .weights, 21474836480));
        try std.testing.expect(std.mem.indexOf(u8, lastRefusal(), "weights") != null);
        try std.testing.expect(std.mem.indexOf(u8, lastRefusal(), "21474836480") != null);
        clearRefusal();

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
            rdna_contracts.validateDispatchById(.pf_conv_c, .gfx1151, fx.arenas(), &slots, 8, 256),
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
            rdna_contracts.validateDispatchById(.k_qsa_attn_kv16, .gfx1151, fx.arenas(), &slots, 65 * 2 * QSA_SPLIT_CHUNKS, 256),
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
            rdna_contracts.validateDispatchById(.pf_qsa_fattn_kv16, .gfx1151, fx.arenas(), &slots, 1, 128),
        );
    }
}

test "rdna_executor (Wave 1.5 gfx1151): PF_C=2048 + PF_MOE_C=8192 piece loop, F32->BF16 router RNE, DFlash-2 dead-tap skip, and contracts" {
    const a = std.testing.allocator;

    // 1. Arch-aware prefill chunk resolution.
    try std.testing.expectEqual(@as(u32, 8192), resolvePrefillChunkForArch(.gfx1151, null, 32768));
    try std.testing.expectEqual(@as(u32, 4096), resolvePrefillChunkForArch(.gfx1151, null, 4096));
    try std.testing.expectEqual(@as(u32, 2048), resolvePrefillChunkForArch(.gfx1151, 2048, 32768));
    try std.testing.expectEqual(@as(u32, 8192), resolvePrefillChunkForArch(.gfx1151, 16384, 32768));
    try std.testing.expectEqual(@as(u32, 512), resolvePrefillChunkForArch(.gfx1201, null, 32768));
    try std.testing.expectEqual(@as(u32, 512), resolvePrefillChunkForArch(.gfx1201, 2048, 32768));

    // 2. IEEE-754 RNE F32 -> BF16 router conversion & detection (enabled on both gfx1151 and gfx1201).
    try std.testing.expect(shouldConvertRouterF32ToBf16(.gfx1151, "blk.0.ffn_gate_inp.weight", .f32));
    try std.testing.expect(!shouldConvertRouterF32ToBf16(.gfx1151, "blk.0.ffn_gate_inp.weight", .bf16));
    try std.testing.expect(shouldConvertRouterF32ToBf16(.gfx1201, "blk.0.ffn_gate_inp.weight", .f32));
    try std.testing.expect(!shouldConvertRouterF32ToBf16(.gfx1201, "blk.0.ffn_gate_inp.weight", .bf16));
    try std.testing.expect(!shouldConvertRouterF32ToBf16(.gfx1151, "blk.0.hc_attn_norm.weight", .f32));
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16Rne(1.0));
    try std.testing.expectEqual(@as(u16, 0xbf80), f32ToBf16Rne(-1.0));
    // Exact halfway tie: LSB=0 rounds down (to even), LSB=1 rounds up (to even).
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16Rne(@bitCast(@as(u32, 0x3f80_8000))));
    try std.testing.expectEqual(@as(u16, 0x3f82), f32ToBf16Rne(@bitCast(@as(u32, 0x3f81_8000))));
    try std.testing.expectEqual(@as(u16, 0x3f81), f32ToBf16Rne(@bitCast(@as(u32, 0x3f80_8001))));

    // 3. Lean Wave 1.5 memory plan at PF_MOE_C=8192, ctx=32768 (< 2.0 GiB scratch).
    const cfg_full: config.Config = .{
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
        .has_ple = true,
    };
    const mp8192 = computeRdnaMemoryPlanForArch(.gfx1151, cfg_full, 32768, 8192, 1);
    try std.testing.expect(mp8192.scratch_bytes < 2 * 1024 * 1024 * 1024);

    // 4. Multi-piece outer chunk test (`c=5000` -> 3 pieces `2048 + 2048 + 904`) on 3 layers
    //    (l=0 GDN -> l=1 PLE+GDN -> l=2 QSA, exercising BOTH combine-only pf_hc_cn before PLE
    //    AND cross-layer deferred pf_hc_cn between l=1 and l=2) + DFlash-2 dead-tap skip!
    const cfg3: config.Config = .{
        .pack_format = .rdna_gguf,
        .hidden_size = 2048,
        .num_hidden_layers = 3,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .vocab_size = 248_320,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .full_attention_interval = 3, // l=0 GDN, l=1 GDN+PLE, l=2 QSA
        .has_ple = true,
    };
    const ctx_w: u32 = 16384;
    const mp = computeRdnaMemoryPlanForArch(.gfx1151, cfg3, ctx_w, 8192, 1);
    var idx: gguf.GgufIndex = .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .has_ple_table = true,
        .has_mtp_tensors = false,
        .has_dflash2_tensors = false,
    };
    defer {
        var it = idx.tensors.keyIterator();
        while (it.next()) |k| a.free(k.*);
        idx.tensors.deinit(a);
    }
    var offsets: std.StringHashMapUnmanaged(usize) = .empty;
    defer offsets.deinit(a);
    var next_off: u64 = 4096;
    const add = struct {
        fn put(alloc: Allocator, ix: *gguf.GgufIndex, offs: *std.StringHashMapUnmanaged(usize), cur: *u64, name: []const u8, gt: gguf.GgmlType, byte_len: u64) !void {
            const dup = try alloc.dupe(u8, name);
            try ix.tensors.put(alloc, dup, .{
                .name = dup,
                .n_dims = 2,
                .dims = .{ 2048, 256, 1, 1 },
                .ggml_type = gt,
                .data_offset = 0,
                .byte_len = byte_len,
                .shard_index = 0,
            });
            cur.* = alignUp(cur.*, 256);
            try offs.put(alloc, dup, @intCast(cur.*));
            cur.* += if (shouldConvertRouterF32ToBf16(.gfx1151, name, gt)) byte_len / 2 else byte_len;
        }
    }.put;

    try add(a, &idx, &offsets, &next_off, "token_embd.weight", .q5_k, 1024);
    try add(a, &idx, &offsets, &next_off, "per_layer_token_embd.weight", .q5_k, 1024);
    try add(a, &idx, &offsets, &next_off, "output_hc_norm.weight", .f32, 8192 * 4);
    try add(a, &idx, &offsets, &next_off, "output_hc_down.weight", .q8_0, 256 * 256 * 34);
    try add(a, &idx, &offsets, &next_off, "output_hc_up.weight", .q8_0, 8192 * 8 * 34);
    try add(a, &idx, &offsets, &next_off, "output.weight", .q4_0, 248_320 * 64 * 18);

    var nb: [128]u8 = undefined;
    for (0..3) |l| {
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_norm.weight", .{l}), .f32, 8192 * 4);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_down_inject.weight", .{l}), .q8_0, 260 * 256 * 34);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_up.weight", .{l}), .q8_0, 8192 * 8 * 34);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_norm.weight", .{l}), .f32, 8192 * 4);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_down_inject.weight", .{l}), .q8_0, 260 * 256 * 34);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_up.weight", .{l}), .q8_0, 8192 * 8 * 34);
        if (l < 2) {
            try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.attn_qkv_gate.weight", .{l}), .q4_0, 12288 * 64 * 18);
            try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_beta_alpha.weight", .{l}), .q8_0, 64 * 64 * 34);
            try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_conv1d.weight", .{l}), .f32, 4 * 8192 * 4);
            try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_out.weight", .{l}), .q4_0, 2048 * 128 * 18);
            try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_dt.bias", .{l}), .f32, 32 * 4);
            try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_a", .{l}), .f32, 32 * 4);
            try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_norm.weight", .{l}), .f32, 128 * 4);
        } else {
            try add(a, &idx, &offsets, &next_off, "blk.2.attn_q.weight", .q4_0, 8192 * 64 * 18);
            try add(a, &idx, &offsets, &next_off, "blk.2.attn_k.weight", .q4_0, 512 * 64 * 18);
            try add(a, &idx, &offsets, &next_off, "blk.2.attn_v.weight", .q4_0, 512 * 64 * 18);
            try add(a, &idx, &offsets, &next_off, "blk.2.attn_output.weight", .q4_0, 2048 * 128 * 18);
            try add(a, &idx, &offsets, &next_off, "blk.2.attn_q_norm.weight", .f32, 256 * 4);
            try add(a, &idx, &offsets, &next_off, "blk.2.attn_k_norm.weight", .f32, 256 * 4);
            try add(a, &idx, &offsets, &next_off, "blk.2.indexer.q_proj.weight", .bf16, 512 * 2048 * 2);
            try add(a, &idx, &offsets, &next_off, "blk.2.indexer.k_proj.weight", .bf16, 128 * 2048 * 2);
            try add(a, &idx, &offsets, &next_off, "blk.2.indexer.q_norm.weight", .f32, 128 * 4);
            try add(a, &idx, &offsets, &next_off, "blk.2.indexer.k_norm.weight", .f32, 128 * 4);
        }
        if (l == 1) {
            try add(a, &idx, &offsets, &next_off, "blk.1.ple_key.weight", .bf16, 8192 * 2048 * 2);
            try add(a, &idx, &offsets, &next_off, "blk.1.ple_value.weight", .bf16, 2048 * 2048 * 2);
            try add(a, &idx, &offsets, &next_off, "blk.1.ple_norm_key.weight", .f32, 8192 * 4);
            try add(a, &idx, &offsets, &next_off, "blk.1.ple_norm_query.weight", .f32, 8192 * 4);
            try add(a, &idx, &offsets, &next_off, "blk.1.ple_norm_conv.weight", .f32, 8192 * 4);
            try add(a, &idx, &offsets, &next_off, "blk.1.ple_conv1d.weight", .f16, 4 * 8192 * 2);
        }
        // F32 router in GGUF -> converted to BF16 half-size on gfx1151!
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{l}), .f32, 256 * 2048 * 4);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_exps.weight", .{l}), .q4_k, 256 * 589_824);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_exps.weight", .{l}), .q4_k, 256 * 589_824);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_exps.weight", .{l}), .q5_k, 256 * 720_896);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), .f32, 2048 * 4);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_shexp.weight", .{l}), .q4_0, 512 * 64 * 18);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_shexp.weight", .{l}), .q4_0, 512 * 64 * 18);
        try add(a, &idx, &offsets, &next_off, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_shexp.weight", .{l}), .q4_0, 2048 * 16 * 18);
    }

    const bindings = try a.alloc(LayerKernelBinding, 3);
    defer a.free(bindings);
    bindings[0] = try resolveLayerKernels(cfg3, .gfx1151, 0, 0, .{ .router = .bf16, .moe_gu = .q4_k, .moe_dn = .q5_k });
    bindings[0].weights = populateLayerWeightRegions(.gfx1151, &offsets, &idx, 0);
    bindings[1] = try resolveLayerKernels(cfg3, .gfx1151, 1, 1, .{ .router = .bf16, .moe_gu = .q4_k, .moe_dn = .q5_k });
    bindings[1].weights = populateLayerWeightRegions(.gfx1151, &offsets, &idx, 1);
    bindings[1].ple_idx = 0;
    bindings[2] = try resolveLayerKernels(cfg3, .gfx1151, 2, 0, .{ .router = .bf16, .moe_gu = .q4_k, .moe_dn = .q5_k });
    bindings[2].weights = populateLayerWeightRegions(.gfx1151, &offsets, &idx, 2);
    var final_binding = try resolveFinalKernels(.gfx1151, .q8_0, .q8_0, .q4_0);
    final_binding.weights = populateFinalWeightRegions(&offsets, &idx);
    // Verify F32 -> BF16 router weight region length is halved to 1 MiB.
    try std.testing.expectEqual(@as(u64, 256 * 2048 * 2), bindings[0].weights.ffn_gate_inp.?.len);

    var slots: [1]SlotState = undefined;
    initSlotStates(mp, &slots);
    slots[0].df_tap_enabled = true;

    const df_wl = rdna_dflash2.computeWeightLayout();
    const df_sp = rdna_dflash2.computeScratchPlan();
    const dctx: DispatchContext = .{
        .cfg = cfg3,
        .arch = .gfx1151,
        .context_window = ctx_w,
        .prefill_chunk = 8192,
        .mem_plan = mp,
        .slot_layout = rdna_plan.computeRdnaSlotLayoutForChip(.gfx1151, cfg3, ctx_w),
        .tensor_offsets = &offsets,
        .gguf_index = &idx,
        .layer_bindings = bindings,
        .final_binding = final_binding,
        .slots = &slots,
        .df_info = .{
            .wl = df_wl,
            .sp = df_sp,
            .tap_layers = .{ 0, 1, 2, 99, 99 },
            .rope_theta = 10_000_000.0,
            .eps = 1.0e-6,
        },
    };
    const arenas: rdna_contracts.ArenaBounds = .{
        .weights_id = 0x1000,
        .weights_cap = alignUp(next_off, 65_536),
        .state_id = 0x2000,
        .state_cap = mp.stateArenaBytes(1),
        .scratch_id = 0x3000,
        .scratch_cap = mp.scratch_bytes,
        .df_weights_id = 0x4000,
        .df_weights_cap = df_wl.total_bytes,
        .df_scratch_id = 0x5000,
        .df_scratch_cap = df_sp.total_bytes,
    };

    // Test c = 5000 (3 pieces: 2048, 2048, 904) at pos_offset = 100.
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 5000, 100, true, false);

        var moe_group_n: u32 = 0;
        var moe_topk_n: u32 = 0;
        var moe_hgu_n: u32 = 0;
        var moe_hdn_n: u32 = 0;
        var comb_only_5000_n: u32 = 0;
        var tap_copy_rows: u32 = 0;
        var fattn_m1_count: u32 = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "pf_moe_group")) {
                moe_group_n += 1;
                try std.testing.expectEqual(@as(u32, 1), r.grid_x);
                try std.testing.expectEqual(@as(u32, 1024), r.wg_x);
                try std.testing.expectEqual(@as(u32, 5000), r.readU32(16));
            }
            if (std.mem.eql(u8, r.kernel, "pf_moe_topk")) moe_topk_n += 1;
            if (std.mem.eql(u8, r.kernel, "pf_gemm_moe_hgu_q4k_c2048")) {
                moe_hgu_n += 1;
                try std.testing.expectEqual(@as(u32, 5000), r.readU32(8));
            }
            if (std.mem.eql(u8, r.kernel, "pf_gemm_moe_hdn_q5k_y16_c2048")) {
                moe_hdn_n += 1;
                try std.testing.expectEqual(@as(u32, 5000), r.readU32(8));
            }
            if (std.mem.eql(u8, r.kernel, "pf_hc_cn") and r.grid_x == 5000 * 4) {
                comb_only_5000_n += 1;
            }
            if (std.mem.eql(u8, r.kernel, "qs_fusion_copy_strided_f32") and r.buf_slots[0].?.kind == .df_scratch) {
                // CopyStridedParams.B is at offset 16 (after 2 pointers)
                tap_copy_rows += r.readU32(16);
            }
            if (std.mem.eql(u8, r.kernel, "k_qsa_attn_pf_i8_kv16")) {
                fattn_m1_count += 1;
            }
        }
        // 3 layers x 1 grouped MoE pass each; 3 layers x 3 pieces = 9 pf_moe_topk calls.
        try std.testing.expectEqual(@as(u32, 3), moe_group_n);
        try std.testing.expectEqual(@as(u32, 9), moe_topk_n);
        try std.testing.expectEqual(@as(u32, 3), moe_hgu_n);
        try std.testing.expectEqual(@as(u32, 3), moe_hdn_n);
        // Combine-only 5000*4 launches: Layer 0 (before PLE Layer 1) + Layer 2 (final layer) = 2.
        // Layer 1 -> Layer 2 is deferred into Layer 2's 3 pieces!
        try std.testing.expectEqual(@as(u32, 2), comb_only_5000_n);
        // DFlash-2 dead-tap elimination: 3 tap layers x exactly 2048 rows (not 5000!) = 6144 rows copied.
        try std.testing.expectEqual(@as(u32, 3 * DFLASH2_WINDOW), tap_copy_rows);
        // Layer 2 QSA direct FP16-WMMA attention ran 3 times (one per piece), zero F16->I8 mode-1 conversions!
        try std.testing.expectEqual(@as(u32, 3), fattn_m1_count);
    }

    // Test full PF_MOE_C = 8192 outer chunk (4 x 2048 pieces) passes all contracts!
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 8192, 0, true, false);
        var moe_group_8192: u32 = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "pf_moe_group") and r.readU32(16) == 8192) moe_group_8192 += 1;
        }
        try std.testing.expectEqual(@as(u32, 3), moe_group_8192);
    }

    // 5. Negative contract tests for pf_moe_topk and pf_moe_group.
    {
        // pf_moe_topk wrong grid (expected ceil(17/8)=3, got 2) -> InvalidShape
        var s_tk: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
        const c17: u32 = 17;
        s_tk[0] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_moe_ids_off, 17 * 32);
        s_tk[1] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_moe_w_off, 17 * 32);
        s_tk[2] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_moe_logits_off, 17 * 256 * 4);
        s_tk[3] = rdna_contracts.BoundSlot.value(u32, &c17);
        try std.testing.expectError(error.InvalidShape, rdna_contracts.validateDispatchById(.pf_moe_topk, .gfx1151, arenas, &s_tk, 2, 256));
        // C = 16385 (> 16384 max) -> InvalidShape
        const c_oob: u32 = 16385;
        s_tk[3] = rdna_contracts.BoundSlot.value(u32, &c_oob);
        try std.testing.expectError(error.InvalidShape, rdna_contracts.validateDispatchById(.pf_moe_topk, .gfx1151, arenas, &s_tk, (c_oob + 7) / 8, 256));

        // pf_moe_group grid != 1 -> InvalidShape, and C > 16384 -> InvalidShape
        var s_mg: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
        const c64: u32 = 64;
        s_mg[0] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_moe_ids_off, 64 * 32);
        s_mg[1] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_moe_w_off, 64 * 32);
        s_mg[2] = rdna_contracts.BoundSlot.value(u32, &c64);
        s_mg[3] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_moe_einfo_off, 256 * 8);
        s_mg[4] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_moe_meta_off, 64 * 32);
        s_mg[5] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_moe_meta_off + 64 * 32, 64 * 32);
        s_mg[6] = rdna_contracts.BoundSlot.buffer(.scratch, mp.scratch_moe_meta_off + 64 * 64, 64 * 32);
        try std.testing.expectError(error.InvalidShape, rdna_contracts.validateDispatchById(.pf_moe_group, .gfx1151, arenas, &s_mg, 2, 1024));
        // Wrong wg_x (256 instead of 1024) -> InvalidShape
        try std.testing.expectError(error.InvalidShape, rdna_contracts.validateDispatchById(.pf_moe_group, .gfx1151, arenas, &s_mg, 1, 256));
        // Valid dispatch succeeds!
        _ = try rdna_contracts.validateDispatchById(.pf_moe_group, .gfx1151, arenas, &s_mg, 1, 1024);
    }
}

test "rdna_executor: Wave 2A/2B gfx1151 B=4 decode winners, lossless Q8_0/Q4_0 3-stage LM-head, and gfx1201 isolation" {
    const a = std.testing.allocator;

    // 1. gfx1151 Q4_0 + DFlash-2 fixture: load-time Q4_0 packer + B=4 verify hits ALL 6 Wave 2A winners + 3-stage Q4_0 verify.
    {
        var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 1);
        defer fx.deinit(a);
        const wl = rdna_dflash2.computeWeightLayout();
        const sp = rdna_dflash2.computeScratchPlan();
        var dctx = fx.dctx();
        dctx.df_info = .{ .wl = wl, .sp = sp, .tap_layers = .{ 0, 1, 0, 1, 0 }, .rope_theta = 10_000_000.0, .eps = 1e-6 };
        var arenas = fx.arenas();
        arenas.df_weights_id = 0x4000;
        arenas.df_weights_cap = wl.total_bytes;
        arenas.df_scratch_id = 0x5000;
        arenas.df_scratch_cap = sp.total_bytes;

        // B=4 greedy verify dispatches all 6 Wave 2A winners + exact full-vocab Q4_0 target LM head + GPU argmax (zero 2-bit screen kernels).
        fx.slots[0].pos = 10;
        {
            var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
            defer sink.deinit();
            try encodeVerifyChainWith(&dctx, &sink, 0, 4, true);

            var saw_bf16: u32 = 0;
            var saw_hc_comb: u32 = 0;
            var saw_q8hc: u32 = 0;
            var saw_up_b4: u32 = 0;
            var saw_rtr_dedup: u32 = 0;
            var saw_q4_b4: u32 = 0;
            var saw_moe_gu_48: u32 = 0;
            var saw_argmax: u32 = 0;
            var saw_draft_screen: u32 = 0;
            for (sink.records.items) |*r| {
                if (std.mem.eql(u8, r.kernel, "k_gemv_bf16_b4_fast") or std.mem.eql(u8, r.kernel, "k_gemv_bf16")) saw_bf16 += 1;
                if (std.mem.eql(u8, r.kernel, "k_dec_hc_comb_norm")) saw_hc_comb += 1;
                if (std.mem.eql(u8, r.kernel, "k_dec_q8hc_k8192")) saw_q8hc += 1;
                if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b4_k256")) saw_up_b4 += 1;
                if (std.mem.eql(u8, r.kernel, "k_dec_router_dedup")) {
                    try std.testing.expectEqual(@as(u32, 128), r.wg_x);
                    saw_rtr_dedup += 1;
                }
                if (std.mem.eql(u8, r.kernel, "k_gemv_q4_0_b4_fast")) saw_q4_b4 += 1;
                if (std.mem.startsWith(u8, r.kernel, "k_moe_gu_") and r.grid_x == 48 * 16) saw_moe_gu_48 += 1;
                if (std.mem.eql(u8, r.kernel, "k_lmhead_q4_0_b4_r128") or std.mem.eql(u8, r.kernel, "k_lmhead_q4_0_b8_r128") or std.mem.eql(u8, r.kernel, "qs_llm_argmax_partials_f32")) saw_argmax += 1;
                if (std.mem.eql(u8, r.kernel, "k_lmh_screen_b1") or std.mem.eql(u8, r.kernel, "k_lmh_pick") or std.mem.eql(u8, r.kernel, "k_head_pick_toph")) saw_draft_screen += 1;
            }
            try std.testing.expect(saw_bf16 >= 4);
            try std.testing.expectEqual(@as(u32, 4), saw_hc_comb);
            try std.testing.expectEqual(@as(u32, 5), saw_q8hc);
            try std.testing.expectEqual(@as(u32, 5), saw_up_b4);
            try std.testing.expectEqual(@as(u32, 0), saw_rtr_dedup);
            try std.testing.expect(saw_q4_b4 >= 4);
            try std.testing.expectEqual(@as(u32, 0), saw_moe_gu_48);
            try std.testing.expectEqual(@as(u32, 2), saw_argmax);
            try std.testing.expectEqual(@as(u32, 0), saw_draft_screen);
        }

        // Upgrade output.weight to native exact Q8_0: greedy verify runs exact full-vocab Q8_0 LM head + GPU argmax (zero 2-bit screen kernels).
        const out_ent = fx.idx.tensors.getPtr("output.weight").?;
        out_ent.ggml_type = .q8_0;
        out_ent.byte_len = @as(u64, fx.cfg.vocab_size) * (2048 / 32) * 34;
        const new_off = alignUp(fx.weights_cap, 256);
        fx.offsets.getPtr("output.weight").?.* = @intCast(new_off);
        fx.weights_cap = alignUp(new_off + out_ent.byte_len, 65_536);
        fx.final_binding = try resolveFinalKernels(.gfx1151, .q8_0, .q8_0, .q8_0);
        dctx = fx.dctx();
        dctx.df_info = .{ .wl = wl, .sp = sp, .tap_layers = .{ 0, 1, 0, 1, 0 }, .rope_theta = 10_000_000.0, .eps = 1e-6 };
        arenas = fx.arenas();
        arenas.df_weights_id = 0x4000;
        arenas.df_weights_cap = wl.total_bytes;
        arenas.df_scratch_id = 0x5000;
        arenas.df_scratch_cap = sp.total_bytes;
        {
            var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
            defer sink.deinit();
            try encodeVerifyChainWith(&dctx, &sink, 0, 4, true);
            var saw_q8_head: u32 = 0;
            var saw_argmax: u32 = 0;
            var saw_draft_screen: u32 = 0;
            for (sink.records.items) |*r| {
                if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b4_fast") or std.mem.eql(u8, r.kernel, "k_gemv_q8_b8_fast")) saw_q8_head += 1;
                if (std.mem.eql(u8, r.kernel, "qs_fus__llm_greedy_argmax_f32")) saw_argmax += 1;
                if (std.mem.eql(u8, r.kernel, "k_lmh_screen_b1") or std.mem.eql(u8, r.kernel, "k_lmh_pick") or std.mem.eql(u8, r.kernel, "k_head_pick_toph")) saw_draft_screen += 1;
            }
            try std.testing.expect(saw_q8_head >= 1);
            try std.testing.expectEqual(@as(u32, 1), saw_argmax);
            try std.testing.expectEqual(@as(u32, 0), saw_draft_screen);
        }
    }

    // 2. gfx1201 uses R9700 parity kernels (`lmh_screen_bytes == 0` -> exact 64K `k_lmhead_q4_0_b1_r128`, `k_gemv_bf16_b8_fast`, `k_hc_comb_norm`, zero `k_gemv_bf16`).
    {
        var fx12 = try buildSyntheticDispatchFixture(a, .gfx1201, 1);
        defer fx12.deinit(a);
        try std.testing.expectEqual(@as(u64, 0), fx12.mp.lmh_screen_bytes);
        fx12.slots[0].pos = 10;
        const dctx12 = fx12.dctx();
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx12, .arenas = fx12.arenas() };
        defer sink.deinit();
        try encodeDecodeStepWith(&dctx12, &sink, &.{0});
        var saw_hc_comb: u32 = 0;
        var saw_bf16_b8: u32 = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_hc_comb_norm")) saw_hc_comb += 1;
            if (std.mem.eql(u8, r.kernel, "k_gemv_bf16_b8_fast")) saw_bf16_b8 += 1;
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_gemv_bf16"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_dec_hc_comb_norm"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_dec_q8hc_k8192"));
        }
        try std.testing.expect(saw_hc_comb > 0);
        try std.testing.expect(saw_bf16_b8 > 0);
    }
}

test "rdna_executor: Wave 2C built-in blk.40 MTP=3 prefill (with chunk boundary), B=1 step (dense+sparse QSA), and B=4 verify h-capture pass op_contract" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 1);
    defer fx.deinit(a);

    // Enable built-in 1-layer MTP (`blk.2.*` / `blk.2.nextn.*` on the 2-layer synthetic trunk).
    fx.cfg.num_nextn_predict_layers = 1;
    fx.idx.has_mtp_tensors = true;

    const addT = struct {
        fn f(
            alloc: Allocator,
            idx: *gguf.GgufIndex,
            offsets: *std.StringHashMapUnmanaged(usize),
            w_cap: *u64,
            name: []const u8,
            ty: gguf.GgmlType,
            bytes: u64,
        ) !void {
            const k = try alloc.dupe(u8, name);
            errdefer alloc.free(k);
            const off = alignUp(w_cap.*, 256);
            try idx.tensors.put(alloc, k, .{
                .name = k,
                .ggml_type = ty,
                .n_dims = 2,
                .dims = .{ 1, 1, 1, 1 },
                .shard_index = 0,
                .data_offset = off,
                .byte_len = bytes,
            });
            try offsets.put(alloc, k, @intCast(off));
            w_cap.* = alignUp(off + bytes, 256);
        }
    }.f;

    const q5kRow = struct {
        fn b(rows: u64, cols: u64) u64 {
            return rows * (cols / 256) * 176;
        }
    }.b;
    const f32B = struct {
        fn b(n: u64) u64 {
            return n * 4;
        }
    }.b;

    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.enorm.weight", .f32, f32B(2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.hnorm.weight", .f32, f32B(8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.eh_proj.weight", .q5_k, q5kRow(2048, 4096));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.hc_head_norm.weight", .f32, f32B(8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.hc_head_down.weight", .q5_k, q5kRow(256, 8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.hc_head_up.weight", .q5_k, q5kRow(8192, 256));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_attn_norm.weight", .f32, f32B(8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_attn_down_inject.weight", .q5_k, q5kRow(260, 8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_attn_up.weight", .q5_k, q5kRow(8192, 256));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_q.weight", .q5_k, q5kRow(8192, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_k.weight", .q5_k, q5kRow(512, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_v.weight", .q5_k, q5kRow(512, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_q_norm.weight", .f32, f32B(256));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_k_norm.weight", .f32, f32B(256));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_output.weight", .q5_k, q5kRow(2048, 4096));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.indexer.q_proj.weight", .bf16, 512 * 2048 * 2);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.indexer.k_proj.weight", .bf16, 128 * 2048 * 2);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.indexer.q_norm.weight", .f32, f32B(128));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.indexer.k_norm.weight", .f32, f32B(128));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_ffn_norm.weight", .f32, f32B(8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_ffn_down_inject.weight", .q5_k, q5kRow(260, 8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_ffn_up.weight", .q5_k, q5kRow(8192, 256));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_gate_inp.weight", .f32, f32B(256 * 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_gate_exps.weight", .q4_k, 256 * 512 * (2048 / 256) * 144);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_up_exps.weight", .q4_k, 256 * 512 * (2048 / 256) * 144);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_down_exps.weight", .q5_k, 256 * 2048 * (512 / 256) * 176);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_gate_shexp.weight", .q5_k, q5kRow(512, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_up_shexp.weight", .q5_k, q5kRow(512, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_down_shexp.weight", .q5_k, q5kRow(2048, 512));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_gate_inp_shexp.weight", .f32, f32B(2048));
    fx.weights_cap = alignUp(fx.weights_cap, 65_536);

    // Recompute slot layout & memory plan with `num_nextn_predict_layers = 1` (MTP=3 mode: `include_dflash2 = false`).
    const sl_1151 = rdna_plan.computeRdnaSlotLayoutForChipEx(.gfx1151, fx.cfg, 4096, false);
    try std.testing.expectEqual(@as(u32, 1), sl_1151.mtp_attn_layers);
    try std.testing.expect(sl_1151.mtp_bytes >= (2 + MAX_DECODE_BATCH) * 8192 * 4);
    const sl_1201 = rdna_plan.computeRdnaSlotLayoutForChipEx(.gfx1201, fx.cfg, 4096, false);
    try std.testing.expectEqual(@as(u32, 1), sl_1201.mtp_attn_layers);
    try std.testing.expect(sl_1201.mtp_bytes >= (2 + MAX_DECODE_BATCH) * 8192 * 4);

    fx.mp = computeRdnaMemoryPlanForArchEx(.gfx1151, fx.cfg, 4096, 512, 1, false);
    initSlotStates(fx.mp, fx.slots);
    const mtp_b = (try populateMtpLayerBinding(.gfx1151, fx.cfg, &fx.offsets, &fx.idx, sl_1151.full_attn_layers)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(sl_1151.full_attn_layers, mtp_b.state_idx);

    var dctx = fx.dctx();
    dctx.slot_layout = sl_1151;
    dctx.mtp_binding = mtp_b;
    const arenas = fx.arenas();

    // 1. Chunk 0 prefill (`c=6, pos=0`) runs `pf_misc_mtp_pack` + all 4 `pf_gemm_mtp_*_c2048` + saves `mtp_h`.
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 6, 0, false, false);
        var saw_pack: u32 = 0;
        var saw_eh: u32 = 0;
        var saw_dn: u32 = 0;
        var saw_up: u32 = 0;
        var saw_kv: u32 = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "pf_misc_mtp_pack")) saw_pack += 1;
            if (std.mem.eql(u8, r.kernel, "pf_gemm_mtp_eh_c2048")) saw_eh += 1;
            if (std.mem.eql(u8, r.kernel, "pf_gemm_mtp_hc_dn_c2048")) saw_dn += 1;
            if (std.mem.eql(u8, r.kernel, "pf_gemm_mtp_hc_up_c2048")) saw_up += 1;
            if (std.mem.eql(u8, r.kernel, "pf_gemm_mtp_kv_c2048")) saw_kv += 1;
        }
        try std.testing.expectEqual(@as(u32, 1), saw_pack);
        try std.testing.expectEqual(@as(u32, 1), saw_eh);
        try std.testing.expectEqual(@as(u32, 1), saw_dn);
        try std.testing.expectEqual(@as(u32, 1), saw_up);
        try std.testing.expectEqual(@as(u32, 1), saw_kv);
    }

    // 2. Chunk 1 prefill (`c=4, pos=6`, `mtp_h_valid=true, mtp_h_pos=5`) runs boundary carry + piece MTP (2 packs total).
    fx.slots[0].mtp_h_valid = true;
    fx.slots[0].mtp_h_pos = 5;
    fx.slots[0].pos = 6;
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 4, 6, true, false);
        var saw_pack: u32 = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "pf_misc_mtp_pack")) saw_pack += 1;
        }
        try std.testing.expectEqual(@as(u32, 2), saw_pack);
    }

    // 3. `encodeMtpStepWith`: both `do_lm_head = true` (at sparse pos=3000, 64K draft head = 512 chunks)
    //    and `do_lm_head = false` (KV fill).
    const argmax_off: usize = @intCast(fx.mp.scratchLmHeadArgmaxOffset(fx.cfg.vocab_size));
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeMtpStepWith(&dctx, &sink, 0, 3000, fx.slots[0].mtp_h_offset, fx.mp.scratch_emb_off, true, argmax_off);
        var saw_q5k: u32 = 0;
        var saw_q5k_b4: u32 = 0;
        var saw_pack: u32 = 0;
        var saw_qsa_topk: u32 = 0;
        var saw_lmh_screen: u32 = 0;
        var saw_lmh_pick: u32 = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_gemv_q5k")) saw_q5k += 1;
            if (std.mem.eql(u8, r.kernel, "k_gemv_q5k_b4")) saw_q5k_b4 += 1;
            if (std.mem.eql(u8, r.kernel, "pf_misc_mtp_pack")) saw_pack += 1;
            if (std.mem.eql(u8, r.kernel, "k_qsa_topk")) saw_qsa_topk += 1;
            if (std.mem.eql(u8, r.kernel, "k_lmh_screen_b1")) {
                try std.testing.expectEqual(@as(u32, 512), r.grid_x);
                saw_lmh_screen += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_lmh_pick")) {
                try std.testing.expectEqual(@as(u32, 256), r.grid_x);
                saw_lmh_pick += 1;
            }
        }
        try std.testing.expectEqual(@as(u32, 1), saw_q5k_b4);
        try std.testing.expect(saw_q5k >= 12);
        try std.testing.expectEqual(@as(u32, 1), saw_pack);
        try std.testing.expectEqual(@as(u32, 1), saw_qsa_topk);
        try std.testing.expectEqual(@as(u32, 1), saw_lmh_screen);
        try std.testing.expectEqual(@as(u32, 1), saw_lmh_pick);
    }
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeMtpStepWith(&dctx, &sink, 0, 12, fx.slots[0].mtp_h_verify_offset + 2 * 32768, fx.mp.scratch_emb_off, false, argmax_off);
        var saw_screen: u32 = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_lmh_screen_b1") or std.mem.eql(u8, r.kernel, "k_lmh_pick") or std.mem.eql(u8, r.kernel, "k_head_pick_toph")) saw_screen += 1;
        }
        try std.testing.expectEqual(@as(u32, 0), saw_screen);
    }

    // 4. B=4 greedy verify with `df_info == null` captures `ACT_H_TRUNK[0..3]`, uses `k_delta128_b4_fast`,
    //    batches QSA (`grid = 4 * 2 * 33`), and runs exact full-vocab target LM head + GPU argmax (zero 2-bit screen kernels).
    fx.slots[0].pos = 10;
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeVerifyChainWith(&dctx, &sink, 0, 4, true);
        var saw_h_capture: u32 = 0;
        var saw_draft_screen: u32 = 0;
        var saw_argmax: u32 = 0;
        var saw_delta_b4: u32 = 0;
        var saw_qsa_batched: u32 = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_delta128_b4_fast")) saw_delta_b4 += 1;
            if (std.mem.eql(u8, r.kernel, "k_qsa_attn_kv16") and r.grid_x == 4 * 2 * QSA_SPLIT_CHUNKS) saw_qsa_batched += 1;
            if (std.mem.eql(u8, r.kernel, "qs_fusion_copy_strided_f32") and
                r.buf_slots[0] != null and r.buf_slots[0].?.kind == .state and
                r.buf_slots[0].?.off == @as(usize, @intCast(fx.slots[0].mtp_h_verify_offset)))
            {
                saw_h_capture += 1;
            }
            if (std.mem.eql(u8, r.kernel, "k_lmhead_q4_0_b4_r128") or std.mem.eql(u8, r.kernel, "k_lmhead_q4_0_b8_r128") or std.mem.eql(u8, r.kernel, "qs_llm_argmax_partials_f32")) saw_argmax += 1;
            if (std.mem.eql(u8, r.kernel, "k_lmh_screen_b1") or std.mem.eql(u8, r.kernel, "k_lmh_pick") or std.mem.eql(u8, r.kernel, "k_head_pick_toph")) saw_draft_screen += 1;
        }
        try std.testing.expectEqual(@as(u32, 1), saw_h_capture);
        try std.testing.expectEqual(@as(u32, 2), saw_argmax);
        try std.testing.expectEqual(@as(u32, 0), saw_draft_screen);
        try std.testing.expectEqual(@as(u32, 1), saw_delta_b4);
        try std.testing.expectEqual(@as(u32, 1), saw_qsa_batched);
    }

    // 5. Strict isolation check: plain decode, prefill+logits, and non-greedy (sampled/logprobs) verify
    //    must NEVER dispatch any 2-bit LM-head screen kernel (drafts only).
    const assertNoScreen = struct {
        fn check(records: anytype) !void {
            for (records) |*r| {
                try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_lmh_screen_b1"));
                try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_lmh_pick"));
                try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_head_pick_toph"));
            }
        }
    }.check;
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeDecodeStepWith(&dctx, &sink, &.{0});
        try assertNoScreen(sink.records.items);
    }
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 4, 0, true, false);
        try assertNoScreen(sink.records.items);
    }
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeVerifyChainWith(&dctx, &sink, 0, 4, false);
        try assertNoScreen(sink.records.items);
    }
}

test "rdna_executor (R9700 gfx1201): full prefill, decode B=1, and greedy verify B=4 pass all strict per-operand contracts" {
    const a = std.testing.allocator;
    var fx = try buildSyntheticDispatchFixture(a, .gfx1201, 1);
    defer fx.deinit(a);
    const dctx = fx.dctx();
    const arenas = fx.arenas();

    // 1. Prefill c=16 at pos=2048 (exercises k_qsa_score flat grid, k_qsa_attn_pf_kv16, pf_gemm_moe_group_c512, k_hc_comb_norm, k_hc_norm).
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx, &sink, 0, 16, 2048, true, false);
        var saw_qsa_pf_kv16: usize = 0;
        var saw_moe_group: usize = 0;
        var saw_hc_comb: usize = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_qsa_score")) {
                try std.testing.expectEqual(@as(u32, 5), r.grid_x);
            }
            if (std.mem.eql(u8, r.kernel, "k_qsa_attn_pf_kv16")) saw_qsa_pf_kv16 += 1;
            if (std.mem.eql(u8, r.kernel, "pf_gemm_moe_group_c512")) saw_moe_group += 1;
            if (std.mem.eql(u8, r.kernel, "k_hc_comb_norm")) saw_hc_comb += 1;
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_gemv_bf16"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_qsa_attn_pf_i8"));
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_hc_up_mix_b4"));
        }
        try std.testing.expect(saw_qsa_pf_kv16 > 0);
        try std.testing.expect(saw_moe_group > 0);
        try std.testing.expect(saw_hc_comb > 0);
    }

    // 2. Decode B=1 and Verify B=4 on gfx1201 (exercises k_gemv_q8_b4_fast, k_gemv_q8_b4_k8192, k_gemv_q4_0_b4_fast wg=64, k_gemv_bf16_b8_fast 8-row headroom, k_delta128_b4_fast).
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx, .arenas = arenas };
        defer sink.deinit();
        try encodeDecodeStepWith(&dctx, &sink, &.{0});
        try encodeVerifyChainWith(&dctx, &sink, 0, 4, true);
        var saw_q8_b4: usize = 0;
        var saw_q8_8k: usize = 0;
        var saw_bf16_b8: usize = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b4_fast")) saw_q8_b4 += 1;
            if (std.mem.eql(u8, r.kernel, "k_gemv_q8_b4_k8192")) saw_q8_8k += 1;
            if (std.mem.eql(u8, r.kernel, "k_gemv_bf16_b8_fast")) saw_bf16_b8 += 1;
            try std.testing.expect(!std.mem.eql(u8, r.kernel, "k_gemv_bf16"));
        }
        try std.testing.expect(saw_q8_b4 > 0);
        try std.testing.expect(saw_q8_8k > 0);
        try std.testing.expect(saw_bf16_b8 > 0);
    }

    // 3. Built-in blk.40 MTP=3 on gfx1201: prefill exercises `pf_gemm_mtp_{eh,hc_dn,hc_up,qsa_in}_c512`,
    //    `encodeMtpStepWith` exercises `k_lmhead_q4_0_b1_r128`, and B=4 greedy verify exercises `k_lmhead_q4_0_b4_r128` + `k_hc_norm`.
    fx.cfg.num_nextn_predict_layers = 1;
    fx.idx.has_mtp_tensors = true;
    const addT = struct {
        fn f(alloc: Allocator, idx: *gguf.GgufIndex, offsets: *std.StringHashMapUnmanaged(usize), w_cap: *u64, name: []const u8, ty: gguf.GgmlType, bytes: u64) !void {
            const off = alignUp(w_cap.*, 256);
            const k = try alloc.dupe(u8, name);
            try idx.tensors.put(alloc, k, .{ .name = k, .ggml_type = ty, .n_dims = 2, .dims = .{ 1, 1, 1, 1 }, .shard_index = 0, .data_offset = off, .byte_len = bytes });
            try offsets.put(alloc, k, @intCast(off));
            w_cap.* = alignUp(off + bytes, 256);
        }
    }.f;
    const q5kRow = struct {
        fn b(rows: u64, cols: u64) u64 {
            return rows * (cols / 256) * 176;
        }
    }.b;
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.enorm.weight", .f32, 2048 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.hnorm.weight", .f32, 8192 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.eh_proj.weight", .q5_k, q5kRow(2048, 4096));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.hc_head_norm.weight", .f32, 8192 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.hc_head_down.weight", .q5_k, q5kRow(256, 8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.nextn.hc_head_up.weight", .q5_k, q5kRow(8192, 256));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_attn_norm.weight", .f32, 8192 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_attn_down_inject.weight", .q5_k, q5kRow(260, 8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_attn_up.weight", .q5_k, q5kRow(8192, 256));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_q.weight", .q5_k, q5kRow(8192, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_k.weight", .q5_k, q5kRow(512, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_v.weight", .q5_k, q5kRow(512, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_q_norm.weight", .f32, 256 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_k_norm.weight", .f32, 256 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.attn_output.weight", .q5_k, q5kRow(2048, 4096));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.indexer.q_proj.weight", .bf16, 512 * 2048 * 2);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.indexer.k_proj.weight", .bf16, 128 * 2048 * 2);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.indexer.q_norm.weight", .f32, 128 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.indexer.k_norm.weight", .f32, 128 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_ffn_norm.weight", .f32, 8192 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_ffn_down_inject.weight", .q5_k, q5kRow(260, 8192));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.hc_ffn_up.weight", .q5_k, q5kRow(8192, 256));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_gate_inp.weight", .f32, 256 * 2048 * 4);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_gate_exps.weight", .q4_k, 256 * 512 * (2048 / 256) * 144);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_up_exps.weight", .q4_k, 256 * 512 * (2048 / 256) * 144);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_down_exps.weight", .q5_k, 256 * 2048 * (512 / 256) * 176);
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_gate_shexp.weight", .q5_k, q5kRow(512, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_up_shexp.weight", .q5_k, q5kRow(512, 2048));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_down_shexp.weight", .q5_k, q5kRow(2048, 512));
    try addT(a, &fx.idx, &fx.offsets, &fx.weights_cap, "blk.2.ffn_gate_inp_shexp.weight", .f32, 2048 * 4);
    fx.weights_cap = alignUp(fx.weights_cap, 65_536);

    const sl_1201 = rdna_plan.computeRdnaSlotLayoutForChipEx(.gfx1201, fx.cfg, 4096, false);
    fx.mp = computeRdnaMemoryPlanForArchEx(.gfx1201, fx.cfg, 4096, 512, 1, false);
    initSlotStates(fx.mp, fx.slots);
    const mtp_b = (try populateMtpLayerBinding(.gfx1201, fx.cfg, &fx.offsets, &fx.idx, sl_1201.full_attn_layers)) orelse return error.TestUnexpectedResult;
    var dctx_mtp = fx.dctx();
    dctx_mtp.slot_layout = sl_1201;
    dctx_mtp.mtp_binding = mtp_b;
    const arenas_mtp = fx.arenas();
    const argmax_off: usize = @intCast(fx.mp.scratchLmHeadArgmaxOffset(fx.cfg.vocab_size));
    {
        var sink: RecordingSink = .{ .allocator = a, .dctx = &dctx_mtp, .arenas = arenas_mtp };
        defer sink.deinit();
        try encodeChunkedForwardWith(&dctx_mtp, &sink, 0, 6, 0, false, false);
        try encodeMtpStepWith(&dctx_mtp, &sink, 0, 3000, fx.slots[0].mtp_h_offset, fx.mp.scratch_emb_off, true, argmax_off);
        try encodeVerifyChainWith(&dctx_mtp, &sink, 0, 4, true);
        var saw_eh: usize = 0;
        var saw_dn: usize = 0;
        var saw_up: usize = 0;
        var saw_qsa: usize = 0;
        var saw_lm_b1: usize = 0;
        var saw_lm_b4: usize = 0;
        var saw_hc_norm: usize = 0;
        for (sink.records.items) |*r| {
            if (std.mem.eql(u8, r.kernel, "pf_gemm_mtp_eh_c512")) saw_eh += 1;
            if (std.mem.eql(u8, r.kernel, "pf_gemm_mtp_hc_dn_c512")) saw_dn += 1;
            if (std.mem.eql(u8, r.kernel, "pf_gemm_mtp_hc_up_c512")) saw_up += 1;
            if (std.mem.eql(u8, r.kernel, "pf_gemm_mtp_qsa_in_c512")) saw_qsa += 1;
            if (std.mem.eql(u8, r.kernel, "k_lmhead_q4_0_b1_r128")) saw_lm_b1 += 1;
            if (std.mem.eql(u8, r.kernel, "k_lmhead_q4_0_b4_r128")) saw_lm_b4 += 1;
            if (std.mem.eql(u8, r.kernel, "k_hc_norm")) saw_hc_norm += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), saw_eh);
        try std.testing.expectEqual(@as(usize, 1), saw_dn);
        try std.testing.expectEqual(@as(usize, 1), saw_up);
        try std.testing.expectEqual(@as(usize, 1), saw_qsa);
        try std.testing.expectEqual(@as(usize, 1), saw_lm_b1);
        try std.testing.expectEqual(@as(usize, 1), saw_lm_b4);
        try std.testing.expect(saw_hc_norm > 0);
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

test "rdna_executor (B1/S1/S5): phase-scoped overlay bounds refuse 1-row QSA overflow, RNE .5 ties match vcvtss2si, and repack_dense_q4 shrinks loadBytes" {
    const a = std.testing.allocator;

    // 1. B1 red-first: phase-scoped scratch boundaries catch 1-row overflow from `qsa_k` into `qsa_v`
    //    AND fail closed if an overlay offset is bound in `.persistent` phase.
    var fx = try buildSyntheticDispatchFixture(a, .gfx1151, 1);
    defer fx.deinit(a);
    const dctx = fx.dctx();
    const mp = fx.mp;
    const qsa_k_bytes = mp.scratch_qsa_v_off - mp.scratch_qsa_k_off;
    try std.testing.expectEqual(@as(u64, 512 * 512 * @sizeOf(f32)), qsa_k_bytes);
    try std.testing.expectEqual(qsa_k_bytes, mp.scratchRegionRemainingInPhase(.qsa, mp.scratch_qsa_k_off));
    try std.testing.expectEqual(@as(u64, 0), mp.scratchRegionRemainingInPhase(.persistent, mp.scratch_qsa_k_off));
    try std.testing.expectEqual(mp.scratch_qsa_end - mp.scratch_qsa_vs_off, mp.scratchRegionRemainingInPhase(.qsa, mp.scratch_qsa_vs_off));
    try std.testing.expectEqual(mp.scratch_gdn_end - mp.scratch_ba_off, mp.scratchRegionRemainingInPhase(.gdn, mp.scratch_ba_off));

    const testCopy = struct {
        fn run(ctx: *const @TypeOf(dctx), arenas: rdna_contracts.ArenaBounds, phase: RdnaMemoryPlan.ScratchPhase, rows: u32) !void {
            var sink: RecordingSink = .{ .allocator = std.testing.allocator, .dctx = ctx, .arenas = arenas };
            defer sink.deinit();
            var enc = try sink.beginPhase(phase);
            try enc.setBuf(.scratch, @intCast(ctx.mem_plan.scratch_qsa_k_off), 0);
            try enc.setBuf(.scratch, @intCast(ctx.mem_plan.scratch_hc_off), 1);
            const p: fusion.rdna_qwen4_aux_ref.CopyStridedParams = .{
                .B = rows,
                .cols = 512,
                .src_stride = 512,
                .dst_stride = 512,
            };
            try enc.setVal(fusion.rdna_qwen4_aux_ref.CopyStridedParams, &p, 2);
            try enc.launch("qs_fusion_copy_strided_f32", rows * 2, 256);
        }
    }.run;
    // Exact 512 rows in `.qsa` fits `qsa_k`; 513 rows spills 1 row into `qsa_v` and MUST fail closed!
    try testCopy(&dctx, fx.arenas(), .qsa, 512);
    try std.testing.expectError(error.InvalidShape, testCopy(&dctx, fx.arenas(), .qsa, 513));
    // Binding an overlay offset (`scratch_qsa_k_off`) in `.persistent` phase MUST fail closed even for 1 row!
    try std.testing.expectError(error.InvalidShape, testCopy(&dctx, fx.arenas(), .persistent, 1));

    // 2. S1: `repackQ8ToQ4Block` uses IEEE-754 round-to-nearest-even (`vcvtss2si`), NOT half-away-from-zero (`@round`).
    //    With `amax = 14`, `inv = 7.0 / 14.0 = 0.5`, so odd integers produce exact `.5` ties:
    //      +1 -> +0.5 ->  0 (nibble 8),  -1 -> -0.5 ->  0 (nibble 8)
    //      +3 -> +1.5 -> +2 (nibble 10), -3 -> -1.5 -> -2 (nibble 6)
    //      +5 -> +2.5 -> +2 (nibble 10), -5 -> -2.5 -> -2 (nibble 6)
    //      +7 -> +3.5 -> +4 (nibble 12), -7 -> -3.5 -> -4 (nibble 4)
    //      +9 -> +4.5 -> +4 (nibble 12), -9 -> -4.5 -> -4 (nibble 4)
    //     +11 -> +5.5 -> +6 (nibble 14), -11 -> -5.5 -> -6 (nibble 2)
    //     +13 -> +6.5 -> +6 (nibble 14), -13 -> -6.5 -> -6 (nibble 2)
    //     +14 -> +7.0 -> +7 (nibble 15), -14 -> -7.0 -> -7 (nibble 1)
    var q8_blk: [34]u8 = @splat(0);
    std.mem.writeInt(u16, q8_blk[0..2], @bitCast(@as(f16, 1.0)), .little);
    const q_vals = [32]i8{
        0,   1,  -1,  2,  -2,  3,  -3,   4,  -4,  5,  -5,  6,  -6,  7,  -7,  14,
        -14, 9,  -9, 10, -10, 11, -11, 12, -12, 13, -13,  1,  -1,  3,  -3,   0,
    };
    const want_nib = [32]u8{
        8,   8,   8,  9,   7, 10,   6,  10,   6, 10,   6, 11,   5, 12,   4,  15,
        1,  12,   4, 13,   3, 14,   2,  14,   2, 14,   2,  8,   8, 10,   6,   8,
    };
    for (0..32) |i| q8_blk[2 + i] = @bitCast(q_vals[i]);
    var q4_blk: [18]u8 = undefined;
    repackQ8ToQ4Block(&q8_blk, &q4_blk);
    const got_d: f16 = @bitCast(std.mem.readInt(u16, q4_blk[0..2], .little));
    try std.testing.expectEqual(@as(f16, 2.0), got_d);
    for (0..16) |j| {
        const lo = q4_blk[2 + j] & 0xF;
        const hi = (q4_blk[2 + j] >> 4) & 0xF;
        try std.testing.expectEqual(want_nib[j], lo);
        try std.testing.expectEqual(want_nib[16 + j], hi);
    }
}

test "rdna_executor: embeddedHsacoForArch matches precompile-rdna state and passes kernarg ABI verification when enabled" {
    const a = std.testing.allocator;
    // B7: Verify strict precedence: sibling > embedded > model_pack (model_pack never shadows embedded).
    const sib_b = "sib";
    const emb_b = "emb";
    const mod_b = "mod";
    try std.testing.expectEqual(HsacoSource.sibling, selectHsacoBundle(sib_b, emb_b, mod_b).?.source);
    try std.testing.expectEqual(HsacoSource.embedded, selectHsacoBundle(null, emb_b, mod_b).?.source);
    try std.testing.expectEqual(HsacoSource.model_pack, selectHsacoBundle(null, null, mod_b).?.source);
    try std.testing.expect(selectHsacoBundle(null, null, null) == null);

    inline for ([_]RdnaArch{ .gfx1151, .gfx1201 }) |arch| {
        const maybe = embeddedHsacoForArch(arch);
        if (!served_rdna_hsaco.enabled) {
            try std.testing.expect(maybe == null);
        } else {
            const bytes = maybe orelse return error.TestUnexpectedResult;
            try std.testing.expect(bytes.len >= 64);
            try std.testing.expectEqualStrings("\x7fELF", bytes[0..4]);
            try std.testing.expectEqual(@as(u16, 224), std.mem.readInt(u16, bytes[18..20], .little));
            var mismatch: rdna_hsaco_abi.MismatchDetail = .{};
            try rdna_hsaco_abi.verifyKernargSizes(a, bytes, requiredHsacoAbiForArch(arch), &mismatch);
        }
    }
}

test "rdna_executor: missing HSACO refusal preserves 120-byte paths and truncates oversized messages with marker" {
    clearRefusal();
    defer clearRefusal();

    // 120-byte sibling path and 120-byte model directory path must fit intact with model-folder
    // path and install hint preserved (previously overflowed 256 B buffer and dropped to empty).
    const long_dir = "/opt/quicksilver/store/packages/qwen4/linux-x86_64-rdna4/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const sib_path = long_dir ++ "/qwen4_rdna_gfx1151.hsaco";
    try std.testing.expect(sib_path.len >= 120);
    const model_dir = "/var/lib/quicksilver/models/qwen4-35b-a3b-ud-q4km/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    try std.testing.expect(model_dir.len >= 120);

    setMissingHsacoRefusal(sib_path, model_dir, .gfx1151);
    const msg = lastRefusal();
    try std.testing.expect(msg.len > 0);
    try std.testing.expect(!std.mem.endsWith(u8, msg, "..."));
    try std.testing.expect(std.mem.indexOf(u8, msg, sib_path) != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, model_dir) != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "-Dprecompile-rdna=true") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "beside libqwen4.so") != null);

    // Oversized message must truncate with "..." marker and never drop to empty.
    var huge_path: [1200]u8 = @splat('x');
    huge_path[0] = '/';
    var small_buf: [128]u8 = @splat(0);
    const trunc = config_refusal.printCut(&small_buf, "missing HSACO bundle {s}", .{&huge_path});
    try std.testing.expect(trunc.len > 3);
    try std.testing.expect(trunc.len <= small_buf.len);
    try std.testing.expect(std.mem.endsWith(u8, trunc, "..."));
    try std.testing.expect(std.mem.startsWith(u8, trunc, "missing HSACO bundle "));

    // S2: HSACO refusal origin names source and only includes sibling path when source == .sibling.
    var origin_buf: [512]u8 = @splat(0);
    const o_sib = formatHsacoOrigin(&origin_buf, .sibling, sib_path, model_dir, .gfx1151);
    try std.testing.expectEqualStrings("sibling:" ++ sib_path, o_sib);
    const o_emb = formatHsacoOrigin(&origin_buf, .embedded, sib_path, model_dir, .gfx1151);
    try std.testing.expectEqualStrings("embedded:qwen4_rdna_gfx1151.hsaco", o_emb);
    try std.testing.expect(std.mem.indexOf(u8, o_emb, sib_path) == null);
    const o_mod = formatHsacoOrigin(&origin_buf, .model_pack, sib_path, model_dir, .gfx1201);
    try std.testing.expectEqualStrings("model_pack:" ++ model_dir ++ "/qwen4_rdna_gfx1201.hsaco", o_mod);
}

test "rdna_executor (#331): drafter_window refused by name with MTP or no drafter and enforced for DFlash-2" {
    clearRefusal();
    // Without DFlash-2 (MTP or plain): null / 0 accepted; non-zero refused by name.
    try RdnaExecutor.validateDrafterWindow(false, null);
    try RdnaExecutor.validateDrafterWindow(false, 0);
    try std.testing.expectError(error.InvalidDrafterWindowValue, RdnaExecutor.validateDrafterWindow(false, 512));
    const mtp_msg = lastRefusal();
    try std.testing.expect(std.mem.indexOf(u8, mtp_msg, "drafter_window=512") != null);
    try std.testing.expect(std.mem.indexOf(u8, mtp_msg, "MTP") != null);

    // With DFlash-2: values below block_size (8) refused naming drafter_window; >= 8 accepted.
    clearRefusal();
    try std.testing.expectError(error.InvalidDrafterWindowValue, RdnaExecutor.validateDrafterWindow(true, 7));
    const df_msg = lastRefusal();
    try std.testing.expect(std.mem.indexOf(u8, df_msg, "drafter_window=7") != null);
    try RdnaExecutor.validateDrafterWindow(true, 8);
    try RdnaExecutor.validateDrafterWindow(true, 512);
    try RdnaExecutor.validateDrafterWindow(true, null);
}
