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

const config = @import("config.zig");
const route = @import("route.zig");
const gguf = @import("shared/gguf_weights.zig");
const rdna_plan = @import("routes/rdna/plan.zig");

pub const MAX_PREFILL_CHUNK: u32 = 512;
pub const MAX_DECODE_BATCH: u32 = 8; // verify chain capacity (`k_delta128_b8_fast`)
pub const MAX_CB_DECODE_SLOTS: u32 = 4; // independent continuous-batching slots (`k_delta128_cb` `s_slot[4]`)
pub const MAX_DFLASH2_DRAFT: u32 = 7;
pub const QSA_POOL_STRIDE: u32 = 4;
pub const QSA_KEEP_BLOCKS: u32 = 512;
pub const QSA_SPLIT_CHUNKS: u32 = 33;
pub const GDN_V_HEADS: u32 = 32;
pub const GDN_HEAD_DIM: u32 = 128;
pub const GDN_CONV_HISTORY: u32 = 3;
pub const GDN_CONV_CHANNELS: u32 = 8192;
pub const GDN_QKVZ_ROW_ELEMS: u32 = 12288; // [8192 QKV | 4096 Z]
pub const GDN_QKVZ_ROW_BYTES: u64 = GDN_QKVZ_ROW_ELEMS * @sizeOf(f32); // 49,152 B
pub const GDN_Z_OFFSET_BYTES: u64 = GDN_CONV_CHANNELS * @sizeOf(f32); // 32,768 B
pub const PLE_CONV_HISTORY: u32 = 9;
pub const PLE_CONV_MAX_B: u32 = 8; // `qs_fusion_ple_conv_add_f32` hard contract `1 <= B <= 8`
pub const MOE_EXPERTS: u32 = 256;
pub const MOE_TOPK: u32 = 8;
pub const EINFO_BYTES: u64 = 65_536;
/// Exact `einfo` sub-region offsets read by `pf_gemm_moe_{gu,dn}_*_c512` (`E3`).
pub const EINFO_TILE_COUNTS_OFF: u64 = 0x800; // `tile_counts[0]` at +0x800, `tile_counts[1]` at +0x804
pub const EINFO_TILES_16_OFF: u64 = 0x1000;
pub const EINFO_TILES_32_OFF: u64 = 0x3000;
/// Exact interleaved QSA indexer row layout (`ldy_elems = 640`, `2560 B/row`; `E6`).
pub const INDEXER_ROW_ELEMS: u32 = 640;
pub const INDEXER_K_BYTE_OFF: u64 = 512 * @sizeOf(f32); // +2048 B inside each [640] row
pub const Q8_1_BLOCK_ELEMS: u32 = 32;
pub const Q8_1_BLOCK_BYTES: u32 = 40;
pub const DFLASH2_WINDOW: u32 = 2048;
pub const DFLASH2_KV_HEADS: u32 = 2;
pub const DFLASH2_HEAD_DIM: u32 = 128;
pub const DFLASH2_TAPS: u32 = 5;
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

pub const RdnaExecutorError = qs.Error || gguf.ParseError || error{
    RdnaHsaUnavailable,
    UnsupportedTargetChip,
    InvalidRoute,
    InvalidSlot,
    InvalidTokenCount,
    BatchTooLarge,
    RewindOutOfVerifyWindow,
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
const Conv4SiluParams = extern struct {
    B: u32,
    channels: u32,
    write_checkpoints: u32,
    in_row_stride: u32 = 0,
    out_row_stride: u32 = 0,
    _p0: u32 = 0,
    _p1: u32 = 0,
    _p2: u32 = 0,
};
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
    const one_ple_state = @as(u64, PLE_CONV_HISTORY) * (4 * hidden) * @sizeOf(f32);
    const per_slot_ple = alignUp(n_ple * one_ple_state, 4096);
    const per_slot_ple_ckpt = alignUp(n_ple * (1 + MAX_DECODE_BATCH) * one_ple_state, 4096);
    const per_slot_df = alignUp(5 * 2 * DFLASH2_WINDOW * DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM * @sizeOf(f32) +
        MAX_DECODE_BATCH * DFLASH2_TAPS * hidden * @sizeOf(f32), 4096);

    const per_slot_total = per_slot_kv + per_slot_qsa_ik + per_slot_qsa_idx +
        per_slot_gdn_state + per_slot_gdn_ckpt + per_slot_conv + per_slot_conv_ckpt +
        per_slot_ple + per_slot_ple_ckpt + per_slot_df;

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
    const qkv_conv_off = cur;
    cur = alignUp(cur + padded_chunk * GDN_CONV_CHANNELS * @sizeOf(f32), 4096);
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
    const qsa_scores_stride = alignUp(n_blocks + 64, 64);
    const qsa_scores_off = cur;
    cur = alignUp(cur + padded_chunk * qsa_scores_stride * @sizeOf(f32), 4096);
    const qsa_topk_off = cur;
    cur = alignUp(cur + padded_chunk * 1024 * @sizeOf(u32), 4096);
    const qsa_part_o_off = cur;
    cur = alignUp(cur + padded_chunk * 16 * QSA_SPLIT_CHUNKS * head_dim * @sizeOf(f32), 4096);
    const qsa_part_ml_off = cur;
    cur = alignUp(cur + padded_chunk * 16 * QSA_SPLIT_CHUNKS * 2 * @sizeOf(f32), 4096);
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
/// GGUF tensor types via `routes/rdna/plan.zig::resolveRoleKernel` (`E11`).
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
    pf_gdn_ba: [:0]const u8,
    pf_moe_gu: [:0]const u8,
    pf_moe_dn: [:0]const u8,
    dec_in_proj: [:0]const u8,
    dec_core: [:0]const u8,
    dec_out_proj: [:0]const u8,
    dec_gdn_ba: [:0]const u8,
    dec_moe_gu: [:0]const u8,
    dec_moe_dn: [:0]const u8,
};

fn resolveRoleChecked(role: rdna_plan.TensorRole, gt: gguf.GgmlType) RdnaExecutorError!rdna_plan.RoleKernelPair {
    const wf = gt.toRdnaWeightFormat() orelse return error.UnsupportedGgmlType;
    return rdna_plan.resolveRoleKernel(role, wf) orelse error.UnsupportedGgmlType;
}

pub fn resolveLayerKernels(
    cfg: config.Config,
    arch: RdnaArch,
    layer_idx: u32,
    sub_idx: u32,
    in_proj_type: gguf.GgmlType,
    out_proj_type: gguf.GgmlType,
    gdn_ba_type: gguf.GgmlType,
    moe_gu_type: gguf.GgmlType,
    moe_dn_type: gguf.GgmlType,
) RdnaExecutorError!LayerKernelBinding {
    const is_full = cfg.isFullAttnLayer(layer_idx);
    const is_ple = cfg.isPleLayer(layer_idx);

    const in_pair = try resolveRoleChecked(if (is_full) .qsa_q else .gdn_in, in_proj_type);
    const out_pair = try resolveRoleChecked(if (is_full) .qsa_out else .gdn_out, out_proj_type);
    const ba_pair = if (is_full)
        rdna_plan.RoleKernelPair{ .prefill = "pf_gemm_gdn_ba_c512", .decode = "k_gemv_q8_b8_fast" }
    else
        try resolveRoleChecked(.gdn_ba, gdn_ba_type);
    const gu_pair = try resolveRoleChecked(.moe_gu, moe_gu_type);
    const dn_pair = try resolveRoleChecked(.moe_dn, moe_dn_type);

    return .{
        .layer_idx = layer_idx,
        .is_full_attn = is_full,
        .is_ple = is_ple,
        .sub_idx = sub_idx,
        .ple_idx = if (is_ple) layer_idx else 0,
        .pf_in_proj = in_pair.prefill,
        .pf_core = if (is_full)
            (if (arch.usesSinglePassQsaPrefill()) "k_qsa_attn_pf" else "k_qsa_attn")
        else
            "pf_gdn_scan",
        .pf_core_epilogue = if (is_full and !arch.usesSinglePassQsaPrefill()) "k_qsa_combine" else null,
        .pf_out_proj = out_pair.prefill,
        .pf_gdn_ba = ba_pair.prefill,
        .pf_moe_gu = gu_pair.prefill,
        .pf_moe_dn = dn_pair.prefill,
        .dec_in_proj = in_pair.decode,
        .dec_core = if (is_full) "k_qsa_attn" else "k_delta128_cb",
        .dec_out_proj = out_pair.decode,
        .dec_gdn_ba = ba_pair.decode,
        .dec_moe_gu = gu_pair.decode,
        .dec_moe_dn = dn_pair.decode,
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

    /// Exact safe upper-bound grid for `pf_gemm_moe_gu_*_c512`:
    /// `tgid_x & 7` selects 1 of 8 N-tiles (`64 cols x 8 = 512`), `tgid_x >> 3` indexes `tiles_32`
    /// (`einfo + 0x3000`, count at `einfo + 0x804`). Unused tail tiles early-exit on GPU with 0 host sync.
    pub fn pfMoeGuGrid(c: u32) u32 {
        const n_slots: u32 = c * MOE_TOPK;
        if (n_slots == 0) return 0;
        const max_tiles32: u32 = @min(n_slots, MOE_EXPERTS + (n_slots - 1) / 32);
        return max_tiles32 * 8;
    }

    /// Exact safe upper-bound grid for `pf_gemm_moe_dn_*_c512`:
    /// `tgid_x & 31` selects 1 of 32 N-tiles (`64 cols x 32 = 2048`), `tgid_x >> 5` indexes `tiles_16`
    /// (`einfo + 0x1000`, count at `einfo + 0x800`). Unused tail tiles early-exit on GPU with 0 host sync.
    pub fn pfMoeDnGrid(c: u32) u32 {
        const n_slots: u32 = c * MOE_TOPK;
        if (n_slots == 0) return 0;
        const max_tiles16: u32 = @min(n_slots, MOE_EXPERTS + (n_slots - 1) / 16);
        return max_tiles16 * 32;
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
            const in_name = std.fmt.bufPrint(&name_buf, "blk.{d}.{s}", .{ l, if (is_full) "attn_q.weight" else "attn_qkv_gate.weight" }) catch return error.TensorAddressMissing;
            const in_t = (idx.get(in_name) orelse return error.MissingRequiredTensor).ggml_type;
            const out_name = std.fmt.bufPrint(&name_buf, "blk.{d}.{s}", .{ l, if (is_full) "attn_output.weight" else "ssm_out.weight" }) catch return error.TensorAddressMissing;
            const out_t = (idx.get(out_name) orelse return error.MissingRequiredTensor).ggml_type;
            const ba_t: gguf.GgmlType = if (is_full) .q8_0 else blk: {
                const ba_name = std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_beta_alpha.weight", .{l}) catch return error.TensorAddressMissing;
                break :blk (idx.get(ba_name) orelse return error.MissingRequiredTensor).ggml_type;
            };
            const gu_t: gguf.GgmlType = if (cfg.isMoe()) blk: {
                const gu_name = std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate_exps.weight", .{l}) catch return error.TensorAddressMissing;
                break :blk (idx.get(gu_name) orelse return error.MissingRequiredTensor).ggml_type;
            } else .q4_k;
            const dn_t: gguf.GgmlType = if (cfg.isMoe()) blk: {
                const dn_name = std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down_exps.weight", .{l}) catch return error.TensorAddressMissing;
                break :blk (idx.get(dn_name) orelse return error.MissingRequiredTensor).ggml_type;
            } else .q5_k;
            bindings[l] = try resolveLayerKernels(cfg, arch, @intCast(l), sub, in_t, out_t, ba_t, gu_t, dn_t);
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
                @intCast(self.mem_plan.scratch_ple_emb_off),
                std.mem.sliceAsBytes(self.emb_stage_buf[0..total]),
            );
        }
    }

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
                try finishDispatch(&enc, try self.pipeline("pf_gemm_hc_dn_c512"), PrefillLaunchSpec.hc_dn_grid, PrefillLaunchSpec.gemm_wg, dispatches);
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
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_hc_up_c512"), PrefillLaunchSpec.hc_up_grid, PrefillLaunchSpec.gemm_wg, dispatches);
                    }
                } else {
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

        {
            var enc = try cb.beginCompute();
            const out_ent = self.gguf_index.get("output.weight") orelse return error.TensorAddressMissing;
            const lm_pair = try resolveRoleChecked(.lm_head, out_ent.ggml_type);
            const y_vocab_stride: u32 = vocab * 4;
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_lmhead_off), 0);
            try enc.setBuffer(w_buf, try self.tensorOff("output.weight", .{}), 1);
            try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 2);
            try enc.setValue(u32, &vocab, 3);
            try enc.setValue(u32, &h, 4);
            try enc.setValue(u32, &y_vocab_stride, 5);
            try enc.setValue(u32, &x_stride, 6);
            try finishDispatch(&enc, try self.pipeline(lm_pair.decode), vocab, 64, dispatches);
        }
    }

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

    pub fn resetSlot(self: *RdnaExecutor, slot: u32) void {
        if (slot < self.slots.len) {
            const sl = &self.slots[slot];
            sl.pos = 0;
            sl.active = false;
            sl.verify_base_pos = 0;
            sl.verify_len = 0;
            self.zeroStateRegion(sl.gdn_state_base_offset, self.mem_plan.per_slot_gdn_state_bytes) catch {};
            self.zeroStateRegion(sl.conv_state_base_offset, self.mem_plan.per_slot_conv_bytes) catch {};
            self.zeroStateRegion(sl.ple_state_base_offset, self.mem_plan.per_slot_ple_bytes) catch {};
        }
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

    pub fn prefill(
        self: *RdnaExecutor,
        slot: u32,
        tokens: []const u32,
        pos_offset: u32,
        is_last_chunk: bool,
    ) RdnaExecutorError![]const f32 {
        try self.runChunkedForward(slot, tokens, pos_offset, is_last_chunk, false, 0);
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
        const sl = self.slots[slot];
        const mp = self.mem_plan;
        const w_buf = self.weights_arena.buf.raw;
        const st_buf = self.state_arena.buf.raw;
        const sc_buf = self.scratch_arena.buf.raw;
        const h = self.cfg.hidden_size;
        const ple_channels: u32 = 4 * h;
        const one_gdn_state: usize = @intCast(@as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32));
        const one_conv_state: usize = @intCast(@as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32));
        const one_ple_state: usize = @intCast(@as(u64, PLE_CONV_HISTORY) * ple_channels * @sizeOf(f32));
        const one_kv_layer: usize = @intCast(2 * @as(u64, self.context_window) * @as(u64, self.cfg.num_key_value_heads) * @as(u64, self.cfg.head_dim) * @sizeOf(f32));
        const one_qsa_ik: usize = @intCast(@as(u64, self.context_window) * 128 * @sizeOf(f32));
        const n_blocks_cap: u32 = (self.context_window + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
        const one_qsa_ip: usize = @intCast(@as(u64, n_blocks_cap) * 128 * @sizeOf(u16));
        const score_stride: u32 = @intCast(alignUp(n_blocks_cap + 64, 64));
        const gdn_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_gdn_state;
        const conv_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_conv_state;
        const ple_layer_ckpt_stride: usize = (1 + MAX_DECODE_BATCH) * one_ple_state;
        const idx_offs = DispatchGeometry.indexerOutputOffsets(mp);
        const tile_offs = DispatchGeometry.moeTileListOffsets(mp);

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
                // B1. QSA Q/K/V projection (`PfGemm3OutKernarg`, non-overlapping Q/K/V buffers `E4`, grid 1152 `E1`)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_q.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_qfull_off), 3);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_k.weight", .{l}), 4);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_k_off), 5);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_v.weight", .{l}), 6);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_v_off), 7);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_in_proj), PrefillLaunchSpec.qsa_in_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
                }

                // B2. Q/gate split + QK RMSNorm + partial NeoX RoPE (64) + KV cache store
                const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, lb.sub_idx) * one_kv_layer);
                {
                    var enc = try cb.beginCompute();
                    const p_qr: QsaQkRopeParams = .{ .B = c, .pos0 = pos_offset, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_q_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_gate_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_qfull_off), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_k_off), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_v_off), 4);
                    try enc.setBuffer(st_buf, kv_off, 5);
                    try enc.setBuffer(st_buf, kv_off + one_kv_layer / 2, 6);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_q_norm.weight", .{l}), 7);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_k_norm.weight", .{l}), 8);
                    try enc.setValue(QsaQkRopeParams, &p_qr, 9);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_qsa_qk_rope_f32"), c * 18, 256, &dispatches);
                }

                // B3. QSA Indexer GEMM (grid 160 `E1`, interleaved y1 = iqk_off + 2048 `E6`) + iprep + pool + score + top-512
                const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
                const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
                if (self.maybeTensorOff("blk.{d}.indexer.q_proj.weight", .{l})) |idx_q_w| {
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 0);
                        try enc.setValue(u32, &c, 1);
                        try enc.setBuffer(w_buf, idx_q_w, 2);
                        try enc.setBuffer(sc_buf, @intCast(idx_offs.q_off), 3);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.indexer.k_proj.weight", .{l}), 4);
                        try enc.setBuffer(sc_buf, @intCast(idx_offs.k_off), 5);
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_bf16_indexer_c512"), PrefillLaunchSpec.indexer_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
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

                // B6. QSA out-projection (`pf_gemm_out_c512`, grid 256 `E1`)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_output.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 3);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_out_proj), PrefillLaunchSpec.out_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
                }
            } else {
                // B1. GDN in-projection (QKVZ `[c][12288]`, grid 1536 `E1`)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_qkv_gate.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 3);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_in_proj), PrefillLaunchSpec.gdn_in_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
                }

                // B2. GDN causal conv1d (k=4, hist=3) + SiLU in ONE dispatch over strided `[c][12288]` QKVZ -> packed `[c][8192]` (`E5`, `A2`)
                const conv_off: usize = @intCast(sl.conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
                const conv_ck1_off: usize = @intCast(sl.conv_ckpt_base_offset + @as(u64, lb.sub_idx) * conv_layer_ckpt_stride + one_conv_state);
                const conv_w_off = try self.tensorOff("blk.{d}.ssm_conv1d.weight", .{l});
                {
                    var enc = try cb.beginCompute();
                    const p_conv: Conv4SiluParams = .{
                        .B = c,
                        .channels = GDN_CONV_CHANNELS,
                        .write_checkpoints = if (is_verify) 1 else 0,
                        .in_row_stride = GDN_QKVZ_ROW_ELEMS,
                        .out_row_stride = GDN_CONV_CHANNELS,
                    };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 1);
                    try enc.setBuffer(st_buf, conv_off, 2);
                    try enc.setBuffer(w_buf, conv_w_off, 3);
                    try enc.setBuffer(st_buf, if (is_verify) conv_ck1_off else conv_off, 4);
                    try enc.setValue(Conv4SiluParams, &p_conv, 5);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_conv4_silu_f32"), GDN_CONV_CHANNELS / 256, 256, &dispatches);
                }

                // B2b. GDN beta/alpha (`pf_gemm_gdn_ba_c512`, Q8_0, grid 16)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_beta_alpha.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 3);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_gdn_ba), PrefillLaunchSpec.gdn_ba_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
                }

                // B3. GDN recurrence (`k_delta128_b8_fast` with per-token checkpoints during verify, `pf_gdn_scan` during prefill)
                const gdn_st_off: usize = @intCast(sl.gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
                const gdn_z = DispatchGeometry.gdnTokenOffsets(mp, 0);
                if (is_verify) {
                    var enc = try cb.beginCompute();
                    const ck_base: usize = @intCast(sl.gdn_ckpt_base_offset + @as(u64, lb.sub_idx) * gdn_layer_ckpt_stride);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(gdn_z.z_base), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 3);
                    try enc.setBuffer(st_buf, gdn_st_off, 4);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_dt.bias", .{l}), 5);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_a", .{l}), 6);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 7);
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
                    try enc.setBuffer(sc_buf, @intCast(gdn_z.z_base), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 3);
                    try enc.setBuffer(st_buf, gdn_st_off, 4);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_dt.bias", .{l}), 5);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_a", .{l}), 6);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 7);
                    try enc.setValue(u32, &c, 8);
                    try finishDispatch(&enc, try self.pipeline("pf_gdn_scan"), 64, 64, &dispatches);
                }

                // B4. GDN output RMSNorm * sigmoid(z) -> Q8_1 reading `z` from `qkv_off + 32768` at stride `12288` (`E5`)
                {
                    var enc = try cb.beginCompute();
                    const p_ng: GdnNormGateQ8Params = .{
                        .B = c,
                        .v_heads = GDN_V_HEADS,
                        .out_row_stride_elems = GDN_CONV_CHANNELS,
                        .out_offset_elems = 4096,
                        .z_row_stride_elems = gdn_z.z_stride_elems,
                        .out_q8_row_stride_bytes = (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES,
                        .eps = RMS_EPS_QWEN4,
                    };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(gdn_z.z_base), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 3);
                    try enc.setValue(GdnNormGateQ8Params, &p_ng, 4);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_gdn_norm_gate_q8_f32"), c * GDN_V_HEADS, 32, &dispatches);
                }

                // B5. GDN out-projection (`pf_gemm_out_c512`, grid 256 `E1`)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_out.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 3);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_out_proj), PrefillLaunchSpec.out_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
                }
            }

            // C. Optional PLE (2-output `pf_gemm_bf16_ple_c512` grid 2560 `E1`, micro-chunked `<=8` / checkpointed `E7`)
            if (lb.is_ple and self.gguf_index.has_ple_table) {
                if (self.maybeTensorOff("blk.{d}.ple_key.weight", .{l})) |ple_k_w| {
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_emb_off), 0);
                        try enc.setValue(u32, &c, 1);
                        try enc.setBuffer(w_buf, ple_k_w, 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_key_off), 3);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ple_value.weight", .{l}), 4);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_val_off), 5);
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_bf16_ple_c512"), PrefillLaunchSpec.ple_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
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
                        const ple_st_off: usize = @intCast(sl.ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                        const ple_ck1_off: usize = @intCast(sl.ple_ckpt_base_offset + @as(u64, lb.ple_idx) * ple_layer_ckpt_stride + one_ple_state);
                        const row_bytes: usize = @as(usize, ple_channels) * @sizeOf(f32);
                        if (is_verify) {
                            var enc = try cb.beginCompute();
                            const p_pc: PleConvAddParams = .{ .B = c, .channels = ple_channels, .write_checkpoints = 1 };
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off), 0);
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_gated_off), 1);
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 2);
                            try enc.setBuffer(st_buf, ple_st_off, 3);
                            try enc.setBuffer(w_buf, ple_cw, 4);
                            try enc.setBuffer(st_buf, ple_ck1_off, 5);
                            try enc.setValue(PleConvAddParams, &p_pc, 6);
                            try finishDispatch(&enc, try self.pipeline("qs_fusion_ple_conv_add_f32"), ple_channels / 256, 256, &dispatches);
                        } else {
                            // `qs_fusion_ple_conv_add_f32` enforces `1 <= B <= 8`; tile prefill in <=8 micro-chunks (`E7`).
                            var t0: u32 = 0;
                            while (t0 < c) : (t0 += PLE_CONV_MAX_B) {
                                const sub_b: u32 = @min(PLE_CONV_MAX_B, c - t0);
                                const byte_shift: usize = @as(usize, t0) * row_bytes;
                                var enc = try cb.beginCompute();
                                const p_pc: PleConvAddParams = .{ .B = sub_b, .channels = ple_channels, .write_checkpoints = 0 };
                                try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off + byte_shift), 0);
                                try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_gated_off + byte_shift), 1);
                                try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off + byte_shift), 2);
                                try enc.setBuffer(st_buf, ple_st_off, 3);
                                try enc.setBuffer(w_buf, ple_cw, 4);
                                try enc.setBuffer(st_buf, ple_st_off, 5);
                                try enc.setValue(PleConvAddParams, &p_pc, 6);
                                try finishDispatch(&enc, try self.pipeline("qs_fusion_ple_conv_add_f32"), ple_channels / 256, 256, &dispatches);
                            }
                        }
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

                // E1. Router GEMM (grid 64 `E1`) + Softmax Top-8 + Grouped MoE CSR pack (tile lists inside `einfo` `E3`)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_gate_inp.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_logits_off), 3);
                    try finishDispatch(&enc, try self.pipeline("pf_gemm_bf16_router_c512"), PrefillLaunchSpec.router_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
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
                    try enc.setBuffer(sc_buf, @intCast(tile_offs.tile_counts), 6);
                    try enc.setBuffer(sc_buf, @intCast(tile_offs.tiles_16), 7);
                    try enc.setBuffer(sc_buf, @intCast(tile_offs.tiles_32), 8);
                    try enc.setValue(MoeGroupParams, &p_mg, 9);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_pf_gemm_moe_group_u32"), 1, 256, &dispatches);
                }

                // E2. Grouped MoE Gate+Up -> Down -> Combine (`wg_x = 256` `E2`)
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_gate_exps.weight", .{l}), 2);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_up_exps.weight", .{l}), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_h_q8_off), 4);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_einfo_off), 5);
                    try enc.setBuffer(sc_buf, slot_tok_off, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_moe_gu), DispatchGeometry.pfMoeGuGrid(c), 128, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_h_q8_off), 0);
                    try enc.setValue(u32, &c, 1);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_down_exps.weight", .{l}), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_ypair_off), 3);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_einfo_off), 4);
                    try enc.setBuffer(sc_buf, slot_w_off, 5);
                    try finishDispatch(&enc, try self.pipeline(lb.pf_moe_dn), DispatchGeometry.pfMoeDnGrid(c), 128, &dispatches);
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_block_out_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_moe_ypair_off), 1);
                    try enc.setBuffer(sc_buf, tok_slot_off, 2);
                    try finishDispatch(&enc, try self.pipeline("pf_gemm_moe_combine"), c, PrefillLaunchSpec.moe_combine_wg, &dispatches);
                }

                // E3. Shared Expert (gate+up grid 128 `E1` -> down grid 256 `E1` + scalar gate dot)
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
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_shexp_gu_c512"), PrefillLaunchSpec.shexp_gu_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_q8_off), 0);
                        try enc.setValue(u32, &c, 1);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ffn_down_shexp.weight", .{l}), 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_shexp_out_off), 3);
                        try finishDispatch(&enc, try self.pipeline("pf_gemm_shexp_dn_c512"), PrefillLaunchSpec.shexp_dn_grid, PrefillLaunchSpec.gemm_wg, &dispatches);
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
            .host_sync_drains = prior_host_drains,
            .rt_jit = 0,
            .dispatches = dispatches,
            .tokens_processed = c,
        };
    }

    /// Dispatches the COMPLETE 40-layer continuous-batching decode step (`1..4` independent slots
    /// matching `k_delta128_cb`) inside ONE Direct-ROCr HSA CB (`cmd_bufs == 1`, `host_sync_drains == 0`).
    /// Weight-bound GEMVs run batched across all `b` slots; every stateful per-slot op (QSA RoPE/KV,
    /// QSA indexer `iprep`/pool/score/topk, QSA attn/combine, GDN conv1d, PLE conv1d) runs per-slot
    /// with `B = 1` using each slot's own state and position (`E7`, `E8`, `E9`, `E10`).
    pub fn decodeStep(
        self: *RdnaExecutor,
        slot_ids: []const u32,
        tokens: []const u32,
    ) RdnaExecutorError!void {
        if (slot_ids.len == 0 or slot_ids.len != tokens.len) return error.InvalidTokenCount;
        if (slot_ids.len > MAX_CB_DECODE_SLOTS) return error.BatchTooLarge;
        for (slot_ids) |sid| {
            if (sid >= self.slots.len) return error.InvalidSlot;
            if (self.slots[sid].pos >= self.context_window) return error.InvalidTokenCount;
        }

        try self.uploadTokenEmbeddings(tokens);

        const b: u32 = @intCast(tokens.len);
        const mp = self.mem_plan;
        const w_buf = self.weights_arena.buf.raw;
        const st_buf = self.state_arena.buf.raw;
        const sc_buf = self.scratch_arena.buf.raw;
        const h = self.cfg.hidden_size;
        const ple_channels: u32 = 4 * h;
        const y_stride: u32 = h * 4;
        const x_stride: u32 = (h / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES;
        const exp_stride_zero: u32 = 0;
        const one_gdn_state: usize = @intCast(@as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32));
        const one_conv_state: usize = @intCast(@as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32));
        const one_ple_state: usize = @intCast(@as(u64, PLE_CONV_HISTORY) * ple_channels * @sizeOf(f32));
        const one_kv_layer: usize = @intCast(2 * @as(u64, self.context_window) * @as(u64, self.cfg.num_key_value_heads) * @as(u64, self.cfg.head_dim) * @sizeOf(f32));
        const one_qsa_ik: usize = @intCast(@as(u64, self.context_window) * 128 * @sizeOf(f32));
        const n_blocks_cap: u32 = (self.context_window + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
        const one_qsa_ip: usize = @intCast(@as(u64, n_blocks_cap) * 128 * @sizeOf(u16));
        const score_stride: u32 = @intCast(alignUp(n_blocks_cap + 64, 64));
        const idx_offs = DispatchGeometry.indexerOutputOffsets(mp);
        const one_tok: u32 = 1;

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
                // Batched Q/K/V GEMVs into non-overlapping scratch regions (`E4`)
                {
                    var enc = try cb.beginCompute();
                    const m_q: u32 = 8192;
                    const y_q_stride: u32 = m_q * 4;
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_qfull_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_q.weight", .{l}), 1);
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
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_k_off), 0);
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
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_v_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_v.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 2);
                    try enc.setValue(u32, &m_kv, 3);
                    try enc.setValue(u32, &h, 4);
                    try enc.setValue(u32, &y_kv_stride, 5);
                    try enc.setValue(u32, &x_stride, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_in_proj), m_kv, 64, &dispatches);
                }

                // Batched QSA Indexer Q/K BF16 GEMVs (`E9`) -> interleaved `[b][640]`
                const has_indexer = self.maybeTensorOff("blk.{d}.indexer.q_proj.weight", .{l}) != null;
                if (self.maybeTensorOff("blk.{d}.indexer.q_proj.weight", .{l})) |idx_q_w| {
                    {
                        var enc = try cb.beginCompute();
                        const p_iq: GemvBf16Params = .{ .B = b, .M = 512, .K = h, .y_stride_elems = INDEXER_ROW_ELEMS, .x_stride_elems = h };
                        try enc.setBuffer(sc_buf, @intCast(idx_offs.q_off), 0);
                        try enc.setBuffer(w_buf, idx_q_w, 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 2);
                        try enc.setValue(GemvBf16Params, &p_iq, 3);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_gemv_bf16_f32"), 512, 32, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        const p_ik: GemvBf16Params = .{ .B = b, .M = 128, .K = h, .y_stride_elems = INDEXER_ROW_ELEMS, .x_stride_elems = h };
                        try enc.setBuffer(sc_buf, @intCast(idx_offs.k_off), 0);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.indexer.k_proj.weight", .{l}), 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_off), 2);
                        try enc.setValue(GemvBf16Params, &p_ik, 3);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_gemv_bf16_f32"), 128, 32, &dispatches);
                    }
                }

                // Per-slot isolated stateful QSA RoPE/KV, indexer iprep/pool/score/topk, attn & combine (`E8`, `E9`)
                const qn_w = try self.tensorOff("blk.{d}.attn_q_norm.weight", .{l});
                const kn_w = try self.tensorOff("blk.{d}.attn_k_norm.weight", .{l});
                const iqn_w = if (has_indexer) try self.tensorOff("blk.{d}.indexer.q_norm.weight", .{l}) else 0;
                const ikn_w = if (has_indexer) try self.tensorOff("blk.{d}.indexer.k_norm.weight", .{l}) else 0;
                const scale: f32 = QSA_ATTN_SCALE;

                for (slot_ids, 0..) |sid, si| {
                    const sl = self.slots[sid];
                    const kv_off: usize = @intCast(sl.kv_base_offset + @as(u64, lb.sub_idx) * one_kv_layer);
                    const q_row_off: usize = @intCast(mp.scratch_qsa_q_off + @as(u64, si) * 4096 * @sizeOf(f32));
                    const g_row_off: usize = @intCast(mp.scratch_qsa_gate_off + @as(u64, si) * 4096 * @sizeOf(f32));
                    const qf_row_off: usize = @intCast(mp.scratch_qsa_qfull_off + @as(u64, si) * 8192 * @sizeOf(f32));
                    const k_row_off: usize = @intCast(mp.scratch_qsa_k_off + @as(u64, si) * 512 * @sizeOf(f32));
                    const v_row_off: usize = @intCast(mp.scratch_qsa_v_off + @as(u64, si) * 512 * @sizeOf(f32));
                    const out_row_off: usize = @intCast(mp.scratch_qkv_conv_off + @as(u64, si) * 4096 * @sizeOf(f32));
                    const topk_row_off: usize = @intCast(mp.scratch_qsa_topk_off + @as(u64, si) * 1024 * @sizeOf(u32));

                    {
                        var enc = try cb.beginCompute();
                        const p_qr: QsaQkRopeParams = .{ .B = 1, .pos0 = sl.pos, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                        try enc.setBuffer(sc_buf, q_row_off, 0);
                        try enc.setBuffer(sc_buf, g_row_off, 1);
                        try enc.setBuffer(sc_buf, qf_row_off, 2);
                        try enc.setBuffer(sc_buf, k_row_off, 3);
                        try enc.setBuffer(sc_buf, v_row_off, 4);
                        try enc.setBuffer(st_buf, kv_off, 5);
                        try enc.setBuffer(st_buf, kv_off + one_kv_layer / 2, 6);
                        try enc.setBuffer(w_buf, qn_w, 7);
                        try enc.setBuffer(w_buf, kn_w, 8);
                        try enc.setValue(QsaQkRopeParams, &p_qr, 9);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_qsa_qk_rope_f32"), 18, 256, &dispatches);
                    }

                    if (has_indexer) {
                        const ik_off: usize = @intCast(sl.qsa_ik_base_offset + @as(u64, lb.sub_idx) * one_qsa_ik);
                        const ip_off: usize = @intCast(sl.qsa_idx_base_offset + @as(u64, lb.sub_idx) * one_qsa_ip);
                        const iqk_row_off: usize = @intCast(mp.scratch_qsa_iqk_off + @as(u64, si) * idx_offs.row_bytes);
                        const iq_row_off: usize = @intCast(mp.scratch_qsa_iq_off + @as(u64, si) * 512 * @sizeOf(f32));
                        const sc_row_off: usize = @intCast(mp.scratch_qsa_scores_off + @as(u64, si) * score_stride * @sizeOf(f32));

                        {
                            var enc = try cb.beginCompute();
                            const p_ip: QsaIprepParams = .{ .B = 1, .pos0 = sl.pos, .rope_theta = ROPE_THETA_QWEN4, .eps = RMS_EPS_QWEN4 };
                            try enc.setBuffer(sc_buf, iqk_row_off, 0);
                            try enc.setBuffer(sc_buf, iq_row_off, 1);
                            try enc.setBuffer(st_buf, ik_off, 2);
                            try enc.setBuffer(w_buf, iqn_w, 3);
                            try enc.setBuffer(w_buf, ikn_w, 4);
                            try enc.setValue(QsaIprepParams, &p_ip, 5);
                            try finishDispatch(&enc, try self.pipeline("qs_fusion_qsa_iprep_f32"), 5, 128, &dispatches);
                        }

                        if ((sl.pos + 1) % QSA_POOL_STRIDE == 0) {
                            var enc = try cb.beginCompute();
                            const blk_idx = sl.pos / QSA_POOL_STRIDE;
                            const p_pl: QsaPoolF16Params = .{ .first_block = blk_idx, .n_blocks = 1 };
                            try enc.setBuffer(st_buf, ip_off, 0);
                            try enc.setBuffer(st_buf, ik_off, 1);
                            try enc.setValue(QsaPoolF16Params, &p_pl, 2);
                            try finishDispatch(&enc, try self.pipeline("qs_fusion_qsa_pool_f16"), 1, 128, &dispatches);
                        }

                        const nv_max = (sl.pos + 1) / QSA_POOL_STRIDE;
                        if (nv_max > QSA_KEEP_BLOCKS) {
                            {
                                var enc = try cb.beginCompute();
                                try enc.setBuffer(sc_buf, iq_row_off, 0);
                                try enc.setBuffer(st_buf, ip_off, 1);
                                try enc.setBuffer(sc_buf, sc_row_off, 2);
                                try enc.setValue(u32, &sl.pos, 3);
                                try enc.setValue(u32, &one_tok, 4);
                                try enc.setValue(u32, &score_stride, 5);
                                try enc.setValue(u32, &nv_max, 6);
                                try finishDispatch(&enc, try self.pipeline("k_qsa_score"), (nv_max + 127) / 128, 128, &dispatches);
                            }
                            {
                                var enc = try cb.beginCompute();
                                try enc.setBuffer(sc_buf, sc_row_off, 0);
                                try enc.setBuffer(sc_buf, topk_row_off, 1);
                                try enc.setValue(u32, &sl.pos, 2);
                                try enc.setValue(u32, &one_tok, 3);
                                try enc.setValue(u32, &score_stride, 4);
                                try enc.setValue(u32, &nv_max, 5);
                                try finishDispatch(&enc, try self.pipeline("k_qsa_topk"), 1, 1024, &dispatches);
                            }
                        }
                    }

                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, q_row_off, 0);
                        try enc.setBuffer(st_buf, kv_off, 1);
                        try enc.setBuffer(st_buf, kv_off + one_kv_layer / 2, 2);
                        try enc.setBuffer(sc_buf, topk_row_off, 3);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_o_off), 4);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_ml_off), 5);
                        try enc.setValue(u32, &sl.pos, 6);
                        try enc.setValue(u32, &one_tok, 7);
                        try enc.setValue(f32, &scale, 8);
                        try finishDispatch(&enc, try self.pipeline("k_qsa_attn"), 2 * QSA_SPLIT_CHUNKS, 256, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        try enc.setBuffer(sc_buf, out_row_off, 0);
                        try enc.setBuffer(sc_buf, g_row_off, 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_o_off), 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_qsa_part_ml_off), 3);
                        try enc.setValue(u32, &sl.pos, 4);
                        try enc.setValue(u32, &one_tok, 5);
                        try finishDispatch(&enc, try self.pipeline("k_qsa_combine"), 16, 32, &dispatches);
                    }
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
                // Batched GDN in-proj QKVZ `[b][12288]`
                {
                    var enc = try cb.beginCompute();
                    const m_qkvz: u32 = GDN_QKVZ_ROW_ELEMS;
                    const y_qkvz_s: u32 = @intCast(GDN_QKVZ_ROW_BYTES);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.attn_qkv_gate.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 2);
                    try enc.setValue(u32, &m_qkvz, 3);
                    try enc.setValue(u32, &h, 4);
                    try enc.setValue(u32, &y_qkvz_s, 5);
                    try enc.setValue(u32, &x_stride, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_in_proj), m_qkvz, 64, &dispatches);
                }

                // Per-slot isolated conv1d (`B = 1` per slot `si`, strided `[b][12288]` -> packed `[b][8192]`; `E5`, `E8`)
                const conv_w_off = try self.tensorOff("blk.{d}.ssm_conv1d.weight", .{l});
                for (slot_ids, 0..) |sid, si| {
                    var enc = try cb.beginCompute();
                    const tok_offs = DispatchGeometry.gdnTokenOffsets(mp, @intCast(si));
                    const conv_off: usize = @intCast(self.slots[sid].conv_state_base_offset + @as(u64, lb.sub_idx) * one_conv_state);
                    const p_conv: Conv4SiluParams = .{
                        .B = 1,
                        .channels = GDN_CONV_CHANNELS,
                        .write_checkpoints = 0,
                        .in_row_stride = GDN_QKVZ_ROW_ELEMS,
                        .out_row_stride = GDN_CONV_CHANNELS,
                    };
                    try enc.setBuffer(sc_buf, @intCast(tok_offs.qkv_conv_out), 0);
                    try enc.setBuffer(sc_buf, @intCast(tok_offs.qkv_in), 1);
                    try enc.setBuffer(st_buf, conv_off, 2);
                    try enc.setBuffer(w_buf, conv_w_off, 3);
                    try enc.setBuffer(st_buf, conv_off, 4);
                    try enc.setValue(Conv4SiluParams, &p_conv, 5);
                    try finishDispatch(&enc, try self.pipeline("qs_fusion_conv4_silu_f32"), GDN_CONV_CHANNELS / 256, 256, &dispatches);
                }

                // Batched GDN beta/alpha (`Q8_0`, `k_gemv_q8_b8_fast` matching `pf_gemm_gdn_ba_c512`; `E10`)
                {
                    var enc = try cb.beginCompute();
                    const m_ba: u32 = 64;
                    const y_ba_s: u32 = m_ba * 4;
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_beta_alpha.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_cur_q8_off), 2);
                    try enc.setValue(u32, &m_ba, 3);
                    try enc.setValue(u32, &h, 4);
                    try enc.setValue(u32, &y_ba_s, 5);
                    try enc.setValue(u32, &x_stride, 6);
                    try finishDispatch(&enc, try self.pipeline(lb.dec_gdn_ba), m_ba, 64, &dispatches);
                }

                // Multi-slot continuous-batching GDN step (`k_delta128_cb`, `1..4` slots)
                const gdn_z = DispatchGeometry.gdnTokenOffsets(mp, 0);
                {
                    var enc = try cb.beginCompute();
                    const s0_off: usize = @intCast(self.slots[slot_ids[0]].gdn_state_base_offset + @as(u64, lb.sub_idx) * one_gdn_state);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_mix_q8_off), 0);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 1);
                    try enc.setBuffer(sc_buf, @intCast(gdn_z.z_base), 2);
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_ba_off), 3);
                    try enc.setBuffer(st_buf, s0_off, 4);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_dt.bias", .{l}), 5);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_a", .{l}), 6);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 7);
                    for (0..MAX_CB_DECODE_SLOTS) |si| {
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
                        .z_row_stride_elems = gdn_z.z_stride_elems,
                        .out_q8_row_stride_bytes = (4096 / Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES,
                        .eps = RMS_EPS_QWEN4,
                    };
                    try enc.setBuffer(sc_buf, @intCast(mp.scratch_qkv_conv_off), 0);
                    try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ssm_norm.weight", .{l}), 1);
                    try enc.setBuffer(sc_buf, @intCast(gdn_z.z_base), 2);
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

            // Optional PLE step in decode (`E7`, per-slot isolated `ple_conv_add` `E8`)
            if (lb.is_ple and self.gguf_index.has_ple_table) {
                if (self.maybeTensorOff("blk.{d}.ple_key.weight", .{l})) |ple_k_w| {
                    {
                        var enc = try cb.beginCompute();
                        const p_pk: GemvBf16Params = .{ .B = b, .M = ple_channels, .K = h, .y_stride_elems = ple_channels, .x_stride_elems = h };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_key_off), 0);
                        try enc.setBuffer(w_buf, ple_k_w, 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_emb_off), 2);
                        try enc.setValue(GemvBf16Params, &p_pk, 3);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_gemv_bf16_f32"), ple_channels, 32, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        const p_pv: GemvBf16Params = .{ .B = b, .M = h, .K = h, .y_stride_elems = h, .x_stride_elems = h };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_val_off), 0);
                        try enc.setBuffer(w_buf, try self.tensorOff("blk.{d}.ple_value.weight", .{l}), 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_emb_off), 2);
                        try enc.setValue(GemvBf16Params, &p_pv, 3);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_gemv_bf16_f32"), h, 32, &dispatches);
                    }
                    {
                        var enc = try cb.beginCompute();
                        const p_pg: PleGateParams = .{ .B = b, .dim = h };
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_gated_off), 0);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_key_off), 1);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off), 2);
                        try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_val_off), 3);
                        try enc.setValue(PleGateParams, &p_pg, 4);
                        try finishDispatch(&enc, try self.pipeline("qs_fusion_ple_gate_f32"), b * 4, 256, &dispatches);
                    }
                    if (self.maybeTensorOff("blk.{d}.ple_conv1d.weight", .{l})) |ple_cw| {
                        const row_bytes: usize = @as(usize, ple_channels) * @sizeOf(f32);
                        for (slot_ids, 0..) |sid, si| {
                            var enc = try cb.beginCompute();
                            const ple_st_off: usize = @intCast(self.slots[sid].ple_state_base_offset + @as(u64, lb.ple_idx) * one_ple_state);
                            const shift: usize = si * row_bytes;
                            const p_pc: PleConvAddParams = .{ .B = 1, .channels = ple_channels, .write_checkpoints = 0 };
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_hc_off + shift), 0);
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_ple_gated_off + shift), 1);
                            try enc.setBuffer(sc_buf, @intCast(mp.scratch_xn_off + shift), 2);
                            try enc.setBuffer(st_buf, ple_st_off, 3);
                            try enc.setBuffer(w_buf, ple_cw, 4);
                            try enc.setBuffer(st_buf, ple_st_off, 5);
                            try enc.setValue(PleConvAddParams, &p_pc, 6);
                            try finishDispatch(&enc, try self.pipeline("qs_fusion_ple_conv_add_f32"), ple_channels / 256, 256, &dispatches);
                        }
                    }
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
                        try finishDispatch(&enc, try self.pipeline("k_gemv_q4_0_b8_k512"), DispatchGeometry.decodeShexpDnGrid(h), 32, &dispatches);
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

test "rdna_executor: memory plan, complete 68-kernel closure, and fail-closed E1-E11 invariants" {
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

    // E1: Exact PREFILL_MATMUL_SPECS grid_wg values.
    try std.testing.expectEqual(@as(u32, 80), PrefillLaunchSpec.hc_dn_grid);
    try std.testing.expectEqual(@as(u32, 2048), PrefillLaunchSpec.hc_up_grid);
    try std.testing.expectEqual(@as(u32, 1152), PrefillLaunchSpec.qsa_in_grid);
    try std.testing.expectEqual(@as(u32, 160), PrefillLaunchSpec.indexer_grid);
    try std.testing.expectEqual(@as(u32, 256), PrefillLaunchSpec.out_grid);
    try std.testing.expectEqual(@as(u32, 1536), PrefillLaunchSpec.gdn_in_grid);
    try std.testing.expectEqual(@as(u32, 16), PrefillLaunchSpec.gdn_ba_grid);
    try std.testing.expectEqual(@as(u32, 2560), PrefillLaunchSpec.ple_grid);
    try std.testing.expectEqual(@as(u32, 64), PrefillLaunchSpec.router_grid);
    try std.testing.expectEqual(@as(u32, 128), PrefillLaunchSpec.shexp_gu_grid);
    try std.testing.expectEqual(@as(u32, 256), PrefillLaunchSpec.shexp_dn_grid);

    // E2: pf_gemm_moe_combine covers all 2048 hidden cols with 256 threads x 8 floats.
    try std.testing.expectEqual(@as(u32, 256), PrefillLaunchSpec.moe_combine_wg);

    // E3: MoE tile lists land at einfo+{0x800, 0x1000, 0x3000} inside the 64 KiB einfo buffer.
    const to = DispatchGeometry.moeTileListOffsets(plan);
    try std.testing.expectEqual(plan.scratch_moe_einfo_off + 0x800, to.tile_counts);
    try std.testing.expectEqual(plan.scratch_moe_einfo_off + 0x1000, to.tiles_16);
    try std.testing.expectEqual(plan.scratch_moe_einfo_off + 0x3000, to.tiles_32);
    try std.testing.expect(to.tiles_32 + 0x3000 < plan.scratch_moe_einfo_off + EINFO_BYTES);

    // E4: QSA Q/K/V scratch regions never overlap even for c = 512 tokens (red on 5df6b72 for c >= 2).
    const qsa3 = DispatchGeometry.qsaScratchRanges(plan, 3);
    try std.testing.expect(qsa3.q_end <= qsa3.k_start);
    try std.testing.expect(qsa3.k_end <= qsa3.v_start);
    const qsa512 = DispatchGeometry.qsaScratchRanges(plan, 512);
    try std.testing.expect(qsa512.q_end <= qsa512.k_start);
    try std.testing.expect(qsa512.k_end <= qsa512.v_start);

    // E5: GDN token offsets advance by 49,152 B (12288 floats) in QKVZ and 32,768 B in conv_out; Z sits at +32768 stride 12288.
    const g0 = DispatchGeometry.gdnTokenOffsets(plan, 0);
    const g1 = DispatchGeometry.gdnTokenOffsets(plan, 1);
    const g2 = DispatchGeometry.gdnTokenOffsets(plan, 2);
    try std.testing.expectEqual(@as(u64, 49_152), g1.qkv_in - g0.qkv_in);
    try std.testing.expectEqual(@as(u64, 32_768), g1.qkv_conv_out - g0.qkv_conv_out);
    try std.testing.expectEqual(plan.scratch_qkv_off + 32_768, g0.z_base);
    try std.testing.expectEqual(@as(u32, 12288), g2.z_stride_elems);

    // E6: Indexer K output offset is iqk_off + 2048 B inside [c][640] interleaved rows (red on 5df6b72 for c >= 2).
    const ix = DispatchGeometry.indexerOutputOffsets(plan);
    try std.testing.expectEqual(plan.scratch_qsa_iqk_off, ix.q_off);
    try std.testing.expectEqual(plan.scratch_qsa_iqk_off + 2048, ix.k_off);
    try std.testing.expectEqual(@as(u64, 2560), ix.row_bytes);

    // E7: PLE checkpoint allocation + <=8 micro-chunk count for c > 8 prefill.
    try std.testing.expectEqual(plan.per_slot_ple_bytes * (1 + MAX_DECODE_BATCH), plan.per_slot_ple_ckpt_bytes);
    try std.testing.expect(plan.scratch_ple_val_off > plan.scratch_ple_emb_off);
    try std.testing.expectEqual(@as(u32, 1), DispatchGeometry.pleChunkCount(3));
    try std.testing.expectEqual(@as(u32, 2), DispatchGeometry.pleChunkCount(12));
    try std.testing.expectEqual(@as(u32, 64), DispatchGeometry.pleChunkCount(512));

    // E8: Continuous-batching decode cap matches k_delta128_cb's 4 slot pointers.
    try std.testing.expectEqual(@as(u32, 4), MAX_CB_DECODE_SLOTS);

    // E10 & E11: Role-format kernel resolution enforces Q8_0 ssm_beta_alpha, separate in/out projections,
    // and fails closed on unsupported types (red on 5df6b72).
    const b11_gdn = try resolveLayerKernels(cfg, .gfx1151, 0, 0, .q4_0, .q4_0, .q8_0, .iq4_xs, .q5_k);
    try std.testing.expect(!b11_gdn.is_full_attn);
    try std.testing.expectEqualStrings("pf_gdn_scan", b11_gdn.pf_core);
    try std.testing.expectEqualStrings("k_delta128_cb", b11_gdn.dec_core);
    try std.testing.expectEqualStrings("pf_gemm_gdn_ba_c512", b11_gdn.pf_gdn_ba);
    try std.testing.expectEqualStrings("k_gemv_q8_b8_fast", b11_gdn.dec_gdn_ba);
    try std.testing.expectEqualStrings("pf_gemm_moe_gu_iq4xs_c512", b11_gdn.pf_moe_gu);
    try std.testing.expectEqualStrings("k_moe_gu_iq4xs_b8_sr_q8", b11_gdn.dec_moe_gu);
    try std.testing.expectEqualStrings("k_moe_dn_q5k_b8_pipe", b11_gdn.dec_moe_dn);

    const b12_full = try resolveLayerKernels(cfg, .gfx1201, 3, 0, .q4_0, .q4_0, .q8_0, .q5_k, .q6_k);
    try std.testing.expect(b12_full.is_full_attn);
    try std.testing.expectEqualStrings("k_qsa_attn_pf", b12_full.pf_core);
    try std.testing.expect(b12_full.pf_core_epilogue == null);
    try std.testing.expectEqualStrings("k_moe_gu_q5k_b8_sr_q8", b12_full.dec_moe_gu);
    try std.testing.expectEqualStrings("k_moe_dn_q6k_b8_pipe", b12_full.dec_moe_dn);

    // Opposite of static `layer_idx < 8` heuristic: layer 0 with Q5_K/Q6_K and layer 20 with IQ4_XS/Q5_K
    // prove bindings come strictly from per-tensor GGUF header types, never from layer-index guessing.
    const l0_q5k = try resolveLayerKernels(cfg, .gfx1151, 0, 0, .q4_0, .q4_0, .q8_0, .q5_k, .q6_k);
    try std.testing.expectEqualStrings("pf_gemm_moe_gu_q5k_c512", l0_q5k.pf_moe_gu);
    try std.testing.expectEqualStrings("pf_gemm_moe_dn_q6k_c512", l0_q5k.pf_moe_dn);
    const l20_iq4 = try resolveLayerKernels(cfg, .gfx1151, 20, 0, .q4_0, .q4_0, .q8_0, .iq4_xs, .q5_k);
    try std.testing.expectEqualStrings("pf_gemm_moe_gu_iq4xs_c512", l20_iq4.pf_moe_gu);
    try std.testing.expectEqualStrings("pf_gemm_moe_dn_q5k_c512", l20_iq4.pf_moe_dn);

    // Unsupported formats must fail closed (never silently fall back).
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 0, 0, .q4_0, .q4_0, .bf16, .iq4_xs, .q5_k));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 3, 0, .q5_k, .q4_0, .q8_0, .q4_k, .q5_k));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 3, 0, .q4_0, .q8_0, .q8_0, .q4_k, .q5_k));
    try std.testing.expectError(error.UnsupportedGgmlType, resolveLayerKernels(cfg, .gfx1151, 3, 0, .q4_0, .q4_0, .q8_0, .q6_k, .q5_k));

    try std.testing.expectEqual(plan.per_slot_gdn_state_bytes * (1 + MAX_DECODE_BATCH), plan.per_slot_gdn_ckpt_bytes);
    try std.testing.expectEqual(plan.per_slot_conv_bytes * (1 + MAX_DECODE_BATCH), plan.per_slot_conv_ckpt_bytes);
    const summary = try rdna_plan.validateAndSummarize(cfg, 32768, 0);
    try std.testing.expectEqual(route.ActiveRoute.rdna_gguf, summary.active_route);

    // Prefill c = 3 & c = 512 grouped MoE tile-grid bounds + decode k_gemv_q4_0_b8_k512 2-rows/wave grid.
    try std.testing.expectEqual(@as(u32, 24 * 8), DispatchGeometry.pfMoeGuGrid(3));
    try std.testing.expectEqual(@as(u32, 24 * 32), DispatchGeometry.pfMoeDnGrid(3));
    try std.testing.expectEqual(@as(u32, 383 * 8), DispatchGeometry.pfMoeGuGrid(512));
    try std.testing.expectEqual(@as(u32, 511 * 32), DispatchGeometry.pfMoeDnGrid(512));
    try std.testing.expectEqual(@as(u32, 1024), DispatchGeometry.decodeShexpDnGrid(2048));

    // N1: Fail-closed rewindSlot window enforcement (accepts 0, pos, and [verify_base, verify_base+verify_len); rejects outside).
    const sl_idle: SlotState = .{ .pos = 10, .active = true, .verify_base_pos = 0, .verify_len = 0 };
    try std.testing.expectEqual(@as(?u32, null), try DispatchGeometry.validateRewindTarget(sl_idle, 0));
    try std.testing.expectEqual(@as(?u32, null), try DispatchGeometry.validateRewindTarget(sl_idle, 10));
    try std.testing.expectError(error.RewindOutOfVerifyWindow, DispatchGeometry.validateRewindTarget(sl_idle, 7));
    try std.testing.expectError(error.InvalidTokenCount, DispatchGeometry.validateRewindTarget(sl_idle, 11));

    const sl_ver: SlotState = .{ .pos = 14, .active = true, .verify_base_pos = 10, .verify_len = 4 };
    try std.testing.expectEqual(@as(?u32, 0), try DispatchGeometry.validateRewindTarget(sl_ver, 10));
    try std.testing.expectEqual(@as(?u32, 3), try DispatchGeometry.validateRewindTarget(sl_ver, 13));
    try std.testing.expectError(error.RewindOutOfVerifyWindow, DispatchGeometry.validateRewindTarget(sl_ver, 9));
}

test "rdna_executor: CPU dispatch-plan simulation for prefill c=3 and multi-slot decode B=2 (grids, offsets, kernarg sizes)" {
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
    const mp = computeRdnaMemoryPlan(cfg, 32768, 512, 2);

    // Simulate prefill c = 3 across both a GDN layer (l=0) and a Full-Attention QSA layer (l=3).
    const c: u32 = 3;
    const gdn_lb = try resolveLayerKernels(cfg, .gfx1151, 0, 0, .q4_0, .q4_0, .q8_0, .iq4_xs, .q5_k);
    const qsa_lb = try resolveLayerKernels(cfg, .gfx1151, 3, 0, .q4_0, .q4_0, .q8_0, .q4_k, .q6_k);
    try std.testing.expectEqualStrings("pf_gemm_gdn_in_c512", gdn_lb.pf_in_proj);
    try std.testing.expectEqualStrings("pf_gemm_qsa_in_c512", qsa_lb.pf_in_proj);
    try std.testing.expectEqualStrings("k_qsa_combine", qsa_lb.pf_core_epilogue.?);

    // Verify every c=3 token has disjoint GDN QKVZ [3][12288] and conv_out [3][8192] slices, and Z sits at +32768 stride 12288.
    for (0..c) |ti| {
        const cur = DispatchGeometry.gdnTokenOffsets(mp, @intCast(ti));
        try std.testing.expectEqual(mp.scratch_qkv_off + @as(u64, ti) * 49_152, cur.qkv_in);
        try std.testing.expectEqual(mp.scratch_qkv_conv_off + @as(u64, ti) * 32_768, cur.qkv_conv_out);
        try std.testing.expect(cur.qkv_in + 49_152 <= mp.scratch_qkv_conv_off);
        try std.testing.expectEqual(mp.scratch_qkv_off + 32_768, cur.z_base);
    }

    // Verify QSA Q/K/V buffers for c=3 do not overlap and indexer Q/K interleave at [c][640] (+2048 B).
    const qr = DispatchGeometry.qsaScratchRanges(mp, c);
    try std.testing.expectEqual(mp.scratch_qsa_qfull_off + 3 * 8192 * 4, qr.q_end);
    try std.testing.expect(qr.q_end <= qr.k_start);
    try std.testing.expect(qr.k_end <= qr.v_start);
    const ix = DispatchGeometry.indexerOutputOffsets(mp);
    try std.testing.expectEqual(mp.scratch_qsa_iqk_off + 2048, ix.k_off);
    try std.testing.expectEqual(@as(u64, 2560), ix.row_bytes);

    // Verify multi-slot decode B=2 across 2 independent slots (slot 0 pos=17, slot 1 pos=520):
    // each slot's KV, indexer IK/IP, GDN, conv1d, and PLE state bases are strictly disjoint.
    const slot0_base: u64 = 0;
    const slot1_base: u64 = mp.per_slot_total_bytes;
    try std.testing.expect(slot0_base + mp.per_slot_kv_bytes <= slot1_base);
    try std.testing.expect(mp.per_slot_total_bytes >= mp.per_slot_kv_bytes + mp.per_slot_qsa_ik_bytes +
        mp.per_slot_qsa_idx_bytes + mp.per_slot_gdn_state_bytes + mp.per_slot_gdn_ckpt_bytes +
        mp.per_slot_conv_bytes + mp.per_slot_conv_ckpt_bytes + mp.per_slot_ple_bytes + mp.per_slot_ple_ckpt_bytes);

    // Verify Form A ABI param struct sizes match 16-byte aligned HSACO kernarg expectations.
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(InitHcParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(HcNormQ8Params));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Conv4SiluParams));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(GdnNormGateQ8Params));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(PleConvAddParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(QsaQkRopeParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(QsaIprepParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(MoeGroupParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(MoeDedupParams));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(GemvBf16Params));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(HcCombNormQ8Params));
}
