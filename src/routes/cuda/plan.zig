// SPDX-License-Identifier: Apache-2.0
//! `routes/cuda` — Native NVIDIA CUDA SM120 (Blackwell) `.basalt` NVFP4 execution route
//! for `quicksilver-ai/qwen4`.
//!
//! Single-owner serving policy for:
//! - Supported Qwen4 35B-A3B geometry validation (`isSupportedGeometry`),
//! - Single-owner `PrefillOffsets` scratch layout shared verbatim with `cuda_prefill.zig`,
//! - Auto prefill chunk ladder (`PREFILL_CHUNKS`: 512..16384 via `route.selectAutoPrefillChunk`),
//! - Drafter ring KV window resolution (`DEFAULT_DRAFTER_WINDOW = 32768`, `resolveDrafterWindow`),
//! - Upfront discrete-GPU memory planning (`computeCudaMemoryBreakdown` -> `memory_plan.MemoryPlan`),
//! - Per-layer SM120 fusion-graph binding (`layerPlan` -> `groups/qwen4_cuda/src/graphs.zig`),
//! - Kernel-group catalog & math-mode verification (`groups/qwen4_cuda/src/units.zig`).

const std = @import("std");
const config = @import("../../config.zig");
const memory_plan = @import("../../memory_plan.zig");
const route = @import("../../route.zig");
const types = @import("../types.zig");
const qwen4_cuda = @import("qwen4_cuda");

pub const PREFILL_CHUNKS = [_]u32{ 512, 2048, 4096, 8192, 16384 };
pub const MAX_PREFILL_CHUNK: u32 = PREFILL_CHUNKS[PREFILL_CHUNKS.len - 1];
pub const DEFAULT_DRAFTER_WINDOW: u32 = 32768;
pub const MTP_MIN_DRAFTER_WINDOW: u32 = 8;
pub const MAX_DECODE_BATCH: u32 = 16;
pub const MAX_CONCURRENT_SLOTS: u32 = 16;
pub const MAX_WORK_ROWS_SOLO: usize = 8;
pub const MAX_WORK_ROWS_BATCH: usize = 64;
pub const EMB_HOT_ROWS: u32 = 8192;
pub const QSA_POOL_STRIDE: u32 = 4;
pub const MAX_QSA_SPARSE_BUDGET: u32 = 2048;

pub const SUPPORTED_NUM_LAYERS: u32 = 40;
pub const SUPPORTED_HIDDEN_SIZE: u32 = 2048;
pub const SUPPORTED_VOCAB_SIZE: u32 = 248320;
pub const SUPPORTED_Q_HEADS: u32 = 16;
pub const SUPPORTED_KV_HEADS: u32 = 2;
pub const SUPPORTED_HEAD_DIM: u32 = 256;
pub const SUPPORTED_HC_COUNT: u32 = 4;
pub const SUPPORTED_HC_LOWRANK: u32 = 256;
pub const SUPPORTED_MOE_EXPERTS: u32 = 256;
pub const SUPPORTED_MOE_TOPK: u32 = 8;
pub const SUPPORTED_MOE_INTER: u32 = 512;
pub const SUPPORTED_SHARED_INTER: u32 = 512;
pub const SUPPORTED_ROTARY_DIMS: u32 = 64;
pub const SUPPORTED_QSA_HEADS: u32 = 4;
pub const SUPPORTED_QSA_HEAD_DIM: u32 = 128;
pub const SUPPORTED_QSA_BUDGET: u32 = 2048;
pub const SUPPORTED_QSA_COMPRESS_RATIO: u32 = 4;
pub const SUPPORTED_PLE_CONV_KERNEL: u32 = 4;
pub const SUPPORTED_RMS_EPS: f32 = 1.0e-6;

pub const CUDA_KERNEL_GROUPS = [_][]const u8{
    "quickgroup-cuda-matmul",
    "quickgroup-cuda-moe",
    "quickgroup-cuda-attn",
    "quickgroup-cuda-recurrent",
    "quickgroup-cuda-drafter",
    "quickgroup-cuda-sampling",
};

pub const QWEN4_CUDA_GRAPHS = [_][]const u8{
    "cuda_hc_fp8_decode_read",
    "cuda_hc_fp8_prefill_read",
    "cuda_gdn_mid_chain_decode",
    "cuda_gdn_chunked_prefill",
    "cuda_qsa_3way_overlap_decode",
    "cuda_qsa_chunked_prefill",
    "cuda_moe_nvfp4_shared_overlap_decode",
    "cuda_moe_nvfp4_zero_drain_prefill",
    "cuda_ple_fused_postop",
    "cuda_lm_head_i8p_screen_cluster_greedy",
    "cuda_mtp_q8_0_batched_prefill",
    "cuda_mtp_q2_0_decode_draft",
    "cuda_async_window_commit",
};

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

/// Number of verify/batch workspace rows allocated in `CudaExecutor.work_buf` for `max_concurrent`
/// slots: 8 rows for solo (`B=1`, full MTP verify window) and up to 64 rows for concurrent batched
/// MTP (`B=2..16`, e.g. 8 slots x 5 rows = 40, 16 slots x 4 rows = 64).
pub fn maxWorkRowsForSlots(max_concurrent: u32) usize {
    if (max_concurrent <= 1) return MAX_WORK_ROWS_SOLO;
    return @min(@as(usize, max_concurrent) * 5, MAX_WORK_ROWS_BATCH);
}

/// Resolves the CUDA MTP drafter window in tokens, enforcing the lower bound `MTP_MIN_DRAFTER_WINDOW` (8)
/// and defaulting `null`/`0` to `min(DEFAULT_DRAFTER_WINDOW=32768, context_window)`.
pub fn resolveDrafterWindow(requested: ?u32, context_window: u32) route.ParseError!u32 {
    const ctx = @max(context_window, 1);
    const default_win: u32 = @min(DEFAULT_DRAFTER_WINDOW, ctx);
    const min_win: u32 = @min(MTP_MIN_DRAFTER_WINDOW, default_win);
    return route.resolveDrafterWindowChecked(requested, default_win, min_win);
}

/// Number of KV cells backed in an MTP KV ring for `(context_window, resolved_window)`.
/// Matches Basalt `MtpDrafter::state_ring` (`window + 4*max_t + 64` when windowed, else `context_window`).
pub fn mtpRingCells(context_window: u32, resolved_window: u32) u32 {
    const ctx = @max(context_window, 1);
    if (resolved_window > 0 and resolved_window < ctx) {
        return resolved_window + 4 * MTP_MIN_DRAFTER_WINDOW + 64;
    }
    return ctx;
}

/// Single-owner prefill scratch arena offsets shared verbatim between `routes/cuda/plan.zig`
/// (memory planning + auto-chunk sizing) and `src/cuda_prefill.zig` (`PrefillState.init`).
pub const PrefillOffsets = struct {
    const N_EMBD: usize = SUPPORTED_HIDDEN_SIZE;
    const HC: usize = SUPPORTED_HC_COUNT;
    const HC_DIM: usize = N_EMBD * HC;
    const HC_LR: usize = SUPPORTED_HC_LOWRANK;
    const N_EXPERT: usize = SUPPORTED_MOE_EXPERTS;
    const K_USED: usize = SUPPORTED_MOE_TOPK;
    const FF_EXP: usize = SUPPORTED_MOE_INTER;
    const FF_SHARED: usize = SUPPORTED_SHARED_INTER;
    const GDN_HK: usize = 16;
    const GDN_HV: usize = 32;
    const GDN_C: usize = 8192;
    const GDN_ZV: usize = 4096;
    const QSA_NH: usize = SUPPORTED_Q_HEADS;
    const QSA_NKV: usize = SUPPORTED_KV_HEADS;
    const QSA_HD: usize = SUPPORTED_HEAD_DIM;
    const QSA_IQ: usize = SUPPORTED_QSA_HEADS;
    const QSA_ID: usize = SUPPORTED_QSA_HEAD_DIM;
    const QSA_CAP: usize = SUPPORTED_QSA_BUDGET + SUPPORTED_QSA_COMPRESS_RATIO - 1;
    const QSA_STEP_COUNT: usize = 4;
    const FP4_TILE_TOKENS: usize = 64;
    const FP4_K_TILE: usize = 128;
    const FP4_A_STAGE: usize = 4608;
    const UNION_TILE_BYTES: usize = 16392;
    const PART_BLOCKS: usize = 4096;
    const PART_KMAX: usize = 513;

    tok_dev: usize,
    steps_dev: usize,
    lo: usize,
    inj: usize,
    grs: usize,
    bo: usize,
    zeros_dev: usize,
    R: usize,
    i8_plane: usize,
    mixed_bf: usize,
    mixed_h: usize,

    region: usize,
    region_bytes: usize,

    // GDN overlay (inside region)
    gdn_qkv: usize,
    gdn_z: usize,
    gdn_y: usize,
    gdn_ab: usize,
    gdn_gate: usize,
    gdn_beta: usize,
    gdn_work: usize,

    // QSA overlay (inside region)
    qsa_Qfb: usize,
    qsa_qb: usize,
    qsa_Kb: usize,
    qsa_Vb: usize,
    qsa_q_idx: usize,
    qsa_idx_raw: usize,
    qsa_attn_h: usize,
    qsa_sel_ids: usize,
    qsa_sel_scores: usize,
    qsa_sel_scores_bytes: usize,
    qsa_attn: usize,
    qsa_attn_bytes: usize,
    qsa_rq_count: usize,
    qsa_rq_pamax: usize,

    // MoE overlay (inside region)
    moe_logits: usize,
    moe_ids: usize,
    moe_w: usize,
    moe_slot: usize,
    moe_src: usize,
    moe_grp: usize,
    moe_tile_off: usize,
    moe_blk_off: usize,
    moe_sg: usize,
    moe_sgate: usize,
    moe_sup: usize,
    moe_shared: usize,
    moe_Dm: usize,
    moe_a4x: usize,
    moe_gsx: usize,
    moe_H_f32: usize,
    moe_a4h: usize,
    moe_gsh: usize,

    total: usize,

    pub fn alignUpUsize(v: usize, a: usize) usize {
        return (v + a - 1) & ~(a - 1);
    }

    pub const alignUp = alignUpUsize;

    pub fn take(c: *usize, bytes: usize) usize {
        const off = alignUpUsize(c.*, 256);
        c.* = off + bytes;
        return off;
    }

    pub fn compute(t_max_raw: usize, max_blocks: usize) PrefillOffsets {
        const t_max: usize = @max(t_max_raw, 1);
        var o: PrefillOffsets = undefined;
        var cur: usize = 0;

        o.tok_dev = take(&cur, t_max * @sizeOf(i32));
        o.steps_dev = take(&cur, t_max * QSA_STEP_COUNT * @sizeOf(i32));
        o.lo = take(&cur, t_max * HC_LR * @sizeOf(f32));
        o.inj = take(&cur, t_max * HC * @sizeOf(f32));
        o.grs = take(&cur, t_max * HC * @sizeOf(f32));
        o.bo = take(&cur, t_max * N_EMBD * @sizeOf(u16));
        o.zeros_dev = take(&cur, t_max * @sizeOf(i32));
        // `R` holds BF16 [t_max, 8192] during all 40 layers; at layer 1 PLE and layer 39 end
        // `encodeRWiden` widens it in-place to FP32, overflowing into the first `t_max*HC_DIM*2` of `o.region`.
        o.R = take(&cur, t_max * HC_DIM * @sizeOf(u16));

        o.region = alignUpUsize(cur, 256);

        // GDN overlay
        var g_cur = o.region;
        o.gdn_qkv = take(&g_cur, t_max * GDN_C * @sizeOf(u16));
        o.gdn_z = take(&g_cur, t_max * GDN_ZV * @sizeOf(u16));
        o.gdn_y = take(&g_cur, t_max * GDN_ZV * @sizeOf(u16));
        o.gdn_ab = take(&g_cur, t_max * 2 * GDN_HV * @sizeOf(f32));
        o.gdn_gate = take(&g_cur, t_max * GDN_HV * @sizeOf(f32));
        o.gdn_beta = take(&g_cur, t_max * GDN_HV * @sizeOf(f32));
        const gdn_chunks = (t_max + 15) / 16;
        o.gdn_work = take(&g_cur, gdn_chunks * (GDN_HK * 8192 + GDN_HV * 2304));

        // QSA overlay
        var q_cur = o.region;
        o.qsa_Qfb = take(&q_cur, t_max * QSA_NH * 2 * QSA_HD * @sizeOf(u16));
        o.qsa_qb = take(&q_cur, t_max * QSA_NH * QSA_HD * @sizeOf(u16));
        o.qsa_Kb = take(&q_cur, t_max * QSA_NKV * QSA_HD * @sizeOf(u16));
        o.qsa_Vb = take(&q_cur, t_max * QSA_NKV * QSA_HD * @sizeOf(u16));
        o.qsa_q_idx = take(&q_cur, t_max * QSA_IQ * QSA_ID * @sizeOf(f32));
        o.qsa_idx_raw = take(&q_cur, t_max * QSA_ID * @sizeOf(f32));
        o.qsa_attn_h = take(&q_cur, t_max * QSA_NH * QSA_HD * @sizeOf(u16));
        o.qsa_sel_ids = take(&q_cur, t_max * QSA_CAP * @sizeOf(i32));
        const sel_scores_min: usize = 256 * @max(max_blocks, 4096) * @sizeOf(f32);
        o.qsa_sel_scores_bytes = @max(sel_scores_min, 24 << 20);
        o.qsa_sel_scores = take(&q_cur, o.qsa_sel_scores_bytes);
        const groups = (t_max + 7) / 8;
        const union_bytes = alignUpUsize(groups * UNION_TILE_BYTES, 256);
        const parts_max = (@max(max_blocks, 4096) + PART_BLOCKS - 1) / PART_BLOCKS;
        const part_scratch = if (parts_max > 1) 256 * parts_max * PART_KMAX * @sizeOf(u64) else 0;
        o.qsa_attn_bytes = @max(union_bytes, @max(part_scratch, 16 << 20));
        o.qsa_attn = take(&q_cur, o.qsa_attn_bytes);
        o.qsa_rq_count = take(&q_cur, t_max * @sizeOf(i32));
        o.qsa_rq_pamax = take(&q_cur, t_max * QSA_NKV * @sizeOf(f32));

        // MoE overlay (100% GPU-grouped fp4_fused batch layout, zero host syncs).
        var m_cur = o.region;
        const max_tk = t_max * K_USED;
        o.moe_ids = take(&m_cur, max_tk * @sizeOf(i32));
        o.moe_w = take(&m_cur, max_tk * @sizeOf(f32));
        o.moe_slot = take(&m_cur, max_tk * @sizeOf(i32));
        o.moe_src = take(&m_cur, max_tk * @sizeOf(i32));
        const grp_tiles_off = alignUpUsize((4 * N_EXPERT + 2) * @sizeOf(i32), 16);
        const grp_bytes = grp_tiles_off + ((max_tk + 31) / 32 + N_EXPERT) * 8 + 64;
        o.moe_grp = take(&m_cur, grp_bytes);
        o.moe_tile_off = take(&m_cur, (N_EXPERT + 1) * @sizeOf(i32));
        o.moe_blk_off = take(&m_cur, (N_EXPERT + 1) * @sizeOf(i32));
        o.moe_sg = take(&m_cur, t_max * @sizeOf(f32));
        o.moe_shared = take(&m_cur, t_max * N_EMBD * @sizeOf(u16));
        o.moe_a4x = take(&m_cur, t_max * (N_EMBD / 2 + N_EMBD / 16));
        o.moe_gsx = take(&m_cur, t_max * @sizeOf(f32));
        const max_h_tiles = (max_tk + FP4_TILE_TOKENS - 1) / FP4_TILE_TOKENS + N_EXPERT;
        const a4h_bytes = max_h_tiles * ((FF_EXP + FP4_K_TILE - 1) / FP4_K_TILE) * FP4_A_STAGE;
        o.moe_a4h = take(&m_cur, a4h_bytes);
        o.moe_gsh = take(&m_cur, max_h_tiles * FP4_TILE_TOKENS * @sizeOf(f32));

        const dm_start = alignUpUsize(m_cur, 256);
        o.moe_Dm = take(&m_cur, max_tk * N_EMBD * @sizeOf(f32));
        var ov_cur = dm_start;
        o.moe_logits = take(&ov_cur, t_max * N_EXPERT * @sizeOf(f32));
        var sh_cur = dm_start;
        o.moe_sgate = take(&sh_cur, t_max * FF_SHARED * @sizeOf(u16));
        o.moe_sup = take(&sh_cur, t_max * FF_SHARED * @sizeOf(u16));
        var hf_cur = dm_start;
        o.moe_H_f32 = take(&hf_cur, max_tk * FF_EXP * @sizeOf(f32));
        const moe_pre_dn_end = @max(ov_cur, @max(sh_cur, hf_cur));

        // PLE sub-batch overlay (runs with widened FP32 `o.R` overflowing `t_max * HC_DIM * 2` into `o.region`).
        // Guaranteed sufficient at small chunks (`t_max = 512`) as well as large chunks (`t_max = 16384`).
        const ple_sb: usize = @min(t_max, 1024);
        var ple_cur: usize = o.region + t_max * HC_DIM * @sizeOf(u16);
        _ = take(&ple_cur, ple_sb * HC_DIM * @sizeOf(f32)); // key
        _ = take(&ple_cur, ple_sb * HC_DIM * @sizeOf(f32)); // qn
        _ = take(&ple_cur, ple_sb * N_EMBD * @sizeOf(f32)); // val
        _ = take(&ple_cur, ple_sb * HC * @sizeOf(f32)); // gate
        _ = take(&ple_cur, ple_sb * N_EMBD * @sizeOf(u16)); // e16

        // `i8_plane`, `mixed_bf`, and `mixed_h` live above GDN, QSA, and all pre-down MoE intermediates.
        var tail_cur = @max(@max(g_cur, q_cur), moe_pre_dn_end);
        o.i8_plane = take(&tail_cur, alignUpUsize(t_max * HC_DIM, 16) + t_max * @sizeOf(f32));
        o.mixed_bf = take(&tail_cur, t_max * N_EMBD * @sizeOf(u16));
        o.mixed_h = take(&tail_cur, t_max * N_EMBD * @sizeOf(u16));

        const end_max = @max(@max(tail_cur, m_cur), ple_cur);
        o.region_bytes = end_max - o.region;
        o.total = alignUpUsize(end_max, 4096);
        return o;
    }
};

/// Upper-bound byte plan for `CudaExecutor.work_buf` matching `WorkOffsets.compute(max_blocks, max_work_rows)`.
/// Verified directly against `CudaExecutor.WorkOffsets.compute` in unit tests (#352 N3).
pub fn decodeWorkspaceBytes(max_blocks: u64, max_work_rows: usize) u64 {
    const rows: u64 = @max(max_work_rows, 1);
    return alignUp((8 << 20) + rows * ((5 << 20) + max_blocks * 4), 4096);
}

/// Fail-closed geometry check matching every constant baked into `cuda_executor.zig`,
/// `cuda_prefill.zig`, and `cuda_mtp.zig`.
pub fn isSupportedGeometry(cfg: config.Config) bool {
    const qsa_ok = (cfg.qsa.n_heads == 0 and cfg.qsa.budget == 0) or
        (cfg.qsa.n_heads == SUPPORTED_QSA_HEADS and
            cfg.qsa.head_dim == SUPPORTED_QSA_HEAD_DIM and
            cfg.qsa.budget == SUPPORTED_QSA_BUDGET and
            cfg.qsa.compress_ratio == SUPPORTED_QSA_COMPRESS_RATIO);
    return cfg.num_hidden_layers == SUPPORTED_NUM_LAYERS and
        cfg.vocab_size == SUPPORTED_VOCAB_SIZE and
        cfg.hidden_size == SUPPORTED_HIDDEN_SIZE and
        cfg.num_attention_heads == SUPPORTED_Q_HEADS and
        cfg.num_key_value_heads == SUPPORTED_KV_HEADS and
        cfg.head_dim == SUPPORTED_HEAD_DIM and
        cfg.rotaryDims() == SUPPORTED_ROTARY_DIMS and
        cfg.hc_count == SUPPORTED_HC_COUNT and
        cfg.hc_lowrank == SUPPORTED_HC_LOWRANK and
        cfg.isMoe() and
        cfg.num_experts == SUPPORTED_MOE_EXPERTS and
        cfg.num_experts_per_tok == SUPPORTED_MOE_TOPK and
        cfg.moe_intermediate_size == SUPPORTED_MOE_INTER and
        cfg.shared_expert_intermediate_size == SUPPORTED_SHARED_INTER and
        qsa_ok and
        std.math.isFinite(cfg.rms_norm_eps) and
        @abs(cfg.rms_norm_eps - SUPPORTED_RMS_EPS) <= 1.0e-9 and
        std.math.isFinite(cfg.rope_theta) and
        cfg.rope_theta > 0.0 and
        (!cfg.has_ple or cfg.ple_conv_kernel == SUPPORTED_PLE_CONV_KERNEL);
}

pub const CudaMemoryBreakdown = struct {
    weights_vram_bytes: u64,
    per_slot_vram_bytes: u64,
    slot_state_vram_bytes: u64,
    decode_scratch_vram_bytes: u64,
    prefill_scratch_vram_bytes: u64,
    mtp_vram_bytes: u64,
    host_pinned_emb_bytes: u64,
    host_ple_mmap_bytes: u64,
    total_vram_bytes: u64,
    total_host_bytes: u64,
};

/// Single-owner upfront discrete-GPU byte plan for `CudaExecutor` + `PrefillState` + `MtpDrafter`.
/// Matches exact allocations in `cuda_executor.zig`, `cuda_prefill.zig`, and `cuda_mtp.zig`.
pub fn computeCudaMemoryBreakdownWithOptions(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
    prefill_chunk: u32,
    drafter_window: u32,
) CudaMemoryBreakdown {
    const ctx: u64 = @max(context_window, 1);
    const slots: u64 = @max(max_concurrent, 1);
    const n_full: u64 = 10;
    const n_gdn: u64 = 30;
    const expert_blob: u64 = 1_769_488;
    const experts_bytes: u64 = @as(u64, cfg.num_hidden_layers) * @as(u64, cfg.num_experts) * expert_blob;
    const dense_bytes: u64 = 130_175_488 + 1_420_887_040 + 509_552_640 + 353_740_800;
    const emb_hot_bytes: u64 = @as(u64, EMB_HOT_ROWS) * ((@as(u64, cfg.hidden_size) / 32) * 34);
    const weights_vram = alignUp(experts_bytes + dense_bytes + emb_hot_bytes, 4096);

    // Exact per-slot QSA INT8 KV + indexer state matching `CudaExecutor.init`.
    const n_pages: u64 = (ctx + 3) / 4;
    const max_blocks: u64 = ctx / 4 + 2;
    const kv_q_bytes = alignUp(n_pages * 2 * 4 * 256, 256);
    const kv_s_bytes = alignUp(n_pages * 2 * 4 * 4 * 2, 256);
    const idx_tail_bytes = alignUp(3 * 128 * 4, 256);
    const idx_dead_bytes = alignUp(128 * 4, 256);
    const idx_pooled_bytes = alignUp(max_blocks * 128 * 4, 256);
    const idx_bpos_bytes = alignUp(max_blocks * 4, 256);
    const qsa_layer_stride = kv_q_bytes * 2 + kv_s_bytes * 2 + idx_tail_bytes + idx_dead_bytes + idx_pooled_bytes + idx_bpos_bytes;
    const gdn_slot_bytes: u64 = n_gdn * 2_195_456;
    const ple_slot_bytes: u64 = alignUp(9 * 4 * @as(u64, cfg.hidden_size) * 4, 4096);
    const per_slot_vram = alignUp(n_full * qsa_layer_stride + gdn_slot_bytes + ple_slot_bytes, 4096);
    const page_table_vram = alignUp(n_pages * 4, 4096);
    const slot_state_vram = alignUp(slots * per_slot_vram + page_table_vram, 4096);

    // Shared decode/verify workspace sized for `maxWorkRowsForSlots(slots)`.
    const decode_scratch_vram: u64 = decodeWorkspaceBytes(max_blocks, maxWorkRowsForSlots(@intCast(slots)));
    // Exact `PrefillState.buf` bytes from single-owner `PrefillOffsets.compute`.
    const eff_chunk: usize = @min(@max(@as(usize, prefill_chunk), 1), @as(usize, MAX_PREFILL_CHUNK));
    const prefill_scratch_vram: u64 = @intCast(PrefillOffsets.compute(eff_chunk, @intCast(max_blocks)).total);

    // MTP drafter: windowed ring KV (`drafter_window`), plus per-slot backing KV rings when `slots > 1`.
    const eff_win: u32 = if (drafter_window > 0) @min(drafter_window, @as(u32, @intCast(ctx))) else @min(DEFAULT_DRAFTER_WINDOW, @as(u32, @intCast(ctx)));
    const ring_cells: u64 = mtpRingCells(@intCast(ctx), eff_win);
    const ring_pages: u64 = (ring_cells + 3) / 4;
    const ring_kv_q = alignUp(ring_pages * 2 * 4 * 256, 256);
    const ring_kv_s = alignUp(ring_pages * 2 * 4 * 4 * 2, 256);
    const ring_kv_bytes: u64 = ring_kv_q * 2 + ring_kv_s * 2;
    const mtp_kv_vram: u64 = ring_kv_bytes * (if (slots > 1) (slots + 1) else 1);
    const mtp_cap: u64 = @max(@as(u64, 8192), alignUp(eff_win, 64));
    const mtp_attn_scratch: u64 = ((mtp_cap + 63) / 64) * 16 * (256 + 2) * 4;
    const mtp_pend_r: u64 = if (slots > 1) slots * 8 * SUPPORTED_HC_COUNT * SUPPORTED_HIDDEN_SIZE * 4 else 0;
    const mtp_vram: u64 = if (include_mtp)
        alignUp(43_940_864 + 226_492_416 + mtp_kv_vram + mtp_attn_scratch + mtp_pend_r + (24 << 20), 4096)
    else
        0;

    const full_emb_host: u64 = alignUp(@as(u64, cfg.vocab_size) * ((@as(u64, cfg.hidden_size) / 32) * 34), 4096);
    const ple_host: u64 = if (cfg.has_ple) 11_520_258_048 else 0;

    return .{
        .weights_vram_bytes = weights_vram,
        .per_slot_vram_bytes = per_slot_vram,
        .slot_state_vram_bytes = slot_state_vram,
        .decode_scratch_vram_bytes = decode_scratch_vram,
        .prefill_scratch_vram_bytes = prefill_scratch_vram,
        .mtp_vram_bytes = mtp_vram,
        .host_pinned_emb_bytes = full_emb_host,
        .host_ple_mmap_bytes = ple_host,
        .total_vram_bytes = weights_vram + slot_state_vram + decode_scratch_vram + prefill_scratch_vram + mtp_vram,
        .total_host_bytes = full_emb_host + ple_host,
    };
}

pub fn computeCudaMemoryBreakdown(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
) CudaMemoryBreakdown {
    return computeCudaMemoryBreakdownWithOptions(
        cfg,
        context_window,
        max_concurrent,
        include_mtp,
        route.PREFILL_CHUNK_WITHOUT_LIMIT,
        @min(DEFAULT_DRAFTER_WINDOW, @max(context_window, 1)),
    );
}

pub fn buildMemoryPlanWithOptions(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
    prefill_chunk: u32,
    drafter_window: u32,
) memory_plan.Error!memory_plan.MemoryPlan {
    if (max_concurrent == 0 or max_concurrent > MAX_CONCURRENT_SLOTS) {
        return error.SizeOverflow;
    }
    const bd = computeCudaMemoryBreakdownWithOptions(
        cfg,
        context_window,
        max_concurrent,
        include_mtp,
        prefill_chunk,
        drafter_window,
    );
    // Discrete GPU (`shared_memory = false`): VRAM parts count toward GPU budget; pinned emb/PLE are host.
    var plan = try memory_plan.MemoryPlan.init(4096, false);
    try plan.add(.weights, bd.weights_vram_bytes);
    try plan.add(.slot_state, bd.slot_state_vram_bytes);
    try plan.add(.scratch, bd.decode_scratch_vram_bytes + bd.prefill_scratch_vram_bytes);
    try plan.add(.drafter, bd.mtp_vram_bytes);
    try plan.add(.staging, bd.host_pinned_emb_bytes + bd.host_ple_mmap_bytes);
    return plan;
}

pub fn buildMemoryPlan(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
) memory_plan.Error!memory_plan.MemoryPlan {
    return buildMemoryPlanWithOptions(
        cfg,
        context_window,
        max_concurrent,
        include_mtp,
        route.PREFILL_CHUNK_WITHOUT_LIMIT,
        @min(DEFAULT_DRAFTER_WINDOW, @max(context_window, 1)),
    );
}

/// Single-owner CUDA prefill chunk resolver shared by `load_bytes` and `open`:
/// - Explicit non-zero `requested` is clamped to `min(context_window, MAX_PREFILL_CHUNK)` and used as-is.
/// - Auto (`requested == null`, i.e. `prefill_chunk = 0`) climbs `PREFILL_CHUNKS` (`512..16384`)
///   through `route.selectAutoPrefillChunk`, leaving `PREFILL_CHUNK_RESERVE_BYTES` (1 GiB) free.
pub fn chooseAutoPrefillChunk(
    cfg: config.Config,
    context_window: u32,
    requested: ?u32,
    max_concurrent: u32,
    include_mtp: bool,
    drafter_window: u32,
    memory_limit_bytes: u64,
) memory_plan.Error!u32 {
    const base = @min(route.resolvePrefillChunk(requested, context_window), MAX_PREFILL_CHUNK);
    if (requested != null) return base;
    const Probe = struct {
        cfg: config.Config,
        ctx: u32,
        conc: u32,
        mtp: bool,
        win: u32,
        fn loadBytes(p: @This(), chunk: u32) memory_plan.Error!u64 {
            const plan = try buildMemoryPlanWithOptions(p.cfg, p.ctx, p.conc, p.mtp, chunk, p.win);
            return plan.loadBytes();
        }
    };
    return route.selectAutoPrefillChunk(
        &PREFILL_CHUNKS,
        base,
        context_window,
        MAX_PREFILL_CHUNK,
        memory_limit_bytes,
        Probe{ .cfg = cfg, .ctx = context_window, .conc = max_concurrent, .mtp = include_mtp, .win = drafter_window },
        Probe.loadBytes,
    );
}

pub fn validateAndSummarize(cfg: config.Config) types.ValidationError!types.RouteManifestSummary {
    if (cfg.pack_format != .cuda) {
        return error.RoutePackMismatch;
    }
    if (!isSupportedGeometry(cfg)) {
        return error.InvalidLayerGeometry;
    }
    const counts = try types.checkLayerCounts(cfg);
    return .{
        .active_route = .cuda,
        .pack_format = .cuda,
        .num_layers = cfg.num_hidden_layers,
        .full_attn_layers = counts.full_attn_layers,
        .gdn_layers = counts.gdn_layers,
        .uses_int8_activations = true,
        .uses_fwht256 = false,
        .uses_sigtab_bf16_gates = false,
        .uses_q4_row_invariant = false,
        .turbonax_groups = &CUDA_KERNEL_GROUPS,
        .qwen4_model_graphs = &QWEN4_CUDA_GRAPHS,
    };
}

pub fn layerPlan(cfg: config.Config, layer_idx: u32, is_prefill: bool) types.LayerGraphBinding {
    const kind = types.layerKindFor(cfg, layer_idx);
    const has_ple = cfg.isPleLayer(layer_idx);
    const is_full = cfg.isFullAttnLayer(layer_idx);

    const g_hc = qwen4_cuda.graphs.findGraph(if (is_prefill) .hc_fp8_prefill_read else .hc_fp8_decode_read);
    const g_attn = qwen4_cuda.graphs.findGraph(if (is_full)
        (if (is_prefill) .qsa_chunked_prefill else .qsa_3way_overlap_decode)
    else
        (if (is_prefill) .gdn_chunked_prefill else .gdn_mid_chain_decode));
    const g_moe = qwen4_cuda.graphs.findGraph(if (is_prefill) .moe_nvfp4_zero_drain_prefill else .moe_nvfp4_shared_overlap_decode);
    const g_epi = qwen4_cuda.graphs.findGraph(if (has_ple) .ple_fused_postop else .lm_head_i8p_screen_cluster_greedy);

    return .{
        .layer_idx = layer_idx,
        .kind = kind,
        .has_ple = has_ple,
        .qkv_graph = g_hc.name,
        .attn_or_gdn_graph = g_attn.name,
        .o_proj_graph = if (is_prefill) "i8_gemm" else "dense_sk",
        .mlp_or_moe_graph = g_moe.name,
        .epilogue_graph = g_epi.name,
    };
}

test "routes/cuda: validates Qwen4-35B-A3B NVFP4 geometry, auto-chunk ladder, drafter_window, and discrete MemoryPlan" {
    const cfg = config.Config{
        .model_type = "qwen4_moe",
        .pack_format = .cuda,
        .vocab_size = SUPPORTED_VOCAB_SIZE,
        .hidden_size = SUPPORTED_HIDDEN_SIZE,
        .num_hidden_layers = SUPPORTED_NUM_LAYERS,
        .num_attention_heads = SUPPORTED_Q_HEADS,
        .num_key_value_heads = SUPPORTED_KV_HEADS,
        .head_dim = SUPPORTED_HEAD_DIM,
        .full_attention_interval = 4,
        .has_ple = true,
        .num_experts = SUPPORTED_MOE_EXPERTS,
        .num_experts_per_tok = SUPPORTED_MOE_TOPK,
        .moe_intermediate_size = SUPPORTED_MOE_INTER,
        .shared_expert_intermediate_size = SUPPORTED_SHARED_INTER,
    };
    const sum = try validateAndSummarize(cfg);
    try std.testing.expectEqual(types.LayerKind.gdn_moe, layerPlan(cfg, 1, false).kind);
    try std.testing.expect(layerPlan(cfg, 1, false).has_ple);
    try std.testing.expectEqualStrings("cuda_gdn_mid_chain_decode", layerPlan(cfg, 1, false).attn_or_gdn_graph);
    try std.testing.expectEqualStrings("cuda_qsa_3way_overlap_decode", layerPlan(cfg, 3, false).attn_or_gdn_graph);
    try std.testing.expectEqualStrings("cuda_moe_nvfp4_zero_drain_prefill", layerPlan(cfg, 3, true).mlp_or_moe_graph);
    try std.testing.expectEqual(@as(u32, 40), sum.num_layers);
    try std.testing.expectEqual(@as(u32, 10), sum.full_attn_layers);
    try std.testing.expectEqual(@as(u32, 30), sum.gdn_layers);
    try std.testing.expectEqual(@as(usize, 6), sum.turbonax_groups.len);

    // Discrete MemoryPlan stays under 21 GiB VRAM for B=1 @ 32K, under 28 GiB for B=16 @ 32K (RTX 5090),
    // and under 46 GiB for B=16 @ 128K (RTX PRO 6000 / DGX Spark GB10).
    const plan_b1 = try buildMemoryPlan(cfg, 32768, 1, true);
    try std.testing.expect(plan_b1.loadBytes() > (19 << 30));
    try std.testing.expect(plan_b1.loadBytes() < (21 << 30));

    const plan_b16_32k = try buildMemoryPlan(cfg, 32768, 16, true);
    try std.testing.expect(plan_b16_32k.loadBytes() > plan_b1.loadBytes());
    try std.testing.expect(plan_b16_32k.loadBytes() < (28 << 30));

    const plan_b16_128k = try buildMemoryPlan(cfg, 131072, 16, true);
    try std.testing.expect(plan_b16_128k.loadBytes() > (42 << 30));
    try std.testing.expect(plan_b16_128k.loadBytes() < (47 << 30));

    // Auto prefill chunk climbs to 16384 on 32 GiB RTX 5090 (B=1 @ 32K), steps down under tight budget,
    // falls back to PREFILL_CHUNK_WITHOUT_LIMIT (2048) when no memory limit is known, and preserves explicit chunks.
    try std.testing.expectEqual(@as(u32, 16384), try chooseAutoPrefillChunk(cfg, 32768, null, 1, true, 32768, 32 << 30));
    try std.testing.expectEqual(@as(u32, 16384), try chooseAutoPrefillChunk(cfg, 131072, null, 16, true, 32768, 96 << 30));
    try std.testing.expectEqual(route.PREFILL_CHUNK_WITHOUT_LIMIT, try chooseAutoPrefillChunk(cfg, 32768, null, 1, true, 32768, 0));
    try std.testing.expectEqual(@as(u32, 512), try chooseAutoPrefillChunk(cfg, 32768, null, 1, true, 32768, 21 << 30));
    try std.testing.expectEqual(@as(u32, 4096), try chooseAutoPrefillChunk(cfg, 32768, 4096, 1, true, 32768, 21 << 30));

    // Drafter window resolution: 0/null -> min(32768, ctx), 1..7 refused, 8..32768 kept, >32768 capped;
    // smaller drafter_window shrinks MTP KV ring and load_bytes at long context (e.g. 256K).
    try std.testing.expectEqual(@as(u32, 32768), try resolveDrafterWindow(null, 262144));
    try std.testing.expectEqual(@as(u32, 32768), try resolveDrafterWindow(0, 262144));
    try std.testing.expectEqual(@as(u32, 16384), try resolveDrafterWindow(null, 16384));
    try std.testing.expectError(error.InvalidDrafterWindowValue, resolveDrafterWindow(1, 262144));
    try std.testing.expectError(error.InvalidDrafterWindowValue, resolveDrafterWindow(7, 262144));
    try std.testing.expectEqual(@as(u32, 8), try resolveDrafterWindow(8, 262144));
    try std.testing.expectEqual(@as(u32, 4096), try resolveDrafterWindow(4096, 262144));
    try std.testing.expectEqual(@as(u32, 32768), try resolveDrafterWindow(131072, 262144));
    const plan_256k_win4k = try buildMemoryPlanWithOptions(cfg, 262144, 1, true, 2048, 4096);
    const plan_256k_win32k = try buildMemoryPlanWithOptions(cfg, 262144, 1, true, 2048, 32768);
    try std.testing.expect(plan_256k_win4k.loadBytes() < plan_256k_win32k.loadBytes());

    // Concurrency bounds fail closed.
    try std.testing.expectError(error.SizeOverflow, buildMemoryPlan(cfg, 32768, 0, true));
    try std.testing.expectError(error.SizeOverflow, buildMemoryPlan(cfg, 32768, MAX_CONCURRENT_SLOTS + 1, true));

    // Fail-closed refusals
    var wrong_pack = cfg;
    wrong_pack.pack_format = .oq4e;
    try std.testing.expectError(error.RoutePackMismatch, validateAndSummarize(wrong_pack));

    var wrong_layers = cfg;
    wrong_layers.num_hidden_layers = 32;
    try std.testing.expectError(error.InvalidLayerGeometry, validateAndSummarize(wrong_layers));
}
