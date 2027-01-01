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
const basalt_pack = @import("../../shared/basalt_pack.zig");
const types = @import("../types.zig");
const qwen4_cuda = @import("qwen4_cuda");

pub const PREFILL_CHUNKS = [_]u32{ 512, 2048, 4096, 8192, 16384 };
pub const STREAMING_PREFILL_CHUNKS = [_]u32{ 512, 2048, 4096 };
pub const MAX_PREFILL_CHUNK: u32 = PREFILL_CHUNKS[PREFILL_CHUNKS.len - 1];
pub const DEFAULT_DRAFTER_WINDOW: u32 = 32768;
pub const MTP_MIN_DRAFTER_WINDOW: u32 = 8;
pub const EXPERT_BLOB_BYTES: u64 = 1_769_488;
pub const MIN_RESIDENT_EXPERTS: u64 = SUPPORTED_MOE_EXPERTS; // >= 1 full layer (256 experts)
/// Streaming GPU-side metadata (`prefill_blobs_dev[2]`, 2 x 2048 B -> 2 x 4096 B page-aligned).
pub const STREAMING_GPU_META_BYTES: u64 = 8 * 1024;
/// Streaming pinned-host buffers (`TransferRing` 16 slabs + 64 MiB fallback prefill staging + patch/sync/router/blob staging).
pub const STREAMING_HOST_STAGING_BYTES: u64 = 16 * EXPERT_BLOB_BYTES + (64 << 20) + (4 << 20);
pub const MAX_DECODE_BATCH: u32 = 16;
pub const MAX_CONCURRENT_SLOTS: u32 = 16;
pub const MAX_VERIFY_T: usize = 8;
pub const MAX_WORK_ROWS_SOLO: usize = 8;
pub const MAX_WORK_ROWS_BATCH: usize = 64;
pub const QSA_SEG_MAX_ROWS: usize = 256;
pub const QSA_SEG_SLOT_BYTES: usize = 304;
pub const SEG_ROW_BYTES: usize = 40;
pub const QSA_SEG_BYTES: usize = 16;
pub const SAMPLER_PARAMS_BYTES: usize = 216;
pub const QSA_PAGE_SIZE: usize = 4;
pub const QSA_IDX_BLOCK: usize = 4;
pub const GDN_CONV_HIST: usize = 3;
pub const GDN_STATE_BYTES: usize = (128 * (32 * 128) + (2 * 16 * 128 + 32 * 128) * GDN_CONV_HIST) * @sizeOf(f32);
pub const PLE_HIST_LEN: usize = 9;
pub const MTP_DRAFT_CTX_ROWS: usize = 512;
pub const MTP_PF_INTS_PER_ROW: usize = 1 + 4 + SUPPORTED_Q_HEADS;
pub const EMB_HOT_ROWS: u32 = 8192;
pub const QSA_POOL_STRIDE: u32 = 4;
pub const MAX_QSA_SPARSE_BUDGET: u32 = 2048;

/// Published Qwen4-35B-A3B NVFP4 `.basalt` section sizes used ONLY when planning without an
/// opened `.basalt` file (synthetic config-only tests). Live `load_bytes`, `context_for`, and
/// `open` always pass exact section byte sizes read from `basalt_pack.Pack.sectionBytes()`.
pub const PUBLISHED_QWEN4_SECTIONS: basalt_pack.SectionBytes = .{
    .dense = 130_175_488,
    .dense_i8 = 1_420_887_040,
    .hc_fp8 = 353_740_800,
    .head_i8 = 509_552_640,
    .experts = @as(u64, SUPPORTED_NUM_LAYERS) * @as(u64, SUPPORTED_MOE_EXPERTS) * basalt_pack.QWEN4_EXPERT_BLOB_BYTES,
    .emb = @as(u64, SUPPORTED_VOCAB_SIZE) * ((@as(u64, SUPPORTED_HIDDEN_SIZE) / 32) * 34),
    .ple = 11_520_258_048,
    .mtp_dense = 43_940_864,
    .mtp_experts = @as(u64, SUPPORTED_MOE_EXPERTS) * basalt_pack.QWEN4_MTP_Q2_BLOB_BYTES,
    .mtp_draft_vocab = 65_536 * 4,
};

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

/// Single-owner decode/verify/batch workspace layout shared verbatim between `routes/cuda/plan.zig`
/// (exact memory planning) and `src/cuda_executor.zig` (`CudaExecutor.work_buf`).
pub const DecodeWorkOffsets = struct {
    const N_EMBD: usize = SUPPORTED_HIDDEN_SIZE;
    const HC: usize = SUPPORTED_HC_COUNT;
    const HC_DIM: usize = N_EMBD * HC;
    const HC_LR: usize = SUPPORTED_HC_LOWRANK;
    const N_GDN_LAYERS: usize = 30;
    const N_QSA_LAYERS: usize = 10;
    const GDN_C: usize = 8192;
    const GDN_ZV: usize = 4096;
    const GDN_HV: usize = 32;
    const QSA_NH: usize = SUPPORTED_Q_HEADS;
    const QSA_NKV: usize = SUPPORTED_KV_HEADS;
    const QSA_HD: usize = SUPPORTED_HEAD_DIM;
    const QSA_IQ: usize = SUPPORTED_QSA_HEADS;
    const QSA_ID: usize = SUPPORTED_QSA_HEAD_DIM;
    const QSA_CAP: usize = SUPPORTED_QSA_BUDGET + SUPPORTED_QSA_COMPRESS_RATIO - 1;
    const QSA_STEP_COUNT: usize = 4;
    const QSA_ATTN_SCRATCH_STRIDE: usize = 64 * QSA_NH * (QSA_HD + 2);
    const N_EXPERT: usize = SUPPORTED_MOE_EXPERTS;
    const K_USED: usize = SUPPORTED_MOE_TOPK;
    const FF_EXP: usize = SUPPORTED_MOE_INTER;
    const FF_SHARED: usize = SUPPORTED_SHARED_INTER;
    const N_VOCAB: usize = SUPPORTED_VOCAB_SIZE;
    const Q8_1_BLOCK_BYTES: usize = 36;

    tok: usize,
    step: usize,
    pos_q: usize,
    pos_k: usize,
    pos_i: usize,
    mid_cnt: usize,
    ple_row: usize,
    seg_rows: usize,
    segf: usize,
    qsa_segs: usize,
    screen_k: usize,
    step_upload_bytes: usize,
    emb: usize,
    R: usize,
    mixed: usize,
    bo: usize,
    inj: usize,
    inj2: usize,
    xq: usize,
    sh_xq: usize,
    hc_codes: usize,
    hc_controls: usize,
    hc_staged: usize,
    hc_norm: usize,
    hc_partials: usize,
    qkv_L: usize,
    z: usize,
    gdn_h_L: usize,
    gdn_gate_L: usize,
    gdn_beta_L: usize,
    gdn_gab: usize,
    gdn_y: usize,
    mid_abv: usize,
    ple_key: usize,
    ple_val: usize,
    ple_scratch: usize,
    ple_work: usize,
    ple_hist_snap: usize,
    qfull: usize,
    qcur: usize,
    kcur: usize,
    vcur: usize,
    qidx: usize,
    idx_raw_L: usize,
    idx_tail_snap_L: usize,
    qsa_scores: usize,
    qsa_sel: usize,
    qsa_attn_scratch: usize,
    qsa_attn_out: usize,
    qsa_attn_gated: usize,
    router_logits: usize,
    router_ids: usize,
    router_w: usize,
    plan: usize,
    sh_gate: usize,
    sh_up: usize,
    sh_g: usize,
    shared_out: usize,
    xh16: usize,
    hit_scratch: usize,
    parts: usize,
    head_mixed: usize,
    head_w8_x: usize,
    head_w8_s: usize,
    head_logits: usize,
    head_vscratch: usize,
    out_tok: usize,
    sampler_cand: usize,
    sampler_done: usize,
    sampler_row_params: usize,
    commit_ctl: usize,
    commit_data: usize,
    total: usize,

    pub fn compute(max_blocks: usize, max_work_rows_raw: usize) DecodeWorkOffsets {
        const R: usize = @max(max_work_rows_raw, MAX_VERIFY_T);
        var cur: usize = 0;
        const take = struct {
            fn f(c: *usize, bytes: usize) usize {
                const aligned = (c.* + 255) & ~@as(usize, 255);
                c.* = aligned + bytes;
                return aligned;
            }
        }.f;
        var w: DecodeWorkOffsets = undefined;
        w.tok = take(&cur, R * 4);
        w.step = take(&cur, R * QSA_STEP_COUNT * 4);
        w.pos_q = take(&cur, R * QSA_NH * 4);
        w.pos_k = take(&cur, R * QSA_NKV * 4);
        w.pos_i = take(&cur, R * QSA_IQ * 4);
        w.mid_cnt = take(&cur, 8192);
        w.ple_row = take(&cur, R * N_EMBD * 4);
        w.seg_rows = take(&cur, R * SEG_ROW_BYTES);
        w.segf = take(&cur, MAX_CONCURRENT_SLOTS * SEG_ROW_BYTES);
        w.qsa_segs = take(&cur, (QSA_SEG_MAX_ROWS + MAX_CONCURRENT_SLOTS) * QSA_SEG_BYTES);
        w.screen_k = take(&cur, 4);
        w.step_upload_bytes = (cur + 255) & ~@as(usize, 255);
        w.emb = take(&cur, R * N_EMBD * 4);
        w.R = take(&cur, R * HC_DIM * 4);
        w.mixed = take(&cur, R * N_EMBD * 4);
        w.bo = take(&cur, R * N_EMBD * 4);
        w.inj = take(&cur, R * HC * 4);
        w.inj2 = take(&cur, R * HC * 4);
        w.xq = take(&cur, R * (GDN_ZV / 32) * Q8_1_BLOCK_BYTES);
        w.sh_xq = take(&cur, R * (N_EMBD / 32) * Q8_1_BLOCK_BYTES);
        const hc_tile: usize = @min(R, MAX_DECODE_BATCH);
        w.hc_codes = take(&cur, hc_tile * HC_DIM);
        w.hc_controls = take(&cur, hc_tile * (16 * 5 + 1) * 4);
        w.hc_staged = take(&cur, 2 * HC_DIM * 4);
        w.hc_norm = take(&cur, hc_tile * HC_DIM * 2);
        w.hc_partials = take(&cur, HC_LR * 16 * hc_tile * 4);
        w.qkv_L = take(&cur, N_GDN_LAYERS * R * GDN_C * 4);
        w.z = take(&cur, R * GDN_ZV * 4);
        w.gdn_h_L = take(&cur, N_GDN_LAYERS * R * GDN_C * 4);
        w.gdn_gate_L = take(&cur, N_GDN_LAYERS * R * GDN_HV * 4);
        w.gdn_beta_L = take(&cur, N_GDN_LAYERS * R * GDN_HV * 4);
        w.gdn_gab = take(&cur, 2 * R * GDN_HV * 4);
        w.gdn_y = take(&cur, R * GDN_ZV * 4);
        w.mid_abv = take(&cur, GDN_HV * 2 * MAX_VERIFY_T * 4);
        w.ple_key = take(&cur, R * HC_DIM * 4);
        w.ple_val = take(&cur, R * N_EMBD * 4);
        w.ple_scratch = take(&cur, 2 * R * HC_DIM * 4);
        w.ple_work = take(&cur, R * PLE_HIST_LEN * HC_DIM * 4);
        w.ple_hist_snap = take(&cur, R * PLE_HIST_LEN * HC_DIM * 4);
        w.qfull = take(&cur, R * QSA_NH * 2 * QSA_HD * 4);
        w.qcur = take(&cur, R * QSA_NH * QSA_HD * 4);
        w.kcur = take(&cur, R * QSA_NKV * QSA_HD * 4);
        w.vcur = take(&cur, R * QSA_NKV * QSA_HD * 4);
        w.qidx = take(&cur, R * QSA_IQ * QSA_ID * 4);
        w.idx_raw_L = take(&cur, N_QSA_LAYERS * R * QSA_ID * 4);
        w.idx_tail_snap_L = take(&cur, N_QSA_LAYERS * MAX_CONCURRENT_SLOTS * (QSA_IDX_BLOCK - 1) * QSA_ID * 4);
        w.qsa_scores = take(&cur, R * max_blocks * 4);
        w.qsa_sel = take(&cur, R * QSA_CAP * 4);
        w.qsa_attn_scratch = take(&cur, R * QSA_ATTN_SCRATCH_STRIDE * 4);
        w.qsa_attn_out = take(&cur, R * QSA_NH * QSA_HD * 4);
        w.qsa_attn_gated = take(&cur, R * QSA_NH * QSA_HD * 4);
        w.router_logits = take(&cur, R * N_EXPERT * 4);
        w.router_ids = take(&cur, R * K_USED * 4);
        w.router_w = take(&cur, R * K_USED * 4);
        w.plan = take(&cur, 16384);
        w.sh_gate = take(&cur, R * FF_SHARED * 4);
        w.sh_up = take(&cur, R * FF_SHARED * 4);
        w.sh_g = take(&cur, R * 4);
        w.shared_out = take(&cur, R * N_EMBD * 4);
        w.xh16 = take(&cur, R * N_EMBD * 2);
        w.hit_scratch = take(&cur, R * K_USED * FF_EXP * 2);
        w.parts = take(&cur, R * K_USED * N_EMBD * 4);
        w.head_mixed = take(&cur, R * N_EMBD * 4);
        w.head_w8_x = take(&cur, R * N_EMBD);
        w.head_w8_s = take(&cur, R * 4);
        w.head_logits = take(&cur, R * N_VOCAB * 4);
        w.head_vscratch = take(&cur, 262144);
        w.out_tok = take(&cur, R * 4);
        w.sampler_cand = take(&cur, R * 64 * 64 * 8);
        w.sampler_done = take(&cur, R * 4);
        w.sampler_row_params = take(&cur, R * SAMPLER_PARAMS_BYTES);
        w.commit_ctl = take(&cur, 32 * 11 * 4);
        w.commit_data = take(&cur, MAX_CONCURRENT_SLOTS * (2 + MAX_VERIFY_T) * 4 + 512);
        w.total = (cur + 4095) & ~@as(usize, 4095);
        return w;
    }
};

/// Single-owner MTP drafter workspace layout shared verbatim between `routes/cuda/plan.zig`
/// (exact memory planning) and `src/cuda_mtp.zig` (`MtpDrafter.work_buf`).
pub const MtpWorkOffsets = struct {
    const N_EMBD: usize = SUPPORTED_HIDDEN_SIZE;
    const HC: usize = SUPPORTED_HC_COUNT;
    const HC_DIM: usize = N_EMBD * HC;
    const HC_LR: usize = SUPPORTED_HC_LOWRANK;
    const QSA_NH: usize = SUPPORTED_Q_HEADS;
    const QSA_NKV: usize = SUPPORTED_KV_HEADS;
    const QSA_HD: usize = SUPPORTED_HEAD_DIM;
    const QSA_STEP_COUNT: usize = 4;
    const N_EXPERT: usize = SUPPORTED_MOE_EXPERTS;
    const K_USED: usize = SUPPORTED_MOE_TOPK;
    const FF_EXP: usize = SUPPORTED_MOE_INTER;
    const FF_SHARED: usize = SUPPORTED_SHARED_INTER;
    const N_VOCAB: usize = SUPPORTED_VOCAB_SIZE;
    const Q8_1_BLOCK_BYTES: usize = 36;

    tok: usize,
    step: usize,
    pos: usize,
    row: usize,
    Rin: usize,
    R: usize,
    emb: usize,
    en: usize,
    e2: usize,
    hn: usize,
    h2: usize,
    mixed: usize,
    inj: usize,
    inj2: usize,
    xq: usize,
    xq2: usize,
    hc_codes: usize,
    hc_controls: usize,
    hc_staged: usize,
    hc_norm: usize,
    hc_partials: usize,
    qfull: usize,
    qcur: usize,
    kcur: usize,
    vcur: usize,
    attn: usize,
    attn32: usize,
    attn_scratch: usize,
    bo: usize,
    logits: usize,
    w: usize,
    ids: usize,
    shared: usize,
    parts: usize,
    y: usize,
    sample: usize,
    hit_slot: usize,
    hit_dst: usize,
    hit_count: usize,
    grp_ptr: usize,
    grp_start: usize,
    grp_counts: usize,
    hit_xq: usize,
    hit_xs: usize,
    hit_gu: usize,
    hit_h_q8: usize,
    hit_h_scales: usize,
    sh_gate: usize,
    sh_up: usize,
    sh_g: usize,
    w8_x: usize,
    w8_s: usize,
    head_logits: usize,
    out_ids: usize,
    probs: usize,
    dummy_inj: usize,
    total: usize,

    pub fn compute(attn_scratch_stride: usize) MtpWorkOffsets {
        var cur: usize = 0;
        const take = struct {
            fn f(c: *usize, bytes: usize) usize {
                const a = (c.* + 255) & ~@as(usize, 255);
                c.* = a + bytes;
                return a;
            }
        }.f;
        const R2 = 2 * MAX_VERIFY_T;
        var o: MtpWorkOffsets = undefined;
        o.tok = take(&cur, MAX_VERIFY_T * 4);
        o.step = take(&cur, R2 * QSA_STEP_COUNT * 4);
        o.pos = take(&cur, R2 * QSA_NH * 4);
        o.row = take(&cur, 64);
        o.Rin = take(&cur, MAX_VERIFY_T * HC_DIM * 4);
        o.R = take(&cur, MAX_VERIFY_T * HC_DIM * 4);
        o.emb = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
        o.en = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
        o.e2 = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
        o.hn = take(&cur, MAX_VERIFY_T * HC_DIM * 4);
        o.h2 = take(&cur, MAX_VERIFY_T * HC_DIM * 4);
        o.mixed = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
        o.inj = take(&cur, MAX_VERIFY_T * HC * 4);
        o.inj2 = take(&cur, MAX_VERIFY_T * HC * 4);
        o.xq = take(&cur, MAX_VERIFY_T * (QSA_NH * QSA_HD / 32) * Q8_1_BLOCK_BYTES);
        o.xq2 = take(&cur, MAX_VERIFY_T * (QSA_NH * QSA_HD / 32) * Q8_1_BLOCK_BYTES);
        o.hc_codes = take(&cur, MAX_VERIFY_T * HC_DIM);
        o.hc_controls = take(&cur, MAX_VERIFY_T * (16 * 5 + 1) * 4);
        o.hc_staged = take(&cur, 4 * HC_DIM * 4);
        o.hc_norm = take(&cur, MAX_VERIFY_T * HC_DIM * 2);
        o.hc_partials = take(&cur, HC_LR * 16 * MAX_VERIFY_T * 4);
        o.qfull = take(&cur, MAX_VERIFY_T * QSA_NH * 2 * QSA_HD * 4);
        o.qcur = take(&cur, MAX_VERIFY_T * QSA_NH * QSA_HD * 4);
        o.kcur = take(&cur, MAX_VERIFY_T * QSA_NKV * QSA_HD * 4);
        o.vcur = take(&cur, MAX_VERIFY_T * QSA_NKV * QSA_HD * 4);
        o.attn = take(&cur, MAX_VERIFY_T * QSA_NH * QSA_HD * 4);
        o.attn32 = take(&cur, MAX_VERIFY_T * QSA_NH * QSA_HD * 4);
        o.attn_scratch = take(&cur, attn_scratch_stride * 4);
        o.bo = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
        o.logits = take(&cur, MAX_VERIFY_T * N_EXPERT * 4);
        o.w = take(&cur, MAX_VERIFY_T * K_USED * 4);
        o.ids = take(&cur, MAX_VERIFY_T * K_USED * 4);
        o.shared = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
        o.parts = take(&cur, MAX_VERIFY_T * K_USED * N_EMBD * 4);
        o.y = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
        o.sample = take(&cur, MAX_VERIFY_T * N_EMBD * 4);
        o.hit_slot = take(&cur, MAX_VERIFY_T * K_USED * 4);
        o.hit_dst = take(&cur, MAX_VERIFY_T * K_USED * 4);
        o.hit_count = take(&cur, 16);
        o.grp_ptr = take(&cur, MAX_VERIFY_T * K_USED * 8);
        o.grp_start = take(&cur, (MAX_VERIFY_T * K_USED + 1) * 4);
        o.grp_counts = take(&cur, 16);
        o.hit_xq = take(&cur, MAX_VERIFY_T * (N_EMBD / 32) * 34);
        o.hit_xs = take(&cur, MAX_VERIFY_T * (N_EMBD / 32) * 4);
        o.hit_gu = take(&cur, K_USED * 2 * FF_EXP * 4);
        o.hit_h_q8 = take(&cur, K_USED * (FF_EXP / 32) * 34);
        o.hit_h_scales = take(&cur, K_USED * (FF_EXP / 32) * 4);
        o.sh_gate = take(&cur, FF_SHARED * 4);
        o.sh_up = take(&cur, FF_SHARED * 4);
        o.sh_g = take(&cur, 16);
        o.w8_x = take(&cur, MAX_VERIFY_T * N_EMBD);
        o.w8_s = take(&cur, MAX_VERIFY_T * 4);
        o.head_logits = take(&cur, N_VOCAB * 4);
        o.out_ids = take(&cur, (MAX_VERIFY_T + 4) * 4);
        o.probs = take(&cur, (MAX_VERIFY_T + 4) * 4);
        o.dummy_inj = take(&cur, HC * 4);
        o.total = (cur + 255) & ~@as(usize, 255);
        return o;
    }
};

/// Exact byte size of `CudaExecutor.work_buf` from single-owner `DecodeWorkOffsets.compute`.
pub fn decodeWorkspaceBytes(max_blocks: u64, max_work_rows: usize) u64 {
    return @intCast(DecodeWorkOffsets.compute(@intCast(max_blocks), max_work_rows).total);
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
    fixed_weights_vram_bytes: u64,
    min_expert_stream_vram_bytes: u64,
    per_slot_vram_bytes: u64,
    slot_state_vram_bytes: u64,
    decode_scratch_vram_bytes: u64,
    prefill_scratch_vram_bytes: u64,
    mtp_vram_bytes: u64,
    host_pinned_emb_bytes: u64,
    host_ple_mmap_bytes: u64,
    total_vram_bytes: u64,
    min_streamable_vram_bytes: u64,
    total_host_bytes: u64,
};

/// Exact per-buffer upfront GPU & host-budget `MemoryPlan` built directly from the opened `.basalt`
/// section sizes, `DecodeWorkOffsets`, `PrefillOffsets`, and `MtpWorkOffsets` — zero hardcoded
/// weight or scratch estimates.
///
/// Every `.device_local` buffer allocated by `CudaExecutor`, `PrefillState`, and `MtpDrafter` is
/// added individually via `MemoryPlan.add`, so post-load `plan.verify(&reserved)` checks every
/// live `qs.Buffer.len` against the plan non-circularly.
///
/// On unified-memory devices (`shared_memory = true`, e.g. DGX Spark GB10), the host-resident
/// Q8_0 embedding table and IQ4_NL PLE mmap table (~12 GiB) are added to `.ple_cache` (kind
/// `host_budget`), so `plan.loadBytes()` counts them against the unified memory budget while
/// discrete GPUs (`shared_memory = false`) keep them outside VRAM `loadBytes()`.
pub fn buildMemoryPlanExact(
    cfg: config.Config,
    sections_opt: ?basalt_pack.SectionBytes,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
    prefill_chunk: u32,
    drafter_window: u32,
    shared_memory: bool,
) memory_plan.Error!memory_plan.MemoryPlan {
    if (max_concurrent == 0 or max_concurrent > MAX_CONCURRENT_SLOTS) {
        return error.SizeOverflow;
    }
    const sec = sections_opt orelse PUBLISHED_QWEN4_SECTIONS;
    const ctx: u64 = @max(context_window, 1);
    const slots: u64 = @max(max_concurrent, 1);
    const n_full: u64 = 10;
    const n_gdn: u64 = 30;
    const total_exp_slots: u64 = @as(u64, cfg.num_hidden_layers) * @as(u64, cfg.num_experts);
    const emb_hot_bytes: u64 = @min(sec.emb, @as(u64, EMB_HOT_ROWS) * ((@as(u64, cfg.hidden_size) / 32) * 34));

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
    const qsa_slot_bytes: u64 = n_full * qsa_layer_stride;
    const ple_slot_bytes: u64 = 9 * 4 * @as(u64, cfg.hidden_size) * 4;

    const eff_chunk: usize = @min(@max(@as(usize, prefill_chunk), 1), @as(usize, MAX_PREFILL_CHUNK));
    const max_work_rows = maxWorkRowsForSlots(@intCast(slots));
    const decode_work_bytes: u64 = decodeWorkspaceBytes(max_blocks, max_work_rows);
    const prefill_work_bytes: u64 = @intCast(PrefillOffsets.compute(eff_chunk, @intCast(max_blocks)).total);

    var plan = try memory_plan.MemoryPlan.init(4096, shared_memory);

    // 1. `.weights` (every `.device_local` weight & residency buffer in `CudaExecutor`).
    try plan.add(.weights, sec.dense);
    try plan.add(.weights, sec.dense_i8);
    try plan.add(.weights, sec.hc_fp8);
    try plan.add(.weights, sec.head_i8);
    try plan.add(.weights, emb_hot_bytes);
    try plan.add(.weights, sec.experts);
    try plan.add(.weights, total_exp_slots * @sizeOf(i32)); // d_res_buf
    try plan.add(.weights, total_exp_slots * @sizeOf(u64)); // slot_off_buf

    // 2. `.slot_state` (shared page table, per-slot GDN/QSA/PLE state, and segmented slot tables).
    try plan.add(.slot_state, n_pages * @sizeOf(i32)); // qsa_page_table_buf
    for (0..@as(usize, @intCast(slots))) |_| {
        try plan.add(.slot_state, gdn_slot_bytes); // gdn_state_buf
        try plan.add(.slot_state, qsa_slot_bytes); // qsa_state_buf
        try plan.add(.slot_state, ple_slot_bytes); // ple_hist_buf
    }
    try plan.add(.slot_state, n_full * slots * QSA_SEG_SLOT_BYTES); // d_qsa_slots_buf
    try plan.add(.slot_state, slots * @sizeOf(u64)); // d_ple_slots_buf

    // 3. `.scratch` (`CudaExecutor.work_buf` + `PrefillState.buf`).
    try plan.add(.scratch, decode_work_bytes);
    try plan.add(.scratch, prefill_work_bytes);

    // 4. `.drafter` (every `.device_local` buffer in `MtpDrafter`).
    if (include_mtp and sec.mtp_dense > 0 and sec.mtp_experts > 0) {
        const eff_win: u32 = if (drafter_window > 0 and drafter_window < @as(u32, @intCast(ctx)))
            drafter_window
        else
            0;
        const ring_cells: u64 = mtpRingCells(@intCast(ctx), if (eff_win > 0) eff_win else @intCast(ctx));
        const ring_pages: u64 = (ring_cells + 3) / 4;
        const kv_code_bytes = alignUp(ring_pages * 2 * 4 * 256, 256);
        const kv_scale_bytes = alignUp(ring_pages * 2 * 4 * 4 * 2, 256);
        const kv_total: u64 = 2 * kv_code_bytes + 2 * kv_scale_bytes;
        const cap_basis: u64 = if (eff_win > 0) eff_win else ctx;
        const cap: u64 = @max(@as(u64, 8192), alignUp(cap_basis, 64));
        const attn_scratch_stride: usize = @intCast(((cap + 63) / 64) * SUPPORTED_Q_HEADS * (SUPPORTED_HEAD_DIM + 2));
        const mtp_work_bytes: u64 = @intCast(MtpWorkOffsets.compute(attn_scratch_stride).total);
        const mtp_pf_dev_bytes: u64 = @as(u64, eff_chunk) * MTP_PF_INTS_PER_ROW * @sizeOf(i32);

        try plan.add(.drafter, sec.mtp_dense); // dense_buf
        try plan.add(.drafter, sec.mtp_experts); // experts_buf
        try plan.add(.drafter, kv_total); // kv_buf
        try plan.add(.drafter, n_pages * @sizeOf(i32)); // mtp_page_table_buf
        if (slots > 1) {
            try plan.add(.drafter, slots * kv_total); // kv_stores_buf
            try plan.add(.drafter, slots * MAX_VERIFY_T * SUPPORTED_HC_COUNT * SUPPORTED_HIDDEN_SIZE * @sizeOf(f32)); // slot_pend_r_buf
        }
        try plan.add(.drafter, cap * @sizeOf(i32)); // ident_buf
        try plan.add(.drafter, mtp_work_bytes); // work_buf
        if (sec.mtp_draft_vocab > 0) {
            try plan.add(.drafter, sec.mtp_draft_vocab + MTP_DRAFT_CTX_ROWS * @sizeOf(i32)); // dvocab_buf
        }
        try plan.add(.drafter, mtp_pf_dev_bytes); // pf_dev_buf (pre-allocated at init)
    }

    // 5. `.ple_cache` (`host_budget`): full Q8_0 embeddings + IQ4_NL PLE mmap (~12 GiB).
    // Counts against `loadBytes()` on unified-memory GPUs (`shared_memory = true`, e.g. GB10)
    // and stays off the VRAM budget on discrete GPUs (`shared_memory = false`).
    try plan.add(.ple_cache, sec.emb);
    if (cfg.has_ple and sec.ple > 0) {
        try plan.add(.ple_cache, sec.ple);
    }

    // 6. `.staging` (`host`): small host-pinned IO/PLE staging buffers.
    const pf_ple_stage: u64 = @as(u64, eff_chunk) * SUPPORTED_HIDDEN_SIZE * @sizeOf(f32);
    try plan.add(.staging, pf_ple_stage);

    return plan;
}

/// Single-owner upfront byte breakdown helper (uses exact `buildMemoryPlanExact`).
pub fn computeCudaMemoryBreakdownWithOptions(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
    prefill_chunk: u32,
    drafter_window: u32,
) CudaMemoryBreakdown {
    const plan = buildMemoryPlanExact(
        cfg,
        null,
        context_window,
        max_concurrent,
        include_mtp,
        prefill_chunk,
        drafter_window,
        false,
    ) catch unreachable;
    const ctx: u64 = @max(context_window, 1);
    const max_blocks: u64 = ctx / 4 + 2;
    const slots: u64 = @max(max_concurrent, 1);
    const eff_chunk: usize = @min(@max(@as(usize, prefill_chunk), 1), @as(usize, MAX_PREFILL_CHUNK));
    const decode_scratch: u64 = alignUp(decodeWorkspaceBytes(max_blocks, maxWorkRowsForSlots(@intCast(slots))), 4096);
    const prefill_scratch: u64 = alignUp(@intCast(PrefillOffsets.compute(eff_chunk, @intCast(max_blocks)).total), 4096);
    const full_emb_host: u64 = alignUp(PUBLISHED_QWEN4_SECTIONS.emb, 4096);
    const ple_host: u64 = if (cfg.has_ple) alignUp(PUBLISHED_QWEN4_SECTIONS.ple, 4096) else 0;
    const per_slot_vram = if (slots > 0) plan.bytes(.slot_state) / slots else 0;
    const exp_aligned = alignUp(PUBLISHED_QWEN4_SECTIONS.experts, 4096);
    const fixed_weights_vram = plan.bytes(.weights) -| exp_aligned;
    const min_expert_stream_vram = alignUp(MIN_RESIDENT_EXPERTS * EXPERT_BLOB_BYTES, 4096);
    const min_streamable = fixed_weights_vram + min_expert_stream_vram + plan.bytes(.slot_state) + plan.bytes(.scratch) + plan.bytes(.drafter);
    return .{
        .weights_vram_bytes = plan.bytes(.weights),
        .fixed_weights_vram_bytes = fixed_weights_vram,
        .min_expert_stream_vram_bytes = min_expert_stream_vram,
        .per_slot_vram_bytes = per_slot_vram,
        .slot_state_vram_bytes = plan.bytes(.slot_state),
        .decode_scratch_vram_bytes = decode_scratch,
        .prefill_scratch_vram_bytes = prefill_scratch,
        .mtp_vram_bytes = plan.bytes(.drafter),
        .host_pinned_emb_bytes = full_emb_host,
        .host_ple_mmap_bytes = ple_host,
        .total_vram_bytes = plan.loadBytes(),
        .min_streamable_vram_bytes = min_streamable,
        .total_host_bytes = full_emb_host + ple_host,
    };
}

pub const CudaMemoryPlanResult = struct {
    plan: memory_plan.MemoryPlan,
    min_plan: memory_plan.MemoryPlan,
    fit: memory_plan.quickplan.SlabFit,
    effective_budget: ?u64,
};

/// Exact per-buffer GPU byte sizes measured from the opened `.basalt` header and exact workspace
/// offset calculators before allocating any GPU buffer (`CudaExecutor.initWithPlan` & `load_bytes`).
/// Each non-zero entry is added individually via `MemoryPlan.add` so `plan.verify(&reserved)`
/// checks every real `qs.Buffer.len` against the plan with zero tautology (#362 B2).
pub const ExactGpuSpec = struct {
    weights_bufs: []const u64,
    slot_state_bufs: []const u64,
    scratch_bufs: []const u64,
    drafter_bufs: []const u64,
    streaming_meta_bufs: []const u64,
    host_emb_bytes: u64,
    host_ple_bytes: u64,
    /// Load-time transient pinned staging (2 x 64 MiB) + persistent `host_io` + `ple_emb_buf`.
    /// Counted in `.ple_cache` (`.host_budget`) on unified memory (`shared_memory == true`).
    unified_staging_bytes: u64 = 0,
};

/// Value-owning storage for `ExactGpuSpec` built by the single shared `buildExactGpuSpec`
/// called by BOTH `load_bytes` and `CudaExecutor.initWithPlan` (#362 B1/B2).
pub const ExactGpuSpecBuf = struct {
    weights_bufs: [7]u64 = @splat(0),
    slot_state_bufs: [3 + 3 * MAX_CONCURRENT_SLOTS]u64 = @splat(0),
    slot_state_len: usize = 0,
    scratch_bufs: [2]u64 = @splat(0),
    drafter_bufs: [12]u64 = @splat(0),
    drafter_len: usize = 0,
    streaming_meta_bufs: [2]u64 = @splat(0),
    host_emb_bytes: u64 = 0,
    host_ple_bytes: u64 = 0,
    unified_staging_bytes: u64 = 0,
    has_mtp: bool = false,

    pub fn spec(self: *const ExactGpuSpecBuf) ExactGpuSpec {
        return .{
            .weights_bufs = &self.weights_bufs,
            .slot_state_bufs = self.slot_state_bufs[0..self.slot_state_len],
            .scratch_bufs = &self.scratch_bufs,
            .drafter_bufs = self.drafter_bufs[0..self.drafter_len],
            .streaming_meta_bufs = &self.streaming_meta_bufs,
            .host_emb_bytes = self.host_emb_bytes,
            .host_ple_bytes = self.host_ple_bytes,
            .unified_staging_bytes = self.unified_staging_bytes,
        };
    }
};

/// Single-owner builder of exact per-buffer GPU & host-budget byte sizes from `SectionBytes`,
/// used verbatim by BOTH `load_bytes` and `CudaExecutor.initWithPlan` so both paths always
/// size non-published packs and MTP-absent packs identically.
pub fn buildExactGpuSpec(
    cfg: config.Config,
    sections: basalt_pack.SectionBytes,
    include_mtp_cfg: bool,
    context_window: u32,
    max_concurrent: u32,
    prefill_chunk: u32,
    drafter_window: u32,
) ExactGpuSpecBuf {
    var out: ExactGpuSpecBuf = .{};
    const max_slots: usize = @max(@as(usize, max_concurrent), 1);
    const max_cells: usize = @max(@as(usize, context_window), 1);
    const total_slots: u64 = @as(u64, cfg.num_hidden_layers) * @as(u64, cfg.num_experts);
    const emb_row_bytes: u64 = (@as(u64, SUPPORTED_HIDDEN_SIZE) / 32) * 34;
    const emb_hot_bytes: u64 = @min(sections.emb, @as(u64, EMB_HOT_ROWS) * emb_row_bytes);

    out.weights_bufs = .{
        sections.dense,
        sections.dense_i8,
        sections.hc_fp8,
        sections.head_i8,
        emb_hot_bytes,
        total_slots * @sizeOf(i32),
        total_slots * @sizeOf(u64),
    };

    const qsa_page_size: usize = QSA_PAGE_SIZE;
    const qsa_idx_block: usize = QSA_IDX_BLOCK;
    const qsa_nkv: usize = SUPPORTED_KV_HEADS;
    const qsa_hd: usize = SUPPORTED_HEAD_DIM;
    const qsa_id: usize = SUPPORTED_QSA_HEAD_DIM;
    const n_qsa_layers: usize = 10;
    const n_gdn_layers: usize = 30;
    const gdn_state_bytes: usize = GDN_STATE_BYTES;
    const ple_hist_bytes: usize = PLE_HIST_LEN * (SUPPORTED_HIDDEN_SIZE * SUPPORTED_HC_COUNT) * @sizeOf(f32);

    const n_pages: usize = (max_cells + qsa_page_size - 1) / qsa_page_size;
    const max_blocks: usize = max_cells / qsa_idx_block + 2;
    const kv_q_bytes = n_pages * qsa_nkv * qsa_page_size * qsa_hd;
    const kv_s_bytes = n_pages * qsa_nkv * qsa_page_size * (qsa_hd / 64) * 2;
    const idx_tail_bytes = (qsa_idx_block - 1) * qsa_id * 4;
    const idx_dead_bytes = qsa_id * 4;
    const idx_pooled_bytes = max_blocks * qsa_id * 4;
    const idx_bpos_bytes = max_blocks * 4;
    const align256 = struct {
        fn f(x: usize) usize {
            return (x + 255) & ~@as(usize, 255);
        }
    }.f;
    const qsa_layer_stride =
        align256(kv_q_bytes) * 2 +
        align256(kv_s_bytes) * 2 +
        align256(idx_tail_bytes) +
        align256(idx_dead_bytes) +
        align256(idx_pooled_bytes) +
        align256(idx_bpos_bytes);

    out.slot_state_bufs[out.slot_state_len] = n_pages * @sizeOf(i32);
    out.slot_state_len += 1;
    out.slot_state_bufs[out.slot_state_len] = n_qsa_layers * max_slots * QSA_SEG_SLOT_BYTES;
    out.slot_state_len += 1;
    out.slot_state_bufs[out.slot_state_len] = max_slots * @sizeOf(u64);
    out.slot_state_len += 1;
    for (0..max_slots) |_| {
        out.slot_state_bufs[out.slot_state_len] = n_gdn_layers * gdn_state_bytes;
        out.slot_state_len += 1;
        out.slot_state_bufs[out.slot_state_len] = n_qsa_layers * qsa_layer_stride;
        out.slot_state_len += 1;
        out.slot_state_bufs[out.slot_state_len] = ple_hist_bytes;
        out.slot_state_len += 1;
    }

    const max_work_rows: usize = maxWorkRowsForSlots(@intCast(max_slots));
    const wo = DecodeWorkOffsets.compute(max_blocks, max_work_rows);
    const eff_chunk: usize = @min(@max(@as(usize, prefill_chunk), 1), MAX_PREFILL_CHUNK);
    const po = PrefillOffsets.compute(eff_chunk, max_blocks);
    out.scratch_bufs = .{ wo.total, po.total };

    const has_mtp = include_mtp_cfg and sections.mtp_dense > 0 and sections.mtp_experts > 0;
    out.has_mtp = has_mtp;
    if (has_mtp) {
        out.drafter_bufs[out.drafter_len] = sections.mtp_dense;
        out.drafter_len += 1;
        out.drafter_bufs[out.drafter_len] = @as(u64, SUPPORTED_MOE_EXPERTS) * basalt_pack.QWEN4_MTP_Q2_BLOB_BYTES;
        out.drafter_len += 1;

        const eff_win: u32 = if (drafter_window > 0 and drafter_window < max_cells) drafter_window else 0;
        const ring_cells: usize = mtpRingCells(@intCast(max_cells), if (eff_win > 0) eff_win else @intCast(max_cells));
        const ring_pages: usize = (ring_cells + qsa_page_size - 1) / qsa_page_size;
        const mtp_kv_code = align256(ring_pages * qsa_nkv * qsa_page_size * qsa_hd);
        const mtp_kv_scale = align256(ring_pages * qsa_nkv * qsa_page_size * (qsa_hd / 64) * 2);
        const mtp_kv_total = 2 * mtp_kv_code + 2 * mtp_kv_scale;
        out.drafter_bufs[out.drafter_len] = mtp_kv_total;
        out.drafter_len += 1;

        const logical_pages: usize = (max_cells + qsa_page_size - 1) / qsa_page_size;
        out.drafter_bufs[out.drafter_len] = logical_pages * @sizeOf(i32);
        out.drafter_len += 1;

        if (max_slots > 1) {
            out.drafter_bufs[out.drafter_len] = max_slots * mtp_kv_total;
            out.drafter_len += 1;
            out.drafter_bufs[out.drafter_len] = max_slots * MAX_VERIFY_T * (SUPPORTED_HIDDEN_SIZE * SUPPORTED_HC_COUNT) * @sizeOf(f32);
            out.drafter_len += 1;
        }

        const cap_basis: usize = if (eff_win > 0) eff_win else max_cells;
        const cap: usize = @max(@as(usize, 8192), (cap_basis + 63) & ~@as(usize, 63));
        const attn_scratch_stride: usize = ((cap + 63) / 64) * SUPPORTED_Q_HEADS * (qsa_hd + 2);
        out.drafter_bufs[out.drafter_len] = cap * 4;
        out.drafter_len += 1;
        out.drafter_bufs[out.drafter_len] = MtpWorkOffsets.compute(attn_scratch_stride).total;
        out.drafter_len += 1;

        if (sections.mtp_draft_vocab > 0) {
            const n_raw: usize = @intCast(sections.mtp_draft_vocab / 4);
            out.drafter_bufs[out.drafter_len] = (n_raw + MTP_DRAFT_CTX_ROWS) * 4;
            out.drafter_len += 1;
        }
        const pf_dev_cap: usize = @max(eff_chunk, 1) * MTP_PF_INTS_PER_ROW;
        out.drafter_bufs[out.drafter_len] = pf_dev_cap * @sizeOf(i32);
        out.drafter_len += 1;
    }

    out.streaming_meta_bufs = .{
        SUPPORTED_MOE_EXPERTS * @sizeOf(u64),
        SUPPORTED_MOE_EXPERTS * @sizeOf(u64),
    };
    out.host_emb_bytes = sections.emb;
    out.host_ple_bytes = sections.ple;

    // Unified-memory pinned staging + persistent host_io + prefill PLE staging buffer:
    // Load-time transient staging is 2 x 64 MiB (CudaExecutor) followed by 2 x 32 MiB (MtpDrafter)
    // sequentially -> 128 MiB peak.
    const align4k = struct {
        fn f(v: usize) usize {
            return (v + 4095) & ~@as(usize, 4095);
        }
    }.f;
    const hio_sampler_params: usize = align4k(wo.step_upload_bytes);
    const hio_commit: usize = align4k(hio_sampler_params + max_work_rows * SAMPLER_PARAMS_BYTES);
    const hio_out_tok: usize = align4k(hio_commit + MAX_CONCURRENT_SLOTS * (2 + MAX_VERIFY_T) * 4 + 512);
    const hio_out_sampled: usize = align4k(hio_out_tok + max_work_rows * 4);
    const hio_total: usize = align4k(hio_out_sampled + max_work_rows * 4);
    const ple_emb_bytes: usize = eff_chunk * SUPPORTED_HIDDEN_SIZE * @sizeOf(f32);
    const mtp_hio_bytes: usize = if (has_mtp) 4096 else 0;
    const load_staging_peak: usize = 2 * (64 << 20);
    out.unified_staging_bytes = load_staging_peak + hio_total + ple_emb_bytes + mtp_hio_bytes;

    return out;
}

pub const PlanError = memory_plan.Error || memory_plan.quickplan.SlabFitError;

/// Formats a refusal message carrying exact sizes from `quickplan.overBudget` and explicitly
/// naming which limit bound (`memory_budget`, `device_ceiling`, or `free_vram`, including `0`).
pub fn formatCudaBudgetRefusal(
    buf: []u8,
    min_plan: *const memory_plan.MemoryPlan,
    user_budget: ?u64,
    device_ceiling: ?u64,
    device_free: ?u64,
) []const u8 {
    const eff = memory_plan.quickplan.effectiveBudget(user_budget, device_ceiling, device_free);
    const reason: []const u8 = blk: {
        if (device_free) |df| {
            if (eff != null and df == eff.?) {
                if (df == 0) break :blk "free_vram=0";
                break :blk "free_vram";
            }
        }
        if (user_budget) |ub| {
            if (eff != null and ub == eff.?) break :blk "memory_budget";
        }
        if (device_ceiling) |dc| {
            if (eff != null and dc == eff.?) break :blk "device_ceiling";
        }
        break :blk "memory_limit";
    };
    var over_buf: memory_plan.quickplan.MessageBuffer = undefined;
    if (memory_plan.quickplan.overBudget(.before_open, min_plan.loadBytes(), eff, &over_buf)) |msg| {
        return std.fmt.bufPrint(buf, "qwen4 cuda ({s}): {s}", .{ reason, msg }) catch msg;
    }
    const min_mib = (min_plan.loadBytes() + (1 << 20) - 1) >> 20;
    const lim_mib = (eff orelse 0) >> 20;
    return std.fmt.bufPrint(buf, "qwen4 cuda ({s}): minimum streamable footprint needs {d} MiB, limit is {d} MiB", .{ reason, min_mib, lim_mib }) catch "qwen4 cuda memory budget exceeded";
}

/// Computes the exact minimum-streamable `MemoryPlan` (`MIN_RESIDENT_EXPERTS` = 1 full layer)
/// matching `planCudaMemory.min_plan` so `load_bytes` and `open` report identical minimums (#362 B1).
pub fn computeCudaMinPlan(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
    prefill_chunk: u32,
    drafter_window: u32,
    shared_memory: bool,
) memory_plan.Error!memory_plan.MemoryPlan {
    if (max_concurrent == 0 or max_concurrent > MAX_CONCURRENT_SLOTS) return error.SizeOverflow;
    const bd = computeCudaMemoryBreakdownWithOptions(
        cfg,
        context_window,
        max_concurrent,
        include_mtp,
        prefill_chunk,
        drafter_window,
    );
    var min_plan = try memory_plan.MemoryPlan.init(4096, shared_memory);
    try min_plan.add(.weights, bd.fixed_weights_vram_bytes);
    try min_plan.add(.slot_state, bd.slot_state_vram_bytes);
    try min_plan.add(.scratch, bd.decode_scratch_vram_bytes + bd.prefill_scratch_vram_bytes);
    try min_plan.add(.drafter, bd.mtp_vram_bytes);
    try min_plan.add(.ple_cache, bd.host_pinned_emb_bytes + bd.host_ple_mmap_bytes);
    const min_pool_bytes = memory_plan.quickplan.arenaBytes(MIN_RESIDENT_EXPERTS * EXPERT_BLOB_BYTES, 4096) orelse return error.SizeOverflow;
    try min_plan.add(.weights, min_pool_bytes);
    try min_plan.add(.weights, STREAMING_GPU_META_BYTES);
    try min_plan.add(.staging, STREAMING_HOST_STAGING_BYTES);
    return min_plan;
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

/// Single-owner CUDA memory & elastic expert-slab planner backed strictly by `quickplan`.
///
/// Consistency invariant between `load_bytes` and `open` (#362 B1):
/// - Both `load_bytes` and `open` pass the same `user_budget`, `device_ceiling` (from the active
///   CUDA device ledger), and `shared_memory` (`dev.info.has_unified_memory`).
/// - Only live `device_free` (`null` during `load_bytes` before context creation; queried ONCE
///   via `cuda.memGetInfo(dev)` in `open` before allocating any fixed GPU parts) and exact `.basalt`
///   section byte counts (`exact_spec`) may differ between `load_bytes` and `open`.
pub fn planCudaMemoryWithSpec(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
    prefill_chunk: u32,
    drafter_window: u32,
    shared_memory: bool,
    user_budget: ?u64,
    device_ceiling: ?u64,
    device_free: ?u64,
    exact_spec: ?ExactGpuSpec,
    min_plan_out: ?*memory_plan.MemoryPlan,
) PlanError!CudaMemoryPlanResult {
    if (max_concurrent == 0 or max_concurrent > MAX_CONCURRENT_SLOTS) {
        return error.SizeOverflow;
    }
    const total_experts: u64 = @as(u64, cfg.num_hidden_layers) * @as(u64, cfg.num_experts);
    const eff_budget = memory_plan.quickplan.effectiveBudget(user_budget, device_ceiling, device_free);

    // Fixed plan excludes only the elastic MoE expert pool.
    // On unified memory (`shared_memory = true`), `.ple_cache` (`.host_budget`) counts in `loadBytes()`,
    // including host embeddings, host PLE, load-time pinned staging, and persistent `host_io`.
    var fixed = try memory_plan.MemoryPlan.init(4096, shared_memory);
    if (exact_spec) |spec| {
        for (spec.weights_bufs) |b| try fixed.add(.weights, b);
        for (spec.slot_state_bufs) |b| try fixed.add(.slot_state, b);
        for (spec.scratch_bufs) |b| try fixed.add(.scratch, b);
        for (spec.drafter_bufs) |b| try fixed.add(.drafter, b);
        try fixed.add(.ple_cache, spec.host_emb_bytes);
        try fixed.add(.ple_cache, spec.host_ple_bytes);
        if (spec.unified_staging_bytes > 0) {
            try fixed.add(if (shared_memory) .ple_cache else .staging, spec.unified_staging_bytes);
        }
    } else {
        const bd = computeCudaMemoryBreakdownWithOptions(
            cfg,
            context_window,
            max_concurrent,
            include_mtp,
            prefill_chunk,
            drafter_window,
        );
        try fixed.add(.weights, bd.fixed_weights_vram_bytes);
        try fixed.add(.slot_state, bd.slot_state_vram_bytes);
        try fixed.add(.scratch, bd.decode_scratch_vram_bytes + bd.prefill_scratch_vram_bytes);
        try fixed.add(.drafter, bd.mtp_vram_bytes);
        try fixed.add(.ple_cache, bd.host_pinned_emb_bytes + bd.host_ple_mmap_bytes);
    }

    // Build minimum-streamable plan (`MIN_RESIDENT_EXPERTS`) directly from `fixed` so `BelowMinSlabs`
    // refusals and `load_bytes` report the exact minimum plan the fit tested against.
    var min_plan = fixed;
    const min_pool_bytes = memory_plan.quickplan.arenaBytes(MIN_RESIDENT_EXPERTS * EXPERT_BLOB_BYTES, 4096) orelse return error.SizeOverflow;
    try min_plan.add(.weights, min_pool_bytes);
    if (exact_spec) |spec| {
        for (spec.streaming_meta_bufs) |b| try min_plan.add(.weights, b);
    } else {
        try min_plan.add(.weights, STREAMING_GPU_META_BYTES);
    }
    try min_plan.add(if (shared_memory) .ple_cache else .staging, STREAMING_HOST_STAGING_BYTES);
    if (min_plan_out) |mp_out| mp_out.* = min_plan;

    // First try full-resident fit (without streaming metadata overhead).
    const fit_initial = try memory_plan.quickplan.fitSlabs(
        &fixed.plan,
        eff_budget,
        EXPERT_BLOB_BYTES,
        total_experts,
        MIN_RESIDENT_EXPERTS,
    );

    if (!fit_initial.streaming) {
        var plan = fixed;
        try plan.add(.weights, fit_initial.pool_bytes);
        return .{
            .plan = plan,
            .min_plan = min_plan,
            .fit = fit_initial,
            .effective_budget = eff_budget,
        };
    }

    // Streaming active: include streaming GPU residency metadata and host staging in `fixed`,
    // then re-fit slabs cleanly inside `eff_budget` so `plan.verify(&reserved)` matches to the byte.
    var stream_fixed = fixed;
    if (exact_spec) |spec| {
        for (spec.streaming_meta_bufs) |b| try stream_fixed.add(.weights, b);
    } else {
        try stream_fixed.add(.weights, STREAMING_GPU_META_BYTES);
    }
    try stream_fixed.add(if (shared_memory) .ple_cache else .staging, STREAMING_HOST_STAGING_BYTES);
    const fit = try memory_plan.quickplan.fitSlabs(
        &stream_fixed.plan,
        eff_budget,
        EXPERT_BLOB_BYTES,
        total_experts,
        MIN_RESIDENT_EXPERTS,
    );
    var plan = stream_fixed;
    try plan.add(.weights, fit.pool_bytes);
    return .{
        .plan = plan,
        .min_plan = min_plan,
        .fit = fit,
        .effective_budget = eff_budget,
    };
}

pub fn planCudaMemory(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
    prefill_chunk: u32,
    drafter_window: u32,
    shared_memory: bool,
    user_budget: ?u64,
    device_ceiling: ?u64,
    device_free: ?u64,
) PlanError!CudaMemoryPlanResult {
    return planCudaMemoryWithSpec(
        cfg,
        context_window,
        max_concurrent,
        include_mtp,
        prefill_chunk,
        drafter_window,
        shared_memory,
        user_budget,
        device_ceiling,
        device_free,
        null,
        null,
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
    return buildMemoryPlanExact(
        cfg,
        null,
        context_window,
        max_concurrent,
        include_mtp,
        prefill_chunk,
        drafter_window,
        false,
    );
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
/// - Auto (`requested == null`, i.e. `prefill_chunk = 0`):
///   1. First climbs `PREFILL_CHUNKS` (`512..16384`) on the full-resident plan via `route.selectAutoPrefillChunk`.
///   2. If full-resident does not fit inside `eff_limit` (so `quickstream` expert streaming will
///      activate), climbs `STREAMING_PREFILL_CHUNKS` (`512..4096`) while preserving double-buffered prefill
///      (`>= 2 * MIN_RESIDENT_EXPERTS = 512` resident slabs) to minimize spilled PCIe DMA traffic.
pub fn chooseAutoPrefillChunkWithDevice(
    cfg: config.Config,
    sections_opt: ?basalt_pack.SectionBytes,
    context_window: u32,
    requested: ?u32,
    max_concurrent: u32,
    include_mtp: bool,
    drafter_window: u32,
    shared_memory: bool,
    user_budget: ?u64,
    device_ceiling: ?u64,
) memory_plan.Error!u32 {
    const base = @min(route.resolvePrefillChunk(requested, context_window), MAX_PREFILL_CHUNK);
    if (requested != null) return base;
    const eff_limit = memory_plan.quickplan.effectiveBudget(user_budget, device_ceiling, null) orelse
        return @min(route.PREFILL_CHUNK_WITHOUT_LIMIT, @min(@max(context_window, 1), MAX_PREFILL_CHUNK));
    if (eff_limit == 0) return base;

    const full_min = try buildMemoryPlanExact(
        cfg,
        sections_opt,
        context_window,
        max_concurrent,
        include_mtp,
        PREFILL_CHUNKS[0],
        drafter_window,
        shared_memory,
    );
    if (full_min.loadBytes() <= eff_limit) {
        const Probe = struct {
            cfg: config.Config,
            sections: ?basalt_pack.SectionBytes,
            ctx: u32,
            conc: u32,
            mtp: bool,
            win: u32,
            shared: bool,
            fn loadBytes(p: @This(), chunk: u32) memory_plan.Error!u64 {
                const plan = try buildMemoryPlanExact(p.cfg, p.sections, p.ctx, p.conc, p.mtp, chunk, p.win, p.shared);
                return plan.loadBytes();
            }
        };
        return route.selectAutoPrefillChunk(
            &PREFILL_CHUNKS,
            base,
            context_window,
            MAX_PREFILL_CHUNK,
            eff_limit,
            Probe{
                .cfg = cfg,
                .sections = sections_opt,
                .ctx = context_window,
                .conc = max_concurrent,
                .mtp = include_mtp,
                .win = drafter_window,
                .shared = shared_memory,
            },
            Probe.loadBytes,
        );
    }

    // Streaming regime: climb up to 4096 while retaining >= 2 full layers (512 experts) for double-buffered DMA.
    var best: u32 = @min(STREAMING_PREFILL_CHUNKS[0], @max(context_window, 1));
    for (STREAMING_PREFILL_CHUNKS) |cand| {
        if (cand > context_window) break;
        const spec_buf = if (sections_opt) |s|
            buildExactGpuSpec(cfg, s, include_mtp, context_window, max_concurrent, cand, drafter_window)
        else
            null;
        const planned = planCudaMemoryWithSpec(
            cfg,
            context_window,
            max_concurrent,
            include_mtp,
            cand,
            drafter_window,
            shared_memory,
            user_budget,
            device_ceiling,
            null,
            if (spec_buf) |*sb| sb.spec() else null,
            null,
        ) catch |err| switch (err) {
            error.BelowMinSlabs => break,
            error.SizeOverflow, error.InvalidSlabSpec => return error.SizeOverflow,
            else => |e| return e,
        };
        if (planned.fit.resident_slabs >= 2 * MIN_RESIDENT_EXPERTS) {
            best = cand;
        }
    }
    return best;
}

pub fn chooseAutoPrefillChunkExact(
    cfg: config.Config,
    sections_opt: ?basalt_pack.SectionBytes,
    context_window: u32,
    requested: ?u32,
    max_concurrent: u32,
    include_mtp: bool,
    drafter_window: u32,
    memory_limit_bytes: u64,
    shared_memory: bool,
) memory_plan.Error!u32 {
    return chooseAutoPrefillChunkWithDevice(
        cfg,
        sections_opt,
        context_window,
        requested,
        max_concurrent,
        include_mtp,
        drafter_window,
        shared_memory,
        memory_plan.quickplan.budgetFromOpen(memory_limit_bytes),
        null,
    );
}

pub fn chooseAutoPrefillChunk(
    cfg: config.Config,
    context_window: u32,
    requested: ?u32,
    max_concurrent: u32,
    include_mtp: bool,
    drafter_window: u32,
    memory_limit_bytes: u64,
) memory_plan.Error!u32 {
    return chooseAutoPrefillChunkExact(
        cfg,
        null,
        context_window,
        requested,
        max_concurrent,
        include_mtp,
        drafter_window,
        memory_limit_bytes,
        false,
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

    // Streaming 1M INT8-KV plan via single-owner `planCudaMemory` (`quickplan.fitSlabs`):
    // fits inside a 32 GiB GPU budget (27.44 GiB alloc ceiling), preserves 100%-resident fast path
    // when budget is null or large, refuses `device_free = 0` fail-closed, accounts `.host_budget`
    // on unified memory (`shared_memory = true`), and demonstrates read-free-first ordering.
    const plan_1m_full = try planCudaMemory(cfg, 1_048_576, 1, true, 4096, 32768, false, null, null, null);
    try std.testing.expect(!plan_1m_full.fit.streaming);
    try std.testing.expectEqual(@as(u64, 10240), plan_1m_full.fit.resident_slabs);
    try std.testing.expect(plan_1m_full.plan.loadBytes() > (31 << 30));

    const rtx5090_ceiling: u64 = 29_458_694_144;
    const plan_1m_stream = try planCudaMemory(cfg, 1_048_576, 1, true, 4096, 32768, false, rtx5090_ceiling, null, 31 << 30);
    try std.testing.expect(plan_1m_stream.fit.streaming);
    try std.testing.expect(plan_1m_stream.fit.resident_slabs >= 7000);
    try std.testing.expect(plan_1m_stream.plan.loadBytes() <= rtx5090_ceiling);
    try std.testing.expect(plan_1m_stream.plan.loadBytes() > (26 << 30));
    try std.testing.expectEqual(@as(u32, 4096), try chooseAutoPrefillChunk(cfg, 1_048_576, null, 1, true, 32768, rtx5090_ceiling));

    // Read-free-first check (#2216 review item 2): querying `device_free` BEFORE allocating fixed
    // parts yields the true slab count; reading `device_free` AFTER fixed allocations would double-
    // subtract fixed bytes and under-fit (or falsely refuse).
    const pre_alloc_free: u64 = 28 << 30;
    const fixed_1m = plan_1m_stream.plan.loadBytes() - plan_1m_stream.fit.pool_bytes;
    const read_first = try planCudaMemory(cfg, 1_048_576, 1, true, 4096, 32768, false, null, null, pre_alloc_free);
    try std.testing.expectError(
        error.BelowMinSlabs,
        planCudaMemory(cfg, 1_048_576, 1, true, 4096, 32768, false, null, null, pre_alloc_free -| fixed_1m),
    );
    try std.testing.expect(read_first.fit.resident_slabs >= 6500);

    // `device_free = 0` fails closed with `BelowMinSlabs` (never treated as unlimited).
    try std.testing.expectError(
        error.BelowMinSlabs,
        planCudaMemory(cfg, 32768, 1, true, 2048, 32768, false, null, null, 0),
    );

    // Unified memory (`shared_memory = true`, e.g. GB10) includes `.ple_cache` (`.host_budget`) in `loadBytes()`.
    const disc_32k = try planCudaMemory(cfg, 32768, 1, true, 2048, 32768, false, null, null, null);
    const unif_32k = try planCudaMemory(cfg, 32768, 1, true, 2048, 32768, true, null, null, null);
    try std.testing.expect(unif_32k.plan.loadBytes() > disc_32k.plan.loadBytes() + (10 << 30));

    // Non-circular `plan.verify(&reserved)` test (#362 B2): build `ExactGpuSpec` from independent
    // per-buffer sizes, reserve the exact same buffers independently, verify match, then prove a
    // single extra 4 KiB page fails `verify` with `.part == "weights"`.
    const spec_w = [_]u64{ 130_175_488, 1_420_887_040, 509_552_640, 353_740_800, 17_825_792, 40_960, 81_920 };
    const spec_s = [_]u64{ 1_048_576, 65_863_680, 12_436_193_280, 294_912, 16_384, 64 };
    const spec_sc = [_]u64{ 60_000_000, 1_200_000_000 };
    const spec_d = [_]u64{ 43_940_864, 226_492_416, 350_000_000 };
    const spec_m = [_]u64{ 2048, 2048 };
    const exact_planned = try planCudaMemoryWithSpec(
        cfg,
        1_048_576,
        1,
        true,
        4096,
        32768,
        false,
        null,
        rtx5090_ceiling,
        31 << 30,
        .{
            .weights_bufs = &spec_w,
            .slot_state_bufs = &spec_s,
            .scratch_bufs = &spec_sc,
            .drafter_bufs = &spec_d,
            .streaming_meta_bufs = &spec_m,
            .host_emb_bytes = 515 << 20,
            .host_ple_bytes = 11_520_258_048,
        },
        null,
    );
    var reserved = exact_planned.plan.count();
    for (spec_w) |b| try reserved.add(.weights, b);
    for (spec_m) |b| try reserved.add(.weights, b);
    try reserved.add(.weights, exact_planned.fit.pool_bytes);
    for (spec_s) |b| try reserved.add(.slot_state, b);
    for (spec_sc) |b| try reserved.add(.scratch, b);
    for (spec_d) |b| try reserved.add(.drafter, b);
    try std.testing.expect(exact_planned.plan.verify(&reserved) == null);
    try reserved.add(.weights, 4096);
    const mm = exact_planned.plan.verify(&reserved).?;
    try std.testing.expectEqualStrings("weights", mm.part);

    // Budget refusal formatter carries sizes via `quickplan.overBudget` and names the binding limit (#362 B5).
    const min_p = try computeCudaMinPlan(cfg, 1_048_576, 1, true, 4096, 32768, false);
    try std.testing.expectEqual(plan_1m_stream.min_plan.loadBytes(), min_p.loadBytes());
    var rbuf: [256]u8 = undefined;
    const msg_free0 = formatCudaBudgetRefusal(&rbuf, &min_p, null, rtx5090_ceiling, 0);
    try std.testing.expect(std.mem.indexOf(u8, msg_free0, "free_vram=0") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg_free0, "GiB") != null);
    const msg_ub = formatCudaBudgetRefusal(&rbuf, &min_p, 8 << 30, rtx5090_ceiling, 31 << 30);
    try std.testing.expect(std.mem.indexOf(u8, msg_ub, "memory_budget") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg_ub, "8.00 GiB") != null);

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

    // Exact section bytes drive the plan (no hardcoded weight sizes), and unified memory (GB10)
    // includes host PLE + Q8_0 embeddings (~11.2 GiB) in `loadBytes()` while discrete excludes them.
    var custom_sec = PUBLISHED_QWEN4_SECTIONS;
    custom_sec.dense += 64 << 20;
    const p_disc = try buildMemoryPlanExact(cfg, custom_sec, 32768, 1, true, 2048, 32768, false);
    const p_unif = try buildMemoryPlanExact(cfg, custom_sec, 32768, 1, true, 2048, 32768, true);
    try std.testing.expectEqual(plan_b1.bytes(.weights) + (64 << 20), p_disc.bytes(.weights));
    const host_delta = p_unif.loadBytes() - p_disc.loadBytes();
    try std.testing.expectEqual(alignUp(custom_sec.emb, 4096) + alignUp(custom_sec.ple, 4096), host_delta);
    try std.testing.expect(host_delta > (11 << 30));

    // Non-circular verify catches a +4096 B allocation drift on any GPU part.
    var got = p_disc.count();
    try got.add(.weights, p_disc.bytes(.weights));
    try got.add(.slot_state, p_disc.bytes(.slot_state));
    try got.add(.scratch, p_disc.bytes(.scratch));
    try got.add(.drafter, p_disc.bytes(.drafter));
    try std.testing.expect(p_disc.verify(&got) == null);
    try got.add(.scratch, 4096);
    const mm_scratch = p_disc.verify(&got) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("scratch", mm_scratch.part);

    // Single-owner `buildExactGpuSpec`: `load_bytes` and `open` produce identical `loadBytes()`
    // on non-published packs (custom dense section + pack without MTP even though cfg has MTP),
    // `min_plan_out` reports the exact minimum that failed the fit, and unified memory includes
    // load-time staging + host_io + streaming staging in `loadBytes()` (#362 B2 / should-fix).
    var non_pub_no_mtp = PUBLISHED_QWEN4_SECTIONS;
    non_pub_no_mtp.dense += 64 << 20;
    non_pub_no_mtp.mtp_dense = 0;
    non_pub_no_mtp.mtp_experts = 0;
    non_pub_no_mtp.mtp_draft_vocab = 0;
    const spec_a = buildExactGpuSpec(cfg, non_pub_no_mtp, true, 32768, 1, 4096, 32768);
    try std.testing.expect(!spec_a.has_mtp);
    try std.testing.expectEqual(@as(usize, 0), spec_a.drafter_len);
    const plan_load = try planCudaMemoryWithSpec(cfg, 32768, 1, true, 4096, 32768, false, 16 << 30, rtx5090_ceiling, null, spec_a.spec(), null);
    const plan_open = try planCudaMemoryWithSpec(cfg, 32768, 1, spec_a.has_mtp, 4096, 32768, false, 16 << 30, rtx5090_ceiling, 31 << 30, spec_a.spec(), null);
    try std.testing.expectEqual(plan_load.plan.loadBytes(), plan_open.plan.loadBytes());
    try std.testing.expectEqual(@as(u64, 0), plan_load.plan.bytes(.drafter));
    // Verify `min_plan_out` receives the fit's own exact minimum plan on `BelowMinSlabs`.
    var exact_min_out: memory_plan.MemoryPlan = undefined;
    try std.testing.expectError(
        error.BelowMinSlabs,
        planCudaMemoryWithSpec(cfg, 32768, 1, true, 4096, 32768, false, 1 << 30, rtx5090_ceiling, 31 << 30, spec_a.spec(), &exact_min_out),
    );
    try std.testing.expectEqual(plan_load.min_plan.loadBytes(), exact_min_out.loadBytes());
    try std.testing.expect(exact_min_out.loadBytes() > (1 << 30));
    // Unified memory counts load staging + host_io + streaming staging in `loadBytes()`.
    const unif_exact = try planCudaMemoryWithSpec(cfg, 32768, 1, true, 4096, 32768, true, null, null, null, spec_a.spec(), null);
    try std.testing.expect(unif_exact.plan.bytes(.ple_cache) >= non_pub_no_mtp.emb + non_pub_no_mtp.ple + spec_a.unified_staging_bytes);
}
