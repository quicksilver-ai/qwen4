// SPDX-License-Identifier: Apache-2.0
//! `routes/cuda` — Native NVIDIA CUDA SM120 (Blackwell) `.basalt` NVFP4 execution route
//! for `quicksilver-ai/qwen4`.
//!
//! Single-owner serving policy for:
//! - Supported Qwen4 35B-A3B geometry validation (`isSupportedGeometry`),
//! - Single-owner `PrefillOffsets` scratch layout shared verbatim with `cuda_prefill.zig`,
//! - Auto prefill chunk ladder (`PREFILL_CHUNKS`: 512..16384 via `load_policy.choose`),
//! - Drafter ring KV window resolution (`DEFAULT_DRAFTER_WINDOW = 32768`, `resolveDrafterWindow`),
//! - Upfront discrete-GPU memory planning (`computeCudaMemoryBreakdown` -> `memory_plan.MemoryPlan`),
//! - Per-layer SM120 fusion-graph binding (`layerPlan` -> `groups/qwen4_cuda/src/graphs.zig`),
//! - Kernel-group catalog & math-mode verification (`groups/qwen4_cuda/src/units.zig`).

const std = @import("std");
const config = @import("../../config.zig");
const memory_plan = @import("../../memory_plan.zig");
const route = @import("../../route.zig");
const basalt_pack = @import("../../shared/basalt_pack.zig");
const load_policy = @import("../../shared/load_policy.zig");
const ple_storage = @import("../../shared/ple_storage.zig");
const types = @import("../types.zig");
const qwen4_cuda = @import("qwen4_cuda");

pub const PREFILL_CHUNKS = [_]u32{ 512, 2048, 4096, 8192, 16384, 18432, 20480 };
pub const MAX_PREFILL_CHUNK: u32 = PREFILL_CHUNKS[PREFILL_CHUNKS.len - 1];
pub const MIN_RESIDENT_EXPERTS: u64 = SUPPORTED_MOE_EXPERTS; // >= 1 full layer (256 experts)
pub const QSA_PAGE_SIZE: usize = 4;
pub const PLE_HIST_LEN: usize = 9;

/// Single-owner CUDA PLE storage policy resolver backed by `ple_storage.autoPleMode`.
/// - Explicit `.resident` or `.cached` is honored verbatim.
/// - `.auto` checks `ple_storage.autoPleMode` against the unified memory budget/ceiling when
///   `shared_memory = true`, or against physical host RAM (`host_ram_bytes`) on discrete GPUs.
pub fn resolveCudaPleMode(
    requested: ple_storage.PleModeOption,
    has_ple: bool,
    ple_table_bytes: u64,
    non_ple_resident_bytes: u64,
    shared_memory: bool,
    memory_budget_bytes: u64,
    device_ceiling_bytes: u64,
    host_ram_bytes: u64,
) ple_storage.PleMode {
    if (!has_ple or ple_table_bytes == 0) return .resident;
    return switch (requested) {
        .resident => .resident,
        .cached => .cached,
        .auto => blk: {
            const resident_bytes = non_ple_resident_bytes +| ple_table_bytes;
            const limit: ple_storage.MemoryLimit = if (shared_memory)
                .of(memory_budget_bytes, device_ceiling_bytes)
            else
                .of(0, host_ram_bytes);
            break :blk ple_storage.autoPleMode(resident_bytes, limit);
        },
    };
}

/// Computes the exact `PleRowCache.Plan` for `.basalt` IQ4_NL PLE rows (`128 f32` = `256 u16` per row).
pub fn basaltPleCachePlan(ple_table_bytes: u64, requested_mb: ?u32) ple_storage.PleRowCache.Plan {
    if (ple_table_bytes == 0) return .{};
    const row_bytes: u64 = 72; // IQ4_NL 128-element row (4 x 18 B blocks)
    const total_rows = ple_table_bytes / row_bytes;
    const mb = requested_mb orelse ple_storage.DEFAULT_PLE_CACHE_MB;
    return ple_storage.PleRowCache.planForMb(mb, ple_table_bytes, total_rows, 256);
}
pub const DEFAULT_DRAFTER_WINDOW: u32 = 32768;
pub const MTP_MIN_DRAFTER_WINDOW: u32 = 8;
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
pub const MTP_DRAFT_CTX_ROWS: usize = basalt_pack.QWEN4_DRAFT_CTX_ROWS;
pub const MTP_PF_INTS_PER_ROW: usize = 1 + 4 + SUPPORTED_Q_HEADS;
pub const EMB_HOT_ROWS: u32 = 8192;
pub const QSA_POOL_STRIDE: u32 = 4;
pub const MAX_QSA_SPARSE_BUDGET: u32 = 2048;

/// Published Qwen4-35B-A3B NVFP4 `.basalt` section sizes used ONLY when planning without an
/// opened `.basalt` file (synthetic config-only tests). Live `load_bytes`, `context_for`, and
/// `open` always pass exact section byte sizes read from `ValidatedQwen4Pack.sectionBytes()`.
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

pub const SUPPORTED_NUM_LAYERS: u32 = basalt_pack.QWEN4_NUM_LAYERS;
pub const SUPPORTED_HIDDEN_SIZE: u32 = basalt_pack.QWEN4_HIDDEN_SIZE;
pub const SUPPORTED_VOCAB_SIZE: u32 = basalt_pack.QWEN4_VOCAB_SIZE;
pub const SUPPORTED_Q_HEADS: u32 = 16;
pub const SUPPORTED_KV_HEADS: u32 = 2;
pub const SUPPORTED_HEAD_DIM: u32 = 256;
pub const SUPPORTED_HC_COUNT: u32 = 4;
pub const SUPPORTED_HC_LOWRANK: u32 = basalt_pack.QWEN4_HC_LR;
pub const SUPPORTED_MOE_EXPERTS: u32 = basalt_pack.QWEN4_NUM_EXPERTS;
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
    "cuda_hint_v2_dense_decode_prefill",
    "cuda_hint_v2_moe_decode_prefill",
    "cuda_hint_v2_ple_gather",
};

/// Single-owner HINT2-8 CUDA constants shared verbatim by `routes/cuda/plan.zig` and
/// `src/cuda_hint_executor.zig` (#358 B5).
/// 18432 covers full 16K coding prompts (`p01` = 17,725 tokens) in ONE single chunk (< 2 GiB scratch!).
pub const HINT_PREFILL_CHUNK: usize = 18432;
pub const HINT_LM_HEAD_BATCH: usize = 16;
pub const HINT_PLE_SUBBATCH: usize = 2048;
pub const HINT_PLE_PUBLISHED_TOTAL_ROWS: u64 = 160_003_584;
/// Total 256-weight blocks across Qwen4-35B-A3B quantized 2-D trunk + shared-expert + lm_head linears
/// (30 GDN x 131,072 + 10 QSA x 106,496 + 40 shared x 12,288 + lm_head 248,320 x 8).
pub const HINT_TRUNK_2D_BLOCKS: u64 = 7_475_200;
/// Small BF16/FP32 non-quantized weights (norms, routers, conv1d, A_log, dt_bias, inject).
pub const HINT_SMALL_WEIGHTS_BYTES: u64 = 148 << 20;

/// Single-owner overlaid HINT2-8 CUDA scratch workspace offsets shared by planner & `CudaHintExecutor`.
/// Overlays disjoint HC, PLE, GDN, QSA, and MoE phases inside `region` (mirroring `PrefillOffsets`)
/// so `max_m = 12288` stays under 1.55 GiB (< 2 GiB `op_contract` bound).
pub const HintScratchLayout = struct {
    // Fixed across all phases of a chunk
    R: usize,
    mixed: usize,
    mixed_bf: usize,
    br_out: usize,
    inj: usize,
    x_q: usize,
    x_s_bm: usize,
    x_s_rm: usize,
    tok_dev: usize,
    steps_dev: usize,
    zeros_dev: usize,
    logits: usize,
    arg_vals: usize,
    arg_ids: usize,
    out_id: usize,
    out_val: usize,

    // Shared overlay region
    region: usize,
    region_bytes: usize,

    // Embed overlay (used only before Layer 0)
    emb_bf16: usize,

    // HC overlay
    n_flat: usize,
    hc_down: usize,
    hc_up: usize,
    hc_inj_part: usize,

    // PLE overlay (sub-batched by `HINT_PLE_SUBBATCH` at Layer 1; `ple_emb` + `ple_raw` non-overlaid)
    ple_emb: usize,
    ple_raw: usize,
    ple_key: usize,
    ple_val: usize,
    ple_gv: usize,
    ple_gvn: usize,

    // GDN overlay (supports both standalone `hint_ops` F32 and SM120 `gdn_prompt` BF16 chunked prefill!)
    qkv: usize,
    z_or_gv: usize,
    gvn: usize,
    gdn_a: usize,
    gdn_b: usize,
    gdn_ab: usize,
    gdn_gate: usize,
    gdn_beta: usize,
    gdn_y: usize,
    gdn_work: usize,

    // QSA overlay (supports both standalone `hint_ops` F32 and SM120 `qsa_prompt_union` BF16 FlashAttn!)
    qsa_Qfb: usize,
    qsa_qb: usize,
    qsa_k: usize,
    qsa_v: usize,
    qsa_idx_qk: usize,
    qsa_idx_q_rot: usize,
    qsa_idx_raw: usize,
    qsa_attn_h: usize,
    qsa_sel_ids: usize,
    qsa_scores: usize,
    qsa_scores_bytes: usize,
    qsa_top_blocks: usize,
    qsa_attn: usize,
    qsa_attn_bytes: usize,
    qsa_rq_count: usize,
    qsa_rq_pamax: usize,
    qsa_i8_dummy: usize,

    // MoE overlay (`moe_gate_up` BF16 overlaid with `moe_down` BF16!)
    router_logits: usize,
    sg_logit: usize,
    exp_ids: usize,
    exp_wts: usize,
    x_row_ids: usize,
    sorted_x_rows: usize,
    sorted_out_rows: usize,
    tile_expert: usize,
    tile_start: usize,
    tile_count: usize,
    num_tiles: usize,
    sh_gate: usize,
    sh_up: usize,
    sh_down: usize,
    moe_gate_up: usize,
    moe_down: usize,

    // Dedicated non-overlaid verify / commit buffers (M = 1..8 CUDA Graph path, ~27 MiB)
    v_stage_base: usize,
    v_tok: usize,
    v_steps: usize,
    v_pos_q: usize,
    v_pos_k: usize,
    v_pos_i: usize,
    v_ple_row: usize,
    v_seg_row: usize,
    v_stage_bytes: usize,
    v_gdn_qkv_L: usize,
    v_gdn_h_L: usize,
    v_gdn_gate_L: usize,
    v_gdn_beta_L: usize,
    v_gdn_gab: usize,
    v_idx_raw_L: usize,
    v_idx_tail_snap_L: usize,
    v_ple_hist_snap: usize,
    v_qsa_q_rot: usize,
    v_qsa_attn_o: usize,
    v_qsa_attn_split: usize,
    v_moe_u_exp: usize,
    v_moe_u_off: usize,
    v_moe_u_pair: usize,
    v_moe_u_count: usize,
    v_commit_data: usize,
    v_commit_ctl: usize,
    v_samp_tmp: usize,
    v_samp_cnt: usize,
    hc_mid_xq: usize,
    hc_mid_xs: usize,
    hc_blk_cnt: usize,
    bf16_sig_lut: usize,

    // Reusable prefill dense unpack slab (`32 MiB` when `max_m >= 1024`, else `16 MiB`) for
    // one-shot W4->I8 dense unpacking into 493-TOPS BK=128 W8 TC (max dense matrix is 16 MiB).
    unpack_w: usize,
    unpack_w_bytes: usize,

    total_bytes: usize,

    pub fn compute(max_m: usize, max_blocks: usize) HintScratchLayout {
        var cur: usize = 0;
        const take = struct {
            fn f(c: *usize, bytes: usize) usize {
                const off = c.*;
                c.* = (off + bytes + 255) & ~@as(usize, 255);
                return off;
            }
        }.f;
        const n_embd: usize = SUPPORTED_HIDDEN_SIZE;
        const hc: usize = SUPPORTED_HC_COUNT;
        const hc_dim: usize = n_embd * hc;
        const hc_lr: usize = SUPPORTED_HC_LOWRANK;
        const k_used: usize = SUPPORTED_MOE_TOPK;
        const n_exp: usize = SUPPORTED_MOE_EXPERTS;
        const ff_exp: usize = SUPPORTED_MOE_INTER;
        const ff_sh: usize = SUPPORTED_SHARED_INTER;
        const n_vocab: usize = SUPPORTED_VOCAB_SIZE;
        const gdn_hk: usize = 16;
        const gdn_hv: usize = 32;
        const gdn_zv: usize = 4096;
        const qsa_nh: usize = SUPPORTED_Q_HEADS;
        const qsa_nkv: usize = SUPPORTED_KV_HEADS;
        const qsa_hd: usize = SUPPORTED_HEAD_DIM;
        const qsa_iq: usize = SUPPORTED_QSA_HEADS;
        const qsa_id: usize = SUPPORTED_QSA_HEAD_DIM;
        const qsa_topk_blocks: usize = 512;
        const qsa_cap: usize = SUPPORTED_QSA_BUDGET + SUPPORTED_QSA_COMPRESS_RATIO - 1;
        const union_tile_bytes: usize = 16392;
        const part_blocks: usize = 4096;
        const part_kmax: usize = 513;

        const pairs = max_m * k_used;
        const max_tiles = n_exp + (pairs + 63) / 64 + 8;

        var o: HintScratchLayout = undefined;
        // 1. Fixed buffers (live across layer / step)
        o.R = take(&cur, max_m * hc_dim * @sizeOf(f32));
        o.mixed = take(&cur, max_m * n_embd * @sizeOf(f32));
        o.mixed_bf = take(&cur, max_m * n_embd * @sizeOf(u16));
        o.br_out = take(&cur, max_m * n_embd * @sizeOf(f32));
        o.inj = take(&cur, max_m * hc * @sizeOf(f32));
        o.x_q = take(&cur, @max(max_m * hc_dim, pairs * ff_exp));
        o.x_s_bm = take(&cur, @max(max_m * 32, pairs * 2) * @sizeOf(f32));
        o.x_s_rm = take(&cur, @max(max_m * 32, pairs * 2) * @sizeOf(f32));
        o.tok_dev = take(&cur, max_m * @sizeOf(i32));
        o.steps_dev = take(&cur, max_m * 4 * @sizeOf(i32));
        o.zeros_dev = take(&cur, max_m * @sizeOf(i32));
        o.logits = take(&cur, HINT_LM_HEAD_BATCH * n_vocab * @sizeOf(f32));
        o.arg_vals = take(&cur, 256 * @sizeOf(f32));
        o.arg_ids = take(&cur, 256 * @sizeOf(i32));
        o.out_id = take(&cur, @sizeOf(i32));
        o.out_val = take(&cur, @sizeOf(f32));
        // Dedicated non-overlaid BF16 PLE VRAM staging + packed 76 B/head raw DMA buffer (`21.4 MiB` at 18K)
        // so `ple_dma_stream` transfers raw PLE 100% overlapped with Layer-0 GPU execution!
        o.ple_emb = take(&cur, max_m * n_embd * @sizeOf(u16));
        o.ple_raw = take(&cur, max_m * 16 * 76);

        // Dedicated non-overlaid M = 1..8 speculative verify + async commit buffers (~27 MiB).
        // Contiguous `v_stage_base .. +v_stage_bytes` is staged in one `mtp_stage` launch from pinned host I/O.
        const max_vt: usize = 8;
        o.v_stage_base = cur;
        o.v_tok = take(&cur, max_vt * @sizeOf(i32));
        o.v_steps = take(&cur, max_vt * 4 * @sizeOf(i32));
        o.v_pos_q = take(&cur, max_vt * qsa_nh * @sizeOf(i32));
        o.v_pos_k = take(&cur, max_vt * qsa_nkv * @sizeOf(i32));
        o.v_pos_i = take(&cur, max_vt * qsa_iq * @sizeOf(i32));
        o.v_ple_row = take(&cur, max_vt * n_embd * @sizeOf(u16));
        o.v_seg_row = take(&cur, max_vt * 64);
        o.v_stage_bytes = cur - o.v_stage_base;

        o.v_gdn_qkv_L = take(&cur, 30 * max_vt * hc_dim * @sizeOf(f32));
        o.v_gdn_h_L = take(&cur, 30 * max_vt * hc_dim * @sizeOf(f32));
        o.v_gdn_gate_L = take(&cur, 30 * max_vt * gdn_hv * @sizeOf(f32));
        o.v_gdn_beta_L = take(&cur, 30 * max_vt * gdn_hv * @sizeOf(f32));
        o.v_gdn_gab = take(&cur, max_vt * 2 * gdn_hv * @sizeOf(f32));
        o.v_idx_raw_L = take(&cur, 10 * max_vt * qsa_id * @sizeOf(f32));
        o.v_idx_tail_snap_L = take(&cur, 10 * 31 * qsa_id * @sizeOf(f32));
        o.v_ple_hist_snap = take(&cur, max_vt * 9 * hc_dim * @sizeOf(f32));
        o.v_qsa_q_rot = take(&cur, max_vt * qsa_nh * qsa_hd * @sizeOf(f32));
        o.v_qsa_attn_o = take(&cur, max_vt * qsa_nh * qsa_hd * @sizeOf(f32));
        o.v_qsa_attn_split = take(&cur, max_vt * qsa_nh * 64 * (qsa_hd + 2) * @sizeOf(f32));
        o.v_moe_u_exp = take(&cur, 64 * @sizeOf(i32));
        o.v_moe_u_off = take(&cur, 65 * @sizeOf(i32));
        o.v_moe_u_pair = take(&cur, 64 * @sizeOf(i32));
        o.v_moe_u_count = take(&cur, @sizeOf(i32));
        o.v_commit_data = take(&cur, 256);
        o.v_commit_ctl = take(&cur, 256);
        o.v_samp_tmp = take(&cur, max_vt * 4096 * 8);
        o.v_samp_cnt = take(&cur, max_vt * 256 * @sizeOf(i32));
        o.hc_mid_xq = take(&cur, max_vt * hc_lr);
        o.hc_mid_xs = take(&cur, max_vt * @sizeOf(f32));
        o.hc_blk_cnt = take(&cur, 8 * @sizeOf(u32));
        o.bf16_sig_lut = take(&cur, 65536 * @sizeOf(f32));

        o.unpack_w_bytes = if (max_m >= 1024) (32 << 20) else (16 << 20);
        o.unpack_w = take(&cur, o.unpack_w_bytes);

        o.region = cur;

        // 2a. Embed overlay
        var emb_cur = o.region;
        o.emb_bf16 = take(&emb_cur, max_m * n_embd * @sizeOf(u16));

        // 2b. HC overlay (BF16 n_flat & hc_up at prefill; F32 sized when max_m <= 256)
        var hc_cur = o.region;
        const hc_elem: usize = if (max_m <= 256) @sizeOf(f32) else @sizeOf(u16);
        o.n_flat = take(&hc_cur, max_m * hc_dim * hc_elem);
        o.hc_down = take(&hc_cur, max_m * hc_lr * @sizeOf(f32));
        o.hc_up = take(&hc_cur, max_m * hc_dim * hc_elem);
        o.hc_inj_part = take(&hc_cur, max_m * hc * hc * @sizeOf(f32));

        // 2c. PLE overlay (sub-batched by HINT_PLE_SUBBATCH; `ple_emb` is dedicated non-overlaid above)
        const ple_sb = @min(max_m, HINT_PLE_SUBBATCH);
        var ple_cur = o.region;
        o.ple_key = take(&ple_cur, ple_sb * hc_dim * @sizeOf(f32));
        o.ple_val = take(&ple_cur, ple_sb * n_embd * @sizeOf(f32));
        o.ple_gv = take(&ple_cur, ple_sb * hc_dim * @sizeOf(f32));
        o.ple_gvn = take(&ple_cur, ple_sb * hc_dim * @sizeOf(f32));

        // 2d. GDN overlay (sized for both F32 fallback at small M and BF16 `gdn_prompt` at large M)
        var g_cur = o.region;
        const gdn_qkv_elem: usize = if (max_m <= 256) @sizeOf(f32) else @sizeOf(u16);
        o.qkv = take(&g_cur, max_m * hc_dim * gdn_qkv_elem);
        o.z_or_gv = take(&g_cur, max_m * gdn_zv * gdn_qkv_elem);
        o.gvn = take(&g_cur, @min(max_m, 256) * hc_dim * @sizeOf(f32));
        o.gdn_a = take(&g_cur, max_m * gdn_hv * @sizeOf(f32));
        o.gdn_b = take(&g_cur, max_m * gdn_hv * @sizeOf(f32));
        o.gdn_ab = take(&g_cur, max_m * 2 * gdn_hv * @sizeOf(f32));
        o.gdn_gate = take(&g_cur, max_m * gdn_hv * @sizeOf(f32));
        o.gdn_beta = take(&g_cur, max_m * gdn_hv * @sizeOf(f32));
        o.gdn_y = take(&g_cur, max_m * gdn_zv * gdn_qkv_elem);
        const gdn_chunks = (max_m + 15) / 16;
        o.gdn_work = take(&g_cur, gdn_chunks * (gdn_hk * 8192 + gdn_hv * 2304));

        // 2e. QSA overlay (`rq.codes == 0` skips Basalt row-i8 quant, so no `qsa_i8_dummy` needed!)
        var q_cur = o.region;
        const qsa_kv_elem: usize = if (max_m <= 256) @sizeOf(f32) else @sizeOf(u16);
        o.qsa_Qfb = take(&q_cur, max_m * qsa_nh * 2 * qsa_hd * @sizeOf(u16));
        o.qsa_qb = take(&q_cur, max_m * qsa_nh * qsa_hd * @sizeOf(u16));
        o.qsa_k = take(&q_cur, max_m * qsa_nkv * qsa_hd * qsa_kv_elem);
        o.qsa_v = take(&q_cur, max_m * qsa_nkv * qsa_hd * qsa_kv_elem);
        o.qsa_idx_qk = take(&q_cur, max_m * (qsa_iq + 1) * qsa_id * @sizeOf(f32));
        o.qsa_idx_q_rot = take(&q_cur, max_m * qsa_iq * qsa_id * @sizeOf(f32));
        o.qsa_idx_raw = take(&q_cur, max_m * qsa_id * @sizeOf(f32));
        o.qsa_attn_h = take(&q_cur, max_m * qsa_nh * qsa_hd * @sizeOf(u16));
        o.qsa_sel_ids = take(&q_cur, max_m * qsa_cap * @sizeOf(i32));
        const sel_scores_min = @max(64 * @max(max_blocks, 4096) * @sizeOf(f32), @min(max_m, 256) * @max(max_blocks, 64) * @sizeOf(f32));
        o.qsa_scores_bytes = @max(sel_scores_min, 24 << 20);
        o.qsa_scores = take(&q_cur, o.qsa_scores_bytes);
        o.qsa_top_blocks = take(&q_cur, @min(max_m, 256) * qsa_topk_blocks * @sizeOf(i32));
        const groups = (max_m + 7) / 8;
        const union_bytes = (groups * union_tile_bytes + 255) & ~@as(usize, 255);
        const parts_max = (@max(max_blocks, 4096) + part_blocks - 1) / part_blocks;
        const part_scratch = if (parts_max > 1) 64 * parts_max * part_kmax * @sizeOf(u64) else 0;
        o.qsa_attn_bytes = @max(union_bytes, @max(part_scratch, 16 << 20));
        o.qsa_attn = take(&q_cur, o.qsa_attn_bytes);
        o.qsa_rq_count = take(&q_cur, max_m * @sizeOf(i32));
        o.qsa_rq_pamax = take(&q_cur, max_m * qsa_nkv * @sizeOf(f32));
        o.qsa_i8_dummy = take(&q_cur, 256);

        // 2f. MoE overlay (`moe_gate_up` BF16 overlaid with `moe_down` BF16!)
        var m_cur = o.region;
        o.router_logits = take(&m_cur, max_m * n_exp * @sizeOf(f32));
        o.sg_logit = take(&m_cur, max_m * @sizeOf(f32));
        o.exp_ids = take(&m_cur, pairs * @sizeOf(i32));
        o.exp_wts = take(&m_cur, pairs * @sizeOf(f32));
        o.x_row_ids = take(&m_cur, pairs * @sizeOf(i32));
        o.sorted_x_rows = take(&m_cur, pairs * @sizeOf(i32));
        o.sorted_out_rows = take(&m_cur, pairs * @sizeOf(i32));
        o.tile_expert = take(&m_cur, max_tiles * @sizeOf(i32));
        o.tile_start = take(&m_cur, max_tiles * @sizeOf(i32));
        o.tile_count = take(&m_cur, max_tiles * @sizeOf(i32));
        o.num_tiles = take(&m_cur, @sizeOf(i32));
        const sh_dn_elem: usize = if (max_m <= 256) @sizeOf(f32) else @sizeOf(u16);
        o.sh_gate = take(&m_cur, max_m * ff_sh * @sizeOf(f32));
        o.sh_up = take(&m_cur, max_m * ff_sh * @sizeOf(f32));
        o.sh_down = take(&m_cur, max_m * n_embd * sh_dn_elem);
        const moe_io_start = m_cur;
        const moe_elem_bytes: usize = if (max_m <= 256) @sizeOf(f32) else @sizeOf(u16);
        var gu_cur = moe_io_start;
        o.moe_gate_up = take(&gu_cur, pairs * (2 * ff_exp) * moe_elem_bytes);
        var dn_cur = moe_io_start;
        o.moe_down = take(&dn_cur, pairs * n_embd * moe_elem_bytes);
        m_cur = @max(gu_cur, dn_cur);

        const end_max = @max(@max(@max(emb_cur, hc_cur), @max(ple_cur, g_cur)), @max(q_cur, m_cur));
        o.region_bytes = end_max - o.region;
        o.total_bytes = (end_max + 4095) & ~@as(usize, 4095);
        return o;
    }
};

pub fn hintMaxBlocks(max_ctx: u32) u32 {
    return @max((max_ctx + 3) / 4 + 4, 4);
}

/// Exact per-slot VRAM state bytes for `CudaHintExecutor` (30 GDN FP32 states + 10 QSA INT8-KV + PLE conv hist).
pub fn hintSlotStateBytes(max_ctx: u32, max_blocks: u32) u64 {
    var cur: u64 = 0;
    const take = struct {
        fn f(c: *u64, bytes: u64) void {
            c.* = (c.* + bytes + 255) & ~@as(u64, 255);
        }
    }.f;
    const gdn_state: u64 = 32 * 128 * 128 * @sizeOf(f32);
    const gdn_conv: u64 = 3 * 8192 * @sizeOf(f32);
    for (0..30) |_| {
        take(&cur, gdn_state);
        take(&cur, gdn_conv);
    }
    const n_pages: u64 = (@as(u64, max_ctx) + QSA_PAGE_SIZE - 1) / QSA_PAGE_SIZE;
    const qsa_kv_q: u64 = n_pages * @as(u64, SUPPORTED_KV_HEADS) * QSA_PAGE_SIZE * @as(u64, SUPPORTED_HEAD_DIM);
    // Per-64-element FP16 scales (`4 * 2 = 8 B/tok/head` >= standalone F32 `4 B/tok/head`, supports BOTH!).
    const qsa_kv_s: u64 = n_pages * @as(u64, SUPPORTED_KV_HEADS) * QSA_PAGE_SIZE * (@as(u64, SUPPORTED_HEAD_DIM) / 64) * 2;
    const qsa_tail: u64 = 4 * @as(u64, SUPPORTED_QSA_HEAD_DIM) * @sizeOf(f32);
    const qsa_dead: u64 = @as(u64, SUPPORTED_QSA_HEAD_DIM) * @sizeOf(f32);
    const qsa_pool: u64 = @as(u64, max_blocks) * @as(u64, SUPPORTED_QSA_HEAD_DIM) * @sizeOf(f32);
    const qsa_bpos: u64 = @as(u64, max_blocks) * @sizeOf(i32);
    for (0..10) |_| {
        take(&cur, qsa_kv_q);
        take(&cur, qsa_kv_s);
        take(&cur, qsa_kv_q);
        take(&cur, qsa_kv_s);
        take(&cur, qsa_tail);
        take(&cur, qsa_dead);
        take(&cur, qsa_pool);
        take(&cur, qsa_bpos);
    }
    take(&cur, @as(u64, PLE_HIST_LEN) * @as(u64, SUPPORTED_HIDDEN_SIZE * SUPPORTED_HC_COUNT) * @sizeOf(f32));
    take(&cur, n_pages * @sizeOf(i32)); // identity page table for SM120 QSA union FlashAttn
    return (cur + 4095) & ~@as(u64, 4095);
}

/// Canonical HINT2–HINT8 v2 release matrix backed directly by `#349`'s `config.Hint8ExpertFormat`.
pub const CanonicalHintV2Pack = enum {
    hint8_e6_p4,
    hint8_e5_p4,
    hint8_e4_p4,
    hint6_e4_p4,
    hint5_e3_p4,
    hint4_e4_p4,
    hint4_e2_p4,

    pub fn name(self: CanonicalHintV2Pack) []const u8 {
        return switch (self) {
            .hint8_e6_p4 => "HINT8-E6-P4",
            .hint8_e5_p4 => "HINT8-E5-P4",
            .hint8_e4_p4 => "HINT8-E4-P4",
            .hint6_e4_p4 => "HINT6-E4-P4",
            .hint5_e3_p4 => "HINT5-E3-P4",
            .hint4_e4_p4 => "HINT4-E4-P4",
            .hint4_e2_p4 => "HINT4-E2-P4",
        };
    }

    pub fn spec(self: CanonicalHintV2Pack) HintV2PackSpec {
        return switch (self) {
            .hint8_e6_p4 => .{ .trunk_format = .hint8, .expert_gate_up_format = .hint6v2_s16d16, .expert_down_format = .hint6v2_s16d16 },
            .hint8_e5_p4 => .{ .trunk_format = .hint8, .expert_gate_up_format = .hint5v2_s16d16, .expert_down_format = .hint5v2_s16d16 },
            .hint8_e4_p4 => .{ .trunk_format = .hint8, .expert_gate_up_format = .hint4v2_s16d16, .expert_down_format = .hint4v2_s16d16 },
            .hint6_e4_p4 => .{ .trunk_format = .hint6v2_s16d16, .expert_gate_up_format = .hint4v2_s16d16, .expert_down_format = .hint4v2_s16d16 },
            .hint5_e3_p4 => .{ .trunk_format = .hint5v2_s16d16, .expert_gate_up_format = .hint3v2_s16d16, .expert_down_format = .hint3v2_s16d16 },
            .hint4_e4_p4 => .{ .trunk_format = .hint4v2_s16d16, .expert_gate_up_format = .hint4v2_s16d16, .expert_down_format = .hint4v2_s16d16 },
            .hint4_e2_p4 => .{ .trunk_format = .hint4v2_s16d16, .expert_gate_up_format = .hint2v2_s4d8, .expert_down_format = .hint2v2_s4d8 },
        };
    }
};

/// Single-owner HINT2–HINT8 CUDA pack sizing spec reading `#349`'s `config.Config.hint8` (no second parser).
pub const HintV2PackSpec = struct {
    trunk_format: config.Hint8ExpertFormat = .hint8,
    expert_gate_up_format: config.Hint8ExpertFormat = .hint8,
    expert_down_format: config.Hint8ExpertFormat = .hint8,
    ple_format: config.PleNgramQuantFormat = .hint4v2_s16d16,

    pub fn fromConfig(cfg: config.Config) HintV2PackSpec {
        const trunk_f = if (cfg.hint8.trunk_format != .unspecified) cfg.hint8.trunk_format else .hint8;
        const exp_f = if (cfg.hint8.expert_format != .unspecified) cfg.hint8.expert_format else .hint8;
        const ple_f = if (cfg.ple_ngram_quant != .unspecified) cfg.ple_ngram_quant else .hint4v2_s16d16;
        return .{
            .trunk_format = trunk_f,
            .expert_gate_up_format = exp_f,
            .expert_down_format = exp_f,
            .ple_format = ple_f,
        };
    }

    pub fn bytesPerBlock(fmt: config.Hint8ExpertFormat) u64 {
        if (fmt.hintV2()) |v2| {
            return @as(u64, v2.bits) * 32 + @as(u64, v2.selector_bytes) + 4;
        }
        return switch (fmt) {
            .hint4l_g16 => 128 + 16 + 4,
            else => 256 + 4, // HINT8: 256 i8 codes + 4B f32 scale
        };
    }

    pub fn bytesPerRoutedExpert(self: HintV2PackSpec, hidden_size: u32, moe_inter: u32) u64 {
        const gate_up_blocks: u64 = (@as(u64, moe_inter) * 2) * (@as(u64, hidden_size) / 256);
        const down_blocks: u64 = @as(u64, hidden_size) * (@as(u64, moe_inter) / 256);
        return gate_up_blocks * bytesPerBlock(self.expert_gate_up_format) +
            down_blocks * bytesPerBlock(self.expert_down_format);
    }
};

pub const CudaMemoryPlanResult = struct {
    plan: memory_plan.MemoryPlan,
    min_plan: memory_plan.MemoryPlan,
    fit: memory_plan.quickplan.SlabFit,
    effective_budget: ?u64,
};

pub const PlanError = memory_plan.Error || memory_plan.quickplan.SlabFitError;

/// Single-owner CUDA HINT2-8 memory & elastic expert-slab planner backed by `quickplan.fitSlabs` (#358 B5).
/// Computes exact `.weights`, `.slot_state`, `.scratch`, and `.ple_cache` parts without borrowing
/// NVFP4 sizes. When `exact_fixed_weight_bufs` is supplied by `CudaHintExecutor.init`, every
/// buffer length matches `MemoryPlan.verify(&reserved)` to the byte.
pub fn planCudaHintMemoryWithSpec(
    cfg: config.Config,
    pack: HintV2PackSpec,
    context_window: u32,
    max_concurrent: u32,
    shared_memory: bool,
    user_budget: ?u64,
    device_ceiling: ?u64,
    device_free: ?u64,
    exact_fixed_weight_bufs: ?[]const u64,
    min_plan_out: ?*memory_plan.MemoryPlan,
) PlanError!CudaMemoryPlanResult {
    if (max_concurrent == 0 or max_concurrent > MAX_CONCURRENT_SLOTS) return error.SizeOverflow;
    const max_ctx: u32 = @max(context_window, 1);
    const max_blocks: u32 = hintMaxBlocks(max_ctx);
    const total_experts: u64 = @as(u64, cfg.num_hidden_layers) * @as(u64, cfg.num_experts);
    const per_expert_bytes = pack.bytesPerRoutedExpert(cfg.hidden_size, cfg.moe_intermediate_size);
    const eff_budget = memory_plan.quickplan.effectiveBudget(user_budget, device_ceiling, device_free);

    var fixed = try memory_plan.MemoryPlan.init(4096, shared_memory);
    if (exact_fixed_weight_bufs) |wbufs| {
        for (wbufs) |b| try fixed.add(.weights, b);
    } else {
        const trunk_bytes = HINT_TRUNK_2D_BLOCKS * HintV2PackSpec.bytesPerBlock(pack.trunk_format) + HINT_SMALL_WEIGHTS_BYTES;
        try fixed.add(.weights, trunk_bytes);
    }

    const slot_bytes = hintSlotStateBytes(max_ctx, max_blocks);
    for (0..max_concurrent) |_| {
        try fixed.add(.slot_state, slot_bytes);
    }
    const scratch_bytes = alignUp(HintScratchLayout.compute(HINT_PREFILL_CHUNK, max_blocks).total_bytes, 4096);
    try fixed.add(.scratch, scratch_bytes);

    const host_emb_bytes: u64 = @as(u64, cfg.vocab_size) * @as(u64, cfg.hidden_size) * @sizeOf(u16);
    const ple_row_bytes: u64 = pack.ple_format.expectedRowBytes() orelse 76;
    const host_ple_bytes: u64 = if (cfg.has_ple) HINT_PLE_PUBLISHED_TOTAL_ROWS * ple_row_bytes else 0;
    try fixed.add(.ple_cache, host_emb_bytes);
    try fixed.add(.ple_cache, host_ple_bytes);

    const stream_slot_ids_bytes: u64 = HINT_PREFILL_CHUNK * SUPPORTED_MOE_TOPK * @sizeOf(i32);
    var min_plan = fixed;
    const min_pool = memory_plan.quickplan.arenaBytes(MIN_RESIDENT_EXPERTS * per_expert_bytes, 4096) orelse return error.SizeOverflow;
    try min_plan.add(.weights, min_pool);
    try min_plan.add(.weights, stream_slot_ids_bytes);
    if (min_plan_out) |mp| mp.* = min_plan;

    const fit_initial = try memory_plan.quickplan.fitSlabs(
        &fixed.plan,
        eff_budget,
        per_expert_bytes,
        total_experts,
        MIN_RESIDENT_EXPERTS,
    );
    if (!fit_initial.streaming) {
        var plan = fixed;
        // Resident path allocates 6 (or 4 for HINT8) contiguous per-layer expert tensors;
        // their sum equals `total_experts * per_expert_bytes` (aligned per tensor to 256B,
        // already exact 16 KiB multiples for Qwen4-35B-A3B).
        try plan.add(.weights, fit_initial.pool_bytes);
        return .{
            .plan = plan,
            .min_plan = min_plan,
            .fit = fit_initial,
            .effective_budget = eff_budget,
        };
    }

    var stream_fixed = fixed;
    try stream_fixed.add(.weights, stream_slot_ids_bytes);
    const fit = try memory_plan.quickplan.fitSlabs(
        &stream_fixed.plan,
        eff_budget,
        per_expert_bytes,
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

pub fn planCudaHintMemory(
    cfg: config.Config,
    pack: HintV2PackSpec,
    context_window: u32,
    max_concurrent: u32,
    shared_memory: bool,
    user_budget: ?u64,
    device_ceiling: ?u64,
    device_free: ?u64,
) PlanError!CudaMemoryPlanResult {
    return planCudaHintMemoryWithSpec(
        cfg,
        pack,
        context_window,
        max_concurrent,
        shared_memory,
        user_budget,
        device_ceiling,
        device_free,
        null,
        null,
    );
}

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
    const QSA_IDX_BLOCK: usize = SUPPORTED_QSA_COMPRESS_RATIO;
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
        o.row = take(&cur, 256);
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
    return .{
        .weights_vram_bytes = plan.bytes(.weights),
        .per_slot_vram_bytes = per_slot_vram,
        .slot_state_vram_bytes = plan.bytes(.slot_state),
        .decode_scratch_vram_bytes = decode_scratch,
        .prefill_scratch_vram_bytes = prefill_scratch,
        .mtp_vram_bytes = plan.bytes(.drafter),
        .host_pinned_emb_bytes = full_emb_host,
        .host_ple_mmap_bytes = ple_host,
        .total_vram_bytes = plan.loadBytes(),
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

/// Single-owner CUDA prefill chunk resolver shared by `load_bytes` and `open` using exact pack
/// section bytes and unified-memory flag.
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
    const base = @min(route.resolvePrefillChunk(requested, context_window), MAX_PREFILL_CHUNK);
    if (requested != null) return base;
    var costs: [PREFILL_CHUNKS.len]load_policy.ChunkCost = undefined;
    var n: usize = 0;
    for (PREFILL_CHUNKS) |size| {
        const chunk = route.resolvePrefillChunk(size, context_window);
        if (n > 0 and chunk <= costs[n - 1].chunk) continue;
        const plan = try buildMemoryPlanExact(cfg, sections_opt, context_window, max_concurrent, include_mtp, chunk, drafter_window, shared_memory);
        const need: load_policy.Need = .{ .gpu = plan.loadBytes() };
        costs[n] = .{ .chunk = chunk, .in_memory = need, .on_disk = need };
        n += 1;
    }
    // This route always keeps the PLE table in host memory, so there is only the chunk to choose.
    return load_policy.choose(.{ .ple_mode = .resident, .table_bytes = 0, .chunks = costs[0..n], .gpu_limit = .of(memory_limit_bytes, 0) }).chunk;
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

/// Returns true iff `cfg` is one of the served CUDA HINT2-8 P4 packs
/// (HINT8-E6-P4, HINT8-E5-P4, HINT8-E4-P4, HINT6-E4-P4, HINT5-E3-P4, HINT4-E4-P4, HINT4-E2-P4).
/// Legacy HINT4L (`hint4l_g16`) and non-v2/legacy b8 HINT8 packs are refused fail-closed (#517 B2).
/// Note: `config.parseConfigJson` sets `hint8.is_hint4l_experts = expert_format.isPacked()`, which is
/// true for all packed HINT v2 formats as well as legacy HINT4L; dispatch therefore gates on the exact
/// `(trunk_format, expert_format)` pair rather than `!is_hint4l_experts`.
pub fn isServedCudaHintPack(cfg: config.Config) bool {
    if (cfg.pack_format != .hint8) return false;
    if (!cfg.hint8.enabled) return false;
    if (!cfg.hint8.expert_format.isHintV2()) return false;
    if (cfg.hint8.block_size != 256 or cfg.hint8.hadamard != 256) return false;
    if (cfg.has_ple and cfg.ple_ngram_quant != .hint4v2_s16d16) return false;
    const spec = HintV2PackSpec.fromConfig(cfg);
    for (std.enums.values(CanonicalHintV2Pack)) |pack| {
        const expected = pack.spec();
        if (spec.trunk_format == expected.trunk_format and
            spec.expert_gate_up_format == expected.expert_gate_up_format and
            spec.expert_down_format == expected.expert_down_format)
        {
            return true;
        }
    }
    return false;
}

pub fn validateAndSummarize(cfg: config.Config) types.ValidationError!types.RouteManifestSummary {
    if (cfg.pack_format != .cuda and cfg.pack_format != .hint8) {
        return error.RoutePackMismatch;
    }
    if (cfg.pack_format == .hint8 and !isServedCudaHintPack(cfg)) {
        return error.RoutePackMismatch;
    }
    if (!isSupportedGeometry(cfg)) {
        return error.InvalidLayerGeometry;
    }
    const counts = try types.checkSizes(cfg);
    return .{
        .active_route = .cuda,
        .pack_format = cfg.pack_format,
        .num_layers = cfg.num_hidden_layers,
        .full_attn_layers = counts.full_attn_layers,
        .gdn_layers = counts.gdn_layers,
        .uses_int8_activations = true,
        .uses_fwht256 = cfg.pack_format == .hint8,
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

    // Auto prefill chunk climbs to 20480 on 32 GiB RTX 5090 (B=1 @ 32K) and 96 GiB (B=16 @ 128K),
    // steps down under tight budget, falls back to PREFILL_CHUNK_WITHOUT_LIMIT (2048) when no memory
    // limit is known, and preserves explicit chunks.
    try std.testing.expectEqual(@as(u32, 20480), try chooseAutoPrefillChunk(cfg, 32768, null, 1, true, 32768, 32 << 30));
    try std.testing.expectEqual(@as(u32, 20480), try chooseAutoPrefillChunk(cfg, 131072, null, 16, true, 32768, 96 << 30));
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
    const mm = p_disc.verify(&got) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("scratch", mm.part);
}

test "routes/cuda (#358 B5): single-owner HINT2-8 planner reads #349 config, sizes own scratch/slots, and streams via quickplan" {
    var cfg = config.Config{
        .model_type = "qwen4_moe",
        .pack_format = .hint8,
        .vocab_size = SUPPORTED_VOCAB_SIZE,
        .hidden_size = SUPPORTED_HIDDEN_SIZE,
        .num_hidden_layers = SUPPORTED_NUM_LAYERS,
        .num_attention_heads = SUPPORTED_Q_HEADS,
        .num_key_value_heads = SUPPORTED_KV_HEADS,
        .head_dim = SUPPORTED_HEAD_DIM,
        .full_attention_interval = 4,
        .has_ple = true,
        .ple_ngram_quant = .hint4v2_s16d16,
        .num_experts = SUPPORTED_MOE_EXPERTS,
        .num_experts_per_tok = SUPPORTED_MOE_TOPK,
        .moe_intermediate_size = SUPPORTED_MOE_INTER,
        .shared_expert_intermediate_size = SUPPORTED_SHARED_INTER,
        .hint8 = .{
            .enabled = true,
            .trunk_format = .hint8,
            .expert_format = .hint4v2_s16d16,
        },
    };
    const sp_e4 = HintV2PackSpec.fromConfig(cfg);
    try std.testing.expectEqual(config.Hint8ExpertFormat.hint8, sp_e4.trunk_format);
    try std.testing.expectEqual(config.Hint8ExpertFormat.hint4v2_s16d16, sp_e4.expert_gate_up_format);

    // All 7 canonical packs decrease monotonically in VRAM and are 16 KiB expert-aligned.
    const packs = [_]CanonicalHintV2Pack{
        .hint8_e6_p4, .hint8_e5_p4, .hint8_e4_p4, .hint6_e4_p4, .hint4_e4_p4, .hint5_e3_p4, .hint4_e2_p4,
    };
    var prev_vram: u64 = std.math.maxInt(u64);
    for (packs) |p| {
        const sp = p.spec();
        const exp_bytes = sp.bytesPerRoutedExpert(cfg.hidden_size, cfg.moe_intermediate_size);
        try std.testing.expectEqual(@as(u64, 0), exp_bytes % 16384);
        const res = try planCudaHintMemory(cfg, sp, 32768, 1, false, null, null, null);
        try std.testing.expect(!res.fit.streaming);
        try std.testing.expect(res.plan.bytes(.slot_state) > 0);
        try std.testing.expect(res.plan.bytes(.scratch) > 0);
        try std.testing.expect(res.plan.loadBytes() < prev_vram);
        prev_vram = res.plan.loadBytes();
    }

    // Tight 16 GiB budget on HINT8-E4-P4 spills via quickplan (never clamps blindly to 256).
    const stream_e4 = try planCudaHintMemory(cfg, sp_e4, 32768, 1, false, 16 << 30, 32 << 30, 31 << 30);
    try std.testing.expect(stream_e4.fit.streaming);
    try std.testing.expect(stream_e4.fit.resident_slabs >= MIN_RESIDENT_EXPERTS);
    try std.testing.expect(stream_e4.fit.spilled_slabs > 0);
    try std.testing.expect(stream_e4.plan.loadBytes() <= (16 << 30));

    // Tiny 1 GiB budget refuses fail-closed with BelowMinSlabs and populates min_plan_out.
    var min_out: memory_plan.MemoryPlan = undefined;
    try std.testing.expectError(
        error.BelowMinSlabs,
        planCudaHintMemoryWithSpec(cfg, sp_e4, 32768, 1, false, 1 << 30, 32 << 30, 31 << 30, null, &min_out),
    );
    try std.testing.expect(min_out.loadBytes() > (1 << 30));

    // HINT4-E2-P4 via #349 config fields fits resident in 16 GiB.
    cfg.hint8.trunk_format = .hint4v2_s16d16;
    cfg.hint8.expert_format = .hint2v2_s4d8;
    const sp_e2 = HintV2PackSpec.fromConfig(cfg);
    const res_e2 = try planCudaHintMemory(cfg, sp_e2, 32768, 1, false, 16 << 30, 32 << 30, 31 << 30);
    try std.testing.expect(!res_e2.fit.streaming);
}
