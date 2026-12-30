// SPDX-License-Identifier: Apache-2.0
//! `routes/cuda` — Native NVIDIA CUDA SM120 (Blackwell) `.basalt` NVFP4 execution route
//! for `quicksilver-ai/qwen4`.
//!
//! Single-owner serving policy for:
//! - Supported Qwen4 35B-A3B geometry validation (`isSupportedGeometry`),
//! - Upfront discrete-GPU memory planning (`computeCudaMemoryPlan` -> `memory_plan.MemoryPlan`),
//! - Per-layer SM120 fusion-graph binding (`layerPlan` -> `groups/qwen4_cuda/src/graphs.zig`),
//! - Kernel-group catalog & math-mode verification (`groups/qwen4_cuda/src/units.zig`).

const std = @import("std");
const config = @import("../../config.zig");
const memory_plan = @import("../../memory_plan.zig");
const types = @import("../types.zig");
const qwen4_cuda = @import("qwen4_cuda");

pub const MAX_PREFILL_CHUNK: u32 = 2560;
pub const MAX_DECODE_BATCH: u32 = 16;
pub const MAX_CONCURRENT_SLOTS: u32 = 16;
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
    "cuda_hint_v2_dense_decode_prefill",
    "cuda_hint_v2_moe_decode_prefill",
    "cuda_hint_v2_ple_gather",
};

/// Canonical 6-pack HINT2–HINT8 v2 release matrix (`quicksilver-ai/qwen4#357`).
pub const CanonicalHintV2Pack = enum {
    hint8_e6_p4,
    hint8_e5_p4,
    hint8_e4_p4,
    hint6_e4_p4,
    hint5_e3_p4,
    hint4_e2_p4,

    pub fn name(self: CanonicalHintV2Pack) []const u8 {
        return switch (self) {
            .hint8_e6_p4 => "HINT8-E6-P4",
            .hint8_e5_p4 => "HINT8-E5-P4",
            .hint8_e4_p4 => "HINT8-E4-P4",
            .hint6_e4_p4 => "HINT6-E4-P4",
            .hint5_e3_p4 => "HINT5-E3-P4",
            .hint4_e2_p4 => "HINT4-E2-P4",
        };
    }

    pub fn spec(self: CanonicalHintV2Pack) HintV2PackSpec {
        return switch (self) {
            .hint8_e6_p4 => .{ .trunk_width = .hint8, .expert_gate_up_width = .hint6, .expert_down_width = .hint6 },
            .hint8_e5_p4 => .{ .trunk_width = .hint8, .expert_gate_up_width = .hint5, .expert_down_width = .hint5 },
            .hint8_e4_p4 => .{ .trunk_width = .hint8, .expert_gate_up_width = .hint4, .expert_down_width = .hint4 },
            .hint6_e4_p4 => .{ .trunk_width = .hint6, .expert_gate_up_width = .hint4, .expert_down_width = .hint4 },
            .hint5_e3_p4 => .{ .trunk_width = .hint5, .expert_gate_up_width = .hint3, .expert_down_width = .hint3 },
            .hint4_e2_p4 => .{ .trunk_width = .hint4, .expert_gate_up_width = .hint2, .expert_down_width = .hint2 },
        };
    }
};

/// Width specification for a HINT2–HINT8 CUDA pack (supports uniform & mixed `--down-bits`).
pub const HintV2PackSpec = struct {
    trunk_width: config.HintV2Width,
    expert_gate_up_width: config.HintV2Width,
    expert_down_width: config.HintV2Width,
    ple_format: config.PleNgramQuantFormat = .hint4v2_s16d16,

    pub fn fromConfig(cfg: config.Config) HintV2PackSpec {
        const trunk_w = cfg.hint_v2.trunk_width orelse .hint8;
        const exp_w = cfg.hint_v2.expert_width orelse .hint8;
        const down_w = cfg.hint_v2.effectiveExpertDownWidth() orelse exp_w;
        const ple_f = if (cfg.ple_ngram_quant != .unspecified) cfg.ple_ngram_quant else .hint4v2_s16d16;
        return .{
            .trunk_width = trunk_w,
            .expert_gate_up_width = exp_w,
            .expert_down_width = down_w,
            .ple_format = ple_f,
        };
    }

    /// Bytes per single routed expert (`gate_up_proj [2*I_moe, H]` + `down_proj [H, I_moe]`).
    /// For Qwen4-35B-A3B (`H=2048, I_moe=512`), every tensor slice is an exact 16 KiB page multiple.
    pub fn bytesPerRoutedExpert(self: HintV2PackSpec, hidden_size: u32, moe_inter: u32) u64 {
        const gate_up_blocks: u64 = (@as(u64, moe_inter) * 2) * (@as(u64, hidden_size) / 256);
        const down_blocks: u64 = @as(u64, hidden_size) * (@as(u64, moe_inter) / 256);
        return gate_up_blocks * @as(u64, self.expert_gate_up_width.bytesPerBlock()) +
            down_blocks * @as(u64, self.expert_down_width.bytesPerBlock());
    }
};

/// Total published Qwen4-35B-A3B PLE n-gram rows across all 16 heads (`11_520_258_048 / 72`).
pub const PLE_PUBLISHED_TOTAL_ROWS: u64 = 160_003_584;

/// Total 256-weight blocks across Qwen4-35B-A3B quantized 2-D trunk + shared-expert linears
/// (30 GDN layers x 131,072 + 10 QSA layers x 106,496 + 40 shared experts x 12,288).
pub const QWEN4_TRUNK_2D_BLOCKS: u64 = 5_488_640;

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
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

/// Single-owner upfront discrete-GPU byte plan for `CudaExecutor` + `PrefillState` + `MtpDrafter`.
/// Matches exact allocations in `cuda_executor.zig`, `cuda_prefill.zig`, and `cuda_mtp.zig`:
/// - VRAM weights (~19.14 GiB shared): 16.875 GiB NVFP4 experts + 1.323 GiB `dense_i8` + 486 MiB
///   `head_i8` + 337 MiB `hc_fp8` + 124 MiB `dense` + 17 MiB hot Q8_0 embeddings (8,192 rows).
/// - VRAM per-slot state (multiplied by `max_concurrent` in `1..=16`):
///   10 QSA layers (INT8 K/V + FP16 scales + F32 pooled indexer + block_pos + tail/dead)
///   + 30 GDN layers (`2,195,456` B/layer = `62.81 MiB`/slot)
///   + 9-slot PLE conv history (`294,912` B = `0.28 MiB`/slot).
///   Totals: `248.3 MiB`/slot @ 16K, `433.4 MiB`/slot @ 32K, `1,544.4 MiB`/slot @ 128K.
/// - VRAM scratch (shared): decode/batch workspace (`96 MiB` solo / `128 MiB` batched)
///   + overlaid `373 MiB` `PrefillState.buf`.
/// - VRAM drafter (shared, solo/slot-0): MTP dense + Q2_0 experts + 1-layer INT8 KV + scratch.
/// - Host memory (shared): 515 MiB pinned full Q8_0 `token_embd` + 10.73 GiB `MAP_POPULATE` PLE.
pub fn computeCudaMemoryBreakdown(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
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

    // Shared decode/batch workspace (`work_buf` sized for MAX_BATCH_B=16 + batch seg tables).
    const decode_scratch_vram: u64 = if (slots > 1) (128 << 20) else (96 << 20);
    // Overlaid `PrefillState.buf`: 373 MiB up to 128K; grows with `qsa_sel_scores` + `part_scratch` at 512K..1M.
    const sel_scores_bytes: u64 = @max(256 * @max(max_blocks, 4096) * 4, @as(u64, 24 << 20));
    const parts_max: u64 = (@max(max_blocks, 4096) + 4095) / 4096;
    const part_scratch_bytes: u64 = if (parts_max > 1) 256 * parts_max * 513 * 8 else 0;
    const qsa_overlay_extra: u64 = alignUp(sel_scores_bytes + @max(part_scratch_bytes, @as(u64, 16 << 20)), 4096);
    const prefill_scratch_vram: u64 = @max(@as(u64, 373 << 20), (260 << 20) + qsa_overlay_extra);
    const mtp_kv_vram: u64 = kv_q_bytes * 2 + kv_s_bytes * 2;
    const mtp_cap: u64 = @max(@as(u64, 8192), alignUp(ctx, 64));
    const mtp_attn_scratch: u64 = ((mtp_cap + 63) / 64) * 16 * (256 + 2) * 4;
    const mtp_vram: u64 = if (include_mtp)
        alignUp(43_940_864 + 226_492_416 + mtp_kv_vram + mtp_attn_scratch + (24 << 20), 4096)
    else
        0;

    const full_emb_host: u64 = alignUp(@as(u64, cfg.vocab_size) * ((@as(u64, cfg.hidden_size) / 32) * 34), 4096);
    const ple_host: u64 = if (cfg.has_ple) 11_520_258_048 else 0;
    const fixed_weights_vram = alignUp(dense_bytes + emb_hot_bytes, 4096);
    const min_expert_stream_vram = alignUp(@as(u64, cfg.num_experts) * expert_blob, 4096);
    const fixed_non_expert_vram = fixed_weights_vram + slot_state_vram + decode_scratch_vram + prefill_scratch_vram + mtp_vram;

    return .{
        .weights_vram_bytes = weights_vram,
        .fixed_weights_vram_bytes = fixed_weights_vram,
        .min_expert_stream_vram_bytes = min_expert_stream_vram,
        .per_slot_vram_bytes = per_slot_vram,
        .slot_state_vram_bytes = slot_state_vram,
        .decode_scratch_vram_bytes = decode_scratch_vram,
        .prefill_scratch_vram_bytes = prefill_scratch_vram,
        .mtp_vram_bytes = mtp_vram,
        .host_pinned_emb_bytes = full_emb_host,
        .host_ple_mmap_bytes = ple_host,
        .total_vram_bytes = weights_vram + slot_state_vram + decode_scratch_vram + prefill_scratch_vram + mtp_vram,
        .min_streamable_vram_bytes = fixed_non_expert_vram + min_expert_stream_vram,
        .total_host_bytes = full_emb_host + ple_host,
    };
}

pub fn buildMemoryPlanWithResidentExperts(
    cfg: config.Config,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
    resident_experts_opt: ?u64,
) memory_plan.Error!memory_plan.MemoryPlan {
    if (max_concurrent == 0 or max_concurrent > MAX_CONCURRENT_SLOTS) {
        return error.SizeOverflow;
    }
    const bd = computeCudaMemoryBreakdown(cfg, context_window, max_concurrent, include_mtp);
    const total_experts: u64 = @as(u64, cfg.num_hidden_layers) * @as(u64, cfg.num_experts);
    const expert_blob: u64 = 1_769_488;
    const weights_vram: u64 = if (resident_experts_opt) |res| blk: {
        const clamped = @min(res, total_experts);
        break :blk alignUp(bd.fixed_weights_vram_bytes + clamped * expert_blob, 4096);
    } else bd.weights_vram_bytes;
    // Discrete GPU (`shared_memory = false`): VRAM parts count toward GPU budget; pinned emb/PLE are host.
    var plan = try memory_plan.MemoryPlan.init(4096, false);
    try plan.add(.weights, weights_vram);
    try plan.add(.slot_state, bd.slot_state_vram_bytes);
    try plan.add(.scratch, bd.decode_scratch_vram_bytes + bd.prefill_scratch_vram_bytes);
    try plan.add(.drafter, bd.mtp_vram_bytes);
    try plan.add(.staging, bd.host_pinned_emb_bytes + bd.host_ple_mmap_bytes);
    return plan;
}

/// Upfront VRAM + Host RSS memory breakdown for all HINT2–HINT8 v2 CUDA packs
/// (`HINT8-E6-P4`, `HINT8-E5-P4`, `HINT8-E4-P4`, `HINT6-E4-P4`, `HINT5-E3-P4`, `HINT4-E2-P4`,
/// and custom/mixed `--down-bits` compositions).
pub fn computeCudaHintV2MemoryBreakdown(
    cfg: config.Config,
    pack: HintV2PackSpec,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
) CudaMemoryBreakdown {
    const base = computeCudaMemoryBreakdown(cfg, context_window, max_concurrent, include_mtp);

    const per_expert_bytes = pack.bytesPerRoutedExpert(cfg.hidden_size, cfg.moe_intermediate_size);
    const experts_bytes: u64 = @as(u64, cfg.num_hidden_layers) * @as(u64, cfg.num_experts) * per_expert_bytes;
    const trunk_quant_bytes: u64 = QWEN4_TRUNK_2D_BLOCKS * @as(u64, pack.trunk_width.bytesPerBlock());
    const trunk_fixed_bytes: u64 = 130_175_488 + 509_552_640 + 353_740_800;
    const emb_hot_bytes: u64 = @as(u64, EMB_HOT_ROWS) * ((@as(u64, cfg.hidden_size) / 32) * 34);
    const weights_vram = alignUp(experts_bytes + trunk_quant_bytes + trunk_fixed_bytes + emb_hot_bytes, 4096);
    const fixed_weights_vram = alignUp(trunk_quant_bytes + trunk_fixed_bytes + emb_hot_bytes, 4096);
    const min_expert_stream_vram = alignUp(@as(u64, cfg.num_experts) * per_expert_bytes, 4096);
    const fixed_non_expert_vram = fixed_weights_vram + base.slot_state_vram_bytes +
        base.decode_scratch_vram_bytes + base.prefill_scratch_vram_bytes + base.mtp_vram_bytes;

    const ple_row_bytes: u64 = pack.ple_format.expectedRowBytes() orelse 76;
    const ple_host: u64 = if (cfg.has_ple) alignUp(PLE_PUBLISHED_TOTAL_ROWS * ple_row_bytes, 4096) else 0;

    return .{
        .weights_vram_bytes = weights_vram,
        .fixed_weights_vram_bytes = fixed_weights_vram,
        .min_expert_stream_vram_bytes = min_expert_stream_vram,
        .per_slot_vram_bytes = base.per_slot_vram_bytes,
        .slot_state_vram_bytes = base.slot_state_vram_bytes,
        .decode_scratch_vram_bytes = base.decode_scratch_vram_bytes,
        .prefill_scratch_vram_bytes = base.prefill_scratch_vram_bytes,
        .mtp_vram_bytes = base.mtp_vram_bytes,
        .host_pinned_emb_bytes = base.host_pinned_emb_bytes,
        .host_ple_mmap_bytes = ple_host,
        .total_vram_bytes = weights_vram + base.slot_state_vram_bytes + base.decode_scratch_vram_bytes +
            base.prefill_scratch_vram_bytes + base.mtp_vram_bytes,
        .min_streamable_vram_bytes = fixed_non_expert_vram + min_expert_stream_vram,
        .total_host_bytes = base.host_pinned_emb_bytes + ple_host,
    };
}

pub fn buildHintV2MemoryPlan(
    cfg: config.Config,
    pack: HintV2PackSpec,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
) memory_plan.Error!memory_plan.MemoryPlan {
    return buildHintV2MemoryPlanWithResidentExperts(cfg, pack, context_window, max_concurrent, include_mtp, null);
}

pub fn buildHintV2MemoryPlanWithResidentExperts(
    cfg: config.Config,
    pack: HintV2PackSpec,
    context_window: u32,
    max_concurrent: u32,
    include_mtp: bool,
    resident_experts_opt: ?u64,
) memory_plan.Error!memory_plan.MemoryPlan {
    if (max_concurrent == 0 or max_concurrent > MAX_CONCURRENT_SLOTS) {
        return error.SizeOverflow;
    }
    const bd = computeCudaHintV2MemoryBreakdown(cfg, pack, context_window, max_concurrent, include_mtp);
    const total_experts: u64 = @as(u64, cfg.num_hidden_layers) * @as(u64, cfg.num_experts);
    const per_expert_bytes = pack.bytesPerRoutedExpert(cfg.hidden_size, cfg.moe_intermediate_size);
    const weights_vram: u64 = if (resident_experts_opt) |res| blk: {
        const clamped = @min(res, total_experts);
        break :blk alignUp(bd.fixed_weights_vram_bytes + clamped * per_expert_bytes, 4096);
    } else bd.weights_vram_bytes;
    var plan = try memory_plan.MemoryPlan.init(4096, false);
    try plan.add(.weights, weights_vram);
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
    return buildMemoryPlanWithResidentExperts(cfg, context_window, max_concurrent, include_mtp, null);
}

pub fn validateAndSummarize(cfg: config.Config) types.ValidationError!types.RouteManifestSummary {
    if (cfg.pack_format != .cuda and cfg.pack_format != .hint8) {
        return error.RoutePackMismatch;
    }
    if (!isSupportedGeometry(cfg)) {
        return error.InvalidLayerGeometry;
    }
    const counts = try types.checkLayerCounts(cfg);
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

test "routes/cuda: validates Qwen4-35B-A3B NVFP4 geometry, binds SM120 graphs, and computes discrete MemoryPlan" {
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
    try std.testing.expect(plan_b16_128k.loadBytes() < (46 << 30));

    // Streaming 1M INT8-KV plan with 6,390 resident experts fits inside a 32 GiB GPU budget (~27.4 GiB ceiling).
    const plan_1m_full = try buildMemoryPlan(cfg, 1_048_576, 1, true);
    const plan_1m_stream = try buildMemoryPlanWithResidentExperts(cfg, 1_048_576, 1, true, 6390);
    try std.testing.expect(plan_1m_full.loadBytes() > (32 << 30));
    try std.testing.expect(plan_1m_stream.loadBytes() < 29_458_694_144);
    try std.testing.expect(plan_1m_stream.loadBytes() > (25 << 30));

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

test "routes/cuda (#357): HINT2-HINT8 6-pack VRAM + host RSS planner, SSD 16 KiB expert alignment, and mixed --down-bits" {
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

    const packs = [_]CanonicalHintV2Pack{
        .hint8_e6_p4,
        .hint8_e5_p4,
        .hint8_e4_p4,
        .hint6_e4_p4,
        .hint5_e3_p4,
        .hint4_e2_p4,
    };

    var prev_vram: u64 = std.math.maxInt(u64);
    for (packs) |p| {
        const sp = p.spec();
        // Every routed expert blob must be an exact 16 KiB Apple/NVMe page multiple (`hint-v2.md`).
        const exp_bytes = sp.bytesPerRoutedExpert(cfg.hidden_size, cfg.moe_intermediate_size);
        try std.testing.expectEqual(@as(u64, 0), exp_bytes % 16384);

        const bd = computeCudaHintV2MemoryBreakdown(cfg, sp, 32768, 1, true);
        // Strictly monotonically decreasing VRAM from HINT8-E6-P4 down to HINT4-E2-P4.
        try std.testing.expect(bd.total_vram_bytes < prev_vram);
        prev_vram = bd.total_vram_bytes;

        // Host RSS holds 76 B/row L4G16M8-B128F-V2 PLE (~11.33 GiB) + 515 MiB pinned Q8_0 embeddings.
        try std.testing.expect(bd.host_ple_mmap_bytes > (11 << 30));
        try std.testing.expect(bd.host_ple_mmap_bytes < (12 << 30));
        try std.testing.expect(bd.total_host_bytes > (11 << 30));

        const plan = try buildHintV2MemoryPlan(cfg, sp, 32768, 1, true);
        try std.testing.expectEqual(bd.total_vram_bytes, plan.loadBytes());
    }

    // Concrete VRAM envelopes at B=1 @ 32K + MTP:
    // - HINT8-E6-P4 (~28.8 GiB) fits on 32 GiB RTX 5090 / 96 GiB PRO 6000 / 128 GiB GB10.
    // - HINT8-E4-P4 (~20.8 GiB) fits on 24–32 GiB GPUs.
    // - HINT5-E3-P4 (~16.5 GiB) fits comfortably on 24 GiB GPUs.
    // - HINT4-E2-P4 (~12.7 GiB) fits cleanly inside a 16 GiB GPU!
    const bd_e6 = computeCudaHintV2MemoryBreakdown(cfg, CanonicalHintV2Pack.hint8_e6_p4.spec(), 32768, 1, true);
    const bd_e4 = computeCudaHintV2MemoryBreakdown(cfg, CanonicalHintV2Pack.hint8_e4_p4.spec(), 32768, 1, true);
    const bd_e3 = computeCudaHintV2MemoryBreakdown(cfg, CanonicalHintV2Pack.hint5_e3_p4.spec(), 32768, 1, true);
    const bd_e2 = computeCudaHintV2MemoryBreakdown(cfg, CanonicalHintV2Pack.hint4_e2_p4.spec(), 32768, 1, true);
    try std.testing.expect(bd_e6.total_vram_bytes < (31 << 30));
    try std.testing.expect(bd_e4.total_vram_bytes < (22 << 30));
    try std.testing.expect(bd_e3.total_vram_bytes < (18 << 30));
    try std.testing.expect(bd_e2.total_vram_bytes < (14 << 30));

    // Mixed --down-bits (`HINT5` trunk + `HINT3` gate_up + `HINT5` down_proj) lies strictly
    // between uniform `HINT5-E3-P4` and `HINT5` trunk + `HINT5` experts.
    const mixed_sp: HintV2PackSpec = .{
        .trunk_width = .hint5,
        .expert_gate_up_width = .hint3,
        .expert_down_width = .hint5,
    };
    const bd_mix = computeCudaHintV2MemoryBreakdown(cfg, mixed_sp, 32768, 1, true);
    const bd_e5 = computeCudaHintV2MemoryBreakdown(cfg, CanonicalHintV2Pack.hint8_e5_p4.spec(), 32768, 1, true);
    try std.testing.expect(bd_mix.total_vram_bytes > bd_e3.total_vram_bytes);
    try std.testing.expect(bd_mix.total_vram_bytes < bd_e5.total_vram_bytes);
}
