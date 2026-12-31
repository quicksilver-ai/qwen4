// SPDX-License-Identifier: Apache-2.0
//! `routes/rdna` — Native AMD RDNA (gfx1151 Strix Halo & gfx1201 R9700) Direct-ROCr HSA
//! execution route for `quicksilver-ai/qwen4` (quicksilver-ai/qwen4#9, #207, #310).
//!
//! Single-owner fail-closed `(TensorRole, WeightFormat)` -> HSACO kernel binding table:
//! every prefill and decode GEMM/MoE/LM-head tensor must match an entry in `resolveRoleKernel`
//! or checkpoint open refuses it fail-closed (`error.UnsupportedTensorFormat`).

const std = @import("std");
const config = @import("../../config.zig");
const kv_cache = @import("../../kv_cache.zig");
const served_model = @import("../../shared/served_model.zig");
const types = @import("../types.zig");

pub const MAX_PREFILL_CHUNK: u32 = 512;
/// Wave 1.5 (`ROCm/plasm` `63fd4bb`) `gfx1151` inner trunk piece size (`PF_C = 2048`)
/// and outer MoE-grouped chunk size (`PF_MOE_C = 8192`).
pub const WAVE15_TRUNK_CHUNK: u32 = 2048;
pub const WAVE15_MOE_CHUNK: u32 = 8192;
/// Supported per-chip RDNA prefill chunk ladders for `load_policy.choose` (`prefill_chunk = 0`), smallest first.
pub const PREFILL_CHUNKS_GFX1151 = [_]u32{ 512, 2048, 4096, WAVE15_MOE_CHUNK };
pub const PREFILL_CHUNKS_GFX1201 = [_]u32{ MAX_PREFILL_CHUNK };
pub const PREFILL_CHUNKS = PREFILL_CHUNKS_GFX1201;

pub fn prefillChunksForChip(chip: TargetChip) []const u32 {
    return switch (chip) {
        .gfx1151 => &PREFILL_CHUNKS_GFX1151,
        .gfx1201 => &PREFILL_CHUNKS_GFX1201,
    };
}
pub const MAX_DECODE_BATCH: u32 = 8;
pub const QSA_POOL_STRIDE: u32 = 4;
/// Maximum QSA sparse token budget supported by the compiled 33-chunk split-KV kernels
/// (`k_qsa_attn` / `k_qsa_combine`: 512 top-k blocks * 4 tokens/block = 2048 -> `n_cells <= 2051`
/// -> `n_chunks = ceil(2051 / 64) = 33`; budget > 2048 would overflow the 33-entry stride).
pub const MAX_QSA_SPARSE_BUDGET: u32 = 2048;
pub const GDN_V_HEADS: u32 = 32;
pub const GDN_HEAD_DIM: u32 = 128;
pub const GDN_CONV_HISTORY: u32 = 3;
pub const GDN_CONV_CHANNELS: u32 = 8192;
pub const PLE_CONV_HISTORY: u32 = 9;
pub const DFLASH2_WINDOW: u32 = 2048;
pub const DFLASH2_KV_HEADS: u32 = 2;
pub const DFLASH2_HEAD_DIM: u32 = 128;
pub const DFLASH2_TAPS: u32 = 5;
pub const MAX_DFLASH2_DRAFT: u32 = 7;
pub const Q8_0_BLOCK_ELEMS: u32 = 32;
pub const Q8_0_BLOCK_BYTES: u32 = 34;
pub const Q8_1_BLOCK_ELEMS: u32 = 32;
pub const Q8_1_BLOCK_BYTES: u32 = 40;
// The sizes of the prebuilt RDNA kernels: own numbers, never taken from `served_model`, whose numbers come from the Metal
// kernels. `isSupportedGeometry` reads that table, so the block below stops the build if one of them differs.
pub const SUPPORTED_HIDDEN_SIZE: u32 = 2048;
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
pub const SUPPORTED_PLE_NGRAM_SIZE: u32 = 3;
pub const SUPPORTED_PLE_HEADS_PER_NGRAM: u32 = 8;
pub const SUPPORTED_PLE_HEAD_DIM: u32 = 128;
pub const SUPPORTED_RMS_EPS: f32 = 1.0e-6;
comptime {
    for ([_][2]u32{
        .{ SUPPORTED_HIDDEN_SIZE, served_model.HIDDEN },
        .{ SUPPORTED_Q_HEADS, served_model.HEADS },
        .{ SUPPORTED_KV_HEADS, served_model.KV_HEADS },
        .{ SUPPORTED_HEAD_DIM, served_model.HEAD_DIM },
        .{ SUPPORTED_HC_COUNT, served_model.HC_COUNT },
        .{ SUPPORTED_HC_LOWRANK, served_model.HC_LOWRANK },
        .{ SUPPORTED_MOE_EXPERTS, served_model.MAX_EXPERTS },
        .{ SUPPORTED_MOE_TOPK, served_model.EXPERTS_PER_TOKEN },
        .{ SUPPORTED_MOE_INTER, served_model.EXPERT_INNER },
        .{ SUPPORTED_SHARED_INTER, served_model.EXPERT_INNER },
        .{ SUPPORTED_ROTARY_DIMS, served_model.ROTARY_DIMS },
        .{ SUPPORTED_QSA_HEADS, served_model.INDEX_HEADS },
        .{ SUPPORTED_QSA_HEAD_DIM, served_model.INDEX_HEAD_DIM },
        .{ SUPPORTED_QSA_BUDGET, served_model.INDEX_BUDGET },
        .{ MAX_QSA_SPARSE_BUDGET, served_model.INDEX_BUDGET },
        .{ SUPPORTED_QSA_COMPRESS_RATIO, served_model.INDEX_RATIO },
        .{ SUPPORTED_PLE_CONV_KERNEL, served_model.PLE_CONV_WIDTH },
        .{ SUPPORTED_PLE_NGRAM_SIZE, served_model.PLE_NGRAM_SIZE },
        .{ @bitCast(SUPPORTED_RMS_EPS), @bitCast(served_model.NORM_EPS) },
        .{ GDN_V_HEADS, served_model.GDN_VALUE_HEADS },
        .{ GDN_HEAD_DIM, served_model.GDN_HEAD_DIM },
        .{ GDN_CONV_CHANNELS, served_model.GDN_QKV_DIM },
        .{ GDN_CONV_HISTORY, served_model.GDN_CONV_TAPS - 1 },
    }) |pair| if (pair[0] != pair[1]) @compileError(std.fmt.comptimePrint("the RDNA kernels are built for {d}, served_model says {d}", .{ pair[0], pair[1] }));
}
/// Built-in RoPE base frequency inside the AMD RDNA QSA rotary kernels (`gfx1151` and `gfx1201`).
pub const WAVE1_QK_ROPE_THETA: f32 = 10_000_000.0;
/// Single-owner `einfo` scratch buffer size (64 KiB) shared by `rdna_executor` and `rdna_contracts`.
pub const EINFO_BYTES: u64 = 65_536;

/// Single-owner predicate for Wave 1 (`ROCm/plasm` `63fd4bb`) `PF_MOE_C=8192` pipelined prefill
/// (`gfx1151` Strix Halo). `gfx1201` (R9700) uses `c512` F16-KV prefill kernels.
pub fn usesWave1Prefill(chip: TargetChip) bool {
    return chip == .gfx1151;
}

/// Maximum prefill outer chunk size supported by `chip`:
/// `8192` (`PF_MOE_C`) on `gfx1151` Wave 1.5, `512` (`c512`) on `gfx1201`.
pub fn maxPrefillChunkForChip(chip: TargetChip) u32 {
    return if (usesWave1Prefill(chip)) WAVE15_MOE_CHUNK else MAX_PREFILL_CHUNK;
}

/// Default prefill outer chunk size when `options_json` omits `"prefill_chunk"`:
/// `8192` (`PF_MOE_C`) on `gfx1151` Wave 1.5, `512` on `gfx1201`.
pub fn defaultPrefillChunkForChip(chip: TargetChip) u32 {
    return if (usesWave1Prefill(chip)) WAVE15_MOE_CHUNK else MAX_PREFILL_CHUNK;
}

/// Fail-closed check that `cfg.rope_theta` matches the built-in `1e7` frequency of
/// the AMD RDNA QSA rotary kernels (`gfx1151` and `gfx1201`).
pub fn isWave1RopeThetaSupported(rope_theta: f32) bool {
    return rope_theta == WAVE1_QK_ROPE_THETA;
}

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

/// Single-owner geometry predicate shared between `validateAndSummarize`, `load_bytes`, and `open`.
/// The values that the kernels serve are those of `served_model`; the RDNA kernels take exactly
/// 256 experts and built-in `rope_theta = 1e7`.
pub fn isSupportedGeometry(cfg: config.Config) bool {
    return cfg.num_hidden_layers > 0 and
        cfg.vocab_size > 0 and
        served_model.firstUnserved(&cfg) == null and
        cfg.num_experts == SUPPORTED_MOE_EXPERTS and
        isWave1RopeThetaSupported(cfg.rope_theta);
}

/// The value that makes `isSupportedGeometry` false, as text in `buf`. Empty if it is none of the served values.
pub fn unsupportedValue(cfg: config.Config, buf: []u8) []const u8 {
    const file = cfg.fileName();
    if (cfg.num_experts != SUPPORTED_MOE_EXPERTS)
        return std.fmt.bufPrint(buf, "{s}: {s} is {d}, the AMD kernels serve {d}", .{ file, cfg.keyName("num_experts"), cfg.num_experts, SUPPORTED_MOE_EXPERTS }) catch "";
    if (!isWave1RopeThetaSupported(cfg.rope_theta))
        return std.fmt.bufPrint(buf, "{s}: {s} is {d}, the AMD kernels serve {d}", .{ file, cfg.keyName("rope_theta"), cfg.rope_theta, WAVE1_QK_ROPE_THETA }) catch "";
    const value = served_model.firstUnserved(&cfg) orelse return "";
    return std.fmt.bufPrint(buf, "{s}: {f}", .{ file, value }) catch "";
}

/// Single-owner per-slot GPU state breakdown of `RdnaExecutor` (`computeRdnaMemoryPlan` + `stateRegionRemaining`): F32 KV, QSA
/// indexer and pool, GDN + conv1d + PLE state with 9-slot checkpoints, and the DFlash-2 ring and taps.
pub const RdnaSlotLayout = struct {
    full_attn_layers: u32,
    mtp_attn_layers: u32 = 0,
    gdn_layers: u32,
    ple_layers: u32,
    /// Number of GDN state ring slots (`1` live state + `gdn_ring_slots - 1` verify checkpoints):
    /// `5` (`1 + 4`) for MTP=3 / plain decode, `9` (`1 + 8`) when DFlash-2 is attached.
    gdn_ring_slots: u32 = 1 + MAX_DECODE_BATCH,
    /// Per-layer unit sizes (single owner for `stateRegionRemaining`, #142 review a).
    one_kv_plane_bytes: u64,
    one_qsa_ik_bytes: u64,
    one_qsa_idx_bytes: u64,
    one_gdn_state_bytes: u64,
    one_conv_state_bytes: u64,
    one_ple_state_bytes: u64,
    kv_bytes: u64,
    qsa_ik_bytes: u64,
    qsa_idx_bytes: u64,
    gdn_state_bytes: u64,
    gdn_ckpt_bytes: u64,
    conv_bytes: u64,
    conv_ckpt_bytes: u64,
    ple_bytes: u64,
    ple_ckpt_bytes: u64,
    dflash2_bytes: u64,
    mtp_bytes: u64 = 0,
    total_bytes: u64,
};

pub fn computeRdnaSlotLayoutForChip(chip: TargetChip, cfg: config.Config, context_window: u32) RdnaSlotLayout {
    return computeRdnaSlotLayoutForChipEx(chip, cfg, context_window, true);
}

pub fn computeRdnaSlotLayoutForChipEx(
    chip: TargetChip,
    cfg: config.Config,
    context_window: u32,
    include_dflash2: bool,
) RdnaSlotLayout {
    const ctx: u64 = @max(context_window, 1);
    const hidden: u64 = @max(cfg.hidden_size, 256);
    const kv_heads: u64 = @max(cfg.num_key_value_heads, 1);
    const head_dim: u64 = @max(cfg.head_dim, 128);

    var n_full: u32 = 0;
    var n_gdn: u32 = 0;
    var n_ple: u32 = 0;
    for (0..cfg.num_hidden_layers) |l| {
        if (cfg.isFullAttnLayer(@intCast(l))) n_full += 1 else n_gdn += 1;
        if (cfg.isPleLayer(@intCast(l))) n_ple += 1;
    }

    _ = chip;
    // Wave 1B `QSA_KV_F16` on `gfx1151` & `gfx1201`: F16 KV cache padded up to whole 4-token blocks
    // (`ceil4(ctx)`). When built-in `blk.40` MTP (`num_nextn_predict_layers > 0`) is present and
    // no external DFlash-2 drafter overrides it, reserve +1 QSA KV/IK/IP layer (`state_idx = n_full`)
    // plus `mtp_h` / `mtp_h_tmp` / `mtp_h_verify[0..7]` (320 KiB/slot for `hidden=2048`).
    const n_mtp_attn: u32 = if (!include_dflash2 and cfg.num_nextn_predict_layers > 0) 1 else 0;
    const n_qsa_total: u64 = @as(u64, n_full) + @as(u64, n_mtp_attn);
    const kv_elem_bytes: u64 = @sizeOf(u16);
    const kv_rows: u64 = alignUp(ctx, QSA_POOL_STRIDE);
    const one_kv_plane = kv_rows * kv_heads * head_dim * kv_elem_bytes;
    const per_slot_kv = alignUp(n_qsa_total * 2 * one_kv_plane, 4096);
    const n_blocks = (ctx + QSA_POOL_STRIDE - 1) / QSA_POOL_STRIDE;
    const one_qsa_ik = ctx * 128 * @sizeOf(f32);
    const per_slot_qsa_ik = alignUp(n_qsa_total * one_qsa_ik, 4096);
    const one_qsa_idx = n_blocks * 128 * @sizeOf(u16);
    const per_slot_qsa_idx = alignUp(n_qsa_total * one_qsa_idx, 4096);
    // Single-owner GDN ring sizing: slot 0 lives in `gdn_state`, slots `1..gdn_ckpt_slots` live in
    // `gdn_ckpt` (zero dead slot-0 allocation). MTP=3 / plain decode uses `B <= 4` (`4` ckpts = 240 MiB/slot);
    // DFlash-2 uses `B <= 8` (`8` ckpts = 480 MiB/slot).
    const gdn_ckpt_slots: u32 = if (include_dflash2) MAX_DECODE_BATCH else 4;
    const gdn_ring_slots: u32 = 1 + gdn_ckpt_slots;
    const one_gdn_state = @as(u64, GDN_V_HEADS) * GDN_HEAD_DIM * GDN_HEAD_DIM * @sizeOf(f32);
    const per_slot_gdn_state = alignUp(@as(u64, n_gdn) * one_gdn_state, 4096);
    const per_slot_gdn_ckpt = alignUp(@as(u64, n_gdn) * @as(u64, gdn_ckpt_slots) * one_gdn_state, 4096);
    const one_conv_state = @as(u64, GDN_CONV_HISTORY) * GDN_CONV_CHANNELS * @sizeOf(f32);
    const per_slot_conv = alignUp(@as(u64, n_gdn) * one_conv_state, 4096);
    const per_slot_conv_ckpt = alignUp(@as(u64, n_gdn) * (1 + MAX_DECODE_BATCH) * one_conv_state, 4096);
    const one_ple_state = @as(u64, PLE_CONV_HISTORY) * (4 * hidden) * @sizeOf(f32);
    const per_slot_ple = alignUp(@as(u64, n_ple) * one_ple_state, 4096);
    const per_slot_ple_ckpt = alignUp(@as(u64, n_ple) * (1 + MAX_DECODE_BATCH) * one_ple_state, 4096);
    const per_slot_df: u64 = if (include_dflash2)
        alignUp(5 * 2 * DFLASH2_WINDOW * DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM * @sizeOf(f32) +
            MAX_DECODE_BATCH * DFLASH2_TAPS * hidden * @sizeOf(f32), 4096)
    else
        0;
    const per_slot_mtp: u64 = if (n_mtp_attn > 0)
        alignUp((2 + MAX_DECODE_BATCH) * 4 * hidden * @sizeOf(f32), 4096)
    else
        0;

    const total = per_slot_kv + per_slot_qsa_ik + per_slot_qsa_idx +
        per_slot_gdn_state + per_slot_gdn_ckpt + per_slot_conv + per_slot_conv_ckpt +
        per_slot_ple + per_slot_ple_ckpt + per_slot_df + per_slot_mtp;

    return .{
        .full_attn_layers = n_full,
        .mtp_attn_layers = n_mtp_attn,
        .gdn_layers = n_gdn,
        .ple_layers = n_ple,
        .gdn_ring_slots = gdn_ring_slots,
        .one_kv_plane_bytes = one_kv_plane,
        .one_qsa_ik_bytes = one_qsa_ik,
        .one_qsa_idx_bytes = one_qsa_idx,
        .one_gdn_state_bytes = one_gdn_state,
        .one_conv_state_bytes = one_conv_state,
        .one_ple_state_bytes = one_ple_state,
        .kv_bytes = per_slot_kv,
        .qsa_ik_bytes = per_slot_qsa_ik,
        .qsa_idx_bytes = per_slot_qsa_idx,
        .gdn_state_bytes = per_slot_gdn_state,
        .gdn_ckpt_bytes = per_slot_gdn_ckpt,
        .conv_bytes = per_slot_conv,
        .conv_ckpt_bytes = per_slot_conv_ckpt,
        .ple_bytes = per_slot_ple,
        .ple_ckpt_bytes = per_slot_ple_ckpt,
        .dflash2_bytes = per_slot_df,
        .mtp_bytes = per_slot_mtp,
        .total_bytes = total,
    };
}

/// Chip-agnostic conservative per-slot layout (upper bound using F32 KV cache for route summary).
pub fn computeRdnaSlotLayout(cfg: config.Config, context_window: u32) RdnaSlotLayout {
    return computeRdnaSlotLayoutForChip(.gfx1201, cfg, context_window);
}

pub const RDNA_KERNEL_GROUPS = [_][]const u8{
    "quickgroup_rdna_matmul",
    "quickgroup_rdna_attn",
    "quickgroup_rdna_moe",
    "quickgroup_rdna_recurrent",
    "quickgroup_rdna_sampling",
    "quickgroup_rdna_drafter",
    "quickgroup_formats",
};

pub const QWEN4_MODEL_GRAPHS = [_][]const u8{
    "qwen4_ple_gather_host_bf16",
    "qwen4_ple_gather_dev_bf16",
    "qwen4_dflash2_dyn_conv_stage0",
    "qwen4_dflash2_dyn_conv_stage1",
    "qwen4_dflash2_dyn_conv_rmsnorm",
};

/// Lossless native GGUF weight formats recognized by the RDNA contract table.
pub const WeightFormat = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q8_0 = 8,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    iq4_nl = 20,
    iq4_xs = 23,
    bf16 = 30,
};

/// Every matrix/projection role dispatched by the Qwen4 AMD RDNA executor.
pub const TensorRole = enum {
    hc_dn,
    hc_up,
    qsa_q,
    qsa_k,
    qsa_v,
    qsa_out,
    gdn_in,
    gdn_ba,
    gdn_out,
    indexer_q,
    indexer_k,
    ple_key,
    ple_val,
    router,
    moe_gu,
    moe_dn,
    shexp_gu,
    shexp_dn,
    lm_head,
};

/// Which `einfo` grouped-MoE tile list a prefill MoE kernel walks (`#120`):
/// - `tiles_16`: count at `einfo + 0x800`, 16-row tile descriptors at `einfo + 0x1000`
/// - `tiles_32`: count at `einfo + 0x804`, 32-row tile descriptors at `einfo + 0x3000`
pub const MoeTileList = enum(u8) {
    none = 0,
    tiles_16 = 16,
    tiles_32 = 32,
};

/// Single-owner safe upper-bound tile count for `c * SUPPORTED_MOE_TOPK` routed slots grouped
/// into the tile list walked by the chosen prefill MoE kernel (`tiles_16` vs `tiles_32`, #120/#108).
pub fn pfMoeMaxTiles(c: u32, tile_list: MoeTileList) u32 {
    const n_slots: u32 = c * SUPPORTED_MOE_TOPK;
    if (n_slots == 0) return 0;
    const tile_rows: u32 = switch (tile_list) {
        .tiles_16 => 16,
        .tiles_32 => 32,
        .none => unreachable,
    };
    return @min(n_slots, SUPPORTED_MOE_EXPERTS + (n_slots - 1) / tile_rows);
}

pub const TargetChip = enum {
    gfx1151,
    gfx1201,
};

pub const RoleKernelPair = struct {
    prefill: [:0]const u8,
    decode: [:0]const u8,
    pf_grid_wg: u32 = 0,
    pf_moe_tile_list: MoeTileList = .none,
};

/// Authoritative fail-closed table mapping `(TargetChip, TensorRole, WeightFormat)` to the exact
/// AOT HSACO kernel pair `(prefill, decode)` and exact prefill workgroup grid `pf_grid_wg`.
/// - On verified `gfx1151` (Strix Halo):
///   * Prefill routes to Wave 1A `ROCm/plasm` `63fd4bb` FP16-WMMA (`c2048`) kernels (supports
///     both `Q4_0` and lossless native `Q8_0` dense weights, plus `Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`
///     MoE and `BF16` router/PLE/indexer).
///   * Decode routes Q8_0 batched roles to `k_gemv_q8_b8_exact` (0-ULP bit-identical to B=1
///     `k_gemv_q8`, #204).
/// - On `gfx1201` (R9700): keeps legacy `c512` prefill and F32-KV decode kernels until verified
///   live on RDNA 4 hardware.
pub fn resolveRoleKernelForChip(chip: TargetChip, role: TensorRole, fmt: WeightFormat) ?RoleKernelPair {
    if (usesWave1Prefill(chip)) {
        const q8_b8_dec: [:0]const u8 = "k_gemv_q8_b8_exact";
        return switch (role) {
            .hc_dn => switch (fmt) {
                .q8_0 => .{ .prefill = "pf_gemm_hc_dn_c2048", .decode = q8_b8_dec, .pf_grid_wg = 640 },
                else => null,
            },
            .hc_up => switch (fmt) {
                .q8_0 => .{ .prefill = "pf_gemm_hc_upmix_c2048", .decode = "k_hc_up_mix_b8", .pf_grid_wg = 4096 },
                else => null,
            },
            .qsa_q, .qsa_k, .qsa_v => switch (fmt) {
                .q4_0 => .{ .prefill = "pf_gemm_h16_qsa_in_c2048", .decode = "k_gemv_q4_0_b8_fast", .pf_grid_wg = 1152 },
                .q8_0 => .{ .prefill = "pf_gemm_h16_qsa_in_q8_c2048", .decode = q8_b8_dec, .pf_grid_wg = 1152 },
                else => null,
            },
            .qsa_out => switch (fmt) {
                .q4_0 => .{ .prefill = "pf_gemm_h16_out_c2048", .decode = "k_gemv_q4_0_b8_fast", .pf_grid_wg = 256 },
                .q8_0 => .{ .prefill = "pf_gemm_h16_out_q8_c2048", .decode = q8_b8_dec, .pf_grid_wg = 256 },
                else => null,
            },
            .gdn_in => switch (fmt) {
                .q4_0 => .{ .prefill = "pf_gemm_h16o_gdn_in_c2048", .decode = "k_gemv_q4_0_b8_fast", .pf_grid_wg = 1536 },
                .q8_0 => .{ .prefill = "pf_gemm_h16o_gdn_in_q8_c2048", .decode = q8_b8_dec, .pf_grid_wg = 1536 },
                else => null,
            },
            .gdn_ba => switch (fmt) {
                .q8_0 => .{ .prefill = "pf_gemm_ba_c2048", .decode = q8_b8_dec, .pf_grid_wg = 32 },
                else => null,
            },
            .gdn_out => switch (fmt) {
                .q4_0 => .{ .prefill = "pf_gemm_h16_out_c2048", .decode = "k_gemv_q4_0_b8_fast", .pf_grid_wg = 256 },
                .q8_0 => .{ .prefill = "pf_gemm_h16_out_q8_c2048", .decode = q8_b8_dec, .pf_grid_wg = 256 },
                else => null,
            },
            .indexer_q, .indexer_k => switch (fmt) {
                .bf16 => .{ .prefill = "pf_gemm_bf16_indexer_c2048", .decode = "qs_fusion_gemv_bf16_f32", .pf_grid_wg = 640 },
                else => null,
            },
            .ple_key, .ple_val => switch (fmt) {
                .bf16 => .{ .prefill = "pf_gemm_bf16_ple_c2048", .decode = "qs_fusion_gemv_bf16_f32", .pf_grid_wg = 10240 },
                else => null,
            },
            .router => switch (fmt) {
                // `RdnaExecutor.init` converts `.f32` router weights to IEEE-754 RNE BF16 at load time on `gfx1151`.
                .bf16, .f32 => .{ .prefill = "pf_gemm_bf16_router_c2048", .decode = "qs_fusion_gemv_bf16_f32", .pf_grid_wg = 256 },
                else => null,
            },
            .moe_gu => switch (fmt) {
                .iq4_xs => .{ .prefill = "pf_gemm_moe_hgu_iq4xs_c2048", .decode = "k_moe_gu_iq4xs_b8_sr_q8", .pf_grid_wg = 2048, .pf_moe_tile_list = .tiles_32 },
                .q4_k => .{ .prefill = "pf_gemm_moe_hgu_q4k_c2048", .decode = "k_moe_gu_q4k_b8_sr_q8", .pf_grid_wg = 2048, .pf_moe_tile_list = .tiles_32 },
                .q5_k => .{ .prefill = "pf_gemm_moe_hgu_q5k_c2048", .decode = "k_moe_gu_q5k_b8_sr_q8", .pf_grid_wg = 2048, .pf_moe_tile_list = .tiles_16 },
                else => null,
            },
            .moe_dn => switch (fmt) {
                .q5_k => .{ .prefill = "pf_gemm_moe_hdn_q5k_y16_c2048", .decode = "k_moe_dn_q5k_b8_pipe", .pf_grid_wg = 4096, .pf_moe_tile_list = .tiles_16 },
                .q6_k => .{ .prefill = "pf_gemm_moe_hdn_q6k_y16_c2048", .decode = "k_moe_dn_q6k_b8_pipe", .pf_grid_wg = 4096, .pf_moe_tile_list = .tiles_16 },
                else => null,
            },
            .shexp_gu => switch (fmt) {
                .q4_0 => .{ .prefill = "pf_gemm_h16_shexp_gu_c2048", .decode = "k_shexp_gu_q4_0_b8", .pf_grid_wg = 128 },
                .q8_0 => .{ .prefill = "pf_gemm_h16_shexp_gu_q8_c2048", .decode = q8_b8_dec, .pf_grid_wg = 128 },
                else => null,
            },
            .shexp_dn => switch (fmt) {
                .q4_0 => .{ .prefill = "pf_gemm_h16a_shexp_dn_c2048", .decode = "k_gemv_q4_0_b8_k512", .pf_grid_wg = 256 },
                .q8_0 => .{ .prefill = "pf_gemm_h16a_shexp_dn_q8_c2048", .decode = q8_b8_dec, .pf_grid_wg = 256 },
                else => null,
            },
            .lm_head => switch (fmt) {
                .q4_0 => .{ .prefill = "k_gemv_q4_0_b8_fast", .decode = "k_gemv_q4_0_b8_fast" },
                .q8_0 => .{ .prefill = q8_b8_dec, .decode = q8_b8_dec },
                else => null,
            },
        };
    }
    const q8_b8_dec: [:0]const u8 = "k_gemv_q8_b8_fast";
    const q8_k8192_dec: [:0]const u8 = "k_gemv_q8_b8_k8192";
    const q8_shexp_dn_dec: [:0]const u8 = "k_gemv_q8";
    return switch (role) {
        .hc_dn => switch (fmt) {
            .q8_0 => .{ .prefill = "pf_gemm_hc_dn_c512", .decode = q8_k8192_dec, .pf_grid_wg = 80 },
            else => null,
        },
        .hc_up => switch (fmt) {
            .q8_0 => .{ .prefill = "pf_gemm_hc_up_c512", .decode = "k_hc_up_mix_b8", .pf_grid_wg = 2048 },
            else => null,
        },
        .qsa_q, .qsa_k, .qsa_v => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_qsa_in_c512", .decode = "k_gemv_q4_0_b8_fast", .pf_grid_wg = 1152 },
            .q8_0 => .{ .prefill = "pf_gemm_qsa_in_q8_c512", .decode = q8_b8_dec, .pf_grid_wg = 2304 },
            else => null,
        },
        .qsa_out => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_out_c512", .decode = "k_gemv_q4_0_b8_fast", .pf_grid_wg = 256 },
            .q8_0 => .{ .prefill = "pf_gemm_out_q8_c512", .decode = q8_b8_dec, .pf_grid_wg = 512 },
            else => null,
        },
        .gdn_in => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_gdn_in_c512", .decode = "k_gemv_q4_0_b8_fast", .pf_grid_wg = 1536 },
            .q8_0 => .{ .prefill = "pf_gemm_gdn_in_q8_c512", .decode = q8_b8_dec, .pf_grid_wg = 3072 },
            else => null,
        },
        .gdn_ba => switch (fmt) {
            .q8_0 => .{ .prefill = "pf_gemm_gdn_ba_c512", .decode = q8_b8_dec, .pf_grid_wg = 16 },
            else => null,
        },
        .gdn_out => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_out_c512", .decode = "k_gemv_q4_0_b8_fast", .pf_grid_wg = 256 },
            .q8_0 => .{ .prefill = "pf_gemm_out_q8_c512", .decode = q8_b8_dec, .pf_grid_wg = 512 },
            else => null,
        },
        .indexer_q, .indexer_k => switch (fmt) {
            .bf16 => .{ .prefill = "pf_gemm_bf16_indexer_c512", .decode = "qs_fusion_gemv_bf16_f32", .pf_grid_wg = 160 },
            else => null,
        },
        .ple_key, .ple_val => switch (fmt) {
            .bf16 => .{ .prefill = "pf_gemm_bf16_ple_c512", .decode = "qs_fusion_gemv_bf16_f32", .pf_grid_wg = 2560 },
            else => null,
        },
        .router => switch (fmt) {
            // `RdnaExecutor.init` converts `.f32` router weights to IEEE-754 RNE BF16 at load time on both `gfx1151` and `gfx1201`.
            .bf16, .f32 => .{ .prefill = "pf_gemm_bf16_router_c512", .decode = "qs_fusion_gemv_bf16_f32", .pf_grid_wg = 64 },
            else => null,
        },
        .moe_gu => switch (fmt) {
            .iq4_xs => .{ .prefill = "pf_gemm_moe_gu_iq4xs_c512", .decode = "k_moe_gu_iq4xs_b8_sr_q8", .pf_moe_tile_list = .tiles_32 },
            .q4_k => .{ .prefill = "pf_gemm_moe_gu_q4k_c512", .decode = "k_moe_gu_q4k_b8_sr_q8", .pf_moe_tile_list = .tiles_32 },
            .q5_k => .{ .prefill = "pf_gemm_moe_gu_q5k_c512", .decode = "k_moe_gu_q5k_b8_sr_q8", .pf_moe_tile_list = .tiles_16 },
            else => null,
        },
        .moe_dn => switch (fmt) {
            .q5_k => .{ .prefill = "pf_gemm_moe_dn_q5k_c512", .decode = "k_moe_dn_q5k_b8_pipe", .pf_moe_tile_list = .tiles_16 },
            .q6_k => .{ .prefill = "pf_gemm_moe_dn_q6k_c512", .decode = "k_moe_dn_q6k_b8_pipe", .pf_moe_tile_list = .tiles_16 },
            else => null,
        },
        .shexp_gu => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_shexp_gu_c512", .decode = "k_shexp_gu_q4_0_b8", .pf_grid_wg = 128 },
            .q8_0 => .{ .prefill = "pf_gemm_shexp_gu_q8_c512", .decode = q8_b8_dec, .pf_grid_wg = 256 },
            else => null,
        },
        .shexp_dn => switch (fmt) {
            .q4_0 => .{ .prefill = "pf_gemm_shexp_dn_c512", .decode = "k_gemv_q4_0_b8_k512", .pf_grid_wg = 256 },
            .q8_0 => .{ .prefill = "pf_gemm_shexp_dn_q8_c512", .decode = q8_shexp_dn_dec, .pf_grid_wg = 512 },
            else => null,
        },
        .lm_head => switch (fmt) {
            .q4_0 => .{ .prefill = "k_gemv_q4_0_b8_fast", .decode = "k_gemv_q4_0_b8_fast" },
            .q8_0 => .{ .prefill = q8_b8_dec, .decode = q8_b8_dec },
            else => null,
        },
    };
}

/// Chip-independent role/format compatibility lookup (delegates to `.gfx1201` defaults;
/// callers selecting live decode kernels must call `resolveRoleKernelForChip`).
pub fn resolveRoleKernel(role: TensorRole, fmt: WeightFormat) ?RoleKernelPair {
    return resolveRoleKernelForChip(.gfx1201, role, fmt);
}

pub const LayerTensorFormats = struct {
    in_proj: WeightFormat = .q4_0,
    out_proj: WeightFormat = .q4_0,
    moe_gu: WeightFormat = .q4_k,
    moe_dn: WeightFormat = .q5_k,
    shexp_gu: WeightFormat = .q4_0,
    shexp_dn: WeightFormat = .q4_0,
};

/// Validates that `cfg` is a legal AMD RDNA GGUF Qwen4 pack and produces its route summary.
/// Refuses non-GGUF packs, non-MoE configs, and any geometry unsupported by the fixed RDNA
/// assembly kernels fail-closed (`error.RoutePackMismatch` / `error.InvalidLayerGeometry`).
pub fn validateAndSummarize(cfg: config.Config) types.ValidationError!types.RouteManifestSummary {
    if (cfg.pack_format != .rdna_gguf) {
        return error.RoutePackMismatch;
    }
    if (!isSupportedGeometry(cfg)) {
        return error.InvalidLayerGeometry;
    }
    const counts = kv_cache.countLayers(cfg);
    return .{
        .active_route = .rdna_gguf,
        .pack_format = cfg.pack_format,
        .num_layers = cfg.num_hidden_layers,
        .full_attn_layers = counts.full_attn_layers,
        .gdn_layers = counts.gdn_layers,
        .uses_int8_activations = true, // 40-byte F32-scale Q8_1 activation blocks
        .uses_fwht256 = false,
        .uses_sigtab_bf16_gates = false,
        .uses_q4_row_invariant = false,
        .turbonax_groups = &RDNA_KERNEL_GROUPS,
        .qwen4_model_graphs = &QWEN4_MODEL_GRAPHS,
    };
}

/// Resolves layer kernel bindings directly from the layer's actual GGUF tensor formats,
/// failing closed with `error.UnsupportedTensorFormat` if any tensor format is not supported.
pub fn layerPlanForFormats(
    cfg: config.Config,
    layer_idx: u32,
    is_prefill: bool,
    fmts: LayerTensorFormats,
) error{UnsupportedTensorFormat}!types.LayerGraphBinding {
    const kind = types.layerKindFor(cfg, layer_idx);
    const has_ple = cfg.isPleLayer(layer_idx);
    const is_full = cfg.isFullAttnLayer(layer_idx);
    const is_moe = cfg.isMoe();

    const in_pair = resolveRoleKernel(if (is_full) .qsa_q else .gdn_in, fmts.in_proj) orelse
        return error.UnsupportedTensorFormat;
    const out_pair = resolveRoleKernel(if (is_full) .qsa_out else .gdn_out, fmts.out_proj) orelse
        return error.UnsupportedTensorFormat;
    // Validate shared-expert tensors on both dense and MoE layers (Qwen4 MoE always carries shared experts).
    const shexp_gu_pair = resolveRoleKernel(.shexp_gu, fmts.shexp_gu) orelse
        return error.UnsupportedTensorFormat;
    _ = resolveRoleKernel(.shexp_dn, fmts.shexp_dn) orelse
        return error.UnsupportedTensorFormat;
    const mlp_pair = if (is_moe) blk: {
        const gu = resolveRoleKernel(.moe_gu, fmts.moe_gu) orelse return error.UnsupportedTensorFormat;
        _ = resolveRoleKernel(.moe_dn, fmts.moe_dn) orelse return error.UnsupportedTensorFormat;
        break :blk gu;
    } else shexp_gu_pair;

    return .{
        .layer_idx = layer_idx,
        .kind = kind,
        .has_ple = has_ple,
        .qkv_graph = if (is_prefill) in_pair.prefill else in_pair.decode,
        .attn_or_gdn_graph = if (is_full)
            (if (is_prefill) "k_qsa_attn_pf" else "k_qsa_attn")
        else
            (if (is_prefill) "pf_gdn_scan" else "k_delta128_b8_fast"),
        .o_proj_graph = if (is_prefill) out_pair.prefill else out_pair.decode,
        .mlp_or_moe_graph = if (is_prefill) mlp_pair.prefill else mlp_pair.decode,
        .epilogue_graph = if (is_full)
            "k_qsa_combine"
        else
            "qs_fmt_quant_q8_1_f32",
    };
}

/// Canonical Qwen4 Q4_K_M GGUF layer plan for static config-only inspection (before GGUF header load).
/// Actual GPU execution MUST call `layerPlanForFormats` / `resolveRoleKernel` with the real
/// per-tensor GGUF types from the checkpoint header and fail closed on any unsupported type.
pub fn layerPlan(cfg: config.Config, layer_idx: u32, is_prefill: bool) types.LayerGraphBinding {
    return layerPlanForFormats(cfg, layer_idx, is_prefill, .{
        .in_proj = .q4_0,
        .out_proj = .q4_0,
        .moe_gu = if (layer_idx < 8) .iq4_xs else .q4_k,
        .moe_dn = .q5_k,
        .shexp_gu = .q4_0,
        .shexp_dn = .q4_0,
    }) catch unreachable;
}

test "routes/rdna/plan (#108): sparse budget <= 2048 accepted, > 2048 refused before open" {
    var cfg = served_model.withServedSizes(.{
        .pack_format = .rdna_gguf,
        .num_hidden_layers = 4,
        .vocab_size = 248_320,
        .full_attention_interval = 4,
        .qsa = .{ .budget = MAX_QSA_SPARSE_BUDGET },
    });
    try std.testing.expect(isSupportedGeometry(cfg));
    _ = try validateAndSummarize(cfg);

    cfg.qsa.budget = MAX_QSA_SPARSE_BUDGET + 1;
    try std.testing.expect(!isSupportedGeometry(cfg));
    try std.testing.expectError(error.InvalidLayerGeometry, validateAndSummarize(cfg));
}

test "routes/rdna/plan: per-chip prefill chunk ladders keep gfx1151=8192 and gfx1201=512" {
    try std.testing.expectEqual(@as(u32, 8192), maxPrefillChunkForChip(.gfx1151));
    try std.testing.expectEqual(@as(u32, 512), maxPrefillChunkForChip(.gfx1201));
    const g11 = prefillChunksForChip(.gfx1151);
    try std.testing.expectEqual(@as(u32, 8192), g11[g11.len - 1]);
    const g12 = prefillChunksForChip(.gfx1201);
    try std.testing.expectEqual(@as(u32, 512), g12[g12.len - 1]);
}

test "routes/rdna/plan (#389): rope_theta != 10000000 refused with single-owner message" {
    var cfg = served_model.withServedSizes(.{
        .pack_format = .rdna_gguf,
        .from_gguf = true,
        .num_hidden_layers = 4,
        .vocab_size = 248_320,
        .full_attention_interval = 4,
    });
    try std.testing.expect(isSupportedGeometry(cfg));
    _ = try validateAndSummarize(cfg);

    cfg.rope_theta = 500_000.0;
    try std.testing.expect(!isSupportedGeometry(cfg));
    try std.testing.expectError(error.InvalidLayerGeometry, validateAndSummarize(cfg));
    var buf: [160]u8 = undefined;
    try std.testing.expectEqualStrings(
        "the GGUF metadata: qwen4exp.rope.freq_base is 500000, the AMD kernels serve 10000000",
        unsupportedValue(cfg, &buf),
    );
}
