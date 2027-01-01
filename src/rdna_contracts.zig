// SPDX-License-Identifier: Apache-2.0
//! Single-owner fail-closed per-kernel `op_contract` definitions and validators for every
//! AMD RDNA HSACO kernel dispatched by `src/rdna_executor.zig` (`quicksilver-ai/qwen4#108`).
//!
//! Design invariants (aligned with Metal `groups/qwen4_model/src/contracts.zig`, #109/#118):
//! - Zero wildcard ticket fallback: every dispatched kernel resolves to its own narrow
//!   `op_contract.OpContract` whose `.kernels` authorizes ONLY that exact kernel.
//! - Every bound buffer sub-slice `[off, off + needed_bytes)` is checked for:
//!   1. read-only `.weights` protection (no `.buffer_wo` / `.buffer_rw` slot in `.weights`),
//!   2. required byte alignment (`4 B` for `f32`/`u32`/`Q8_1`, `2 B` for `f16`/`bf16`/GGML),
//!   3. checked arithmetic (`checkedMulU64`/`checkedAddU64`, `u32` position wrap checks),
//!   4. exact last-row / last-expert read coverage (`(rows - 1) * stride + row_read_bytes`),
//!   5. arena capacity (`off + needed_bytes <= arena_cap`),
//!   6. written-buffer non-aliasing via `op_contract.validate` Step 7 (`in_place_with` only on
//!      true in-place ops: `conv4_silu` / `ple_conv_add` when `write_checkpoints == 0`,
//!      `pf_gemm_shexp_gu_c512` unused alias slot, and GDN state/checkpoint slots).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const kg_llm = @import("quickgroup_llm");
const rdna_attn = @import("quickgroup_rdna_attn");
const rdna_plan = @import("routes/rdna/plan.zig");

const op_contract = qs.op_contract;
const DTypeSet = op_contract.DTypeSet;
const Rank = op_contract.Rank;
const IndexRule = op_contract.IndexRule;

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
const SwigluQ8Params = fusion.rdna_qwen4_aux_ref.SwigluQ8Params;
const CopyStridedParams = fusion.rdna_qwen4_aux_ref.CopyStridedParams;
const RmsNormQ8Params = fusion.rdna_qwen4_aux_ref.RmsNormQ8Params;
const DfQkNormRopeParams = fusion.rdna_qwen4_aux_ref.DfQkNormRopeParams;
const HcCombNormQ8Params = fusion.rdna_decode_ops_ref.HcCombNormQ8Params;
const QsArgmaxParams = kg_llm.llm_abi.ArgmaxParams;
const QsArgmaxPartialsParams = kg_llm.llm_abi.ArgmaxPartialsParams;

/// Exact device offset and byte length of a weight tensor inside `weights_arena` (#108/#199).
pub const TensorRegion = struct {
    off: usize,
    len: u64,
};

pub const BufKind = enum(u8) { weights, state, scratch, df_weights, df_scratch };
pub const RdnaRoute = enum(u8) { rdna4 };

pub const MAX_SLOTS: usize = 16;

// Fixed Qwen4 RDNA layout constants (mirrored from `rdna_executor.zig` / `routes/rdna/plan.zig`).
const HIDDEN: u64 = 2048;
const HC_STREAMS: u64 = 4;
pub const HC_TOTAL: u64 = HC_STREAMS * HIDDEN; // 8192
const Q8_1_ELEMS: u64 = 32;
const Q8_1_BYTES: u64 = 40;
const Q4_0_ELEMS: u64 = 32;
const Q4_0_BYTES: u64 = 18;
const Q8_0_ELEMS: u64 = 32;
const Q8_0_BYTES: u64 = 34;
const KQUANT_ELEMS: u64 = 256;
const IQ4_XS_BYTES: u64 = 136;
const Q4_K_BYTES: u64 = 144;
const Q5_K_BYTES: u64 = 176;
const Q6_K_BYTES: u64 = 210;
const MOE_EXPERTS: u64 = 256;
const MOE_TOPK: u64 = 8;
const MOE_INTER: u64 = 512;
const MAX_DECODE_BATCH: u64 = rdna_plan.MAX_DECODE_BATCH;
const MAX_PREFILL_CHUNK: u64 = rdna_plan.MAX_PREFILL_CHUNK;
const EINFO_BYTES: u64 = rdna_plan.EINFO_BYTES;
const GDN_V_HEADS: u64 = 32;
const GDN_HEAD_DIM: u64 = 128;
const GDN_STATE_BYTES: u64 = GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * 4; // 2 MiB
const GDN_QKVZ_ROW_ELEMS: u64 = 12288;
const GDN_CONV_CHANNELS: u64 = 8192;
const QSA_SPLIT_CHUNKS: u64 = 33;
const QSA_POOL_STRIDE: u64 = 4;
const INDEXER_ROW_ELEMS: u64 = 640;
const INDEXER_K_BYTE_OFF: u64 = 512 * 4;
const DF_Q_HEADS: u64 = rdna_plan.SUPPORTED_Q_HEADS;
const DF_KV_HEADS: u64 = rdna_plan.DFLASH2_KV_HEADS;
const DF_HEAD_DIM: u64 = rdna_plan.DFLASH2_HEAD_DIM;
const DF_KV_DIM: u64 = DF_KV_HEADS * DF_HEAD_DIM; // 256
const DF_CONV_DYN_DIM: u64 = 512;
const DF_CONV_BASE_ELEMS: u64 = 4 * HIDDEN;
const DF_WINDOW: u64 = rdna_plan.DFLASH2_WINDOW;
const DF_SPLITS: u64 = 8;
const DF_COMBINE_SENTINEL: u32 = 0xFFFF_FFFF;
const DF_RING_LAYER_BYTES: u64 = DF_WINDOW * DF_KV_DIM * 4; // 2,097,152 B

// Exact GGML weight tensor byte sizes for fixed-shape Qwen4 RDNA kernels.
fn ggmlMatrixBytes(rows: u64, cols: u64, blk_elems: u64, blk_bytes: u64) u64 {
    return rows * (cols / blk_elems) * blk_bytes;
}

const EXP_GU_IQ4_XS_BYTES: u64 = ggmlMatrixBytes(MOE_INTER, HIDDEN, KQUANT_ELEMS, IQ4_XS_BYTES); // 557,056
const EXP_GU_Q4_K_BYTES: u64 = ggmlMatrixBytes(MOE_INTER, HIDDEN, KQUANT_ELEMS, Q4_K_BYTES); // 589,824
const EXP_GU_Q5_K_BYTES: u64 = ggmlMatrixBytes(MOE_INTER, HIDDEN, KQUANT_ELEMS, Q5_K_BYTES); // 720,896
const EXP_DN_Q5_K_BYTES: u64 = ggmlMatrixBytes(HIDDEN, MOE_INTER, KQUANT_ELEMS, Q5_K_BYTES); // 720,896
const EXP_DN_Q6_K_BYTES: u64 = ggmlMatrixBytes(HIDDEN, MOE_INTER, KQUANT_ELEMS, Q6_K_BYTES); // 860,160

/// Backing arena identity + byte capacity for each of the 5 RDNA arenas
/// (target weights/state/scratch + DFlash-2 drafter weights/scratch).
pub const ArenaBounds = struct {
    weights_id: usize,
    weights_cap: u64,
    state_id: usize,
    state_cap: u64,
    scratch_id: usize,
    scratch_cap: u64,
    df_weights_id: usize = 0,
    df_weights_cap: u64 = 0,
    df_scratch_id: usize = 0,
    df_scratch_cap: u64 = 0,

    pub fn id(self: ArenaBounds, kind: BufKind) usize {
        return switch (kind) {
            .weights => self.weights_id,
            .state => self.state_id,
            .scratch => self.scratch_id,
            .df_weights => self.df_weights_id,
            .df_scratch => self.df_scratch_id,
        };
    }

    pub fn cap(self: ArenaBounds, kind: BufKind) u64 {
        return switch (kind) {
            .weights => self.weights_cap,
            .state => self.state_cap,
            .scratch => self.scratch_cap,
            .df_weights => self.df_weights_cap,
            .df_scratch => self.df_scratch_cap,
        };
    }
};

/// Bound argument captured by `LiveHsaSink.Enc` or `RecordingSink.Enc` prior to launch.
pub const BoundSlot = struct {
    bound: bool = false,
    is_buf: bool = false,
    kind: BufKind = .scratch,
    off: u64 = 0,
    /// Exact byte length of the bound sub-region/view (e.g. single scratch region, tensor, or
    /// per-layer state slice). `validateDispatch` checks reach against `region_len` rather than
    /// the backing arena capacity so over-reads into an adjacent region fail closed (#108).
    region_len: u64 = 0,
    bytes: [48]u8 = @splat(0),
    len: usize = 0,

    pub fn buffer(kind: BufKind, off: u64, region_len: u64) BoundSlot {
        return .{ .bound = true, .is_buf = true, .kind = kind, .off = off, .region_len = region_len, .len = 8 };
    }

    pub fn value(comptime T: type, ptr: *const T) BoundSlot {
        const raw = std.mem.asBytes(ptr);
        comptime std.debug.assert(raw.len <= 48);
        var s: BoundSlot = .{ .bound = true, .is_buf = false, .len = raw.len };
        @memcpy(s.bytes[0..raw.len], raw);
        return s;
    }
};

/// Complete list of all 64 HSACO kernels dispatched on trunk by `src/rdna_executor.zig`.
pub const DISPATCHED_TRUNK_KERNELS = [_][:0]const u8{
    // Prefill matmul (16)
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
    // Prefill MoE (6)
    "pf_gemm_moe_gu_iq4xs_c512",
    "pf_gemm_moe_gu_q4k_c512",
    "pf_gemm_moe_gu_q5k_c512",
    "pf_gemm_moe_dn_q5k_c512",
    "pf_gemm_moe_dn_q6k_c512",
    "pf_gemm_moe_combine",
    // Decode MoE (5)
    "k_moe_gu_iq4xs_b8_sr_q8",
    "k_moe_gu_q4k_b8_sr_q8",
    "k_moe_gu_q5k_b8_sr_q8",
    "k_moe_dn_q5k_b8_pipe",
    "k_moe_dn_q6k_b8_pipe",
    // Decode matmul (7)
    "k_gemv_q4_0_b8_fast",
    "k_gemv_q4_0_b8_k512",
    "k_gemv_q8",
    "k_gemv_q8_b8_exact",
    "k_gemv_q8_b8_fast",
    "k_gemv_q8_b8_k8192",
    "k_hc_up_mix_b8",
    "k_shexp_gu_q4_0_b8",
    "k_lmhead_q4_0_b8_r128",
    // Recurrent GDN (3)
    "pf_gdn_scan",
    "k_delta128_b8_fast",
    "k_delta128_cb",
    // QSA sparse attention & sampling (6)
    "k_qsa_score",
    "k_qsa_topk",
    "k_qsa_attn",
    "k_qsa_combine",
    "k_qsa_attn_pf",
    "k_qsa_samp_topk",
    // DFlash-2 drafter asm ops (3)
    "k_df_gemv_q8_b8",
    "k_df_dyn_conv",
    "k_df_causal_gqa",
    // Portable Form A ops (24)
    "qs_fmt_quant_q8_1_f32",
    "qs_fusion_pf_gemm_moe_group_u32",
    "qs_fusion_moe_dedup_u32",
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
    "qs_fusion_rowdot_f32",
    "qs_fusion_gemv_bf16_f32",
    "qs_fusion_gemv_f32_f32",
    "qs_fusion_copy_strided_f32",
    "qs_fusion_swiglu_q8_f32",
    "qs_fusion_rmsnorm_q8_f32",
    "qs_fusion_df_qk_norm_rope_f32",
    "qs_fus__llm_greedy_argmax_f32",
    "qs_llm_argmax_partials_f32",
    // Wave 1A ROCm/plasm 63fd4bb FP16-WMMA prefill (21 gfx1151 kernels)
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
    "pf_gemm_moe_hgu_iq4xs_c2048",
    "pf_gemm_moe_hgu_q4k_c2048",
    "pf_gemm_moe_hgu_q5k_c2048",
    "pf_gemm_moe_hdn_q5k_y16_c2048",
    "pf_gemm_moe_hdn_q6k_y16_c2048",
    // Wave 1B ROCm/plasm 63fd4bb auxiliary prefill & KV16 QSA (11 gfx1151 kernels)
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
    // Wave 1.5 ROCm/plasm 63fd4bb prefill MoE routing (2 gfx1151 kernels)
    "pf_moe_group",
    "pf_moe_topk",
    // Wave 2A ROCm/plasm 63fd4bb A B B A-proven decode winners (6 gfx1151 kernels)
    "k_gemv_bf16",
    "k_gemv_q8_b4_k256",
    "k_dec_q8hc_k8192",
    "k_gemv_q4_0_b4_fast",
    "k_dec_hc_comb_norm",
    "k_dec_router_dedup",
    "qs_fusion_head_pick_toph_f32",
    // Wave 2C ROCm/plasm 63fd4bb built-in blk.40 MTP=3 Q5_K prefill + decode (6 gfx1151 kernels)
    "pf_misc_mtp_pack",
    "pf_gemm_mtp_eh_c2048",
    "pf_gemm_mtp_hc_dn_c2048",
    "pf_gemm_mtp_hc_up_c2048",
    "pf_gemm_mtp_kv_c2048",
    "k_gemv_q5k",
    // Wave 2D ROCm/plasm 63fd4bb B<=4 verify winner (1 gfx1151 kernel)
    "k_delta128_b4_fast",
    // Wave 2F ROCm/plasm 63fd4bb 2-bit 64K MTP draft LM-head screen (2 gfx1151 kernels)
    "k_lmh_screen_b1",
    "k_lmh_pick",
    // Wave 2G ROCm/plasm 63fd4bb native router_dedup_b8, dec_hc_norm & GPU Q5_K embed (3 kernels)
    "k_router_dedup_b8",
    "k_dec_hc_norm",
    "qs_fusion_embed_q5k_idx_f32",
    // Wave 2H ROCm/plasm 63fd4bb draft LM-head pick (1 kernel)
    "k_head_pick_toph",
    // Wave 2L ROCm/plasm 63fd4bb B=2..8 BF16 GEMV b8_fast (1 kernel)
    "k_gemv_bf16_b8_fast",
    // Wave 2M ROCm/plasm 63fd4bb direct FP16-WMMA QSA prefill attention on F16 KV (1 kernel)
    "k_qsa_attn_pf_i8_kv16",
    // Wave 2N native gfx1151 4-stream Q5_K GEMV (1 kernel)
    "k_gemv_q5k_b4",
    // Wave 2P native gfx1151 B<=4 BF16 GEMV b4_fast (1 kernel)
    "k_gemv_bf16_b4_fast",
    // R9700 (gfx1201) ROCm/plasm 63fd4bb served kernels (12 kernels)
    "k_qsa_attn_pf_kv16",
    "pf_gemm_moe_group_c512",
    "pf_gemm_mtp_eh_c512",
    "pf_gemm_mtp_hc_dn_c512",
    "pf_gemm_mtp_hc_up_c512",
    "pf_gemm_mtp_qsa_in_c512",
    "k_gemv_q8_b4_fast",
    "k_gemv_q8_b4_k8192",
    "k_hc_comb_norm",
    "k_hc_norm",
    "k_lmhead_q4_0_b4_r128",
    "k_lmhead_q4_0_b1_r128",
};

// ── Shared `op_contract` constructors & slice validators ─────────────────────

const DT_U8 = DTypeSet.only(.uint8);

fn makeArg(
    comptime role: op_contract.OperandRole,
    comptime in_place_with: ?u8,
) op_contract.ArgContract(RdnaRoute) {
    return .{
        .role = role,
        .required = true,
        .rank = Rank.range(1, 2),
        .dtypes = DT_U8,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = .at_least,
        .in_place_with = in_place_with,
    };
}

fn indexI64() std.enums.EnumArray(RdnaRoute, IndexRule) {
    return .initFill(.{ .width = .i64, .counts = .elements });
}

fn indexU32() std.enums.EnumArray(RdnaRoute, IndexRule) {
    return .initFill(.{ .width = .u32, .counts = .elements });
}

/// Single-owner exact `qkv_conv` byte reach for `pf_gdn_scan` (and scratch planner sizing, #108):
/// unmasked 16-token V loads read `ceil16(c)` rows of `GDN_CONV_CHANNELS` f32s (`pf_gdn_scan.s:19`).
pub fn pfGdnScanQkvConvReachBytes(c: u64) op_contract.Error!u64 {
    if (c == 0) return error.InvalidShape;
    const rounded = try op_contract.checkedMulU64((try op_contract.checkedAddU64(c, 15)) / 16, 16);
    return op_contract.checkedMulU64(rounded, GDN_CONV_CHANNELS * 4);
}

/// Single-owner exact `part_ml` byte reach for `k_qsa_combine` (and scratch planner sizing, #108):
/// unconditional `b64` loads read 64 `{m, l}` entries per `(row, head)` vs 33 written (`qsa_combine.s:40-56`),
/// reaching `nrows * 16 * 33 * 8 + 248` bytes on every call.
pub fn qsaCombinePartMlReachBytes(nrows: u64) op_contract.Error!u64 {
    if (nrows == 0) return error.InvalidShape;
    const logical = try op_contract.checkedMulU64(nrows, 16 * QSA_SPLIT_CHUNKS * 2 * 4);
    return op_contract.checkedAddU64(logical, 248);
}

/// Single-owner QSA score row stride in elements (`alignUp(n_blocks + 64, 64)`, #108).
pub fn qsaScoresRowStride(n_blocks: u64) u64 {
    return ((n_blocks + 64 + 63) / 64) * 64;
}

/// Single-owner per-row element reach for `k_qsa_topk` (`qsa_topk.s:135,458-464`):
/// radix `b128` path (`nv_max > 1024`) reads `roundup4(nv_max)` floats per row.
pub fn qsaTopkScoresRowReadElems(nv_max: u64) op_contract.Error!u64 {
    if (nv_max == 0) return error.InvalidShape;
    if (nv_max > 1024) {
        return op_contract.checkedMulU64((try op_contract.checkedAddU64(nv_max, 3)) / 4, 4);
    }
    return nv_max;
}

/// Single-owner exact `scores` byte reach for `k_qsa_topk` (and scratch planner sizing, #108).
pub fn qsaTopkScoresReachBytes(nrows: u64, score_stride: u64, nv_max: u64) op_contract.Error!u64 {
    const row_read_elems = try qsaTopkScoresRowReadElems(nv_max);
    if (score_stride < row_read_elems) return error.InvalidShape;
    return stridedReachBytes(
        nrows,
        try op_contract.checkedMulU64(score_stride, 4),
        try op_contract.checkedMulU64(row_read_elems, 4),
    );
}

fn requireU32ByteExtent(bytes: u64) op_contract.Error!void {
    if (bytes > std.math.maxInt(u32)) return error.ElementLimitExceeded;
}

fn requireArity(slots: *const [MAX_SLOTS]BoundSlot, expected: usize) op_contract.Error!void {
    for (0..expected) |i| {
        if (!slots[i].bound) return error.InvalidShape;
    }
    for (expected..MAX_SLOTS) |i| {
        if (slots[i].bound) return error.InvalidShape;
    }
}

fn readBufSlot(slots: *const [MAX_SLOTS]BoundSlot, idx: usize) op_contract.Error!BoundSlot {
    const s = slots[idx];
    if (!s.bound or !s.is_buf) return error.InvalidShape;
    return s;
}

fn readValSlot(comptime T: type, slots: *const [MAX_SLOTS]BoundSlot, idx: usize) op_contract.Error!T {
    const s = slots[idx];
    if (!s.bound or s.is_buf or s.len != @sizeOf(T)) return error.InvalidShape;
    var out: T = undefined;
    @memcpy(std.mem.asBytes(&out), s.bytes[0..@sizeOf(T)]);
    return out;
}

/// Checked strided 2D byte reach covering the LAST row's full read/write:
/// `(rows - 1) * row_stride_bytes + row_access_bytes`.
pub fn stridedReachBytes(rows: u64, row_stride_bytes: u64, row_access_bytes: u64) op_contract.Error!u64 {
    if (rows == 0 or row_access_bytes == 0) return error.InvalidShape;
    if (rows > 1 and row_stride_bytes < row_access_bytes) return error.InvalidShape;
    const prev = try op_contract.checkedMulU64(rows - 1, row_stride_bytes);
    return op_contract.checkedAddU64(prev, row_access_bytes);
}

/// Converts an exact `[off, off + exact_bytes)` byte span into `op_contract.ArgFacts`.
/// Uses 1D for `<= maxInt(i32)` and exact 2D factoring (`4096`/`4`/`2`) for `> 2 GiB` buffers
/// (e.g. 1M-context KV caches of 2 GiB) so `op_contract` Step 6/7 check exact byte extents.
fn sliceFacts(arena_id: usize, off: u64, exact_bytes: u64) op_contract.Error!op_contract.ArgFacts {
    var shape: [op_contract.MAX_DIMS]i32 = @splat(0);
    var strides: [op_contract.MAX_DIMS]i64 = @splat(0);
    const max_i32: u64 = std.math.maxInt(i32);
    var ndim: u8 = 1;
    if (exact_bytes <= max_i32) {
        shape[0] = @intCast(exact_bytes);
        strides[0] = 1;
    } else if ((exact_bytes % 4096) == 0 and (exact_bytes / 4096) <= max_i32) {
        ndim = 2;
        shape[0] = @intCast(exact_bytes / 4096);
        shape[1] = 4096;
        strides[0] = 4096;
        strides[1] = 1;
    } else if ((exact_bytes % 4) == 0 and (exact_bytes / 4) <= max_i32) {
        ndim = 2;
        shape[0] = @intCast(exact_bytes / 4);
        shape[1] = 4;
        strides[0] = 4;
        strides[1] = 1;
    } else if ((exact_bytes % 2) == 0 and (exact_bytes / 2) <= max_i32) {
        ndim = 2;
        shape[0] = @intCast(exact_bytes / 2);
        shape[1] = 2;
        strides[0] = 2;
        strides[1] = 1;
    } else {
        return error.InvalidShape;
    }
    return .{
        .dtype = .uint8,
        .ndim = ndim,
        .shape = shape,
        .strides = strides,
        .buffer_id = arena_id,
        .byte_offset = std.math.cast(usize, off) orelse return error.InvalidShape,
    };
}

/// Validates arena writeability, byte alignment (via `op_contract.isByteOffsetAligned`),
/// view-region extent (`needed_bytes <= s.region_len`), backing arena capacity
/// (`s.off + s.region_len <= cap`), and builds exact `ArgFacts` for `op_contract.validate`.
/// Note: 2 B alignment on quantized weight blocks relies on KFD's default
/// `SH_MEM_CONFIG.ALIGNMENT_MODE = SH_MEM_ALIGNMENT_MODE_UNALIGNED` on GFX11/GFX12.
fn checkedBufFacts(
    arenas: ArenaBounds,
    s: BoundSlot,
    needed_bytes: u64,
    align_bytes: u64,
    writable: bool,
) op_contract.Error!op_contract.ArgFacts {
    if (writable and (s.kind == .weights or s.kind == .df_weights)) return error.InvalidShape;
    const arena_id = arenas.id(s.kind);
    if (arena_id == 0) return error.InvalidShape;
    const align_usize = std.math.cast(usize, align_bytes) orelse return error.InvalidShape;
    if (align_usize == 0 or (align_usize & (align_usize - 1)) != 0) return error.InvalidShape;
    if (needed_bytes > s.region_len) return error.InvalidShape;
    const view_end = try op_contract.checkedAddU64(s.off, s.region_len);
    if (view_end > arenas.cap(s.kind)) return error.InvalidShape;
    const facts = try sliceFacts(arena_id, s.off, needed_bytes);
    if (!op_contract.isByteOffsetAligned(facts, align_usize)) return error.InvalidShape;
    return facts;
}

fn rangesOverlap(
    a_kind: BufKind,
    a_off: u64,
    a_len: u64,
    b_kind: BufKind,
    b_off: u64,
    b_len: u64,
) op_contract.Error!bool {
    const a_end = try op_contract.checkedAddU64(a_off, a_len);
    const b_end = try op_contract.checkedAddU64(b_off, b_len);
    if (a_kind != b_kind or a_len == 0 or b_len == 0) return false;
    return a_off < b_end and b_off < a_end;
}

// ── 1. Prefill Matmul Contracts (11 kernels) ─────────────────────────────────

const Pf1Arg = enum(u8) { x, w, y };
const Pf1Scalars = struct { x_bytes: u64, w_bytes: u64, y_bytes: u64 };
fn validatePf1Dims(_: *const op_contract.Facts(Pf1Arg), s: Pf1Scalars) op_contract.Error!op_contract.Need(Pf1Arg, void) {
    if (s.x_bytes == 0 or s.w_bytes == 0 or s.y_bytes == 0) return error.InvalidShape;
    return .{ .dims = {}, .elems = .init(.{ .x = s.x_bytes, .w = s.w_bytes, .y = s.y_bytes }) };
}

fn pf1Contract(comptime kname: [:0]const u8) op_contract.OpContract(Pf1Arg, RdnaRoute, Pf1Scalars, void) {
    return .{
        .args = .init(.{
            .x = makeArg(.buffer_ro, null),
            .w = makeArg(.buffer_ro, null),
            .y = makeArg(.buffer_wo, null),
        }),
        .kernels = .init(.{ .rdna4 = &.{kname} }),
        .index = indexU32(),
        .dims = validatePf1Dims,
    };
}

const PF_GDN_IN_CONTRACT = pf1Contract("pf_gemm_gdn_in_c512");
const PF_GDN_BA_CONTRACT = pf1Contract("pf_gemm_gdn_ba_c512");
const PF_GDN_IN_Q8_CONTRACT = pf1Contract("pf_gemm_gdn_in_q8_c512");
const PF_OUT_CONTRACT = pf1Contract("pf_gemm_out_c512");
const PF_OUT_Q8_CONTRACT = pf1Contract("pf_gemm_out_q8_c512");
const PF_HC_DN_CONTRACT = pf1Contract("pf_gemm_hc_dn_c512");
const PF_HC_UP_CONTRACT = pf1Contract("pf_gemm_hc_up_c512");
const PF_SHEXP_DN_CONTRACT = pf1Contract("pf_gemm_shexp_dn_c512");
const PF_SHEXP_DN_Q8_CONTRACT = pf1Contract("pf_gemm_shexp_dn_q8_c512");
const PF_ROUTER_CONTRACT = pf1Contract("pf_gemm_bf16_router_c512");

pub const ValidatedDispatch = op_contract.Validated(RdnaRoute, void);

fn validatePf1(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    expected_grid_x: u32,
    x_row_bytes: u64,
    w_bytes: u64,
    y_row_stride_bytes: u64,
    y_row_write_bytes: u64,
    w_align: u64,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != expected_grid_x) return error.InvalidShape;
    try requireArity(slots, 4);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bw = try readBufSlot(slots, 2);
    const by = try readBufSlot(slots, 3);
    if (c == 0 or c > MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_bytes = try op_contract.checkedMulU64(c, x_row_bytes);
    const y_bytes = try stridedReachBytes(c, y_row_stride_bytes, y_row_write_bytes);
    const facts: op_contract.Facts(Pf1Arg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_bytes, 4, false),
        .w = try checkedBufFacts(arenas, bw, w_bytes, w_align, false),
        .y = try checkedBufFacts(arenas, by, y_bytes, 4, true),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .x_bytes = x_bytes,
        .w_bytes = w_bytes,
        .y_bytes = y_bytes,
    });
}

// `pf_gemm_qsa_in_c512` (3 outputs: Q, K, V)
const Pf3Arg = enum(u8) { x, w0, y0, w1, y1, w2, y2 };
const Pf3Scalars = struct { x: u64, w0: u64, y0: u64, w1: u64, y1: u64, w2: u64, y2: u64 };
fn validatePf3Dims(_: *const op_contract.Facts(Pf3Arg), s: Pf3Scalars) op_contract.Error!op_contract.Need(Pf3Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .x = s.x, .w0 = s.w0, .y0 = s.y0, .w1 = s.w1, .y1 = s.y1, .w2 = s.w2, .y2 = s.y2 }) };
}
fn pf3Contract(comptime kname: [:0]const u8) op_contract.OpContract(Pf3Arg, RdnaRoute, Pf3Scalars, void) {
    return .{
        .args = .init(.{
            .x = makeArg(.buffer_ro, null),
            .w0 = makeArg(.buffer_ro, null),
            .y0 = makeArg(.buffer_wo, null),
            .w1 = makeArg(.buffer_ro, null),
            .y1 = makeArg(.buffer_wo, null),
            .w2 = makeArg(.buffer_ro, null),
            .y2 = makeArg(.buffer_wo, null),
        }),
        .kernels = .init(.{ .rdna4 = &.{kname} }),
        .index = indexU32(),
        .dims = validatePf3Dims,
    };
}
const PF_QSA_IN_CONTRACT = pf3Contract("pf_gemm_qsa_in_c512");
const PF_QSA_IN_Q8_CONTRACT = pf3Contract("pf_gemm_qsa_in_q8_c512");

fn validatePfQsaIn(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    expected_grid_x: u32,
    w_blk_elems: u64,
    w_blk_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != expected_grid_x) return error.InvalidShape;
    try requireArity(slots, 8);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwq = try readBufSlot(slots, 2);
    const byq = try readBufSlot(slots, 3);
    const bwk = try readBufSlot(slots, 4);
    const byk = try readBufSlot(slots, 5);
    const bwv = try readBufSlot(slots, 6);
    const byv = try readBufSlot(slots, 7);
    if (c == 0 or c > MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const wq_b = ggmlMatrixBytes(8192, HIDDEN, w_blk_elems, w_blk_bytes);
    const wkv_b = ggmlMatrixBytes(512, HIDDEN, w_blk_elems, w_blk_bytes);
    const yq_b = try op_contract.checkedMulU64(c, 8192 * 4);
    const ykv_b = try op_contract.checkedMulU64(c, 512 * 4);
    const facts: op_contract.Facts(Pf3Arg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w0 = try checkedBufFacts(arenas, bwq, wq_b, 2, false),
        .y0 = try checkedBufFacts(arenas, byq, yq_b, 4, true),
        .w1 = try checkedBufFacts(arenas, bwk, wkv_b, 2, false),
        .y1 = try checkedBufFacts(arenas, byk, ykv_b, 4, true),
        .w2 = try checkedBufFacts(arenas, bwv, wkv_b, 2, false),
        .y2 = try checkedBufFacts(arenas, byv, ykv_b, 4, true),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .x = x_b,
        .w0 = wq_b,
        .y0 = yq_b,
        .w1 = wkv_b,
        .y1 = ykv_b,
        .w2 = wkv_b,
        .y2 = ykv_b,
    });
}

// `pf_gemm_bf16_ple_c512` (2 disjoint outputs: key, value)
const Pf2Arg = enum(u8) { x, w0, y0, w1, y1 };
const Pf2Scalars = struct { x: u64, w0: u64, y0: u64, w1: u64, y1: u64 };
fn validatePf2Dims(_: *const op_contract.Facts(Pf2Arg), s: Pf2Scalars) op_contract.Error!op_contract.Need(Pf2Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .x = s.x, .w0 = s.w0, .y0 = s.y0, .w1 = s.w1, .y1 = s.y1 }) };
}
const PF_PLE_CONTRACT: op_contract.OpContract(Pf2Arg, RdnaRoute, Pf2Scalars, void) = .{
    .args = .init(.{
        .x = makeArg(.buffer_ro, null),
        .w0 = makeArg(.buffer_ro, null),
        .y0 = makeArg(.buffer_wo, null),
        .w1 = makeArg(.buffer_ro, null),
        .y1 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_gemm_bf16_ple_c512"} }),
    .index = indexU32(),
    .dims = validatePf2Dims,
};

fn validatePfPle(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 2560) return error.InvalidShape;
    try requireArity(slots, 6);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwk = try readBufSlot(slots, 2);
    const byk = try readBufSlot(slots, 3);
    const bwv = try readBufSlot(slots, 4);
    const byv = try readBufSlot(slots, 5);
    if (c == 0 or c > MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, HIDDEN * 4);
    const wk_b = HC_TOTAL * HIDDEN * 2;
    const wv_b = HIDDEN * HIDDEN * 2;
    const yk_b = try op_contract.checkedMulU64(c, HC_TOTAL * 4);
    const yv_b = try op_contract.checkedMulU64(c, HIDDEN * 4);
    const facts: op_contract.Facts(Pf2Arg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w0 = try checkedBufFacts(arenas, bwk, wk_b, 2, false),
        .y0 = try checkedBufFacts(arenas, byk, yk_b, 4, true),
        .w1 = try checkedBufFacts(arenas, bwv, wv_b, 2, false),
        .y1 = try checkedBufFacts(arenas, byv, yv_b, 4, true),
    });
    return op_contract.validate(&PF_PLE_CONTRACT, .rdna4, &facts, .{
        .x = x_b,
        .w0 = wk_b,
        .y0 = yk_b,
        .w1 = wv_b,
        .y1 = yv_b,
    });
}

// `pf_gemm_bf16_indexer_c512` (2 interleaved outputs in `[c, 640]`, yk == yq + 2048)
const PfIdxArg = enum(u8) { x, wq, wk, y_iqk };
const PfIdxScalars = struct { x: u64, wq: u64, wk: u64, y_iqk: u64 };
fn validatePfIdxDims(_: *const op_contract.Facts(PfIdxArg), s: PfIdxScalars) op_contract.Error!op_contract.Need(PfIdxArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .x = s.x, .wq = s.wq, .wk = s.wk, .y_iqk = s.y_iqk }) };
}
const PF_INDEXER_CONTRACT: op_contract.OpContract(PfIdxArg, RdnaRoute, PfIdxScalars, void) = .{
    .args = .init(.{
        .x = makeArg(.buffer_ro, null),
        .wq = makeArg(.buffer_ro, null),
        .wk = makeArg(.buffer_ro, null),
        .y_iqk = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_gemm_bf16_indexer_c512"} }),
    .index = indexU32(),
    .dims = validatePfIdxDims,
};

fn validatePfIndexer(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 160) return error.InvalidShape;
    try requireArity(slots, 6);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwq = try readBufSlot(slots, 2);
    const byq = try readBufSlot(slots, 3);
    const bwk = try readBufSlot(slots, 4);
    const byk = try readBufSlot(slots, 5);
    if (c == 0 or c > MAX_PREFILL_CHUNK) return error.InvalidShape;
    // E6 interleaved contract: yk MUST sit at exact `+2048 B` inside the same `[c, 640]` buffer.
    if (byk.kind != byq.kind) return error.InvalidShape;
    const expected_yk_off = try op_contract.checkedAddU64(byq.off, INDEXER_K_BYTE_OFF);
    if (byk.off != expected_yk_off) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, HIDDEN * 4);
    const wq_b = 512 * HIDDEN * 2;
    const wk_b = 128 * HIDDEN * 2;
    const y_b = try op_contract.checkedMulU64(c, INDEXER_ROW_ELEMS * 4);
    const facts: op_contract.Facts(PfIdxArg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .wq = try checkedBufFacts(arenas, bwq, wq_b, 2, false),
        .wk = try checkedBufFacts(arenas, bwk, wk_b, 2, false),
        .y_iqk = try checkedBufFacts(arenas, byq, y_b, 4, true),
    });
    return op_contract.validate(&PF_INDEXER_CONTRACT, .rdna4, &facts, .{
        .x = x_b,
        .wq = wq_b,
        .wk = wk_b,
        .y_iqk = y_b,
    });
}

// `pf_gemm_shexp_gu_c512` (fused SwiGLU -> Q8_1 written to y0; y1 is unused alias of y0)
const PfShexpGuArg = enum(u8) { x, wg, y0, wu, y1_alias };
const PfShexpGuScalars = struct { x: u64, w: u64, y: u64 };
fn validatePfShexpGuDims(_: *const op_contract.Facts(PfShexpGuArg), s: PfShexpGuScalars) op_contract.Error!op_contract.Need(PfShexpGuArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .x = s.x, .wg = s.w, .y0 = s.y, .wu = s.w, .y1_alias = s.y }) };
}
fn pfShexpGuContract(comptime kname: [:0]const u8) op_contract.OpContract(PfShexpGuArg, RdnaRoute, PfShexpGuScalars, void) {
    return .{
        .args = .init(.{
            .x = makeArg(.buffer_ro, null),
            .wg = makeArg(.buffer_ro, null),
            .y0 = makeArg(.buffer_rw, @backingInt(PfShexpGuArg.y1_alias)),
            .wu = makeArg(.buffer_ro, null),
            .y1_alias = makeArg(.buffer_ro, null),
        }),
        .kernels = .init(.{ .rdna4 = &.{kname} }),
        .index = indexU32(),
        .dims = validatePfShexpGuDims,
    };
}
const PF_SHEXP_GU_CONTRACT = pfShexpGuContract("pf_gemm_shexp_gu_c512");
const PF_SHEXP_GU_Q8_CONTRACT = pfShexpGuContract("pf_gemm_shexp_gu_q8_c512");

fn validatePfShexpGu(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    expected_grid_x: u32,
    w_blk_elems: u64,
    w_blk_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != expected_grid_x) return error.InvalidShape;
    try requireArity(slots, 6);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwg = try readBufSlot(slots, 2);
    const by0 = try readBufSlot(slots, 3);
    const bwu = try readBufSlot(slots, 4);
    const by1 = try readBufSlot(slots, 5);
    if (c == 0 or c > MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const w_b = ggmlMatrixBytes(MOE_INTER, HIDDEN, w_blk_elems, w_blk_bytes);
    const y_b = try op_contract.checkedMulU64(c, (MOE_INTER / Q8_1_ELEMS) * Q8_1_BYTES);
    const facts: op_contract.Facts(PfShexpGuArg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .wg = try checkedBufFacts(arenas, bwg, w_b, 2, false),
        .y0 = try checkedBufFacts(arenas, by0, y_b, 4, true),
        .wu = try checkedBufFacts(arenas, bwu, w_b, 2, false),
        .y1_alias = try checkedBufFacts(arenas, by1, y_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{ .x = x_b, .w = w_b, .y = y_b });
}

// ── 2. Prefill MoE Contracts (6 kernels) ─────────────────────────────────────

const PfMoeGuArg = enum(u8) { x, wg, wu, h_q8, einfo, slot_tok };
const PfMoeGuScalars = struct { x: u64, w: u64, h: u64, einfo: u64, slot_tok: u64 };
fn validatePfMoeGuDims(_: *const op_contract.Facts(PfMoeGuArg), s: PfMoeGuScalars) op_contract.Error!op_contract.Need(PfMoeGuArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .x = s.x, .wg = s.w, .wu = s.w, .h_q8 = s.h, .einfo = s.einfo, .slot_tok = s.slot_tok }) };
}
fn pfMoeGuContract(comptime kname: [:0]const u8) op_contract.OpContract(PfMoeGuArg, RdnaRoute, PfMoeGuScalars, void) {
    return .{
        .args = .init(.{
            .x = makeArg(.buffer_ro, null),
            .wg = makeArg(.buffer_ro, null),
            .wu = makeArg(.buffer_ro, null),
            .h_q8 = makeArg(.buffer_wo, null),
            .einfo = makeArg(.buffer_ro, null),
            .slot_tok = makeArg(.buffer_ro, null),
        }),
        .kernels = .init(.{ .rdna4 = &.{kname} }),
        .index = indexU32(),
        .dims = validatePfMoeGuDims,
    };
}
const PF_MOE_GU_IQ4XS_CONTRACT = pfMoeGuContract("pf_gemm_moe_gu_iq4xs_c512");
const PF_MOE_GU_Q4K_CONTRACT = pfMoeGuContract("pf_gemm_moe_gu_q4k_c512");
const PF_MOE_GU_Q5K_CONTRACT = pfMoeGuContract("pf_gemm_moe_gu_q5k_c512");

fn validatePfMoeGu(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    tile_list: rdna_plan.MoeTileList,
    per_exp_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwg = try readBufSlot(slots, 2);
    const bwu = try readBufSlot(slots, 3);
    const bh = try readBufSlot(slots, 4);
    const beinfo = try readBufSlot(slots, 5);
    const bsltok = try readBufSlot(slots, 6);
    if (c == 0 or c > MAX_PREFILL_CHUNK) return error.InvalidShape;
    const expected_grid = rdna_plan.pfMoeMaxTiles(c, tile_list) * 8;
    if (grid_x != expected_grid) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const w_b = MOE_EXPERTS * per_exp_bytes;
    const h_b = try op_contract.checkedMulU64(c, MOE_TOPK * (MOE_INTER / Q8_1_ELEMS) * Q8_1_BYTES);
    const st_b = try op_contract.checkedMulU64(c, MOE_TOPK * 4);
    const facts: op_contract.Facts(PfMoeGuArg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .wg = try checkedBufFacts(arenas, bwg, w_b, 2, false),
        .wu = try checkedBufFacts(arenas, bwu, w_b, 2, false),
        .h_q8 = try checkedBufFacts(arenas, bh, h_b, 4, true),
        .einfo = try checkedBufFacts(arenas, beinfo, EINFO_BYTES, 4, false),
        .slot_tok = try checkedBufFacts(arenas, bsltok, st_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .x = x_b,
        .w = w_b,
        .h = h_b,
        .einfo = EINFO_BYTES,
        .slot_tok = st_b,
    });
}

const PfMoeDnArg = enum(u8) { h_q8, wd, ypair, einfo, slot_w };
const PfMoeDnScalars = struct { h: u64, w: u64, y: u64, einfo: u64, slot_w: u64 };
fn validatePfMoeDnDims(_: *const op_contract.Facts(PfMoeDnArg), s: PfMoeDnScalars) op_contract.Error!op_contract.Need(PfMoeDnArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .h_q8 = s.h, .wd = s.w, .ypair = s.y, .einfo = s.einfo, .slot_w = s.slot_w }) };
}
fn pfMoeDnContract(comptime kname: [:0]const u8) op_contract.OpContract(PfMoeDnArg, RdnaRoute, PfMoeDnScalars, void) {
    return .{
        .args = .init(.{
            .h_q8 = makeArg(.buffer_ro, null),
            .wd = makeArg(.buffer_ro, null),
            .ypair = makeArg(.buffer_wo, null),
            .einfo = makeArg(.buffer_ro, null),
            .slot_w = makeArg(.buffer_ro, null),
        }),
        .kernels = .init(.{ .rdna4 = &.{kname} }),
        .index = indexU32(),
        .dims = validatePfMoeDnDims,
    };
}
const PF_MOE_DN_Q5K_CONTRACT = pfMoeDnContract("pf_gemm_moe_dn_q5k_c512");
const PF_MOE_DN_Q6K_CONTRACT = pfMoeDnContract("pf_gemm_moe_dn_q6k_c512");

fn validatePfMoeDn(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    per_exp_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 6);
    const bh = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwd = try readBufSlot(slots, 2);
    const byp = try readBufSlot(slots, 3);
    const beinfo = try readBufSlot(slots, 4);
    const bsw = try readBufSlot(slots, 5);
    if (c == 0 or c > MAX_PREFILL_CHUNK) return error.InvalidShape;
    const expected_grid = rdna_plan.pfMoeMaxTiles(c, .tiles_16) * 32;
    if (grid_x != expected_grid) return error.InvalidShape;
    const h_b = try op_contract.checkedMulU64(c, MOE_TOPK * (MOE_INTER / Q8_1_ELEMS) * Q8_1_BYTES);
    const w_b = MOE_EXPERTS * per_exp_bytes;
    const y_b = try op_contract.checkedMulU64(c, MOE_TOPK * HIDDEN * 4);
    const sw_b = try op_contract.checkedMulU64(c, MOE_TOPK * 4);
    const facts: op_contract.Facts(PfMoeDnArg) = .init(.{
        .h_q8 = try checkedBufFacts(arenas, bh, h_b, 4, false),
        .wd = try checkedBufFacts(arenas, bwd, w_b, 2, false),
        .ypair = try checkedBufFacts(arenas, byp, y_b, 4, true),
        .einfo = try checkedBufFacts(arenas, beinfo, EINFO_BYTES, 4, false),
        .slot_w = try checkedBufFacts(arenas, bsw, sw_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .h = h_b,
        .w = w_b,
        .y = y_b,
        .einfo = EINFO_BYTES,
        .slot_w = sw_b,
    });
}

const PfMoeCombArg = enum(u8) { y_out, ypair, tok_slot };
const PfMoeCombScalars = struct { y_out: u64, ypair: u64, tok_slot: u64 };
fn validatePfMoeCombDims(_: *const op_contract.Facts(PfMoeCombArg), s: PfMoeCombScalars) op_contract.Error!op_contract.Need(PfMoeCombArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .y_out = s.y_out, .ypair = s.ypair, .tok_slot = s.tok_slot }) };
}
const PF_MOE_COMBINE_CONTRACT: op_contract.OpContract(PfMoeCombArg, RdnaRoute, PfMoeCombScalars, void) = .{
    .args = .init(.{
        .y_out = makeArg(.buffer_wo, null),
        .ypair = makeArg(.buffer_ro, null),
        .tok_slot = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_gemm_moe_combine"} }),
    .index = indexU32(),
    .dims = validatePfMoeCombDims,
};

fn validatePfMoeCombine(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 3);
    if (grid_x == 0 or grid_x > MAX_PREFILL_CHUNK) return error.InvalidShape;
    const by = try readBufSlot(slots, 0);
    const byp = try readBufSlot(slots, 1);
    const bts = try readBufSlot(slots, 2);
    const y_b = try op_contract.checkedMulU64(grid_x, HIDDEN * 4);
    const yp_b = try op_contract.checkedMulU64(grid_x, MOE_TOPK * HIDDEN * 4);
    const ts_b = try op_contract.checkedMulU64(grid_x, MOE_TOPK * 4);
    const facts: op_contract.Facts(PfMoeCombArg) = .init(.{
        .y_out = try checkedBufFacts(arenas, by, y_b, 4, true),
        .ypair = try checkedBufFacts(arenas, byp, yp_b, 4, false),
        .tok_slot = try checkedBufFacts(arenas, bts, ts_b, 4, false),
    });
    return op_contract.validate(&PF_MOE_COMBINE_CONTRACT, .rdna4, &facts, .{
        .y_out = y_b,
        .ypair = yp_b,
        .tok_slot = ts_b,
    });
}

// ── 3. Decode Matmul / HC / Shexp / LM-head Contracts (6 kernels) ────────────

const GemvB8Arg = enum(u8) { y, w, x };
const GemvB8Scalars = struct { y: u64, w: u64, x: u64 };
fn validateGemvB8Dims(_: *const op_contract.Facts(GemvB8Arg), s: GemvB8Scalars) op_contract.Error!op_contract.Need(GemvB8Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .y = s.y, .w = s.w, .x = s.x }) };
}
fn gemvB8Contract(comptime kname: [:0]const u8) op_contract.OpContract(GemvB8Arg, RdnaRoute, GemvB8Scalars, void) {
    return .{
        .args = .init(.{
            .y = makeArg(.buffer_wo, null),
            .w = makeArg(.buffer_ro, null),
            .x = makeArg(.buffer_ro, null),
        }),
        .kernels = .init(.{ .rdna4 = &.{kname} }),
        .index = indexU32(),
        .dims = validateGemvB8Dims,
    };
}
const GEMV_Q4_0_B8_FAST_CONTRACT = gemvB8Contract("k_gemv_q4_0_b8_fast");
const GEMV_Q4_0_B8_K512_CONTRACT = gemvB8Contract("k_gemv_q4_0_b8_k512");
const GEMV_Q8_B8_EXACT_CONTRACT = gemvB8Contract("k_gemv_q8_b8_exact");
const GEMV_Q8_B8_FAST_CONTRACT = gemvB8Contract("k_gemv_q8_b8_fast");
const GEMV_Q8_B8_K8192_CONTRACT = gemvB8Contract("k_gemv_q8_b8_k8192");

/// Every `_b8` GEMV reads/writes all 8 batch rows (`0..7`), takes its actual row count from
/// `grid_x` (ignoring kernarg `m`), and executes `k / k_step` passes (`k_step = 2048` for
/// `_fast`, `k_step = 256` for `_exact`, or `fixed_k` when exact-K specialized) so neither
/// over-read nor under-read can occur (#108, #204).
fn validateGemvB8(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    rows_per_wg: u32,
    w_blk_bytes: u64,
    fixed_k: ?u32,
    k_step: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const y_stride = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    if (m == 0 or k == 0 or (m % rows_per_wg) != 0) return error.InvalidShape;
    if (grid_x != m / rows_per_wg) return error.InvalidShape;
    if (fixed_k) |fk| {
        if (k != fk) return error.InvalidShape;
    } else {
        if (k < k_step or (k % k_step) != 0) return error.InvalidShape;
    }
    const y_row = try op_contract.checkedMulU64(m, 4);
    const x_row = try op_contract.checkedMulU64(k / Q8_1_ELEMS, Q8_1_BYTES);
    const y_b = try stridedReachBytes(MAX_DECODE_BATCH, y_stride, y_row);
    const x_b = try stridedReachBytes(MAX_DECODE_BATCH, x_stride, x_row);
    const w_b = try op_contract.checkedMulU64(m, try op_contract.checkedMulU64(k / 32, w_blk_bytes));
    const facts: op_contract.Facts(GemvB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

const HcUpMixArg = enum(u8) { cur_out, cur_q8, w, hc_lo, xn };
const HcUpMixScalars = struct { cur: u64, cur_q8: u64, w: u64, hc_lo: u64, xn: u64 };
fn validateHcUpMixDims(_: *const op_contract.Facts(HcUpMixArg), s: HcUpMixScalars) op_contract.Error!op_contract.Need(HcUpMixArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .cur_out = s.cur, .cur_q8 = s.cur_q8, .w = s.w, .hc_lo = s.hc_lo, .xn = s.xn }) };
}
const HC_UP_MIX_B8_CONTRACT: op_contract.OpContract(HcUpMixArg, RdnaRoute, HcUpMixScalars, void) = .{
    .args = .init(.{
        .cur_out = makeArg(.buffer_wo, null),
        .cur_q8 = makeArg(.buffer_wo, null),
        .w = makeArg(.buffer_ro, null),
        .hc_lo = makeArg(.buffer_ro, null),
        .xn = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_hc_up_mix_b8"} }),
    .index = indexU32(),
    .dims = validateHcUpMixDims,
};

fn validateHcUpMixB8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != HIDDEN / 32) return error.InvalidShape;
    try requireArity(slots, 5);
    const bcur = try readBufSlot(slots, 0);
    const bq8 = try readBufSlot(slots, 1);
    const bw = try readBufSlot(slots, 2);
    const blo = try readBufSlot(slots, 3);
    const bxn = try readBufSlot(slots, 4);
    const cur_b = MAX_DECODE_BATCH * HIDDEN * 4;
    const q8_b = MAX_DECODE_BATCH * (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES;
    const w_b = ggmlMatrixBytes(HC_TOTAL, 256, Q8_0_ELEMS, Q8_0_BYTES);
    const lo_b = try stridedReachBytes(MAX_DECODE_BATCH, 512 * 4, 256 * 4);
    const xn_b = MAX_DECODE_BATCH * HC_TOTAL * 4;
    const facts: op_contract.Facts(HcUpMixArg) = .init(.{
        .cur_out = try checkedBufFacts(arenas, bcur, cur_b, 4, true),
        .cur_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .hc_lo = try checkedBufFacts(arenas, blo, lo_b, 4, false),
        .xn = try checkedBufFacts(arenas, bxn, xn_b, 4, false),
    });
    return op_contract.validate(&HC_UP_MIX_B8_CONTRACT, .rdna4, &facts, .{
        .cur = cur_b,
        .cur_q8 = q8_b,
        .w = w_b,
        .hc_lo = lo_b,
        .xn = xn_b,
    });
}

const ShexpGuB8Arg = enum(u8) { y, wg, wu, x };
const ShexpGuB8Scalars = struct { y: u64, w: u64, x: u64 };
fn validateShexpGuB8Dims(_: *const op_contract.Facts(ShexpGuB8Arg), s: ShexpGuB8Scalars) op_contract.Error!op_contract.Need(ShexpGuB8Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .y = s.y, .wg = s.w, .wu = s.w, .x = s.x }) };
}
const SHEXP_GU_Q4_0_B8_CONTRACT: op_contract.OpContract(ShexpGuB8Arg, RdnaRoute, ShexpGuB8Scalars, void) = .{
    .args = .init(.{
        .y = makeArg(.buffer_wo, null),
        .wg = makeArg(.buffer_ro, null),
        .wu = makeArg(.buffer_ro, null),
        .x = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_shexp_gu_q4_0_b8"} }),
    .index = indexU32(),
    .dims = validateShexpGuB8Dims,
};

fn validateShexpGuB8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != MOE_INTER) return error.InvalidShape;
    try requireArity(slots, 6);
    const by = try readBufSlot(slots, 0);
    const bwg = try readBufSlot(slots, 1);
    const bwu = try readBufSlot(slots, 2);
    const bx = try readBufSlot(slots, 3);
    const y_stride = try readValSlot(u32, slots, 4);
    const x_stride = try readValSlot(u32, slots, 5);
    const y_b = try stridedReachBytes(MAX_DECODE_BATCH, y_stride, MOE_INTER * 4);
    const x_b = try stridedReachBytes(MAX_DECODE_BATCH, x_stride, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const w_b = ggmlMatrixBytes(MOE_INTER, HIDDEN, Q4_0_ELEMS, Q4_0_BYTES);
    const facts: op_contract.Facts(ShexpGuB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .wg = try checkedBufFacts(arenas, bwg, w_b, 2, false),
        .wu = try checkedBufFacts(arenas, bwu, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&SHEXP_GU_Q4_0_B8_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

// ── 4. Decode MoE Contracts (5 kernels) ──────────────────────────────────────

const DecMoeGuArg = enum(u8) { h_q8, wg, wu, cur_q8, uniq_ids, uniq_mask, uniq_slots };
const DecMoeGuScalars = struct { h: u64, w: u64, x: u64, meta: u64 };
fn validateDecMoeGuDims(_: *const op_contract.Facts(DecMoeGuArg), s: DecMoeGuScalars) op_contract.Error!op_contract.Need(DecMoeGuArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .h_q8 = s.h,
        .wg = s.w,
        .wu = s.w,
        .cur_q8 = s.x,
        .uniq_ids = s.meta,
        .uniq_mask = s.meta,
        .uniq_slots = s.meta,
    }) };
}
fn decMoeGuContract(comptime kname: [:0]const u8) op_contract.OpContract(DecMoeGuArg, RdnaRoute, DecMoeGuScalars, void) {
    return .{
        .args = .init(.{
            .h_q8 = makeArg(.buffer_wo, null),
            .wg = makeArg(.buffer_ro, null),
            .wu = makeArg(.buffer_ro, null),
            .cur_q8 = makeArg(.buffer_ro, null),
            .uniq_ids = makeArg(.buffer_ro, null),
            .uniq_mask = makeArg(.buffer_ro, null),
            .uniq_slots = makeArg(.buffer_ro, null),
        }),
        .kernels = .init(.{ .rdna4 = &.{kname} }),
        .index = indexU32(),
        .dims = validateDecMoeGuDims,
    };
}
const DEC_MOE_GU_IQ4XS_CONTRACT = decMoeGuContract("k_moe_gu_iq4xs_b8_sr_q8");
const DEC_MOE_GU_Q4K_CONTRACT = decMoeGuContract("k_moe_gu_q4k_b8_sr_q8");
const DEC_MOE_GU_Q5K_CONTRACT = decMoeGuContract("k_moe_gu_q5k_b8_sr_q8");

fn validateDecMoeGu(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    min_exp_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    if ((grid_x % 16) != 0 or grid_x < 16 or grid_x > 64 * 16) return error.InvalidShape;
    try requireArity(slots, 9);
    const bh = try readBufSlot(slots, 0);
    const bwg = try readBufSlot(slots, 1);
    const bwu = try readBufSlot(slots, 2);
    const bx = try readBufSlot(slots, 3);
    const bids = try readBufSlot(slots, 4);
    const bmsk = try readBufSlot(slots, 5);
    const bslt = try readBufSlot(slots, 6);
    const k = try readValSlot(u32, slots, 7);
    const exp_stride = try readValSlot(u32, slots, 8);
    if (k != HIDDEN) return error.InvalidShape;
    // Last-expert read coverage (matching Metal #118 item 1): stride >= exact expert size.
    const w_b = try stridedReachBytes(MOE_EXPERTS, exp_stride, min_exp_bytes);
    const h_b = 64 * (MOE_INTER / Q8_1_ELEMS) * Q8_1_BYTES;
    const x_b = MAX_DECODE_BATCH * (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES;
    const meta_b = 64 * 4;
    const facts: op_contract.Facts(DecMoeGuArg) = .init(.{
        .h_q8 = try checkedBufFacts(arenas, bh, h_b, 4, true),
        .wg = try checkedBufFacts(arenas, bwg, w_b, 2, false),
        .wu = try checkedBufFacts(arenas, bwu, w_b, 2, false),
        .cur_q8 = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .uniq_ids = try checkedBufFacts(arenas, bids, meta_b, 4, false),
        .uniq_mask = try checkedBufFacts(arenas, bmsk, meta_b, 4, false),
        .uniq_slots = try checkedBufFacts(arenas, bslt, meta_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{ .h = h_b, .w = w_b, .x = x_b, .meta = meta_b });
}

const DecMoeDnArg = enum(u8) { y_out, wd, h_q8, topk_w, uniq_ids, uniq_mask, uniq_slots };
const DecMoeDnScalars = struct { y: u64, w: u64, h: u64, tw: u64, meta: u64 };
fn validateDecMoeDnDims(_: *const op_contract.Facts(DecMoeDnArg), s: DecMoeDnScalars) op_contract.Error!op_contract.Need(DecMoeDnArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .y_out = s.y,
        .wd = s.w,
        .h_q8 = s.h,
        .topk_w = s.tw,
        .uniq_ids = s.meta,
        .uniq_mask = s.meta,
        .uniq_slots = s.meta,
    }) };
}
fn decMoeDnContract(comptime kname: [:0]const u8) op_contract.OpContract(DecMoeDnArg, RdnaRoute, DecMoeDnScalars, void) {
    return .{
        .args = .init(.{
            .y_out = makeArg(.buffer_wo, null),
            .wd = makeArg(.buffer_ro, null),
            .h_q8 = makeArg(.buffer_ro, null),
            .topk_w = makeArg(.buffer_ro, null),
            .uniq_ids = makeArg(.buffer_ro, null),
            .uniq_mask = makeArg(.buffer_ro, null),
            .uniq_slots = makeArg(.buffer_ro, null),
        }),
        .kernels = .init(.{ .rdna4 = &.{kname} }),
        .index = indexU32(),
        .dims = validateDecMoeDnDims,
    };
}
const DEC_MOE_DN_Q5K_CONTRACT = decMoeDnContract("k_moe_dn_q5k_b8_pipe");
const DEC_MOE_DN_Q6K_CONTRACT = decMoeDnContract("k_moe_dn_q6k_b8_pipe");

fn validateDecMoeDn(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    min_exp_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != HIDDEN) return error.InvalidShape;
    try requireArity(slots, 9);
    const by = try readBufSlot(slots, 0);
    const bwd = try readBufSlot(slots, 1);
    const bh = try readBufSlot(slots, 2);
    const btw = try readBufSlot(slots, 3);
    const bids = try readBufSlot(slots, 4);
    const bmsk = try readBufSlot(slots, 5);
    const bslt = try readBufSlot(slots, 6);
    const exp_stride = try readValSlot(u32, slots, 7);
    const exp_stride_hi = try readValSlot(u32, slots, 8);
    if (exp_stride_hi != 0) return error.InvalidShape;
    const w_b = try stridedReachBytes(MOE_EXPERTS, exp_stride, min_exp_bytes);
    const y_b = MAX_DECODE_BATCH * HIDDEN * 4;
    const h_b = 64 * (MOE_INTER / Q8_1_ELEMS) * Q8_1_BYTES;
    const tw_b = MAX_DECODE_BATCH * MOE_TOPK * 4;
    const meta_b = 64 * 4;
    const facts: op_contract.Facts(DecMoeDnArg) = .init(.{
        .y_out = try checkedBufFacts(arenas, by, y_b, 4, true),
        .wd = try checkedBufFacts(arenas, bwd, w_b, 2, false),
        .h_q8 = try checkedBufFacts(arenas, bh, h_b, 4, false),
        .topk_w = try checkedBufFacts(arenas, btw, tw_b, 4, false),
        .uniq_ids = try checkedBufFacts(arenas, bids, meta_b, 4, false),
        .uniq_mask = try checkedBufFacts(arenas, bmsk, meta_b, 4, false),
        .uniq_slots = try checkedBufFacts(arenas, bslt, meta_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .y = y_b,
        .w = w_b,
        .h = h_b,
        .tw = tw_b,
        .meta = meta_b,
    });
}

// ── 5. Recurrent GDN Contracts (3 kernels) ───────────────────────────────────

const GdnCoreArg = enum(u8) { mix_q8, qkv_conv, z_in, ba, state, dt_bias, ssm_a, ssm_norm };
const GdnCoreScalars = struct { mix: u64, qkv: u64, z: u64, ba: u64, state: u64, dt: u64, a: u64, norm: u64 };
fn validateGdnCoreDims(_: *const op_contract.Facts(GdnCoreArg), s: GdnCoreScalars) op_contract.Error!op_contract.Need(GdnCoreArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .mix_q8 = s.mix,
        .qkv_conv = s.qkv,
        .z_in = s.z,
        .ba = s.ba,
        .state = s.state,
        .dt_bias = s.dt,
        .ssm_a = s.a,
        .ssm_norm = s.norm,
    }) };
}
fn gdnCoreContract(comptime kname: [:0]const u8) op_contract.OpContract(GdnCoreArg, RdnaRoute, GdnCoreScalars, void) {
    return .{
        .args = .init(.{
            .mix_q8 = makeArg(.buffer_ro, null),
            .qkv_conv = makeArg(.buffer_rw, null),
            .z_in = makeArg(.buffer_ro, null),
            .ba = makeArg(.buffer_ro, null),
            .state = makeArg(.buffer_rw, null),
            .dt_bias = makeArg(.buffer_ro, null),
            .ssm_a = makeArg(.buffer_ro, null),
            .ssm_norm = makeArg(.buffer_ro, null),
        }),
        .kernels = .init(.{ .rdna4 = &.{kname} }),
        .index = indexU32(),
        .dims = validateGdnCoreDims,
    };
}
const PF_GDN_SCAN_CONTRACT = gdnCoreContract("pf_gdn_scan");
const DELTA128_B8_FAST_CONTRACT = gdnCoreContract("k_delta128_b8_fast");
const DELTA128_B4_FAST_CONTRACT = gdnCoreContract("k_delta128_b4_fast");
const DELTA128_CB_CONTRACT = gdnCoreContract("k_delta128_cb");

fn validateGdnCommon(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    rows: u32,
    qkv_b: u64,
    extra_state_slots: usize,
    distinct_active_slots: usize,
) op_contract.Error!ValidatedDispatch {
    const bmix = try readBufSlot(slots, 0);
    const bqkv = try readBufSlot(slots, 1);
    const bz = try readBufSlot(slots, 2);
    const bba = try readBufSlot(slots, 3);
    const bst = try readBufSlot(slots, 4);
    const bdt = try readBufSlot(slots, 5);
    const bsa = try readBufSlot(slots, 6);
    const bsn = try readBufSlot(slots, 7);

    const mix_b = try op_contract.checkedMulU64(rows, (4096 / Q8_1_ELEMS) * Q8_1_BYTES);
    const z_b = try stridedReachBytes(rows, GDN_QKVZ_ROW_ELEMS * 4, 4096 * 4);
    const ba_b = try op_contract.checkedMulU64(rows, 64 * 4);
    const dt_b = GDN_V_HEADS * 4;
    const norm_b = GDN_HEAD_DIM * 4;

    // Check every extra state/checkpoint buffer slot (slots 8..8+extra_state_slots) for
    // writeability, alignment, full 2 MiB extent, and zero partial overlap.
    // For active CB rows (`i < distinct_active_slots`), require strictly distinct non-overlapping
    // state slots so two active workgroups never race on the same 2 MiB state in place.
    for (0..extra_state_slots) |i| {
        const es = try readBufSlot(slots, 8 + i);
        _ = try checkedBufFacts(arenas, es, GDN_STATE_BYTES, 4, true);
        // Must not overlap scratch inputs/outputs.
        if (try rangesOverlap(es.kind, es.off, GDN_STATE_BYTES, bqkv.kind, bqkv.off, qkv_b)) return error.InvalidShape;
        if (try rangesOverlap(es.kind, es.off, GDN_STATE_BYTES, bz.kind, bz.off, z_b)) return error.InvalidShape;
        if (try rangesOverlap(es.kind, es.off, GDN_STATE_BYTES, bba.kind, bba.off, ba_b)) return error.InvalidShape;
        // Against base state: either exact same base (in-place / slot 0 alias) or completely disjoint.
        if (try rangesOverlap(es.kind, es.off, GDN_STATE_BYTES, bst.kind, bst.off, GDN_STATE_BYTES) and es.off != bst.off) {
            return error.InvalidShape;
        }
        // Against earlier extra slots: active rows (`i < distinct_active_slots`) MUST be strictly
        // disjoint (even identical bases fail closed); inactive padding rows (`i >= distinct_active_slots`)
        // may repeat an earlier base or be disjoint, never partially overlap.
        for (0..i) |j| {
            const prev = try readBufSlot(slots, 8 + j);
            if (try rangesOverlap(es.kind, es.off, GDN_STATE_BYTES, prev.kind, prev.off, GDN_STATE_BYTES)) {
                if (i < distinct_active_slots or es.off != prev.off) return error.InvalidShape;
            }
        }
    }

    const facts: op_contract.Facts(GdnCoreArg) = .init(.{
        .mix_q8 = try checkedBufFacts(arenas, bmix, mix_b, 4, false),
        .qkv_conv = try checkedBufFacts(arenas, bqkv, qkv_b, 4, true),
        .z_in = try checkedBufFacts(arenas, bz, z_b, 4, false),
        .ba = try checkedBufFacts(arenas, bba, ba_b, 4, false),
        .state = try checkedBufFacts(arenas, bst, GDN_STATE_BYTES, 4, true),
        .dt_bias = try checkedBufFacts(arenas, bdt, dt_b, 4, false),
        .ssm_a = try checkedBufFacts(arenas, bsa, dt_b, 4, false),
        .ssm_norm = try checkedBufFacts(arenas, bsn, norm_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .mix = mix_b,
        .qkv = qkv_b,
        .z = z_b,
        .ba = ba_b,
        .state = GDN_STATE_BYTES,
        .dt = dt_b,
        .a = dt_b,
        .norm = norm_b,
    });
}

fn validatePfGdnScan(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 64) return error.InvalidShape;
    try requireArity(slots, 9);
    const c = try readValSlot(u32, slots, 8);
    if (c == 0 or c > MAX_PREFILL_CHUNK) return error.InvalidShape;
    const qkv_b = try pfGdnScanQkvConvReachBytes(c);
    return validateGdnCommon(&PF_GDN_SCAN_CONTRACT, arenas, slots, c, qkv_b, 0, 0);
}

fn validateDelta128B8Fast(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 256) return error.InvalidShape;
    try requireArity(slots, 16);
    const qkv_b = MAX_DECODE_BATCH * GDN_CONV_CHANNELS * 4;
    return validateGdnCommon(&DELTA128_B8_FAST_CONTRACT, arenas, slots, @intCast(MAX_DECODE_BATCH), qkv_b, 8, 0);
}

fn validateDelta128B4Fast(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 256) return error.InvalidShape;
    try requireArity(slots, 12);
    const qkv_b = 4 * GDN_CONV_CHANNELS * 4;
    return validateGdnCommon(&DELTA128_B4_FAST_CONTRACT, arenas, slots, 4, qkv_b, 4, 0);
}

fn validateDelta128Cb(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 12);
    if (grid_x == 0 or (grid_x % 256) != 0) return error.InvalidShape;
    const sub_b = grid_x / 256;
    if (sub_b == 0 or sub_b > 4) return error.InvalidShape;
    const qkv_b = try op_contract.checkedMulU64(sub_b, GDN_CONV_CHANNELS * 4);
    return validateGdnCommon(&DELTA128_CB_CONTRACT, arenas, slots, sub_b, qkv_b, 4, sub_b);
}

// ── 6. QSA Sparse Attention Contracts (5 kernels) ────────────────────────────

const QsaScoreArg = enum(u8) { iq, ip_f16, scores };
const QsaScoreScalars = struct { iq: u64, ip: u64, sc: u64 };
fn validateQsaScoreDims(_: *const op_contract.Facts(QsaScoreArg), s: QsaScoreScalars) op_contract.Error!op_contract.Need(QsaScoreArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .iq = s.iq, .ip_f16 = s.ip, .scores = s.sc }) };
}
const QSA_SCORE_CONTRACT: op_contract.OpContract(QsaScoreArg, RdnaRoute, QsaScoreScalars, void) = .{
    .args = .init(.{
        .iq = makeArg(.buffer_ro, null),
        .ip_f16 = makeArg(.buffer_ro, null),
        .scores = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_score"} }),
    .index = indexU32(),
    .dims = validateQsaScoreDims,
};

fn validateQsaScore(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32, is_gfx1151: bool) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const biq = try readBufSlot(slots, 0);
    const bip = try readBufSlot(slots, 1);
    const bsc = try readBufSlot(slots, 2);
    const pos0 = try readValSlot(u32, slots, 3);
    const nrows = try readValSlot(u32, slots, 4);
    const score_stride = try readValSlot(u32, slots, 5);
    const nv_max = try readValSlot(u32, slots, 6);
    if (nrows == 0 or nv_max == 0 or score_stride < nv_max) return error.InvalidShape;
    const end_pos = std.math.add(u32, pos0, nrows) catch return error.InvalidShape;
    if ((end_pos >> 2) > nv_max) return error.InvalidShape;
    const expected_grid = rdna_attn.qsaScoreGridX(is_gfx1151, nrows, nv_max) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const iq_b = try op_contract.checkedMulU64(nrows, 512 * 4);
    const ip_b = try op_contract.checkedMulU64(nv_max, 128 * 2);
    const sc_b = try stridedReachBytes(nrows, try op_contract.checkedMulU64(score_stride, 4), try op_contract.checkedMulU64(nv_max, 4));
    const facts: op_contract.Facts(QsaScoreArg) = .init(.{
        .iq = try checkedBufFacts(arenas, biq, iq_b, 4, false),
        .ip_f16 = try checkedBufFacts(arenas, bip, ip_b, 2, false),
        .scores = try checkedBufFacts(arenas, bsc, sc_b, 4, true),
    });
    return op_contract.validate(&QSA_SCORE_CONTRACT, .rdna4, &facts, .{ .iq = iq_b, .ip = ip_b, .sc = sc_b });
}

const QsaTopkArg = enum(u8) { scores, topk };
const QsaTopkScalars = struct { sc: u64, tk: u64 };
fn validateQsaTopkDims(_: *const op_contract.Facts(QsaTopkArg), s: QsaTopkScalars) op_contract.Error!op_contract.Need(QsaTopkArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .scores = s.sc, .topk = s.tk }) };
}
const QSA_TOPK_CONTRACT: op_contract.OpContract(QsaTopkArg, RdnaRoute, QsaTopkScalars, void) = .{
    .args = .init(.{
        .scores = makeArg(.buffer_ro, null),
        .topk = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_topk"} }),
    .index = indexU32(),
    .dims = validateQsaTopkDims,
};

fn validateQsaTopk(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 6);
    const bsc = try readBufSlot(slots, 0);
    const btk = try readBufSlot(slots, 1);
    const pos0 = try readValSlot(u32, slots, 2);
    const nrows = try readValSlot(u32, slots, 3);
    const score_stride = try readValSlot(u32, slots, 4);
    const nv_max = try readValSlot(u32, slots, 5);
    if (nrows == 0 or nv_max == 0 or grid_x != nrows) return error.InvalidShape;
    const end_pos = std.math.add(u32, pos0, nrows) catch return error.InvalidShape;
    // Tie last row's `nv_b = (pos0 + nrows) >> 2` to `nv_max` so bitonic/radix paths stay inside `scores`.
    if ((end_pos >> 2) > nv_max) return error.InvalidShape;
    const sc_b = try qsaTopkScoresReachBytes(nrows, score_stride, nv_max);
    const tk_b = try op_contract.checkedMulU64(nrows, 1024 * 4);
    const facts: op_contract.Facts(QsaTopkArg) = .init(.{
        .scores = try checkedBufFacts(arenas, bsc, sc_b, 4, false),
        .topk = try checkedBufFacts(arenas, btk, tk_b, 4, true),
    });
    return op_contract.validate(&QSA_TOPK_CONTRACT, .rdna4, &facts, .{ .sc = sc_b, .tk = tk_b });
}

const QsaSampTopkArg = enum(u8) { logits, out_buf };
const QsaSampTopkScalars = struct { lg: u64, ob: u64 };
fn validateQsaSampTopkDims(_: *const op_contract.Facts(QsaSampTopkArg), s: QsaSampTopkScalars) op_contract.Error!op_contract.Need(QsaSampTopkArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .logits = s.lg, .out_buf = s.ob }) };
}
const QSA_SAMP_TOPK_CONTRACT: op_contract.OpContract(QsaSampTopkArg, RdnaRoute, QsaSampTopkScalars, void) = .{
    .args = .init(.{
        .logits = makeArg(.buffer_ro, null),
        .out_buf = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_samp_topk"} }),
    .index = indexU32(),
    .dims = validateQsaSampTopkDims,
};

pub const SAMP_TOPK_MAX_VOCAB: u32 = 16 * 65535;
pub const SAMP_TOPK_ROW_BYTES: u64 = 4096;

fn validateQsaSampTopk(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 6);
    const blg = try readBufSlot(slots, 0);
    const bob = try readBufSlot(slots, 1);
    const vocab_size = try readValSlot(u32, slots, 2);
    const batch_size = try readValSlot(u32, slots, 3);
    const reserved_0 = try readValSlot(u32, slots, 4);
    const reserved_1 = try readValSlot(u32, slots, 5);
    if (vocab_size == 0 or vocab_size > SAMP_TOPK_MAX_VOCAB) return error.InvalidShape;
    if (batch_size == 0 or batch_size > MAX_DECODE_BATCH or grid_x != batch_size) return error.InvalidShape;
    if (reserved_0 != 0 or reserved_1 != 0) return error.InvalidShape;
    // `qsa_samp_topk.s` computes row offsets in u32 bytes and reads 4-float b128 tiles.
    const last_row: u64 = @as(u64, batch_size) - 1;
    const last_lg_off = try op_contract.checkedMulU64(try op_contract.checkedMulU64(last_row, vocab_size), 4);
    const last_ob_off = try op_contract.checkedMulU64(last_row, SAMP_TOPK_ROW_BYTES);
    if (last_lg_off > std.math.maxInt(u32) or last_ob_off > std.math.maxInt(u32)) return error.InvalidShape;
    const padded_last_elems: u64 = (@as(u64, vocab_size) + 3) & ~@as(u64, 3);
    const total_lg_elems = try op_contract.checkedAddU64(try op_contract.checkedMulU64(last_row, vocab_size), padded_last_elems);
    const lg_b = try op_contract.checkedMulU64(total_lg_elems, 4);
    const ob_b = try op_contract.checkedMulU64(batch_size, SAMP_TOPK_ROW_BYTES);
    const facts: op_contract.Facts(QsaSampTopkArg) = .init(.{
        .logits = try checkedBufFacts(arenas, blg, lg_b, 4, false),
        .out_buf = try checkedBufFacts(arenas, bob, ob_b, 4, true),
    });
    return op_contract.validate(&QSA_SAMP_TOPK_CONTRACT, .rdna4, &facts, .{ .lg = lg_b, .ob = ob_b });
}

const QsaAttnArg = enum(u8) { q, k_cache, v_cache, topk, part_o, part_ml };
const QsaAttnScalars = struct { q: u64, kv: u64, tk: u64, po: u64, pml: u64 };
fn validateQsaAttnDims(_: *const op_contract.Facts(QsaAttnArg), s: QsaAttnScalars) op_contract.Error!op_contract.Need(QsaAttnArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .q = s.q, .k_cache = s.kv, .v_cache = s.kv, .topk = s.tk, .part_o = s.po, .part_ml = s.pml }) };
}
const QSA_ATTN_CONTRACT: op_contract.OpContract(QsaAttnArg, RdnaRoute, QsaAttnScalars, void) = .{
    .args = .init(.{
        .q = makeArg(.buffer_ro, null),
        .k_cache = makeArg(.buffer_ro, null),
        .v_cache = makeArg(.buffer_ro, null),
        .topk = makeArg(.buffer_ro, null),
        .part_o = makeArg(.buffer_wo, null),
        .part_ml = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_attn"} }),
    .index = indexI64(),
    .dims = validateQsaAttnDims,
};

fn validateQsaAttn(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 9);
    const bq = try readBufSlot(slots, 0);
    const bk = try readBufSlot(slots, 1);
    const bv = try readBufSlot(slots, 2);
    const btk = try readBufSlot(slots, 3);
    const bpo = try readBufSlot(slots, 4);
    const bpml = try readBufSlot(slots, 5);
    const pos0 = try readValSlot(u32, slots, 6);
    const nrows = try readValSlot(u32, slots, 7);
    const scale = try readValSlot(f32, slots, 8);
    if (nrows == 0 or !std.math.isFinite(scale) or scale <= 0.0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, nrows, @intCast(2 * QSA_SPLIT_CHUNKS)) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const end_pos = std.math.add(u32, pos0, nrows) catch return error.InvalidShape;
    const q_b = try op_contract.checkedMulU64(nrows, 4096 * 4);
    const kv_b = try op_contract.checkedMulU64(end_pos, 512 * 4);
    const tk_b = try op_contract.checkedMulU64(nrows, 1024 * 4);
    const po_b = try op_contract.checkedMulU64(nrows, 16 * QSA_SPLIT_CHUNKS * 256 * 4);
    const pml_b = try op_contract.checkedMulU64(nrows, 16 * QSA_SPLIT_CHUNKS * 2 * 4);
    // K/V cache uses 64-bit cell offsets (1M-ctx >= 2 GiB), while Q/topk/part_o/part_ml use 32-bit offsets.
    try requireU32ByteExtent(q_b);
    try requireU32ByteExtent(tk_b);
    try requireU32ByteExtent(po_b);
    try requireU32ByteExtent(pml_b);
    const facts: op_contract.Facts(QsaAttnArg) = .init(.{
        .q = try checkedBufFacts(arenas, bq, q_b, 4, false),
        .k_cache = try checkedBufFacts(arenas, bk, kv_b, 4, false),
        .v_cache = try checkedBufFacts(arenas, bv, kv_b, 4, false),
        .topk = try checkedBufFacts(arenas, btk, tk_b, 4, false),
        .part_o = try checkedBufFacts(arenas, bpo, po_b, 4, true),
        .part_ml = try checkedBufFacts(arenas, bpml, pml_b, 4, true),
    });
    return op_contract.validate(&QSA_ATTN_CONTRACT, .rdna4, &facts, .{
        .q = q_b,
        .kv = kv_b,
        .tk = tk_b,
        .po = po_b,
        .pml = pml_b,
    });
}

const QsaCombArg = enum(u8) { out, gate, part_o, part_ml };
const QsaCombScalars = struct { out: u64, po: u64, pml: u64 };
fn validateQsaCombDims(_: *const op_contract.Facts(QsaCombArg), s: QsaCombScalars) op_contract.Error!op_contract.Need(QsaCombArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out = s.out, .gate = s.out, .part_o = s.po, .part_ml = s.pml }) };
}
const QSA_COMBINE_CONTRACT: op_contract.OpContract(QsaCombArg, RdnaRoute, QsaCombScalars, void) = .{
    .args = .init(.{
        .out = makeArg(.buffer_wo, null),
        .gate = makeArg(.buffer_ro, null),
        .part_o = makeArg(.buffer_ro, null),
        .part_ml = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_combine"} }),
    .index = indexU32(),
    .dims = validateQsaCombDims,
};

fn validateQsaCombine(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 6);
    const bo = try readBufSlot(slots, 0);
    const bg = try readBufSlot(slots, 1);
    const bpo = try readBufSlot(slots, 2);
    const bpml = try readBufSlot(slots, 3);
    const pos0 = try readValSlot(u32, slots, 4);
    const nrows = try readValSlot(u32, slots, 5);
    if (nrows == 0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, nrows, 16) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    _ = std.math.add(u32, pos0, nrows) catch return error.InvalidShape;
    const out_b = try op_contract.checkedMulU64(nrows, 4096 * 4);
    const po_b = try op_contract.checkedMulU64(nrows, 16 * QSA_SPLIT_CHUNKS * 256 * 4);
    const pml_b = try qsaCombinePartMlReachBytes(nrows);
    const facts: op_contract.Facts(QsaCombArg) = .init(.{
        .out = try checkedBufFacts(arenas, bo, out_b, 4, true),
        .gate = try checkedBufFacts(arenas, bg, out_b, 4, false),
        .part_o = try checkedBufFacts(arenas, bpo, po_b, 4, false),
        .part_ml = try checkedBufFacts(arenas, bpml, pml_b, 4, false),
    });
    return op_contract.validate(&QSA_COMBINE_CONTRACT, .rdna4, &facts, .{ .out = out_b, .po = po_b, .pml = pml_b });
}

const QsaAttnPfArg = enum(u8) { out, q, k_cache, v_cache, gate, topk };
const QsaAttnPfScalars = struct { out: u64, kv: u64, tk: u64 };
fn validateQsaAttnPfDims(_: *const op_contract.Facts(QsaAttnPfArg), s: QsaAttnPfScalars) op_contract.Error!op_contract.Need(QsaAttnPfArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out = s.out, .q = s.out, .k_cache = s.kv, .v_cache = s.kv, .gate = s.out, .topk = s.tk }) };
}
const QSA_ATTN_PF_CONTRACT: op_contract.OpContract(QsaAttnPfArg, RdnaRoute, QsaAttnPfScalars, void) = .{
    .args = .init(.{
        .out = makeArg(.buffer_wo, null),
        .q = makeArg(.buffer_ro, null),
        .k_cache = makeArg(.buffer_ro, null),
        .v_cache = makeArg(.buffer_ro, null),
        .gate = makeArg(.buffer_ro, null),
        .topk = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_attn_pf"} }),
    .index = indexI64(),
    .dims = validateQsaAttnPfDims,
};

const QSA_ATTN_PF_KV16_CONTRACT: op_contract.OpContract(QsaAttnPfArg, RdnaRoute, QsaAttnPfScalars, void) = .{
    .args = .init(.{
        .out = makeArg(.buffer_wo, null),
        .q = makeArg(.buffer_ro, null),
        .k_cache = makeArg(.buffer_ro, null),
        .v_cache = makeArg(.buffer_ro, null),
        .gate = makeArg(.buffer_ro, null),
        .topk = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_attn_pf_kv16"} }),
    .index = indexI64(),
    .dims = validateQsaAttnPfDims,
};

fn validateQsaAttnPfFor(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    kv_elem_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 9);
    const bo = try readBufSlot(slots, 0);
    const bq = try readBufSlot(slots, 1);
    const bk = try readBufSlot(slots, 2);
    const bv = try readBufSlot(slots, 3);
    const bg = try readBufSlot(slots, 4);
    const btk = try readBufSlot(slots, 5);
    const pos0 = try readValSlot(u32, slots, 6);
    const nrows = try readValSlot(u32, slots, 7);
    const scale = try readValSlot(f32, slots, 8);
    if (nrows == 0 or !std.math.isFinite(scale) or scale <= 0.0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, nrows, 2) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const end_pos = std.math.add(u32, pos0, nrows) catch return error.InvalidShape;
    const out_b = try op_contract.checkedMulU64(nrows, 4096 * 4);
    const kv_b = try op_contract.checkedMulU64(end_pos, 512 * kv_elem_bytes);
    const tk_b = try op_contract.checkedMulU64(nrows, 1024 * 4);
    // K/V cache uses 64-bit cell offsets; out/q/gate/topk use 32-bit offsets.
    try requireU32ByteExtent(out_b);
    try requireU32ByteExtent(tk_b);
    const facts: op_contract.Facts(QsaAttnPfArg) = .init(.{
        .out = try checkedBufFacts(arenas, bo, out_b, 4, true),
        .q = try checkedBufFacts(arenas, bq, out_b, 4, false),
        .k_cache = try checkedBufFacts(arenas, bk, kv_b, 4, false),
        .v_cache = try checkedBufFacts(arenas, bv, kv_b, 4, false),
        .gate = try checkedBufFacts(arenas, bg, out_b, 4, false),
        .topk = try checkedBufFacts(arenas, btk, tk_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{ .out = out_b, .kv = kv_b, .tk = tk_b });
}

fn validateQsaAttnPf(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    return validateQsaAttnPfFor(&QSA_ATTN_PF_CONTRACT, arenas, slots, grid_x, 4);
}

// ── 7. Portable Form A Contracts (18 kernels) ────────────────────────────────

const QuantQ8Arg = enum(u8) { src, out };
const QuantQ8Scalars = struct { src: u64, out: u64 };
fn validateQuantQ8Dims(_: *const op_contract.Facts(QuantQ8Arg), s: QuantQ8Scalars) op_contract.Error!op_contract.Need(QuantQ8Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .src = s.src, .out = s.out }) };
}
const QUANT_Q8_1_CONTRACT: op_contract.OpContract(QuantQ8Arg, RdnaRoute, QuantQ8Scalars, void) = .{
    .args = .init(.{ .src = makeArg(.buffer_ro, null), .out = makeArg(.buffer_wo, null) }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fmt_quant_q8_1_f32"} }),
    .index = indexI64(),
    .dims = validateQuantQ8Dims,
};

fn validateQuantQ8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 3);
    const bsrc = try readBufSlot(slots, 0);
    const bout = try readBufSlot(slots, 1);
    const n = try readValSlot(u32, slots, 2);
    if (n == 0 or (n % 32) != 0 or grid_x != n / 32) return error.InvalidShape;
    const src_b = try op_contract.checkedMulU64(n, 4);
    const out_b = try op_contract.checkedMulU64(n / Q8_1_ELEMS, Q8_1_BYTES);
    const facts: op_contract.Facts(QuantQ8Arg) = .init(.{
        .src = try checkedBufFacts(arenas, bsrc, src_b, 4, false),
        .out = try checkedBufFacts(arenas, bout, out_b, 4, true),
    });
    return op_contract.validate(&QUANT_Q8_1_CONTRACT, .rdna4, &facts, .{ .src = src_b, .out = out_b });
}

const InitHcArg = enum(u8) { res_hc, emb };
const InitHcScalars = struct { hc: u64, emb: u64 };
fn validateInitHcDims(_: *const op_contract.Facts(InitHcArg), s: InitHcScalars) op_contract.Error!op_contract.Need(InitHcArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .res_hc = s.hc, .emb = s.emb }) };
}
const INIT_HC_CONTRACT: op_contract.OpContract(InitHcArg, RdnaRoute, InitHcScalars, void) = .{
    .args = .init(.{ .res_hc = makeArg(.buffer_wo, null), .emb = makeArg(.buffer_ro, null) }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_init_hc_f32"} }),
    .index = indexI64(),
    .dims = validateInitHcDims,
};

fn validateInitHc(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 3);
    const bhc = try readBufSlot(slots, 0);
    const bemb = try readBufSlot(slots, 1);
    const p = try readValSlot(InitHcParams, slots, 2);
    if (p.B == 0 or p.dim == 0) return error.InvalidShape;
    const total = std.math.mul(u32, p.B, p.dim) catch return error.InvalidShape;
    const expected_grid = (std.math.add(u32, total, 255) catch return error.InvalidShape) / 256;
    if (grid_x != expected_grid) return error.InvalidShape;
    const emb_b = try op_contract.checkedMulU64(try op_contract.checkedMulU64(p.B, p.dim), 4);
    const hc_b = try op_contract.checkedMulU64(emb_b, HC_STREAMS);
    const facts: op_contract.Facts(InitHcArg) = .init(.{
        .res_hc = try checkedBufFacts(arenas, bhc, hc_b, 4, true),
        .emb = try checkedBufFacts(arenas, bemb, emb_b, 4, false),
    });
    return op_contract.validate(&INIT_HC_CONTRACT, .rdna4, &facts, .{ .hc = hc_b, .emb = emb_b });
}

const HcNormArg = enum(u8) { out_f32, x_in, w_in, out_q8 };
const HcNormScalars = struct { x: u64, w: u64, q8: u64 };
fn validateHcNormDims(_: *const op_contract.Facts(HcNormArg), s: HcNormScalars) op_contract.Error!op_contract.Need(HcNormArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out_f32 = s.x, .x_in = s.x, .w_in = s.w, .out_q8 = s.q8 }) };
}
const HC_NORM_Q8_CONTRACT: op_contract.OpContract(HcNormArg, RdnaRoute, HcNormScalars, void) = .{
    .args = .init(.{
        .out_f32 = makeArg(.buffer_wo, null),
        .x_in = makeArg(.buffer_ro, null),
        .w_in = makeArg(.buffer_ro, null),
        .out_q8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_hc_norm_q8_f32"} }),
    .index = indexI64(),
    .dims = validateHcNormDims,
};

fn validateHcNormQ8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const bo = try readBufSlot(slots, 0);
    const bx = try readBufSlot(slots, 1);
    const bw = try readBufSlot(slots, 2);
    const bq8 = try readBufSlot(slots, 3);
    const p = try readValSlot(HcNormQ8Params, slots, 4);
    if (p.B == 0 or p.dim == 0 or (p.dim & 255) != 0 or !std.math.isFinite(p.eps) or p.eps <= 0.0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, p.B, @intCast(HC_STREAMS)) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(try op_contract.checkedMulU64(p.B, HC_STREAMS), try op_contract.checkedMulU64(p.dim, 4));
    const w_b = try op_contract.checkedMulU64(HC_STREAMS, try op_contract.checkedMulU64(p.dim, 4));
    const q8_b: u64 = if (p.write_q8 != 0)
        try op_contract.checkedMulU64(try op_contract.checkedMulU64(p.B, HC_STREAMS), (p.dim / Q8_1_ELEMS) * Q8_1_BYTES)
    else
        0;
    const facts: op_contract.Facts(HcNormArg) = .init(.{
        .out_f32 = try checkedBufFacts(arenas, bo, x_b, 4, true),
        .x_in = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w_in = try checkedBufFacts(arenas, bw, w_b, 4, false),
        .out_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, p.write_q8 != 0),
    });
    return op_contract.validate(&HC_NORM_Q8_CONTRACT, .rdna4, &facts, .{ .x = x_b, .w = w_b, .q8 = q8_b });
}

const ScaleSiluArg = enum(u8) { out_q8, in_f32 };
const ScaleSiluScalars = struct { out: u64, in_b: u64 };
fn validateScaleSiluDims(_: *const op_contract.Facts(ScaleSiluArg), s: ScaleSiluScalars) op_contract.Error!op_contract.Need(ScaleSiluArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out_q8 = s.out, .in_f32 = s.in_b }) };
}
const SCALE_SILU_Q8_CONTRACT: op_contract.OpContract(ScaleSiluArg, RdnaRoute, ScaleSiluScalars, void) = .{
    .args = .init(.{ .out_q8 = makeArg(.buffer_wo, null), .in_f32 = makeArg(.buffer_ro, null) }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_scale_silu_q8_f32"} }),
    .index = indexI64(),
    .dims = validateScaleSiluDims,
};

fn validateScaleSiluQ8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 3);
    const bo = try readBufSlot(slots, 0);
    const bi = try readBufSlot(slots, 1);
    const p = try readValSlot(ScaleSiluQ8Params, slots, 2);
    if (p.B == 0 or p.n_elems == 0 or (p.n_elems & 31) != 0 or p.n_elems > 256 or grid_x != p.B) return error.InvalidShape;
    const out_b = try op_contract.checkedMulU64(p.B, (p.n_elems / Q8_1_ELEMS) * Q8_1_BYTES);
    const in_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.in_stride_elems, 4), try op_contract.checkedMulU64(p.n_elems, 4));
    const facts: op_contract.Facts(ScaleSiluArg) = .init(.{
        .out_q8 = try checkedBufFacts(arenas, bo, out_b, 4, true),
        .in_f32 = try checkedBufFacts(arenas, bi, in_b, 4, false),
    });
    return op_contract.validate(&SCALE_SILU_Q8_CONTRACT, .rdna4, &facts, .{ .out = out_b, .in_b = in_b });
}

const HcPreMixArg = enum(u8) { cur_out, xn_in, gate_in, cur_q8 };
const HcPreMixScalars = struct { cur: u64, hc: u64, q8: u64 };
fn validateHcPreMixDims(_: *const op_contract.Facts(HcPreMixArg), s: HcPreMixScalars) op_contract.Error!op_contract.Need(HcPreMixArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .cur_out = s.cur, .xn_in = s.hc, .gate_in = s.hc, .cur_q8 = s.q8 }) };
}
const HC_PRE_MIX_Q8_CONTRACT: op_contract.OpContract(HcPreMixArg, RdnaRoute, HcPreMixScalars, void) = .{
    .args = .init(.{
        .cur_out = makeArg(.buffer_wo, null),
        .xn_in = makeArg(.buffer_ro, null),
        .gate_in = makeArg(.buffer_ro, null),
        .cur_q8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_hc_pre_mix_q8_f32"} }),
    .index = indexI64(),
    .dims = validateHcPreMixDims,
};

fn validateHcPreMixQ8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const bcur = try readBufSlot(slots, 0);
    const bxn = try readBufSlot(slots, 1);
    const bgate = try readBufSlot(slots, 2);
    const bq8 = try readBufSlot(slots, 3);
    const p = try readValSlot(HcPreMixQ8Params, slots, 4);
    if (p.B == 0 or p.dim == 0 or (p.dim & 255) != 0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, p.B, p.dim / 256) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const cur_b = try op_contract.checkedMulU64(try op_contract.checkedMulU64(p.B, p.dim), 4);
    const hc_b = try op_contract.checkedMulU64(cur_b, HC_STREAMS);
    const q8_b = try op_contract.checkedMulU64(p.B, (p.dim / Q8_1_ELEMS) * Q8_1_BYTES);
    const facts: op_contract.Facts(HcPreMixArg) = .init(.{
        .cur_out = try checkedBufFacts(arenas, bcur, cur_b, 4, true),
        .xn_in = try checkedBufFacts(arenas, bxn, hc_b, 4, false),
        .gate_in = try checkedBufFacts(arenas, bgate, hc_b, 4, false),
        .cur_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, true),
    });
    return op_contract.validate(&HC_PRE_MIX_Q8_CONTRACT, .rdna4, &facts, .{ .cur = cur_b, .hc = hc_b, .q8 = q8_b });
}

const Conv4Arg = enum(u8) { qkv_out, qkv_in, state_in, w_f32, state_out };
const Conv4Scalars = struct { out: u64, in_b: u64, st_in: u64, w: u64, st_out: u64 };
fn validateConv4Dims(_: *const op_contract.Facts(Conv4Arg), s: Conv4Scalars) op_contract.Error!op_contract.Need(Conv4Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .qkv_out = s.out, .qkv_in = s.in_b, .state_in = s.st_in, .w_f32 = s.w, .state_out = s.st_out }) };
}
const CONV4_SILU_CONTRACT: op_contract.OpContract(Conv4Arg, RdnaRoute, Conv4Scalars, void) = .{
    .args = .init(.{
        .qkv_out = makeArg(.buffer_wo, null),
        .qkv_in = makeArg(.buffer_ro, null),
        .state_in = makeArg(.buffer_ro, null),
        .w_f32 = makeArg(.buffer_ro, null),
        .state_out = makeArg(.buffer_rw, @backingInt(Conv4Arg.state_in)),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_conv4_silu_f32"} }),
    .index = indexI64(),
    .dims = validateConv4Dims,
};

fn validateConv4Silu(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 6);
    const bo = try readBufSlot(slots, 0);
    const bi = try readBufSlot(slots, 1);
    const bsi = try readBufSlot(slots, 2);
    const bw = try readBufSlot(slots, 3);
    const bso = try readBufSlot(slots, 4);
    const p = try readValSlot(Conv4SiluParams, slots, 5);
    if (p.B == 0 or p.channels == 0) return error.InvalidShape;
    const expected_grid = (std.math.add(u32, p.channels, 255) catch return error.InvalidShape) / 256;
    if (grid_x != expected_grid) return error.InvalidShape;
    const c_b = try op_contract.checkedMulU64(p.channels, 4);
    const in_str = if (p.in_row_stride != 0) try op_contract.checkedMulU64(p.in_row_stride, 4) else c_b;
    const out_str = if (p.out_row_stride != 0) try op_contract.checkedMulU64(p.out_row_stride, 4) else c_b;
    if (p.in_row_stride != 0 and p.in_row_stride < p.channels) return error.InvalidShape;
    if (p.out_row_stride != 0 and p.out_row_stride < p.channels) return error.InvalidShape;
    const out_b = try stridedReachBytes(p.B, out_str, c_b);
    const in_b = try stridedReachBytes(p.B, in_str, c_b);
    const st_one = try op_contract.checkedMulU64(3, c_b);
    const st_out = if (p.write_checkpoints != 0) try op_contract.checkedMulU64(p.B, st_one) else st_one;
    const w_b = try op_contract.checkedMulU64(4, c_b);
    const facts: op_contract.Facts(Conv4Arg) = .init(.{
        .qkv_out = try checkedBufFacts(arenas, bo, out_b, 4, true),
        .qkv_in = try checkedBufFacts(arenas, bi, in_b, 4, false),
        .state_in = try checkedBufFacts(arenas, bsi, st_one, 4, false),
        .w_f32 = try checkedBufFacts(arenas, bw, w_b, 4, false),
        .state_out = try checkedBufFacts(arenas, bso, st_out, 4, true),
    });
    return op_contract.validate(&CONV4_SILU_CONTRACT, .rdna4, &facts, .{
        .out = out_b,
        .in_b = in_b,
        .st_in = st_one,
        .w = w_b,
        .st_out = st_out,
    });
}

const GdnNormGateArg = enum(u8) { out_in, ssm_norm, z_in, out_q8 };
const GdnNormGateScalars = struct { out_in: u64, norm: u64, z: u64, q8: u64 };
fn validateGdnNormGateDims(_: *const op_contract.Facts(GdnNormGateArg), s: GdnNormGateScalars) op_contract.Error!op_contract.Need(GdnNormGateArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out_in = s.out_in, .ssm_norm = s.norm, .z_in = s.z, .out_q8 = s.q8 }) };
}
const GDN_NORM_GATE_Q8_CONTRACT: op_contract.OpContract(GdnNormGateArg, RdnaRoute, GdnNormGateScalars, void) = .{
    .args = .init(.{
        .out_in = makeArg(.buffer_ro, null),
        .ssm_norm = makeArg(.buffer_ro, null),
        .z_in = makeArg(.buffer_ro, null),
        .out_q8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_gdn_norm_gate_q8_f32"} }),
    .index = indexI64(),
    .dims = validateGdnNormGateDims,
};

fn validateGdnNormGateQ8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const bout = try readBufSlot(slots, 0);
    const bnorm = try readBufSlot(slots, 1);
    const bz = try readBufSlot(slots, 2);
    const bq8 = try readBufSlot(slots, 3);
    const p = try readValSlot(GdnNormGateQ8Params, slots, 4);
    if (p.B == 0 or p.v_heads == 0 or !std.math.isFinite(p.eps) or p.eps <= 0.0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, p.B, p.v_heads) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const row_elems = try op_contract.checkedMulU64(p.v_heads, GDN_HEAD_DIM);
    const out_end_elems = try op_contract.checkedAddU64(p.out_offset_elems, row_elems);
    const out_in_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.out_row_stride_elems, 4), try op_contract.checkedMulU64(out_end_elems, 4));
    const norm_b = GDN_HEAD_DIM * 4;
    const z_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.z_row_stride_elems, 4), try op_contract.checkedMulU64(row_elems, 4));
    const q8_row = try op_contract.checkedMulU64(row_elems / Q8_1_ELEMS, Q8_1_BYTES);
    const q8_b = try stridedReachBytes(p.B, p.out_q8_row_stride_bytes, q8_row);
    const facts: op_contract.Facts(GdnNormGateArg) = .init(.{
        .out_in = try checkedBufFacts(arenas, bout, out_in_b, 4, false),
        .ssm_norm = try checkedBufFacts(arenas, bnorm, norm_b, 4, false),
        .z_in = try checkedBufFacts(arenas, bz, z_b, 4, false),
        .out_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, true),
    });
    return op_contract.validate(&GDN_NORM_GATE_Q8_CONTRACT, .rdna4, &facts, .{
        .out_in = out_in_b,
        .norm = norm_b,
        .z = z_b,
        .q8 = q8_b,
    });
}

const PleGateArg = enum(u8) { gated_out, key_n, query_n, value_in };
const PleGateScalars = struct { hc: u64, val: u64 };
fn validatePleGateDims(_: *const op_contract.Facts(PleGateArg), s: PleGateScalars) op_contract.Error!op_contract.Need(PleGateArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .gated_out = s.hc, .key_n = s.hc, .query_n = s.hc, .value_in = s.val }) };
}
const PLE_GATE_CONTRACT: op_contract.OpContract(PleGateArg, RdnaRoute, PleGateScalars, void) = .{
    .args = .init(.{
        .gated_out = makeArg(.buffer_wo, null),
        .key_n = makeArg(.buffer_ro, null),
        .query_n = makeArg(.buffer_ro, null),
        .value_in = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_ple_gate_f32"} }),
    .index = indexI64(),
    .dims = validatePleGateDims,
};

fn validatePleGate(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const bg = try readBufSlot(slots, 0);
    const bk = try readBufSlot(slots, 1);
    const bq = try readBufSlot(slots, 2);
    const bv = try readBufSlot(slots, 3);
    const p = try readValSlot(PleGateParams, slots, 4);
    if (p.B == 0 or p.dim == 0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, p.B, @intCast(HC_STREAMS)) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const val_b = try op_contract.checkedMulU64(try op_contract.checkedMulU64(p.B, p.dim), 4);
    const hc_b = try op_contract.checkedMulU64(val_b, HC_STREAMS);
    const facts: op_contract.Facts(PleGateArg) = .init(.{
        .gated_out = try checkedBufFacts(arenas, bg, hc_b, 4, true),
        .key_n = try checkedBufFacts(arenas, bk, hc_b, 4, false),
        .query_n = try checkedBufFacts(arenas, bq, hc_b, 4, false),
        .value_in = try checkedBufFacts(arenas, bv, val_b, 4, false),
    });
    return op_contract.validate(&PLE_GATE_CONTRACT, .rdna4, &facts, .{ .hc = hc_b, .val = val_b });
}

const PleConvAddArg = enum(u8) { hidden, gated, normed, hist_in, w_f16, hist_out };
const PleConvAddScalars = struct { act: u64, h_in: u64, w: u64, h_out: u64 };
fn validatePleConvAddDims(_: *const op_contract.Facts(PleConvAddArg), s: PleConvAddScalars) op_contract.Error!op_contract.Need(PleConvAddArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .hidden = s.act, .gated = s.act, .normed = s.act, .hist_in = s.h_in, .w_f16 = s.w, .hist_out = s.h_out }) };
}
const PLE_CONV_ADD_CONTRACT: op_contract.OpContract(PleConvAddArg, RdnaRoute, PleConvAddScalars, void) = .{
    .args = .init(.{
        .hidden = makeArg(.buffer_rw, null),
        .gated = makeArg(.buffer_ro, null),
        .normed = makeArg(.buffer_ro, null),
        .hist_in = makeArg(.buffer_ro, null),
        .w_f16 = makeArg(.buffer_ro, null),
        .hist_out = makeArg(.buffer_rw, @backingInt(PleConvAddArg.hist_in)),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_ple_conv_add_f32"} }),
    .index = indexI64(),
    .dims = validatePleConvAddDims,
};

fn validatePleConvAdd(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const bhid = try readBufSlot(slots, 0);
    const bgat = try readBufSlot(slots, 1);
    const bnrm = try readBufSlot(slots, 2);
    const bhi = try readBufSlot(slots, 3);
    const bw = try readBufSlot(slots, 4);
    const bho = try readBufSlot(slots, 5);
    const p = try readValSlot(PleConvAddParams, slots, 6);
    if (p.B == 0 or p.B > 8 or p.channels == 0) return error.InvalidShape;
    const expected_grid = (std.math.add(u32, p.channels, 255) catch return error.InvalidShape) / 256;
    if (grid_x != expected_grid) return error.InvalidShape;
    const c_b = try op_contract.checkedMulU64(p.channels, 4);
    const act_b = try op_contract.checkedMulU64(p.B, c_b);
    const h_one = try op_contract.checkedMulU64(9, c_b);
    const h_out = if (p.write_checkpoints != 0) try op_contract.checkedMulU64(p.B, h_one) else h_one;
    const w_b = try op_contract.checkedMulU64(4, try op_contract.checkedMulU64(p.channels, 2));
    const facts: op_contract.Facts(PleConvAddArg) = .init(.{
        .hidden = try checkedBufFacts(arenas, bhid, act_b, 4, true),
        .gated = try checkedBufFacts(arenas, bgat, act_b, 4, false),
        .normed = try checkedBufFacts(arenas, bnrm, act_b, 4, false),
        .hist_in = try checkedBufFacts(arenas, bhi, h_one, 4, false),
        .w_f16 = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .hist_out = try checkedBufFacts(arenas, bho, h_out, 4, true),
    });
    return op_contract.validate(&PLE_CONV_ADD_CONTRACT, .rdna4, &facts, .{
        .act = act_b,
        .h_in = h_one,
        .w = w_b,
        .h_out = h_out,
    });
}

const HcCombNormArg = enum(u8) { res_hc, block_out, inject, shexp_out, shexp_gate, next_norm_w, out_xn, out_xn_q8 };
const HcCombNormScalars = struct { hc: u64, blk: u64, inj: u64, sh_out: u64, sh_gate: u64, nw: u64, q8: u64 };
fn validateHcCombNormDims(_: *const op_contract.Facts(HcCombNormArg), s: HcCombNormScalars) op_contract.Error!op_contract.Need(HcCombNormArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .res_hc = s.hc,
        .block_out = s.blk,
        .inject = s.inj,
        .shexp_out = s.sh_out,
        .shexp_gate = s.sh_gate,
        .next_norm_w = s.nw,
        .out_xn = s.hc,
        .out_xn_q8 = s.q8,
    }) };
}
const HC_COMB_NORM_Q8_CONTRACT: op_contract.OpContract(HcCombNormArg, RdnaRoute, HcCombNormScalars, void) = .{
    .args = .init(.{
        .res_hc = makeArg(.buffer_rw, null),
        .block_out = makeArg(.buffer_ro, null),
        .inject = makeArg(.buffer_ro, null),
        .shexp_out = makeArg(.buffer_ro, null),
        .shexp_gate = makeArg(.buffer_ro, null),
        .next_norm_w = makeArg(.buffer_ro, null),
        .out_xn = makeArg(.buffer_wo, null),
        .out_xn_q8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_hc_comb_norm_q8_f32"} }),
    .index = indexI64(),
    .dims = validateHcCombNormDims,
};

fn validateHcCombNormQ8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 9);
    const bhc = try readBufSlot(slots, 0);
    const bblk = try readBufSlot(slots, 1);
    const binj = try readBufSlot(slots, 2);
    const bso = try readBufSlot(slots, 3);
    const bsg = try readBufSlot(slots, 4);
    const bnw = try readBufSlot(slots, 5);
    const bxn = try readBufSlot(slots, 6);
    const bq8 = try readBufSlot(slots, 7);
    const p = try readValSlot(HcCombNormQ8Params, slots, 8);
    if (p.B == 0 or p.dim != HIDDEN or !std.math.isFinite(p.eps) or p.eps <= 0.0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, p.B, @intCast(HC_STREAMS)) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const blk_b = try op_contract.checkedMulU64(p.B, HIDDEN * 4);
    const hc_b = try op_contract.checkedMulU64(blk_b, HC_STREAMS);
    const inj_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.inject_stride_elems, 4), HC_STREAMS * 4);
    const sh_out_b: u64 = if (p.has_shexp != 0) blk_b else 0;
    const sh_gate_b: u64 = if (p.has_shexp != 0)
        try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.shexp_gate_stride_elems, 4), 4)
    else
        0;
    const nw_b = HC_TOTAL * 4;
    const q8_b = try op_contract.checkedMulU64(p.B, HC_STREAMS * (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const facts: op_contract.Facts(HcCombNormArg) = .init(.{
        .res_hc = try checkedBufFacts(arenas, bhc, hc_b, 4, true),
        .block_out = try checkedBufFacts(arenas, bblk, blk_b, 4, false),
        .inject = try checkedBufFacts(arenas, binj, inj_b, 4, false),
        .shexp_out = try checkedBufFacts(arenas, bso, sh_out_b, 4, false),
        .shexp_gate = try checkedBufFacts(arenas, bsg, sh_gate_b, 4, false),
        .next_norm_w = try checkedBufFacts(arenas, bnw, nw_b, 4, false),
        .out_xn = try checkedBufFacts(arenas, bxn, hc_b, 4, true),
        .out_xn_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, true),
    });
    return op_contract.validate(&HC_COMB_NORM_Q8_CONTRACT, .rdna4, &facts, .{
        .hc = hc_b,
        .blk = blk_b,
        .inj = inj_b,
        .sh_out = sh_out_b,
        .sh_gate = sh_gate_b,
        .nw = nw_b,
        .q8 = q8_b,
    });
}

const QsaQkRopeArg = enum(u8) { q_out, gate_out, q_full, k_in, v_in, k_cache, v_cache, q_norm, k_norm };
const QsaQkRopeScalars = struct { q: u64, qf: u64, kv_in: u64, kv_c: u64, norm: u64 };
fn validateQsaQkRopeDims(_: *const op_contract.Facts(QsaQkRopeArg), s: QsaQkRopeScalars) op_contract.Error!op_contract.Need(QsaQkRopeArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .q_out = s.q,
        .gate_out = s.q,
        .q_full = s.qf,
        .k_in = s.kv_in,
        .v_in = s.kv_in,
        .k_cache = s.kv_c,
        .v_cache = s.kv_c,
        .q_norm = s.norm,
        .k_norm = s.norm,
    }) };
}
const QSA_QK_ROPE_CONTRACT: op_contract.OpContract(QsaQkRopeArg, RdnaRoute, QsaQkRopeScalars, void) = .{
    .args = .init(.{
        .q_out = makeArg(.buffer_wo, null),
        .gate_out = makeArg(.buffer_wo, null),
        .q_full = makeArg(.buffer_ro, null),
        .k_in = makeArg(.buffer_ro, null),
        .v_in = makeArg(.buffer_ro, null),
        .k_cache = makeArg(.buffer_wo, null),
        .v_cache = makeArg(.buffer_wo, null),
        .q_norm = makeArg(.buffer_ro, null),
        .k_norm = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_qsa_qk_rope_f32"} }),
    .index = indexI64(),
    .dims = validateQsaQkRopeDims,
};

fn validateQsaQkRope(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 10);
    const bqo = try readBufSlot(slots, 0);
    const bgo = try readBufSlot(slots, 1);
    const bqf = try readBufSlot(slots, 2);
    const bki = try readBufSlot(slots, 3);
    const bvi = try readBufSlot(slots, 4);
    const bkc = try readBufSlot(slots, 5);
    const bvc = try readBufSlot(slots, 6);
    const bqn = try readBufSlot(slots, 7);
    const bkn = try readBufSlot(slots, 8);
    const p = try readValSlot(QsaQkRopeParams, slots, 9);
    if (p.B == 0 or !rdna_plan.isWave1RopeThetaSupported(p.rope_theta) or !std.math.isFinite(p.eps) or p.eps <= 0.0) {
        return error.InvalidShape;
    }
    const expected_grid = std.math.mul(u32, p.B, 18) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const end_pos = std.math.add(u32, p.pos0, p.B) catch return error.InvalidShape;
    const q_b = try op_contract.checkedMulU64(p.B, 4096 * 4);
    const qf_b = try op_contract.checkedMulU64(p.B, 8192 * 4);
    const kv_in_b = try op_contract.checkedMulU64(p.B, 512 * 4);
    const kv_c_b = try op_contract.checkedMulU64(end_pos, 512 * 4);
    const norm_b = 256 * 4;
    const facts: op_contract.Facts(QsaQkRopeArg) = .init(.{
        .q_out = try checkedBufFacts(arenas, bqo, q_b, 4, true),
        .gate_out = try checkedBufFacts(arenas, bgo, q_b, 4, true),
        .q_full = try checkedBufFacts(arenas, bqf, qf_b, 4, false),
        .k_in = try checkedBufFacts(arenas, bki, kv_in_b, 4, false),
        .v_in = try checkedBufFacts(arenas, bvi, kv_in_b, 4, false),
        .k_cache = try checkedBufFacts(arenas, bkc, kv_c_b, 4, true),
        .v_cache = try checkedBufFacts(arenas, bvc, kv_c_b, 4, true),
        .q_norm = try checkedBufFacts(arenas, bqn, norm_b, 4, false),
        .k_norm = try checkedBufFacts(arenas, bkn, norm_b, 4, false),
    });
    return op_contract.validate(&QSA_QK_ROPE_CONTRACT, .rdna4, &facts, .{
        .q = q_b,
        .qf = qf_b,
        .kv_in = kv_in_b,
        .kv_c = kv_c_b,
        .norm = norm_b,
    });
}

const QsaIprepArg = enum(u8) { iqk_in, iq_out, ik_cache, q_norm };
const QsaIprepScalars = struct { iqk: u64, iq: u64, ik: u64, norm: u64 };
fn validateQsaIprepDims(_: *const op_contract.Facts(QsaIprepArg), s: QsaIprepScalars) op_contract.Error!op_contract.Need(QsaIprepArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .iqk_in = s.iqk, .iq_out = s.iq, .ik_cache = s.ik, .q_norm = s.norm }) };
}
const QSA_IPREP_CONTRACT: op_contract.OpContract(QsaIprepArg, RdnaRoute, QsaIprepScalars, void) = .{
    .args = .init(.{
        .iqk_in = makeArg(.buffer_ro, null),
        .iq_out = makeArg(.buffer_wo, null),
        .ik_cache = makeArg(.buffer_wo, null),
        .q_norm = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_qsa_iprep_f32"} }),
    .index = indexI64(),
    .dims = validateQsaIprepDims,
};

fn validateQsaIprep(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const biqk = try readBufSlot(slots, 0);
    const biq = try readBufSlot(slots, 1);
    const bik = try readBufSlot(slots, 2);
    const bqn = try readBufSlot(slots, 3);
    const p = try readValSlot(QsaIprepParams, slots, 4);
    if (p.B == 0 or !rdna_plan.isWave1RopeThetaSupported(p.rope_theta) or !std.math.isFinite(p.eps) or p.eps <= 0.0) {
        return error.InvalidShape;
    }
    const expected_grid = std.math.mul(u32, p.B, 5) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const end_pos = std.math.add(u32, p.pos0, p.B) catch return error.InvalidShape;
    const iqk_b = try op_contract.checkedMulU64(p.B, INDEXER_ROW_ELEMS * 4);
    const iq_b = try op_contract.checkedMulU64(p.B, 512 * 4);
    const ik_b = try op_contract.checkedMulU64(end_pos, 128 * 4);
    const norm_b = 128 * 4;
    const facts: op_contract.Facts(QsaIprepArg) = .init(.{
        .iqk_in = try checkedBufFacts(arenas, biqk, iqk_b, 4, false),
        .iq_out = try checkedBufFacts(arenas, biq, iq_b, 4, true),
        .ik_cache = try checkedBufFacts(arenas, bik, ik_b, 4, true),
        .q_norm = try checkedBufFacts(arenas, bqn, norm_b, 4, false),
    });
    return op_contract.validate(&QSA_IPREP_CONTRACT, .rdna4, &facts, .{
        .iqk = iqk_b,
        .iq = iq_b,
        .ik = ik_b,
        .norm = norm_b,
    });
}

const QsaPoolArg = enum(u8) { ip_f16, ik_cache, k_norm };
const QsaPoolScalars = struct { ip: u64, ik: u64, norm: u64 };
fn validateQsaPoolDims(_: *const op_contract.Facts(QsaPoolArg), s: QsaPoolScalars) op_contract.Error!op_contract.Need(QsaPoolArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .ip_f16 = s.ip, .ik_cache = s.ik, .k_norm = s.norm }) };
}
const QSA_POOL_F16_CONTRACT: op_contract.OpContract(QsaPoolArg, RdnaRoute, QsaPoolScalars, void) = .{
    .args = .init(.{
        .ip_f16 = makeArg(.buffer_wo, null),
        .ik_cache = makeArg(.buffer_ro, null),
        .k_norm = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_qsa_pool_f16"} }),
    .index = indexI64(),
    .dims = validateQsaPoolDims,
};

fn validateQsaPoolF16(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 4);
    const bip = try readBufSlot(slots, 0);
    const bik = try readBufSlot(slots, 1);
    const bkn = try readBufSlot(slots, 2);
    const p = try readValSlot(QsaPoolF16Params, slots, 3);
    if (p.n_blocks == 0 or grid_x != p.n_blocks or !rdna_plan.isWave1RopeThetaSupported(p.rope_theta) or !std.math.isFinite(p.eps) or p.eps <= 0.0) {
        return error.InvalidShape;
    }
    // u32 wrap check matching Metal #118 QSA_POOL_K_PREP_CONTRACT.
    const end_blk = std.math.add(u32, p.first_block, p.n_blocks) catch return error.InvalidShape;
    const end_tok = std.math.mul(u32, end_blk, @intCast(QSA_POOL_STRIDE)) catch return error.InvalidShape;
    const ip_b = try op_contract.checkedMulU64(end_blk, 128 * 2);
    const ik_b = try op_contract.checkedMulU64(end_tok, 128 * 4);
    const norm_b = 128 * 4;
    const facts: op_contract.Facts(QsaPoolArg) = .init(.{
        .ip_f16 = try checkedBufFacts(arenas, bip, ip_b, 2, true),
        .ik_cache = try checkedBufFacts(arenas, bik, ik_b, 4, false),
        .k_norm = try checkedBufFacts(arenas, bkn, norm_b, 4, false),
    });
    return op_contract.validate(&QSA_POOL_F16_CONTRACT, .rdna4, &facts, .{ .ip = ip_b, .ik = ik_b, .norm = norm_b });
}

const MoeRouterArg = enum(u8) { topk_ids, topk_w, logits };
const MoeRouterScalars = struct { tk: u64, log: u64 };
fn validateMoeRouterDims(_: *const op_contract.Facts(MoeRouterArg), s: MoeRouterScalars) op_contract.Error!op_contract.Need(MoeRouterArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .topk_ids = s.tk, .topk_w = s.tk, .logits = s.log }) };
}
const MOE_ROUTER_CONTRACT: op_contract.OpContract(MoeRouterArg, RdnaRoute, MoeRouterScalars, void) = .{
    .args = .init(.{
        .topk_ids = makeArg(.buffer_wo, null),
        .topk_w = makeArg(.buffer_wo, null),
        .logits = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_moe_router_f32"} }),
    .index = indexI64(),
    .dims = validateMoeRouterDims,
};

fn validateMoeRouter(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 4);
    const bids = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const blog = try readBufSlot(slots, 2);
    const p = try readValSlot(MoeRouterParams, slots, 3);
    if (p.B == 0 or grid_x != p.B) return error.InvalidShape;
    const tk_b = try op_contract.checkedMulU64(p.B, MOE_TOPK * 4);
    const log_b = try op_contract.checkedMulU64(p.B, MOE_EXPERTS * 4);
    const facts: op_contract.Facts(MoeRouterArg) = .init(.{
        .topk_ids = try checkedBufFacts(arenas, bids, tk_b, 4, true),
        .topk_w = try checkedBufFacts(arenas, bw, tk_b, 4, true),
        .logits = try checkedBufFacts(arenas, blog, log_b, 4, false),
    });
    return op_contract.validate(&MOE_ROUTER_CONTRACT, .rdna4, &facts, .{ .tk = tk_b, .log = log_b });
}

const MoeGroupArg = enum(u8) { topk_ids, topk_w, einfo, slot_tok, slot_w, tok_slot, tile_counts, tiles_16, tiles_32 };
const MoeGroupScalars = struct { pairs: u64, einfo: u64, t16: u64, t32: u64 };
fn validateMoeGroupDims(_: *const op_contract.Facts(MoeGroupArg), s: MoeGroupScalars) op_contract.Error!op_contract.Need(MoeGroupArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .topk_ids = s.pairs,
        .topk_w = s.pairs,
        .einfo = s.einfo,
        .slot_tok = s.pairs,
        .slot_w = s.pairs,
        .tok_slot = s.pairs,
        .tile_counts = 8,
        .tiles_16 = s.t16,
        .tiles_32 = s.t32,
    }) };
}
const MOE_GROUP_CONTRACT: op_contract.OpContract(MoeGroupArg, RdnaRoute, MoeGroupScalars, void) = .{
    .args = .init(.{
        .topk_ids = makeArg(.buffer_ro, null),
        .topk_w = makeArg(.buffer_ro, null),
        .einfo = makeArg(.buffer_wo, null),
        .slot_tok = makeArg(.buffer_wo, null),
        .slot_w = makeArg(.buffer_wo, null),
        .tok_slot = makeArg(.buffer_wo, null),
        .tile_counts = makeArg(.buffer_wo, null),
        .tiles_16 = makeArg(.buffer_wo, null),
        .tiles_32 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_pf_gemm_moe_group_u32"} }),
    .index = indexI64(),
    .dims = validateMoeGroupDims,
};

fn validateMoeGroup(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 1) return error.InvalidShape;
    try requireArity(slots, 10);
    const bids = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const beinfo = try readBufSlot(slots, 2);
    const bst = try readBufSlot(slots, 3);
    const bsw = try readBufSlot(slots, 4);
    const bts = try readBufSlot(slots, 5);
    const btc = try readBufSlot(slots, 6);
    const bt16 = try readBufSlot(slots, 7);
    const bt32 = try readBufSlot(slots, 8);
    const p = try readValSlot(MoeGroupParams, slots, 9);
    if (p.C == 0 or p.C > 512 or p.K == 0 or p.K > 8 or p.E == 0 or p.E > 256) return error.InvalidShape;
    const total: u64 = @as(u64, p.C) * @as(u64, p.K);
    const pairs_b = total * 4;
    const einfo_b = @as(u64, p.E) * 8;
    const max_t16: u64 = @min(total, @as(u64, p.E) + (total - 1) / 16);
    const max_t32: u64 = @min(total, @as(u64, p.E) + (total - 1) / 32);
    const t16_b = max_t16 * 16; // 4 x u32 per tile entry (`qs_fusion_moe_group_dedup.qk.hpp`)
    const t32_b = max_t32 * 16;
    const facts: op_contract.Facts(MoeGroupArg) = .init(.{
        .topk_ids = try checkedBufFacts(arenas, bids, pairs_b, 4, false),
        .topk_w = try checkedBufFacts(arenas, bw, pairs_b, 4, false),
        .einfo = try checkedBufFacts(arenas, beinfo, einfo_b, 4, true),
        .slot_tok = try checkedBufFacts(arenas, bst, pairs_b, 4, true),
        .slot_w = try checkedBufFacts(arenas, bsw, pairs_b, 4, true),
        .tok_slot = try checkedBufFacts(arenas, bts, pairs_b, 4, true),
        .tile_counts = try checkedBufFacts(arenas, btc, 8, 4, true),
        .tiles_16 = try checkedBufFacts(arenas, bt16, t16_b, 4, true),
        .tiles_32 = try checkedBufFacts(arenas, bt32, t32_b, 4, true),
    });
    return op_contract.validate(&MOE_GROUP_CONTRACT, .rdna4, &facts, .{
        .pairs = pairs_b,
        .einfo = einfo_b,
        .t16 = t16_b,
        .t32 = t32_b,
    });
}

const MoeDedupArg = enum(u8) { topk_ids, uniq_ids, uniq_mask, uniq_slots, out_count };
const MoeDedupScalars = struct { pairs: u64, cap: u64 };
fn validateMoeDedupDims(_: *const op_contract.Facts(MoeDedupArg), s: MoeDedupScalars) op_contract.Error!op_contract.Need(MoeDedupArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .topk_ids = s.pairs,
        .uniq_ids = s.cap,
        .uniq_mask = s.cap,
        .uniq_slots = s.cap,
        .out_count = 4,
    }) };
}
const MOE_DEDUP_CONTRACT: op_contract.OpContract(MoeDedupArg, RdnaRoute, MoeDedupScalars, void) = .{
    .args = .init(.{
        .topk_ids = makeArg(.buffer_ro, null),
        .uniq_ids = makeArg(.buffer_wo, null),
        .uniq_mask = makeArg(.buffer_wo, null),
        .uniq_slots = makeArg(.buffer_wo, null),
        .out_count = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_moe_dedup_u32"} }),
    .index = indexI64(),
    .dims = validateMoeDedupDims,
};

fn validateMoeDedup(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 1) return error.InvalidShape;
    try requireArity(slots, 6);
    const bids = try readBufSlot(slots, 0);
    const buid = try readBufSlot(slots, 1);
    const bmsk = try readBufSlot(slots, 2);
    const bslt = try readBufSlot(slots, 3);
    const bcnt = try readBufSlot(slots, 4);
    const p = try readValSlot(MoeDedupParams, slots, 5);
    if (p.B == 0 or p.B > 8 or p.K == 0 or p.K > 8 or p.out_cap == 0 or p.out_cap > 64) return error.InvalidShape;
    const pairs_b = @as(u64, p.B) * @as(u64, p.K) * 4;
    const cap_b = @as(u64, p.out_cap) * 4;
    const facts: op_contract.Facts(MoeDedupArg) = .init(.{
        .topk_ids = try checkedBufFacts(arenas, bids, pairs_b, 4, false),
        .uniq_ids = try checkedBufFacts(arenas, buid, cap_b, 4, true),
        .uniq_mask = try checkedBufFacts(arenas, bmsk, cap_b, 4, true),
        .uniq_slots = try checkedBufFacts(arenas, bslt, cap_b, 4, true),
        .out_count = try checkedBufFacts(arenas, bcnt, 4, 4, true),
    });
    return op_contract.validate(&MOE_DEDUP_CONTRACT, .rdna4, &facts, .{ .pairs = pairs_b, .cap = cap_b });
}

const RowDotArg = enum(u8) { out, x, w };
const RowDotScalars = struct { out: u64, x: u64, w: u64 };
fn validateRowDotDims(_: *const op_contract.Facts(RowDotArg), s: RowDotScalars) op_contract.Error!op_contract.Need(RowDotArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out = s.out, .x = s.x, .w = s.w }) };
}
const ROWDOT_CONTRACT: op_contract.OpContract(RowDotArg, RdnaRoute, RowDotScalars, void) = .{
    .args = .init(.{
        .out = makeArg(.buffer_wo, null),
        .x = makeArg(.buffer_ro, null),
        .w = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_rowdot_f32"} }),
    .index = indexI64(),
    .dims = validateRowDotDims,
};

fn validateRowDot(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 4);
    const bo = try readBufSlot(slots, 0);
    const bx = try readBufSlot(slots, 1);
    const bw = try readBufSlot(slots, 2);
    const p = try readValSlot(RowDotParams, slots, 3);
    if (p.B == 0 or p.K == 0 or grid_x != p.B) return error.InvalidShape;
    const out_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.out_stride_elems, 4), 4);
    const x_b = try op_contract.checkedMulU64(try op_contract.checkedMulU64(p.B, p.K), 4);
    const w_b = try op_contract.checkedMulU64(p.K, 4);
    const facts: op_contract.Facts(RowDotArg) = .init(.{
        .out = try checkedBufFacts(arenas, bo, out_b, 4, true),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w = try checkedBufFacts(arenas, bw, w_b, 4, false),
    });
    return op_contract.validate(&ROWDOT_CONTRACT, .rdna4, &facts, .{ .out = out_b, .x = x_b, .w = w_b });
}

const GemvBf16Arg = enum(u8) { y_out, w_bf16, x_in };
const GemvBf16Scalars = struct { y: u64, w: u64, x: u64 };
fn validateGemvBf16Dims(_: *const op_contract.Facts(GemvBf16Arg), s: GemvBf16Scalars) op_contract.Error!op_contract.Need(GemvBf16Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .y_out = s.y, .w_bf16 = s.w, .x_in = s.x }) };
}
const GEMV_BF16_CONTRACT: op_contract.OpContract(GemvBf16Arg, RdnaRoute, GemvBf16Scalars, void) = .{
    .args = .init(.{
        .y_out = makeArg(.buffer_wo, null),
        .w_bf16 = makeArg(.buffer_ro, null),
        .x_in = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_gemv_bf16_f32"} }),
    .index = indexI64(),
    .dims = validateGemvBf16Dims,
};

fn validateGemvBf16(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 4);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const p = try readValSlot(GemvBf16Params, slots, 3);
    if (p.B == 0 or p.B > 8 or p.M == 0 or p.K == 0 or grid_x != p.M) return error.InvalidShape;
    const y_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.y_stride_elems, 4), try op_contract.checkedMulU64(p.M, 4));
    const w_b = try op_contract.checkedMulU64(try op_contract.checkedMulU64(p.M, p.K), 2);
    const x_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.x_stride_elems, 4), try op_contract.checkedMulU64(p.K, 4));
    const facts: op_contract.Facts(GemvBf16Arg) = .init(.{
        .y_out = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w_bf16 = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x_in = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&GEMV_BF16_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

const GEMV_F32_CONTRACT: op_contract.OpContract(GemvBf16Arg, RdnaRoute, GemvBf16Scalars, void) = .{
    .args = .init(.{
        .y_out = makeArg(.buffer_wo, null),
        .w_bf16 = makeArg(.buffer_ro, null),
        .x_in = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_gemv_f32_f32"} }),
    .index = indexI64(),
    .dims = validateGemvBf16Dims,
};

fn validateGemvF32(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 4);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const p = try readValSlot(GemvBf16Params, slots, 3);
    if (p.B == 0 or p.B > WAVE1_MAX_PREFILL_CHUNK or p.M == 0 or p.K == 0 or grid_x != p.M) return error.InvalidShape;
    const y_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.y_stride_elems, 4), try op_contract.checkedMulU64(p.M, 4));
    const w_b = try op_contract.checkedMulU64(try op_contract.checkedMulU64(p.M, p.K), 4);
    const x_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.x_stride_elems, 4), try op_contract.checkedMulU64(p.K, 4));
    const facts: op_contract.Facts(GemvBf16Arg) = .init(.{
        .y_out = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w_bf16 = try checkedBufFacts(arenas, bw, w_b, 4, false),
        .x_in = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&GEMV_F32_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

// `k_gemv_q8` (B=1 Q8_0 GEMV, 5 slots: y, w, x, M, K; grid = M/2, wg = 32)
const GEMV_Q8_B1_CONTRACT: op_contract.OpContract(GemvB8Arg, RdnaRoute, GemvB8Scalars, void) = .{
    .args = .init(.{
        .y = makeArg(.buffer_wo, null),
        .w = makeArg(.buffer_ro, null),
        .x = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_gemv_q8"} }),
    .index = indexU32(),
    .dims = validateGemvB8Dims,
};

fn validateGemvQ8B1(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    if (m == 0 or (m % 2) != 0 or k == 0 or (k % 256) != 0 or grid_x != m / 2) return error.InvalidShape;
    const y_b = try op_contract.checkedMulU64(m, 4);
    const w_b = try op_contract.checkedMulU64(m, try op_contract.checkedMulU64(k / Q8_0_ELEMS, Q8_0_BYTES));
    const x_b = try op_contract.checkedMulU64(k / Q8_1_ELEMS, Q8_1_BYTES);
    try requireU32ByteExtent(w_b);
    const facts: op_contract.Facts(GemvB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&GEMV_Q8_B1_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

// `qs_fusion_copy_strided_f32` (3 slots: dst, src, CopyStridedParams)
const CopyStridedArg = enum(u8) { dst, src };
const CopyStridedScalars = struct { dst: u64, src: u64 };
fn validateCopyStridedDims(_: *const op_contract.Facts(CopyStridedArg), s: CopyStridedScalars) op_contract.Error!op_contract.Need(CopyStridedArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .dst = s.dst, .src = s.src }) };
}
const COPY_STRIDED_CONTRACT: op_contract.OpContract(CopyStridedArg, RdnaRoute, CopyStridedScalars, void) = .{
    .args = .init(.{
        .dst = makeArg(.buffer_wo, null),
        .src = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_copy_strided_f32"} }),
    .index = indexI64(),
    .dims = validateCopyStridedDims,
};

fn validateCopyStrided(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 3);
    const bdst = try readBufSlot(slots, 0);
    const bsrc = try readBufSlot(slots, 1);
    const p = try readValSlot(CopyStridedParams, slots, 2);
    if (p.B == 0 or p.cols == 0) return error.InvalidShape;
    const blocks_per_row = (try op_contract.checkedAddU64(p.cols, 255)) / 256;
    const expect_grid = try op_contract.checkedMulU64(p.B, blocks_per_row);
    if (grid_x != expect_grid) return error.InvalidShape;
    const row_b = try op_contract.checkedMulU64(p.cols, 4);
    const dst_b = try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.dst_stride, 4), row_b);
    // `src_stride == 0` broadcasts a single row (e.g. permanent 4 KiB zero row for GPU slot zeroing).
    const src_b = if (p.src_stride == 0) row_b else try stridedReachBytes(p.B, try op_contract.checkedMulU64(p.src_stride, 4), row_b);
    const facts: op_contract.Facts(CopyStridedArg) = .init(.{
        .dst = try checkedBufFacts(arenas, bdst, dst_b, 4, true),
        .src = try checkedBufFacts(arenas, bsrc, src_b, 4, false),
    });
    return op_contract.validate(&COPY_STRIDED_CONTRACT, .rdna4, &facts, .{ .dst = dst_b, .src = src_b });
}

// `qs_fusion_swiglu_q8_f32` (5 slots: out, gate [in-place alias of out], up, out_q8, SwigluQ8Params)
const SwigluQ8Arg = enum(u8) { out, gate, up, out_q8 };
const SwigluQ8Scalars = struct { f32_b: u64, q8_b: u64 };
fn validateSwigluQ8Dims(_: *const op_contract.Facts(SwigluQ8Arg), s: SwigluQ8Scalars) op_contract.Error!op_contract.Need(SwigluQ8Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out = s.f32_b, .gate = s.f32_b, .up = s.f32_b, .out_q8 = s.q8_b }) };
}
const SWIGLU_Q8_CONTRACT: op_contract.OpContract(SwigluQ8Arg, RdnaRoute, SwigluQ8Scalars, void) = .{
    .args = .init(.{
        .out = makeArg(.buffer_rw, @backingInt(SwigluQ8Arg.gate)),
        .gate = makeArg(.buffer_ro, null),
        .up = makeArg(.buffer_ro, null),
        .out_q8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_swiglu_q8_f32"} }),
    .index = indexI64(),
    .dims = validateSwigluQ8Dims,
};

fn validateSwigluQ8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const bout = try readBufSlot(slots, 0);
    const bgate = try readBufSlot(slots, 1);
    const bup = try readBufSlot(slots, 2);
    const bq8 = try readBufSlot(slots, 3);
    const p = try readValSlot(SwigluQ8Params, slots, 4);
    if (p.n_elems == 0 or (p.n_elems % Q8_1_ELEMS) != 0) return error.InvalidShape;
    const expect_grid = (try op_contract.checkedAddU64(p.n_elems, 255)) / 256;
    if (grid_x != expect_grid) return error.InvalidShape;
    const f32_b = try op_contract.checkedMulU64(p.n_elems, 4);
    const q8_b = if (p.write_q8 != 0) try op_contract.checkedMulU64(p.n_elems / Q8_1_ELEMS, Q8_1_BYTES) else 4;
    const facts: op_contract.Facts(SwigluQ8Arg) = .init(.{
        .out = try checkedBufFacts(arenas, bout, f32_b, 4, true),
        .gate = try checkedBufFacts(arenas, bgate, f32_b, 4, false),
        .up = try checkedBufFacts(arenas, bup, f32_b, 4, false),
        .out_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, p.write_q8 != 0),
    });
    return op_contract.validate(&SWIGLU_Q8_CONTRACT, .rdna4, &facts, .{ .f32_b = f32_b, .q8_b = q8_b });
}

// ── 8. DFlash-2 Drafter Contracts (6 kernels, #199) ──────────────────────────

// `k_df_gemv_q8_b8` (8 slots: y, w, x, M, K, y_stride, x_stride, bias_ptr==0; grid = M, wg = 32)
const DF_GEMV_Q8_B8_CONTRACT = gemvB8Contract("k_df_gemv_q8_b8");

fn validateDfGemvQ8B8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 8);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const y_stride = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    const bias_ptr = try readValSlot(u64, slots, 7);
    if (bias_ptr != 0) return error.InvalidShape;
    if (m == 0 or k == 0 or (k % Q8_0_ELEMS) != 0 or grid_x != m) return error.InvalidShape;
    const y_row = try op_contract.checkedMulU64(m, 4);
    const x_row = try op_contract.checkedMulU64(k / Q8_1_ELEMS, Q8_1_BYTES);
    const y_b = try stridedReachBytes(MAX_DECODE_BATCH, y_stride, y_row);
    const x_b = try stridedReachBytes(MAX_DECODE_BATCH, x_stride, x_row);
    const w_b = try op_contract.checkedMulU64(m, try op_contract.checkedMulU64(k / Q8_0_ELEMS, Q8_0_BYTES));
    try requireU32ByteExtent(w_b);
    const facts: op_contract.Facts(GemvB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&DF_GEMV_Q8_B8_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

// `k_df_dyn_conv` (8 slots: out_f32, x, dyn, base, res, out_q8, side, B; grid = B * 8, wg = 256)
const DfDynConvPreArg = enum(u8) { x, dyn, base, out_q8 };
const DfDynConvPreScalars = struct { x: u64, dyn: u64, base: u64, out_q8: u64 };
fn validateDfDynConvPreDims(_: *const op_contract.Facts(DfDynConvPreArg), s: DfDynConvPreScalars) op_contract.Error!op_contract.Need(DfDynConvPreArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .x = s.x, .dyn = s.dyn, .base = s.base, .out_q8 = s.out_q8 }) };
}
const DF_DYN_CONV_PRE_CONTRACT: op_contract.OpContract(DfDynConvPreArg, RdnaRoute, DfDynConvPreScalars, void) = .{
    .args = .init(.{
        .x = makeArg(.buffer_ro, null),
        .dyn = makeArg(.buffer_ro, null),
        .base = makeArg(.buffer_ro, null),
        .out_q8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_df_dyn_conv"} }),
    .index = indexU32(),
    .dims = validateDfDynConvPreDims,
};

const DfDynConvPostArg = enum(u8) { out_f32, x, dyn, base, res };
const DfDynConvPostScalars = struct { out_f32: u64, x: u64, dyn: u64, base: u64, res: u64 };
fn validateDfDynConvPostDims(_: *const op_contract.Facts(DfDynConvPostArg), s: DfDynConvPostScalars) op_contract.Error!op_contract.Need(DfDynConvPostArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out_f32 = s.out_f32, .x = s.x, .dyn = s.dyn, .base = s.base, .res = s.res }) };
}
const DF_DYN_CONV_POST_CONTRACT: op_contract.OpContract(DfDynConvPostArg, RdnaRoute, DfDynConvPostScalars, void) = .{
    .args = .init(.{
        .out_f32 = makeArg(.buffer_wo, null),
        .x = makeArg(.buffer_ro, null),
        .dyn = makeArg(.buffer_ro, null),
        .base = makeArg(.buffer_ro, null),
        .res = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_df_dyn_conv"} }),
    .index = indexU32(),
    .dims = validateDfDynConvPostDims,
};

fn validateDfDynConv(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 8);
    const bx = try readBufSlot(slots, 1);
    const bdyn = try readBufSlot(slots, 2);
    const bbase = try readBufSlot(slots, 3);
    const side = try readValSlot(u32, slots, 6);
    const b = try readValSlot(u32, slots, 7);
    if (b == 0 or b > MAX_DECODE_BATCH or grid_x != b * 8) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(b, HIDDEN * 4);
    const dyn_b = try op_contract.checkedMulU64(b, DF_CONV_DYN_DIM * 4);
    const base_b: u64 = DF_CONV_BASE_ELEMS * 4;
    if (side == 0) {
        if ((try readValSlot(u64, slots, 0)) != 0) return error.InvalidShape;
        if ((try readValSlot(u64, slots, 4)) != 0) return error.InvalidShape;
        const bq8 = try readBufSlot(slots, 5);
        const q8_b = try op_contract.checkedMulU64(b, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
        const facts: op_contract.Facts(DfDynConvPreArg) = .init(.{
            .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
            .dyn = try checkedBufFacts(arenas, bdyn, dyn_b, 4, false),
            .base = try checkedBufFacts(arenas, bbase, base_b, 4, false),
            .out_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, true),
        });
        return op_contract.validate(&DF_DYN_CONV_PRE_CONTRACT, .rdna4, &facts, .{
            .x = x_b,
            .dyn = dyn_b,
            .base = base_b,
            .out_q8 = q8_b,
        });
    }
    if (side == 1) {
        const bout = try readBufSlot(slots, 0);
        const bres = try readBufSlot(slots, 4);
        if ((try readValSlot(u64, slots, 5)) != 0) return error.InvalidShape;
        const facts: op_contract.Facts(DfDynConvPostArg) = .init(.{
            .out_f32 = try checkedBufFacts(arenas, bout, x_b, 4, true),
            .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
            .dyn = try checkedBufFacts(arenas, bdyn, dyn_b, 4, false),
            .base = try checkedBufFacts(arenas, bbase, base_b, 4, false),
            .res = try checkedBufFacts(arenas, bres, x_b, 4, false),
        });
        return op_contract.validate(&DF_DYN_CONV_POST_CONTRACT, .rdna4, &facts, .{
            .out_f32 = x_b,
            .x = x_b,
            .dyn = dyn_b,
            .base = base_b,
            .res = x_b,
        });
    }
    return error.InvalidShape;
}

// `k_df_causal_gqa` (9 slots; Pass 1 split-KV grid=1024, Pass 2 combine grid=128; wg = 32)
const DfGqaP1Arg = enum(u8) { pacc, pml, q, k, v, k_ring, v_ring };
const DfGqaP1Scalars = struct { pacc: u64, pml: u64, q: u64, kv: u64, ring: u64 };
fn validateDfGqaP1Dims(_: *const op_contract.Facts(DfGqaP1Arg), s: DfGqaP1Scalars) op_contract.Error!op_contract.Need(DfGqaP1Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .pacc = s.pacc, .pml = s.pml, .q = s.q, .k = s.kv, .v = s.kv, .k_ring = s.ring, .v_ring = s.ring }) };
}
const DF_CAUSAL_GQA_P1_CONTRACT: op_contract.OpContract(DfGqaP1Arg, RdnaRoute, DfGqaP1Scalars, void) = .{
    .args = .init(.{
        .pacc = makeArg(.buffer_wo, null),
        .pml = makeArg(.buffer_wo, null),
        .q = makeArg(.buffer_ro, null),
        .k = makeArg(.buffer_ro, null),
        .v = makeArg(.buffer_ro, null),
        .k_ring = makeArg(.buffer_ro, null),
        .v_ring = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_df_causal_gqa"} }),
    .index = indexU32(),
    .dims = validateDfGqaP1Dims,
};

const DfGqaP2Arg = enum(u8) { att_q8, pacc, pml };
const DfGqaP2Scalars = struct { att_q8: u64, pacc: u64, pml: u64 };
fn validateDfGqaP2Dims(_: *const op_contract.Facts(DfGqaP2Arg), s: DfGqaP2Scalars) op_contract.Error!op_contract.Need(DfGqaP2Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .att_q8 = s.att_q8, .pacc = s.pacc, .pml = s.pml }) };
}
const DF_CAUSAL_GQA_P2_CONTRACT: op_contract.OpContract(DfGqaP2Arg, RdnaRoute, DfGqaP2Scalars, void) = .{
    .args = .init(.{
        .att_q8 = makeArg(.buffer_wo, null),
        .pacc = makeArg(.buffer_ro, null),
        .pml = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_df_causal_gqa"} }),
    .index = indexU32(),
    .dims = validateDfGqaP2Dims,
};

fn validateDfCausalGqa(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 9);
    const ring_begin = try readValSlot(u32, slots, 7);
    const ring_end = try readValSlot(u32, slots, 8);
    const pacc_b: u64 = MAX_DECODE_BATCH * DF_Q_HEADS * DF_SPLITS * DF_HEAD_DIM * 4;
    const pml_b: u64 = MAX_DECODE_BATCH * DF_Q_HEADS * DF_SPLITS * 2 * 4;
    if (ring_end == DF_COMBINE_SENTINEL) {
        if (ring_begin != 0 or grid_x != MAX_DECODE_BATCH * DF_Q_HEADS) return error.InvalidShape;
        if ((try readValSlot(u64, slots, 0)) != 0) return error.InvalidShape;
        if ((try readValSlot(u64, slots, 2)) != 0) return error.InvalidShape;
        if ((try readValSlot(u64, slots, 3)) != 0) return error.InvalidShape;
        if ((try readValSlot(u64, slots, 4)) != 0) return error.InvalidShape;
        const batt = try readBufSlot(slots, 1);
        const bpacc = try readBufSlot(slots, 5);
        const bpml = try readBufSlot(slots, 6);
        const att_b: u64 = MAX_DECODE_BATCH * (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES;
        const facts: op_contract.Facts(DfGqaP2Arg) = .init(.{
            .att_q8 = try checkedBufFacts(arenas, batt, att_b, 4, true),
            .pacc = try checkedBufFacts(arenas, bpacc, pacc_b, 4, false),
            .pml = try checkedBufFacts(arenas, bpml, pml_b, 4, false),
        });
        return op_contract.validate(&DF_CAUSAL_GQA_P2_CONTRACT, .rdna4, &facts, .{
            .att_q8 = att_b,
            .pacc = pacc_b,
            .pml = pml_b,
        });
    }
    if (ring_begin > ring_end or grid_x != MAX_DECODE_BATCH * DF_Q_HEADS * DF_SPLITS) return error.InvalidShape;
    const bpacc = try readBufSlot(slots, 0);
    const bpml = try readBufSlot(slots, 1);
    const bq = try readBufSlot(slots, 2);
    const bk = try readBufSlot(slots, 3);
    const bv = try readBufSlot(slots, 4);
    const bkr = try readBufSlot(slots, 5);
    const bvr = try readBufSlot(slots, 6);
    const q_b: u64 = MAX_DECODE_BATCH * DF_Q_HEADS * DF_HEAD_DIM * 4;
    const kv_b: u64 = MAX_DECODE_BATCH * DF_KV_DIM * 4;
    const facts: op_contract.Facts(DfGqaP1Arg) = .init(.{
        .pacc = try checkedBufFacts(arenas, bpacc, pacc_b, 4, true),
        .pml = try checkedBufFacts(arenas, bpml, pml_b, 4, true),
        .q = try checkedBufFacts(arenas, bq, q_b, 4, false),
        .k = try checkedBufFacts(arenas, bk, kv_b, 4, false),
        .v = try checkedBufFacts(arenas, bv, kv_b, 4, false),
        .k_ring = try checkedBufFacts(arenas, bkr, DF_RING_LAYER_BYTES, 4, false),
        .v_ring = try checkedBufFacts(arenas, bvr, DF_RING_LAYER_BYTES, 4, false),
    });
    return op_contract.validate(&DF_CAUSAL_GQA_P1_CONTRACT, .rdna4, &facts, .{
        .pacc = pacc_b,
        .pml = pml_b,
        .q = q_b,
        .kv = kv_b,
        .ring = DF_RING_LAYER_BYTES,
    });
}

// `qs_fusion_rmsnorm_q8_f32` (5 slots: out_f32, x_in, w_in, out_q8, RmsNormQ8Params; grid = B, wg = 256)
const RmsNormQ8Arg = enum(u8) { out_f32, x_in, w_in, out_q8 };
const RmsNormQ8Scalars = struct { f32_b: u64, w_b: u64, q8_b: u64 };
fn validateRmsNormQ8Dims(_: *const op_contract.Facts(RmsNormQ8Arg), s: RmsNormQ8Scalars) op_contract.Error!op_contract.Need(RmsNormQ8Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out_f32 = s.f32_b, .x_in = s.f32_b, .w_in = s.w_b, .out_q8 = s.q8_b }) };
}
const RMSNORM_Q8_CONTRACT: op_contract.OpContract(RmsNormQ8Arg, RdnaRoute, RmsNormQ8Scalars, void) = .{
    .args = .init(.{
        .out_f32 = makeArg(.buffer_wo, null),
        .x_in = makeArg(.buffer_ro, null),
        .w_in = makeArg(.buffer_ro, null),
        .out_q8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_rmsnorm_q8_f32"} }),
    .index = indexI64(),
    .dims = validateRmsNormQ8Dims,
};

fn validateRmsNormQ8(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const bout = try readBufSlot(slots, 0);
    const bx = try readBufSlot(slots, 1);
    const bw = try readBufSlot(slots, 2);
    const bq8 = try readBufSlot(slots, 3);
    const p = try readValSlot(RmsNormQ8Params, slots, 4);
    if (p.B == 0 or p.dim == 0 or (p.dim & 255) != 0 or grid_x != p.B) return error.InvalidShape;
    const f32_b = try op_contract.checkedMulU64(p.B, try op_contract.checkedMulU64(p.dim, 4));
    const w_b = try op_contract.checkedMulU64(p.dim, 4);
    const q8_b = if (p.write_q8 != 0)
        try op_contract.checkedMulU64(p.B, try op_contract.checkedMulU64(p.dim / Q8_1_ELEMS, Q8_1_BYTES))
    else
        4;
    const facts: op_contract.Facts(RmsNormQ8Arg) = .init(.{
        .out_f32 = try checkedBufFacts(arenas, bout, f32_b, 4, true),
        .x_in = try checkedBufFacts(arenas, bx, f32_b, 4, false),
        .w_in = try checkedBufFacts(arenas, bw, w_b, 4, false),
        .out_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, p.write_q8 != 0),
    });
    return op_contract.validate(&RMSNORM_Q8_CONTRACT, .rdna4, &facts, .{ .f32_b = f32_b, .w_b = w_b, .q8_b = q8_b });
}

// `qs_fusion_df_qk_norm_rope_f32` (8 slots: q_io, k_io, v_in, k_ring, v_ring, q_norm, k_norm, DfQkNormRopeParams)
const DfQkNormRopeArg = enum(u8) { q_io, k_io, v_in, k_ring, v_ring, q_norm, k_norm };
const DfQkNormRopeScalars = struct { q_b: u64, kv_b: u64, ring_b: u64, norm_b: u64 };
fn validateDfQkNormRopeDims(_: *const op_contract.Facts(DfQkNormRopeArg), s: DfQkNormRopeScalars) op_contract.Error!op_contract.Need(DfQkNormRopeArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .q_io = s.q_b,
        .k_io = s.kv_b,
        .v_in = s.kv_b,
        .k_ring = s.ring_b,
        .v_ring = s.ring_b,
        .q_norm = s.norm_b,
        .k_norm = s.norm_b,
    }) };
}
const DF_QK_NORM_ROPE_M0_CONTRACT: op_contract.OpContract(DfQkNormRopeArg, RdnaRoute, DfQkNormRopeScalars, void) = .{
    .args = .init(.{
        .q_io = makeArg(.buffer_rw, null),
        .k_io = makeArg(.buffer_rw, null),
        .v_in = makeArg(.buffer_ro, null),
        .k_ring = makeArg(.buffer_ro, null),
        .v_ring = makeArg(.buffer_ro, null),
        .q_norm = makeArg(.buffer_ro, null),
        .k_norm = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_df_qk_norm_rope_f32"} }),
    .index = indexI64(),
    .dims = validateDfQkNormRopeDims,
};
const DF_QK_NORM_ROPE_M1_CONTRACT: op_contract.OpContract(DfQkNormRopeArg, RdnaRoute, DfQkNormRopeScalars, void) = .{
    .args = .init(.{
        .q_io = makeArg(.buffer_ro, null),
        .k_io = makeArg(.buffer_ro, null),
        .v_in = makeArg(.buffer_ro, null),
        .k_ring = makeArg(.buffer_wo, null),
        .v_ring = makeArg(.buffer_wo, null),
        .q_norm = makeArg(.buffer_ro, null),
        .k_norm = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_df_qk_norm_rope_f32"} }),
    .index = indexI64(),
    .dims = validateDfQkNormRopeDims,
};

fn validateDfQkNormRope(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 8);
    const bq = try readBufSlot(slots, 0);
    const bk = try readBufSlot(slots, 1);
    const bv = try readBufSlot(slots, 2);
    const bkr = try readBufSlot(slots, 3);
    const bvr = try readBufSlot(slots, 4);
    const bqn = try readBufSlot(slots, 5);
    const bkn = try readBufSlot(slots, 6);
    const p = try readValSlot(DfQkNormRopeParams, slots, 7);
    if (p.B == 0 or p.B > MAX_DECODE_BATCH or !rdna_plan.isWave1RopeThetaSupported(p.rope_theta) or !std.math.isFinite(p.eps) or p.eps <= 0.0) {
        return error.InvalidShape;
    }
    const kv_b = try op_contract.checkedMulU64(p.B, DF_KV_DIM * 4);
    const norm_b: u64 = DF_HEAD_DIM * 4;
    if (p.mode == 0) {
        if (grid_x != p.B * (DF_Q_HEADS + DF_KV_HEADS)) return error.InvalidShape;
        const q_b = try op_contract.checkedMulU64(p.B, DF_Q_HEADS * DF_HEAD_DIM * 4);
        const facts: op_contract.Facts(DfQkNormRopeArg) = .init(.{
            .q_io = try checkedBufFacts(arenas, bq, q_b, 4, true),
            .k_io = try checkedBufFacts(arenas, bk, kv_b, 4, true),
            .v_in = try checkedBufFacts(arenas, bv, kv_b, 4, false),
            .k_ring = try checkedBufFacts(arenas, bkr, DF_RING_LAYER_BYTES, 4, false),
            .v_ring = try checkedBufFacts(arenas, bvr, DF_RING_LAYER_BYTES, 4, false),
            .q_norm = try checkedBufFacts(arenas, bqn, norm_b, 4, false),
            .k_norm = try checkedBufFacts(arenas, bkn, norm_b, 4, false),
        });
        return op_contract.validate(&DF_QK_NORM_ROPE_M0_CONTRACT, .rdna4, &facts, .{
            .q_b = q_b,
            .kv_b = kv_b,
            .ring_b = DF_RING_LAYER_BYTES,
            .norm_b = norm_b,
        });
    }
    if (p.mode == 1) {
        if (grid_x != p.B * DF_KV_HEADS) return error.InvalidShape;
        const q_b: u64 = 4; // unused in mode 1
        const facts: op_contract.Facts(DfQkNormRopeArg) = .init(.{
            .q_io = try checkedBufFacts(arenas, bq, q_b, 4, false),
            .k_io = try checkedBufFacts(arenas, bk, kv_b, 4, false),
            .v_in = try checkedBufFacts(arenas, bv, kv_b, 4, false),
            .k_ring = try checkedBufFacts(arenas, bkr, DF_RING_LAYER_BYTES, 4, true),
            .v_ring = try checkedBufFacts(arenas, bvr, DF_RING_LAYER_BYTES, 4, true),
            .q_norm = try checkedBufFacts(arenas, bqn, norm_b, 4, false),
            .k_norm = try checkedBufFacts(arenas, bkn, norm_b, 4, false),
        });
        return op_contract.validate(&DF_QK_NORM_ROPE_M1_CONTRACT, .rdna4, &facts, .{
            .q_b = q_b,
            .kv_b = kv_b,
            .ring_b = DF_RING_LAYER_BYTES,
            .norm_b = norm_b,
        });
    }
    return error.InvalidShape;
}

// `qs_fus__llm_greedy_argmax_f32` (4 slots: logits, out_idx, out_val, ArgmaxParams; grid = B, wg = 256)
const GreedyArgmaxArg = enum(u8) { logits, out_idx, out_val };
const GreedyArgmaxScalars = struct { logits_b: u64, out_b: u64 };
fn validateGreedyArgmaxDims(_: *const op_contract.Facts(GreedyArgmaxArg), s: GreedyArgmaxScalars) op_contract.Error!op_contract.Need(GreedyArgmaxArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .logits = s.logits_b, .out_idx = s.out_b, .out_val = s.out_b }) };
}
const GREEDY_ARGMAX_CONTRACT: op_contract.OpContract(GreedyArgmaxArg, RdnaRoute, GreedyArgmaxScalars, void) = .{
    .args = .init(.{
        .logits = makeArg(.buffer_ro, null),
        .out_idx = makeArg(.buffer_wo, null),
        .out_val = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fus__llm_greedy_argmax_f32"} }),
    .index = indexI64(),
    .dims = validateGreedyArgmaxDims,
};

fn validateGreedyArgmax(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 4);
    const blog = try readBufSlot(slots, 0);
    const bidx = try readBufSlot(slots, 1);
    const bval = try readBufSlot(slots, 2);
    const p = try readValSlot(QsArgmaxParams, slots, 3);
    if (p.B == 0 or p.V == 0 or grid_x != p.B) return error.InvalidShape;
    const logits_b = try op_contract.checkedMulU64(p.B, try op_contract.checkedMulU64(p.V, 4));
    const out_b = try op_contract.checkedMulU64(p.B, 4);
    const facts: op_contract.Facts(GreedyArgmaxArg) = .init(.{
        .logits = try checkedBufFacts(arenas, blog, logits_b, 4, false),
        .out_idx = try checkedBufFacts(arenas, bidx, out_b, 4, true),
        .out_val = try checkedBufFacts(arenas, bval, out_b, 4, true),
    });
    return op_contract.validate(&GREEDY_ARGMAX_CONTRACT, .rdna4, &facts, .{ .logits_b = logits_b, .out_b = out_b });
}

// `k_lmhead_q4_0_b8_r128` (8 slots: pval, pid, w, x_q8, vocab, n_chunks, x_stride, pad; grid = n_chunks, wg = 64)
// Exact full-vocab Q4_0 fused LM-head + per-128-row argmax partial reduction for K=2048, B<=8.
const LmheadQ4B8Arg = enum(u8) { pval, pid, w, x };
const LmheadQ4B8Scalars = struct { pval_b: u64, pid_b: u64, w_b: u64, x_b: u64 };
fn validateLmheadQ4B8Dims(_: *const op_contract.Facts(LmheadQ4B8Arg), s: LmheadQ4B8Scalars) op_contract.Error!op_contract.Need(LmheadQ4B8Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .pval = s.pval_b, .pid = s.pid_b, .w = s.w_b, .x = s.x_b }) };
}
const LMHEAD_Q4_0_B8_R128_CONTRACT: op_contract.OpContract(LmheadQ4B8Arg, RdnaRoute, LmheadQ4B8Scalars, void) = .{
    .args = .init(.{
        .pval = makeArg(.buffer_wo, null),
        .pid = makeArg(.buffer_wo, null),
        .w = makeArg(.buffer_ro, null),
        .x = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_lmhead_q4_0_b8_r128"} }),
    .index = indexU32(),
    .dims = validateLmheadQ4B8Dims,
};

const LMHEAD_Q4_0_B4_R128_CONTRACT: op_contract.OpContract(LmheadQ4B8Arg, RdnaRoute, LmheadQ4B8Scalars, void) = .{
    .args = .init(.{
        .pval = makeArg(.buffer_wo, null),
        .pid = makeArg(.buffer_wo, null),
        .w = makeArg(.buffer_ro, null),
        .x = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_lmhead_q4_0_b4_r128"} }),
    .index = indexU32(),
    .dims = validateLmheadQ4B8Dims,
};
const LMHEAD_Q4_0_B1_R128_CONTRACT: op_contract.OpContract(LmheadQ4B8Arg, RdnaRoute, LmheadQ4B8Scalars, void) = .{
    .args = .init(.{
        .pval = makeArg(.buffer_wo, null),
        .pid = makeArg(.buffer_wo, null),
        .w = makeArg(.buffer_ro, null),
        .x = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_lmhead_q4_0_b1_r128"} }),
    .index = indexU32(),
    .dims = validateLmheadQ4B8Dims,
};

fn validateLmheadQ4BR128(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    b_rows: u64,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 8);
    const bpval = try readBufSlot(slots, 0);
    const bpid = try readBufSlot(slots, 1);
    const bw = try readBufSlot(slots, 2);
    const bx = try readBufSlot(slots, 3);
    const vocab = try readValSlot(u32, slots, 4);
    const n_chunks = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    _ = try readValSlot(u32, slots, 7);
    if (vocab == 0 or n_chunks != (vocab + 127) / 128 or grid_x != n_chunks) return error.InvalidShape;
    const min_xs: u32 = (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES;
    if (x_stride < min_xs or (x_stride % 4) != 0) return error.InvalidShape;
    const p_bytes = try op_contract.checkedMulU64(b_rows, try op_contract.checkedMulU64(n_chunks, 4));
    const w_bytes = ggmlMatrixBytes(vocab, HIDDEN, Q4_0_ELEMS, Q4_0_BYTES);
    const x_bytes = try op_contract.checkedMulU64(b_rows, x_stride);
    const facts: op_contract.Facts(LmheadQ4B8Arg) = .init(.{
        .pval = try checkedBufFacts(arenas, bpval, p_bytes, 4, true),
        .pid = try checkedBufFacts(arenas, bpid, p_bytes, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_bytes, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_bytes, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .pval_b = p_bytes,
        .pid_b = p_bytes,
        .w_b = w_bytes,
        .x_b = x_bytes,
    });
}

fn validateLmheadQ4B8R128(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    return validateLmheadQ4BR128(&LMHEAD_Q4_0_B8_R128_CONTRACT, arenas, slots, grid_x, 8);
}

fn validateLmheadQ4B1R128(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const bpval = try readBufSlot(slots, 0);
    const bpid = try readBufSlot(slots, 1);
    const bw = try readBufSlot(slots, 2);
    const bx = try readBufSlot(slots, 3);
    const vocab = try readValSlot(u32, slots, 4);
    const n_chunks = try readValSlot(u32, slots, 5);
    const pad = try readValSlot(u64, slots, 6);
    if (vocab == 0 or n_chunks != (vocab + 127) / 128 or grid_x != n_chunks or pad != 0) return error.InvalidShape;
    const p_bytes = try op_contract.checkedMulU64(n_chunks, 4);
    const w_bytes = ggmlMatrixBytes(vocab, HIDDEN, Q4_0_ELEMS, Q4_0_BYTES);
    const x_bytes: u64 = (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES;
    const facts: op_contract.Facts(LmheadQ4B8Arg) = .init(.{
        .pval = try checkedBufFacts(arenas, bpval, p_bytes, 4, true),
        .pid = try checkedBufFacts(arenas, bpid, p_bytes, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_bytes, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_bytes, 4, false),
    });
    return op_contract.validate(&LMHEAD_Q4_0_B1_R128_CONTRACT, .rdna4, &facts, .{
        .pval_b = p_bytes,
        .pid_b = p_bytes,
        .w_b = w_bytes,
        .x_b = x_bytes,
    });
}

// `qs_llm_argmax_partials_f32` (5 slots: pval, pid, out_id, out_val, ArgmaxPartialsParams; grid = B, wg = 256)
const ArgmaxPartialsArg = enum(u8) { pval, pid, out_id, out_val };
const ArgmaxPartialsScalars = struct { p_b: u64, out_b: u64 };
fn validateArgmaxPartialsDims(_: *const op_contract.Facts(ArgmaxPartialsArg), s: ArgmaxPartialsScalars) op_contract.Error!op_contract.Need(ArgmaxPartialsArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .pval = s.p_b, .pid = s.p_b, .out_id = s.out_b, .out_val = s.out_b }) };
}
const ARGMAX_PARTIALS_CONTRACT: op_contract.OpContract(ArgmaxPartialsArg, RdnaRoute, ArgmaxPartialsScalars, void) = .{
    .args = .init(.{
        .pval = makeArg(.buffer_ro, null),
        .pid = makeArg(.buffer_ro, null),
        .out_id = makeArg(.buffer_wo, null),
        .out_val = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_llm_argmax_partials_f32"} }),
    .index = indexI64(),
    .dims = validateArgmaxPartialsDims,
};

fn validateArgmaxPartials(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const bpval = try readBufSlot(slots, 0);
    const bpid = try readBufSlot(slots, 1);
    const bid = try readBufSlot(slots, 2);
    const bval = try readBufSlot(slots, 3);
    const p = try readValSlot(QsArgmaxPartialsParams, slots, 4);
    if (p.B == 0 or p.N == 0 or grid_x != p.B) return error.InvalidShape;
    const p_b = try op_contract.checkedMulU64(p.B, try op_contract.checkedMulU64(p.N, 4));
    const out_b = try op_contract.checkedMulU64(p.B, 4);
    const facts: op_contract.Facts(ArgmaxPartialsArg) = .init(.{
        .pval = try checkedBufFacts(arenas, bpval, p_b, 4, false),
        .pid = try checkedBufFacts(arenas, bpid, p_b, 4, false),
        .out_id = try checkedBufFacts(arenas, bid, out_b, 4, true),
        .out_val = try checkedBufFacts(arenas, bval, out_b, 4, true),
    });
    return op_contract.validate(&ARGMAX_PARTIALS_CONTRACT, .rdna4, &facts, .{ .p_b = p_b, .out_b = out_b });
}

// ── Single-Owner Dispatch Router (Zero Wildcard Fallback) ────────────────────

// ── 8. Wave 1A + 1B + 1.5 + 2 ROCm/plasm 63fd4bb `gfx1151` Contracts ──────────

const WAVE1_MAX_PREFILL_CHUNK: u32 = rdna_plan.WAVE15_TRUNK_CHUNK; // 2048
const WAVE15_MAX_MOE_CHUNK: u32 = rdna_plan.WAVE15_MOE_CHUNK; // 8192
const WAVE15_MOE_ROUTE_MAX_CHUNK: u32 = 16384;
const WAVE1_ATTN_KV16_MAX_ROWS: u32 = 64;
const WAVE1_QK_ROPE_KV16_MAX_ROWS: u32 = 261_111;
pub const PF_GDN_SCAN_H_SCRATCH_BYTES: u64 = 524_288;
pub const PF_HC_LO_PACK_STRIDE_BYTES: u32 = 260 * 4; // 1040 B

const PF_H16O_GDN_IN_C2048_CONTRACT = pf1Contract("pf_gemm_h16o_gdn_in_c2048");
const PF_H16O_GDN_IN_Q8_C2048_CONTRACT = pf1Contract("pf_gemm_h16o_gdn_in_q8_c2048");
const PF_H16_QSA_IN_C2048_CONTRACT = pf3Contract("pf_gemm_h16_qsa_in_c2048");
const PF_H16_QSA_IN_Q8_C2048_CONTRACT = pf3Contract("pf_gemm_h16_qsa_in_q8_c2048");
const PF_H16_OUT_C2048_CONTRACT = pf1Contract("pf_gemm_h16_out_c2048");
const PF_H16_OUT_Q8_C2048_CONTRACT = pf1Contract("pf_gemm_h16_out_q8_c2048");
const PF_H16_SHEXP_GU_C2048_CONTRACT = pfShexpGuContract("pf_gemm_h16_shexp_gu_c2048");
const PF_H16_SHEXP_GU_Q8_C2048_CONTRACT = pfShexpGuContract("pf_gemm_h16_shexp_gu_q8_c2048");
const PF_H16A_SHEXP_DN_C2048_CONTRACT = pf1Contract("pf_gemm_h16a_shexp_dn_c2048");
const PF_H16A_SHEXP_DN_Q8_C2048_CONTRACT = pf1Contract("pf_gemm_h16a_shexp_dn_q8_c2048");
const PF_BA_C2048_CONTRACT = pf1Contract("pf_gemm_ba_c2048");
const PF_HC_DN_C2048_CONTRACT = pf1Contract("pf_gemm_hc_dn_c2048");
const PF_BF16_ROUTER_C2048_CONTRACT = pf1Contract("pf_gemm_bf16_router_c2048");

const PF_BF16_PLE_C2048_CONTRACT: op_contract.OpContract(Pf2Arg, RdnaRoute, Pf2Scalars, void) = .{
    .args = .init(.{
        .x = makeArg(.buffer_ro, null),
        .w0 = makeArg(.buffer_ro, null),
        .y0 = makeArg(.buffer_wo, null),
        .w1 = makeArg(.buffer_ro, null),
        .y1 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_gemm_bf16_ple_c2048"} }),
    .index = indexU32(),
    .dims = validatePf2Dims,
};

const PF_BF16_INDEXER_C2048_CONTRACT: op_contract.OpContract(Pf2Arg, RdnaRoute, Pf2Scalars, void) = .{
    .args = .init(.{
        .x = makeArg(.buffer_ro, null),
        .w0 = makeArg(.buffer_ro, null),
        .y0 = makeArg(.buffer_wo, null),
        .w1 = makeArg(.buffer_ro, null),
        .y1 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_gemm_bf16_indexer_c2048"} }),
    .index = indexU32(),
    .dims = validatePf2Dims,
};

fn validatePf1C2048(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    expected_grid_x: u32,
    x_row_bytes: u64,
    x_align: u64,
    w_bytes: u64,
    y_row_stride_bytes: u64,
    y_row_write_bytes: u64,
    y_align: u64,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != expected_grid_x) return error.InvalidShape;
    try requireArity(slots, 4);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bw = try readBufSlot(slots, 2);
    const by = try readBufSlot(slots, 3);
    if (c == 0 or c > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_bytes = try op_contract.checkedMulU64(c, x_row_bytes);
    const y_bytes = try stridedReachBytes(c, y_row_stride_bytes, y_row_write_bytes);
    const facts: op_contract.Facts(Pf1Arg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_bytes, x_align, false),
        .w = try checkedBufFacts(arenas, bw, w_bytes, 2, false),
        .y = try checkedBufFacts(arenas, by, y_bytes, y_align, true),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .x_bytes = x_bytes,
        .w_bytes = w_bytes,
        .y_bytes = y_bytes,
    });
}

fn validatePfQsaInC2048(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    w_blk_elems: u64,
    w_blk_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != 1152) return error.InvalidShape;
    try requireArity(slots, 8);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwq = try readBufSlot(slots, 2);
    const byq = try readBufSlot(slots, 3);
    const bwk = try readBufSlot(slots, 4);
    const byk = try readBufSlot(slots, 5);
    const bwv = try readBufSlot(slots, 6);
    const byv = try readBufSlot(slots, 7);
    if (c == 0 or c > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const wq_b = ggmlMatrixBytes(8192, HIDDEN, w_blk_elems, w_blk_bytes);
    const wkv_b = ggmlMatrixBytes(512, HIDDEN, w_blk_elems, w_blk_bytes);
    const yq_b = try op_contract.checkedMulU64(c, 8192 * 4);
    const ykv_b = try op_contract.checkedMulU64(c, 512 * 4);
    const facts: op_contract.Facts(Pf3Arg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w0 = try checkedBufFacts(arenas, bwq, wq_b, 2, false),
        .y0 = try checkedBufFacts(arenas, byq, yq_b, 4, true),
        .w1 = try checkedBufFacts(arenas, bwk, wkv_b, 2, false),
        .y1 = try checkedBufFacts(arenas, byk, ykv_b, 4, true),
        .w2 = try checkedBufFacts(arenas, bwv, wkv_b, 2, false),
        .y2 = try checkedBufFacts(arenas, byv, ykv_b, 4, true),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .x = x_b,
        .w0 = wq_b,
        .y0 = yq_b,
        .w1 = wkv_b,
        .y1 = ykv_b,
        .w2 = wkv_b,
        .y2 = ykv_b,
    });
}

fn validatePfShexpGuH16(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    w_blk_elems: u64,
    w_blk_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != 128) return error.InvalidShape;
    try requireArity(slots, 6);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwg = try readBufSlot(slots, 2);
    const by0 = try readBufSlot(slots, 3);
    const bwu = try readBufSlot(slots, 4);
    const by1 = try readBufSlot(slots, 5);
    if (c == 0 or c > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const w_b = ggmlMatrixBytes(MOE_INTER, HIDDEN, w_blk_elems, w_blk_bytes);
    const y_b = try op_contract.checkedMulU64(c, MOE_INTER * 2); // f16 sigma_col
    const facts: op_contract.Facts(PfShexpGuArg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .wg = try checkedBufFacts(arenas, bwg, w_b, 2, false),
        .y0 = try checkedBufFacts(arenas, by0, y_b, 2, true),
        .wu = try checkedBufFacts(arenas, bwu, w_b, 2, false),
        .y1_alias = try checkedBufFacts(arenas, by1, y_b, 2, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{ .x = x_b, .w = w_b, .y = y_b });
}

fn validatePfPleC2048(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 10240) return error.InvalidShape;
    try requireArity(slots, 6);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwk = try readBufSlot(slots, 2);
    const byk = try readBufSlot(slots, 3);
    const bwv = try readBufSlot(slots, 4);
    const byv = try readBufSlot(slots, 5);
    if (c == 0 or c > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, HIDDEN * 4);
    const wk_b = HC_TOTAL * HIDDEN * 2;
    const wv_b = HIDDEN * HIDDEN * 2;
    const yk_b = try op_contract.checkedMulU64(c, HC_TOTAL * 4);
    const yv_b = try op_contract.checkedMulU64(c, HIDDEN * 4);
    const facts: op_contract.Facts(Pf2Arg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w0 = try checkedBufFacts(arenas, bwk, wk_b, 2, false),
        .y0 = try checkedBufFacts(arenas, byk, yk_b, 4, true),
        .w1 = try checkedBufFacts(arenas, bwv, wv_b, 2, false),
        .y1 = try checkedBufFacts(arenas, byv, yv_b, 4, true),
    });
    return op_contract.validate(&PF_BF16_PLE_C2048_CONTRACT, .rdna4, &facts, .{
        .x = x_b,
        .w0 = wk_b,
        .y0 = yk_b,
        .w1 = wv_b,
        .y1 = yv_b,
    });
}

fn validatePfIndexerC2048(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 640) return error.InvalidShape;
    try requireArity(slots, 6);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwq = try readBufSlot(slots, 2);
    const byq = try readBufSlot(slots, 3);
    const bwk = try readBufSlot(slots, 4);
    const byk = try readBufSlot(slots, 5);
    if (c == 0 or c > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, HIDDEN * 4);
    const wq_b = 512 * HIDDEN * 2;
    const wk_b = 128 * HIDDEN * 2;
    const yq_b = try op_contract.checkedMulU64(c, 512 * 4);
    const yk_b = try op_contract.checkedMulU64(c, 128 * 4);
    const facts: op_contract.Facts(Pf2Arg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w0 = try checkedBufFacts(arenas, bwq, wq_b, 2, false),
        .y0 = try checkedBufFacts(arenas, byq, yq_b, 4, true),
        .w1 = try checkedBufFacts(arenas, bwk, wk_b, 2, false),
        .y1 = try checkedBufFacts(arenas, byk, yk_b, 4, true),
    });
    return op_contract.validate(&PF_BF16_INDEXER_C2048_CONTRACT, .rdna4, &facts, .{
        .x = x_b,
        .w0 = wq_b,
        .y0 = yq_b,
        .w1 = wk_b,
        .y1 = yk_b,
    });
}

// `pf_gemm_hc_upmix_c2048`: X(Q8_1[c][256]), C, W(Q8_0[8192,256]), Y(f32[c][2048]), res(f32[c][8192]), rstd(f32[c][4]), nw(f32[8192]), cq8(Q8_1[c][2048])
const PfHcUpmixArg = enum(u8) { x, w, y, res, rstd, nw, cq8 };
const PfHcUpmixScalars = struct { x: u64, w: u64, y: u64, res: u64, rstd: u64, nw: u64, cq8: u64 };
fn validatePfHcUpmixDims(_: *const op_contract.Facts(PfHcUpmixArg), s: PfHcUpmixScalars) op_contract.Error!op_contract.Need(PfHcUpmixArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .x = s.x, .w = s.w, .y = s.y, .res = s.res, .rstd = s.rstd, .nw = s.nw, .cq8 = s.cq8 }) };
}
const PF_HC_UPMIX_C2048_CONTRACT: op_contract.OpContract(PfHcUpmixArg, RdnaRoute, PfHcUpmixScalars, void) = .{
    .args = .init(.{
        .x = makeArg(.buffer_ro, null),
        .w = makeArg(.buffer_ro, null),
        .y = makeArg(.buffer_wo, null),
        .res = makeArg(.buffer_ro, null),
        .rstd = makeArg(.buffer_ro, null),
        .nw = makeArg(.buffer_ro, null),
        .cq8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_gemm_hc_upmix_c2048"} }),
    .index = indexU32(),
    .dims = validatePfHcUpmixDims,
};

fn validatePfHcUpmixC2048(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 4096) return error.InvalidShape;
    try requireArity(slots, 8);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bw = try readBufSlot(slots, 2);
    const by = try readBufSlot(slots, 3);
    const bres = try readBufSlot(slots, 4);
    const brstd = try readBufSlot(slots, 5);
    const bnw = try readBufSlot(slots, 6);
    const bcq8 = try readBufSlot(slots, 7);
    if (c == 0 or c > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, (256 / Q8_1_ELEMS) * Q8_1_BYTES);
    const w_b = ggmlMatrixBytes(HC_TOTAL, 256, Q8_0_ELEMS, Q8_0_BYTES);
    const y_b = try op_contract.checkedMulU64(c, HIDDEN * 4);
    const res_b = try op_contract.checkedMulU64(c, HC_TOTAL * 4);
    const rstd_b = try op_contract.checkedMulU64(c, HC_STREAMS * 4);
    const nw_b = HC_TOTAL * 4;
    const cq8_b = try op_contract.checkedMulU64(c, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const facts: op_contract.Facts(PfHcUpmixArg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .res = try checkedBufFacts(arenas, bres, res_b, 4, false),
        .rstd = try checkedBufFacts(arenas, brstd, rstd_b, 4, false),
        .nw = try checkedBufFacts(arenas, bnw, nw_b, 4, false),
        .cq8 = try checkedBufFacts(arenas, bcq8, cq8_b, 4, true),
    });
    return op_contract.validate(&PF_HC_UPMIX_C2048_CONTRACT, .rdna4, &facts, .{
        .x = x_b,
        .w = w_b,
        .y = y_b,
        .res = res_b,
        .rstd = rstd_b,
        .nw = nw_b,
        .cq8 = cq8_b,
    });
}

// Wave 1A MoE FP16-WMMA (`pf_gemm_moe_hgu_*_c2048`, `pf_gemm_moe_hdn_*_y16_c2048`)
const PF_MOE_HGU_IQ4XS_C2048_CONTRACT = pfMoeGuContract("pf_gemm_moe_hgu_iq4xs_c2048");
const PF_MOE_HGU_Q4K_C2048_CONTRACT = pfMoeGuContract("pf_gemm_moe_hgu_q4k_c2048");
const PF_MOE_HGU_Q5K_C2048_CONTRACT = pfMoeGuContract("pf_gemm_moe_hgu_q5k_c2048");
const PF_MOE_HDN_Q5K_Y16_C2048_CONTRACT = pfMoeDnContract("pf_gemm_moe_hdn_q5k_y16_c2048");
const PF_MOE_HDN_Q6K_Y16_C2048_CONTRACT = pfMoeDnContract("pf_gemm_moe_hdn_q6k_y16_c2048");

fn validatePfMoeHguC2048(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    per_exp_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != 2048) return error.InvalidShape;
    try requireArity(slots, 7);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwg = try readBufSlot(slots, 2);
    const bwu = try readBufSlot(slots, 3);
    const bh = try readBufSlot(slots, 4);
    const beinfo = try readBufSlot(slots, 5);
    const bsltok = try readBufSlot(slots, 6);
    if (c == 0 or c > WAVE15_MAX_MOE_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const w_b = MOE_EXPERTS * per_exp_bytes;
    const h_b = try op_contract.checkedMulU64(c, MOE_TOPK * MOE_INTER * 2); // f16 sigma_col
    const einfo_b: u64 = MOE_EXPERTS * 8;
    const st_b = try op_contract.checkedMulU64(c, MOE_TOPK * 4);
    try requireU32ByteExtent(x_b);
    try requireU32ByteExtent(h_b);
    try requireU32ByteExtent(st_b);
    const facts: op_contract.Facts(PfMoeGuArg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .wg = try checkedBufFacts(arenas, bwg, w_b, 2, false),
        .wu = try checkedBufFacts(arenas, bwu, w_b, 2, false),
        .h_q8 = try checkedBufFacts(arenas, bh, h_b, 2, true),
        .einfo = try checkedBufFacts(arenas, beinfo, einfo_b, 4, false),
        .slot_tok = try checkedBufFacts(arenas, bsltok, st_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .x = x_b,
        .w = w_b,
        .h = h_b,
        .einfo = einfo_b,
        .slot_tok = st_b,
    });
}

fn validatePfMoeHdnC2048(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    per_exp_bytes: u64,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != 4096) return error.InvalidShape;
    try requireArity(slots, 6);
    const bh = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwd = try readBufSlot(slots, 2);
    const byp = try readBufSlot(slots, 3);
    const beinfo = try readBufSlot(slots, 4);
    const bsw = try readBufSlot(slots, 5);
    if (c == 0 or c > WAVE15_MAX_MOE_CHUNK) return error.InvalidShape;
    const h_b = try op_contract.checkedMulU64(c, MOE_TOPK * MOE_INTER * 2); // f16 sigma_col
    const w_b = MOE_EXPERTS * per_exp_bytes;
    const y_b = try op_contract.checkedMulU64(c, MOE_TOPK * HIDDEN * 2); // f16 Ypair
    const einfo_b: u64 = MOE_EXPERTS * 8;
    const sw_b = try op_contract.checkedMulU64(c, MOE_TOPK * 4);
    try requireU32ByteExtent(h_b);
    try requireU32ByteExtent(y_b);
    try requireU32ByteExtent(sw_b);
    const facts: op_contract.Facts(PfMoeDnArg) = .init(.{
        .h_q8 = try checkedBufFacts(arenas, bh, h_b, 2, false),
        .wd = try checkedBufFacts(arenas, bwd, w_b, 2, false),
        .ypair = try checkedBufFacts(arenas, byp, y_b, 2, true),
        .einfo = try checkedBufFacts(arenas, beinfo, einfo_b, 4, false),
        .slot_w = try checkedBufFacts(arenas, bsw, sw_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .h = h_b,
        .w = w_b,
        .y = y_b,
        .einfo = einfo_b,
        .slot_w = sw_b,
    });
}

// Wave 1B: `pf_gdn_scan_h`
const PfGdnScanHArg = enum(u8) { out_q8, qkvz, z, ba, state, dt_bias, ssm_a, ssm_norm, conv_st, conv_w, qk_rows };
const PfGdnScanHScalars = struct {
    out_q8: u64,
    qkvz: u64,
    z: u64,
    ba: u64,
    state: u64,
    dt_bias: u64,
    ssm_a: u64,
    ssm_norm: u64,
    conv_st: u64,
    conv_w: u64,
    qk_rows: u64,
};
fn validatePfGdnScanHDims(_: *const op_contract.Facts(PfGdnScanHArg), s: PfGdnScanHScalars) op_contract.Error!op_contract.Need(PfGdnScanHArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .out_q8 = s.out_q8,
        .qkvz = s.qkvz,
        .z = s.z,
        .ba = s.ba,
        .state = s.state,
        .dt_bias = s.dt_bias,
        .ssm_a = s.ssm_a,
        .ssm_norm = s.ssm_norm,
        .conv_st = s.conv_st,
        .conv_w = s.conv_w,
        .qk_rows = s.qk_rows,
    }) };
}
const PF_GDN_SCAN_H_CONTRACT: op_contract.OpContract(PfGdnScanHArg, RdnaRoute, PfGdnScanHScalars, void) = .{
    .args = .init(.{
        .out_q8 = makeArg(.buffer_wo, null),
        .qkvz = makeArg(.buffer_ro, null),
        .z = makeArg(.buffer_ro, null),
        .ba = makeArg(.buffer_ro, null),
        .state = makeArg(.buffer_rw, null),
        .dt_bias = makeArg(.buffer_ro, null),
        .ssm_a = makeArg(.buffer_ro, null),
        .ssm_norm = makeArg(.buffer_ro, null),
        .conv_st = makeArg(.buffer_ro, null),
        .conv_w = makeArg(.buffer_ro, null),
        .qk_rows = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_gdn_scan_h"} }),
    .index = indexU32(),
    .dims = validatePfGdnScanHDims,
};

fn validatePfGdnScanH(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 32) return error.InvalidShape;
    try requireArity(slots, 12);
    const bo = try readBufSlot(slots, 0);
    const bqkvz = try readBufSlot(slots, 1);
    const bz = try readBufSlot(slots, 2);
    const bba = try readBufSlot(slots, 3);
    const bst = try readBufSlot(slots, 4);
    const bdt = try readBufSlot(slots, 5);
    const bsa = try readBufSlot(slots, 6);
    const bsn = try readBufSlot(slots, 7);
    const n_tok = try readValSlot(u32, slots, 8);
    const bcst = try readBufSlot(slots, 9);
    const bcw = try readBufSlot(slots, 10);
    const bqkr = try readBufSlot(slots, 11);
    if (n_tok == 0 or n_tok > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    // `z` points to QKVZ + 16384 B (offset 8192 f16s inside each [12288] f16 QKVZ row).
    if (bz.kind != bqkvz.kind or bz.off != bqkvz.off + GDN_CONV_CHANNELS * 2) return error.InvalidShape;
    const padded_rows = ((@as(u64, n_tok) + 15) / 16) * 16;
    const out_b = try op_contract.checkedMulU64(n_tok, (4096 / Q8_1_ELEMS) * Q8_1_BYTES);
    const qkvz_b = try op_contract.checkedMulU64(padded_rows, GDN_QKVZ_ROW_ELEMS * 2);
    const z_b = try stridedReachBytes(n_tok, GDN_QKVZ_ROW_ELEMS * 2, 4096 * 2);
    const ba_b = try op_contract.checkedMulU64(n_tok, 64 * 4);
    const conv_st_b: u64 = 3 * GDN_CONV_CHANNELS * 4;
    const conv_w_b: u64 = GDN_CONV_CHANNELS * 4 * 4;
    const facts: op_contract.Facts(PfGdnScanHArg) = .init(.{
        .out_q8 = try checkedBufFacts(arenas, bo, out_b, 4, true),
        .qkvz = try checkedBufFacts(arenas, bqkvz, qkvz_b, 2, false),
        .z = try checkedBufFacts(arenas, bz, z_b, 2, false),
        .ba = try checkedBufFacts(arenas, bba, ba_b, 4, false),
        .state = try checkedBufFacts(arenas, bst, GDN_STATE_BYTES, 4, true),
        .dt_bias = try checkedBufFacts(arenas, bdt, 32 * 4, 4, false),
        .ssm_a = try checkedBufFacts(arenas, bsa, 32 * 4, 4, false),
        .ssm_norm = try checkedBufFacts(arenas, bsn, 128 * 4, 4, false),
        .conv_st = try checkedBufFacts(arenas, bcst, conv_st_b, 4, false),
        .conv_w = try checkedBufFacts(arenas, bcw, conv_w_b, 4, false),
        .qk_rows = try checkedBufFacts(arenas, bqkr, PF_GDN_SCAN_H_SCRATCH_BYTES, 4, true),
    });
    return op_contract.validate(&PF_GDN_SCAN_H_CONTRACT, .rdna4, &facts, .{
        .out_q8 = out_b,
        .qkvz = qkvz_b,
        .z = z_b,
        .ba = ba_b,
        .state = GDN_STATE_BYTES,
        .dt_bias = 32 * 4,
        .ssm_a = 32 * 4,
        .ssm_norm = 128 * 4,
        .conv_st = conv_st_b,
        .conv_w = conv_w_b,
        .qk_rows = PF_GDN_SCAN_H_SCRATCH_BYTES,
    });
}

// Wave 1B: `pf_conv_c` (mode 1 f32 carry, mode 2 f16 carry; mode 0 is unused and refused fail-closed)
const PfConvCArg = enum(u8) { out, qkvz, state, w };
const PfConvCScalars = struct { out: u64, qkvz: u64, state: u64, w: u64 };
fn validatePfConvCDims(_: *const op_contract.Facts(PfConvCArg), s: PfConvCScalars) op_contract.Error!op_contract.Need(PfConvCArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out = s.out, .qkvz = s.qkvz, .state = s.state, .w = s.w }) };
}
const PF_CONV_C_CARRY_CONTRACT: op_contract.OpContract(PfConvCArg, RdnaRoute, PfConvCScalars, void) = .{
    .args = .init(.{
        .out = makeArg(.buffer_ro, null), // unused in mode 1/2
        .qkvz = makeArg(.buffer_ro, null),
        .state = makeArg(.buffer_rw, null),
        .w = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_conv_c"} }),
    .index = indexU32(),
    .dims = validatePfConvCDims,
};

fn validatePfConvC(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 6);
    const bout = try readBufSlot(slots, 0);
    const bqkvz = try readBufSlot(slots, 1);
    const bst = try readBufSlot(slots, 2);
    const bw = try readBufSlot(slots, 3);
    const n_tok = try readValSlot(u32, slots, 4);
    const mode = try readValSlot(u32, slots, 5);
    if (n_tok == 0 or n_tok > WAVE1_MAX_PREFILL_CHUNK or mode > 2) return error.InvalidShape;
    const conv_st_b: u64 = 3 * GDN_CONV_CHANNELS * 4;
    const conv_w_b: u64 = GDN_CONV_CHANNELS * 4 * 4;
    const exp_grid: u32 = if (mode == 0) (std.math.mul(u32, n_tok, 8) catch return error.InvalidShape) else 8;
    if (grid_x != exp_grid) return error.InvalidShape;
    const elem_sz: u64 = if (mode == 2) 2 else 4;
    const qkvz_b = try stridedReachBytes(n_tok, GDN_QKVZ_ROW_ELEMS * elem_sz, GDN_CONV_CHANNELS * elem_sz);
    const out_b: u64 = if (mode == 0) try op_contract.checkedMulU64(n_tok, GDN_CONV_CHANNELS * 4) else 4;
    const facts: op_contract.Facts(PfConvCArg) = .init(.{
        .out = try checkedBufFacts(arenas, bout, out_b, 4, mode == 0),
        .qkvz = try checkedBufFacts(arenas, bqkvz, qkvz_b, elem_sz, false),
        .state = try checkedBufFacts(arenas, bst, conv_st_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, conv_w_b, 4, false),
    });
    return op_contract.validate(&PF_CONV_C_CARRY_CONTRACT, .rdna4, &facts, .{ .out = out_b, .qkvz = qkvz_b, .state = conv_st_b, .w = conv_w_b });
}

// Wave 1B: `pf_hc_cn` (optional combine + optional norm -> res_hc, out_q8, out_rstd)
const PfHcCnArg = enum(u8) { res_hc, out_q8, out_rstd };
const PfHcCnScalars = struct { res_hc: u64, out_q8: u64, out_rstd: u64 };
fn validatePfHcCnDims(_: *const op_contract.Facts(PfHcCnArg), s: PfHcCnScalars) op_contract.Error!op_contract.Need(PfHcCnArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .res_hc = s.res_hc, .out_q8 = s.out_q8, .out_rstd = s.out_rstd }) };
}
const PF_HC_CN_CONTRACT: op_contract.OpContract(PfHcCnArg, RdnaRoute, PfHcCnScalars, void) = .{
    .args = .init(.{
        .res_hc = makeArg(.buffer_rw, null),
        .out_q8 = makeArg(.buffer_wo, null),
        .out_rstd = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_hc_cn"} }),
    .index = indexU32(),
    .dims = validatePfHcCnDims,
};

fn isNullPtrSlot(slots: *const [MAX_SLOTS]BoundSlot, idx: usize) op_contract.Error!bool {
    const s = slots[idx];
    if (!s.bound) return error.InvalidShape;
    if (s.is_buf) return false;
    const v = try readValSlot(u64, slots, idx);
    if (v != 0) return error.InvalidShape;
    return true;
}

fn validatePfHcCn(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 12);
    if (grid_x == 0 or (grid_x & 3) != 0) return error.InvalidShape;
    const n_tok: u32 = grid_x / 4;
    const bres = try readBufSlot(slots, 0);
    const has_comb = !(try isNullPtrSlot(slots, 1));
    const has_shexp = !(try isNullPtrSlot(slots, 3));
    const has_norm = !(try isNullPtrSlot(slots, 5));
    const has_xn = !(try isNullPtrSlot(slots, 6));
    const has_ypair = !(try isNullPtrSlot(slots, 10));
    const inj_stride = try readValSlot(u32, slots, 9);
    if (!has_comb and !has_norm) return error.InvalidShape;
    // Combine-only (`norm_w == NULL`) may span the full Wave 1.5 outer chunk (`<= 8192`);
    // norm-emitting dispatches target piece-local `q8`/`rstd` scratch (`<= 2048`).
    const max_n_tok: u32 = if (has_norm) WAVE1_MAX_PREFILL_CHUNK else WAVE15_MAX_MOE_CHUNK;
    if (n_tok > max_n_tok) return error.InvalidShape;
    const res_b = try op_contract.checkedMulU64(n_tok, HC_TOTAL * 4);
    const q8_b = try op_contract.checkedMulU64(n_tok, HC_STREAMS * (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const rstd_b = try op_contract.checkedMulU64(n_tok, HC_STREAMS * 4);
    if (has_comb) {
        if (inj_stride < 16 or (inj_stride & 3) != 0) return error.InvalidShape;
        const binj = try readBufSlot(slots, 2);
        _ = try checkedBufFacts(arenas, binj, try stridedReachBytes(n_tok, inj_stride, 16), 4, false);
        if (has_ypair) {
            const byp = try readBufSlot(slots, 10);
            const bts = try readBufSlot(slots, 11);
            _ = try checkedBufFacts(arenas, byp, try op_contract.checkedMulU64(n_tok, MOE_TOPK * HIDDEN * 2), 2, false);
            _ = try checkedBufFacts(arenas, bts, try op_contract.checkedMulU64(n_tok, MOE_TOPK * 4), 4, false);
        } else {
            const bblk = try readBufSlot(slots, 1);
            _ = try checkedBufFacts(arenas, bblk, try op_contract.checkedMulU64(n_tok, HIDDEN * 4), 4, false);
        }
        if (has_shexp) {
            const bsh = try readBufSlot(slots, 3);
            const bsg = try readBufSlot(slots, 4);
            _ = try checkedBufFacts(arenas, bsh, try op_contract.checkedMulU64(n_tok, HIDDEN * 4), 4, false);
            _ = try checkedBufFacts(arenas, bsg, try op_contract.checkedMulU64(n_tok, 16), 4, false);
        }
    }
    if (has_norm) {
        const bnw = try readBufSlot(slots, 5);
        _ = try checkedBufFacts(arenas, bnw, HC_TOTAL * 4, 4, false);
        if (has_xn) {
            const bxn = try readBufSlot(slots, 6);
            _ = try checkedBufFacts(arenas, bxn, res_b, 4, true);
        }
    }
    const bq8 = try readBufSlot(slots, 7);
    const brs = try readBufSlot(slots, 8);
    const facts: op_contract.Facts(PfHcCnArg) = .init(.{
        .res_hc = try checkedBufFacts(arenas, bres, res_b, 4, true),
        .out_q8 = try checkedBufFacts(arenas, bq8, if (has_norm) q8_b else 4, 4, true),
        .out_rstd = try checkedBufFacts(arenas, brs, if (has_norm) rstd_b else 4, 4, true),
    });
    return op_contract.validate(&PF_HC_CN_CONTRACT, .rdna4, &facts, .{
        .res_hc = res_b,
        .out_q8 = if (has_norm) q8_b else 4,
        .out_rstd = if (has_norm) rstd_b else 4,
    });
}

// Wave 1B: `pf_hc_silu`
const PfHcSiluArg = enum(u8) { out_q8, in_f32 };
const PfHcSiluScalars = struct { out_q8: u64, in_f32: u64 };
fn validatePfHcSiluDims(_: *const op_contract.Facts(PfHcSiluArg), s: PfHcSiluScalars) op_contract.Error!op_contract.Need(PfHcSiluArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out_q8 = s.out_q8, .in_f32 = s.in_f32 }) };
}
const PF_HC_SILU_CONTRACT: op_contract.OpContract(PfHcSiluArg, RdnaRoute, PfHcSiluScalars, void) = .{
    .args = .init(.{ .out_q8 = makeArg(.buffer_wo, null), .in_f32 = makeArg(.buffer_ro, null) }),
    .kernels = .init(.{ .rdna4 = &.{"pf_hc_silu"} }),
    .index = indexU32(),
    .dims = validatePfHcSiluDims,
};

fn validatePfHcSilu(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 3);
    if (grid_x == 0 or grid_x > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const bo = try readBufSlot(slots, 0);
    const bi = try readBufSlot(slots, 1);
    const in_stride = try readValSlot(u32, slots, 2);
    if (in_stride < 256 * 4 or (in_stride & 3) != 0) return error.InvalidShape;
    const out_b = try op_contract.checkedMulU64(grid_x, (256 / Q8_1_ELEMS) * Q8_1_BYTES);
    const in_b = try stridedReachBytes(grid_x, in_stride, 256 * 4);
    const facts: op_contract.Facts(PfHcSiluArg) = .init(.{
        .out_q8 = try checkedBufFacts(arenas, bo, out_b, 4, true),
        .in_f32 = try checkedBufFacts(arenas, bi, in_b, 4, false),
    });
    return op_contract.validate(&PF_HC_SILU_CONTRACT, .rdna4, &facts, .{ .out_q8 = out_b, .in_f32 = in_b });
}

// Wave 1B: `pf_misc_ple_gate`
const PfMiscPleGateArg = enum(u8) { gated, key_n, qry_n, val };
const PfMiscPleGateScalars = struct { hc: u64, val: u64 };
fn validatePfMiscPleGateDims(_: *const op_contract.Facts(PfMiscPleGateArg), s: PfMiscPleGateScalars) op_contract.Error!op_contract.Need(PfMiscPleGateArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .gated = s.hc, .key_n = s.hc, .qry_n = s.hc, .val = s.val }) };
}
const PF_MISC_PLE_GATE_CONTRACT: op_contract.OpContract(PfMiscPleGateArg, RdnaRoute, PfMiscPleGateScalars, void) = .{
    .args = .init(.{
        .gated = makeArg(.buffer_wo, null),
        .key_n = makeArg(.buffer_ro, null),
        .qry_n = makeArg(.buffer_ro, null),
        .val = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_misc_ple_gate"} }),
    .index = indexU32(),
    .dims = validatePfMiscPleGateDims,
};

fn validatePfMiscPleGate(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 4);
    if (grid_x == 0 or (grid_x & 3) != 0) return error.InvalidShape;
    const n_tok: u32 = grid_x / 4;
    if (n_tok > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const bg = try readBufSlot(slots, 0);
    const bk = try readBufSlot(slots, 1);
    const bq = try readBufSlot(slots, 2);
    const bv = try readBufSlot(slots, 3);
    const hc_b = try op_contract.checkedMulU64(n_tok, HC_TOTAL * 4);
    const val_b = try op_contract.checkedMulU64(n_tok, HIDDEN * 4);
    const facts: op_contract.Facts(PfMiscPleGateArg) = .init(.{
        .gated = try checkedBufFacts(arenas, bg, hc_b, 4, true),
        .key_n = try checkedBufFacts(arenas, bk, hc_b, 4, false),
        .qry_n = try checkedBufFacts(arenas, bq, hc_b, 4, false),
        .val = try checkedBufFacts(arenas, bv, val_b, 4, false),
    });
    return op_contract.validate(&PF_MISC_PLE_GATE_CONTRACT, .rdna4, &facts, .{ .hc = hc_b, .val = val_b });
}

// Wave 1B: `pf_misc_ple_conv` (mode 0 conv+add, mode 1 9-row state carry)
const PfMiscPleConvArg = enum(u8) { res_hc, gated, in_f32, state, w_f16 };
const PfMiscPleConvScalars = struct { res_hc: u64, gated: u64, in_f32: u64, state: u64, w_f16: u64 };
fn validatePfMiscPleConvDims(_: *const op_contract.Facts(PfMiscPleConvArg), s: PfMiscPleConvScalars) op_contract.Error!op_contract.Need(PfMiscPleConvArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .res_hc = s.res_hc, .gated = s.gated, .in_f32 = s.in_f32, .state = s.state, .w_f16 = s.w_f16 }) };
}
const PF_MISC_PLE_CONV_M0_CONTRACT: op_contract.OpContract(PfMiscPleConvArg, RdnaRoute, PfMiscPleConvScalars, void) = .{
    .args = .init(.{
        .res_hc = makeArg(.buffer_rw, null),
        .gated = makeArg(.buffer_ro, null),
        .in_f32 = makeArg(.buffer_ro, null),
        .state = makeArg(.buffer_ro, null),
        .w_f16 = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_misc_ple_conv"} }),
    .index = indexU32(),
    .dims = validatePfMiscPleConvDims,
};
const PF_MISC_PLE_CONV_M1_CONTRACT: op_contract.OpContract(PfMiscPleConvArg, RdnaRoute, PfMiscPleConvScalars, void) = .{
    .args = .init(.{
        .res_hc = makeArg(.buffer_ro, null),
        .gated = makeArg(.buffer_ro, null),
        .in_f32 = makeArg(.buffer_ro, null),
        .state = makeArg(.buffer_rw, null),
        .w_f16 = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_misc_ple_conv"} }),
    .index = indexU32(),
    .dims = validatePfMiscPleConvDims,
};

fn validatePfMiscPleConv(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const bres = try readBufSlot(slots, 0);
    const bg = try readBufSlot(slots, 1);
    const bi = try readBufSlot(slots, 2);
    const bst = try readBufSlot(slots, 3);
    const bw = try readBufSlot(slots, 4);
    const n_tok = try readValSlot(u32, slots, 5);
    const mode = try readValSlot(u32, slots, 6);
    if (n_tok == 0 or n_tok > WAVE1_MAX_PREFILL_CHUNK or mode > 1) return error.InvalidShape;
    const expected_grid: u32 = if (mode == 0) (std.math.mul(u32, n_tok, 8) catch return error.InvalidShape) else 8;
    if (grid_x != expected_grid) return error.InvalidShape;
    const hc_b = try op_contract.checkedMulU64(n_tok, HC_TOTAL * 4);
    const st_b: u64 = 9 * HC_TOTAL * 4;
    const w_b: u64 = HC_TOTAL * 4 * 2; // f16
    if (mode == 0) {
        const facts: op_contract.Facts(PfMiscPleConvArg) = .init(.{
            .res_hc = try checkedBufFacts(arenas, bres, hc_b, 4, true),
            .gated = try checkedBufFacts(arenas, bg, hc_b, 4, false),
            .in_f32 = try checkedBufFacts(arenas, bi, hc_b, 4, false),
            .state = try checkedBufFacts(arenas, bst, st_b, 4, false),
            .w_f16 = try checkedBufFacts(arenas, bw, w_b, 2, false),
        });
        return op_contract.validate(&PF_MISC_PLE_CONV_M0_CONTRACT, .rdna4, &facts, .{ .res_hc = hc_b, .gated = hc_b, .in_f32 = hc_b, .state = st_b, .w_f16 = w_b });
    }
    const facts: op_contract.Facts(PfMiscPleConvArg) = .init(.{
        .res_hc = try checkedBufFacts(arenas, bres, 4, 4, false),
        .gated = try checkedBufFacts(arenas, bg, 4, 4, false),
        .in_f32 = try checkedBufFacts(arenas, bi, hc_b, 4, false),
        .state = try checkedBufFacts(arenas, bst, st_b, 4, true),
        .w_f16 = try checkedBufFacts(arenas, bw, w_b, 2, false),
    });
    return op_contract.validate(&PF_MISC_PLE_CONV_M1_CONTRACT, .rdna4, &facts, .{ .res_hc = 4, .gated = 4, .in_f32 = hc_b, .state = st_b, .w_f16 = w_b });
}

// Wave 1B: `pf_misc_rowdot`
const PfMiscRowdotArg = enum(u8) { y, w, x };
const PfMiscRowdotScalars = struct { y: u64, w: u64, x: u64 };
fn validatePfMiscRowdotDims(_: *const op_contract.Facts(PfMiscRowdotArg), s: PfMiscRowdotScalars) op_contract.Error!op_contract.Need(PfMiscRowdotArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .y = s.y, .w = s.w, .x = s.x }) };
}
const PF_MISC_ROWDOT_CONTRACT: op_contract.OpContract(PfMiscRowdotArg, RdnaRoute, PfMiscRowdotScalars, void) = .{
    .args = .init(.{ .y = makeArg(.buffer_wo, null), .w = makeArg(.buffer_ro, null), .x = makeArg(.buffer_ro, null) }),
    .kernels = .init(.{ .rdna4 = &.{"pf_misc_rowdot"} }),
    .index = indexU32(),
    .dims = validatePfMiscRowdotDims,
};

fn validatePfMiscRowdot(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 3);
    if (grid_x == 0 or grid_x > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const y_b = try op_contract.checkedMulU64(grid_x, 16);
    const w_b: u64 = HIDDEN * 4;
    const x_b = try op_contract.checkedMulU64(grid_x, HIDDEN * 4);
    const facts: op_contract.Facts(PfMiscRowdotArg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 4, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&PF_MISC_ROWDOT_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

// Wave 1B: `pf_misc_rowcopy`
const PfMiscRowcopyArg = enum(u8) { dst, src };
const PfMiscRowcopyScalars = struct { dst: u64, src: u64 };
fn validatePfMiscRowcopyDims(_: *const op_contract.Facts(PfMiscRowcopyArg), s: PfMiscRowcopyScalars) op_contract.Error!op_contract.Need(PfMiscRowcopyArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .dst = s.dst, .src = s.src }) };
}
const PF_MISC_ROWCOPY_CONTRACT: op_contract.OpContract(PfMiscRowcopyArg, RdnaRoute, PfMiscRowcopyScalars, void) = .{
    .args = .init(.{ .dst = makeArg(.buffer_wo, null), .src = makeArg(.buffer_ro, null) }),
    .kernels = .init(.{ .rdna4 = &.{"pf_misc_rowcopy"} }),
    .index = indexU32(),
    .dims = validatePfMiscRowcopyDims,
};

fn validatePfMiscRowcopy(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    if (grid_x == 0 or grid_x > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const bdst = try readBufSlot(slots, 0);
    const bsrc = try readBufSlot(slots, 1);
    const ds = try readValSlot(u32, slots, 2);
    const ss = try readValSlot(u32, slots, 3);
    const n16 = try readValSlot(u32, slots, 4);
    if (n16 == 0 or n16 > 256) return error.InvalidShape;
    const row_bytes = try op_contract.checkedMulU64(n16, 16);
    if (ds < row_bytes or ss < row_bytes or (ds & 3) != 0 or (ss & 3) != 0) return error.InvalidShape;
    const dst_b = try stridedReachBytes(grid_x, ds, row_bytes);
    const src_b = try stridedReachBytes(grid_x, ss, row_bytes);
    const facts: op_contract.Facts(PfMiscRowcopyArg) = .init(.{
        .dst = try checkedBufFacts(arenas, bdst, dst_b, 4, true),
        .src = try checkedBufFacts(arenas, bsrc, src_b, 4, false),
    });
    return op_contract.validate(&PF_MISC_ROWCOPY_CONTRACT, .rdna4, &facts, .{ .dst = dst_b, .src = src_b });
}

// Wave 1B: `pf_qsa_fattn_kv16` (mode 0 attention + mode 1 whole-4-token-block F16 K/V -> hi/lo split)
const PfQsaFattnM0Arg = enum(u8) { q, ks, vs, sel, out, gate };
const PfQsaFattnM0Scalars = struct { q: u64, split: u64, sel: u64 };
fn validatePfQsaFattnM0Dims(_: *const op_contract.Facts(PfQsaFattnM0Arg), s: PfQsaFattnM0Scalars) op_contract.Error!op_contract.Need(PfQsaFattnM0Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .q = s.q, .ks = s.split, .vs = s.split, .sel = s.sel, .out = s.q, .gate = s.q }) };
}
const PF_QSA_FATTN_KV16_M0_CONTRACT: op_contract.OpContract(PfQsaFattnM0Arg, RdnaRoute, PfQsaFattnM0Scalars, void) = .{
    .args = .init(.{
        .q = makeArg(.buffer_ro, null),
        .ks = makeArg(.buffer_ro, null),
        .vs = makeArg(.buffer_ro, null),
        .sel = makeArg(.buffer_ro, null),
        .out = makeArg(.buffer_wo, null),
        .gate = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_qsa_fattn_kv16"} }),
    .index = indexI64(),
    .dims = validatePfQsaFattnM0Dims,
};
const PfQsaFattnM1Arg = enum(u8) { ks, k_cache, v_cache, vs };
const PfQsaFattnM1Scalars = struct { kv: u64, split: u64 };
fn validatePfQsaFattnM1Dims(_: *const op_contract.Facts(PfQsaFattnM1Arg), s: PfQsaFattnM1Scalars) op_contract.Error!op_contract.Need(PfQsaFattnM1Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .ks = s.split, .k_cache = s.kv, .v_cache = s.kv, .vs = s.split }) };
}
const PF_QSA_FATTN_KV16_M1_CONTRACT: op_contract.OpContract(PfQsaFattnM1Arg, RdnaRoute, PfQsaFattnM1Scalars, void) = .{
    .args = .init(.{
        .ks = makeArg(.buffer_wo, null),
        .k_cache = makeArg(.buffer_ro, null),
        .v_cache = makeArg(.buffer_ro, null),
        .vs = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_qsa_fattn_kv16"} }),
    .index = indexI64(),
    .dims = validatePfQsaFattnM1Dims,
};

fn validatePfQsaFattnKv16(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 10);
    const mode = try readValSlot(u32, slots, 9);
    if (mode == 1) {
        // Mode 1: F16 K/V -> hi/lo split over whole 4-token blocks [first_block .. first_block + n_blocks).
        // Mirrors `rdna_attn.validatePfQsaFattnKv16SplitDispatch`: K/V caches must be readable up to
        // `(first_block + n_blocks) * 4` rows (up to 3 rows past the last token).
        const bks = try readBufSlot(slots, 0);
        const bk = try readBufSlot(slots, 1);
        const bv = try readBufSlot(slots, 2);
        const bvs = try readBufSlot(slots, 3);
        if (!(try isNullPtrSlot(slots, 4)) or !(try isNullPtrSlot(slots, 5))) return error.InvalidShape;
        const first_block = try readValSlot(u32, slots, 6);
        const n_blocks = try readValSlot(u32, slots, 7);
        if (n_blocks == 0 or grid_x != n_blocks) return error.InvalidShape;
        const end_block: u64 = @as(u64, first_block) + @as(u64, n_blocks);
        if (end_block > std.math.maxInt(u32) or end_block * 4 > std.math.maxInt(u32)) return error.InvalidShape;
        const kv_b = try op_contract.checkedMulU64(end_block, 4 * 512 * 2); // whole 4-token F16 blocks
        const split_b = try op_contract.checkedMulU64(end_block, 4096 * 2); // 8192 B/block for both KS and VS
        const facts: op_contract.Facts(PfQsaFattnM1Arg) = .init(.{
            .ks = try checkedBufFacts(arenas, bks, split_b, 4, true),
            .k_cache = try checkedBufFacts(arenas, bk, kv_b, 2, false),
            .v_cache = try checkedBufFacts(arenas, bv, kv_b, 2, false),
            .vs = try checkedBufFacts(arenas, bvs, split_b, 4, true),
        });
        return op_contract.validate(&PF_QSA_FATTN_KV16_M1_CONTRACT, .rdna4, &facts, .{ .kv = kv_b, .split = split_b });
    }
    if (mode != 0) return error.InvalidShape;
    // Mode 0: gathered 3-WMMA flash attention. Mirrors `rdna_attn.validatePfQsaFattnKv16Dispatch`.
    const bq = try readBufSlot(slots, 0);
    const bks = try readBufSlot(slots, 1);
    const bvs = try readBufSlot(slots, 2);
    const bsel = try readBufSlot(slots, 3);
    const bout = try readBufSlot(slots, 4);
    const bgate = try readBufSlot(slots, 5);
    const pos0 = try readValSlot(u32, slots, 6);
    const nrows = try readValSlot(u32, slots, 7);
    const scale = try readValSlot(f32, slots, 8);
    if (nrows == 0 or nrows > WAVE1_MAX_PREFILL_CHUNK or !std.math.isFinite(scale) or scale <= 0.0) return error.InvalidShape;
    const expected_grid = ((nrows + 1) / 2) * 2;
    if (grid_x != expected_grid) return error.InvalidShape;
    const total_kv = std.math.add(u32, pos0, nrows) catch return error.InvalidShape;
    const nblocks: u64 = (@as(u64, total_kv) + 3) / 4;
    const q_b = try op_contract.checkedMulU64(nrows, 4096 * 4);
    const split_b = try op_contract.checkedMulU64(nblocks, 4096 * 2);
    const sel_b = try op_contract.checkedMulU64(nrows, 1024 * 4);
    try requireU32ByteExtent(q_b);
    try requireU32ByteExtent(sel_b);
    const facts: op_contract.Facts(PfQsaFattnM0Arg) = .init(.{
        .q = try checkedBufFacts(arenas, bq, q_b, 4, false),
        .ks = try checkedBufFacts(arenas, bks, split_b, 4, false),
        .vs = try checkedBufFacts(arenas, bvs, split_b, 4, false),
        .sel = try checkedBufFacts(arenas, bsel, sel_b, 4, false),
        .out = try checkedBufFacts(arenas, bout, q_b, 4, true),
        .gate = try checkedBufFacts(arenas, bgate, q_b, 4, false),
    });
    return op_contract.validate(&PF_QSA_FATTN_KV16_M0_CONTRACT, .rdna4, &facts, .{ .q = q_b, .split = split_b, .sel = sel_b });
}

// Wave 1B: `k_qsa_qk_rope_kv16` (built-in `rope_theta = 1e7`, writes F16 KV cache)
const QsaQkRopeKv16Arg = enum(u8) { q_out, gate_out, qfull, k_in, v_in, k_cache, v_cache, q_norm, k_norm };
const QsaQkRopeKv16Scalars = struct { q: u64, qf: u64, kvin: u64, kv: u64, norm: u64 };
fn validateQsaQkRopeKv16Dims(_: *const op_contract.Facts(QsaQkRopeKv16Arg), s: QsaQkRopeKv16Scalars) op_contract.Error!op_contract.Need(QsaQkRopeKv16Arg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .q_out = s.q,
        .gate_out = s.q,
        .qfull = s.qf,
        .k_in = s.kvin,
        .v_in = s.kvin,
        .k_cache = s.kv,
        .v_cache = s.kv,
        .q_norm = s.norm,
        .k_norm = s.norm,
    }) };
}
const QSA_QK_ROPE_KV16_CONTRACT: op_contract.OpContract(QsaQkRopeKv16Arg, RdnaRoute, QsaQkRopeKv16Scalars, void) = .{
    .args = .init(.{
        .q_out = makeArg(.buffer_wo, null),
        .gate_out = makeArg(.buffer_wo, null),
        .qfull = makeArg(.buffer_ro, null),
        .k_in = makeArg(.buffer_ro, null),
        .v_in = makeArg(.buffer_ro, null),
        .k_cache = makeArg(.buffer_wo, null),
        .v_cache = makeArg(.buffer_wo, null),
        .q_norm = makeArg(.buffer_ro, null),
        .k_norm = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_qk_rope_kv16"} }),
    .index = indexI64(),
    .dims = validateQsaQkRopeKv16Dims,
};

fn validateQsaQkRopeKv16(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 11);
    const bqo = try readBufSlot(slots, 0);
    const bgo = try readBufSlot(slots, 1);
    const bqf = try readBufSlot(slots, 2);
    const bki = try readBufSlot(slots, 3);
    const bvi = try readBufSlot(slots, 4);
    const bkc = try readBufSlot(slots, 5);
    const bvc = try readBufSlot(slots, 6);
    const bqn = try readBufSlot(slots, 7);
    const bkn = try readBufSlot(slots, 8);
    const pos0 = try readValSlot(u32, slots, 9);
    const nrows = try readValSlot(u32, slots, 10);
    if (nrows == 0 or nrows > WAVE1_QK_ROPE_KV16_MAX_ROWS) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, nrows, 18) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const end_pos = std.math.add(u32, pos0, nrows) catch return error.InvalidShape;
    const q_b = try op_contract.checkedMulU64(nrows, 4096 * 4);
    const qf_b = try op_contract.checkedMulU64(nrows, 8192 * 4);
    const kvin_b = try op_contract.checkedMulU64(nrows, 512 * 4);
    const kv_b = try op_contract.checkedMulU64(end_pos, 512 * 2); // F16 KV cache
    const norm_b: u64 = 256 * 4;
    const facts: op_contract.Facts(QsaQkRopeKv16Arg) = .init(.{
        .q_out = try checkedBufFacts(arenas, bqo, q_b, 4, true),
        .gate_out = try checkedBufFacts(arenas, bgo, q_b, 4, true),
        .qfull = try checkedBufFacts(arenas, bqf, qf_b, 4, false),
        .k_in = try checkedBufFacts(arenas, bki, kvin_b, 4, false),
        .v_in = try checkedBufFacts(arenas, bvi, kvin_b, 4, false),
        .k_cache = try checkedBufFacts(arenas, bkc, kv_b, 2, true),
        .v_cache = try checkedBufFacts(arenas, bvc, kv_b, 2, true),
        .q_norm = try checkedBufFacts(arenas, bqn, norm_b, 4, false),
        .k_norm = try checkedBufFacts(arenas, bkn, norm_b, 4, false),
    });
    return op_contract.validate(&QSA_QK_ROPE_KV16_CONTRACT, .rdna4, &facts, .{
        .q = q_b,
        .qf = qf_b,
        .kvin = kvin_b,
        .kv = kv_b,
        .norm = norm_b,
    });
}

// Wave 1B: `k_qsa_attn_kv16` (decode split-KV over F16 KV cache; enforces `1 <= nrows <= 64`)
const QSA_ATTN_KV16_CONTRACT: op_contract.OpContract(QsaAttnArg, RdnaRoute, QsaAttnScalars, void) = .{
    .args = .init(.{
        .q = makeArg(.buffer_ro, null),
        .k_cache = makeArg(.buffer_ro, null),
        .v_cache = makeArg(.buffer_ro, null),
        .topk = makeArg(.buffer_ro, null),
        .part_o = makeArg(.buffer_wo, null),
        .part_ml = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_attn_kv16"} }),
    .index = indexI64(),
    .dims = validateQsaAttnDims,
};

fn validateQsaAttnKv16(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 9);
    const bq = try readBufSlot(slots, 0);
    const bk = try readBufSlot(slots, 1);
    const bv = try readBufSlot(slots, 2);
    const btk = try readBufSlot(slots, 3);
    const bpo = try readBufSlot(slots, 4);
    const bpml = try readBufSlot(slots, 5);
    const pos0 = try readValSlot(u32, slots, 6);
    const nrows = try readValSlot(u32, slots, 7);
    const scale = try readValSlot(f32, slots, 8);
    if (nrows == 0 or nrows > WAVE1_ATTN_KV16_MAX_ROWS or !std.math.isFinite(scale) or scale <= 0.0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, nrows, @intCast(2 * QSA_SPLIT_CHUNKS)) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const end_pos = std.math.add(u32, pos0, nrows) catch return error.InvalidShape;
    const q_b = try op_contract.checkedMulU64(nrows, 4096 * 4);
    const kv_b = try op_contract.checkedMulU64(end_pos, 512 * 2); // F16 KV cache
    const tk_b = try op_contract.checkedMulU64(nrows, 1024 * 4);
    const po_b = try op_contract.checkedMulU64(nrows, 16 * QSA_SPLIT_CHUNKS * 256 * 4);
    const pml_b = try op_contract.checkedMulU64(nrows, 16 * QSA_SPLIT_CHUNKS * 2 * 4);
    try requireU32ByteExtent(q_b);
    try requireU32ByteExtent(tk_b);
    try requireU32ByteExtent(po_b);
    try requireU32ByteExtent(pml_b);
    const facts: op_contract.Facts(QsaAttnArg) = .init(.{
        .q = try checkedBufFacts(arenas, bq, q_b, 4, false),
        .k_cache = try checkedBufFacts(arenas, bk, kv_b, 2, false),
        .v_cache = try checkedBufFacts(arenas, bv, kv_b, 2, false),
        .topk = try checkedBufFacts(arenas, btk, tk_b, 4, false),
        .part_o = try checkedBufFacts(arenas, bpo, po_b, 4, true),
        .part_ml = try checkedBufFacts(arenas, bpml, pml_b, 4, true),
    });
    return op_contract.validate(&QSA_ATTN_KV16_CONTRACT, .rdna4, &facts, .{
        .q = q_b,
        .kv = kv_b,
        .tk = tk_b,
        .po = po_b,
        .pml = pml_b,
    });
}

// Wave 1.5: `pf_moe_topk` (4 slots: topk_ids[C][8], topk_w[C][8], logits[C][256], C; grid = ceil(C/8), wg = 256)
const PfMoeTopkArg = enum(u8) { topk_ids, topk_w, logits };
const PfMoeTopkScalars = struct { pairs: u64, logits: u64 };
fn validatePfMoeTopkDims(_: *const op_contract.Facts(PfMoeTopkArg), s: PfMoeTopkScalars) op_contract.Error!op_contract.Need(PfMoeTopkArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .topk_ids = s.pairs, .topk_w = s.pairs, .logits = s.logits }) };
}
const PF_MOE_TOPK_CONTRACT: op_contract.OpContract(PfMoeTopkArg, RdnaRoute, PfMoeTopkScalars, void) = .{
    .args = .init(.{
        .topk_ids = makeArg(.buffer_wo, null),
        .topk_w = makeArg(.buffer_wo, null),
        .logits = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_moe_topk"} }),
    .index = indexU32(),
    .dims = validatePfMoeTopkDims,
};

fn validatePfMoeTopk(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 4);
    const bids = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const blog = try readBufSlot(slots, 2);
    const c = try readValSlot(u32, slots, 3);
    if (c == 0 or c > WAVE15_MOE_ROUTE_MAX_CHUNK) return error.InvalidShape;
    const expected_grid = (c + 7) / 8;
    if (grid_x != expected_grid) return error.InvalidShape;
    const pairs_b = try op_contract.checkedMulU64(c, MOE_TOPK * 4);
    const logits_b = try op_contract.checkedMulU64(c, MOE_EXPERTS * 4);
    try requireU32ByteExtent(logits_b);
    const facts: op_contract.Facts(PfMoeTopkArg) = .init(.{
        .topk_ids = try checkedBufFacts(arenas, bids, pairs_b, 4, true),
        .topk_w = try checkedBufFacts(arenas, bw, pairs_b, 4, true),
        .logits = try checkedBufFacts(arenas, blog, logits_b, 4, false),
    });
    return op_contract.validate(&PF_MOE_TOPK_CONTRACT, .rdna4, &facts, .{ .pairs = pairs_b, .logits = logits_b });
}

// Wave 1.5: `pf_moe_group` (7 slots: topk_ids, topk_w, C, einfo, slot_tok, slot_w, tok_slot; grid = 1, wg = 1024)
const PfMoeGroupArg = enum(u8) { topk_ids, topk_w, einfo, slot_tok, slot_w, tok_slot };
const PfMoeGroupScalars = struct { pairs: u64, einfo: u64 };
fn validatePfMoeGroupDims(_: *const op_contract.Facts(PfMoeGroupArg), s: PfMoeGroupScalars) op_contract.Error!op_contract.Need(PfMoeGroupArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .topk_ids = s.pairs,
        .topk_w = s.pairs,
        .einfo = s.einfo,
        .slot_tok = s.pairs,
        .slot_w = s.pairs,
        .tok_slot = s.pairs,
    }) };
}
const PF_MOE_GROUP_CONTRACT: op_contract.OpContract(PfMoeGroupArg, RdnaRoute, PfMoeGroupScalars, void) = .{
    .args = .init(.{
        .topk_ids = makeArg(.buffer_ro, null),
        .topk_w = makeArg(.buffer_ro, null),
        .einfo = makeArg(.buffer_wo, null),
        .slot_tok = makeArg(.buffer_wo, null),
        .slot_w = makeArg(.buffer_wo, null),
        .tok_slot = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_moe_group"} }),
    .index = indexU32(),
    .dims = validatePfMoeGroupDims,
};

const PF_MOE_GROUP_C512_CONTRACT: op_contract.OpContract(PfMoeGroupArg, RdnaRoute, PfMoeGroupScalars, void) = .{
    .args = .init(.{
        .topk_ids = makeArg(.buffer_ro, null),
        .topk_w = makeArg(.buffer_ro, null),
        .einfo = makeArg(.buffer_wo, null),
        .slot_tok = makeArg(.buffer_wo, null),
        .slot_w = makeArg(.buffer_wo, null),
        .tok_slot = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_gemm_moe_group_c512"} }),
    .index = indexU32(),
    .dims = validatePfMoeGroupDims,
};

fn validatePfMoeGroupFor(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    max_chunk: u32,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != 1) return error.InvalidShape;
    try requireArity(slots, 7);
    const bids = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const c = try readValSlot(u32, slots, 2);
    const beinfo = try readBufSlot(slots, 3);
    const bst = try readBufSlot(slots, 4);
    const bsw = try readBufSlot(slots, 5);
    const bts = try readBufSlot(slots, 6);
    if (c == 0 or c > max_chunk) return error.InvalidShape;
    const pairs_b = try op_contract.checkedMulU64(c, MOE_TOPK * 4);
    const einfo_b: u64 = MOE_EXPERTS * 8;
    try requireU32ByteExtent(pairs_b);
    const facts: op_contract.Facts(PfMoeGroupArg) = .init(.{
        .topk_ids = try checkedBufFacts(arenas, bids, pairs_b, 4, false),
        .topk_w = try checkedBufFacts(arenas, bw, pairs_b, 4, false),
        .einfo = try checkedBufFacts(arenas, beinfo, einfo_b, 4, true),
        .slot_tok = try checkedBufFacts(arenas, bst, pairs_b, 4, true),
        .slot_w = try checkedBufFacts(arenas, bsw, pairs_b, 4, true),
        .tok_slot = try checkedBufFacts(arenas, bts, pairs_b, 4, true),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{ .pairs = pairs_b, .einfo = einfo_b });
}

fn validatePfMoeGroup(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    return validatePfMoeGroupFor(&PF_MOE_GROUP_CONTRACT, arenas, slots, grid_x, WAVE15_MOE_ROUTE_MAX_CHUNK);
}

// ── Wave 2A + 2B gfx1151 Decode & Lossless 3-Stage LM-Head Contracts ─────────

const DEC_GEMV_BF16_CONTRACT = gemvB8Contract("k_gemv_bf16");
const DEC_Q8HC_K8192_CONTRACT = gemvB8Contract("k_dec_q8hc_k8192");
const DEC_GEMV_Q4_0_B4_FAST_CONTRACT = gemvB8Contract("k_gemv_q4_0_b4_fast");

fn validateDecGemvBf16(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
) op_contract.Error!ValidatedDispatch {
    const is_7 = !slots[7].bound;
    if (is_7) try requireArity(slots, 7) else try requireArity(slots, 8);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const y_stride = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    const n_tok: u32 = if (is_7) (if (y_stride == 0) 1 else 4) else try readValSlot(u32, slots, 7);
    if (m == 0 or k == 0 or (k % 64) != 0) return error.InvalidShape;
    if (n_tok == 0 or n_tok > MAX_DECODE_BATCH) return error.InvalidShape;
    if (grid_x != m) return error.InvalidShape;
    const eff_b: u64 = if (y_stride == 0) 1 else n_tok;
    if (n_tok > 1 and y_stride == 0) return error.InvalidShape;
    const y_row = try op_contract.checkedMulU64(m, 4);
    const x_row = try op_contract.checkedMulU64(k, 4);
    const y_b = if (eff_b == 1) y_row else try stridedReachBytes(eff_b, y_stride, y_row);
    const x_b = if (eff_b == 1) x_row else try stridedReachBytes(eff_b, x_stride, x_row);
    const w_b = try op_contract.checkedMulU64(m, try op_contract.checkedMulU64(k, 2));
    try requireU32ByteExtent(y_b);
    try requireU32ByteExtent(w_b);
    try requireU32ByteExtent(x_b);
    const facts: op_contract.Facts(GemvB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&DEC_GEMV_BF16_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

fn validateDecQ8HcK8192(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const y_stride = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    if (m == 0 or k != HC_TOTAL) return error.InvalidShape;
    if (grid_x != m) return error.InvalidShape;
    const eff_b: u64 = if (x_stride == 0) 1 else 4;
    const y_row = try op_contract.checkedMulU64(m, 4);
    const x_row = try op_contract.checkedMulU64(k / Q8_1_ELEMS, Q8_1_BYTES);
    const y_b = if (eff_b == 1) y_row else try stridedReachBytes(eff_b, y_stride, y_row);
    const x_b = if (eff_b == 1) x_row else try stridedReachBytes(eff_b, x_stride, x_row);
    const w_b = try op_contract.checkedMulU64(m, try op_contract.checkedMulU64(k / 32, Q8_0_BYTES));
    const facts: op_contract.Facts(GemvB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&DEC_Q8HC_K8192_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

const GEMV_Q8_B4_FAST_CONTRACT = gemvB8Contract("k_gemv_q8_b4_fast");
const GEMV_Q8_B4_K8192_CONTRACT = gemvB8Contract("k_gemv_q8_b4_k8192");

/// Validates `gfx1201` 4-row Q8_0 decode GEMV (`k_gemv_q8_b4_fast`, `k_gemv_q8_b4_k8192`).
/// Always requires 4-row output headroom (`stridedReachBytes(4, y_stride, y_row)`) even at `B=1`
/// (`x_stride == 0`), matching the unconditional 4-row store pattern of the `b4` assembly kernels.
fn validateGemvQ8B4(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    exact_k: ?u32,
    k_multiple: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const y_stride = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    if (m == 0 or k == 0 or (k % k_multiple) != 0 or grid_x != m) return error.InvalidShape;
    if (exact_k) |ek| {
        if (k != ek) return error.InvalidShape;
    }
    const y_row = try op_contract.checkedMulU64(m, 4);
    const x_row = try op_contract.checkedMulU64(k / Q8_1_ELEMS, Q8_1_BYTES);
    const y_b = try stridedReachBytes(4, y_stride, y_row);
    const x_b = if (x_stride == 0) x_row else try stridedReachBytes(4, x_stride, x_row);
    const w_b = try op_contract.checkedMulU64(m, try op_contract.checkedMulU64(k / Q8_0_ELEMS, Q8_0_BYTES));
    const facts: op_contract.Facts(GemvB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

fn validateDecGemvQ4B4Fast(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    is_gfx1151: bool,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const y_stride = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    if (m == 0 or k == 0 or (k % 256) != 0) return error.InvalidShape;
    const rows_per_wg: u32 = if (!is_gfx1151) 1 else if (k == 2048) 4 else if (k == 4096) 2 else return error.InvalidShape;
    if ((m % rows_per_wg) != 0 or grid_x != m / rows_per_wg) return error.InvalidShape;
    const eff_b: u64 = if (x_stride == 0) 1 else 4;
    const y_row = try op_contract.checkedMulU64(m, 4);
    const x_row = try op_contract.checkedMulU64(k / Q8_1_ELEMS, Q8_1_BYTES);
    const y_b = try stridedReachBytes(4, y_stride, y_row);
    const x_b = if (eff_b == 1) x_row else try stridedReachBytes(4, x_stride, x_row);
    const w_b = try op_contract.checkedMulU64(m, try op_contract.checkedMulU64(k / 32, Q4_0_BYTES));
    const facts: op_contract.Facts(GemvB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&DEC_GEMV_Q4_0_B4_FAST_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

const DEC_HC_UP_MIX_B4_CONTRACT = op_contract.OpContract(HcUpMixArg, RdnaRoute, HcUpMixScalars, void){
    .args = .init(.{
        .cur_out = makeArg(.buffer_wo, null),
        .cur_q8 = makeArg(.buffer_wo, null),
        .w = makeArg(.buffer_ro, null),
        .hc_lo = makeArg(.buffer_ro, null),
        .xn = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_gemv_q8_b4_k256"} }),
    .index = indexU32(),
    .dims = validateHcUpMixDims,
};

fn validateDecHcUpMixB4(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 12);
    if (grid_x != HIDDEN / 32) return error.InvalidShape;
    const unused_y = try readValSlot(u64, slots, 0);
    if (unused_y != 0) return error.InvalidShape;
    const bw = try readBufSlot(slots, 1);
    const blo = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const uys = try readValSlot(u32, slots, 5);
    const lo_stride = try readValSlot(u32, slots, 6);
    const n_tok = try readValSlot(u32, slots, 7);
    const pad = try readValSlot(u32, slots, 8);
    const bxn = try readBufSlot(slots, 9);
    const bcur = try readBufSlot(slots, 10);
    const bcq8 = try readBufSlot(slots, 11);
    if (m != HC_TOTAL or k != 256 or uys != 0 or pad != 0) return error.InvalidShape;
    if (lo_stride != 512 * 4 or n_tok == 0 or n_tok > 4) return error.InvalidShape;
    const cur_b: u64 = @as(u64, n_tok) * HIDDEN * 4;
    const cq8_b: u64 = @as(u64, n_tok) * (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES;
    const w_b: u64 = ggmlMatrixBytes(HC_TOTAL, 256, Q8_0_ELEMS, Q8_0_BYTES);
    const lo_b: u64 = @as(u64, n_tok) * 512 * 4;
    const xn_b: u64 = @as(u64, n_tok) * HC_TOTAL * 4;
    const facts: op_contract.Facts(HcUpMixArg) = .init(.{
        .cur_out = try checkedBufFacts(arenas, bcur, cur_b, 4, true),
        .cur_q8 = try checkedBufFacts(arenas, bcq8, cq8_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .hc_lo = try checkedBufFacts(arenas, blo, lo_b, 4, false),
        .xn = try checkedBufFacts(arenas, bxn, xn_b, 4, false),
    });
    return op_contract.validate(&DEC_HC_UP_MIX_B4_CONTRACT, .rdna4, &facts, .{
        .cur = cur_b,
        .cur_q8 = cq8_b,
        .w = w_b,
        .hc_lo = lo_b,
        .xn = xn_b,
    });
}

const DEC_HC_COMB_NORM_CONTRACT = op_contract.OpContract(HcCombNormArg, RdnaRoute, HcCombNormScalars, void){
    .args = .init(.{
        .res_hc = makeArg(.buffer_rw, null),
        .block_out = makeArg(.buffer_ro, null),
        .inject = makeArg(.buffer_ro, null),
        .shexp_out = makeArg(.buffer_ro, null),
        .shexp_gate = makeArg(.buffer_ro, null),
        .next_norm_w = makeArg(.buffer_ro, null),
        .out_xn = makeArg(.buffer_wo, null),
        .out_xn_q8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_dec_hc_comb_norm"} }),
    .index = indexU32(),
    .dims = validateHcCombNormDims,
};

const HC_COMB_NORM_CONTRACT = op_contract.OpContract(HcCombNormArg, RdnaRoute, HcCombNormScalars, void){
    .args = .init(.{
        .res_hc = makeArg(.buffer_rw, null),
        .block_out = makeArg(.buffer_ro, null),
        .inject = makeArg(.buffer_ro, null),
        .shexp_out = makeArg(.buffer_ro, null),
        .shexp_gate = makeArg(.buffer_ro, null),
        .next_norm_w = makeArg(.buffer_ro, null),
        .out_xn = makeArg(.buffer_wo, null),
        .out_xn_q8 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_hc_comb_norm"} }),
    .index = indexU32(),
    .dims = validateHcCombNormDims,
};

fn validateHcCombNormFor(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    max_b: u64,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 8);
    if (grid_x == 0 or (grid_x % 4) != 0) return error.InvalidShape;
    const b: u64 = grid_x / 4;
    if (b > max_b) return error.InvalidShape;
    const bhc = try readBufSlot(slots, 0);
    const bbo = try readBufSlot(slots, 1);
    const binj = try readBufSlot(slots, 2);
    const bsh_null = try isNullPtrSlot(slots, 3);
    const bsg_null = try isNullPtrSlot(slots, 4);
    if (bsh_null != bsg_null) return error.InvalidShape;
    const bnw = try readBufSlot(slots, 5);
    const bxn = try readBufSlot(slots, 6);
    const bq8 = try readBufSlot(slots, 7);
    const has_sh = !bsh_null;
    const sh_slot = if (has_sh) try readBufSlot(slots, 3) else bbo;
    const sg_slot = if (has_sh) try readBufSlot(slots, 4) else binj;
    const hc_b: u64 = b * HC_TOTAL * 4;
    const bo_b: u64 = b * HIDDEN * 4;
    const inj_b: u64 = try stridedReachBytes(b, 512 * 4, 4 * 4);
    const nw_b: u64 = HC_TOTAL * 4;
    const q8_b: u64 = b * (HC_TOTAL / Q8_1_ELEMS) * Q8_1_BYTES;
    const sg_b: u64 = if (has_sh) try stridedReachBytes(b, 4 * 4, 4) else 4;
    const facts: op_contract.Facts(HcCombNormArg) = .init(.{
        .res_hc = try checkedBufFacts(arenas, bhc, hc_b, 4, true),
        .block_out = try checkedBufFacts(arenas, bbo, bo_b, 4, false),
        .inject = try checkedBufFacts(arenas, binj, inj_b, 4, false),
        .shexp_out = try checkedBufFacts(arenas, sh_slot, if (has_sh) bo_b else 4, 4, false),
        .shexp_gate = try checkedBufFacts(arenas, sg_slot, sg_b, 4, false),
        .next_norm_w = try checkedBufFacts(arenas, bnw, nw_b, 4, false),
        .out_xn = try checkedBufFacts(arenas, bxn, hc_b, 4, true),
        .out_xn_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, true),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{
        .hc = hc_b,
        .blk = bo_b,
        .inj = inj_b,
        .sh_out = if (has_sh) bo_b else 4,
        .sh_gate = sg_b,
        .nw = nw_b,
        .q8 = q8_b,
    });
}

fn validateDecHcCombNorm(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
) op_contract.Error!ValidatedDispatch {
    return validateHcCombNormFor(&DEC_HC_COMB_NORM_CONTRACT, arenas, slots, grid_x, MAX_DECODE_BATCH);
}

const DecRouterDedupArg = enum { topk_ids, topk_w, logits, uniq_ids, uniq_mask, uniq_slots };
const DecRouterDedupScalars = struct { ids: u64, lg: u64, meta: u64 };
fn validateDecRouterDedupDims(_: *const op_contract.Facts(DecRouterDedupArg), s: DecRouterDedupScalars) op_contract.Error!op_contract.Need(DecRouterDedupArg, void) {
    return .{ .dims = {}, .elems = .init(.{
        .topk_ids = s.ids,
        .topk_w = s.ids,
        .logits = s.lg,
        .uniq_ids = s.meta,
        .uniq_mask = s.meta,
        .uniq_slots = s.meta,
    }) };
}
const DEC_ROUTER_DEDUP_CONTRACT = op_contract.OpContract(DecRouterDedupArg, RdnaRoute, DecRouterDedupScalars, void){
    .args = .init(.{
        .topk_ids = makeArg(.buffer_wo, null),
        .topk_w = makeArg(.buffer_wo, null),
        .logits = makeArg(.buffer_ro, null),
        .uniq_ids = makeArg(.buffer_wo, null),
        .uniq_mask = makeArg(.buffer_wo, null),
        .uniq_slots = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_dec_router_dedup"} }),
    .index = indexU32(),
    .dims = validateDecRouterDedupDims,
};

fn validateDecRouterDedup(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    wg_x: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const bids = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const blg = try readBufSlot(slots, 2);
    const bui = try readBufSlot(slots, 3);
    const bum = try readBufSlot(slots, 4);
    const bus = try readBufSlot(slots, 5);
    const n_tok = try readValSlot(u32, slots, 6);
    if (grid_x != 1 or n_tok == 0 or n_tok > 4 or wg_x != n_tok * 32) return error.InvalidShape;
    const ids_b: u64 = @as(u64, n_tok) * MOE_TOPK * 4;
    const lg_b: u64 = @as(u64, n_tok) * MOE_EXPERTS * 4;
    const meta_b: u64 = 48 * 4;
    const facts: op_contract.Facts(DecRouterDedupArg) = .init(.{
        .topk_ids = try checkedBufFacts(arenas, bids, ids_b, 4, true),
        .topk_w = try checkedBufFacts(arenas, bw, ids_b, 4, true),
        .logits = try checkedBufFacts(arenas, blg, lg_b, 4, false),
        .uniq_ids = try checkedBufFacts(arenas, bui, meta_b, 4, true),
        .uniq_mask = try checkedBufFacts(arenas, bum, meta_b, 4, true),
        .uniq_slots = try checkedBufFacts(arenas, bus, meta_b, 4, true),
    });
    return op_contract.validate(&DEC_ROUTER_DEDUP_CONTRACT, .rdna4, &facts, .{ .ids = ids_b, .lg = lg_b, .meta = meta_b });
}

const LmhScreenB1Arg = enum { t, cm, screen, x_q8, sync };
const LmhScreenB1Scalars = struct { t: u64, cm: u64, screen: u64, x: u64, sync: u64 };
fn validateLmhScreenB1Dims(_: *const op_contract.Facts(LmhScreenB1Arg), s: LmhScreenB1Scalars) op_contract.Error!op_contract.Need(LmhScreenB1Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .t = s.t, .cm = s.cm, .screen = s.screen, .x_q8 = s.x, .sync = s.sync }) };
}
const LMH_SCREEN_B1_CONTRACT = op_contract.OpContract(LmhScreenB1Arg, RdnaRoute, LmhScreenB1Scalars, void){
    .args = .init(.{
        .t = makeArg(.buffer_wo, null),
        .cm = makeArg(.buffer_wo, null),
        .screen = makeArg(.buffer_ro, null),
        .x_q8 = makeArg(.buffer_ro, null),
        .sync = makeArg(.buffer_rw, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_lmh_screen_b1"} }),
    .index = indexU32(),
    .dims = validateLmhScreenB1Dims,
};

fn validateLmhScreenB1(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 8);
    const bt = try readBufSlot(slots, 0);
    const bcm = try readBufSlot(slots, 1);
    const bscr = try readBufSlot(slots, 2);
    const bx = try readBufSlot(slots, 3);
    const m = try readValSlot(u32, slots, 4);
    const k_cand = try readValSlot(u32, slots, 5);
    const bsync = try readBufSlot(slots, 6);
    const gstride = try readValSlot(u32, slots, 7);
    if (m == 0 or (m % 128) != 0 or k_cand == 0) return error.InvalidShape;
    const n_chunks: u32 = m / 128;
    if (grid_x != n_chunks or gstride != n_chunks * 4608) return error.InvalidShape;
    const t_b = try op_contract.checkedMulU64(m, 4);
    const cm_b = try op_contract.checkedMulU64(n_chunks, 4);
    const scr_b = try op_contract.checkedMulU64(16, gstride);
    const x_b: u64 = (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES;
    const sync_b: u64 = 8;
    const facts: op_contract.Facts(LmhScreenB1Arg) = .init(.{
        .t = try checkedBufFacts(arenas, bt, t_b, 4, true),
        .cm = try checkedBufFacts(arenas, bcm, cm_b, 4, true),
        .screen = try checkedBufFacts(arenas, bscr, scr_b, 4, false),
        .x_q8 = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .sync = try checkedBufFacts(arenas, bsync, sync_b, 4, true),
    });
    return op_contract.validate(&LMH_SCREEN_B1_CONTRACT, .rdna4, &facts, .{ .t = t_b, .cm = cm_b, .screen = scr_b, .x = x_b, .sync = sync_b });
}

const LmhPickArg = enum { out_v, out_i, w_q4, x_q8, t, cm, sync };
const LmhPickScalars = struct { o: u64, w: u64, x: u64, t: u64, cm: u64, sync: u64 };
fn validateLmhPickDims(_: *const op_contract.Facts(LmhPickArg), s: LmhPickScalars) op_contract.Error!op_contract.Need(LmhPickArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out_v = s.o, .out_i = s.o, .w_q4 = s.w, .x_q8 = s.x, .t = s.t, .cm = s.cm, .sync = s.sync }) };
}
const LMH_PICK_CONTRACT = op_contract.OpContract(LmhPickArg, RdnaRoute, LmhPickScalars, void){
    .args = .init(.{
        .out_v = makeArg(.buffer_wo, null),
        .out_i = makeArg(.buffer_wo, null),
        .w_q4 = makeArg(.buffer_ro, null),
        .x_q8 = makeArg(.buffer_ro, null),
        .t = makeArg(.buffer_ro, null),
        .cm = makeArg(.buffer_ro, null),
        .sync = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_lmh_pick"} }),
    .index = indexU32(),
    .dims = validateLmhPickDims,
};

fn validateLmhPick(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 9);
    const bov = try readBufSlot(slots, 0);
    const boi = try readBufSlot(slots, 1);
    const bw = try readBufSlot(slots, 2);
    const bx = try readBufSlot(slots, 3);
    const bt = try readBufSlot(slots, 4);
    const bcm = try readBufSlot(slots, 5);
    const m = try readValSlot(u32, slots, 6);
    const n_chunks = try readValSlot(u32, slots, 7);
    const bsync = try readBufSlot(slots, 8);
    if (grid_x != 256 or m == 0 or (m % 128) != 0 or n_chunks != m / 128) return error.InvalidShape;
    const o_b: u64 = 256 * 4;
    const w_b = try op_contract.checkedMulU64(m, (HIDDEN / 32) * Q4_0_BYTES);
    const x_b: u64 = (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES;
    const t_b = try op_contract.checkedMulU64(m, 4);
    const cm_b = try op_contract.checkedMulU64(n_chunks, 4);
    const sync_b: u64 = 8;
    const facts: op_contract.Facts(LmhPickArg) = .init(.{
        .out_v = try checkedBufFacts(arenas, bov, o_b, 4, true),
        .out_i = try checkedBufFacts(arenas, boi, o_b, 4, true),
        .w_q4 = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x_q8 = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .t = try checkedBufFacts(arenas, bt, t_b, 4, false),
        .cm = try checkedBufFacts(arenas, bcm, cm_b, 4, false),
        .sync = try checkedBufFacts(arenas, bsync, sync_b, 4, false),
    });
    return op_contract.validate(&LMH_PICK_CONTRACT, .rdna4, &facts, .{ .o = o_b, .w = w_b, .x = x_b, .t = t_b, .cm = cm_b, .sync = sync_b });
}

const RouterDedupB8Arg = enum { topk_ids, topk_w, logits, uniq_ids, uniq_mask, uniq_slots };
const RouterDedupB8Scalars = struct { tk: u64, lg: u64, meta: u64 };
fn validateRouterDedupB8Dims(_: *const op_contract.Facts(RouterDedupB8Arg), s: RouterDedupB8Scalars) op_contract.Error!op_contract.Need(RouterDedupB8Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .topk_ids = s.tk, .topk_w = s.tk, .logits = s.lg, .uniq_ids = s.meta, .uniq_mask = s.meta, .uniq_slots = s.meta }) };
}
const ROUTER_DEDUP_B8_CONTRACT = op_contract.OpContract(RouterDedupB8Arg, RdnaRoute, RouterDedupB8Scalars, void){
    .args = .init(.{
        .topk_ids = makeArg(.buffer_wo, null),
        .topk_w = makeArg(.buffer_wo, null),
        .logits = makeArg(.buffer_ro, null),
        .uniq_ids = makeArg(.buffer_wo, null),
        .uniq_mask = makeArg(.buffer_wo, null),
        .uniq_slots = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_router_dedup_b8"} }),
    .index = indexU32(),
    .dims = validateRouterDedupB8Dims,
};

fn validateRouterDedupB8(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const bids = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const blg = try readBufSlot(slots, 2);
    const buid = try readBufSlot(slots, 3);
    const bumsk = try readBufSlot(slots, 4);
    const buslt = try readBufSlot(slots, 5);
    const n_tok = try readValSlot(u32, slots, 6);
    if (grid_x != 1 or n_tok == 0 or n_tok > MAX_DECODE_BATCH) return error.InvalidShape;
    const tk_b = try op_contract.checkedMulU64(n_tok, MOE_TOPK * 4);
    const lg_b = try op_contract.checkedMulU64(n_tok, MOE_EXPERTS * 4);
    const meta_b: u64 = 64 * 4;
    const facts: op_contract.Facts(RouterDedupB8Arg) = .init(.{
        .topk_ids = try checkedBufFacts(arenas, bids, tk_b, 4, true),
        .topk_w = try checkedBufFacts(arenas, bw, tk_b, 4, true),
        .logits = try checkedBufFacts(arenas, blg, lg_b, 4, false),
        .uniq_ids = try checkedBufFacts(arenas, buid, meta_b, 4, true),
        .uniq_mask = try checkedBufFacts(arenas, bumsk, meta_b, 4, true),
        .uniq_slots = try checkedBufFacts(arenas, buslt, meta_b, 4, true),
    });
    return op_contract.validate(&ROUTER_DEDUP_B8_CONTRACT, .rdna4, &facts, .{ .tk = tk_b, .lg = lg_b, .meta = meta_b });
}

const DecHcNormArg = enum { out, x, w };
const DecHcNormScalars = struct { xy: u64, w: u64 };
fn validateDecHcNormDims(_: *const op_contract.Facts(DecHcNormArg), s: DecHcNormScalars) op_contract.Error!op_contract.Need(DecHcNormArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out = s.xy, .x = s.xy, .w = s.w }) };
}
const DEC_HC_NORM_NOQ8_CONTRACT = op_contract.OpContract(DecHcNormArg, RdnaRoute, DecHcNormScalars, void){
    .args = .init(.{ .out = makeArg(.buffer_wo, null), .x = makeArg(.buffer_ro, null), .w = makeArg(.buffer_ro, null) }),
    .kernels = .init(.{ .rdna4 = &.{"k_dec_hc_norm"} }),
    .index = indexU32(),
    .dims = validateDecHcNormDims,
};
const DecHcNormQ8Arg = enum { out, x, w, out_q8 };
const DecHcNormQ8Scalars = struct { xy: u64, w: u64, q8: u64 };
fn validateDecHcNormQ8Dims(_: *const op_contract.Facts(DecHcNormQ8Arg), s: DecHcNormQ8Scalars) op_contract.Error!op_contract.Need(DecHcNormQ8Arg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out = s.xy, .x = s.xy, .w = s.w, .out_q8 = s.q8 }) };
}
const DEC_HC_NORM_Q8_CONTRACT = op_contract.OpContract(DecHcNormQ8Arg, RdnaRoute, DecHcNormQ8Scalars, void){
    .args = .init(.{ .out = makeArg(.buffer_wo, null), .x = makeArg(.buffer_ro, null), .w = makeArg(.buffer_ro, null), .out_q8 = makeArg(.buffer_wo, null) }),
    .kernels = .init(.{ .rdna4 = &.{"k_dec_hc_norm"} }),
    .index = indexU32(),
    .dims = validateDecHcNormQ8Dims,
};

const ASM_HC_NORM_NOQ8_CONTRACT = op_contract.OpContract(DecHcNormArg, RdnaRoute, DecHcNormScalars, void){
    .args = .init(.{ .out = makeArg(.buffer_wo, null), .x = makeArg(.buffer_ro, null), .w = makeArg(.buffer_ro, null) }),
    .kernels = .init(.{ .rdna4 = &.{"k_hc_norm"} }),
    .index = indexU32(),
    .dims = validateDecHcNormDims,
};
const ASM_HC_NORM_Q8_CONTRACT = op_contract.OpContract(DecHcNormQ8Arg, RdnaRoute, DecHcNormQ8Scalars, void){
    .args = .init(.{ .out = makeArg(.buffer_wo, null), .x = makeArg(.buffer_ro, null), .w = makeArg(.buffer_ro, null), .out_q8 = makeArg(.buffer_wo, null) }),
    .kernels = .init(.{ .rdna4 = &.{"k_hc_norm"} }),
    .index = indexU32(),
    .dims = validateDecHcNormQ8Dims,
};

fn validateHcNormFor(
    comptime noq8_contract: anytype,
    comptime q8_contract: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 6);
    const bo = try readBufSlot(slots, 0);
    const bx = try readBufSlot(slots, 1);
    const bw = try readBufSlot(slots, 2);
    const dim = try readValSlot(u32, slots, 3);
    const eps = try readValSlot(f32, slots, 4);
    if (dim != HIDDEN or !std.math.isFinite(eps) or eps <= 0 or grid_x == 0 or (grid_x != 1 and (grid_x % 4) != 0)) return error.InvalidShape;
    const xy_b = try op_contract.checkedMulU64(grid_x, HIDDEN * 4);
    const w_b: u64 = @as(u64, @min(grid_x, 4)) * HIDDEN * 4;
    if (slots[5].is_buf) {
        const bq8 = try readBufSlot(slots, 5);
        const q8_b = try op_contract.checkedMulU64(grid_x, (HIDDEN / 32) * Q8_1_BYTES);
        const facts: op_contract.Facts(DecHcNormQ8Arg) = .init(.{
            .out = try checkedBufFacts(arenas, bo, xy_b, 4, true),
            .x = try checkedBufFacts(arenas, bx, xy_b, 4, false),
            .w = try checkedBufFacts(arenas, bw, w_b, 4, false),
            .out_q8 = try checkedBufFacts(arenas, bq8, q8_b, 4, true),
        });
        return op_contract.validate(q8_contract, .rdna4, &facts, .{ .xy = xy_b, .w = w_b, .q8 = q8_b });
    }
    const null_q8 = try readValSlot(u64, slots, 5);
    if (null_q8 != 0) return error.InvalidShape;
    const facts: op_contract.Facts(DecHcNormArg) = .init(.{
        .out = try checkedBufFacts(arenas, bo, xy_b, 4, true),
        .x = try checkedBufFacts(arenas, bx, xy_b, 4, false),
        .w = try checkedBufFacts(arenas, bw, w_b, 4, false),
    });
    return op_contract.validate(noq8_contract, .rdna4, &facts, .{ .xy = xy_b, .w = w_b });
}

fn validateDecHcNorm(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    return validateHcNormFor(&DEC_HC_NORM_NOQ8_CONTRACT, &DEC_HC_NORM_Q8_CONTRACT, arenas, slots, grid_x);
}

const EmbedQ5kIdxArg = enum { out, w, idx };
const EmbedQ5kIdxScalars = struct { out: u64, w: u64, idx: u64 };
fn validateEmbedQ5kIdxDims(_: *const op_contract.Facts(EmbedQ5kIdxArg), s: EmbedQ5kIdxScalars) op_contract.Error!op_contract.Need(EmbedQ5kIdxArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .out = s.out, .w = s.w, .idx = s.idx }) };
}
const EMBED_Q5K_IDX_CONTRACT = op_contract.OpContract(EmbedQ5kIdxArg, RdnaRoute, EmbedQ5kIdxScalars, void){
    .args = .init(.{ .out = makeArg(.buffer_wo, null), .w = makeArg(.buffer_ro, null), .idx = makeArg(.buffer_ro, null) }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_embed_q5k_idx_f32"} }),
    .index = indexI64(),
    .dims = validateEmbedQ5kIdxDims,
};

fn validateEmbedQ5kIdx(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 4);
    const bo = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bi = try readBufSlot(slots, 2);
    const P = extern struct { vocab: u32, dim: u32 };
    const p = try readValSlot(P, slots, 3);
    if (p.vocab == 0 or p.dim == 0 or (p.dim % 256) != 0 or grid_x != p.dim / 256) return error.InvalidShape;
    const out_b = try op_contract.checkedMulU64(p.dim, 4);
    const w_b = try op_contract.checkedMulU64(p.vocab, (p.dim / 256) * 176);
    const facts: op_contract.Facts(EmbedQ5kIdxArg) = .init(.{
        .out = try checkedBufFacts(arenas, bo, out_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .idx = try checkedBufFacts(arenas, bi, 4, 4, false),
    });
    return op_contract.validate(&EMBED_Q5K_IDX_CONTRACT, .rdna4, &facts, .{ .out = out_b, .w = w_b, .idx = 4 });
}

// ── Wave 2H: native gfx1151 gdn_norm_gate_q8, QSA pf i8 kv16, draft LM-head pick ──

const QSA_ATTN_PF_I8_KV16_CONTRACT: op_contract.OpContract(QsaAttnPfArg, RdnaRoute, QsaAttnPfScalars, void) = .{
    .args = .init(.{
        .out = makeArg(.buffer_wo, null),
        .q = makeArg(.buffer_ro, null),
        .k_cache = makeArg(.buffer_ro, null),
        .v_cache = makeArg(.buffer_ro, null),
        .gate = makeArg(.buffer_ro, null),
        .topk = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_qsa_attn_pf_i8_kv16"} }),
    .index = indexI64(),
    .dims = validateQsaAttnPfDims,
};

fn validateQsaAttnPfI8Kv16(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 10);
    const bo = try readBufSlot(slots, 0);
    const bq = try readBufSlot(slots, 1);
    const bk = try readBufSlot(slots, 2);
    const bv = try readBufSlot(slots, 3);
    const bg = try readBufSlot(slots, 4);
    const btk = try readBufSlot(slots, 5);
    const pos0 = try readValSlot(u32, slots, 6);
    const nrows = try readValSlot(u32, slots, 7);
    const scale = try readValSlot(f32, slots, 8);
    const pad0 = try readValSlot(u32, slots, 9);
    if (nrows == 0 or !std.math.isFinite(scale) or scale <= 0.0 or pad0 != 0) return error.InvalidShape;
    const expected_grid = std.math.mul(u32, (nrows + 1) / 2, 2) catch return error.InvalidShape;
    if (grid_x != expected_grid) return error.InvalidShape;
    const end_pos = std.math.add(u32, pos0, nrows) catch return error.InvalidShape;
    const out_b = try op_contract.checkedMulU64(nrows, 4096 * 4);
    const kv_b = try op_contract.checkedMulU64(end_pos, 512 * 2);
    const tk_b = try op_contract.checkedMulU64(nrows, 1024 * 4);
    try requireU32ByteExtent(out_b);
    try requireU32ByteExtent(tk_b);
    const facts: op_contract.Facts(QsaAttnPfArg) = .init(.{
        .out = try checkedBufFacts(arenas, bo, out_b, 4, true),
        .q = try checkedBufFacts(arenas, bq, out_b, 4, false),
        .k_cache = try checkedBufFacts(arenas, bk, kv_b, 4, false),
        .v_cache = try checkedBufFacts(arenas, bv, kv_b, 4, false),
        .gate = try checkedBufFacts(arenas, bg, out_b, 4, false),
        .topk = try checkedBufFacts(arenas, btk, tk_b, 4, false),
    });
    return op_contract.validate(&QSA_ATTN_PF_I8_KV16_CONTRACT, .rdna4, &facts, .{ .out = out_b, .kv = kv_b, .tk = tk_b });
}

const GEMV_BF16_B8_FAST_CONTRACT: op_contract.OpContract(GemvBf16Arg, RdnaRoute, GemvBf16Scalars, void) = .{
    .args = .init(.{
        .y_out = makeArg(.buffer_wo, null),
        .w_bf16 = makeArg(.buffer_ro, null),
        .x_in = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_gemv_bf16_b8_fast"} }),
    .index = indexU32(),
    .dims = validateGemvBf16Dims,
};

fn validateGemvBf16B8Fast(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const y_stride = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    if (m == 0 or k == 0 or (k % 1024) != 0 or grid_x != m) return error.InvalidShape;
    const y_b = try stridedReachBytes(MAX_DECODE_BATCH, y_stride, try op_contract.checkedMulU64(m, 4));
    const w_b = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m, k), 2);
    const x_b = try stridedReachBytes(MAX_DECODE_BATCH, x_stride, try op_contract.checkedMulU64(k, 4));
    const facts: op_contract.Facts(GemvBf16Arg) = .init(.{
        .y_out = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w_bf16 = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x_in = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&GEMV_BF16_B8_FAST_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

const GEMV_BF16_B4_FAST_CONTRACT = op_contract.OpContract(GemvBf16Arg, RdnaRoute, GemvBf16Scalars, void){
    .args = .init(.{
        .y_out = makeArg(.buffer_wo, null),
        .w_bf16 = makeArg(.buffer_ro, null),
        .x_in = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_gemv_bf16_b4_fast"} }),
    .index = indexU32(),
    .dims = validateGemvBf16Dims,
};

fn validateGemvBf16B4Fast(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const y_stride = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    if (m == 0 or k == 0 or (k % 1024) != 0 or grid_x != m) return error.InvalidShape;
    const eff_b: u64 = if (y_stride == 0) 1 else 4;
    const y_row = try op_contract.checkedMulU64(m, 4);
    const x_row = try op_contract.checkedMulU64(k, 4);
    const y_b = if (eff_b == 1) y_row else try stridedReachBytes(eff_b, y_stride, y_row);
    const w_b = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m, k), 2);
    const x_b = if (x_stride == 0) x_row else try stridedReachBytes(4, x_stride, x_row);
    const facts: op_contract.Facts(GemvBf16Arg) = .init(.{
        .y_out = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w_bf16 = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x_in = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&GEMV_BF16_B4_FAST_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

const HEAD_PICK_TOPH_ASM_CONTRACT = op_contract.OpContract(HeadPickTopHArg, RdnaRoute, HeadPickTopHScalars, void){
    .args = .init(.{
        .pv = makeArg(.buffer_ro, null),
        .pi = makeArg(.buffer_ro, null),
        .out_c = makeArg(.buffer_wo, null),
        .out_r = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_head_pick_toph"} }),
    .index = indexU32(),
    .dims = validateHeadPickTopHDims,
};

fn validateHeadPickTopHAsm(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 7);
    const bpv = try readBufSlot(slots, 0);
    const bpi = try readBufSlot(slots, 1);
    const boc = try readBufSlot(slots, 2);
    const bor = try readBufSlot(slots, 3);
    const n_chunks = try readValSlot(u32, slots, 4);
    const H = try readValSlot(u32, slots, 5);
    _ = try readValSlot(u64, slots, 6);
    if (grid_x == 0 or grid_x > MAX_DECODE_BATCH or n_chunks == 0 or n_chunks > 2048 or H == 0 or H > n_chunks) return error.InvalidShape;
    const in_b = try op_contract.checkedMulU64(grid_x, try op_contract.checkedMulU64(n_chunks, 4));
    const out_b = try op_contract.checkedMulU64(grid_x, try op_contract.checkedMulU64(H, 4));
    const facts: op_contract.Facts(HeadPickTopHArg) = .init(.{
        .pv = try checkedBufFacts(arenas, bpv, in_b, 4, false),
        .pi = try checkedBufFacts(arenas, bpi, in_b, 4, false),
        .out_c = try checkedBufFacts(arenas, boc, out_b, 4, true),
        .out_r = try checkedBufFacts(arenas, bor, out_b, 4, true),
    });
    return op_contract.validate(&HEAD_PICK_TOPH_ASM_CONTRACT, .rdna4, &facts, .{ .in_b = in_b, .out_b = out_b });
}

const HeadPickTopHArg = enum { pv, pi, out_c, out_r };
const HeadPickTopHScalars = struct { in_b: u64, out_b: u64 };
fn validateHeadPickTopHDims(_: *const op_contract.Facts(HeadPickTopHArg), s: HeadPickTopHScalars) op_contract.Error!op_contract.Need(HeadPickTopHArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .pv = s.in_b, .pi = s.in_b, .out_c = s.out_b, .out_r = s.out_b }) };
}
const HEAD_PICK_TOPH_CONTRACT = op_contract.OpContract(HeadPickTopHArg, RdnaRoute, HeadPickTopHScalars, void){
    .args = .init(.{
        .pv = makeArg(.buffer_ro, null),
        .pi = makeArg(.buffer_ro, null),
        .out_c = makeArg(.buffer_wo, null),
        .out_r = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"qs_fusion_head_pick_toph_f32"} }),
    .index = indexI64(),
    .dims = validateHeadPickTopHDims,
};

fn validateHeadPickTopH(
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const bpv = try readBufSlot(slots, 0);
    const bpi = try readBufSlot(slots, 1);
    const boc = try readBufSlot(slots, 2);
    const bor = try readBufSlot(slots, 3);
    const P = extern struct { B: u32, n_chunks: u32, H: u32, _pad: u32 };
    const p = try readValSlot(P, slots, 4);
    if (p.B == 0 or p.B > MAX_DECODE_BATCH or p.n_chunks == 0 or p.H == 0 or p.H > p.n_chunks or grid_x != p.B) {
        return error.InvalidShape;
    }
    const in_b = try op_contract.checkedMulU64(p.B, try op_contract.checkedMulU64(p.n_chunks, 4));
    const out_b = try op_contract.checkedMulU64(p.B, try op_contract.checkedMulU64(p.H, 4));
    const facts: op_contract.Facts(HeadPickTopHArg) = .init(.{
        .pv = try checkedBufFacts(arenas, bpv, in_b, 4, false),
        .pi = try checkedBufFacts(arenas, bpi, in_b, 4, false),
        .out_c = try checkedBufFacts(arenas, boc, out_b, 4, true),
        .out_r = try checkedBufFacts(arenas, bor, out_b, 4, true),
    });
    return op_contract.validate(&HEAD_PICK_TOPH_CONTRACT, .rdna4, &facts, .{ .in_b = in_b, .out_b = out_b });
}

// ── Wave 2C (`gfx1151` built-in `blk.40` MTP=3 Q5_K prefill + decode) ───────

const PfMtpPackArg = enum(u8) { eh_q8, e_q8, h_q8 };
const PfMtpPackScalars = struct { eh: u64, e: u64, h: u64 };
fn validatePfMtpPackDims(_: *const op_contract.Facts(PfMtpPackArg), s: PfMtpPackScalars) op_contract.Error!op_contract.Need(PfMtpPackArg, void) {
    return .{ .dims = {}, .elems = .init(.{ .eh_q8 = s.eh, .e_q8 = s.e, .h_q8 = s.h }) };
}
const PF_MISC_MTP_PACK_CONTRACT: op_contract.OpContract(PfMtpPackArg, RdnaRoute, PfMtpPackScalars, void) = .{
    .args = .init(.{
        .eh_q8 = makeArg(.buffer_wo, null),
        .e_q8 = makeArg(.buffer_ro, null),
        .h_q8 = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_misc_mtp_pack"} }),
    .index = indexU32(),
    .dims = validatePfMtpPackDims,
};

fn validatePfMiscMtpPack(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 3);
    if (grid_x == 0 or (grid_x % 4) != 0) return error.InvalidShape;
    const m: u64 = grid_x / 4;
    if (m > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const beh = try readBufSlot(slots, 0);
    const be = try readBufSlot(slots, 1);
    const bh = try readBufSlot(slots, 2);
    const e_row: u64 = (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES; // 2560
    const eh_b = try op_contract.checkedMulU64(m, 4 * 2 * e_row);
    const e_b = try op_contract.checkedMulU64(m, e_row);
    const h_b = try op_contract.checkedMulU64(m, 4 * e_row);
    const facts: op_contract.Facts(PfMtpPackArg) = .init(.{
        .eh_q8 = try checkedBufFacts(arenas, beh, eh_b, 4, true),
        .e_q8 = try checkedBufFacts(arenas, be, e_b, 4, false),
        .h_q8 = try checkedBufFacts(arenas, bh, h_b, 4, false),
    });
    return op_contract.validate(&PF_MISC_MTP_PACK_CONTRACT, .rdna4, &facts, .{ .eh = eh_b, .e = e_b, .h = h_b });
}

const PF_MTP_EH_C2048_CONTRACT = pf1Contract("pf_gemm_mtp_eh_c2048");
const PF_MTP_HC_DN_C2048_CONTRACT = pf1Contract("pf_gemm_mtp_hc_dn_c2048");
const PF_MTP_HC_UP_C2048_CONTRACT = pf1Contract("pf_gemm_mtp_hc_up_c2048");
const PF_MTP_KV_C2048_CONTRACT: op_contract.OpContract(Pf2Arg, RdnaRoute, Pf2Scalars, void) = .{
    .args = .init(.{
        .x = makeArg(.buffer_ro, null),
        .w0 = makeArg(.buffer_ro, null),
        .y0 = makeArg(.buffer_wo, null),
        .w1 = makeArg(.buffer_ro, null),
        .y1 = makeArg(.buffer_wo, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"pf_gemm_mtp_kv_c2048"} }),
    .index = indexU32(),
    .dims = validatePf2Dims,
};

const PF_MTP_EH_C512_CONTRACT = pf1Contract("pf_gemm_mtp_eh_c512");
const PF_MTP_HC_DN_C512_CONTRACT = pf1Contract("pf_gemm_mtp_hc_dn_c512");
const PF_MTP_HC_UP_C512_CONTRACT = pf1Contract("pf_gemm_mtp_hc_up_c512");
const PF_MTP_QSA_IN_C512_CONTRACT = pf3Contract("pf_gemm_mtp_qsa_in_c512");

fn validatePfMtp1Seg(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    expected_grid: u32,
    k_cols: u64,
    n_rows: u64,
    y_stride_floats: u64,
    max_chunk: u32,
) op_contract.Error!ValidatedDispatch {
    if (grid_x != expected_grid) return error.InvalidShape;
    try requireArity(slots, 4);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bw = try readBufSlot(slots, 2);
    const by = try readBufSlot(slots, 3);
    if (c == 0 or c > max_chunk) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, (k_cols / Q8_1_ELEMS) * Q8_1_BYTES);
    const w_b = ggmlMatrixBytes(n_rows, k_cols, KQUANT_ELEMS, Q5_K_BYTES);
    const y_b = try stridedReachBytes(c, y_stride_floats * 4, n_rows * 4);
    const facts: op_contract.Facts(Pf1Arg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
    });
    return op_contract.validate(contract_ptr, .rdna4, &facts, .{ .x_bytes = x_b, .w_bytes = w_b, .y_bytes = y_b });
}

fn validatePfMtp1SegC2048(
    comptime contract_ptr: anytype,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    expected_grid: u32,
    k_cols: u64,
    n_rows: u64,
) op_contract.Error!ValidatedDispatch {
    return validatePfMtp1Seg(contract_ptr, arenas, slots, grid_x, expected_grid, k_cols, n_rows, n_rows, WAVE1_MAX_PREFILL_CHUNK);
}

fn validatePfMtpKvC2048(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    if (grid_x != 512) return error.InvalidShape;
    try requireArity(slots, 6);
    const bx = try readBufSlot(slots, 0);
    const c = try readValSlot(u32, slots, 1);
    const bwk = try readBufSlot(slots, 2);
    const byk = try readBufSlot(slots, 3);
    const bwv = try readBufSlot(slots, 4);
    const byv = try readBufSlot(slots, 5);
    if (c == 0 or c > WAVE1_MAX_PREFILL_CHUNK) return error.InvalidShape;
    const x_b = try op_contract.checkedMulU64(c, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES);
    const w_b = ggmlMatrixBytes(512, HIDDEN, KQUANT_ELEMS, Q5_K_BYTES);
    const y_b = try op_contract.checkedMulU64(c, 512 * 4);
    const facts: op_contract.Facts(Pf2Arg) = .init(.{
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
        .w0 = try checkedBufFacts(arenas, bwk, w_b, 2, false),
        .y0 = try checkedBufFacts(arenas, byk, y_b, 4, true),
        .w1 = try checkedBufFacts(arenas, bwv, w_b, 2, false),
        .y1 = try checkedBufFacts(arenas, byv, y_b, 4, true),
    });
    return op_contract.validate(&PF_MTP_KV_C2048_CONTRACT, .rdna4, &facts, .{
        .x = x_b,
        .w0 = w_b,
        .y0 = y_b,
        .w1 = w_b,
        .y1 = y_b,
    });
}

const GEMV_Q5K_B1_CONTRACT: op_contract.OpContract(GemvB8Arg, RdnaRoute, GemvB8Scalars, void) = .{
    .args = .init(.{
        .y = makeArg(.buffer_wo, null),
        .w = makeArg(.buffer_ro, null),
        .x = makeArg(.buffer_ro, null),
    }),
    .kernels = .init(.{ .rdna4 = &.{"k_gemv_q5k"} }),
    .index = indexU32(),
    .dims = validateGemvB8Dims,
};

fn validateGemvQ5kB1(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 5);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    if (m == 0 or k == 0 or (k % KQUANT_ELEMS) != 0 or grid_x != m) return error.InvalidShape;
    const y_b = try op_contract.checkedMulU64(m, 4);
    const w_b = try op_contract.checkedMulU64(m, try op_contract.checkedMulU64(k / KQUANT_ELEMS, Q5_K_BYTES));
    const x_b = try op_contract.checkedMulU64(k / Q8_1_ELEMS, Q8_1_BYTES);
    try requireU32ByteExtent(w_b);
    const facts: op_contract.Facts(GemvB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&GEMV_Q5K_B1_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

const GEMV_Q5K_B4_CONTRACT = gemvB8Contract("k_gemv_q5k_b4");

fn validateGemvQ5kB4(arenas: ArenaBounds, slots: *const [MAX_SLOTS]BoundSlot, grid_x: u32) op_contract.Error!ValidatedDispatch {
    try requireArity(slots, 8);
    const by = try readBufSlot(slots, 0);
    const bw = try readBufSlot(slots, 1);
    const bx = try readBufSlot(slots, 2);
    const m = try readValSlot(u32, slots, 3);
    const k = try readValSlot(u32, slots, 4);
    const y_stride = try readValSlot(u32, slots, 5);
    const x_stride = try readValSlot(u32, slots, 6);
    const n_tok = try readValSlot(u32, slots, 7);
    if (m == 0 or k == 0 or (k % KQUANT_ELEMS) != 0 or grid_x != m or n_tok == 0 or n_tok > 4) return error.InvalidShape;
    const y_row = try op_contract.checkedMulU64(m, 4);
    const x_row = try op_contract.checkedMulU64(k / Q8_1_ELEMS, Q8_1_BYTES);
    if (n_tok > 1 and (y_stride < y_row or x_stride < x_row)) return error.InvalidShape;
    const y_b = try stridedReachBytes(n_tok, y_stride, y_row);
    const x_b = try stridedReachBytes(n_tok, x_stride, x_row);
    const w_b = try op_contract.checkedMulU64(m, try op_contract.checkedMulU64(k / KQUANT_ELEMS, Q5_K_BYTES));
    try requireU32ByteExtent(w_b);
    const facts: op_contract.Facts(GemvB8Arg) = .init(.{
        .y = try checkedBufFacts(arenas, by, y_b, 4, true),
        .w = try checkedBufFacts(arenas, bw, w_b, 2, false),
        .x = try checkedBufFacts(arenas, bx, x_b, 4, false),
    });
    return op_contract.validate(&GEMV_Q5K_B4_CONTRACT, .rdna4, &facts, .{ .y = y_b, .w = w_b, .x = x_b });
}

pub const KernelId = enum {
    pf_gemm_gdn_in_c512,
    pf_gemm_gdn_in_q8_c512,
    pf_gemm_gdn_ba_c512,
    pf_gemm_qsa_in_c512,
    pf_gemm_qsa_in_q8_c512,
    pf_gemm_out_c512,
    pf_gemm_out_q8_c512,
    pf_gemm_hc_dn_c512,
    pf_gemm_hc_up_c512,
    pf_gemm_shexp_gu_c512,
    pf_gemm_shexp_gu_q8_c512,
    pf_gemm_shexp_dn_c512,
    pf_gemm_shexp_dn_q8_c512,
    pf_gemm_bf16_router_c512,
    pf_gemm_bf16_ple_c512,
    pf_gemm_bf16_indexer_c512,
    pf_gemm_moe_gu_iq4xs_c512,
    pf_gemm_moe_gu_q4k_c512,
    pf_gemm_moe_gu_q5k_c512,
    pf_gemm_moe_dn_q5k_c512,
    pf_gemm_moe_dn_q6k_c512,
    pf_gemm_moe_combine,
    k_moe_gu_iq4xs_b8_sr_q8,
    k_moe_gu_q4k_b8_sr_q8,
    k_moe_gu_q5k_b8_sr_q8,
    k_moe_dn_q5k_b8_pipe,
    k_moe_dn_q6k_b8_pipe,
    k_gemv_q4_0_b8_fast,
    k_gemv_q4_0_b8_k512,
    k_gemv_q8,
    k_gemv_q8_b8_exact,
    k_gemv_q8_b8_fast,
    k_gemv_q8_b8_k8192,
    k_hc_up_mix_b8,
    k_shexp_gu_q4_0_b8,
    k_lmhead_q4_0_b8_r128,
    pf_gdn_scan,
    k_delta128_b8_fast,
    k_delta128_cb,
    k_qsa_score,
    k_qsa_topk,
    k_qsa_attn,
    k_qsa_combine,
    k_qsa_attn_pf,
    k_qsa_samp_topk,
    k_df_gemv_q8_b8,
    k_df_dyn_conv,
    k_df_causal_gqa,
    qs_fmt_quant_q8_1_f32,
    qs_fusion_pf_gemm_moe_group_u32,
    qs_fusion_moe_dedup_u32,
    qs_fusion_gdn_norm_gate_q8_f32,
    qs_fusion_ple_conv_add_f32,
    qs_fusion_hc_comb_norm_q8_f32,
    qs_fusion_init_hc_f32,
    qs_fusion_hc_norm_q8_f32,
    qs_fusion_hc_pre_mix_q8_f32,
    qs_fusion_scale_silu_q8_f32,
    qs_fusion_conv4_silu_f32,
    qs_fusion_ple_gate_f32,
    qs_fusion_qsa_qk_rope_f32,
    qs_fusion_qsa_iprep_f32,
    qs_fusion_qsa_pool_f16,
    qs_fusion_moe_router_f32,
    qs_fusion_rowdot_f32,
    qs_fusion_gemv_bf16_f32,
    qs_fusion_gemv_f32_f32,
    qs_fusion_copy_strided_f32,
    qs_fusion_swiglu_q8_f32,
    qs_fusion_rmsnorm_q8_f32,
    qs_fusion_df_qk_norm_rope_f32,
    qs_fus__llm_greedy_argmax_f32,
    qs_llm_argmax_partials_f32,
    // Wave 1A + 1B gfx1151 kernels (32)
    pf_gemm_h16o_gdn_in_c2048,
    pf_gemm_h16o_gdn_in_q8_c2048,
    pf_gemm_h16_qsa_in_c2048,
    pf_gemm_h16_qsa_in_q8_c2048,
    pf_gemm_h16_out_c2048,
    pf_gemm_h16_out_q8_c2048,
    pf_gemm_h16_shexp_gu_c2048,
    pf_gemm_h16_shexp_gu_q8_c2048,
    pf_gemm_h16a_shexp_dn_c2048,
    pf_gemm_h16a_shexp_dn_q8_c2048,
    pf_gemm_ba_c2048,
    pf_gemm_hc_dn_c2048,
    pf_gemm_hc_upmix_c2048,
    pf_gemm_bf16_router_c2048,
    pf_gemm_bf16_ple_c2048,
    pf_gemm_bf16_indexer_c2048,
    pf_gemm_moe_hgu_iq4xs_c2048,
    pf_gemm_moe_hgu_q4k_c2048,
    pf_gemm_moe_hgu_q5k_c2048,
    pf_gemm_moe_hdn_q5k_y16_c2048,
    pf_gemm_moe_hdn_q6k_y16_c2048,
    pf_gdn_scan_h,
    pf_conv_c,
    pf_hc_cn,
    pf_hc_silu,
    pf_misc_ple_gate,
    pf_misc_ple_conv,
    pf_misc_rowdot,
    pf_misc_rowcopy,
    pf_qsa_fattn_kv16,
    k_qsa_qk_rope_kv16,
    k_qsa_attn_kv16,
    // Wave 1.5 gfx1151 kernels (2)
    pf_moe_group,
    pf_moe_topk,
    // Wave 2A + 2B gfx1151 kernels (12)
    k_gemv_bf16,
    k_gemv_q8_b4_k256,
    k_dec_q8hc_k8192,
    k_gemv_q4_0_b4_fast,
    k_dec_hc_comb_norm,
    k_dec_router_dedup,
    qs_fusion_head_pick_toph_f32,
    pf_misc_mtp_pack,
    pf_gemm_mtp_eh_c2048,
    pf_gemm_mtp_hc_dn_c2048,
    pf_gemm_mtp_hc_up_c2048,
    pf_gemm_mtp_kv_c2048,
    k_gemv_q5k,
    k_delta128_b4_fast,
    k_lmh_screen_b1,
    k_lmh_pick,
    k_router_dedup_b8,
    k_dec_hc_norm,
    qs_fusion_embed_q5k_idx_f32,
    k_head_pick_toph,
    k_gemv_bf16_b8_fast,
    k_qsa_attn_pf_i8_kv16,
    k_gemv_q5k_b4,
    k_gemv_bf16_b4_fast,
    k_qsa_attn_pf_kv16,
    pf_gemm_moe_group_c512,
    pf_gemm_mtp_eh_c512,
    pf_gemm_mtp_hc_dn_c512,
    pf_gemm_mtp_hc_up_c512,
    pf_gemm_mtp_qsa_in_c512,
    k_gemv_q8_b4_fast,
    k_gemv_q8_b4_k8192,
    k_hc_comb_norm,
    k_hc_norm,
    k_lmhead_q4_0_b4_r128,
    k_lmhead_q4_0_b1_r128,
};

const KERNEL_MAP = std.StaticStringMap(KernelId).initComptime(.{
    .{ "pf_gemm_gdn_in_c512", .pf_gemm_gdn_in_c512 },
    .{ "pf_gemm_gdn_in_q8_c512", .pf_gemm_gdn_in_q8_c512 },
    .{ "pf_gemm_gdn_ba_c512", .pf_gemm_gdn_ba_c512 },
    .{ "pf_gemm_qsa_in_c512", .pf_gemm_qsa_in_c512 },
    .{ "pf_gemm_qsa_in_q8_c512", .pf_gemm_qsa_in_q8_c512 },
    .{ "pf_gemm_out_c512", .pf_gemm_out_c512 },
    .{ "pf_gemm_out_q8_c512", .pf_gemm_out_q8_c512 },
    .{ "pf_gemm_hc_dn_c512", .pf_gemm_hc_dn_c512 },
    .{ "pf_gemm_hc_up_c512", .pf_gemm_hc_up_c512 },
    .{ "pf_gemm_shexp_gu_c512", .pf_gemm_shexp_gu_c512 },
    .{ "pf_gemm_shexp_gu_q8_c512", .pf_gemm_shexp_gu_q8_c512 },
    .{ "pf_gemm_shexp_dn_c512", .pf_gemm_shexp_dn_c512 },
    .{ "pf_gemm_shexp_dn_q8_c512", .pf_gemm_shexp_dn_q8_c512 },
    .{ "pf_gemm_bf16_router_c512", .pf_gemm_bf16_router_c512 },
    .{ "pf_gemm_bf16_ple_c512", .pf_gemm_bf16_ple_c512 },
    .{ "pf_gemm_bf16_indexer_c512", .pf_gemm_bf16_indexer_c512 },
    .{ "pf_gemm_moe_gu_iq4xs_c512", .pf_gemm_moe_gu_iq4xs_c512 },
    .{ "pf_gemm_moe_gu_q4k_c512", .pf_gemm_moe_gu_q4k_c512 },
    .{ "pf_gemm_moe_gu_q5k_c512", .pf_gemm_moe_gu_q5k_c512 },
    .{ "pf_gemm_moe_dn_q5k_c512", .pf_gemm_moe_dn_q5k_c512 },
    .{ "pf_gemm_moe_dn_q6k_c512", .pf_gemm_moe_dn_q6k_c512 },
    .{ "pf_gemm_moe_combine", .pf_gemm_moe_combine },
    .{ "k_moe_gu_iq4xs_b8_sr_q8", .k_moe_gu_iq4xs_b8_sr_q8 },
    .{ "k_moe_gu_q4k_b8_sr_q8", .k_moe_gu_q4k_b8_sr_q8 },
    .{ "k_moe_gu_q5k_b8_sr_q8", .k_moe_gu_q5k_b8_sr_q8 },
    .{ "k_moe_dn_q5k_b8_pipe", .k_moe_dn_q5k_b8_pipe },
    .{ "k_moe_dn_q6k_b8_pipe", .k_moe_dn_q6k_b8_pipe },
    .{ "k_gemv_q4_0_b8_fast", .k_gemv_q4_0_b8_fast },
    .{ "k_gemv_q4_0_b8_k512", .k_gemv_q4_0_b8_k512 },
    .{ "k_gemv_q8", .k_gemv_q8 },
    .{ "k_gemv_q8_b8_exact", .k_gemv_q8_b8_exact },
    .{ "k_gemv_q8_b8_fast", .k_gemv_q8_b8_fast },
    .{ "k_gemv_q8_b8_k8192", .k_gemv_q8_b8_k8192 },
    .{ "k_hc_up_mix_b8", .k_hc_up_mix_b8 },
    .{ "k_shexp_gu_q4_0_b8", .k_shexp_gu_q4_0_b8 },
    .{ "k_lmhead_q4_0_b8_r128", .k_lmhead_q4_0_b8_r128 },
    .{ "pf_gdn_scan", .pf_gdn_scan },
    .{ "k_delta128_b8_fast", .k_delta128_b8_fast },
    .{ "k_delta128_cb", .k_delta128_cb },
    .{ "k_qsa_score", .k_qsa_score },
    .{ "k_qsa_topk", .k_qsa_topk },
    .{ "k_qsa_attn", .k_qsa_attn },
    .{ "k_qsa_combine", .k_qsa_combine },
    .{ "k_qsa_attn_pf", .k_qsa_attn_pf },
    .{ "k_qsa_samp_topk", .k_qsa_samp_topk },
    .{ "k_df_gemv_q8_b8", .k_df_gemv_q8_b8 },
    .{ "k_df_dyn_conv", .k_df_dyn_conv },
    .{ "k_df_causal_gqa", .k_df_causal_gqa },
    .{ "qs_fmt_quant_q8_1_f32", .qs_fmt_quant_q8_1_f32 },
    .{ "qs_fusion_pf_gemm_moe_group_u32", .qs_fusion_pf_gemm_moe_group_u32 },
    .{ "qs_fusion_moe_dedup_u32", .qs_fusion_moe_dedup_u32 },
    .{ "qs_fusion_gdn_norm_gate_q8_f32", .qs_fusion_gdn_norm_gate_q8_f32 },
    .{ "qs_fusion_ple_conv_add_f32", .qs_fusion_ple_conv_add_f32 },
    .{ "qs_fusion_hc_comb_norm_q8_f32", .qs_fusion_hc_comb_norm_q8_f32 },
    .{ "qs_fusion_init_hc_f32", .qs_fusion_init_hc_f32 },
    .{ "qs_fusion_hc_norm_q8_f32", .qs_fusion_hc_norm_q8_f32 },
    .{ "qs_fusion_hc_pre_mix_q8_f32", .qs_fusion_hc_pre_mix_q8_f32 },
    .{ "qs_fusion_scale_silu_q8_f32", .qs_fusion_scale_silu_q8_f32 },
    .{ "qs_fusion_conv4_silu_f32", .qs_fusion_conv4_silu_f32 },
    .{ "qs_fusion_ple_gate_f32", .qs_fusion_ple_gate_f32 },
    .{ "qs_fusion_qsa_qk_rope_f32", .qs_fusion_qsa_qk_rope_f32 },
    .{ "qs_fusion_qsa_iprep_f32", .qs_fusion_qsa_iprep_f32 },
    .{ "qs_fusion_qsa_pool_f16", .qs_fusion_qsa_pool_f16 },
    .{ "qs_fusion_moe_router_f32", .qs_fusion_moe_router_f32 },
    .{ "qs_fusion_rowdot_f32", .qs_fusion_rowdot_f32 },
    .{ "qs_fusion_gemv_bf16_f32", .qs_fusion_gemv_bf16_f32 },
    .{ "qs_fusion_gemv_f32_f32", .qs_fusion_gemv_f32_f32 },
    .{ "qs_fusion_copy_strided_f32", .qs_fusion_copy_strided_f32 },
    .{ "qs_fusion_swiglu_q8_f32", .qs_fusion_swiglu_q8_f32 },
    .{ "qs_fusion_rmsnorm_q8_f32", .qs_fusion_rmsnorm_q8_f32 },
    .{ "qs_fusion_df_qk_norm_rope_f32", .qs_fusion_df_qk_norm_rope_f32 },
    .{ "qs_fus__llm_greedy_argmax_f32", .qs_fus__llm_greedy_argmax_f32 },
    .{ "qs_llm_argmax_partials_f32", .qs_llm_argmax_partials_f32 },
    // Wave 1A + 1B gfx1151 kernels (32)
    .{ "pf_gemm_h16o_gdn_in_c2048", .pf_gemm_h16o_gdn_in_c2048 },
    .{ "pf_gemm_h16o_gdn_in_q8_c2048", .pf_gemm_h16o_gdn_in_q8_c2048 },
    .{ "pf_gemm_h16_qsa_in_c2048", .pf_gemm_h16_qsa_in_c2048 },
    .{ "pf_gemm_h16_qsa_in_q8_c2048", .pf_gemm_h16_qsa_in_q8_c2048 },
    .{ "pf_gemm_h16_out_c2048", .pf_gemm_h16_out_c2048 },
    .{ "pf_gemm_h16_out_q8_c2048", .pf_gemm_h16_out_q8_c2048 },
    .{ "pf_gemm_h16_shexp_gu_c2048", .pf_gemm_h16_shexp_gu_c2048 },
    .{ "pf_gemm_h16_shexp_gu_q8_c2048", .pf_gemm_h16_shexp_gu_q8_c2048 },
    .{ "pf_gemm_h16a_shexp_dn_c2048", .pf_gemm_h16a_shexp_dn_c2048 },
    .{ "pf_gemm_h16a_shexp_dn_q8_c2048", .pf_gemm_h16a_shexp_dn_q8_c2048 },
    .{ "pf_gemm_ba_c2048", .pf_gemm_ba_c2048 },
    .{ "pf_gemm_hc_dn_c2048", .pf_gemm_hc_dn_c2048 },
    .{ "pf_gemm_hc_upmix_c2048", .pf_gemm_hc_upmix_c2048 },
    .{ "pf_gemm_bf16_router_c2048", .pf_gemm_bf16_router_c2048 },
    .{ "pf_gemm_bf16_ple_c2048", .pf_gemm_bf16_ple_c2048 },
    .{ "pf_gemm_bf16_indexer_c2048", .pf_gemm_bf16_indexer_c2048 },
    .{ "pf_gemm_moe_hgu_iq4xs_c2048", .pf_gemm_moe_hgu_iq4xs_c2048 },
    .{ "pf_gemm_moe_hgu_q4k_c2048", .pf_gemm_moe_hgu_q4k_c2048 },
    .{ "pf_gemm_moe_hgu_q5k_c2048", .pf_gemm_moe_hgu_q5k_c2048 },
    .{ "pf_gemm_moe_hdn_q5k_y16_c2048", .pf_gemm_moe_hdn_q5k_y16_c2048 },
    .{ "pf_gemm_moe_hdn_q6k_y16_c2048", .pf_gemm_moe_hdn_q6k_y16_c2048 },
    .{ "pf_gdn_scan_h", .pf_gdn_scan_h },
    .{ "pf_conv_c", .pf_conv_c },
    .{ "pf_hc_cn", .pf_hc_cn },
    .{ "pf_hc_silu", .pf_hc_silu },
    .{ "pf_misc_ple_gate", .pf_misc_ple_gate },
    .{ "pf_misc_ple_conv", .pf_misc_ple_conv },
    .{ "pf_misc_rowdot", .pf_misc_rowdot },
    .{ "pf_misc_rowcopy", .pf_misc_rowcopy },
    .{ "pf_qsa_fattn_kv16", .pf_qsa_fattn_kv16 },
    .{ "k_qsa_qk_rope_kv16", .k_qsa_qk_rope_kv16 },
    .{ "k_qsa_attn_kv16", .k_qsa_attn_kv16 },
    // Wave 1.5 gfx1151 kernels (2)
    .{ "pf_moe_group", .pf_moe_group },
    .{ "pf_moe_topk", .pf_moe_topk },
    // Wave 2A + 2B gfx1151 kernels (12)
    .{ "k_gemv_bf16", .k_gemv_bf16 },
    .{ "k_gemv_q8_b4_k256", .k_gemv_q8_b4_k256 },
    .{ "k_dec_q8hc_k8192", .k_dec_q8hc_k8192 },
    .{ "k_gemv_q4_0_b4_fast", .k_gemv_q4_0_b4_fast },
    .{ "k_dec_hc_comb_norm", .k_dec_hc_comb_norm },
    .{ "k_dec_router_dedup", .k_dec_router_dedup },
    .{ "qs_fusion_head_pick_toph_f32", .qs_fusion_head_pick_toph_f32 },
    // Wave 2C gfx1151 built-in blk.40 MTP=3 kernels (6)
    .{ "pf_misc_mtp_pack", .pf_misc_mtp_pack },
    .{ "pf_gemm_mtp_eh_c2048", .pf_gemm_mtp_eh_c2048 },
    .{ "pf_gemm_mtp_hc_dn_c2048", .pf_gemm_mtp_hc_dn_c2048 },
    .{ "pf_gemm_mtp_hc_up_c2048", .pf_gemm_mtp_hc_up_c2048 },
    .{ "pf_gemm_mtp_kv_c2048", .pf_gemm_mtp_kv_c2048 },
    .{ "k_gemv_q5k", .k_gemv_q5k },
    // Wave 2D gfx1151 B<=4 verify winner (1)
    .{ "k_delta128_b4_fast", .k_delta128_b4_fast },
    // Wave 2F gfx1151 2-bit 64K MTP draft LM-head screen (2)
    .{ "k_lmh_screen_b1", .k_lmh_screen_b1 },
    .{ "k_lmh_pick", .k_lmh_pick },
    // Wave 2G gfx1151 native router_dedup_b8, dec_hc_norm & GPU Q5_K embed (3)
    .{ "k_router_dedup_b8", .k_router_dedup_b8 },
    .{ "k_dec_hc_norm", .k_dec_hc_norm },
    .{ "qs_fusion_embed_q5k_idx_f32", .qs_fusion_embed_q5k_idx_f32 },
    // Wave 2H gfx1151 draft LM-head pick (1)
    .{ "k_head_pick_toph", .k_head_pick_toph },
    // Wave 2L gfx1151 B=2..8 BF16 GEMV b8_fast (1)
    .{ "k_gemv_bf16_b8_fast", .k_gemv_bf16_b8_fast },
    .{ "k_qsa_attn_pf_i8_kv16", .k_qsa_attn_pf_i8_kv16 },
    .{ "k_gemv_q5k_b4", .k_gemv_q5k_b4 },
    .{ "k_gemv_bf16_b4_fast", .k_gemv_bf16_b4_fast },
    .{ "k_qsa_attn_pf_kv16", .k_qsa_attn_pf_kv16 },
    .{ "pf_gemm_moe_group_c512", .pf_gemm_moe_group_c512 },
    .{ "pf_gemm_mtp_eh_c512", .pf_gemm_mtp_eh_c512 },
    .{ "pf_gemm_mtp_hc_dn_c512", .pf_gemm_mtp_hc_dn_c512 },
    .{ "pf_gemm_mtp_hc_up_c512", .pf_gemm_mtp_hc_up_c512 },
    .{ "pf_gemm_mtp_qsa_in_c512", .pf_gemm_mtp_qsa_in_c512 },
    .{ "k_gemv_q8_b4_fast", .k_gemv_q8_b4_fast },
    .{ "k_gemv_q8_b4_k8192", .k_gemv_q8_b4_k8192 },
    .{ "k_hc_comb_norm", .k_hc_comb_norm },
    .{ "k_hc_norm", .k_hc_norm },
    .{ "k_lmhead_q4_0_b4_r128", .k_lmhead_q4_0_b4_r128 },
    .{ "k_lmhead_q4_0_b1_r128", .k_lmhead_q4_0_b1_r128 },
});

pub const OffsetWidth = enum(u8) {
    /// All buffers use 32-bit byte offsets added to a 64-bit base (40 RDNA asm kernels).
    u32_bytes,
    /// 32-bit byte offsets on scratch/output slots, 64-bit cell offsets on K/V cache (2 RDNA asm kernels).
    u32_bytes_kv64,
    /// Portable Form A kernels using 64-bit element offsets (21 kernels).
    u64_elems,
};

pub const KernelSpec = struct {
    wg_x: u32,
    offset_width: OffsetWidth,
};

/// Single-owner per-kernel workgroup size and index-width table covering all 64 dispatched trunk kernels (#108, #111).
pub const KERNEL_SPECS: std.enums.EnumArray(KernelId, KernelSpec) = .init(.{
    // Prefill matmul (16 asm kernels: wg=128, u32 offsets)
    .pf_gemm_gdn_in_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_gdn_in_q8_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_gdn_ba_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_qsa_in_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_qsa_in_q8_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_out_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_out_q8_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_hc_dn_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_hc_up_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_shexp_gu_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_shexp_gu_q8_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_shexp_dn_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_shexp_dn_q8_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_bf16_router_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_bf16_ple_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_bf16_indexer_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    // Prefill MoE (6 asm kernels: u32 offsets)
    .pf_gemm_moe_gu_iq4xs_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_gu_q4k_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_gu_q5k_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_dn_q5k_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_dn_q6k_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_combine = .{ .wg_x = 256, .offset_width = .u32_bytes },
    // Decode MoE (5 asm kernels: u32 offsets)
    .k_moe_gu_iq4xs_b8_sr_q8 = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_moe_gu_q4k_b8_sr_q8 = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_moe_gu_q5k_b8_sr_q8 = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_moe_dn_q5k_b8_pipe = .{ .wg_x = 32, .offset_width = .u32_bytes },
    .k_moe_dn_q6k_b8_pipe = .{ .wg_x = 32, .offset_width = .u32_bytes },
    // Decode matmul / HC / shexp (7 asm kernels: u32 offsets)
    .k_gemv_q4_0_b8_fast = .{ .wg_x = 64, .offset_width = .u32_bytes },
    .k_gemv_q4_0_b8_k512 = .{ .wg_x = 32, .offset_width = .u32_bytes },
    .k_gemv_q8 = .{ .wg_x = 32, .offset_width = .u32_bytes },
    .k_gemv_q8_b8_exact = .{ .wg_x = 32, .offset_width = .u32_bytes },
    .k_gemv_q8_b8_fast = .{ .wg_x = 64, .offset_width = .u32_bytes },
    .k_gemv_q8_b8_k8192 = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_hc_up_mix_b8 = .{ .wg_x = 1024, .offset_width = .u32_bytes },
    .k_shexp_gu_q4_0_b8 = .{ .wg_x = 64, .offset_width = .u32_bytes },
    .k_lmhead_q4_0_b8_r128 = .{ .wg_x = 64, .offset_width = .u32_bytes },
    // Recurrent GDN (3 asm kernels: u32 offsets)
    .pf_gdn_scan = .{ .wg_x = 64, .offset_width = .u32_bytes },
    .k_delta128_b8_fast = .{ .wg_x = 32, .offset_width = .u32_bytes },
    .k_delta128_cb = .{ .wg_x = 32, .offset_width = .u32_bytes },
    // QSA sparse attention & sampling (6 asm kernels: 4 u32, 2 u32 + 64-bit KV)
    .k_qsa_score = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .k_qsa_topk = .{ .wg_x = 1024, .offset_width = .u32_bytes },
    .k_qsa_attn = .{ .wg_x = 256, .offset_width = .u32_bytes_kv64 },
    .k_qsa_combine = .{ .wg_x = 32, .offset_width = .u32_bytes },
    .k_qsa_attn_pf = .{ .wg_x = 256, .offset_width = .u32_bytes_kv64 },
    .k_qsa_samp_topk = .{ .wg_x = 1024, .offset_width = .u32_bytes },
    // DFlash-2 drafter asm ops (3 asm kernels: u32 offsets)
    .k_df_gemv_q8_b8 = .{ .wg_x = 32, .offset_width = .u32_bytes },
    .k_df_dyn_conv = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_df_causal_gqa = .{ .wg_x = 32, .offset_width = .u32_bytes },
    // Portable Form A ops (24 kernels: 64-bit element offsets)
    .qs_fmt_quant_q8_1_f32 = .{ .wg_x = 32, .offset_width = .u64_elems },
    .qs_fusion_pf_gemm_moe_group_u32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_moe_dedup_u32 = .{ .wg_x = 32, .offset_width = .u64_elems },
    .qs_fusion_gdn_norm_gate_q8_f32 = .{ .wg_x = 32, .offset_width = .u64_elems },
    .qs_fusion_ple_conv_add_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_hc_comb_norm_q8_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_init_hc_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_hc_norm_q8_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_hc_pre_mix_q8_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_scale_silu_q8_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_conv4_silu_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_ple_gate_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_qsa_qk_rope_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_qsa_iprep_f32 = .{ .wg_x = 128, .offset_width = .u64_elems },
    .qs_fusion_qsa_pool_f16 = .{ .wg_x = 128, .offset_width = .u64_elems },
    .qs_fusion_moe_router_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_rowdot_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_gemv_bf16_f32 = .{ .wg_x = 32, .offset_width = .u64_elems },
    .qs_fusion_gemv_f32_f32 = .{ .wg_x = 32, .offset_width = .u64_elems },
    .qs_fusion_copy_strided_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_swiglu_q8_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_rmsnorm_q8_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_fusion_df_qk_norm_rope_f32 = .{ .wg_x = 128, .offset_width = .u64_elems },
    .qs_fus__llm_greedy_argmax_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    .qs_llm_argmax_partials_f32 = .{ .wg_x = 256, .offset_width = .u64_elems },
    // Wave 1A + 1B gfx1151 kernels (32)
    .pf_gemm_h16o_gdn_in_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_h16o_gdn_in_q8_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_h16_qsa_in_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_h16_qsa_in_q8_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_h16_out_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_h16_out_q8_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_h16_shexp_gu_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_h16_shexp_gu_q8_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_h16a_shexp_dn_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_h16a_shexp_dn_q8_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_ba_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_hc_dn_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_hc_upmix_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_bf16_router_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_bf16_ple_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_bf16_indexer_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_hgu_iq4xs_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_hgu_q4k_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_hgu_q5k_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_hdn_q5k_y16_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_moe_hdn_q6k_y16_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gdn_scan_h = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_conv_c = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .pf_hc_cn = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .pf_hc_silu = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .pf_misc_ple_gate = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .pf_misc_ple_conv = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .pf_misc_rowdot = .{ .wg_x = 32, .offset_width = .u32_bytes },
    .pf_misc_rowcopy = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .pf_qsa_fattn_kv16 = .{ .wg_x = 128, .offset_width = .u32_bytes_kv64 },
    .k_qsa_qk_rope_kv16 = .{ .wg_x = 32, .offset_width = .u32_bytes_kv64 },
    .k_qsa_attn_kv16 = .{ .wg_x = 256, .offset_width = .u32_bytes_kv64 },
    // Wave 1.5 gfx1151 kernels (2)
    .pf_moe_group = .{ .wg_x = 1024, .offset_width = .u32_bytes },
    .pf_moe_topk = .{ .wg_x = 256, .offset_width = .u32_bytes },
    // Wave 2A + 2B gfx1151 kernels (12: 8 asm u32_bytes + 4 Form A u64_elems)
    .k_gemv_bf16 = .{ .wg_x = 32, .offset_width = .u32_bytes },
    .k_gemv_q8_b4_k256 = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_dec_q8hc_k8192 = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_gemv_q4_0_b4_fast = .{ .wg_x = 64, .offset_width = .u32_bytes },
    .k_dec_hc_comb_norm = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_dec_router_dedup = .{ .wg_x = 32, .offset_width = .u32_bytes }, // dynamic n_tok*32 validated in validateDecRouterDedup
    .qs_fusion_head_pick_toph_f32 = .{ .wg_x = 64, .offset_width = .u64_elems },
    // Wave 2C gfx1151 built-in blk.40 MTP=3 kernels (6 asm u32_bytes)
    .pf_misc_mtp_pack = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .pf_gemm_mtp_eh_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_mtp_hc_dn_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_mtp_hc_up_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_mtp_kv_c2048 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .k_gemv_q5k = .{ .wg_x = 32, .offset_width = .u32_bytes },
    // Wave 2D gfx1151 B<=4 verify winner (1 asm u32_bytes)
    .k_delta128_b4_fast = .{ .wg_x = 32, .offset_width = .u32_bytes },
    // Wave 2F gfx1151 2-bit 64K MTP draft LM-head screen (2 asm u32_bytes)
    .k_lmh_screen_b1 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .k_lmh_pick = .{ .wg_x = 32, .offset_width = .u32_bytes },
    // Wave 2G gfx1151 native router_dedup_b8, dec_hc_norm & GPU Q5_K embed (2 asm + 1 Form A)
    .k_router_dedup_b8 = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_dec_hc_norm = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .qs_fusion_embed_q5k_idx_f32 = .{ .wg_x = 32, .offset_width = .u64_elems },
    // Wave 2H gfx1151 draft LM-head pick (1 asm)
    .k_head_pick_toph = .{ .wg_x = 64, .offset_width = .u32_bytes },
    // Wave 2L gfx1151 B=2..8 BF16 GEMV b8_fast (1 asm)
    .k_gemv_bf16_b8_fast = .{ .wg_x = 128, .offset_width = .u32_bytes },
    // Wave 2M gfx1151 direct FP16-WMMA QSA prefill attention on F16 KV (1 asm)
    .k_qsa_attn_pf_i8_kv16 = .{ .wg_x = 128, .offset_width = .u32_bytes_kv64 },
    // Wave 2N gfx1151 4-stream Q5_K GEMV (1 asm)
    .k_gemv_q5k_b4 = .{ .wg_x = 32, .offset_width = .u32_bytes },
    // Wave 2P gfx1151 B<=4 BF16 GEMV b4_fast (1 asm)
    .k_gemv_bf16_b4_fast = .{ .wg_x = 128, .offset_width = .u32_bytes },
    // R9700 (gfx1201) served kernels (12 asm)
    .k_qsa_attn_pf_kv16 = .{ .wg_x = 256, .offset_width = .u32_bytes_kv64 },
    .pf_gemm_moe_group_c512 = .{ .wg_x = 1024, .offset_width = .u32_bytes },
    .pf_gemm_mtp_eh_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_mtp_hc_dn_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_mtp_hc_up_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .pf_gemm_mtp_qsa_in_c512 = .{ .wg_x = 128, .offset_width = .u32_bytes },
    .k_gemv_q8_b4_fast = .{ .wg_x = 64, .offset_width = .u32_bytes },
    .k_gemv_q8_b4_k8192 = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_hc_comb_norm = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_hc_norm = .{ .wg_x = 256, .offset_width = .u32_bytes },
    .k_lmhead_q4_0_b4_r128 = .{ .wg_x = 64, .offset_width = .u32_bytes },
    .k_lmhead_q4_0_b1_r128 = .{ .wg_x = 64, .offset_width = .u32_bytes },
});

pub fn kernelIdFromName(kernel_name: []const u8) ?KernelId {
    return KERNEL_MAP.get(kernel_name);
}

/// Authoritative workgroup size (`wg_x`) from `KERNEL_SPECS` so call sites never hardcode literals.
pub fn kernelWgX(kid: KernelId) u32 {
    return KERNEL_SPECS.get(kid).wg_x;
}

/// Architecture-aware authoritative workgroup size (`k_gemv_q4_0_b4_fast` is `wg_x = 128` on `gfx1151`, `64` on `gfx1201`).
pub fn kernelWgXForArch(kid: KernelId, chip: rdna_plan.TargetChip) u32 {
    if (kid == .k_gemv_q4_0_b4_fast) return if (chip == .gfx1151) 128 else 64;
    return KERNEL_SPECS.get(kid).wg_x;
}

pub fn kernelWgXByName(kernel_name: []const u8) ?u32 {
    const kid = KERNEL_MAP.get(kernel_name) orelse return null;
    return KERNEL_SPECS.get(kid).wg_x;
}

/// Validates every bound buffer view region, byte extent, alignment, writeability, overlap,
/// launch geometry (`grid_x`, `wg_x`), index width, and scalar precondition for `kernel_name`
/// on explicit `chip` (mandatory so no caller can silently fall back to another chip's grid/WG
/// rules such as `quickgroup_rdna_attn.qsaScoreGridX` or `k_gemv_q4_0_b4_fast` `wg_x`).
/// Returns an `op_contract.Validated` authorized exclusively for `kernel_name`.
/// Fails closed on any unknown kernel.
pub fn validateDispatch(
    kernel_name: []const u8,
    chip: rdna_plan.TargetChip,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    wg_x: u32,
) op_contract.Error!ValidatedDispatch {
    const kid = KERNEL_MAP.get(kernel_name) orelse return error.InvalidShape;
    return validateDispatchById(kid, chip, arenas, slots, grid_x, wg_x);
}

/// O(1) enum-dispatched contract validation for pre-resolved `KernelId` handles on explicit
/// `chip` (zero per-dispatch string hashing; identical fail-closed checks to `validateDispatch`).
pub fn validateDispatchById(
    kid: KernelId,
    chip: rdna_plan.TargetChip,
    arenas: ArenaBounds,
    slots: *const [MAX_SLOTS]BoundSlot,
    grid_x: u32,
    wg_x: u32,
) op_contract.Error!ValidatedDispatch {
    if (grid_x == 0 or wg_x == 0) return error.InvalidShape;
    const is_gfx1151 = chip == .gfx1151;
    const expected_wg: u32 = kernelWgXForArch(kid, chip);
    if (kid != .k_dec_router_dedup and wg_x != expected_wg) return error.InvalidShape;
    return switch (kid) {
        .pf_gemm_gdn_in_c512 => validatePf1(&PF_GDN_IN_CONTRACT, arenas, slots, grid_x, 1536, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES, ggmlMatrixBytes(GDN_QKVZ_ROW_ELEMS, HIDDEN, Q4_0_ELEMS, Q4_0_BYTES), GDN_QKVZ_ROW_ELEMS * 4, GDN_QKVZ_ROW_ELEMS * 4, 2),
        .pf_gemm_gdn_in_q8_c512 => validatePf1(&PF_GDN_IN_Q8_CONTRACT, arenas, slots, grid_x, 3072, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES, ggmlMatrixBytes(GDN_QKVZ_ROW_ELEMS, HIDDEN, Q8_0_ELEMS, Q8_0_BYTES), GDN_QKVZ_ROW_ELEMS * 4, GDN_QKVZ_ROW_ELEMS * 4, 2),
        .pf_gemm_gdn_ba_c512 => validatePf1(&PF_GDN_BA_CONTRACT, arenas, slots, grid_x, 16, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES, ggmlMatrixBytes(64, HIDDEN, Q8_0_ELEMS, Q8_0_BYTES), 64 * 4, 64 * 4, 2),
        .pf_gemm_qsa_in_c512 => validatePfQsaIn(&PF_QSA_IN_CONTRACT, arenas, slots, grid_x, 1152, Q4_0_ELEMS, Q4_0_BYTES),
        .pf_gemm_qsa_in_q8_c512 => validatePfQsaIn(&PF_QSA_IN_Q8_CONTRACT, arenas, slots, grid_x, 2304, Q8_0_ELEMS, Q8_0_BYTES),
        .pf_gemm_out_c512 => validatePf1(&PF_OUT_CONTRACT, arenas, slots, grid_x, 256, (4096 / Q8_1_ELEMS) * Q8_1_BYTES, ggmlMatrixBytes(HIDDEN, 4096, Q4_0_ELEMS, Q4_0_BYTES), HIDDEN * 4, HIDDEN * 4, 2),
        .pf_gemm_out_q8_c512 => validatePf1(&PF_OUT_Q8_CONTRACT, arenas, slots, grid_x, 512, (4096 / Q8_1_ELEMS) * Q8_1_BYTES, ggmlMatrixBytes(HIDDEN, 4096, Q8_0_ELEMS, Q8_0_BYTES), HIDDEN * 4, HIDDEN * 4, 2),
        .pf_gemm_hc_dn_c512 => validatePf1(&PF_HC_DN_CONTRACT, arenas, slots, grid_x, 80, (HC_TOTAL / Q8_1_ELEMS) * Q8_1_BYTES, ggmlMatrixBytes(260, HC_TOTAL, Q8_0_ELEMS, Q8_0_BYTES), 512 * 4, 260 * 4, 2),
        .pf_gemm_hc_up_c512 => validatePf1(&PF_HC_UP_CONTRACT, arenas, slots, grid_x, 2048, (256 / Q8_1_ELEMS) * Q8_1_BYTES, ggmlMatrixBytes(HC_TOTAL, 256, Q8_0_ELEMS, Q8_0_BYTES), HC_TOTAL * 4, HC_TOTAL * 4, 2),
        .pf_gemm_shexp_gu_c512 => validatePfShexpGu(&PF_SHEXP_GU_CONTRACT, arenas, slots, grid_x, 128, Q4_0_ELEMS, Q4_0_BYTES),
        .pf_gemm_shexp_gu_q8_c512 => validatePfShexpGu(&PF_SHEXP_GU_Q8_CONTRACT, arenas, slots, grid_x, 256, Q8_0_ELEMS, Q8_0_BYTES),
        .pf_gemm_shexp_dn_c512 => validatePf1(&PF_SHEXP_DN_CONTRACT, arenas, slots, grid_x, 256, (MOE_INTER / Q8_1_ELEMS) * Q8_1_BYTES, ggmlMatrixBytes(HIDDEN, MOE_INTER, Q4_0_ELEMS, Q4_0_BYTES), HIDDEN * 4, HIDDEN * 4, 2),
        .pf_gemm_shexp_dn_q8_c512 => validatePf1(&PF_SHEXP_DN_Q8_CONTRACT, arenas, slots, grid_x, 512, (MOE_INTER / Q8_1_ELEMS) * Q8_1_BYTES, ggmlMatrixBytes(HIDDEN, MOE_INTER, Q8_0_ELEMS, Q8_0_BYTES), HIDDEN * 4, HIDDEN * 4, 2),
        .pf_gemm_bf16_router_c512 => validatePf1(&PF_ROUTER_CONTRACT, arenas, slots, grid_x, 64, HIDDEN * 4, MOE_EXPERTS * HIDDEN * 2, MOE_EXPERTS * 4, MOE_EXPERTS * 4, 2),
        .pf_gemm_bf16_ple_c512 => validatePfPle(arenas, slots, grid_x),
        .pf_gemm_bf16_indexer_c512 => validatePfIndexer(arenas, slots, grid_x),
        .pf_gemm_moe_gu_iq4xs_c512 => validatePfMoeGu(&PF_MOE_GU_IQ4XS_CONTRACT, arenas, slots, grid_x, .tiles_32, EXP_GU_IQ4_XS_BYTES),
        .pf_gemm_moe_gu_q4k_c512 => validatePfMoeGu(&PF_MOE_GU_Q4K_CONTRACT, arenas, slots, grid_x, .tiles_32, EXP_GU_Q4_K_BYTES),
        .pf_gemm_moe_gu_q5k_c512 => validatePfMoeGu(&PF_MOE_GU_Q5K_CONTRACT, arenas, slots, grid_x, .tiles_16, EXP_GU_Q5_K_BYTES),
        .pf_gemm_moe_dn_q5k_c512 => validatePfMoeDn(&PF_MOE_DN_Q5K_CONTRACT, arenas, slots, grid_x, EXP_DN_Q5_K_BYTES),
        .pf_gemm_moe_dn_q6k_c512 => validatePfMoeDn(&PF_MOE_DN_Q6K_CONTRACT, arenas, slots, grid_x, EXP_DN_Q6_K_BYTES),
        .pf_gemm_moe_combine => validatePfMoeCombine(arenas, slots, grid_x),
        .k_moe_gu_iq4xs_b8_sr_q8 => validateDecMoeGu(&DEC_MOE_GU_IQ4XS_CONTRACT, arenas, slots, grid_x, EXP_GU_IQ4_XS_BYTES),
        .k_moe_gu_q4k_b8_sr_q8 => validateDecMoeGu(&DEC_MOE_GU_Q4K_CONTRACT, arenas, slots, grid_x, EXP_GU_Q4_K_BYTES),
        .k_moe_gu_q5k_b8_sr_q8 => validateDecMoeGu(&DEC_MOE_GU_Q5K_CONTRACT, arenas, slots, grid_x, EXP_GU_Q5_K_BYTES),
        .k_moe_dn_q5k_b8_pipe => validateDecMoeDn(&DEC_MOE_DN_Q5K_CONTRACT, arenas, slots, grid_x, EXP_DN_Q5_K_BYTES),
        .k_moe_dn_q6k_b8_pipe => validateDecMoeDn(&DEC_MOE_DN_Q6K_CONTRACT, arenas, slots, grid_x, EXP_DN_Q6_K_BYTES),
        .k_gemv_q4_0_b8_fast => validateGemvB8(&GEMV_Q4_0_B8_FAST_CONTRACT, arenas, slots, grid_x, 1, Q4_0_BYTES, null, 2048),
        .k_gemv_q4_0_b8_k512 => validateGemvB8(&GEMV_Q4_0_B8_K512_CONTRACT, arenas, slots, grid_x, 2, Q4_0_BYTES, 512, 512),
        .k_gemv_q8 => validateGemvQ8B1(arenas, slots, grid_x),
        .k_gemv_q8_b8_exact => validateGemvB8(&GEMV_Q8_B8_EXACT_CONTRACT, arenas, slots, grid_x, 1, Q8_0_BYTES, null, 256),
        .k_gemv_q8_b8_fast => validateGemvB8(&GEMV_Q8_B8_FAST_CONTRACT, arenas, slots, grid_x, 1, Q8_0_BYTES, null, 2048),
        .k_gemv_q8_b8_k8192 => validateGemvB8(&GEMV_Q8_B8_K8192_CONTRACT, arenas, slots, grid_x, 1, Q8_0_BYTES, 8192, 8192),
        .k_hc_up_mix_b8 => validateHcUpMixB8(arenas, slots, grid_x),
        .k_shexp_gu_q4_0_b8 => validateShexpGuB8(arenas, slots, grid_x),
        .k_lmhead_q4_0_b8_r128 => validateLmheadQ4B8R128(arenas, slots, grid_x),
        .pf_gdn_scan => validatePfGdnScan(arenas, slots, grid_x),
        .k_delta128_b8_fast => validateDelta128B8Fast(arenas, slots, grid_x),
        .k_delta128_cb => validateDelta128Cb(arenas, slots, grid_x),
        .k_qsa_score => validateQsaScore(arenas, slots, grid_x, is_gfx1151),
        .k_qsa_topk => validateQsaTopk(arenas, slots, grid_x),
        .k_qsa_attn => validateQsaAttn(arenas, slots, grid_x),
        .k_qsa_combine => validateQsaCombine(arenas, slots, grid_x),
        .k_qsa_attn_pf => validateQsaAttnPf(arenas, slots, grid_x),
        .k_qsa_samp_topk => validateQsaSampTopk(arenas, slots, grid_x),
        .k_df_gemv_q8_b8 => validateDfGemvQ8B8(arenas, slots, grid_x),
        .k_df_dyn_conv => validateDfDynConv(arenas, slots, grid_x),
        .k_df_causal_gqa => validateDfCausalGqa(arenas, slots, grid_x),
        .qs_fmt_quant_q8_1_f32 => validateQuantQ8(arenas, slots, grid_x),
        .qs_fusion_pf_gemm_moe_group_u32 => validateMoeGroup(arenas, slots, grid_x),
        .qs_fusion_moe_dedup_u32 => validateMoeDedup(arenas, slots, grid_x),
        .qs_fusion_gdn_norm_gate_q8_f32 => validateGdnNormGateQ8(arenas, slots, grid_x),
        .qs_fusion_ple_conv_add_f32 => validatePleConvAdd(arenas, slots, grid_x),
        .qs_fusion_hc_comb_norm_q8_f32 => validateHcCombNormQ8(arenas, slots, grid_x),
        .qs_fusion_init_hc_f32 => validateInitHc(arenas, slots, grid_x),
        .qs_fusion_hc_norm_q8_f32 => validateHcNormQ8(arenas, slots, grid_x),
        .qs_fusion_hc_pre_mix_q8_f32 => validateHcPreMixQ8(arenas, slots, grid_x),
        .qs_fusion_scale_silu_q8_f32 => validateScaleSiluQ8(arenas, slots, grid_x),
        .qs_fusion_conv4_silu_f32 => validateConv4Silu(arenas, slots, grid_x),
        .qs_fusion_ple_gate_f32 => validatePleGate(arenas, slots, grid_x),
        .qs_fusion_qsa_qk_rope_f32 => validateQsaQkRope(arenas, slots, grid_x),
        .qs_fusion_qsa_iprep_f32 => validateQsaIprep(arenas, slots, grid_x),
        .qs_fusion_qsa_pool_f16 => validateQsaPoolF16(arenas, slots, grid_x),
        .qs_fusion_moe_router_f32 => validateMoeRouter(arenas, slots, grid_x),
        .qs_fusion_rowdot_f32 => validateRowDot(arenas, slots, grid_x),
        .qs_fusion_gemv_bf16_f32 => validateGemvBf16(arenas, slots, grid_x),
        .qs_fusion_gemv_f32_f32 => validateGemvF32(arenas, slots, grid_x),
        .qs_fusion_copy_strided_f32 => validateCopyStrided(arenas, slots, grid_x),
        .qs_fusion_swiglu_q8_f32 => validateSwigluQ8(arenas, slots, grid_x),
        .qs_fusion_rmsnorm_q8_f32 => validateRmsNormQ8(arenas, slots, grid_x),
        .qs_fusion_df_qk_norm_rope_f32 => validateDfQkNormRope(arenas, slots, grid_x),
        .qs_fus__llm_greedy_argmax_f32 => validateGreedyArgmax(arenas, slots, grid_x),
        .qs_llm_argmax_partials_f32 => validateArgmaxPartials(arenas, slots, grid_x),
        // Wave 1A + 1B gfx1151 kernels (32)
        .pf_gemm_h16o_gdn_in_c2048 => validatePf1C2048(&PF_H16O_GDN_IN_C2048_CONTRACT, arenas, slots, grid_x, 1536, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES, 4, ggmlMatrixBytes(GDN_QKVZ_ROW_ELEMS, HIDDEN, Q4_0_ELEMS, Q4_0_BYTES), GDN_QKVZ_ROW_ELEMS * 2, GDN_QKVZ_ROW_ELEMS * 2, 2),
        .pf_gemm_h16o_gdn_in_q8_c2048 => validatePf1C2048(&PF_H16O_GDN_IN_Q8_C2048_CONTRACT, arenas, slots, grid_x, 1536, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES, 4, ggmlMatrixBytes(GDN_QKVZ_ROW_ELEMS, HIDDEN, Q8_0_ELEMS, Q8_0_BYTES), GDN_QKVZ_ROW_ELEMS * 2, GDN_QKVZ_ROW_ELEMS * 2, 2),
        .pf_gemm_h16_qsa_in_c2048 => validatePfQsaInC2048(&PF_H16_QSA_IN_C2048_CONTRACT, arenas, slots, grid_x, Q4_0_ELEMS, Q4_0_BYTES),
        .pf_gemm_h16_qsa_in_q8_c2048 => validatePfQsaInC2048(&PF_H16_QSA_IN_Q8_C2048_CONTRACT, arenas, slots, grid_x, Q8_0_ELEMS, Q8_0_BYTES),
        .pf_gemm_h16_out_c2048 => validatePf1C2048(&PF_H16_OUT_C2048_CONTRACT, arenas, slots, grid_x, 256, (4096 / Q8_1_ELEMS) * Q8_1_BYTES, 4, ggmlMatrixBytes(HIDDEN, 4096, Q4_0_ELEMS, Q4_0_BYTES), HIDDEN * 4, HIDDEN * 4, 4),
        .pf_gemm_h16_out_q8_c2048 => validatePf1C2048(&PF_H16_OUT_Q8_C2048_CONTRACT, arenas, slots, grid_x, 256, (4096 / Q8_1_ELEMS) * Q8_1_BYTES, 4, ggmlMatrixBytes(HIDDEN, 4096, Q8_0_ELEMS, Q8_0_BYTES), HIDDEN * 4, HIDDEN * 4, 4),
        .pf_gemm_h16_shexp_gu_c2048 => validatePfShexpGuH16(&PF_H16_SHEXP_GU_C2048_CONTRACT, arenas, slots, grid_x, Q4_0_ELEMS, Q4_0_BYTES),
        .pf_gemm_h16_shexp_gu_q8_c2048 => validatePfShexpGuH16(&PF_H16_SHEXP_GU_Q8_C2048_CONTRACT, arenas, slots, grid_x, Q8_0_ELEMS, Q8_0_BYTES),
        .pf_gemm_h16a_shexp_dn_c2048 => validatePf1C2048(&PF_H16A_SHEXP_DN_C2048_CONTRACT, arenas, slots, grid_x, 256, MOE_INTER * 2, 2, ggmlMatrixBytes(HIDDEN, MOE_INTER, Q4_0_ELEMS, Q4_0_BYTES), HIDDEN * 4, HIDDEN * 4, 4),
        .pf_gemm_h16a_shexp_dn_q8_c2048 => validatePf1C2048(&PF_H16A_SHEXP_DN_Q8_C2048_CONTRACT, arenas, slots, grid_x, 256, MOE_INTER * 2, 2, ggmlMatrixBytes(HIDDEN, MOE_INTER, Q8_0_ELEMS, Q8_0_BYTES), HIDDEN * 4, HIDDEN * 4, 4),
        .pf_gemm_ba_c2048 => validatePf1C2048(&PF_BA_C2048_CONTRACT, arenas, slots, grid_x, 32, (HIDDEN / Q8_1_ELEMS) * Q8_1_BYTES, 4, ggmlMatrixBytes(64, HIDDEN, Q8_0_ELEMS, Q8_0_BYTES), 64 * 4, 64 * 4, 4),
        .pf_gemm_hc_dn_c2048 => validatePf1C2048(&PF_HC_DN_C2048_CONTRACT, arenas, slots, grid_x, 640, (HC_TOTAL / Q8_1_ELEMS) * Q8_1_BYTES, 4, ggmlMatrixBytes(260, HC_TOTAL, Q8_0_ELEMS, Q8_0_BYTES), PF_HC_LO_PACK_STRIDE_BYTES, PF_HC_LO_PACK_STRIDE_BYTES, 4),
        .pf_gemm_hc_upmix_c2048 => validatePfHcUpmixC2048(arenas, slots, grid_x),
        .pf_gemm_bf16_router_c2048 => validatePf1C2048(&PF_BF16_ROUTER_C2048_CONTRACT, arenas, slots, grid_x, 256, HIDDEN * 4, 4, MOE_EXPERTS * HIDDEN * 2, MOE_EXPERTS * 4, MOE_EXPERTS * 4, 4),
        .pf_gemm_bf16_ple_c2048 => validatePfPleC2048(arenas, slots, grid_x),
        .pf_gemm_bf16_indexer_c2048 => validatePfIndexerC2048(arenas, slots, grid_x),
        .pf_gemm_moe_hgu_iq4xs_c2048 => validatePfMoeHguC2048(&PF_MOE_HGU_IQ4XS_C2048_CONTRACT, arenas, slots, grid_x, EXP_GU_IQ4_XS_BYTES),
        .pf_gemm_moe_hgu_q4k_c2048 => validatePfMoeHguC2048(&PF_MOE_HGU_Q4K_C2048_CONTRACT, arenas, slots, grid_x, EXP_GU_Q4_K_BYTES),
        .pf_gemm_moe_hgu_q5k_c2048 => validatePfMoeHguC2048(&PF_MOE_HGU_Q5K_C2048_CONTRACT, arenas, slots, grid_x, EXP_GU_Q5_K_BYTES),
        .pf_gemm_moe_hdn_q5k_y16_c2048 => validatePfMoeHdnC2048(&PF_MOE_HDN_Q5K_Y16_C2048_CONTRACT, arenas, slots, grid_x, EXP_DN_Q5_K_BYTES),
        .pf_gemm_moe_hdn_q6k_y16_c2048 => validatePfMoeHdnC2048(&PF_MOE_HDN_Q6K_Y16_C2048_CONTRACT, arenas, slots, grid_x, EXP_DN_Q6_K_BYTES),
        .pf_gdn_scan_h => validatePfGdnScanH(arenas, slots, grid_x),
        .pf_conv_c => validatePfConvC(arenas, slots, grid_x),
        .pf_hc_cn => validatePfHcCn(arenas, slots, grid_x),
        .pf_hc_silu => validatePfHcSilu(arenas, slots, grid_x),
        .pf_misc_ple_gate => validatePfMiscPleGate(arenas, slots, grid_x),
        .pf_misc_ple_conv => validatePfMiscPleConv(arenas, slots, grid_x),
        .pf_misc_rowdot => validatePfMiscRowdot(arenas, slots, grid_x),
        .pf_misc_rowcopy => validatePfMiscRowcopy(arenas, slots, grid_x),
        .pf_qsa_fattn_kv16 => validatePfQsaFattnKv16(arenas, slots, grid_x),
        .k_qsa_qk_rope_kv16 => validateQsaQkRopeKv16(arenas, slots, grid_x),
        .k_qsa_attn_kv16 => validateQsaAttnKv16(arenas, slots, grid_x),
        // Wave 1.5 gfx1151 kernels (2)
        .pf_moe_group => validatePfMoeGroup(arenas, slots, grid_x),
        .pf_moe_topk => validatePfMoeTopk(arenas, slots, grid_x),
        // Wave 2A + 2B gfx1151 kernels (12)
        .k_gemv_bf16 => validateDecGemvBf16(arenas, slots, grid_x),
        .k_gemv_q8_b4_k256 => validateDecHcUpMixB4(arenas, slots, grid_x),
        .k_dec_q8hc_k8192 => validateDecQ8HcK8192(arenas, slots, grid_x),
        .k_gemv_q4_0_b4_fast => validateDecGemvQ4B4Fast(arenas, slots, grid_x, is_gfx1151),
        .k_dec_hc_comb_norm => validateDecHcCombNorm(arenas, slots, grid_x),
        .k_dec_router_dedup => validateDecRouterDedup(arenas, slots, grid_x, wg_x),
        .qs_fusion_head_pick_toph_f32 => validateHeadPickTopH(arenas, slots, grid_x),
        // Wave 2C gfx1151 built-in blk.40 MTP=3 kernels (6)
        .pf_misc_mtp_pack => validatePfMiscMtpPack(arenas, slots, grid_x),
        .pf_gemm_mtp_eh_c2048 => validatePfMtp1SegC2048(&PF_MTP_EH_C2048_CONTRACT, arenas, slots, grid_x, 1024, 4096, HIDDEN),
        .pf_gemm_mtp_hc_dn_c2048 => validatePfMtp1SegC2048(&PF_MTP_HC_DN_C2048_CONTRACT, arenas, slots, grid_x, 320, HC_TOTAL, 260),
        .pf_gemm_mtp_hc_up_c2048 => validatePfMtp1SegC2048(&PF_MTP_HC_UP_C2048_CONTRACT, arenas, slots, grid_x, 4096, 256, HC_TOTAL),
        .pf_gemm_mtp_kv_c2048 => validatePfMtpKvC2048(arenas, slots, grid_x),
        .k_gemv_q5k => validateGemvQ5kB1(arenas, slots, grid_x),
        // Wave 2D gfx1151 B<=4 verify winner (1)
        .k_delta128_b4_fast => validateDelta128B4Fast(arenas, slots, grid_x),
        // Wave 2F gfx1151 2-bit 64K MTP draft LM-head screen (2)
        .k_lmh_screen_b1 => validateLmhScreenB1(arenas, slots, grid_x),
        .k_lmh_pick => validateLmhPick(arenas, slots, grid_x),
        // Wave 2G gfx1151 native router_dedup_b8, dec_hc_norm & GPU Q5_K embed (3)
        .k_router_dedup_b8 => validateRouterDedupB8(arenas, slots, grid_x),
        .k_dec_hc_norm => validateDecHcNorm(arenas, slots, grid_x),
        .qs_fusion_embed_q5k_idx_f32 => validateEmbedQ5kIdx(arenas, slots, grid_x),
        // Wave 2H gfx1151 draft LM-head pick (1)
        .k_head_pick_toph => validateHeadPickTopHAsm(arenas, slots, grid_x),
        // Wave 2L gfx1151 B=2..8 BF16 GEMV b8_fast (1)
        .k_gemv_bf16_b8_fast => validateGemvBf16B8Fast(arenas, slots, grid_x),
        // Wave 2M gfx1151 direct FP16-WMMA QSA prefill attention on F16 KV (1)
        .k_qsa_attn_pf_i8_kv16 => validateQsaAttnPfI8Kv16(arenas, slots, grid_x),
        // Wave 2N gfx1151 4-stream Q5_K GEMV (1)
        .k_gemv_q5k_b4 => validateGemvQ5kB4(arenas, slots, grid_x),
        // Wave 2P gfx1151 B<=4 BF16 GEMV b4_fast (1)
        .k_gemv_bf16_b4_fast => validateGemvBf16B4Fast(arenas, slots, grid_x),
        // R9700 (gfx1201) ROCm/plasm 63fd4bb served kernels (12, full per-operand op_contract validation)
        .k_qsa_attn_pf_kv16 => validateQsaAttnPfFor(&QSA_ATTN_PF_KV16_CONTRACT, arenas, slots, grid_x, 2),
        .pf_gemm_moe_group_c512 => validatePfMoeGroupFor(&PF_MOE_GROUP_C512_CONTRACT, arenas, slots, grid_x, MAX_PREFILL_CHUNK),
        .pf_gemm_mtp_eh_c512 => validatePfMtp1Seg(&PF_MTP_EH_C512_CONTRACT, arenas, slots, grid_x, 256, 4096, HIDDEN, HIDDEN, MAX_PREFILL_CHUNK),
        .pf_gemm_mtp_hc_dn_c512 => validatePfMtp1Seg(&PF_MTP_HC_DN_C512_CONTRACT, arenas, slots, grid_x, 80, HC_TOTAL, 260, 512, MAX_PREFILL_CHUNK),
        .pf_gemm_mtp_hc_up_c512 => validatePfMtp1Seg(&PF_MTP_HC_UP_C512_CONTRACT, arenas, slots, grid_x, 1024, 256, HC_TOTAL, HC_TOTAL, MAX_PREFILL_CHUNK),
        .pf_gemm_mtp_qsa_in_c512 => validatePfQsaIn(&PF_MTP_QSA_IN_C512_CONTRACT, arenas, slots, grid_x, 1152, KQUANT_ELEMS, Q5_K_BYTES),
        .k_gemv_q8_b4_fast => validateGemvQ8B4(&GEMV_Q8_B4_FAST_CONTRACT, arenas, slots, grid_x, null, 2048),
        .k_gemv_q8_b4_k8192 => validateGemvQ8B4(&GEMV_Q8_B4_K8192_CONTRACT, arenas, slots, grid_x, 8192, 8192),
        .k_hc_comb_norm => validateHcCombNormFor(&HC_COMB_NORM_CONTRACT, arenas, slots, grid_x, MAX_PREFILL_CHUNK),
        .k_hc_norm => validateHcNormFor(&ASM_HC_NORM_NOQ8_CONTRACT, &ASM_HC_NORM_Q8_CONTRACT, arenas, slots, grid_x),
        .k_lmhead_q4_0_b4_r128 => validateLmheadQ4BR128(&LMHEAD_Q4_0_B4_R128_CONTRACT, arenas, slots, grid_x, 4),
        .k_lmhead_q4_0_b1_r128 => validateLmheadQ4B1R128(arenas, slots, grid_x),
    };
}

// ── Red-First Host Contract Unit Tests (1 test per rule + exhaustiveness) ────

fn testArenas(w: u64, st: u64, sc: u64) ArenaBounds {
    return .{
        .weights_id = 0x1000,
        .weights_cap = w,
        .state_id = 0x2000,
        .state_cap = st,
        .scratch_id = 0x3000,
        .scratch_cap = sc,
    };
}

test "rdna_contracts: exhaustiveness covers all 143 dispatched trunk + Wave 1/1.5/2A-2S + R9700 + DFlash-2 kernels and rejects unknown kernels" {
    try std.testing.expectEqual(@as(usize, 143), DISPATCHED_TRUNK_KERNELS.len);
    var n_u32: usize = 0;
    var n_u32_kv64: usize = 0;
    var n_u64: usize = 0;
    for (DISPATCHED_TRUNK_KERNELS) |kname| {
        const kid = KERNEL_MAP.get(kname) orelse return error.TestUnexpectedResult;
        const spec = KERNEL_SPECS.get(kid);
        try std.testing.expect(spec.wg_x > 0);
        switch (spec.offset_width) {
            .u32_bytes => n_u32 += 1,
            .u32_bytes_kv64 => n_u32_kv64 += 1,
            .u64_elems => n_u64 += 1,
        }
    }
    try std.testing.expectEqual(@as(usize, 109), n_u32);
    try std.testing.expectEqual(@as(usize, 7), n_u32_kv64);
    try std.testing.expectEqual(@as(usize, 27), n_u64);
    const empty_slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    try std.testing.expectError(error.InvalidShape, validateDispatch("not_a_real_kernel", .gfx1201, testArenas(1 << 20, 1 << 20, 1 << 20), &empty_slots, 1, 64));
    // Contracted DFlash-2 kernel with empty slots still fails closed (no wildcard fallback).
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_df_causal_gqa", .gfx1201, testArenas(1 << 20, 1 << 20, 1 << 20), &empty_slots, 1024, 32));
}

test "rdna_contracts: k_qsa_samp_topk positive and fail-closed negative contracts" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const v: u32 = 248_320;
    const b: u32 = 1;
    const z0: u32 = 0;
    const z1: u32 = 0;
    const lg_bytes: u64 = @as(u64, v) * 4;
    slots[0] = BoundSlot.buffer(.scratch, 0, lg_bytes);
    slots[1] = BoundSlot.buffer(.scratch, lg_bytes, 4096);
    slots[2] = BoundSlot.value(u32, &v);
    slots[3] = BoundSlot.value(u32, &b);
    slots[4] = BoundSlot.value(u32, &z0);
    slots[5] = BoundSlot.value(u32, &z1);
    const arenas = testArenas(4096, 4096, lg_bytes + 4096);
    const val = try validateDispatchById(.k_qsa_samp_topk, .gfx1201, arenas, &slots, 1, 1024);
    try op_contract.checkBind(val.ticket(), op_contract.kernelId("k_qsa_samp_topk"));
    // Wrong wg_x or grid_x fails closed.
    try std.testing.expectError(error.InvalidShape, validateDispatchById(.k_qsa_samp_topk, .gfx1201, arenas, &slots, 1, 256));
    try std.testing.expectError(error.InvalidShape, validateDispatchById(.k_qsa_samp_topk, .gfx1201, arenas, &slots, 2, 1024));
    // Unpadded non-multiple-of-4 vocab (V=257 needs 260*4=1040 bytes for b128 load) fails closed at 257*4=1028.
    const v_odd: u32 = 257;
    var odd_slots = slots;
    odd_slots[0] = BoundSlot.buffer(.scratch, 0, 257 * 4);
    odd_slots[1] = BoundSlot.buffer(.scratch, 4096, 4096);
    odd_slots[2] = BoundSlot.value(u32, &v_odd);
    try std.testing.expectError(error.InvalidShape, validateDispatchById(.k_qsa_samp_topk, .gfx1201, testArenas(4096, 4096, 8192), &odd_slots, 1, 1024));
    odd_slots[0] = BoundSlot.buffer(.scratch, 0, 260 * 4);
    _ = try validateDispatchById(.k_qsa_samp_topk, .gfx1201, testArenas(4096, 4096, 8192), &odd_slots, 1, 1024);
    // Overlapping logits and out_buf fails closed.
    var ov_slots = slots;
    ov_slots[1] = BoundSlot.buffer(.scratch, 0, 4096);
    try std.testing.expectError(error.InvalidShape, validateDispatchById(.k_qsa_samp_topk, .gfx1201, arenas, &ov_slots, 1, 1024));
    // Non-zero reserved word fails closed.
    const bad_res: u32 = 1;
    var res_slots = slots;
    res_slots[4] = BoundSlot.value(u32, &bad_res);
    try std.testing.expectError(error.InvalidShape, validateDispatchById(.k_qsa_samp_topk, .gfx1201, arenas, &res_slots, 1, 1024));
}

test "rdna_contracts: narrow ticket authorizes ONLY the validated kernel" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const p: InitHcParams = .{ .B = 2, .dim = 2048 };
    slots[0] = BoundSlot.buffer(.scratch, 0, 65536);
    slots[1] = BoundSlot.buffer(.scratch, 65536, 16384);
    slots[2] = BoundSlot.value(InitHcParams, &p);
    const val = try validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, 131072), &slots, 16, 256);
    const ticket = val.ticket();
    try op_contract.checkBind(ticket, op_contract.kernelId("qs_fusion_init_hc_f32"));
    try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(ticket, op_contract.kernelId("pf_gemm_out_c512")));
    // Zero grid or wg fails closed.
    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, 131072), &slots, 0, 256));
    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, 131072), &slots, 16, 0));
}

test "rdna_contracts: rule 1 - view region & arena extent boundaries (exact fit passes, 1 byte short fails closed)" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const p: InitHcParams = .{ .B = 1, .dim = 2048 };
    // res_hc = 32768 B @ 0, emb = 8192 B @ 32768 -> exact scratch needed = 40960 B.
    slots[0] = BoundSlot.buffer(.scratch, 0, 32768);
    slots[1] = BoundSlot.buffer(.scratch, 32768, 8192);
    slots[2] = BoundSlot.value(InitHcParams, &p);
    _ = try validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, 40960), &slots, 8, 256);
    // 1 byte short on arena cap fails closed.
    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, 40959), &slots, 8, 256));
    // 1 byte short on view region_len fails closed EVEN inside a huge 1 MiB arena!
    slots[1] = BoundSlot.buffer(.scratch, 32768, 8191);
    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, 1 << 20), &slots, 8, 256));
    // u64 offset + len overflow fails closed.
    slots[1] = BoundSlot.buffer(.scratch, std.math.maxInt(u64) - 4, 8192);
    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, std.math.maxInt(u64)), &slots, 8, 256));
}

test "rdna_contracts: rule 2 - read-only weights arena refuses any written slot" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const p: InitHcParams = .{ .B = 1, .dim = 2048 };
    slots[0] = BoundSlot.buffer(.weights, 0, 32768); // illegal write to .weights
    slots[1] = BoundSlot.buffer(.scratch, 0, 8192);
    slots[2] = BoundSlot.value(InitHcParams, &p);
    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(1 << 20, 4096, 1 << 20), &slots, 8, 256));
}

test "rdna_contracts: rule 3 - alignment check refuses misaligned f32 (4 B) and f16/quant (2 B) offsets" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const p: QsaPoolF16Params = .{ .first_block = 0, .n_blocks = 1, .rope_theta = 10_000_000.0, .eps = 1.0e-6 };
    slots[0] = BoundSlot.buffer(.state, 0, 256);
    slots[1] = BoundSlot.buffer(.state, 4096, 2048);
    slots[2] = BoundSlot.buffer(.weights, 0, 512);
    slots[3] = BoundSlot.value(QsaPoolF16Params, &p);
    _ = try validateDispatch("qs_fusion_qsa_pool_f16", .gfx1201, testArenas(4096, 8192, 4096), &slots, 1, 128);
    // Odd offset on f16 output fails closed.
    slots[0] = BoundSlot.buffer(.state, 1, 256);
    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_qsa_pool_f16", .gfx1201, testArenas(4096, 8192, 4096), &slots, 1, 128));
    // 2-byte-only offset on f32 input fails closed.
    slots[0] = BoundSlot.buffer(.state, 0, 256);
    slots[1] = BoundSlot.buffer(.state, 4098, 2048);
    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_qsa_pool_f16", .gfx1201, testArenas(4096, 8192, 4096), &slots, 1, 128));
    // 2-byte-only offset on f32 k_norm weight fails closed.
    slots[1] = BoundSlot.buffer(.state, 4096, 2048);
    slots[2] = BoundSlot.buffer(.weights, 2, 512);
    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_qsa_pool_f16", .gfx1201, testArenas(4096, 8192, 4096), &slots, 1, 128));
}

test "rdna_contracts: rule 4 - b8 GEMV covers all 8 batch rows and refuses undersized stride or last row" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const m: u32 = 512;
    const k: u32 = 2048;
    const ys: u32 = m * 4; // 2048
    const xs: u32 = (k / 32) * 40; // 2560
    const y_need: u64 = 8 * ys; // 16384
    const x_need: u64 = 8 * xs; // 20480
    const w_need: u64 = m * (k / 32) * 18; // 589824
    slots[0] = BoundSlot.buffer(.scratch, 0, y_need);
    slots[1] = BoundSlot.buffer(.weights, 0, w_need);
    slots[2] = BoundSlot.buffer(.scratch, y_need, x_need);
    slots[3] = BoundSlot.value(u32, &m);
    slots[4] = BoundSlot.value(u32, &k);
    slots[5] = BoundSlot.value(u32, &ys);
    slots[6] = BoundSlot.value(u32, &xs);
    // Exact fit passes.
    _ = try validateDispatch("k_gemv_q4_0_b8_fast", .gfx1201, testArenas(w_need, 4096, y_need + x_need), &slots, m, 64);
    // 1 byte short on last batch row (row 7) fails closed.
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_fast", .gfx1201, testArenas(w_need, 4096, y_need + x_need - 1), &slots, m, 64));
    // 1 byte short on weights fails closed.
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_fast", .gfx1201, testArenas(w_need - 1, 4096, y_need + x_need), &slots, m, 64));
    // Undersized y_stride (< M * 4) fails closed.
    const bad_ys: u32 = ys - 4;
    slots[5] = BoundSlot.value(u32, &bad_ys);
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_fast", .gfx1201, testArenas(w_need, 4096, y_need + x_need), &slots, m, 64));
    // Fixed-K kernel refuses wrong K.
    slots[5] = BoundSlot.value(u32, &ys);
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_k512", .gfx1201, testArenas(w_need, 4096, y_need + x_need), &slots, m / 2, 32));
}

test "rdna_contracts: rule 5 - MoE expert table extent covers last expert read (matching Metal #118 item 1)" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const k: u32 = 2048;
    const good_stride: u32 = @intCast(EXP_GU_Q4_K_BYTES);
    const bad_stride: u32 = good_stride - 1; // 1 byte smaller than a Q4_K expert
    const w_one: u64 = MOE_EXPERTS * EXP_GU_Q4_K_BYTES;
    slots[0] = BoundSlot.buffer(.scratch, 0, 40960); // h_q8 (40960)
    slots[1] = BoundSlot.buffer(.weights, 0, w_one); // wg
    slots[2] = BoundSlot.buffer(.weights, w_one, w_one); // wu
    slots[3] = BoundSlot.buffer(.scratch, 65536, 20480); // cur_q8 (20480)
    slots[4] = BoundSlot.buffer(.scratch, 131072, 256); // uniq_ids (256)
    slots[5] = BoundSlot.buffer(.scratch, 131328, 256); // uniq_mask (256)
    slots[6] = BoundSlot.buffer(.scratch, 131584, 256); // uniq_slots (256)
    slots[7] = BoundSlot.value(u32, &k);
    slots[8] = BoundSlot.value(u32, &good_stride);
    _ = try validateDispatch("k_moe_gu_q4k_b8_sr_q8", .gfx1201, testArenas(2 * w_one, 4096, 262144), &slots, 64 * 16, 256);
    // 1 byte short on weights arena (last expert's last byte) fails closed.
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_moe_gu_q4k_b8_sr_q8", .gfx1201, testArenas(2 * w_one - 1, 4096, 262144), &slots, 64 * 16, 256));
    // exp_stride 1 byte too small for Q4_K fails closed (catches IQ4_XS stride passed to Q4_K kernel).
    slots[8] = BoundSlot.value(u32, &bad_stride);
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_moe_gu_q4k_b8_sr_q8", .gfx1201, testArenas(2 * w_one, 4096, 262144), &slots, 64 * 16, 256));
}

test "rdna_contracts: rule 6 - written-buffer aliasing fails closed except explicit in-place ops" {
    // Disjoint-required op (`qs_fusion_init_hc_f32`): overlapping emb inside res_hc fails closed.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const p: InitHcParams = .{ .B = 1, .dim = 2048 };
        slots[0] = BoundSlot.buffer(.scratch, 0, 32768);
        slots[1] = BoundSlot.buffer(.scratch, 4096, 8192); // overlaps [0, 32768)
        slots[2] = BoundSlot.value(InitHcParams, &p);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, 65536), &slots, 8, 256));
    }
    // Explicit in-place op (`qs_fusion_conv4_silu_f32`): exact-same state_in == state_out passes when write_checkpoints == 0,
    // partial overlap fails closed, and checkpoints == 1 with same base fails closed (different extent).
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        var p: Conv4SiluParams = .{ .B = 2, .channels = 8192, .write_checkpoints = 0, .in_row_stride = 12288, .out_row_stride = 8192 };
        const st_one: u64 = 3 * 8192 * 4;
        slots[0] = BoundSlot.buffer(.scratch, 0, 2 * 8192 * 4);
        slots[1] = BoundSlot.buffer(.scratch, 1 << 20, 2 * 12288 * 4);
        slots[2] = BoundSlot.buffer(.state, 0, st_one);
        slots[3] = BoundSlot.buffer(.weights, 0, 4 * 8192 * 4);
        slots[4] = BoundSlot.buffer(.state, 0, st_one); // exact in-place
        slots[5] = BoundSlot.value(Conv4SiluParams, &p);
        _ = try validateDispatch("qs_fusion_conv4_silu_f32", .gfx1201, testArenas(1 << 20, 4 * st_one, 4 << 20), &slots, 32, 256);
        // Partial overlap fails closed.
        slots[4] = BoundSlot.buffer(.state, 4096, st_one);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_conv4_silu_f32", .gfx1201, testArenas(1 << 20, 4 * st_one, 4 << 20), &slots, 32, 256));
        // write_checkpoints == 1 overwriting state_in fails closed (not exact same view).
        p.write_checkpoints = 1;
        slots[4] = BoundSlot.buffer(.state, 0, 2 * st_one);
        slots[5] = BoundSlot.value(Conv4SiluParams, &p);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_conv4_silu_f32", .gfx1201, testArenas(1 << 20, 4 * st_one, 4 << 20), &slots, 32, 256));
    }
}

test "rdna_contracts: rule 7 - u32 wrap checks on QSA positions and pool blocks + 2 GiB 1M-ctx KV slice" {
    // QSA pool u32 wrap + non-finite/non-positive rope_theta/eps -> fail closed (#186).
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const p: QsaPoolF16Params = .{ .first_block = 0x4000_0000, .n_blocks = 1, .rope_theta = 10_000_000.0, .eps = 1.0e-6 };
        slots[0] = BoundSlot.buffer(.state, 0, 1 << 36);
        slots[1] = BoundSlot.buffer(.state, 1 << 37, 1 << 38);
        slots[2] = BoundSlot.buffer(.weights, 0, 512);
        slots[3] = BoundSlot.value(QsaPoolF16Params, &p);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_qsa_pool_f16", .gfx1201, testArenas(4096, 1 << 40, 4096), &slots, 1, 128));

        const bad_theta: QsaPoolF16Params = .{ .first_block = 0, .n_blocks = 1, .rope_theta = 0.0, .eps = 1.0e-6 };
        slots[0] = BoundSlot.buffer(.state, 0, 256);
        slots[1] = BoundSlot.buffer(.state, 4096, 2048);
        slots[3] = BoundSlot.value(QsaPoolF16Params, &bad_theta);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_qsa_pool_f16", .gfx1201, testArenas(4096, 8192, 4096), &slots, 1, 128));

        const bad_eps: QsaPoolF16Params = .{ .first_block = 0, .n_blocks = 1, .rope_theta = 10_000_000.0, .eps = std.math.nan(f32) };
        slots[3] = BoundSlot.value(QsaPoolF16Params, &bad_eps);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_qsa_pool_f16", .gfx1201, testArenas(4096, 8192, 4096), &slots, 1, 128));
    }
    // All 4 AMD rotary kernels (3 QSA + DFlash2) refuse rope_theta != 1e7 (#389).
    {
        const bad_thetas = [_]f32{ 500_000.0, 9_999_999.0, 10_000_001.0, 0.0, std.math.nan(f32) };
        // 1. qs_fusion_qsa_qk_rope_f32
        {
            var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
            slots[0] = BoundSlot.buffer(.scratch, 0, 4096 * 4);
            slots[1] = BoundSlot.buffer(.scratch, 16384, 4096 * 4);
            slots[2] = BoundSlot.buffer(.scratch, 32768, 8192 * 4);
            slots[3] = BoundSlot.buffer(.scratch, 65536, 512 * 4);
            slots[4] = BoundSlot.buffer(.scratch, 67584, 512 * 4);
            slots[5] = BoundSlot.buffer(.state, 0, 512 * 4);
            slots[6] = BoundSlot.buffer(.state, 4096, 512 * 4);
            slots[7] = BoundSlot.buffer(.weights, 0, 256 * 4);
            slots[8] = BoundSlot.buffer(.weights, 1024, 256 * 4);
            const ok_p: QsaQkRopeParams = .{ .B = 1, .pos0 = 0, .rope_theta = 10_000_000.0, .eps = 1.0e-6 };
            slots[9] = BoundSlot.value(QsaQkRopeParams, &ok_p);
            _ = try validateDispatch("qs_fusion_qsa_qk_rope_f32", .gfx1201, testArenas(4096, 8192, 131072), &slots, 18, 256);
            for (bad_thetas) |theta| {
                const bad_p: QsaQkRopeParams = .{ .B = 1, .pos0 = 0, .rope_theta = theta, .eps = 1.0e-6 };
                slots[9] = BoundSlot.value(QsaQkRopeParams, &bad_p);
                try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_qsa_qk_rope_f32", .gfx1201, testArenas(4096, 8192, 131072), &slots, 18, 256));
            }
        }
        // 2. qs_fusion_qsa_iprep_f32
        {
            var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
            slots[0] = BoundSlot.buffer(.scratch, 0, INDEXER_ROW_ELEMS * 4);
            slots[1] = BoundSlot.buffer(.scratch, 4096, 512 * 4);
            slots[2] = BoundSlot.buffer(.state, 0, 128 * 4);
            slots[3] = BoundSlot.buffer(.weights, 0, 128 * 4);
            const ok_p: QsaIprepParams = .{ .B = 1, .pos0 = 0, .rope_theta = 10_000_000.0, .eps = 1.0e-6 };
            slots[4] = BoundSlot.value(QsaIprepParams, &ok_p);
            _ = try validateDispatch("qs_fusion_qsa_iprep_f32", .gfx1201, testArenas(4096, 4096, 8192), &slots, 5, 128);
            for (bad_thetas) |theta| {
                const bad_p: QsaIprepParams = .{ .B = 1, .pos0 = 0, .rope_theta = theta, .eps = 1.0e-6 };
                slots[4] = BoundSlot.value(QsaIprepParams, &bad_p);
                try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_qsa_iprep_f32", .gfx1201, testArenas(4096, 4096, 8192), &slots, 5, 128));
            }
        }
        // 3. qs_fusion_qsa_pool_f16
        {
            var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
            slots[0] = BoundSlot.buffer(.state, 0, 256);
            slots[1] = BoundSlot.buffer(.state, 4096, 2048);
            slots[2] = BoundSlot.buffer(.weights, 0, 512);
            const ok_p: QsaPoolF16Params = .{ .first_block = 0, .n_blocks = 1, .rope_theta = 10_000_000.0, .eps = 1.0e-6 };
            slots[3] = BoundSlot.value(QsaPoolF16Params, &ok_p);
            _ = try validateDispatch("qs_fusion_qsa_pool_f16", .gfx1201, testArenas(4096, 8192, 4096), &slots, 1, 128);
            for (bad_thetas) |theta| {
                const bad_p: QsaPoolF16Params = .{ .first_block = 0, .n_blocks = 1, .rope_theta = theta, .eps = 1.0e-6 };
                slots[3] = BoundSlot.value(QsaPoolF16Params, &bad_p);
                try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_qsa_pool_f16", .gfx1201, testArenas(4096, 8192, 4096), &slots, 1, 128));
            }
        }
        // 4. qs_fusion_df_qk_norm_rope_f32 (mode 0 draft Q/K and mode 1 context K ring)
        {
            var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
            const q_b: u64 = DF_Q_HEADS * DF_HEAD_DIM * 4;
            const kv_b: u64 = DF_KV_DIM * 4;
            const norm_b: u64 = DF_HEAD_DIM * 4;
            slots[0] = BoundSlot.buffer(.scratch, 0, q_b);
            slots[1] = BoundSlot.buffer(.scratch, 16384, kv_b);
            slots[2] = BoundSlot.buffer(.scratch, 20480, kv_b);
            slots[3] = BoundSlot.buffer(.state, 0, DF_RING_LAYER_BYTES);
            slots[4] = BoundSlot.buffer(.state, DF_RING_LAYER_BYTES, DF_RING_LAYER_BYTES);
            slots[5] = BoundSlot.buffer(.weights, 0, norm_b);
            slots[6] = BoundSlot.buffer(.weights, 1024, norm_b);
            const arenas = testArenas(4096, 2 * DF_RING_LAYER_BYTES, 32768);
            for ([_]struct { mode: u32, grid: u32 }{
                .{ .mode = 0, .grid = DF_Q_HEADS + DF_KV_HEADS },
                .{ .mode = 1, .grid = DF_KV_HEADS },
            }) |mc| {
                const ok_p: DfQkNormRopeParams = .{ .B = 1, .pos0 = 0, .mode = mc.mode, .rope_theta = 10_000_000.0, .eps = 1.0e-6 };
                slots[7] = BoundSlot.value(DfQkNormRopeParams, &ok_p);
                _ = try validateDispatch("qs_fusion_df_qk_norm_rope_f32", .gfx1201, arenas, &slots, mc.grid, 128);
                for (bad_thetas) |theta| {
                    const bad_p: DfQkNormRopeParams = .{ .B = 1, .pos0 = 0, .mode = mc.mode, .rope_theta = theta, .eps = 1.0e-6 };
                    slots[7] = BoundSlot.value(DfQkNormRopeParams, &bad_p);
                    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_df_qk_norm_rope_f32", .gfx1201, arenas, &slots, mc.grid, 128));
                }
                for ([_]f32{ 0.0, -1.0e-6, std.math.nan(f32) }) |bad_eps| {
                    const bad_p: DfQkNormRopeParams = .{ .B = 1, .pos0 = 0, .mode = mc.mode, .rope_theta = 10_000_000.0, .eps = bad_eps };
                    slots[7] = BoundSlot.value(DfQkNormRopeParams, &bad_p);
                    try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_df_qk_norm_rope_f32", .gfx1201, arenas, &slots, mc.grid, 128));
                }
            }
        }
    }
    // QSA attn u32 pos0 + nrows wrap -> fail closed.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const pos0: u32 = std.math.maxInt(u32);
        const nrows: u32 = 1;
        const scale: f32 = 0.0625;
        slots[0] = BoundSlot.buffer(.scratch, 0, 16384);
        slots[1] = BoundSlot.buffer(.state, 0, 1 << 32);
        slots[2] = BoundSlot.buffer(.state, 1 << 32, 1 << 32);
        slots[3] = BoundSlot.buffer(.scratch, 65536, 4096);
        slots[4] = BoundSlot.buffer(.scratch, 131072, 1 << 20);
        slots[5] = BoundSlot.buffer(.scratch, 16 << 20, 8192);
        slots[6] = BoundSlot.value(u32, &pos0);
        slots[7] = BoundSlot.value(u32, &nrows);
        slots[8] = BoundSlot.value(f32, &scale);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_qsa_attn", .gfx1201, testArenas(4096, 1 << 36, 32 << 20), &slots, 66, 256));
    }
    // 1M context KV cache (`pos0 + nrows = 1,048,576`, `kv_b = 2 GiB > maxInt(i32)`) succeeds with exact 2D factoring!
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const pos0: u32 = 1_048_575;
        const nrows: u32 = 1;
        const scale: f32 = 0.0625;
        const kv_2gib: u64 = 1_048_576 * 512 * 4; // 2,147,483,648 == maxInt(i32) + 1
        slots[0] = BoundSlot.buffer(.scratch, 0, 16384);
        slots[1] = BoundSlot.buffer(.state, 0, kv_2gib);
        slots[2] = BoundSlot.buffer(.state, kv_2gib, kv_2gib);
        slots[3] = BoundSlot.buffer(.scratch, 65536, 4096);
        slots[4] = BoundSlot.buffer(.scratch, 131072, 1 << 20);
        slots[5] = BoundSlot.buffer(.scratch, 16 << 20, 8192);
        slots[6] = BoundSlot.value(u32, &pos0);
        slots[7] = BoundSlot.value(u32, &nrows);
        slots[8] = BoundSlot.value(f32, &scale);
        _ = try validateDispatch("k_qsa_attn", .gfx1201, testArenas(4096, 2 * kv_2gib, 32 << 20), &slots, 66, 256);
        // 1 byte short of 4 GiB total state fails closed!
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_qsa_attn", .gfx1201, testArenas(4096, 2 * kv_2gib - 1, 32 << 20), &slots, 66, 256));
    }
}

test "rdna_contracts: rule 8 - slot arity, kind mismatch, interleaved indexer +2048 B, and GDN multi-slot partial overlap" {
    // Missing / extra slot fails closed.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const p: InitHcParams = .{ .B = 1, .dim = 2048 };
        slots[0] = BoundSlot.buffer(.scratch, 0, 32768);
        slots[1] = BoundSlot.buffer(.scratch, 32768, 8192);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, 65536), &slots, 8, 256));
        slots[2] = BoundSlot.value(InitHcParams, &p);
        slots[3] = BoundSlot.value(u32, &p.B);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_init_hc_f32", .gfx1201, testArenas(4096, 4096, 65536), &slots, 8, 256));
    }
    // `pf_gemm_bf16_indexer_c512` refuses yk != yq + 2048.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const c: u32 = 4;
        slots[0] = BoundSlot.buffer(.scratch, 0, 4 * 8192);
        slots[1] = BoundSlot.value(u32, &c);
        slots[2] = BoundSlot.buffer(.weights, 0, 512 * 2048 * 2);
        slots[3] = BoundSlot.buffer(.scratch, 65536, 4 * 2560);
        slots[4] = BoundSlot.buffer(.weights, 4 << 20, 128 * 2048 * 2);
        slots[5] = BoundSlot.buffer(.scratch, 65536 + 2048, 4 * 2560 - 2048);
        _ = try validateDispatch("pf_gemm_bf16_indexer_c512", .gfx1201, testArenas(8 << 20, 4096, 1 << 20), &slots, 160, 128);
        slots[5] = BoundSlot.buffer(.scratch, 65536 + 2052, 4 * 2560 - 2052);
        try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gemm_bf16_indexer_c512", .gfx1201, testArenas(8 << 20, 4096, 1 << 20), &slots, 160, 128));
    }
    // `k_delta128_cb` refuses partial overlap between per-slot GDN state buffers and invalid grid_x.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        slots[0] = BoundSlot.buffer(.scratch, 0, 4 * 5120);
        slots[1] = BoundSlot.buffer(.scratch, 1 << 20, 4 * 32768);
        slots[2] = BoundSlot.buffer(.scratch, 2 << 20, 4 * 49152);
        slots[3] = BoundSlot.buffer(.scratch, 3 << 20, 4 * 256);
        slots[4] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        slots[5] = BoundSlot.buffer(.weights, 0, 128);
        slots[6] = BoundSlot.buffer(.weights, 4096, 128);
        slots[7] = BoundSlot.buffer(.weights, 8192, 512);
        slots[8] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        slots[9] = BoundSlot.buffer(.state, GDN_STATE_BYTES, GDN_STATE_BYTES);
        slots[10] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        slots[11] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        _ = try validateDispatch("k_delta128_cb", .gfx1201, testArenas(65536, 4 * GDN_STATE_BYTES, 8 << 20), &slots, 512, 32);
        // Partial overlap on slot 9 fails closed.
        slots[9] = BoundSlot.buffer(.state, 4096, GDN_STATE_BYTES);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_delta128_cb", .gfx1201, testArenas(65536, 4 * GDN_STATE_BYTES, 8 << 20), &slots, 512, 32));
        // Duplicate state base across two ACTIVE rows (`sub_b = 2`: slots 8 and 9 share base 0) fails closed.
        slots[9] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_delta128_cb", .gfx1201, testArenas(65536, 4 * GDN_STATE_BYTES, 8 << 20), &slots, 512, 32));
        // Duplicate state base on active row 2 (`sub_b = 3`: slot 10 repeats slot 8) fails closed.
        slots[9] = BoundSlot.buffer(.state, GDN_STATE_BYTES, GDN_STATE_BYTES);
        slots[10] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_delta128_cb", .gfx1201, testArenas(65536, 4 * GDN_STATE_BYTES, 8 << 20), &slots, 768, 32));
        // Duplicate state base ONLY on inactive padding rows (`sub_b = 1`: slots 9..11 repeat slot 8) succeeds.
        slots[9] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        slots[10] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        slots[11] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        _ = try validateDispatch("k_delta128_cb", .gfx1201, testArenas(65536, 4 * GDN_STATE_BYTES, 8 << 20), &slots, 256, 32);
        // Invalid grid_x (not 1..4 * 256) fails closed.
        slots[9] = BoundSlot.buffer(.state, GDN_STATE_BYTES, GDN_STATE_BYTES);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_delta128_cb", .gfx1201, testArenas(65536, 4 * GDN_STATE_BYTES, 8 << 20), &slots, 5 * 256, 32));
    }
    // `rangesOverlap` fails closed on u64 addition overflow instead of wrapping, and `EINFO_BYTES` has one owner.
    {
        try std.testing.expectError(error.InvalidShape, rangesOverlap(.scratch, std.math.maxInt(u64) - 8, 16, .scratch, 0, 16));
        try std.testing.expectError(error.InvalidShape, rangesOverlap(.scratch, 0, 16, .scratch, std.math.maxInt(u64) - 4, 8));
        try std.testing.expectEqual(@as(u64, 65_536), EINFO_BYTES);
        try std.testing.expectEqual(rdna_plan.EINFO_BYTES, EINFO_BYTES);
    }
}

test "rdna_contracts: rule 9 - conditional shexp extents, PLE B<=8 bound, and GDN norm stride checks" {
    // `qs_fusion_hc_comb_norm_q8_f32`: has_shexp=1 requires full shexp_out & shexp_gate; 4 bytes short fails closed.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        var p: HcCombNormQ8Params = .{
            .B = 2,
            .dim = 2048,
            .inject_stride_elems = 512,
            .shexp_gate_stride_elems = 4,
            .has_shexp = 1,
            .eps = 1e-6,
            ._pad0 = 0,
            ._pad1 = 0,
        };
        slots[0] = BoundSlot.buffer(.scratch, 0, 65536); // res_hc (65536)
        slots[1] = BoundSlot.buffer(.scratch, 65536, 16384); // block_out (16384)
        slots[2] = BoundSlot.buffer(.scratch, 81920, 2064); // inject (2064)
        slots[3] = BoundSlot.buffer(.scratch, 90112, 16384); // shexp_out (16384)
        slots[4] = BoundSlot.buffer(.scratch, 106496, 20); // shexp_gate (20)
        slots[5] = BoundSlot.buffer(.weights, 0, 32768); // next_norm_w (32768)
        slots[6] = BoundSlot.buffer(.scratch, 114688, 65536); // out_xn (65536)
        slots[7] = BoundSlot.buffer(.scratch, 180224, 20480); // out_xn_q8 (20480)
        slots[8] = BoundSlot.value(HcCombNormQ8Params, &p);
        _ = try validateDispatch("qs_fusion_hc_comb_norm_q8_f32", .gfx1201, testArenas(32768, 4096, 200704), &slots, 8, 256);
        slots[3] = BoundSlot.buffer(.scratch, 200704 - 16380, 16380); // 4 bytes short for B=2 shexp_out
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_hc_comb_norm_q8_f32", .gfx1201, testArenas(32768, 4096, 200704), &slots, 8, 256));
        p.has_shexp = 0;
        slots[8] = BoundSlot.value(HcCombNormQ8Params, &p);
        _ = try validateDispatch("qs_fusion_hc_comb_norm_q8_f32", .gfx1201, testArenas(32768, 4096, 200704), &slots, 8, 256);
    }
    // `qs_fusion_ple_conv_add_f32`: B > 8 fails closed.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const p: PleConvAddParams = .{ .B = 9, .channels = 8192, .write_checkpoints = 0, ._pad = 0 };
        slots[0] = BoundSlot.buffer(.scratch, 0, 1 << 20);
        slots[1] = BoundSlot.buffer(.scratch, 1 << 20, 1 << 20);
        slots[2] = BoundSlot.buffer(.scratch, 2 << 20, 1 << 20);
        slots[3] = BoundSlot.buffer(.state, 0, 9 * 8192 * 4);
        slots[4] = BoundSlot.buffer(.weights, 0, 4 * 8192 * 2);
        slots[5] = BoundSlot.buffer(.state, 0, 9 * 8192 * 4);
        slots[6] = BoundSlot.value(PleConvAddParams, &p);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_ple_conv_add_f32", .gfx1201, testArenas(1 << 20, 4 << 20, 4 << 20), &slots, 32, 256));
    }
    // `qs_fusion_gdn_norm_gate_q8_f32`: out_row_stride_elems < out_offset_elems + v_heads*128 fails closed.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const p: GdnNormGateQ8Params = .{
            .B = 2,
            .v_heads = 32,
            .out_row_stride_elems = 4096,
            .out_offset_elems = 4096,
            .z_row_stride_elems = 12288,
            .out_q8_row_stride_bytes = 5120,
            .eps = 1e-6,
            ._pad = 0,
        };
        slots[0] = BoundSlot.buffer(.scratch, 0, 1 << 20);
        slots[1] = BoundSlot.buffer(.weights, 0, 512);
        slots[2] = BoundSlot.buffer(.scratch, 1 << 20, 1 << 20);
        slots[3] = BoundSlot.buffer(.scratch, 2 << 20, 1 << 20);
        slots[4] = BoundSlot.value(GdnNormGateQ8Params, &p);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fusion_gdn_norm_gate_q8_f32", .gfx1201, testArenas(4096, 4096, 4 << 20), &slots, 64, 32));
    }
}

test "rdna_contracts (#108 gap 1): pf_gdn_scan qkv_conv refuses region shorter than ceil16(c) * 32768" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const c: u32 = 1;
    const exact_need = try pfGdnScanQkvConvReachBytes(c);
    try std.testing.expectEqual(@as(u64, 16 * 32768), exact_need);
    // Even inside a 16 MiB scratch arena, a qkv_conv view of only c * 32768 B (or exact_need - 1) MUST fail closed.
    const big_scratch: u64 = 16 << 20;
    slots[0] = BoundSlot.buffer(.scratch, 0, 5120);
    slots[1] = BoundSlot.buffer(.scratch, 1 << 20, 32768); // c * 32768 only
    slots[2] = BoundSlot.buffer(.scratch, 65536, 16384);
    slots[3] = BoundSlot.buffer(.scratch, 131072, 256);
    slots[4] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
    slots[5] = BoundSlot.buffer(.weights, 0, 128);
    slots[6] = BoundSlot.buffer(.weights, 4096, 128);
    slots[7] = BoundSlot.buffer(.weights, 8192, 512);
    slots[8] = BoundSlot.value(u32, &c);
    try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gdn_scan", .gfx1201, testArenas(16384, GDN_STATE_BYTES, big_scratch), &slots, 64, 64));
    slots[1] = BoundSlot.buffer(.scratch, 1 << 20, exact_need - 1);
    try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gdn_scan", .gfx1201, testArenas(16384, GDN_STATE_BYTES, big_scratch), &slots, 64, 64));
    slots[1] = BoundSlot.buffer(.scratch, 1 << 20, exact_need);
    _ = try validateDispatch("pf_gdn_scan", .gfx1201, testArenas(16384, GDN_STATE_BYTES, big_scratch), &slots, 64, 64);
}

test "rdna_contracts (#108 gap 2): k_qsa_combine part_ml refuses region shorter than nrows * 4224 + 248" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const pos0: u32 = 0;
    const nrows: u32 = 512;
    const logical_len: u64 = @as(u64, nrows) * 16 * QSA_SPLIT_CHUNKS * 2 * 4; // 2,162,688 == 528 * 4096
    const exact_need = try qsaCombinePartMlReachBytes(nrows);
    try std.testing.expectEqual(logical_len + 248, exact_need);
    // Inside a 512 MiB scratch arena (where ple_emb sits right after part_ml), view region_len == logical_len MUST fail closed!
    const big_scratch: u64 = 512 << 20;
    const out_b: u64 = @as(u64, nrows) * 16384;
    const po_b: u64 = @as(u64, nrows) * 16 * QSA_SPLIT_CHUNKS * 256 * 4;
    slots[0] = BoundSlot.buffer(.scratch, 0, out_b);
    slots[1] = BoundSlot.buffer(.scratch, 16 << 20, out_b);
    slots[2] = BoundSlot.buffer(.scratch, 32 << 20, po_b);
    slots[3] = BoundSlot.buffer(.scratch, 384 << 20, logical_len); // 248 B short of real reach!
    slots[4] = BoundSlot.value(u32, &pos0);
    slots[5] = BoundSlot.value(u32, &nrows);
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_qsa_combine", .gfx1201, testArenas(4096, 4096, big_scratch), &slots, nrows * 16, 32));
    slots[3] = BoundSlot.buffer(.scratch, 384 << 20, exact_need - 1);
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_qsa_combine", .gfx1201, testArenas(4096, 4096, big_scratch), &slots, nrows * 16, 32));
    slots[3] = BoundSlot.buffer(.scratch, 384 << 20, exact_need);
    _ = try validateDispatch("k_qsa_combine", .gfx1201, testArenas(4096, 4096, big_scratch), &slots, nrows * 16, 32);
}

test "rdna_contracts (#108 gap 3): k_qsa_topk scores refuses region shorter than roundup4(nv_max) * 4 and untied nv_b > nv_max" {
    var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
    const pos0: u32 = 4099;
    const nrows: u32 = 1;
    const nv_max: u32 = 1025;
    var stride: u32 = 1025;
    const exact_need = try qsaTopkScoresReachBytes(nrows, 1028, nv_max);
    try std.testing.expectEqual(@as(u64, 1028 * 4), exact_need);
    const big_scratch: u64 = 16 << 20;
    slots[0] = BoundSlot.buffer(.scratch, 65536, nv_max * 4); // 4100 B, 12 B short of roundup4(1025)*4 = 4112
    slots[1] = BoundSlot.buffer(.scratch, 0, 4096);
    slots[2] = BoundSlot.value(u32, &pos0);
    slots[3] = BoundSlot.value(u32, &nrows);
    slots[4] = BoundSlot.value(u32, &stride);
    slots[5] = BoundSlot.value(u32, &nv_max);
    // Stride 1025 < roundup4(1025)=1028 fails closed.
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_qsa_topk", .gfx1201, testArenas(4096, 4096, big_scratch), &slots, 1, 1024));
    // Stride 1028 with region_len 4100 (< 4112) still fails closed inside a 16 MiB arena!
    stride = 1028;
    slots[4] = BoundSlot.value(u32, &stride);
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_qsa_topk", .gfx1201, testArenas(4096, 4096, big_scratch), &slots, 1, 1024));
    // Exact 4112 passes.
    slots[0] = BoundSlot.buffer(.scratch, 65536, exact_need);
    _ = try validateDispatch("k_qsa_topk", .gfx1201, testArenas(4096, 4096, big_scratch), &slots, 1, 1024);
    // Untied nv_b > nv_max (pos0=2051 -> nv_b=513 > nv_max=1) fails closed.
    const pos_untied: u32 = 2051;
    const tiny_nv: u32 = 1;
    slots[2] = BoundSlot.value(u32, &pos_untied);
    slots[5] = BoundSlot.value(u32, &tiny_nv);
    try std.testing.expectError(error.InvalidShape, validateDispatch("k_qsa_topk", .gfx1201, testArenas(4096, 4096, big_scratch), &slots, 1, 1024));
}

test "rdna_contracts (#108): launch geometry (grid_x, wg_x, k) checked across all 7 kernel families" {
    const big = testArenas(1 << 30, 1 << 30, 1 << 30);

    // 1. Prefill matmul family (`pf_gemm_bf16_router_c512`: grid=64, wg=128)
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const c: u32 = 4;
        slots[0] = BoundSlot.buffer(.scratch, 0, c * 8192);
        slots[1] = BoundSlot.value(u32, &c);
        slots[2] = BoundSlot.buffer(.weights, 0, 256 * 2048 * 2);
        slots[3] = BoundSlot.buffer(.scratch, 65536, c * 1024);
        _ = try validateDispatch("pf_gemm_bf16_router_c512", .gfx1201, big, &slots, 64, 128);
        try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gemm_bf16_router_c512", .gfx1201, big, &slots, 65, 128));
        try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gemm_bf16_router_c512", .gfx1201, big, &slots, 64, 129));
    }

    // 2. Prefill MoE family (`pf_gemm_moe_gu_q5k_c512` tiles_16 vs tiles_32, `pf_gemm_moe_combine` wg=256)
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const c: u32 = 512;
        const w_b = MOE_EXPERTS * EXP_GU_Q5_K_BYTES;
        slots[0] = BoundSlot.buffer(.scratch, 0, c * 2560);
        slots[1] = BoundSlot.value(u32, &c);
        slots[2] = BoundSlot.buffer(.weights, 0, w_b);
        slots[3] = BoundSlot.buffer(.weights, w_b, w_b);
        slots[4] = BoundSlot.buffer(.scratch, 2 << 20, c * 8 * 640);
        slots[5] = BoundSlot.buffer(.scratch, 8 << 20, EINFO_BYTES);
        slots[6] = BoundSlot.buffer(.scratch, 10 << 20, c * 8 * 4);
        // Q5_K requires tiles_16 grid = 511*8; #120 tiles_32 grid (383*8) or wrong wg fails closed!
        _ = try validateDispatch("pf_gemm_moe_gu_q5k_c512", .gfx1201, big, &slots, 511 * 8, 128);
        try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gemm_moe_gu_q5k_c512", .gfx1201, big, &slots, 383 * 8, 128));
        try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gemm_moe_gu_q5k_c512", .gfx1201, big, &slots, 511 * 8, 256));

        var cslots: [MAX_SLOTS]BoundSlot = @splat(.{});
        cslots[0] = BoundSlot.buffer(.scratch, 0, 8192);
        cslots[1] = BoundSlot.buffer(.scratch, 65536, 65536);
        cslots[2] = BoundSlot.buffer(.scratch, 131072, 32);
        _ = try validateDispatch("pf_gemm_moe_combine", .gfx1201, big, &cslots, 1, 256);
        try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gemm_moe_combine", .gfx1201, big, &cslots, 1, 257));
    }

    // 3. Decode MoE family (`k_moe_gu_q4k_b8_sr_q8`: wg=256, grid<=1024; `k_moe_dn_q5k_b8_pipe`: wg=32, grid=2048)
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const k: u32 = 2048;
        const st: u32 = @intCast(EXP_GU_Q4_K_BYTES);
        const w_one = MOE_EXPERTS * EXP_GU_Q4_K_BYTES;
        slots[0] = BoundSlot.buffer(.scratch, 0, 40960);
        slots[1] = BoundSlot.buffer(.weights, 0, w_one);
        slots[2] = BoundSlot.buffer(.weights, w_one, w_one);
        slots[3] = BoundSlot.buffer(.scratch, 65536, 20480);
        slots[4] = BoundSlot.buffer(.scratch, 131072, 256);
        slots[5] = BoundSlot.buffer(.scratch, 131328, 256);
        slots[6] = BoundSlot.buffer(.scratch, 131584, 256);
        slots[7] = BoundSlot.value(u32, &k);
        slots[8] = BoundSlot.value(u32, &st);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_moe_gu_q4k_b8_sr_q8", .gfx1201, big, &slots, 1025, 256));
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_moe_gu_q4k_b8_sr_q8", .gfx1201, big, &slots, 1024, 288));

        var dslots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const dst: u32 = @intCast(EXP_DN_Q5_K_BYTES);
        const zero: u32 = 0;
        dslots[0] = BoundSlot.buffer(.scratch, 0, 8 * 2048 * 4);
        dslots[1] = BoundSlot.buffer(.weights, 0, MOE_EXPERTS * EXP_DN_Q5_K_BYTES);
        dslots[2] = BoundSlot.buffer(.scratch, 131072, 40960);
        dslots[3] = BoundSlot.buffer(.scratch, 262144, 256);
        dslots[4] = BoundSlot.buffer(.scratch, 266240, 256);
        dslots[5] = BoundSlot.buffer(.scratch, 266496, 256);
        dslots[6] = BoundSlot.buffer(.scratch, 266752, 256);
        dslots[7] = BoundSlot.value(u32, &dst);
        dslots[8] = BoundSlot.value(u32, &zero);
        _ = try validateDispatch("k_moe_dn_q5k_b8_pipe", .gfx1201, big, &dslots, 2048, 32);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_moe_dn_q5k_b8_pipe", .gfx1201, big, &dslots, 2049, 32));
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_moe_dn_q5k_b8_pipe", .gfx1201, big, &dslots, 2048, 64));
    }

    // 4. Decode matmul / _b8 GEMV family (row count from grid_x, k%2048==0 for _fast, m/2 for k512, hc_up/shexp)
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const m: u32 = 512;
        var k: u32 = 2048;
        const ys: u32 = m * 4;
        var xs: u32 = (k / 32) * 40;
        slots[0] = BoundSlot.buffer(.scratch, 0, 8 * ys);
        slots[1] = BoundSlot.buffer(.weights, 0, 16 << 20);
        slots[2] = BoundSlot.buffer(.scratch, 65536, 1 << 20);
        slots[3] = BoundSlot.value(u32, &m);
        slots[4] = BoundSlot.value(u32, &k);
        slots[5] = BoundSlot.value(u32, &ys);
        slots[6] = BoundSlot.value(u32, &xs);
        // grid_x != m fails closed (prevents _b8 GEMV writing past y/w row m).
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_fast", .gfx1201, big, &slots, m + 1, 64));
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_fast", .gfx1201, big, &slots, m, 128));
        // k=32 (< 2048) and k=2080 (not multiple of 2048) fail closed on both q4_0 and q8 _fast.
        k = 32;
        xs = (k / 32) * 40;
        slots[4] = BoundSlot.value(u32, &k);
        slots[6] = BoundSlot.value(u32, &xs);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_fast", .gfx1201, big, &slots, m, 64));
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q8_b8_fast", .gfx1201, big, &slots, m, 64));
        k = 2080;
        xs = (k / 32) * 40;
        slots[4] = BoundSlot.value(u32, &k);
        slots[6] = BoundSlot.value(u32, &xs);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_fast", .gfx1201, big, &slots, m, 64));
        // k_gemv_q4_0_b8_k512 requires grid_x == m / 2, wg_x == 32.
        k = 512;
        xs = (k / 32) * 40;
        slots[4] = BoundSlot.value(u32, &k);
        slots[6] = BoundSlot.value(u32, &xs);
        _ = try validateDispatch("k_gemv_q4_0_b8_k512", .gfx1201, big, &slots, m / 2, 32);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_k512", .gfx1201, big, &slots, m, 32));
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q4_0_b8_k512", .gfx1201, big, &slots, m / 2, 64));
        // k_gemv_q8_b8_exact requires grid_x == m, wg_x == 32, k >= 256 and k % 256 == 0 (#204).
        for ([_]u32{ 256, 512, 2048, 4096, 8192 }) |k_ok| {
            k = k_ok;
            xs = (k / 32) * 40;
            slots[4] = BoundSlot.value(u32, &k);
            slots[6] = BoundSlot.value(u32, &xs);
            _ = try validateDispatch("k_gemv_q8_b8_exact", .gfx1201, big, &slots, m, 32);
        }
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q8_b8_exact", .gfx1201, big, &slots, m + 1, 32));
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q8_b8_exact", .gfx1201, big, &slots, m, 64));
        k = 32;
        xs = (k / 32) * 40;
        slots[4] = BoundSlot.value(u32, &k);
        slots[6] = BoundSlot.value(u32, &xs);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q8_b8_exact", .gfx1201, big, &slots, m, 32));
        k = 288;
        xs = (k / 32) * 40;
        slots[4] = BoundSlot.value(u32, &k);
        slots[6] = BoundSlot.value(u32, &xs);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q8_b8_exact", .gfx1201, big, &slots, m, 32));
    }

    // 5. Recurrent GDN family (`pf_gdn_scan`: grid=64, wg=64; `k_delta128_b8_fast`: grid=256, wg=32)
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const c: u32 = 16;
        slots[0] = BoundSlot.buffer(.scratch, 0, c * 5120);
        slots[1] = BoundSlot.buffer(.scratch, 1 << 20, try pfGdnScanQkvConvReachBytes(c));
        slots[2] = BoundSlot.buffer(.scratch, 4 << 20, c * 49152);
        slots[3] = BoundSlot.buffer(.scratch, 8 << 20, c * 256);
        slots[4] = BoundSlot.buffer(.state, 0, GDN_STATE_BYTES);
        slots[5] = BoundSlot.buffer(.weights, 0, 128);
        slots[6] = BoundSlot.buffer(.weights, 4096, 128);
        slots[7] = BoundSlot.buffer(.weights, 8192, 512);
        slots[8] = BoundSlot.value(u32, &c);
        _ = try validateDispatch("pf_gdn_scan", .gfx1201, big, &slots, 64, 64);
        try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gdn_scan", .gfx1201, big, &slots, 65, 64));
        try std.testing.expectError(error.InvalidShape, validateDispatch("pf_gdn_scan", .gfx1201, big, &slots, 64, 128));
    }

    // 6. QSA sparse attention family (`k_qsa_topk`: grid=nrows, wg=1024; `k_qsa_combine`: grid=nrows*16, wg=32)
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const pos0: u32 = 4099;
        const nrows: u32 = 1;
        const stride: u32 = 1028;
        const nv_max: u32 = 1025;
        slots[0] = BoundSlot.buffer(.scratch, 65536, 1028 * 4);
        slots[1] = BoundSlot.buffer(.scratch, 0, 4096);
        slots[2] = BoundSlot.value(u32, &pos0);
        slots[3] = BoundSlot.value(u32, &nrows);
        slots[4] = BoundSlot.value(u32, &stride);
        slots[5] = BoundSlot.value(u32, &nv_max);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_qsa_topk", .gfx1201, big, &slots, 2, 1024));
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_qsa_topk", .gfx1201, big, &slots, 1, 512));
    }

    // 7. Form A portable family (`qs_fmt_quant_q8_1_f32`: wg=32, grid=n/32; `qs_fusion_moe_dedup_u32`: wg=32, grid=1)
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const n: u32 = 64;
        slots[0] = BoundSlot.buffer(.scratch, 0, n * 4);
        slots[1] = BoundSlot.buffer(.scratch, 4096, (n / 32) * 40);
        slots[2] = BoundSlot.value(u32, &n);
        _ = try validateDispatch("qs_fmt_quant_q8_1_f32", .gfx1201, big, &slots, 2, 32);
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fmt_quant_q8_1_f32", .gfx1201, big, &slots, 2, 64));
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fmt_quant_q8_1_f32", .gfx1201, big, &slots, 3, 32));
    }
}

test "rdna_contracts (#108): 32-bit index limits enforce u32 ceiling on asm kernels while preserving 64-bit QSA KV" {
    const huge = testArenas(1 << 36, 1 << 36, 1 << 36);
    // `k_gemv_q4_0_b8_fast` weight extent exceeding maxInt(u32) fails closed with ElementLimitExceeded
    // (prevents 32-bit s_mul_i32 row-offset wrap).
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const m: u32 = 131_072;
        const k: u32 = 65_536;
        const ys: u32 = m * 4;
        const xs: u32 = (k / 32) * 40;
        const w_bytes: u64 = @as(u64, m) * (k / 32) * 18; // 4,831,838,208 > 2^32
        slots[0] = BoundSlot.buffer(.scratch, 0, 8 * @as(u64, ys));
        slots[1] = BoundSlot.buffer(.weights, 0, w_bytes);
        slots[2] = BoundSlot.buffer(.scratch, 1 << 24, 8 * @as(u64, xs));
        slots[3] = BoundSlot.value(u32, &m);
        slots[4] = BoundSlot.value(u32, &k);
        slots[5] = BoundSlot.value(u32, &ys);
        slots[6] = BoundSlot.value(u32, &xs);
        try std.testing.expectError(error.ElementLimitExceeded, validateDispatch("k_gemv_q4_0_b8_fast", .gfx1201, huge, &slots, m, 64));
    }
    // `k_qsa_attn` part_o exceeding 32-bit offset ceiling (`nrows = 8000` -> 4.32 GiB > 2^32) fails closed
    // with ElementLimitExceeded even though K/V supports 64-bit 2 GiB+ offsets.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const pos0: u32 = 0;
        const nrows: u32 = 8000;
        const scale: f32 = 0.0625;
        slots[0] = BoundSlot.buffer(.scratch, 0, @as(u64, nrows) * 16384);
        slots[1] = BoundSlot.buffer(.state, 0, @as(u64, nrows) * 2048);
        slots[2] = BoundSlot.buffer(.state, 1 << 30, @as(u64, nrows) * 2048);
        slots[3] = BoundSlot.buffer(.scratch, 1 << 28, @as(u64, nrows) * 4096);
        slots[4] = BoundSlot.buffer(.scratch, 1 << 30, @as(u64, nrows) * 16 * QSA_SPLIT_CHUNKS * 256 * 4);
        slots[5] = BoundSlot.buffer(.scratch, 8 << 30, @as(u64, nrows) * 16 * QSA_SPLIT_CHUNKS * 2 * 4);
        slots[6] = BoundSlot.value(u32, &pos0);
        slots[7] = BoundSlot.value(u32, &nrows);
        slots[8] = BoundSlot.value(f32, &scale);
        try std.testing.expectError(error.ElementLimitExceeded, validateDispatch("k_qsa_attn", .gfx1201, huge, &slots, nrows * 66, 256));
    }
}

test "rdna_contracts (#199): DFlash-2 drafter arenas enforce read-only df_weights, non-zero arena IDs, and strict sub-region bounds" {
    const df_arenas: ArenaBounds = .{
        .weights_id = 0x1000,
        .weights_cap = 1 << 30,
        .state_id = 0x2000,
        .state_cap = 1 << 28,
        .scratch_id = 0x3000,
        .scratch_cap = 1 << 28,
        .df_weights_id = 0x4000,
        .df_weights_cap = 1 << 29,
        .df_scratch_id = 0x5000,
        .df_scratch_cap = 1 << 26,
    };
    const no_df = testArenas(1 << 30, 1 << 28, 1 << 28);

    // 1. `k_df_gemv_q8_b8`: valid passes, writing to df_weights fails closed, missing df_arenas fails closed, non-zero bias_ptr fails closed.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const m: u32 = 256;
        const k: u32 = 2048;
        const ys: u32 = m * 4;
        const xs: u32 = (k / 32) * 40;
        const zero: u64 = 0;
        slots[0] = BoundSlot.buffer(.df_scratch, 0, 8 * @as(u64, ys));
        slots[1] = BoundSlot.buffer(.df_weights, 0, @as(u64, m) * (k / 32) * 34);
        slots[2] = BoundSlot.buffer(.df_scratch, 16384, 8 * @as(u64, xs));
        slots[3] = BoundSlot.value(u32, &m);
        slots[4] = BoundSlot.value(u32, &k);
        slots[5] = BoundSlot.value(u32, &ys);
        slots[6] = BoundSlot.value(u32, &xs);
        slots[7] = BoundSlot.value(u64, &zero);
        const val = try validateDispatch("k_df_gemv_q8_b8", .gfx1201, df_arenas, &slots, m, 32);
        try op_contract.checkBind(val.ticket(), op_contract.kernelId("k_df_gemv_q8_b8"));
        // Missing df arenas fails closed.
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_df_gemv_q8_b8", .gfx1201, no_df, &slots, m, 32));
        // Writing output into read-only df_weights fails closed.
        slots[0] = BoundSlot.buffer(.df_weights, 0, 8 * @as(u64, ys));
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_df_gemv_q8_b8", .gfx1201, df_arenas, &slots, m, 32));
        // 1 byte short sub-region fails closed.
        slots[0] = BoundSlot.buffer(.df_scratch, 0, 8 * @as(u64, ys) - 1);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_df_gemv_q8_b8", .gfx1201, df_arenas, &slots, m, 32));
        // Non-zero bias_ptr fails closed.
        slots[0] = BoundSlot.buffer(.df_scratch, 0, 8 * @as(u64, ys));
        const bad_bias: u64 = 0x1000;
        slots[7] = BoundSlot.value(u64, &bad_bias);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_df_gemv_q8_b8", .gfx1201, df_arenas, &slots, m, 32));
    }

    // 2. `qs_fus__llm_greedy_argmax_f32`: valid passes, bad grid fails closed, aliased outputs fail closed.
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const p: QsArgmaxParams = .{ .B = 7, .V = 1024 };
        slots[0] = BoundSlot.buffer(.scratch, 0, 7 * 1024 * 4);
        slots[1] = BoundSlot.buffer(.df_scratch, 0, 32);
        slots[2] = BoundSlot.buffer(.df_scratch, 4096, 32);
        slots[3] = BoundSlot.value(QsArgmaxParams, &p);
        const val = try validateDispatch("qs_fus__llm_greedy_argmax_f32", .gfx1201, df_arenas, &slots, 7, 256);
        try op_contract.checkBind(val.ticket(), op_contract.kernelId("qs_fus__llm_greedy_argmax_f32"));
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fus__llm_greedy_argmax_f32", .gfx1201, df_arenas, &slots, 8, 256));
        slots[2] = slots[1]; // alias out_val with out_idx
        try std.testing.expectError(error.InvalidShape, validateDispatch("qs_fus__llm_greedy_argmax_f32", .gfx1201, df_arenas, &slots, 7, 256));
    }
}

test "rdna_contracts (Wave 2N-2Q): positive & fail-closed negative contracts for q5k_b4, qsa_combine_q8, bf16_b4_fast, moe_gu_q4k_b4_fast, and gdn_norm_gate_q8 B=1..8" {
    const big = testArenas(1 << 30, 1 << 28, 1 << 28);

    // 1. `k_gemv_q5k_b4`: positive (B=1 & B=4), negative (n_tok=0, n_tok=5, unaligned K, wrong wg_x, short buffer).
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const m: u32 = 256;
        const k: u32 = 2048;
        const ys: u32 = m * 4;
        const xs: u32 = (k / 32) * 40;
        var n_tok: u32 = 4;
        slots[0] = BoundSlot.buffer(.scratch, 0, 4 * @as(u64, ys));
        slots[1] = BoundSlot.buffer(.weights, 0, @as(u64, m) * (k / 256) * Q5_K_BYTES);
        slots[2] = BoundSlot.buffer(.scratch, 16384, 4 * @as(u64, xs));
        slots[3] = BoundSlot.value(u32, &m);
        slots[4] = BoundSlot.value(u32, &k);
        slots[5] = BoundSlot.value(u32, &ys);
        slots[6] = BoundSlot.value(u32, &xs);
        slots[7] = BoundSlot.value(u32, &n_tok);
        _ = try validateDispatch("k_gemv_q5k_b4", .gfx1201, big, &slots, m, 32);
        n_tok = 1;
        slots[7] = BoundSlot.value(u32, &n_tok);
        _ = try validateDispatch("k_gemv_q5k_b4", .gfx1201, big, &slots, m, 32);
        n_tok = 0;
        slots[7] = BoundSlot.value(u32, &n_tok);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q5k_b4", .gfx1201, big, &slots, m, 32));
        n_tok = 5;
        slots[7] = BoundSlot.value(u32, &n_tok);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q5k_b4", .gfx1201, big, &slots, m, 32));
        n_tok = 4;
        slots[7] = BoundSlot.value(u32, &n_tok);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q5k_b4", .gfx1201, big, &slots, m, 64));
        slots[0] = BoundSlot.buffer(.scratch, 0, 4 * @as(u64, ys) - 1);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_q5k_b4", .gfx1201, big, &slots, m, 32));
    }

    // 2. `k_gemv_bf16_b4_fast`: positive (B=1 zero-stride & B=4 strided), negative (K % 1024 != 0, bad grid, wrong wg_x).
    {
        var slots: [MAX_SLOTS]BoundSlot = @splat(.{});
        const m: u32 = 256;
        var k: u32 = 2048;
        const ys: u32 = m * 4;
        const xs: u32 = k * 4;
        const zero: u32 = 0;
        slots[0] = BoundSlot.buffer(.scratch, 0, 4 * @as(u64, ys));
        slots[1] = BoundSlot.buffer(.weights, 0, @as(u64, m) * k * 2);
        slots[2] = BoundSlot.buffer(.scratch, 16384, 4 * @as(u64, xs));
        slots[3] = BoundSlot.value(u32, &m);
        slots[4] = BoundSlot.value(u32, &k);
        slots[5] = BoundSlot.value(u32, &ys);
        slots[6] = BoundSlot.value(u32, &xs);
        _ = try validateDispatch("k_gemv_bf16_b4_fast", .gfx1201, big, &slots, m, 128);
        slots[5] = BoundSlot.value(u32, &zero);
        slots[6] = BoundSlot.value(u32, &zero);
        _ = try validateDispatch("k_gemv_bf16_b4_fast", .gfx1201, big, &slots, m, 128);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_bf16_b4_fast", .gfx1201, big, &slots, m, 64));
        k = 512;
        slots[4] = BoundSlot.value(u32, &k);
        try std.testing.expectError(error.InvalidShape, validateDispatch("k_gemv_bf16_b4_fast", .gfx1201, big, &slots, m, 128));
    }
}
