// SPDX-License-Identifier: Apache-2.0
//! Single-owner kernel-form resolver, contract-derived row caps, served-shape iterator,
//! open-time `FormTable`, dynamic per-step selectors, and shadow-check verifier (`row-caps` PR 1).
//!
//! Invariant (`work/row-caps/design.md` v2):
//! For every step an opened model can produce, this module decides the kernel form of every part
//! of every layer class at open, or refuses by name (`UnservedStepForm`). All caps are derived
//! at `comptime` from downstream `turbonax` / `qwen4_model` contracts with explicit solo vs batched
//! borders. In PR 1, existing launch sites keep their branches untouched and verify agreement via
//! `shadowCheck` (fail-closed `error.StepFormMismatch` in Debug/tests, once-per-server counter+log
//! in Release).

const std = @import("std");
const builtin = @import("builtin");
const turbonax_hc = @import("turbonax_hc");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const turbonax_dense_int8 = @import("turbonax_dense_int8");
const qwen4_model = @import("qwen4_model");
const config = @import("../config.zig");
const route = @import("../route.zig");
const forward_plan = @import("../routes/forward_plan.zig");
const step_kernels = @import("step_kernels.zig");
const spec_decode = @import("spec_decode.zig");
const model_weights = @import("model_weights.zig");
const linear_dispatch = @import("linear_dispatch.zig");
const clock = @import("clock.zig");

const Allocator = std.mem.Allocator;
const ExecRegime = forward_plan.ExecRegime;

/// Single-owner oQ4e Hyper-Connection border (RC07): both `turbonax_hc` decode and prefill
/// contracts MUST agree at `comptime`.
pub const OQ4E_HC_MAX_M: u32 = turbonax_hc.hc_unified.MAX_M_ROWS;

/// Single-owner solo prefill border for `QsaAttnPrepJoinedDirectKvCore` (RC34 / G1):
/// decoupled from `turbonax_qsa.ATTN_PREP_JOINED_MAX_S` so raising the batched kernel cap
/// never silently moves solo prompt chunks `33..256` onto decode prep.
pub const SOLO_JOINED_PREP_MAX_S: u32 = 32;

/// Maximum rows handled by `encodeQsaAttnPrepJoinedDirectKvBatched`'s 4-chunk ping-pong (RC35).
pub const BATCHED_JOINED_PREP_MAX_ROWS: u32 = 4 * turbonax_qsa.qsa_unified.ATTN_PREP_JOINED_MAX_S;

/// Maximum rows of the tiled HINT decode HC path (`encodeHcReadFused` on `.prefill` / solo).
pub const HC_DEC_MAX_M: u32 = 64;

/// Maximum rows per single-launch `HcL1Unified` + `HcL2Unified` round (RC06).
pub const HC_DEC_ROUND_ROWS: u32 = turbonax_hc.hc_unified.MAX_M_ROWS;

/// Maximum rows for oQ4e fused GDN/attention decode path (`RC29`).
pub const OQ4E_FUSED_MAX_ROWS: u32 = 16;

/// Maximum rows for `COOP_B256` prefill MoE (mirrors `forward_dataflow.COOP_B256_MAX_SERVED_ROWS`).
pub const COOP_B256_MAX_SERVED_ROWS: u32 = turbonax_nax_int8.graphs.COOP_B256_MAX_M;

/// Maximum rows for `HINT4L` hybrid small-M MoE window.
pub const HINT4L_HYBRID_MAX_M: u32 = turbonax_nax_int8.hint4l_moe_hybrid.HYBRID_MAX_M;

comptime {
    // RC07: oQ4e HC decode and prefill contracts MUST share the same border.
    std.debug.assert(turbonax_hc.hc_unified.MAX_M_ROWS == turbonax_hc.graphs.AFFINE_Q8G64_MAX_M);
    // RC34: solo joined QSA prep border MUST stay within turbonax's contract cap.
    std.debug.assert(SOLO_JOINED_PREP_MAX_S <= turbonax_qsa.qsa_unified.ATTN_PREP_JOINED_MAX_S);
    // RC35: served batched decode rows MUST fit in the 4-chunk batched QSA prep ping-pong.
    std.debug.assert(step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS <= BATCHED_JOINED_PREP_MAX_ROWS);
    // RC10: DENSE_GEMV_MAX_ROWS MUST fit in turbonax's compiled GEMV BM table.
    std.debug.assert(step_kernels.DENSE_GEMV_MAX_ROWS <= turbonax_nax_int8.dispatch.MAX_COMPILED_BM);
    // RC21: 128-row RegDirect (128 * 8 = 1024 pairs) MUST fit in 2-pass route sort contract.
    std.debug.assert(step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS * 8 <= turbonax_nax_int8.prefill_route_sort.PAR_MAX_PAIRS);
    // RC22: served wide Q2 Pass-1 rows MUST fit in turbonax's wide-NAX contract.
    std.debug.assert(step_kernels.Q2LmHeadPolicy.SERVED_WIDE_MAX_ROWS <= turbonax_nax_int8.q2_lm_head.Q2_WIDE_NAX_MAX_M);
    // RC23: oQ4e Q2 Pass-1 cap MUST equal the Q6-G64 Pass-2 contract form limit.
    std.debug.assert(step_kernels.Q2LmHeadPolicy.maxPass1Rows(.oq4e, false) == qwen4_model.contracts.formLimit(.q2_top32_rerank_q6_g64).max_rows.?);
    // qwen4_model group form-limit assertions (design.md §5.8).
    std.debug.assert(spec_decode.MAX_VERIFY_TOKENS <= qwen4_model.contracts.formLimit(.dense_sdpa_tree_d256).max_rows.?);
    std.debug.assert(spec_decode.MAX_VERIFY_TOKENS <= qwen4_model.contracts.formLimit(.spec_verify_greedy).max_rows.?);
    std.debug.assert(step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS <= qwen4_model.contracts.formLimit(.mtp_oq4e_prep_qk_dyn).max_rows.?);
    std.debug.assert(step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS <= qwen4_model.contracts.formLimit(.dflash2_dyn_conv_rmsnorm_ragged).max_rows.?);
    // RC19 / RC28: oQ4e group cap MUST stay within oQ4e decode MoE & HC contracts.
    std.debug.assert(step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS <= turbonax_nax_bf16.moe_decode.MAX_ROWS);
    std.debug.assert(step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS <= OQ4E_HC_MAX_M);
    // RC32: verify GDN TL cap covers every served verify tree length.
    std.debug.assert(spec_decode.MAX_VERIFY_TOKENS <= turbonax_gdn.gdn_unified.STEP_MAX_TL);
}

/// Contract-derived row caps. Production always uses `Caps.default`; tests may override a single
/// field to prove red-first open-time refusal when any downstream contract moves (Change 10).
pub const Caps = struct {
    hc_unified_max_m: u32 = turbonax_hc.hc_unified.MAX_M_ROWS,
    affine_hc_max_m: u32 = turbonax_hc.graphs.AFFINE_Q8G64_MAX_M,
    hc_dec_max_m: u32 = HC_DEC_MAX_M,
    hc_dec_round_rows: u32 = HC_DEC_ROUND_ROWS,
    group_hc_min_rows: u32 = step_kernels.GroupHcPolicy.MIN_ROWS,
    group_hc_max_rows: u32 = step_kernels.GroupHcPolicy.MAX_ROWS,
    dense_gemv_max_rows: u32 = step_kernels.DENSE_GEMV_MAX_ROWS,
    served_step_rows: u32 = step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS,
    a1_max_group_rows: u32 = step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS,
    oq4e_group_max_rows: u32 = step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS,
    oq4e_fused_max_rows: u32 = OQ4E_FUSED_MAX_ROWS,
    oq4e_moe_decode_max_m: u32 = turbonax_nax_bf16.moe_decode.MAX_ROWS,
    oq4e_q2_max_m: u32 = qwen4_model.contracts.formLimit(.q2_top32_rerank_q6_g64).max_rows.?,
    hint_q2_max_m: u32 = step_kernels.Q2LmHeadPolicy.SERVED_WIDE_MAX_ROWS,
    q2_wide_nax_contract_max_m: u32 = turbonax_nax_int8.q2_lm_head.Q2_WIDE_NAX_MAX_M,
    solo_joined_prep_max_s: u32 = SOLO_JOINED_PREP_MAX_S,
    batched_joined_prep_chunk_s: u32 = turbonax_qsa.qsa_unified.ATTN_PREP_JOINED_MAX_S,
    batched_joined_prep_max_chunks: u32 = 4,
    wy_min_seq_len: u32 = turbonax_gdn.wy_prep.MIN_SEQ_LEN,
    gdn_verify_max_tl: u32 = turbonax_gdn.gdn_unified.STEP_MAX_TL,
    moe_unified_max_m: u32 = turbonax_nax_int8.moe_unified.VERIFY_DISPATCH_MAX_M,
    router_decode_max_m: u32 = turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M,
    regdirect_min_m: u32 = step_kernels.MoeServingPolicy.HINT4V2_REGDIRECT_CANDIDATE_MIN_M,
    regdirect_max_m: u32 = step_kernels.MoeServingPolicy.HINT4V2_REGDIRECT_MAX_M,
    group_q2_head_min_m: u32 = step_kernels.Q2LmHeadPolicy.GROUP_Q2_HEAD_MIN_M,
    hint8_unified_max_m: u32 = step_kernels.MoeServingPolicy.HINT8_UNIFIED_MAX_M,
    hint8_fused_router_mask: u32 = step_kernels.MoeServingPolicy.HINT8_FUSED_ROUTER_MASK_DEFAULT,
    packed_fused_router_mask: u32 = step_kernels.MoeServingPolicy.PACKED_FUSED_ROUTER_MASK_DEFAULT,
    regdirect_par_fast_max_pairs: u32 = turbonax_nax_int8.prefill_route_sort.PAR_FAST_MAX_PAIRS,
    regdirect_par_max_pairs: u32 = turbonax_nax_int8.prefill_route_sort.PAR_MAX_PAIRS,
    coop_b256_max_rows: u32 = COOP_B256_MAX_SERVED_ROWS,
    hint4l_hybrid_max_m: u32 = HINT4L_HYBRID_MAX_M,
    verify_max_tokens: u32 = spec_decode.MAX_VERIFY_TOKENS,
    dense_sdpa_max_sliced_m: u32 = turbonax_qsa.MAX_SLICED_PROMPT_M,
    select_split_max_rows: u32 = turbonax_qsa.SELECT_SPLIT_MAX_ROWS,
    full_nax_sdpa_min_m: u32 = 9,
    ple_v2_min_m: u32 = 64,

    pub const default: Caps = .{};

    /// Single-owner border folding (`quicksilver#2455` C1): applies recipe `SpeedBorders` onto
    /// `base` once so every `resolve*` reads only `caps.*` (tests may still override any field).
    pub fn withBorders(base: Caps, borders: step_kernels.SpeedBorders) Caps {
        var out = base;
        out.group_hc_min_rows = borders.group_hc_min_rows;
        out.regdirect_min_m = borders.group_regdirect_min_m;
        out.group_q2_head_min_m = borders.group_q2_head_min_m;
        out.hint8_unified_max_m = borders.hint8_unified_max_m;
        out.hint8_fused_router_mask = borders.hint8_fused_router_mask;
        out.packed_fused_router_mask = borders.packed_fused_router_mask;
        return out;
    }

    pub fn fromBorders(borders: step_kernels.SpeedBorders) Caps {
        return default.withBorders(borders);
    }

    pub fn speedBorders(self: Caps) step_kernels.SpeedBorders {
        return .{
            .group_hc_min_rows = self.group_hc_min_rows,
            .group_regdirect_min_m = self.regdirect_min_m,
            .group_q2_head_min_m = self.group_q2_head_min_m,
            .hint8_unified_max_m = self.hint8_unified_max_m,
            .hint8_fused_router_mask = self.hint8_fused_router_mask,
            .packed_fused_router_mask = self.packed_fused_router_mask,
        };
    }

    pub fn batchedJoinedPrepMaxRows(self: Caps) u32 {
        return self.batched_joined_prep_max_chunks *| self.batched_joined_prep_chunk_s;
    }

    pub fn oq4eHcMaxM(self: Caps) u32 {
        return @min(self.hc_unified_max_m, self.affine_hc_max_m);
    }
};

/// Fast weight capability summary needed by `step_forms` (mirrors `forward_dataflow.FastWeightCaps`
/// without creating a circular module dependency).
pub const WeightCaps = struct {
    joined_hc: bool = false,
    affine_q8_hc: bool = false,
    joined_gdn: bool = false,
    joined_qkvi: bool = false,
    nax_qsa: bool = false,
    hint8_o_proj: bool = false,
    hint4l_experts: bool = false,
    hint4v2_experts: bool = false,
    oq4e_moe: bool = false,
    group_hc: bool = false,
    has_q2_lm_head: bool = false,
};

pub const HcWeightKind = enum(u8) {
    hint8_jhs,
    hint_v2,
    affine_q8,
    legacy,
};

pub const MoeWeightPack = enum(u8) {
    none,
    hint8,
    hint4l,
    hint2v2_g8m5,
    hint3v2_s16d16,
    hint4v2_s16d16,
    hint5v2_s16d16,
    hint6v2_s16d16,
    oq4e,
    other,

    pub fn toUnifiedPack(self: MoeWeightPack) ?turbonax_nax_int8.MoeUnifiedPack {
        return switch (self) {
            .hint8 => .hint8,
            .hint4l => .hint4l,
            .hint2v2_g8m5 => .hint2v2_g8m5,
            .hint3v2_s16d16 => .hint3v2_s16d16,
            .hint4v2_s16d16 => .hint4v2_s16d16,
            .hint5v2_s16d16 => .hint5v2_s16d16,
            .hint6v2_s16d16 => .hint6v2_s16d16,
            .oq4e => .oq4e,
            .none, .other => null,
        };
    }

    pub fn isPackedHint(self: MoeWeightPack) bool {
        return switch (self) {
            .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => true,
            else => false,
        };
    }
};

pub const LmHeadKind = enum(u8) {
    none,
    hint8,
    hint_v2,
    oq4e_q6,
    q8,
    bf16,
    other,
};

/// Per-layer weight-format class (Change 1): captures every per-layer predicate that selects
/// kernels in `forward_dataflow.zig`, deduplicated across the model's layers at open.
pub const LayerClass = struct {
    is_full_attn: bool = false,
    is_final_mixer: bool = false,
    has_ple: bool = false,
    hc_kind: HcWeightKind = .legacy,
    trunk_dense_is_hint_v2: bool = false,
    gdn_fits_oq4e: bool = false,
    gdn_out_hint_trunk: bool = false,
    gdn_has_joined_qkvz: bool = false,
    gdn_has_joined_ab: bool = false,
    gdn_has_joined_qkvab: bool = false,
    gdn_has_ab_t: bool = false,
    attn_fits_oq4e: bool = false,
    attn_has_joined_qkvi: bool = false,
    attn_has_joined_qkvi_q8: bool = false,
    attn_o_hint8: bool = false,
    moe_pack: MoeWeightPack = .none,
    shared_is_hint8: bool = false,
    oq4e_shared_gate_q8: bool = true,
    ple_fits_oq4e: bool = false,
    ple_is_hint8: bool = false,
    lm_head_kind: LmHeadKind = .none,
    has_q2_lm_head: bool = false,

    pub fn eql(a: LayerClass, b: LayerClass) bool {
        return std.meta.eql(a, b);
    }

    fn classifyHc(hc: model_weights.HcTensorBlock, needs_inject: bool) HcWeightKind {
        const down_q8 = model_weights.isAffineQ8G64(hc.down);
        const up_q8 = model_weights.isAffineQ8G64(hc.up);
        const inj_q8 = !needs_inject or (hc.inject != null and model_weights.isAffineQ8G64(hc.inject.?));
        if (down_q8 and up_q8 and inj_q8) return .affine_q8;
        if (hc.down == .hint8 and hc.up == .hint8 and hc.up_jhs_q != null and hc.up_jhs_s != null and
            (!needs_inject or hc.inject_t != null))
        {
            return .hint8_jhs;
        }
        if (hc.down == .hint_v2 and hc.up == .hint_v2 and hc.down.hint_v2.format == hc.up.hint_v2.format and
            linear_dispatch.hintTrunkFormat(hc.down.hint_v2.format) != null and
            (!needs_inject or hc.inject_t != null))
        {
            return .hint_v2;
        }
        return .legacy;
    }

    fn classifyMoePack(ex: model_weights.RoutedExpertsTensor) MoeWeightPack {
        return switch (ex) {
            .hint8 => .hint8,
            .hint4l => .hint4l,
            .hint_v2 => |hv2| switch (hv2.format) {
                .hint4l_g16 => .hint4l,
                .hint2v2_s4d8 => .hint2v2_g8m5,
                .hint3v2_s16d16 => .hint3v2_s16d16,
                .hint4v2_s16d16 => .hint4v2_s16d16,
                .hint5v2_s16d16 => .hint5v2_s16d16,
                .hint6v2_s16d16 => .hint6v2_s16d16,
                .hint8, .unspecified => .other,
            },
            .q4_g64 => .oq4e,
            .bf16 => .other,
        };
    }

    fn classifyLmHead(lm: model_weights.LinearTensor) LmHeadKind {
        return switch (lm) {
            .hint8 => .hint8,
            .hint_v2 => .hint_v2,
            .affine => |af| if (af.bits == 6 and af.group_size == 64) .oq4e_q6 else if (af.bits == 8 and af.group_size == 64) .q8 else .other,
            .bf16 => .bf16,
            else => .other,
        };
    }

    pub fn fromLayer(
        cfg: config.Config,
        weights: *const model_weights.LoadedQwen4Weights,
        li: usize,
    ) LayerClass {
        const lw = &weights.layers[li];
        const is_full = cfg.isFullAttnLayer(@intCast(li));
        var lc: LayerClass = .{
            .is_full_attn = is_full,
            .is_final_mixer = false,
            .has_ple = lw.ple != null,
            .hc_kind = classifyHc(lw.hc_attn, true),
            .moe_pack = classifyMoePack(lw.moe.experts),
            .shared_is_hint8 = (lw.moe.shared_gate_up != null and lw.moe.shared_gate_up.? == .hint8 and lw.moe.shared_down == .hint8),
            .oq4e_shared_gate_q8 = model_weights.isAffineQ8G64(lw.moe.shared_expert_gate),
            .lm_head_kind = .none,
            .has_q2_lm_head = false,
        };
        if (lw.ple) |pw| {
            lc.ple_fits_oq4e = model_weights.isAffineQ8G64(pw.key_proj) and model_weights.isAffineQ8G64(pw.value_proj);
            lc.ple_is_hint8 = (pw.key_proj == .hint8 or pw.key_proj == .hint_v2);
        }
        if (is_full) {
            const f = lw.attn.full;
            lc.attn_fits_oq4e = model_weights.isAffineQ8G64(f.q_proj) and
                model_weights.isAffineQ8G64(f.k_proj) and
                model_weights.isAffineQ8G64(f.v_proj) and
                model_weights.isAffineQ8G64(f.idx_qk) and
                model_weights.isAffineQ8G64(f.o_proj);
            lc.attn_has_joined_qkvi = f.joined_qkvi != null;
            lc.attn_has_joined_qkvi_q8 = f.joined_qkvi_q8 != null and model_weights.isAffineQ8G64(f.joined_qkvi_q8.?);
            lc.attn_o_hint8 = (f.o_proj == .hint8);
            lc.trunk_dense_is_hint_v2 = (f.joined_qkvi != null and f.joined_qkvi.? == .hint_v2) or f.o_proj == .hint_v2;
        } else {
            const g = lw.attn.linear;
            lc.gdn_fits_oq4e = model_weights.isAffineQ8G64(g.in_proj_qkv) and
                model_weights.isAffineQ8G64(g.in_proj_z) and
                model_weights.isAffineQ8G64(g.in_proj_b) and
                model_weights.isAffineQ8G64(g.in_proj_a) and
                model_weights.isAffineQ8G64(g.out_proj);
            lc.gdn_out_hint_trunk = (g.out_proj == .hint8 or g.out_proj == .hint_v2);
            lc.gdn_has_joined_qkvz = g.in_proj_qkvz != null;
            lc.gdn_has_joined_ab = g.in_proj_ab != null;
            lc.gdn_has_joined_qkvab = g.in_proj_qkvab != null and model_weights.isAffineQ8G64(g.in_proj_qkvab.?);
            lc.gdn_has_ab_t = g.in_proj_ab_t != null;
            lc.trunk_dense_is_hint_v2 = (g.in_proj_qkvz != null and g.in_proj_qkvz.? == .hint_v2) or g.out_proj == .hint_v2;
        }
        return lc;
    }

    pub fn forFinalMixer(weights: *const model_weights.LoadedQwen4Weights) LayerClass {
        return .{
            .is_final_mixer = true,
            .hc_kind = classifyHc(weights.final_mixer, false),
            .lm_head_kind = classifyLmHead(weights.lm_head),
            .has_q2_lm_head = weights.lm_head_q2 != null,
        };
    }
};

/// Immutable open-time configuration snapshot (read ONCE at open, zero runtime env re-reads).
pub const OpenConfig = struct {
    active_route: route.ActiveRoute,
    cfg: config.Config,
    weight_caps: WeightCaps = .{},
    group_opts: step_kernels.GroupOptions,
    draft_group_rows: u32 = step_kernels.BatchGroupPolicy.DRAFT_GROUP_MAX_ROWS,
    draft_requests: u32 = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_REQUESTS,
    max_concurrent: u32 = 1,
    prefill_router: route.PrefillRouter = .bf16,
    largest_served_chunk: u32 = 512,
    gpu_cores: u32 = 80,
    sh_inter: u32 = 512,
    hint4l_unpack_min_m: u32 = 512,
    has_mtp: bool = false,
    mtp_observe_rows: u32 = 0,
    has_dflash2: bool = false,
    has_turn_tap: bool = false,
    has_gdn_pingpong: bool = true,
    has_gdn_rounds: bool = false,
    has_qsa_shared_rows: bool = false,
    supports_nax: bool = true,

    pub fn maxBatchRows(self: OpenConfig) u32 {
        return step_kernels.BatchGroupPolicy.stepRows(
            self.group_opts.rows,
            self.draft_group_rows,
            self.max_concurrent,
            self.draft_requests,
        );
    }

    pub fn maxDraftStepRows(self: OpenConfig) u32 {
        return step_kernels.BatchGroupPolicy.draftStepRows(
            self.draft_group_rows,
            self.max_concurrent,
            self.draft_requests,
        );
    }
};

/// Static key for one served step shape (reuses `forward_plan.ExecRegime`, Change 3).
pub const StepKey = struct {
    regime: ExecRegime,
    rows: u32,
    emit_logits: bool,
    layer_class: LayerClass,
};

/// Single-owner iterator of every served `(regime, rows, emit_logits)` step shape for an
/// `OpenConfig` (Section 5.2 / Change 2). Covers:
///   - `decode_batch` `rows = 1` (solo decode)
///   - `decode_batch` `rows = 2..stepRows` (batched decode / group verify)
///   - `tree_verify` `rows = 1..MAX_VERIFY_TOKENS` (solo speculative verify)
///   - `prefill` `rows = 1..largest_served_chunk` (every chunk size & prompt tail)
pub const ServedKey = struct {
    regime: ExecRegime,
    rows: u32,
    emit_logits: bool,
};

/// Single-owner prefill row ceiling sampled by build-time AOT capture (`served_capture.zig`).
/// Chosen strictly above the highest prefill kernel-form border (`STAGE1_HINT4L_DOMAIN.max_m = 5120`),
/// so every prefill row count up to 18,432+ shares a kernel form already captured at `<= 5632`.
pub const AOT_CAPTURE_PREFILL_MAX_M: u32 = 5632;

pub const ServedKeys = struct {
    phase: Phase = .decode_solo,
    cursor: u32 = 1,
    max_batch_rows: u32,
    /// Speculative round verify ceiling (`spec_decode.MAX_VERIFY_TOKENS = 8`).
    max_verify_rows: u32,
    /// Optional forced-step verify ceiling (`metal_executor.MAX_STEP_TOKENS = 64`) used when
    /// scratch sizing covers standalone forced steps beyond a speculative round.
    max_forced_verify_rows: u32 = 0,
    max_prefill_rows: u32,

    const Phase = enum(u8) {
        decode_solo,
        decode_group,
        tree_verify,
        prefill_no_logits,
        prefill_emit_logits,
        done,
    };

    pub fn effectiveVerifyRows(self: ServedKeys) u32 {
        return @max(self.max_verify_rows, self.max_forced_verify_rows);
    }

    pub fn init(open_cfg: OpenConfig) ServedKeys {
        return .{
            .max_batch_rows = open_cfg.maxBatchRows(),
            .max_verify_rows = spec_decode.MAX_VERIFY_TOKENS,
            .max_forced_verify_rows = 0,
            .max_prefill_rows = open_cfg.largest_served_chunk,
        };
    }

    /// Build-time AOT capture key space: union of every option-schema-allowed value up to the
    /// contract caps and `AOT_CAPTURE_PREFILL_MAX_M` (Section 5.7.3).
    pub fn forAotCapture() ServedKeys {
        return forAotCaptureWithPrefillMax(AOT_CAPTURE_PREFILL_MAX_M);
    }

    /// Test-only helper for red-first capture-bound mutants (e.g. `5000 < 5120`).
    pub fn forAotCaptureWithPrefillMax(max_prefill_rows: u32) ServedKeys {
        return .{
            .max_batch_rows = step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS,
            .max_verify_rows = spec_decode.MAX_VERIFY_TOKENS,
            .max_forced_verify_rows = 0,
            .max_prefill_rows = max_prefill_rows,
        };
    }

    pub fn contains(self: ServedKeys, key: ServedKey) bool {
        return switch (key.regime) {
            .decode_batch => key.emit_logits and key.rows >= 1 and key.rows <= @max(self.max_batch_rows, 1),
            .tree_verify => key.emit_logits and key.rows >= 1 and key.rows <= self.effectiveVerifyRows(),
            .prefill => key.rows >= 1 and key.rows <= self.max_prefill_rows,
        };
    }

    pub fn totalCount(self: ServedKeys) usize {
        const batch_n: usize = if (self.max_batch_rows >= 2) self.max_batch_rows - 1 else 0;
        return 1 + batch_n + self.effectiveVerifyRows() + 2 * @as(usize, self.max_prefill_rows);
    }

    pub fn next(self: *ServedKeys) ?ServedKey {
        const verify_max = self.effectiveVerifyRows();
        while (true) {
            switch (self.phase) {
                .decode_solo => {
                    self.phase = if (self.max_batch_rows >= 2) .decode_group else .tree_verify;
                    self.cursor = if (self.max_batch_rows >= 2) 2 else 1;
                    return .{ .regime = .decode_batch, .rows = 1, .emit_logits = true };
                },
                .decode_group => {
                    if (self.cursor <= self.max_batch_rows) {
                        const r = self.cursor;
                        self.cursor += 1;
                        return .{ .regime = .decode_batch, .rows = r, .emit_logits = true };
                    }
                    self.phase = .tree_verify;
                    self.cursor = 1;
                },
                .tree_verify => {
                    if (self.cursor <= verify_max) {
                        const r = self.cursor;
                        self.cursor += 1;
                        return .{ .regime = .tree_verify, .rows = r, .emit_logits = true };
                    }
                    self.phase = if (self.max_prefill_rows > 0) .prefill_no_logits else .done;
                    self.cursor = 1;
                },
                .prefill_no_logits => {
                    if (self.cursor <= self.max_prefill_rows) {
                        const r = self.cursor;
                        self.cursor += 1;
                        return .{ .regime = .prefill, .rows = r, .emit_logits = false };
                    }
                    self.phase = .prefill_emit_logits;
                    self.cursor = 1;
                },
                .prefill_emit_logits => {
                    if (self.cursor <= self.max_prefill_rows) {
                        const r = self.cursor;
                        self.cursor += 1;
                        return .{ .regime = .prefill, .rows = r, .emit_logits = true };
                    }
                    self.phase = .done;
                },
                .done => return null,
            }
        }
    }
};

/// Drafter-owned key space (F1): keyed by each drafter's OWN row counts rather than trunk step rows.
pub const DrafterKind = enum(u8) { mtp, dflash2 };

pub const DrafterKey = struct {
    kind: DrafterKind,
    rows: u32,
};

pub const DrafterServedKeys = struct {
    phase: Phase = .mtp,
    cursor: u32 = 1,
    max_mtp_rows: u32,
    max_df2_rows: u32,

    const Phase = enum(u8) { mtp, dflash2, done };

    pub fn init(open_cfg: OpenConfig) DrafterServedKeys {
        return .{
            .max_mtp_rows = if (open_cfg.has_mtp) @max(open_cfg.mtp_observe_rows, spec_decode.MAX_VERIFY_TOKENS) else 0,
            .max_df2_rows = if (open_cfg.has_dflash2) @max(open_cfg.maxDraftStepRows(), spec_decode.MAX_VERIFY_TOKENS) else 0,
        };
    }

    pub fn forAotCapture() DrafterServedKeys {
        return .{
            .max_mtp_rows = @max(AOT_CAPTURE_PREFILL_MAX_M, spec_decode.MAX_VERIFY_TOKENS),
            .max_df2_rows = step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS,
        };
    }

    pub fn next(self: *DrafterServedKeys) ?DrafterKey {
        while (true) {
            switch (self.phase) {
                .mtp => {
                    if (self.cursor <= self.max_mtp_rows) {
                        const r = self.cursor;
                        self.cursor += 1;
                        return .{ .kind = .mtp, .rows = r };
                    }
                    self.phase = .dflash2;
                    self.cursor = 1;
                },
                .dflash2 => {
                    if (self.cursor <= self.max_df2_rows) {
                        const r = self.cursor;
                        self.cursor += 1;
                        return .{ .kind = .dflash2, .rows = r };
                    }
                    self.phase = .done;
                },
                .done => return null,
            }
        }
    }
};

// ── Decided Kernel Form Enums ────────────────────────────────────────────────────────────────────

pub const Part = enum(u8) {
    hc,
    gdn,
    attn_prep,
    qsa_attn,
    qsa_select,
    dense_linear,
    moe,
    router,
    ple,
    lm_head,
    drafter_mtp_hc,
    drafter_df2_lm,
};

pub const HcForm = enum(u8) {
    affine_q8_unified,
    affine_q8_prefill,
    group_wide_bm32,
    group_wide_bm64,
    group_wide_bm128,
    hint_unified_rounds,
    hint_prefill,
    legacy,
};

pub const GdnForm = enum(u8) {
    none,
    decode_1disp,
    decode_1disp_pool_rot,
    decode_1disp_pool_quant,
    lazy_verify_pool_rot,
    lazy_verify_pool_quant,
    batched_per_slot,
    hint_pieces_verify,
    hint_small_prefill,
    wy_prefill,
    oq4e_fused_decode,
    verify_tree,
    scalar_slow,
};

pub const AttnPrepForm = enum(u8) {
    none,
    solo_joined_direct_kv,
    batched_joined_direct_kv_1chunk,
    batched_joined_direct_kv_2chunk,
    batched_joined_direct_kv_3chunk,
    batched_joined_direct_kv_4chunk,
    batched_per_slot,
    hint_prefill_l267,
    oq4e_fused,
    unfused_slow,
};

pub const DenseLinearForm = enum(u8) {
    gemv_single,
    gemv_chunked,
    one_launch_bf16,
    one_launch_i8_narrow,
    one_launch_i8_fold,
    prefill_i8,
    oq4e_q8_single,
    oq4e_q8_group4,
    affine_matmul,
};

pub const MoeForm = enum(u8) {
    none,
    group_regdirect_1pass,
    group_regdirect_2pass,
    unified_single,
    unified_chunked,
    hint8_small_m,
    oq4e_decode_folded,
    hint4_hybrid,
    coop_b256_hint4l_inline_s1,
    coop_b256,
    oq4e_compact_prefill,
    fallback_slow,
};

pub const RouterForm = enum(u8) {
    none,
    fused_in_s1,
    decode_bf16,
    prefill_bf16,
    prefill_int8,
    regdirect_rot_gate,
};

pub const PleForm = enum(u8) {
    none,
    batched,
    tree_conv,
    hint_v2_prefill,
    hint_joined,
    oq4e_q8,
    dilated_conv,
};

pub const LmHeadForm = enum(u8) {
    none,
    q2_group_m64,
    q2_group_m128,
    hint_gemv_bf16,
    hint_gemv_f32_chunked,
    oq4e_q6_direct,
    oq4e_q2_chunked,
    dense_f32,
};

pub const Df2LmForm = enum(u8) {
    none,
    q2_m64,
    q2_m128,
    q2_chunked,
    full_head,
};

pub const SlowFormReason = enum(u8) {
    /// RC29 (`qwen4#523` / `#145`): oQ4e prompt tails of 17..63 rows take scalar GDN and unfused attention prep.
    rc29_oq4e_tail_scalar_gdn,

    pub fn issue(self: SlowFormReason) []const u8 {
        return switch (self) {
            .rc29_oq4e_tail_scalar_gdn => "qwen4#523",
        };
    }

    pub fn description(self: SlowFormReason) []const u8 {
        return switch (self) {
            .rc29_oq4e_tail_scalar_gdn => "RC29: oQ4e prompt tails of 17..63 rows run scalar GDN and unfused attention prep",
        };
    }
};

pub const StepForm = struct {
    hc: HcForm = .legacy,
    gdn: GdnForm = .none,
    attn_prep: AttnPrepForm = .none,
    dense_linear: DenseLinearForm = .gemv_single,
    moe: MoeForm = .none,
    router: RouterForm = .none,
    ple: PleForm = .none,
    lm_head: LmHeadForm = .none,
    slow_reason: ?SlowFormReason = null,
};

pub const UnservedStepForm = struct {
    part: Part,
    regime: ExecRegime,
    rows: u32,
    layer_class_idx: u16 = 0,
    detail: []const u8,
    option_key: []const u8 = "",

    pub fn formatMessage(self: UnservedStepForm, buf: []u8) []const u8 {
        if (self.option_key.len > 0) {
            return std.fmt.bufPrint(
                buf,
                "unserved step form: part={s} regime={s} rows={d} layer_class={d} option={s}: {s}",
                .{ @tagName(self.part), @tagName(self.regime), self.rows, self.layer_class_idx, self.option_key, self.detail },
            ) catch self.detail;
        }
        return std.fmt.bufPrint(
            buf,
            "unserved step form: part={s} regime={s} rows={d} layer_class={d}: {s}",
            .{ @tagName(self.part), @tagName(self.regime), self.rows, self.layer_class_idx, self.detail },
        ) catch self.detail;
    }
};

pub const FormResult = union(enum) {
    ok: StepForm,
    unserved: UnservedStepForm,
};

// ── Dynamic Per-Step Selectors (Section 5.1) ─────────────────────────────────────────────────────

pub const QsaAttentionForm = enum(u8) {
    dense_sdpa_unified,
    dense_sdpa_legacy,
    dense_sdpa_tree,
    full_nax_stock,
    sparse_decode_parts,
    sparse_decode_parts_tree,
    sparse_many_requests,
    sparse_prefill_nax_i8,
};

pub const QsaSelectForm = enum(u8) {
    split_radix,
    packed_select,
};

pub fn pleFormForStep(base: PleForm, is_branching_tree: bool) PleForm {
    if (is_branching_tree and base != .none and base != .batched) return .tree_conv;
    return base;
}

/// Dynamic shape selector for `.hint8` one-launch INT8 dense projections: projections whose
/// `(n, k)` shape is outside `turbonax_dense_int8.dense_narrow.isSupportedShape` (e.g. PLE
/// `joined_kv` with `K=1024`) stay on single-launch BF16 GEMV (`.one_launch_bf16`).
pub fn denseLinearForShape(base: DenseLinearForm, dense_narrow_supported: bool) DenseLinearForm {
    if (!dense_narrow_supported and (base == .one_launch_i8_narrow or base == .one_launch_i8_fold)) {
        return .one_launch_bf16;
    }
    return base;
}

pub const Df2ConvForm = enum(u8) {
    uniform,
    ragged,
};

/// Dynamic selector for QSA attention given `kv_pos`, `qsa_nb`, tree shape, and shared-pool eligibility.
/// Calls `turbonax_qsa.selectDenseSdpaUnifiedPlan` and `step_kernels.useLegacyHintDenseSdpa` directly (`design.md` §5.8).
pub fn qsaAttentionForm(
    open_cfg: OpenConfig,
    regime: ExecRegime,
    rows: u32,
    kv_pos: u32,
    is_tree: bool,
    shares_pools: bool,
    caps: Caps,
) QsaAttentionForm {
    const blk_sz: u32 = @max(open_cfg.cfg.qsa.compress_ratio, 1);
    const total_kv: u32 = kv_pos + rows;
    const is_sparse = total_kv >= open_cfg.cfg.qsa.budget + blk_sz;
    const is_hint = open_cfg.active_route == .hint8;
    const epilogue: turbonax_qsa.OutEpilogueKind = if (is_hint) .fwht256_rot else .bf16;

    if (regime == .decode_batch and rows >= 2) {
        if (is_sparse and shares_pools) return .sparse_many_requests;
        if (is_sparse) return if (is_tree) .sparse_decode_parts_tree else .sparse_decode_parts;
        const unified_ok = (!is_hint or !step_kernels.useLegacyHintDenseSdpa(true, rows, kv_pos)) and
            turbonax_qsa.selectDenseSdpaUnifiedPlan(kv_pos + 1, total_kv, epilogue) != null;
        if (unified_ok) return .dense_sdpa_unified;
        return if (is_tree) .dense_sdpa_tree else .dense_sdpa_legacy;
    }
    if (is_sparse) {
        if (regime == .prefill and rows > 1) return .sparse_prefill_nax_i8;
        return if (is_tree or regime == .tree_verify) .sparse_decode_parts_tree else .sparse_decode_parts;
    }
    if (regime == .tree_verify and rows > 1) {
        if (is_hint) {
            const unified_ok = !step_kernels.useLegacyHintDenseSdpa(true, rows, kv_pos) and
                turbonax_qsa.selectDenseSdpaUnifiedPlan(kv_pos + 1, total_kv, .fwht256_rot) != null;
            return if (unified_ok) .dense_sdpa_unified else .dense_sdpa_tree;
        }
        return if (turbonax_qsa.selectDenseSdpaUnifiedPlan(kv_pos + 1, total_kv, .bf16) != null)
            .dense_sdpa_unified
        else
            .dense_sdpa_legacy;
    }
    if (is_hint) {
        if (rows <= caps.dense_gemv_max_rows and
            !step_kernels.useLegacyHintDenseSdpa(true, rows, kv_pos) and
            turbonax_qsa.selectDenseSdpaUnifiedPlan(kv_pos + 1, total_kv, .fwht256_rot) != null)
        {
            return .dense_sdpa_unified;
        }
    } else if (rows <= caps.oq4e_fused_max_rows and
        turbonax_qsa.selectDenseSdpaUnifiedPlan(kv_pos + 1, total_kv, .bf16) != null)
    {
        return .dense_sdpa_unified;
    }
    if (rows >= caps.full_nax_sdpa_min_m and open_cfg.supports_nax and total_kv >= rows) return .full_nax_stock;
    return .dense_sdpa_legacy;
}

/// Dynamic selector for QSA top-K block selection (`split_radix` vs `packed_select`, RC37).
/// Delegates directly to `turbonax_qsa.shouldUseSplitSelect` (`design.md` §5.8).
pub fn qsaSelectForm(rows: u32, nb: u32, caps: Caps) QsaSelectForm {
    if (rows <= caps.select_split_max_rows and
        turbonax_qsa.shouldUseSplitSelect(.float32, rows, nb, turbonax_qsa.SELECT_SPLIT_TOPK))
    {
        return .split_radix;
    }
    return .packed_select;
}

/// Dynamic selector for pooled many-requests QSA top-K selection.
/// Delegates directly to `turbonax_qsa.many_requests.selectRequestsSplit` (`design.md` §5.8).
pub fn qsaSelectRequestsForm(
    requests: []const turbonax_qsa.many_requests.Request,
    extra_blocks: []const u32,
) QsaSelectForm {
    return if (turbonax_qsa.many_requests.selectRequestsSplit(requests, extra_blocks))
        .split_radix
    else
        .packed_select;
}

/// Dynamic selector for batched DFlash2 `DynConvRmsNorm` (`uniform` vs `ragged`, RC47).
pub fn df2ConvForm(is_uniform_layout: bool) Df2ConvForm {
    return if (is_uniform_layout) .uniform else .ragged;
}

/// Dynamic selector for LM head sampling mode (greedy `k_req == 1` Q2 head vs full head, RC22).
pub fn lmHeadForSampling(static_form: StepForm, is_greedy_k1: bool, wants_full_logits: bool) LmHeadForm {
    if (wants_full_logits or !is_greedy_k1) {
        return switch (static_form.lm_head) {
            .q2_group_m64, .q2_group_m128 => .hint_gemv_bf16,
            else => static_form.lm_head,
        };
    }
    return static_form.lm_head;
}

/// Dynamic selector for batched GDN dispatch (`encodeBlockGdnRounds` vs `encodeBlockGdnBatched`
/// pooled vs per-slot decode). `FormTable` decides the quant/rot vs per-slot policy statically;
/// this selector picks the concrete round/plain/per-slot form for the step's live slots.
pub fn batchedGdnForm(
    static_form: StepForm,
    is_gdn_rounds: bool,
    all_plain_bf16: bool,
    has_pooled_launch: bool,
) GdnForm {
    if (is_gdn_rounds) {
        return switch (static_form.gdn) {
            .decode_1disp_pool_quant, .lazy_verify_pool_quant => .lazy_verify_pool_quant,
            .decode_1disp_pool_rot, .lazy_verify_pool_rot => .lazy_verify_pool_rot,
            else => static_form.gdn,
        };
    }
    return switch (static_form.gdn) {
        .decode_1disp_pool_quant, .lazy_verify_pool_quant => if (all_plain_bf16) .decode_1disp_pool_quant else if (has_pooled_launch) .decode_1disp_pool_rot else .batched_per_slot,
        .decode_1disp_pool_rot, .lazy_verify_pool_rot => if (has_pooled_launch) .decode_1disp_pool_rot else .batched_per_slot,
        else => static_form.gdn,
    };
}

/// Dynamic selector for batched full-attention prep (`encodeBlockQsaShared` vs per-slot fallback).
pub fn batchedAttnPrepForm(static_form: StepForm, uses_shared_qsa: bool) AttnPrepForm {
    return if (uses_shared_qsa) static_form.attn_prep else .batched_per_slot;
}

/// Dynamic selector for solo prefill full-attention prep (L267 requires dense+epilogue or sparse fast QSA).
pub fn soloAttnPrepForm(static_form: StepForm, l267_active: bool) AttnPrepForm {
    if (static_form.attn_prep == .hint_prefill_l267 and !l267_active) return .unfused_slow;
    return static_form.attn_prep;
}

// ── Single-Owner Form Resolver ───────────────────────────────────────────────────────────────────

fn resolveHc(open_cfg: OpenConfig, key: StepKey, caps: Caps) union(enum) { ok: HcForm, unserved: UnservedStepForm } {
    // In `.prefill`, `final_mixer` only runs on the last row (`lm_rows == 1`).
    const rows = if (key.layer_class.is_final_mixer and key.regime == .prefill) 1 else key.rows;
    const is_batch = key.regime == .decode_batch and rows >= 2;

    // RC07: oQ4e HC contracts must agree.
    if (open_cfg.active_route == .oq4e and caps.hc_unified_max_m != caps.affine_hc_max_m) {
        return .{ .unserved = .{
            .part = .hc,
            .regime = key.regime,
            .rows = rows,
            .detail = "oQ4e HC contract mismatch: hc_unified.MAX_M_ROWS != AFFINE_Q8G64_MAX_M",
        } };
    }

    switch (key.layer_class.hc_kind) {
        .affine_q8 => {
            const cap = caps.oq4eHcMaxM();
            if (rows <= cap) return .{ .ok = .affine_q8_unified };
            if (is_batch) {
                return .{ .unserved = .{
                    .part = .hc,
                    .regime = key.regime,
                    .rows = rows,
                    .detail = "oQ4e batched decode HC rows exceed OQ4E_HC_MAX_M",
                    .option_key = "group_rows",
                } };
            }
            return .{ .ok = .affine_q8_prefill };
        },
        .hint8_jhs, .hint_v2 => {
            if (key.layer_class.hc_kind == .hint8_jhs and is_batch and open_cfg.group_opts.hc and rows >= @max(caps.group_hc_min_rows, step_kernels.GroupHcPolicy.MIN_CONFIGURABLE_ROWS)) {
                if (rows > caps.group_hc_max_rows) {
                    return .{ .unserved = .{
                        .part = .hc,
                        .regime = key.regime,
                        .rows = rows,
                        .detail = "group HC rows exceed GroupHcPolicy.MAX_ROWS",
                        .option_key = "group_rows",
                    } };
                }
                const pol = turbonax_hc.legacy_hc.smallMDownPolicy(rows);
                return .{ .ok = switch (pol.bm) {
                    32 => .group_wide_bm32,
                    64 => .group_wide_bm64,
                    else => .group_wide_bm128,
                } };
            }
            const dec_cap = if (is_batch) caps.served_step_rows else caps.hc_dec_max_m;
            if (rows <= dec_cap) return .{ .ok = .hint_unified_rounds };
            if (is_batch) {
                return .{ .unserved = .{
                    .part = .hc,
                    .regime = key.regime,
                    .rows = rows,
                    .detail = "batched decode HC rows exceed SERVED_STEP_ROWS",
                    .option_key = "group_rows",
                } };
            }
            return .{ .ok = .hint_prefill };
        },
        .legacy => return .{ .ok = .legacy },
    }
}

fn resolveGdn(open_cfg: OpenConfig, key: StepKey, caps: Caps) union(enum) { ok: struct { form: GdnForm, slow: ?SlowFormReason }, unserved: UnservedStepForm } {
    if (key.layer_class.is_final_mixer or key.layer_class.is_full_attn) {
        return .{ .ok = .{ .form = .none, .slow = null } };
    }
    const rows = key.rows;
    const is_batch = key.regime == .decode_batch and rows >= 2;

    if (is_batch) {
        if (open_cfg.active_route == .hint8 and key.layer_class.gdn_has_joined_qkvz and key.layer_class.gdn_has_ab_t and key.layer_class.gdn_out_hint_trunk) {
            const use_quant = open_cfg.group_opts.gdn_quant and open_cfg.group_opts.dense == .int8 and rows > caps.dense_gemv_max_rows;
            return .{ .ok = .{ .form = if (use_quant) .decode_1disp_pool_quant else .decode_1disp_pool_rot, .slow = null } };
        }
        return .{ .ok = .{ .form = .batched_per_slot, .slow = null } };
    }

    if (key.regime == .tree_verify) {
        if (rows > caps.verify_max_tokens) {
            return .{ .unserved = .{
                .part = .gdn,
                .regime = key.regime,
                .rows = rows,
                .detail = "verify rows exceed MAX_VERIFY_TOKENS",
            } };
        }
        if (rows == 1) {
            return .{ .ok = .{ .form = if (open_cfg.active_route == .oq4e and key.layer_class.gdn_fits_oq4e) .oq4e_fused_decode else .decode_1disp, .slow = null } };
        }
        return .{ .ok = .{ .form = .verify_tree, .slow = null } };
    }

    // Solo decode (`decode_batch`, rows == 1) or `.prefill`.
    if (rows >= caps.wy_min_seq_len and key.layer_class.gdn_has_joined_qkvz and key.layer_class.gdn_has_joined_ab) {
        return .{ .ok = .{ .form = .wy_prefill, .slow = null } };
    }

    if (open_cfg.active_route == .oq4e) {
        if (rows <= caps.oq4e_fused_max_rows and key.layer_class.gdn_fits_oq4e) {
            return .{ .ok = .{ .form = .oq4e_fused_decode, .slow = null } };
        }
        // RC29 (`qwen4#145`): oQ4e prompt tails of 17..63 rows fall onto scalar GDN.
        return .{ .ok = .{ .form = .scalar_slow, .slow = if (rows < caps.wy_min_seq_len) .rc29_oq4e_tail_scalar_gdn else null } };
    }

    // `.hint8` solo decode / prefill.
    if (turbonax_gdn.gdn_unified.isServedDecodeTl(rows) and key.layer_class.gdn_has_joined_qkvz and key.layer_class.gdn_has_ab_t and key.layer_class.gdn_out_hint_trunk) {
        return .{ .ok = .{ .form = .decode_1disp, .slow = null } };
    }
    if (rows >= 2 and rows <= caps.dense_gemv_max_rows and open_cfg.has_gdn_pingpong and key.layer_class.gdn_has_joined_qkvz and key.layer_class.gdn_has_ab_t and key.layer_class.gdn_out_hint_trunk) {
        return .{ .ok = .{ .form = .hint_pieces_verify, .slow = null } };
    }
    if (rows > caps.dense_gemv_max_rows and rows < caps.wy_min_seq_len and key.layer_class.gdn_has_joined_qkvz and key.layer_class.gdn_has_ab_t and key.layer_class.gdn_out_hint_trunk) {
        return .{ .ok = .{ .form = .hint_small_prefill, .slow = null } };
    }
    return .{ .ok = .{ .form = .scalar_slow, .slow = null } };
}

fn resolveAttnPrep(open_cfg: OpenConfig, key: StepKey, caps: Caps) union(enum) { ok: struct { form: AttnPrepForm, slow: ?SlowFormReason }, unserved: UnservedStepForm } {
    if (key.layer_class.is_final_mixer or !key.layer_class.is_full_attn) {
        return .{ .ok = .{ .form = .none, .slow = null } };
    }
    const rows = key.rows;
    const is_batch = key.regime == .decode_batch and rows >= 2;

    if (is_batch) {
        if (open_cfg.active_route == .hint8 and key.layer_class.attn_has_joined_qkvi) {
            if (rows > caps.batchedJoinedPrepMaxRows()) {
                return .{ .unserved = .{
                    .part = .attn_prep,
                    .regime = key.regime,
                    .rows = rows,
                    .detail = "batched QSA joined prep rows exceed 4 * ATTN_PREP_JOINED_MAX_S",
                    .option_key = "group_rows",
                } };
            }
            const c = caps.batched_joined_prep_chunk_s;
            const form: AttnPrepForm = if (rows <= c)
                .batched_joined_direct_kv_1chunk
            else if (rows <= 2 * c)
                .batched_joined_direct_kv_2chunk
            else if (rows <= 3 * c)
                .batched_joined_direct_kv_3chunk
            else
                .batched_joined_direct_kv_4chunk;
            return .{ .ok = .{ .form = form, .slow = null } };
        }
        return .{ .ok = .{ .form = .batched_per_slot, .slow = null } };
    }

    if (open_cfg.active_route == .oq4e) {
        if (rows <= caps.oq4e_fused_max_rows and key.layer_class.attn_fits_oq4e) {
            return .{ .ok = .{ .form = .oq4e_fused, .slow = null } };
        }
        return .{ .ok = .{ .form = .unfused_slow, .slow = if (rows < caps.wy_min_seq_len) .rc29_oq4e_tail_scalar_gdn else null } };
    }

    // `.hint8` solo / verify / prefill.
    if (caps.solo_joined_prep_max_s > caps.batched_joined_prep_chunk_s) {
        return .{ .unserved = .{
            .part = .attn_prep,
            .regime = key.regime,
            .rows = rows,
            .detail = "SOLO_JOINED_PREP_MAX_S exceeds ATTN_PREP_JOINED_MAX_S",
        } };
    }
    if (key.layer_class.attn_has_joined_qkvi and rows <= caps.solo_joined_prep_max_s) {
        return .{ .ok = .{ .form = .solo_joined_direct_kv, .slow = null } };
    }
    if (rows >= turbonax_qsa.attn_prefill_qkv_prep.MIN_SEQ_LEN and
        rows <= turbonax_qsa.attn_prefill_qkv_prep.MAX_SEQ_LEN and
        key.layer_class.attn_has_joined_qkvi)
    {
        return .{ .ok = .{ .form = .hint_prefill_l267, .slow = null } };
    }
    return .{ .ok = .{ .form = .unfused_slow, .slow = null } };
}

fn resolveDenseLinear(open_cfg: OpenConfig, key: StepKey, caps: Caps) DenseLinearForm {
    const rows = key.rows;
    const is_batch = key.regime == .decode_batch and rows >= 2;
    if (open_cfg.active_route == .oq4e) {
        if (rows == 1) {
            if (key.layer_class.is_full_attn) {
                return if (key.layer_class.attn_has_joined_qkvi_q8) .oq4e_q8_single else .oq4e_q8_group4;
            }
            return if (key.layer_class.gdn_has_joined_qkvab) .oq4e_q8_single else .affine_matmul;
        }
        if (rows <= caps.oq4e_fused_max_rows) return .oq4e_q8_group4;
        return .affine_matmul;
    }
    if (is_batch) {
        if (rows <= caps.dense_gemv_max_rows) return .gemv_single;
        // Packed `.hint_v2` trunk dense layers always stay on chunked BF16 GEMV in `decode_batch`
        // (never unpack into `trunk_i8` on the group decode path).
        if (key.layer_class.trunk_dense_is_hint_v2) return .gemv_chunked;
        if (open_cfg.supports_nax and open_cfg.group_opts.dense.inOneLaunch(rows)) {
            return switch (open_cfg.group_opts.dense) {
                .pieces => .gemv_chunked,
                .bf16 => .one_launch_bf16,
                .int8 => if (rows <= turbonax_dense_int8.dense_narrow.MAX_M) .one_launch_i8_narrow else .one_launch_i8_fold,
            };
        }
        return .gemv_chunked;
    }
    if (rows <= caps.dense_gemv_max_rows) return .gemv_single;
    return .prefill_i8;
}

fn resolveMoe(open_cfg: OpenConfig, key: StepKey, caps: Caps) union(enum) { ok: struct { moe: MoeForm, router: RouterForm }, unserved: UnservedStepForm } {
    if (key.layer_class.is_final_mixer or key.layer_class.moe_pack == .none) {
        return .{ .ok = .{ .moe = .none, .router = .none } };
    }
    const rows = key.rows;
    const is_batch = key.regime == .decode_batch and rows >= 2;
    const moe_rows: u32 = if (is_batch and rows <= caps.served_step_rows)
        step_kernels.BatchGroupPolicy.launchRows(rows)
    else
        rows;

    // Group HINT4v2 RegDirect (RC21).
    if (is_batch and open_cfg.group_opts.experts == .regdirect and
        key.layer_class.moe_pack == .hint4v2_s16d16 and key.layer_class.shared_is_hint8 and
        open_cfg.supports_nax and rows >= @max(caps.regdirect_min_m, step_kernels.MoeServingPolicy.MIN_CONFIGURABLE_REGDIRECT_M) and
        open_cfg.cfg.num_experts == 256 and open_cfg.cfg.num_experts_per_tok == 8 and
        open_cfg.cfg.hidden_size == turbonax_nax_int8.graphs.SUPPORTED_K_OUT and
        open_cfg.cfg.moe_intermediate_size == turbonax_nax_int8.graphs.SUPPORTED_INTER and
        open_cfg.sh_inter == turbonax_nax_int8.moe_dense_stage1.INTER_DIM)
    {
        if (rows > caps.regdirect_max_m) {
            return .{ .unserved = .{
                .part = .moe,
                .regime = key.regime,
                .rows = rows,
                .detail = "group RegDirect rows exceed HINT4V2_REGDIRECT_MAX_M",
                .option_key = "group_rows",
            } };
        }
        const pairs = rows * open_cfg.cfg.num_experts_per_tok;
        if (pairs > caps.regdirect_par_max_pairs) {
            return .{ .unserved = .{
                .part = .moe,
                .regime = key.regime,
                .rows = rows,
                .detail = "group RegDirect pair count exceeds PAR_MAX_PAIRS",
                .option_key = "group_rows",
            } };
        }
        return .{ .ok = .{
            .moe = if (pairs <= caps.regdirect_par_fast_max_pairs) .group_regdirect_1pass else .group_regdirect_2pass,
            .router = .regdirect_rot_gate,
        } };
    }

    // RC19: oQ4e batched decode must stay within `oq4e_moe_decode_max_m` so plan and dispatch agree.
    if (is_batch and open_cfg.active_route == .oq4e and rows > caps.oq4e_moe_decode_max_m) {
        return .{ .unserved = .{
            .part = .moe,
            .regime = key.regime,
            .rows = rows,
            .detail = "oQ4e batched decode MoE rows exceed moe_decode.MAX_ROWS",
            .option_key = "group_rows",
        } };
    }

    const has_router_e = open_cfg.cfg.num_experts == turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM;
    const sh_mult_256 = open_cfg.sh_inter > 0 and (open_cfg.sh_inter % 256) == 0;

    if (key.layer_class.moe_pack.toUnifiedPack()) |u_pack| {
        const borders = caps.speedBorders();
        const unified_e_ok = (u_pack == .oq4e) or has_router_e;
        const unified_sh_ok = sh_mult_256 and (u_pack == .oq4e or open_cfg.sh_inter <= 16384);
        const unified_shared_ok = switch (u_pack) {
            .hint8 => key.layer_class.shared_is_hint8,
            .oq4e => key.layer_class.oq4e_shared_gate_q8,
            else => true,
        };
        if (unified_e_ok and unified_sh_ok and unified_shared_ok and
            moe_rows <= caps.moe_unified_max_m and
            step_kernels.MoeServingPolicy.useUnifiedMoe(u_pack, moe_rows, caps.hint8_unified_max_m))
        {
            const fused_r = step_kernels.MoeServingPolicy.useFusedRouterInS1(u_pack, moe_rows, borders);
            return .{ .ok = .{
                .moe = if (rows <= caps.moe_unified_max_m) .unified_single else .unified_chunked,
                .router = if (fused_r) .fused_in_s1 else .decode_bf16,
            } };
        }
        if (u_pack == .hint8 and
            open_cfg.active_route == .hint8 and
            moe_rows <= caps.router_decode_max_m and
            open_cfg.cfg.num_experts == qwen4_model.dispatch.HINT8_DEC_E and
            open_cfg.sh_inter == turbonax_nax_int8.swiglu_rot.SUPPORTED_INTER and
            key.layer_class.shared_is_hint8)
        {
            return .{ .ok = .{ .moe = .hint8_small_m, .router = .decode_bf16 } };
        }
        if (u_pack == .oq4e and
            open_cfg.active_route == .oq4e and
            moe_rows <= caps.oq4e_moe_decode_max_m and
            sh_mult_256)
        {
            return .{ .ok = .{ .moe = .oq4e_decode_folded, .router = .decode_bf16 } };
        }
    }

    // Prefill & fallback MoE forms.
    if (open_cfg.active_route == .oq4e and
        key.layer_class.moe_pack == .oq4e and
        rows > caps.oq4e_moe_decode_max_m and
        open_cfg.supports_nax and
        open_cfg.cfg.num_experts >= 1 and
        open_cfg.cfg.num_experts <= turbonax_nax_bf16.moe_prefill_graphs.ROUTE_MAX_EXPERTS)
    {
        return .{ .ok = .{ .moe = .oq4e_compact_prefill, .router = .prefill_bf16 } };
    }
    if (rows > caps.coop_b256_max_rows) {
        return .{ .unserved = .{
            .part = .moe,
            .regime = key.regime,
            .rows = rows,
            .detail = "MoE rows exceed COOP_B256_MAX_SERVED_ROWS",
        } };
    }
    const router_f: RouterForm = if (rows <= caps.router_decode_max_m and has_router_e)
        .decode_bf16
    else if (open_cfg.prefill_router == .int8 and
        moe_rows > caps.router_decode_max_m and
        rows <= turbonax_nax_int8.prefill_router_i8.PREFILL_MAX_M and
        open_cfg.cfg.num_experts == turbonax_nax_int8.prefill_router_i8.E_DIM)
        .prefill_int8
    else
        .prefill_bf16;
    const h4_prompt_fmt: ?turbonax_nax_int8.HintPromptFormat = switch (key.layer_class.moe_pack) {
        .hint2v2_g8m5 => .hint2v2_g8m5,
        .hint3v2_s16d16 => .hint3v2_s16d16,
        .hint4v2_s16d16 => .hint4v2_s16d16,
        .hint5v2_s16d16 => .hint5v2_s16d16,
        .hint6v2_s16d16 => .hint6v2_s16d16,
        else => null,
    };
    const v2_hyb_ok = if (h4_prompt_fmt) |pf|
        ((turbonax_nax_int8.selectHintPromptPath(pf, .stage1, rows) catch null) == .hybrid and
            (turbonax_nax_int8.selectHintPromptPath(pf, .stage2, rows) catch null) == .hybrid)
    else
        true;
    const hyb_upper = if (h4_prompt_fmt != null) model_weights.HINT4V2_INLINE_MIN_M else open_cfg.hint4l_unpack_min_m;
    if (key.layer_class.moe_pack.isPackedHint() and
        has_router_e and
        v2_hyb_ok and
        rows > caps.router_decode_max_m and
        rows <= caps.hint4l_hybrid_max_m and
        rows < hyb_upper)
    {
        return .{ .ok = .{ .moe = .hint4_hybrid, .router = router_f } };
    }
    if (open_cfg.active_route == .hint8 and
        rows > caps.router_decode_max_m and
        open_cfg.cfg.num_experts == turbonax_nax_int8.prefill_route_sort.E_DIM)
    {
        if (key.layer_class.moe_pack == .hint4l and
            rows >= open_cfg.hint4l_unpack_min_m and
            rows <= turbonax_nax_int8.STAGE1_HINT4L_DOMAIN.max_m)
        {
            return .{ .ok = .{ .moe = .coop_b256_hint4l_inline_s1, .router = router_f } };
        }
        return .{ .ok = .{ .moe = .coop_b256, .router = router_f } };
    }
    return .{ .ok = .{ .moe = .fallback_slow, .router = router_f } };
}

fn resolvePle(open_cfg: OpenConfig, key: StepKey, caps: Caps) PleForm {
    if (key.layer_class.is_final_mixer or !key.layer_class.has_ple) return .none;
    const rows = key.rows;
    if (key.regime == .decode_batch and rows >= 2) return .batched;
    if (key.layer_class.ple_is_hint8) {
        if (key.regime != .tree_verify and rows >= caps.ple_v2_min_m and rows <= turbonax_hc.ple.V2_MAX_S) return .hint_v2_prefill;
        if (rows >= turbonax_hc.ple.JOINED_MIN_M and rows <= turbonax_hc.ple.JOINED_MAX_M) return .hint_joined;
    }
    if (open_cfg.active_route == .oq4e and rows <= caps.oq4e_fused_max_rows and key.layer_class.ple_fits_oq4e) return .oq4e_q8;
    return .dilated_conv;
}

fn resolveLmHead(open_cfg: OpenConfig, key: StepKey, caps: Caps) union(enum) { ok: LmHeadForm, unserved: UnservedStepForm } {
    if (!key.layer_class.is_final_mixer or !key.emit_logits) return .{ .ok = .none };
    const lm_rows = if (key.regime == .prefill) 1 else key.rows;
    const is_batch = key.regime == .decode_batch and lm_rows >= 2;
    if (is_batch and open_cfg.active_route == .hint8 and open_cfg.group_opts.q2_head and
        key.layer_class.has_q2_lm_head and lm_rows >= @max(caps.group_q2_head_min_m, step_kernels.Q2LmHeadPolicy.MIN_CONFIGURABLE_Q2_HEAD_M))
    {
        if (lm_rows > caps.hint_q2_max_m or lm_rows > caps.q2_wide_nax_contract_max_m) {
            return .{ .unserved = .{
                .part = .lm_head,
                .regime = key.regime,
                .rows = lm_rows,
                .detail = "group Q2 LM head rows exceed Q2LmHeadPolicy.SERVED_WIDE_MAX_ROWS",
                .option_key = "group_rows",
            } };
        }
        return .{ .ok = if (lm_rows <= 64) .q2_group_m64 else .q2_group_m128 };
    }
    return switch (key.layer_class.lm_head_kind) {
        .hint8, .hint_v2 => blk: {
            const step_kind: step_kernels.StepDispatchKind = if (is_batch) .batched_decode else .prompt_or_verify;
            const bf16_rows = linear_dispatch.lmHeadCheckRows(.bfloat16, step_kind, lm_rows);
            const bf16_ok = bf16_rows <= step_kernels.bf16HeadMaxRows(step_kind) and
                turbonax_nax_int8.dispatch.isServedLmHeadPair(bf16_rows, open_cfg.cfg.vocab_size, open_cfg.cfg.hidden_size, .bfloat16);
            if (bf16_ok) break :blk .{ .ok = .hint_gemv_bf16 };
            const f32_max_m: u32 = if (is_batch) caps.served_step_rows else caps.dense_gemv_max_rows;
            const f32_chunk: u32 = @min(lm_rows, turbonax_nax_int8.dispatch.MAX_COMPILED_F32_BM);
            if (lm_rows > 1 and lm_rows <= f32_max_m and
                turbonax_nax_int8.dispatch.isServedLmHeadPair(f32_chunk, open_cfg.cfg.vocab_size, open_cfg.cfg.hidden_size, .float32))
            {
                break :blk .{ .ok = .hint_gemv_f32_chunked };
            }
            break :blk .{ .ok = .dense_f32 };
        },
        .oq4e_q6 => .{ .ok = if (lm_rows <= caps.oq4e_fused_max_rows) .oq4e_q6_direct else .dense_f32 },
        .q8, .bf16, .other => .{ .ok = .dense_f32 },
        .none => .{ .ok = .none },
    };
}

pub const Df2LmResult = union(enum) {
    ok: Df2LmForm,
    unserved: UnservedStepForm,
};

pub fn resolveDrafterMtpHcDirect(is_oq4e: bool, rows: u32, caps: Caps) HcForm {
    if (is_oq4e) {
        return if (rows <= caps.oq4eHcMaxM()) .affine_q8_unified else .affine_q8_prefill;
    }
    return if (rows <= caps.hc_dec_max_m) .hint_unified_rounds else .hint_prefill;
}

pub fn resolveDrafterMtpHc(open_cfg: OpenConfig, rows: u32, caps: Caps) HcForm {
    if (!open_cfg.has_mtp) return .legacy;
    return resolveDrafterMtpHcDirect(open_cfg.active_route == .oq4e, rows, caps);
}

pub fn resolveDrafterDf2LmDirect(is_oq4e: bool, has_q2: bool, rows: u32, caps: Caps) Df2LmResult {
    if (!has_q2) return .{ .ok = .full_head };
    if (is_oq4e) {
        if (rows > caps.oq4e_q2_max_m) return .{ .ok = .full_head };
        return .{ .ok = .q2_chunked };
    }
    if (rows > caps.hint_q2_max_m) {
        return .{ .unserved = .{
            .part = .drafter_df2_lm,
            .regime = .decode_batch,
            .rows = rows,
            .detail = "DFlash2 draft rows exceed Q2LmHeadPolicy.SERVED_WIDE_MAX_ROWS",
            .option_key = "group_draft_rows",
        } };
    }
    return .{ .ok = if (rows <= 64) .q2_m64 else .q2_m128 };
}

pub fn resolveDrafterDf2Lm(open_cfg: OpenConfig, rows: u32, caps: Caps) Df2LmResult {
    if (!open_cfg.has_dflash2) return .{ .ok = .none };
    return resolveDrafterDf2LmDirect(open_cfg.active_route == .oq4e, open_cfg.weight_caps.has_q2_lm_head, rows, caps);
}

/// Pure single-owner decision function with injectable `Caps` (Section 5 / Change 10).
pub fn ofWithCaps(open_cfg: OpenConfig, key: StepKey, caps: Caps) FormResult {
    if (key.rows == 0) {
        return .{ .unserved = .{ .part = .hc, .regime = key.regime, .rows = 0, .detail = "rows must be >= 1" } };
    }
    // Enforce route-level group row ceiling fail-closed at open.
    if (key.regime == .decode_batch and key.rows >= 2) {
        const route_cap = if (open_cfg.active_route == .hint8) caps.served_step_rows else caps.oq4e_group_max_rows;
        if (key.rows > route_cap) {
            return .{ .unserved = .{
                .part = .hc,
                .regime = key.regime,
                .rows = key.rows,
                .detail = if (open_cfg.active_route == .hint8)
                    "batched decode rows exceed SERVED_STEP_ROWS"
                else
                    "oQ4e batched decode rows exceed oq4e_group_max_rows",
                .option_key = "group_rows",
            } };
        }
    }
    if (key.regime == .tree_verify and key.rows > caps.verify_max_tokens) {
        return .{ .unserved = .{
            .part = .gdn,
            .regime = key.regime,
            .rows = key.rows,
            .detail = "tree_verify rows exceed MAX_VERIFY_TOKENS",
        } };
    }

    const hc_res = resolveHc(open_cfg, key, caps);
    const hc = switch (hc_res) {
        .ok => |f| f,
        .unserved => |u| return .{ .unserved = u },
    };

    const gdn_res = resolveGdn(open_cfg, key, caps);
    const gdn = switch (gdn_res) {
        .ok => |f| f,
        .unserved => |u| return .{ .unserved = u },
    };

    const attn_res = resolveAttnPrep(open_cfg, key, caps);
    const attn = switch (attn_res) {
        .ok => |f| f,
        .unserved => |u| return .{ .unserved = u },
    };

    const moe_res = resolveMoe(open_cfg, key, caps);
    const moe = switch (moe_res) {
        .ok => |f| f,
        .unserved => |u| return .{ .unserved = u },
    };

    const lm_res = resolveLmHead(open_cfg, key, caps);
    const lm = switch (lm_res) {
        .ok => |f| f,
        .unserved => |u| return .{ .unserved = u },
    };

    return .{ .ok = .{
        .hc = hc,
        .gdn = gdn.form,
        .attn_prep = attn.form,
        .dense_linear = resolveDenseLinear(open_cfg, key, caps),
        .moe = moe.moe,
        .router = moe.router,
        .ple = resolvePle(open_cfg, key, caps),
        .lm_head = lm,
        .slow_reason = gdn.slow orelse attn.slow,
    } };
}

pub fn of(open_cfg: OpenConfig, key: StepKey) FormResult {
    return ofWithCaps(open_cfg, key, Caps.fromBorders(open_cfg.group_opts.borders));
}

// ── Open-Time FormTable (O(1) lookup, Section 5.3) ───────────────────────────────────────────────

pub const FormTableError = error{
    OutOfMemory,
    UnservedStepForm,
    StepFormMismatch,
};

pub const FormTable = struct {
    allocator: Allocator,
    open_cfg: OpenConfig,
    classes: []LayerClass,
    layer_to_class: []u16,
    final_class_idx: u16,
    /// Flat tables indexed by `(class_idx * stride + (rows - 1))`.
    decode_batch_stride: u32,
    decode_batch_forms: []StepForm,
    tree_verify_stride: u32,
    tree_verify_forms: []StepForm,
    prefill_stride: u32,
    prefill_no_logits_forms: []StepForm,
    prefill_emit_logits_forms: []StepForm,
    /// Drafter-owned form tables (F1), indexed by `(rows - 1)` for each drafter's own row counts.
    mtp_hc_forms: []HcForm,
    df2_lm_forms: []Df2LmForm,
    total_keys_checked: usize = 0,
    build_ns: u64 = 0,
    slow_reason_seen: ?SlowFormReason = null,

    pub fn deinit(self: *FormTable) void {
        self.allocator.free(self.classes);
        self.allocator.free(self.layer_to_class);
        self.allocator.free(self.decode_batch_forms);
        self.allocator.free(self.tree_verify_forms);
        self.allocator.free(self.prefill_no_logits_forms);
        self.allocator.free(self.prefill_emit_logits_forms);
        self.allocator.free(self.mtp_hc_forms);
        self.allocator.free(self.df2_lm_forms);
        self.* = undefined;
    }

    pub fn buildFromWeights(
        allocator: Allocator,
        open_cfg: OpenConfig,
        weights: *const model_weights.LoadedQwen4Weights,
        unserved_out: ?*UnservedStepForm,
    ) FormTableError!FormTable {
        return buildFromWeightsWithCaps(allocator, open_cfg, weights, Caps.fromBorders(open_cfg.group_opts.borders), unserved_out);
    }

    pub fn buildFromWeightsWithCaps(
        allocator: Allocator,
        open_cfg: OpenConfig,
        weights: *const model_weights.LoadedQwen4Weights,
        caps: Caps,
        unserved_out: ?*UnservedStepForm,
    ) FormTableError!FormTable {
        var classes_list: std.ArrayListUnmanaged(LayerClass) = .empty;
        defer classes_list.deinit(allocator);
        const layer_to_class = try allocator.alloc(u16, weights.layers.len);
        errdefer allocator.free(layer_to_class);

        const intern = struct {
            fn add(a: Allocator, list: *std.ArrayListUnmanaged(LayerClass), lc: LayerClass) !u16 {
                for (list.items, 0..) |existing, idx| {
                    if (existing.eql(lc)) return @intCast(idx);
                }
                try list.append(a, lc);
                return @intCast(list.items.len - 1);
            }
        }.add;

        for (0..weights.layers.len) |li| {
            const lc = LayerClass.fromLayer(open_cfg.cfg, weights, li);
            layer_to_class[li] = try intern(allocator, &classes_list, lc);
        }
        const final_idx = try intern(allocator, &classes_list, LayerClass.forFinalMixer(weights));

        const classes = try classes_list.toOwnedSlice(allocator);
        errdefer allocator.free(classes);
        return buildWithClasses(allocator, open_cfg, classes, layer_to_class, final_idx, caps, unserved_out);
    }

    pub fn buildWithClasses(
        allocator: Allocator,
        open_cfg: OpenConfig,
        classes_owned: []LayerClass,
        layer_to_class_owned: []u16,
        final_class_idx: u16,
        caps: Caps,
        unserved_out: ?*UnservedStepForm,
    ) FormTableError!FormTable {
        const t0 = clock.monotonicNowNs();
        const n_classes = classes_owned.len;
        const db_stride: u32 = @max(open_cfg.maxBatchRows(), 1);
        const tv_stride: u32 = spec_decode.MAX_VERIFY_TOKENS;
        const pf_stride: u32 = @max(open_cfg.largest_served_chunk, 1);

        const db_forms = try allocator.alloc(StepForm, n_classes * db_stride);
        errdefer allocator.free(db_forms);
        const tv_forms = try allocator.alloc(StepForm, n_classes * tv_stride);
        errdefer allocator.free(tv_forms);
        const pf_no_forms = try allocator.alloc(StepForm, n_classes * pf_stride);
        errdefer allocator.free(pf_no_forms);
        const pf_emit_forms = try allocator.alloc(StepForm, n_classes * pf_stride);
        errdefer allocator.free(pf_emit_forms);

        var draft_keys = DrafterServedKeys.init(open_cfg);
        const mtp_hc_forms = try allocator.alloc(HcForm, draft_keys.max_mtp_rows);
        errdefer allocator.free(mtp_hc_forms);
        const df2_lm_forms = try allocator.alloc(Df2LmForm, draft_keys.max_df2_rows);
        errdefer allocator.free(df2_lm_forms);

        var keys = ServedKeys.init(open_cfg);
        var checked: usize = 0;
        var slow_seen: ?SlowFormReason = null;
        while (keys.next()) |sk| {
            for (classes_owned, 0..) |lc, ci| {
                const res = ofWithCaps(open_cfg, .{
                    .regime = sk.regime,
                    .rows = sk.rows,
                    .emit_logits = sk.emit_logits,
                    .layer_class = lc,
                }, caps);
                switch (res) {
                    .ok => |form| {
                        if (slow_seen == null and form.slow_reason != null) slow_seen = form.slow_reason;
                        const slot = ci * (switch (sk.regime) {
                            .decode_batch => db_stride,
                            .tree_verify => tv_stride,
                            .prefill => pf_stride,
                        }) + (sk.rows - 1);
                        switch (sk.regime) {
                            .decode_batch => db_forms[slot] = form,
                            .tree_verify => tv_forms[slot] = form,
                            .prefill => if (sk.emit_logits) {
                                pf_emit_forms[slot] = form;
                            } else {
                                pf_no_forms[slot] = form;
                            },
                        }
                        checked += 1;
                    },
                    .unserved => |u| {
                        var named = u;
                        named.layer_class_idx = @intCast(ci);
                        if (unserved_out) |out| out.* = named;
                        return error.UnservedStepForm;
                    },
                }
            }
        }

        // Verify and populate drafter-owned form tables (F1).
        while (draft_keys.next()) |dk| {
            switch (dk.kind) {
                .mtp => {
                    mtp_hc_forms[dk.rows - 1] = resolveDrafterMtpHc(open_cfg, dk.rows, caps);
                    checked += 1;
                },
                .dflash2 => {
                    switch (resolveDrafterDf2Lm(open_cfg, dk.rows, caps)) {
                        .ok => |f| {
                            df2_lm_forms[dk.rows - 1] = f;
                            checked += 1;
                        },
                        .unserved => |u| {
                            if (unserved_out) |out| out.* = u;
                            return error.UnservedStepForm;
                        },
                    }
                },
            }
        }

        return .{
            .allocator = allocator,
            .open_cfg = open_cfg,
            .classes = classes_owned,
            .layer_to_class = layer_to_class_owned,
            .final_class_idx = final_class_idx,
            .decode_batch_stride = db_stride,
            .decode_batch_forms = db_forms,
            .tree_verify_stride = tv_stride,
            .tree_verify_forms = tv_forms,
            .prefill_stride = pf_stride,
            .prefill_no_logits_forms = pf_no_forms,
            .prefill_emit_logits_forms = pf_emit_forms,
            .mtp_hc_forms = mtp_hc_forms,
            .df2_lm_forms = df2_lm_forms,
            .total_keys_checked = checked,
            .build_ns = clock.monotonicNowNs() -| t0,
            .slow_reason_seen = slow_seen,
        };
    }

    pub fn lookupDrafterMtpHc(self: *const FormTable, rows: u32) FormTableError!HcForm {
        if (rows == 0 or rows > self.mtp_hc_forms.len) return error.UnservedStepForm;
        return self.mtp_hc_forms[rows - 1];
    }

    pub fn lookupDrafterDf2Lm(self: *const FormTable, rows: u32) FormTableError!Df2LmForm {
        if (rows == 0 or rows > self.df2_lm_forms.len) return error.UnservedStepForm;
        return self.df2_lm_forms[rows - 1];
    }

    pub fn lookupLayer(self: *const FormTable, regime: ExecRegime, rows: u32, emit_logits: bool, layer_idx: usize) FormTableError!StepForm {
        if (layer_idx >= self.layer_to_class.len) return error.UnservedStepForm;
        return self.lookupClass(regime, rows, emit_logits, self.layer_to_class[layer_idx]);
    }

    pub fn lookupFinalMixer(self: *const FormTable, regime: ExecRegime, rows: u32, emit_logits: bool) FormTableError!StepForm {
        return self.lookupClass(regime, rows, emit_logits, self.final_class_idx);
    }

    pub fn lookupClass(self: *const FormTable, regime: ExecRegime, rows: u32, emit_logits: bool, class_idx: u16) FormTableError!StepForm {
        if (rows == 0 or class_idx >= self.classes.len) return error.UnservedStepForm;
        const ci: usize = class_idx;
        return switch (regime) {
            .decode_batch => {
                if (rows > self.decode_batch_stride) return error.UnservedStepForm;
                return self.decode_batch_forms[ci * self.decode_batch_stride + (rows - 1)];
            },
            .tree_verify => {
                if (rows > self.tree_verify_stride) return error.UnservedStepForm;
                return self.tree_verify_forms[ci * self.tree_verify_stride + (rows - 1)];
            },
            .prefill => {
                if (rows > self.prefill_stride) return error.UnservedStepForm;
                const idx = ci * self.prefill_stride + (rows - 1);
                return if (emit_logits) self.prefill_emit_logits_forms[idx] else self.prefill_no_logits_forms[idx];
            },
        };
    }

    /// Formats the declared slow-form notice (if any) into `buf`, naming its issue (`qwen4#523`).
    pub fn formatDeclaredSlowForm(self: *const FormTable, buf: []u8) ?[]const u8 {
        const reason = self.slow_reason_seen orelse return null;
        return std.fmt.bufPrint(buf, "qwen4[slow_form]: {s} ({s})", .{ reason.description(), reason.issue() }) catch reason.description();
    }

    /// Logs declared slow forms (e.g. RC29 `qwen4#523`) ONCE at open.
    pub fn logDeclaredSlowForms(self: *const FormTable) void {
        var buf: [256]u8 = undefined;
        if (self.formatDeclaredSlowForm(&buf)) |msg| {
            std.log.warn("{s}", .{msg});
        }
    }
};

// ── Shadow Check (PR 1, Section 6 / Section 5.8 cut 2) ───────────────────────────────────────────

var g_shadow_mismatches: std.atomic.Value(u64) = .init(0);

pub fn shadowMismatchCount() u64 {
    return g_shadow_mismatches.load(.monotonic);
}

pub fn resetShadowMismatchesForTest() void {
    g_shadow_mismatches.store(0, .monotonic);
}

/// PR 1 shadow check at a launch site: verifies the existing branch taken equals the form table's
/// decided form. Fails closed with `error.StepFormMismatch` in Debug and tests; compiled out in
/// Release builds (`design.md` §5.8 cut 2).
pub fn shadowCheck(
    comptime T: type,
    part: Part,
    regime: ExecRegime,
    rows: u32,
    expected: T,
    actual: T,
) error{StepFormMismatch}!void {
    if (comptime !(builtin.is_test or builtin.mode == .debug)) return;
    if (expected == actual) return;
    _ = g_shadow_mismatches.fetchAdd(1, .monotonic);
    if (comptime builtin.is_test) {
        std.log.warn(
            "qwen4[step_form_mismatch]: part={s} regime={s} rows={d} expected={s} actual={s}",
            .{ @tagName(part), @tagName(regime), rows, @tagName(expected), @tagName(actual) },
        );
    } else {
        std.log.err(
            "qwen4[step_form_mismatch]: part={s} regime={s} rows={d} expected={s} actual={s}",
            .{ @tagName(part), @tagName(regime), rows, @tagName(expected), @tagName(actual) },
        );
    }
    return error.StepFormMismatch;
}

/// Border row counts covering `cap - 1, cap, cap + 1` for every row cap in `map.tsv`.
pub const BORDER_ROWS = [_]u32{
    1,   2,  3,  4,  5,  7,  8,  9,  11, 12, 13, 15,  16,  17,
    23,  24, 25, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 511,
    512,
};

// ── Unit Tests ───────────────────────────────────────────────────────────────────────────────────

test "step_forms: dynamic selectors stay exact at every border" {
    const cfg = config.Config{};
    const hint_open: OpenConfig = .{
        .active_route = .hint8,
        .cfg = cfg,
        .group_opts = .{ .rows = 32, .draft_rows = 32, .draft_requests = 8, .hc = true, .dense = .int8, .gdn_quant = false, .experts = .regdirect, .q2_head = false },
    };
    const min_sparse_pos = cfg.qsa.budget + cfg.qsa.compress_ratio - 1;
    try std.testing.expectEqual(QsaAttentionForm.dense_sdpa_unified, qsaAttentionForm(hint_open, .decode_batch, 1, min_sparse_pos - 1, false, false, .default));
    try std.testing.expectEqual(QsaAttentionForm.dense_sdpa_legacy, qsaAttentionForm(hint_open, .prefill, 4, 1, false, false, .default));
    try std.testing.expectEqual(QsaAttentionForm.sparse_decode_parts, qsaAttentionForm(hint_open, .decode_batch, 1, min_sparse_pos, false, false, .default));
    try std.testing.expectEqual(QsaAttentionForm.sparse_many_requests, qsaAttentionForm(hint_open, .decode_batch, 32, min_sparse_pos, false, true, .default));
    try std.testing.expectEqual(QsaAttentionForm.full_nax_stock, qsaAttentionForm(hint_open, .prefill, 9, 0, false, false, .default));
    try std.testing.expectEqual(QsaAttentionForm.dense_sdpa_unified, qsaAttentionForm(hint_open, .prefill, 8, 0, false, false, .default));

    // RC37: split radix select border (<= 15 rows & nb >= SELECT_SPLIT_MIN_NB).
    try std.testing.expectEqual(QsaSelectForm.split_radix, qsaSelectForm(15, turbonax_qsa.SELECT_SPLIT_MIN_NB, .default));
    try std.testing.expectEqual(QsaSelectForm.packed_select, qsaSelectForm(16, turbonax_qsa.SELECT_SPLIT_MIN_NB, .default));
    try std.testing.expectEqual(QsaSelectForm.packed_select, qsaSelectForm(1, turbonax_qsa.SELECT_SPLIT_MIN_NB - 1, .default));

    // RC47: uniform vs ragged DFlash2 DynConvRmsNorm.
    try std.testing.expectEqual(Df2ConvForm.uniform, df2ConvForm(true));
    try std.testing.expectEqual(Df2ConvForm.ragged, df2ConvForm(false));

    // RC22: Q2 group head only for greedy k_req==1 without full logits.
    const q2_form: StepForm = .{ .lm_head = .q2_group_m128 };
    try std.testing.expectEqual(LmHeadForm.q2_group_m128, lmHeadForSampling(q2_form, true, false));
    try std.testing.expectEqual(LmHeadForm.hint_gemv_bf16, lmHeadForSampling(q2_form, false, false));
    try std.testing.expectEqual(LmHeadForm.hint_gemv_bf16, lmHeadForSampling(q2_form, true, true));
}

test "step_forms: shadowCheck fails closed in test builds and increments mismatch counter" {
    resetShadowMismatchesForTest();
    try shadowCheck(HcForm, .hc, .decode_batch, 32, .group_wide_bm32, .group_wide_bm32);
    try std.testing.expectEqual(@as(u64, 0), shadowMismatchCount());
    try std.testing.expectError(error.StepFormMismatch, shadowCheck(HcForm, .hc, .decode_batch, 96, .hint_unified_rounds, .hint_prefill));
    try std.testing.expectEqual(@as(u64, 1), shadowMismatchCount());
    resetShadowMismatchesForTest();
}

test "step_forms: qwen4_model group FORM_LIMITS declarations match Caps.default" {
    const contracts = qwen4_model.contracts;
    try std.testing.expectEqual(Caps.default.oq4e_q2_max_m, contracts.formLimit(.q2_top32_rerank_q6_g64).max_rows.?);
    try std.testing.expectEqual(@as(u32, 16), contracts.formLimit(.mtp_oq4e_prep_qk_dyn).max_rows.?);
    try std.testing.expectEqual(@as(u32, 256), contracts.formLimit(.dflash2_dyn_conv_rmsnorm_ragged).max_rows.?);
    try std.testing.expectEqual(@as(u32, 16), contracts.formLimit(.dense_sdpa_tree_d256).max_rows.?);
    try std.testing.expectEqual(@as(u32, 8), contracts.formLimit(.spec_verify_greedy).max_rows.?);
}

test "step_forms: non-256-expert HINT8 and BF16-gate oQ4e MoE shapes match encodeBlockMoe" {
    var cfg16 = config.Config{};
    cfg16.num_experts = 16;
    const h8_open: OpenConfig = .{
        .active_route = .hint8,
        .cfg = cfg16,
        .group_opts = .{ .rows = 32, .draft_rows = 32, .draft_requests = 8, .hc = true, .dense = .int8, .gdn_quant = false, .experts = .regdirect, .q2_head = false },
        .sh_inter = 512,
    };
    const h8_lc: LayerClass = .{ .moe_pack = .hint8, .shared_is_hint8 = true };
    for ([_]u32{ 1, 7, 16, 32 }) |rows| {
        const res = ofWithCaps(h8_open, .{ .regime = .prefill, .rows = rows, .emit_logits = false, .layer_class = h8_lc }, .default);
        try std.testing.expectEqual(MoeForm.fallback_slow, res.ok.moe);
        try std.testing.expectEqual(RouterForm.prefill_bf16, res.ok.router);
    }

    const oq4e_open: OpenConfig = .{
        .active_route = .oq4e,
        .cfg = cfg16,
        .group_opts = .{ .rows = 16, .draft_rows = 0, .draft_requests = 0, .hc = false, .dense = .pieces, .gdn_quant = false, .experts = .unified, .q2_head = false },
        .sh_inter = 512,
    };
    const oq4e_q8_gate: LayerClass = .{ .moe_pack = .oq4e, .oq4e_shared_gate_q8 = true };
    const oq4e_bf16_gate: LayerClass = .{ .moe_pack = .oq4e, .oq4e_shared_gate_q8 = false };
    const r_q8 = ofWithCaps(oq4e_open, .{ .regime = .decode_batch, .rows = 1, .emit_logits = true, .layer_class = oq4e_q8_gate }, .default);
    try std.testing.expectEqual(MoeForm.unified_single, r_q8.ok.moe);
    try std.testing.expectEqual(RouterForm.fused_in_s1, r_q8.ok.router);
    const r_bf16 = ofWithCaps(oq4e_open, .{ .regime = .decode_batch, .rows = 1, .emit_logits = true, .layer_class = oq4e_bf16_gate }, .default);
    try std.testing.expectEqual(MoeForm.oq4e_decode_folded, r_bf16.ok.moe);
    try std.testing.expectEqual(RouterForm.decode_bf16, r_bf16.ok.router);
}
