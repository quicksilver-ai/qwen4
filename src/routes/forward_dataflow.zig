// SPDX-License-Identifier: Apache-2.0
//! Full End-to-End Real Mathematical Tensor-to-Tensor Single-CommandBuffer Forward Pass
//! for `quicksilver-ai/qwen4` (`routes/hint8` AND `routes/oq4e`).
//!
//! Zero placeholder tensors, zero MLX, zero mid-step `commitAndWait`/`syncAll` drains:
//!   tokens -> embed -> [L layers: HC read -> GDN (conv1d+SiLU+L2norm+decay+recur+norm_gate+out)
//!   or Full-Attn (Q/K/V+Q/K norm+partial RoPE+KV append+QSA+SDPA+gate+o_proj) -> HC write ->
//!   HC read -> MoE Router -> GPU CSR Sort -> Shared Expert + Routed Experts (HINT8/HINT4L DET_I32
//!   or BF16/Q4-G64) -> HC write] -> Final HC Mixer -> LM Head (full F32 logits + optional fast
//!   block-argmax greedy path).
//!
//! Every single op is encoded into ONE active `qs.Encoder` (`cmd_bufs == 1`, `host_sync_drains == 0`).

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_dense_int8 = @import("turbonax_dense_int8");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_hc = @import("turbonax_hc");
const turbonax_quant = @import("turbonax_quant");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const qwen4_model = @import("qwen4_model");

const config = @import("../config.zig");
const route = @import("../route.zig");
const model_weights = @import("../shared/model_weights.zig");
const served_model = @import("../shared/served_model.zig");
const linear_dispatch = @import("../shared/linear_dispatch.zig");
const fc_dispatch = @import("../shared/fc_dispatch.zig");
const quickweights = @import("../shared/quickweights.zig");
const ple_hash = @import("../shared/ple_hash.zig");
const ple_storage = @import("../shared/ple_storage.zig");
const spec_tree = @import("../shared/spec_tree.zig");
const spec_decode = @import("../shared/spec_decode.zig");
const step_kernels = @import("../shared/step_kernels.zig");
const step_lists = @import("../shared/step_lists.zig");
const drafter_mtp = @import("../shared/drafter_mtp.zig");
const gpu_token_ids = @import("../shared/gpu_token_ids.zig");
const forward_plan = @import("forward_plan.zig");
const decoder_profile = @import("decoder_profile.zig");
const gpu_step = @import("gpu_step.zig");
const route_types = @import("types.zig");
const telemetry_mod = @import("../shared/call_telemetry.zig");
const fallback_guard = @import("../shared/fallback_guard.zig");

pub const DecoderProfile = decoder_profile.DecoderProfile;
pub const BlockPlan = decoder_profile.BlockPlan;

pub const DataflowError = qs.Error ||
    linear_dispatch.DispatchError ||
    turbonax_nax_int8.moe_det_i32.DispatchError ||
    turbonax_nax_int8.DispatchError ||
    turbonax_nax_int8.q2_lm_head.Error ||
    turbonax_nax_bf16.moe_decode.DispatchError ||
    turbonax_nax_bf16.moe_prefill_dispatch.DispatchError ||
    turbonax_nax_bf16.sigtab_gates.DispatchError ||
    turbonax_qsa.bf16.DispatchError ||
    turbonax_qsa.int8.DispatchError ||
    turbonax_qsa.prep.DispatchError ||
    turbonax_qsa.oq4e_attn_decode.DispatchError ||
    turbonax_gdn.DispatchError ||
    turbonax_gdn.GdnInRouteError ||
    turbonax_gdn.GdnInInlineRotDispatchError ||
    turbonax_hc.common.DispatchError ||
    turbonax_quant.DispatchError ||
    turbonax_nax_bf16.row_exact_qmv.DispatchError ||
    turbonax_nax_bf16.row_exact_bf16_gemv.DispatchError ||
    qwen4_model.dispatch.DispatchError ||
    ple_storage.PleReadError ||
    error{
        InvalidShape,
        UnsupportedLinearLayout,
        InsufficientHotPathCalls,
        ContextOverflow,
        NoActiveVerifyCapture,
        NonFiniteLogits,
        MtpWeightsMissing,
        MissingJoinedM1Scratch,
        MtpPositionGap,
        InvalidDraftDepth,
        SlowFallbackRefused,
        VerifyUnsupported,
        UnifiedMoePreconditionFailed,
        TransientExpertsNotUnpacked,
        PlePrefetchMismatch,
        PleRowsMissing,
        PromptLogitsSinkFailed,
        UnsupportedLmHeadOutputMode,
        /// A value of the model that no kernel serves (`served_model`). The open refuses it with its name.
        ModelValueNotServed,
    };

pub const VerifyRefusalKind = enum {
    unsupported_route,
    f32_gdn_state,
    missing_layers,
    unsupported_gdn_geometry,
    missing_gdn_scales,
    unsupported_full_attn_geometry,
    model_value_not_served,
    unsupported_context_window,
    layer_gdn_not_verify_ready,
    layer_full_attn_not_verify_ready,
};

pub const VerifyRefusal = struct {
    kind: VerifyRefusalKind,
    layer: ?u32 = null,
    detail: []const u8 = "",

    pub fn formatMessage(self: VerifyRefusal, buf: []u8) []const u8 {
        if (self.layer) |li| {
            return std.fmt.bufPrint(buf, "{s} (layer {d}: {s})", .{ @tagName(self.kind), li, self.detail }) catch @tagName(self.kind);
        }
        if (self.detail.len > 0) {
            return std.fmt.bufPrint(buf, "{s} ({s})", .{ @tagName(self.kind), self.detail }) catch @tagName(self.kind);
        }
        return std.fmt.bufPrint(buf, "{s}", .{@tagName(self.kind)}) catch @tagName(self.kind);
    }
};

pub const VerifyCheck = union(enum) {
    ready,
    unsupported: VerifyRefusal,
};

fn layerGdnGeometryMatches(g: *const model_weights.GdnTensorBlock) bool {
    return linearOutDim(g.in_proj_a) == served_model.GDN_VALUE_HEADS and
        linearOutDim(g.in_proj_z) == served_model.GDN_GATE_DIM and
        linearOutDim(g.in_proj_qkv) == served_model.GDN_QKV_DIM;
}

/// Maps a `.hint8` or packed `.hint_v2` linear weight to its unified HC quant enum (`HcQuant`).
pub fn hcQuantForHintLinear(lin: model_weights.LinearTensor) ?turbonax_hc.HcQuant {
    return switch (lin) {
        .hint8 => .hint8,
        .hint_v2 => |hv2| switch (hv2.format) {
            .hint4v2_s16d16 => .hint4v2,
            .hint5v2_s16d16 => .hint5v2,
            .hint6v2_s16d16 => .hint6v2,
            else => null,
        },
        else => null,
    };
}

/// Whether `lin` is a served HINT trunk projection (`.hint8` or a packed `.hint_v2` width with
/// `served_trunk_decode == true`).
pub fn isHintTrunkLinear(lin: model_weights.LinearTensor) bool {
    return switch (lin) {
        .hint8 => true,
        .hint_v2 => |hv2| linear_dispatch.hintTrunkFormat(hv2.format) != null,
        else => false,
    };
}

/// Whether `(pack, shared_format)` is a served Unified MoE `(experts, shared)` pair compiled into
/// `turbonax_nax_int8.MOE_UNIFIED_PREWARM_LIST` (single owner; no second pair table in qwen4).
pub fn isServedMoeSharedPair(
    pack: turbonax_nax_int8.MoeUnifiedPack,
    shared_fmt: turbonax_nax_int8.HintPromptFormat,
) bool {
    for (turbonax_nax_int8.MOE_UNIFIED_PREWARM_LIST) |entry| {
        if (entry.pack == pack and entry.shared_format == shared_fmt) return true;
    }
    return false;
}

fn encodeHintOutProjGemv(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    weight: model_weights.LinearTensor,
    y_out: qs.Tensor,
) DataflowError!void {
    const m_u32: u32 = @intCast(x_rot.shape[0]);
    const max_bm: u32 = step_kernels.DENSE_GEMV_MAX_ROWS;
    if (m_u32 <= max_bm) {
        switch (weight) {
            .hint8 => |h8| {
                _ = try fc_dispatch.encodeGemv(dev, pcache, enc, .{
                    .x_in = x_rot,
                    .w_q = h8.w_q,
                    .w_s = h8.w_s,
                    .y_out = y_out,
                });
            },
            .hint_v2 => |hv2| {
                const pfmt = linear_dispatch.hintTrunkFormat(hv2.format) orelse return error.UnsupportedLinearLayout;
                _ = try fc_dispatch.encodeHintGemv(dev, pcache, enc, .{
                    .format = pfmt,
                    .x_in = x_rot,
                    .w_q = hv2.w_q,
                    .w_ms = hv2.w_m,
                    .w_s = hv2.w_s,
                    .y_out = y_out,
                });
            },
            else => return error.UnsupportedLinearLayout,
        }
        return;
    }
    const k_in: i32 = x_rot.shape[1];
    const n_out: i32 = y_out.shape[1];
    const x_row_bytes: usize = @as(usize, @intCast(k_in)) * x_rot.dtype.byteSize();
    const y_row_bytes: usize = @as(usize, @intCast(n_out)) * y_out.dtype.byteSize();
    var row: u32 = 0;
    while (row < m_u32) {
        const chunk: u32 = @min(max_bm, m_u32 - row);
        const x_sub = try viewAs(try x_rot.advanceBytes(@as(usize, row) * x_row_bytes), &.{ @intCast(chunk), k_in }, x_rot.dtype);
        const y_sub = try viewAs(try y_out.advanceBytes(@as(usize, row) * y_row_bytes), &.{ @intCast(chunk), n_out }, y_out.dtype);
        switch (weight) {
            .hint8 => |h8| {
                _ = try fc_dispatch.encodeGemv(dev, pcache, enc, .{
                    .x_in = x_sub,
                    .w_q = h8.w_q,
                    .w_s = h8.w_s,
                    .y_out = y_sub,
                });
            },
            .hint_v2 => |hv2| {
                const pfmt = linear_dispatch.hintTrunkFormat(hv2.format) orelse return error.UnsupportedLinearLayout;
                _ = try fc_dispatch.encodeHintGemv(dev, pcache, enc, .{
                    .format = pfmt,
                    .x_in = x_sub,
                    .w_q = hv2.w_q,
                    .w_ms = hv2.w_m,
                    .w_s = hv2.w_s,
                    .y_out = y_sub,
                });
            },
            else => return error.UnsupportedLinearLayout,
        }
        row += chunk;
    }
}

/// `encodeHintOutProjGemv` for a step for several requests.
fn encodeGroupOutProj(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    weight: model_weights.LinearTensor,
    y_out: qs.Tensor,
    dense: step_kernels.GroupDense,
) DataflowError!void {
    if (weight == .hint8 and dev.info.supportsNax() and dense.inOneLaunch(@intCast(x_rot.shape[0]))) {
        return linear_dispatch.encodeHint8OneLaunch(dev, pcache, enc, x_rot, weight.hint8.w_q, weight.hint8.w_s, y_out);
    }
    return encodeHintOutProjGemv(dev, pcache, enc, x_rot, weight, y_out);
}

/// Predicate for fused GDN INT8-quant output (`xq [M, 4096]`, `xs [16, M]`) feeding
/// single-launch W8A8 NAX `out_proj` via `linear_dispatch.encodeHint8DensePreQuant`.
/// Delegates the `dense_narrow` / `dense_fold` shape border to `linear_dispatch.supportsHint8DensePreQuant`.
fn canUseGroupOutProjI8(
    dev: qs.Device,
    m_u32: u32,
    weight: model_weights.LinearTensor,
    dense: step_kernels.GroupDense,
    lin_sc: linear_dispatch.LinearScratch,
) bool {
    if (dense != .int8 or !dense.inOneLaunch(m_u32)) return false;
    if (weight != .hint8 or lin_sc.quant_i8 == null or lin_sc.quant_s == null) return false;
    const out_k: u32 = @intCast(weight.hint8.w_q.shape[1]);
    if (out_k != turbonax_gdn.pool_dispatch.SUPPORTED_ROW_DIM) return false;
    return linear_dispatch.supportsHint8DensePreQuant(dev, m_u32, weight);
}

/// Single-launch W8A8 INT8 `out_proj` consuming `(xq, xs)` emitted directly by fused GDN
/// pooled decode (`encodeGdnDecode1DispPoolQuant`) or lazy-verify (`encodeGdnLazyVerifyPoolQuant`),
/// delegating directly to the single-owner `linear_dispatch.encodeHint8DensePreQuant`.
fn encodeGroupOutProjI8(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    xq: qs.Tensor,
    xs: qs.Tensor,
    weight: model_weights.LinearTensor,
    y_out: qs.Tensor,
) DataflowError!void {
    return linear_dispatch.encodeHint8DensePreQuant(dev, pcache, enc, xq, xs, weight, y_out, .int8);
}

const ResolvedHintTrunkI8 = struct {
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    unpacked: bool,
};

/// Returns `(w_q, w_s)` in INT8 B256F form for a HINT8 or packed HINTv2 trunk linear tensor.
/// When `weight == .hint_v2`, encodes `encodeHintTrunkUnpack` into `trunk_i8_opt` and sets
/// `unpacked = true` (caller must issue `enc.memoryBarrierBuffers()` before consuming `w_q`).
fn resolveHintTrunkI8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    weight: model_weights.LinearTensor,
    trunk_i8_opt: ?qs.Tensor,
) DataflowError!ResolvedHintTrunkI8 {
    return switch (weight) {
        .hint8 => |h8| .{ .w_q = h8.w_q, .w_s = h8.w_s, .unpacked = false },
        .hint_v2 => |hv2| blk: {
            const pfmt = linear_dispatch.hintTrunkFormat(hv2.format) orelse return error.UnsupportedLinearLayout;
            const n_out: i32 = hv2.w_q.shape[0];
            const k_in: i32 = hv2.w_s.shape[0] * 256;
            const raw_i8 = trunk_i8_opt orelse return error.MissingActScratch;
            const w_i8 = try viewAs(raw_i8, &.{ n_out, k_in }, .int8);
            _ = try turbonax_nax_int8.encodeHintTrunkUnpack(dev, cache, enc, .{
                .format = pfmt,
                .total_rows = @intCast(n_out),
                .k_dim = @intCast(k_in),
                .w_pack = hv2.w_q,
                .m_scales = hv2.w_m,
                .q_out = w_i8,
            });
            break :blk .{ .w_q = w_i8, .w_s = hv2.w_s, .unpacked = true };
        },
        else => error.UnsupportedLinearLayout,
    };
}

pub fn layerSupportsVerifyGdn(
    active_route: route.ActiveRoute,
    cfg: config.Config,
    weights: *const model_weights.LoadedQwen4Weights,
    g: *const model_weights.GdnTensorBlock,
) bool {
    return active_route == .hint8 and
        !cfg.gdn_state_f32 and
        layerGdnGeometryMatches(g) and
        weights.gdn_q_scale_bf16 != null and
        weights.gdn_k_scale_bf16 != null and
        g.in_proj_qkvz != null and
        g.in_proj_ab_t != null and
        g.a_log_bf16 != null and
        isHintTrunkLinear(g.out_proj) and
        linearOutDim(g.out_proj) <= @as(i32, @intCast(turbonax_nax_int8.dispatch.MAX_SERVED_NSG4_N)) and
        @mod(linearInDim(g.out_proj), 256) == 0;
}

/// The kernels of the GDN input for `rows` rows, for dispatch and for load-time prewarm. turbonax decides.
pub fn gdnInRoute(g: *const model_weights.GdnTensorBlock, rows: u32) turbonax_gdn.GdnInRouteError!turbonax_gdn.GdnInRoute {
    const qkvz = g.in_proj_qkvz orelse return error.UnsupportedGdnInFormat;
    const format: turbonax_gdn.GdnInTrunkFormat = switch (qkvz) {
        .hint8 => .hint8,
        .hint_v2 => |h| switch (h.format) {
            .hint4v2_s16d16 => .hint4v2,
            .hint5v2_s16d16 => .hint5v2,
            .hint6v2_s16d16 => .hint6v2,
            else => .unsupported,
        },
        else => .unsupported,
    };
    return turbonax_gdn.selectGdnInRoute(format, rows);
}

pub fn layerSupportsVerifyFullAttn(
    active_route: route.ActiveRoute,
    cfg: config.Config,
    f: *const model_weights.FullAttnTensorBlock,
) bool {
    return active_route == .hint8 and
        served_model.firstUnserved(&cfg) == null and
        f.joined_qkvi != null and
        isHintTrunkLinear(f.o_proj);
}

/// Rows that the fused oQ4e decode steps of the recurrent and full attention layers take.
pub const OQ4E_FUSED_MAX_ROWS: u32 = 16;

/// Whether the fused oQ4e recurrent kernels take the weights of this layer.
fn layerFitsOq4eGdn(g: *const model_weights.GdnTensorBlock) bool {
    return layerGdnGeometryMatches(g) and
        model_weights.isAffineQ8G64(g.in_proj_qkv) and
        model_weights.isAffineQ8G64(g.in_proj_z) and
        model_weights.isAffineQ8G64(g.in_proj_b) and
        model_weights.isAffineQ8G64(g.in_proj_a) and
        model_weights.isAffineQ8G64(g.out_proj);
}

/// Whether the fused oQ4e full attention kernels take the weights of this layer.
fn layerFitsOq4eFullAttn(cfg: config.Config, f: *const model_weights.FullAttnTensorBlock) bool {
    return served_model.firstUnserved(&cfg) == null and
        model_weights.isAffineQ8G64(f.q_proj) and
        model_weights.isAffineQ8G64(f.k_proj) and
        model_weights.isAffineQ8G64(f.v_proj) and
        model_weights.isAffineQ8G64(f.idx_qk) and
        model_weights.isAffineQ8G64(f.o_proj);
}

pub fn layerSupportsVerifyGdnOq4e(
    cfg: config.Config,
    g: *const model_weights.GdnTensorBlock,
) bool {
    return cfg.gdn_state_f32 and g.a_log_bf16 != null and layerFitsOq4eGdn(g);
}

pub fn layerSupportsVerifyFullAttnOq4e(
    cfg: config.Config,
    weights: *const model_weights.LoadedQwen4Weights,
    f: *const model_weights.FullAttnTensorBlock,
) bool {
    return layerFitsOq4eFullAttn(cfg, f) and
        f.q_norm_f32 != null and
        f.k_norm_f32 != null and
        weights.attn_rope_inv_freq_f32 != null;
}

/// The pack for which `step_kernels` chooses the kernels (delegates to `DecoderProfile.resolve`).
pub fn kernelPack(active_route: route.ActiveRoute, weights: *const model_weights.LoadedQwen4Weights) step_kernels.Pack {
    return DecoderProfile.resolve(active_route, .{}, weights).stepKernelPack() orelse .hint8;
}

/// The open refuses such a config before it asks for the drafter, so only a direct call gets this.
fn unservedValue(cfg: config.Config) ?VerifyRefusal {
    const unserved = served_model.firstUnserved(&cfg) orelse return null;
    return .{ .kind = .model_value_not_served, .detail = switch (unserved) {
        .value => |v| v.row.name,
        .rope_type => "rope_type",
    } };
}

const context_window_refusal = std.fmt.comptimePrint(
    "QSA history blocks exceed BF16 verify_score_decode MAX_NB_HIST ({d} blocks / {d} tokens)",
    .{ turbonax_qsa.verify_score_decode.MAX_NB_HIST, turbonax_qsa.verify_score_decode.MAX_NB_HIST * 4 },
);

/// oQ4e-specific verify readiness check (isolated from HINT8 `verifyReady`).
/// Linear MTP verify is proved row-exact (`M = 2..8` vs `M = 1`); branching tree stays refused on oQ4e.
pub fn verifyReadyOq4e(
    cfg: config.Config,
    weights: *const model_weights.LoadedQwen4Weights,
    max_qsa_blocks: u32,
) VerifyCheck {
    if (!cfg.gdn_state_f32) {
        return .{ .unsupported = .{ .kind = .f32_gdn_state, .detail = "oQ4e verify requires F32 GDN state" } };
    }
    if (weights.layers.len == 0) {
        return .{ .unsupported = .{ .kind = .missing_layers, .detail = "no layers loaded" } };
    }
    if (unservedValue(cfg)) |refusal| return .{ .unsupported = refusal };
    if (weights.attn_rope_inv_freq_f32 == null) {
        return .{ .unsupported = .{ .kind = .unsupported_full_attn_geometry, .detail = "oQ4e verify requires attn_rope_inv_freq_f32" } };
    }
    if (!model_weights.isAffineQ6G64(weights.lm_head)) {
        return .{ .unsupported = .{ .kind = .unsupported_route, .detail = "oQ4e verify requires Q6-G64 lm_head" } };
    }
    if (max_qsa_blocks > turbonax_qsa.verify_score_decode.MAX_NB_HIST) {
        return .{ .unsupported = .{ .kind = .unsupported_context_window, .detail = context_window_refusal } };
    }
    for (weights.layers, 0..) |lw, li| {
        const li_u32: u32 = @intCast(li);
        const sh_inter = linearOutDim(lw.moe.shared_gate);
        if (!canUseOq4eMoeDecodeFolded(&lw.moe, 1, sh_inter)) {
            return .{ .unsupported = .{ .kind = .unsupported_route, .layer = li_u32, .detail = "oQ4e verify requires folded Q4-G64/Q8-G128 MoE decode weights" } };
        }
        if (lw.ple) |pw| {
            if (!model_weights.isAffineQ8G64(pw.key_proj) or !model_weights.isAffineQ8G64(pw.value_proj)) {
                return .{ .unsupported = .{ .kind = .unsupported_route, .layer = li_u32, .detail = "oQ4e verify requires Q8-G64 PLE key_proj/value_proj" } };
            }
        }
        switch (lw.attn) {
            .linear => |g| {
                if (!layerGdnGeometryMatches(&g)) {
                    return .{ .unsupported = .{ .kind = .unsupported_gdn_geometry, .layer = li_u32, .detail = "GDN weight geometry requires hv=32, hk=16, dk=128" } };
                }
                if (!layerSupportsVerifyGdnOq4e(cfg, &g)) {
                    return .{ .unsupported = .{ .kind = .layer_gdn_not_verify_ready, .layer = li_u32, .detail = "oQ4e GDN requires a_log_bf16 and Q8-G64 projections" } };
                }
            },
            .full => |f| {
                if (!layerSupportsVerifyFullAttnOq4e(cfg, weights, &f)) {
                    return .{ .unsupported = .{ .kind = .layer_full_attn_not_verify_ready, .layer = li_u32, .detail = "oQ4e full attention requires F32 q/k_norm and Q8-G64 projections" } };
                }
            },
        }
    }
    return .ready;
}

/// Single-owner verify readiness check run once at open (and enforced per layer during verify).
/// Returns `.ready` iff every layer can verify with the same function as plain decoding
/// (same attention selection, same BF16 GDN state precision, same BF16 QSA scoring range)
/// without any fallback path.
pub fn verifyReady(
    active_route: route.ActiveRoute,
    cfg: config.Config,
    weights: *const model_weights.LoadedQwen4Weights,
    max_qsa_blocks: u32,
) VerifyCheck {
    if (active_route == .oq4e) {
        return verifyReadyOq4e(cfg, weights, max_qsa_blocks);
    }
    if (active_route != .hint8) {
        return .{ .unsupported = .{ .kind = .unsupported_route, .detail = @tagName(active_route) } };
    }
    if (cfg.gdn_state_f32) {
        return .{ .unsupported = .{ .kind = .f32_gdn_state, .detail = "F32 GDN state cannot run BF16 unified GDN verify" } };
    }
    if (weights.layers.len == 0) {
        return .{ .unsupported = .{ .kind = .missing_layers, .detail = "no layers loaded" } };
    }
    if (weights.gdn_q_scale_bf16 == null or weights.gdn_k_scale_bf16 == null) {
        return .{ .unsupported = .{ .kind = .missing_gdn_scales, .detail = "missing gdn_q_scale_bf16 or gdn_k_scale_bf16" } };
    }
    if (unservedValue(cfg)) |refusal| return .{ .unsupported = refusal };
    if (max_qsa_blocks > turbonax_qsa.verify_score_decode.MAX_NB_HIST) {
        return .{ .unsupported = .{ .kind = .unsupported_context_window, .detail = context_window_refusal } };
    }
    for (weights.layers, 0..) |lw, li| {
        const li_u32: u32 = @intCast(li);
        switch (lw.attn) {
            .linear => |g| {
                if (!layerGdnGeometryMatches(&g)) {
                    return .{ .unsupported = .{ .kind = .unsupported_gdn_geometry, .layer = li_u32, .detail = "GDN weight geometry requires hv=32, hk=16, dk=128" } };
                }
                if (!layerSupportsVerifyGdn(active_route, cfg, weights, &g)) {
                    const detail: []const u8 = if (g.in_proj_qkvz == null)
                        "missing in_proj_qkvz"
                    else if (g.in_proj_ab_t == null)
                        "missing in_proj_ab_t"
                    else if (g.a_log_bf16 == null)
                        "missing a_log_bf16"
                    else if (!isHintTrunkLinear(g.out_proj))
                        "out_proj is not a served HINT trunk projection"
                    else
                        "out_proj shape unsupported by unified GDN verify";
                    return .{ .unsupported = .{ .kind = .layer_gdn_not_verify_ready, .layer = li_u32, .detail = detail } };
                }
            },
            .full => |f| {
                if (!layerSupportsVerifyFullAttn(active_route, cfg, &f)) {
                    const detail: []const u8 = if (f.joined_qkvi == null)
                        "missing joined_qkvi"
                    else
                        "o_proj is not a served HINT trunk projection";
                    return .{ .unsupported = .{ .kind = .layer_full_attn_not_verify_ready, .layer = li_u32, .detail = detail } };
                }
            },
        }
    }
    return .ready;
}

pub const FallbackDebugMode = fallback_guard.FallbackDebugMode;
pub const FallbackSite = fallback_guard.FallbackSite;
pub const ScopedFallbackDebugMode = fallback_guard.ScopedFallbackDebugMode;
pub const fallbackDebugMode = fallback_guard.fallbackDebugMode;
pub const pushScopedFallbackDebugMode = fallback_guard.pushScopedFallbackDebugMode;
pub const setFallbackDebugModeForTest = fallback_guard.setFallbackDebugModeForTest;
pub const guardSlowFallback = fallback_guard.guardSlowFallback;
pub const guardSlowFallbackRaw = fallback_guard.guardSlowFallbackRaw;

/// Where a prompt step also writes the state of the slot after its first `row` rows (#80). The step itself
/// computes the same bits with and without a tap.
pub const StateTap = struct {
    /// 0: the state before the step. Else a row that `canTapInside` allows.
    row: u32,
    /// In the dtype of the slot.
    gdn: []const qs.Tensor,
    gdn_conv: []const qs.Tensor,
    ple_conv: ?qs.Tensor,
    mtp_last_stream: ?qs.Tensor,
    mtp_tail: ?qs.Tensor,
    /// The step sets it if the MTP drafter sees these rows and `row` is not 0.
    mtp_cursor: ?spec_decode.MtpCursorState = null,

    pub const BLOCK: u32 = turbonax_gdn.wy_prep.MIN_SEQ_LEN;
};

/// Whether a prompt step of `rows` rows from `kv_pos` on can write the state after its first `row` rows: both
/// parts are whole GDN blocks of the fast prompt path, and no attention block of the index is open there.
pub fn canTapInside(weights: *const model_weights.LoadedQwen4Weights, cfg: config.Config, kv_pos: u32, rows: u32, row: u32) bool {
    if (row % StateTap.BLOCK != 0 or row < StateTap.BLOCK or rows < row + StateTap.BLOCK) return false;
    if ((kv_pos + row) % @max(cfg.qsa.compress_ratio, 1) != 0) return false;
    if (weights.gdn_q_scale_bf16 == null or weights.gdn_k_scale_bf16 == null) return false;
    for (weights.layers) |lw| switch (lw.attn) {
        .linear => |g| {
            const joined = g.in_proj_qkvz orelse return false;
            if (g.in_proj_ab == null or linearOutDim(joined) != 12288 or linearOutDim(g.in_proj_a) != turbonax_gdn.wy_prep.SUPPORTED_HV) return false;
        },
        .full => {},
    };
    return true;
}

pub const QsaPoolBinding = struct {
    /// Stable per-`PoolBlock` identity (`@intFromPtr(kv_k_pools.ptr)`).
    block_id: usize,
    /// Slice index `0..places_cap-1` inside the pool block's `[P, ...]` tensors.
    place: u32,
    kv_k_pools: []const qs.Tensor,
    kv_v_pools: []const qs.Tensor,
    qsa_k_pools: []const qs.Tensor,
    qsa_k_raw_tails: []const qs.Tensor,
};

pub const GdnPoolBinding = struct {
    /// Stable per-`PoolBlock` identity (`@intFromPtr(gdn_state_pools.ptr)`).
    block_id: usize,
    /// Slice index `0..places_cap-1` inside the pool block's `[P, ...]` tensors.
    place: u32,
    state_pools: []const qs.Tensor,
    conv_pools: []const qs.Tensor,
    state_alt_pools: []const qs.Tensor,
    conv_alt_pools: []const qs.Tensor,
};

/// Rows that one request can have in a GDN check for many requests.
pub const GDN_ROUND_ROWS: u32 = 4;

comptime {
    std.debug.assert(GDN_ROUND_ROWS == step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS);
}

/// The work buffers of the GDN check for many requests (turbonax `LazyVerifyPoolRot`), for all places of one pool.
///
/// Such a check first brings the state of every request forward by the rows that the last round accepted, and then
/// checks the new rows without storing their state. So between two rounds the state of a request is behind by
/// `acc[place]` rows, and its conv history is in the bank that the next check reads, not in `gdn_conv_states`.
pub const GdnRounds = struct {
    /// `[layers, layer_places * ...]`.
    const Bank = struct { pk: qs.Tensor, pv: qs.Tensor, pg: qs.Tensor, conv_in: qs.Tensor };

    places: i32,
    /// Backing place stride between adjacent layers in `banks[*]` (`== places` for full rounds,
    /// or the parent `GroupCaptures` count for a `prefixView` / `singleView`).
    layer_places: i32,
    /// Starting place offset inside each layer (`0` for full or `prefixView`, `idx` for `singleView`).
    place_offset: i32 = 0,
    banks: [2]Bank,
    /// `[places]` i32, written by the host between two steps.
    acc: qs.Tensor,
    /// `[places, GDN_ROUND_ROWS]` i32. The kernel binds it, but does not read it: all drafts are chains.
    path: qs.Tensor,

    pub fn init(sink: anytype, layers: usize, places: u32) !GdnRounds {
        const l: i32 = @intCast(layers);
        const p: i32 = @intCast(places);
        const rows: i32 = GDN_ROUND_ROWS;
        var out: GdnRounds = undefined;
        out.places = p;
        out.layer_places = p;
        out.place_offset = 0;
        for (&out.banks) |*bank| {
            bank.pk = try sink.allocTensor(&.{ l, p * rows * 16 * 128 }, .bfloat16);
            bank.pv = try sink.allocTensor(&.{ l, p * rows * 32 * 128 }, .bfloat16);
            bank.pg = try sink.allocTensor(&.{ l, p * rows * 32 * 2 }, .float32);
            bank.conv_in = try sink.allocTensor(&.{ l, p * (3 + rows) * 8192 }, .bfloat16);
        }
        out.acc = try sink.allocTensor(&.{p}, .int32);
        out.path = try sink.allocTensor(&.{ p, rows }, .int32);
        return out;
    }

    /// Zero-copy prefix view over places `0..k-1` so pooled slots in a `PoolBlock` whose
    /// `place_idx < k` share one launch per layer with matching `state_in[0..k]` shape.
    pub fn prefixView(self: GdnRounds, k: u32) qs.Error!GdnRounds {
        if (k == 0 or self.place_offset != 0 or @as(i32, @intCast(k)) > self.layer_places) return error.InvalidShape;
        const ki: i32 = @intCast(k);
        return .{
            .places = ki,
            .layer_places = self.layer_places,
            .place_offset = 0,
            .banks = self.banks,
            .acc = try viewAs(self.acc, &.{ki}, .int32),
            .path = try viewAs(self.path, &.{ ki, GDN_ROUND_ROWS }, .int32),
        };
    }

    /// Zero-copy 1-place view at index `idx` for non-pooled (Block 0) or overflow slots.
    pub fn singleView(self: GdnRounds, idx: u32) qs.Error!GdnRounds {
        if (self.place_offset != 0 or @as(i32, @intCast(idx)) >= self.layer_places) return error.InvalidShape;
        const i_u: usize = idx;
        return .{
            .places = 1,
            .layer_places = self.layer_places,
            .place_offset = @intCast(idx),
            .banks = self.banks,
            .acc = try viewAs(try self.acc.advanceBytes(i_u * 4), &.{1}, .int32),
            .path = try viewAs(try self.path.advanceBytes(i_u * GDN_ROUND_ROWS * 4), &.{ 1, GDN_ROUND_ROWS }, .int32),
        };
    }

    fn layer(self: *const GdnRounds, bank: u1, gdn_idx: usize) qs.Error!Bank {
        const b = &self.banks[bank];
        if (gdn_idx >= @as(usize, @intCast(b.pk.shape[0]))) return error.InvalidShape;
        const rows: i32 = GDN_ROUND_ROWS;
        const rows_u: usize = GDN_ROUND_ROWS;
        const base_place: usize = gdn_idx * @as(usize, @intCast(self.layer_places)) + @as(usize, @intCast(self.place_offset));
        return .{
            .pk = try viewAs(try b.pk.advanceBytes(base_place * rows_u * 16 * 128 * 2), &.{ self.places, rows, 16, 128 }, .bfloat16),
            .pv = try viewAs(try b.pv.advanceBytes(base_place * rows_u * 32 * 128 * 2), &.{ self.places, rows, 32, 128 }, .bfloat16),
            .pg = try viewAs(try b.pg.advanceBytes(base_place * rows_u * 32 * 2 * 4), &.{ self.places, rows, 32, 2 }, .float32),
            .conv_in = try viewAs(try b.conv_in.advanceBytes(base_place * (3 + rows_u) * 8192 * 2), &.{ self.places, 3 + rows, 8192 }, .bfloat16),
        };
    }
};

/// The part of a request in the GDN rounds of its pool.
pub const GdnRoundPlace = struct {
    rounds: GdnRounds,
    /// Identity of the pool.
    block: usize,
    place: u32,
    /// The states and conv states of all places, by side (`gdn_buf_idx`) and layer. Null for a request outside the pool
    /// blocks, which is a pool with one place.
    pools: ?struct { states: [2][]const qs.Tensor, convs: [2][]const qs.Tensor } = null,
    /// The bank that the next check reads.
    bank: u1 = 0,
    entered: bool = false,

    /// Rows that the next check, or the replay, still has to bring into the state.
    pub fn owe(self: *const GdnRoundPlace, rows: u32) void {
        self.rounds.acc.hostSlice(i32).?[self.place] = @intCast(rows);
    }

    /// After a check, when the GPU has finished: the next one reads what this one wrote. Until a commit says otherwise,
    /// nothing of it is accepted.
    pub fn checked(self: *GdnRoundPlace) void {
        self.bank ^= 1;
        self.owe(0);
    }

    pub fn reset(self: *GdnRoundPlace) void {
        self.entered = false;
        self.owe(0);
    }
};

/// Lets a request take part in GDN checks for many requests. Only between two steps, and on the host. Until
/// `encodeGdnRoundsReplay` and `GdnRoundPlace.reset`, every other step refuses the request.
pub fn enterGdnRounds(sl: *SlotDataflowState) qs.Error!void {
    const r = if (sl.gdn_round) |*r| r else return error.InvalidShape;
    if (r.entered) return;
    const n: usize = 3 * 8192;
    for (0..sl.gdn_states.len) |gi| {
        const conv = if (sl.gdnBufIdx(gi) == 1) sl.gdn_conv_states_alt.?[gi] else sl.gdn_conv_states[gi];
        const bank = try r.rounds.layer(r.bank, gi);
        const at = @as(usize, r.place) * (3 + GDN_ROUND_ROWS) * 8192;
        @memcpy(bank.conv_in.hostSlice(u16).?[at..][0..n], conv.hostSlice(u16).?[0..n]);
    }
    r.owe(0);
    r.entered = true;
}

/// Requests of one layer that fit into one launch: they have the same pool, side and bank.
const GdnLaunch = struct {
    state: qs.Tensor,
    conv: qs.Tensor,
    round: *const GdnRoundPlace,
    requests: []const turbonax_gdn.request_table.Request = &.{},

    /// The launch that starts with request `i`, or null if an earlier request has it. `group` has the rows of each
    /// request in the packed tensors. `buf` holds the requests of the launch until the next one.
    fn startingAt(slots: []const *SlotDataflowState, i: usize, gdn_idx: usize, group: *const GroupRows, buf: []turbonax_gdn.request_table.Request) qs.Error!?GdnLaunch {
        const own = &slots[i].gdn_round.?;
        const side = slots[i].gdnBufIdx(gdn_idx);
        const Same = struct {
            fn as(sl: *const SlotDataflowState, r: *const GdnRoundPlace, s: u1, gi: usize) bool {
                const o = &sl.gdn_round.?;
                return o.block == r.block and o.bank == r.bank and sl.gdnBufIdx(gi) == s;
            }
        };
        for (slots[0..i]) |sl| if (Same.as(sl, own, side, gdn_idx)) return null;
        const sl = slots[i];
        var out: GdnLaunch = if (own.pools) |p| blk_p: {
            const st = p.states[side][gdn_idx];
            const cv = p.convs[side][gdn_idx];
            break :blk_p .{
                .state = try viewAs(st, &.{ own.rounds.places, st.shape[1], st.shape[2], st.shape[3] }, st.dtype),
                .conv = try viewAs(cv, &.{ own.rounds.places, cv.shape[1], cv.shape[2] }, cv.dtype),
                .round = own,
            };
        } else .{
            .state = if (side == 1) sl.gdn_states_alt.?[gdn_idx].raw else sl.gdn_states[gdn_idx].raw,
            .conv = try viewAs(if (side == 1) sl.gdn_conv_states_alt.?[gdn_idx] else sl.gdn_conv_states[gdn_idx], &.{ 1, 3, 8192 }, .bfloat16),
            .round = own,
        };
        var n: usize = 0;
        for (slots[i..], i..) |other, oi| {
            if (!Same.as(other, own, side, gdn_idx)) continue;
            buf[n] = .{ .place = other.gdn_round.?.place, .row0 = group.first[oi], .rows = group.rows[oi], .pos = other.kv_pos };
            n += 1;
        }
        out.requests = buf[0..n];
        return out;
    }
};

pub fn inGdnRounds(sl: *const SlotDataflowState) bool {
    return if (sl.gdn_round) |*r| r.entered else false;
}

/// Brings the states and conv states of requests in the GDN rounds up to date, in place, so that they can leave. The
/// caller calls `GdnRoundPlace.reset` when the GPU has finished. `work` is an arena.
pub fn encodeGdnRoundsReplay(dev: qs.Device, pcache: fc_dispatch.FcCache, enc: *qs.Encoder, scratch: *qs.Arena, work: std.mem.Allocator, slots: []const *SlotDataflowState) DataflowError!void {
    if (slots.len == 0 or slots.len > step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS) return error.InvalidShape;
    const requests = try work.alloc(turbonax_gdn.request_table.Request, slots.len);
    const first = try work.alloc(u32, slots.len);
    const rows = try work.alloc(u32, slots.len);
    for (slots, first, rows, 0..) |sl, *at, *n, i| {
        if (!inGdnRounds(sl)) return error.InvalidShape;
        at.* = @intCast(i * GDN_ROUND_ROWS);
        n.* = GDN_ROUND_ROWS;
    }
    const group: GroupRows = .{ .first = first, .rows = rows, .total = @intCast(slots.len * GDN_ROUND_ROWS) };
    const path = try scratch.allocTensor(&.{@intCast(slots.len * GDN_ROUND_ROWS)}, .int32);
    @memset(path.hostSlice(i32).?, 0);
    for (0..slots[0].gdn_states.len) |gi| {
        for (0..slots.len) |i| {
            const launch = try GdnLaunch.startingAt(slots, i, gi, &group, requests) orelse continue;
            const n: i32 = @intCast(launch.requests.len);
            const acc = try scratch.allocTensor(&.{n}, .int32);
            const owed = launch.round.rounds.acc.hostSlice(i32).?;
            for (acc.hostSlice(i32).?[0..launch.requests.len], launch.requests) |*a, r| a.* = owed[r.place];
            const bank = try launch.round.rounds.layer(launch.round.bank, gi);
            try fc_dispatch.encodeGdnDecodeReplayPool(dev, pcache, enc, .{
                .state_in = launch.state,
                .pk = bank.pk,
                .pv = bank.pv,
                .pg = bank.pg,
                .conv_in = bank.conv_in,
                .req_table = try scratch.allocTensor(&.{ n, 4 }, .uint32),
                .acc_lens = acc,
                .path = path,
                .state_out = launch.state,
                .conv_out = launch.conv,
                .requests = launch.requests,
                .linear_path = true,
            });
        }
    }
}

pub const SlotDataflowState = struct {
    pub const MAX_GDN_LAYERS: usize = route_types.MAX_GDN_LAYERS;

    /// Persistent GDN recurrent state per GDN layer (`[1, hv, dv, dk]`, `bf16` on served HINT8 or `f32`).
    gdn_states: []quickweights.GdnStateDvDk,
    /// Persistent GDN causal conv1d state per GDN layer (`[conv_k - 1, qkv_dim] bf16`).
    gdn_conv_states: []qs.Tensor,
    /// Optional ping-pong alternate GDN recurrent & conv states (zero-copy double buffering).
    gdn_states_alt: ?[]quickweights.GdnStateDvDk = null,
    gdn_conv_states_alt: ?[]qs.Tensor = null,
    /// Active ping-pong buffer index per GDN layer (`0` = primary, `1` = alt); flips per layer
    /// only after GPU commit succeeds so mixed packs with heterogeneous GDN paths stay coherent.
    gdn_buf_idx: [MAX_GDN_LAYERS]u1 = @splat(0),
    /// Persistent Full-Attention KV caches per full-attention layer (`[1, hkv, cap, head_dim] bf16`).
    kv_k_caches: []qs.Tensor,
    kv_v_caches: []qs.Tensor,
    /// Persistent QSA pooled-K buffers per full-attention layer (`[nb_cap, idx_dim] bf16`).
    qsa_k_pools: []qs.Tensor,
    /// Optional persistent INT8-quantized QSA pooled-K buffers per full-attention layer (`[nb_cap, idx_dim] i8`).
    /// Eliminates O(N_chunks^2) re-quantization across multi-chunk prefill (`qwen4#71`).
    qsa_k_pool_q: []qs.Tensor = &.{},
    /// Optional persistent F32 scales for `qsa_k_pool_q` per full-attention layer (`[nb_cap] f32`).
    qsa_k_pool_s: []qs.Tensor = &.{},
    /// Number of leading blocks in `qsa_k_pool_{q,s}` already quantized per full-attention layer.
    qsa_k_pool_q_len: []u32 = &.{},
    /// Persistent QSA raw (pre-norm, pre-RoPE) unpooled tail keys per full-attention layer (`[ratio, idx_dim] bf16`).
    qsa_k_raw_tails: []qs.Tensor = &.{},
    /// Number of valid unpooled tail rows (`0..ratio-1`) per full-attention layer.
    qsa_k_tail_lens: []u32 = &.{},
    /// Number of pooled blocks committed in `qsa_k_pools` per full-attention layer.
    qsa_nb_cached: []u32 = &.{},
    /// Persistent PLE dilated depthwise Conv1D rolling state (`[1, (k_size - 1) * dilation, hc * h] bf16`).
    ple_conv_state: ?qs.Tensor = null,
    /// Optional ping-pong alternate PLE conv state (zero-copy double buffering, eliminates
    /// per-token 144 KiB `copyStrided` + barrier on warm decode across oQ4e, HINT8, and HINT4L).
    ple_conv_state_alt: ?qs.Tensor = null,
    /// Active PLE conv ping-pong buffer index (`0` = primary `ple_conv_state`, `1` = `ple_conv_state_alt`).
    ple_conv_buf_idx: u1 = 0,
    /// Whether `ple_conv_state` contains valid state from a prior step.
    ple_conv_valid: bool = false,
    /// Sliding prior token history for PLE n-gram hashing (`ngram_size - 1` tokens, oldest -> newest).
    ple_prev_toks: [8]u32 = @splat(0),
    /// Whether `ple_prev_toks` has been initialized by a prior step.
    ple_prev_valid: bool = false,
    /// Current KV sequence length (next write offset) for this slot.
    kv_pos: u32 = 0,
    /// True once at least one forward step has dirtied recurrent GDN/conv/PLE state on this slot.
    dirty: bool = false,
    /// Host-visible F32 logits view buffer `[max_step_tokens, vocab_size] f32`.
    logits_f32: qs.Tensor,
    /// Optional read-only speculative verify capture (`2..8` rows, drafter-agnostic).
    verify_capture: ?spec_decode.VerifyCaptureState = null,
    /// Optional per-slot in-checkpoint MTP drafter state (live KV/QSA/last_stream + draft overlay).
    mtp: ?spec_decode.MtpSlotState = null,
    /// Optional active DFlash2 target-layer trunk feature tap specification (prefill or read-only verify).
    /// When non-null, `encodeForwardStepIntoEncoder` copies/reduces the last `min(M, max_rows)` rows
    /// at every matched target layer (`tid + layer_shift`) concurrently with Attention/GDN (zero extra barriers).
    dflash2_tap: ?spec_decode.DFlash2TapSpec = null,
    /// Number of tail rows captured into `dflash2_tap.out_taps` by the most recent forward step.
    dflash2_tap_captured_rows: u32 = 0,
    /// Set only for the prompt step that writes the copy for the next turn.
    state_tap: ?StateTap = null,
    /// Per-request gate: false on non-speculative requests (`no_drafts`, `temperature > 0`,
    /// `logprobs > 0`) or overwritten leading prefill chunks so DFlash2 incurs zero tap/append work.
    dflash2_tap_enabled: bool = true,
    /// Per-request gate: false on non-speculative requests so `encodeObserveTrunk` adds zero
    /// overhead when drafting cannot run.
    mtp_observe_enabled: bool = true,
    /// Optional per-slot host-visible buffers for 1-token-ahead plain greedy decode (`qwen4#3`).
    plain_pipe: ?PlainPipeBuffers = null,
    /// Optional per-slot double-buffered GPU tensors for sparse oQ4e lazy MTP pre-draft.
    mtp_lazy: ?spec_decode.MtpLazyBuffers = null,
    /// True after a speculative plain-greedy `t+1` step was drained and discarded on this slot;
    /// fails closed on any further decode/verify/noop-rewind until `resetSlotState` clears it.
    plain_pipe_discarded: bool = false,
    /// GPU core count used by `OpenPlan` when sizing `scratch_arena` (single owner between plan and step).
    planned_gpu_cores: ?u32 = null,
    /// Optional pool-block backing tensors for places inside an extra `PoolBlock` (`k >= 1`),
    /// enabling single-launch many-requests QSA commit/score/select (`turbonax#368`, `#372`).
    qsa_pool: ?QsaPoolBinding = null,
    /// Optional pool-block backing tensors for places inside an extra `PoolBlock` (`k >= 1`),
    /// enabling single-launch pooled plain GDN decode (`turbonax#375`).
    gdn_pool: ?GdnPoolBinding = null,
    /// Null without drafts for groups.
    gdn_round: ?GdnRoundPlace = null,

    pub fn gdnBufIdx(self: *const SlotDataflowState, gdn_layer_idx: usize) u1 {
        return if (gdn_layer_idx < self.gdn_buf_idx.len) self.gdn_buf_idx[gdn_layer_idx] else 0;
    }

    /// Returns the currently active persistent PLE conv state buffer (`0` = primary, `1` = alt).
    pub fn activePleConvState(self: *const SlotDataflowState) ?qs.Tensor {
        if (self.ple_conv_buf_idx == 1) {
            if (self.ple_conv_state_alt) |alt| return alt;
        }
        return self.ple_conv_state;
    }

    /// Returns the inactive ping-pong PLE conv state buffer for zero-copy double buffering, or
    /// `null` when `ple_conv_state_alt` is absent (e.g. standalone unit tests).
    pub fn nextPleConvState(self: *const SlotDataflowState) ?qs.Tensor {
        if (self.ple_conv_state_alt) |alt| {
            return if (self.ple_conv_buf_idx == 0) alt else self.ple_conv_state;
        }
        return null;
    }

    /// Single-owner per-layer ping-pong buffer flip called after GPU commit succeeds.
    /// Only GDN layers with `gdn_wrote_alt[gi] == true` toggle their active buffer index;
    /// layers updated in place retain their current buffer index.
    pub fn applyGdnPingPongFlip(self: *SlotDataflowState, gdn_wrote_alt: []const bool) void {
        const n = @min(gdn_wrote_alt.len, self.gdn_buf_idx.len);
        for (0..n) |gi| {
            if (gdn_wrote_alt[gi]) self.gdn_buf_idx[gi] ^= 1;
        }
    }

    /// Required per-layer QSA cursor payload for `applyQsaCursors` (no field defaults, so
    /// adding a new QSA cursor forces every writeback site to handle it explicitly).
    pub const QsaCursorWrite = struct {
        /// New committed BF16 QSA block counts per full-attention layer.
        nb_cached: []const u32,
        /// New partial tail lengths (`0..ratio-1`) per full-attention layer.
        tail_lens: []const u32,
        /// New quantized INT8 pool lengths per full-attention layer, or `null` when the
        /// committed path only appended BF16 pool blocks (e.g. speculative commit, where any
        /// gap `q_len < nb_cached` is quantized once on the next NAX sparse prefill; `q_len`
        /// is still clamped to `<= nb_cached` on rewind or truncation).
        pool_q_len: ?[]const u32,
    };

    /// Single-owner writeback for all per-layer QSA cursors (`qsa_nb_cached`, `qsa_k_tail_lens`,
    /// `qsa_k_pool_q_len`). Unconditionally clamps `qsa_k_pool_q_len[fi] <= qsa_nb_cached[fi]`.
    pub fn applyQsaCursors(self: *SlotDataflowState, upd: QsaCursorWrite) void {
        const n = @min(upd.nb_cached.len, upd.tail_lens.len);
        for (0..n) |fi| {
            const nb = upd.nb_cached[fi];
            if (fi < self.qsa_nb_cached.len) self.qsa_nb_cached[fi] = nb;
            if (fi < self.qsa_k_tail_lens.len) self.qsa_k_tail_lens[fi] = upd.tail_lens[fi];
            if (fi < self.qsa_k_pool_q_len.len) {
                const raw_q: u32 = if (upd.pool_q_len) |ql|
                    (if (fi < ql.len) ql[fi] else 0)
                else
                    self.qsa_k_pool_q_len[fi];
                self.qsa_k_pool_q_len[fi] = @min(raw_q, nb);
            }
        }
    }

    /// Single-owner reset for all per-layer QSA cursors (`qsa_nb_cached`, `qsa_k_tail_lens`,
    /// `qsa_k_pool_q_len`) when clearing or recycling a slot.
    pub fn resetQsaCursors(self: *SlotDataflowState) void {
        @memset(self.qsa_nb_cached, 0);
        @memset(self.qsa_k_tail_lens, 0);
        @memset(self.qsa_k_pool_q_len, 0);
    }

    pub const StepCursorUpdate = struct {
        next_kv_pos: u32,
        gdn_wrote_alt: []const bool,
        qsa: QsaCursorWrite,
        ple_conv_updated: bool,
        ple_conv_wrote_alt: bool = false,
        ple_prev_toks: ?[8]u32 = null,
    };

    /// Single owner for advancing persistent slot cursors (`kv_pos`, GDN ping-pong flip, QSA
    /// `nb_cached`/`tail_lens`/`pool_q_len`, `ple_conv_valid`, `ple_conv_buf_idx`, `ple_prev_toks`).
    /// Shared by `applyForwardStepMeta`, `finalizeCommitSlotCursors`, `#237`'s `preview_sl`, and
    /// plain-greedy 1-token-ahead `submitPlainGreedyNext`/`finishPlainGreedyStep` (R1).
    pub fn applyStepCursors(self: *SlotDataflowState, upd: StepCursorUpdate) void {
        self.kv_pos = upd.next_kv_pos;
        self.applyGdnPingPongFlip(upd.gdn_wrote_alt);
        self.applyQsaCursors(upd.qsa);
        if (upd.ple_conv_wrote_alt) self.ple_conv_buf_idx ^= 1;
        if (upd.ple_conv_updated) self.ple_conv_valid = true;
        if (upd.ple_prev_toks) |toks| {
            self.ple_prev_toks = toks;
            self.ple_prev_valid = true;
        }
    }

    /// Single-owner post-step cursor advancement for committed forward steps (`.prefill`,
    /// `.decode_batch`). Delegates core cursor writes to `applyStepCursors`.
    pub fn applyForwardStepMeta(self: *SlotDataflowState, meta: *const EncodedForwardMeta, m_u32: u32) void {
        self.applyStepCursors(.{
            .next_kv_pos = self.kv_pos + m_u32,
            .gdn_wrote_alt = meta.gdnWroteAltSlice(),
            .qsa = .{
                .nb_cached = meta.pending_qsa_nb[0..meta.full_idx],
                .tail_lens = meta.pending_qsa_rem[0..meta.full_idx],
                .pool_q_len = meta.pending_qsa_q_len[0..meta.full_idx],
            },
            .ple_conv_updated = meta.ple_conv_updated,
            .ple_conv_wrote_alt = meta.ple_conv_wrote_alt,
            .ple_prev_toks = if (meta.ple_prev_updated) meta.ple_next_prev_toks else null,
        });
        if (meta.pending_mtp_cursor) |mc| {
            if (self.mtp) |*m_st| {
                m_st.applyCursorState(mc);
                m_st.recordChainedScratchHighWater(meta.mtp_chained_used);
            }
        }
    }
};

/// Per-slot host-visible buffers for 1-token-ahead plain greedy decode (`qwen4#3`).
/// Immutable `M = 1` constant tensors live outside `scratch_arena` so encoding step `t + 1`
/// performs ZERO `hostSlice` writes into `scratch_arena` while step `t` executes on GPU.
/// `[2]` ping-pong tensors keep step `t` and step `t + 1` disjoint on all host-visible I/O.
pub const PlainPipeBuffers = struct {
    ones_lr: qs.Tensor,
    two_s: qs.Tensor,
    qsa_pos_i32: qs.Tensor,
    attn_rope_probe: qs.Tensor,
    moe_id_toks: qs.Tensor,
    ple_params: ?qs.Tensor = null,
    ple_params_ready: bool = false,
    tok_id: [2]qs.Tensor,
    tok_val: [2]qs.Tensor,
    nonfinite: [2]qs.Tensor,
    ple_prev_hist: [2]qs.Tensor,
};

/// Records that GDN layer `gdn_layer_idx` wrote its next state into the ping-pong alternate buffer.
pub fn markGdnWroteAlt(gdn_wrote_alt: *[SlotDataflowState.MAX_GDN_LAYERS]bool, gdn_layer_idx: usize) void {
    if (gdn_layer_idx < gdn_wrote_alt.len) {
        gdn_wrote_alt[gdn_layer_idx] = true;
    }
}

fn encodeHcGroupNorm(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_3d: qs.Tensor,
    norm_w: qs.Tensor,
    eps: f32,
    unit_3d: qs.Tensor,
    out_3d: qs.Tensor,
) DataflowError!void {
    const m = x_3d.shape[0];
    const hc_cnt = x_3d.shape[1];
    const h_dim = x_3d.shape[2];
    const x_2d = try viewAs(x_3d, &.{ m * hc_cnt, h_dim }, .bfloat16);
    const u_2d = try viewAs(unit_3d, &.{ m * hc_cnt, h_dim }, .bfloat16);
    try qs_ops.ops.rmsNorm(dev, cache, enc, x_2d, null, u_2d, eps, .mlx);
    enc.memoryBarrierBuffers();
    const nw_3d = try viewAs(norm_w, &.{ 1, hc_cnt, h_dim }, .bfloat16);
    try qs_ops.ops.elemwiseBroadcast(dev, cache, enc, unit_3d, nw_3d, out_3d, .mul);
    enc.memoryBarrierBuffers();
}

/// Contiguous view of the start of `t`. Refuses a view that is larger than `t`: a kernel would read
/// the tensors after it.
pub fn viewAs(t: qs.Tensor, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), dims, dtype);
    if (v.nbytes() > t.nbytes()) return error.InvalidShape;
    v.owner = t.owner;
    return v;
}

test "forward_dataflow: viewAs refuses a view larger than its source (#170)" {
    var storage: [8]u16 = @splat(0);
    const t = try qs.Tensor.initContiguous(null, 0, @ptrCast(&storage), &.{8}, .bfloat16);
    try std.testing.expectEqual(@as(i32, 4), (try viewAs(t, &.{ 2, 4 }, .bfloat16)).shape[1]);
    try std.testing.expectError(error.InvalidShape, viewAs(t, &.{ 1, 4, 8 }, .bfloat16));
    try std.testing.expectError(error.InvalidShape, viewAs(t, &.{8}, .float32));
}

/// Zero-copy strided transpose view `[M, H, D]` -> `[1, H, M, D]`.
fn viewBhsdFromMhd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var v = t;
    v.ndim = 4;
    v.shape = .{ 1, h, m, d, 0, 0, 0, 0 };
    v.strides = .{ @as(i64, m) * @as(i64, h) * @as(i64, d), @as(i64, d), @as(i64, h) * @as(i64, d), 1, 0, 0, 0, 0 };
    return v;
}

/// Zero-copy strided transpose view `[1, H, M, D]` -> `[M, H, D]`.
fn viewMhdFromBhsd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var v = t;
    v.ndim = 3;
    v.shape = .{ m, h, d, 0, 0, 0, 0, 0 };
    v.strides = .{ @as(i64, d), @as(i64, m) * @as(i64, d), 1, 0, 0, 0, 0, 0 };
    return v;
}

fn sliceKvActive(kv: qs.Tensor, total_kv: i32) qs.Tensor {
    var v = kv;
    v.shape[2] = total_kv;
    return v;
}

fn flatten3dTo2d(t: qs.Tensor) qs.Error!qs.Tensor {
    if (t.ndim == 2) return t;
    if (t.ndim != 3) return error.InvalidShape;
    const d0 = std.math.mul(i32, t.shape[0], t.shape[1]) catch return error.InvalidShape;
    return viewAs(t, &.{ d0, t.shape[2] }, t.dtype);
}

fn flattenScales3dTo2d(t: qs.Tensor) qs.Error!qs.Tensor {
    if (t.ndim == 2) return t;
    if (t.ndim != 3) return error.InvalidShape;
    const d0 = t.shape[1];
    const d1 = std.math.mul(i32, t.shape[0], t.shape[2]) catch return error.InvalidShape;
    return viewAs(t, &.{ d0, d1 }, t.dtype);
}

fn linearOutDim(lin: model_weights.LinearTensor) i32 {
    return switch (lin) {
        .bf16 => |w| w.shape[0],
        inline .hint8, .hint_v2 => |h| h.w_q.shape[0],
        .q4_g64 => |q4| q4.w_q.shape[0],
        .affine => |af| af.w_q.shape[0],
    };
}

fn linearInDim(lin: model_weights.LinearTensor) i32 {
    return switch (lin) {
        .bf16 => |w| w.shape[1],
        .hint8 => |h8| h8.w_q.shape[1],
        .hint_v2 => |h| h.w_s.shape[0] * 256,
        .q4_g64 => |q4| q4.w_q.shape[1] * 8,
        .affine => |af| af.scales.shape[1] * @as(i32, af.group_size),
    };
}

pub const HcScratch = struct {
    n4_unit: ?qs.Tensor = null, // [M, HC, H] bf16 (legacy fallback)
    n4: ?qs.Tensor = null, // [M or M_dec, HC, H] bf16 (decode L1/L2 or legacy fallback)
    down: ?qs.Tensor = null, // [M, lowrank] bf16 (legacy fallback)
    act: ?qs.Tensor = null, // [M, lowrank] bf16 (legacy fallback)
    ones_lr: ?qs.Tensor = null, // [M, lowrank] bf16 (pre-filled 1.0, legacy fallback)
    up: ?qs.Tensor = null, // [M, HC*H] bf16 (legacy fallback)
    mix: ?qs.Tensor = null, // [M, HC, H] bf16 (legacy fallback)
    prod: ?qs.Tensor = null, // [M, HC, H] bf16 (legacy fallback)
    raw_inj: ?qs.Tensor = null, // [M, HC] bf16 (legacy fallback)
    sig_inj: ?qs.Tensor = null, // [M, HC] bf16 (legacy fallback)
    two_s: ?qs.Tensor = null, // [1] bf16 (pre-filled 2.0, legacy fallback)
    add4: ?qs.Tensor = null, // [M, HC, H] bf16 (legacy fallback)
    lin_scratch_kh: linear_dispatch.LinearScratch = .{},
    lin_scratch_lr: linear_dispatch.LinearScratch = .{},
    // Composable `turbonax_hc` fused scratch (non-null on HINT8 HC=4, H=2048, LR=256).
    down_part_f32: ?qs.Tensor = null, // [M_dec, 4, 256] f32
    inj_part_f32: ?qs.Tensor = null, // [M_dec, 4, 4] f32
    affine_parts_f32: ?qs.Tensor = null, // [M_dec, 4, 260] f32 (affine Q8-G64 decode L1/L2)
    sigtab_bf16: ?qs.Tensor = null, // [65536] bf16 (affine Q8-G64 prefill Norm+UpMix)
    inv_rms_f32: ?qs.Tensor = null, // [M, 4] f32 (prefill)
    down_part_f16: ?qs.Tensor = null, // [4, M, 256] f16 (prefill)
    inj_part_pf_f32: ?qs.Tensor = null, // [4, M, 4] f32 (prefill)
    act_q_i8: ?qs.Tensor = null, // [M, 256] i8 (prefill)
    act_s_f32: ?qs.Tensor = null, // [M] f32 (prefill)
    /// Only in a step for several requests that runs all rows in one launch (`GroupHcPolicy`). The slots for prompts
    /// above hold the other results of that path.
    group_xq_i8: ?qs.Tensor = null, // [M, 8192] i8
    group_xs_f32: ?qs.Tensor = null, // [32, M] f32
    trunk_hc_down: ?qs.Tensor = null, // [256, 8192] i8 (packed-trunk prefill unpack)
    trunk_hc_up: ?qs.Tensor = null, // [8192, 256] i8 (packed-trunk prefill unpack)
    /// Batched decode steps stay on chunked `HcL1Unified`+`HcL2Unified` through `SERVED_STEP_ROWS` (`128`)
    /// so `GROUP_HC=0` matches solo `M=1` at 0-ULP, while `.prefill` keeps `HC_DEC_MAX_M = 64`.
    is_batched_decode: bool = false,
};

/// Shared weight-block predicate for the affine Q8-G64 fused Hyper-Connection paths
/// (used by both `FastWeightCaps.fromWeights` and `encodeHcReadFused`).
pub fn isAffineQ8HcBlock(hc: model_weights.HcTensorBlock, needs_inject: bool) bool {
    return model_weights.isAffineQ8G64(hc.down) and
        model_weights.isAffineQ8G64(hc.up) and
        linearOutDim(hc.down) == 256 and
        linearInDim(hc.down) == 8192 and
        linearOutDim(hc.up) == 8192 and
        linearInDim(hc.up) == 256 and
        (!needs_inject or (hc.inject != null and
            model_weights.isAffineQ8G64(hc.inject.?) and
            linearOutDim(hc.inject.?) == 4 and
            linearInDim(hc.inject.?) == 8192));
}

/// Validated non-null view of legacy Hyper-Connection fallback scratch slots.
/// Fails closed with `error.VerifyUnsupported` when a fast-path plan disabled legacy HC slots
/// and an encoder fallback attempts to read them.
pub const LegacyHcScratch = struct {
    n4_unit: qs.Tensor,
    n4: qs.Tensor,
    down: qs.Tensor,
    act: qs.Tensor,
    ones_lr: qs.Tensor,
    up: qs.Tensor,
    mix: qs.Tensor,
    prod: qs.Tensor,
    raw_inj: qs.Tensor,
    sig_inj: qs.Tensor,
    two_s: qs.Tensor,

    pub fn from(sc: HcScratch) DataflowError!LegacyHcScratch {
        return .{
            .n4_unit = sc.n4_unit orelse return error.VerifyUnsupported,
            .n4 = sc.n4 orelse return error.VerifyUnsupported,
            .down = sc.down orelse return error.VerifyUnsupported,
            .act = sc.act orelse return error.VerifyUnsupported,
            .ones_lr = sc.ones_lr orelse return error.VerifyUnsupported,
            .up = sc.up orelse return error.VerifyUnsupported,
            .mix = sc.mix orelse return error.VerifyUnsupported,
            .prod = sc.prod orelse return error.VerifyUnsupported,
            .raw_inj = sc.raw_inj orelse return error.VerifyUnsupported,
            .sig_inj = sc.sig_inj orelse return error.VerifyUnsupported,
            .two_s = sc.two_s orelse return error.VerifyUnsupported,
        };
    }
};

/// Exact Qwen4 Hyper-Connection read (`hc.zig:hcRead`, matching `qwen4_math_ref.hcReadRowRef`):
/// `h_stream [M, HC, H]` -> `mixed_out [M, H]` and optional `inj_out [M, HC]`.
/// Assumes `hc.hc_norm` already has `+1.0` applied (when `.delta`) and `hc.down`/`hc.inject`
/// already have `1/HC` scaling applied at load time (`model_weights.loadHcBlock`).
pub fn encodeHcRead(
    dev: qs.Device,
    cache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    h_stream: qs.Tensor,
    hc: model_weights.HcTensorBlock,
    eps: f32,
    mixed_out: qs.Tensor,
    inj_out: ?qs.Tensor,
    sc: HcScratch,
) DataflowError!void {
    const m = h_stream.shape[0];
    const hc_cnt = h_stream.shape[1];
    const h_dim = h_stream.shape[2];
    const kh = hc_cnt * h_dim;
    const leg = try LegacyHcScratch.from(sc);
    const n4_unit = leg.n4_unit;
    const n4 = leg.n4;
    const down = leg.down;
    const act = leg.act;
    const ones_lr = leg.ones_lr;
    const up = leg.up;
    const mix = leg.mix;
    const prod = leg.prod;
    const raw_inj = leg.raw_inj;
    const sig_inj = leg.sig_inj;
    const two_s = leg.two_s;

    // 1. Per-stream RMSNorm (unit weight) then multiply by hc_norm [1, HC, H]
    const h_2d = try viewAs(h_stream, &.{ m * hc_cnt, h_dim }, .bfloat16);
    const n4u_2d = try viewAs(n4_unit, &.{ m * hc_cnt, h_dim }, .bfloat16);
    try qs_ops.ops.rmsNorm(dev, cache.raw, enc, h_2d, null, n4u_2d, eps, .mlx);
    enc.memoryBarrierBuffers();

    const norm_3d = try viewAs(hc.hc_norm, &.{ 1, hc_cnt, h_dim }, .bfloat16);
    try qs_ops.ops.elemwiseBroadcast(dev, cache.raw, enc, n4_unit, norm_3d, n4, .mul);
    enc.memoryBarrierBuffers();

    const n_flat = try viewAs(n4, &.{ m, kh }, .bfloat16);
    var n_cache: linear_dispatch.ActCache = .{};

    // 2. down = silu(n_flat @ W_down^T)
    var lin_kh = sc.lin_scratch_kh;
    lin_kh.trunk_i8 = sc.trunk_hc_down;
    try linear_dispatch.encodeLinear(dev, cache, enc, n_flat, hc.down, down, &n_cache, lin_kh);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.elemwiseBf16(dev, cache.raw, enc, down, ones_lr, act, .silu_mul);
    enc.memoryBarrierBuffers();

    // 3. up = act @ W_up^T -> mix = sigmoid(up) -> mixed = mean(mix * n4, axis=1)
    var act_cache: linear_dispatch.ActCache = .{};
    var lin_lr = sc.lin_scratch_lr;
    lin_lr.trunk_i8 = sc.trunk_hc_up;
    try linear_dispatch.encodeLinear(dev, cache, enc, act, hc.up, up, &act_cache, lin_lr);
    enc.memoryBarrierBuffers();

    const up_3d = try viewAs(up, &.{ m, hc_cnt, h_dim }, .bfloat16);
    try qs_ops.ops.sigmoid(dev, cache.raw, enc, up_3d, mix, .mlx);
    enc.memoryBarrierBuffers();

    try qs_ops.ops.elemwiseBf16(dev, cache.raw, enc, mix, n4, prod, .mul);
    enc.memoryBarrierBuffers();

    try qs_ops.ops.reduceAxis(dev, cache.raw, enc, prod, mixed_out, 1, .mean, .mlx);
    enc.memoryBarrierBuffers();

    // 4. Optional branch inject weight: inj = 2.0 * sigmoid(n_flat @ W_inj^T)
    if (hc.inject) |w_inj| {
        if (inj_out) |io| {
            try linear_dispatch.encodeLinear(dev, cache, enc, n_flat, w_inj, raw_inj, &n_cache, sc.lin_scratch_kh);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.sigmoid(dev, cache.raw, enc, raw_inj, sig_inj, .mlx);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.elemwiseBroadcast(dev, cache.raw, enc, sig_inj, two_s, io, .mul);
            enc.memoryBarrierBuffers();
        }
    }
}

/// Query `qs.mlx_sdpa_stock.plan` for the single-owner full-NAX tile geometry (`bq`, `bk`, `wm`, `wn`)
/// so callers never copy stock's tile/warp table. For masked branching-tree verify (`q_len <= 8`),
/// `plan` would select the vector path, so `min_q_len = 9` queries the full-NAX kernel geometry
/// used by `dispatchFull`. Fails closed with `error.UnsupportedOperation` if `plan` does not return `.full_nax`.
fn planFullNaxSdpa(
    info: qs.DeviceInfo,
    hq: u32,
    hkv: u32,
    q_len: u32,
    k_len: u32,
    hd: u32,
    is_causal: bool,
    has_arr_mask: bool,
) DataflowError!qs_ops.mlx_sdpa_stock.FullNaxParams {
    const plan_res = qs_ops.mlx_sdpa_stock.plan(
        info,
        .{
            .B = 1,
            .H = hq,
            .kvH = hkv,
            .qL = @max(q_len, 9),
            .kL = @max(k_len, 9),
            .D = hd,
            .V_D = hd,
            .dtype = .bfloat16,
        },
        .{
            .is_causal = is_causal,
            .has_arr_mask = has_arr_mask,
            .force_fused = true,
        },
    );
    return switch (plan_res) {
        .full_nax => |fnax| fnax,
        else => error.UnsupportedOperation,
    };
}

/// Exact Qwen4 Hyper-Connection write (`hc.zig:hcWrite`):
/// `h_out[m, s, d] = h_in[m, s, d] + branch_out[m, d] * inj[m, s]`.
pub fn encodeHcWrite(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    h_in: qs.Tensor,
    branch_out: qs.Tensor,
    inj: qs.Tensor,
    h_out: qs.Tensor,
    add4_scratch: qs.Tensor,
) DataflowError!void {
    const m = h_in.shape[0];
    const hc_cnt = h_in.shape[1];
    const h_dim = h_in.shape[2];
    const br_3d = try viewAs(branch_out, &.{ m, 1, h_dim }, .bfloat16);
    const inj_3d = try viewAs(inj, &.{ m, hc_cnt, 1 }, .bfloat16);
    try qs_ops.ops.elemwiseBroadcast(dev, cache, enc, br_3d, inj_3d, add4_scratch, .mul);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.elemwiseBf16(dev, cache, enc, h_in, add4_scratch, h_out, .add);
    enc.memoryBarrierBuffers();
}

pub const DeferredHcWrite = struct {
    prev_out: qs.Tensor,
    prev_inj: qs.Tensor,
    h_next: qs.Tensor,
};

pub const HC_DEC_MAX_M: u32 = 64;

/// Rows of one round of the decode kernels. turbonax cuts a round into pieces of 8 rows and launches them side by
/// side, so the scratch holds every row of the round.
pub const HC_DEC_ROUND_ROWS: u32 = turbonax_hc.hc_unified.MAX_M_ROWS;

/// Transient HINT4L / HINT4v2 gate_up unpack descriptor (`[E, N, K]` int8) co-scheduled with
/// compute-bound prefill GEMMs (`o_proj`, `router|shared_s1`, `shared_down|moe_s1`).
pub const OverlapHint4lUnpack = struct {
    w_pack: qs.Tensor,
    m_scales: qs.Tensor,
    q_out: qs.Tensor,
    format: turbonax_nax_int8.HintPromptFormat = .hint4l,
};

/// Fail-closed check before unpacked Coop Stage-1: if transient HINT4L `gate_up` unpack was
/// required (`!use_inline_h4l_s1` and no cached `gu_w_i8`), both halves must have been unpacked.
pub fn verifyTransientGuUnpacked(
    requires_unpacked_gu: bool,
    half0_unpacked: bool,
    half1_unpacked: bool,
) DataflowError!void {
    if (requires_unpacked_gu and (!half0_unpacked or !half1_unpacked)) {
        return error.TransientExpertsNotUnpacked;
    }
}

fn canSplitHint4lHalf(w_pack: qs.Tensor, m_scales: qs.Tensor) bool {
    return w_pack.ndim == 3 and m_scales.ndim == 3 and w_pack.shape[0] >= 2 and @rem(w_pack.shape[0], 2) == 0;
}

fn tensorsDisjoint(a: qs.Tensor, b: qs.Tensor) bool {
    if (a.mtlBuf() != b.mtlBuf()) return true;
    const a0: u64 = a.byteOffset();
    const a1: u64 = a0 + a.nbytes();
    const b0: u64 = b.byteOffset();
    const b1: u64 = b0 + b.nbytes();
    return a1 <= b0 or b1 <= a0;
}

/// Persistent grid-stride threadgroup cap for co-scheduled prefill HINT4L expert unpack
/// (`cosched40`): bounds concurrent unpack TGs so DRAM unpack overlaps NAX GEMMs
/// (`o_proj`, `router|shared_s1`, `moe_s1`) without starving compute waves (+0 B RAM).
pub const HINT4L_PREFILL_UNPACK_COSCHED_TGS: u32 = 40;

/// Co-scheduled prefill expert-unpack windows inside a transformer layer.
pub const Hint4UnpackWindow = enum {
    /// Window 1: `gu_half0` co-scheduled with `out_proj` / `o_proj` (`encodeDenseFold`).
    win1_oproj_gu_half0,
    /// Window 2: `gu_half1` (or unsplit `gu_full` fallback) co-scheduled with `router + shared_s1`.
    win2_router_shared_gu_half1,
    /// Window 3: `dn_full` co-scheduled with `shared_down + moe_coop_s1`.
    win3_s1_dn_full,
};

/// Single-owner persistent grid-stride block cap for co-scheduled prefill HINT4 expert unpack
/// shared by dispatch, prewarm, and scratch verification (`fc = 0` runtime scalar, `0 B` SMEM):
///   - `.hint4l`: `40` in every window (untouched in `#327`).
///   - `.hint4v2_s16d16`: `40 / 80 / 20` across Window 1 / Window 2 / Window 3 (from M5 Ultra
///     `cosched-diag` + 12-case `cosched-sweep` across `5,121..18,432` rows).
pub fn hint4UnpackCoschedBlocks(
    window: Hint4UnpackWindow,
    fmt: turbonax_nax_int8.HintPromptFormat,
) u32 {
    return switch (fmt) {
        .hint4l => HINT4L_PREFILL_UNPACK_COSCHED_TGS,
        .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => switch (window) {
            .win1_oproj_gu_half0 => 40,
            .win2_router_shared_gu_half1 => 80,
            .win3_s1_dn_full => 20,
        },
    };
}

fn encodeHint4lUnpackFull(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    u: OverlapHint4lUnpack,
    window: Hint4UnpackWindow,
) DataflowError!void {
    const max_tgs = hint4UnpackCoschedBlocks(window, u.format);
    const total_rows: u32 = @intCast(@as(i64, u.w_pack.shape[0]) * @as(i64, u.w_pack.shape[1]));
    const k_dim: u32 = @intCast(u.q_out.shape[2]);
    if (u.format == .hint4l) {
        _ = try qwen4_model.dispatch.encodeHint4lUnpackG16U64(dev, cache, enc, .{
            .w_pack = u.w_pack,
            .m_scales = u.m_scales,
            .q_out = u.q_out,
            .total_rows = total_rows,
            .k_dim = k_dim,
            .max_tgs = max_tgs,
        });
    } else {
        _ = try turbonax_nax_int8.encodeHint4v2Unpack(dev, cache, enc, .{
            .format = u.format,
            .w_pack = u.w_pack,
            .m_scales = u.m_scales,
            .q_out = u.q_out,
            .total_rows = total_rows,
            .k_dim = k_dim,
            .grid_blocks = max_tgs,
        });
    }
}

fn encodeHint4lUnpackHalf(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    u: OverlapHint4lUnpack,
    half: u32,
    window: Hint4UnpackWindow,
) DataflowError!void {
    const max_tgs = hint4UnpackCoschedBlocks(window, u.format);
    const e_tot: i32 = u.w_pack.shape[0];
    const half_e: i32 = @divExact(e_tot, 2);
    const n_dim: i32 = u.w_pack.shape[1];
    const k_packed: i32 = u.w_pack.shape[2];
    const k_dim: u32 = @intCast(u.q_out.shape[2]);
    const k_ms: i32 = u.m_scales.shape[2];
    const m_elem_bytes: u64 = if (u.format.isMs8Bit()) 1 else 8;
    const m_dtype: qs.DType = if (u.format.isMs8Bit()) .uint8 else .uint64;
    const w_off: usize = if (half == 0) 0 else @intCast(@as(u64, @intCast(half_e)) * @as(u64, @intCast(n_dim)) * @as(u64, @intCast(k_packed)));
    const m_off: usize = if (half == 0) 0 else @intCast(@as(u64, @intCast(half_e)) * @as(u64, @intCast(n_dim)) * @as(u64, @intCast(k_ms)) * m_elem_bytes);
    const q_off: usize = if (half == 0) 0 else @intCast(@as(u64, @intCast(half_e)) * @as(u64, @intCast(n_dim)) * @as(u64, k_dim));
    const w_slice = try viewAs(try u.w_pack.advanceBytes(w_off), &.{ half_e, n_dim, k_packed }, .uint8);
    const m_slice = try viewAs(try u.m_scales.advanceBytes(m_off), &.{ half_e, n_dim, k_ms }, m_dtype);
    const q_slice = try viewAs(try u.q_out.advanceBytes(q_off), &.{ half_e, n_dim, @intCast(k_dim) }, .int8);
    const half_rows: u32 = @intCast(@as(i64, half_e) * @as(i64, n_dim));
    if (u.format == .hint4l) {
        _ = try qwen4_model.dispatch.encodeHint4lUnpackG16U64(dev, cache, enc, .{
            .w_pack = w_slice,
            .m_scales = m_slice,
            .q_out = q_slice,
            .total_rows = half_rows,
            .k_dim = k_dim,
            .max_tgs = max_tgs,
        });
    } else {
        _ = try turbonax_nax_int8.encodeHint4v2Unpack(dev, cache, enc, .{
            .format = u.format,
            .w_pack = w_slice,
            .m_scales = m_slice,
            .q_out = q_slice,
            .total_rows = half_rows,
            .k_dim = k_dim,
            .grid_blocks = max_tgs,
        });
    }
}

pub const Oq4eGdnDecodeScratch = struct {
    qkv: qs.Tensor,
    z: qs.Tensor,
    b: qs.Tensor,
    a: qs.Tensor,
    conv_next: qs.Tensor,
    gated: qs.Tensor,
    /// Optional ping-pong alternate state/conv buffers (`gdn_conv_states_alt`, `gdn_states_alt`):
    /// when both are non-null, `encodeOq4eDecodeStep` writes directly into `alt` and skips
    /// `copyStrided(conv_next -> conv_state_io)` (caller flips `gdn_buf_idx` via `markGdnWroteAlt`).
    conv_out_alt: ?qs.Tensor = null,
    state_out_alt: ?qs.Tensor = null,
    /// Optional contiguous `[1, 12352]` BF16 buffer for zero-split joined `M = 1` Q8-G64 `r1_rps4`
    /// (`qkv[0..8192] | z[8192..12288] | a[12288..12320] | b[12320..12352]`).
    qkvab_joined: ?qs.Tensor = null,
};

/// Single owner for the oQ4e `M = 1` zero-copy joined Q8-G64 (`r1_rps4`) policy across
/// load-time prewarm (`warmModelFixedFcPipelines`), scratch planning (`FastWeightCaps` /
/// `buildScratchBufferPlan`), and runtime dispatch (`encodeOq4eGdnDecodeBlock`,
/// `encodeOq4eFullAttnPrep`), plus the single view-slicing helper for both joined outputs.
pub const Oq4eJoinedM1Policy = struct {
    pub const GDN_QKV_ROWS: i32 = 8192;
    pub const GDN_Z_ROWS: i32 = 4096;
    pub const GDN_A_ROWS: i32 = 32;
    pub const GDN_B_ROWS: i32 = 32;
    pub const GDN_TOTAL_ROWS: i32 = GDN_QKV_ROWS + GDN_Z_ROWS + GDN_A_ROWS + GDN_B_ROWS;

    pub const ATTN_Q_ROWS: i32 = 8192;
    pub const ATTN_K_ROWS: i32 = 512;
    pub const ATTN_V_ROWS: i32 = 512;
    pub const ATTN_IDX_QK_ROWS: i32 = 640;
    pub const ATTN_TOTAL_ROWS: i32 = ATTN_Q_ROWS + ATTN_K_ROWS + ATTN_V_ROWS + ATTN_IDX_QK_ROWS;

    pub const GdnViews = struct {
        qkv: qs.Tensor,
        z: qs.Tensor,
        a: qs.Tensor,
        b: qs.Tensor,
    };

    pub const AttnViews = struct {
        q_full: qs.Tensor,
        k_raw: qs.Tensor,
        v_raw: qs.Tensor,
        idx_qk_raw: qs.Tensor,
    };

    fn matchesQ8G64Joined(lin_opt: ?model_weights.LinearTensor, expected_rows: i32) bool {
        const lin = lin_opt orelse return false;
        if (!model_weights.isAffineQ8G64(lin)) return false;
        const af = lin.affine;
        const k_pack = af.w_q.shape[1];
        if (af.w_q.shape[0] != expected_rows or k_pack <= 0) return false;
        return (@as(u64, @intCast(k_pack)) * 4) % 256 == 0;
    }

    pub fn supportsGdn(g: model_weights.GdnTensorBlock) bool {
        return matchesQ8G64Joined(g.in_proj_qkvab, GDN_TOTAL_ROWS) and
            model_weights.isAffineQ8G64(g.in_proj_qkv) and g.in_proj_qkv.affine.w_q.shape[0] == GDN_QKV_ROWS and
            model_weights.isAffineQ8G64(g.in_proj_z) and g.in_proj_z.affine.w_q.shape[0] == GDN_Z_ROWS and
            model_weights.isAffineQ8G64(g.in_proj_a) and g.in_proj_a.affine.w_q.shape[0] == GDN_A_ROWS and
            model_weights.isAffineQ8G64(g.in_proj_b) and g.in_proj_b.affine.w_q.shape[0] == GDN_B_ROWS;
    }

    pub fn supportsAttn(f: model_weights.FullAttnTensorBlock) bool {
        return matchesQ8G64Joined(f.joined_qkvi_q8, ATTN_TOTAL_ROWS) and
            model_weights.isAffineQ8G64(f.q_proj) and f.q_proj.affine.w_q.shape[0] == ATTN_Q_ROWS and
            model_weights.isAffineQ8G64(f.k_proj) and f.k_proj.affine.w_q.shape[0] == ATTN_K_ROWS and
            model_weights.isAffineQ8G64(f.v_proj) and f.v_proj.affine.w_q.shape[0] == ATTN_V_ROWS and
            model_weights.isAffineQ8G64(f.idx_qk) and f.idx_qk.affine.w_q.shape[0] == ATTN_IDX_QK_ROWS;
    }

    pub fn sliceGdnOutput(joined: qs.Tensor) DataflowError!GdnViews {
        if (joined.ndim != 2 or joined.shape[0] != 1 or joined.shape[1] != GDN_TOTAL_ROWS or joined.dtype != .bfloat16) {
            return error.InvalidShape;
        }
        const eb: usize = @intCast(joined.dtype.byteSize());
        const off_z: usize = @as(usize, @intCast(GDN_QKV_ROWS)) * eb;
        const off_a: usize = off_z + @as(usize, @intCast(GDN_Z_ROWS)) * eb;
        const off_b: usize = off_a + @as(usize, @intCast(GDN_A_ROWS)) * eb;
        return .{
            .qkv = try viewAs(joined, &.{ 1, GDN_QKV_ROWS }, .bfloat16),
            .z = try viewAs(try joined.advanceBytes(off_z), &.{ 1, GDN_Z_ROWS }, .bfloat16),
            .a = try viewAs(try joined.advanceBytes(off_a), &.{ 1, GDN_A_ROWS }, .bfloat16),
            .b = try viewAs(try joined.advanceBytes(off_b), &.{ 1, GDN_B_ROWS }, .bfloat16),
        };
    }

    pub fn sliceAttnOutput(joined: qs.Tensor) DataflowError!AttnViews {
        if (joined.ndim != 2 or joined.shape[0] != 1 or joined.shape[1] != ATTN_TOTAL_ROWS or joined.dtype != .bfloat16) {
            return error.InvalidShape;
        }
        const eb: usize = @intCast(joined.dtype.byteSize());
        const off_k: usize = @as(usize, @intCast(ATTN_Q_ROWS)) * eb;
        const off_v: usize = off_k + @as(usize, @intCast(ATTN_K_ROWS)) * eb;
        const off_idx: usize = off_v + @as(usize, @intCast(ATTN_V_ROWS)) * eb;
        return .{
            .q_full = try viewAs(joined, &.{ 1, ATTN_Q_ROWS }, .bfloat16),
            .k_raw = try viewAs(try joined.advanceBytes(off_k), &.{ 1, ATTN_K_ROWS }, .bfloat16),
            .v_raw = try viewAs(try joined.advanceBytes(off_v), &.{ 1, ATTN_V_ROWS }, .bfloat16),
            .idx_qk_raw = try viewAs(try joined.advanceBytes(off_idx), &.{ 1, ATTN_IDX_QK_ROWS }, .bfloat16),
        };
    }
};

/// Fused oQ4e GDN decode block (`1..16` rows), bit-exact with Stock MLX 0.33.0.
/// - At `M = 1` with `Oq4eJoinedM1Policy.supportsGdn(g)`: 1× `fc_dispatch.encodeQ8G64` (`r1_rps4`)
///   into `sc.qkvab_joined` (fail-closed `error.MissingJoinedM1Scratch` if absent) with zero-split
///   views from `Oq4eJoinedM1Policy.sliceGdnOutput`.
/// - At `M = 1` without joined weights: 4 concurrent Stock MLX `affine_qmv_fast` dispatches (trunk exact).
/// - At `M = 2..16`: 1× `fc_dispatch.encodeGroup4Q8G64` (runtime `r2_rps4`/`r4_rps4`).
/// - When `sc.conv_out_alt != null and sc.state_out_alt != null`: writes updated conv + recurrent state directly
///   into `alt` buffers (eliminating 30× `copyStrided(conv_next -> conv_state_io)` per token!).
pub fn encodeOq4eGdnDecodeBlock(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_in: qs.Tensor,
    g: model_weights.GdnTensorBlock,
    conv_state_io: qs.Tensor,
    state_io: qs.Tensor,
    sc: Oq4eGdnDecodeScratch,
    br_out: qs.Tensor,
    eps: f32,
) DataflowError!void {
    var qkv_t = sc.qkv;
    var z_t = sc.z;
    var b_t = sc.b;
    var a_t = sc.a;
    if (x_in.shape[0] == 1 and Oq4eJoinedM1Policy.supportsGdn(g)) {
        const jb = sc.qkvab_joined orelse return error.MissingJoinedM1Scratch;
        const views = try Oq4eJoinedM1Policy.sliceGdnOutput(jb);
        const af = g.in_proj_qkvab.?.affine;
        _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
            .x_in = x_in,
            .w_q = af.w_q,
            .scales = af.scales,
            .biases = af.biases,
            .y_out = jb,
        });
        qkv_t = views.qkv;
        z_t = views.z;
        a_t = views.a;
        b_t = views.b;
    } else if (x_in.shape[0] == 1) {
        const fmt: turbonax_nax_bf16.AffineFormat = .{ .bits = 8, .group_size = 64 };
        _ = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(&dev, pcache.raw, enc, fmt, x_in, g.in_proj_qkv.affine.w_q, g.in_proj_qkv.affine.scales, g.in_proj_qkv.affine.biases, sc.qkv, null);
        _ = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(&dev, pcache.raw, enc, fmt, x_in, g.in_proj_z.affine.w_q, g.in_proj_z.affine.scales, g.in_proj_z.affine.biases, sc.z, null);
        _ = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(&dev, pcache.raw, enc, fmt, x_in, g.in_proj_b.affine.w_q, g.in_proj_b.affine.scales, g.in_proj_b.affine.biases, sc.b, null);
        _ = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(&dev, pcache.raw, enc, fmt, x_in, g.in_proj_a.affine.w_q, g.in_proj_a.affine.scales, g.in_proj_a.affine.biases, sc.a, null);
    } else {
        const g4_spec: turbonax_nax_bf16.row_exact_qmv.Group4Spec = .{
            .x_in = x_in,
            .m0 = .{ .w_q = g.in_proj_qkv.affine.w_q, .scales = g.in_proj_qkv.affine.scales, .biases = g.in_proj_qkv.affine.biases },
            .m1 = .{ .w_q = g.in_proj_z.affine.w_q, .scales = g.in_proj_z.affine.scales, .biases = g.in_proj_z.affine.biases },
            .m2 = .{ .w_q = g.in_proj_b.affine.w_q, .scales = g.in_proj_b.affine.scales, .biases = g.in_proj_b.affine.biases },
            .m3 = .{ .w_q = g.in_proj_a.affine.w_q, .scales = g.in_proj_a.affine.scales, .biases = g.in_proj_a.affine.biases },
            .y0 = sc.qkv,
            .y1 = sc.z,
            .y2 = sc.b,
            .y3 = sc.a,
        };
        _ = try fc_dispatch.encodeGroup4Q8G64(dev, pcache, enc, g4_spec);
    }
    enc.memoryBarrierBuffers();

    const use_alt_pingpong = (sc.conv_out_alt != null and sc.state_out_alt != null);
    const conv_out_dst = if (use_alt_pingpong)
        try viewAs(sc.conv_out_alt.?, &.{ 1, 3, 8192 }, .bfloat16)
    else
        sc.conv_next;
    const state_out_dst = if (use_alt_pingpong) sc.state_out_alt.? else state_io;
    _ = try turbonax_gdn.encodeOq4eDecodeStep(dev, pcache.raw, enc, .{
        .qkv = qkv_t,
        .z_in = z_t,
        .b_in = b_t,
        .a_in = a_t,
        .conv_state = conv_state_io,
        .conv_w = g.conv1d_w,
        .a_log = g.a_log_bf16.?,
        .dt_bias = g.dt_bias,
        .state_in = state_io,
        .norm_w = g.norm_w,
        .conv_out = conv_out_dst,
        .state_out = state_out_dst,
        .out = sc.gated,
        .eps = eps,
    });
    enc.memoryBarrierBuffers();

    const q8_spec: turbonax_nax_bf16.row_exact_qmv.SingleSpec = .{
        .x_in = sc.gated,
        .w_q = g.out_proj.affine.w_q,
        .scales = g.out_proj.affine.scales,
        .biases = g.out_proj.affine.biases,
        .y_out = br_out,
    };
    _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, q8_spec);
    if (!use_alt_pingpong) {
        try qs_ops.ops.copyStrided(
            dev,
            pcache.raw,
            enc,
            try viewAs(sc.conv_next, &.{ 3, 8192 }, .bfloat16),
            try viewAs(conv_state_io, &.{ 3, 8192 }, .bfloat16),
        );
    }
}

pub const Oq4eFullAttnPrepScratch = struct {
    q_full: qs.Tensor,
    k_raw: qs.Tensor,
    v_raw: qs.Tensor,
    idx_qk_raw: qs.Tensor,
    q_rot: qs.Tensor,
    gate_sig: qs.Tensor,
    /// Optional contiguous `[1, ATTN_TOTAL_ROWS]` BF16 buffer for zero-split joined `M = 1` Q8-G64
    /// `r1_rps4`. Sliced internally via `Oq4eJoinedM1Policy.sliceAttnOutput`; required (fail-closed
    /// `error.MissingJoinedM1Scratch`) when `x_in.shape[0] == 1 and Oq4eJoinedM1Policy.supportsAttn(f)`.
    qkvi_joined: ?qs.Tensor = null,
};
pub const Oq4eFullAttnDecodeScratch = struct {
    q_full: qs.Tensor,
    k_raw: qs.Tensor,
    v_raw: qs.Tensor,
    idx_qk_raw: qs.Tensor,
    q_rot: qs.Tensor,
    gate_sig: qs.Tensor,
    sdpa_out: qs.Tensor,
    sdpa_maxs: qs.Tensor,
    sdpa_sums: qs.Tensor,
    sdpa_p1_outs: qs.Tensor,
    sdpa_p2_partials: qs.Tensor,
};

/// Fused oQ4e full-attention Q/K/V/idx_qk projection + F32 `(1+w)` norm + MRoPE + KV append + BF16 gate sigmoid.
/// Returns the `idx_qk_raw` tensor written by the projection (either the view inside `sc.qkvi_joined`
/// on the joined `M = 1` path, or `sc.idx_qk_raw` on the Group4 path).
pub fn encodeOq4eFullAttnPrep(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_in: qs.Tensor,
    f: model_weights.FullAttnTensorBlock,
    inv_freq: qs.Tensor,
    kv_k_dst: qs.Tensor,
    kv_v_dst: qs.Tensor,
    kv_pos: u32,
    eps: f32,
    sc: Oq4eFullAttnPrepScratch,
) DataflowError!qs.Tensor {
    var q_full_t = sc.q_full;
    var k_raw_t = sc.k_raw;
    var v_raw_t = sc.v_raw;
    var idx_qk_t = sc.idx_qk_raw;
    if (x_in.shape[0] == 1 and Oq4eJoinedM1Policy.supportsAttn(f)) {
        const jb = sc.qkvi_joined orelse return error.MissingJoinedM1Scratch;
        const views = try Oq4eJoinedM1Policy.sliceAttnOutput(jb);
        const af = f.joined_qkvi_q8.?.affine;
        _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
            .x_in = x_in,
            .w_q = af.w_q,
            .scales = af.scales,
            .biases = af.biases,
            .y_out = jb,
        });
        q_full_t = views.q_full;
        k_raw_t = views.k_raw;
        v_raw_t = views.v_raw;
        idx_qk_t = views.idx_qk_raw;
    } else {
        const g4_spec: turbonax_nax_bf16.row_exact_qmv.Group4Spec = .{
            .x_in = x_in,
            .m0 = .{ .w_q = f.q_proj.affine.w_q, .scales = f.q_proj.affine.scales, .biases = f.q_proj.affine.biases },
            .m1 = .{ .w_q = f.k_proj.affine.w_q, .scales = f.k_proj.affine.scales, .biases = f.k_proj.affine.biases },
            .m2 = .{ .w_q = f.v_proj.affine.w_q, .scales = f.v_proj.affine.scales, .biases = f.v_proj.affine.biases },
            .m3 = .{ .w_q = f.idx_qk.affine.w_q, .scales = f.idx_qk.affine.scales, .biases = f.idx_qk.affine.biases },
            .y0 = sc.q_full,
            .y1 = sc.k_raw,
            .y2 = sc.v_raw,
            .y3 = sc.idx_qk_raw,
        };
        _ = try fc_dispatch.encodeGroup4Q8G64(dev, pcache, enc, g4_spec);
    }
    enc.memoryBarrierBuffers();

    _ = try turbonax_qsa.encodeOq4ePrepQk(dev, pcache.raw, enc, .{
        .q_proj = q_full_t,
        .k_proj = k_raw_t,
        .v_proj = v_raw_t,
        .q_scale = f.q_norm_f32.?,
        .k_scale = f.k_norm_f32.?,
        .inv_freq = inv_freq,
        .queries = sc.q_rot,
        .kv_k_cache = kv_k_dst,
        .kv_v_cache = kv_v_dst,
        .gate_sig = sc.gate_sig,
        .kv_pos = kv_pos,
        .eps = eps,
    });
    return idx_qk_t;
}

/// Fused oQ4e dense full-attention SDPA + gate multiply + row-exact `o_proj` (`1..16` rows, Plan 1 or Plan 2).
pub fn encodeOq4eFullAttnDenseSdpaAndOProj(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    f: model_weights.FullAttnTensorBlock,
    kv_k_dst: qs.Tensor,
    kv_v_dst: qs.Tensor,
    n_keys: u32,
    sdpa_scale: f32,
    sc: Oq4eFullAttnDecodeScratch,
    br_out: qs.Tensor,
) DataflowError!void {
    _ = try fc_dispatch.encodeQsaDenseSdpaUnified(dev, pcache, enc, .{
        .queries = sc.q_rot,
        .kv_k_cache = kv_k_dst,
        .kv_v_cache = kv_v_dst,
        .gate_in = sc.gate_sig,
        .out = sc.sdpa_out,
        .n_keys = n_keys,
        .scale = sdpa_scale,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{
            .maxs = sc.sdpa_maxs,
            .sums = sc.sdpa_sums,
            .p1_outs = sc.sdpa_p1_outs,
            .p2_partials = sc.sdpa_p2_partials,
        },
    });
    enc.memoryBarrierBuffers();

    const q8_spec: turbonax_nax_bf16.row_exact_qmv.SingleSpec = .{
        .x_in = sc.sdpa_out,
        .w_q = f.o_proj.affine.w_q,
        .scales = f.o_proj.affine.scales,
        .biases = f.o_proj.affine.biases,
        .y_out = br_out,
    };
    _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, q8_spec);
}

/// Fused oQ4e Q6-G64 LM head (`1..16` rows) directly emitting either BF16 logits
/// (`RowExactStoreBf16`) or BF16-rounded FP32 logits (`RowExactStoreF32`).
pub fn encodeOq4eLmHeadDecode(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_in: qs.Tensor,
    lm_head: model_weights.LinearTensor,
    dst_logits: qs.Tensor,
) DataflowError!void {
    _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ6G64(dev, pcache, enc, .{
        .x_in = x_in,
        .w_q = lm_head.affine.w_q,
        .scales = lm_head.affine.scales,
        .biases = lm_head.affine.biases,
        .y_out = dst_logits,
    });
}

/// Fused Hyper-Connection read with optional deferred `hcWrite` using `turbonax_hc` (`#47`, `#208`):
/// - Decode/verify & small prefill (`1 <= M <= 64`, matching plugin `MLX_SERVE_QWEN4_HC_DEC_MAX_M=64`):
///   `encodeHcL1Unified` -> `encodeHcL2Unified` in rounds of `HC_DEC_ROUND_ROWS` (0-ULP bit-equal to plugin)
/// - Large prefill (`M > 64`): `encodeHcPrefillDown` -> `encodeHcSiluQuantRfPart` -> `encodeHcUpMixPrefillFromH` (3 launches)
/// - Falls back to generic `encodeHcWrite` + `encodeHcRead` for weights or scratch that no fused path takes.
pub fn encodeHcReadFused(
    dev: qs.Device,
    cache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    h_stream: qs.Tensor,
    hc: model_weights.HcTensorBlock,
    eps: f32,
    mixed_out: qs.Tensor,
    inj_out: ?qs.Tensor,
    deferred: ?DeferredHcWrite,
    sc: HcScratch,
) DataflowError!void {
    const m_u32: u32 = @intCast(h_stream.shape[0]);

    // Unified Affine Q8-G64 2-launch fused decode/verify path (`routes/oq4e`, 1 <= M <= 16):
    // bit-exact match to Stock MLX 0.33.0 / oMLX 2-launch HC kernels via `HcL1UnifiedCore` + `HcL2UnifiedCore`.
    const affine_q8_ok = isAffineQ8HcBlock(hc, inj_out != null);
    if (affine_q8_ok and m_u32 >= 1 and m_u32 <= turbonax_hc.hc_unified.MAX_M_ROWS and
        sc.n4 != null and sc.affine_parts_f32 != null)
    {
        const mi: i32 = @intCast(m_u32);
        const n4_v = try viewAs(sc.n4.?, &.{ mi, 4, 2048 }, .bfloat16);
        const parts_v = try viewAs(sc.affine_parts_f32.?, &.{ mi, 4, turbonax_hc.graphs.AFFINE_Q8G64_PARTS_COLS }, .float32);
        const norm_w = hc.hc_norm_raw orelse hc.hc_norm;
        const norm_add: f32 = if (hc.hc_norm_raw != null) 1.0 else 0.0;
        _ = try fc_dispatch.encodeHcL1Unified(dev, cache, enc, .{
            .quant = .q8g64,
            .h_in = h_stream,
            .norm_w = norm_w,
            .down_w = hc.down.affine.w_q,
            .down_s = hc.down.affine.scales,
            .down_b = hc.down.affine.biases,
            .inj_w = if (inj_out != null) hc.inject.?.affine.w_q else null,
            .inj_s = if (inj_out != null) hc.inject.?.affine.scales else null,
            .inj_b = if (inj_out != null) hc.inject.?.affine.biases else null,
            .prev_out = if (deferred) |d| d.prev_out else null,
            .prev_inj = if (deferred) |d| d.prev_inj else null,
            .h_next = if (deferred) |d| d.h_next else null,
            .n4_out = n4_v,
            .down_part = parts_v,
            .inj_part = null,
            .eps = eps,
            .norm_add = norm_add,
        });
        enc.memoryBarrierBuffers();
        _ = try fc_dispatch.encodeHcL2Unified(dev, cache, enc, .{
            .quant = .q8g64,
            .down_part = parts_v,
            .up_w = hc.up.affine.w_q,
            .up_s = hc.up.affine.scales,
            .up_b = hc.up.affine.biases,
            .n4 = n4_v,
            .inj_part = null,
            .mixed = mixed_out,
            .inj = inj_out,
            .inv_hc = 1.0, // `loadHcBlock` already scaled down/inject by 1/HC
        });
        enc.memoryBarrierBuffers();
        return;
    }

    // Affine Q8-G64 4-launch fused prefill path (`routes/oq4e`, M > 16):
    //   1. `encodeHcAffineQ8G64PrefillNorm` (optional deferred write + per-stream BF16 RMSNorm + optional inline Q8-G64 inject)
    //   2. `linear_dispatch.encodeLinear(down)` (`[M, 8192] x [256, 8192]^T -> [M, 256]`)
    //   3. `elemwiseBf16(.silu_mul)` (`silu(down) * ones_lr -> [M, 256]`)
    //   4. `encodeHcAffineQ8G64PrefillUpMix` (NAX affine Q8-G64 up + `sigtab` + `* xn` + 4-stream BF16 mean -> `[M, 2048]`)
    // Drops 9 unfused launches and avoids materializing `[M, 8192]` `n4_unit`, `up`, `mix`, `prod`, and `add4`.
    if (affine_q8_ok and m_u32 > turbonax_hc.graphs.AFFINE_Q8G64_MAX_M and
        sc.n4 != null and sc.down != null and sc.act != null and sc.ones_lr != null and sc.sigtab_bf16 != null)
    {
        const mi: i32 = @intCast(m_u32);
        const n4_v = try viewAs(sc.n4.?, &.{ mi, 4, 2048 }, .bfloat16);
        const n_flat = try viewAs(sc.n4.?, &.{ mi, 8192 }, .bfloat16);
        const down_v = try viewAs(sc.down.?, &.{ mi, 256 }, .bfloat16);
        const act_v = try viewAs(sc.act.?, &.{ mi, 256 }, .bfloat16);
        const ones_v = try viewAs(sc.ones_lr.?, &.{ mi, 256 }, .bfloat16);
        const sigtab = sc.sigtab_bf16.?;
        _ = try turbonax_hc.encodeHcAffineQ8G64PrefillNorm(dev, cache.raw, enc, .{
            .h_in = h_stream,
            .norm_w = hc.hc_norm,
            .inject_w = if (inj_out != null) hc.inject.?.affine.w_q else null,
            .inject_s = if (inj_out != null) hc.inject.?.affine.scales else null,
            .inject_b = if (inj_out != null) hc.inject.?.affine.biases else null,
            .sigtab = if (inj_out != null) sigtab else null,
            .prev_out = if (deferred) |d| d.prev_out else null,
            .prev_inj = if (deferred) |d| d.prev_inj else null,
            .xn = n4_v,
            .h_next = if (deferred) |d| d.h_next else null,
            .inj = inj_out,
            .eps = eps,
        });
        enc.memoryBarrierBuffers();
        var n_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, cache, enc, n_flat, hc.down, down_v, &n_cache, sc.lin_scratch_kh);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.elemwiseBf16(dev, cache.raw, enc, down_v, ones_v, act_v, .silu_mul);
        enc.memoryBarrierBuffers();
        _ = try turbonax_hc.encodeHcAffineQ8G64PrefillUpMix(dev, cache.raw, enc, .{
            .act = act_v,
            .up_w = hc.up.affine.w_q,
            .up_s = hc.up.affine.scales,
            .up_b = hc.up.affine.biases,
            .xn = n4_v,
            .sigtab = sigtab,
            .mixed = mixed_out,
        });
        enc.memoryBarrierBuffers();
        return;
    }

    const hc_quant_opt = hcQuantForHintLinear(hc.down);
    const hc_pair_ok = hc_quant_opt != null and hcQuantForHintLinear(hc.up) == hc_quant_opt;
    const weights_ok = hc_pair_ok and
        (inj_out == null or hc.inject_t != null);
    const dec_up_ready = if (hc_quant_opt) |hq|
        (hq != .hint8 or (hc.up_jhs_q != null and hc.up_jhs_s != null))
    else
        false;

    // Only the scratch plan of a step for several requests has this slot.
    if (sc.group_xq_i8 != null) return encodeHcReadGroup(dev, cache, enc, h_stream, hc, mixed_out, inj_out, deferred, sc);

    const dec_max_m: u32 = if (sc.is_batched_decode) step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS else HC_DEC_MAX_M;
    if (weights_ok and m_u32 >= 1 and m_u32 <= dec_max_m and
        dec_up_ready and sc.n4 != null and sc.down_part_f32 != null and sc.inj_part_f32 != null)
    {
        const hq = hc_quant_opt.?;
        const down_w = switch (hc.down) {
            inline .hint8, .hint_v2 => |h| h.w_q,
            else => unreachable,
        };
        const down_ms: ?qs.Tensor = if (hc.down == .hint_v2) hc.down.hint_v2.w_m else null;
        const down_s = switch (hc.down) {
            inline .hint8, .hint_v2 => |h| h.w_s,
            else => unreachable,
        };
        const up_w = if (hq == .hint8) hc.up_jhs_q.? else hc.up.hint_v2.w_q;
        const up_ms: ?qs.Tensor = if (hq == .hint8) null else hc.up.hint_v2.w_m;
        const up_s = if (hq == .hint8) hc.up_jhs_s.? else hc.up.hint_v2.w_s;
        const Round = struct {
            h: qs.Tensor,
            mixed: qs.Tensor,
            inj: ?qs.Tensor,
            def: ?DeferredHcWrite,
            n4: qs.Tensor,
            down_part: qs.Tensor,
            inj_part: qs.Tensor,
        };
        const h_row_b: usize = 4 * 2048 * 2;
        const m_row_b: usize = 2048 * 2;
        const i_row_b: usize = 4 * 2;
        // Rounds that have their own rows of the scratch run side by side.
        const wave_rows: u32 = @intCast(sc.down_part_f32.?.shape[0]);
        var row: u32 = 0;
        while (row < m_u32) {
            const wave_start = row;
            const wave_end = @min(m_u32, wave_start + wave_rows);
            var buf: [step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS / HC_DEC_ROUND_ROWS]Round = undefined;
            var n: usize = 0;
            while (row < wave_end) : (n += 1) {
                const rows = @min(HC_DEC_ROUND_ROWS, wave_end - row);
                const m_i: i32 = @intCast(rows);
                const at: usize = row;
                const sc_at: usize = row - wave_start;
                buf[n] = .{
                    .h = try viewAs(try h_stream.advanceBytes(at * h_row_b), &.{ m_i, 4, 2048 }, .bfloat16),
                    .mixed = try viewAs(try mixed_out.advanceBytes(at * m_row_b), &.{ m_i, 2048 }, .bfloat16),
                    .inj = if (inj_out) |io| try viewAs(try io.advanceBytes(at * i_row_b), &.{ m_i, 4 }, .bfloat16) else null,
                    .def = if (deferred) |d| .{
                        .prev_out = try viewAs(try d.prev_out.advanceBytes(at * m_row_b), &.{ m_i, 2048 }, .bfloat16),
                        .prev_inj = try viewAs(try d.prev_inj.advanceBytes(at * i_row_b), &.{ m_i, 4 }, .bfloat16),
                        .h_next = try viewAs(try d.h_next.advanceBytes(at * h_row_b), &.{ m_i, 4, 2048 }, .bfloat16),
                    } else null,
                    .n4 = try viewAs(try sc.n4.?.advanceBytes(sc_at * h_row_b), &.{ m_i, 4, 2048 }, .bfloat16),
                    .down_part = try viewAs(try sc.down_part_f32.?.advanceBytes(sc_at * 4 * 256 * 4), &.{ m_i, 4, 256 }, .float32),
                    .inj_part = try viewAs(try sc.inj_part_f32.?.advanceBytes(sc_at * 4 * 4 * 4), &.{ m_i, 4, 4 }, .float32),
                };
                row += rows;
            }
            for (buf[0..n]) |r| {
                _ = try fc_dispatch.encodeHcL1Unified(dev, cache, enc, .{
                    .quant = hq,
                    .h_in = r.h,
                    .norm_w = hc.hc_norm,
                    .down_w = down_w,
                    .down_ms = down_ms,
                    .down_s = down_s,
                    .inj_w = if (r.inj != null) hc.inject_t.?.raw else null,
                    .prev_out = if (r.def) |d| d.prev_out else null,
                    .prev_inj = if (r.def) |d| d.prev_inj else null,
                    .h_next = if (r.def) |d| d.h_next else null,
                    .n4_out = r.n4,
                    .down_part = r.down_part,
                    .inj_part = r.inj_part,
                    .eps = eps,
                });
            }
            enc.memoryBarrierBuffers();
            for (buf[0..n]) |r| {
                _ = try fc_dispatch.encodeHcL2Unified(dev, cache, enc, .{
                    .quant = hq,
                    .down_part = r.down_part,
                    .up_w = up_w,
                    .up_ms = up_ms,
                    .up_s = up_s,
                    .n4 = r.n4,
                    .inj_part = if (r.inj != null) r.inj_part else null,
                    .mixed = r.mixed,
                    .inj = r.inj,
                });
            }
            enc.memoryBarrierBuffers();
        }
        return;
    }

    if (weights_ok and m_u32 > dec_max_m and
        sc.inv_rms_f32 != null and sc.down_part_f16 != null and sc.act_q_i8 != null and sc.act_s_f32 != null and
        (deferred == null or inj_out != null))
    {
        const down_i8 = try resolveHintTrunkI8(dev, cache.raw, enc, hc.down, sc.trunk_hc_down);
        const up_i8 = try resolveHintTrunkI8(dev, cache.raw, enc, hc.up, sc.trunk_hc_up);
        if (down_i8.unpacked or up_i8.unpacked) enc.memoryBarrierBuffers();
        _ = try turbonax_hc.encodeHcPrefillDown(dev, cache.raw, enc, .{
            .h_in = h_stream,
            .norm_w = hc.hc_norm,
            .down_q = down_i8.w_q,
            .down_s = down_i8.w_s,
            .inj_w = if (inj_out != null) hc.inject_t.?.raw else null,
            .prev_out = if (deferred) |d| d.prev_out else null,
            .prev_inj = if (deferred) |d| d.prev_inj else null,
            .h_next = if (deferred) |d| d.h_next else null,
            .inv_rms = sc.inv_rms_f32.?,
            .down_part = sc.down_part_f16.?,
            .inj_part = if (inj_out != null) sc.inj_part_pf_f32.? else null,
        });
        enc.memoryBarrierBuffers();
        _ = try fc_dispatch.encodeHcSiluQuantRfPart(dev, cache, enc, .{
            .down_part = sc.down_part_f16.?,
            .inj_part = if (inj_out != null) sc.inj_part_pf_f32.? else null,
            .act_q = sc.act_q_i8.?,
            .act_s = sc.act_s_f32.?,
            .inj = inj_out,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_hc.encodeHcUpMixPrefillFromH(dev, cache.raw, enc, .{
            .act_q = sc.act_q_i8.?,
            .act_s = sc.act_s_f32.?,
            .up_q = up_i8.w_q,
            .up_s = up_i8.w_s,
            .h_cur = if (deferred) |d| d.h_next else h_stream,
            .norm_w = hc.hc_norm,
            .inv_rms = sc.inv_rms_f32.?,
            .mixed = mixed_out,
            .variant = .bn128_swz1,
        });
        enc.memoryBarrierBuffers();
        return;
    }

    // Generic fallback for weights or scratch that no fused path takes.
    if (isHintTrunkLinear(hc.down)) {
        try fallback_guard.guardSlowFallbackRaw(.hc_legacy_fallback, true, null, @intCast(h_stream.shape[0]), "hint8", "legacy_hc_read_write");
    }
    // Fail closed before encoding any fallback op if the scratch plan disabled legacy HC slots.
    _ = try LegacyHcScratch.from(sc);
    const add4: ?qs.Tensor = if (deferred != null) (sc.add4 orelse return error.VerifyUnsupported) else null;
    var h_use = h_stream;
    if (deferred) |d| {
        try encodeHcWrite(dev, cache.raw, enc, h_stream, d.prev_out, d.prev_inj, d.h_next, add4.?);
        h_use = d.h_next;
    }
    try encodeHcRead(dev, cache, enc, h_use, hc, eps, mixed_out, inj_out, sc);
}

/// The hyper connection read of a step for several requests, all rows in one launch of each kernel: norm and quantize
/// (with the write that waits), down, SiLU and quantize, up and mix. The same four kernels, and the same choice of
/// their variants by rows, as the HINT8 plugin has for such a step. A missing slot or another weight format is an
/// error: the scratch plan chose this path, so there is no scratch for another one.
fn encodeHcReadGroup(
    dev: qs.Device,
    cache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    h_stream: qs.Tensor,
    hc: model_weights.HcTensorBlock,
    mixed_out: qs.Tensor,
    inj_out: ?qs.Tensor,
    deferred: ?DeferredHcWrite,
    sc: HcScratch,
) DataflowError!void {
    const rows: u32 = @intCast(h_stream.shape[0]);
    // The plan of a larger step must not send a smaller one here.
    if (!step_kernels.GroupHcPolicy.takes(true, rows)) return error.VerifyUnsupported;
    if (hc.down != .hint8 or hc.up != .hint8) return error.VerifyUnsupported;
    const down = hc.down.hint8;
    const up = hc.up.hint8;
    const inv_rms = sc.inv_rms_f32 orelse return error.VerifyUnsupported;
    const xq = sc.group_xq_i8 orelse return error.VerifyUnsupported;
    const xs = sc.group_xs_f32 orelse return error.VerifyUnsupported;
    const down_part = sc.down_part_f16 orelse return error.VerifyUnsupported;
    const act_q = sc.act_q_i8 orelse return error.VerifyUnsupported;
    const act_s = sc.act_s_f32 orelse return error.VerifyUnsupported;
    const inj_w: ?qs.Tensor = if (inj_out != null) (hc.inject_t orelse return error.VerifyUnsupported).raw else null;
    const inj_part: ?qs.Tensor = if (inj_out != null) (sc.inj_part_pf_f32 orelse return error.VerifyUnsupported) else null;
    const inj: ?qs.Tensor = if (inj_out) |t| try viewAs(t, &.{ 1, @intCast(rows), 4, 1 }, .bfloat16) else null;
    const small_m = turbonax_hc.legacy_hc;

    _ = try fc_dispatch.encodeHcSmallMNormQuant(dev, cache, enc, .{
        .h_in = h_stream,
        .norm_w = hc.hc_norm,
        .inj_w = inj_w,
        .prev_out = if (deferred) |d| d.prev_out else null,
        .prev_inj = if (deferred) |d| d.prev_inj else null,
        .h_next = if (deferred) |d| d.h_next else null,
        .inv_rms = inv_rms,
        .xq = xq,
        .xs = xs,
        .inj_part = inj_part,
    });
    enc.memoryBarrierBuffers();
    _ = try fc_dispatch.encodeHcSmallMDownSplitKF16(dev, cache, enc, .{
        .xq = xq,
        .xs = xs,
        .down_q = down.w_q,
        .down_s = down.w_s,
        .down_part = down_part,
        .bm = small_m.smallMDownPolicy(rows).bm,
    });
    enc.memoryBarrierBuffers();
    _ = try fc_dispatch.encodeHcSmallMSiluQuantRfF16(dev, cache, enc, .{
        .down_part = down_part,
        .inj_part = inj_part,
        .act_q = act_q,
        .act_s = act_s,
        .inj = inj,
    });
    enc.memoryBarrierBuffers();
    _ = try fc_dispatch.encodeHcUpMixPrefillFromH(dev, cache, enc, .{
        .act_q = act_q,
        .act_s = act_s,
        .up_q = up.w_q,
        .up_s = up.w_s,
        .h_cur = if (deferred) |d| d.h_next else h_stream,
        .norm_w = hc.hc_norm,
        .inv_rms = inv_rms,
        .mixed = mixed_out,
        .variant = turbonax_hc.up_mix_prefill.smallMVariant(rows),
    });
    enc.memoryBarrierBuffers();
}

/// Fast-path weight/device capabilities inferred from `LoadedQwen4Weights` so `BufferPlan`
/// never allocates multi-GiB dead fallback scratch slabs when the fast fused paths are active.
pub const FastWeightCaps = struct {
    joined_hc: bool = false,
    joined_gdn: bool = false,
    joined_qkvi: bool = false,
    hint8_o_proj: bool = false,
    joined_shared_gu: bool = false,
    coop_moe: bool = false,
    oq4e_compact_moe: bool = false,
    transient_hint4l_unpack: bool = false,
    /// Loaded weights use HINT4v2 (`16s x 16d`) routed experts (single-owner Coop/unpack floor `512`).
    hint4v2_experts: bool = false,
    nax_qsa: bool = false,
    affine_embed: bool = false,
    affine_q8_hc: bool = false,
    ple_scale: bool = false,
    /// The host writes `ple_out` before the step (`PleMode.cached`), so the rows must outlive the
    /// layers that run before the PLE layer. Set by `planOpen` and per step, not by `fromWeights`.
    ple_host_rows: bool = false,
    /// MTP head has non-HINT8 HC weights (e.g. BF16/Q4-G64), requiring `mtp_ones_lr`/`mtp_two_s`.
    mtp_legacy_hc: bool = false,
    /// Loaded weights carry Q8-G64 zero-copy joined M=1 inputs (`Oq4eJoinedM1Policy.supports{Gdn,Attn}`).
    oq4e_joined_gdn_m1: bool = false,
    oq4e_joined_attn_m1: bool = false,
    /// The trunk is stored in a width of HINT v2 (`cfg.hint8.trunk_format`), not in HINT8.
    packed_trunk: bool = false,
    /// A step for several requests runs its hyper connections in one launch for all rows (`GroupHcPolicy`). Only with
    /// the HINT8 matrices, on a GPU with the matrix unit.
    group_hc: bool = false,

    pub const all_fast: FastWeightCaps = .{
        .joined_hc = true,
        .joined_gdn = true,
        .joined_qkvi = true,
        .hint8_o_proj = true,
        .joined_shared_gu = true,
        .coop_moe = true,
        .transient_hint4l_unpack = false,
        .nax_qsa = true,
        .affine_embed = false,
    };

    pub fn fromWeights(weights: *const model_weights.LoadedQwen4Weights, supports_nax: bool) FastWeightCaps {
        const isHintHcBlock = struct {
            fn ok(hc: model_weights.HcTensorBlock, need_inj: bool) bool {
                if (need_inj and hc.inject_t == null) return false;
                if (hc.down == .hint8 and hc.up == .hint8) {
                    return hc.up_jhs_q != null and hc.up_jhs_s != null;
                }
                const hq = hcQuantForHintLinear(hc.down) orelse return false;
                return hq != .hint8 and hcQuantForHintLinear(hc.up) == hq;
            }
        }.ok;
        var caps: FastWeightCaps = .{
            .joined_hc = weights.layers.len > 0 and isHintHcBlock(weights.final_mixer, false),
            .joined_gdn = weights.gdn_q_scale_bf16 != null and weights.gdn_k_scale_bf16 != null,
            .joined_qkvi = true,
            .hint8_o_proj = true,
            .joined_shared_gu = weights.layers.len > 0,
            .coop_moe = weights.layers.len > 0,
            .oq4e_compact_moe = supports_nax and weights.layers.len > 0 and weights.sigtab_bf16 != null,
            .transient_hint4l_unpack = false,
            .nax_qsa = supports_nax,
            .affine_embed = weights.embed_tokens == .affine,
            .affine_q8_hc = weights.layers.len > 0 and weights.sigtab_bf16 != null and
                isAffineQ8HcBlock(weights.final_mixer, false),
            .ple_scale = weights.ple_scale != null,
            .packed_trunk = weights.lm_head == .hint_v2 or
                weights.final_mixer.down == .hint_v2 or weights.final_mixer.up == .hint_v2,
            .mtp_legacy_hc = if (weights.mtp) |mw_mtp|
                (mw_mtp.hc_attn.down != .hint8 or mw_mtp.hc_attn.up != .hint8 or
                    mw_mtp.hc_mlp.down != .hint8 or mw_mtp.hc_mlp.up != .hint8 or
                    mw_mtp.mixer.down != .hint8 or mw_mtp.mixer.up != .hint8)
            else
                false,
        };
        for (weights.layers) |lw| {
            const hc_ok = isHintHcBlock(lw.hc_attn, true) and isHintHcBlock(lw.hc_mlp, true);
            if (!hc_ok) caps.joined_hc = false;

            const affine_hc_ok = isAffineQ8HcBlock(lw.hc_attn, true) and
                isAffineQ8HcBlock(lw.hc_mlp, true);
            if (!affine_hc_ok) caps.affine_q8_hc = false;

            if (lw.hc_attn.down == .hint_v2 or lw.hc_attn.up == .hint_v2 or
                lw.hc_mlp.down == .hint_v2 or lw.hc_mlp.up == .hint_v2 or
                lw.moe.shared_down == .hint_v2 or lw.moe.shared_gate == .hint_v2 or lw.moe.shared_up == .hint_v2 or
                (if (lw.moe.shared_gate_up) |sgu| sgu == .hint_v2 else false) or
                (if (lw.ple) |pw|
                    (if (pw.joined_kv) |jk| jk == .hint_v2 else false) or pw.key_proj == .hint_v2 or pw.value_proj == .hint_v2
                else
                    false))
            {
                caps.packed_trunk = true;
            }
            switch (lw.attn) {
                .linear => |g| {
                    if (g.out_proj == .hint_v2 or (if (g.in_proj_qkvz) |w| w == .hint_v2 else false) or g.in_proj_qkv == .hint_v2 or g.in_proj_z == .hint_v2) {
                        caps.packed_trunk = true;
                    }
                    if (g.in_proj_qkvz == null or g.in_proj_ab == null) caps.joined_gdn = false;
                    if (Oq4eJoinedM1Policy.supportsGdn(g)) caps.oq4e_joined_gdn_m1 = true;
                },
                .full => |f| {
                    if (f.o_proj == .hint_v2 or (if (f.joined_qkvi) |w| w == .hint_v2 else false) or f.q_proj == .hint_v2 or f.k_proj == .hint_v2 or f.v_proj == .hint_v2 or f.idx_qk == .hint_v2) {
                        caps.packed_trunk = true;
                    }
                    if (f.joined_qkvi == null) caps.joined_qkvi = false;
                    if (!isHintTrunkLinear(f.o_proj)) caps.hint8_o_proj = false;
                    if (Oq4eJoinedM1Policy.supportsAttn(f)) caps.oq4e_joined_attn_m1 = true;
                },
            }

            if (lw.moe.shared_gate_up == null or !isHintTrunkLinear(lw.moe.shared_gate_up.?) or !isHintTrunkLinear(lw.moe.shared_down)) {
                caps.joined_shared_gu = false;
            }

            const moe_ok = switch (lw.moe.experts) {
                .hint8 => |e| e.gu_s_enb != null and e.dn_s_enb != null,
                .hint4l => |e| blk_h4: {
                    const has_scales = e.gu_s_enb != null and e.dn_s_enb != null;
                    if (has_scales and (e.gu_w_i8 == null or e.dn_w_i8 == null)) {
                        caps.transient_hint4l_unpack = true;
                    }
                    break :blk_h4 has_scales;
                },
                .hint_v2 => |e| blk_v2_16: {
                    const has_scales = e.gu_s_enb != null and e.dn_s_enb != null;
                    if (has_scales) caps.transient_hint4l_unpack = true;
                    caps.hint4v2_experts = true;
                    break :blk_v2_16 has_scales;
                },
                else => false,
            };
            if (!moe_ok) caps.coop_moe = false;
            if (!isOq4eCompactMoeCapable(supports_nax, lw.moe.experts, weights.sigtab_bf16 != null)) {
                caps.oq4e_compact_moe = false;
            }
        }
        caps.group_hc = weights.group_hc and supports_nax and caps.joined_hc and !caps.packed_trunk;
        return caps;
    }
};

pub const StepScratchSpec = struct {
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens_in_step: u32,
    qsa_nb: u32,
    gdn_hv: u32,
    gdn_hk: u32,
    gdn_dk: u32,
    sh_inter: u32,
    ple_emb_dim: u32,
    ple_k_size: u32,
    has_ple: bool,
    ple_n_heads: u32,
    ple_ngram_size: u32,
    emit_logits: bool,
    fast_caps: FastWeightCaps = .{},
    prefill_router: route.PrefillRouter = route.DEFAULT_PREFILL_ROUTER,
    has_persistent_qsa_pool_q: bool = false,
    hint4l_thresholds: ?Hint4lThresholds = null,
    gpu_cores: u32 = 0,
    /// Maximum concurrent decode batch size sized in `ScratchPeak` (`1` keeps single-slot sizing bit-identical).
    max_decode_batch: u32 = 1,
    /// Opt-in `MLX_SERVE_QWEN4_GROUP_EXPERTS=1`: allocates 6 small `PHASE_MOE` buffers for
    /// `>= 24`-row batched-decode HINT4v2 RegDirect experts (`0` bytes when off).
    group_experts_regdirect: bool = false,
    /// Opt-in `MLX_SERVE_QWEN4_GROUP_Q2_HEAD=1`: allocates 6 `PHASE_MOE` buffers for
    /// `>= 16`-row batched greedy Q2-G64 + HINT8 rerank LM head (`0` bytes when off).
    group_q2_head: bool = false,
};

fn alignUp4096(v: u64) u64 {
    return (v + 4095) & ~@as(u64, 4095);
}

/// Rows of the first launch of the verify GDN step when it runs a HINT prompt piece; a second launch takes the rest.
/// Null for the row counts that have a GDN path of their own.
fn gdnPieceFirstRows(rows: u32) ?u32 {
    const step_max = turbonax_gdn.gdn_unified.STEP_MAX_TL;
    comptime std.debug.assert(step_kernels.DENSE_GEMV_MAX_ROWS <= 2 * step_max);
    if (rows < 2 or rows > step_kernels.DENSE_GEMV_MAX_ROWS) return null;
    if (turbonax_gdn.gdn_unified.isServedDecodeTl(rows)) return null;
    return if (rows <= step_max) rows else (rows + 1) / 2;
}

test "forward_dataflow: every HINT prompt piece without its own GDN path splits into served verify launches" {
    for (1..65) |rows_usize| {
        const rows: u32 = @intCast(rows_usize);
        const own_path = turbonax_gdn.gdn_unified.isServedDecodeTl(rows) or rows > step_kernels.DENSE_GEMV_MAX_ROWS;
        const first = gdnPieceFirstRows(rows) orelse {
            try std.testing.expect(own_path);
            continue;
        };
        try std.testing.expect(!own_path);
        try std.testing.expect(turbonax_gdn.gdn_unified.isServedVerifyTl(first));
        if (first < rows) try std.testing.expect(turbonax_gdn.gdn_unified.isServedVerifyTl(rows - first));
    }
}

test "forward_dataflow: prompt ends change from BF16 to INT8 activations after 12 rows, whatever one turbonax launch takes" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    const profile = decoder_profile.DecoderProfile.resolveFromConfig(.hint8, cfg);
    for ([_]u32{ 12, 13, 16 }) |rows| {
        const int8 = rows > 12;
        try testing.expectEqual(int8, linear_dispatch.trunkLinearNeedsUnpack(rows));
        try testing.expectEqual(int8, QsaServingPolicy.useMainAttnGateMulQuantPrefill(rows));
        try testing.expectEqual(
            if (int8) profile.prefill_act_epilogue else profile.decode_act_epilogue,
            profile.actEpilogueForRows(rows),
        );
        try testing.expectEqual(int8, gdnPieceFirstRows(rows) == null);
        const sp = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .prefill,
            .tokens_in_step = rows,
            .qsa_nb = 8192,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 2048,
            .ple_k_size = 6,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 5,
            .emit_logits = true,
            .fast_caps = FastWeightCaps.all_fast,
        });
        try testing.expectEqual(int8, sp.plan.slots[sp.gdn_ab].enabled);
    }
    try testing.expect(profile.prefill_act_epilogue != profile.decode_act_epilogue);
}

fn selectQsaPackedPolicy(m: u32, nb: u32) turbonax_qsa.SelectPackedPolicy {
    if (nb <= 4096 and m <= 256) return .f16_t128_k512_d8;
    if (nb <= 8192) return .f16_t512_k512_d8;
    return .f16_t512_k512_d11;
}

/// SLC-resident cap on `qsa_scores` scratch allocation (`48 MiB`, ~0.5-0.6x usable SLC),
/// keeping `ScoreI8 -> SelectPacked` SLC-resident (32 MiB at 1M alongside 32 MiB `pool_q`),
/// eliminating ~1.95 GiB peak scratch bloat, and preventing signed 32-bit element overflow.
pub const QSA_SCORE_MAX_BYTES: u64 = 48 * 1024 * 1024;

/// Minimum step row count where BF16 `embed_tokens` gathers on GPU via `qs.ops.embedTakeTile`
/// instead of host `@memcpy` (eliminating multi-hundred-MiB CPU stalls on prefill while keeping
/// tiny 16-128 KiB decode/verify gathers zero-dispatch on CPU).
pub const GPU_EMBED_TAKE_MIN_M: u32 = 64;

/// Minimum tiled QSA score query rows for a device with `gpu_cores` GPU cores:
/// never fewer rows than the GPU has cores, rounded up to a multiple of 64 (min 64).
/// On GPUs with `<= 64` cores (or unknown `0`), stays `64` (identical to baseline everywhere).
/// On 80-core M5 Ultra, returns `128`, lifting only `nb > 131,072` above 512K (`64 MiB` at 1M)
/// while leaving every length `<= 512K` untouched on all Macs.
pub fn qsaScoreCoreFloorRows(gpu_cores: u32) u32 {
    if (gpu_cores <= 64) return 64;
    return ((gpu_cores + 63) / 64) * 64;
}

/// Computes the query sub-chunk row count `tile_rows <= m` for `qsa_scores` allocation so that
/// `tile_rows * qsa_nb * elem_bytes <= QSA_SCORE_MAX_BYTES` (or, on the measured NAX `.float16`
/// score path, at least `qsaScoreCoreFloorRows(gpu_cores)` when `m` is large enough so every GPU
/// core gets work) and `tile_rows * qsa_nb <= maxInt(i32)`.
/// Non-NAX `.float32` score paths keep the `64`-row floor so M2/M3 Ultra stay identical to trunk.
/// Whenever tiling is required (`tile_rows < m`), aligns `tile_rows` down to a multiple of 64
/// matching `QsaScoreI8NaxCore`'s 64-row threadgroup boundaries for 0-ULP bit-exact equivalence.
pub fn computeQsaScoreTileRows(m: u32, qsa_nb: u32, dtype: qs.DType, gpu_cores: u32) u32 {
    if (m <= 1 or qsa_nb == 0) return @max(m, 1);
    const elem_bytes: u64 = @max(dtype.byteSize(), 1);
    const max_elems_i32: u64 = @as(u64, std.math.maxInt(i32));
    const max_elems: u64 = @min(QSA_SCORE_MAX_BYTES / elem_bytes, max_elems_i32);
    if (@as(u64, m) * @as(u64, qsa_nb) <= max_elems) return m;
    const raw_rows: u64 = max_elems / @as(u64, qsa_nb);
    const aligned: u64 = (raw_rows / 64) * 64;
    const core_floor: u64 = if (dtype == .float16) @as(u64, qsaScoreCoreFloorRows(gpu_cores)) else 64;
    const floor_rows: u64 = @min(@as(u64, m), core_floor);
    const max_rows_i32: u64 = @max(max_elems_i32 / @as(u64, qsa_nb), 1);
    return @intCast(@min(@max(aligned, floor_rows), max_rows_i32));
}

/// Runtime sub-chunk row count for a step with `nb_after <= qsa_nb` active history blocks inside
/// an allocated `qsa_scores` buffer of `buf_elems` elements.
pub fn computeQsaScoreRuntimeTileRows(m: u32, nb_after: u32, buf_elems: usize) u32 {
    if (m <= 1 or nb_after == 0) return @max(m, 1);
    const max_elems: u64 = @min(@as(u64, buf_elems), @as(u64, std.math.maxInt(i32)));
    if (@as(u64, m) * @as(u64, nb_after) <= max_elems) return m;
    const raw_rows: u64 = max_elems / @as(u64, nb_after);
    const aligned: u64 = (raw_rows / 64) * 64;
    return @intCast(@max(aligned, @min(@as(u64, m), 64)));
}

/// Tiles NAX INT8 QSA scoring (`encodeScoreI8` with `q_row_off = r0`) and top-K block selection
/// (`encodeSelectPacked`) across query sub-chunks bounded by `qsa_scores.elemCount()`.
/// Executes in a single launch pair whenever `m * nb_after <= qsa_scores.elemCount()`.
pub fn encodeQsaScoreSelectTiledNax(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    qsa_q_q: qs.Tensor,
    qsa_q_s: qs.Tensor,
    pool_q_act: qs.Tensor,
    pool_s_act: qs.Tensor,
    qsa_scores: qs.Tensor,
    qsa_ids: qs.Tensor,
    ids_3d: qs.Tensor,
    m_u32: u32,
    nb_after: u32,
    block_topk: u32,
    kv_pos: u32,
) DataflowError!void {
    const tile_cap: u32 = computeQsaScoreRuntimeTileRows(m_u32, nb_after, qsa_scores.elemCount());
    const sel_policy = selectQsaPackedPolicy(m_u32, nb_after);
    var r0: u32 = 0;
    while (r0 < m_u32) {
        const tile_rows: u32 = @min(tile_cap, m_u32 - r0);
        const scores_f16 = try viewAs(qsa_scores, &.{ 1, @intCast(tile_rows), @intCast(nb_after) }, .float16);
        const ids_tile_3d = if (r0 == 0 and tile_rows == m_u32)
            ids_3d
        else
            try viewAs(try qsa_ids.advanceBytes(@as(usize, r0) * @as(usize, block_topk) * 4), &.{ 1, @intCast(tile_rows), @intCast(block_topk) }, .int32);
        _ = try turbonax_qsa.encodeScoreI8(dev, pcache.raw, enc, .{
            .q_q = qsa_q_q,
            .q_s = qsa_q_s,
            .pool_q = pool_q_act,
            .pool_s = pool_s_act,
            .out = scores_f16,
            .q_row_off = r0,
            .causal_off = @intCast(kv_pos + r0),
            .causal_ratio = 4,
        });
        enc.memoryBarrierBuffers();

        _ = try fc_dispatch.encodeQsaSelectPacked(dev, pcache, enc, .{
            .scores = scores_f16,
            .ids = ids_tile_3d,
            .q_offset = @intCast(kv_pos + r0),
            .ratio = 4,
            .policy = sel_policy,
        });
        enc.memoryBarrierBuffers();
        r0 += tile_rows;
    }
}

/// RMSNorm + RoPE of the sparse-attention index query `[M, H, D]` -> `[1, H, M, D]`, for the
/// path without a fused prep kernel. The norm rounds to BF16 once, as the fused kernels do.
pub fn encodeIndexQueryNormRope(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    q_raw: qs.Tensor,
    norm_w: qs.Tensor,
    q_norm: qs.Tensor,
    q_rot: qs.Tensor,
    m: i32,
    n_heads: i32,
    head_dim: i32,
    rope_dims: u32,
    rope_theta: f32,
    eps: f32,
    offset: i32,
) DataflowError!void {
    const flat = [_]i32{ m * n_heads, head_dim };
    try qs_ops.ops.rmsNorm(dev, pcache, enc, try viewAs(q_raw, &flat, .bfloat16), norm_w, try viewAs(q_norm, &flat, .bfloat16), eps, .fast_lossless);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.rope(dev, pcache, enc, viewBhsdFromMhd(q_norm, m, n_heads, head_dim), q_rot, rope_dims, false, rope_theta, 1.0, offset, .mlx);
}

/// Tiles BF16 fallback QSA scoring (`encodeQsaScore` F32) and top-K block selection
/// (`encodeQsaSelectTopK`) across query sub-chunks bounded by `qsa_scores.elemCount()`,
/// staging per-head query slices into `qsa_q_staging` only when `tile_cap < m_u32`.
pub fn encodeQsaScoreSelectTiledBf16Fallback(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    qsa_q_rot: qs.Tensor,
    qsa_q_staging: ?qs.Tensor,
    k_pool_active: qs.Tensor,
    qsa_scores: qs.Tensor,
    qsa_ids: qs.Tensor,
    ids_active: qs.Tensor,
    qsa_nh: u32,
    qsa_hd: u32,
    qsa_blk_sz: u32,
    m_u32: u32,
    nb_after: u32,
    block_topk: u32,
    kv_pos: u32,
) DataflowError!void {
    const m: i32 = @intCast(m_u32);
    const fb_tile_cap: u32 = computeQsaScoreRuntimeTileRows(m_u32, nb_after, qsa_scores.elemCount());
    var fb_r0: u32 = 0;
    while (fb_r0 < m_u32) {
        const tile_rows: u32 = @min(fb_tile_cap, m_u32 - fb_r0);
        const scores_tile = try viewAs(qsa_scores, &.{ @intCast(tile_rows), @intCast(nb_after) }, .float32);
        const ids_tile = if (fb_r0 == 0 and tile_rows == m_u32)
            ids_active
        else
            try viewAs(try qsa_ids.advanceBytes(@as(usize, fb_r0) * @as(usize, block_topk) * 4), &.{ @intCast(tile_rows), @intCast(block_topk) }, .int32);
        const q_tile = if (fb_r0 == 0 and tile_rows == m_u32)
            try viewAs(qsa_q_rot, &.{ @intCast(qsa_nh), m, @intCast(qsa_hd) }, .bfloat16)
        else blk_qt: {
            const qt = try viewAs(qsa_q_staging.?, &.{ @intCast(qsa_nh), @intCast(tile_rows), @intCast(qsa_hd) }, .bfloat16);
            for (0..qsa_nh) |nh_i| {
                const src_off = (@as(usize, nh_i) * @as(usize, m_u32) + @as(usize, fb_r0)) * @as(usize, qsa_hd) * 2;
                const dst_off = (@as(usize, nh_i) * @as(usize, tile_rows)) * @as(usize, qsa_hd) * 2;
                try qs_ops.ops.copyStrided(
                    dev,
                    pcache.raw,
                    enc,
                    try viewAs(try qsa_q_rot.advanceBytes(src_off), &.{ @intCast(tile_rows), @intCast(qsa_hd) }, .bfloat16),
                    try viewAs(try qt.advanceBytes(dst_off), &.{ @intCast(tile_rows), @intCast(qsa_hd) }, .bfloat16),
                );
            }
            enc.memoryBarrierBuffers();
            break :blk_qt qt;
        };
        _ = try turbonax_qsa.bf16.encodeQsaScore(dev, pcache.raw, enc, .{
            .q_idx = q_tile,
            .k_pool = k_pool_active,
            .scores = scores_tile,
        }, .{ .blk_size = qsa_blk_sz, .q_offset = kv_pos + fb_r0, .is_causal = true });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.bf16.encodeQsaSelectTopK(dev, pcache.raw, enc, .{
            .scores = scores_tile,
            .ids = ids_tile,
        }, .{ .q_offset = @intCast(kv_pos + fb_r0), .ratio = qsa_blk_sz });
        enc.memoryBarrierBuffers();
        fb_r0 += tile_rows;
    }
}

/// Minimum token count for transient per-layer HINT4L -> INT8 unpack (`MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M=512`).
/// Below 512 tokens, packed 4-bit HINT4L decode (`M <= 3`) or direct 4-bit HINT4L W4A16 MoE (`4 <= M < 512`)
/// avoids unpacking all 256 experts x 40 layers (~30.72 GiB writes) on short prompts like `s66`.
/// The variable is for tests: above 512, a step of 512 rows or more has no `lin_rot` buffer and takes a slower path.
pub const HINT4L_UNPACK_MIN_M: u32 = 512;

/// Per-executor snapshot of HINT4L MoE unpack / inline-kernel thresholds (read once in
/// `MetalExecutor.init()` so decode/verify hot paths perform zero `getenv` calls and zero
/// process-wide global caching).
pub const Hint4lThresholds = struct {
    unpack_min_m: u32 = HINT4L_UNPACK_MIN_M,
    inline_s1_max_m: u32 = HINT4L_INLINE_S1_MAX_M,
    inline_s2_max_m: u32 = HINT4L_INLINE_S2_MAX_M,

    pub fn fromEnv() Hint4lThresholds {
        return .{
            .unpack_min_m = configuredUnpackMinM(),
            .inline_s1_max_m = configuredInlineS1MaxM(),
            .inline_s2_max_m = configuredInlineS2MaxM(),
        };
    }
};

/// Single-owner Coop/unpack minimum token threshold shared by `buildScratchBufferPlan`,
/// `initLayerUnpackOverlap`, and `encodeBlockMoe` so scratch planning and dispatch never diverge:
///   - HINT4v2 (`is_v2 == true`): always `model_weights.HINT4V2_INLINE_MIN_M` (`512`), ignoring
///     `MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M` (both `< 512` and `> 512`).
///   - HINT4L (`is_v2 == false`): `hint4l_unpack_min_m` (default `512`, env-overridable for tests).
pub fn effectiveHint4CoopMinM(is_v2: bool, hint4l_unpack_min_m: u32) u32 {
    return if (is_v2) model_weights.HINT4V2_INLINE_MIN_M else hint4l_unpack_min_m;
}

pub fn configuredUnpackMinM() u32 {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M") orelse return HINT4L_UNPACK_MIN_M;
    const s = std.mem.sliceTo(raw, 0);
    if (s.len == 0) return HINT4L_UNPACK_MIN_M;
    return std.fmt.parseInt(u32, s, 10) catch HINT4L_UNPACK_MIN_M;
}

/// Maximum token count for bit-identical inline 4-bit HINT4L-G16 Coop Stage-1 (`turbonax` #82 K-outer
/// `ko32_f2 <= 2048`, `ko64_f1 2049..5120`), eliminating the 512 MiB/layer transient `gate_up` unpack pass
/// while keeping `dn` unpack overlapped with Stage 1 and existing Stage-2 DET5 0-ULP bit-identical.
pub const HINT4L_INLINE_S1_MAX_M: u32 = turbonax_nax_int8.STAGE1_HINT4L_DOMAIN.max_m;

pub fn configuredInlineS1MaxM() u32 {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_H4L_INLINE_S1_MAX_M") orelse return HINT4L_INLINE_S1_MAX_M;
    const s = std.mem.sliceTo(raw, 0);
    if (s.len == 0) return HINT4L_INLINE_S1_MAX_M;
    const parsed = std.fmt.parseInt(u32, s, 10) catch return HINT4L_INLINE_S1_MAX_M;
    return @min(parsed, turbonax_nax_int8.STAGE1_HINT4L_DOMAIN.max_m);
}

pub fn shouldUseInlineHint4lStage1(m_u32: u32, cfg: config.Config, inline_max_m: u32) bool {
    const dom = turbonax_nax_int8.STAGE1_HINT4L_DOMAIN;
    const eff_max = @min(inline_max_m, dom.max_m);
    return m_u32 >= dom.min_m and
        m_u32 <= eff_max and
        cfg.num_experts >= dom.min_e and
        cfg.num_experts <= dom.max_e;
}

/// Maximum token count for bit-identical inline 4-bit HINT4L-G16 Coop Stage-2 DET5 (`turbonax` #75,
/// `512..7168`), eliminating the 256 MiB/layer transient `dn` unpack pass (`-8.4` to `-16.0 ms` / 40L
/// on M5 Ultra). `bm32` wins up to `1,004` rows; `bm64` wins above `1,004` rows.
pub const HINT4L_INLINE_S2_MAX_M: u32 = turbonax_nax_int8.STAGE2_HINT4L_BM64_DOMAIN.max_m;
pub const HINT4L_INLINE_S2_BM32_MAX_M: u32 = 1004;

pub fn configuredInlineS2MaxM() u32 {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_H4L_INLINE_S2_MAX_M") orelse return HINT4L_INLINE_S2_MAX_M;
    const s = std.mem.sliceTo(raw, 0);
    if (s.len == 0) return HINT4L_INLINE_S2_MAX_M;
    const parsed = std.fmt.parseInt(u32, s, 10) catch return HINT4L_INLINE_S2_MAX_M;
    return @min(parsed, turbonax_nax_int8.STAGE2_HINT4L_BM64_DOMAIN.max_m);
}

pub fn shouldUseInlineHint4lStage2(m_u32: u32, cfg: config.Config, inline_max_m: u32) bool {
    const dom = turbonax_nax_int8.STAGE2_HINT4L_BM64_DOMAIN;
    const eff_max = @min(inline_max_m, dom.max_m);
    return m_u32 >= dom.min_m and
        m_u32 <= eff_max and
        cfg.num_experts >= dom.min_e and
        cfg.num_experts <= dom.max_e;
}

pub fn selectInlineHint4lStage2Variant(m_u32: u32) turbonax_nax_int8.moe_coop_b256.Stage2BmVariant {
    return if (m_u32 <= HINT4L_INLINE_S2_BM32_MAX_M) .bm32 else .bm64;
}

/// The row count that chooses the kernels of the router and the experts. A batch goes by the rows of one launch: from
/// 17 rows on, the row count of the step would choose the prompt kernels, whose bits depend on the other rows.
fn moeLaunchRows(regime: forward_plan.ExecRegime, rows: u32) u32 {
    return if (regime == .decode_batch and rows <= step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS) step_kernels.BatchGroupPolicy.launchRows(rows) else rows;
}

test "forward_dataflow: a batch of 17 to 32 rows plans the step kernels for all its rows, a prompt piece does not" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    for ([_]u32{ 16, 17, 24, 32 }) |rows| {
        for ([_]forward_plan.ExecRegime{ .decode_batch, .prefill }) |regime| {
            const sp = buildScratchBufferPlan(.{
                .cfg = cfg,
                .active_route = .hint8,
                .regime = regime,
                .tokens_in_step = rows,
                .qsa_nb = 8192,
                .gdn_hv = 32,
                .gdn_hk = 16,
                .gdn_dk = 128,
                .sh_inter = 512,
                .ple_emb_dim = 2048,
                .ple_k_size = 6,
                .has_ple = true,
                .ple_n_heads = 16,
                .ple_ngram_size = 5,
                .emit_logits = true,
                .fast_caps = FastWeightCaps.all_fast,
            });
            const slots = sp.plan.slots;
            const steps = regime == .decode_batch or rows == 16;
            try testing.expectEqual(steps, slots[sp.r_logits_bf16].enabled);
            try testing.expectEqual(steps, slots[sp.moe_u_act].enabled);
            try testing.expectEqual(!steps, slots[sp.hyb_y2].enabled);
            if (regime != .decode_batch) continue;
            const per_row: u64 = 8 * 512 + 512;
            try testing.expectEqual(rows * per_row * 2, slots[sp.moe_u_act].elemBytes());
            try testing.expectEqual(rows * per_row * 4, slots[sp.moe_u_sw_f32].elemBytes());
            try testing.expectEqual(@as(u64, rows) * 4 * 256 * 4, slots[sp.hc_down_part_f32].elemBytes());
            try testing.expect(slots[sp.oq4e_sdpa_maxs].enabled);
        }
    }
}

test "forward_dataflow: only a group step of 17 to 32 rows with the switch plans the hyper connections in one launch" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    for ([_]u32{ 1, 2, 8, 16, 17, 24, 32 }) |rows| {
        for ([_]forward_plan.ExecRegime{ .decode_batch, .prefill, .tree_verify }) |regime| {
            for ([_]bool{ false, true }) |on| {
                var caps = FastWeightCaps.all_fast;
                caps.group_hc = on;
                const sp = buildScratchBufferPlan(.{
                    .cfg = cfg,
                    .active_route = .hint8,
                    .regime = regime,
                    .tokens_in_step = rows,
                    .qsa_nb = 8192,
                    .gdn_hv = 32,
                    .gdn_hk = 16,
                    .gdn_dk = 128,
                    .sh_inter = 512,
                    .ple_emb_dim = 2048,
                    .ple_k_size = 6,
                    .has_ple = true,
                    .ple_n_heads = 16,
                    .ple_ngram_size = 5,
                    .emit_logits = true,
                    .fast_caps = caps,
                });
                const slots = sp.plan.slots;
                const one_launch = on and regime == .decode_batch and rows >= 17;
                try testing.expectEqual(one_launch, slots[sp.hc_group_xq_i8].enabled);
                try testing.expectEqual(one_launch, slots[sp.hc_group_xs_f32].enabled);
                try testing.expectEqual(one_launch, slots[sp.hc_act_q_i8].enabled);
                // Only one of the two paths has scratch.
                try testing.expectEqual(!one_launch, slots[sp.hc_down_part_f32].enabled);
                if (!one_launch) continue;
                const split_k: u64 = turbonax_hc.legacy_hc.smallMDownPolicy(rows).split_k;
                try testing.expectEqual(split_k * rows * 256 * 2, slots[sp.hc_down_part_f16].elemBytes());
                try testing.expectEqual(@as(u64, rows) * 8192, slots[sp.hc_group_xq_i8].elemBytes());
                try testing.expectEqual(@as(u64, rows) * 32 * 4, slots[sp.hc_group_xs_f32].elemBytes());
            }
        }
    }
}

test "forward_dataflow: MLX_SERVE_QWEN4_GROUP_EXPERTS=1 enables RegDirect scratch only on decode_batch >= 24" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    var h4v2_caps = FastWeightCaps.all_fast;
    h4v2_caps.hint4v2_experts = true;
    for ([_]bool{ false, true }) |enabled| {
        for ([_]forward_plan.ExecRegime{ .decode_batch, .prefill, .tree_verify }) |regime| {
            for ([_]u32{ 1, 16, 23, 24, 32, 64, 65, 96, 128 }) |rows| {
                const sp = buildScratchBufferPlan(.{
                    .cfg = cfg,
                    .active_route = .hint8,
                    .regime = regime,
                    .tokens_in_step = rows,
                    .qsa_nb = 8192,
                    .gdn_hv = 32,
                    .gdn_hk = 16,
                    .gdn_dk = 128,
                    .sh_inter = 512,
                    .ple_emb_dim = 2048,
                    .ple_k_size = 6,
                    .has_ple = true,
                    .ple_n_heads = 16,
                    .ple_ngram_size = 5,
                    .emit_logits = true,
                    .fast_caps = h4v2_caps,
                    .group_experts_regdirect = enabled,
                });
                const slots = sp.plan.slots;
                const want = enabled and regime == .decode_batch and rows >= 24;
                const want_two_pass = want and rows > 64;
                try testing.expectEqual(want, slots[sp.regdir_sorted_pair].enabled);
                try testing.expectEqual(want, slots[sp.regdir_rmap].enabled);
                try testing.expectEqual(want, slots[sp.regdir_inv_pair].enabled);
                try testing.expectEqual(want, slots[sp.regdir_tiles].enabled);
                try testing.expectEqual(want, slots[sp.regdir_tile_meta].enabled);
                try testing.expectEqual(want_two_pass, slots[sp.regdir_local_rank].enabled);
                try testing.expectEqual(want_two_pass, slots[sp.regdir_block_hist].enabled);
                try testing.expectEqual(want, slots[sp.regdir_y2].enabled);
                if (!enabled) {
                    const base = buildScratchBufferPlan(.{
                        .cfg = cfg,
                        .active_route = .hint8,
                        .regime = regime,
                        .tokens_in_step = rows,
                        .qsa_nb = 8192,
                        .gdn_hv = 32,
                        .gdn_hk = 16,
                        .gdn_dk = 128,
                        .sh_inter = 512,
                        .ple_emb_dim = 2048,
                        .ple_k_size = 6,
                        .has_ple = true,
                        .ple_n_heads = 16,
                        .ple_ngram_size = 5,
                        .emit_logits = true,
                        .fast_caps = h4v2_caps,
                    });
                    try testing.expectEqual(base.plan.exactBytes(), sp.plan.exactBytes());
                }
            }
        }
    }
    // Non-HINT4v2 and packed-trunk models must allocate 0 RegDirect scratch even when enabled.
    var packed_caps = h4v2_caps;
    packed_caps.packed_trunk = true;
    for ([_]FastWeightCaps{ FastWeightCaps.all_fast, packed_caps }) |caps| {
        const sp_on = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .decode_batch,
            .tokens_in_step = 32,
            .qsa_nb = 8192,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 2048,
            .ple_k_size = 6,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 5,
            .emit_logits = true,
            .fast_caps = caps,
            .group_experts_regdirect = true,
        });
        const sp_off = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .decode_batch,
            .tokens_in_step = 32,
            .qsa_nb = 8192,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 2048,
            .ple_k_size = 6,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 5,
            .emit_logits = true,
            .fast_caps = caps,
            .group_experts_regdirect = false,
        });
        try testing.expect(!sp_on.plan.slots[sp_on.regdir_y2].enabled);
        try testing.expectEqual(sp_off.plan.exactBytes(), sp_on.plan.exactBytes());
    }
    // Hybrid packed-trunk (e.g. hint_v2 LM head) + hint4v2 experts + hint8 shared expert with GROUP_EXPERTS=1:
    // plan allocates no regdir_* slots, and dispatch gates on `sc.regdir_y2 != null` so it never mismatches.
    var hybrid_caps = h4v2_caps;
    hybrid_caps.packed_trunk = true;
    hybrid_caps.joined_shared_gu = true;
    const sp_hybrid = buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .decode_batch,
        .tokens_in_step = 32,
        .qsa_nb = 8192,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 6,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 5,
        .emit_logits = true,
        .fast_caps = hybrid_caps,
        .group_experts_regdirect = true,
    });
    try testing.expect(!sp_hybrid.plan.slots[sp_hybrid.regdir_y2].enabled);
    try testing.expect(!sp_hybrid.plan.slots[sp_hybrid.regdir_sorted_pair].enabled);
    // Red-first dispatch-side check: even with hint4v2 experts, NAX, hint8 shared, and switch ON,
    // an absent plan slot (`has_plan_slot = false`) MUST NOT dispatch RegDirect or Q2 head.
    try testing.expect(!shouldDispatchGroupRegdirect(false, .decode_batch, .hint4v2_s16d16, 32, true, true, true, cfg, 512));
    try testing.expect(shouldDispatchGroupRegdirect(true, .decode_batch, .hint4v2_s16d16, 32, true, true, true, cfg, 512));
    try testing.expect(!shouldDispatchGroupQ2Head(false, .hint8, 32, 1, true, true, true));
    try testing.expect(shouldDispatchGroupQ2Head(true, .hint8, 32, 1, true, true, true));
}

test "forward_dataflow: MLX_SERVE_QWEN4_GROUP_Q2_HEAD=1 enables Q2 LM scratch only on decode_batch >= 16" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    for ([_]bool{ false, true }) |enabled| {
        for ([_]forward_plan.ExecRegime{ .decode_batch, .prefill, .tree_verify }) |regime| {
            for ([_]u32{ 1, 12, 15, 16, 24, 32, 64, 96, 128 }) |rows| {
                const sp = buildScratchBufferPlan(.{
                    .cfg = cfg,
                    .active_route = .hint8,
                    .regime = regime,
                    .tokens_in_step = rows,
                    .qsa_nb = 8192,
                    .gdn_hv = 32,
                    .gdn_hk = 16,
                    .gdn_dk = 128,
                    .sh_inter = 512,
                    .ple_emb_dim = 2048,
                    .ple_k_size = 6,
                    .has_ple = true,
                    .ple_n_heads = 16,
                    .ple_ngram_size = 5,
                    .emit_logits = true,
                    .fast_caps = FastWeightCaps.all_fast,
                    .group_q2_head = enabled,
                });
                const slots = sp.plan.slots;
                const want = enabled and regime == .decode_batch and rows >= 16;
                try testing.expectEqual(want, slots[sp.q2_lm_x_rot_f16].enabled);
                try testing.expectEqual(want, slots[sp.q2_lm_out_v].enabled);
                try testing.expectEqual(want, slots[sp.q2_lm_out_i].enabled);
                try testing.expectEqual(want, slots[sp.q2_lm_out_max].enabled);
                try testing.expectEqual(want, slots[sp.q2_lm_out_sum].enabled);
                try testing.expectEqual(want, slots[sp.q2_lm_top_lps].enabled);
                if (!enabled) {
                    const base = buildScratchBufferPlan(.{
                        .cfg = cfg,
                        .active_route = .hint8,
                        .regime = regime,
                        .tokens_in_step = rows,
                        .qsa_nb = 8192,
                        .gdn_hv = 32,
                        .gdn_hk = 16,
                        .gdn_dk = 128,
                        .sh_inter = 512,
                        .ple_emb_dim = 2048,
                        .ple_k_size = 6,
                        .has_ple = true,
                        .ple_n_heads = 16,
                        .ple_ngram_size = 5,
                        .emit_logits = true,
                        .fast_caps = FastWeightCaps.all_fast,
                    });
                    try testing.expectEqual(base.plan.exactBytes(), sp.plan.exactBytes());
                }
            }
        }
    }
}

fn hasCoopB256Moe(active_route: route.ActiveRoute, tokens_in_step: u32, cfg: config.Config) bool {
    return active_route == .hint8 and
        tokens_in_step > turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M and
        tokens_in_step <= model_weights.COOP_B256_MAX_SERVED_ROWS and
        cfg.num_experts == turbonax_nax_int8.prefill_route_sort.E_DIM;
}

/// Shared shape predicate for the 5-wave small-M (`1 <= M <= ROUTER_MAX_M`) HINT8 trunk MoE path.
/// Matches the served HINT8 plugin's activation precision 1:1 across `1 <= M <= 16`: W8A16 routed
/// experts (`qwen4_hint8_moe_decode_s1/s2`) and W8A16 shared expert (`encodeGemv` chunked in
/// slices of up to `DENSE_GEMV_MAX_ROWS = 12` rows when `13 <= M <= 16`); `M >= 17` routes to `hasCoopB256Moe`.
pub fn isHint8SmallMMoeShape(active_route: route.ActiveRoute, tokens_in_step: u32, cfg: config.Config) bool {
    return active_route == .hint8 and
        tokens_in_step >= 1 and
        step_kernels.experts(.hint8, tokens_in_step) != null and
        cfg.num_experts == qwen4_model.dispatch.HINT8_DEC_E;
}

/// True when `routes/oq4e` prefill (`M > moe_decode.MAX_ROWS`) can run the 6-launch compact
/// active-tile Q4-G64 MoE KGDAG pipeline (`turbonax_nax_bf16.moe_prefill_dispatch`, zero DET_I32=2
/// scatter atomics). Decode widths (`1 <= M <= 16`) stay on `turbonax_nax_bf16.moe_decode`.
pub fn hasOq4eCompactMoe(active_route: route.ActiveRoute, tokens_in_step: u32, cfg: config.Config) bool {
    return active_route == .oq4e and
        tokens_in_step > turbonax_nax_bf16.moe_decode.MAX_ROWS and
        cfg.num_experts >= 1 and cfg.num_experts <= turbonax_nax_bf16.moe_prefill_graphs.ROUTE_MAX_EXPERTS;
}

/// Shared per-layer capability predicate for compact active-tile Q4-G64 MoE prefill
/// (used by both `FastWeightCaps.fromWeights` and the MoE prefill encoder).
pub fn isOq4eCompactMoeCapable(
    supports_nax: bool,
    experts: model_weights.RoutedExpertsTensor,
    has_sigtab: bool,
) bool {
    return supports_nax and experts == .q4_g64 and has_sigtab;
}

/// True when all 7 compact oQ4e MoE prefill scratch slots are allocated in `sc`.
pub fn hasOq4eCompactMoeSlots(sc: StepScratchTensors) bool {
    return sc.oq4e_route_counts != null and sc.oq4e_route_offsets != null and
        sc.oq4e_tiles != null and sc.oq4e_tile_count != null and
        sc.oq4e_inv_order != null and sc.oq4e_row_map != null and
        sc.oq4e_down_out != null;
}

/// True when any compact oQ4e MoE prefill scratch slot was enabled in `sc`.
pub fn hasAnyOq4eCompactMoeSlot(sc: StepScratchTensors) bool {
    return sc.oq4e_route_counts != null or sc.oq4e_route_offsets != null or
        sc.oq4e_tiles != null or sc.oq4e_tile_count != null or
        sc.oq4e_inv_order != null or sc.oq4e_row_map != null or
        sc.oq4e_down_out != null;
}

/// Validated non-null view of legacy MoE fallback scratch slots.
/// Fails closed with `error.VerifyUnsupported` if compact oQ4e MoE slots were planned or
/// if any required legacy MoE slot was disabled by a fast-path plan.
pub const LegacyMoeScratch = struct {
    moe_offs: qs.Tensor,
    moe_toks: qs.Tensor,
    moe_id_toks: qs.Tensor,
    moe_rws: qs.Tensor,
    moe_y1: qs.Tensor,
    moe_g: qs.Tensor,
    moe_u: qs.Tensor,
    moe_mid_q: ?qs.Tensor,
    moe_mid_s: ?qs.Tensor,
    moe_y2_acc: qs.Tensor,
    moe_y2_hi: qs.Tensor,
    moe_y2_ovf: qs.Tensor,
    moe_y2_rovf: qs.Tensor,
    moe_y2_bf16: qs.Tensor,
    sg_sig_bf16: qs.Tensor,
    sh_gated: qs.Tensor,

    pub fn from(sc: StepScratchTensors, needs_mid_quant: bool) DataflowError!LegacyMoeScratch {
        if (hasAnyOq4eCompactMoeSlot(sc)) return error.VerifyUnsupported;
        const mid_q = if (needs_mid_quant) (sc.moe_mid_q orelse return error.VerifyUnsupported) else sc.moe_mid_q;
        const mid_s = if (needs_mid_quant) (sc.moe_mid_s orelse return error.VerifyUnsupported) else sc.moe_mid_s;
        return .{
            .moe_offs = sc.moe_offs orelse return error.VerifyUnsupported,
            .moe_toks = sc.moe_toks orelse return error.VerifyUnsupported,
            .moe_id_toks = sc.moe_id_toks orelse return error.VerifyUnsupported,
            .moe_rws = sc.moe_rws orelse return error.VerifyUnsupported,
            .moe_y1 = sc.moe_y1 orelse return error.VerifyUnsupported,
            .moe_g = sc.moe_g orelse return error.VerifyUnsupported,
            .moe_u = sc.moe_u orelse return error.VerifyUnsupported,
            .moe_mid_q = mid_q,
            .moe_mid_s = mid_s,
            .moe_y2_acc = sc.moe_y2_acc orelse return error.VerifyUnsupported,
            .moe_y2_hi = sc.moe_y2_hi orelse return error.VerifyUnsupported,
            .moe_y2_ovf = sc.moe_y2_ovf orelse return error.VerifyUnsupported,
            .moe_y2_rovf = sc.moe_y2_rovf orelse return error.VerifyUnsupported,
            .moe_y2_bf16 = sc.moe_y2_bf16 orelse return error.VerifyUnsupported,
            .sg_sig_bf16 = sc.sg_sig_bf16 orelse return error.VerifyUnsupported,
            .sh_gated = sc.sh_gated orelse return error.VerifyUnsupported,
        };
    }
};

const SCRATCH_PLAN_CAP: usize = 256;

pub const TrunkPart = enum { gdn, attn, ple, hyper_connection, shared_expert };

/// Whether a step of `rows` rows unpacks this part of a packed trunk to INT8, one matrix at a time, for the prompt
/// kernels of HINT8. Shorter steps read the packed matrices. Dispatch, prewarm and scratch must all ask here.
pub fn trunkIsUnpacked(part: TrunkPart, rows: u32) bool {
    return switch (part) {
        .gdn, .attn, .ple => linear_dispatch.trunkLinearNeedsUnpack(rows),
        // `encodeHcReadFused` runs the decode kernels up to here.
        .hyper_connection => rows > HC_DEC_MAX_M,
        // The unified MoE kernels compute the shared expert together with the experts.
        .shared_expert => rows > turbonax_nax_int8.moe_unified.VERIFY_DISPATCH_MAX_M,
    };
}

/// Rows of the largest matrix that a phase unpacks. The columns are `hidden_size`, for the PLE the width of an engram.
const TrunkUnpackRows = struct {
    /// qkv and z. `out_proj` is smaller.
    const GDN: i32 = 8192 + 4096;
    /// q, k, v and the keys and queries of the index. `o_proj` is smaller.
    const ATTN: i32 = 8192 + 512 + 512 + 640;
    /// key and value.
    const PLE: i32 = 8192 + 2048;
};

/// Where the phases of a layer unpack the matrices of a packed trunk. Each phase has its own slot, so that nothing is
/// written over experts that are unpacked at the same time.
/// All phases start at the same address, so the slots of two phases lie over each other. A slot may be written from
/// the barrier behind the phase before, and read until the phase ends.
pub fn TrunkUnpackSlots(comptime Slot: type) type {
    return struct { gdn: Slot, attn: Slot, ple: Slot, hc_down: Slot, hc_up: Slot, shared_gu: Slot, shared_dn: Slot };
}

const PHASE_PERSISTENT: u8 = 0;
const PHASE_HC: u8 = 1;
const PHASE_GDN: u8 = 2;
const PHASE_ATTN: u8 = 3;
const PHASE_PLE: u8 = 4;
const PHASE_MOE: u8 = 5;

const LinearScratchIds = struct {
    rot: usize,
    q: usize,
    s: usize,
};

fn addLinearScratchInPhase(
    plan: *quickweights.BufferPlan(SCRATCH_PLAN_CAP),
    m: i32,
    d: i32,
    rot_rows: i32,
    enable_rot: bool,
    enable_q: bool,
    phase: u8,
) LinearScratchIds {
    return .{
        .rot = plan.addInPhase("lin_rot", &.{ rot_rows, d }, .bfloat16, enable_rot, phase) catch unreachable,
        .q = plan.addInPhase("lin_q", &.{ m, d }, .int8, enable_q, phase) catch unreachable,
        .s = plan.addInPhase("lin_s", &.{ @max(@divTrunc(d, 256), 1), m }, .float32, enable_q, phase) catch unreachable,
    };
}

fn bindLinearScratch(slots: []const ?qs.Tensor, ids: LinearScratchIds, splitk_scratch: ?qs.Tensor) linear_dispatch.LinearScratch {
    return .{
        .rot_bf16 = slots[ids.rot],
        .quant_i8 = slots[ids.q],
        .quant_s = slots[ids.s],
        .affine_splitk_scratch = splitk_scratch,
    };
}

pub const StepScratchTensors = struct {
    h_a: qs.Tensor,
    h_b: qs.Tensor,
    mixed: qs.Tensor,
    inj: qs.Tensor,
    inj_b: qs.Tensor,
    br_out: qs.Tensor,
    embed_tok_u32: ?qs.Tensor,
    embed_tok_i32: ?qs.Tensor,
    affine_splitk_scratch: ?qs.Tensor,
    lin_sc_h: linear_dispatch.LinearScratch,
    lin_sc_kh: linear_dispatch.LinearScratch,
    lin_sc_lr: linear_dispatch.LinearScratch,
    lin_sc_gdn: linear_dispatch.LinearScratch,
    lin_sc_attn: linear_dispatch.LinearScratch,
    lin_sc_sh: linear_dispatch.LinearScratch,
    lin_sc_ple: linear_dispatch.LinearScratch,
    ones_lr: ?qs.Tensor,
    two_s: ?qs.Tensor,
    hc_sc: HcScratch,
    hc_phase_end: usize,
    persistent_end: usize,
    gdn_qkv: ?qs.Tensor,
    gdn_z: ?qs.Tensor,
    gdn_a: ?qs.Tensor,
    gdn_b: ?qs.Tensor,
    gdn_q: ?qs.Tensor,
    gdn_k: ?qs.Tensor,
    gdn_v: ?qs.Tensor,
    gdn_g: ?qs.Tensor,
    gdn_beta: ?qs.Tensor,
    gdn_y: qs.Tensor,
    gdn_gated: ?qs.Tensor,
    gdn_qkvz: ?qs.Tensor,
    gdn_ab: ?qs.Tensor,
    gdn_qkvab_m1: ?qs.Tensor,
    gdn_piece_pk: ?qs.Tensor,
    gdn_piece_pv: ?qs.Tensor,
    gdn_piece_pg: ?qs.Tensor,
    gdn_piece_conv_in: ?qs.Tensor,
    gdn_wy_w: ?qs.Tensor,
    gdn_wy_u: ?qs.Tensor,
    gdn_wy_a: ?qs.Tensor,
    gdn_wy_gcum: ?qs.Tensor,
    gdn_wy_q: ?qs.Tensor,
    gdn_wy_k: ?qs.Tensor,
    gdn_conv_next: ?qs.Tensor,
    gdn_state_next: ?qs.Tensor,
    gdn_state_mid: ?qs.Tensor,
    gdn_state_next_bf16: ?qs.Tensor,
    attn_q_full: ?qs.Tensor,
    attn_qkvi: ?qs.Tensor,
    attn_qkvi_m1: ?qs.Tensor,
    attn_rope_angles: ?qs.Tensor,
    attn_rope_probe: ?qs.Tensor,
    attn_q_raw: ?qs.Tensor,
    attn_q_gate: ?qs.Tensor,
    attn_q_norm: ?qs.Tensor,
    attn_q_rot: ?qs.Tensor,
    attn_k_raw: ?qs.Tensor,
    attn_k_norm: ?qs.Tensor,
    attn_k_rot: ?qs.Tensor,
    attn_v_raw: ?qs.Tensor,
    attn_sdpa: qs.Tensor,
    attn_mhd: ?qs.Tensor,
    attn_gated: ?qs.Tensor,
    attn_sig_g: ?qs.Tensor,
    oq4e_sdpa_maxs: ?qs.Tensor,
    oq4e_sdpa_sums: ?qs.Tensor,
    oq4e_sdpa_p1_outs: ?qs.Tensor,
    oq4e_sdpa_p2_partials: ?qs.Tensor,
    qsa_qk_raw: qs.Tensor,
    qsa_q_raw: ?qs.Tensor,
    qsa_q_norm: ?qs.Tensor,
    qsa_q_rot: qs.Tensor,
    qsa_k_raw: qs.Tensor,
    qsa_cat_k: qs.Tensor,
    qsa_scores: qs.Tensor,
    qsa_ids: qs.Tensor,
    qsa_select_split_local: ?qs.Tensor,
    qsa_pacc: qs.Tensor,
    qsa_pml: qs.Tensor,
    qsa_pos_i32: ?qs.Tensor,
    qsa_q_q: ?qs.Tensor,
    qsa_q_s: ?qs.Tensor,
    qsa_k_pool_q: ?qs.Tensor,
    qsa_k_pool_s: ?qs.Tensor,
    qsa_kv_part: ?qs.Tensor,
    qsa_k_mu: ?qs.Tensor,
    qsa_vm: ?qs.Tensor,
    qsa_kv_kq: ?qs.Tensor,
    qsa_kv_vq: ?qs.Tensor,
    qsa_kv_ks: ?qs.Tensor,
    qsa_attn_qq: ?qs.Tensor,
    qsa_attn_qs: ?qs.Tensor,
    r_inds: qs.Tensor,
    r_scores: qs.Tensor,
    r_sg: qs.Tensor,
    /// `[m, num_experts]` bf16 logits for stock BF16 routing (`oq4e`, or `hint8` with `prefill_router=bf16`).
    r_logits_mlx: ?qs.Tensor,
    router_splitk_scratch: ?qs.Tensor,
    r_logits_bf16: ?qs.Tensor,
    moe_u_sw_f32: ?qs.Tensor,
    moe_u_act: ?qs.Tensor,
    oq4e_moe_h: ?qs.Tensor,
    hyb_active_exp: ?qs.Tensor,
    hyb_exp_off: ?qs.Tensor,
    hyb_num_active: ?qs.Tensor,
    hyb_sorted_pair: ?qs.Tensor,
    hyb_inv_pair: ?qs.Tensor,
    hyb_hot_tiles: ?qs.Tensor,
    hyb_hot_meta: ?qs.Tensor,
    hyb_y2: ?qs.Tensor,
    regdir_sorted_pair: ?qs.Tensor,
    regdir_rmap: ?qs.Tensor,
    regdir_inv_pair: ?qs.Tensor,
    regdir_tiles: ?qs.Tensor,
    regdir_tile_meta: ?qs.Tensor,
    regdir_local_rank: ?qs.Tensor,
    regdir_block_hist: ?qs.Tensor,
    regdir_y2: ?qs.Tensor,
    q2_lm_x_rot_f16: ?qs.Tensor,
    q2_lm_out_v: ?qs.Tensor,
    q2_lm_out_i: ?qs.Tensor,
    q2_lm_out_max: ?qs.Tensor,
    q2_lm_out_sum: ?qs.Tensor,
    q2_lm_top_lps: ?qs.Tensor,
    moe_offs: ?qs.Tensor,
    moe_toks: ?qs.Tensor,
    moe_id_toks: ?qs.Tensor,
    moe_rws: ?qs.Tensor,
    moe_y1: ?qs.Tensor,
    moe_g: ?qs.Tensor,
    moe_u: ?qs.Tensor,
    moe_mid: qs.Tensor,
    moe_mid_q: ?qs.Tensor,
    moe_mid_s: ?qs.Tensor,
    moe_y2_acc: ?qs.Tensor,
    moe_y2_hi: ?qs.Tensor,
    moe_y2_ovf: ?qs.Tensor,
    moe_y2_rovf: ?qs.Tensor,
    moe_y2_bf16: ?qs.Tensor,
    oq4e_route_counts: ?qs.Tensor,
    oq4e_route_offsets: ?qs.Tensor,
    oq4e_tiles: ?qs.Tensor,
    oq4e_tile_count: ?qs.Tensor,
    oq4e_inv_order: ?qs.Tensor,
    oq4e_row_map: ?qs.Tensor,
    oq4e_down_out: ?qs.Tensor,
    coop_tiles: ?qs.Tensor,
    coop_tcount: ?qs.Tensor,
    coop_rmap: ?qs.Tensor,
    coop_order: ?qs.Tensor,
    coop_tg_cnt: ?qs.Tensor,
    coop_tg_base: ?qs.Tensor,
    coop_sg_off: ?qs.Tensor,
    moe_h4l_gu_i8: ?qs.Tensor,
    moe_h4l_dn_i8: ?qs.Tensor,
    trunk_i8: TrunkUnpackSlots(?qs.Tensor),
    det5_ovf_idx: ?qs.Tensor,
    det5_ovf_val: ?qs.Tensor,
    det5_ovf_cnt: ?qs.Tensor,
    det5_ht_key: ?qs.Tensor,
    det5_ht_val: ?qs.Tensor,
    det5_ovf_bloom: ?qs.Tensor,
    det5_ht_stat: ?qs.Tensor,
    sh_g: ?qs.Tensor,
    sh_u: ?qs.Tensor,
    sh_gu: ?qs.Tensor,
    sh_act: ?qs.Tensor,
    sh_down: qs.Tensor,
    sg_sig_bf16: ?qs.Tensor,
    sh_gated: ?qs.Tensor,
    ple_toks: ?qs.Tensor,
    ple_params: ?qs.Tensor,
    ple_out: ?qs.Tensor,
    ple_conv_next: ?qs.Tensor,
    ple_zero_state: ?qs.Tensor,
    ple_kv: ?qs.Tensor,
    ple_tmp_a: ?qs.Tensor,
    ple_tmp_b: ?qs.Tensor,
    ple_tmp_c: ?qs.Tensor,
    ple_gate_sum: ?qs.Tensor,
    ple_g_sig: ?qs.Tensor,
    /// PLE rows times the table's `weight_scale` (`weights.ple_scale`).
    ple_scaled: ?qs.Tensor,
    logits_bf16: ?qs.Tensor,
    mtp_tok_ids: qs.Tensor,
    mtp_ones_lr: ?qs.Tensor,
    mtp_two_s: ?qs.Tensor,
    // Pre-planned verify buffers (P31 + SLC Rank #5: reused across all full-attn layers, zero monotonic allocs).
    verify_tree_rope_angles: ?qs.Tensor,
    verify_tree_rope_depths: ?qs.Tensor,
    verify_tree_gdn_parents: ?qs.Tensor,
    verify_tree_ple_taps: ?qs.Tensor,
    verify_qsa_ancb: ?qs.Tensor,
    verify_qsa_gids: ?qs.Tensor,
    verify_qsa_vflags: ?qs.Tensor,
    verify_scores_f32: ?qs.Tensor,
    verify_qsa_pacc: ?qs.Tensor,
    verify_qsa_pml: ?qs.Tensor,
    // Contiguous per-slot 1-row attention buffers for `B = 2..16` batched Metal decode (`PHASE_ATTN`).
    batched_attn_q_rot: ?qs.Tensor,
    batched_qsa_q_rot: ?qs.Tensor,
    batched_attn_sdpa: ?qs.Tensor,
    // Pooled many-requests QSA buffers (`turbonax#368` commit + `#372` score/select), `is_batched_decode` only.
    batched_attn_oq_bhsd: ?qs.Tensor,
    batched_qsa_k_new: ?qs.Tensor,
    batched_qsa_v_new: ?qs.Tensor,
    batched_qsa_commit_table: ?qs.Tensor,
    batched_qsa_score_table: ?qs.Tensor,
    batched_qsa_extra_table: ?qs.Tensor,
    batched_qsa_ancestors: ?qs.Tensor,
    batched_gdn_table: ?qs.Tensor,
    batched_qsa_acc_lens: ?qs.Tensor,
    batched_qsa_path: ?qs.Tensor,
    batched_qsa_vflags: ?qs.Tensor,
    batched_qsa_gids: ?qs.Tensor,
};

pub const StepScratchPlan = struct {
    plan: quickweights.BufferPlan(SCRATCH_PLAN_CAP),
    m: i32,
    hq: i32,
    hd: i32,
    h_a: usize,
    h_b: usize,
    mixed: usize,
    inj: usize,
    inj_b: usize,
    br_out: usize,
    lin_h: LinearScratchIds,
    lin_kh: LinearScratchIds,
    lin_lr: LinearScratchIds,
    lin_gdn: LinearScratchIds,
    lin_attn: LinearScratchIds,
    lin_sh: LinearScratchIds,
    lin_ple: ?LinearScratchIds,
    hc_n4_unit: usize,
    hc_n4: usize,
    hc_down: usize,
    hc_act: usize,
    hc_ones_lr: usize,
    hc_up: usize,
    hc_mix: usize,
    hc_prod: usize,
    hc_raw_inj: usize,
    hc_sig_inj: usize,
    hc_two_s: usize,
    hc_add4: usize,
    hc_down_part_f32: usize,
    hc_inj_part_f32: usize,
    hc_affine_parts_f32: usize,
    hc_inv_rms_f32: usize,
    hc_down_part_f16: usize,
    hc_inj_part_pf_f32: usize,
    hc_act_q_i8: usize,
    hc_act_s_f32: usize,
    hc_group_xq_i8: usize,
    hc_group_xs_f32: usize,
    gdn_qkv: usize,
    gdn_z: usize,
    gdn_a: usize,
    gdn_b: usize,
    gdn_q: usize,
    gdn_k: usize,
    gdn_v: usize,
    gdn_g: usize,
    gdn_beta: usize,
    gdn_y: usize,
    gdn_gated: usize,
    gdn_qkvz: usize,
    gdn_ab: usize,
    gdn_qkvab_m1: usize,
    gdn_piece_pk: usize,
    gdn_piece_pv: usize,
    gdn_piece_pg: usize,
    gdn_piece_conv_in: usize,
    gdn_wy_w: usize,
    gdn_wy_u: usize,
    gdn_wy_a: usize,
    gdn_wy_gcum: usize,
    gdn_wy_q: usize,
    gdn_wy_k: usize,
    gdn_conv_next: usize,
    gdn_state_next: usize,
    gdn_state_mid: usize,
    gdn_state_next_bf16: usize,
    attn_q_full: usize,
    attn_qkvi: usize,
    attn_qkvi_m1: usize,
    attn_rope_angles: usize,
    attn_rope_probe: usize,
    attn_q_raw: usize,
    attn_q_gate: usize,
    attn_q_norm: usize,
    attn_q_rot: usize,
    attn_k_raw: usize,
    attn_k_norm: usize,
    attn_k_rot: usize,
    attn_v_raw: usize,
    attn_sdpa_dedicated: usize,
    oq4e_sdpa_maxs: usize,
    oq4e_sdpa_sums: usize,
    oq4e_sdpa_third: usize,
    qsa_qk_raw: usize,
    qsa_q_raw: usize,
    qsa_q_norm: usize,
    qsa_q_rot: usize,
    qsa_k_raw: usize,
    qsa_cat_k: usize,
    qsa_scores: usize,
    qsa_ids: usize,
    qsa_select_split_local: usize,
    qsa_pacc: usize,
    qsa_pml: usize,
    qsa_pos_i32: usize,
    qsa_q_q: usize,
    qsa_q_s: usize,
    qsa_k_pool_q: usize,
    qsa_k_pool_s: usize,
    qsa_kv_part: usize,
    qsa_k_mu: usize,
    qsa_vm: usize,
    qsa_kv_kq: usize,
    qsa_kv_vq: usize,
    qsa_kv_ks: usize,
    qsa_attn_qq: usize,
    qsa_attn_qs: usize,
    r_inds: usize,
    r_scores: usize,
    r_sg: usize,
    r_logits_mlx: usize,
    router_splitk_scratch: usize,
    r_logits_bf16: usize,
    moe_u_sw_f32: usize,
    moe_u_act: usize,
    oq4e_moe_h: usize,
    hyb_active_exp: usize,
    hyb_exp_off: usize,
    hyb_num_active: usize,
    hyb_sorted_pair: usize,
    hyb_inv_pair: usize,
    hyb_hot_tiles: usize,
    hyb_hot_meta: usize,
    hyb_y2: usize,
    regdir_sorted_pair: usize,
    regdir_rmap: usize,
    regdir_inv_pair: usize,
    regdir_tiles: usize,
    regdir_tile_meta: usize,
    regdir_local_rank: usize,
    regdir_block_hist: usize,
    regdir_y2: usize,
    q2_lm_x_rot_f16: usize,
    q2_lm_out_v: usize,
    q2_lm_out_i: usize,
    q2_lm_out_max: usize,
    q2_lm_out_sum: usize,
    q2_lm_top_lps: usize,
    moe_offs: usize,
    moe_toks: usize,
    moe_id_toks: usize,
    moe_rws: usize,
    moe_y1: usize,
    moe_g: usize,
    moe_u: usize,
    moe_mid: usize,
    moe_mid_q: usize,
    moe_mid_s: usize,
    moe_y2_acc: usize,
    moe_y2_hi: usize,
    moe_y2_ovf: usize,
    moe_y2_rovf: usize,
    moe_y2_bf16: usize,
    oq4e_route_counts: usize,
    oq4e_route_offsets: usize,
    oq4e_tiles: usize,
    oq4e_tile_count: usize,
    oq4e_inv_order: usize,
    oq4e_row_map: usize,
    oq4e_down_out: usize,
    coop_tiles: usize,
    coop_tcount: usize,
    coop_rmap: usize,
    coop_order: usize,
    coop_tg_cnt: usize,
    coop_tg_base: usize,
    coop_sg_off: usize,
    moe_h4l_gu_i8: usize,
    moe_h4l_dn_i8: usize,
    trunk_i8: TrunkUnpackSlots(usize),
    det5_ovf_idx: usize,
    det5_ovf_val: usize,
    det5_ovf_cnt: usize,
    det5_ht_key: usize,
    det5_ht_val: usize,
    det5_ovf_bloom: usize,
    det5_ht_stat: usize,
    sh_g: usize,
    sh_u: usize,
    sh_gu: usize,
    sh_act: usize,
    sh_down: usize,
    sg_sig_bf16: usize,
    sh_gated: usize,
    ple_toks: usize,
    ple_params: usize,
    ple_out: usize,
    ple_conv_next: usize,
    ple_zero_state: usize,
    ple_kv: usize,
    ple_tmp_a: usize,
    ple_tmp_b: usize,
    ple_tmp_c: usize,
    ple_gate_sum: usize,
    ple_g_sig: usize,
    ple_scaled: usize,
    logits_bf16: usize,
    mtp_tok_ids: usize,
    mtp_ones_lr: usize,
    mtp_two_s: usize,
    embed_tok_u32: usize,
    embed_tok_i32: usize,
    affine_splitk_scratch: usize,
    verify_tree_rope_angles: usize,
    verify_tree_rope_depths: usize,
    verify_tree_gdn_parents: usize,
    verify_tree_ple_taps: usize,
    verify_qsa_ancb: usize,
    verify_qsa_gids: usize,
    verify_qsa_vflags: usize,
    verify_scores_f32: usize,
    verify_qsa_pacc: usize,
    verify_qsa_pml: usize,
    batched_attn_q_rot: usize,
    batched_qsa_q_rot: usize,
    batched_attn_sdpa: usize,
    batched_attn_oq_bhsd: usize,
    batched_qsa_k_new: usize,
    batched_qsa_v_new: usize,
    batched_qsa_commit_table: usize,
    batched_qsa_score_table: usize,
    batched_qsa_extra_table: usize,
    batched_qsa_ancestors: usize,
    batched_gdn_table: usize,
    batched_qsa_acc_lens: usize,
    batched_qsa_path: usize,
    batched_qsa_vflags: usize,
    batched_qsa_gids: usize,

    pub fn allocTensors(self: *const StepScratchPlan, arena: *qs.Arena) qs.Error!StepScratchTensors {
        var slots: [SCRATCH_PLAN_CAP]?qs.Tensor = @splat(null);
        _ = self.plan.allocAll(arena, &slots) catch |err| switch (err) {
            error.DTypeMismatch, error.RankMismatch, error.ShapeMismatch, error.InvalidAxisPermutation, error.BufferPlanOverflow, error.SlotDisabled => return error.InvalidShape,
            else => |qs_err| return qs_err,
        };
        const splitk_sc = slots[self.affine_splitk_scratch];
        const lin_h = bindLinearScratch(&slots, self.lin_h, splitk_sc);
        const lin_kh = bindLinearScratch(&slots, self.lin_kh, splitk_sc);
        const lin_lr = bindLinearScratch(&slots, self.lin_lr, splitk_sc);
        const lin_ple = if (self.lin_ple) |lp| bindLinearScratch(&slots, lp, splitk_sc) else lin_h;
        const ones_lr = slots[self.hc_ones_lr];
        const two_s = slots[self.hc_two_s];
        const attn_q_raw = slots[self.attn_q_raw];
        const attn_q_norm = slots[self.attn_q_norm];
        const attn_q_rot = slots[self.attn_q_rot];
        const q_tot: i32 = self.hq * self.hd;
        // Intra-PHASE_ATTN dead-slot reuse (strictly separated by memoryBarrierBuffers):
        //   - When L267+L215 are guaranteed (`attn_q_raw == null`), only `attn_sdpa_dedicated` is live.
        //   - Otherwise: `attn_sdpa` reuses `attn_q_raw`, `attn_mhd` reuses `attn_q_norm`,
        //     `attn_sig_g` reuses `attn_q_raw`, and `attn_gated` reuses `attn_q_rot`.
        const attn_sdpa: qs.Tensor = if (slots[self.attn_sdpa_dedicated]) |sd|
            sd
        else
            try viewAs(attn_q_raw.?, &.{ 1, self.hq, self.m, self.hd }, .bfloat16);
        const attn_mhd: ?qs.Tensor = attn_q_norm;
        const attn_sig_g: ?qs.Tensor = if (attn_q_raw) |qr| try viewAs(qr, &.{ self.m, q_tot }, .bfloat16) else null;
        const attn_gated: ?qs.Tensor = if (attn_q_rot) |qt| try viewAs(qt, &.{ self.m, q_tot }, .bfloat16) else null;
        const oq4e_sdpa_third = slots[self.oq4e_sdpa_third];
        const oq4e_sdpa_p1_outs: ?qs.Tensor = if (oq4e_sdpa_third) |t|
            try viewAs(t, &.{ t.shape[0], 16, 32, 256 }, .float32)
        else
            null;
        var hc_phase_end: usize = 0;
        var persistent_end: usize = 0;
        for (self.plan.slots[0..self.plan.len], 0..) |spec_s, idx_s| {
            if (!spec_s.enabled) continue;
            if (slots[idx_s]) |t| {
                const end_b = t.byteOffset() + @as(usize, @intCast(t.nbytes()));
                if (spec_s.phase == PHASE_HC and end_b > hc_phase_end) hc_phase_end = end_b;
                if (spec_s.phase == PHASE_PERSISTENT and end_b > persistent_end) persistent_end = end_b;
            }
        }
        persistent_end = std.mem.alignForward(usize, persistent_end, qs.arena.ARENA_ALIGN);
        return .{
            .h_a = slots[self.h_a].?,
            .h_b = slots[self.h_b].?,
            .mixed = slots[self.mixed].?,
            .inj = slots[self.inj].?,
            .inj_b = slots[self.inj_b].?,
            .br_out = slots[self.br_out].?,
            .embed_tok_u32 = slots[self.embed_tok_u32],
            .embed_tok_i32 = slots[self.embed_tok_i32],
            .affine_splitk_scratch = splitk_sc,
            .lin_sc_h = lin_h,
            .lin_sc_kh = lin_kh,
            .lin_sc_lr = lin_lr,
            .lin_sc_gdn = bindLinearScratch(&slots, self.lin_gdn, splitk_sc),
            .lin_sc_attn = bindLinearScratch(&slots, self.lin_attn, splitk_sc),
            .lin_sc_sh = bindLinearScratch(&slots, self.lin_sh, splitk_sc),
            .lin_sc_ple = lin_ple,
            .ones_lr = ones_lr,
            .two_s = two_s,
            .hc_sc = .{
                .n4_unit = slots[self.hc_n4_unit],
                .n4 = slots[self.hc_n4],
                .down = slots[self.hc_down],
                .act = slots[self.hc_act],
                .ones_lr = ones_lr,
                .up = slots[self.hc_up],
                .mix = slots[self.hc_mix],
                .prod = slots[self.hc_prod],
                .raw_inj = slots[self.hc_raw_inj],
                .sig_inj = slots[self.hc_sig_inj],
                .two_s = two_s,
                .add4 = slots[self.hc_add4],
                .lin_scratch_kh = lin_kh,
                .lin_scratch_lr = lin_lr,
                .down_part_f32 = slots[self.hc_down_part_f32],
                .inj_part_f32 = slots[self.hc_inj_part_f32],
                .affine_parts_f32 = slots[self.hc_affine_parts_f32],
                .inv_rms_f32 = slots[self.hc_inv_rms_f32],
                .down_part_f16 = slots[self.hc_down_part_f16],
                .inj_part_pf_f32 = slots[self.hc_inj_part_pf_f32],
                .act_q_i8 = slots[self.hc_act_q_i8],
                .act_s_f32 = slots[self.hc_act_s_f32],
                .group_xq_i8 = slots[self.hc_group_xq_i8],
                .group_xs_f32 = slots[self.hc_group_xs_f32],
            },
            .hc_phase_end = hc_phase_end,
            .persistent_end = persistent_end,
            .gdn_qkv = slots[self.gdn_qkv],
            .gdn_z = slots[self.gdn_z],
            .gdn_a = slots[self.gdn_a],
            .gdn_b = slots[self.gdn_b],
            .gdn_q = slots[self.gdn_q],
            .gdn_k = slots[self.gdn_k],
            .gdn_v = slots[self.gdn_v],
            .gdn_g = slots[self.gdn_g],
            .gdn_beta = slots[self.gdn_beta],
            .gdn_y = slots[self.gdn_y].?,
            .gdn_gated = slots[self.gdn_gated],
            .gdn_qkvz = slots[self.gdn_qkvz],
            .gdn_ab = slots[self.gdn_ab],
            .gdn_qkvab_m1 = slots[self.gdn_qkvab_m1],
            .gdn_piece_pk = slots[self.gdn_piece_pk],
            .gdn_piece_pv = slots[self.gdn_piece_pv],
            .gdn_piece_pg = slots[self.gdn_piece_pg],
            .gdn_piece_conv_in = slots[self.gdn_piece_conv_in],
            .gdn_wy_w = slots[self.gdn_wy_w],
            .gdn_wy_u = slots[self.gdn_wy_u],
            .gdn_wy_a = slots[self.gdn_wy_a],
            .gdn_wy_gcum = slots[self.gdn_wy_gcum],
            .gdn_wy_q = slots[self.gdn_wy_q],
            .gdn_wy_k = slots[self.gdn_wy_k],
            .gdn_conv_next = slots[self.gdn_conv_next],
            .gdn_state_next = slots[self.gdn_state_next],
            .gdn_state_mid = slots[self.gdn_state_mid],
            .gdn_state_next_bf16 = slots[self.gdn_state_next_bf16],
            .attn_q_full = slots[self.attn_q_full],
            .attn_qkvi = slots[self.attn_qkvi],
            .attn_qkvi_m1 = slots[self.attn_qkvi_m1],
            .attn_rope_angles = slots[self.attn_rope_angles],
            .attn_rope_probe = slots[self.attn_rope_probe],
            .attn_q_raw = attn_q_raw,
            .attn_q_gate = slots[self.attn_q_gate],
            .attn_q_norm = attn_q_norm,
            .attn_q_rot = attn_q_rot,
            .attn_k_raw = slots[self.attn_k_raw],
            .attn_k_norm = slots[self.attn_k_norm],
            .attn_k_rot = slots[self.attn_k_rot],
            .attn_v_raw = slots[self.attn_v_raw],
            .attn_sdpa = attn_sdpa,
            .attn_mhd = attn_mhd,
            .attn_gated = attn_gated,
            .attn_sig_g = attn_sig_g,
            .oq4e_sdpa_maxs = slots[self.oq4e_sdpa_maxs],
            .oq4e_sdpa_sums = slots[self.oq4e_sdpa_sums],
            .oq4e_sdpa_p1_outs = oq4e_sdpa_p1_outs,
            .oq4e_sdpa_p2_partials = oq4e_sdpa_third,
            .qsa_qk_raw = slots[self.qsa_qk_raw].?,
            .qsa_q_raw = slots[self.qsa_q_raw],
            .qsa_q_norm = slots[self.qsa_q_norm],
            .qsa_q_rot = slots[self.qsa_q_rot].?,
            .qsa_k_raw = slots[self.qsa_k_raw].?,
            .qsa_cat_k = slots[self.qsa_cat_k].?,
            .qsa_scores = slots[self.qsa_scores].?,
            .qsa_ids = slots[self.qsa_ids].?,
            .qsa_select_split_local = slots[self.qsa_select_split_local],
            .qsa_pacc = slots[self.qsa_pacc].?,
            .qsa_pml = slots[self.qsa_pml].?,
            .qsa_pos_i32 = slots[self.qsa_pos_i32],
            .qsa_q_q = slots[self.qsa_q_q],
            .qsa_q_s = slots[self.qsa_q_s],
            .qsa_k_pool_q = slots[self.qsa_k_pool_q],
            .qsa_k_pool_s = slots[self.qsa_k_pool_s],
            .qsa_kv_part = slots[self.qsa_kv_part],
            .qsa_k_mu = slots[self.qsa_k_mu],
            .qsa_vm = slots[self.qsa_vm],
            .qsa_kv_kq = slots[self.qsa_kv_kq],
            .qsa_kv_vq = slots[self.qsa_kv_vq],
            .qsa_kv_ks = slots[self.qsa_kv_ks],
            .qsa_attn_qq = slots[self.qsa_attn_qq],
            .qsa_attn_qs = slots[self.qsa_attn_qs],
            .r_inds = slots[self.r_inds].?,
            .r_scores = slots[self.r_scores].?,
            .r_sg = slots[self.r_sg].?,
            .r_logits_mlx = slots[self.r_logits_mlx],
            .router_splitk_scratch = slots[self.router_splitk_scratch],
            .r_logits_bf16 = slots[self.r_logits_bf16],
            .moe_u_sw_f32 = slots[self.moe_u_sw_f32],
            .moe_u_act = slots[self.moe_u_act],
            .oq4e_moe_h = slots[self.oq4e_moe_h],
            .hyb_active_exp = slots[self.hyb_active_exp],
            .hyb_exp_off = slots[self.hyb_exp_off],
            .hyb_num_active = slots[self.hyb_num_active],
            .hyb_sorted_pair = slots[self.hyb_sorted_pair],
            .hyb_inv_pair = slots[self.hyb_inv_pair],
            .hyb_hot_tiles = slots[self.hyb_hot_tiles],
            .hyb_hot_meta = slots[self.hyb_hot_meta],
            .hyb_y2 = slots[self.hyb_y2],
            .regdir_sorted_pair = slots[self.regdir_sorted_pair],
            .regdir_rmap = slots[self.regdir_rmap],
            .regdir_inv_pair = slots[self.regdir_inv_pair],
            .regdir_tiles = slots[self.regdir_tiles],
            .regdir_tile_meta = slots[self.regdir_tile_meta],
            .regdir_local_rank = slots[self.regdir_local_rank],
            .regdir_block_hist = slots[self.regdir_block_hist],
            .regdir_y2 = slots[self.regdir_y2],
            .q2_lm_x_rot_f16 = slots[self.q2_lm_x_rot_f16],
            .q2_lm_out_v = slots[self.q2_lm_out_v],
            .q2_lm_out_i = slots[self.q2_lm_out_i],
            .q2_lm_out_max = slots[self.q2_lm_out_max],
            .q2_lm_out_sum = slots[self.q2_lm_out_sum],
            .q2_lm_top_lps = slots[self.q2_lm_top_lps],
            .moe_offs = slots[self.moe_offs],
            .moe_toks = slots[self.moe_toks],
            .moe_id_toks = slots[self.moe_id_toks],
            .moe_rws = slots[self.moe_rws],
            .moe_y1 = slots[self.moe_y1],
            .moe_g = slots[self.moe_g],
            .moe_u = slots[self.moe_u],
            .moe_mid = slots[self.moe_mid].?,
            .moe_mid_q = slots[self.moe_mid_q],
            .moe_mid_s = slots[self.moe_mid_s],
            .moe_y2_acc = slots[self.moe_y2_acc],
            .moe_y2_hi = slots[self.moe_y2_hi],
            .moe_y2_ovf = slots[self.moe_y2_ovf],
            .moe_y2_rovf = slots[self.moe_y2_rovf],
            .moe_y2_bf16 = slots[self.moe_y2_bf16],
            .oq4e_route_counts = slots[self.oq4e_route_counts],
            .oq4e_route_offsets = slots[self.oq4e_route_offsets],
            .oq4e_tiles = slots[self.oq4e_tiles],
            .oq4e_tile_count = slots[self.oq4e_tile_count],
            .oq4e_inv_order = slots[self.oq4e_inv_order],
            .oq4e_row_map = slots[self.oq4e_row_map],
            .oq4e_down_out = slots[self.oq4e_down_out],
            .coop_tiles = slots[self.coop_tiles],
            .coop_tcount = slots[self.coop_tcount],
            .coop_rmap = slots[self.coop_rmap],
            .coop_order = slots[self.coop_order],
            .coop_tg_cnt = slots[self.coop_tg_cnt],
            .coop_tg_base = slots[self.coop_tg_base],
            .coop_sg_off = slots[self.coop_sg_off],
            .moe_h4l_gu_i8 = slots[self.moe_h4l_gu_i8],
            .moe_h4l_dn_i8 = slots[self.moe_h4l_dn_i8],
            .trunk_i8 = .{
                .gdn = slots[self.trunk_i8.gdn],
                .attn = slots[self.trunk_i8.attn],
                .ple = slots[self.trunk_i8.ple],
                .hc_down = slots[self.trunk_i8.hc_down],
                .hc_up = slots[self.trunk_i8.hc_up],
                .shared_gu = slots[self.trunk_i8.shared_gu],
                .shared_dn = slots[self.trunk_i8.shared_dn],
            },
            .det5_ovf_idx = slots[self.det5_ovf_idx],
            .det5_ovf_val = slots[self.det5_ovf_val],
            .det5_ovf_cnt = slots[self.det5_ovf_cnt],
            .det5_ht_key = slots[self.det5_ht_key],
            .det5_ht_val = slots[self.det5_ht_val],
            .det5_ovf_bloom = slots[self.det5_ovf_bloom],
            .det5_ht_stat = slots[self.det5_ht_stat],
            .sh_g = slots[self.sh_g],
            .sh_u = slots[self.sh_u],
            .sh_gu = slots[self.sh_gu],
            .sh_act = slots[self.sh_act],
            .sh_down = slots[self.sh_down].?,
            .sg_sig_bf16 = slots[self.sg_sig_bf16],
            .sh_gated = slots[self.sh_gated],
            .ple_toks = slots[self.ple_toks],
            .ple_params = slots[self.ple_params],
            .ple_out = slots[self.ple_out],
            .ple_conv_next = slots[self.ple_conv_next],
            .ple_zero_state = slots[self.ple_zero_state],
            .ple_kv = slots[self.ple_kv],
            .ple_tmp_a = slots[self.ple_tmp_a],
            .ple_tmp_b = slots[self.ple_tmp_b],
            .ple_tmp_c = slots[self.ple_tmp_c],
            .ple_gate_sum = slots[self.ple_gate_sum],
            .ple_g_sig = slots[self.ple_g_sig],
            .ple_scaled = slots[self.ple_scaled],
            .logits_bf16 = slots[self.logits_bf16],
            .mtp_tok_ids = slots[self.mtp_tok_ids].?,
            .mtp_ones_lr = slots[self.mtp_ones_lr],
            .mtp_two_s = slots[self.mtp_two_s],
            .verify_tree_rope_angles = slots[self.verify_tree_rope_angles],
            .verify_tree_rope_depths = slots[self.verify_tree_rope_depths],
            .verify_tree_gdn_parents = slots[self.verify_tree_gdn_parents],
            .verify_tree_ple_taps = slots[self.verify_tree_ple_taps],
            .verify_qsa_ancb = slots[self.verify_qsa_ancb],
            .verify_qsa_gids = slots[self.verify_qsa_gids],
            .verify_qsa_vflags = slots[self.verify_qsa_vflags],
            .verify_scores_f32 = slots[self.verify_scores_f32],
            .verify_qsa_pacc = slots[self.verify_qsa_pacc],
            .verify_qsa_pml = slots[self.verify_qsa_pml],
            .batched_attn_q_rot = slots[self.batched_attn_q_rot],
            .batched_qsa_q_rot = slots[self.batched_qsa_q_rot],
            .batched_attn_sdpa = slots[self.batched_attn_sdpa],
            .batched_attn_oq_bhsd = slots[self.batched_attn_oq_bhsd],
            .batched_qsa_k_new = slots[self.batched_qsa_k_new],
            .batched_qsa_v_new = slots[self.batched_qsa_v_new],
            .batched_qsa_commit_table = slots[self.batched_qsa_commit_table],
            .batched_qsa_score_table = slots[self.batched_qsa_score_table],
            .batched_qsa_extra_table = slots[self.batched_qsa_extra_table],
            .batched_qsa_ancestors = slots[self.batched_qsa_ancestors],
            .batched_gdn_table = slots[self.batched_gdn_table],
            .batched_qsa_acc_lens = slots[self.batched_qsa_acc_lens],
            .batched_qsa_path = slots[self.batched_qsa_path],
            .batched_qsa_vflags = slots[self.batched_qsa_vflags],
            .batched_qsa_gids = slots[self.batched_qsa_gids],
        };
    }
};

/// Single-owner gate for the 32 MiB `affine_splitk_scratch` F32 accumulator in `PHASE_PERSISTENT`.
/// At `M == 1`, both `mlx_nax_gemm.splitKScratchElemsFor(1, N, K, true)` (thin NAX) and
/// `turbonax_nax_bf16.affine_matmul.planAffineMatmul(..., m=1, ...)` (`qmv_fast`/`qmv_general`,
/// since `getQmvBatchLimit >= 10` and `mid_rows` requires `m >= 8`) require 0 split-K scratch
/// bytes across every shape and Apple Silicon SKU. Gating `M == 1` off saves 32 MiB per
/// alternating plain-decode arena (`64 MiB` total across both arenas) on `routes/oq4e`.
pub fn needsAffineSplitkScratch(active_route: route.ActiveRoute, tokens_in_step: u32) bool {
    return active_route == .oq4e and tokens_in_step > 1;
}

/// Fail-closed validation for the 8 prefill INT8 KV/Q scratch buffers consumed by
/// `encodeKvStatsPart`, `encodeKvStatsMerge`, `encodeKvPrep256`, and `encodeQsaPrefillNaxI8Paired`.
pub fn validateTnxQsaPrefillScratch(sc: *const StepScratchTensors) DataflowError!void {
    if (sc.qsa_kv_part == null or
        sc.qsa_k_mu == null or
        sc.qsa_vm == null or
        sc.qsa_kv_kq == null or
        sc.qsa_kv_vq == null or
        sc.qsa_kv_ks == null or
        sc.qsa_attn_qq == null or
        sc.qsa_attn_qs == null)
    {
        return error.MissingActScratch;
    }
}

/// Single-owner gate for hoisting resident GPU `PleGather` into Wave 0 (concurrent with Embed
/// and RoPE Angles) by placing `ple_out` (`1..16 KiB`) in `PHASE_PERSISTENT` for decode & verify.
pub fn shouldHoistPleGatherToWave0(tokens_in_step: u32) bool {
    return tokens_in_step <= 16;
}
/// Single-owner `quickweights.BufferPlan` for `executeForwardStep`.
/// Drives ALL THREE of `exactStepScratchBytes`, `dryRunVerifyScratch`, and
/// `executeForwardStep` from one declarative list of `BufferSpec` entries so sizing,
/// dry-run verification, and runtime allocation can never drift.
/// Mutually exclusive per-layer phases (`PHASE_HC`, `PHASE_GDN`, `PHASE_ATTN`, `PHASE_PLE`,
/// `PHASE_MOE`) share one transient workspace after `PHASE_PERSISTENT`.
pub fn buildScratchBufferPlan(spec: StepScratchSpec) StepScratchPlan {
    var plan: quickweights.BufferPlan(SCRATCH_PLAN_CAP) = .{};
    const m: i32 = @intCast(spec.tokens_in_step);
    const h: i32 = @intCast(spec.cfg.hidden_size);
    const hc: i32 = @intCast(@max(spec.cfg.hc_count, 1));
    const kh: i32 = hc * h;
    const lr: i32 = @intCast(spec.cfg.hc_lowrank);
    const ta: i32 = @intCast(spec.tokens_in_step * spec.cfg.num_experts_per_tok);
    const i_moe: i32 = @intCast(spec.cfg.moe_intermediate_size);
    const hq: i32 = @intCast(spec.cfg.num_attention_heads);
    const hkv: i32 = @intCast(spec.cfg.num_key_value_heads);
    const hd: i32 = @intCast(spec.cfg.head_dim);
    const q_tot: i32 = hq * hd;
    const qkv_dim: i32 = @intCast((2 * spec.gdn_hk + spec.gdn_hv) * spec.gdn_dk);
    const val_dim: i32 = @intCast(spec.gdn_hv * spec.gdn_dk);
    const qsa_nb: i32 = @intCast(@max(spec.qsa_nb, 16));
    const qsa_blk_sz: u32 = @max(spec.cfg.qsa.compress_ratio, 1);
    const qsa_hd: u32 = @max(spec.cfg.qsa.head_dim, 128);
    const qsa_nh: u32 = @max(spec.cfg.qsa.n_heads, 1);
    const qsa_max_cat: u32 = qsa_blk_sz + spec.tokens_in_step;
    const qsa_k_sel: i32 = @intCast(@min(@max(spec.cfg.qsa.budget / qsa_blk_sz, 1), @as(u32, @intCast(qsa_nb))));
    const qsa_splits: u32 = @max(turbonax_qsa.bf16.QSA_DECODE_MERGE_NS, turbonax_qsa.graphs.DECODE_NS_65);
    const is_batched_decode = spec.regime == .decode_batch and spec.tokens_in_step >= 2 and spec.tokens_in_step <= step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS;
    const has_tnx_gdn = !is_batched_decode and spec.tokens_in_step >= turbonax_gdn.wy_prep.MIN_SEQ_LEN;
    const has_tnx_qsa_pre = QsaServingPolicy.usesTnxQsaPrefillScratch(spec.regime, spec.tokens_in_step);
    const use_tnx_qsa_scores_f16 = m > 1 and spec.fast_caps.nax_qsa and
        qsa_nb >= @as(i32, @intCast(turbonax_qsa.graphs.PREFILL_TOPK_CAP));
    const gdn_nc: i32 = @intCast((spec.tokens_in_step + 63) / 64);
    const gdn_sqk: i32 = gdn_nc * 64;
    const l_pad_cap: i32 = qsa_nb * 4;
    const nsz: i32 = @intCast(@max(spec.ple_ngram_size, 2));
    const ple_nh: i32 = @intCast(@max(spec.ple_n_heads, 1));
    const ple_emb_d: i32 = @intCast(if (spec.ple_emb_dim > 0) spec.ple_emb_dim else spec.cfg.hidden_size);
    const ple_hd: i32 = @max(@divTrunc(ple_emb_d, ple_nh), 1);
    const ple_st_len: i32 = @intCast(@max((spec.ple_k_size -| 1) * @max(spec.ple_ngram_size, 1), 1));
    const lm_rows: i32 = if (spec.regime == .prefill) 1 else m;

    const has_tnx_hc = spec.active_route == .hint8;
    const fast_hc = has_tnx_hc and spec.fast_caps.joined_hc;
    // `final_mixer` at `emit_logits` with `regime != .prefill` and `m > HC_DEC_MAX_M`
    // has `deferred != null` and `inj_out == null`, which falls back to `encodeHcWrite + encodeHcRead`.
    const final_mixer_needs_legacy_hc = spec.emit_logits and spec.regime != .prefill and !is_batched_decode and spec.tokens_in_step > HC_DEC_MAX_M;
    const has_affine_hc = spec.active_route == .oq4e;
    const fast_affine_hc = has_affine_hc and spec.fast_caps.affine_q8_hc;
    const need_legacy_hc = (!fast_hc and !fast_affine_hc) or (fast_hc and final_mixer_needs_legacy_hc);
    const group_hc = has_tnx_hc and spec.regime == .decode_batch and
        step_kernels.GroupHcPolicy.takes(spec.fast_caps.group_hc, spec.tokens_in_step);
    const has_tnx_hc_dec = has_tnx_hc and !group_hc and (is_batched_decode or spec.tokens_in_step <= HC_DEC_MAX_M or spec.emit_logits);
    const has_tnx_hc_pre = has_tnx_hc and !is_batched_decode and spec.tokens_in_step > HC_DEC_MAX_M;
    const has_affine_hc_dec = has_affine_hc and
        (spec.tokens_in_step <= turbonax_hc.graphs.AFFINE_Q8G64_MAX_M or spec.emit_logits);
    const has_affine_hc_pre = has_affine_hc and
        spec.tokens_in_step > turbonax_hc.graphs.AFFINE_Q8G64_MAX_M;
    const hc_affine_m_dec: i32 = if (spec.tokens_in_step <= turbonax_hc.graphs.AFFINE_Q8G64_MAX_M) m else 1;
    const moe_rows = moeLaunchRows(spec.regime, spec.tokens_in_step);
    const hc_m_dec: i32 = if (is_batched_decode)
        m
    else if (spec.tokens_in_step <= HC_DEC_MAX_M)
        @intCast(@min(spec.tokens_in_step, HC_DEC_ROUND_ROWS))
    else
        1;
    const need_lin_rot = spec.tokens_in_step <= step_kernels.DENSE_GEMV_MAX_ROWS or
        (spec.active_route == .hint8 and spec.tokens_in_step < HINT4L_UNPACK_MIN_M);
    const has_tnx_gdn_dec_1disp = spec.active_route == .hint8 and
        (is_batched_decode or
            turbonax_gdn.gdn_unified.isServedDecodeTl(@intCast(spec.tokens_in_step)) or
            (spec.regime == .tree_verify and
                (turbonax_gdn.gdn_unified.isServedVerifyTl(@intCast(spec.tokens_in_step)) or
                    turbonax_gdn.gdn_unified.isServedTreeTl(@intCast(spec.tokens_in_step)))));
    const has_tnx_gdn_small_pre = spec.active_route == .hint8 and
        spec.tokens_in_step > step_kernels.DENSE_GEMV_MAX_ROWS and
        spec.tokens_in_step < turbonax_gdn.wy_prep.MIN_SEQ_LEN;
    const gdn_piece_rows: ?u32 = if (spec.active_route == .hint8 and spec.regime != .tree_verify)
        gdnPieceFirstRows(spec.tokens_in_step)
    else
        null;
    const has_gdn_piece = gdn_piece_rows != null;
    const fast_gdn = has_tnx_gdn and spec.fast_caps.joined_gdn;
    const need_legacy_gdn = !fast_gdn;
    const need_gdn_bf16_gate = need_legacy_gdn or spec.active_route != .hint8;
    const has_joined_qkvi = spec.active_route == .hint8;
    const has_attn_rope_angles = has_joined_qkvi and (is_batched_decode or spec.tokens_in_step <= turbonax_qsa.qsa_unified.ATTN_PREP_JOINED_MAX_S);
    const fast_qkvi = has_joined_qkvi and spec.tokens_in_step > step_kernels.DENSE_GEMV_MAX_ROWS and spec.fast_caps.joined_qkvi;
    const fast_l267_qkv_prep = fast_qkvi and
        use_tnx_qsa_scores_f16 and
        spec.fast_caps.hint8_o_proj and
        spec.tokens_in_step >= @max(turbonax_qsa.attn_prefill_qkv_prep.MIN_SEQ_LEN, spec.cfg.qsa.budget + qsa_blk_sz) and
        spec.tokens_in_step <= @min(turbonax_qsa.attn_prefill_qkv_prep.MAX_SEQ_LEN, turbonax_qsa.attn_prefill_epilogue.MAX_M);
    const need_legacy_attn_qkv = !fast_l267_qkv_prep;
    const fast_shared_s1 = spec.active_route == .hint8 and
        spec.fast_caps.joined_shared_gu and
        moe_rows > turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M and
        spec.tokens_in_step <= turbonax_nax_int8.moe_dense_stage1.MAX_M and
        spec.sh_inter == turbonax_nax_int8.moe_dense_stage1.INTER_DIM;
    const unpack_min_m = if (spec.hint4l_thresholds) |t| t.unpack_min_m else configuredUnpackMinM();
    const eff_coop_min_m = effectiveHint4CoopMinM(spec.fast_caps.hint4v2_experts, unpack_min_m);
    const has_coop = hasCoopB256Moe(spec.active_route, moe_rows, spec.cfg) and
        (!spec.fast_caps.transient_hint4l_unpack or spec.tokens_in_step >= eff_coop_min_m);
    const fast_coop = has_coop and spec.fast_caps.coop_moe;
    const has_oq4e_compact_moe = hasOq4eCompactMoe(spec.active_route, spec.tokens_in_step, spec.cfg);
    const fast_oq4e_compact_moe = has_oq4e_compact_moe and spec.fast_caps.oq4e_compact_moe;
    const need_legacy_moe = !fast_coop and !fast_oq4e_compact_moe;

    // ── PHASE_PERSISTENT (0): live across layers or CPU-initialized before the loop ──
    const h_a = plan.addInPhase("h_a", &.{ m, hc, h }, .bfloat16, true, PHASE_PERSISTENT) catch unreachable;
    const h_b = plan.addInPhase("h_b", &.{ m, hc, h }, .bfloat16, true, PHASE_PERSISTENT) catch unreachable;
    const mixed = plan.addInPhase("mixed", &.{ m, h }, .bfloat16, true, PHASE_PERSISTENT) catch unreachable;
    const inj = plan.addInPhase("inj", &.{ m, hc }, .bfloat16, true, PHASE_PERSISTENT) catch unreachable;
    const inj_b = plan.addInPhase("inj_b", &.{ m, hc }, .bfloat16, true, PHASE_PERSISTENT) catch unreachable;
    const br_out = plan.addInPhase("br_out", &.{ m, h }, .bfloat16, true, PHASE_PERSISTENT) catch unreachable;
    const lin_h_rot_rows: i32 = if (need_lin_rot) m else lm_rows;
    const lin_h = addLinearScratchInPhase(&plan, m, h, lin_h_rot_rows, need_lin_rot or spec.emit_logits, true, PHASE_PERSISTENT);
    const hc_ones_lr = plan.addInPhase("ones_lr", &.{ m, lr }, .bfloat16, need_legacy_hc or has_affine_hc_pre, PHASE_PERSISTENT) catch unreachable;
    const hc_two_s = plan.addInPhase("two_s", &.{1}, .bfloat16, need_legacy_hc, PHASE_PERSISTENT) catch unreachable;
    const qsa_pos_i32 = plan.addInPhase("qsa_pos_i32", &.{1}, .int32, true, PHASE_PERSISTENT) catch unreachable;
    const attn_rope_angles = plan.addInPhase("attn_rope_angles", &.{ m, 64 }, .float32, has_attn_rope_angles, PHASE_PERSISTENT) catch unreachable;
    const attn_rope_probe = plan.addInPhase("attn_rope_probe", &.{ 1, 1, m, 64 }, .float32, has_attn_rope_angles, PHASE_PERSISTENT) catch unreachable;
    const moe_id_toks = plan.addInPhase("moe_id_toks", &.{ta}, .uint32, need_legacy_moe, PHASE_PERSISTENT) catch unreachable;
    const ple_toks = plan.addInPhase("ple_toks", &.{ m, nsz }, .uint32, spec.has_ple, PHASE_PERSISTENT) catch unreachable;
    const ple_params = plan.addInPhase("ple_params", &.{81}, .int64, spec.has_ple, PHASE_PERSISTENT) catch unreachable;
    const ple_zero_state = plan.addInPhase("ple_zero_state", &.{ 1, ple_st_len, kh }, .bfloat16, spec.has_ple, PHASE_PERSISTENT) catch unreachable;
    const logits_bf16 = plan.addInPhase("logits_bf16", &.{ lm_rows, @intCast(spec.cfg.vocab_size) }, .bfloat16, spec.emit_logits, PHASE_PERSISTENT) catch unreachable;
    // Host-staged MTP observe inputs live in `PHASE_PERSISTENT` (strictly `< sc.persistent_end`)
    // so NO GPU phase (`PHASE_HC..PHASE_MOE` or `mtp_sc`) can ever clobber them inside the open CB.
    const mtp_tok_ids = plan.addInPhase("mtp_tok_ids", &.{m}, .int32, true, PHASE_PERSISTENT) catch unreachable;
    const mtp_need_hc_const = !has_tnx_hc or spec.fast_caps.mtp_legacy_hc;
    const mtp_ones_lr = plan.addInPhase("mtp_ones_lr", &.{ @min(m, @as(i32, @intCast(drafter_mtp.MAX_OBSERVE_ROWS))), lr }, .bfloat16, mtp_need_hc_const, PHASE_PERSISTENT) catch unreachable;
    const mtp_two_s = plan.addInPhase("mtp_two_s", &.{1}, .bfloat16, mtp_need_hc_const, PHASE_PERSISTENT) catch unreachable;
    const embed_tok_u32 = plan.addInPhase("embed_tok_u32", &.{m}, .uint32, spec.fast_caps.affine_embed, PHASE_PERSISTENT) catch unreachable;
    const use_gpu_bf16_embed = !spec.fast_caps.affine_embed and spec.tokens_in_step >= GPU_EMBED_TAKE_MIN_M;
    const embed_tok_i32 = plan.addInPhase("embed_tok_i32", &.{m}, .int32, use_gpu_bf16_embed, PHASE_PERSISTENT) catch unreachable;
    // 32 MiB split-K F32 accumulator scratch for `turbonax_nax_bf16.affine_matmul` (`routes/oq4e`
    // with `M >= 2` only; 0 bytes on `M == 1` decode and on `routes/hint8`).
    const affine_splitk_scratch = plan.addInPhase("affine_splitk_scratch", &.{linear_dispatch.TRUNK_SPLITK_FLOATS}, .float32, needsAffineSplitkScratch(spec.active_route, spec.tokens_in_step), PHASE_PERSISTENT) catch unreachable;
    const is_verify_step = spec.regime == .tree_verify and spec.tokens_in_step <= spec_decode.MAX_VERIFY_TOKENS;
    const verify_tree_rope_angles = plan.addInPhase("verify_tree_rope_angles", &.{ m, 64 }, .float32, is_verify_step and has_attn_rope_angles, PHASE_PERSISTENT) catch unreachable;
    const verify_tree_rope_depths = plan.addInPhase("verify_tree_rope_depths", &.{m}, .int32, is_verify_step and has_attn_rope_angles, PHASE_PERSISTENT) catch unreachable;
    const verify_tree_gdn_parents = plan.addInPhase("verify_tree_gdn_parents", &.{6 * m}, .int32, is_verify_step, PHASE_PERSISTENT) catch unreachable;
    const verify_tree_ple_taps = plan.addInPhase("verify_tree_ple_taps", &.{m * @as(i32, @intCast(@max(spec.ple_k_size, 2)))}, .int32, is_verify_step and spec.has_ple, PHASE_PERSISTENT) catch unreachable;
    const verify_qsa_ancb = plan.addInPhase("verify_qsa_ancb", &.{m}, .uint32, is_verify_step or is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    const verify_qsa_gids = plan.addInPhase("verify_qsa_gids", &.{8 * m * @as(i32, @intCast(qsa_blk_sz))}, .int32, is_verify_step or is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    const verify_qsa_vflags = plan.addInPhase("verify_qsa_vflags", &.{8 * m}, .int32, is_verify_step or is_batched_decode, PHASE_PERSISTENT) catch unreachable;

    // The first slots of their phases: experts are unpacked at the same time as `o_proj`, the hyper connections and the
    // shared expert, and their slab lies behind the start of every other phase.
    const packed_rows = if (spec.fast_caps.packed_trunk) spec.tokens_in_step else 0;
    // Without the fused kernels the hyper connections go through `encodeLinear`.
    const unpacks_hc = trunkIsUnpacked(.hyper_connection, packed_rows) or (need_legacy_hc and linear_dispatch.trunkLinearNeedsUnpack(packed_rows));
    const unpacks_shared = spec.fast_caps.packed_trunk and trunkIsUnpacked(.shared_expert, moe_rows);
    const trunk_i8: TrunkUnpackSlots(usize) = .{
        .gdn = plan.addInPhase("trunk_i8_gdn", &.{ TrunkUnpackRows.GDN, h }, .int8, trunkIsUnpacked(.gdn, packed_rows), PHASE_GDN) catch unreachable,
        .attn = plan.addInPhase("trunk_i8_attn", &.{ TrunkUnpackRows.ATTN, h }, .int8, trunkIsUnpacked(.attn, packed_rows), PHASE_ATTN) catch unreachable,
        .ple = plan.addInPhase("trunk_i8_ple", &.{ TrunkUnpackRows.PLE, ple_emb_d }, .int8, spec.has_ple and trunkIsUnpacked(.ple, packed_rows), PHASE_PLE) catch unreachable,
        .hc_down = plan.addInPhase("trunk_i8_hc_down", &.{ lr, kh }, .int8, unpacks_hc, PHASE_HC) catch unreachable,
        .hc_up = plan.addInPhase("trunk_i8_hc_up", &.{ kh, lr }, .int8, unpacks_hc, PHASE_HC) catch unreachable,
        .shared_gu = plan.addInPhase("trunk_i8_shared_gu", &.{ @intCast(spec.sh_inter * 2), h }, .int8, unpacks_shared, PHASE_MOE) catch unreachable,
        .shared_dn = plan.addInPhase("trunk_i8_shared_dn", &.{ h, @intCast(spec.sh_inter) }, .int8, unpacks_shared, PHASE_MOE) catch unreachable,
    };

    // ── PHASE_HC (1): Hyper-Connection read/write between sub-layers ──
    const lin_kh = addLinearScratchInPhase(&plan, m, kh, lin_h_rot_rows, need_legacy_hc and (need_lin_rot or spec.emit_logits), need_legacy_hc, PHASE_HC);
    const lin_lr = addLinearScratchInPhase(&plan, m, lr, lin_h_rot_rows, need_legacy_hc and (need_lin_rot or spec.emit_logits), need_legacy_hc, PHASE_HC);
    const hc_n4_rows: i32 = if (need_legacy_hc or has_affine_hc_pre) m else if (has_affine_hc_dec) hc_affine_m_dec else hc_m_dec;
    const hc_n4_unit = plan.addInPhase("hc_n4_unit", &.{ m, hc, h }, .bfloat16, need_legacy_hc, PHASE_HC) catch unreachable;
    const hc_n4 = plan.addInPhase("hc_n4", &.{ hc_n4_rows, hc, h }, .bfloat16, need_legacy_hc or has_tnx_hc_dec or has_affine_hc_dec or has_affine_hc_pre, PHASE_HC) catch unreachable;
    const hc_down = plan.addInPhase("hc_down", &.{ m, lr }, .bfloat16, need_legacy_hc or has_affine_hc_pre, PHASE_HC) catch unreachable;
    const hc_act = plan.addInPhase("hc_act", &.{ m, lr }, .bfloat16, need_legacy_hc or has_affine_hc_pre, PHASE_HC) catch unreachable;
    const hc_up = plan.addInPhase("hc_up", &.{ m, kh }, .bfloat16, need_legacy_hc, PHASE_HC) catch unreachable;
    const hc_mix = plan.addInPhase("hc_mix", &.{ m, hc, h }, .bfloat16, need_legacy_hc, PHASE_HC) catch unreachable;
    const hc_prod = plan.addInPhase("hc_prod", &.{ m, hc, h }, .bfloat16, need_legacy_hc, PHASE_HC) catch unreachable;
    const hc_raw_inj = plan.addInPhase("hc_raw_inj", &.{ m, hc }, .bfloat16, need_legacy_hc, PHASE_HC) catch unreachable;
    const hc_sig_inj = plan.addInPhase("hc_sig_inj", &.{ m, hc }, .bfloat16, need_legacy_hc, PHASE_HC) catch unreachable;
    const hc_add4 = plan.addInPhase("hc_add4", &.{ m, hc, h }, .bfloat16, need_legacy_hc, PHASE_HC) catch unreachable;
    const hc_down_part_f32 = plan.addInPhase("hc_down_part_f32", &.{ hc_m_dec, 4, 256 }, .float32, has_tnx_hc_dec, PHASE_HC) catch unreachable;
    const hc_inj_part_f32 = plan.addInPhase("hc_inj_part_f32", &.{ hc_m_dec, 4, 4 }, .float32, has_tnx_hc_dec, PHASE_HC) catch unreachable;
    const hc_affine_parts_f32 = plan.addInPhase("hc_affine_parts_f32", &.{ hc_affine_m_dec, 4, turbonax_hc.graphs.AFFINE_Q8G64_PARTS_COLS }, .float32, has_affine_hc_dec, PHASE_HC) catch unreachable;
    const hc_split_k: i32 = if (group_hc) @intCast(turbonax_hc.legacy_hc.smallMDownPolicy(spec.tokens_in_step).split_k) else 4;
    const has_hc_act = has_tnx_hc_pre or group_hc;
    const hc_inv_rms_f32 = plan.addInPhase("hc_inv_rms_f32", &.{ m, 4 }, .float32, has_hc_act, PHASE_HC) catch unreachable;
    const hc_down_part_f16 = plan.addInPhase("hc_down_part_f16", &.{ hc_split_k, m, 256 }, .float16, has_hc_act, PHASE_HC) catch unreachable;
    const hc_inj_part_pf_f32 = plan.addInPhase("hc_inj_part_pf_f32", &.{ 4, m, 4 }, .float32, has_hc_act, PHASE_HC) catch unreachable;
    const hc_act_q_i8 = plan.addInPhase("hc_act_q_i8", &.{ m, 256 }, .int8, has_hc_act, PHASE_HC) catch unreachable;
    const hc_act_s_f32 = plan.addInPhase("hc_act_s_f32", &.{m}, .float32, has_hc_act, PHASE_HC) catch unreachable;
    const hc_group_xq_i8 = plan.addInPhase("hc_group_xq_i8", &.{ m, 8192 }, .int8, group_hc, PHASE_HC) catch unreachable;
    const hc_group_xs_f32 = plan.addInPhase("hc_group_xs_f32", &.{ 32, m }, .float32, group_hc, PHASE_HC) catch unreachable;

    // ── PHASE_GDN (2): Gated DeltaNet linear-attention layers ──
    const lin_gdn = addLinearScratchInPhase(&plan, m, val_dim, m, need_lin_rot, true, PHASE_GDN);
    const gdn_qkv = plan.addInPhase("gdn_qkv", &.{ m, qkv_dim }, .bfloat16, need_legacy_gdn, PHASE_GDN) catch unreachable;
    const gdn_z = plan.addInPhase("gdn_z", &.{ m, val_dim }, .bfloat16, need_gdn_bf16_gate, PHASE_GDN) catch unreachable;
    const gdn_a = plan.addInPhase("gdn_a", &.{ m, @intCast(spec.gdn_hv) }, .bfloat16, need_legacy_gdn, PHASE_GDN) catch unreachable;
    const gdn_b = plan.addInPhase("gdn_b", &.{ m, @intCast(spec.gdn_hv) }, .bfloat16, need_legacy_gdn, PHASE_GDN) catch unreachable;
    const gdn_q = plan.addInPhase("gdn_q", &.{ 1, m, @intCast(spec.gdn_hk), @intCast(spec.gdn_dk) }, .bfloat16, need_legacy_gdn, PHASE_GDN) catch unreachable;
    const gdn_k = plan.addInPhase("gdn_k", &.{ 1, m, @intCast(spec.gdn_hk), @intCast(spec.gdn_dk) }, .bfloat16, need_legacy_gdn, PHASE_GDN) catch unreachable;
    const gdn_v = plan.addInPhase("gdn_v", &.{ 1, m, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk) }, .bfloat16, need_legacy_gdn, PHASE_GDN) catch unreachable;
    const gdn_g = plan.addInPhase("gdn_g", &.{ 1, m, @intCast(spec.gdn_hv) }, .float32, need_legacy_gdn, PHASE_GDN) catch unreachable;
    const gdn_beta = plan.addInPhase("gdn_beta", &.{ 1, m, @intCast(spec.gdn_hv) }, .float32, need_legacy_gdn, PHASE_GDN) catch unreachable;
    const gdn_y = plan.addInPhase("gdn_y", &.{ 1, m, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk) }, .bfloat16, true, PHASE_GDN) catch unreachable;
    const gdn_gated = plan.addInPhase("gdn_gated", &.{ m, val_dim }, .bfloat16, need_gdn_bf16_gate, PHASE_GDN) catch unreachable;
    const gdn_qkvz = plan.addInPhase("gdn_qkvz", &.{ m, 12288 }, .bfloat16, has_tnx_gdn or has_tnx_gdn_dec_1disp or has_tnx_gdn_small_pre or has_gdn_piece, PHASE_GDN) catch unreachable;
    const piece_m: i32 = @intCast(gdn_piece_rows orelse 1);
    const gdn_piece_pk = plan.addInPhase("gdn_piece_pk", &.{ piece_m, 16, 128 }, .float32, has_gdn_piece, PHASE_GDN) catch unreachable;
    const gdn_piece_pv = plan.addInPhase("gdn_piece_pv", &.{ piece_m, 32, 128 }, .float32, has_gdn_piece, PHASE_GDN) catch unreachable;
    const gdn_piece_pg = plan.addInPhase("gdn_piece_pg", &.{ piece_m, 32, 2 }, .float32, has_gdn_piece, PHASE_GDN) catch unreachable;
    const gdn_piece_conv_in = plan.addInPhase("gdn_piece_conv_in", &.{ 3 + piece_m, 8192 }, .bfloat16, has_gdn_piece, PHASE_GDN) catch unreachable;
    const gdn_ab = plan.addInPhase("gdn_ab", &.{ m, 64 }, .bfloat16, has_tnx_gdn or has_tnx_gdn_small_pre, PHASE_GDN) catch unreachable;
    const gdn_qkvab_m1 = plan.addInPhase("gdn_qkvab_m1", &.{ 1, Oq4eJoinedM1Policy.GDN_TOTAL_ROWS }, .bfloat16, spec.tokens_in_step == 1 and spec.fast_caps.oq4e_joined_gdn_m1, PHASE_GDN) catch unreachable;
    const gdn_wy_w = plan.addInPhase("gdn_wy_w", &.{ 1, 32, gdn_nc, 64, 128 }, .bfloat16, has_tnx_gdn, PHASE_GDN) catch unreachable;
    const gdn_wy_u = plan.addInPhase("gdn_wy_u", &.{ 1, 32, gdn_nc, 64, 128 }, .bfloat16, has_tnx_gdn, PHASE_GDN) catch unreachable;
    const gdn_wy_a = plan.addInPhase("gdn_wy_a", &.{ 1, 32, gdn_nc, 64, 64 }, .bfloat16, has_tnx_gdn, PHASE_GDN) catch unreachable;
    const gdn_wy_gcum = plan.addInPhase("gdn_wy_gcum", &.{ 1, 32, gdn_nc, 64 }, .float32, has_tnx_gdn, PHASE_GDN) catch unreachable;
    const gdn_wy_q = plan.addInPhase("gdn_wy_q", &.{ 1, gdn_sqk, 16, 128 }, .bfloat16, has_tnx_gdn, PHASE_GDN) catch unreachable;
    const gdn_wy_k = plan.addInPhase("gdn_wy_k", &.{ 1, gdn_sqk, 16, 128 }, .bfloat16, has_tnx_gdn, PHASE_GDN) catch unreachable;
    const has_oq4e_gdn_dec = spec.active_route == .oq4e and spec.tokens_in_step <= OQ4E_FUSED_MAX_ROWS;
    const gdn_conv_next = plan.addInPhase("gdn_conv_next", &.{ 1, 3, 8192 }, .bfloat16, has_tnx_gdn or has_tnx_gdn_dec_1disp or has_oq4e_gdn_dec, PHASE_GDN) catch unreachable;
    const gdn_state_next = plan.addInPhase("gdn_state_next", &.{ 1, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk), @intCast(spec.gdn_dk) }, .float32, true, PHASE_GDN) catch unreachable;
    // The F32 state between the two scans of a step with a `StateTap`. A slot with F32 state writes it to the tap.
    const gdn_state_mid = plan.addInPhase("gdn_state_mid", &.{ 1, 32, 128, 128 }, .float32, has_tnx_gdn and !spec.cfg.gdn_state_f32 and spec.tokens_in_step >= 2 * StateTap.BLOCK, PHASE_GDN) catch unreachable;
    const gdn_state_next_bf16 = plan.addInPhase("gdn_state_next_bf16", &.{ 1, 32, 128, 128 }, .bfloat16, has_tnx_gdn or has_tnx_gdn_dec_1disp, PHASE_GDN) catch unreachable;

    // ── PHASE_ATTN (3): Full-Attention + QSA layers ──
    const lin_attn = addLinearScratchInPhase(&plan, m, q_tot, m, need_lin_rot, true, PHASE_ATTN);
    const attn_q_full = plan.addInPhase("attn_q_full", &.{ m, q_tot * 2 }, .bfloat16, !fast_qkvi, PHASE_ATTN) catch unreachable;
    const attn_qkvi = plan.addInPhase("attn_qkvi", &.{ m, 9856 }, .bfloat16, has_joined_qkvi, PHASE_ATTN) catch unreachable;
    const attn_qkvi_m1 = plan.addInPhase("attn_qkvi_m1", &.{ 1, Oq4eJoinedM1Policy.ATTN_TOTAL_ROWS }, .bfloat16, spec.tokens_in_step == 1 and spec.fast_caps.oq4e_joined_attn_m1, PHASE_ATTN) catch unreachable;
    const attn_q_raw = plan.addInPhase("attn_q_raw", &.{ m, hq, hd }, .bfloat16, need_legacy_attn_qkv, PHASE_ATTN) catch unreachable;
    const attn_q_gate = plan.addInPhase("attn_q_gate", &.{ m, hq, hd }, .bfloat16, need_legacy_attn_qkv, PHASE_ATTN) catch unreachable;
    const attn_q_norm = plan.addInPhase("attn_q_norm", &.{ m, hq, hd }, .bfloat16, need_legacy_attn_qkv, PHASE_ATTN) catch unreachable;
    const attn_q_rot = plan.addInPhase("attn_q_rot", &.{ 1, hq, m, hd }, .bfloat16, need_legacy_attn_qkv, PHASE_ATTN) catch unreachable;
    const attn_k_raw = plan.addInPhase("attn_k_raw", &.{ m, hkv, hd }, .bfloat16, need_legacy_attn_qkv, PHASE_ATTN) catch unreachable;
    const attn_k_norm = plan.addInPhase("attn_k_norm", &.{ m, hkv, hd }, .bfloat16, need_legacy_attn_qkv, PHASE_ATTN) catch unreachable;
    const attn_k_rot = plan.addInPhase("attn_k_rot", &.{ 1, hkv, m, hd }, .bfloat16, need_legacy_attn_qkv, PHASE_ATTN) catch unreachable;
    const attn_v_raw = plan.addInPhase("attn_v_raw", &.{ m, hkv, hd }, .bfloat16, need_legacy_attn_qkv, PHASE_ATTN) catch unreachable;
    const attn_sdpa_dedicated = plan.addInPhase("attn_sdpa", &.{ 1, hq, m, hd }, .bfloat16, fast_l267_qkv_prep, PHASE_ATTN) catch unreachable;
    const has_unified_dense_sdpa = (spec.active_route == .oq4e or spec.active_route == .hint8) and
        (is_batched_decode or spec.tokens_in_step <= turbonax_qsa.MAX_SLICED_PROMPT_M);
    const dense_sdpa_m: i32 = if (is_batched_decode)
        m
    else if (has_unified_dense_sdpa)
        @min(m, @as(i32, @intCast(turbonax_qsa.qsa_unified.MAX_VERIFY_ROWS)))
    else
        1;
    const dense_sdpa_blks: i32 = if (spec.active_route == .oq4e)
        @intCast(turbonax_qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS)
    else
        @intCast(turbonax_qsa.qsa_unified.DENSE_SDPA_P1_BLOCKS);
    // Plan 2 uses `[M, 16, 128, 256]` bf16 (2B); Plan 1 uses `[M, 16, 32, 256]` f32 (4B = 64 bf16 blocks).
    const dense_sdpa_third_bf16_blks: i32 = if (spec.active_route == .oq4e)
        @intCast(turbonax_qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS)
    else
        @intCast(turbonax_qsa.qsa_unified.DENSE_SDPA_P1_BLOCKS * 2);
    const oq4e_sdpa_maxs = plan.addInPhase("oq4e_sdpa_maxs", &.{ dense_sdpa_m, 16, dense_sdpa_blks }, .float32, has_unified_dense_sdpa, PHASE_ATTN) catch unreachable;
    const oq4e_sdpa_sums = plan.addInPhase("oq4e_sdpa_sums", &.{ dense_sdpa_m, 16, dense_sdpa_blks }, .float32, has_unified_dense_sdpa, PHASE_ATTN) catch unreachable;
    const oq4e_sdpa_third = plan.addInPhase("oq4e_sdpa_third", &.{ dense_sdpa_m, 16, dense_sdpa_third_bf16_blks, 256 }, .bfloat16, has_unified_dense_sdpa, PHASE_ATTN) catch unreachable;

    const qsa_qk_raw = plan.addInPhase("qsa_qk_raw", &.{ m, @intCast((qsa_nh + 1) * qsa_hd) }, .bfloat16, true, PHASE_ATTN) catch unreachable;
    const qsa_q_raw = plan.addInPhase("qsa_q_raw", &.{ m, @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16, !use_tnx_qsa_scores_f16, PHASE_ATTN) catch unreachable;
    const qsa_q_norm = plan.addInPhase("qsa_q_norm", &.{ m, @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16, !use_tnx_qsa_scores_f16, PHASE_ATTN) catch unreachable;
    const qsa_q_rot = plan.addInPhase("qsa_q_rot", &.{ 1, @intCast(qsa_nh), m, @intCast(qsa_hd) }, .bfloat16, true, PHASE_ATTN) catch unreachable;
    const qsa_k_raw = plan.addInPhase("qsa_k_raw", &.{ m, @intCast(qsa_hd) }, .bfloat16, true, PHASE_ATTN) catch unreachable;
    const qsa_cat_k = plan.addInPhase("qsa_cat_k", &.{ @intCast(qsa_max_cat), @intCast(qsa_hd) }, .bfloat16, true, PHASE_ATTN) catch unreachable;
    const qsa_scores_dt: qs.DType = if (use_tnx_qsa_scores_f16) .float16 else .float32;
    const qsa_score_tile_m: i32 = @intCast(computeQsaScoreTileRows(@intCast(m), @intCast(qsa_nb), qsa_scores_dt, spec.gpu_cores));
    const qsa_scores = plan.addInPhase("qsa_scores", &.{ qsa_score_tile_m, qsa_nb }, qsa_scores_dt, true, PHASE_ATTN) catch unreachable;
    const qsa_ids = plan.addInPhase("qsa_ids", &.{ m, qsa_k_sel }, .int32, true, PHASE_ATTN) catch unreachable;
    const need_qsa_select_split = (is_batched_decode or spec.tokens_in_step <= turbonax_qsa.SELECT_SPLIT_MAX_ROWS) and
        (@as(u32, @intCast(qsa_nb)) + 8) >= turbonax_qsa.SELECT_SPLIT_MIN_NB;
    const qsa_select_split_local = plan.addInPhase(
        "qsa_select_split_local",
        &.{ 1, m, @intCast(turbonax_qsa.SELECT_SPLIT_G * turbonax_qsa.SELECT_SPLIT_TOPK) },
        .int32,
        need_qsa_select_split,
        PHASE_ATTN,
    ) catch unreachable;
    const qsa_pacc = plan.addInPhase("qsa_pacc", &.{ hq, @intCast(qsa_splits), hd }, .float32, true, PHASE_ATTN) catch unreachable;
    const qsa_pml = plan.addInPhase("qsa_pml", &.{ hq, @intCast(qsa_splits), 2 }, .float32, true, PHASE_ATTN) catch unreachable;
    const qsa_q_q = plan.addInPhase("qsa_q_q", &.{ 1, 4, m, 128 }, .int8, true, PHASE_ATTN) catch unreachable;
    const qsa_q_s = plan.addInPhase("qsa_q_s", &.{4 * m}, .float32, true, PHASE_ATTN) catch unreachable;
    const qsa_k_pool_q = plan.addInPhase("qsa_k_pool_q", &.{ 1, qsa_nb, 128 }, .int8, !spec.has_persistent_qsa_pool_q, PHASE_ATTN) catch unreachable;
    const qsa_k_pool_s = plan.addInPhase("qsa_k_pool_s", &.{qsa_nb}, .float32, !spec.has_persistent_qsa_pool_q, PHASE_ATTN) catch unreachable;
    const qsa_kv_part = plan.addInPhase("qsa_kv_part", &.{ 2, 2, 64, 256 }, .float32, has_tnx_qsa_pre, PHASE_ATTN) catch unreachable;
    const qsa_k_mu = plan.addInPhase("qsa_k_mu", &.{ 1, 2, 256 }, .float32, has_tnx_qsa_pre, PHASE_ATTN) catch unreachable;
    const qsa_vm = plan.addInPhase("qsa_vm", &.{ 1, 2, 256 }, .float32, has_tnx_qsa_pre, PHASE_ATTN) catch unreachable;
    const qsa_kv_kq = plan.addInPhase("qsa_kv_kq", &.{ 1, 2, l_pad_cap, 256 }, .int8, has_tnx_qsa_pre, PHASE_ATTN) catch unreachable;
    const qsa_kv_vq = plan.addInPhase("qsa_kv_vq", &.{ 1, 2, l_pad_cap, 256 }, .int8, has_tnx_qsa_pre, PHASE_ATTN) catch unreachable;
    const qsa_kv_ks = plan.addInPhase("qsa_kv_ks", &.{2 * l_pad_cap}, .float32, has_tnx_qsa_pre, PHASE_ATTN) catch unreachable;
    const qsa_attn_qq = plan.addInPhase("qsa_attn_qq", &.{ 1, 16, m, 256 }, .int8, has_tnx_qsa_pre, PHASE_ATTN) catch unreachable;
    const qsa_attn_qs = plan.addInPhase("qsa_attn_qs", &.{16 * m}, .float32, has_tnx_qsa_pre, PHASE_ATTN) catch unreachable;
    // Hoisted per-layer verify & batched-decode QSA buffers in `PHASE_ATTN`:
    // reused across all 10 full-attention layers instead of 10x monotonic allocations.
    const need_per_row_qsa_dec = is_verify_step or is_batched_decode;
    const verify_scores_f32 = plan.addInPhase("verify_scores_f32", &.{ 1, m, qsa_nb + 8 }, .float32, need_per_row_qsa_dec, PHASE_ATTN) catch unreachable;
    const verify_qsa_pacc = plan.addInPhase("verify_qsa_pacc", &.{ m, 16, @intCast(turbonax_qsa.graphs.DECODE_NS_65), 256 }, .float32, need_per_row_qsa_dec, PHASE_ATTN) catch unreachable;
    const verify_qsa_pml = plan.addInPhase("verify_qsa_pml", &.{ m, 16, @intCast(turbonax_qsa.graphs.DECODE_NS_65), 2 }, .float32, need_per_row_qsa_dec, PHASE_ATTN) catch unreachable;
    const batched_attn_q_rot = plan.addInPhase("batched_attn_q_rot", &.{ m, hq, 1, hd }, .bfloat16, is_batched_decode, PHASE_ATTN) catch unreachable;
    const batched_qsa_q_rot = plan.addInPhase("batched_qsa_q_rot", &.{ m, @intCast(qsa_nh), 1, @intCast(qsa_hd) }, .bfloat16, is_batched_decode, PHASE_ATTN) catch unreachable;
    const batched_attn_sdpa = plan.addInPhase("batched_attn_sdpa", &.{ m, hq, 1, hd }, .bfloat16, is_batched_decode, PHASE_ATTN) catch unreachable;
    const batched_attn_oq_bhsd = plan.addInPhase("batched_attn_oq_bhsd", &.{ 1, hq, m, hd }, .bfloat16, is_batched_decode, PHASE_ATTN) catch unreachable;
    const batched_qsa_k_new = plan.addInPhase("batched_qsa_k_new", &.{ 1, hkv, m, hd }, .bfloat16, is_batched_decode, PHASE_ATTN) catch unreachable;
    const batched_qsa_v_new = plan.addInPhase("batched_qsa_v_new", &.{ 1, hkv, m, hd }, .bfloat16, is_batched_decode, PHASE_ATTN) catch unreachable;
    var n_full_layers_u32: u32 = 0;
    for (0..spec.cfg.num_hidden_layers) |li| {
        if (spec.cfg.isFullAttnLayer(@intCast(li))) n_full_layers_u32 += 1;
    }
    const n_full_layers_i32: i32 = @intCast(@max(n_full_layers_u32, 1));
    const qsa_req_words: i32 = @intCast(turbonax_qsa.many_requests.REQUEST_WORDS);
    const batched_qsa_commit_table = plan.addInPhase("batched_qsa_commit_table", &.{ n_full_layers_i32 * m, qsa_req_words }, .uint32, is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    // Two lists for each layer: `encodeBlockQsaShared` has one for the attention and one for the scores.
    const batched_qsa_score_table = plan.addInPhase("batched_qsa_score_table", &.{ 2 * n_full_layers_i32 * m, qsa_req_words }, .uint32, is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    const batched_qsa_extra_table = plan.addInPhase("batched_qsa_extra_table", &.{2 * n_full_layers_i32 * m}, .uint32, is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    const batched_gdn_table = plan.addInPhase("batched_gdn_table", &.{ @max(@as(i32, @intCast(spec.cfg.num_hidden_layers - n_full_layers_u32)), 1) * m, 4 }, .uint32, is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    const batched_qsa_ancestors = plan.addInPhase("batched_qsa_ancestors", &.{m}, .uint32, is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    const batched_qsa_acc_lens = plan.addInPhase("batched_qsa_acc_lens", &.{m}, .int32, is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    const batched_qsa_path = plan.addInPhase("batched_qsa_path", &.{m}, .int32, is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    const batched_qsa_vflags = plan.addInPhase("batched_qsa_vflags", &.{ m, QSA_MAX_NEW_BLOCKS }, .int32, is_batched_decode, PHASE_PERSISTENT) catch unreachable;
    const batched_qsa_gids = plan.addInPhase("batched_qsa_gids", &.{ m, QSA_MAX_NEW_BLOCKS, 4 }, .int32, is_batched_decode, PHASE_PERSISTENT) catch unreachable;

    // ── PHASE_PLE (4): Per-Layer Embedding injection (layer 2 only) ──
    const lin_ple: ?LinearScratchIds = if (spec.has_ple and ple_emb_d != h)
        addLinearScratchInPhase(&plan, m, ple_emb_d, m, need_lin_rot, true, PHASE_PLE)
    else
        null;
    const ple_out_phase: u8 = if (spec.fast_caps.ple_host_rows or shouldHoistPleGatherToWave0(spec.tokens_in_step)) PHASE_PERSISTENT else PHASE_PLE;
    const ple_out = plan.addInPhase("ple_out", &.{ m, ple_nh, ple_hd }, .bfloat16, spec.has_ple, ple_out_phase) catch unreachable;
    const ple_conv_next = plan.addInPhase("ple_conv_next", &.{ 1, ple_st_len, kh }, .bfloat16, spec.has_ple, PHASE_PLE) catch unreachable;
    const ple_kv = plan.addInPhase("ple_kv", &.{ m, 10240 }, .bfloat16, spec.has_ple and spec.active_route == .hint8, PHASE_PLE) catch unreachable;
    const ple_tmp_a = plan.addInPhase("ple_tmp_a", &.{ m, hc, h }, .bfloat16, spec.has_ple, PHASE_PLE) catch unreachable;
    const ple_tmp_b = plan.addInPhase("ple_tmp_b", &.{ m, hc, h }, .bfloat16, spec.has_ple, PHASE_PLE) catch unreachable;
    const ple_tmp_c = plan.addInPhase("ple_tmp_c", &.{ m, hc, h }, .bfloat16, spec.has_ple, PHASE_PLE) catch unreachable;
    const ple_gate_sum = plan.addInPhase("ple_gate_sum", &.{ m, hc }, .bfloat16, spec.has_ple, PHASE_PLE) catch unreachable;
    const ple_g_sig = plan.addInPhase("ple_g_sig", &.{ m, hc }, .bfloat16, spec.has_ple, PHASE_PLE) catch unreachable;
    const ple_scaled = plan.addInPhase("ple_scaled", &.{ m, ple_emb_d }, .bfloat16, spec.has_ple and spec.fast_caps.ple_scale, PHASE_PLE) catch unreachable;

    // ── PHASE_MOE (5): Router + Routed Experts + Shared Expert ──
    const lin_sh = addLinearScratchInPhase(&plan, m, @intCast(spec.sh_inter), m, need_lin_rot, true, PHASE_MOE);
    const r_inds = plan.addInPhase("r_inds", &.{ta}, .uint32, true, PHASE_MOE) catch unreachable;
    const r_scores = plan.addInPhase("r_scores", &.{ta}, .bfloat16, true, PHASE_MOE) catch unreachable;
    const r_sg = plan.addInPhase("r_sg", &.{m}, .bfloat16, true, PHASE_MOE) catch unreachable;
    const want_hint8_bf16_router = spec.active_route == .hint8 and spec.prefill_router == .bf16;
    const is_non_35b_router = spec.cfg.num_experts != turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM;
    const need_r_logits_mlx = spec.active_route == .oq4e or want_hint8_bf16_router or is_non_35b_router;
    const r_logits_mlx = plan.addInPhase("r_logits_mlx", &.{ m, @intCast(spec.cfg.num_experts) }, .bfloat16, need_r_logits_mlx, PHASE_MOE) catch unreachable;
    const router_splitk_elems: i32 = if (want_hint8_bf16_router or is_non_35b_router)
        @intCast(qs_ops.mlx_nax_gemm.splitKScratchElemsFor(spec.tokens_in_step, spec.cfg.num_experts, spec.cfg.hidden_size, true))
    else
        0;
    const router_splitk_scratch = plan.addInPhase("router_splitk_scratch", &.{@max(router_splitk_elems, 1)}, .float32, router_splitk_elems > 0, PHASE_MOE) catch unreachable;
    const has_tnx_router_dec = spec.active_route == .hint8 and
        moe_rows <= turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M and
        !is_non_35b_router;
    const r_logits_bf16 = plan.addInPhase("r_logits_bf16", &.{ m, 256 }, .bfloat16, has_tnx_router_dec, PHASE_MOE) catch unreachable;
    const has_moe_unified = (spec.active_route == .hint8 and step_kernels.experts(.hint4l, moe_rows) == .hint4l_unified) or
        (spec.active_route == .oq4e and step_kernels.experts(.oq4e, moe_rows) == .oq4e_unified);
    const moe_u_pack: turbonax_nax_int8.moe_unified.Pack = if (spec.active_route == .oq4e) .oq4e else .hint8;
    const moe_u_m: u32 = if (has_moe_unified) spec.tokens_in_step else 1;
    const moe_u_sh: u32 = @max(spec.sh_inter, 1);
    const moe_u_sw_elems: i32 = if (has_moe_unified and spec.active_route != .oq4e)
        @intCast(turbonax_nax_int8.moe_unified.verifySwScratchElems(moe_u_pack, moe_u_m, spec.cfg.moe_intermediate_size, moe_u_sh))
    else
        1;
    const moe_u_act_elems: i32 = if (has_moe_unified)
        @intCast(turbonax_nax_int8.moe_unified.verifyActScratchElems(moe_u_pack, moe_u_m, spec.cfg.moe_intermediate_size, moe_u_sh))
    else
        1;
    const moe_u_sw_f32 = plan.addInPhase("moe_u_sw_f32", &.{moe_u_sw_elems}, .float32, has_moe_unified and spec.active_route != .oq4e, PHASE_MOE) catch unreachable;
    const moe_u_act = plan.addInPhase("moe_u_act", &.{moe_u_act_elems}, .bfloat16, has_moe_unified, PHASE_MOE) catch unreachable;
    const has_oq4e_dec_moe = spec.active_route == .oq4e and
        spec.tokens_in_step >= 1 and
        step_kernels.experts(.oq4e, spec.tokens_in_step) != null;
    const oq4e_moe_stride: i32 = @intCast(turbonax_nax_bf16.moe_decode.scratchStride(
        spec.cfg.num_experts_per_tok,
        spec.cfg.moe_intermediate_size,
        @max(spec.sh_inter, 1),
        true,
    ));
    const oq4e_moe_h = plan.addInPhase("oq4e_moe_h", &.{ m, oq4e_moe_stride }, .bfloat16, has_oq4e_dec_moe, PHASE_MOE) catch unreachable;
    const has_hint4l_smallm_moe = spec.active_route == .hint8 and
        step_kernels.experts(.hint4l, moe_rows) == null and
        spec.tokens_in_step >= turbonax_nax_int8.hint4l_moe_hybrid.HYBRID_MIN_M and
        spec.tokens_in_step <= turbonax_nax_int8.hint4l_moe_hybrid.HYBRID_MAX_M and
        !is_non_35b_router;
    const hyb_ta_u32: u32 = if (has_hint4l_smallm_moe) @intCast(ta) else 8;
    const hyb_max_u: i32 = @intCast(@min(hyb_ta_u32, spec.cfg.num_experts));
    const hyb_max_ht: i32 = @intCast(turbonax_nax_int8.moe_route_gate.hybridMaxHotTiles(hyb_ta_u32));
    const hyb_active_exp = plan.addInPhase("hyb_active_exp", &.{hyb_max_u}, .uint32, has_hint4l_smallm_moe, PHASE_MOE) catch unreachable;
    const hyb_exp_off = plan.addInPhase("hyb_exp_off", &.{hyb_max_u + 1}, .uint32, has_hint4l_smallm_moe, PHASE_MOE) catch unreachable;
    const hyb_num_active = plan.addInPhase("hyb_num_active", &.{1}, .uint32, has_hint4l_smallm_moe, PHASE_MOE) catch unreachable;
    const hyb_sorted_pair = plan.addInPhase("hyb_sorted_pair", &.{@intCast(hyb_ta_u32)}, .uint32, has_hint4l_smallm_moe, PHASE_MOE) catch unreachable;
    const hyb_inv_pair = plan.addInPhase("hyb_inv_pair", &.{@intCast(hyb_ta_u32)}, .uint32, has_hint4l_smallm_moe, PHASE_MOE) catch unreachable;
    const hyb_hot_tiles = plan.addInPhase("hyb_hot_tiles", &.{ hyb_max_ht, 4 }, .uint32, has_hint4l_smallm_moe, PHASE_MOE) catch unreachable;
    const hyb_hot_meta = plan.addInPhase("hyb_hot_meta", &.{2}, .uint32, has_hint4l_smallm_moe, PHASE_MOE) catch unreachable;
    const has_hint8_dec_moe = isHint8SmallMMoeShape(spec.active_route, moe_rows, spec.cfg);
    const hyb_y2 = plan.addInPhase("hyb_y2", &.{ @intCast(hyb_ta_u32), h }, .bfloat16, has_hint4l_smallm_moe, PHASE_MOE) catch unreachable;
    const has_group_regdirect = is_batched_decode and
        spec.active_route == .hint8 and
        spec.group_experts_regdirect and
        spec.fast_caps.hint4v2_experts and
        !spec.fast_caps.packed_trunk and
        MoeServingPolicy.useGroupHint4v2Regdirect(true, .hint4v2_s16d16, spec.tokens_in_step, true) and
        spec.cfg.num_experts == turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM and
        spec.cfg.hidden_size == turbonax_nax_int8.graphs.SUPPORTED_K_OUT and
        spec.cfg.moe_intermediate_size == turbonax_nax_int8.graphs.SUPPORTED_INTER and
        spec.cfg.num_experts_per_tok == 8;
    const regdir_ta_u32: u32 = if (has_group_regdirect) @intCast(ta) else 8;
    const regdir_two_pass = has_group_regdirect and regdir_ta_u32 > turbonax_nax_int8.prefill_route_sort.PAR_FAST_MAX_PAIRS;
    const regdir_par_blocks: i32 = @intCast(if (regdir_two_pass) turbonax_nax_int8.prefill_route_sort.parNumBlocks(regdir_ta_u32) else 1);
    const regdir_max_tiles: i32 = @intCast(turbonax_nax_int8.prefill_route_sort.parMaxTiles(regdir_ta_u32));
    const regdir_sorted_pair = plan.addInPhase("regdir_sorted_pair", &.{@intCast(regdir_ta_u32)}, .uint32, has_group_regdirect, PHASE_MOE) catch unreachable;
    const regdir_rmap = plan.addInPhase("regdir_rmap", &.{@intCast(regdir_ta_u32)}, .uint32, has_group_regdirect, PHASE_MOE) catch unreachable;
    const regdir_inv_pair = plan.addInPhase("regdir_inv_pair", &.{@intCast(regdir_ta_u32)}, .uint32, has_group_regdirect, PHASE_MOE) catch unreachable;
    const regdir_tiles = plan.addInPhase("regdir_tiles", &.{ regdir_max_tiles, 4 }, .uint32, has_group_regdirect, PHASE_MOE) catch unreachable;
    const regdir_tile_meta = plan.addInPhase("regdir_tile_meta", &.{4}, .uint32, has_group_regdirect, PHASE_MOE) catch unreachable;
    const regdir_local_rank = plan.addInPhase("regdir_local_rank", &.{@intCast(regdir_ta_u32)}, .uint8, regdir_two_pass, PHASE_MOE) catch unreachable;
    const regdir_block_hist = plan.addInPhase("regdir_block_hist", &.{ regdir_par_blocks, @intCast(spec.cfg.num_experts) }, .uint32, regdir_two_pass, PHASE_MOE) catch unreachable;
    const regdir_y2 = plan.addInPhase("regdir_y2", &.{ @intCast(regdir_ta_u32), h }, .bfloat16, has_group_regdirect, PHASE_MOE) catch unreachable;
    const has_group_q2_head = is_batched_decode and
        step_kernels.Q2LmHeadPolicy.useGroupQ2Head(true, spec.active_route, spec.tokens_in_step, 1, spec.group_q2_head) and
        spec.cfg.hidden_size >= 256 and (spec.cfg.hidden_size % 256) == 0 and
        turbonax_nax_int8.q2_lm_head.numTgsForGemv(spec.cfg.vocab_size) >= turbonax_nax_int8.q2_lm_head.MIN_NUM_TGS;
    const q2_lm_tgs: i32 = @intCast(@max(step_kernels.Q2LmHeadPolicy.maxPass1Tgs(spec.cfg.vocab_size), 1));
    const q2_lm_x_rot_f16 = plan.addInPhase("q2_lm_x_rot_f16", &.{ m, h }, .float16, has_group_q2_head, PHASE_MOE) catch unreachable;
    const q2_lm_out_v = plan.addInPhase("q2_lm_out_v", &.{ m, q2_lm_tgs, 4 }, .float32, has_group_q2_head, PHASE_MOE) catch unreachable;
    const q2_lm_out_i = plan.addInPhase("q2_lm_out_i", &.{ m, q2_lm_tgs, 4 }, .int32, has_group_q2_head, PHASE_MOE) catch unreachable;
    const q2_lm_out_max = plan.addInPhase("q2_lm_out_max", &.{ m, q2_lm_tgs }, .float32, has_group_q2_head, PHASE_MOE) catch unreachable;
    const q2_lm_out_sum = plan.addInPhase("q2_lm_out_sum", &.{ m, q2_lm_tgs }, .float32, has_group_q2_head, PHASE_MOE) catch unreachable;
    const q2_lm_top_lps = plan.addInPhase("q2_lm_top_lps", &.{m}, .float32, has_group_q2_head, PHASE_MOE) catch unreachable;
    const moe_offs = plan.addInPhase("moe_offs", &.{@intCast(spec.cfg.num_experts + 1)}, .uint32, need_legacy_moe, PHASE_MOE) catch unreachable;
    const moe_toks = plan.addInPhase("moe_toks", &.{ta}, .uint32, need_legacy_moe, PHASE_MOE) catch unreachable;
    const moe_rws = plan.addInPhase("moe_rws", &.{ta}, .float32, need_legacy_moe, PHASE_MOE) catch unreachable;
    const moe_y1 = plan.addInPhase("moe_y1", &.{ ta, i_moe * 2 }, .bfloat16, need_legacy_moe or has_hint4l_smallm_moe or has_hint8_dec_moe, PHASE_MOE) catch unreachable;
    const moe_g = plan.addInPhase("moe_g", &.{ ta, i_moe }, .bfloat16, need_legacy_moe, PHASE_MOE) catch unreachable;
    const moe_u = plan.addInPhase("moe_u", &.{ ta, i_moe }, .bfloat16, need_legacy_moe, PHASE_MOE) catch unreachable;
    const moe_mid = plan.addInPhase("moe_mid", &.{ ta, i_moe }, .bfloat16, true, PHASE_MOE) catch unreachable;
    const moe_mid_q = plan.addInPhase("moe_mid_q", &.{ ta, i_moe }, .int8, !fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const moe_mid_s = plan.addInPhase("moe_mid_s", &.{ @max(@divTrunc(i_moe, 256), 1), ta }, .float32, !fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const moe_y2_acc = plan.addInPhase("moe_y2_acc", &.{ m, h }, .int32, !fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const moe_y2_hi = plan.addInPhase("moe_y2_hi", &.{ m, h }, .int32, need_legacy_moe, PHASE_MOE) catch unreachable;
    const moe_y2_ovf = plan.addInPhase("moe_y2_ovf", &.{1}, .uint32, need_legacy_moe, PHASE_MOE) catch unreachable;
    const moe_y2_rovf = plan.addInPhase("moe_y2_rovf", &.{@intCast((spec.tokens_in_step + 31) / 32)}, .uint32, need_legacy_moe, PHASE_MOE) catch unreachable;
    const moe_y2_bf16 = plan.addInPhase("moe_y2_bf16", &.{ m, h }, .bfloat16, need_legacy_moe, PHASE_MOE) catch unreachable;
    const ta_u32: u32 = @intCast(ta);
    const oq4e_nb: u32 = if (ta_u32 > 0) ((ta_u32 - 1) / turbonax_nax_bf16.moe_prefill_graphs.ROUTE_BLOCK_SIZE) + 1 else 1;
    const oq4e_nb_e: i32 = @intCast(@max(oq4e_nb * @max(spec.cfg.num_experts, 1), 1));
    const oq4e_max_tiles: i32 = @intCast(@max(turbonax_nax_bf16.moe_prefill_dispatch.maxActiveTilesBound(ta_u32, @max(spec.cfg.num_experts, 1)), 1));
    const oq4e_route_counts = plan.addInPhase("oq4e_route_counts", &.{oq4e_nb_e}, .uint32, fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const oq4e_route_offsets = plan.addInPhase("oq4e_route_offsets", &.{oq4e_nb_e}, .uint32, fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const oq4e_tiles = plan.addInPhase("oq4e_tiles", &.{ oq4e_max_tiles, 4 }, .uint32, fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const oq4e_tile_count = plan.addInPhase("oq4e_tile_count", &.{1}, .uint32, fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const oq4e_inv_order = plan.addInPhase("oq4e_inv_order", &.{ta}, .uint32, fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const oq4e_row_map = plan.addInPhase("oq4e_row_map", &.{ta}, .uint32, fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const oq4e_down_out = plan.addInPhase("oq4e_down_out", &.{ ta, h }, .bfloat16, fast_oq4e_compact_moe, PHASE_MOE) catch unreachable;
    const coop_max_tiles: i32 = @intCast(turbonax_nax_int8.prefill_route_sort.b256MaxTiles(ta_u32));
    const has_coop_multi = has_coop and ta_u32 > turbonax_nax_int8.prefill_route_sort.B256_SINGLE_TG_MAX_PAIRS;
    const coop_tiles = plan.addInPhase("coop_tiles", &.{ coop_max_tiles, 4 }, .uint32, has_coop, PHASE_MOE) catch unreachable;
    const coop_tcount = plan.addInPhase("coop_tcount", &.{1}, .uint32, has_coop, PHASE_MOE) catch unreachable;
    const coop_rmap = plan.addInPhase("coop_rmap", &.{ta}, .uint32, has_coop, PHASE_MOE) catch unreachable;
    const coop_order = plan.addInPhase("coop_order", &.{ta}, .uint32, has_coop, PHASE_MOE) catch unreachable;
    const coop_tg_cnt = plan.addInPhase("coop_tg_cnt", &.{@intCast(turbonax_nax_int8.prefill_route_sort.B256_NTG * turbonax_nax_int8.prefill_route_sort.E_DIM)}, .uint32, has_coop_multi, PHASE_MOE) catch unreachable;
    const coop_tg_base = plan.addInPhase("coop_tg_base", &.{@intCast(turbonax_nax_int8.prefill_route_sort.B256_NTG * turbonax_nax_int8.prefill_route_sort.E_DIM)}, .uint32, has_coop_multi, PHASE_MOE) catch unreachable;
    const coop_sg_off = plan.addInPhase("coop_sg_off", &.{@intCast(turbonax_nax_int8.prefill_route_sort.B256_NTG * turbonax_nax_int8.prefill_route_sort.B256_NSG * turbonax_nax_int8.prefill_route_sort.E_DIM)}, .uint32, has_coop_multi, PHASE_MOE) catch unreachable;
    const need_transient_h4l = has_coop and spec.fast_caps.transient_hint4l_unpack;
    // Placing `moe_h4l_dn_i8` (256 MiB) + `det5_*` + `sh_*` BEFORE `moe_h4l_gu_i8` (512 MiB) inside
    // `PHASE_MOE` guarantees `moe_h4l_gu_i8.byteOffset()` sits strictly past both `hc_phase_end`
    // (~42 MiB) and `lin_gdn`/`lin_attn` (~77 MiB), allowing split-2 `gu0` unpack to overlap `o_proj`
    // and `gu1` to overlap `HC_MLP` Wave 3 with +0 bytes of extra scratch.
    const moe_h4l_dn_i8 = plan.addInPhase("moe_h4l_dn_i8", &.{ @intCast(spec.cfg.num_experts), h, i_moe }, .int8, need_transient_h4l, PHASE_MOE) catch unreachable;
    const det5_ovf_idx = plan.addInPhase("det5_ovf_idx", &.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_MAX_OVF)}, .uint32, has_coop, PHASE_MOE) catch unreachable;
    const det5_ovf_val = plan.addInPhase("det5_ovf_val", &.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_MAX_OVF)}, .int32, has_coop, PHASE_MOE) catch unreachable;
    const det5_ovf_cnt = plan.addInPhase("det5_ovf_cnt", &.{1}, .uint32, has_coop, PHASE_MOE) catch unreachable;
    const det5_ht_key = plan.addInPhase("det5_ht_key", &.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_HT_SIZE)}, .uint32, has_coop, PHASE_MOE) catch unreachable;
    const det5_ht_val = plan.addInPhase("det5_ht_val", &.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_HT_SIZE)}, .int32, has_coop, PHASE_MOE) catch unreachable;
    const det5_ovf_bloom = plan.addInPhase("det5_ovf_bloom", &.{@intCast(turbonax_nax_int8.moe_det5_finalize.DET5_BLOOM_WORDS)}, .uint32, has_coop, PHASE_MOE) catch unreachable;
    const det5_ht_stat = plan.addInPhase("det5_ht_stat", &.{1}, .uint32, has_coop, PHASE_MOE) catch unreachable;
    const sh_g = plan.addInPhase("sh_g", &.{ m, @intCast(spec.sh_inter) }, .bfloat16, !fast_shared_s1 or has_hint8_dec_moe, PHASE_MOE) catch unreachable;
    const sh_u = plan.addInPhase("sh_u", &.{ m, @intCast(spec.sh_inter) }, .bfloat16, !fast_shared_s1 or has_hint8_dec_moe, PHASE_MOE) catch unreachable;
    const sh_gu = plan.addInPhase("sh_gu", &.{ m, @intCast(spec.sh_inter * 2) }, .bfloat16, has_hint8_dec_moe and spec.fast_caps.joined_shared_gu, PHASE_MOE) catch unreachable;
    const sh_act = plan.addInPhase("sh_act", &.{ m, @intCast(spec.sh_inter) }, .bfloat16, !fast_shared_s1 or has_hint8_dec_moe, PHASE_MOE) catch unreachable;
    const sh_down = plan.addInPhase("sh_down", &.{ m, h }, .bfloat16, true, PHASE_MOE) catch unreachable;
    const sg_sig_bf16 = plan.addInPhase("sg_sig_bf16", &.{m}, .bfloat16, need_legacy_moe, PHASE_MOE) catch unreachable;
    const sh_gated = plan.addInPhase("sh_gated", &.{ m, h }, .bfloat16, need_legacy_moe, PHASE_MOE) catch unreachable;
    const moe_h4l_gu_i8 = plan.addInPhase("moe_h4l_gu_i8", &.{ @intCast(spec.cfg.num_experts), i_moe * 2, h }, .int8, need_transient_h4l, PHASE_MOE) catch unreachable;

    return .{
        .plan = plan,
        .m = m,
        .hq = hq,
        .hd = hd,
        .h_a = h_a,
        .h_b = h_b,
        .mixed = mixed,
        .inj = inj,
        .inj_b = inj_b,
        .br_out = br_out,
        .lin_h = lin_h,
        .lin_kh = lin_kh,
        .lin_lr = lin_lr,
        .lin_gdn = lin_gdn,
        .lin_attn = lin_attn,
        .lin_sh = lin_sh,
        .lin_ple = lin_ple,
        .hc_n4_unit = hc_n4_unit,
        .hc_n4 = hc_n4,
        .hc_down = hc_down,
        .hc_act = hc_act,
        .hc_ones_lr = hc_ones_lr,
        .hc_up = hc_up,
        .hc_mix = hc_mix,
        .hc_prod = hc_prod,
        .hc_raw_inj = hc_raw_inj,
        .hc_sig_inj = hc_sig_inj,
        .hc_two_s = hc_two_s,
        .hc_add4 = hc_add4,
        .hc_down_part_f32 = hc_down_part_f32,
        .hc_inj_part_f32 = hc_inj_part_f32,
        .hc_affine_parts_f32 = hc_affine_parts_f32,
        .hc_inv_rms_f32 = hc_inv_rms_f32,
        .hc_down_part_f16 = hc_down_part_f16,
        .hc_inj_part_pf_f32 = hc_inj_part_pf_f32,
        .hc_act_q_i8 = hc_act_q_i8,
        .hc_act_s_f32 = hc_act_s_f32,
        .hc_group_xq_i8 = hc_group_xq_i8,
        .hc_group_xs_f32 = hc_group_xs_f32,
        .gdn_qkv = gdn_qkv,
        .gdn_z = gdn_z,
        .gdn_a = gdn_a,
        .gdn_b = gdn_b,
        .gdn_q = gdn_q,
        .gdn_k = gdn_k,
        .gdn_v = gdn_v,
        .gdn_g = gdn_g,
        .gdn_beta = gdn_beta,
        .gdn_y = gdn_y,
        .gdn_gated = gdn_gated,
        .gdn_qkvz = gdn_qkvz,
        .gdn_ab = gdn_ab,
        .gdn_qkvab_m1 = gdn_qkvab_m1,
        .gdn_piece_pk = gdn_piece_pk,
        .gdn_piece_pv = gdn_piece_pv,
        .gdn_piece_pg = gdn_piece_pg,
        .gdn_piece_conv_in = gdn_piece_conv_in,
        .gdn_wy_w = gdn_wy_w,
        .gdn_wy_u = gdn_wy_u,
        .gdn_wy_a = gdn_wy_a,
        .gdn_wy_gcum = gdn_wy_gcum,
        .gdn_wy_q = gdn_wy_q,
        .gdn_wy_k = gdn_wy_k,
        .gdn_conv_next = gdn_conv_next,
        .gdn_state_next = gdn_state_next,
        .gdn_state_mid = gdn_state_mid,
        .gdn_state_next_bf16 = gdn_state_next_bf16,
        .attn_q_full = attn_q_full,
        .attn_qkvi = attn_qkvi,
        .attn_qkvi_m1 = attn_qkvi_m1,
        .attn_rope_angles = attn_rope_angles,
        .attn_rope_probe = attn_rope_probe,
        .attn_q_raw = attn_q_raw,
        .attn_q_gate = attn_q_gate,
        .attn_q_norm = attn_q_norm,
        .attn_q_rot = attn_q_rot,
        .attn_k_raw = attn_k_raw,
        .attn_k_norm = attn_k_norm,
        .attn_k_rot = attn_k_rot,
        .attn_v_raw = attn_v_raw,
        .attn_sdpa_dedicated = attn_sdpa_dedicated,
        .oq4e_sdpa_maxs = oq4e_sdpa_maxs,
        .oq4e_sdpa_sums = oq4e_sdpa_sums,
        .oq4e_sdpa_third = oq4e_sdpa_third,
        .qsa_qk_raw = qsa_qk_raw,
        .qsa_q_raw = qsa_q_raw,
        .qsa_q_norm = qsa_q_norm,
        .qsa_q_rot = qsa_q_rot,
        .qsa_k_raw = qsa_k_raw,
        .qsa_cat_k = qsa_cat_k,
        .qsa_scores = qsa_scores,
        .qsa_ids = qsa_ids,
        .qsa_select_split_local = qsa_select_split_local,
        .qsa_pacc = qsa_pacc,
        .qsa_pml = qsa_pml,
        .qsa_pos_i32 = qsa_pos_i32,
        .qsa_q_q = qsa_q_q,
        .qsa_q_s = qsa_q_s,
        .qsa_k_pool_q = qsa_k_pool_q,
        .qsa_k_pool_s = qsa_k_pool_s,
        .qsa_kv_part = qsa_kv_part,
        .qsa_k_mu = qsa_k_mu,
        .qsa_vm = qsa_vm,
        .qsa_kv_kq = qsa_kv_kq,
        .qsa_kv_vq = qsa_kv_vq,
        .qsa_kv_ks = qsa_kv_ks,
        .qsa_attn_qq = qsa_attn_qq,
        .qsa_attn_qs = qsa_attn_qs,
        .r_inds = r_inds,
        .r_scores = r_scores,
        .r_sg = r_sg,
        .r_logits_mlx = r_logits_mlx,
        .router_splitk_scratch = router_splitk_scratch,
        .r_logits_bf16 = r_logits_bf16,
        .moe_u_sw_f32 = moe_u_sw_f32,
        .moe_u_act = moe_u_act,
        .oq4e_moe_h = oq4e_moe_h,
        .hyb_active_exp = hyb_active_exp,
        .hyb_exp_off = hyb_exp_off,
        .hyb_num_active = hyb_num_active,
        .hyb_sorted_pair = hyb_sorted_pair,
        .hyb_inv_pair = hyb_inv_pair,
        .hyb_hot_tiles = hyb_hot_tiles,
        .hyb_hot_meta = hyb_hot_meta,
        .hyb_y2 = hyb_y2,
        .regdir_sorted_pair = regdir_sorted_pair,
        .regdir_rmap = regdir_rmap,
        .regdir_inv_pair = regdir_inv_pair,
        .regdir_tiles = regdir_tiles,
        .regdir_tile_meta = regdir_tile_meta,
        .regdir_local_rank = regdir_local_rank,
        .regdir_block_hist = regdir_block_hist,
        .regdir_y2 = regdir_y2,
        .q2_lm_x_rot_f16 = q2_lm_x_rot_f16,
        .q2_lm_out_v = q2_lm_out_v,
        .q2_lm_out_i = q2_lm_out_i,
        .q2_lm_out_max = q2_lm_out_max,
        .q2_lm_out_sum = q2_lm_out_sum,
        .q2_lm_top_lps = q2_lm_top_lps,
        .moe_offs = moe_offs,
        .moe_toks = moe_toks,
        .moe_id_toks = moe_id_toks,
        .moe_rws = moe_rws,
        .moe_y1 = moe_y1,
        .moe_g = moe_g,
        .moe_u = moe_u,
        .moe_mid = moe_mid,
        .moe_mid_q = moe_mid_q,
        .moe_mid_s = moe_mid_s,
        .moe_y2_acc = moe_y2_acc,
        .moe_y2_hi = moe_y2_hi,
        .moe_y2_ovf = moe_y2_ovf,
        .moe_y2_rovf = moe_y2_rovf,
        .moe_y2_bf16 = moe_y2_bf16,
        .oq4e_route_counts = oq4e_route_counts,
        .oq4e_route_offsets = oq4e_route_offsets,
        .oq4e_tiles = oq4e_tiles,
        .oq4e_tile_count = oq4e_tile_count,
        .oq4e_inv_order = oq4e_inv_order,
        .oq4e_row_map = oq4e_row_map,
        .oq4e_down_out = oq4e_down_out,
        .coop_tiles = coop_tiles,
        .coop_tcount = coop_tcount,
        .coop_rmap = coop_rmap,
        .coop_order = coop_order,
        .coop_tg_cnt = coop_tg_cnt,
        .coop_tg_base = coop_tg_base,
        .coop_sg_off = coop_sg_off,
        .moe_h4l_gu_i8 = moe_h4l_gu_i8,
        .moe_h4l_dn_i8 = moe_h4l_dn_i8,
        .trunk_i8 = trunk_i8,
        .det5_ovf_idx = det5_ovf_idx,
        .det5_ovf_val = det5_ovf_val,
        .det5_ovf_cnt = det5_ovf_cnt,
        .det5_ht_key = det5_ht_key,
        .det5_ht_val = det5_ht_val,
        .det5_ovf_bloom = det5_ovf_bloom,
        .det5_ht_stat = det5_ht_stat,
        .sh_g = sh_g,
        .sh_u = sh_u,
        .sh_gu = sh_gu,
        .sh_act = sh_act,
        .sh_down = sh_down,
        .sg_sig_bf16 = sg_sig_bf16,
        .sh_gated = sh_gated,
        .ple_toks = ple_toks,
        .ple_params = ple_params,
        .ple_out = ple_out,
        .ple_conv_next = ple_conv_next,
        .ple_zero_state = ple_zero_state,
        .ple_kv = ple_kv,
        .ple_tmp_a = ple_tmp_a,
        .ple_tmp_b = ple_tmp_b,
        .ple_tmp_c = ple_tmp_c,
        .ple_gate_sum = ple_gate_sum,
        .ple_g_sig = ple_g_sig,
        .ple_scaled = ple_scaled,
        .logits_bf16 = logits_bf16,
        .mtp_tok_ids = mtp_tok_ids,
        .mtp_ones_lr = mtp_ones_lr,
        .mtp_two_s = mtp_two_s,
        .embed_tok_u32 = embed_tok_u32,
        .embed_tok_i32 = embed_tok_i32,
        .affine_splitk_scratch = affine_splitk_scratch,
        .verify_tree_rope_angles = verify_tree_rope_angles,
        .verify_tree_rope_depths = verify_tree_rope_depths,
        .verify_tree_gdn_parents = verify_tree_gdn_parents,
        .verify_tree_ple_taps = verify_tree_ple_taps,
        .verify_qsa_ancb = verify_qsa_ancb,
        .verify_qsa_gids = verify_qsa_gids,
        .verify_qsa_vflags = verify_qsa_vflags,
        .verify_scores_f32 = verify_scores_f32,
        .verify_qsa_pacc = verify_qsa_pacc,
        .verify_qsa_pml = verify_qsa_pml,
        .batched_attn_q_rot = batched_attn_q_rot,
        .batched_qsa_q_rot = batched_qsa_q_rot,
        .batched_attn_sdpa = batched_attn_sdpa,
        .batched_attn_oq_bhsd = batched_attn_oq_bhsd,
        .batched_qsa_k_new = batched_qsa_k_new,
        .batched_qsa_v_new = batched_qsa_v_new,
        .batched_qsa_commit_table = batched_qsa_commit_table,
        .batched_qsa_score_table = batched_qsa_score_table,
        .batched_qsa_extra_table = batched_qsa_extra_table,
        .batched_qsa_ancestors = batched_qsa_ancestors,
        .batched_gdn_table = batched_gdn_table,
        .batched_qsa_acc_lens = batched_qsa_acc_lens,
        .batched_qsa_path = batched_qsa_path,
        .batched_qsa_vflags = batched_qsa_vflags,
        .batched_qsa_gids = batched_qsa_gids,
    };
}

/// Single-source-of-truth exact scratch byte count for `executeForwardStep`,
/// derived directly from `buildScratchBufferPlan`.
pub fn exactStepScratchBytes(spec: StepScratchSpec) u64 {
    return buildScratchBufferPlan(spec).plan.exactBytes();
}

/// Computes the exact executor scratch arena capacity (bytes) needed to execute ANY request up to
/// `context_window` with prefill chunk `max_prefill_chunk` and decode/verify batch `max_step_tokens`.
pub fn computeExecutorScratchBytes(
    cfg: config.Config,
    active_route: route.ActiveRoute,
    context_window: u32,
    max_prefill_chunk: u32,
    max_step_tokens: u32,
    gdn_hv: u32,
    gdn_hk: u32,
    gdn_dk: u32,
    sh_inter: u32,
    ple_emb_dim: u32,
    ple_k_size: u32,
    has_ple: bool,
    ple_n_heads: u32,
) u64 {
    return computeExecutorScratchBytesWithCaps(
        cfg,
        active_route,
        context_window,
        max_prefill_chunk,
        max_step_tokens,
        gdn_hv,
        gdn_hk,
        gdn_dk,
        sh_inter,
        ple_emb_dim,
        ple_k_size,
        has_ple,
        ple_n_heads,
        .{},
    );
}

pub fn exactStepPersistentBytes(spec: StepScratchSpec) u64 {
    return std.mem.alignForward(u64, buildScratchBufferPlan(spec).plan.persistentBytes(), qs.arena.ARENA_ALIGN);
}

pub fn computeExecutorScratchBytesWithCaps(
    cfg: config.Config,
    active_route: route.ActiveRoute,
    context_window: u32,
    max_prefill_chunk: u32,
    max_step_tokens: u32,
    gdn_hv: u32,
    gdn_hk: u32,
    gdn_dk: u32,
    sh_inter: u32,
    ple_emb_dim: u32,
    ple_k_size: u32,
    has_ple: bool,
    ple_n_heads: u32,
    fast_caps: FastWeightCaps,
) u64 {
    return computeExecutorScratchBytesWithDrafter(
        cfg,
        active_route,
        context_window,
        max_prefill_chunk,
        max_step_tokens,
        gdn_hv,
        gdn_hk,
        gdn_dk,
        sh_inter,
        ple_emb_dim,
        ple_k_size,
        has_ple,
        ple_n_heads,
        fast_caps,
        0,
        0,
    );
}

/// Computes the exact executor scratch arena capacity (bytes) including trunk prefill/decode/verify
/// (`P31`) AND drafter context-append / draft-chain scratch (`P27`).
pub fn computeExecutorScratchBytesWithDrafter(
    cfg: config.Config,
    active_route: route.ActiveRoute,
    context_window: u32,
    max_prefill_chunk: u32,
    max_step_tokens: u32,
    gdn_hv: u32,
    gdn_hk: u32,
    gdn_dk: u32,
    sh_inter: u32,
    ple_emb_dim: u32,
    ple_k_size: u32,
    has_ple: bool,
    ple_n_heads: u32,
    fast_caps: FastWeightCaps,
    drafter_standalone_bytes: u64,
    drafter_chained_bytes: u64,
) u64 {
    return computeExecutorScratchBytesFull(
        cfg,
        active_route,
        context_window,
        max_prefill_chunk,
        max_step_tokens,
        gdn_hv,
        gdn_hk,
        gdn_dk,
        sh_inter,
        ple_emb_dim,
        ple_k_size,
        has_ple,
        ple_n_heads,
        fast_caps,
        drafter_standalone_bytes,
        drafter_chained_bytes,
        route.DEFAULT_PREFILL_ROUTER,
    );
}

pub fn computeExecutorScratchBytesFull(
    cfg: config.Config,
    active_route: route.ActiveRoute,
    context_window: u32,
    max_prefill_chunk: u32,
    max_step_tokens: u32,
    gdn_hv: u32,
    gdn_hk: u32,
    gdn_dk: u32,
    sh_inter: u32,
    ple_emb_dim: u32,
    ple_k_size: u32,
    has_ple: bool,
    ple_n_heads: u32,
    fast_caps: FastWeightCaps,
    drafter_standalone_bytes: u64,
    drafter_chained_bytes: u64,
    prefill_router: route.PrefillRouter,
) u64 {
    const kv_cap: u32 = @max(context_window, max_prefill_chunk);
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    const qsa_nb: u32 = @max((kv_cap + qsa_blk_sz - 1) / qsa_blk_sz, 16);
    const base_spec: StepScratchSpec = .{
        .cfg = cfg,
        .active_route = active_route,
        .regime = .prefill,
        .tokens_in_step = max_prefill_chunk,
        .qsa_nb = qsa_nb,
        .gdn_hv = gdn_hv,
        .gdn_hk = gdn_hk,
        .gdn_dk = gdn_dk,
        .sh_inter = sh_inter,
        .ple_emb_dim = ple_emb_dim,
        .ple_k_size = ple_k_size,
        .has_ple = has_ple,
        .ple_n_heads = ple_n_heads,
        .ple_ngram_size = @max(cfg.ple.ngram_size, 2),
        .emit_logits = true,
        .fast_caps = fast_caps,
        .prefill_router = prefill_router,
    };
    var peak = ScratchPeak.init(base_spec, max_step_tokens, .{
        .alone = drafter_standalone_bytes,
        .after_verify = drafter_chained_bytes,
        // Only the MTP drafter reads the rows of a prompt step behind it. It has no step of its own.
        .after_prefill = if (drafter_standalone_bytes == 0) drafter_chained_bytes else 0,
    });
    peak.extendPrefill(max_prefill_chunk);
    return peak.arenaBytes();
}

/// Buffers that the executor places in the scratch arena beside those of a trunk step.
pub const ScratchExtras = struct {
    /// The largest step without a trunk step.
    alone: u64 = 0,
    /// In front of the check of one round.
    before_verify: u64 = 0,
    /// Behind the kept buffers of that check.
    after_verify: u64 = 0,
    /// Behind the kept buffers of a prompt step.
    after_prefill: u64 = 0,
    /// Maximum rows of a fused 1-wait group round (`draftStepRows`, `0` when group drafts are off).
    /// Only `.decode_batch` steps up to `fused_group_rows` allocate Wave 1-3 behind `exactBytes`.
    fused_group_rows: u32 = 0,
};

/// The most scratch that one step takes. It sizes every row count that a step can have, because a kernel that starts
/// or stops at some row count can put the maximum between any two others. Nothing else decides the arena's size.
pub const ScratchPeak = struct {
    base: StepScratchSpec,
    /// May change after `init`, except `before_verify`.
    extras: ScratchExtras,
    /// The largest step, without what comes behind it.
    step_bytes: u64 = 0,
    /// The most that lies in front of `extras.after_verify` and of `extras.after_prefill`.
    verify_kept: u64 = 0,
    prefill_kept: u64 = 0,
    /// The longest prompt step so far.
    prefill_rows: u32 = 0,

    /// Room above the largest step.
    const MARGIN: u64 = 16 * 1024 * 1024;

    /// All steps but the prompt steps: the check of up to `max_step_tokens` rows, one decode row, and `extras`.
    pub fn init(base: StepScratchSpec, max_step_tokens: u32, extras: ScratchExtras) ScratchPeak {
        var self: ScratchPeak = .{ .base = base, .extras = extras };
        _ = self.add(.decode_batch, 1, 0);
        if (base.max_decode_batch > 1) {
            for (2..base.max_decode_batch + 1) |b| {
                const b_u32: u32 = @intCast(b);
                if (extras.after_verify > 0 and b_u32 <= extras.fused_group_rows) {
                    // Fused 1-wait group rounds (`submitCommitDraftAndVerifyGroupGreedy`) start their
                    // Wave 1-3 `ScratchCursor` after `prepareGroupStepWithDeviceIds` allocates the full
                    // batched-decode plan (`exactBytes`), not just `persistentBytes` (`qwen4#492` N6).
                    const end = self.addFull(.decode_batch, b_u32, extras.before_verify);
                    self.verify_kept = @max(self.verify_kept, end);
                } else {
                    const kept = self.add(.decode_batch, b_u32, extras.before_verify);
                    if (extras.after_verify > 0) self.verify_kept = @max(self.verify_kept, kept);
                }
            }
        }
        for (1..max_step_tokens + 1) |rows| {
            // A round checks at most `MAX_VERIFY_TOKENS` rows. Only a forced step has more, and it runs alone.
            const in_round = rows <= spec_decode.MAX_VERIFY_TOKENS;
            const kept = self.add(.tree_verify, @intCast(rows), if (in_round) extras.before_verify else 0);
            if (in_round) self.verify_kept = @max(self.verify_kept, kept);
        }
        return self;
    }

    /// Adds the prompt steps up to `max_rows`. It goes on where the last call stopped, so that one pass answers
    /// several chunk sizes.
    pub fn extendPrefill(self: *ScratchPeak, max_rows: u32) void {
        while (self.prefill_rows < max_rows) {
            self.prefill_rows += 1;
            self.prefill_kept = @max(self.prefill_kept, self.add(.prefill, self.prefill_rows, 0));
        }
    }

    /// The most that a step takes together with `extras`.
    pub fn needBytes(self: ScratchPeak) u64 {
        var need = @max(self.step_bytes, alignUp4096(self.extras.alone));
        if (self.extras.after_verify > 0) need = @max(need, alignUp4096(self.verify_kept + self.extras.after_verify));
        if (self.extras.after_prefill > 0 and self.prefill_rows > 0) need = @max(need, alignUp4096(self.prefill_kept + self.extras.after_prefill));
        return need;
    }

    /// Whether `after` more bytes behind any prompt step fit without a larger arena.
    pub fn fitsAfterPrefill(self: ScratchPeak, after: u64) bool {
        return self.prefill_kept + after <= self.needBytes();
    }

    pub fn arenaBytes(self: ScratchPeak) u64 {
        return alignUp4096(self.needBytes() + MARGIN);
    }

    /// Returns where the buffers of the drafter behind this step start (after persistent slots).
    fn add(self: *ScratchPeak, regime: forward_plan.ExecRegime, rows: u32, before: u64) u64 {
        var spec = self.base;
        spec.regime = regime;
        spec.tokens_in_step = rows;
        const plan = buildScratchBufferPlan(spec).plan;
        self.step_bytes = @max(self.step_bytes, alignUp4096(before + plan.exactBytes()));
        return before + std.mem.alignForward(u64, plan.persistentBytes(), qs.arena.ARENA_ALIGN);
    }

    /// Returns where Wave 1-3 temporary buffers start when allocated after `plan.exactBytes()`.
    fn addFull(self: *ScratchPeak, regime: forward_plan.ExecRegime, rows: u32, before: u64) u64 {
        var spec = self.base;
        spec.regime = regime;
        spec.tokens_in_step = rows;
        const plan = buildScratchBufferPlan(spec).plan;
        const end = before + std.mem.alignForward(u64, plan.exactBytes(), qs.arena.ARENA_ALIGN);
        self.step_bytes = @max(self.step_bytes, alignUp4096(end));
        return end;
    }
};

/// Allocates the worst-case `BufferPlan` for `spec` inside `scratch` and resets `scratch` afterward.
pub fn dryRunVerifyScratch(scratch: *qs.Arena, spec: StepScratchSpec) qs.Error!u64 {
    const sp = buildScratchBufferPlan(spec);
    return sp.plan.dryRunVerify(scratch) catch |err| switch (err) {
        error.DTypeMismatch, error.RankMismatch, error.ShapeMismatch, error.InvalidAxisPermutation, error.BufferPlanOverflow, error.SlotDisabled => error.InvalidShape,
        else => |qs_err| qs_err,
    };
}

/// Standalone single-token (`M=1`) MoE helper shared by the in-checkpoint MTP drafter
/// (`drafter_mtp.zig`): uses the 5-wave `#54` packed HINT4L decode MoE on 35B Qwen4 geometry,
/// the 4-wave fast affine Q4-G64 MoE decode (`encodeQ4G64MoeDecodeS1Swiglu` + `S2SumShared`)
/// when MTP experts are `.q4_g64`, and falls back cleanly to generic router + experts otherwise.
pub fn encodeMoeM1(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    moe: *const model_weights.MoeTensorBlock,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    mixed: qs.Tensor, // [1, h] bf16
    br_out: qs.Tensor, // [1, h] bf16
    lin_sc_h: linear_dispatch.LinearScratch,
) DataflowError!void {
    return encodeMoeM1Impl(dev, pcache, enc, scratch, weights, moe, cfg, active_route, mixed, br_out, lin_sc_h, null);
}

/// Single-owner scratch allocators for every branch of `encodeOq4eMoeDecode` / `encodeMoeM1Impl`,
/// shared verbatim by runtime execution and `maxMoeM1ScratchBytes` (`ScratchCursor.initPlan()`) so
/// `planOpen` and live M=1 MoE execution can NEVER drift (`#139` B1).
const Oq4eMoeDecodeScratch = struct {
    r_logits: qs.Tensor,
    r_inds: qs.Tensor,
    r_scores: qs.Tensor,
    moe_h: qs.Tensor,
};

fn allocOq4eMoeDecodeScratch(scratch: anytype, cfg: config.Config, m: i32, sh_inter: i32) qs.Error!Oq4eMoeDecodeScratch {
    const ta: i32 = m * @as(i32, @intCast(@max(cfg.num_experts_per_tok, 1)));
    const stride: i32 = @intCast(turbonax_nax_bf16.moe_decode.scratchStride(
        @max(cfg.num_experts_per_tok, 1),
        @max(cfg.moe_intermediate_size, 1),
        @intCast(@max(sh_inter, 1)),
        true,
    ));
    return .{
        .r_logits = try scratch.allocTensor(&.{ m, @intCast(@max(cfg.num_experts, 1)) }, .bfloat16),
        .r_inds = try scratch.allocTensor(&.{ta}, .uint32),
        .r_scores = try scratch.allocTensor(&.{ta}, .bfloat16),
        .moe_h = try scratch.allocTensor(&.{ m, stride }, .bfloat16),
    };
}

const MoeM1UnifiedScratch = struct {
    r_logits: qs.Tensor,
    r_inds: qs.Tensor,
    r_scores: qs.Tensor,
    r_sg: qs.Tensor,
    sw_scratch_f32: ?qs.Tensor,
    act_out: qs.Tensor,
};

fn allocMoeM1UnifiedScratch(
    scratch: anytype,
    cfg: config.Config,
    sh_inter: i32,
    pack: turbonax_nax_int8.MoeUnifiedPack,
) qs.Error!MoeM1UnifiedScratch {
    const num_e: u32 = @max(cfg.num_experts, 1);
    const topk: u32 = turbonax_nax_int8.moe_unified.TOPK;
    const act_elems: i32 = @intCast(@as(u64, topk) * @max(cfg.moe_intermediate_size, 1) + @as(u64, @intCast(@max(sh_inter, 1))));
    return .{
        .r_logits = try scratch.allocTensor(&.{ 1, @intCast(num_e) }, .bfloat16),
        .r_inds = try scratch.allocTensor(&.{@intCast(topk)}, .uint32),
        .r_scores = try scratch.allocTensor(&.{@intCast(topk)}, .bfloat16),
        .r_sg = try scratch.allocTensor(&.{1}, .bfloat16),
        .sw_scratch_f32 = if (pack != .oq4e) try scratch.allocTensor(&.{act_elems}, .float32) else null,
        .act_out = try scratch.allocTensor(&.{act_elems}, .bfloat16),
    };
}

/// Preconditions validated by `resolveValidatedUnifiedMoePack` (single owner for BOTH
/// `encodeMoeM1Impl` and `encodeBlockMoe`).
pub const UnifiedMoePreconditions = struct {
    has_moe_u_act: bool,
    has_moe_u_sw_f32: bool,
    has_rot_bf16: bool,
    has_r_logits_bf16: bool,
    has_r_logits_mlx: bool = false,
    has_wsg_t: bool,
    r_scores_dtype: qs.DType = .bfloat16,
    r_sg_dtype: qs.DType = .bfloat16,
};

/// The router kernels of the HINT packs take exactly this many experts; the open allows fewer.
fn hasRouterExpertCount(cfg: config.Config) bool {
    return cfg.num_experts == turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM;
}

/// Says why the unified MoE kernels cannot run the experts of a HINT4L or HINT8 pack, or null. It looks only at the
/// pack, so `planOpen` refuses with it before any weight is read, and every step asks it again.
/// A HINT8 pack with fewer experts has other kernels, so it has no fault here.
pub fn unifiedMoePackFault(moe: *const model_weights.MoeTensorBlock, cfg: config.Config, sh_inter: i32) ?[]const u8 {
    switch (moe.experts) {
        .bf16, .q4_g64 => return null,
        .hint8 => if (!hasRouterExpertCount(cfg)) return null,
        .hint4l => |e| {
            if (!hasRouterExpertCount(cfg)) return "HINT4L experts need num_experts 256";
            if (e.gu_s_enb == null or e.dn_s_enb == null) return "the scales of the HINT4L experts are missing";
        },
        .hint_v2 => |e| {
            if (Hint4ExpertViews.from(moe.experts) == null) return "no kernels for this width of HINT v2 experts";
            if (!hasRouterExpertCount(cfg)) return "HINT4v2 s16d16 experts need num_experts 256";
            if (e.gu_s_enb == null or e.dn_s_enb == null) return "the scales of the HINT4v2 s16d16 experts are missing";
        },
    }
    if (moe.router != .bf16) return "mlp.gate must be BF16";
    if (moe.shared_expert_gate != .bf16 or moe.shared_expert_gate.bf16.dtype != .bfloat16) return "mlp.shared_expert_gate must be BF16";
    const sgu = moe.shared_gate_up orelse return "the joined projection of mlp.shared_expert is missing";
    if (sgu == .hint8 and moe.shared_down == .hint8) {
        // INT8 shared expert: valid for every HINT expert format.
    } else if (sgu == .hint_v2 and moe.shared_down == .hint_v2 and sgu.hint_v2.format == moe.shared_down.hint_v2.format) {
        const sh_fmt = linear_dispatch.hintTrunkFormat(sgu.hint_v2.format) orelse return "no kernels for this width of mlp.shared_expert";
        const h4 = Hint4ExpertViews.from(moe.experts) orelse return "packed mlp.shared_expert requires packed HINTv2 experts";
        if (!isServedMoeSharedPair(h4.unified_pack, sh_fmt)) return "this (experts, shared) pair of HINT v2 widths is not served";
    } else {
        return "the projections of mlp.shared_expert must be INT8 or a served HINT v2 width";
    }
    if (sh_inter <= 0 or @mod(sh_inter, 256) != 0 or sh_inter > 16384)
        return "the inner size of mlp.shared_expert must be a multiple of 256, at most 16384";
    return null;
}

/// Single-owner unified MoE pack resolver + fail-closed validator used by BOTH `encodeMoeM1Impl`
/// and `encodeBlockMoe`.
///
/// Policy (`MoeServingPolicy.useUnifiedMoe`):
///   - `.hint4l` (`M = 1..16`): ALWAYS fails closed with `error.UnifiedMoePreconditionFailed` if
///     any unified precondition fails (never falls back to hybrid `M >= 17` or panics on `.?`).
///   - `.hint8` (`M = 1..4`): with 256 experts, ALWAYS fails closed
///     with `error.UnifiedMoePreconditionFailed` if any unified precondition fails (never silently
///     falls through to `encodeHint8SmallMMoe`); at `M = 5..16`, returns `null` so `encodeBlockMoe`
///     routes to `main`'s served `encodeHint8SmallMMoe`; with fewer experts, returns `null`.
///   - `.q4_g64` (`oQ4e`, `M = 1..16`): returns `.oq4e` when all unified preconditions hold,
///     or `null`.
/// Maps a `config.Hint8ExpertFormat` to the single-owner `turbonax_nax_int8.HintPromptFormat`
/// when that width has kernels in the pinned `turbonax` package, or `null` for unserved widths.
pub fn hintPromptFormatFor(ef: config.Hint8ExpertFormat) ?turbonax_nax_int8.HintPromptFormat {
    return switch (ef) {
        .hint4l_g16 => .hint4l,
        .hint2v2_s4d8 => .hint2v2_g8m5,
        .hint3v2_s16d16 => .hint3v2_s16d16,
        .hint4v2_s16d16 => .hint4v2_s16d16,
        .hint5v2_s16d16 => .hint5v2_s16d16,
        .hint6v2_s16d16 => .hint6v2_s16d16,
        .hint8, .unspecified => null,
    };
}

/// Maps a `turbonax_nax_int8.HintPromptFormat` to its matching `MoeUnifiedPack`.
pub fn moeUnifiedPackFor(fmt: turbonax_nax_int8.HintPromptFormat) turbonax_nax_int8.MoeUnifiedPack {
    return switch (fmt) {
        .hint4l => .hint4l,
        .hint2v2_g8m5 => .hint2v2_g8m5,
        .hint3v2_s16d16 => .hint3v2_s16d16,
        .hint4v2_s16d16 => .hint4v2_s16d16,
        .hint5v2_s16d16 => .hint5v2_s16d16,
        .hint6v2_s16d16 => .hint6v2_s16d16,
    };
}

/// Single-owner view over all packed HINT routed expert formats that have kernels (`.hint4l`,
/// `.hint_v2`) shared by `M = 1..16` unified decode/verify, `M = 17..511` hybrid, and
/// `M >= 512` inline Coop B256.
const Hint4ExpertViews = struct {
    gu_w: qs.Tensor,
    gu_m: qs.Tensor,
    gu_s_enb: ?qs.Tensor,
    gu_w_i8: ?qs.Tensor,
    dn_w: qs.Tensor,
    dn_m: qs.Tensor,
    dn_s_enb: ?qs.Tensor,
    dn_w_i8: ?qs.Tensor,
    unified_pack: turbonax_nax_int8.MoeUnifiedPack,
    prompt_fmt: turbonax_nax_int8.HintPromptFormat,
    is_v2: bool,

    fn from(ex: model_weights.RoutedExpertsTensor) ?Hint4ExpertViews {
        return switch (ex) {
            .hint4l => |e| .{
                .gu_w = e.gu_w,
                .gu_m = e.gu_m,
                .gu_s_enb = e.gu_s_enb,
                .gu_w_i8 = e.gu_w_i8,
                .dn_w = e.dn_w,
                .dn_m = e.dn_m,
                .dn_s_enb = e.dn_s_enb,
                .dn_w_i8 = e.dn_w_i8,
                .unified_pack = .hint4l,
                .prompt_fmt = .hint4l,
                .is_v2 = false,
            },
            .hint_v2 => |e| blk: {
                const pf = hintPromptFormatFor(e.format) orelse break :blk null;
                if (pf == .hint4l) break :blk null;
                break :blk .{
                    .gu_w = e.gu_w,
                    .gu_m = e.gu_m,
                    .gu_s_enb = e.gu_s_enb,
                    .gu_w_i8 = null,
                    .dn_w = e.dn_w,
                    .dn_m = e.dn_m,
                    .dn_s_enb = e.dn_s_enb,
                    .dn_w_i8 = null,
                    .unified_pack = moeUnifiedPackFor(pf),
                    .prompt_fmt = pf,
                    .is_v2 = true,
                };
            },
            else => null,
        };
    }
};

pub fn resolveValidatedUnifiedMoePack(
    moe: *const model_weights.MoeTensorBlock,
    cfg: config.Config,
    m_u32: u32,
    sh_inter: i32,
    ctx: UnifiedMoePreconditions,
) DataflowError!?turbonax_nax_int8.MoeUnifiedPack {
    switch (moe.experts) {
        .bf16 => return null,
        .hint4l, .hint_v2, .hint8 => {
            const pack: turbonax_nax_int8.MoeUnifiedPack = if (Hint4ExpertViews.from(moe.experts)) |h4|
                h4.unified_pack
            else if (moe.experts == .hint8)
                .hint8
            else
                return error.UnifiedMoePreconditionFailed;
            if (!MoeServingPolicy.useUnifiedMoe(pack, m_u32)) return null;
            // HINT8 with fewer than 256 experts has its own kernels.
            if (pack == .hint8 and !hasRouterExpertCount(cfg)) return null;
            if (!ctx.has_moe_u_act or !ctx.has_moe_u_sw_f32 or !ctx.has_rot_bf16 or !ctx.has_r_logits_bf16 or !ctx.has_wsg_t) {
                return error.UnifiedMoePreconditionFailed;
            }
            if (ctx.r_scores_dtype != .bfloat16 or ctx.r_sg_dtype != .bfloat16) {
                return error.UnifiedMoePreconditionFailed;
            }
            if (unifiedMoePackFault(moe, cfg, sh_inter) != null) return error.UnifiedMoePreconditionFailed;
            if (moeUnifiedPack(moe, cfg, m_u32, sh_inter) != pack) {
                return error.UnifiedMoePreconditionFailed;
            }
            return pack;
        },
        .q4_g64 => {
            if (!MoeServingPolicy.useUnifiedMoe(.oq4e, m_u32)) return null;
            if (moeUnifiedPack(moe, cfg, m_u32, sh_inter) != .oq4e) return null;
            if (!ctx.has_moe_u_act or !ctx.has_r_logits_mlx or ctx.r_scores_dtype != .bfloat16 or ctx.r_sg_dtype != .bfloat16) {
                return null;
            }
            return .oq4e;
        },
    }
}

/// Returns the unified MoE KGDAG pack (`.hint8`, `.hint4l`, `.hint4v2_s16d16`, or `.oq4e`)
/// when `moe` + `cfg` + `m_u32` satisfy every `turbonax_nax_int8.moe_unified` S1/S2 contract precondition
/// AND `MoeServingPolicy`.
pub fn moeUnifiedPack(
    moe: *const model_weights.MoeTensorBlock,
    cfg: config.Config,
    m_u32: u32,
    sh_inter: i32,
) ?turbonax_nax_int8.MoeUnifiedPack {
    if (m_u32 < 1 or m_u32 > turbonax_nax_int8.moe_unified.VERIFY_DISPATCH_MAX_M) return null;
    if (cfg.num_experts == 0 or cfg.num_experts > turbonax_nax_int8.moe_unified.MAX_EXPERTS) return null;
    if (moe.router != .bf16) return null;
    if (sh_inter <= 0) return null;
    const ns: u32 = @intCast(sh_inter);

    const pack: turbonax_nax_int8.MoeUnifiedPack = switch (moe.experts) {
        .hint8 => blk_h8: {
            if ((ns % 256) != 0 or ns > 16384) return null;
            if (moe.shared_gate_up == null or moe.shared_gate_up.? != .hint8 or moe.shared_down != .hint8) return null;
            if (moe.shared_expert_gate != .bf16) return null;
            break :blk_h8 .hint8;
        },
        .hint4l, .hint_v2 => blk_h4: {
            const h4 = Hint4ExpertViews.from(moe.experts) orelse return null;
            if ((ns % 256) != 0 or ns > 16384) return null;
            if (h4.gu_s_enb == null or h4.dn_s_enb == null) return null;
            const sgu = moe.shared_gate_up orelse return null;
            const sh_ok = if (sgu == .hint8 and moe.shared_down == .hint8)
                true
            else if (sgu == .hint_v2 and moe.shared_down == .hint_v2 and sgu.hint_v2.format == moe.shared_down.hint_v2.format) blk_sh: {
                const sh_fmt = linear_dispatch.hintTrunkFormat(sgu.hint_v2.format) orelse break :blk_sh false;
                break :blk_sh isServedMoeSharedPair(h4.unified_pack, sh_fmt);
            } else false;
            if (!sh_ok) return null;
            if (moe.shared_expert_gate != .bf16) return null;
            break :blk_h4 h4.unified_pack;
        },
        .q4_g64 => blk_oq: {
            if ((ns % 256) != 0) return null;
            if (moe.shared_gate != .affine or moe.shared_gate.affine.bits != 8 or moe.shared_gate.affine.group_size != 128) return null;
            if (moe.shared_up != .affine or moe.shared_up.affine.bits != 8 or moe.shared_up.affine.group_size != 128) return null;
            if (moe.shared_down != .affine or moe.shared_down.affine.bits != 8 or moe.shared_down.affine.group_size != 128) return null;
            if (moe.shared_expert_gate != .affine or moe.shared_expert_gate.affine.bits != 8 or moe.shared_expert_gate.affine.group_size != 64) return null;
            break :blk_oq .oq4e;
        },
        .bf16 => return null,
    };
    if (!MoeServingPolicy.useUnifiedMoe(pack, m_u32)) return null;
    return pack;
}

fn encodeMoeUnifiedM1Core(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    pack: turbonax_nax_int8.MoeUnifiedPack,
    moe: *const model_weights.MoeTensorBlock,
    cfg: config.Config,
    sh_inter: u32,
    x_in: qs.Tensor,
    r_logits: ?qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    gate: qs.Tensor,
    sw_scratch_f32: ?qs.Tensor,
    act_out: qs.Tensor,
    out: qs.Tensor,
) DataflowError!void {
    const k_dim: u32 = cfg.hidden_size;
    const inter: u32 = cfg.moe_intermediate_size;
    const e_dim: u32 = cfg.num_experts;
    switch (pack) {
        .hint8 => {
            const e8 = moe.experts.hint8;
            const sgu = moe.shared_gate_up.?.hint8;
            const sdn = moe.shared_down.hint8;
            if (r_logits) |rl| {
                _ = try fc_dispatch.encodeMoeUnifiedDecodeS1FusedRouter(dev, pcache, enc, .{
                    .pack = .hint8,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = sh_inter,
                    .e_dim = e_dim,
                    .x_in = x_in,
                    .r_logits = rl,
                    .inds = inds,
                    .scores = scores,
                    .w_q = e8.gu_w,
                    .w_s = e8.gu_s,
                    .w_sgu = sgu.w_q,
                    .ws_sgu = sgu.w_s,
                    .sw_scratch_f32 = sw_scratch_f32.?,
                    .act_out = act_out,
                });
            } else {
                _ = try fc_dispatch.encodeMoeUnifiedDecodeS1(dev, pcache, enc, .{
                    .pack = .hint8,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = sh_inter,
                    .e_dim = e_dim,
                    .x_in = x_in,
                    .inds = inds,
                    .w_q = e8.gu_w,
                    .w_s = e8.gu_s,
                    .w_sgu = sgu.w_q,
                    .ws_sgu = sgu.w_s,
                    .sw_scratch_f32 = sw_scratch_f32.?,
                    .act_out = act_out,
                });
            }
            enc.memoryBarrierBuffers();
            _ = try fc_dispatch.encodeMoeUnifiedDecodeS2(dev, pcache, enc, .{
                .pack = .hint8,
                .h_dim = k_dim,
                .inter = inter,
                .ns = sh_inter,
                .e_dim = e_dim,
                .act_in = act_out,
                .inds = inds,
                .scores = scores,
                .gate = gate,
                .w_q = e8.dn_w,
                .w_s = e8.dn_s,
                .w_sdn = sdn.w_q,
                .ws_sdn = sdn.w_s,
                .out = out,
            });
        },
        .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => {
            const e4 = Hint4ExpertViews.from(moe.experts).?;
            const sh_fmt: ?turbonax_nax_int8.HintPromptFormat = if (moe.shared_down == .hint_v2)
                linear_dispatch.hintTrunkFormat(moe.shared_down.hint_v2.format)
            else
                null;
            const sgu_w = switch (moe.shared_gate_up.?) {
                inline .hint8, .hint_v2 => |h| h.w_q,
                else => unreachable,
            };
            const sgu_m: ?qs.Tensor = if (moe.shared_gate_up.? == .hint_v2) moe.shared_gate_up.?.hint_v2.w_m else null;
            const sgu_s = switch (moe.shared_gate_up.?) {
                inline .hint8, .hint_v2 => |h| h.w_s,
                else => unreachable,
            };
            const sdn_w = switch (moe.shared_down) {
                inline .hint8, .hint_v2 => |h| h.w_q,
                else => unreachable,
            };
            const sdn_m: ?qs.Tensor = if (moe.shared_down == .hint_v2) moe.shared_down.hint_v2.w_m else null;
            const sdn_s = switch (moe.shared_down) {
                inline .hint8, .hint_v2 => |h| h.w_s,
                else => unreachable,
            };
            if (r_logits) |rl| {
                var s1: turbonax_nax_int8.MoeUnifiedS1RouterSpec = .{
                    .pack = pack,
                    .shared_format = sh_fmt,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = sh_inter,
                    .e_dim = e_dim,
                    .x_in = x_in,
                    .r_logits = rl,
                    .inds = inds,
                    .scores = scores,
                    .w_q = e4.gu_w,
                    .w_ms = e4.gu_m,
                    .w_s = e4.gu_s_enb.?,
                    .w_sgu = sgu_w,
                    .ms_sgu = sgu_m,
                    .ws_sgu = sgu_s,
                    .sw_scratch_f32 = sw_scratch_f32.?,
                    .act_out = act_out,
                };
                if (turbonax_nax_int8.useFusedMidS2(pack, sh_fmt, 1, inter, sh_inter)) {
                    s1.act_out = null;
                    _ = try fc_dispatch.encodeMoeUnifiedDecodeS1FusedRouterNoMid(dev, pcache, enc, s1);
                    enc.memoryBarrierBuffers();
                    _ = try fc_dispatch.encodeMoeUnifiedDecodeS2MidFused(dev, pcache, enc, .{
                        .pack = pack,
                        .shared_format = sh_fmt,
                        .h_dim = k_dim,
                        .inter = inter,
                        .ns = sh_inter,
                        .e_dim = e_dim,
                        .sw_in = sw_scratch_f32.?,
                        .inds = inds,
                        .scores = scores,
                        .gate = gate,
                        .w_q = e4.dn_w,
                        .w_ms = e4.dn_m,
                        .w_s = e4.dn_s_enb.?,
                        .w_sdn = sdn_w,
                        .ms_sdn = sdn_m,
                        .ws_sdn = sdn_s,
                        .out = out,
                    });
                    return;
                }
                _ = try fc_dispatch.encodeMoeUnifiedDecodeS1FusedRouter(dev, pcache, enc, s1);
            } else {
                _ = try fc_dispatch.encodeMoeUnifiedDecodeS1(dev, pcache, enc, .{
                    .pack = pack,
                    .shared_format = sh_fmt,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = sh_inter,
                    .e_dim = e_dim,
                    .x_in = x_in,
                    .inds = inds,
                    .w_q = e4.gu_w,
                    .w_ms = e4.gu_m,
                    .w_s = e4.gu_s_enb.?,
                    .w_sgu = sgu_w,
                    .ms_sgu = sgu_m,
                    .ws_sgu = sgu_s,
                    .sw_scratch_f32 = sw_scratch_f32.?,
                    .act_out = act_out,
                });
            }
            enc.memoryBarrierBuffers();
            _ = try fc_dispatch.encodeMoeUnifiedDecodeS2(dev, pcache, enc, .{
                .pack = pack,
                .shared_format = sh_fmt,
                .h_dim = k_dim,
                .inter = inter,
                .ns = sh_inter,
                .e_dim = e_dim,
                .act_in = act_out,
                .inds = inds,
                .scores = scores,
                .gate = gate,
                .w_q = e4.dn_w,
                .w_ms = e4.dn_m,
                .w_s = e4.dn_s_enb.?,
                .w_sdn = sdn_w,
                .ms_sdn = sdn_m,
                .ws_sdn = sdn_s,
                .out = out,
            });
        },
        .oq4e => {
            const q4 = moe.experts.q4_g64;
            const sg = moe.shared_gate.affine;
            const su = moe.shared_up.affine;
            const sd = moe.shared_down.affine;
            const g_af = moe.shared_expert_gate.affine;
            if (r_logits) |rl| {
                _ = try fc_dispatch.encodeMoeUnifiedDecodeS1FusedRouter(dev, pcache, enc, .{
                    .pack = .oq4e,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = sh_inter,
                    .e_dim = e_dim,
                    .x_in = x_in,
                    .r_logits = rl,
                    .inds = inds,
                    .scores = scores,
                    .w_q = q4.gu_w,
                    .w_scales = q4.gu_s,
                    .w_biases = q4.gu_b,
                    .sg_w_q = sg.w_q,
                    .sg_w_scales = sg.scales,
                    .sg_w_biases = sg.biases,
                    .su_w_q = su.w_q,
                    .su_w_scales = su.scales,
                    .su_w_biases = su.biases,
                    .g_w_q = g_af.w_q,
                    .g_w_scales = g_af.scales,
                    .g_w_biases = g_af.biases,
                    .gate_out = gate,
                    .act_out = act_out,
                });
            } else {
                _ = try fc_dispatch.encodeMoeUnifiedDecodeS1(dev, pcache, enc, .{
                    .pack = .oq4e,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = sh_inter,
                    .e_dim = e_dim,
                    .x_in = x_in,
                    .inds = inds,
                    .w_q = q4.gu_w,
                    .w_scales = q4.gu_s,
                    .w_biases = q4.gu_b,
                    .sg_w_q = sg.w_q,
                    .sg_w_scales = sg.scales,
                    .sg_w_biases = sg.biases,
                    .su_w_q = su.w_q,
                    .su_w_scales = su.scales,
                    .su_w_biases = su.biases,
                    .g_w_q = g_af.w_q,
                    .g_w_scales = g_af.scales,
                    .g_w_biases = g_af.biases,
                    .gate_out = gate,
                    .act_out = act_out,
                });
            }
            enc.memoryBarrierBuffers();
            _ = try fc_dispatch.encodeMoeUnifiedDecodeS2(dev, pcache, enc, .{
                .pack = .oq4e,
                .h_dim = k_dim,
                .inter = inter,
                .ns = sh_inter,
                .e_dim = e_dim,
                .act_in = act_out,
                .inds = inds,
                .scores = scores,
                .gate = gate,
                .w_q = q4.dn_w,
                .w_scales = q4.dn_s,
                .w_biases = q4.dn_b,
                .sd_w_q = sd.w_q,
                .sd_w_scales = sd.scales,
                .sd_w_biases = sd.biases,
                .out = out,
            });
        },
    }
}

/// Single-owner MoE serving policy re-exported from `step_kernels.MoeServingPolicy` so scratch
/// sizing, `step_kernels.experts`, dispatch, and load-time prewarm share ONE definition.
pub const MoeServingPolicy = step_kernels.MoeServingPolicy;

/// Single-owner QSA serving policy for Apple Silicon Metal routes (HINT8/HINT4L vs oQ4e).
///
/// Measured on an 80-core GPU (another chip may want different limits):
///   1. Dense SDPA (`useLegacyHintDenseSdpa`):
///      - HINT (`is_hint == true`): `1` row, `2..4` rows at `kv_pos >= 800`, and `6..8` rows use
///        `fc_dispatch.encodeQsaDenseSdpaUnified`; `rows == 5`, `rows > 8` short prompt tails, and
///        `2..4` rows at `kv_pos < 800` use `main`'s dense path (`encodeDenseSdpaTreeD256` on
///        read-only verify; `mlx_sdpa_stock.dispatchFull` / `qs_ops.ops.sdpa` on non-verify).
///      - oQ4e (`is_hint == false`): ALWAYS uses `fc_dispatch.encodeQsaDenseSdpaUnified`
///        (internally sliced `<= 8` rows for `9..16`).
///   2. HINT Gate Epilogue (`hintGateEpilogue` / `useMainAttnGateMulQuantPrefill`):
///      - Decode/verify/short tails (`1 <= M <= 12`): `fc_dispatch.encodeQsaAttnGateEpilogue(.fwht256_rot)`
///        (`rpt = 1` for `M = 1..8`, `rpt = 8` for `M = 9..12`).
///      - ALL HINT prompt chunks (`M >= 13`): `turbonax_qsa.encodeAttnGateMulQuantPrefill` permanently.
///        NO HINT prompt chunk of any size ever dispatches `qsa_attn_gate_epi_quant_i8` (zero launches,
///        excluded from prewarm and served capture).
///   3. Sparse Merge:
///      - oQ4e and HINT (all rows, including `rows == 1` after `turbonax-hintopt-qsa-merge1-r3`
///        proved `-23.10%` at `NS=64` and `-22.59%` at `NS=65`): `fc_dispatch.encodeQsaDecodeMergeGate`.
///   4. PoolK (`usePoolKWithTail` / `selectPoolKDispatch`):
///      - `n_new == 0`: `.tail_copy_only` (direct `qs_ops.ops.copyStrided` into `raw_tail`).
///      - `n_new > 0 && n_new == n_new_clamped && tail_fits_block`: `.unified_with_tail`
///        (single-launch `fc_dispatch.encodeQsaPoolKPrepWithTail`).
///      - `n_new > 0 && (n_new != n_new_clamped || !tail_fits_block)`: `.legacy_pool_full_fallback`
///        (explicit fallback when `k_pool` hits capacity).
pub const QsaServingPolicy = struct {
    pub const HINT_DENSE_KV_CUTOFF: u32 = 800;

    pub const HintGateEpilogue = enum {
        /// `fc_dispatch.encodeQsaAttnGateEpilogue(.fwht256_rot)` for `1 <= M <= 12`.
        unified_fwht256_rot,
        /// `turbonax_qsa.encodeAttnGateMulQuantPrefill` for ALL HINT prompt chunks (`M >= 13`).
        main_attn_gate_mul_quant_prefill,
    };

    pub const PoolKDispatch = enum {
        tail_copy_only,
        unified_with_tail,
        legacy_pool_full_fallback,
    };

    pub const GateEpiloguePrewarmSpec = struct {
        epi: turbonax_qsa.OutEpilogueKind,
        gate_mode: turbonax_qsa.GateMode,
        rpt: u32,
    };

    pub const OQ4E_GATE_EPI_PREWARM = [_]GateEpiloguePrewarmSpec{
        .{ .epi = .bf16, .gate_mode = .pre_sigmoid_bf16, .rpt = 1 },
        .{ .epi = .bf16, .gate_mode = .pre_sigmoid_bf16, .rpt = 8 },
    };

    pub const HINT_GATE_EPI_PREWARM = [_]GateEpiloguePrewarmSpec{
        .{ .epi = .fwht256_rot, .gate_mode = .raw_exact_exp, .rpt = 1 },
        .{ .epi = .fwht256_rot, .gate_mode = .raw_exact_exp, .rpt = 8 },
    };

    pub fn useLegacyHintDenseSdpa(is_hint: bool, rows: u32, kv_pos: u32) bool {
        return is_hint and (rows == 5 or rows > 8 or (rows >= 2 and rows <= 4 and kv_pos < HINT_DENSE_KV_CUTOFF));
    }

    pub fn hintGateEpilogue(rows: u32) HintGateEpilogue {
        return if (rows > step_kernels.DENSE_GEMV_MAX_ROWS)
            .main_attn_gate_mul_quant_prefill
        else
            .unified_fwht256_rot;
    }

    pub fn useMainAttnGateMulQuantPrefill(rows: u32) bool {
        return hintGateEpilogue(rows) == .main_attn_gate_mul_quant_prefill;
    }

    pub fn usePoolKWithTail(n_new: u32) bool {
        return n_new > 0;
    }

    pub fn selectPoolKDispatch(n_new: u32, n_new_clamped: u32, tail_fits_block: bool) PoolKDispatch {
        if (!usePoolKWithTail(n_new)) return .tail_copy_only;
        if (n_new == n_new_clamped and tail_fits_block) return .unified_with_tail;
        return .legacy_pool_full_fallback;
    }

    pub fn gateEpiloguePrewarmSpecs(is_hint: bool) []const GateEpiloguePrewarmSpec {
        return if (is_hint) &HINT_GATE_EPI_PREWARM else &OQ4E_GATE_EPI_PREWARM;
    }

    /// Single-owner scratch gate for `QsaPrefillNaxI8PairedCore` + `encodeAttnPrefillQkvPrepQuant`
    /// (`qsa_kv_part`, `qsa_k_mu`, `qsa_vm`, `qsa_kv_kq`, `qsa_kv_vq`, `qsa_kv_ks`, `qsa_attn_qq`,
    /// `qsa_attn_qs`). Read-only `.tree_verify` takes its own batched/tree decode path and never
    /// runs prefill INT8 KV quantization, eliminating `~16.4 MiB` @ 16K (`~129.3 MiB` @ 128K) of
    /// dead scratch from `PHASE_ATTN` so `verify_qsa_pacc` stays hot in SLC.
    pub fn usesTnxQsaPrefillScratch(regime: forward_plan.ExecRegime, tokens_in_step: u32) bool {
        return regime != .tree_verify and tokens_in_step > 1;
    }
};

fn encodeMoeUnifiedVerifyCore(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    pack: turbonax_nax_int8.MoeUnifiedPack,
    moe: *const model_weights.MoeTensorBlock,
    cfg: config.Config,
    m_u32: u32,
    sh_inter: u32,
    x_in: qs.Tensor,
    r_logits: ?qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    gate: qs.Tensor,
    sw_scratch_f32: ?qs.Tensor,
    act_scratch: qs.Tensor,
    out: qs.Tensor,
) DataflowError!void {
    const k_dim: u32 = cfg.hidden_size;
    const inter: u32 = cfg.moe_intermediate_size;
    const e_dim: u32 = cfg.num_experts;
    switch (pack) {
        .hint8 => {
            const e8 = moe.experts.hint8;
            const sgu = moe.shared_gate_up.?.hint8;
            const sdn = moe.shared_down.hint8;
            _ = try fc_dispatch.encodeMoeUnifiedVerify(dev, pcache, enc, .{
                .pack = .hint8,
                .m_rows = m_u32,
                .k_dim = k_dim,
                .h_dim = k_dim,
                .inter = inter,
                .ns = sh_inter,
                .e_dim = e_dim,
                .x_in = x_in,
                .r_logits = r_logits,
                .inds = inds,
                .scores = scores,
                .gate = gate,
                .w_gu_q = e8.gu_w,
                .w_gu_s = e8.gu_s,
                .w_sgu = sgu.w_q,
                .ws_sgu = sgu.w_s,
                .w_dn_q = e8.dn_w,
                .w_dn_s = e8.dn_s,
                .w_sdn = sdn.w_q,
                .ws_sdn = sdn.w_s,
                .sw_scratch_f32 = sw_scratch_f32.?,
                .act_scratch = act_scratch,
                .out = out,
            });
        },
        .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => {
            const e4 = Hint4ExpertViews.from(moe.experts).?;
            const sh_fmt: ?turbonax_nax_int8.HintPromptFormat = if (moe.shared_down == .hint_v2)
                linear_dispatch.hintTrunkFormat(moe.shared_down.hint_v2.format)
            else
                null;
            const sgu_w = switch (moe.shared_gate_up.?) {
                inline .hint8, .hint_v2 => |h| h.w_q,
                else => unreachable,
            };
            const sgu_m: ?qs.Tensor = if (moe.shared_gate_up.? == .hint_v2) moe.shared_gate_up.?.hint_v2.w_m else null;
            const sgu_s = switch (moe.shared_gate_up.?) {
                inline .hint8, .hint_v2 => |h| h.w_s,
                else => unreachable,
            };
            const sdn_w = switch (moe.shared_down) {
                inline .hint8, .hint_v2 => |h| h.w_q,
                else => unreachable,
            };
            const sdn_m: ?qs.Tensor = if (moe.shared_down == .hint_v2) moe.shared_down.hint_v2.w_m else null;
            const sdn_s = switch (moe.shared_down) {
                inline .hint8, .hint_v2 => |h| h.w_s,
                else => unreachable,
            };
            _ = try fc_dispatch.encodeMoeUnifiedVerify(dev, pcache, enc, .{
                .pack = pack,
                .shared_format = sh_fmt,
                .m_rows = m_u32,
                .k_dim = k_dim,
                .h_dim = k_dim,
                .inter = inter,
                .ns = sh_inter,
                .e_dim = e_dim,
                .x_in = x_in,
                .r_logits = r_logits,
                .inds = inds,
                .scores = scores,
                .gate = gate,
                .w_gu_q = e4.gu_w,
                .w_gu_ms = e4.gu_m,
                .w_gu_s = e4.gu_s_enb.?,
                .w_sgu = sgu_w,
                .ms_sgu = sgu_m,
                .ws_sgu = sgu_s,
                .w_dn_q = e4.dn_w,
                .w_dn_ms = e4.dn_m,
                .w_dn_s = e4.dn_s_enb.?,
                .w_sdn = sdn_w,
                .ms_sdn = sdn_m,
                .ws_sdn = sdn_s,
                .sw_scratch_f32 = sw_scratch_f32.?,
                .act_scratch = act_scratch,
                .out = out,
            });
        },
        .oq4e => {
            // Form 1 (`M = 2..16`) uses verbatim `nax_bf16.moe_decode` with no inline router prologue.
            if (r_logits != null) return error.UnifiedMoePreconditionFailed;
            const q4 = moe.experts.q4_g64;
            const sg = moe.shared_gate.affine;
            const su = moe.shared_up.affine;
            const sd = moe.shared_down.affine;
            const g_af = moe.shared_expert_gate.affine;
            _ = try fc_dispatch.encodeMoeUnifiedVerify(dev, pcache, enc, .{
                .pack = .oq4e,
                .m_rows = m_u32,
                .k_dim = k_dim,
                .h_dim = k_dim,
                .inter = inter,
                .ns = sh_inter,
                .e_dim = e_dim,
                .x_in = x_in,
                .inds = inds,
                .scores = scores,
                .w_gu_q = q4.gu_w,
                .w_gu_scales = q4.gu_s,
                .w_gu_biases = q4.gu_b,
                .sg_w_q = sg.w_q,
                .sg_w_scales = sg.scales,
                .sg_w_biases = sg.biases,
                .su_w_q = su.w_q,
                .su_w_scales = su.scales,
                .su_w_biases = su.biases,
                .g_w_q = g_af.w_q,
                .g_w_scales = g_af.scales,
                .g_w_biases = g_af.biases,
                .w_dn_q = q4.dn_w,
                .w_dn_scales = q4.dn_s,
                .w_dn_biases = q4.dn_b,
                .sd_w_q = sd.w_q,
                .sd_w_scales = sd.scales,
                .sd_w_biases = sd.biases,
                .act_scratch = act_scratch,
                .out = out,
            });
        },
    }
}

const MoeM1Q4G64Scratch = struct {
    r_inds: qs.Tensor,
    r_scores: qs.Tensor,
    r_sg: qs.Tensor,
    dec_act: qs.Tensor,
    sh_act: qs.Tensor,
    sh_down: qs.Tensor,
    r_logits: ?qs.Tensor,
    sh_gu: ?qs.Tensor,
    sh_g: ?qs.Tensor,
    sh_u: ?qs.Tensor,
    lin_sc_sh: linear_dispatch.LinearScratch,
};

fn allocMoeM1Q4G64Scratch(
    scratch: anytype,
    cfg: config.Config,
    sh_inter: i32,
    stock_routing: bool,
    has_shared_gate_up: bool,
    shared_down_hint8: bool,
) qs.Error!MoeM1Q4G64Scratch {
    const h: i32 = @intCast(cfg.hidden_size);
    const num_e: u32 = @max(cfg.num_experts, 1);
    const ta: i32 = @intCast(@max(cfg.num_experts_per_tok, 1));
    const i_moe: i32 = @intCast(@max(cfg.moe_intermediate_size, 1));
    const n_blks_sh: i32 = @max(@divTrunc(sh_inter, 256), 1);

    const r_inds = try scratch.allocTensor(&.{ta}, .uint32);
    const r_scores = try scratch.allocTensor(&.{ta}, .bfloat16);
    const r_sg = try scratch.allocTensor(&.{1}, .bfloat16);
    const dec_act = try scratch.allocTensor(&.{ ta, i_moe }, .bfloat16);
    const sh_act = try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16);
    const sh_down = try scratch.allocTensor(&.{ 1, h }, .bfloat16);
    const r_logits: ?qs.Tensor = try scratch.allocTensor(&.{ 1, @intCast(num_e) }, .bfloat16);
    _ = stock_routing;
    const sh_gu: ?qs.Tensor = if (has_shared_gate_up) try scratch.allocTensor(&.{ 1, sh_inter * 2 }, .bfloat16) else null;
    const sh_g: ?qs.Tensor = if (!has_shared_gate_up) try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16) else null;
    const sh_u: ?qs.Tensor = if (!has_shared_gate_up) try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16) else null;
    const lin_sc_sh: linear_dispatch.LinearScratch = if (shared_down_hint8) .{
        .rot_bf16 = try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ 1, sh_inter }, .int8),
        .quant_s = try scratch.allocTensor(&.{ n_blks_sh, 1 }, .float32),
    } else .{};
    return .{
        .r_inds = r_inds,
        .r_scores = r_scores,
        .r_sg = r_sg,
        .dec_act = dec_act,
        .sh_act = sh_act,
        .sh_down = sh_down,
        .r_logits = r_logits,
        .sh_gu = sh_gu,
        .sh_g = sh_g,
        .sh_u = sh_u,
        .lin_sc_sh = lin_sc_sh,
    };
}

const MoeM1Hint8Scratch = struct {
    r_inds: qs.Tensor,
    r_scores: qs.Tensor,
    r_sg: qs.Tensor,
    dec_y1: qs.Tensor,
    dec_act: qs.Tensor,
    sh_act: qs.Tensor,
    sh_down: qs.Tensor,
    r_logits: ?qs.Tensor,
    sh_gu: ?qs.Tensor,
    sh_g: ?qs.Tensor,
    sh_u: ?qs.Tensor,
    lin_sc_sh: linear_dispatch.LinearScratch,
};

fn allocMoeM1Hint8Scratch(
    scratch: anytype,
    cfg: config.Config,
    sh_inter: i32,
    use_fused_rot_router: bool,
    use_fused_sh_swiglu_rot: bool,
    has_shared_gate_up: bool,
    shared_down_hint8: bool,
) qs.Error!MoeM1Hint8Scratch {
    const h: i32 = @intCast(cfg.hidden_size);
    const num_e: u32 = @max(cfg.num_experts, 1);
    const ta: i32 = @intCast(@max(cfg.num_experts_per_tok, 1));
    const i_moe: i32 = @intCast(@max(cfg.moe_intermediate_size, 1));
    const n_blks_sh: i32 = @max(@divTrunc(sh_inter, 256), 1);

    const r_inds = try scratch.allocTensor(&.{ta}, .uint32);
    const r_scores = try scratch.allocTensor(&.{ta}, .bfloat16);
    const r_sg = try scratch.allocTensor(&.{1}, .bfloat16);
    const dec_y1 = try scratch.allocTensor(&.{ ta, i_moe * 2 }, .bfloat16);
    const dec_act = try scratch.allocTensor(&.{ ta, i_moe }, .bfloat16);
    const sh_act = try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16);
    const sh_down = try scratch.allocTensor(&.{ 1, h }, .bfloat16);
    const r_logits: ?qs.Tensor = try scratch.allocTensor(&.{ 1, @intCast(num_e) }, .bfloat16);
    _ = use_fused_rot_router;
    const sh_gu: ?qs.Tensor = if (use_fused_sh_swiglu_rot or has_shared_gate_up) try scratch.allocTensor(&.{ 1, sh_inter * 2 }, .bfloat16) else null;
    const sh_g: ?qs.Tensor = if (!use_fused_sh_swiglu_rot and !has_shared_gate_up) try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16) else null;
    const sh_u: ?qs.Tensor = if (!use_fused_sh_swiglu_rot and !has_shared_gate_up) try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16) else null;
    const lin_sc_sh: linear_dispatch.LinearScratch = if (!use_fused_sh_swiglu_rot and shared_down_hint8) .{
        .rot_bf16 = try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ 1, sh_inter }, .int8),
        .quant_s = try scratch.allocTensor(&.{ n_blks_sh, 1 }, .float32),
    } else .{};
    return .{
        .r_inds = r_inds,
        .r_scores = r_scores,
        .r_sg = r_sg,
        .dec_y1 = dec_y1,
        .dec_act = dec_act,
        .sh_act = sh_act,
        .sh_down = sh_down,
        .r_logits = r_logits,
        .sh_gu = sh_gu,
        .sh_g = sh_g,
        .sh_u = sh_u,
        .lin_sc_sh = lin_sc_sh,
    };
}

const MoeM1GenericScratch = struct {
    r_inds: qs.Tensor,
    r_scores: qs.Tensor,
    r_sg: qs.Tensor,
    moe_offs: qs.Tensor,
    moe_toks: qs.Tensor,
    moe_rws: qs.Tensor,
    moe_id_toks_alloc: ?qs.Tensor,
    sh_g: qs.Tensor,
    sh_u: qs.Tensor,
    sh_act: qs.Tensor,
    sh_down: qs.Tensor,
    lin_sc_sh: linear_dispatch.LinearScratch,
    r_logits: ?qs.Tensor,
    moe_y1: qs.Tensor,
    moe_g: qs.Tensor,
    moe_u: qs.Tensor,
    moe_mid: qs.Tensor,
    y2_acc: qs.Tensor,
    y2_hi: qs.Tensor,
    y2_ovf: qs.Tensor,
    y2_rovf: qs.Tensor,
    y2_bf16: qs.Tensor,
    sg_sig_bf16: qs.Tensor,
    sh_gated: qs.Tensor,
};

fn allocMoeM1GenericScratch(
    scratch: anytype,
    cfg: config.Config,
    sh_inter: i32,
    stock_routing: bool,
    alloc_id_toks: bool,
) qs.Error!MoeM1GenericScratch {
    const h: i32 = @intCast(cfg.hidden_size);
    const num_e: u32 = @max(cfg.num_experts, 1);
    const ta: i32 = @intCast(@max(cfg.num_experts_per_tok, 1));
    const i_moe: i32 = @intCast(@max(cfg.moe_intermediate_size, 1));
    const n_blks_sh: i32 = @max(@divTrunc(sh_inter, 256), 1);

    const r_inds = try scratch.allocTensor(&.{ta}, .uint32);
    const r_scores = try scratch.allocTensor(&.{ta}, .bfloat16);
    const r_sg = try scratch.allocTensor(&.{1}, .bfloat16);
    const moe_offs = try scratch.allocTensor(&.{@intCast(num_e + 1)}, .uint32);
    const moe_toks = try scratch.allocTensor(&.{ta}, .uint32);
    const moe_rws = try scratch.allocTensor(&.{ta}, .float32);
    const moe_id_toks_alloc: ?qs.Tensor = if (alloc_id_toks) try scratch.allocTensor(&.{ta}, .uint32) else null;
    const sh_g = try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16);
    const sh_u = try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16);
    const sh_act = try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16);
    const sh_down = try scratch.allocTensor(&.{ 1, h }, .bfloat16);
    const lin_sc_sh: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ 1, sh_inter }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ 1, sh_inter }, .int8),
        .quant_s = try scratch.allocTensor(&.{ n_blks_sh, 1 }, .float32),
    };
    const r_logits: ?qs.Tensor = try scratch.allocTensor(&.{ 1, @intCast(num_e) }, .bfloat16);
    _ = stock_routing;
    const moe_y1 = try scratch.allocTensor(&.{ ta, i_moe * 2 }, .bfloat16);
    const moe_g = try scratch.allocTensor(&.{ ta, i_moe }, .bfloat16);
    const moe_u = try scratch.allocTensor(&.{ ta, i_moe }, .bfloat16);
    const moe_mid = try scratch.allocTensor(&.{ ta, i_moe }, .bfloat16);
    const y2_acc = try scratch.allocTensor(&.{ 1, h }, .int32);
    const y2_hi = try scratch.allocTensor(&.{ 1, h }, .int32);
    const y2_ovf = try scratch.allocTensor(&.{1}, .uint32);
    const y2_rovf = try scratch.allocTensor(&.{1}, .uint32);
    const y2_bf16 = try scratch.allocTensor(&.{ 1, h }, .bfloat16);
    const sg_sig_bf16 = try scratch.allocTensor(&.{1}, .bfloat16);
    const sh_gated = try scratch.allocTensor(&.{ 1, h }, .bfloat16);
    return .{
        .r_inds = r_inds,
        .r_scores = r_scores,
        .r_sg = r_sg,
        .moe_offs = moe_offs,
        .moe_toks = moe_toks,
        .moe_rws = moe_rws,
        .moe_id_toks_alloc = moe_id_toks_alloc,
        .sh_g = sh_g,
        .sh_u = sh_u,
        .sh_act = sh_act,
        .sh_down = sh_down,
        .lin_sc_sh = lin_sc_sh,
        .r_logits = r_logits,
        .moe_y1 = moe_y1,
        .moe_g = moe_g,
        .moe_u = moe_u,
        .moe_mid = moe_mid,
        .y2_acc = y2_acc,
        .y2_hi = y2_hi,
        .y2_ovf = y2_ovf,
        .y2_rovf = y2_rovf,
        .y2_bf16 = y2_bf16,
        .sg_sig_bf16 = sg_sig_bf16,
        .sh_gated = sh_gated,
    };
}

/// Worst-case scratch bytes allocated by `encodeMoeM1Cursor` (`M=1` MTP draft step), computed by
/// running the EXACT same branch allocators used at runtime via `ScratchCursor.initPlan()` (`#139` B1).
pub fn maxMoeM1ScratchBytes(cfg: config.Config, sh_inter_u32: u32) u64 {
    const sh_inter: i32 = @intCast(@max(sh_inter_u32, 1));
    var peak: u64 = 0;

    // 0. Unified MoE M=1 (`encodeMoeUnifiedDecodeS1` + `S2`, HINT8/HINT4L/oQ4e)
    for ([_]turbonax_nax_int8.MoeUnifiedPack{ .hint8, .oq4e }) |pk| {
        var cur = drafter_mtp.ScratchCursor.initPlan();
        _ = allocMoeM1UnifiedScratch(&cur, cfg, sh_inter, pk) catch unreachable;
        peak = @max(peak, cur.high_water);
    }
    // 1. oQ4e folded decode (`encodeOq4eMoeDecode`, M=1)
    {
        var cur = drafter_mtp.ScratchCursor.initPlan();
        _ = allocOq4eMoeDecodeScratch(&cur, cfg, 1, sh_inter) catch unreachable;
        peak = @max(peak, cur.high_water);
    }
    // 2. Q4-G64 fast decode (both shared_gate_up and separate shared_gate/up)
    for ([_]bool{ false, true }) |has_sgu| {
        var cur = drafter_mtp.ScratchCursor.initPlan();
        _ = allocMoeM1Q4G64Scratch(&cur, cfg, sh_inter, true, has_sgu, true) catch unreachable;
        peak = @max(peak, cur.high_water);
    }
    // 4. HINT8 fast decode (both fused/unfused shared & SwiGLU paths)
    for ([_]bool{ false, true }) |fused_sh| {
        for ([_]bool{ false, true }) |has_sgu| {
            var cur = drafter_mtp.ScratchCursor.initPlan();
            _ = allocMoeM1Hint8Scratch(&cur, cfg, sh_inter, true, fused_sh, has_sgu, true) catch unreachable;
            peak = @max(peak, cur.high_water);
        }
    }
    // 5. General path for BF16 experts
    {
        var cur = drafter_mtp.ScratchCursor.initPlan();
        _ = allocMoeM1GenericScratch(&cur, cfg, sh_inter, true, true) catch unreachable;
        peak = @max(peak, cur.high_water);
    }
    return peak;
}

/// Cursor-backed `M=1` MoE helper for intra-CommandBuffer `ScratchCursor` reuse (zero CPU writes
/// when `moe_id_toks_host` is pre-staged before `beginCommandBuffer`).
pub fn encodeMoeM1Cursor(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *drafter_mtp.ScratchCursor,
    weights: *const model_weights.LoadedQwen4Weights,
    moe: *const model_weights.MoeTensorBlock,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    mixed: qs.Tensor, // [1, h] bf16
    br_out: qs.Tensor, // [1, h] bf16
    lin_sc_h: linear_dispatch.LinearScratch,
    moe_id_toks_host: ?qs.Tensor,
) DataflowError!void {
    return encodeMoeM1Impl(dev, pcache, enc, scratch, weights, moe, cfg, active_route, mixed, br_out, lin_sc_h, moe_id_toks_host);
}

/// Shared-expert gate as an operand of the fused HINT8 router kernels, which read bf16 only.
fn fusedGateOperand(moe: *const model_weights.MoeTensorBlock, h: i32) DataflowError!qs.Tensor {
    return switch (moe.shared_expert_gate) {
        .bf16 => |t| viewAs(t, &.{h}, .bfloat16),
        .affine, .q4_g64, .hint8, .hint_v2 => error.UnsupportedLinearLayout,
    };
}

/// Routing on oQ4e: experts, scores and shared-gate logit with stock MLX's bits for `x [m, h]`.
/// For `1..16` rows (`K % 128 == 0`), BF16 router/gate projections use `RowExactBf16Gemv`
/// (0-ULP identical to stock MLX `M=1` matvec across all rows); quantized gates and larger `m`
/// run the kernel stock picks (rounding a quantized gate to bf16 changes the logit; see the
/// `oq4e shared gate` GPU test). Split-K row counts put barriers inside, so call this first in
/// its wave. `inds` and `scores` are written in the wave after `logits` and `sg_logit`.
pub fn encodeStockRouting(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    moe: *const model_weights.MoeTensorBlock,
    logits: qs.Tensor, // [m, experts] bf16 scratch
    inds: qs.Tensor, // [m * topk] uint32
    scores: qs.Tensor, // [m * topk] bf16
    sg_logit: qs.Tensor, // [m] bf16
    topk: u32,
    scratch: linear_dispatch.LinearScratch,
) DataflowError!void {
    const w = switch (moe.router) {
        .bf16 => |t| t,
        else => return error.UnsupportedLinearLayout,
    };
    // Without scratch `encodeLinear` would take another kernel, and with it other experts.
    if (scratch.affine_splitk_scratch == null and
        qs_ops.mlx_nax_gemm.splitKScratchElemsFor(@intCast(x.shape[0]), @intCast(w.shape[0]), @intCast(w.shape[1]), true) > 0) return error.MissingActScratch;
    // A bf16 gate may be stored as a plain vector.
    const gate: model_weights.LinearTensor = switch (moe.shared_expert_gate) {
        .bf16 => |t| .{ .bf16 = try viewAs(t, &.{ 1, x.shape[1] }, .bfloat16) },
        else => |t| t,
    };
    const m_u32: u32 = @intCast(x.shape[0]);
    const k_u32: u32 = @intCast(x.shape[1]);
    var cache: linear_dispatch.ActCache = .{};
    if (m_u32 >= 1 and m_u32 <= 16 and k_u32 >= 128 and (k_u32 % 128) == 0) {
        switch (gate) {
            .bf16 => |gw| _ = try turbonax_nax_bf16.encodeRowExactBf16Gemv(dev, pcache.raw, enc, .{
                .x_in = x,
                .w_nk = gw,
                .y_out = try viewAs(sg_logit, &.{ x.shape[0], 1 }, .bfloat16),
            }),
            else => try linear_dispatch.encodeLinear(dev, pcache, enc, x, gate, try viewAs(sg_logit, &.{ x.shape[0], 1 }, .bfloat16), &cache, scratch),
        }
        _ = try turbonax_nax_bf16.encodeRowExactBf16Gemv(dev, pcache.raw, enc, .{
            .x_in = x,
            .w_nk = w,
            .y_out = logits,
        });
    } else {
        try linear_dispatch.encodeLinear(dev, pcache, enc, x, gate, try viewAs(sg_logit, &.{ x.shape[0], 1 }, .bfloat16), &cache, scratch);
        try linear_dispatch.encodeLinear(dev, pcache, enc, x, moe.router, logits, &cache, scratch);
    }
    enc.memoryBarrierBuffers();
    _ = try qwen4_model.dispatch.encodeMoeRouterTopkMlx(dev, pcache.raw, enc, .{ .logits = logits, .inds = inds, .scores = scores, .topk = topk });
}

fn canUseOq4eMoeDecodeFolded(
    moe: *const model_weights.MoeTensorBlock,
    m_u32: u32,
    sh_inter: i32,
) bool {
    if (m_u32 == 0 or step_kernels.experts(.oq4e, m_u32) == null) return false;
    if (sh_inter < 256 or @rem(sh_inter, 256) != 0) return false;
    if (moe.router != .bf16 or moe.experts != .q4_g64) return false;
    if (moe.shared_gate != .affine or moe.shared_gate.affine.bits != 8 or moe.shared_gate.affine.group_size != 128) return false;
    if (moe.shared_up != .affine or moe.shared_up.affine.bits != 8 or moe.shared_up.affine.group_size != 128) return false;
    if (moe.shared_down != .affine or moe.shared_down.affine.bits != 8 or moe.shared_down.affine.group_size != 128) return false;
    return switch (moe.shared_expert_gate) {
        .affine => |a| a.bits == 8 and a.group_size == 64,
        .bf16 => true,
        else => false,
    };
}

/// MLX-exact 4-launch oQ4e MoE decode (`1 <= M <= 16`):
///   1. Stock BF16 router linear (`encodeLinear(router)`)
///   2. Exact MLX top-8 ascending router (`encodeMoeRouterTopkMlx`)
///   3. Launch 1 (`turbonax_nax_bf16.moe_decode.encodeGateUp`): routed Q4-G64 gate+up+SwiGLU +
///      folded shared Q8-G128 gate+up+SwiGLU + folded `shared_expert_gate` (Q8-G64 or BF16 split-8)
///   4. Launch 2 (`turbonax_nax_bf16.moe_decode.encodeDownCombine`): routed Q4-G64 down +
///      folded shared Q8-G128 down + exact MLX `col_reduce_small` + `sigmoid(gate) * shared`
pub fn encodeOq4eMoeDecodeFolded(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x: qs.Tensor, // [m, h] bf16
    moe: *const model_weights.MoeTensorBlock,
    cfg: config.Config,
    r_logits: qs.Tensor, // [m, experts] bf16
    r_inds: qs.Tensor, // [m * topk] uint32
    r_scores: qs.Tensor, // [m * topk] bf16
    moe_h: qs.Tensor, // [m, topk * ni + ns + 1] bf16
    br_out: qs.Tensor, // [m, h] bf16
    lin_sc_h: linear_dispatch.LinearScratch,
) DataflowError!void {
    const w_r = switch (moe.router) {
        .bf16 => |t| t,
        else => return error.UnsupportedLinearLayout,
    };
    if (lin_sc_h.affine_splitk_scratch == null and
        qs_ops.mlx_nax_gemm.splitKScratchElemsFor(@intCast(x.shape[0]), @intCast(w_r.shape[0]), @intCast(w_r.shape[1]), true) > 0) return error.MissingActScratch;

    const q4 = moe.experts.q4_g64;
    const sg = moe.shared_gate.affine;
    const su = moe.shared_up.affine;
    const sd = moe.shared_down.affine;
    const sh_inter: u32 = @intCast(linearOutDim(moe.shared_gate));
    const h: i32 = @intCast(cfg.hidden_size);

    var r_cache: linear_dispatch.ActCache = .{};
    const r_m_u32: u32 = @intCast(x.shape[0]);
    const r_k_u32: u32 = @intCast(x.shape[1]);
    if (r_m_u32 >= 1 and r_m_u32 <= 16 and r_k_u32 >= 128 and (r_k_u32 % 128) == 0) {
        _ = try turbonax_nax_bf16.encodeRowExactBf16Gemv(dev, pcache.raw, enc, .{
            .x_in = x,
            .w_nk = w_r,
            .y_out = r_logits,
        });
    } else {
        try linear_dispatch.encodeLinear(dev, pcache, enc, x, moe.router, r_logits, &r_cache, lin_sc_h);
    }
    enc.memoryBarrierBuffers();
    _ = try qwen4_model.dispatch.encodeMoeRouterTopkMlx(dev, pcache.raw, enc, .{
        .logits = r_logits,
        .inds = r_inds,
        .scores = r_scores,
        .topk = cfg.num_experts_per_tok,
    });
    enc.memoryBarrierBuffers();

    const shared_gu: turbonax_nax_bf16.moe_decode.SharedGateUpSpec = switch (moe.shared_expert_gate) {
        .affine => |g| .{ .folded_q8g128_gate_q8g64 = .{
            .shared_gate = .{ .w_q = sg.w_q, .scales = sg.scales, .biases = sg.biases },
            .shared_up = .{ .w_q = su.w_q, .scales = su.scales, .biases = su.biases },
            .shared_expert_gate = .{ .w_q = g.w_q, .scales = g.scales, .biases = g.biases },
        } },
        .bf16 => |g_w| .{ .folded_q8g128_gate_bf16 = .{
            .shared_gate = .{ .w_q = sg.w_q, .scales = sg.scales, .biases = sg.biases },
            .shared_up = .{ .w_q = su.w_q, .scales = su.scales, .biases = su.biases },
            .shared_expert_gate_bf16 = try viewAs(g_w, &.{ 1, h }, .bfloat16),
        } },
        else => return error.UnsupportedLinearLayout,
    };

    _ = try turbonax_nax_bf16.moe_decode.encodeGateUp(dev, pcache.raw, enc, .{
        .x_in = x,
        .rhs = r_inds,
        .routed_gu = .{ .w_q = q4.gu_w, .scales = q4.gu_s, .biases = q4.gu_b },
        .shared = shared_gu,
        .y_out = moe_h,
        .num_experts = cfg.num_experts,
        .ni_dim = cfg.moe_intermediate_size,
        .ns_dim = sh_inter,
        .topk = cfg.num_experts_per_tok,
    });
    enc.memoryBarrierBuffers();

    _ = try turbonax_nax_bf16.moe_decode.encodeDownCombine(dev, pcache.raw, enc, .{
        .x_in = moe_h,
        .rhs = r_inds,
        .scores = r_scores,
        .routed_dn = .{ .w_q = q4.dn_w, .scales = q4.dn_s, .biases = q4.dn_b },
        .shared = .{ .folded_q8g128 = .{ .w_q = sd.w_q, .scales = sd.scales, .biases = sd.biases } },
        .y_out = br_out,
        .num_experts = cfg.num_experts,
        .ni_dim = cfg.moe_intermediate_size,
        .ns_dim = sh_inter,
        .topk = cfg.num_experts_per_tok,
    });
}

/// Batched (`1 <= M <= 16`) oQ4e MoE decode entrypoint allocating scratch from `scratch`.
pub fn encodeOq4eMoeDecode(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: anytype,
    moe: *const model_weights.MoeTensorBlock,
    cfg: config.Config,
    x: qs.Tensor, // [m, h] bf16
    br_out: qs.Tensor, // [m, h] bf16
    lin_sc_h: linear_dispatch.LinearScratch,
) DataflowError!void {
    const m: i32 = x.shape[0];
    const m_u32: u32 = @intCast(m);
    const sh_inter: i32 = linearOutDim(moe.shared_gate);
    if (!canUseOq4eMoeDecodeFolded(moe, m_u32, sh_inter)) return error.UnsupportedLinearLayout;
    const sc = try allocOq4eMoeDecodeScratch(scratch, cfg, m, sh_inter);
    try encodeOq4eMoeDecodeFolded(dev, pcache, enc, x, moe, cfg, sc.r_logits, sc.r_inds, sc.r_scores, sc.moe_h, br_out, lin_sc_h);
}

pub const Hint8SmallMMoeScratch = struct {
    x_rot_m: qs.Tensor,
    r_logits_bf16: qs.Tensor,
    r_inds: qs.Tensor,
    r_scores: qs.Tensor,
    r_sg: qs.Tensor,
    moe_y1: qs.Tensor,
    moe_mid: qs.Tensor,
    sh_gu: ?qs.Tensor,
    sh_g: qs.Tensor,
    sh_u: qs.Tensor,
    sh_act: qs.Tensor,
    sh_down: qs.Tensor,
    lin_sc_h: linear_dispatch.LinearScratch,
    lin_sc_sh: linear_dispatch.LinearScratch,
};

/// Encodes W8A16 `turbonax_nax_int8.encodeGemv` across any `1 <= M <= ROUTER_MAX_M`, splitting
/// rows `> DENSE_GEMV_MAX_ROWS` (`12`) into consecutive row slices (`0..12`, `12..M`) so `13 <= M <= 16`
/// preserves exact 0-ULP W8A16 per-row math matching the served HINT8 plugin (`max_m = 16`).
fn encodeGemvChunked(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_in: qs.Tensor,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    y_out: qs.Tensor,
) DataflowError!void {
    const max_bm: usize = step_kernels.DENSE_GEMV_MAX_ROWS;
    const m_total: usize = @intCast(x_in.shape[0]);
    const k_dim: i32 = x_in.shape[1];
    const n_dim: i32 = y_out.shape[1];
    var row: usize = 0;
    while (row < m_total) {
        const bm: usize = @min(max_bm, m_total - row);
        const x_slice = if (row == 0 and bm == m_total) x_in else try viewAs(
            try x_in.advanceBytes(row * @as(usize, @intCast(k_dim)) * 2),
            &.{ @intCast(bm), k_dim },
            .bfloat16,
        );
        const y_slice = if (row == 0 and bm == m_total) y_out else try viewAs(
            try y_out.advanceBytes(row * @as(usize, @intCast(n_dim)) * 2),
            &.{ @intCast(bm), n_dim },
            .bfloat16,
        );
        const gemv_spec: turbonax_nax_int8.dispatch.GemvSpec = .{
            .x_in = x_slice,
            .w_q = w_q,
            .w_s = w_s,
            .y_out = y_slice,
        };
        _ = try fc_dispatch.encodeGemv(dev, pcache, enc, gemv_spec);
        row += bm;
    }
}

/// `encodeMoeRotRouterGateEk` for `m` rows, more than 16 of them in two launches side by side.
fn encodeRotRouterGateRows(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.moe_route_gate.RotRouterGateSpec,
    m: u32,
) DataflowError!void {
    const first = step_kernels.BatchGroupPolicy.launchRows(m);
    var row: u32 = 0;
    while (row < m) : (row += first) {
        const at: i32 = @intCast(row);
        const rows: i32 = @intCast(@min(first, m - row));
        _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRotRouterGateEk(dev, pcache.raw, enc, .{
            .x_in = try rowsAs(spec.x_in, at, &.{ rows, spec.x_in.shape[1] }, .bfloat16),
            .w_r = spec.w_r,
            .w_sg = spec.w_sg,
            .x_rot = try rowsAs(spec.x_rot, at, &.{ rows, spec.x_rot.shape[1] }, .bfloat16),
            .r_logits = try rowsAs(spec.r_logits, at, &.{ rows, spec.r_logits.shape[1] }, .bfloat16),
            .sg_logit = try rowsAs(spec.sg_logit, at, &.{rows}, .bfloat16),
        });
    }
}

/// `encodeMoeRouterSoftmax` for `m` rows, more than 16 of them in two launches side by side.
fn encodeRouterSoftmaxRows(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    logits: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    m: u32,
) DataflowError!void {
    const topk: i32 = @intCast(qwen4_model.dispatch.HINT8_DEC_TOPK);
    const inds_2d = try viewAs(inds, &.{ @intCast(m), topk }, .uint32);
    const scores_2d = try viewAs(scores, &.{ @intCast(m), topk }, .bfloat16);
    const first = step_kernels.BatchGroupPolicy.launchRows(m);
    var row: u32 = 0;
    while (row < m) : (row += first) {
        const at: i32 = @intCast(row);
        const rows: i32 = @intCast(@min(first, m - row));
        _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRouterSoftmax(dev, pcache.raw, enc, .{
            .logits = try rowsAs(logits, at, &.{ rows, logits.shape[1] }, .bfloat16),
            .inds = try rowsAs(inds_2d, at, &.{ rows, topk }, .uint32),
            .scores = try rowsAs(scores_2d, at, &.{ rows, topk }, .bfloat16),
        });
    }
}

/// Single-owner 5-wave small-M (`1 <= M <= ROUTER_MAX_M`, a batch up to twice that) HINT8 MoE trunk encoder.
/// Shared by `encodeForwardStepIntoEncoder` and block-level GPU parity tests so test
/// coverage exercises the exact production wave sequence (router -> shared+S1 -> SwiGLU+Rot
/// -> shared_down -> S2 weighted sum + shared).
/// Across the entire `1 <= M <= 16` range (plain decode, speculative verify, and short prefill),
/// both routed experts and shared expert run W8A16 (`encodeGemvChunked` splits `13..16` into
/// `12 + (M-12)` rows), giving 0-ULP bit-exact per-row parity with `M = 1` `encodeMoeM1Impl`
/// and matching the served HINT8 plugin (`hint8_moe.zig:1733-1781, 3255-3273`; `max_m = 16`).
pub fn encodeHint8SmallMMoe(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    moe: *const model_weights.MoeTensorBlock,
    wr_t: qs.Tensor,
    wsg_t: qs.Tensor,
    mixed: qs.Tensor,
    br_out: qs.Tensor,
    sc: Hint8SmallMMoeScratch,
    moe_cache: *linear_dispatch.ActCache,
    telemetry: *telemetry_mod.CallTelemetry,
) DataflowError!void {
    const m: i32 = mixed.shape[0];
    const ta: i32 = m * @as(i32, @intCast(qwen4_model.dispatch.HINT8_DEC_TOPK));
    const e8 = moe.experts.hint8;
    const sdn = moe.shared_down.hint8;
    const has_sgu_h8 = moe.shared_gate_up != null and moe.shared_gate_up.? == .hint8;
    const use_sh_gemv = has_sgu_h8 and sc.sh_gu != null;

    try encodeRotRouterGateRows(dev, pcache, enc, .{
        .x_in = mixed,
        .w_r = wr_t,
        .w_sg = wsg_t,
        .x_rot = sc.x_rot_m,
        .r_logits = sc.r_logits_bf16,
        .sg_logit = sc.r_sg,
    }, @intCast(m));
    moe_cache.x_rot_bf16 = sc.x_rot_m;
    enc.memoryBarrierBuffers();

    try encodeRouterSoftmaxRows(dev, pcache, enc, sc.r_logits_bf16, sc.r_inds, sc.r_scores, @intCast(m));
    if (use_sh_gemv) {
        const sgu = moe.shared_gate_up.?.hint8;
        try encodeGemvChunked(dev, pcache, enc, sc.x_rot_m, sgu.w_q, sgu.w_s, sc.sh_gu.?);
    } else {
        try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_gate, sc.sh_g, moe_cache, sc.lin_sc_h);
        try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_up, sc.sh_u, moe_cache, sc.lin_sc_h);
    }
    telemetry.record(.moe_router);
    enc.memoryBarrierBuffers();

    const s1_spec: qwen4_model.dispatch.Hint8MoeDecodeS1Spec = .{
        .x_rot = sc.x_rot_m,
        .w_q = e8.gu_w,
        .w_s = e8.gu_s,
        .inds = try viewAs(sc.r_inds, &.{ta}, .uint32),
        .y_out = sc.moe_y1,
    };
    _ = try fc_dispatch.encodeHint8MoeDecodeS1(dev, pcache, enc, s1_spec);
    if (use_sh_gemv) {
        _ = try turbonax_nax_int8.swiglu_rot.encodeSwigluRot(dev, pcache.raw, enc, .{
            .y1 = sc.sh_gu.?,
            .act_rot = sc.sh_act,
        });
    } else {
        try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, sc.sh_g, sc.sh_u, sc.sh_act, .silu_mul);
    }
    telemetry.record(.moe_stage1);
    enc.memoryBarrierBuffers();

    _ = try turbonax_nax_int8.swiglu_rot.encodeSwigluRot(dev, pcache.raw, enc, .{
        .y1 = sc.moe_y1,
        .act_rot = sc.moe_mid,
    });
    if (use_sh_gemv) {
        try encodeGemvChunked(dev, pcache, enc, sc.sh_act, sdn.w_q, sdn.w_s, sc.sh_down);
    } else {
        var sh_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, sc.sh_act, moe.shared_down, sc.sh_down, &sh_cache, sc.lin_sc_sh);
    }
    enc.memoryBarrierBuffers();

    const s2_spec: qwen4_model.dispatch.Hint8MoeDecodeS2WsumSharedSpec = .{
        .act_rot = sc.moe_mid,
        .w_q = e8.dn_w,
        .w_s = e8.dn_s,
        .inds = try viewAs(sc.r_inds, &.{ta}, .uint32),
        .scores = try viewAs(sc.r_scores, &.{ta}, .bfloat16),
        .sh_down = sc.sh_down,
        .sg_logit = try viewAs(sc.r_sg, &.{m}, .bfloat16),
        .y_out = br_out,
    };
    _ = try fc_dispatch.encodeHint8MoeDecodeS2WsumShared(dev, pcache, enc, s2_spec);
    telemetry.record(.moe_stage2);
}

fn encodeMoeM1Impl(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: anytype,
    weights: *const model_weights.LoadedQwen4Weights,
    moe: *const model_weights.MoeTensorBlock,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    mixed: qs.Tensor, // [1, h] bf16
    br_out: qs.Tensor, // [1, h] bf16
    lin_sc_h: linear_dispatch.LinearScratch,
    moe_id_toks_host: ?qs.Tensor,
) DataflowError!void {
    const h: i32 = @intCast(cfg.hidden_size);
    const num_e: u32 = cfg.num_experts;
    const topk: u32 = cfg.num_experts_per_tok;
    const i_moe: i32 = @intCast(cfg.moe_intermediate_size);
    const sh_inter: i32 = linearOutDim(moe.shared_gate);
    const ta: i32 = @intCast(topk);
    const wr_t = switch (moe.router) {
        .bf16 => |t| t,
        else => return error.UnsupportedLinearLayout,
    };
    const stock_routing = active_route == .oq4e;
    const wsg_t: ?qs.Tensor = if (stock_routing) null else try fusedGateOperand(moe, h);

    // Single-owner unified MoE resolver: fails closed on HINT4L / served HINT8 M=1 when any
    // precondition is missing (never falls back to legacy decode or panics on `.?`).
    if (try resolveValidatedUnifiedMoePack(moe, cfg, 1, sh_inter, .{
        .has_moe_u_act = true, // allocated on-the-fly by allocMoeM1UnifiedScratch
        .has_moe_u_sw_f32 = true,
        .has_rot_bf16 = lin_sc_h.rot_bf16 != null,
        .has_r_logits_bf16 = true,
        .has_r_logits_mlx = true,
        .has_wsg_t = wsg_t != null,
    })) |u_pack| {
        qwen4_model.kernel_hook.emit(.{ .kernel = "moe_unified_decode_s1+s2", .stage = "moe_m1", .m_rows = 1, .detail = @tagName(u_pack) });
        const ms = try allocMoeM1UnifiedScratch(scratch, cfg, sh_inter, u_pack);
        const fuse_router_s1 = MoeServingPolicy.useFusedRouterInS1(u_pack, 1);
        var fused_r_logits: ?qs.Tensor = null;
        const x_for_s1: qs.Tensor = switch (u_pack) {
            .oq4e => blk_oq: {
                _ = try turbonax_nax_bf16.encodeRowExactBf16Gemv(dev, pcache.raw, enc, .{
                    .x_in = mixed,
                    .w_nk = wr_t,
                    .y_out = ms.r_logits,
                });
                enc.memoryBarrierBuffers();
                if (fuse_router_s1) {
                    fused_r_logits = ms.r_logits;
                } else {
                    _ = try qwen4_model.dispatch.encodeMoeRouterTopkMlx(dev, pcache.raw, enc, .{
                        .logits = ms.r_logits,
                        .inds = ms.r_inds,
                        .scores = ms.r_scores,
                        .topk = topk,
                    });
                    enc.memoryBarrierBuffers();
                }
                break :blk_oq mixed;
            },
            .hint8, .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => blk_h: {
                const x_rot = lin_sc_h.rot_bf16.?;
                const use_fused_rot_router = wsg_t != null and
                    num_e == turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM and
                    wr_t.ndim == 2 and wr_t.shape[0] == @as(i32, @intCast(num_e)) and wr_t.shape[1] == h;
                if (use_fused_rot_router) {
                    _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRotRouterGateEk(dev, pcache.raw, enc, .{
                        .x_in = mixed,
                        .w_r = wr_t,
                        .w_sg = wsg_t.?,
                        .x_rot = x_rot,
                        .r_logits = ms.r_logits,
                        .sg_logit = ms.r_sg,
                    });
                    enc.memoryBarrierBuffers();
                    if (fuse_router_s1) {
                        fused_r_logits = ms.r_logits;
                    } else {
                        _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRouterSoftmax(dev, pcache.raw, enc, .{
                            .logits = ms.r_logits,
                            .inds = try viewAs(ms.r_inds, &.{ 1, ta }, .uint32),
                            .scores = try viewAs(ms.r_scores, &.{ 1, ta }, .bfloat16),
                        });
                        enc.memoryBarrierBuffers();
                    }
                } else {
                    try encodeStockRouting(dev, pcache, enc, mixed, moe, ms.r_logits, ms.r_inds, ms.r_scores, ms.r_sg, topk, lin_sc_h);
                    const rot_spec: turbonax_quant.hint8_rot.Hint8RotSpec = .{
                        .x = mixed,
                        .x_rot = x_rot,
                    };
                    _ = try fc_dispatch.encodeHint8Rot(dev, pcache, enc, rot_spec);
                    enc.memoryBarrierBuffers();
                }
                break :blk_h x_rot;
            },
        };
        try encodeMoeUnifiedM1Core(
            dev,
            pcache,
            enc,
            u_pack,
            moe,
            cfg,
            @intCast(sh_inter),
            x_for_s1,
            fused_r_logits,
            ms.r_inds,
            ms.r_scores,
            ms.r_sg,
            ms.sw_scratch_f32,
            ms.act_out,
            br_out,
        );
        return;
    }

    if (active_route == .oq4e and canUseOq4eMoeDecodeFolded(moe, 1, sh_inter)) {
        qwen4_model.kernel_hook.emit(.{ .kernel = "nax_bf16_moe_decode_s1+s2", .stage = "moe_m1", .m_rows = 1, .detail = "oq4e_mlx_exact" });
        try encodeOq4eMoeDecode(dev, pcache, enc, scratch, moe, cfg, mixed, br_out, lin_sc_h);
        return;
    }

    if (moe.experts == .q4_g64) {
        qwen4_model.kernel_hook.emit(.{ .kernel = "qwen4_q4_g64_moe_decode_s1+s2", .stage = "moe_m1", .m_rows = 1, .detail = "q4_g64_fast" });
        // 4-wave fast affine Q4-G64 M=1 MoE decode (no route-sort, no staging scatter, zero CPU writes).
        const q4 = moe.experts.q4_g64;
        const ms = try allocMoeM1Q4G64Scratch(scratch, cfg, sh_inter, stock_routing, moe.shared_gate_up != null, moe.shared_down == .hint8);
        const use_fused_rot_router = !stock_routing and
            wsg_t != null and
            lin_sc_h.rot_bf16 != null and
            num_e == turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM and
            wr_t.ndim == 2 and wr_t.shape[0] == @as(i32, @intCast(num_e)) and wr_t.shape[1] == h;

        // Wave 1: served 35B router pair (`encodeMoeRotRouterGateEk` + `encodeMoeRouterSoftmax`) on
        // HINT8 MTP (matching the HINT4L/HINT8 M=1 branches, zero extra dispatches on served routes),
        // or `encodeStockRouting` on oQ4e / non-35B shapes, overlapped with shared gate/up.
        var moe_cache: linear_dispatch.ActCache = .{};
        if (use_fused_rot_router) {
            const x_rot = lin_sc_h.rot_bf16.?;
            _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRotRouterGateEk(dev, pcache.raw, enc, .{
                .x_in = mixed,
                .w_r = wr_t,
                .w_sg = wsg_t.?,
                .x_rot = x_rot,
                .r_logits = ms.r_logits.?,
                .sg_logit = ms.r_sg,
            });
            enc.memoryBarrierBuffers();
            moe_cache.x_rot_bf16 = x_rot;
            _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRouterSoftmax(dev, pcache.raw, enc, .{
                .logits = ms.r_logits.?,
                .inds = try viewAs(ms.r_inds, &.{ 1, ta }, .uint32),
                .scores = try viewAs(ms.r_scores, &.{ 1, ta }, .bfloat16),
            });
        } else {
            try encodeStockRouting(dev, pcache, enc, mixed, moe, ms.r_logits.?, ms.r_inds, ms.r_scores, ms.r_sg, topk, lin_sc_h);
        }
        var sh_g_v: qs.Tensor = undefined;
        var sh_u_v: qs.Tensor = undefined;
        if (moe.shared_gate_up) |sgu| {
            const sh_gu = ms.sh_gu.?;
            try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, sgu, sh_gu, &moe_cache, lin_sc_h);
            sh_g_v = try viewAs(sh_gu, &.{ 1, sh_inter }, .bfloat16);
            sh_u_v = try viewAs(try sh_gu.advanceBytes(@as(usize, @intCast(sh_inter)) * 2), &.{ 1, sh_inter }, .bfloat16);
        } else {
            sh_g_v = ms.sh_g.?;
            sh_u_v = ms.sh_u.?;
            try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_gate, sh_g_v, &moe_cache, lin_sc_h);
            try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_up, sh_u_v, &moe_cache, lin_sc_h);
        }
        enc.memoryBarrierBuffers();

        // Wave 2 (concurrent): shared SwiGLU + routed Q4-G64 S1 SwiGLU
        try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, sh_g_v, sh_u_v, ms.sh_act, .silu_mul);
        const q4_s1_spec: qwen4_model.dispatch.Q4G64MoeDecodeS1SwigluSpec = .{
            .x_in = mixed,
            .w_q = q4.gu_w,
            .scales = q4.gu_s,
            .biases = q4.gu_b,
            .inds = ms.r_inds,
            .act_out = ms.dec_act,
        };
        _ = try fc_dispatch.encodeQ4G64MoeDecodeS1Swiglu(dev, pcache, enc, q4_s1_spec);
        enc.memoryBarrierBuffers();

        // Wave 3: shared down projection (`q4_row_inv` when Q4-G64)
        var sh_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, ms.sh_act, moe.shared_down, ms.sh_down, &sh_cache, ms.lin_sc_sh);
        enc.memoryBarrierBuffers();

        // Wave 4: routed Q4-G64 S2 weighted sum + inline sigmoid(sg_logit) * sh_down
        const q4_s2_spec: qwen4_model.dispatch.Q4G64MoeDecodeS2SumSharedSpec = .{
            .act_in = ms.dec_act,
            .w_q = q4.dn_w,
            .scales = q4.dn_s,
            .biases = q4.dn_b,
            .inds = ms.r_inds,
            .scores = ms.r_scores,
            .sh_down = ms.sh_down,
            .sg_logit = ms.r_sg,
            .y_out = br_out,
        };
        _ = try fc_dispatch.encodeQ4G64MoeDecodeS2SumShared(dev, pcache, enc, q4_s2_spec);
        return;
    } else if (moe.experts == .hint8 and lin_sc_h.rot_bf16 != null) {
        qwen4_model.kernel_hook.emit(.{ .kernel = "qwen4_hint8_moe_decode_s1+s2", .stage = "moe_m1", .m_rows = 1, .detail = "hint8_fast" });
        // 5-wave fast M=1 HINT8 MoE decode (MTP draft experts: ZERO route-sort, ZERO 256-expert
        // prefill scan, ZERO det_i32_scatter, ZERO fillU32; ~0.08 ms vs 2.50 ms prefill fallback!).
        const e8 = moe.experts.hint8;
        const x_rot = lin_sc_h.rot_bf16.?;
        const use_fused_rot_router = num_e == qwen4_model.dispatch.HINT8_DEC_E;
        const use_fused_sh_swiglu_rot = use_fused_rot_router and
            sh_inter == @as(i32, @intCast(turbonax_nax_int8.swiglu_rot.SUPPORTED_INTER)) and
            moe.shared_gate_up != null and moe.shared_gate_up.? == .hint8 and
            moe.shared_down == .hint8;
        const ms = try allocMoeM1Hint8Scratch(
            scratch,
            cfg,
            sh_inter,
            use_fused_rot_router,
            use_fused_sh_swiglu_rot,
            moe.shared_gate_up != null,
            moe.shared_down == .hint8,
        );

        var moe_cache: linear_dispatch.ActCache = .{};
        var sh_g_v: qs.Tensor = undefined;
        var sh_u_v: qs.Tensor = undefined;

        if (use_fused_rot_router) {
            // Wave 1: fused FWHT256 rotation + router logits + shared-gate logit (1 launch).
            _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRotRouterGateEk(dev, pcache.raw, enc, .{
                .x_in = mixed,
                .w_r = wr_t,
                .w_sg = wsg_t.?,
                .x_rot = x_rot,
                .r_logits = ms.r_logits.?,
                .sg_logit = ms.r_sg,
            });
            enc.memoryBarrierBuffers();
            moe_cache.x_rot_bf16 = x_rot;

            // Wave 2 (concurrent): router top-k softmax + shared gate/up (reusing `x_rot`!).
            _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRouterSoftmax(dev, pcache.raw, enc, .{
                .logits = ms.r_logits.?,
                .inds = try viewAs(ms.r_inds, &.{ 1, ta }, .uint32),
                .scores = try viewAs(ms.r_scores, &.{ 1, ta }, .bfloat16),
            });
        } else {
            // Fewer than 256 experts: general BF16 routing + H256 rot.
            try encodeStockRouting(dev, pcache, enc, mixed, moe, ms.r_logits.?, ms.r_inds, ms.r_scores, ms.r_sg, topk, lin_sc_h);
            const rot_spec: turbonax_quant.hint8_rot.Hint8RotSpec = .{
                .x = mixed,
                .x_rot = x_rot,
            };
            _ = try fc_dispatch.encodeHint8Rot(dev, pcache, enc, rot_spec);
            enc.memoryBarrierBuffers();
            moe_cache.x_rot_bf16 = x_rot;
        }

        if (use_fused_sh_swiglu_rot) {
            const sgu = moe.shared_gate_up.?.hint8;
            const sgu_spec: turbonax_nax_int8.dispatch.GemvSpec = .{
                .x_in = x_rot,
                .w_q = sgu.w_q,
                .w_s = sgu.w_s,
                .y_out = ms.sh_gu.?,
            };
            _ = try fc_dispatch.encodeGemv(dev, pcache, enc, sgu_spec);
        } else if (moe.shared_gate_up) |sgu| {
            const sh_gu = ms.sh_gu.?;
            try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, sgu, sh_gu, &moe_cache, lin_sc_h);
            sh_g_v = try viewAs(sh_gu, &.{ 1, sh_inter }, .bfloat16);
            sh_u_v = try viewAs(try sh_gu.advanceBytes(@as(usize, @intCast(sh_inter)) * 2), &.{ 1, sh_inter }, .bfloat16);
        } else {
            sh_g_v = ms.sh_g.?;
            sh_u_v = ms.sh_u.?;
            try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_gate, sh_g_v, &moe_cache, lin_sc_h);
            try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_up, sh_u_v, &moe_cache, lin_sc_h);
        }
        enc.memoryBarrierBuffers();

        // Wave 3 (concurrent): routed HINT8 Stage 1 + shared SwiGLU(+Rot when 35B shape)!
        const h8_s1_spec: qwen4_model.dispatch.Hint8MoeDecodeS1Spec = .{
            .x_rot = x_rot,
            .w_q = e8.gu_w,
            .w_s = e8.gu_s,
            .inds = ms.r_inds,
            .y_out = ms.dec_y1,
        };
        _ = try fc_dispatch.encodeHint8MoeDecodeS1(dev, pcache, enc, h8_s1_spec);
        if (use_fused_sh_swiglu_rot) {
            _ = try turbonax_nax_int8.swiglu_rot.encodeSwigluRot(dev, pcache.raw, enc, .{
                .y1 = ms.sh_gu.?,
                .act_rot = ms.sh_act,
            });
        } else {
            try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, sh_g_v, sh_u_v, ms.sh_act, .silu_mul);
        }
        enc.memoryBarrierBuffers();

        // Wave 4 (concurrent): routed SwiGLU + FWHT256 rotation + shared down projection!
        if (use_fused_sh_swiglu_rot) {
            const sdn = moe.shared_down.hint8;
            const sdn_spec: turbonax_nax_int8.dispatch.GemvSpec = .{
                .x_in = ms.sh_act,
                .w_q = sdn.w_q,
                .w_s = sdn.w_s,
                .y_out = ms.sh_down,
            };
            _ = try fc_dispatch.encodeGemv(dev, pcache, enc, sdn_spec);
        } else {
            var sh_cache: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(dev, pcache, enc, ms.sh_act, moe.shared_down, ms.sh_down, &sh_cache, ms.lin_sc_sh);
        }

        _ = try turbonax_nax_int8.swiglu_rot.encodeSwigluRot(dev, pcache.raw, enc, .{
            .y1 = ms.dec_y1,
            .act_rot = ms.dec_act,
        });
        enc.memoryBarrierBuffers();

        // Wave 5: routed HINT8 M=1 Stage 2 weighted sum + inline sigmoid(sg_logit) * sh_down!
        const h8_s2_spec: qwen4_model.dispatch.Hint8MoeDecodeS2WsumSharedSpec = .{
            .act_rot = ms.dec_act,
            .w_q = e8.dn_w,
            .w_s = e8.dn_s,
            .inds = ms.r_inds,
            .scores = ms.r_scores,
            .sh_down = ms.sh_down,
            .sg_logit = ms.r_sg,
            .y_out = br_out,
        };
        _ = try fc_dispatch.encodeHint8MoeDecodeS2WsumShared(dev, pcache, enc, h8_s2_spec);
        return;
    }

    // General one-row path for BF16 experts, which only a drafter or a BF16 pack has. The others have returned above.
    const experts = switch (moe.experts) {
        .bf16 => |e| e,
        else => return error.UnsupportedLinearLayout,
    };
    if (active_route != .oq4e) try guardSlowFallback(.moe_m1_generic, cfg, null, 1, active_route, @tagName(moe.experts));
    const ms = try allocMoeM1GenericScratch(scratch, cfg, sh_inter, stock_routing, moe_id_toks_host == null);
    const moe_id_toks = if (moe_id_toks_host) |mit|
        try viewAs(mit, &.{ta}, .uint32)
    else blk_mit: {
        const mit = ms.moe_id_toks_alloc.?;
        const id_s = mit.hostSlice(u32).?;
        for (0..@as(usize, @intCast(ta))) |ti| id_s[ti] = @intCast(ti);
        break :blk_mit mit;
    };

    var moe_cache: linear_dispatch.ActCache = .{};
    try encodeStockRouting(dev, pcache, enc, mixed, moe, ms.r_logits.?, ms.r_inds, ms.r_scores, ms.r_sg, topk, lin_sc_h);
    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_gate, ms.sh_g, &moe_cache, lin_sc_h);
    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_up, ms.sh_u, &moe_cache, lin_sc_h);
    enc.memoryBarrierBuffers();

    _ = try qwen4_model.dispatch.encodeMoeRouteSort(dev, pcache.raw, enc, .{
        .r_inds = ms.r_inds,
        .r_scores = ms.r_scores,
        .expert_offsets = ms.moe_offs,
        .token_indices = ms.moe_toks,
        .sorted_weights = ms.moe_rws,
        .m_tokens = 1,
        .topk = topk,
        .num_experts = num_e,
    });
    try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, ms.sh_g, ms.sh_u, ms.sh_act, .silu_mul);
    enc.memoryBarrierBuffers();

    var sh_cache: linear_dispatch.ActCache = .{};
    try linear_dispatch.encodeLinear(dev, pcache, enc, ms.sh_act, moe.shared_down, ms.sh_down, &sh_cache, ms.lin_sc_sh);

    const max_m_tiles: u32 = @max(num_e, 1);

    const w1_bf: turbonax_nax_bf16.moe_dispatch.MoeWeightSpec = .{ .dense_bf16_nt = .{ .weight = try flatten3dTo2d(experts.gu_w) } };
    const w2_bf: turbonax_nax_bf16.moe_dispatch.MoeWeightSpec = .{ .dense_bf16_nt = .{ .weight = try flatten3dTo2d(experts.dn_w) } };
    _ = try turbonax_nax_bf16.moe_dispatch.encodeMoe(dev, pcache.raw, enc, .{ .expert_offsets = ms.moe_offs, .token_indices = ms.moe_toks }, mixed, w1_bf, .grouped_bf16, ms.moe_y1, max_m_tiles);
    enc.memoryBarrierBuffers();
    if (weights.sigtab_bf16) |st| {
        _ = try turbonax_nax_bf16.sigtab_gates.encodeSwigluJoined(dev, pcache.raw, enc, .{ .both = ms.moe_y1, .sigtab = st, .y_out = ms.moe_mid });
    } else {
        try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, ms.moe_y1, ms.moe_g, @intCast(ta), 2, 0, 1, @intCast(i_moe));
        try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, ms.moe_y1, ms.moe_u, @intCast(ta), 2, 1, 1, @intCast(i_moe));
        enc.memoryBarrierBuffers();
        try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, ms.moe_g, ms.moe_u, ms.moe_mid, .silu_mul);
    }
    try qs_ops.ops.fillU32(dev, pcache.raw, enc, try viewAs(ms.y2_acc, &.{h}, .uint32), 0);
    try qs_ops.ops.fillU32(dev, pcache.raw, enc, try viewAs(ms.y2_hi, &.{h}, .uint32), 0);
    try qs_ops.ops.fillU32(dev, pcache.raw, enc, ms.y2_ovf, 0);
    try qs_ops.ops.fillU32(dev, pcache.raw, enc, ms.y2_rovf, 0);
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_bf16.moe_dispatch.encodeMoe(dev, pcache.raw, enc, .{ .expert_offsets = ms.moe_offs, .token_indices = moe_id_toks }, ms.moe_mid, w2_bf, .{ .det_i32_scatter = .{
        .scatter_indices = ms.moe_toks,
        .route_weights = ms.moe_rws,
        .y_hi = ms.y2_hi,
        .y_ovf = ms.y2_ovf,
        .y_row_ovf = ms.y2_rovf,
    } }, ms.y2_acc, max_m_tiles);
    enc.memoryBarrierBuffers();
    _ = try turbonax_nax_int8.moe_det_i32.encodeDetI32FinalizePlain(dev, pcache.raw, enc, .{
        .y_acc = ms.y2_acc,
        .y_hi = ms.y2_hi,
        .y_ovf = ms.y2_ovf,
        .y_row_ovf = ms.y2_rovf,
        .y_out = ms.y2_bf16,
    });
    try qs_ops.ops.sigmoid(dev, pcache.raw, enc, ms.r_sg, ms.sg_sig_bf16, .mlx);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.elemwiseBroadcast(dev, pcache.raw, enc, ms.sh_down, try viewAs(ms.sg_sig_bf16, &.{ 1, 1 }, .bfloat16), ms.sh_gated, .mul);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, ms.y2_bf16, ms.sh_gated, br_out, .add);
}

/// Scratch buffers for `encodeQ2LmHeadGreedyArgmax` (allocated in `drafter_dflash2.ScratchCursor`
/// or `drafter_mtp.ScratchCursor` — zero allocations inside open CommandBuffers).
pub const Q2LmHeadScratch = struct {
    /// `[m, k_dim]` float16, 16-byte aligned.
    x_rot_f16: qs.Tensor,
    /// Optional `[m, k_dim]` bfloat16, 16-byte aligned. When set (`#515` group Q2 LM head),
    /// `encodeQ2LmHeadGreedyArgmax*` rotates `x_bf16` directly to BF16 concurrently with Pass 1
    /// and feeds `x_rot_bf16` into Pass-2 rerank so rescored logits match the full BF16 HINT8/HINTv2
    /// LM head 0-ULP (no FP16-vs-BF16 input drift or double rounding). When `null`, Pass 2 reads
    /// `x_rot_f16` (preserving solo drafter behavior).
    x_rot_bf16: ?qs.Tensor = null,
    /// `[m, num_tgs, 4]` float32, 4-byte aligned.
    out_v: qs.Tensor,
    /// `[m, num_tgs, 4]` int32, 4-byte aligned.
    out_i: qs.Tensor,
    /// Optional `[m, num_tgs]` float32 for `k=32` LSE Pass 1/2 (`q2_rerank_blk_lse_bundle`).
    out_max: ?qs.Tensor = null,
    /// Optional `[m, num_tgs]` float32 for `k=32` LSE Pass 1/2 (`q2_rerank_blk_lse_bundle`).
    out_sum: ?qs.Tensor = null,
    /// Optional `[m]` float32 dummy logprobs sink for `k=32` LSE Pass 2 (`topk=1`).
    top_lps: ?qs.Tensor = null,
    /// `[>= 1, 64]` float32 — scratch for concurrent Stage-1 non-finite scan on `out_v`.
    part_val: qs.Tensor,
    /// `[>= 1, 64]` int32 — scratch for concurrent Stage-1 non-finite scan on `out_v`.
    part_idx: qs.Tensor,
};

var g_q2_rerank_k32_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=k16, 2=k32 (default)

/// Returns `true` when Q2 Pass-2 rerank should use exact Top-32 (`q2_rerank_blk_lse_bundle`,
/// matching plugin `q2Pass2GreedyK() == 32` code default; H4 env sets `16`). Set `MLX_SERVE_QWEN4_Q2_RERANK_K=16` for Top-16.
pub fn q2RerankK32Enabled() bool {
    const cached = g_q2_rerank_k32_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const use_k32 = if (std.c.getenv("MLX_SERVE_QWEN4_Q2_RERANK_K")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk !std.mem.eql(u8, val, "16");
    } else true;
    g_q2_rerank_k32_flag.store(if (use_k32) 2 else 1, .monotonic);
    return use_k32;
}

/// Shared zero-drain Q2-G64 LM-Head + HINT8 Rerank greedy argmax (`D2 + V1`):
/// Supports `m in 1..16`, `k_dim >= 256` (`k_dim % 256 == 0`), `numTgsForGemv(vocab) >= MIN_NUM_TGS`:
///   1. Single-pass H=256 FWHT rotation directly into `x_rot_f16` (`quant_hint8_rot_f16` at `K=2048`,
///      or `qwen4_int8_h256_rot_f16` for non-2048 `K`).
///   2. Pass 1 (`has_mask=false`, `need_lse=use_k32`):
///      - `m <= 3` and `k_dim <= 2048`: `encodeQ2GemvTop32WithPso` (`BM=1..3`, `BN=128`)
///      - `4 <= m <= 16` (or `k_dim > 2048`): `encodeQ2NaxSmallMWithPso` (`BN=64`)
///   3. Pass 2 (`topk=1`, Top-32 default matching plugin or Top-16 via `MLX_SERVE_QWEN4_Q2_RERANK_K=16`):
///      - `encodeQ2RerankBlkWithPso` -> exact HINT8-reranked greedy argmax IDs written directly to
///        `dst_top_ids [m]` `.int32` (must NOT alias inputs).
///      - Concurrently in the same wave (zero critical-path latency): scans `out_v` via
///        `qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1` into `nonfinite_flag`.
pub fn encodeQ2LmHeadGreedyArgmax(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_bf16: qs.Tensor,
    lm_head_in: anytype,
    q2: model_weights.LmHeadQ2,
    dst_top_ids: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
    sc: Q2LmHeadScratch,
) DataflowError!void {
    const want_k32 = q2RerankK32Enabled() and sc.out_max != null and sc.out_sum != null and sc.top_lps != null;
    return encodeQ2LmHeadGreedyArgmaxWithK(dev, pcache, enc, x_bf16, lm_head_in, q2, dst_top_ids, nonfinite_flag, sc, want_k32);
}

pub fn encodeQ2LmHeadGreedyArgmaxWithK(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_bf16: qs.Tensor,
    lm_head_in: anytype,
    q2: model_weights.LmHeadQ2,
    dst_top_ids: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
    sc: Q2LmHeadScratch,
    use_k32: bool,
) DataflowError!void {
    if (x_bf16.ndim != 2 or x_bf16.dtype != .bfloat16) return error.InvalidShape;
    const m_i32: i32 = x_bf16.shape[0];
    if (m_i32 < 1 or m_i32 > @as(i32, @intCast(step_kernels.Q2LmHeadPolicy.MAX_CHUNKED_BATCH_ROWS))) return error.InvalidShape;
    const m_u32: u32 = @intCast(m_i32);
    const k_u32: u32 = q2.k_dim;
    if (x_bf16.shape[1] != @as(i32, @intCast(k_u32)) or k_u32 < 256 or (k_u32 % 256) != 0) {
        return error.InvalidShape;
    }
    const need_lse = use_k32 and sc.out_max != null and sc.out_sum != null and sc.top_lps != null;
    // Single-owner Pass-1 cap from `step_kernels.Q2LmHeadPolicy.maxPass1Rows(.hint, need_lse)`
    // (`64`, routing `<= 8/12` to `Q2G64NaxSmallMCore` and `9/13..64` to `Q2G64WideNaxCore`).
    // For batches above 64 rows, split into `<= 64` chunks reusing `sc`.
    const max_chunk_m: u32 = step_kernels.Q2LmHeadPolicy.maxPass1Rows(.hint, need_lse);
    if (m_u32 <= max_chunk_m) {
        return encodeQ2LmHeadGreedyArgmaxSingleChunk(dev, pcache, enc, x_bf16, lm_head_in, q2, dst_top_ids, nonfinite_flag, sc, use_k32);
    }
    var row0: u32 = 0;
    while (row0 < m_u32) {
        if (row0 > 0) enc.memoryBarrierBuffers();
        const chunk_m: u32 = @min(max_chunk_m, m_u32 - row0);
        const x_chunk = try viewAs(
            try x_bf16.advanceBytes(@as(usize, row0) * @as(usize, k_u32) * 2),
            &.{ @intCast(chunk_m), @intCast(k_u32) },
            .bfloat16,
        );
        const ids_chunk = try viewAs(
            try dst_top_ids.advanceBytes(@as(usize, row0) * 4),
            &.{@intCast(chunk_m)},
            .int32,
        );
        try encodeQ2LmHeadGreedyArgmaxSingleChunk(dev, pcache, enc, x_chunk, lm_head_in, q2, ids_chunk, nonfinite_flag, sc, use_k32);
        row0 += chunk_m;
    }
}

fn encodeQ2LmHeadGreedyArgmaxSingleChunk(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_bf16: qs.Tensor,
    lm_head_in: anytype,
    q2: model_weights.LmHeadQ2,
    dst_top_ids: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
    sc: Q2LmHeadScratch,
    use_k32: bool,
) DataflowError!void {
    const lm_lin: model_weights.LinearTensor = if (@TypeOf(lm_head_in) == model_weights.LinearTensor)
        lm_head_in
    else
        .{ .hint8 = lm_head_in };
    const q2m = turbonax_nax_int8.q2_lm_head;
    if (x_bf16.ndim != 2 or x_bf16.dtype != .bfloat16) return error.InvalidShape;
    const m_i32: i32 = x_bf16.shape[0];
    const need_lse_chk = use_k32 and sc.out_max != null and sc.out_sum != null and sc.top_lps != null;
    if (m_i32 < 1 or m_i32 > @as(i32, @intCast(step_kernels.Q2LmHeadPolicy.maxPass1Rows(.hint, need_lse_chk)))) return error.InvalidShape;
    const m_u32: u32 = @intCast(m_i32);
    const k_u32: u32 = q2.k_dim;
    const vocab: u32 = q2.vocab;
    if (x_bf16.shape[1] != @as(i32, @intCast(k_u32)) or k_u32 < 256 or (k_u32 % 256) != 0) {
        return error.InvalidShape;
    }

    const x_rot_f16 = try viewAs(sc.x_rot_f16, &.{ m_i32, @intCast(k_u32) }, .float16);
    const q2_rot_spec: turbonax_quant.hint8_rot.Hint8RotSpec = .{
        .x = x_bf16,
        .x_rot = x_rot_f16,
    };
    _ = try fc_dispatch.encodeHint8Rot(dev, pcache, enc, q2_rot_spec);
    enc.memoryBarrierBuffers();

    const need_lse = use_k32 and sc.out_max != null and sc.out_sum != null and sc.top_lps != null;
    const kernel = step_kernels.Q2LmHeadPolicy.selectPass1Kernel(.hint, m_u32, k_u32, need_lse) orelse return error.InvalidShape;
    const bn: u32 = step_kernels.Q2LmHeadPolicy.bnForKernel(kernel);
    const num_tgs: u32 = q2m.numTgsForPass1Kernel(kernel, vocab);
    if (num_tgs < q2m.MIN_NUM_TGS) return error.InvalidShape;

    const out_v = try viewAs(sc.out_v, &.{ m_i32, @intCast(num_tgs), 4 }, .float32);
    const out_i = try viewAs(sc.out_i, &.{ m_i32, @intCast(num_tgs), 4 }, .int32);
    const out_max_opt: ?qs.Tensor = if (need_lse) try viewAs(sc.out_max.?, &.{ m_i32, @intCast(num_tgs) }, .float32) else null;
    const out_sum_opt: ?qs.Tensor = if (need_lse) try viewAs(sc.out_sum.?, &.{ m_i32, @intCast(num_tgs) }, .float32) else null;
    const top_lps_opt: ?qs.Tensor = if (need_lse) try viewAs(sc.top_lps.?, &.{m_i32}, .float32) else null;

    const p1_spec: q2m.Q2Pass1Spec = .{
        .m_rows = m_u32,
        .k_dim = k_u32,
        .n_tot = vocab,
        .vocab = vocab,
        .has_mask = q2.has_suppress_mask,
        .need_lse = need_lse,
    };
    const hook_name: []const u8 = switch (kernel) {
        .gemv_bm1 => if (need_lse) "q2_g64_gemv_top32_lse1+rerank_k32" else "q2_g64_gemv_top32_lse0+rerank_k16",
        .nax_smallm => if (need_lse) "q2_g64_nax_smallm_lse1+rerank_k32" else "q2_g64_nax_smallm_lse0+rerank_k16",
        .wide_nax => if (need_lse) "q2_g64_wide_nax_lse1+rerank_k32" else "q2_g64_wide_nax_lse0+rerank_k16",
        .wide_nax_m128_bn64 => if (need_lse) "q2_g64_wide_nax_m128_bn64_lse1+rerank_k32" else "q2_g64_wide_nax_m128_bn64_lse0+rerank_k16",
    };
    qwen4_model.kernel_hook.emit(.{ .kernel = hook_name, .stage = "lm_head", .m_rows = m_u32 });
    const p1_bundle = q2m.q2Pass1BundleFor(kernel, need_lse);
    const pso = try pcache.raw.getOrCompileBundle(dev, p1_bundle);
    try q2m.encodeQ2Pass1WithPso(enc, pso, p1_spec, x_rot_f16, q2.wq_q2, q2.ws_q2, q2.wb_q2, q2.suppress_mask, out_v, out_i, out_max_opt, out_sum_opt);
    // When BF16 Pass-2 rerank is requested (`#515`), rotate `x_bf16 -> x_rot_bf16` directly
    // (no FP16->BF16 double rounding) in the SAME concurrent wave as Pass 1 (disjoint buffers,
    // zero extra barrier and zero critical-path latency).
    const rerank_x: qs.Tensor = if (sc.x_rot_bf16) |x_rot_bf16_buf| blk: {
        const x_rot_bf16 = try viewAs(x_rot_bf16_buf, &.{ m_i32, @intCast(k_u32) }, .bfloat16);
        _ = try fc_dispatch.encodeHint8Rot(dev, pcache, enc, .{
            .x = x_bf16,
            .x_rot = x_rot_bf16,
        });
        break :blk x_rot_bf16;
    } else x_rot_f16;
    enc.memoryBarrierBuffers();

    // Pass 2: Top-32 (`lse`, default matching plugin) or Top-16 (`nolse_k16`) HINT8/HINTv2 rerank -> `dst_top_ids [m]`
    switch (lm_lin) {
        .hint8 => |lm_head_h8| {
            const rerank_spec: q2m.Q2RerankBlkSpec = .{
                .m_rows = m_u32,
                .k_dim = k_u32,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs,
                .topk = 1,
                .need_lse = need_lse,
            };
            if (need_lse) {
                try fc_dispatch.encodeQ2RerankBlkLse(
                    dev,
                    pcache,
                    enc,
                    rerank_spec,
                    rerank_x,
                    lm_head_h8.w_q,
                    lm_head_h8.w_s,
                    out_v,
                    out_i,
                    out_max_opt.?,
                    out_sum_opt.?,
                    dst_top_ids,
                    top_lps_opt.?,
                );
            } else {
                const bundle = try q2m.q2RerankBlkBundleFor(false, rerank_x.dtype);
                const rerank_pso = try pcache.raw.getOrCompileBundle(dev, bundle);
                try q2m.encodeQ2RerankBlkWithPso(
                    enc,
                    rerank_pso,
                    rerank_spec,
                    rerank_x,
                    lm_head_h8.w_q,
                    lm_head_h8.w_s,
                    out_v,
                    out_i,
                    out_max_opt,
                    out_sum_opt,
                    dst_top_ids,
                    top_lps_opt,
                );
            }
        },
        .hint_v2 => |hv2| {
            const pfmt = linear_dispatch.hintTrunkFormat(hv2.format) orelse return error.UnsupportedLinearLayout;
            const rerank_spec: q2m.Q2RerankBlkHintV2Spec = .{
                .format = pfmt,
                .m_rows = m_u32,
                .k_dim = k_u32,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs,
                .topk = 1,
                .need_lse = need_lse,
            };
            if (need_lse) {
                try fc_dispatch.encodeQ2RerankBlkHintV2Lse(
                    dev,
                    pcache,
                    enc,
                    rerank_spec,
                    rerank_x,
                    hv2.w_q,
                    hv2.w_m,
                    hv2.w_s,
                    out_v,
                    out_i,
                    out_max_opt.?,
                    out_sum_opt.?,
                    dst_top_ids,
                    top_lps_opt.?,
                );
            } else {
                const bundle = try q2m.q2RerankBlkHintV2BundleFor(pfmt, false, rerank_x.dtype);
                const rerank_pso = try pcache.raw.getOrCompileBundle(dev, bundle);
                try q2m.encodeQ2RerankBlkHintV2WithPso(
                    enc,
                    rerank_pso,
                    rerank_spec,
                    rerank_x,
                    hv2.w_q,
                    hv2.w_m,
                    hv2.w_s,
                    out_v,
                    out_i,
                    out_max_opt,
                    out_sum_opt,
                    dst_top_ids,
                    top_lps_opt,
                );
            }
        },
        else => return error.UnsupportedLinearLayout,
    }

    // Concurrently in the same wave (zero critical-path latency): scan `out_v` for NaN/Inf.
    if (nonfinite_flag) |nf| {
        const ov_mask_opt: ?qs.Tensor = if (q2.has_suppress_mask)
            (if (bn == 128) q2.out_v_mask_gemv else q2.out_v_mask_nax)
        else
            null;
        if (ov_mask_opt) |ov_mask| {
            const per_row: i32 = @intCast(@as(u64, num_tgs) * 4);
            if (sc.part_val.elemCount() >= @as(u64, m_u32) * 64 and sc.part_idx.elemCount() >= @as(u64, m_u32) * 64) {
                const out_v_2d = try viewAs(out_v, &.{ m_i32, per_row }, .float32);
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                    .logits = out_v_2d,
                    .part_val = sc.part_val,
                    .part_idx = sc.part_idx,
                    .nonfinite_flag = nf,
                    .suppress_mask = ov_mask,
                });
            } else {
                const row_stride_b: usize = @as(usize, num_tgs) * 4 * 4;
                for (0..m_u32) |r| {
                    if (r > 0) enc.memoryBarrierBuffers();
                    const row_v = try viewAs(try out_v.advanceBytes(r * row_stride_b), &.{ 1, per_row }, .float32);
                    _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                        .logits = row_v,
                        .part_val = sc.part_val,
                        .part_idx = sc.part_idx,
                        .nonfinite_flag = nf,
                        .suppress_mask = ov_mask,
                    });
                }
            }
        } else {
            const rem = vocab % bn;
            if (rem == 0 or rem >= 4) {
                const flat_elems: i32 = @intCast(@as(u64, m_u32) * @as(u64, num_tgs) * 4);
                const out_v_flat = try viewAs(out_v, &.{ 1, flat_elems }, .float32);
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                    .logits = out_v_flat,
                    .part_val = sc.part_val,
                    .part_idx = sc.part_idx,
                    .nonfinite_flag = nf,
                });
            } else {
                // Skip the `4 - rem` sentinel `-Inf` padding slots in the tail TG of each row.
                const valid_per_row: i32 = @intCast((@as(u64, num_tgs) - 1) * 4 + rem);
                const row_stride_b: usize = @as(usize, num_tgs) * 4 * 4;
                for (0..m_u32) |r| {
                    if (r > 0) enc.memoryBarrierBuffers();
                    const row_v = try viewAs(try out_v.advanceBytes(r * row_stride_b), &.{ 1, valid_per_row }, .float32);
                    _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                        .logits = row_v,
                        .part_val = sc.part_val,
                        .part_idx = sc.part_idx,
                        .nonfinite_flag = nf,
                    });
                }
            }
        }
    }
}

/// Shared zero-drain oQ4e Q2-G64 LM-Head Coarse Shortlist + Exact Q6-G64 Top-32 Rescore
/// greedy argmax (`quicksilver-ai/qwen4#144`):
///   1. Casts unrotated `x_bf16 [m, k_dim]` -> `x_f16 [m, k_dim]` (reusing `sc.x_rot_f16`).
///   2. Pass 1 (`need_lse=false`):
///      - `m <= 3` and `k_dim <= 2048`: `encodeQ2GemvTop32WithPso` (`BM=1..3`, `BN=128`)
///      - `4 <= m <= 12` (or `k_dim > 2048`): `encodeQ2NaxSmallMWithPso` (`BN=64`)
///   3. Pass 2: `qwen4_model.dispatch.encodeQ2Top32RerankQ6G64` selects global Top-32 from
///      `(out_v, out_i)`, evaluates all 32 candidates with exact 32-lane affine Q6-G64
///      (`0-ULP` identical to `RowExactAffineQmvCore` Q6-G64 + BF16 rounding), and writes the
///      exact greedy argmax vocab ID into `dst_top_ids [m]`.
///   4. Concurrently scans Pass-1 `out_v` via `encodeArgmaxFiniteF32Stage1` into `nonfinite_flag`.
///
pub const OQ4E_Q2_LM_HEAD_MAX_M: u32 = step_kernels.Q2LmHeadPolicy.maxPass1Rows(.oq4e, false);
pub const OQ4E_Q2_LM_HEAD_BATCH_MAX_M: u32 = step_kernels.Q2LmHeadPolicy.MAX_CHUNKED_BATCH_ROWS;

/// NOTE: Used on the speculative draft proposal path and batched greedy decode (`1..16` rows,
/// chunked at `<= OQ4E_Q2_LM_HEAD_MAX_M` = 12 for `13..16`). Verification always runs exact
/// full-vocab `encodeOq4eLmHeadDecode`, so greedy output is 100% lossless.
pub fn encodeOq4eQ2LmHeadGreedyArgmax(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_bf16: qs.Tensor,
    lm_head_af: @FieldType(model_weights.LinearTensor, "affine"),
    q2: model_weights.LmHeadQ2,
    dst_top_ids: qs.Tensor,
    nonfinite_flag: qs.Tensor,
    sc: Q2LmHeadScratch,
) DataflowError!void {
    if (x_bf16.ndim != 2 or x_bf16.dtype != .bfloat16) return error.InvalidShape;
    const m_i32: i32 = x_bf16.shape[0];
    if (m_i32 < 1 or m_i32 > @as(i32, @intCast(OQ4E_Q2_LM_HEAD_BATCH_MAX_M))) return error.InvalidShape;
    const m_u32: u32 = @intCast(m_i32);
    if (m_u32 <= OQ4E_Q2_LM_HEAD_MAX_M) {
        return encodeOq4eQ2LmHeadGreedyArgmaxChunk(dev, pcache, enc, x_bf16, lm_head_af, q2, dst_top_ids, nonfinite_flag, sc);
    }
    const k_u32: u32 = q2.k_dim;
    const x_row_bytes: usize = @as(usize, k_u32) * @sizeOf(u16);
    var row: u32 = 0;
    while (row < m_u32) {
        if (row > 0) enc.memoryBarrierBuffers();
        const chunk: u32 = @min(OQ4E_Q2_LM_HEAD_MAX_M, m_u32 - row);
        const x_sub = try viewAs(try x_bf16.advanceBytes(@as(usize, row) * x_row_bytes), &.{ @intCast(chunk), @intCast(k_u32) }, .bfloat16);
        const ids_sub = try viewAs(try dst_top_ids.advanceBytes(@as(usize, row) * @sizeOf(i32)), &.{@intCast(chunk)}, .int32);
        try encodeOq4eQ2LmHeadGreedyArgmaxChunk(dev, pcache, enc, x_sub, lm_head_af, q2, ids_sub, nonfinite_flag, sc);
        row += chunk;
    }
}

fn encodeOq4eQ2LmHeadGreedyArgmaxChunk(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_bf16: qs.Tensor,
    lm_head_af: @FieldType(model_weights.LinearTensor, "affine"),
    q2: model_weights.LmHeadQ2,
    dst_top_ids: qs.Tensor,
    nonfinite_flag: qs.Tensor,
    sc: Q2LmHeadScratch,
) DataflowError!void {
    const q2m = turbonax_nax_int8.q2_lm_head;
    if (x_bf16.ndim != 2 or x_bf16.dtype != .bfloat16) return error.InvalidShape;
    if (lm_head_af.bits != 6 or lm_head_af.group_size != 64) return error.InvalidShape;
    const m_i32: i32 = x_bf16.shape[0];
    if (m_i32 < 1 or m_i32 > @as(i32, @intCast(OQ4E_Q2_LM_HEAD_MAX_M))) return error.InvalidShape;
    const m_u32: u32 = @intCast(m_i32);
    const k_u32: u32 = q2.k_dim;
    const vocab: u32 = q2.vocab;
    if (x_bf16.shape[1] != @as(i32, @intCast(k_u32)) or k_u32 < 256 or (k_u32 % 256) != 0) {
        return error.InvalidShape;
    }

    const x_f16 = try viewAs(sc.x_rot_f16, &.{ m_i32, @intCast(k_u32) }, .float16);
    _ = try qwen4_model.dispatch.encodeCastBf16ToF16(dev, pcache.raw, enc, .{
        .x_bf16 = x_bf16,
        .x_f16 = x_f16,
    });
    enc.memoryBarrierBuffers();

    const kernel = step_kernels.Q2LmHeadPolicy.selectPass1Kernel(.oq4e, m_u32, k_u32, false) orelse return error.InvalidShape;
    const bn: u32 = step_kernels.Q2LmHeadPolicy.bnForKernel(kernel);
    const num_tgs: u32 = q2m.numTgsForPass1Kernel(kernel, vocab);
    if (num_tgs < q2m.MIN_NUM_TGS) return error.InvalidShape;

    const out_v = try viewAs(sc.out_v, &.{ m_i32, @intCast(num_tgs), 4 }, .float32);
    const out_i = try viewAs(sc.out_i, &.{ m_i32, @intCast(num_tgs), 4 }, .int32);
    const p1_spec: q2m.Q2Pass1Spec = .{
        .m_rows = m_u32,
        .k_dim = k_u32,
        .n_tot = vocab,
        .vocab = vocab,
        .has_mask = q2.has_suppress_mask,
        .need_lse = false,
    };
    const hook_name: []const u8 = switch (kernel) {
        .gemv_bm1 => "q2_g64_gemv_top32_lse0+rerank_q6_g64",
        .nax_smallm => "q2_g64_nax_smallm_lse0+rerank_q6_g64",
        .wide_nax => "q2_g64_wide_nax_lse0+rerank_q6_g64",
        .wide_nax_m128_bn64 => "q2_g64_wide_nax_m128_bn64_lse0+rerank_q6_g64",
    };
    qwen4_model.kernel_hook.emit(.{ .kernel = hook_name, .stage = "lm_head", .m_rows = m_u32 });
    const p1_bundle = q2m.q2Pass1BundleFor(kernel, false);
    const pso = try pcache.raw.getOrCompileBundle(dev, p1_bundle);
    try q2m.encodeQ2Pass1WithPso(enc, pso, p1_spec, x_f16, q2.wq_q2, q2.ws_q2, q2.wb_q2, q2.suppress_mask, out_v, out_i, null, null);
    enc.memoryBarrierBuffers();

    // Pass 2: exact Q6-G64 Top-32 rescore -> `dst_top_ids [m]` + rescored non-finite guard.
    _ = try qwen4_model.dispatch.encodeQ2Top32RerankQ6G64(dev, pcache.raw, enc, .{
        .x_bf16 = x_bf16,
        .w_q = lm_head_af.w_q,
        .scales = lm_head_af.scales,
        .biases = lm_head_af.biases,
        .out_v = out_v,
        .out_i = out_i,
        .top_ids = dst_top_ids,
        .nonfinite_flag = nonfinite_flag,
    });

    // Concurrently in the same wave: scan Pass-1 `out_v` for NaN/Inf.
    const ov_mask_opt: ?qs.Tensor = if (q2.has_suppress_mask)
        (if (bn == 128) q2.out_v_mask_gemv else q2.out_v_mask_nax)
    else
        null;
    if (ov_mask_opt) |ov_mask| {
        const per_row: i32 = @intCast(@as(u64, num_tgs) * 4);
        if (sc.part_val.elemCount() >= @as(u64, m_u32) * 64 and sc.part_idx.elemCount() >= @as(u64, m_u32) * 64) {
            const out_v_2d = try viewAs(out_v, &.{ m_i32, per_row }, .float32);
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                .logits = out_v_2d,
                .part_val = sc.part_val,
                .part_idx = sc.part_idx,
                .nonfinite_flag = nonfinite_flag,
                .suppress_mask = ov_mask,
            });
        } else {
            const row_stride_b: usize = @as(usize, num_tgs) * 4 * 4;
            for (0..m_u32) |r| {
                if (r > 0) enc.memoryBarrierBuffers();
                const row_v = try viewAs(try out_v.advanceBytes(r * row_stride_b), &.{ 1, per_row }, .float32);
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                    .logits = row_v,
                    .part_val = sc.part_val,
                    .part_idx = sc.part_idx,
                    .nonfinite_flag = nonfinite_flag,
                    .suppress_mask = ov_mask,
                });
            }
        }
    } else {
        const rem = vocab % bn;
        if (rem == 0 or rem >= 4) {
            const flat_elems: i32 = @intCast(@as(u64, m_u32) * @as(u64, num_tgs) * 4);
            const out_v_flat = try viewAs(out_v, &.{ 1, flat_elems }, .float32);
            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                .logits = out_v_flat,
                .part_val = sc.part_val,
                .part_idx = sc.part_idx,
                .nonfinite_flag = nonfinite_flag,
            });
        } else {
            const valid_per_row: i32 = @intCast((@as(u64, num_tgs) - 1) * 4 + rem);
            const row_stride_b: usize = @as(usize, num_tgs) * 4 * 4;
            for (0..m_u32) |r| {
                if (r > 0) enc.memoryBarrierBuffers();
                const row_v = try viewAs(try out_v.advanceBytes(r * row_stride_b), &.{ 1, valid_per_row }, .float32);
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                    .logits = row_v,
                    .part_val = sc.part_val,
                    .part_idx = sc.part_idx,
                    .nonfinite_flag = nonfinite_flag,
                });
            }
        }
    }
}

/// Optional barrier-free overlap callbacks invoked inside `encodeQ2LmHeadTopKWithOverlap` so
/// independent dispatches (e.g. DFlash2 `hidden_projection`, deferred `QSA` pool+tail, and
/// `GDN` replay waves) share the ~210 us Pass-1 Q2 LM-head and ~29 us 7-TG Pass-2 rerank waves
/// without adding a single barrier or changing any kernel text.
pub const Q2TopKOverlapHooks = struct {
    ctx: ?*anyopaque = null,
    /// Emitted AFTER `quant_hint8_rot_f16` + barrier, BEFORE `q2_g64_nax_smallm_lse1` (zero barrier
    /// between hook launches and Pass-1 Q2 LM-head; tiny launches go first).
    before_pass1: ?*const fn (ctx: *anyopaque, enc: *qs.Encoder) DataflowError!void = null,
    /// Emitted AFTER Pass-2 `q2_top32_rerank_blk_lse` + `argmax_finite_f32_stage1` (still inside
    /// Wave 2 before the caller's barrier ahead of `edges_probs`).
    during_pass2: ?*const fn (ctx: *anyopaque, enc: *qs.Encoder) DataflowError!void = null,
};

/// Shared zero-drain Q2-G64 LM-Head + Exact HINT8 Top-K (`top_k in 1..32`, `need_lse=true`)
/// returning exact top-K token IDs (`dst_top_ids [m, top_k] i32`) and exact logprobs
/// (`dst_top_lps [m, top_k] f32`) for DFlash2 `candidate_selector`.
pub fn encodeQ2LmHeadTopK(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_bf16: qs.Tensor,
    lm_head_in: anytype,
    q2: model_weights.LmHeadQ2,
    top_k: u32,
    dst_top_ids: qs.Tensor,
    dst_top_lps: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
    sc: Q2LmHeadScratch,
) DataflowError!void {
    return encodeQ2LmHeadTopKWithOverlap(
        dev,
        pcache,
        enc,
        x_bf16,
        lm_head_in,
        q2,
        top_k,
        dst_top_ids,
        dst_top_lps,
        nonfinite_flag,
        sc,
        .{},
    );
}

pub fn encodeQ2LmHeadTopKWithOverlap(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_bf16: qs.Tensor,
    lm_head_in: anytype,
    q2: model_weights.LmHeadQ2,
    top_k: u32,
    dst_top_ids: qs.Tensor,
    dst_top_lps: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
    sc: Q2LmHeadScratch,
    hooks: Q2TopKOverlapHooks,
) DataflowError!void {
    const lm_lin: model_weights.LinearTensor = if (@TypeOf(lm_head_in) == model_weights.LinearTensor)
        lm_head_in
    else
        .{ .hint8 = lm_head_in };
    const q2m = turbonax_nax_int8.q2_lm_head;
    if (x_bf16.ndim != 2 or x_bf16.dtype != .bfloat16) return error.InvalidShape;
    const m_i32: i32 = x_bf16.shape[0];
    if (m_i32 < 1 or m_i32 > @as(i32, @intCast(step_kernels.Q2LmHeadPolicy.maxPass1Rows(.hint, true))) or top_k == 0 or top_k > 32) return error.InvalidShape;
    const m_u32: u32 = @intCast(m_i32);
    const k_u32: u32 = q2.k_dim;
    const vocab: u32 = q2.vocab;
    if (x_bf16.shape[1] != @as(i32, @intCast(k_u32)) or k_u32 < 256 or (k_u32 % 256) != 0) {
        return error.InvalidShape;
    }

    const x_rot_f16 = try viewAs(sc.x_rot_f16, &.{ m_i32, @intCast(k_u32) }, .float16);
    const q2_tk_rot_spec: turbonax_quant.hint8_rot.Hint8RotSpec = .{
        .x = x_bf16,
        .x_rot = x_rot_f16,
    };
    _ = try fc_dispatch.encodeHint8Rot(dev, pcache, enc, q2_tk_rot_spec);
    enc.memoryBarrierBuffers();
    if (hooks.before_pass1) |f| try f(hooks.ctx.?, enc);

    const kernel = step_kernels.Q2LmHeadPolicy.selectPass1Kernel(.hint, m_u32, k_u32, true) orelse return error.InvalidShape;
    const bn: u32 = step_kernels.Q2LmHeadPolicy.bnForKernel(kernel);
    const num_tgs: u32 = q2m.numTgsForPass1Kernel(kernel, vocab);
    if (num_tgs < q2m.MIN_NUM_TGS) return error.InvalidShape;

    const out_v = try viewAs(sc.out_v, &.{ m_i32, @intCast(num_tgs), 4 }, .float32);
    const out_i = try viewAs(sc.out_i, &.{ m_i32, @intCast(num_tgs), 4 }, .int32);
    const out_max = try viewAs(sc.out_max orelse return error.InvalidShape, &.{ m_i32, @intCast(num_tgs) }, .float32);
    const out_sum = try viewAs(sc.out_sum orelse return error.InvalidShape, &.{ m_i32, @intCast(num_tgs) }, .float32);

    const p1_spec: q2m.Q2Pass1Spec = .{
        .m_rows = m_u32,
        .k_dim = k_u32,
        .n_tot = vocab,
        .vocab = vocab,
        .has_mask = q2.has_suppress_mask,
        .need_lse = true,
    };
    const hook_name: []const u8 = switch (kernel) {
        .gemv_bm1 => "q2_g64_gemv_top32_lse1+rerank_topk",
        .nax_smallm => "q2_g64_nax_smallm_lse1+rerank_topk",
        .wide_nax => "q2_g64_wide_nax_lse1+rerank_topk",
        .wide_nax_m128_bn64 => "q2_g64_wide_nax_m128_bn64_lse1+rerank_topk",
    };
    qwen4_model.kernel_hook.emit(.{ .kernel = hook_name, .stage = "lm_head", .m_rows = m_u32 });
    const p1_bundle = q2m.q2Pass1BundleFor(kernel, true);
    const pso = try pcache.raw.getOrCompileBundle(dev, p1_bundle);
    try q2m.encodeQ2Pass1WithPso(enc, pso, p1_spec, x_rot_f16, q2.wq_q2, q2.ws_q2, q2.wb_q2, q2.suppress_mask, out_v, out_i, out_max, out_sum);
    enc.memoryBarrierBuffers();

    switch (lm_lin) {
        .hint8 => |lm_head_h8| {
            const rerank_tk_spec: q2m.Q2RerankBlkSpec = .{
                .m_rows = m_u32,
                .k_dim = k_u32,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs,
                .topk = top_k,
                .need_lse = true,
            };
            try fc_dispatch.encodeQ2RerankBlkLse(
                dev,
                pcache,
                enc,
                rerank_tk_spec,
                x_rot_f16,
                lm_head_h8.w_q,
                lm_head_h8.w_s,
                out_v,
                out_i,
                out_max,
                out_sum,
                dst_top_ids,
                dst_top_lps,
            );
        },
        .hint_v2 => |hv2| {
            const pfmt = linear_dispatch.hintTrunkFormat(hv2.format) orelse return error.UnsupportedLinearLayout;
            const rerank_tk_spec: q2m.Q2RerankBlkHintV2Spec = .{
                .format = pfmt,
                .m_rows = m_u32,
                .k_dim = k_u32,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs,
                .topk = top_k,
                .need_lse = true,
            };
            try fc_dispatch.encodeQ2RerankBlkHintV2Lse(
                dev,
                pcache,
                enc,
                rerank_tk_spec,
                x_rot_f16,
                hv2.w_q,
                hv2.w_m,
                hv2.w_s,
                out_v,
                out_i,
                out_max,
                out_sum,
                dst_top_ids,
                dst_top_lps,
            );
        },
        else => return error.UnsupportedLinearLayout,
    }
    if (hooks.during_pass2) |f| try f(hooks.ctx.?, enc);

    if (nonfinite_flag) |nf| {
        const ov_mask_opt: ?qs.Tensor = if (q2.has_suppress_mask)
            (if (bn == 128) q2.out_v_mask_gemv else q2.out_v_mask_nax)
        else
            null;
        if (ov_mask_opt) |ov_mask| {
            const per_row: i32 = @intCast(@as(u64, num_tgs) * 4);
            if (sc.part_val.elemCount() >= @as(u64, m_u32) * 64 and sc.part_idx.elemCount() >= @as(u64, m_u32) * 64) {
                const out_v_2d = try viewAs(out_v, &.{ m_i32, per_row }, .float32);
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                    .logits = out_v_2d,
                    .part_val = sc.part_val,
                    .part_idx = sc.part_idx,
                    .nonfinite_flag = nf,
                    .suppress_mask = ov_mask,
                });
            } else {
                const row_stride_b: usize = @as(usize, num_tgs) * 4 * 4;
                for (0..m_u32) |r| {
                    if (r > 0) enc.memoryBarrierBuffers();
                    const row_v = try viewAs(try out_v.advanceBytes(r * row_stride_b), &.{ 1, per_row }, .float32);
                    _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                        .logits = row_v,
                        .part_val = sc.part_val,
                        .part_idx = sc.part_idx,
                        .nonfinite_flag = nf,
                        .suppress_mask = ov_mask,
                    });
                }
            }
        } else {
            const rem = vocab % bn;
            if (rem == 0 or rem >= 4) {
                const flat_elems: i32 = @intCast(@as(u64, m_u32) * @as(u64, num_tgs) * 4);
                const out_v_flat = try viewAs(out_v, &.{ 1, flat_elems }, .float32);
                _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                    .logits = out_v_flat,
                    .part_val = sc.part_val,
                    .part_idx = sc.part_idx,
                    .nonfinite_flag = nf,
                });
            } else {
                const valid_per_row: i32 = @intCast((@as(u64, num_tgs) - 1) * 4 + rem);
                const row_stride_b: usize = @as(usize, num_tgs) * 4 * 4;
                for (0..m_u32) |r| {
                    if (r > 0) enc.memoryBarrierBuffers();
                    const row_v = try viewAs(try out_v.advanceBytes(r * row_stride_b), &.{ 1, valid_per_row }, .float32);
                    _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32Stage1(dev, pcache.raw, enc, .{
                        .logits = row_v,
                        .part_val = sc.part_val,
                        .part_idx = sc.part_idx,
                        .nonfinite_flag = nf,
                    });
                }
            }
        }
    }
}

/// Encodes the served HINT8 direct-F32 LM head (`lm_rows > 1`) rounded into `logits_bf16`
/// (`f32 -> bf16`) for GPU-only `.bf16_only` consumers (`encodeArgmaxFiniteBf16` /
/// `encodeTopKFiniteBf16`), skipping the redundant `bf16 -> f32` cast and barrier.
pub fn encodeHint8LmHeadDirectF32ToBf16(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    lm_head: model_weights.LinearTensor,
    scratch_logits_f32: qs.Tensor,
    logits_bf16: qs.Tensor,
    act_cache: *linear_dispatch.ActCache,
    lin_ctx: linear_dispatch.LinearScratch,
) DataflowError!void {
    try linear_dispatch.encodeLinear(dev, pcache, enc, x, lm_head, scratch_logits_f32, act_cache, lin_ctx);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.cast(dev, pcache.raw, enc, scratch_logits_f32, logits_bf16);
}

/// Encodes the served HINT8 direct-F32 LM head (`lm_rows > 1`) with BF16 logit rounding
/// (`f32 -> bf16 -> f32`) so `M >= 2` matches `M = 1` plain decode (`bf16 -> f32`) bit-for-bit
/// under one rounding rule across all row counts (`#84`).
pub fn encodeHint8LmHeadDirectF32Rounded(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    lm_head: model_weights.LinearTensor,
    dst_logits: qs.Tensor,
    logits_bf16: qs.Tensor,
    act_cache: *linear_dispatch.ActCache,
    lin_ctx: linear_dispatch.LinearScratch,
) DataflowError!void {
    try encodeHint8LmHeadDirectF32ToBf16(dev, pcache, enc, x, lm_head, dst_logits, logits_bf16, act_cache, lin_ctx);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.cast(dev, pcache.raw, enc, logits_bf16, dst_logits);
}

/// Optional GPU-resident token IDs input for 1-CB chained speculative draft -> verify
/// (`encodeForwardStepIntoEncoder` with zero CPU-side token readback between draft and verify).
pub const DeviceVerifyInput = struct {
    /// `[m] i32` device token IDs already populated on GPU in the same CB (`draft_ids_gpu[0..m]`).
    ids_i32: qs.Tensor,
    /// Optional `[1, ngram_sz - 1] u32` host-staged prior tokens for `encodePleGatherDevice`.
    ple_prev_hist: ?qs.Tensor = null,
};

/// Pre-allocated and host-staged forward step scratch ready for zero-CPU-write encoding into
/// any open `qs.Encoder` (both standalone `executeForwardStep` and 1-CB chained draft->verify).
pub const PreparedForwardStep = struct {
    m_u32: u32,
    gdn_hv: u32,
    gdn_hk: u32,
    gdn_dk: u32,
    gdn_conv_k: u32,
    sh_inter: i32,
    ple_k_size_u32: u32,
    has_ple_layer: bool,
    qsa_nb: i32,
    plan: forward_plan.StepExecutionPlan,
    sc: StepScratchTensors,
    active_ple_bind: ?gpu_step.PleStepBinding,
    ple_prev_updated: bool,
    ple_next_prev_toks: [8]u32,
    ple_zero_state_hoisted: ?qs.Tensor,
    device_ids_opt: ?DeviceVerifyInput,
    /// Optional host-staged branching-tree verify metadata (all buffers allocated BEFORE
    /// `StepScope.begin`, zero CPU writes inside an open Metal CommandBuffer).
    verify_tree: ?spec_tree.SpecTree = null,
    is_branching_tree: bool = false,
    tree_rope_depth_angles: ?qs.Tensor = null,
    tree_rope_depths: ?qs.Tensor = null,
    tree_rope_n_depths: u32 = 0,
    tree_gdn_parents: ?qs.Tensor = null,
    tree_ple_taps: ?qs.Tensor = null,
    tree_qsa_ancb: ?qs.Tensor = null,
    tree_qsa_gids: ?qs.Tensor = null,
    tree_qsa_vflags: ?qs.Tensor = null,
    tree_qsa_tail_len: u32 = 0,
    tree_qsa_n_new: u32 = 0,
    hint4l_thresholds: Hint4lThresholds = .{},
};

/// Selects which logit output buffer `encodeForwardStepIntoEncoder` / `encodeFinalLmHead` writes.
/// - `.none`: skip Section 7 LM head (`emit_logits == false`).
/// - `.bf16_only`: write exact BF16 logits into `prep.sc.logits_bf16` (exposed as `meta.logits_bf16`)
///   for GPU-only consumers (`encodeArgmaxFiniteBf16` / `encodeTopKFiniteBf16`), eliminating
///   redundant `bf16 -> f32` full-vocab casts with 0-ULP bit-exact parity.
/// - `.f32_host`: write BF16-rounded FP32 logits into `slot_state.logits_f32` for host consumers.
pub const LmHeadOutputMode = enum {
    none,
    bf16_only,
    f32_host,
};

/// Single-owner LM-head output-mode selector (`emit_logits == true`).
/// Keeps `main`'s FP32 path (`RowExactStoreF32` + `encodeTopKFiniteF32`) for oQ4e affine Q6-G64
/// multi-row sampled TopK (`lm_rows >= 2`, `topk_k > 1`), while keeping `M = 1` Q6 TopK, all
/// argmax / `k_req == 1` paths, and all HINT8 paths on direct `.bf16_only`.
pub fn selectLmHeadOutputMode(
    lm_head: model_weights.LinearTensor,
    lm_rows: u32,
    need_host_f32: bool,
    topk_k_opt: ?u32,
) LmHeadOutputMode {
    if (need_host_f32) return .f32_host;
    if (model_weights.isAffineQ6G64(lm_head) and lm_rows >= 2) {
        if (topk_k_opt) |k_req| {
            if (k_req > 1) return .f32_host;
        }
    }
    return .bf16_only;
}

/// Enforces that `selectLmHeadOutputMode` chooses `.bf16_only` for callers whose downstream
/// consumer (`encodeArgmaxFiniteBf16` / `encodeTopKFiniteBf16`) reads only BF16 logits.
/// Fails closed with `error.UnsupportedLmHeadOutputMode` if the selector returns any other mode.
pub fn requireBf16LmHeadOutputMode(
    lm_head: model_weights.LinearTensor,
    lm_rows: u32,
    topk_k_opt: ?u32,
) error{UnsupportedLmHeadOutputMode}!LmHeadOutputMode {
    const mode = selectLmHeadOutputMode(lm_head, lm_rows, false, topk_k_opt);
    if (mode != .bf16_only) return error.UnsupportedLmHeadOutputMode;
    return mode;
}

/// Metadata returned by `encodeForwardStepIntoEncoder` so callers (`executeForwardStep` or
/// `MetalExecutor.runGreedySpeculativeRound`) can finalize slot/capture state after `commitAndWait`.
pub const EncodedForwardMeta = struct {
    is_readonly_verify: bool = false,
    vc_gdn_full_accept: bool = false,
    vc_gdn_replay_valid: bool = false,
    gdn_wrote_alt: [SlotDataflowState.MAX_GDN_LAYERS]bool = @splat(false),
    gdn_idx: usize = 0,
    ple_conv_updated: bool = false,
    ple_conv_wrote_alt: bool = false,
    ple_prev_updated: bool = false,
    ple_next_prev_toks: [8]u32 = @splat(0),
    pending_qsa_nb: [128]u32 = @splat(0),
    pending_qsa_rem: [128]u32 = @splat(0),
    pending_qsa_q_len: [128]u32 = @splat(0),
    full_idx: usize = 0,
    lm_rows: i32 = 0,
    /// Exact BF16 logits `[lm_rows, vocab]` from `prep.sc.logits_bf16` when `lm_mode == .bf16_only`.
    logits_bf16: ?qs.Tensor = null,
    prof_split_active: bool = false,
    prof_trunk_gpu_ms: f64 = 0.0,
    prof_lm_gpu_ms: f64 = 0.0,
    prof_lm_direct_f32: bool = false,
    post_h_cur: qs.Tensor = undefined,
    post_h_nxt: qs.Tensor = undefined,
    post_br_out: qs.Tensor = undefined,
    post_inj_cur: qs.Tensor = undefined,
    post_deferred_write: bool = false,
    pending_mtp_cursor: ?spec_decode.MtpCursorState = null,
    mtp_chained_used: u64 = 0,

    pub fn markGdnWroteAlt(self: *EncodedForwardMeta, gdn_layer_idx: usize) void {
        forward_dataflow_markGdnWroteAlt(&self.gdn_wrote_alt, gdn_layer_idx);
    }

    pub fn gdnWroteAltSlice(self: *const EncodedForwardMeta) []const bool {
        return self.gdn_wrote_alt[0..@min(self.gdn_idx, self.gdn_wrote_alt.len)];
    }
};

const forward_dataflow_markGdnWroteAlt = markGdnWroteAlt;

/// Allocates `StepScratchPlan` tensors at the current `scratch.offset` (WITHOUT resetting
/// `scratch`) and stages all CPU-initialized `PHASE_PERSISTENT` buffers BEFORE opening a
/// Metal CommandBuffer. Safe for both standalone `executeForwardStep` (after `scratch.reset()`)
/// and 1-CB chained `runGreedySpeculativeRound` (after tiny host-staging buffers at offset 0).
pub fn prepareForwardStep(
    dev: qs.Device,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens_opt: ?[]const u32,
    device_ids_opt: ?DeviceVerifyInput,
    slot_state: *const SlotDataflowState,
    emit_logits: bool,
    ple_opt: ?gpu_step.PleStepBinding,
    ple_ngram: ?*const ple_hash.NgramHash,
) DataflowError!PreparedForwardStep {
    return prepareForwardStepTree(
        dev,
        scratch,
        weights,
        cfg,
        active_route,
        regime,
        tokens_opt,
        device_ids_opt,
        null,
        slot_state,
        emit_logits,
        ple_opt,
        ple_ngram,
    );
}

/// Verified pre-gathered BF16 PLE rows from an overlapped lookahead prefetch (`#53`).
/// Carries the exact `prev_ctx` and `tokens` used during prefetch so `prepareForwardStepTreeWithCachedPle`
/// fails closed (`error.PlePrefetchMismatch`) if live slot history or tokens ever diverge.
pub const PreGatheredPle = struct {
    bf16: []const u16,
    prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32,
    tokens: []const u32,
};

/// Host-side cached PLE gather input for `PleMode.cached` (`#53`).
pub const PleCachedStepInput = struct {
    ple_disk: *ple_storage.PleDiskTable,
    /// Optional pre-gathered `[m * ple_emb_dim] u16` BF16 rows produced by the previous chunk's
    /// overlapped `PostCommitPlePrefetch` (caller has already awaited `waitGatherAsync()`).
    pregathered: ?PreGatheredPle = null,
};

/// Post-commit asynchronous lookahead PLE gather spec for multi-chunk prefill overlap (`#53`).
pub const PostCommitPlePrefetch = struct {
    ple_disk: *ple_storage.PleDiskTable,
    nh: *const ple_hash.NgramHash,
    prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32,
    next_tokens: []const u32,
    head_dim: usize,
    out_bf16: []u16,
};

pub fn prepareForwardStepTree(
    dev: qs.Device,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens_opt: ?[]const u32,
    device_ids_opt: ?DeviceVerifyInput,
    verify_tree_opt: ?*const spec_tree.SpecTree,
    slot_state: *const SlotDataflowState,
    emit_logits: bool,
    ple_opt: ?gpu_step.PleStepBinding,
    ple_ngram: ?*const ple_hash.NgramHash,
) DataflowError!PreparedForwardStep {
    return prepareForwardStepTreeWithCachedPle(
        dev,
        scratch,
        weights,
        cfg,
        active_route,
        regime,
        tokens_opt,
        device_ids_opt,
        verify_tree_opt,
        slot_state,
        emit_logits,
        ple_opt,
        null,
        ple_ngram,
        null,
    );
}

fn fillPleParamsI64(
    ps: []i64,
    m: i32,
    nh: *const ple_hash.NgramHash,
    ple_head_dim: u32,
    row_bytes: u64,
    ple_fmt: qwen4_model.dispatch.PleRowFormat,
) void {
    const n_heads = nh.n_heads;
    const nsz = nh.ngram_size;
    @memset(ps, 0);
    ps[0] = m;
    ps[1] = @intCast(n_heads);
    ps[2] = @intCast(nh.heads_per_ngram);
    ps[3] = @intCast(nsz);
    ps[4] = @intCast(nh.eos);
    ps[5] = @intCast(ple_head_dim);
    ps[6] = @intCast(row_bytes);
    ps[7] = @backingInt(ple_fmt);
    for (0..@as(usize, @intCast(nsz))) |k| ps[8 + k] = nh.multipliers[k];
    for (0..@as(usize, @intCast(n_heads))) |hi| {
        ps[16 + hi] = nh.vocab[hi];
        ps[48 + hi] = nh.offsets[hi];
    }
    // `ps[80] = W` is consumed by `PleDeviceIdsHashLoader` (`encodePleGatherDevice`).
    ps[80] = m;
}

/// Initializes the immutable `M = 1` PLE `params_i64` buffer on `pp` once while the slot is idle
/// so overlapped plain-greedy `submit` never writes `ple_params` into `scratch_arena`.
pub fn populatePlainPipePleParams(
    pp: *PlainPipeBuffers,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    ple_ngram: ?*const ple_hash.NgramHash,
) void {
    if (pp.ple_params_ready) return;
    const ple_params = pp.ple_params orelse {
        pp.ple_params_ready = true;
        return;
    };
    if (!cfg.has_ple or ple_ngram == null or weights.ple_table == null) {
        pp.ple_params_ready = true;
        return;
    }
    const nh = ple_ngram.?;
    if (nh.n_heads == 0 or nh.ngram_size < 2 or nh.ngram_size > ple_hash.MAX_NGRAM_SIZE) {
        pp.ple_params_ready = true;
        return;
    }
    var ple_emb_dim_i32: i32 = @intCast(cfg.hidden_size);
    for (weights.layers) |lw| {
        if (lw.ple) |pw| {
            ple_emb_dim_i32 = linearInDim(pw.key_proj);
            break;
        }
    }
    const emb_u32: u32 = @intCast(ple_emb_dim_i32);
    const ple_head_dim: u32 = @max(emb_u32 / nh.n_heads, 1);
    const row_bytes: u64 = if (weights.ple_row_bytes > 0) weights.ple_row_bytes else @as(u64, ple_head_dim) * 2;
    const ple_fmt: qwen4_model.dispatch.PleRowFormat = @fromBackingInt(@intCast(@backingInt(weights.ple_format)));
    fillPleParamsI64(ple_params.hostSlice(i64).?, 1, nh, ple_head_dim, row_bytes, ple_fmt);
    pp.ple_params_ready = true;
}

/// Prepares an `M = 1` `.decode_batch` step using immutable per-slot constants (`PlainPipeBuffers`)
/// and GPU-resident `device_ids`, performing ZERO `hostSlice` writes into `scratch_arena`.
pub fn preparePlainPipelinedStep(
    dev: qs.Device,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    device_ids: DeviceVerifyInput,
    slot_state: *const SlotDataflowState,
    plain_pipe: *const PlainPipeBuffers,
    ple_ngram: ?*const ple_hash.NgramHash,
    hint4l_thresholds_opt: ?Hint4lThresholds,
) DataflowError!PreparedForwardStep {
    return prepareForwardStepImpl(
        dev,
        scratch,
        weights,
        cfg,
        active_route,
        .decode_batch,
        null,
        device_ids,
        null,
        slot_state,
        true,
        null,
        null,
        plain_pipe,
        ple_ngram,
        hint4l_thresholds_opt,
    );
}

pub fn prepareForwardStepTreeWithCachedPle(
    dev: qs.Device,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens_opt: ?[]const u32,
    device_ids_opt: ?DeviceVerifyInput,
    verify_tree_opt: ?*const spec_tree.SpecTree,
    slot_state: *const SlotDataflowState,
    emit_logits: bool,
    ple_opt: ?gpu_step.PleStepBinding,
    cached_ple_opt: ?PleCachedStepInput,
    ple_ngram: ?*const ple_hash.NgramHash,
    hint4l_thresholds_opt: ?Hint4lThresholds,
) DataflowError!PreparedForwardStep {
    return prepareForwardStepImpl(
        dev,
        scratch,
        weights,
        cfg,
        active_route,
        regime,
        tokens_opt,
        device_ids_opt,
        verify_tree_opt,
        slot_state,
        emit_logits,
        ple_opt,
        cached_ple_opt,
        null,
        ple_ngram,
        hint4l_thresholds_opt,
    );
}

fn prepareForwardStepImpl(
    dev: qs.Device,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens_opt: ?[]const u32,
    device_ids_opt: ?DeviceVerifyInput,
    verify_tree_opt: ?*const spec_tree.SpecTree,
    slot_state: *const SlotDataflowState,
    emit_logits: bool,
    ple_opt: ?gpu_step.PleStepBinding,
    cached_ple_opt: ?PleCachedStepInput,
    plain_pipe_opt: ?*const PlainPipeBuffers,
    ple_ngram: ?*const ple_hash.NgramHash,
    hint4l_thresholds_opt: ?Hint4lThresholds,
) DataflowError!PreparedForwardStep {
    // The open checks this too, but a step can be called without one.
    if (served_model.firstUnserved(&cfg) != null) return error.ModelValueNotServed;
    if (inGdnRounds(slot_state)) return error.VerifyUnsupported;
    const m_u32: u32 = if (verify_tree_opt) |vt|
        vt.len
    else if (tokens_opt) |toks|
        @intCast(toks.len)
    else if (device_ids_opt) |din|
        @intCast(din.ids_i32.shape[0])
    else
        return error.InvalidShape;
    const is_branching_tree: bool = if (verify_tree_opt) |vt|
        (regime == .tree_verify and vt.len >= 2 and !vt.isLinearChain())
    else
        false;
    if (is_branching_tree and device_ids_opt != null) return error.InvalidShape;
    const eff_tokens_opt: ?[]const u32 = if (verify_tree_opt) |vt| vt.tokens[0..vt.len] else tokens_opt;
    const m: i32 = @intCast(m_u32);
    const h_u32: u32 = cfg.hidden_size;
    const h: i32 = @intCast(h_u32);
    const hc_u32: u32 = @max(cfg.hc_count, 1);
    const vocab: i32 = @intCast(cfg.vocab_size);
    const topk: u32 = cfg.num_experts_per_tok;
    const ta: i32 = @intCast(m_u32 * topk);

    const plan = forward_plan.planStep(cfg, active_route, regime, m_u32, emit_logits) catch return error.InvalidShape;

    // Infer exact GDN / Full-Attn geometry from loaded weights (works for both 35B and tiny synthetic checkpoints!)
    var gdn_hv: u32 = @max(cfg.num_attention_heads * 2, 4);
    var gdn_hk: u32 = @max(gdn_hv / 2, 2);
    var gdn_dk: u32 = @min(cfg.head_dim, 128);
    var gdn_conv_k: u32 = 4;
    var sh_inter: i32 = @intCast(@max(cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size));
    for (weights.layers) |lw| {
        sh_inter = linearOutDim(lw.moe.shared_gate);
        switch (lw.attn) {
            .linear => |g| {
                gdn_hv = @intCast(linearOutDim(g.in_proj_a));
                const z_dim: u32 = @intCast(linearOutDim(g.in_proj_z));
                gdn_dk = z_dim / gdn_hv;
                const qkv_dim: u32 = @intCast(linearOutDim(g.in_proj_qkv));
                gdn_hk = (qkv_dim - z_dim) / (2 * gdn_dk);
                gdn_conv_k = if (g.conv1d_w.ndim >= 2) @intCast(g.conv1d_w.shape[1]) else 4;
            },
            .full => {},
        }
    }

    // Bounds check KV capacity on full-attention layers
    if (slot_state.kv_k_caches.len > 0) {
        const cap: u32 = @intCast(slot_state.kv_k_caches[0].shape[2]);
        if (slot_state.kv_pos + m_u32 > cap) return error.ContextOverflow;
    }

    var ple_emb_dim_i32: i32 = h;
    var ple_k_size_u32: u32 = @max(cfg.ple_conv_kernel, 2);
    var has_ple_layer = false;
    for (weights.layers) |lw| {
        if (lw.ple) |pw| {
            has_ple_layer = true;
            ple_emb_dim_i32 = linearInDim(pw.key_proj);
            ple_k_size_u32 = @intCast(pw.conv_w.shape[1]);
            break;
        }
    }
    const qsa_nb: i32 = if (slot_state.qsa_k_pools.len > 0) slot_state.qsa_k_pools[0].shape[0] else 16;
    const ple_n_heads_u32: u32 = if (ple_ngram) |nh| @max(nh.n_heads, 1) else 1;
    const ple_ngram_sz_u32: u32 = if (ple_ngram) |nh| @max(nh.ngram_size, 2) else @max(cfg.ple.ngram_size, 2);

    const use_cached_ple = weights.ple_table == null and cached_ple_opt != null;
    var fast_caps = FastWeightCaps.fromWeights(weights, dev.info.supportsNax());
    fast_caps.ple_host_rows = use_cached_ple;

    const hint4l_thresholds = hint4l_thresholds_opt orelse Hint4lThresholds.fromEnv();

    // ── Single-owner scratch allocation via `quickweights.BufferPlan` ────────
    const step_scratch_plan = buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = active_route,
        .regime = regime,
        .tokens_in_step = m_u32,
        .qsa_nb = @intCast(@max(qsa_nb, 16)),
        .gdn_hv = gdn_hv,
        .gdn_hk = gdn_hk,
        .gdn_dk = gdn_dk,
        .sh_inter = @intCast(sh_inter),
        .ple_emb_dim = @intCast(ple_emb_dim_i32),
        .ple_k_size = ple_k_size_u32,
        .has_ple = has_ple_layer,
        .ple_n_heads = ple_n_heads_u32,
        .ple_ngram_size = ple_ngram_sz_u32,
        .emit_logits = emit_logits,
        .fast_caps = fast_caps,
        .prefill_router = weights.prefill_router,
        .has_persistent_qsa_pool_q = slot_state.qsa_k_pool_q.len > 0 and slot_state.qsa_k_pool_s.len > 0 and slot_state.qsa_k_pool_q_len.len > 0,
        .hint4l_thresholds = hint4l_thresholds,
        .gpu_cores = slot_state.planned_gpu_cores orelse dev.info.gpu_core_count,
    });
    var sc = try step_scratch_plan.allocTensors(scratch);
    if (plain_pipe_opt) |pp| {
        if (m_u32 != 1 or regime != .decode_batch or device_ids_opt == null or use_cached_ple or is_branching_tree) {
            return error.InvalidShape;
        }
        if (sc.ones_lr != null) {
            sc.ones_lr = pp.ones_lr;
            sc.hc_sc.ones_lr = pp.ones_lr;
        }
        if (sc.two_s != null) {
            sc.two_s = pp.two_s;
            sc.hc_sc.two_s = pp.two_s;
        }
        if (sc.qsa_pos_i32 != null) sc.qsa_pos_i32 = pp.qsa_pos_i32;
        if (sc.moe_id_toks != null) sc.moe_id_toks = pp.moe_id_toks;
        if (sc.attn_rope_probe != null) sc.attn_rope_probe = pp.attn_rope_probe;
        if (sc.ple_params != null) {
            if (!pp.ple_params_ready) return error.InvalidShape;
            sc.ple_params = pp.ple_params orelse return error.InvalidShape;
        }
    }

    // Populate initial HC stream from `embed_tokens` on host when host tokens are provided
    // (or stage token IDs for GPU gather when `.affine` or `.bf16` prefill `m >= GPU_EMBED_TAKE_MIN_M`).
    // When `device_ids_opt` is set, `encodeForwardStepIntoEncoder` gathers directly on GPU.
    if (device_ids_opt == null) {
        const tokens = eff_tokens_opt orelse return error.InvalidShape;
        const v_u: usize = @intCast(vocab);
        switch (weights.embed_tokens) {
            .affine => {
                const dst_toks = sc.embed_tok_u32.?.hostSlice(u32).?;
                for (tokens, 0..) |raw_tok, r| {
                    dst_toks[r] = @intCast(raw_tok % v_u);
                }
            },
            .bf16 => |emb_t| {
                if (sc.embed_tok_i32) |tok_i32| {
                    const dst_ids = tok_i32.hostSlice(i32).?;
                    for (tokens, 0..) |raw_tok, r| {
                        dst_ids[r] = @intCast(raw_tok % v_u);
                    }
                } else {
                    const emb_s = emb_t.hostSlice(u16).?;
                    const ha_s = sc.h_a.hostSlice(u16).?;
                    const h_u: usize = @intCast(h_u32);
                    for (tokens, 0..) |raw_tok, r| {
                        const tid: usize = @intCast(raw_tok % v_u);
                        const src_row = emb_s[tid * h_u .. (tid + 1) * h_u];
                        for (0..hc_u32) |si| {
                            const dst_off = (r * hc_u32 + si) * h_u;
                            @memcpy(ha_s[dst_off .. dst_off + h_u], src_row);
                        }
                    }
                }
            },
        }
    }

    if (plain_pipe_opt == null) {
        if (sc.ones_lr) |ol| @memset(ol.hostSlice(u16).?, qs.f32ToBf16(1.0));
        if (sc.two_s) |ts| ts.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);
        if (sc.qsa_pos_i32) |qp| qp.hostSlice(i32).?[0] = 0;
        if (sc.moe_id_toks) |mit| {
            for (0..@as(usize, @intCast(ta))) |idx| mit.hostSlice(u32).?[idx] = @intCast(idx);
        }
    }

    var active_ple_bind: ?gpu_step.PleStepBinding = ple_opt;
    var ple_prev_updated = false;
    var ple_next_prev_toks: [8]u32 = slot_state.ple_prev_toks;
    const ple_zero_state_hoisted: ?qs.Tensor = if (has_ple_layer and (slot_state.activePleConvState() == null or !slot_state.ple_conv_valid)) blk_pz: {
        if (plain_pipe_opt != null) return error.InvalidShape;
        const z = sc.ple_zero_state.?;
        @memset(z.hostSlice(u16).?, 0);
        break :blk_pz z;
    } else null;
    // The table is on disk, so the caller must bring the rows. Without them the step would silently skip the PLE.
    if (ple_opt == null and cached_ple_opt == null and weights.ple_has_table and weights.ple_table == null) return error.PleRowsMissing;
    if (active_ple_bind == null and has_ple_layer and ple_ngram != null and (weights.ple_table != null or cached_ple_opt != null)) {
        const nh = ple_ngram.?;
        const n_heads = nh.n_heads;
        const nsz = nh.ngram_size;
        if (n_heads > 0 and nsz >= 2 and nsz <= ple_hash.MAX_NGRAM_SIZE) {
            const emb_u32: u32 = @intCast(ple_emb_dim_i32);
            const ple_head_dim: u32 = @max(emb_u32 / n_heads, 1);
            const ple_toks = sc.ple_toks.?;
            const ple_params = sc.ple_params.?;
            const ple_out = sc.ple_out.?;
            const pregathered_opt: ?PreGatheredPle = if (use_cached_ple) cached_ple_opt.?.pregathered else null;
            const ctx_len: usize = @intCast(nsz - 1);
            var prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32 = @splat(nh.eos);
            if (slot_state.ple_prev_valid) {
                for (0..ctx_len) |k| prev_ctx[k] = slot_state.ple_prev_toks[k];
            }

            if (device_ids_opt == null) {
                const tokens = eff_tokens_opt orelse return error.InvalidShape;
                const toks_s = ple_toks.hostSlice(u32).?;
                if (is_branching_tree) {
                    // Branching tree PLE n-gram tokens: walk `tree.parents` per node `ti`,
                    // mirroring `plugins/plugins/qwen4_hint8/src/ple.zig:231`.
                    const vt = verify_tree_opt.?;
                    for (0..tokens.len) |ti| {
                        const base_w = ti * @as(usize, @intCast(nsz));
                        var cur_node: i32 = @intCast(ti);
                        var back_hist: usize = 0;
                        for (0..@as(usize, @intCast(nsz))) |pos| {
                            if (cur_node >= 0) {
                                const cu: usize = @intCast(cur_node);
                                toks_s[base_w + pos] = vt.tokens[cu];
                                cur_node = vt.parents[cu];
                            } else {
                                toks_s[base_w + pos] = if (back_hist < ctx_len)
                                    prev_ctx[ctx_len - 1 - back_hist]
                                else
                                    nh.eos;
                                back_hist += 1;
                            }
                        }
                    }
                } else {
                    if (pregathered_opt == null) {
                        for (0..tokens.len) |ti| {
                            const base_w = ti * @as(usize, @intCast(nsz));
                            ple_hash.buildLinearWindow(prev_ctx[0..ctx_len], tokens, ti, toks_s[base_w .. base_w + @as(usize, @intCast(nsz))]);
                        }
                    }
                    ple_hash.advancePrevCtx(prev_ctx[0..ctx_len], tokens, ple_next_prev_toks[0..ctx_len]);
                    ple_prev_updated = true;
                }
            }

            const ple_fmt: qwen4_model.dispatch.PleRowFormat = @fromBackingInt(@intCast(@backingInt(weights.ple_format)));
            if (use_cached_ple) {
                if (device_ids_opt != null) return error.VerifyUnsupported;
                const ple_out_s = ple_out.hostSlice(u16) orelse return error.InvalidShape;
                const need_u16: usize = @as(usize, m_u32) * @as(usize, n_heads) * @as(usize, ple_head_dim);
                if (ple_out_s.len < need_u16) return error.InvalidShape;
                if (pregathered_opt) |pre| {
                    if (is_branching_tree) return error.PlePrefetchMismatch;
                    const tokens = eff_tokens_opt orelse return error.InvalidShape;
                    if (pre.bf16.len < need_u16) return error.InvalidShape;
                    if (pre.tokens.len != tokens.len or !std.mem.eql(u32, pre.tokens, tokens)) {
                        return error.PlePrefetchMismatch;
                    }
                    if (!std.mem.eql(u32, pre.prev_ctx[0..ctx_len], prev_ctx[0..ctx_len])) {
                        return error.PlePrefetchMismatch;
                    }
                    cached_ple_opt.?.ple_disk.copyReadAhead(ple_out_s[0..need_u16], pre.bf16[0..need_u16]);
                } else {
                    const toks_s = ple_toks.hostSlice(u32).?;
                    try cached_ple_opt.?.ple_disk.gatherWindows(
                        nh,
                        toks_s[0 .. @as(usize, m_u32) * @as(usize, nsz)],
                        m_u32,
                        ple_head_dim,
                        ple_out_s[0..need_u16],
                    );
                }
                active_ple_bind = .{
                    .table = null,
                    .toks = ple_toks,
                    .params_i64 = ple_params,
                    .out = ple_out,
                    .total_tokens = m_u32,
                    .n_heads = n_heads,
                    .dim = ple_head_dim,
                    .ngram_sz = nsz,
                    .format = ple_fmt,
                    .pregathered_host = true,
                };
            } else {
                const row_bytes: u64 = if (weights.ple_row_bytes > 0) weights.ple_row_bytes else @as(u64, ple_head_dim) * 2;
                if (plain_pipe_opt == null) {
                    fillPleParamsI64(ple_params.hostSlice(i64).?, m, nh, ple_head_dim, row_bytes, ple_fmt);
                }
                active_ple_bind = .{
                    .table = weights.ple_table.?,
                    .toks = ple_toks,
                    .params_i64 = ple_params,
                    .out = ple_out,
                    .total_tokens = m_u32,
                    .n_heads = n_heads,
                    .dim = ple_head_dim,
                    .ngram_sz = nsz,
                    .format = ple_fmt,
                    .pregathered_host = false,
                };
            }
        }
    }

    // Stage F32 unit probe `[1..1 (32), 0..0 (32)]` per row so `encodeForwardStepIntoEncoder` computes
    // `sc.attn_rope_angles` on GPU via `qs.ops.rope(..., .mlx)` (`qs_rope_mlx_f32`), matching served plugin
    // `qk_norm_rope.ropeAngleRows` 64/64 bit-exact at every `pos` (zero CPU trig).
    if (plain_pipe_opt == null) {
        if (sc.attn_rope_probe) |probe_t| {
            const dst = probe_t.hostSlice(f32).?;
            for (0..@as(usize, @intCast(m_u32))) |s_i| {
                const row = dst[s_i * 64 .. (s_i + 1) * 64];
                @memset(row[0..32], 1.0);
                @memset(row[32..64], 0.0);
            }
        }
    }

    // Stage all verify metadata (branching-tree AND linear-chain) into pre-planned `PHASE_PERSISTENT`
    // buffers BEFORE opening the Metal CommandBuffer (zero monotonic `scratch.allocTensor` in verify, P31).
    var tree_rope_depth_angles: ?qs.Tensor = null;
    var tree_rope_depths: ?qs.Tensor = null;
    var tree_rope_n_depths: u32 = 0;
    var tree_gdn_parents: ?qs.Tensor = null;
    var tree_ple_taps: ?qs.Tensor = null;
    var tree_qsa_ancb: ?qs.Tensor = null;
    var tree_qsa_gids: ?qs.Tensor = null;
    var tree_qsa_vflags: ?qs.Tensor = null;
    var tree_qsa_tail_len: u32 = 0;
    var tree_qsa_n_new: u32 = 0;
    if (regime == .tree_verify and m_u32 <= spec_decode.MAX_VERIFY_TOKENS) {
        const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
        const tail_len_0: u32 = if (slot_state.qsa_k_tail_lens.len > 0) slot_state.qsa_k_tail_lens[0] else (slot_state.kv_pos % qsa_blk_sz);
        tree_qsa_tail_len = tail_len_0;

        if (is_branching_tree) {
            const vt = verify_tree_opt.?;
            if (sc.attn_rope_angles != null and sc.attn_rope_probe != null) {
                tree_rope_depth_angles = sc.verify_tree_rope_angles.?;
                const rd = sc.verify_tree_rope_depths.?;
                const rd_s = rd.hostSlice(i32).?;
                var max_d: u32 = 0;
                for (0..@as(usize, @intCast(m_u32))) |r| {
                    const d: u32 = vt.depths[r];
                    if (d >= m_u32) return error.InvalidShape;
                    rd_s[r] = @intCast(d);
                    if (d > max_d) max_d = d;
                }
                tree_rope_depths = rd;
                tree_rope_n_depths = max_d + 1;
            }
            if (turbonax_gdn.gdn_unified.isServedTreeTl(m_u32)) {
                const gtp = sc.verify_tree_gdn_parents.?;
                vt.fillGdnTreeTable(gtp.hostSlice(i32).?);
                tree_gdn_parents = gtp;
            }
            if (has_ple_layer) {
                const ple_dil: u32 = @max(cfg.ple.ngram_size, 1);
                const ple_st_len: u32 = if (slot_state.activePleConvState()) |pcs|
                    @intCast(pcs.shape[1])
                else
                    (ple_k_size_u32 -| 1) * ple_dil;
                const ptt = try viewAs(sc.verify_tree_ple_taps.?, &.{@intCast(m_u32 * ple_k_size_u32)}, .int32);
                vt.fillPleConvTaps(ptt.hostSlice(i32).?, ple_st_len, ple_k_size_u32, ple_dil);
                tree_ple_taps = ptt;
            }
            const eff_depth_len: u32 = vt.max_depth + 1;
            const n_new_tree: u32 = (tail_len_0 + eff_depth_len) / qsa_blk_sz;
            tree_qsa_n_new = n_new_tree;

            const ancb = sc.verify_qsa_ancb.?;
            @memcpy(ancb.hostSlice(u32).?, vt.anc_masks[0..m_u32]);
            tree_qsa_ancb = ancb;

            if (n_new_tree > 0 and n_new_tree <= 8) {
                const gids = try viewAs(sc.verify_qsa_gids.?, &.{@intCast(n_new_tree * m_u32 * qsa_blk_sz)}, .int32);
                const vflags = try viewAs(sc.verify_qsa_vflags.?, &.{@intCast(n_new_tree * m_u32)}, .int32);
                vt.fillQsaScoreExtraTables(gids.hostSlice(i32).?, vflags.hostSlice(i32).?, tail_len_0, n_new_tree, qsa_blk_sz);
                tree_qsa_gids = gids;
                tree_qsa_vflags = vflags;
            }
        } else {
            const ancb = sc.verify_qsa_ancb.?;
            @memset(ancb.hostSlice(u32).?, 0);
            tree_qsa_ancb = ancb;
            const n_new_lin: u32 = (tail_len_0 + m_u32) / qsa_blk_sz;
            tree_qsa_n_new = n_new_lin;
            if (n_new_lin > 0 and n_new_lin <= 8) {
                const gids = try viewAs(sc.verify_qsa_gids.?, &.{@intCast(n_new_lin * m_u32 * qsa_blk_sz)}, .int32);
                const vflags = try viewAs(sc.verify_qsa_vflags.?, &.{@intCast(n_new_lin * m_u32)}, .int32);
                drafter_mtp.fillLinearScoreExtraTables(gids.hostSlice(i32).?, vflags.hostSlice(i32).?, m_u32, tail_len_0, n_new_lin, qsa_blk_sz);
                tree_qsa_gids = gids;
                tree_qsa_vflags = vflags;
            }
        }
    }

    return .{
        .m_u32 = m_u32,
        .gdn_hv = gdn_hv,
        .gdn_hk = gdn_hk,
        .gdn_dk = gdn_dk,
        .gdn_conv_k = gdn_conv_k,
        .sh_inter = sh_inter,
        .ple_k_size_u32 = ple_k_size_u32,
        .has_ple_layer = has_ple_layer,
        .qsa_nb = qsa_nb,
        .plan = plan,
        .sc = sc,
        .active_ple_bind = active_ple_bind,
        .ple_prev_updated = ple_prev_updated,
        .ple_next_prev_toks = ple_next_prev_toks,
        .ple_zero_state_hoisted = ple_zero_state_hoisted,
        .device_ids_opt = device_ids_opt,
        .verify_tree = if (verify_tree_opt) |vt| vt.* else null,
        .is_branching_tree = is_branching_tree,
        .tree_rope_depth_angles = tree_rope_depth_angles,
        .tree_rope_depths = tree_rope_depths,
        .tree_rope_n_depths = tree_rope_n_depths,
        .tree_gdn_parents = tree_gdn_parents,
        .tree_ple_taps = tree_ple_taps,
        .tree_qsa_ancb = tree_qsa_ancb,
        .tree_qsa_gids = tree_qsa_gids,
        .tree_qsa_vflags = tree_qsa_vflags,
        .tree_qsa_tail_len = tree_qsa_tail_len,
        .tree_qsa_n_new = tree_qsa_n_new,
        .hint4l_thresholds = hint4l_thresholds,
    };
}

/// Returns the `[state_len, kh]` BF16 previous-state view for PLE `concatAxis2` without
/// unplanned arena allocations inside an open CommandBuffer: warm steps read `prev_2d`, while
/// cold-PLE steps (`!has_prev`) reuse the pre-zeroed `PHASE_PERSISTENT` `ple_zero_state_hoisted`.
pub fn resolveColdPlePrev2d(
    ple_zero_state_hoisted: ?qs.Tensor,
    prev_2d: qs.Tensor,
    has_prev: bool,
    state_len: u32,
    kh: i32,
) DataflowError!qs.Tensor {
    if (has_prev) return prev_2d;
    const z = ple_zero_state_hoisted orelse return error.InvalidShape;
    if (z.ndim != 3 or z.shape[0] != 1 or z.shape[1] != @as(i32, @intCast(state_len)) or z.shape[2] != kh) {
        return error.InvalidShape;
    }
    return viewAs(z, &.{ @intCast(state_len), kh }, .bfloat16);
}

/// Encodes a prepared Qwen4 forward step directly into an already-open `qs.Encoder`
/// without calling `scratch.reset()`, `commitAndWait()`, or host `verifyFiniteLogits`.
/// Shared by standalone `executeForwardStep` AND 1-CB chained `runGreedySpeculativeRound`!
pub fn encodeForwardStepIntoEncoder(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    ctx_opt: ?*qs.Context,
    step_opt: ?*gpu_step.StepScope,
    prof_lm_split: bool,
    scratch: *qs.Arena,
    prep: *const PreparedForwardStep,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens_opt: ?[]const u32,
    slot_state: *SlotDataflowState,
    lm_mode: LmHeadOutputMode,
    telemetry: *telemetry_mod.CallTelemetry,
) DataflowError!EncodedForwardMeta {
    const emit_logits = lm_mode != .none;
    // Async CB pipelining (`flushAsync`) and LM-split profiling replace `step_opt.enc` in place,
    // so `enc` MUST alias `&step_opt.enc` whenever `step_opt` is provided.
    if (step_opt) |stp| {
        if (enc != &stp.enc) return error.InvalidShape;
    }
    const m_u32 = prep.m_u32;
    const m: i32 = @intCast(m_u32);
    const h_u32: u32 = cfg.hidden_size;
    const h: i32 = @intCast(h_u32);
    const hc_u32: u32 = @max(cfg.hc_count, 1);
    const hc: i32 = @intCast(hc_u32);
    const kh: i32 = hc * h;
    const lr: i32 = @intCast(cfg.hc_lowrank);
    const vocab: i32 = @intCast(cfg.vocab_size);
    const topk: u32 = cfg.num_experts_per_tok;
    const num_e: u32 = cfg.num_experts;
    const i_moe: i32 = @intCast(cfg.moe_intermediate_size);
    const ta: i32 = @intCast(m_u32 * topk);
    const gdn_hv = prep.gdn_hv;
    const gdn_hk = prep.gdn_hk;
    const gdn_dk = prep.gdn_dk;
    const gdn_conv_k = prep.gdn_conv_k;
    const sh_inter = prep.sh_inter;
    const ple_k_size_u32 = prep.ple_k_size_u32;
    const qsa_nb = prep.qsa_nb;
    const hq: u32 = cfg.num_attention_heads;
    const hkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;

    const sc = prep.sc;
    const h_a = sc.h_a;
    const h_b = sc.h_b;
    const mixed = sc.mixed;
    const br_out = sc.br_out;
    var hc_sc = sc.hc_sc;
    hc_sc.sigtab_bf16 = weights.sigtab_bf16;

    const profile = decoder_profile.DecoderProfile.resolve(active_route, cfg, weights);
    const has_tnx_gdn = m_u32 >= turbonax_gdn.wy_prep.MIN_SEQ_LEN;
    const has_tnx_gdn_dec_1disp = profile.gdn_kind == .hint8_bf16_state and
        turbonax_gdn.gdn_unified.isServedDecodeTl(m_u32);

    const q_tot: i32 = @intCast(hq * hd);
    const kv_tot: i32 = @intCast(hkv * hd);
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_qk_dim: i32 = @intCast((qsa_nh + 1) * qsa_hd);
    const qsa_q_dim: i32 = @intCast(qsa_nh * qsa_hd);
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    const qsa_rope_dim: u32 = @min(qsa_hd, cfg.rotaryDims());
    const qsa_l_pad_cap: i32 = qsa_nb * 4;

    const ple_dilation_hoisted: u32 = @max(cfg.ple.ngram_size, 1);
    const lm_rows: i32 = if (regime == .prefill) 1 else m;

    // Wave 0 concurrent step prologue: Embed ‖ RoPE Angles ‖ hoisted PLE Gather (`M <= 16`).
    // All three touch disjoint output buffers (`h_a`/`mixed`, `attn_rope_angles`, and
    // `PHASE_PERSISTENT` `ple_out`), so launching them together removes the serial barriers
    // between Embed and RoPE Angles as well as Layer 2's PLE Gather stall (0-ULP bit-exact).
    const is_branching_tree = prep.is_branching_tree and prep.verify_tree != null;
    var wave0_launched = false;
    if (slot_state.state_tap) |tap| if (tap.row == 0) {
        try encodeGdnStateTap(dev, pcache.raw, enc, slot_state, tap);
        wave0_launched = true;
    };
    var ple_gather_hoisted = false;
    if (shouldHoistPleGatherToWave0(m_u32)) {
        if (prep.active_ple_bind) |p| {
            if (!p.pregathered_host) {
                if (prep.device_ids_opt) |dev_in| {
                    const prev_hist = dev_in.ple_prev_hist orelse return error.InvalidShape;
                    _ = try qwen4_model.dispatch.encodePleGatherDevice(dev, pcache.raw, enc, .{
                        .table = p.table.?,
                        .ids_2d = try viewAs(dev_in.ids_i32, &.{ 1, m }, .int32),
                        .prev_hist = prev_hist,
                        .params_i64 = p.params_i64,
                        .out = p.out,
                    }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .w_len = p.total_tokens, .format = p.format });
                } else {
                    _ = try qwen4_model.dispatch.encodePleGatherHost(dev, pcache.raw, enc, .{
                        .table = p.table.?,
                        .toks = p.toks,
                        .params_i64 = p.params_i64,
                        .out = p.out,
                    }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .format = p.format });
                }
                ple_gather_hoisted = true;
                wave0_launched = true;
            }
        }
    }

    // Compute exact F32 `[cos(32), sin(32)]` RoPE angle table on GPU via `qs_rope_mlx_f32` (`.mlx`),
    // 64/64 bit-exact with plugin `qk_norm_rope.ropeAngleRows` at every `kv_pos`.
    // For branching trees, compute contiguous depth rows `[kv_pos .. kv_pos + max_depth]` in Wave 0
    // and gather row `tree.depths[r]` into `ang_t[r]` after Wave 0's barrier.
    var need_tree_rope_gather = false;
    if (sc.attn_rope_angles) |ang_t| {
        if (sc.attn_rope_probe) |probe_t| {
            if (is_branching_tree) {
                const depth_ang = prep.tree_rope_depth_angles.?;
                const n_depths: i32 = @intCast(prep.tree_rope_n_depths);
                try qs_ops.ops.rope(dev, pcache.raw, enc, try viewAs(probe_t, &.{ 1, 1, n_depths, 64 }, .float32), try viewAs(depth_ang, &.{ 1, 1, n_depths, 64 }, .float32), 64, false, cfg.rope_theta, 1.0, @intCast(slot_state.kv_pos), .mlx);
                need_tree_rope_gather = true;
            } else {
                try qs_ops.ops.rope(dev, pcache.raw, enc, probe_t, try viewAs(ang_t, &.{ 1, 1, m, 64 }, .float32), 64, false, cfg.rope_theta, 1.0, @intCast(slot_state.kv_pos), .mlx);
            }
            wave0_launched = true;
        }
    }

    // GPU embedding gather + HC stream replication when token IDs were produced on GPU in this CB
    // OR when `weights.embed_tokens` is `.affine` (`turbonax_nax_bf16.embed_gather`).
    if (prep.device_ids_opt) |dev_in| {
        try linear_dispatch.encodeEmbedTakeTile(dev, pcache.raw, enc, weights, dev_in.ids_i32, h_a, hc_u32, mixed);
        wave0_launched = true;
    } else if (weights.embed_tokens == .affine) {
        try linear_dispatch.encodeEmbedTakeTile(dev, pcache.raw, enc, weights, sc.embed_tok_u32.?, h_a, hc_u32, mixed);
        wave0_launched = true;
    } else if (weights.embed_tokens == .bf16 and sc.embed_tok_i32 != null) {
        try linear_dispatch.encodeEmbedTakeTile(dev, pcache.raw, enc, weights, sc.embed_tok_i32.?, h_a, hc_u32, null);
        wave0_launched = true;
    }

    if (wave0_launched) enc.memoryBarrierBuffers();
    if (need_tree_rope_gather) {
        const ang_t = sc.attn_rope_angles.?;
        const depth_ang = prep.tree_rope_depth_angles.?;
        const depth_idx = prep.tree_rope_depths.?;
        const n_depths: i32 = @intCast(prep.tree_rope_n_depths);
        _ = try qwen4_model.dispatch.encodeRowGatherF32(dev, pcache.raw, enc, .{
            .src = try viewAs(depth_ang, &.{ n_depths, 64 }, .float32),
            .row_idx = depth_idx,
            .dst = try viewAs(ang_t, &.{ m, 64 }, .float32),
            .src_rows = @intCast(n_depths),
            .n_rows = m_u32,
            .width = 64,
        });
        enc.memoryBarrierBuffers();
    }

    if (regime == .tree_verify) {
        if (m_u32 < 2 or m_u32 > spec_decode.MAX_VERIFY_TOKENS or slot_state.verify_capture == null) {
            return error.VerifyUnsupported;
        }
        if (verifyReady(active_route, cfg, weights, @intCast(@max(qsa_nb, 0))) != .ready) {
            return error.VerifyUnsupported;
        }
    }
    const is_readonly_verify = (regime == .tree_verify);
    const check_kernels: ?step_kernels.Kernels = if (!is_readonly_verify) null else blk: {
        const n_draft: u32 = if (is_branching_tree) prep.verify_tree.?.max_depth else m_u32 -| 1;
        if (n_draft > step_kernels.maxDraft(denseTokens(cfg.qsa.budget, cfg.qsa.compress_ratio), slot_state.kv_pos)) return error.VerifyUnsupported;
        const pack = profile.stepKernelPack() orelse kernelPack(active_route, weights);
        break :blk step_kernels.choose(pack, if (is_branching_tree) .tree else .line, m_u32) orelse return error.VerifyUnsupported;
    };
    const block_plan = profile.blockPlanForStep(m_u32, is_readonly_verify, is_branching_tree, check_kernels);
    const vc_gdn_replay_valid = is_readonly_verify;
    const total_kv: i32 = @intCast(slot_state.kv_pos + m_u32);
    const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const rotary_dim: u32 = cfg.rotaryDims();

    const bctx: BlockEncodeCtx = .{
        .dev = dev,
        .pcache = pcache,
        .enc = enc,
        .scratch = scratch,
        .prep = prep,
        .weights = weights,
        .cfg = cfg,
        .active_route = active_route,
        .profile = profile,
        .block_plan = block_plan,
        .regime = regime,
        .slot_state = slot_state,
        .telemetry = telemetry,
        .sc = sc,
        .hc_sc = hc_sc,
        .is_readonly_verify = is_readonly_verify,
        .is_branching_tree = is_branching_tree,
        .check_kernels = check_kernels,
        .m_u32 = m_u32,
        .m = m,
        .h_u32 = h_u32,
        .h = h,
        .hc_u32 = hc_u32,
        .hc = hc,
        .kh = kh,
        .lr = lr,
        .vocab = vocab,
        .topk = topk,
        .num_e = num_e,
        .i_moe = i_moe,
        .ta = ta,
        .gdn_hv = gdn_hv,
        .gdn_hk = gdn_hk,
        .gdn_dk = gdn_dk,
        .gdn_conv_k = gdn_conv_k,
        .sh_inter = sh_inter,
        .ple_k_size_u32 = ple_k_size_u32,
        .qsa_nb = qsa_nb,
        .hq = hq,
        .hkv = hkv,
        .hd = hd,
        .has_tnx_gdn = has_tnx_gdn,
        .has_tnx_gdn_dec_1disp = has_tnx_gdn_dec_1disp,
        .q_tot = q_tot,
        .kv_tot = kv_tot,
        .qsa_nh = qsa_nh,
        .qsa_hd = qsa_hd,
        .qsa_qk_dim = qsa_qk_dim,
        .qsa_q_dim = qsa_q_dim,
        .qsa_blk_sz = qsa_blk_sz,
        .qsa_rope_dim = qsa_rope_dim,
        .qsa_l_pad_cap = qsa_l_pad_cap,
        .ple_dilation_hoisted = ple_dilation_hoisted,
        .lm_rows = lm_rows,
        .total_kv = total_kv,
        .sdpa_scale = sdpa_scale,
        .rotary_dim = rotary_dim,
        .unpack_min_m = prep.hint4l_thresholds.unpack_min_m,
        .inline_s1_eligible = shouldUseInlineHint4lStage1(m_u32, cfg, prep.hint4l_thresholds.inline_s1_max_m),
        .inline_s2_eligible = shouldUseInlineHint4lStage2(m_u32, cfg, prep.hint4l_thresholds.inline_s2_max_m),
        .ple_gather_hoisted = ple_gather_hoisted,
    };
    var st: BlockLoopState = .{
        .h_cur = h_a,
        .h_nxt = h_b,
        .inj_cur = sc.inj,
        .inj_nxt = sc.inj_b,
        .vc_gdn_full_accept = is_readonly_verify and !is_branching_tree,
    };

    // Canonical per-layer trunk loop driven by `DecoderProfile` block encoders (`#208`):
    // PLE -> Pre-Attn HC Read -> GDN | Full-Attn/QSA -> Post-Attn HC Read -> MoE -> Deferred HC Write.
    for (weights.layers, 0..) |lw, li| {
        const is_full = cfg.isFullAttnLayer(@intCast(li));

        // 0. Exact Layer-`ple_layer_idx` PLE injection right BEFORE pre-attention HC read.
        if (lw.ple) |pw| {
            try encodeBlockPle(&bctx, &st, pw);
        }

        // 1. Pre-attention HC read (fuses previous layer's deferred post-MLP HC write when active).
        try encodeBlockHcRead(&bctx, &st, lw.hc_attn, li);

        // Determine per-layer HINT4L unpack overlap state before Attention/GDN so split-2 `gu0`
        // unpack overlaps `o_proj` (+0 GiB, bit-identical) fail-closed.
        var unpack = prepareLayerUnpackOverlap(&bctx, &lw.moe);

        // 2. Attention (GDN or Full-Attn + QSA).
        if (!is_full) {
            try encodeBlockGdn(&bctx, &st, &lw.attn.linear, &unpack, li);
        } else {
            try encodeBlockFullAttn(&bctx, &st, &lw.attn.full, &unpack, li);
        }

        // 3 & 4. Fused post-attention HC write + pre-MLP HC read (`turbonax_hc` deferred write).
        try encodeBlockPostAttnHcRead(&bctx, &st, lw.hc_mlp, li);

        // 5. MoE Router + Experts + Shared Expert.
        try encodeBlockMoe(&bctx, &lw.moe, &unpack, li);

        // 6. Defer post-MLP HC write (`h_nxt = h_cur + br_out * inj_cur`) into the next layer's
        // pre-attention HC read (or `final_mixer` after the last layer).
        st.deferred_write = true;
        telemetry.record(.hc_mix);

        // Async CB pipelining:
        // - M=1 decode & speculative verify (`tree_verify`, 2 <= M <= 16, >=8L): L0 + mid-trunk
        //   (`num_layers / 2 - 1`, i.e. L0 + L19 on 40L -> 2 flushes, 3 CBs total, strictly below
        //   `HoldContext.MAX_INFLIGHT_CBS = 10`) so the GPU starts Layer 0 immediately without
        //   stalling in `waitForCapacity` (0-ULP bit-exact, 0 drains, 0 extra RAM).
        // - Prefill (M>=64, >=8L): 2-CB encoding overlap (flush after L3 so GPU starts Layer 0
        //   while CPU encodes Layers 4..39 concurrently; 0-ULP bit-exact, 0 drains, 0 extra RAM).
        if (!prof_lm_split) {
            if (step_opt) |stp| {
                if (ctx_opt) |ctx_p| {
                    if (!stp.disable_async_flush and shouldFlushLayerAsyncWithVerifyStride(regime, m_u32, weights.layers.len, li, stp.verify_flush_stride)) {
                        try stp.flushAsync(ctx_p);
                    }
                }
            }
        }
    }

    // 7. Final Hyper-Connection Mixer + LM Head (`lm_mode != .none`).
    const lm_res: FinalLmHeadResult = if (emit_logits)
        try encodeFinalLmHead(&bctx, &st, ctx_opt, step_opt, prof_lm_split, lm_mode)
    else
        .{};

    // Populate live MTP head KV/QSA history on committed trunk steps (prefill & plain decode).
    // Uses `ScratchCursor.fromArenaAt(scratch, sc.persistent_end)` so overlaid phase scratch
    // (1.44 GiB on 35B) is reused inside the SAME CommandBuffer at 0 extra memory while
    // `h_cur`/`h_nxt` in `PHASE_PERSISTENT` stay live.
    var pending_mtp_cursor: ?spec_decode.MtpCursorState = null;
    var mtp_chained_used: u64 = 0;
    if (!is_readonly_verify and slot_state.mtp_observe_enabled and slot_state.mtp != null and weights.mtp != null) {
        const tokens = tokens_opt orelse return error.InvalidShape;
        const mtp_w = &weights.mtp.?;
        const mtp_st = &slot_state.mtp.?;
        enc.memoryBarrierBuffers();
        var mtp_sc = drafter_mtp.ScratchCursor.fromArenaAt(scratch, sc.persistent_end);
        const post_h_full = if (st.deferred_write) blk_ph: {
            if (emit_logits and !(regime == .prefill and m > 1)) {
                // `encodeHcReadFused(final_mixer)` already wrote all `m` rows into `h_nxt`!
                break :blk_ph st.h_nxt;
            }
            const add4 = try mtp_sc.allocTensor(&.{ m, hc, h }, .bfloat16);
            try encodeBlockHcWrite(&bctx, st.h_cur, br_out, st.inj_cur, st.h_nxt, add4);
            enc.memoryBarrierBuffers();
            mtp_sc.rewind(sc.persistent_end);
            break :blk_ph st.h_nxt;
        } else st.h_cur;
        pending_mtp_cursor = try drafter_mtp.encodeObserveTrunk(
            dev,
            pcache,
            enc,
            &mtp_sc,
            .{
                .tok_ids = sc.mtp_tok_ids,
                .ones_lr = sc.mtp_ones_lr,
                .two_s = sc.mtp_two_s,
            },
            weights,
            mtp_w,
            cfg,
            active_route,
            mtp_st,
            try viewAs(post_h_full, &.{ m, kh }, .bfloat16),
            tokens,
            slot_state.kv_pos,
            tapInside(slot_state),
        );
        mtp_chained_used = @intCast(mtp_sc.high_water -| sc.persistent_end);
    }

    return .{
        .is_readonly_verify = is_readonly_verify,
        .vc_gdn_full_accept = st.vc_gdn_full_accept,
        .vc_gdn_replay_valid = vc_gdn_replay_valid,
        .gdn_wrote_alt = st.gdn_wrote_alt,
        .gdn_idx = st.gdn_idx,
        .ple_conv_updated = st.ple_conv_updated,
        .ple_conv_wrote_alt = st.ple_conv_wrote_alt,
        .ple_prev_updated = prep.ple_prev_updated,
        .ple_next_prev_toks = prep.ple_next_prev_toks,
        .pending_qsa_nb = st.pending_qsa_nb,
        .pending_qsa_rem = st.pending_qsa_rem,
        .pending_qsa_q_len = st.pending_qsa_q_len,
        .full_idx = st.full_idx,
        .lm_rows = lm_rows,
        .logits_bf16 = lm_res.logits_bf16,
        .prof_split_active = lm_res.prof_split_active,
        .prof_trunk_gpu_ms = lm_res.prof_trunk_gpu_ms,
        .prof_lm_gpu_ms = lm_res.prof_lm_gpu_ms,
        .prof_lm_direct_f32 = lm_res.prof_lm_direct_f32,
        .post_h_cur = st.h_cur,
        .post_h_nxt = st.h_nxt,
        .post_br_out = br_out,
        .post_inj_cur = st.inj_cur,
        .post_deferred_write = st.deferred_write,
        .pending_mtp_cursor = pending_mtp_cursor,
        .mtp_chained_used = mtp_chained_used,
    };
}

/// Immutable per-step encoding context shared across all canonical block encoders (`#208`).
const BlockEncodeCtx = struct {
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *qs.Arena,
    prep: *const PreparedForwardStep,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    profile: decoder_profile.DecoderProfile,
    block_plan: decoder_profile.BlockPlan,
    regime: forward_plan.ExecRegime,
    slot_state: *SlotDataflowState,
    telemetry: *telemetry_mod.CallTelemetry,
    sc: StepScratchTensors,
    hc_sc: HcScratch,
    is_readonly_verify: bool,
    is_branching_tree: bool,
    check_kernels: ?step_kernels.Kernels,
    m_u32: u32,
    m: i32,
    h_u32: u32,
    h: i32,
    hc_u32: u32,
    hc: i32,
    kh: i32,
    lr: i32,
    vocab: i32,
    topk: u32,
    num_e: u32,
    i_moe: i32,
    ta: i32,
    gdn_hv: u32,
    gdn_hk: u32,
    gdn_dk: u32,
    gdn_conv_k: u32,
    sh_inter: i32,
    ple_k_size_u32: u32,
    qsa_nb: i32,
    hq: u32,
    hkv: u32,
    hd: u32,
    has_tnx_gdn: bool,
    has_tnx_gdn_dec_1disp: bool,
    q_tot: i32,
    kv_tot: i32,
    qsa_nh: u32,
    qsa_hd: u32,
    qsa_qk_dim: i32,
    qsa_q_dim: i32,
    qsa_blk_sz: u32,
    qsa_rope_dim: u32,
    qsa_l_pad_cap: i32,
    ple_dilation_hoisted: u32,
    lm_rows: i32,
    total_kv: i32,
    sdpa_scale: f32,
    rotary_dim: u32,
    unpack_min_m: u32,
    inline_s1_eligible: bool,
    inline_s2_eligible: bool,
    ple_gather_hoisted: bool,
    group_experts_regdirect: bool = false,
    regdirect_moe_launches: ?*u32 = null,
};

/// Mutable per-layer stream & cursor state threaded through the canonical block encoders.
const BlockLoopState = struct {
    h_cur: qs.Tensor,
    h_nxt: qs.Tensor,
    inj_cur: qs.Tensor,
    inj_nxt: qs.Tensor,
    deferred_write: bool = false,
    gdn_wrote_alt: [SlotDataflowState.MAX_GDN_LAYERS]bool = @splat(false),
    vc_gdn_full_accept: bool = false,
    gdn_idx: usize = 0,
    full_idx: usize = 0,
    fallback_qsa_tail_len: ?u32 = null,
    fallback_qsa_n_new: ?u32 = null,
    pending_qsa_nb: [128]u32 = @splat(0),
    pending_qsa_rem: [128]u32 = @splat(0),
    pending_qsa_q_len: [128]u32 = @splat(0),
    ple_conv_updated: bool = false,
    ple_conv_wrote_alt: bool = false,
};

/// Per-layer transient HINT4L -> INT8 unpack overlap state hoisted before Attention/GDN.
const LayerUnpackOverlap = struct {
    transient_h4l: ?Hint4ExpertViews = null,
    use_inline_h4l_s1: bool = false,
    use_inline_h4l_s2: bool = false,
    gu_unpack_opt: ?OverlapHint4lUnpack = null,
    gu_half0_unpacked: bool = false,
    gu_half1_unpacked: bool = false,
};

const FinalLmHeadResult = struct {
    logits_bf16: ?qs.Tensor = null,
    prof_split_active: bool = false,
    prof_trunk_gpu_ms: f64 = 0.0,
    prof_lm_gpu_ms: f64 = 0.0,
    prof_lm_direct_f32: bool = false,
};

/// Standalone Hyper-Connection write (`h_out = h_in + branch_out * inj`) used when a deferred
/// write cannot fuse into the downstream consumer (PLE fallback or post-trunk MTP observe).
fn encodeBlockHcWrite(
    bctx: *const BlockEncodeCtx,
    h_in: qs.Tensor,
    branch_out: qs.Tensor,
    inj: qs.Tensor,
    h_out: qs.Tensor,
    add4_scratch: qs.Tensor,
) DataflowError!void {
    try encodeHcWrite(bctx.dev, bctx.pcache.raw, bctx.enc, h_in, branch_out, inj, h_out, add4_scratch);
}

/// Canonical Block 0: Per-Layer Embedding (PLE) injection driven by `bctx.profile.ple_kind`.
fn encodeBlockPle(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    pw: model_weights.PleLayerTensors,
) DataflowError!void {
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const scratch = bctx.scratch;
    const prep = bctx.prep;
    const weights = bctx.weights;
    const cfg = bctx.cfg;
    const profile = bctx.profile;
    const slot_state = bctx.slot_state;
    const telemetry = bctx.telemetry;
    const sc = bctx.sc;
    const m_u32 = bctx.m_u32;
    const m = bctx.m;
    const h_u32 = bctx.h_u32;
    const h = bctx.h;
    const hc = bctx.hc;
    const kh = bctx.kh;
    const br_out = sc.br_out;
    const ple_k_size_u32 = bctx.ple_k_size_u32;
    const active_ple_bind = prep.active_ple_bind;
    const lin_sc_ple_hoisted = sc.lin_sc_ple;
    const ple_dilation_hoisted = bctx.ple_dilation_hoisted;
    const ple_conv_next_hoisted = sc.ple_conv_next;
    const ple_zero_state_hoisted = prep.ple_zero_state_hoisted;
    const is_readonly_verify = bctx.is_readonly_verify;
    const is_branching_tree = bctx.is_branching_tree;
    const check_kernels = bctx.check_kernels;
    if (active_ple_bind) |p| {
                const ple_tmp_a = sc.ple_tmp_a.?;
                const ple_tmp_b = sc.ple_tmp_b.?;
                const ple_tmp_c = sc.ple_tmp_c.?;
                const ple_gate_sum = sc.ple_gate_sum.?;
                const ple_g_sig = sc.ple_g_sig.?;

                if (!p.pregathered_host and !bctx.ple_gather_hoisted) {
                    if (prep.device_ids_opt) |dev_in| {
                        const prev_hist = dev_in.ple_prev_hist orelse return error.InvalidShape;
                        _ = try qwen4_model.dispatch.encodePleGatherDevice(dev, pcache.raw, enc, .{
                            .table = p.table.?,
                            .ids_2d = try viewAs(dev_in.ids_i32, &.{ 1, m }, .int32),
                            .prev_hist = prev_hist,
                            .params_i64 = p.params_i64,
                            .out = p.out,
                        }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .w_len = p.total_tokens, .format = p.format });
                    } else {
                        _ = try qwen4_model.dispatch.encodePleGatherHost(dev, pcache.raw, enc, .{
                            .table = p.table.?,
                            .toks = p.toks,
                            .params_i64 = p.params_i64,
                            .out = p.out,
                        }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .format = p.format });
                    }
                    enc.memoryBarrierBuffers();
                }
                telemetry.record(.ple_gather);
                const emb_cols: i32 = @intCast(p.out.elemCount() / m_u32);
                var ple_emb = try viewAs(p.out, &.{ m, emb_cols }, .bfloat16);
                if (weights.ple_scale) |scale| {
                    const scaled = try viewAs(sc.ple_scaled.?, &.{ m, emb_cols }, .bfloat16);
                    try qs_ops.ops.elemwiseBroadcast(dev, pcache.raw, enc, ple_emb, scale, scaled, .mul);
                    enc.memoryBarrierBuffers();
                    ple_emb = scaled;
                }

                var lin_sc_ple = lin_sc_ple_hoisted;
                lin_sc_ple.trunk_i8 = sc.trunk_i8.ple;
                var ple_emb_cache: linear_dispatch.ActCache = .{};
                const ple_dilation: u32 = ple_dilation_hoisted;
                const ple_conv_next = ple_conv_next_hoisted.?;
                const active_pcs = slot_state.activePleConvState();
                const next_pcs = slot_state.nextPleConvState();
                const has_prev = active_pcs != null and slot_state.ple_conv_valid;
                const has_joined_kv = pw.joined_kv != null and sc.ple_kv != null;
                const can_ple_v2 = has_joined_kv and !is_readonly_verify and m_u32 >= 64 and m_u32 <= turbonax_hc.ple.V2_MAX_S;
                const can_ple_joined = has_joined_kv and !can_ple_v2 and
                    m_u32 >= turbonax_hc.ple.JOINED_MIN_M and m_u32 <= turbonax_hc.ple.JOINED_MAX_M;
                const can_direct_write_pcs = !is_readonly_verify and !has_prev and
                    active_pcs != null and
                    active_pcs.?.ndim == 3 and
                    active_pcs.?.shape[0] == 1 and
                    active_pcs.?.shape[1] == @as(i32, @intCast(turbonax_hc.ple.STATE_LEN)) and
                    active_pcs.?.shape[2] == kh;
                const can_pingpong_pcs = !is_readonly_verify and has_prev and
                    next_pcs != null and
                    next_pcs.?.ndim == 3 and
                    next_pcs.?.shape[0] == 1 and
                    next_pcs.?.shape[1] == @as(i32, @intCast(turbonax_hc.ple.STATE_LEN)) and
                    next_pcs.?.shape[2] == kh;

                var ple_conv_cat_built = false;
                var ple_state_written_direct = false;
                if (can_ple_v2 and !is_branching_tree) {
                    // Plugin-exact `L311` (deferred_write fused) / `L753` (`encodePleGateNormConvAddV2`, M >= 64,
                    // both cold `!has_prev` and continuation `has_prev`). Writes `new_state` directly into
                    // `next_pcs` (ping-pong when `has_prev`) or `active_pcs` (cold `!has_prev`) to avoid `copyStrided`.
                    const pkv = sc.ple_kv.?;
                    try linear_dispatch.encodeLinear(dev, pcache, enc, ple_emb, pw.joined_kv.?, pkv, &ple_emb_cache, lin_sc_ple);
                    enc.memoryBarrierBuffers();
                    const v2_state_dst = if (can_pingpong_pcs)
                        next_pcs.?
                    else if (can_direct_write_pcs)
                        active_pcs.?
                    else
                        ple_conv_next;
                    _ = try turbonax_hc.encodePleGateNormConvAddV2(dev, pcache.raw, enc, .{
                        .j_out = pkv,
                        .stream_in = st.h_cur,
                        .norm_key = pw.norm_key,
                        .norm_query = pw.norm_query,
                        .norm_conv = pw.norm_conv,
                        .conv_w = pw.conv_w,
                        .prev_state = if (has_prev) active_pcs.? else null,
                        .prev_out = if (st.deferred_write) br_out else null,
                        .prev_inj = if (st.deferred_write) st.inj_cur else null,
                        .out = st.h_nxt,
                        .new_state = v2_state_dst,
                        .eps = cfg.rms_norm_eps,
                    });
                    if (tapInside(slot_state)) |tap| {
                        // The history needs only the last rows before it, so the same kernel on the block before the
                        // tap writes it. Its other output is not used.
                        const n: i32 = StateTap.BLOCK;
                        const first = @as(i32, @intCast(tap.row)) - n;
                        _ = try turbonax_hc.encodePleGateNormConvAddV2(dev, pcache.raw, enc, .{
                            .j_out = try rowsAs(pkv, first, &.{ n, 10240 }, .bfloat16),
                            .stream_in = try rowsAs(st.h_cur, first, &.{ n, hc, h }, .bfloat16),
                            .norm_key = pw.norm_key,
                            .norm_query = pw.norm_query,
                            .norm_conv = pw.norm_conv,
                            .conv_w = pw.conv_w,
                            .prev_state = null,
                            .prev_out = if (st.deferred_write) try rowsAs(br_out, first, &.{ n, h }, .bfloat16) else null,
                            .prev_inj = if (st.deferred_write) try rowsAs(st.inj_cur, first, &.{ n, hc }, .bfloat16) else null,
                            .out = try rowsAs(ple_tmp_a, 0, &.{ n, hc, h }, .bfloat16),
                            .new_state = tap.ple_conv orelse return error.InvalidShape,
                            .eps = cfg.rms_norm_eps,
                        });
                    }
                    enc.memoryBarrierBuffers();
                    if (can_pingpong_pcs) {
                        ple_state_written_direct = true;
                        st.ple_conv_updated = true;
                        st.ple_conv_wrote_alt = true;
                    } else if (can_direct_write_pcs) {
                        ple_state_written_direct = true;
                        st.ple_conv_updated = true;
                    }
                    std.mem.swap(qs.Tensor, &st.h_cur, &st.h_nxt);
                    st.deferred_write = false;
                } else if (can_ple_joined) {
                    // Plugin-exact `L103` (`encodePleGateNormJoined`) + `L110`/`L296` (linear) or
                    // `qwen4_model.encodePleTreeConvAdd` (branching tree), 1 <= M <= 64.
                    if (st.deferred_write) {
                        try encodeBlockHcWrite(bctx, st.h_cur, br_out, st.inj_cur, st.h_nxt, ple_tmp_a);
                        std.mem.swap(qs.Tensor, &st.h_cur, &st.h_nxt);
                        st.deferred_write = false;
                    }
                    const pkv = sc.ple_kv.?;
                    try linear_dispatch.encodeLinear(dev, pcache, enc, ple_emb, pw.joined_kv.?, pkv, &ple_emb_cache, lin_sc_ple);
                    enc.memoryBarrierBuffers();
                    _ = try turbonax_hc.encodePleGateNormJoined(dev, pcache.raw, enc, .{
                        .j_out = pkv,
                        .stream_in = st.h_cur,
                        .norm_key = pw.norm_key,
                        .norm_query = pw.norm_query,
                        .norm_conv = pw.norm_conv,
                        .gv = ple_tmp_a,
                        .gvn = ple_tmp_c,
                        .eps = cfg.rms_norm_eps,
                    });
                    enc.memoryBarrierBuffers();
                    if (check_kernels != null and check_kernels.?.ple == .tree_conv) {
                        const ple_prev_state_cap: qs.Tensor = if (active_pcs) |pcs|
                            pcs
                        else
                            ple_zero_state_hoisted.?;
                        const state_len: u32 = @intCast(ple_prev_state_cap.shape[1]);
                        const pcat_raw = if (slot_state.verify_capture.?.ple_conv_cat) |pcat|
                            pcat
                        else
                            try scratch.allocTensor(&.{ 1, @as(i32, @intCast(state_len)) + m, kh }, .bfloat16);
                        const pcat_2d = try viewAs(pcat_raw, &.{ @as(i32, @intCast(state_len)) + m, kh }, .bfloat16);
                        const prev_2d = try viewAs(ple_prev_state_cap, &.{ @intCast(state_len), kh }, .bfloat16);
                        const gvn_2d = try viewAs(ple_tmp_c, &.{ m, kh }, .bfloat16);
                        const prev_src_2d = try resolveColdPlePrev2d(ple_zero_state_hoisted, prev_2d, has_prev, state_len, kh);
                        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, prev_src_2d, gvn_2d, pcat_2d, 1, state_len, m_u32, @intCast(kh));
                        ple_conv_cat_built = true;
                        enc.memoryBarrierBuffers();
                        _ = try qwen4_model.dispatch.encodePleTreeConvAdd(dev, pcache.raw, enc, .{
                            .conv_cat = pcat_2d,
                            .conv_w = pw.conv_w,
                            .tap_idx = prep.tree_ple_taps.?,
                            .gv = try viewAs(ple_tmp_a, &.{ m, kh }, .bfloat16),
                            .stream_in = try viewAs(st.h_cur, &.{ m, kh }, .bfloat16),
                            .out = try viewAs(st.h_nxt, &.{ m, kh }, .bfloat16),
                            .src_rows = state_len + m_u32,
                            .w_nodes = m_u32,
                            .ch = @intCast(kh),
                            .k_size = ple_k_size_u32,
                        });
                    } else {
                        const joined_state_dst = if (can_pingpong_pcs)
                            next_pcs.?
                        else if (can_direct_write_pcs)
                            active_pcs.?
                        else
                            ple_conv_next;
                        _ = try turbonax_hc.encodePleDilatedConvAdd(dev, pcache.raw, enc, .{
                            .prev_state = if (has_prev) active_pcs.? else null,
                            .gvn = ple_tmp_c,
                            .gv = ple_tmp_a,
                            .stream_in = st.h_cur,
                            .conv_w = pw.conv_w,
                            .out = st.h_nxt,
                            .new_state = joined_state_dst,
                        });
                        if (can_pingpong_pcs) {
                            ple_state_written_direct = true;
                            st.ple_conv_updated = true;
                            st.ple_conv_wrote_alt = true;
                        } else if (can_direct_write_pcs) {
                            ple_state_written_direct = true;
                            st.ple_conv_updated = true;
                        }
                    }
                    enc.memoryBarrierBuffers();
                    std.mem.swap(qs.Tensor, &st.h_cur, &st.h_nxt);
                } else {
                    // Generic PLE fallback (no joined key/value matrix, read-only verify with M >= 64, or M > V2_MAX_S).
                    if (st.deferred_write) {
                        try encodeBlockHcWrite(bctx, st.h_cur, br_out, st.inj_cur, st.h_nxt, ple_tmp_a);
                        std.mem.swap(qs.Tensor, &st.h_cur, &st.h_nxt);
                        st.deferred_write = false;
                    }
                    const ple_key_raw_2d = try viewAs(ple_tmp_a, &.{ m, kh }, .bfloat16);
                    // 1) key_raw = emb @ key_proj^T [m, hc*h], val = emb @ value_proj^T [m, h]
                    if (has_joined_kv and m_u32 > step_kernels.DENSE_GEMV_MAX_ROWS) {
                        const pkv = sc.ple_kv.?;
                        try linear_dispatch.encodeLinear(dev, pcache, enc, ple_emb, pw.joined_kv.?, pkv, &ple_emb_cache, lin_sc_ple);
                        enc.memoryBarrierBuffers();
                        try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, pkv, ple_key_raw_2d, m_u32, 5, 0, 4, 2048);
                        try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, pkv, br_out, m_u32, 5, 4, 1, 2048);
                        enc.memoryBarrierBuffers();
                    } else if (profile.ple_kind == .oq4e_affine_q8 and m_u32 >= 1 and m_u32 <= 16 and
                        ple_emb.shape[1] >= 256 and @mod(ple_emb.shape[1], 256) == 0 and
                        model_weights.isAffineQ8G64(pw.key_proj) and
                        model_weights.isAffineQ8G64(pw.value_proj))
                    {
                        _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
                            .x_in = ple_emb,
                            .w_q = pw.key_proj.affine.w_q,
                            .scales = pw.key_proj.affine.scales,
                            .biases = pw.key_proj.affine.biases,
                            .y_out = ple_key_raw_2d,
                        });
                        _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
                            .x_in = ple_emb,
                            .w_q = pw.value_proj.affine.w_q,
                            .scales = pw.value_proj.affine.scales,
                            .biases = pw.value_proj.affine.biases,
                            .y_out = br_out,
                        });
                        enc.memoryBarrierBuffers();
                    } else {
                        try linear_dispatch.encodeLinear(dev, pcache, enc, ple_emb, pw.key_proj, ple_key_raw_2d, &ple_emb_cache, lin_sc_ple);
                        try linear_dispatch.encodeLinear(dev, pcache, enc, ple_emb, pw.value_proj, br_out, &ple_emb_cache, lin_sc_ple);
                        enc.memoryBarrierBuffers();
                    }

                    // 2) key4 = hcGroupNorm(key_raw, norm_key) -> ple_tmp_c, query4 = hcGroupNorm(h_cur, norm_query) -> ple_tmp_a
                    try encodeHcGroupNorm(dev, pcache.raw, enc, ple_tmp_a, pw.norm_key, cfg.rms_norm_eps, ple_tmp_b, ple_tmp_c);
                    try encodeHcGroupNorm(dev, pcache.raw, enc, st.h_cur, pw.norm_query, cfg.rms_norm_eps, ple_tmp_b, ple_tmp_a);

                    // 3) gate = sum_d(key4 * query4) / sqrt(h), g_sig = sigmoid(sign(gate) * sqrt(max(|gate|, 1e-6)))
                    try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, ple_tmp_c, ple_tmp_a, ple_tmp_b, .mul);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.reduceAxis(dev, pcache.raw, enc, ple_tmp_b, ple_gate_sum, 2, .sum, .mlx);
                    enc.memoryBarrierBuffers();
                    const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(h_u32)));
                    _ = try qwen4_model.dispatch.encodePleGateSig(dev, pcache.raw, enc, .{
                        .gate_sum = ple_gate_sum,
                        .g_sig_out = ple_g_sig,
                        .inv_sqrt_h = inv_sqrt_h,
                    });
                    enc.memoryBarrierBuffers();

                    // 4) gv = reshape(g_sig * reshape(val, [m, 1, h]), [m, hc*h]) -> ple_tmp_a
                    const g_sig_3d = try viewAs(ple_g_sig, &.{ m, hc, 1 }, .bfloat16);
                    const val_3d = try viewAs(br_out, &.{ m, 1, h }, .bfloat16);
                    try qs_ops.ops.elemwiseBroadcast(dev, pcache.raw, enc, g_sig_3d, val_3d, ple_tmp_a, .mul);
                    enc.memoryBarrierBuffers();

                    // 5) gvn = reshape(hcGroupNorm(gv, norm_conv), [m, hc*h]) -> ple_tmp_c
                    try encodeHcGroupNorm(dev, pcache.raw, enc, ple_tmp_a, pw.norm_conv, cfg.rms_norm_eps, ple_tmp_b, ple_tmp_c);

                    // 6) Dilated causal depthwise Conv1D + SiLU + residual combine (`h_nxt = h_cur + gv + silu(conv(gvn))`)
                    const ple_prev_state_fb: qs.Tensor = if (active_pcs) |pcs|
                        pcs
                    else
                        ple_zero_state_hoisted.?;

                    if (check_kernels != null and check_kernels.?.ple == .tree_conv) {
                        const state_len: u32 = @intCast(ple_prev_state_fb.shape[1]);
                        const pcat_raw = if (slot_state.verify_capture.?.ple_conv_cat) |pcat|
                            pcat
                        else
                            try scratch.allocTensor(&.{ 1, @as(i32, @intCast(state_len)) + m, kh }, .bfloat16);
                        const pcat_2d = try viewAs(pcat_raw, &.{ @as(i32, @intCast(state_len)) + m, kh }, .bfloat16);
                        const prev_2d = try viewAs(ple_prev_state_fb, &.{ @intCast(state_len), kh }, .bfloat16);
                        const gvn_2d = try viewAs(ple_tmp_c, &.{ m, kh }, .bfloat16);
                        const prev_src_2d = try resolveColdPlePrev2d(ple_zero_state_hoisted, prev_2d, has_prev, state_len, kh);
                        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, prev_src_2d, gvn_2d, pcat_2d, 1, state_len, m_u32, @intCast(kh));
                        ple_conv_cat_built = true;
                        enc.memoryBarrierBuffers();
                        _ = try qwen4_model.dispatch.encodePleTreeConvAdd(dev, pcache.raw, enc, .{
                            .conv_cat = pcat_2d,
                            .conv_w = pw.conv_w,
                            .tap_idx = prep.tree_ple_taps.?,
                            .gv = try viewAs(ple_tmp_a, &.{ m, kh }, .bfloat16),
                            .stream_in = try viewAs(st.h_cur, &.{ m, kh }, .bfloat16),
                            .out = try viewAs(st.h_nxt, &.{ m, kh }, .bfloat16),
                            .src_rows = state_len + m_u32,
                            .w_nodes = m_u32,
                            .ch = @intCast(kh),
                            .k_size = ple_k_size_u32,
                        });
                    } else {
                        const fb_state_len: i32 = @intCast((ple_k_size_u32 -| 1) * ple_dilation);
                        const can_pingpong_fb = !is_readonly_verify and has_prev and
                            next_pcs != null and
                            next_pcs.?.ndim == 3 and
                            next_pcs.?.shape[0] == 1 and
                            next_pcs.?.shape[1] == fb_state_len and
                            next_pcs.?.shape[2] == kh;
                        const can_cold_direct_fb = !is_readonly_verify and !has_prev and
                            active_pcs != null and
                            ple_zero_state_hoisted != null and
                            active_pcs.?.ndim == 3 and
                            active_pcs.?.shape[0] == 1 and
                            active_pcs.?.shape[1] == fb_state_len and
                            active_pcs.?.shape[2] == kh;
                        const fb_prev_in: qs.Tensor = if (can_cold_direct_fb)
                            ple_zero_state_hoisted.?
                        else
                            ple_prev_state_fb;
                        const fb_next_out: qs.Tensor = if (can_pingpong_fb)
                            next_pcs.?
                        else if (can_cold_direct_fb)
                            active_pcs.?
                        else
                            ple_conv_next;
                        _ = try turbonax_hc.encodePleConv(dev, pcache.raw, enc, .{
                            .gvn_in = try viewAs(ple_tmp_c, &.{ 1, m, kh }, .bfloat16),
                            .prev_state = fb_prev_in,
                            .conv_w = pw.conv_w,
                            .gv_in = try viewAs(ple_tmp_a, &.{ 1, m, kh }, .bfloat16),
                            .stream_in = try viewAs(st.h_cur, &.{ 1, m, kh }, .bfloat16),
                            .out = try viewAs(st.h_nxt, &.{ 1, m, kh }, .bfloat16),
                            .next_state = fb_next_out,
                            .dilation = ple_dilation,
                            .has_prev = has_prev,
                        });
                        if (tapInside(slot_state)) |tap| {
                            // The history is the last normalized rows.
                            const first = @as(i32, @intCast(tap.row)) - fb_state_len;
                            const dst = tap.ple_conv orelse return error.InvalidShape;
                            try qs_ops.ops.copyStrided(dev, pcache.raw, enc, try rowsAs(ple_tmp_c, first, &.{ fb_state_len, kh }, .bfloat16), try viewAs(dst, &.{ fb_state_len, kh }, .bfloat16));
                        }
                        if (can_pingpong_fb) {
                            ple_state_written_direct = true;
                            st.ple_conv_updated = true;
                            st.ple_conv_wrote_alt = true;
                        } else if (can_cold_direct_fb) {
                            ple_state_written_direct = true;
                            st.ple_conv_updated = true;
                        }
                    }
                    enc.memoryBarrierBuffers();
                    std.mem.swap(qs.Tensor, &st.h_cur, &st.h_nxt);
                }
                if (is_readonly_verify) {
                    if (!ple_conv_cat_built) {
                        if (slot_state.verify_capture.?.ple_conv_cat) |pcat| {
                            const ple_prev_state_cap: qs.Tensor = if (active_pcs) |pcs|
                                pcs
                            else
                                ple_zero_state_hoisted.?;
                            const state_len: u32 = @intCast(ple_prev_state_cap.shape[1]);
                            const pcat_2d = try viewAs(pcat, &.{ @as(i32, @intCast(state_len)) + m, kh }, .bfloat16);
                            const prev_2d = try viewAs(ple_prev_state_cap, &.{ @intCast(state_len), kh }, .bfloat16);
                            const gvn_2d = try viewAs(ple_tmp_c, &.{ m, kh }, .bfloat16);
                            const prev_src_2d = try resolveColdPlePrev2d(ple_zero_state_hoisted, prev_2d, has_prev, state_len, kh);
                            try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, prev_src_2d, gvn_2d, pcat_2d, 1, state_len, m_u32, @intCast(kh));
                            enc.memoryBarrierBuffers();
                        }
                    }
                } else if (!ple_state_written_direct) {
                    if (active_pcs) |pcs| {
                        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, ple_conv_next, pcs);
                        enc.memoryBarrierBuffers();
                        st.ple_conv_updated = true;
                    }
                }
            }
}

/// Canonical Block 1: Pre-attention HC read (fusing prior layer's deferred post-MLP HC write)
/// plus concurrent DFlash2 target-layer capture (`!mlp_mix`).
fn encodeBlockHcRead(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    hc_attn: model_weights.HcTensorBlock,
    li: usize,
) DataflowError!void {
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const cfg = bctx.cfg;
    const slot_state = bctx.slot_state;
    const sc = bctx.sc;
    const hc_sc = bctx.hc_sc;
    const mixed = sc.mixed;
    const br_out = sc.br_out;
    const m_u32 = bctx.m_u32;
    const h_u32 = bctx.h_u32;
    const h = bctx.h;
    const hc_u32 = bctx.hc_u32;
    const hc = bctx.hc;
    const kh = bctx.kh;
    const is_readonly_verify = bctx.is_readonly_verify;

    const pre_attn_def: ?DeferredHcWrite = if (st.deferred_write) .{
        .prev_out = br_out,
        .prev_inj = st.inj_cur,
        .h_next = st.h_nxt,
    } else null;
    var hc_sc_eff = hc_sc;
    hc_sc_eff.trunk_hc_down = sc.trunk_i8.hc_down;
    hc_sc_eff.trunk_hc_up = sc.trunk_i8.hc_up;
    try encodeHcReadFused(dev, pcache, enc, st.h_cur, hc_attn, cfg.rms_norm_eps, mixed, st.inj_nxt, pre_attn_def, hc_sc_eff);
    if (st.deferred_write) {
        std.mem.swap(qs.Tensor, &st.h_cur, &st.h_nxt);
        st.deferred_write = false;
    }
    std.mem.swap(qs.Tensor, &st.inj_cur, &st.inj_nxt);

    // Optional DFlash2 target-layer trunk feature capture (runs concurrently with Attention/GDN —
    // zero extra barrier because Attention/GDN only reads `mixed` and does not touch `h_cur` or `out_taps`).
    if (slot_state.dflash2_tap) |df2_tap| {
        if (df2_tap.mode != .mlp_mix) {
            if (df2_tap.capturesLayer(@intCast(li))) |tap_slot| {
                if (tap_slot < df2_tap.out_taps.len) {
                    const cap_rows: u32 = @min(m_u32, df2_tap.max_rows);
                    const tail_off: u32 = m_u32 - cap_rows;
                    const cap_i32: i32 = @intCast(cap_rows);
                    const dst_tap = try viewAs(df2_tap.out_taps[tap_slot], &.{ cap_i32, h }, .bfloat16);
                    switch (df2_tap.mode) {
                        .attn_mix => {
                            const src_off_b: usize = @as(usize, tail_off) * @as(usize, h_u32) * 2;
                            const src_tail = try viewAs(try mixed.advanceBytes(src_off_b), &.{ cap_i32, h }, .bfloat16);
                            try qs_ops.ops.copyStrided(dev, pcache.raw, enc, src_tail, dst_tap);
                        },
                        .mean, .sum, .stream0 => {
                            const src_off_b: usize = @as(usize, tail_off) * @as(usize, @intCast(kh)) * 2;
                            const h_tail = try viewAs(try st.h_cur.advanceBytes(src_off_b), &.{ cap_i32, hc, h }, .bfloat16);
                            const tap_m: qwen4_model.dispatch.TargetTapMode = switch (df2_tap.mode) {
                                .mean => .mean,
                                .sum => .sum,
                                .stream0 => .stream0,
                                else => unreachable,
                            };
                            _ = try qwen4_model.dispatch.encodeDflash2TargetTap(dev, pcache.raw, enc, .{
                                .h_streams = h_tail,
                                .tap_out = dst_tap,
                            }, .{
                                .m_rows = cap_rows,
                                .hc_count = hc_u32,
                                .h_dim = h_u32,
                                .num_taps = 1,
                                .tap_idx = 0,
                                .mode = tap_m,
                            });
                        },
                        .mlp_mix => unreachable,
                    }
                    slot_state.dflash2_tap_captured_rows = cap_rows;
                    if (is_readonly_verify) {
                        slot_state.verify_capture.?.dflash2_captured_rows = cap_rows;
                    }
                }
            }
        }
    }
}

/// Computes per-layer transient HINT4L -> INT8 unpack overlap plan (`gu0` split-2 cosched).
fn prepareLayerUnpackOverlap(
    bctx: *const BlockEncodeCtx,
    moe: *const model_weights.MoeTensorBlock,
) LayerUnpackOverlap {
    const sc = bctx.sc;
    const m_u32 = bctx.m_u32;
    const cfg = bctx.cfg;
    const active_route = bctx.active_route;
    const unpack_min_m = bctx.unpack_min_m;
    const inline_s1_eligible = bctx.inline_s1_eligible;
    const inline_s2_eligible = bctx.inline_s2_eligible;

    const transient_h4l: ?Hint4ExpertViews = blk_th4: {
        const h4 = Hint4ExpertViews.from(moe.experts) orelse break :blk_th4 null;
        // Single-owner Coop/unpack floor (matches `buildScratchBufferPlan` and `encodeBlockMoe`):
        // HINT4v2 queries `turbonax_nax_int8.selectHintPromptPath` directly across `512..63488`.
        const eff_min_m: u32 = effectiveHint4CoopMinM(h4.is_v2, unpack_min_m);
        const base_ok = m_u32 >= eff_min_m and
            h4.gu_s_enb != null and h4.dn_s_enb != null and
            sc.coop_tiles != null and hasCoopB256Moe(active_route, m_u32, cfg) and
            sc.r_scores.dtype == .bfloat16 and sc.r_sg.dtype == .bfloat16 and
            sc.lin_sc_h.quant_i8 != null and sc.lin_sc_h.quant_s != null;
        if (!base_ok) break :blk_th4 null;
        if (h4.is_v2) {
            const s1_path = turbonax_nax_int8.selectHintPromptPath(h4.prompt_fmt, .stage1, m_u32) catch break :blk_th4 null;
            const s2_path = turbonax_nax_int8.selectHintPromptPath(h4.prompt_fmt, .stage2, m_u32) catch break :blk_th4 null;
            if (s1_path == .hybrid or s2_path == .hybrid) break :blk_th4 null;
            const v2_s1_ok = (s1_path == .coop_s1_ko32_f2 or s1_path == .coop_s1_ko64_f1) or sc.moe_h4l_gu_i8 != null;
            const v2_s2_ok = (s2_path == .coop_s2_bm32 or s2_path == .coop_s2_bm64) or sc.moe_h4l_dn_i8 != null;
            if (v2_s1_ok and v2_s2_ok) break :blk_th4 h4;
            break :blk_th4 null;
        }
        if ((h4.gu_w_i8 == null or h4.dn_w_i8 == null) and
            ((inline_s2_eligible and h4.dn_w_i8 == null) or sc.moe_h4l_dn_i8 != null) and
            ((inline_s1_eligible and h4.gu_w_i8 == null) or sc.moe_h4l_gu_i8 != null))
        {
            break :blk_th4 h4;
        }
        break :blk_th4 null;
    };
    const use_inline_h4l_s1 = if (transient_h4l) |e| blk_is1: {
        if (e.is_v2) {
            const p = turbonax_nax_int8.selectHintPromptPath(e.prompt_fmt, .stage1, m_u32) catch break :blk_is1 false;
            break :blk_is1 (p == .coop_s1_ko32_f2 or p == .coop_s1_ko64_f1);
        }
        break :blk_is1 (e.gu_w_i8 == null and inline_s1_eligible);
    } else false;
    const use_inline_h4l_s2 = if (transient_h4l) |e| blk_is2: {
        if (e.is_v2) {
            const p = turbonax_nax_int8.selectHintPromptPath(e.prompt_fmt, .stage2, m_u32) catch break :blk_is2 false;
            break :blk_is2 (p == .coop_s2_bm32 or p == .coop_s2_bm64);
        }
        break :blk_is2 (e.dn_w_i8 == null and inline_s2_eligible);
    } else false;
    const gu_unpack_opt: ?OverlapHint4lUnpack = if (transient_h4l) |e|
        if (!use_inline_h4l_s1 and e.gu_w_i8 == null and sc.moe_h4l_gu_i8 != null)
            .{ .w_pack = e.gu_w, .m_scales = e.gu_m, .q_out = sc.moe_h4l_gu_i8.?, .format = e.prompt_fmt }
        else
            null
    else
        null;
    return .{
        .transient_h4l = transient_h4l,
        .use_inline_h4l_s1 = use_inline_h4l_s1,
        .use_inline_h4l_s2 = use_inline_h4l_s2,
        .gu_unpack_opt = gu_unpack_opt,
    };
}

/// Rows `first..first + rows` of a contiguous `[M, ...]` tensor, seen as `dims`.
fn rowsAs(t: qs.Tensor, first: i32, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
    const total: usize = @intCast(if (t.ndim == 4) t.shape[1] else t.shape[0]);
    const off = @as(usize, @intCast(first)) * (t.nbytes() / total);
    const host: ?[*]u8 = if (t.hostPtr()) |p| p + off else null;
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + off, host, dims, dtype);
    if (off + v.nbytes() > t.nbytes()) return error.InvalidShape;
    v.owner = t.owner;
    return v;
}

const GdnLinearIo = struct {
    conv_in: qs.Tensor,
    state_in: qs.Tensor,
    conv_out: qs.Tensor,
    state_out: qs.Tensor,
    pk: qs.Tensor,
    pv: qs.Tensor,
    pg: qs.Tensor,
    conv_replay: qs.Tensor,
};

/// The HINT GDN step and its norm and gate for `rows` consecutive tokens, from `gdn_qkvz` and `mixed` to the rotated
/// input of `out_proj`. Never writes `conv_in` or `state_in`.
fn encodeGdnLinearRows(
    bctx: *const BlockEncodeCtx,
    g: *const model_weights.GdnTensorBlock,
    first: i32,
    rows: i32,
    io: GdnLinearIo,
) DataflowError!void {
    const sc = bctx.sc;
    const weights = bctx.weights;
    const qkvz = try rowsAs(sc.gdn_qkvz.?, first, &.{ rows, 12288 }, .bfloat16);
    _ = try fc_dispatch.encodeGdnStepSplit4VerifyLinear2Disp(bctx.dev, bctx.pcache, bctx.enc, .{
        .step = .{
            .qkv = qkvz,
            .x_in = try rowsAs(sc.mixed, first, &.{ rows, 2048 }, .bfloat16),
            .w_ab = g.in_proj_ab_t.?.raw,
            .conv_state = io.conv_in,
            .state_in = io.state_in,
            .conv_w = g.conv1d_w,
            .a_log = g.a_log_bf16.?,
            .dt_bias = g.dt_bias,
            .q_scale = weights.gdn_q_scale_bf16.?,
            .k_scale = weights.gdn_k_scale_bf16.?,
            .y_out = try rowsAs(sc.gdn_y, first, &.{ 1, rows, 32, 128 }, .bfloat16),
            .pk = io.pk,
            .pv = io.pv,
            .pg = io.pg,
            .conv_in = io.conv_replay,
            .conv_out = io.conv_out,
            .state_out = io.state_out,
        },
        .z_buf = qkvz,
        .norm_w = g.norm_w,
        .x_rot = try rowsAs(sc.lin_sc_gdn.rot_bf16.?, first, &.{ rows, 4096 }, .bfloat16),
        .z_off = 8192,
        .eps = bctx.cfg.rms_norm_eps,
    });
}

/// The tap of this step, if it lies after the first row.
fn tapInside(slot_state: *SlotDataflowState) ?*StateTap {
    const tap = if (slot_state.state_tap) |*t| t else return null;
    return if (tap.row > 0) tap else null;
}

/// Copies the GDN states and conv histories that the step starts from. The caller puts a barrier behind it.
pub fn encodeGdnStateTap(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, slot: *const SlotDataflowState, tap: StateTap) DataflowError!void {
    for (tap.gdn, tap.gdn_conv, 0..) |state, conv, gi| {
        const alt = slot.gdnBufIdx(gi) == 1;
        if (alt and (slot.gdn_states_alt == null or slot.gdn_conv_states_alt == null)) return error.InvalidShape;
        try qs_ops.ops.copyStrided(dev, cache, enc, if (alt) slot.gdn_states_alt.?[gi].raw else slot.gdn_states[gi].raw, state);
        try qs_ops.ops.copyStrided(dev, cache, enc, if (alt) slot.gdn_conv_states_alt.?[gi] else slot.gdn_conv_states[gi], conv);
    }
}

/// Consecutive rows of the fast GDN prompt path. `first` starts a block of 64.
const GdnBlocks = struct {
    first: i32,
    rows: i32,

    /// The blocks of these rows in a scratch tensor. The tensors keep the heads before the blocks, so the rows
    /// before `first` are not a part of the same array: each `GdnBlocks` has an array of its own, one behind the other.
    fn of(self: GdnBlocks, t: qs.Tensor, dim: usize, comptime rows_per_index: i32) qs.Error!qs.Tensor {
        const from = @divExact(self.first, rows_per_index);
        const n = @divTrunc(self.rows + 63, 64) * @divExact(64, rows_per_index);
        var dims: [5]i32 = undefined;
        const nd: usize = @intCast(t.ndim);
        for (dims[0..nd], 0..) |*d, i| d.* = if (i == dim) n else t.shape[i];
        if (from + n > t.shape[dim]) return error.InvalidShape;
        const part = try t.advanceBytes(t.nbytes() / @as(usize, @intCast(t.shape[dim])) * @as(usize, @intCast(from)));
        return viewAs(part, dims[0..nd], t.dtype);
    }

    fn encodePrep(self: GdnBlocks, bctx: *const BlockEncodeCtx, g: *const model_weights.GdnTensorBlock, conv_in: ?qs.Tensor, conv_out: qs.Tensor) DataflowError!void {
        const sc = bctx.sc;
        const ab = try rowsAs(sc.gdn_ab.?, self.first, &.{ 1, self.rows, 64 }, .bfloat16);
        _ = try turbonax_gdn.encodeWyPrepV6(bctx.dev, bctx.pcache.raw, bctx.enc, .{
            .qkv = try rowsAs(sc.gdn_qkvz.?, self.first, &.{ 1, self.rows, 12288 }, .bfloat16),
            .conv_state = conv_in,
            .conv_w = g.conv1d_w,
            .a_in = ab,
            .b_in = ab,
            .a_log = g.a_log,
            .dt_bias = g.dt_bias,
            .q_scale = bctx.weights.gdn_q_scale_bf16.?,
            .k_scale = bctx.weights.gdn_k_scale_bf16.?,
            .w = try self.of(sc.gdn_wy_w.?, 2, 64),
            .u = try self.of(sc.gdn_wy_u.?, 2, 64),
            .a = try self.of(sc.gdn_wy_a.?, 2, 64),
            .g_cum = try self.of(sc.gdn_wy_gcum.?, 2, 64),
            .q_out = try self.of(sc.gdn_wy_q.?, 1, 1),
            .k_out = try self.of(sc.gdn_wy_k.?, 1, 1),
            .conv_out = conv_out,
            .gate_f32 = (bctx.profile.gdn_kind == .oq4e_f32_state),
        });
    }

    fn encodeScan(self: GdnBlocks, bctx: *const BlockEncodeCtx, state_in: ?qs.Tensor, state_out: qs.Tensor) DataflowError!void {
        const sc = bctx.sc;
        _ = try turbonax_gdn.encodeWyStateOutV6Dv8(bctx.dev, bctx.pcache.raw, bctx.enc, .{
            .q = try self.of(sc.gdn_wy_q.?, 1, 1),
            .k = try self.of(sc.gdn_wy_k.?, 1, 1),
            .w = try self.of(sc.gdn_wy_w.?, 2, 64),
            .u = try self.of(sc.gdn_wy_u.?, 2, 64),
            .a = try self.of(sc.gdn_wy_a.?, 2, 64),
            .g_cum = try self.of(sc.gdn_wy_gcum.?, 2, 64),
            .state_in = state_in,
            .y = try rowsAs(sc.gdn_y, self.first, &.{ 1, self.rows, 32, 128 }, .bfloat16),
            .state_out = state_out,
        });
    }
};

/// The whole step in two scans, with the state between them in the tap. A scan keeps its state in F32 from block
/// to block, so the second one must start from F32 as well: with a BF16 slot, only the ends are cast.
fn encodeGdnBlocksWithTap(
    bctx: *const BlockEncodeCtx,
    g: *const model_weights.GdnTensorBlock,
    tap: *const StateTap,
    gdn_idx: usize,
    conv_in: ?qs.Tensor,
    conv_out: qs.Tensor,
    state_in: ?qs.Tensor,
    state_out: qs.Tensor,
) DataflowError!void {
    const dev = bctx.dev;
    const cache = bctx.pcache.raw;
    const enc = bctx.enc;
    const row: i32 = @intCast(tap.row);
    const head: GdnBlocks = .{ .first = 0, .rows = row };
    const rest: GdnBlocks = .{ .first = row, .rows = bctx.m - row };
    const slot_f32 = state_out.dtype == .float32;
    const tap_state = tap.gdn[gdn_idx];
    const mid = if (slot_f32) tap_state else bctx.sc.gdn_state_mid.?;
    // Holds the input until the first scan has ended, then the output of the second.
    const ends_f32 = bctx.sc.gdn_state_next.?;

    // The conv history of the second part is the 3 rows before it, so both parts can be prepared at once.
    var before = try rowsAs(bctx.sc.gdn_qkvz.?, row - 3, &.{ 3, 12288 }, .bfloat16);
    before.shape[1] = 8192;
    try qs_ops.ops.copyStrided(dev, cache, enc, before, try viewAs(tap.gdn_conv[gdn_idx], &.{ 3, 8192 }, .bfloat16));
    if (state_in) |s| if (!slot_f32) try qs_ops.ops.cast(dev, cache, enc, s, ends_f32);
    enc.memoryBarrierBuffers();
    // The first part has no use for its own conv output: the tap already has these rows.
    try head.encodePrep(bctx, g, conv_in, try viewAs(bctx.sc.gdn_state_next_bf16.?, &.{ 1, 3, 8192 }, .bfloat16));
    try rest.encodePrep(bctx, g, try viewAs(tap.gdn_conv[gdn_idx], &.{ 1, 3, 8192 }, .bfloat16), conv_out);
    enc.memoryBarrierBuffers();
    try head.encodeScan(bctx, if (state_in) |s| (if (slot_f32) s else ends_f32) else null, mid);
    enc.memoryBarrierBuffers();
    try rest.encodeScan(bctx, mid, if (slot_f32) state_out else ends_f32);
    if (!slot_f32) {
        try qs_ops.ops.cast(dev, cache, enc, mid, tap_state);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.cast(dev, cache, enc, ends_f32, state_out);
    }
}

/// Canonical Block 2a: Gated DeltaNet (GDN) linear-attention layer driven by `bctx.profile.gdn_kind`.
fn encodeBlockGdn(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    g_ptr: *const model_weights.GdnTensorBlock,
    unpack: *LayerUnpackOverlap,
    li: usize,
) DataflowError!void {
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const prep = bctx.prep;
    const weights = bctx.weights;
    const cfg = bctx.cfg;
    const active_route = bctx.active_route;
    const profile = bctx.profile;
    const slot_state = bctx.slot_state;
    const telemetry = bctx.telemetry;
    const sc = bctx.sc;
    const mixed = sc.mixed;
    const br_out = sc.br_out;
    var lin_sc_h = sc.lin_sc_h;
    lin_sc_h.trunk_i8 = sc.trunk_i8.gdn;
    var lin_sc_gdn = sc.lin_sc_gdn;
    lin_sc_gdn.trunk_i8 = sc.trunk_i8.gdn;
    const m_u32 = bctx.m_u32;
    const m = bctx.m;
    const gdn_hv = bctx.gdn_hv;
    const gdn_hk = bctx.gdn_hk;
    const gdn_dk = bctx.gdn_dk;
    const gdn_conv_k = bctx.gdn_conv_k;
    const has_tnx_gdn = bctx.has_tnx_gdn;
    const has_tnx_gdn_dec_1disp = bctx.has_tnx_gdn_dec_1disp;
    const is_readonly_verify = bctx.is_readonly_verify;
    const is_branching_tree = bctx.is_branching_tree;
    const gdn_qkv = sc.gdn_qkv;
    const gdn_z = sc.gdn_z;
    const gdn_a = sc.gdn_a;
    const gdn_b = sc.gdn_b;
    const gdn_q = sc.gdn_q;
    const gdn_k = sc.gdn_k;
    const gdn_v = sc.gdn_v;
    const gdn_g = sc.gdn_g;
    const gdn_beta = sc.gdn_beta;
    const gdn_y = sc.gdn_y;
    const gdn_gated = sc.gdn_gated;
    const gdn_qkvz = sc.gdn_qkvz;
    const gdn_ab = sc.gdn_ab;
    const gdn_conv_next = sc.gdn_conv_next;
    const gdn_state_next = sc.gdn_state_next;
    const gdn_state_next_bf16 = sc.gdn_state_next_bf16;
    const gu_unpack_opt = unpack.gu_unpack_opt;
    const gdn_idx = st.gdn_idx;

    var attn_cache: linear_dispatch.ActCache = .{};
    const g = g_ptr.*;
    const layer_buf_idx = slot_state.gdnBufIdx(gdn_idx);
    const gdn_st_in = if (layer_buf_idx == 1 and slot_state.gdn_states_alt != null)
        slot_state.gdn_states_alt.?[gdn_idx].raw
    else
        slot_state.gdn_states[gdn_idx].raw;
    const gdn_conv_in = if (layer_buf_idx == 1 and slot_state.gdn_conv_states_alt != null)
        slot_state.gdn_conv_states_alt.?[gdn_idx]
    else
        slot_state.gdn_conv_states[gdn_idx];
    const gdn_st_alt_opt: ?qs.Tensor = if (slot_state.gdn_states_alt) |alt|
        (if (layer_buf_idx == 0) alt[gdn_idx].raw else slot_state.gdn_states[gdn_idx].raw)
    else
        null;
    const gdn_conv_alt_opt: ?qs.Tensor = if (slot_state.gdn_conv_states_alt) |alt|
        (if (layer_buf_idx == 0) alt[gdn_idx] else slot_state.gdn_conv_states[gdn_idx])
    else
        null;
    const use_gdn_1disp = has_tnx_gdn_dec_1disp and
        gdn_st_in.dtype == .bfloat16 and
        gdn_qkvz != null and
        g.in_proj_ab_t != null and g.in_proj_qkvz != null and
        g.a_log_bf16 != null and
        weights.gdn_q_scale_bf16 != null and weights.gdn_k_scale_bf16 != null and
        isHintTrunkLinear(g.out_proj) and
        linearOutDim(g.out_proj) <= @as(i32, @intCast(turbonax_nax_int8.dispatch.MAX_SERVED_NSG4_N)) and
        @mod(linearInDim(g.out_proj), 256) == 0;

    const use_gdn_verify_1disp = is_readonly_verify and
        layerSupportsVerifyGdn(active_route, cfg, weights, &g) and
        (if (is_branching_tree)
            (turbonax_gdn.gdn_unified.isServedTreeTl(m_u32) and prep.tree_gdn_parents != null)
        else
            turbonax_gdn.gdn_unified.isServedVerifyTl(m_u32)) and
        gdn_st_in.dtype == .bfloat16 and
        gdn_qkvz != null and
        gdn_st_alt_opt != null and gdn_conv_alt_opt != null;

    const use_gdn_piece = !is_readonly_verify and
        gdnPieceFirstRows(m_u32) != null and
        layerSupportsVerifyGdn(active_route, cfg, weights, &g) and
        gdn_st_in.dtype == .bfloat16 and
        sc.gdn_piece_pk != null and
        gdn_st_alt_opt != null and gdn_conv_alt_opt != null;

    const use_oq4e_gdn_verify = is_readonly_verify and
        !is_branching_tree and
        profile.gdn_kind == .oq4e_f32_state and
        m_u32 >= 2 and m_u32 <= spec_decode.MAX_VERIFY_TOKENS and
        layerSupportsVerifyGdnOq4e(cfg, &g) and
        gdn_st_in.dtype == .float32 and
        gdn_st_alt_opt != null and gdn_conv_alt_opt != null and
        gdn_gated != null and
        gdn_idx < slot_state.verify_capture.?.oq4e_gdn_qkv.len;

            if (is_readonly_verify and !use_gdn_verify_1disp and !use_oq4e_gdn_verify) {
                return error.VerifyUnsupported;
            }
            // `canTapInside` allows only steps whose layers all take the fast prompt path below.
            if (tapInside(slot_state) != null and (is_readonly_verify or !has_tnx_gdn)) return error.InvalidShape;
            if (use_oq4e_gdn_verify) {
                // Strictly READ-ONLY linear speculative verify GDN on oQ4e (`M = 2..8`):
                // Live `gdn_st_in` / `gdn_conv_in` are NEVER written. Projections are captured
                // into `vc.oq4e_gdn_{qkv,z,b,a}[gdn_idx]` for partial-accept F32 replay, and
                // full-accept final state is written directly into separate `alt` buffers
                // (never aliasing `conv_out == conv_state` or `state_out == state_in`).
                const vc = &slot_state.verify_capture.?;
                const vc_qkv = try viewAs(vc.oq4e_gdn_qkv[gdn_idx], &.{ m, 8192 }, .bfloat16);
                const vc_z = try viewAs(vc.oq4e_gdn_z[gdn_idx], &.{ m, 4096 }, .bfloat16);
                const vc_b = try viewAs(vc.oq4e_gdn_b[gdn_idx], &.{ m, 32 }, .bfloat16);
                const vc_a = try viewAs(vc.oq4e_gdn_a[gdn_idx], &.{ m, 32 }, .bfloat16);
                // oQ4e linear verify has `m_u32 >= 2`; Group4 FC is M=1 only (`fc_dispatch` keeps M>=2 runtime).
                _ = try fc_dispatch.encodeGroup4Q8G64(dev, pcache, enc, .{
                    .x_in = mixed,
                    .m0 = .{ .w_q = g.in_proj_qkv.affine.w_q, .scales = g.in_proj_qkv.affine.scales, .biases = g.in_proj_qkv.affine.biases },
                    .m1 = .{ .w_q = g.in_proj_z.affine.w_q, .scales = g.in_proj_z.affine.scales, .biases = g.in_proj_z.affine.biases },
                    .m2 = .{ .w_q = g.in_proj_b.affine.w_q, .scales = g.in_proj_b.affine.scales, .biases = g.in_proj_b.affine.biases },
                    .m3 = .{ .w_q = g.in_proj_a.affine.w_q, .scales = g.in_proj_a.affine.scales, .biases = g.in_proj_a.affine.biases },
                    .y0 = vc_qkv,
                    .y1 = vc_z,
                    .y2 = vc_b,
                    .y3 = vc_a,
                });
                enc.memoryBarrierBuffers();

                _ = try turbonax_gdn.encodeOq4eDecodeStep(dev, pcache.raw, enc, .{
                    .qkv = vc_qkv,
                    .z_in = vc_z,
                    .b_in = vc_b,
                    .a_in = vc_a,
                    .conv_state = gdn_conv_in,
                    .conv_w = g.conv1d_w,
                    .a_log = g.a_log_bf16.?,
                    .dt_bias = g.dt_bias,
                    .state_in = gdn_st_in,
                    .norm_w = g.norm_w,
                    .conv_out = try viewAs(gdn_conv_alt_opt.?, &.{ 1, 3, 8192 }, .bfloat16),
                    .state_out = gdn_st_alt_opt.?,
                    .out = gdn_gated.?,
                    .eps = cfg.rms_norm_eps,
                });
                telemetry.record(.gdn_step);
                telemetry.record(.sigtab_gate);
                telemetry.record(.affine_small_m);
                enc.memoryBarrierBuffers();

                const gdn_q8_spec: turbonax_nax_bf16.row_exact_qmv.SingleSpec = .{
                    .x_in = gdn_gated.?,
                    .w_q = g.out_proj.affine.w_q,
                    .scales = g.out_proj.affine.scales,
                    .biases = g.out_proj.affine.biases,
                    .y_out = br_out,
                };
                _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, gdn_q8_spec);
                enc.memoryBarrierBuffers();
            } else if (use_gdn_verify_1disp) {
                // Strictly READ-ONLY speculative verify GDN (`encodeGdnStepSplit4VerifyLinear2Disp` linear TL=2..8 or
                // `encodeGdnStepSplit4VerifyTree2Disp` branching tree TL=3..8): live `gdn_conv_in`/`gdn_st_in`
                // are never mutated. Emits replay prework into `vc.gdn_{pk,pv,pg,conv_in}`.
                const vc = &slot_state.verify_capture.?;
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_qkvz.?, gdn_qkvz.?, &attn_cache, lin_sc_h);
                enc.memoryBarrierBuffers();

                const y_rot = lin_sc_gdn.rot_bf16.?;
                const pk_v = try viewAs(vc.gdn_pk[gdn_idx], &.{ m, 16, 128 }, .float32);
                const pv_v = try viewAs(vc.gdn_pv[gdn_idx], &.{ m, 32, 128 }, .float32);
                const pg_v = try viewAs(vc.gdn_pg[gdn_idx], &.{ m, 32, 2 }, .float32);
                const ci_v = try viewAs(vc.gdn_conv_in[gdn_idx], &.{ 3 + m, 8192 }, .bfloat16);
                if (is_branching_tree) {
                    _ = try fc_dispatch.encodeGdnStepSplit4VerifyTree2Disp(dev, pcache, enc, .{
                        .step = .{
                            .qkv = gdn_qkvz.?,
                            .x_in = mixed,
                            .w_ab = g.in_proj_ab_t.?.raw,
                            .conv_state = gdn_conv_in,
                            .state_in = gdn_st_in,
                            .conv_w = g.conv1d_w,
                            .a_log = g.a_log_bf16.?,
                            .dt_bias = g.dt_bias,
                            .q_scale = weights.gdn_q_scale_bf16.?,
                            .k_scale = weights.gdn_k_scale_bf16.?,
                            .parents = prep.tree_gdn_parents.?,
                            .y_out = gdn_y,
                            .pk = pk_v,
                            .pv = pv_v,
                            .pg = pg_v,
                            .conv_in = ci_v,
                        },
                        .z_buf = gdn_qkvz.?,
                        .norm_w = g.norm_w,
                        .x_rot = y_rot,
                        .z_off = 8192,
                        .eps = cfg.rms_norm_eps,
                    });
                    st.vc_gdn_full_accept = false;
                } else {
                    try encodeGdnLinearRows(bctx, &g, 0, m, .{
                        .conv_in = gdn_conv_in,
                        .state_in = gdn_st_in,
                        .conv_out = gdn_conv_alt_opt.?,
                        .state_out = gdn_st_alt_opt.?,
                        .pk = pk_v,
                        .pv = pv_v,
                        .pg = pg_v,
                        .conv_replay = ci_v,
                    });
                }
                telemetry.record(.gdn_step);
                enc.memoryBarrierBuffers();
                try encodeHintOutProjGemv(dev, pcache, enc, y_rot, g.out_proj, br_out);
                enc.memoryBarrierBuffers();
            } else if (!is_readonly_verify and has_tnx_gdn and g.in_proj_qkvz != null and g.in_proj_ab != null and
                weights.gdn_q_scale_bf16 != null and weights.gdn_k_scale_bf16 != null)
            {
                // Fast composable `turbonax_gdn` WY chunked prefill path (`#42` on turbonax main).
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_qkvz.?, gdn_qkvz.?, &attn_cache, lin_sc_h);
                if (g.in_proj_ab_t) |ab_t| {
                    // Match plugin `mlx_matmul(mixed, joined_ab [2048, 64])` (NN, `.mlx` NAX order) 0-ULP.
                    try qs_ops.ops.bf16GemmNn(dev, pcache.raw, enc, mixed, ab_t.raw, gdn_ab.?, .mlx);
                } else {
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_ab.?, gdn_ab.?, &attn_cache, lin_sc_h);
                }
                enc.memoryBarrierBuffers();

                const conv_in_opt: ?qs.Tensor = if (slot_state.kv_pos > 0)
                    try viewAs(gdn_conv_in, &.{ 1, 3, 8192 }, .bfloat16)
                else
                    null;
                const conv_out_dst = if (gdn_conv_alt_opt) |ca|
                    try viewAs(ca, &.{ 1, 3, 8192 }, .bfloat16)
                else
                    gdn_conv_next.?;
                const state_in_opt: ?qs.Tensor = if (slot_state.kv_pos > 0) gdn_st_in else null;
                const state_out_dst = if (gdn_st_alt_opt) |sa|
                    sa
                else if (gdn_st_in.dtype == .bfloat16)
                    gdn_state_next_bf16.?
                else
                    gdn_state_next.?;
                const whole: GdnBlocks = .{ .first = 0, .rows = m };
                if (tapInside(slot_state)) |tap| {
                    try encodeGdnBlocksWithTap(bctx, &g, tap, gdn_idx, conv_in_opt, conv_out_dst, state_in_opt, state_out_dst);
                } else {
                    try whole.encodePrep(bctx, &g, conv_in_opt, conv_out_dst);
                    enc.memoryBarrierBuffers();
                    try whole.encodeScan(bctx, state_in_opt, state_out_dst);
                }
                telemetry.record(.gdn_step);
                enc.memoryBarrierBuffers();

                if (gdn_st_alt_opt != null and gdn_conv_alt_opt != null) {
                    markGdnWroteAlt(&st.gdn_wrote_alt, gdn_idx);
                } else {
                    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, try viewAs(gdn_conv_next.?, &.{ 3, 8192 }, .bfloat16), gdn_conv_in);
                    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, state_out_dst, gdn_st_in);
                }

                if (isHintTrunkLinear(g.out_proj)) {
                    const yq = lin_sc_gdn.quant_i8.?;
                    const ys = lin_sc_gdn.quant_s.?;
                    _ = try fc_dispatch.encodeGdnNormGateUnifiedQuant(dev, pcache, enc, .{
                        .y_in = gdn_y,
                        .z_buf = gdn_qkvz.?,
                        .norm_w = g.norm_w,
                        .xq_out = yq,
                        .xs_out = ys,
                        .z_off = 8192,
                        .eps = cfg.rms_norm_eps,
                    });
                    const out_i8 = try resolveHintTrunkI8(dev, pcache.raw, enc, g.out_proj, sc.trunk_i8.gdn);
                    enc.memoryBarrierBuffers();
                    if (!unpack.gu_half0_unpacked) {
                        if (gu_unpack_opt) |gu| if (canSplitHint4lHalf(gu.w_pack, gu.m_scales) and
                            gu.q_out.byteOffset() >= sc.hc_phase_end and
                            tensorsDisjoint(gu.q_out, yq) and
                            tensorsDisjoint(gu.q_out, ys) and
                            tensorsDisjoint(gu.q_out, br_out))
                        {
                            try encodeHint4lUnpackHalf(dev, pcache.raw, enc, gu, 0, .win1_oproj_gu_half0);
                            unpack.gu_half0_unpacked = true;
                        };
                    }
                    const out_n: u32 = @intCast(out_i8.w_q.shape[0]);
                    const out_k: u32 = @intCast(out_i8.w_q.shape[1]);
                    if (dev.info.supportsNax() and
                        m_u32 >= turbonax_dense_int8.dense_fold.MIN_M and
                        m_u32 <= turbonax_dense_int8.dense_fold.MAX_M and
                        turbonax_dense_int8.dense_fold.isSupportedShape(out_n, out_k))
                    {
                        _ = try turbonax_dense_int8.encodeDenseFold(dev, pcache.raw, enc, .{
                            .x = yq,
                            .w = out_i8.w_q,
                            .xs = ys,
                            .ws = out_i8.w_s,
                            .y = br_out,
                            .schedule = .auto,
                        });
                    } else {
                        _ = try turbonax_nax_int8.generic_dispatch.encodeDense(dev, pcache.raw, enc, .dense_bm64, .{ .x_q = yq, .x_scales = ys }, .{
                            .i8_b256f = .{ .w_q = out_i8.w_q, .w_s = out_i8.w_s },
                        }, .none, br_out);
                    }
                } else {
                    // Strided `z_off=8192` directly on joined `gdn_qkvz` eliminates `stridedSliceCopyBf16 + barrier`!
                    const gdn_y_3d = try viewAs(gdn_y, &.{ m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
                    const gdn_gated_3d = try viewAs(gdn_gated.?, &.{ m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
                    _ = try fc_dispatch.encodeGdnNormGateUnifiedBf16(dev, pcache, enc, .{
                        .y_in = gdn_y_3d,
                        .z_buf = gdn_qkvz.?,
                        .norm_w = g.norm_w,
                        .y_out = gdn_gated_3d,
                        .z_off = 8192,
                        .eps = cfg.rms_norm_eps,
                    });
                    if (profile.recordsSigtabTelemetry()) telemetry.record(.sigtab_gate);
                    enc.memoryBarrierBuffers();
                    var out_cache: linear_dispatch.ActCache = .{};
                    try linear_dispatch.encodeLinear(dev, pcache, enc, gdn_gated.?, g.out_proj, br_out, &out_cache, lin_sc_gdn);
                }
                enc.memoryBarrierBuffers();
            } else if (!is_readonly_verify and use_gdn_1disp) {
                // Fast GDN decode path (1 or 8 rows + joined QKVZ + ping-pong BF16 state):
                // 1) in_proj_qkvz and the gate inputs -> 2) encodeGdnDecodeStep -> 3) out_proj encodeGemv.
                // Both forms of 1) add the gate inputs in the order of verify, so a check step has
                // these bits (#84). `encodeRotAndAb` adds them in another order.
                const a_out = try viewAs(gdn_a.?, &.{ 1, m, @intCast(gdn_hv) }, .bfloat16);
                const b_out = try viewAs(gdn_b.?, &.{ 1, m, @intCast(gdn_hv) }, .bfloat16);
                switch (try gdnInRoute(&g, m_u32)) {
                    .inline_rot_m1 => {
                        const qkvz = g.in_proj_qkvz.?.hint8;
                        _ = try fc_dispatch.encodeGdnInInlineRot(dev, pcache, enc, .{
                            .x = mixed,
                            .w_q = qkvz.w_q,
                            .w_s = qkvz.w_s,
                            .w_ab = g.in_proj_ab_t.?.raw,
                            .qkvz_out = gdn_qkvz.?,
                            .a_out = a_out,
                            .b_out = b_out,
                        });
                    },
                    .rot_first_m1 => {
                        const qkvz = g.in_proj_qkvz.?.hint_v2;
                        const x_rot = lin_sc_h.rot_bf16.?;
                        _ = try fc_dispatch.encodeGdnInRotFirst(dev, pcache, enc, .{
                            .format = linear_dispatch.hintTrunkFormat(qkvz.format) orelse return error.UnsupportedLinearLayout,
                            .x = mixed,
                            .w_q = qkvz.w_q,
                            .w_ms = qkvz.w_m,
                            .w_s = qkvz.w_s,
                            .w_ab = g.in_proj_ab_t.?.raw,
                            .x_rot = x_rot,
                            .qkvz_out = gdn_qkvz.?,
                            .a_out = a_out,
                            .b_out = b_out,
                        });
                        attn_cache.x_rot_bf16 = x_rot;
                    },
                    .rot_and_ab_gemv => {
                        const x_rot = lin_sc_h.rot_bf16.?;
                        _ = try turbonax_gdn.encodeRotAndAbParity(dev, pcache.raw, enc, .{
                            .x = mixed,
                            .w_ab = g.in_proj_ab_t.?.raw,
                            .x_rot = x_rot,
                            .a_out = a_out,
                            .b_out = b_out,
                        });
                        attn_cache.x_rot_bf16 = x_rot;
                        enc.memoryBarrierBuffers();
                        try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_qkvz.?, gdn_qkvz.?, &attn_cache, lin_sc_h);
                    },
                }
                enc.memoryBarrierBuffers();

                const y_rot = lin_sc_gdn.rot_bf16.?;
                const conv_out_dst = gdn_conv_alt_opt orelse try viewAs(gdn_conv_next.?, &.{ 3, 8192 }, .bfloat16);
                const state_out_dst = gdn_st_alt_opt orelse (if (gdn_st_in.dtype == .bfloat16) gdn_state_next_bf16.? else gdn_state_next.?);
                _ = try fc_dispatch.encodeGdnDecodeStep(dev, pcache, enc, .{
                    .step = .{
                        .qkv = gdn_qkvz.?,
                        .a_in = gdn_a.?,
                        .b_in = gdn_b.?,
                        .conv_state = gdn_conv_in,
                        .state_in = gdn_st_in,
                        .conv_w = g.conv1d_w,
                        .a_log = g.a_log_bf16.?,
                        .dt_bias = g.dt_bias,
                        .q_scale = weights.gdn_q_scale_bf16.?,
                        .k_scale = weights.gdn_k_scale_bf16.?,
                        .y_out = gdn_y,
                        .conv_out = conv_out_dst,
                        .state_out = state_out_dst,
                        .a_off = 0,
                        .b_off = 0,
                    },
                    .z_buf = gdn_qkvz.?,
                    .norm_w = g.norm_w,
                    .out = y_rot,
                    .epilogue = .fwht256_rot,
                    .z_off = 8192,
                    .eps = cfg.rms_norm_eps,
                });
                telemetry.record(.gdn_step);
                enc.memoryBarrierBuffers();

                if (gdn_st_alt_opt != null and gdn_conv_alt_opt != null) {
                    markGdnWroteAlt(&st.gdn_wrote_alt, gdn_idx);
                } else {
                    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, conv_out_dst, gdn_conv_in);
                    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, state_out_dst, gdn_st_in);
                    enc.memoryBarrierBuffers();
                }

                try encodeHintOutProjGemv(dev, pcache, enc, y_rot, g.out_proj, br_out);
                enc.memoryBarrierBuffers();
            } else if (use_gdn_piece) {
                // The rows get the bits of decode. Two launches end in the live buffers, one ends in the other pair.
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_qkvz.?, gdn_qkvz.?, &attn_cache, lin_sc_h);
                enc.memoryBarrierBuffers();
                const first: i32 = @intCast(gdnPieceFirstRows(m_u32).?);
                try encodeGdnLinearRows(bctx, &g, 0, first, .{
                    .conv_in = gdn_conv_in,
                    .state_in = gdn_st_in,
                    .conv_out = gdn_conv_alt_opt.?,
                    .state_out = gdn_st_alt_opt.?,
                    .pk = sc.gdn_piece_pk.?,
                    .pv = sc.gdn_piece_pv.?,
                    .pg = sc.gdn_piece_pg.?,
                    .conv_replay = sc.gdn_piece_conv_in.?,
                });
                enc.memoryBarrierBuffers();
                if (first < m) {
                    const rest = m - first;
                    try encodeGdnLinearRows(bctx, &g, first, rest, .{
                        .conv_in = gdn_conv_alt_opt.?,
                        .state_in = gdn_st_alt_opt.?,
                        .conv_out = gdn_conv_in,
                        .state_out = gdn_st_in,
                        .pk = try viewAs(sc.gdn_piece_pk.?, &.{ rest, 16, 128 }, .float32),
                        .pv = try viewAs(sc.gdn_piece_pv.?, &.{ rest, 32, 128 }, .float32),
                        .pg = try viewAs(sc.gdn_piece_pg.?, &.{ rest, 32, 2 }, .float32),
                        .conv_replay = try viewAs(sc.gdn_piece_conv_in.?, &.{ 3 + rest, 8192 }, .bfloat16),
                    });
                    enc.memoryBarrierBuffers();
                } else {
                    markGdnWroteAlt(&st.gdn_wrote_alt, gdn_idx);
                }
                telemetry.record(.gdn_step);
                try encodeHintOutProjGemv(dev, pcache, enc, lin_sc_gdn.rot_bf16.?, g.out_proj, br_out);
                enc.memoryBarrierBuffers();
            } else {
                const fits_oq4e_gdn_dec = profile.gdn_kind == .oq4e_f32_state and
                    m_u32 <= OQ4E_FUSED_MAX_ROWS and
                    layerFitsOq4eGdn(&g);
                const use_gdn_small_pre = profile.gdn_kind == .hint8_bf16_state and
                    m_u32 > step_kernels.DENSE_GEMV_MAX_ROWS and
                    m_u32 < turbonax_gdn.wy_prep.MIN_SEQ_LEN and
                    gdn_qkvz != null and gdn_ab != null and
                    g.in_proj_qkvz != null and g.in_proj_ab_t != null and
                    isHintTrunkLinear(g.out_proj);

                if (use_gdn_small_pre) {
                    const gdn_q_t = gdn_q.?;
                    const gdn_k_t = gdn_k.?;
                    const gdn_v_t = gdn_v.?;
                    const gdn_g_t = gdn_g.?;
                    const gdn_beta_t = gdn_beta.?;
                    // Match plugin's `13 <= M <= 63` non-WY GDN prefill path (`gdn.zig:3233,3360`):
                    // joined `in_proj_qkvz` + `in_proj_ab_t` NN (`.mlx`) -> strided MLX-BF16-sigmoid
                    // conv/SiLU/QK-norm + F32 linear decay (`msv_log1p`) / beta -> `.stock`
                    // `encodeGdnStock` (direct BF16/F32 state, zero cast, 0-ULP vs `gated_delta.fmt.metal`) ->
                    // `fc_dispatch.encodeGdnNormGateUnifiedQuant` -> `encodeDenseNarrow` / `encodeDenseFold`.
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_qkvz.?, gdn_qkvz.?, &attn_cache, lin_sc_h);
                    try qs_ops.ops.bf16GemmNn(dev, pcache.raw, enc, mixed, g.in_proj_ab_t.?.raw, gdn_ab.?, .mlx);
                    enc.memoryBarrierBuffers();

                    _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(dev, pcache.raw, enc, .{
                        .qkv_in = gdn_qkvz.?,
                        .conv_w = g.conv1d_w,
                        .conv_state_io = gdn_conv_in,
                        .q_out = gdn_q_t,
                        .k_out = gdn_k_t,
                        .v_out = gdn_v_t,
                        .m_rows = m_u32,
                        .hk = gdn_hk,
                        .hv = gdn_hv,
                        .dk = gdn_dk,
                        .conv_k = gdn_conv_k,
                        .eps = cfg.rms_norm_eps,
                        .qkv_stride = 12288,
                    });
                    _ = try qwen4_model.dispatch.encodeGdnDecayBetaLinear(dev, pcache.raw, enc, .{
                        .a_in = gdn_ab.?,
                        .b_in = gdn_ab.?,
                        .a_log = g.a_log,
                        .dt_bias = g.dt_bias,
                        .g_out = gdn_g_t,
                        .beta_out = gdn_beta_t,
                        .m_rows = m_u32,
                        .hv = gdn_hv,
                        .a_stride = 64,
                        .b_stride = 64,
                        .b_off = 32,
                    });
                    enc.memoryBarrierBuffers();

                    _ = try qwen4_model.dispatch.encodeGdnStock(dev, pcache.raw, enc, .{
                        .q_in = gdn_q_t,
                        .k_in = gdn_k_t,
                        .v_in = gdn_v_t,
                        .g_in = gdn_g_t,
                        .beta_in = gdn_beta_t,
                        .state_io = gdn_st_in,
                        .y_out = gdn_y,
                        .m_rows = m_u32,
                        .hk = gdn_hk,
                        .hv = gdn_hv,
                    });
                    telemetry.record(.gdn_step);
                    enc.memoryBarrierBuffers();

                    const yq = lin_sc_gdn.quant_i8.?;
                    const ys = lin_sc_gdn.quant_s.?;
                    _ = try fc_dispatch.encodeGdnNormGateUnifiedQuant(dev, pcache, enc, .{
                        .y_in = gdn_y,
                        .z_buf = gdn_qkvz.?,
                        .norm_w = g.norm_w,
                        .xq_out = yq,
                        .xs_out = ys,
                        .z_off = 8192,
                        .eps = cfg.rms_norm_eps,
                    });
                    const out_i8 = try resolveHintTrunkI8(dev, pcache.raw, enc, g.out_proj, sc.trunk_i8.gdn);
                    enc.memoryBarrierBuffers();
                    const out_n: u32 = @intCast(out_i8.w_q.shape[0]);
                    const out_k: u32 = @intCast(out_i8.w_q.shape[1]);
                    if (dev.info.supportsNax() and
                        m_u32 >= turbonax_dense_int8.dense_narrow.MIN_M and
                        m_u32 <= turbonax_dense_int8.dense_narrow.MAX_M and
                        turbonax_dense_int8.dense_narrow.isSupportedShape(out_n, out_k))
                    {
                        _ = try turbonax_dense_int8.encodeDenseNarrow(dev, pcache.raw, enc, .{
                            .xq = yq,
                            .wq = out_i8.w_q,
                            .xs = ys,
                            .ws = out_i8.w_s,
                            .y = br_out,
                            .xs_blk_major = true,
                        });
                    } else if (dev.info.supportsNax() and
                        m_u32 >= turbonax_dense_int8.dense_fold.MIN_M and
                        m_u32 <= turbonax_dense_int8.dense_fold.MAX_M and
                        turbonax_dense_int8.dense_fold.isSupportedShape(out_n, out_k))
                    {
                        _ = try turbonax_dense_int8.encodeDenseFold(dev, pcache.raw, enc, .{
                            .x = yq,
                            .w = out_i8.w_q,
                            .xs = ys,
                            .ws = out_i8.w_s,
                            .y = br_out,
                            .schedule = .auto,
                        });
                    } else {
                        const core = linear_dispatch.denseCoreFor(m_u32, out_n);
                        _ = try turbonax_nax_int8.generic_dispatch.encodeDense(dev, pcache.raw, enc, core, .{ .x_q = yq, .x_scales = ys }, .{
                            .i8_b256f = .{ .w_q = out_i8.w_q, .w_s = out_i8.w_s },
                        }, .none, br_out);
                    }
                    enc.memoryBarrierBuffers();
                } else if (!is_readonly_verify and fits_oq4e_gdn_dec and
                    gdn_st_in.dtype == .float32 and
                    g.a_log_bf16 != null and sc.gdn_conv_next != null)
                {
                    // Fused oQ4e GDN decode (1..16 rows): `gdn_conv_states_alt`/`gdn_states_alt` ping-pong
                    // (zero `copyStrided`), bit-exact with Stock MLX 0.33.0.
                    const oq4e_pingpong = (gdn_conv_alt_opt != null and gdn_st_alt_opt != null);
                    try encodeOq4eGdnDecodeBlock(dev, pcache, enc, mixed, g, gdn_conv_in, gdn_st_in, .{
                        .qkv = gdn_qkv.?,
                        .z = gdn_z.?,
                        .b = gdn_b.?,
                        .a = gdn_a.?,
                        .conv_next = sc.gdn_conv_next.?,
                        .gated = gdn_gated.?,
                        .conv_out_alt = if (oq4e_pingpong) gdn_conv_alt_opt else null,
                        .state_out_alt = if (oq4e_pingpong) gdn_st_alt_opt else null,
                        .qkvab_joined = sc.gdn_qkvab_m1,
                    }, br_out, cfg.rms_norm_eps);
                    if (oq4e_pingpong) {
                        markGdnWroteAlt(&st.gdn_wrote_alt, gdn_idx);
                    }
                    telemetry.record(.gdn_step);
                    telemetry.record(.sigtab_gate);
                    telemetry.record(.affine_small_m);
                    enc.memoryBarrierBuffers();
                } else {
                const gdn_qkv_t = gdn_qkv.?;
                const gdn_z_t = gdn_z.?;
                const gdn_a_t = gdn_a.?;
                const gdn_b_t = gdn_b.?;
                const gdn_q_t = gdn_q.?;
                const gdn_k_t = gdn_k.?;
                const gdn_v_t = gdn_v.?;
                const gdn_g_t = gdn_g.?;
                const gdn_beta_t = gdn_beta.?;
                const gdn_gated_t = gdn_gated.?;
                if (m_u32 <= step_kernels.DENSE_GEMV_MAX_ROWS and g.in_proj_ab_t != null and isHintTrunkLinear(g.in_proj_qkv)) {
                    const x_rot = lin_sc_h.rot_bf16.?;
                    _ = try turbonax_gdn.encodeRotAndAbParity(dev, pcache.raw, enc, .{
                        .x = mixed,
                        .w_ab = g.in_proj_ab_t.?.raw,
                        .x_rot = x_rot,
                        .a_out = try viewAs(gdn_a_t, &.{ 1, m, @intCast(gdn_hv) }, .bfloat16),
                        .b_out = try viewAs(gdn_b_t, &.{ 1, m, @intCast(gdn_hv) }, .bfloat16),
                    });
                    attn_cache.x_rot_bf16 = x_rot;
                    enc.memoryBarrierBuffers();
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_qkv, gdn_qkv_t, &attn_cache, lin_sc_h);
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_z, gdn_z_t, &attn_cache, lin_sc_h);
                    enc.memoryBarrierBuffers();
                } else {
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_qkv, gdn_qkv_t, &attn_cache, lin_sc_h);
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_z, gdn_z_t, &attn_cache, lin_sc_h);
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_a, gdn_a_t, &attn_cache, lin_sc_h);
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_b, gdn_b_t, &attn_cache, lin_sc_h);
                    enc.memoryBarrierBuffers();
                }

                // oQ4e has no fused path for 17 to 63 rows, nor for a decode step of a BF16 pack.
                if (active_route != .oq4e or fits_oq4e_gdn_dec or has_tnx_gdn) {
                    try guardSlowFallback(.gdn_scalar_fallback, cfg, li, m_u32, active_route, "decode_prefill_scalar_gdn");
                }
                _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(dev, pcache.raw, enc, .{
                    .qkv_in = gdn_qkv_t,
                    .conv_w = g.conv1d_w,
                    .conv_state_io = gdn_conv_in,
                    .q_out = gdn_q_t,
                    .k_out = gdn_k_t,
                    .v_out = gdn_v_t,
                    .m_rows = m_u32,
                    .hk = gdn_hk,
                    .hv = gdn_hv,
                    .dk = gdn_dk,
                    .conv_k = gdn_conv_k,
                    .eps = cfg.rms_norm_eps,
                });
                _ = try qwen4_model.dispatch.encodeGdnDecayBeta(dev, pcache.raw, enc, .{
                    .a_in = gdn_a_t,
                    .b_in = gdn_b_t,
                    .a_log = g.a_log,
                    .dt_bias = g.dt_bias,
                    .g_out = gdn_g_t,
                    .beta_out = gdn_beta_t,
                    .m_rows = m_u32,
                    .hv = gdn_hv,
                    .gate_f32 = (profile.gdn_kind == .oq4e_f32_state),
                });
                const gdn_chunk_st = if (gdn_st_in.dtype == .bfloat16) blk_st: {
                    const st_f32 = gdn_state_next.?;
                    try qs_ops.ops.cast(dev, pcache.raw, enc, gdn_st_in, st_f32);
                    break :blk_st st_f32;
                } else gdn_st_in;
                enc.memoryBarrierBuffers();

                _ = try turbonax_gdn.encodeGdnChunk(dev, pcache.raw, enc, .{
                    .q_in = gdn_q_t,
                    .k_in = gdn_k_t,
                    .v_in = gdn_v_t,
                    .g_in = gdn_g_t,
                    .beta_in = gdn_beta_t,
                    .state_io = gdn_chunk_st,
                    .y_out = gdn_y,
                });
                telemetry.record(.gdn_step);
                enc.memoryBarrierBuffers();
                if (gdn_st_in.dtype == .bfloat16) {
                    try qs_ops.ops.cast(dev, pcache.raw, enc, gdn_chunk_st, gdn_st_in);
                    enc.memoryBarrierBuffers();
                }

                // GDN Norm + Gate + out_proj (fused INT8 epilogue on 35B HINT8, general BF16 norm_gate + encodeLinear otherwise)
                const gdn_y_3d = try viewAs(gdn_y, &.{ m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
                if (isHintTrunkLinear(g.out_proj) and m_u32 <= step_kernels.DENSE_GEMV_MAX_ROWS and
                    linearOutDim(g.out_proj) <= @as(i32, @intCast(turbonax_nax_int8.dispatch.MAX_SERVED_NSG4_N)) and
                    @mod(linearInDim(g.out_proj), 256) == 0)
                {
                    const y_rot = lin_sc_gdn.rot_bf16.?;
                    _ = try fc_dispatch.encodeGdnNormGateUnifiedRot(dev, pcache, enc, .{
                        .y_in = gdn_y_3d,
                        .z_buf = gdn_z_t,
                        .norm_w = g.norm_w,
                        .x_rot_out = y_rot,
                        .z_off = 0,
                        .eps = cfg.rms_norm_eps,
                    });
                    enc.memoryBarrierBuffers();
                    try encodeHintOutProjGemv(dev, pcache, enc, y_rot, g.out_proj, br_out);
                } else {
                    const gdn_z_3d = try viewAs(gdn_z_t, &.{ m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
                    const gdn_gated_3d = try viewAs(gdn_gated_t, &.{ m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
                    _ = try fc_dispatch.encodeGdnNormGateUnifiedBf16(dev, pcache, enc, .{
                        .y_in = gdn_y_3d,
                        .z_buf = gdn_z_3d,
                        .norm_w = g.norm_w,
                        .y_out = gdn_gated_3d,
                        .z_off = 0,
                        .eps = cfg.rms_norm_eps,
                    });
                    if (profile.recordsSigtabTelemetry()) telemetry.record(.sigtab_gate);
                    enc.memoryBarrierBuffers();
                    var out_cache: linear_dispatch.ActCache = .{};
                    try linear_dispatch.encodeLinear(dev, pcache, enc, gdn_gated_t, g.out_proj, br_out, &out_cache, lin_sc_gdn);
                    if (profile.usesOq4eAffine() and m_u32 <= 16) {
                        if (g.out_proj == .q4_g64) telemetry.record(.q4_row_inv) else if (g.out_proj == .affine) telemetry.record(.affine_small_m);
                    }
                }
                enc.memoryBarrierBuffers();
                }
            }
            st.gdn_idx += 1;
}

/// Canonical Block 2b: Full-Attention + QSA layer driven by `bctx.profile.qsa_kind`.
fn encodeBlockFullAttn(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    f_ptr: *const model_weights.FullAttnTensorBlock,
    unpack: *LayerUnpackOverlap,
    li: usize,
) DataflowError!void {
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const scratch = bctx.scratch;
    const prep = bctx.prep;
    const weights = bctx.weights;
    const cfg = bctx.cfg;
    const active_route = bctx.active_route;
    const profile = bctx.profile;
    const slot_state = bctx.slot_state;
    const telemetry = bctx.telemetry;
    const sc = bctx.sc;
    const mixed = sc.mixed;
    const br_out = sc.br_out;
    var lin_sc_h = sc.lin_sc_h;
    lin_sc_h.trunk_i8 = sc.trunk_i8.attn;
    var lin_sc_attn = sc.lin_sc_attn;
    lin_sc_attn.trunk_i8 = sc.trunk_i8.attn;
    const m_u32 = bctx.m_u32;
    const m = bctx.m;
    const hq = bctx.hq;
    const hkv = bctx.hkv;
    const hd = bctx.hd;
    const q_tot = bctx.q_tot;
    const kv_tot = bctx.kv_tot;
    const qsa_nb = bctx.qsa_nb;
    const qsa_nh = bctx.qsa_nh;
    const qsa_hd = bctx.qsa_hd;
    const qsa_qk_dim = bctx.qsa_qk_dim;
    const qsa_q_dim = bctx.qsa_q_dim;
    const qsa_blk_sz = bctx.qsa_blk_sz;
    const qsa_rope_dim = bctx.qsa_rope_dim;
    const qsa_l_pad_cap = bctx.qsa_l_pad_cap;
    const total_kv = bctx.total_kv;
    const sdpa_scale = bctx.sdpa_scale;
    const rotary_dim = bctx.rotary_dim;
    const is_readonly_verify = bctx.is_readonly_verify;
    const is_branching_tree = bctx.is_branching_tree;
    const check_kernels = bctx.check_kernels;
    const attn_q_full = sc.attn_q_full;
    const attn_q_raw = sc.attn_q_raw;
    const attn_q_gate = sc.attn_q_gate;
    const attn_q_norm = sc.attn_q_norm;
    const attn_q_rot = sc.attn_q_rot;
    const attn_k_raw = sc.attn_k_raw;
    const attn_k_norm = sc.attn_k_norm;
    const attn_k_rot = sc.attn_k_rot;
    const attn_v_raw = sc.attn_v_raw;
    const attn_sdpa = sc.attn_sdpa;
    const attn_mhd = sc.attn_mhd;
    const attn_gated = sc.attn_gated;
    const attn_sig_g = sc.attn_sig_g;
    const qsa_qk_raw = sc.qsa_qk_raw;
    const qsa_q_raw = sc.qsa_q_raw;
    const qsa_q_norm = sc.qsa_q_norm;
    const qsa_q_rot = sc.qsa_q_rot;
    const qsa_k_raw = sc.qsa_k_raw;
    const qsa_cat_k = sc.qsa_cat_k;
    const qsa_scores = sc.qsa_scores;
    const qsa_ids = sc.qsa_ids;
    const qsa_pacc = sc.qsa_pacc;
    const qsa_pml = sc.qsa_pml;
    const qsa_pos_i32 = sc.qsa_pos_i32;
    const qsa_q_q = sc.qsa_q_q;
    const qsa_q_s = sc.qsa_q_s;
    const qsa_k_pool_q = sc.qsa_k_pool_q;
    const qsa_k_pool_s = sc.qsa_k_pool_s;
    const qsa_kv_part = sc.qsa_kv_part;
    const qsa_k_mu = sc.qsa_k_mu;
    const qsa_vm = sc.qsa_vm;
    const qsa_kv_kq = sc.qsa_kv_kq;
    const qsa_kv_vq = sc.qsa_kv_vq;
    const qsa_kv_ks = sc.qsa_kv_ks;
    const qsa_attn_qq = sc.qsa_attn_qq;
    const qsa_attn_qs = sc.qsa_attn_qs;
    const gu_unpack_opt = unpack.gu_unpack_opt;
    const full_idx = st.full_idx;

    var attn_cache: linear_dispatch.ActCache = .{};
    const f = f_ptr.*;
    if (linearOutDim(f.idx_qk) != qsa_qk_dim) return error.InvalidShape;
    const kv_k_dst = slot_state.kv_k_caches[full_idx];
    const kv_v_dst = slot_state.kv_v_caches[full_idx];
    const tail_len: u32 = if (full_idx < slot_state.qsa_k_tail_lens.len) slot_state.qsa_k_tail_lens[full_idx] else 0;
    const nb_cached: u32 = if (full_idx < slot_state.qsa_nb_cached.len) slot_state.qsa_nb_cached[full_idx] else (slot_state.kv_pos / qsa_blk_sz);
    const cat_len: u32 = tail_len + m_u32;
    const n_new: u32 = cat_len / qsa_blk_sz;
    const rem: u32 = cat_len % qsa_blk_sz;
    const nb_cap: u32 = @intCast(qsa_nb);
    const n_new_clamped: u32 = if (nb_cached < nb_cap) @min(n_new, nb_cap - nb_cached) else 0;
    const nb_after: u32 = nb_cached + n_new_clamped;
    if (full_idx < st.pending_qsa_nb.len) {
        st.pending_qsa_nb[full_idx] = nb_after;
        st.pending_qsa_rem[full_idx] = rem;
        if (full_idx < slot_state.qsa_k_pool_q_len.len) {
            st.pending_qsa_q_len[full_idx] = @min(slot_state.qsa_k_pool_q_len[full_idx], nb_cached);
        }
    }
            const use_sparse_qsa = useSparseQsaForChunk(cfg.qsa.budget, qsa_blk_sz, @intCast(total_kv), nb_after);
            const block_topk: u32 = if (use_sparse_qsa) @min(@max(cfg.qsa.budget / qsa_blk_sz, 1), nb_after) else 0;
            const total_kv_u32: u32 = @intCast(total_kv);
            const l_pad: u32 = ((total_kv_u32 + 3) / 4) * 4;
            const use_tnx_qsa_fast = use_sparse_qsa and
                dev.info.supportsNax() and
                block_topk == turbonax_qsa.graphs.PREFILL_TOPK_CAP and
                nb_after >= turbonax_qsa.graphs.PREFILL_TOPK_CAP and
                (m_u32 == 1 or l_pad <= @as(u32, @intCast(qsa_l_pad_cap)));
            const use_joined_qkvi = f.joined_qkvi != null and sc.attn_qkvi != null;
            const use_decode_joined_prep = use_joined_qkvi and
                m_u32 <= turbonax_qsa.qsa_unified.ATTN_PREP_JOINED_MAX_S and
                sc.attn_rope_angles != null;
            const use_prefill_qkv_prep = use_joined_qkvi and use_tnx_qsa_fast and
                m_u32 >= turbonax_qsa.attn_prefill_qkv_prep.MIN_SEQ_LEN and
                m_u32 <= turbonax_qsa.attn_prefill_qkv_prep.MAX_SEQ_LEN and
                qsa_attn_qq != null and qsa_attn_qs != null;
            const use_prefill_gate_quant_epi = active_route == .hint8 and isHintTrunkLinear(f.o_proj) and
                QsaServingPolicy.useMainAttnGateMulQuantPrefill(m_u32) and
                m_u32 <= turbonax_qsa.attn_prefill_epilogue.MAX_M and
                dev.info.supportsNax() and
                turbonax_dense_int8.dense_fold.isSupportedShape(@intCast(linearOutDim(f.o_proj)), @intCast(linearInDim(f.o_proj))) and
                lin_sc_attn.quant_i8 != null and lin_sc_attn.quant_s != null;
            const use_prefill_qkv_prep_bf16 = use_joined_qkvi and !use_sparse_qsa and
                use_prefill_gate_quant_epi and
                m_u32 >= turbonax_qsa.attn_prefill_qkv_prep.MIN_SEQ_LEN and
                m_u32 <= turbonax_qsa.attn_prefill_qkv_prep.MAX_SEQ_LEN and
                attn_q_rot != null;

            var did_prep_idx_q = false;
            var did_prequant_q = false;

            if (is_readonly_verify and profile.qsa_kind == .oq4e_group4_q8) {
                // Strictly READ-ONLY linear speculative verify Full-Attention / QSA on oQ4e (`2..8` rows):
                // Branching tree stays refused on oQ4e. Live KV (`[0..kv_pos)`), `qsa_k_pools`, and
                // `qsa_k_raw_tails` are NEVER modified. Candidate KV is written into dead suffix
                // `[kv_pos..kv_pos+m)` of `kv_{k,v}_caches` (zero-copy commit on advance of `kv_pos`),
                // and raw indexer K is captured into `vc.attn_cand_kraw[full_idx]`.
                if (is_branching_tree) return error.VerifyUnsupported;
                if (!layerSupportsVerifyFullAttnOq4e(cfg, weights, &f)) return error.VerifyUnsupported;
                if (attn_q_full == null or attn_k_raw == null or attn_v_raw == null or
                    attn_q_rot == null or attn_q_gate == null or attn_mhd == null or
                    sc.oq4e_sdpa_maxs == null or sc.oq4e_sdpa_sums == null or
                    sc.oq4e_sdpa_p1_outs == null or sc.oq4e_sdpa_p2_partials == null)
                {
                    return error.VerifyUnsupported;
                }
                const vc = &slot_state.verify_capture.?;
                const cand_kraw = try viewAs(vc.attn_cand_kraw[full_idx], &.{ m, @intCast(qsa_hd) }, .bfloat16);
                const k_raw_2d = try viewAs(attn_k_raw.?, &.{ m, kv_tot }, .bfloat16);
                const v_raw_2d = try viewAs(attn_v_raw.?, &.{ m, kv_tot }, .bfloat16);
                const gate_sig_2d = try viewAs(attn_q_gate.?, &.{ m, q_tot }, .bfloat16);
                const oq4e_out_2d = try viewAs(attn_mhd.?, &.{ m, q_tot }, .bfloat16);

                const qsa_total_kv_v: u32 = slot_state.kv_pos + m_u32;
                const n_new_v: u32 = (tail_len + m_u32) / qsa_blk_sz;
                const nb_after_v: u32 = nb_cached + n_new_v;
                const use_sparse_qsa_v = useSparseQsaForChunk(cfg.qsa.budget, qsa_blk_sz, qsa_total_kv_v, nb_after_v);

                // Validate sparse vs dense requirements before emitting GPU work for this layer.
                // `step_kernels.maxDraft` already refused any step straddling `denseTokens` (2051),
                // so every row in this step is uniformly dense (`<= 2051`) or uniformly sparse (`>= 2052`).
                if (use_sparse_qsa_v) {
                    const block_topk_v: u32 = @min(@max(cfg.qsa.budget / qsa_blk_sz, 1), nb_after_v);
                    if (check_kernels.?.sparse != .decode_parts_batched or
                        nb_cached == 0 or
                        n_new_v > 8 or
                        qsa_pos_i32 == null or
                        sc.verify_scores_f32 == null or
                        sc.verify_qsa_pacc == null or
                        sc.verify_qsa_pml == null or
                        attn_gated == null or
                        block_topk_v != turbonax_qsa.graphs.PREFILL_TOPK_CAP or
                        (slot_state.kv_pos + 1) / qsa_blk_sz < block_topk_v)
                    {
                        return error.VerifyUnsupported;
                    }
                } else {
                    if (turbonax_qsa.selectDenseSdpaUnifiedPlan(slot_state.kv_pos + 1, total_kv_u32, .bf16) == null) {
                        return error.VerifyUnsupported;
                    }
                }

                const idx_qk_v = try encodeOq4eFullAttnPrep(dev, pcache, enc, mixed, f, weights.attn_rope_inv_freq_f32.?, kv_k_dst, kv_v_dst, slot_state.kv_pos, cfg.rms_norm_eps, .{
                    .q_full = attn_q_full.?,
                    .k_raw = k_raw_2d,
                    .v_raw = v_raw_2d,
                    .idx_qk_raw = qsa_qk_raw,
                    .q_rot = attn_q_rot.?,
                    .gate_sig = gate_sig_2d,
                    .qkvi_joined = sc.attn_qkvi_m1,
                });
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, idx_qk_v, cand_kraw, m_u32, qsa_nh + 1, qsa_nh, 1, qsa_hd);
                if (use_sparse_qsa_v) {
                    // `encodeOq4eFullAttnPrep` already synced `idx_qk_v`; run `encodePrepIdxQ`
                    // concurrently with `encodeOq4ePrepQk` and `cand_kraw` slice (disjoint outputs).
                    _ = try fc_dispatch.encodeQsaPrepIdxQ(dev, pcache, enc, .{
                        .qk = try viewAs(idx_qk_v, &.{ 1, m, qsa_qk_dim }, .bfloat16),
                        .q_norm = f.idx_q_norm,
                        .pos = qsa_pos_i32.?,
                        .out = qsa_q_rot,
                        .rope_dims = 64,
                        .rope_theta = cfg.rope_theta,
                        .eps = cfg.rms_norm_eps,
                        .use_offset = true,
                        .offset = @intCast(slot_state.kv_pos),
                    });
                }
                telemetry.record(.kv_append);
                enc.memoryBarrierBuffers();

                if (use_sparse_qsa_v) {
                    const block_topk_v: u32 = @min(@max(cfg.qsa.budget / qsa_blk_sz, 1), nb_after_v);
                    const nb_tot: u32 = nb_cached + n_new_v;
                    const scores_f32 = try viewAs(sc.verify_scores_f32.?, &.{ 1, m, @intCast(nb_tot) }, .float32);
                    if (n_new_v == 0) {
                        _ = try turbonax_qsa.encodeScoreDecode(dev, pcache.raw, enc, .{
                            .q = qsa_q_rot,
                            .pool = try viewAs(slot_state.qsa_k_pools[full_idx], &.{ 1, @intCast(nb_cached), 128 }, .bfloat16),
                            .out = scores_f32,
                        });
                    } else {
                        const gids_v = if (prep.tree_qsa_gids != null and tail_len == prep.tree_qsa_tail_len and n_new_v == prep.tree_qsa_n_new)
                            prep.tree_qsa_gids.?
                        else blk_gv: {
                            if (st.fallback_qsa_tail_len) |prev_tl| {
                                std.debug.assert(prev_tl == tail_len and st.fallback_qsa_n_new.? == n_new_v);
                            } else {
                                const gids_init = try viewAs(sc.verify_qsa_gids.?, &.{@intCast(n_new_v * m_u32 * qsa_blk_sz)}, .int32);
                                const vflags_tmp = try viewAs(sc.verify_qsa_vflags.?, &.{@intCast(n_new_v * m_u32)}, .int32);
                                drafter_mtp.fillLinearScoreExtraTables(gids_init.hostSlice(i32).?, vflags_tmp.hostSlice(i32).?, m_u32, tail_len, n_new_v, qsa_blk_sz);
                                st.fallback_qsa_tail_len = tail_len;
                                st.fallback_qsa_n_new = n_new_v;
                            }
                            break :blk_gv try viewAs(sc.verify_qsa_gids.?, &.{@intCast(n_new_v * m_u32 * qsa_blk_sz)}, .int32);
                        };
                        const vflags_v = if (prep.tree_qsa_vflags != null and tail_len == prep.tree_qsa_tail_len and n_new_v == prep.tree_qsa_n_new)
                            prep.tree_qsa_vflags.?
                        else
                            try viewAs(sc.verify_qsa_vflags.?, &.{@intCast(n_new_v * m_u32)}, .int32);
                        _ = try turbonax_qsa.encodeScoreDecodeExtra(dev, pcache.raw, enc, .{
                            .q = qsa_q_rot,
                            .pool = try viewAs(slot_state.qsa_k_pools[full_idx], &.{ 1, @intCast(nb_cached), 128 }, .bfloat16),
                            .tail = try viewAs(slot_state.qsa_k_raw_tails[full_idx], &.{ 1, @intCast(@max(tail_len, 1)), 128 }, .bfloat16),
                            .kraw = try viewAs(cand_kraw, &.{ 1, m, 128 }, .bfloat16),
                            .knorm = f.idx_k_norm,
                            .gids = gids_v,
                            .vflags = vflags_v,
                            .out = scores_f32,
                            .nb_hist = nb_cached,
                            .n_extra = n_new_v,
                            .ratio = qsa_blk_sz,
                            .n_htail = tail_len,
                            .rope_dims = 64,
                            .abs_blk0 = @intCast(nb_cached * qsa_blk_sz),
                            .rope_theta = cfg.rope_theta,
                            .eps = cfg.rms_norm_eps,
                        });
                    }
                    enc.memoryBarrierBuffers();

                    const ids_3d = try viewAs(qsa_ids, &.{ 1, m, @intCast(block_topk_v) }, .int32);
                    _ = try fc_dispatch.encodeQsaSelectAuto(dev, pcache, enc, .{
                        .scores = scores_f32,
                        .ids = ids_3d,
                        .local_ids = if (turbonax_qsa.shouldUseSplitSelect(.float32, m_u32, nb_tot, block_topk_v)) sc.qsa_select_split_local else null,
                        // Linear chain: row `r` sits at `kv_pos + r`, giving the exact same `vb`
                        // (`(kv_pos + r + 1) / 4`) as sequential `M=1` plain decode.
                        .q_offset = @intCast(slot_state.kv_pos),
                        .ratio = qsa_blk_sz,
                        .policy = .f32_t512_k512_d11,
                    });
                    enc.memoryBarrierBuffers();

                    const bat_plan = try turbonax_qsa.QsaDecodeBatchedSplitPlan.init(slot_state.kv_pos + 1, m_u32, block_topk_v, qsa_blk_sz);
                    const pacc_v = try viewAs(sc.verify_qsa_pacc.?, &.{ m, 16, @intCast(bat_plan.n_splits), 256 }, .float32);
                    const pml_v = try viewAs(sc.verify_qsa_pml.?, &.{ m, 16, @intCast(bat_plan.n_splits), 2 }, .float32);
                    _ = try turbonax_qsa.encodeDecodePartsBatched(dev, pcache.raw, enc, .{
                        .q = attn_q_rot.?,
                        .k = kv_k_dst,
                        .v = kv_v_dst,
                        .blocks = ids_3d,
                        .pacc = pacc_v,
                        .pml = pml_v,
                        .scale = sdpa_scale,
                        .plan = bat_plan,
                    });
                    enc.memoryBarrierBuffers();
                    const attn_gated_t = attn_gated.?;
                    _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
                        .pacc = pacc_v,
                        .pml = pml_v,
                        .gate_in = gate_sig_2d,
                        .out = attn_gated_t,
                        .epilogue = .bf16,
                        .gate_mode = .pre_sigmoid_bf16,
                    });
                    telemetry.record(.qsa_attn);
                    telemetry.record(.sigtab_gate);
                    enc.memoryBarrierBuffers();
                    const q8_v_spec: turbonax_nax_bf16.row_exact_qmv.SingleSpec = .{
                        .x_in = attn_gated_t,
                        .w_q = f.o_proj.affine.w_q,
                        .scales = f.o_proj.affine.scales,
                        .biases = f.o_proj.affine.biases,
                        .y_out = br_out,
                    };
                    _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, q8_v_spec);
                    telemetry.record(.affine_small_m);
                    enc.memoryBarrierBuffers();
                } else {
                    try encodeOq4eFullAttnDenseSdpaAndOProj(dev, pcache, enc, f, kv_k_dst, kv_v_dst, total_kv_u32, sdpa_scale, .{
                        .q_full = attn_q_full.?,
                        .k_raw = k_raw_2d,
                        .v_raw = v_raw_2d,
                        .idx_qk_raw = qsa_qk_raw,
                        .q_rot = attn_q_rot.?,
                        .gate_sig = gate_sig_2d,
                        .sdpa_out = oq4e_out_2d,
                        .sdpa_maxs = sc.oq4e_sdpa_maxs.?,
                        .sdpa_sums = sc.oq4e_sdpa_sums.?,
                        .sdpa_p1_outs = sc.oq4e_sdpa_p1_outs.?,
                        .sdpa_p2_partials = sc.oq4e_sdpa_p2_partials.?,
                    }, br_out);
                    telemetry.record(.qsa_attn);
                    telemetry.record(.sigtab_gate);
                    telemetry.record(.affine_small_m);
                    enc.memoryBarrierBuffers();
                }
                st.full_idx += 1;
            } else if (is_readonly_verify) {
                // Strictly READ-ONLY speculative verify Full-Attention / QSA (`2..8` rows):
                // Live `kv_k_caches`, `kv_v_caches`, `qsa_k_pools`, and `qsa_k_raw_tails` are NEVER written.
                // Candidate `(k, v, kraw)` are written into `vc.attn_cand_*[full_idx]` for atomic commit.
                // Reuses Wave-4 pre-computed `sc.attn_rope_angles` (1x per step, bit-exact with M=1 decode!).
                if (!layerSupportsVerifyFullAttn(active_route, cfg, &f) or lin_sc_attn.rot_bf16 == null) {
                    return error.VerifyUnsupported;
                }
                const vc = &slot_state.verify_capture.?;
                const cand_k = try viewAs(vc.attn_cand_k[full_idx], &.{ 1, @intCast(hkv), m, @intCast(hd) }, .bfloat16);
                const cand_v = try viewAs(vc.attn_cand_v[full_idx], &.{ 1, @intCast(hkv), m, @intCast(hd) }, .bfloat16);
                const cand_kraw = try viewAs(vc.attn_cand_kraw[full_idx], &.{ m, @intCast(qsa_hd) }, .bfloat16);
                const q_rot_v = attn_q_rot orelse try scratch.allocTensor(&.{ 1, @intCast(hq), m, @intCast(hd) }, .bfloat16);
                const qkvi_buf = sc.attn_qkvi orelse try scratch.allocTensor(&.{ m, 9856 }, .bfloat16);
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.joined_qkvi.?, qkvi_buf, &attn_cache, lin_sc_h);
                enc.memoryBarrierBuffers();

                const ang = if (sc.attn_rope_angles) |pre_ang| pre_ang else blk_ang: {
                    const tmp_probe = try scratch.allocTensor(&.{ 1, 1, m, 64 }, .float32);
                    const ps = tmp_probe.hostSlice(f32).?;
                    for (0..@as(usize, @intCast(m))) |ri| {
                        @memset(ps[ri * 64 .. ri * 64 + 32], 1.0);
                        @memset(ps[ri * 64 + 32 .. (ri + 1) * 64], 0.0);
                    }
                    const tmp_ang = try scratch.allocTensor(&.{ m, 64 }, .float32);
                    try qs_ops.ops.rope(dev, pcache.raw, enc, tmp_probe, try viewAs(tmp_ang, &.{ 1, 1, m, 64 }, .float32), 64, false, cfg.rope_theta, 1.0, @intCast(slot_state.kv_pos), .mlx);
                    enc.memoryBarrierBuffers();
                    break :blk_ang tmp_ang;
                };
                _ = try fc_dispatch.encodeQsaAttnPrepJoinedDirectKv(dev, pcache, enc, .{
                    .j_all = qkvi_buf,
                    .qw = f.q_norm,
                    .kw = f.k_norm,
                    .iqw = f.idx_q_norm,
                    .angles = ang,
                    .oq = q_rot_v,
                    .kv_k_cache = cand_k,
                    .kv_v_cache = cand_v,
                    .ok_raw = cand_kraw,
                    .oq_idx = qsa_q_rot,
                    .kv_write_off = 0,
                    .eps = cfg.rms_norm_eps,
                });
                telemetry.record(.kv_append);
                enc.memoryBarrierBuffers();

                const qsa_eff_len: u32 = if (is_branching_tree) (prep.verify_tree.?.max_depth + 1) else m_u32;
                const qsa_total_kv_v: u32 = slot_state.kv_pos + qsa_eff_len;
                const n_new_v: u32 = (tail_len + qsa_eff_len) / qsa_blk_sz;
                const nb_after_v: u32 = nb_cached + n_new_v;
                const use_sparse_qsa_v = useSparseQsaForChunk(cfg.qsa.budget, qsa_blk_sz, qsa_total_kv_v, nb_after_v);
                const block_topk_v: u32 = if (use_sparse_qsa_v) @min(@max(cfg.qsa.budget / qsa_blk_sz, 1), nb_after_v) else 0;
                if (use_sparse_qsa_v) {
                    if (nb_cached == 0 or n_new_v > 8) return error.VerifyUnsupported;
                    const nb_tot: u32 = nb_cached + n_new_v;
                    const scores_f32 = try viewAs(sc.verify_scores_f32.?, &.{ 1, m, @intCast(nb_tot) }, .float32);
                    if (n_new_v == 0) {
                        _ = try turbonax_qsa.encodeScoreDecode(dev, pcache.raw, enc, .{
                            .q = qsa_q_rot,
                            .pool = try viewAs(slot_state.qsa_k_pools[full_idx], &.{ 1, @intCast(nb_cached), 128 }, .bfloat16),
                            .out = scores_f32,
                        });
                    } else {
                        const gids_v = if (prep.tree_qsa_gids != null and tail_len == prep.tree_qsa_tail_len and n_new_v == prep.tree_qsa_n_new)
                            prep.tree_qsa_gids.?
                        else blk_gv: {
                            // Hoisted always-live fallback buffers are safe across layers only when
                            // every full-attention layer in the step shares identical (tail_len, n_new_v).
                            if (st.fallback_qsa_tail_len) |prev_tl| {
                                std.debug.assert(prev_tl == tail_len and st.fallback_qsa_n_new.? == n_new_v);
                            } else {
                                const gids_init = try viewAs(sc.verify_qsa_gids.?, &.{@intCast(n_new_v * m_u32 * qsa_blk_sz)}, .int32);
                                const vflags_tmp = try viewAs(sc.verify_qsa_vflags.?, &.{@intCast(n_new_v * m_u32)}, .int32);
                                if (is_branching_tree) {
                                    prep.verify_tree.?.fillQsaScoreExtraTables(gids_init.hostSlice(i32).?, vflags_tmp.hostSlice(i32).?, tail_len, n_new_v, qsa_blk_sz);
                                } else {
                                    drafter_mtp.fillLinearScoreExtraTables(gids_init.hostSlice(i32).?, vflags_tmp.hostSlice(i32).?, m_u32, tail_len, n_new_v, qsa_blk_sz);
                                }
                                st.fallback_qsa_tail_len = tail_len;
                                st.fallback_qsa_n_new = n_new_v;
                            }
                            break :blk_gv try viewAs(sc.verify_qsa_gids.?, &.{@intCast(n_new_v * m_u32 * qsa_blk_sz)}, .int32);
                        };
                        const vflags_v = if (prep.tree_qsa_vflags != null and tail_len == prep.tree_qsa_tail_len and n_new_v == prep.tree_qsa_n_new)
                            prep.tree_qsa_vflags.?
                        else
                            try viewAs(sc.verify_qsa_vflags.?, &.{@intCast(n_new_v * m_u32)}, .int32);
                        _ = try turbonax_qsa.encodeScoreDecodeExtra(dev, pcache.raw, enc, .{
                            .q = qsa_q_rot,
                            .pool = try viewAs(slot_state.qsa_k_pools[full_idx], &.{ 1, @intCast(nb_cached), 128 }, .bfloat16),
                            .tail = try viewAs(slot_state.qsa_k_raw_tails[full_idx], &.{ 1, @intCast(@max(tail_len, 1)), 128 }, .bfloat16),
                            .kraw = try viewAs(cand_kraw, &.{ 1, m, 128 }, .bfloat16),
                            .knorm = f.idx_k_norm,
                            .gids = gids_v,
                            .vflags = vflags_v,
                            .out = scores_f32,
                            .nb_hist = nb_cached,
                            .n_extra = n_new_v,
                            .ratio = qsa_blk_sz,
                            .n_htail = tail_len,
                            .rope_dims = 64,
                            .abs_blk0 = @intCast(nb_cached * qsa_blk_sz),
                            .rope_theta = cfg.rope_theta,
                            .eps = cfg.rms_norm_eps,
                        });
                    }
                    enc.memoryBarrierBuffers();

                    const ids_3d = try viewAs(qsa_ids, &.{ 1, m, @intCast(block_topk_v) }, .int32);
                    const split_local_v: ?qs.Tensor = if (turbonax_qsa.shouldUseSplitSelect(.float32, m_u32, nb_tot, block_topk_v))
                        sc.qsa_select_split_local
                    else
                        null;
                    _ = try fc_dispatch.encodeQsaSelectAuto(dev, pcache, enc, .{
                        .scores = scores_f32,
                        .ids = ids_3d,
                        .local_ids = split_local_v,
                        // Mirror `plugins/mtp.zig:3651,3752`: all `nb_tot` blocks are eligible;
                        // uncompleted extra blocks are already masked `-inf` via `vflags`.
                        .q_offset = @intCast(nb_tot * qsa_blk_sz),
                        .ratio = qsa_blk_sz,
                        .policy = .f32_t512_k512_d11,
                    });
                    enc.memoryBarrierBuffers();

                    const ancb = prep.tree_qsa_ancb.?;
                    // The splits of plain decode's `encodeDecodeParts` for every row, so a row does not depend on the others.
                    if (check_kernels.?.sparse != .decode_parts_tree) return error.VerifyUnsupported;
                    const tree_plan = try turbonax_qsa.QsaDecodeTreeSplitPlan.init(slot_state.kv_pos, m_u32, m_u32, nb_tot, is_branching_tree, block_topk_v, qsa_blk_sz);
                    const pacc_v = try viewAs(sc.verify_qsa_pacc.?, &.{ m, 16, @intCast(tree_plan.n_splits), 256 }, .float32);
                    const pml_v = try viewAs(sc.verify_qsa_pml.?, &.{ m, 16, @intCast(tree_plan.n_splits), 2 }, .float32);
                    _ = try turbonax_qsa.encodeDecodePartsTree(dev, pcache.raw, enc, .{
                        .q = q_rot_v,
                        .k = kv_k_dst,
                        .v = kv_v_dst,
                        .nk = cand_k,
                        .nv = cand_v,
                        .blocks = ids_3d,
                        .ancb = ancb,
                        .pacc = pacc_v,
                        .pml = pml_v,
                        .scale = sdpa_scale,
                        .plan = tree_plan,
                    });
                    enc.memoryBarrierBuffers();
                    const x_rot = lin_sc_attn.rot_bf16.?;
                    _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
                        .pacc = pacc_v,
                        .pml = pml_v,
                        .gate_in = qkvi_buf,
                        .x_rot = x_rot,
                        .epilogue = .fwht256_rot,
                        .gate_mode = .raw_exact_exp,
                    });
                } else {
                    if (check_kernels.?.dense != .sdpa_tree) return error.VerifyUnsupported;
                    const x_rot = lin_sc_attn.rot_bf16.?;
                    if (!QsaServingPolicy.useLegacyHintDenseSdpa(true, m_u32, slot_state.kv_pos) and
                        sc.oq4e_sdpa_maxs != null and sc.oq4e_sdpa_sums != null and sc.oq4e_sdpa_p1_outs != null and
                        turbonax_qsa.selectDenseSdpaUnifiedPlan(slot_state.kv_pos + 1, total_kv_u32, .fwht256_rot) != null)
                    {
                        _ = try fc_dispatch.encodeQsaDenseSdpaUnified(dev, pcache, enc, .{
                            .queries = q_rot_v,
                            .kv_k_cache = kv_k_dst,
                            .kv_v_cache = kv_v_dst,
                            .k_cand = cand_k,
                            .v_cand = cand_v,
                            .tree_mask = if (is_branching_tree) prep.tree_qsa_ancb.? else null,
                            .gate_in = qkvi_buf,
                            .x_rot = x_rot,
                            .n_keys = total_kv_u32,
                            .kv_pos = slot_state.kv_pos,
                            .scale = sdpa_scale,
                            .epilogue = .fwht256_rot,
                            .gate_mode = .raw_exact_exp,
                            .scratch = .{
                                .maxs = sc.oq4e_sdpa_maxs.?,
                                .sums = sc.oq4e_sdpa_sums.?,
                                .p1_outs = sc.oq4e_sdpa_p1_outs.?,
                            },
                        });
                    } else {
                        _ = try qwen4_model.dispatch.encodeDenseSdpaTreeD256(dev, pcache.raw, enc, .{
                            .q = q_rot_v,
                            .k_hist = kv_k_dst,
                            .v_hist = kv_v_dst,
                            .k_cand = cand_k,
                            .v_cand = cand_v,
                            .anc_masks = prep.tree_qsa_ancb.?,
                            .out = attn_sdpa,
                            .kv_pos = slot_state.kv_pos,
                            .scale = sdpa_scale,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try fc_dispatch.encodeQsaAttnGateEpilogue(dev, pcache, enc, .{
                            .attn_out = attn_sdpa,
                            .gate_in = qkvi_buf,
                            .x_rot = x_rot,
                            .epilogue = .fwht256_rot,
                            .gate_mode = .raw_exact_exp,
                        });
                    }
                }
                telemetry.record(.qsa_attn);
                enc.memoryBarrierBuffers();

                const x_rot = lin_sc_attn.rot_bf16.?;
                var o_cache: linear_dispatch.ActCache = .{ .x_rot_bf16 = x_rot };
                try linear_dispatch.encodeLinear(dev, pcache, enc, x_rot, f.o_proj, br_out, &o_cache, lin_sc_attn);
                enc.memoryBarrierBuffers();
                st.full_idx += 1;
            } else {
            // oQ4e has no fused attention prep or output gate for prefill (#145), nor for a BF16 pack.
            const fits_oq4e_attn_dec = profile.qsa_kind == .oq4e_group4_q8 and
                m_u32 <= OQ4E_FUSED_MAX_ROWS and
                layerFitsOq4eFullAttn(cfg, &f);
            const use_oq4e_attn_dec = fits_oq4e_attn_dec and
                f.q_norm_f32 != null and f.k_norm_f32 != null and
                weights.attn_rope_inv_freq_f32 != null and
                attn_q_full != null and attn_k_raw != null and attn_v_raw != null and
                attn_q_rot != null and attn_q_gate != null and attn_mhd != null;
            var did_oq4e_prep_qk = false;
            var did_oq4e_dense_sdpa = false;
            var qsa_qk_src = qsa_qk_raw;

            // Resolve QSA pool-K dispatch up front so `.tail_copy_only` (`n_new == 0`, 75% of M=1
            // decode tokens) writes raw indexer K directly into `slot_state.qsa_k_raw_tails[full_idx]`
            // at `tail_len`, eliminating 10 redundant `copyStrided` launches/tok across all 3 packs.
            const tail_fits_block = full_idx < slot_state.qsa_k_raw_tails.len and
                tail_len < qsa_blk_sz and
                slot_state.qsa_k_raw_tails[full_idx].shape[0] >= @as(i32, @intCast(qsa_blk_sz));
            const pool_k_dispatch = QsaServingPolicy.selectPoolKDispatch(n_new, n_new_clamped, tail_fits_block);
            const direct_tail_write = (pool_k_dispatch == .tail_copy_only) and
                rem > 0 and
                full_idx < slot_state.qsa_k_raw_tails.len and
                tail_len + m_u32 <= @as(u32, @intCast(slot_state.qsa_k_raw_tails[full_idx].shape[0]));
            const k_raw_dst: qs.Tensor = if (direct_tail_write) blk_td: {
                const tail_off_b: usize = @as(usize, tail_len) * @as(usize, qsa_hd) * 2;
                break :blk_td try viewAs(try slot_state.qsa_k_raw_tails[full_idx].advanceBytes(tail_off_b), &.{ m, @intCast(qsa_hd) }, .bfloat16);
            } else qsa_k_raw;

            if (use_oq4e_attn_dec) {
                // Fused oQ4e full-attention decode (1..16 rows):
                // 1) At `M = 1` with `Oq4eJoinedM1Policy.supportsAttn(f)`: single-launch Q8-G64 `r1_rps4`
                //    into `sc.attn_qkvi_m1` sliced via `Oq4eJoinedM1Policy.sliceAttnOutput`; else Group4 Q8-G64.
                // 2) `encodeOq4ePrepQk` (F32 (1+w) Q/K norm + MRoPE + KV append + BF16 gate sigmoid)
                //    overlapped with `idx_qk` split for QSA pool maintenance.
                const k_raw_2d = try viewAs(attn_k_raw.?, &.{ m, kv_tot }, .bfloat16);
                const v_raw_2d = try viewAs(attn_v_raw.?, &.{ m, kv_tot }, .bfloat16);
                const gate_sig_2d = try viewAs(attn_q_gate.?, &.{ m, q_tot }, .bfloat16);
                const idx_qk_src = try encodeOq4eFullAttnPrep(dev, pcache, enc, mixed, f, weights.attn_rope_inv_freq_f32.?, kv_k_dst, kv_v_dst, slot_state.kv_pos, cfg.rms_norm_eps, .{
                    .q_full = attn_q_full.?,
                    .k_raw = k_raw_2d,
                    .v_raw = v_raw_2d,
                    .idx_qk_raw = qsa_qk_raw,
                    .q_rot = attn_q_rot.?,
                    .gate_sig = gate_sig_2d,
                    .qkvi_joined = sc.attn_qkvi_m1,
                });
                qsa_qk_src = idx_qk_src;
                if (use_sparse_qsa and use_tnx_qsa_fast and qsa_pos_i32 != null) {
                    // `encodeOq4eFullAttnPrep` already synced `idx_qk_src`; hoist `encodeQsaPrepIdxQ`
                    // concurrently with `encodeOq4ePrepQk` and `qsa_k_raw` slice (disjoint outputs),
                    // matching verify's concurrent launch and eliminating 10 serial barriers/tok @ >=16K.
                    _ = try fc_dispatch.encodeQsaPrepIdxQ(dev, pcache, enc, .{
                        .qk = try viewAs(idx_qk_src, &.{ 1, m, qsa_qk_dim }, .bfloat16),
                        .q_norm = f.idx_q_norm,
                        .pos = qsa_pos_i32.?,
                        .out = qsa_q_rot,
                        .rope_dims = 64,
                        .rope_theta = cfg.rope_theta,
                        .eps = cfg.rms_norm_eps,
                        .use_offset = true,
                        .offset = @intCast(slot_state.kv_pos),
                    });
                    did_prep_idx_q = true;
                } else if (use_sparse_qsa and !use_tnx_qsa_fast) {
                    if (qsa_q_raw) |qqr| {
                        try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, idx_qk_src, try viewAs(qqr, &.{ m, qsa_q_dim }, .bfloat16), m_u32, qsa_nh + 1, 0, qsa_nh, qsa_hd);
                    }
                }
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, idx_qk_src, k_raw_dst, m_u32, qsa_nh + 1, qsa_nh, 1, qsa_hd);
                telemetry.record(.kv_append);
                enc.memoryBarrierBuffers();
                did_oq4e_prep_qk = true;
            } else if (use_decode_joined_prep) {
                // Unified direct-KV joined prep (`QsaAttnPrepJoinedDirectKvCore`, S=1..32):
                // 1 dispatch for Q/K norm+RoPE + direct persistent KV write + raw idx_k + idx_q norm+RoPE
                // (eliminates `kvAppendPairBf16` + barrier)!
                const qkvi_buf = sc.attn_qkvi.?;
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.joined_qkvi.?, qkvi_buf, &attn_cache, lin_sc_h);
                enc.memoryBarrierBuffers();

                _ = try fc_dispatch.encodeQsaAttnPrepJoinedDirectKv(dev, pcache, enc, .{
                    .j_all = qkvi_buf,
                    .qw = f.q_norm,
                    .kw = f.k_norm,
                    .iqw = f.idx_q_norm,
                    .angles = sc.attn_rope_angles.?,
                    .oq = attn_q_rot.?,
                    .kv_k_cache = kv_k_dst,
                    .kv_v_cache = kv_v_dst,
                    .ok_raw = k_raw_dst,
                    .oq_idx = qsa_q_rot,
                    .kv_write_off = slot_state.kv_pos,
                    .eps = cfg.rms_norm_eps,
                });
                telemetry.record(.kv_append);
                enc.memoryBarrierBuffers();
                did_prep_idx_q = true;
            } else if (use_prefill_qkv_prep) {
                // Plugin-exact `L267` (`encodeAttnPrefillQkvPrepQuant`, M >= 64, sparse QSA prefill):
                // Fuses Q/K norm+RoPE + direct KV cache write + Q INT8 quantization in 1 dispatch!
                const qkvi_buf = sc.attn_qkvi.?;
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.joined_qkvi.?, qkvi_buf, &attn_cache, lin_sc_h);
                enc.memoryBarrierBuffers();
                _ = try turbonax_qsa.encodeAttnPrefillQkvPrepQuant(dev, pcache.raw, enc, .{
                    .q_proj = qkvi_buf,
                    .k_proj = qkvi_buf,
                    .v_proj = qkvi_buf,
                    .q_norm = f.q_norm,
                    .k_norm = f.k_norm,
                    .q_q = qsa_attn_qq.?,
                    .q_s = qsa_attn_qs.?,
                    .ok = kv_k_dst,
                    .ov = kv_v_dst,
                    .offset = @intCast(slot_state.kv_pos),
                    .rope_theta = cfg.rope_theta,
                    .eps = cfg.rms_norm_eps,
                    .k_col_off = 8192,
                    .v_col_off = 8704,
                    .kv_write_off = slot_state.kv_pos,
                });
                telemetry.record(.kv_append);
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, qkvi_buf, qsa_qk_raw, m_u32, 77, 72, 5, 128);
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, qkvi_buf, k_raw_dst, m_u32, 77, 76, 1, 128);
                enc.memoryBarrierBuffers();
                did_prequant_q = true;
            } else if (use_prefill_qkv_prep_bf16) {
                // Fused dense prefill QKV prep (`turbonax#183` `encodeAttnPrefillQkvPrepKvBf16`, 64 <= M <= 2051):
                // replaces `encodeQkviSplit` + 2x `rmsNorm` + 2x `rope` + `kvAppendPairBf16` (6 launches -> 1).
                // Epilogue reads `q_gate` directly from `qkvi_buf` via `encodeAttnGateMulQuantPrefill`.
                const qkvi_buf = sc.attn_qkvi.?;
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.joined_qkvi.?, qkvi_buf, &attn_cache, lin_sc_h);
                enc.memoryBarrierBuffers();
                _ = try turbonax_qsa.encodeAttnPrefillQkvPrepKvBf16(dev, pcache.raw, enc, .{
                    .q_proj = qkvi_buf,
                    .k_proj = qkvi_buf,
                    .v_proj = qkvi_buf,
                    .q_norm = f.q_norm,
                    .k_norm = f.k_norm,
                    .oq = attn_q_rot.?,
                    .ok = kv_k_dst,
                    .ov = kv_v_dst,
                    .offset = @intCast(slot_state.kv_pos),
                    .rope_theta = cfg.rope_theta,
                    .eps = cfg.rms_norm_eps,
                    .k_col_off = 8192,
                    .v_col_off = 8704,
                    .kv_write_off = slot_state.kv_pos,
                });
                telemetry.record(.kv_append);
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, qkvi_buf, k_raw_dst, m_u32, 77, 76, 1, 128);
                enc.memoryBarrierBuffers();
            } else {
                const attn_q_raw_t = attn_q_raw.?;
                const attn_q_gate_t = attn_q_gate.?;
                const attn_q_norm_t = attn_q_norm.?;
                const attn_q_rot_t = attn_q_rot.?;
                const attn_k_raw_t = attn_k_raw.?;
                const attn_k_norm_t = attn_k_norm.?;
                const attn_k_rot_t = attn_k_rot.?;
                const attn_v_raw_t = attn_v_raw.?;
                if (use_joined_qkvi) {
                    const qkvi_buf = sc.attn_qkvi.?;
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.joined_qkvi.?, qkvi_buf, &attn_cache, lin_sc_h);
                    enc.memoryBarrierBuffers();
                    _ = try qwen4_model.dispatch.encodeQkviSplit(dev, pcache.raw, enc, .{
                        .qkvi = qkvi_buf,
                        .q_raw = attn_q_raw_t,
                        .q_gate = attn_q_gate_t,
                        .k_raw = attn_k_raw_t,
                        .v_raw = attn_v_raw_t,
                        .qsa_qk_raw = qsa_qk_raw,
                        .qsa_k_raw = k_raw_dst,
                        .m_rows = m_u32,
                    });
                    enc.memoryBarrierBuffers();
                } else {
                    if (active_route != .oq4e or fits_oq4e_attn_dec) {
                        try guardSlowFallback(.attn_unfused_prep, cfg, li, m_u32, active_route, "unfused_qkvi");
                    }
                    const attn_q_full_t = attn_q_full.?;
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.q_proj, attn_q_full_t, &attn_cache, lin_sc_h);
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.k_proj, try viewAs(attn_k_raw_t, &.{ m, kv_tot }, .bfloat16), &attn_cache, lin_sc_h);
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.v_proj, try viewAs(attn_v_raw_t, &.{ m, kv_tot }, .bfloat16), &attn_cache, lin_sc_h);
                    // Hoist `idx_qk` into Wave 1 alongside Q/K/V (disjoint output, shared `attn_cache`).
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.idx_qk, qsa_qk_raw, &attn_cache, lin_sc_h);
                    enc.memoryBarrierBuffers();

                    // Split interleaved [M*HQ, 2, D] -> q_raw [M, HQ, D] and q_gate [M, HQ, D]
                    // concurrently with `idx_qk` tail/query slices.
                    try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, attn_q_full_t, attn_q_raw_t, m_u32 * hq, 2, 0, 1, hd);
                    try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, attn_q_full_t, attn_q_gate_t, m_u32 * hq, 2, 1, 1, hd);
                    if (use_sparse_qsa and !use_tnx_qsa_fast) {
                        if (qsa_q_raw) |qqr| {
                            try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, qsa_qk_raw, try viewAs(qqr, &.{ m, qsa_q_dim }, .bfloat16), m_u32, qsa_nh + 1, 0, qsa_nh, qsa_hd);
                        }
                    }
                    try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, qsa_qk_raw, k_raw_dst, m_u32, qsa_nh + 1, qsa_nh, 1, qsa_hd);
                    enc.memoryBarrierBuffers();
                }

                // Q/K RMSNorm (effective 1+w already applied at load time; `.fast_lossless` matches plugin `QSA_KERNEL==26` `T((xf*inv)*float(w))`)
                try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, try viewAs(attn_q_raw_t, &.{ m * @as(i32, @intCast(hq)), @intCast(hd) }, .bfloat16), f.q_norm, try viewAs(attn_q_norm_t, &.{ m * @as(i32, @intCast(hq)), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, try viewAs(attn_k_raw_t, &.{ m * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), f.k_norm, try viewAs(attn_k_norm_t, &.{ m * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                enc.memoryBarrierBuffers();

                // Partial RoPE (reads strided [1, H, M, D] directly -> writes contiguous [1, H, M, D])
                const q_bhsd = viewBhsdFromMhd(attn_q_norm_t, m, @intCast(hq), @intCast(hd));
                const k_bhsd = viewBhsdFromMhd(attn_k_norm_t, m, @intCast(hkv), @intCast(hd));
                const v_bhsd = viewBhsdFromMhd(attn_v_raw_t, m, @intCast(hkv), @intCast(hd));
                try qs_ops.ops.rope(dev, pcache.raw, enc, q_bhsd, attn_q_rot_t, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(slot_state.kv_pos), .mlx);
                try qs_ops.ops.rope(dev, pcache.raw, enc, k_bhsd, attn_k_rot_t, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(slot_state.kv_pos), .mlx);
                enc.memoryBarrierBuffers();

                // Append K+V directly into persistent per-slot cache at `slot_state.kv_pos`
                try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, attn_k_rot_t, v_bhsd, kv_k_dst, kv_v_dst, slot_state.kv_pos);
                telemetry.record(.kv_append);
                enc.memoryBarrierBuffers();
            }

            // Pool newly completed QSA blocks and maintain persistent raw tail (`qsa_k_raw_tails[full_idx]`):
            // Routed via `QsaServingPolicy.selectPoolKDispatch`:
            //   - `.tail_copy_only` (`n_new == 0`): already written directly into `raw_tail` when
            //     `direct_tail_write == true` (skipping redundant `copyStrided`), else fallback copy.
            //   - `.unified_with_tail` (`n_new > 0 && n_new == n_new_clamped`): single-launch `QsaPoolKPrepWithTailCore`.
            //   - `.legacy_pool_full_fallback` (`n_new != n_new_clamped` pool capacity clamp).
            switch (pool_k_dispatch) {
                .unified_with_tail => {
                    _ = try fc_dispatch.encodeQsaPoolKPrepWithTail(dev, pcache, enc, .{
                        .raw_tail = slot_state.qsa_k_raw_tails[full_idx],
                        .k_raw = qsa_k_raw,
                        .norm_w = f.idx_k_norm,
                        .k_pool = slot_state.qsa_k_pools[full_idx],
                        .t_len = tail_len,
                        .k_commit = m_u32,
                        .ratio = qsa_blk_sz,
                        .nb_cached = nb_cached,
                        .rope_dims = qsa_rope_dim,
                        .pos_base = 0,
                        .eps = cfg.rms_norm_eps,
                        .rope_theta = cfg.rope_theta,
                    });
                    if (use_sparse_qsa and n_new_clamped > 0) {
                        enc.memoryBarrierBuffers();
                    }
                },
                .tail_copy_only => {
                    if (!direct_tail_write and rem > 0 and full_idx < slot_state.qsa_k_raw_tails.len) {
                        const tail_off_b: usize = @as(usize, tail_len) * @as(usize, qsa_hd) * 2;
                        const tail_dst = try viewAs(try slot_state.qsa_k_raw_tails[full_idx].advanceBytes(tail_off_b), &.{ m, @intCast(qsa_hd) }, .bfloat16);
                        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, qsa_k_raw, tail_dst);
                    }
                },
                .legacy_pool_full_fallback => {
                    var cat_k_view = qsa_k_raw;
                    if (tail_len > 0 and full_idx < slot_state.qsa_k_raw_tails.len) {
                        const tail_src = try viewAs(slot_state.qsa_k_raw_tails[full_idx], &.{ @intCast(tail_len), @intCast(qsa_hd) }, .bfloat16);
                        cat_k_view = try viewAs(qsa_cat_k, &.{ @intCast(cat_len), @intCast(qsa_hd) }, .bfloat16);
                        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, tail_src, qsa_k_raw, cat_k_view, 1, tail_len, m_u32, qsa_hd);
                        enc.memoryBarrierBuffers();
                    }

                    if (n_new_clamped > 0) {
                        _ = try qwen4_model.dispatch.encodeQsaPoolKPrep(dev, pcache.raw, enc, .{
                            .k_cat = cat_k_view,
                            .norm_w = f.idx_k_norm,
                            .k_pool = slot_state.qsa_k_pools[full_idx],
                            .n_blocks = n_new_clamped,
                            .ratio = qsa_blk_sz,
                            .nb_cached = nb_cached,
                            .rope_dims = qsa_rope_dim,
                            .pos_base = 0,
                            .eps = cfg.rms_norm_eps,
                            .rope_theta = cfg.rope_theta,
                        });
                    }

                    // Save remaining unpooled tail rows (`rem = cat_len % qsa_blk_sz`) concurrently with `QsaPoolKPrep`.
                    if (rem > 0 and full_idx < slot_state.qsa_k_raw_tails.len) {
                        const src_off_b: usize = @as(usize, n_new * qsa_blk_sz) * @as(usize, qsa_hd) * 2;
                        const rem_src = try viewAs(try cat_k_view.advanceBytes(src_off_b), &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
                        const tail_dst = try viewAs(slot_state.qsa_k_raw_tails[full_idx], &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
                        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, rem_src, tail_dst);
                    }

                    // Barrier before SDPA only when sparse QSA reads the newly pooled blocks; in dense
                    // mode neither `qsa_k_pools` nor `qsa_k_raw_tails` is read until a future step.
                    if (use_sparse_qsa and n_new_clamped > 0) {
                        enc.memoryBarrierBuffers();
                    }
                },
            }

            const kv_k_act = sliceKvActive(kv_k_dst, total_kv);
            const kv_v_act = sliceKvActive(kv_v_dst, total_kv);
            const has_gate_src = (use_joined_qkvi and sc.attn_qkvi != null) or (!use_joined_qkvi and attn_q_full != null);
            const hint_rot_epi_ok = profile.qsa_kind == .hint8_joined_qkvi and isHintTrunkLinear(f.o_proj) and has_gate_src and
                m_u32 <= step_kernels.DENSE_GEMV_MAX_ROWS and
                lin_sc_attn.rot_bf16 != null;
            var did_fused_sdpa_gate = false;
            var did_fused_merge_gate = false;
            const oq4e_sdpa_plan = if (did_oq4e_prep_qk and !use_sparse_qsa)
                turbonax_qsa.selectDenseSdpaUnifiedPlan(slot_state.kv_pos + 1, total_kv_u32, .bf16)
            else
                null;
            if (did_oq4e_prep_qk and !use_sparse_qsa and oq4e_sdpa_plan != null and
                sc.oq4e_sdpa_maxs != null and sc.oq4e_sdpa_sums != null and
                sc.oq4e_sdpa_p1_outs != null and sc.oq4e_sdpa_p2_partials != null)
            {
                const k_raw_2d = try viewAs(attn_k_raw.?, &.{ m, kv_tot }, .bfloat16);
                const v_raw_2d = try viewAs(attn_v_raw.?, &.{ m, kv_tot }, .bfloat16);
                const gate_sig_2d = try viewAs(attn_q_gate.?, &.{ m, q_tot }, .bfloat16);
                const oq4e_out_2d = try viewAs(attn_mhd.?, &.{ m, q_tot }, .bfloat16);
                try encodeOq4eFullAttnDenseSdpaAndOProj(dev, pcache, enc, f, kv_k_dst, kv_v_dst, total_kv_u32, sdpa_scale, .{
                    .q_full = attn_q_full.?,
                    .k_raw = k_raw_2d,
                    .v_raw = v_raw_2d,
                    .idx_qk_raw = qsa_qk_src,
                    .q_rot = attn_q_rot.?,
                    .gate_sig = gate_sig_2d,
                    .sdpa_out = oq4e_out_2d,
                    .sdpa_maxs = sc.oq4e_sdpa_maxs.?,
                    .sdpa_sums = sc.oq4e_sdpa_sums.?,
                    .sdpa_p1_outs = sc.oq4e_sdpa_p1_outs.?,
                    .sdpa_p2_partials = sc.oq4e_sdpa_p2_partials.?,
                }, br_out);
                did_oq4e_dense_sdpa = true;
            } else if (!did_oq4e_prep_qk and !use_sparse_qsa and hint_rot_epi_ok and
                !QsaServingPolicy.useLegacyHintDenseSdpa(true, m_u32, slot_state.kv_pos) and
                attn_q_rot != null and
                sc.oq4e_sdpa_maxs != null and sc.oq4e_sdpa_sums != null and sc.oq4e_sdpa_p1_outs != null and
                turbonax_qsa.selectDenseSdpaUnifiedPlan(slot_state.kv_pos + 1, total_kv_u32, .fwht256_rot) != null)
            {
                const q_proj_gate_src: qs.Tensor = if (use_joined_qkvi) sc.attn_qkvi.? else attn_q_full.?;
                const x_rot_o = lin_sc_attn.rot_bf16.?;
                _ = try fc_dispatch.encodeQsaDenseSdpaUnified(dev, pcache, enc, .{
                    .queries = attn_q_rot.?,
                    .kv_k_cache = kv_k_dst,
                    .kv_v_cache = kv_v_dst,
                    .gate_in = q_proj_gate_src,
                    .x_rot = x_rot_o,
                    .n_keys = total_kv_u32,
                    .scale = sdpa_scale,
                    .epilogue = .fwht256_rot,
                    .gate_mode = .raw_exact_exp,
                    .scratch = .{
                        .maxs = sc.oq4e_sdpa_maxs.?,
                        .sums = sc.oq4e_sdpa_sums.?,
                        .p1_outs = sc.oq4e_sdpa_p1_outs.?,
                    },
                });
                did_fused_sdpa_gate = true;
            } else if (use_sparse_qsa) {
                if (use_tnx_qsa_fast) {
                    const k_pool_active_3d = try viewAs(slot_state.qsa_k_pools[full_idx], &.{ 1, @intCast(nb_after), 128 }, .bfloat16);
                    const ids_3d = try viewAs(qsa_ids, &.{ 1, m, @intCast(block_topk) }, .int32);

                    if (!did_prep_idx_q) {
                        _ = try fc_dispatch.encodeQsaPrepIdxQ(dev, pcache, enc, .{
                            .qk = try viewAs(qsa_qk_src, &.{ 1, m, qsa_qk_dim }, .bfloat16),
                            .q_norm = f.idx_q_norm,
                            .pos = qsa_pos_i32.?,
                            .out = qsa_q_rot,
                            .rope_dims = 64,
                            .rope_theta = cfg.rope_theta,
                            .eps = cfg.rms_norm_eps,
                            .use_offset = true,
                            .offset = @intCast(slot_state.kv_pos),
                        });
                        enc.memoryBarrierBuffers();
                        did_prep_idx_q = true;
                    }

                    if (m_u32 == 1 and nb_after <= turbonax_qsa.verify_score_decode.MAX_NB_HIST) {
                        // Plugin-exact BF16 decode scoring (`encodeScoreDecode` + single-owner
                        // `encodeSelectAuto`: single-TG < 64K, 16-way split >= 64K / nb >= 16384).
                        const scores_f32 = try viewAs(qsa_scores, &.{ 1, m, @intCast(nb_after) }, .float32);
                        _ = try turbonax_qsa.encodeScoreDecode(dev, pcache.raw, enc, .{
                            .q = qsa_q_rot,
                            .pool = k_pool_active_3d,
                            .out = scores_f32,
                        });
                        enc.memoryBarrierBuffers();
                        const split_local_d: ?qs.Tensor = if (turbonax_qsa.shouldUseSplitSelect(.float32, m_u32, nb_after, block_topk))
                            sc.qsa_select_split_local
                        else
                            null;
                        _ = try fc_dispatch.encodeQsaSelectAuto(dev, pcache, enc, .{
                            .scores = scores_f32,
                            .ids = ids_3d,
                            .local_ids = split_local_d,
                            .q_offset = @intCast(slot_state.kv_pos),
                            .ratio = 4,
                            .policy = .f32_t512_k512_d11,
                        });
                        enc.memoryBarrierBuffers();
                    } else {
                        // Fast composable `turbonax_qsa` NAX INT8 score/select (`#43`).
                        // When persistent `qsa_k_pool_{q,s}` are present on `slot_state`, quantize ONLY
                        // newly pooled blocks `[q_done .. nb_after]` (O(N) across chunked prefill instead
                        // of O(N_chunks^2), 0-ULP bit-identical because `encodeInt8RowQuant` is pure row-wise).
                        const has_persist_q = full_idx < slot_state.qsa_k_pool_q.len and
                            full_idx < slot_state.qsa_k_pool_s.len and
                            full_idx < slot_state.qsa_k_pool_q_len.len;
                        const pool_q_base = if (has_persist_q) slot_state.qsa_k_pool_q[full_idx] else qsa_k_pool_q.?;
                        const pool_s_base = if (has_persist_q) slot_state.qsa_k_pool_s[full_idx] else qsa_k_pool_s.?;
                        const pool_q_act = try viewAs(pool_q_base, &.{ 1, @intCast(nb_after), 128 }, .int8);
                        const pool_s_act = try viewAs(pool_s_base, &.{@intCast(nb_after)}, .float32);
                        _ = try turbonax_qsa.int8.encodeInt8RowQuant(dev, pcache.raw, enc, .{
                            .src = qsa_q_rot,
                            .q_out = qsa_q_q.?,
                            .s_out = qsa_q_s.?,
                        });
                        if (has_persist_q) {
                            const q_done: u32 = @min(slot_state.qsa_k_pool_q_len[full_idx], nb_cached);
                            if (q_done < nb_after) {
                                const delta_nb: u32 = nb_after - q_done;
                                const src_delta = try viewAs(try slot_state.qsa_k_pools[full_idx].advanceBytes(@as(usize, q_done) * 128 * 2), &.{ 1, @intCast(delta_nb), 128 }, .bfloat16);
                                const q_delta = try viewAs(try pool_q_base.advanceBytes(@as(usize, q_done) * 128), &.{ 1, @intCast(delta_nb), 128 }, .int8);
                                const s_delta = try viewAs(try pool_s_base.advanceBytes(@as(usize, q_done) * 4), &.{@intCast(delta_nb)}, .float32);
                                _ = try turbonax_qsa.int8.encodeInt8RowQuant(dev, pcache.raw, enc, .{
                                    .src = src_delta,
                                    .q_out = q_delta,
                                    .s_out = s_delta,
                                });
                            }
                            if (full_idx < st.pending_qsa_q_len.len) st.pending_qsa_q_len[full_idx] = nb_after;
                        } else {
                            _ = try turbonax_qsa.int8.encodeInt8RowQuant(dev, pcache.raw, enc, .{
                                .src = k_pool_active_3d,
                                .q_out = pool_q_act,
                                .s_out = pool_s_act,
                            });
                        }
                        enc.memoryBarrierBuffers();

                        try encodeQsaScoreSelectTiledNax(
                            dev,
                            pcache,
                            enc,
                            qsa_q_q.?,
                            qsa_q_s.?,
                            pool_q_act,
                            pool_s_act,
                            qsa_scores,
                            qsa_ids,
                            ids_3d,
                            m_u32,
                            nb_after,
                            block_topk,
                            slot_state.kv_pos,
                        );
                    }

                    if (m_u32 > 1) {
                        try validateTnxQsaPrefillScratch(&sc);
                        const kv_splits = try turbonax_qsa.planKvStatsSplits(total_kv_u32);
                        const part_act = try viewAs(qsa_kv_part.?, &.{ 2, 2, @intCast(kv_splits), 256 }, .float32);
                        const kq_act = try viewAs(qsa_kv_kq.?, &.{ 1, 2, @intCast(l_pad), 256 }, .int8);
                        const vq_act = try viewAs(qsa_kv_vq.?, &.{ 1, 2, @intCast(l_pad), 256 }, .int8);
                        const ks_act = try viewAs(qsa_kv_ks.?, &.{@intCast(2 * l_pad)}, .float32);

                        _ = try turbonax_qsa.encodeKvStatsPart(dev, pcache.raw, enc, .{
                            .k = kv_k_act,
                            .v = kv_v_act,
                            .part = part_act,
                        });
                        if (!did_prequant_q) {
                            _ = try turbonax_qsa.int8.encodeInt8RowQuantD256(dev, pcache.raw, enc, .{
                                .src = attn_q_rot.?,
                                .q_out = qsa_attn_qq.?,
                                .s_out = qsa_attn_qs.?,
                            });
                        }
                        enc.memoryBarrierBuffers();

                        _ = try turbonax_qsa.encodeKvStatsMerge(dev, pcache.raw, enc, .{
                            .part = part_act,
                            .k_mu = qsa_k_mu.?,
                            .vm = qsa_vm.?,
                            .k_len = total_kv_u32,
                        });
                        enc.memoryBarrierBuffers();

                        _ = try turbonax_qsa.encodeKvPrep256(dev, pcache.raw, enc, .{
                            .k = kv_k_act,
                            .v = kv_v_act,
                            .k_mu = qsa_k_mu.?,
                            .vm = qsa_vm.?,
                            .kq = kq_act,
                            .ks = ks_act,
                            .vq = vq_act,
                            .blk_kv = true,
                        });
                        enc.memoryBarrierBuffers();

                        _ = try fc_dispatch.encodeQsaPrefillNaxI8Paired(dev, pcache, enc, .{
                            .q_q = qsa_attn_qq.?,
                            .q_s = qsa_attn_qs.?,
                            .k_q = kq_act,
                            .k_s = ks_act,
                            .v_q = vq_act,
                            .vm = qsa_vm.?,
                            .blocks = ids_3d,
                            .out = attn_sdpa,
                            .offset = @intCast(slot_state.kv_pos),
                            .k_len = total_kv_u32,
                            .scale = sdpa_scale,
                        });
                    } else {
                        const dec_plan = try turbonax_qsa.QsaDecodeSplitPlan.init(total_kv_u32, 512, 4);
                        const pacc_act = try viewAs(qsa_pacc, &.{ 16, @intCast(dec_plan.n_splits), 256 }, .float32);
                        const pml_act = try viewAs(qsa_pml, &.{ 16, @intCast(dec_plan.n_splits), 2 }, .float32);
                        const dp_spec: turbonax_qsa.decode.DecodePartsSpec = .{
                            .q = attn_q_rot.?,
                            .k = kv_k_dst,
                            .v = kv_v_dst,
                            .blocks = ids_3d,
                            .pacc = pacc_act,
                            .pml = pml_act,
                            .scale = sdpa_scale,
                            .plan = dec_plan,
                        };
                        _ = try fc_dispatch.encodeQsaDecodeParts(dev, pcache, enc, dp_spec);
                        enc.memoryBarrierBuffers();
                        if (did_oq4e_prep_qk and attn_gated != null) {
                            const gate_sig_2d = try viewAs(attn_q_gate.?, &.{ m, q_tot }, .bfloat16);
                            _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
                                .pacc = pacc_act,
                                .pml = pml_act,
                                .gate_in = gate_sig_2d,
                                .out = attn_gated.?,
                                .epilogue = .bf16,
                                .gate_mode = .pre_sigmoid_bf16,
                            });
                            did_fused_merge_gate = true;
                        } else if (hint_rot_epi_ok) {
                            const q_proj_gate_src: qs.Tensor = if (use_joined_qkvi) sc.attn_qkvi.? else attn_q_full.?;
                            _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
                                .pacc = pacc_act,
                                .pml = pml_act,
                                .gate_in = q_proj_gate_src,
                                .x_rot = lin_sc_attn.rot_bf16.?,
                                .epilogue = .fwht256_rot,
                                .gate_mode = .raw_exact_exp,
                            });
                            did_fused_merge_gate = true;
                        } else {
                            // Fallback when `encodeQsaDecodeMergeGate` is ineligible (`!did_oq4e_prep_qk and !hint_rot_epi_ok`).
                            _ = try turbonax_qsa.encodeDecodeMerge(dev, pcache.raw, enc, .{
                                .pacc = pacc_act,
                                .pml = pml_act,
                                .out = attn_sdpa,
                                .plan = dec_plan,
                            });
                        }
                    }
                } else {
                    if (active_route != .oq4e or dev.info.supportsNax()) {
                        try guardSlowFallback(.qsa_sparse_fallback, cfg, li, m_u32, active_route, "qsa_non_tnx_sparse_fallback");
                    }
                    if (!did_prep_idx_q) {
                        const qsa_q_raw_t = qsa_q_raw.?;
                        const qsa_q_norm_t = qsa_q_norm.?;
                        if (use_joined_qkvi) {
                            try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, qsa_qk_raw, try viewAs(qsa_q_raw_t, &.{ m, qsa_q_dim }, .bfloat16), m_u32, qsa_nh + 1, 0, qsa_nh, qsa_hd);
                            enc.memoryBarrierBuffers();
                        }
                        try encodeIndexQueryNormRope(dev, pcache.raw, enc, qsa_q_raw_t, f.idx_q_norm, qsa_q_norm_t, qsa_q_rot, m, @intCast(qsa_nh), @intCast(qsa_hd), qsa_rope_dim, cfg.rope_theta, cfg.rms_norm_eps, @intCast(slot_state.kv_pos));
                        enc.memoryBarrierBuffers();
                    }
                    const k_pool_active = try viewAs(slot_state.qsa_k_pools[full_idx], &.{ @intCast(nb_after), @intCast(qsa_hd) }, .bfloat16);
                    const ids_active = try viewAs(qsa_ids, &.{ m, @intCast(block_topk) }, .int32);
                    try encodeQsaScoreSelectTiledBf16Fallback(
                        dev,
                        pcache,
                        enc,
                        qsa_q_rot,
                        qsa_q_norm,
                        k_pool_active,
                        qsa_scores,
                        qsa_ids,
                        ids_active,
                        qsa_nh,
                        qsa_hd,
                        qsa_blk_sz,
                        m_u32,
                        nb_after,
                        block_topk,
                        slot_state.kv_pos,
                    );

                    if (m_u32 > 1) {
                        _ = try turbonax_qsa.bf16.encodeQsaGatherPrefill(dev, pcache.raw, enc, .{
                            .q = attn_q_rot.?,
                            .k = kv_k_act,
                            .v = kv_v_act,
                            .blk_ids = ids_active,
                            .out = attn_sdpa,
                        }, .{
                            .blk_size = qsa_blk_sz,
                            .q_offset = slot_state.kv_pos,
                            .local_tail = true,
                            .scale = sdpa_scale,
                        });
                    } else {
                        const fb_ns: i32 = @intCast(turbonax_qsa.bf16.QSA_DECODE_MERGE_NS);
                        const fb_pacc = try viewAs(qsa_pacc, &.{ @intCast(hq), fb_ns, @intCast(hd) }, .float32);
                        const fb_pml = try viewAs(qsa_pml, &.{ @intCast(hq), fb_ns, 2 }, .float32);
                        _ = try turbonax_qsa.bf16.encodeQsaGatherDecodePartial(dev, pcache.raw, enc, .{
                            .q = attn_q_rot.?,
                            .k = kv_k_act,
                            .v = kv_v_act,
                            .blocks = ids_active,
                            .pacc = fb_pacc,
                            .pml = fb_pml,
                        }, .{
                            .ratio = qsa_blk_sz,
                            .k_len = @intCast(total_kv),
                            .n_splits = turbonax_qsa.bf16.QSA_DECODE_MERGE_NS,
                            .scale = sdpa_scale,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try turbonax_qsa.bf16.encodeQsaGatherDecodeMerge(dev, pcache.raw, enc, .{
                            .pacc = fb_pacc,
                            .pml = fb_pml,
                            .out = attn_sdpa,
                        });
                    }
                }
            } else if (m_u32 >= 9 and dev.info.supportsNax() and total_kv >= m) {
                // Match Stock MLX `stockSdpaChoice` (`qL > 8` -> `.full_nax` -> `.full_nax_stock`
                // `steel_attention_dsplit_bfloat16_bq64_bk32_bd256_wm4_wn2_maskbfloat16`):
                // both 2x faster than `qs_dense_sdpa_mlx_bf16` and 0-ULP exact with served plugin.
                const fnax = try planFullNaxSdpa(dev.info, hq, hkv, m_u32, @intCast(total_kv), hd, true, false);
                try qs_ops.mlx_sdpa_stock.dispatchFull(
                    dev,
                    pcache.raw,
                    enc,
                    attn_q_rot.?,
                    kv_k_act,
                    kv_v_act,
                    null,
                    .{ 0, 0, 0 },
                    null,
                    attn_sdpa,
                    sdpa_scale,
                    true,
                    -1,
                    true,
                    fnax.bq,
                    fnax.bk,
                    fnax.wm,
                    fnax.wn,
                    .mlx_abi,
                );
            } else {
                try qs_ops.ops.sdpa(
                    dev,
                    pcache.raw,
                    enc,
                    attn_q_rot.?,
                    kv_k_act,
                    kv_v_act,
                    attn_sdpa,
                    sdpa_scale,
                    true,
                    slot_state.kv_pos,
                    .mlx,
                );
            }
            telemetry.record(.qsa_attn);
            enc.memoryBarrierBuffers();

            // Output gate * attn_out -> o_proj (unified QSA gate epilogue or fused MergeGate/DenseSdpa)
            if (did_oq4e_dense_sdpa) {
                telemetry.record(.sigtab_gate);
                telemetry.record(.affine_small_m);
            } else if (did_fused_sdpa_gate) {
                const x_rot_o = lin_sc_attn.rot_bf16.?;
                try encodeHintOutProjGemv(dev, pcache, enc, x_rot_o, f.o_proj, br_out);
            } else if (did_oq4e_prep_qk) {
                // Sparse QSA on oQ4e decode: `attn_q_gate` already holds `sigmoid(gate)` from
                // `encodeOq4ePrepQk`; either `encodeQsaDecodeMergeGate` already produced `attn_gated`,
                // or `encodeQsaAttnGateEpilogue` transposes + multiplies in 1 launch.
                const attn_gated_t = attn_gated.?;
                if (!did_fused_merge_gate) {
                    const gate_sig_2d = try viewAs(attn_q_gate.?, &.{ m, q_tot }, .bfloat16);
                    _ = try fc_dispatch.encodeQsaAttnGateEpilogue(dev, pcache, enc, .{
                        .attn_out = attn_sdpa,
                        .gate_in = gate_sig_2d,
                        .out = attn_gated_t,
                        .epilogue = .bf16,
                        .gate_mode = .pre_sigmoid_bf16,
                    });
                    enc.memoryBarrierBuffers();
                }
                telemetry.record(.sigtab_gate);
                const q8_o_spec: turbonax_nax_bf16.row_exact_qmv.SingleSpec = .{
                    .x_in = attn_gated_t,
                    .w_q = f.o_proj.affine.w_q,
                    .scales = f.o_proj.affine.scales,
                    .biases = f.o_proj.affine.biases,
                    .y_out = br_out,
                };
                _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, q8_o_spec);
                telemetry.record(.affine_small_m);
            } else if (hint_rot_epi_ok) {
                const x_rot_o = lin_sc_attn.rot_bf16.?;
                if (!did_fused_merge_gate) {
                    const q_proj_gate_src: qs.Tensor = if (use_joined_qkvi) sc.attn_qkvi.? else attn_q_full.?;
                    _ = try fc_dispatch.encodeQsaAttnGateEpilogue(dev, pcache, enc, .{
                        .attn_out = attn_sdpa,
                        .gate_in = q_proj_gate_src,
                        .x_rot = x_rot_o,
                        .epilogue = .fwht256_rot,
                        .gate_mode = .raw_exact_exp,
                    });
                    enc.memoryBarrierBuffers();
                }
                try encodeHintOutProjGemv(dev, pcache, enc, x_rot_o, f.o_proj, br_out);
            } else if (has_gate_src and use_prefill_gate_quant_epi) {
                const q_proj_gate_src: qs.Tensor = if (use_joined_qkvi) sc.attn_qkvi.? else attn_q_full.?;
                const xq_o = lin_sc_attn.quant_i8.?;
                const xs_o = lin_sc_attn.quant_s.?;
                // ALL HINT prompt chunks (`M >= 13`) permanently use `encodeAttnGateMulQuantPrefill`
                // (`QsaServingPolicy.useMainAttnGateMulQuantPrefill`; `qsa_attn_gate_epi_quant_i8` has 0 launches).
                _ = try turbonax_qsa.encodeAttnGateMulQuantPrefill(dev, pcache.raw, enc, .{
                    .attn_out = attn_sdpa,
                    .q_proj = q_proj_gate_src,
                    .xq = xq_o,
                    .xs = xs_o,
                });
                const o_i8 = try resolveHintTrunkI8(dev, pcache.raw, enc, f.o_proj, sc.trunk_i8.attn);
                enc.memoryBarrierBuffers();
                if (!unpack.gu_half0_unpacked) {
                    if (gu_unpack_opt) |gu| if (canSplitHint4lHalf(gu.w_pack, gu.m_scales) and
                        gu.q_out.byteOffset() >= sc.hc_phase_end and
                        tensorsDisjoint(gu.q_out, xq_o) and
                        tensorsDisjoint(gu.q_out, xs_o) and
                        tensorsDisjoint(gu.q_out, br_out))
                    {
                        try encodeHint4lUnpackHalf(dev, pcache.raw, enc, gu, 0, .win1_oproj_gu_half0);
                        unpack.gu_half0_unpacked = true;
                    };
                }
                _ = try turbonax_dense_int8.encodeDenseFold(dev, pcache.raw, enc, .{
                    .x = xq_o,
                    .w = o_i8.w_q,
                    .xs = xs_o,
                    .ws = o_i8.w_s,
                    .y = br_out,
                    .schedule = .auto,
                });
            } else {
                // Generic fallback (`routes/oq4e` or non-16x256 synthetic geometry).
                if (fits_oq4e_attn_dec or isHintTrunkLinear(f.o_proj)) {
                    try guardSlowFallback(.attn_unfused_gate_oproj, cfg, li, m_u32, active_route, "unfused_gate_mul_oproj");
                }
                const attn_mhd_t = attn_mhd.?;
                const attn_gated_t = attn_gated.?;
                try qs_ops.ops.copyStrided(dev, pcache.raw, enc, viewMhdFromBhsd(attn_sdpa, m, @intCast(hq), @intCast(hd)), attn_mhd_t);
                enc.memoryBarrierBuffers();

                const attn_2d = try viewAs(attn_mhd_t, &.{ m, q_tot }, .bfloat16);
                const gate_2d = try viewAs(attn_q_gate.?, &.{ m, q_tot }, .bfloat16);
                if (profile.usesOq4eAffine() and weights.sigtab_bf16 != null) {
                    _ = try turbonax_nax_bf16.sigtab_gates.encodeSigmoidGateMul(dev, pcache.raw, enc, .{
                        .x = attn_2d,
                        .gate = gate_2d,
                        .sigtab = weights.sigtab_bf16.?,
                        .y_out = attn_gated_t,
                        .group_size = 1,
                    });
                    telemetry.record(.sigtab_gate);
                    enc.memoryBarrierBuffers();
                    var o_cache: linear_dispatch.ActCache = .{};
                    try linear_dispatch.encodeLinear(dev, pcache, enc, attn_gated_t, f.o_proj, br_out, &o_cache, lin_sc_attn);
                    if (m_u32 <= 16) {
                        if (f.o_proj == .q4_g64) telemetry.record(.q4_row_inv) else if (f.o_proj == .affine) telemetry.record(.affine_small_m);
                    }
                } else {
                    const attn_sig_g_t = attn_sig_g.?;
                    try qs_ops.ops.sigmoid(dev, pcache.raw, enc, gate_2d, attn_sig_g_t, .mlx);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, attn_2d, attn_sig_g_t, attn_gated_t, .mul);
                    enc.memoryBarrierBuffers();
                    var o_cache: linear_dispatch.ActCache = .{};
                    try linear_dispatch.encodeLinear(dev, pcache, enc, attn_gated_t, f.o_proj, br_out, &o_cache, lin_sc_attn);
                }
            }
            enc.memoryBarrierBuffers();
            st.full_idx += 1;
            }
}

/// Canonical Block 3 & 4: Fused post-attention HC write + pre-MLP HC read
/// plus optional concurrent DFlash2 `.mlp_mix` capture.
fn encodeBlockPostAttnHcRead(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    hc_mlp: model_weights.HcTensorBlock,
    li: usize,
) DataflowError!void {
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const cfg = bctx.cfg;
    const slot_state = bctx.slot_state;
    const telemetry = bctx.telemetry;
    const sc = bctx.sc;
    const hc_sc = bctx.hc_sc;
    const mixed = sc.mixed;
    const br_out = sc.br_out;
    const m_u32 = bctx.m_u32;
    const h_u32 = bctx.h_u32;
    const h = bctx.h;
    const is_readonly_verify = bctx.is_readonly_verify;

    var hc_sc_eff = hc_sc;
    hc_sc_eff.trunk_hc_down = sc.trunk_i8.hc_down;
    hc_sc_eff.trunk_hc_up = sc.trunk_i8.hc_up;
    try encodeHcReadFused(dev, pcache, enc, st.h_cur, hc_mlp, cfg.rms_norm_eps, mixed, st.inj_nxt, .{
        .prev_out = br_out,
        .prev_inj = st.inj_cur,
        .h_next = st.h_nxt,
    }, hc_sc_eff);
    telemetry.record(.hc_mix);
    std.mem.swap(qs.Tensor, &st.h_cur, &st.h_nxt);
    std.mem.swap(qs.Tensor, &st.inj_cur, &st.inj_nxt);

    // Optional DFlash2 `.mlp_mix` target-layer capture (concurrent with MoE — zero extra barrier).
    if (slot_state.dflash2_tap) |df2_tap| {
        if (df2_tap.mode == .mlp_mix) {
            if (df2_tap.capturesLayer(@intCast(li))) |tap_slot| {
                if (tap_slot < df2_tap.out_taps.len) {
                    const cap_rows: u32 = @min(m_u32, df2_tap.max_rows);
                    const tail_off: u32 = m_u32 - cap_rows;
                    const cap_i32: i32 = @intCast(cap_rows);
                    const src_off_b: usize = @as(usize, tail_off) * @as(usize, h_u32) * 2;
                    const src_tail = try viewAs(try mixed.advanceBytes(src_off_b), &.{ cap_i32, h }, .bfloat16);
                    const dst_tap = try viewAs(df2_tap.out_taps[tap_slot], &.{ cap_i32, h }, .bfloat16);
                    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, src_tail, dst_tap);
                    slot_state.dflash2_tap_captured_rows = cap_rows;
                    if (is_readonly_verify) {
                        slot_state.verify_capture.?.dflash2_captured_rows = cap_rows;
                    }
                }
            }
        }
    }
}

/// Single-owner dispatch predicate for opt-in wide RegDirect MoE (`MLX_SERVE_QWEN4_GROUP_EXPERTS=1`):
/// requires the plan-allocated scratch slot (`has_plan_slot`) first so hybrid packed-trunk models never mismatch.
pub fn shouldDispatchGroupRegdirect(
    has_plan_slot: bool,
    regime: forward_plan.ExecRegime,
    pack_opt: ?turbonax_nax_int8.MoeUnifiedPack,
    m_u32: u32,
    enabled: bool,
    supports_nax: bool,
    has_hint8_shared: bool,
    cfg: config.Config,
    sh_inter: i32,
) bool {
    const pack = pack_opt orelse return false;
    return has_plan_slot and
        MoeServingPolicy.useGroupHint4v2Regdirect(regime == .decode_batch, pack, m_u32, enabled) and
        supports_nax and
        has_hint8_shared and
        cfg.num_experts == turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM and
        cfg.hidden_size == turbonax_nax_int8.graphs.SUPPORTED_K_OUT and
        cfg.moe_intermediate_size == turbonax_nax_int8.graphs.SUPPORTED_INTER and
        sh_inter == @as(i32, @intCast(turbonax_nax_int8.moe_dense_stage1.INTER_DIM)) and
        cfg.num_experts_per_tok == 8;
}

/// Single-owner dispatch predicate for opt-in wide Q2+HINT8 LM head (`MLX_SERVE_QWEN4_GROUP_Q2_HEAD=1`):
/// requires the plan-allocated scratch slot (`has_plan_slot`) first so plan and dispatch can never disagree.
pub fn shouldDispatchGroupQ2Head(
    has_plan_slot: bool,
    active_route: route.ActiveRoute,
    m_u32: u32,
    k_req: u32,
    enabled: bool,
    has_lm_head_q2: bool,
    is_hint_lm_head: bool,
) bool {
    return has_plan_slot and
        step_kernels.Q2LmHeadPolicy.useGroupQ2Head(true, active_route, m_u32, k_req, enabled) and
        has_lm_head_q2 and
        is_hint_lm_head;
}

/// Canonical Block 5: MoE Router + Routed Experts + Shared Expert driven by `bctx.profile.moe_kind`.
fn encodeBlockMoe(
    bctx: *const BlockEncodeCtx,
    moe: *const model_weights.MoeTensorBlock,
    unpack: *LayerUnpackOverlap,
    li: usize,
) DataflowError!void {
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const weights = bctx.weights;
    const cfg = bctx.cfg;
    const active_route = bctx.active_route;
    const profile = bctx.profile;
    const telemetry = bctx.telemetry;
    const sc = bctx.sc;
    const mixed = sc.mixed;
    const br_out = sc.br_out;
    var lin_sc_h = sc.lin_sc_h;
    lin_sc_h.trunk_i8 = sc.trunk_i8.shared_gu;
    var lin_sc_sh = sc.lin_sc_sh;
    lin_sc_sh.trunk_i8 = sc.trunk_i8.shared_dn;
    const m_u32 = bctx.m_u32;
    const m = bctx.m;
    const moe_rows = moeLaunchRows(bctx.regime, m_u32);
    const h_u32 = bctx.h_u32;
    const h = bctx.h;
    const topk = bctx.topk;
    const num_e = bctx.num_e;
    const i_moe = bctx.i_moe;
    const ta = bctx.ta;
    const sh_inter = bctx.sh_inter;
    const unpack_min_m = bctx.unpack_min_m;
    const r_inds = sc.r_inds;
    const r_scores = sc.r_scores;
    const r_sg = sc.r_sg;
    const r_logits_mlx = sc.r_logits_mlx;
    const r_logits_bf16 = sc.r_logits_bf16;
    const oq4e_moe_h = sc.oq4e_moe_h;
    const moe_y1 = sc.moe_y1;
    const moe_mid = sc.moe_mid;
    const moe_mid_q = sc.moe_mid_q;
    const moe_mid_s = sc.moe_mid_s;
    const moe_y2_acc = sc.moe_y2_acc;
    const sh_g = sc.sh_g;
    const sh_u = sc.sh_u;
    const sh_act = sc.sh_act;
    const sh_down = sc.sh_down;
    const transient_h4l = unpack.transient_h4l;
    const use_inline_h4l_s1 = unpack.use_inline_h4l_s1;
    const use_inline_h4l_s2 = unpack.use_inline_h4l_s2;
    const gu_unpack_opt = unpack.gu_unpack_opt;

    var moe_cache: linear_dispatch.ActCache = .{};
    const wr_t = switch (moe.router) {
        .bf16 => |t| t,
        else => return error.UnsupportedLinearLayout,
    };
    const wsg_t: ?qs.Tensor = if (profile.usesOq4eAffine()) null else try fusedGateOperand(moe, h);
    const use_prefill_router_i8 = weights.prefill_router == .int8 and
        moe_rows > turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M and
        m_u32 <= turbonax_nax_int8.prefill_router_i8.PREFILL_MAX_M and
        num_e == turbonax_nax_int8.prefill_router_i8.E_DIM and
        r_scores.dtype == .bfloat16 and r_sg.dtype == .bfloat16 and
        moe.router_q != null and moe.router_s != null and moe.sg_rot_f32 != null and
        lin_sc_h.quant_i8 != null and lin_sc_h.quant_s != null;
    const use_prefill_router_bf16 = profile.usesHint8Nax() and
        weights.prefill_router == .bf16 and
        moe_rows > turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M and
        r_logits_mlx != null and
        num_e == turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM;

    // Opt-in wide group HINT4v2 RegDirect experts (`MLX_SERVE_QWEN4_GROUP_EXPERTS=1`, `>= 24` rows,
    // `.decode_batch`, `.hint4v2_s16d16` experts + `.hint8` shared expert). Off by default; fails closed
    // if enabled and any required scratch/scale tensor is missing.
    const regdirect_h4_opt = Hint4ExpertViews.from(moe.experts);
    const want_group_regdirect = shouldDispatchGroupRegdirect(
        sc.regdir_y2 != null,
        bctx.regime,
        if (regdirect_h4_opt) |e4| e4.unified_pack else null,
        m_u32,
        bctx.group_experts_regdirect,
        dev.info.supportsNax(),
        moe.shared_gate_up != null and moe.shared_gate_up.? == .hint8 and moe.shared_down == .hint8,
        cfg,
        sh_inter,
    );
    if (want_group_regdirect) {
        const e4 = regdirect_h4_opt.?;
        const gu_s = e4.gu_s_enb orelse return error.UnifiedMoePreconditionFailed;
        const dn_s = e4.dn_s_enb orelse return error.UnifiedMoePreconditionFailed;
        const wsg = wsg_t orelse return error.UnifiedMoePreconditionFailed;
        const x_rot_m = lin_sc_h.rot_bf16 orelse return error.UnifiedMoePreconditionFailed;
        const xq_m = lin_sc_h.quant_i8 orelse return error.UnifiedMoePreconditionFailed;
        const xs_m = lin_sc_h.quant_s orelse return error.UnifiedMoePreconditionFailed;
        const sh_q = lin_sc_sh.quant_i8 orelse return error.UnifiedMoePreconditionFailed;
        const sh_s = lin_sc_sh.quant_s orelse return error.UnifiedMoePreconditionFailed;
        const rl_bf16 = r_logits_bf16 orelse return error.UnifiedMoePreconditionFailed;
        const mid_q = moe_mid_q orelse return error.UnifiedMoePreconditionFailed;
        const mid_s = moe_mid_s orelse return error.UnifiedMoePreconditionFailed;
        const reg_sp = sc.regdir_sorted_pair orelse return error.UnifiedMoePreconditionFailed;
        const reg_rm = sc.regdir_rmap orelse return error.UnifiedMoePreconditionFailed;
        const reg_ip = sc.regdir_inv_pair orelse return error.UnifiedMoePreconditionFailed;
        const reg_tiles = sc.regdir_tiles orelse return error.UnifiedMoePreconditionFailed;
        const reg_meta = sc.regdir_tile_meta orelse return error.UnifiedMoePreconditionFailed;
        const reg_y2 = sc.regdir_y2 orelse return error.UnifiedMoePreconditionFailed;
        if (r_scores.dtype != .bfloat16 or r_sg.dtype != .bfloat16) return error.UnifiedMoePreconditionFailed;

        const sgu = moe.shared_gate_up.?.hint8;
        const sdn = moe.shared_down.hint8;
        const r_inds_1d = try viewAs(r_inds, &.{ta}, .uint32);
        const r_scores_1d = try viewAs(r_scores, &.{ta}, .bfloat16);
        const r_sg_1d = try viewAs(r_sg, &.{m}, .bfloat16);
        const max_tiles = turbonax_nax_int8.prefill_route_sort.parMaxTiles(@intCast(ta));

        // Wave 0 (concurrent, read-only on `mixed`): router + shared gate || FWHT-256 + INT8 quant (`K=2048`).
        try encodeRotRouterGateRows(dev, pcache, enc, .{
            .x_in = mixed,
            .w_r = wr_t,
            .w_sg = wsg,
            .x_rot = x_rot_m,
            .r_logits = rl_bf16,
            .sg_logit = r_sg,
        }, m_u32);
        _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, .{
            .x = mixed,
            .q = xq_m,
            .s = xs_m,
            .variant = .auto,
        });
        enc.memoryBarrierBuffers();

        // Wave 1 (concurrent): router top-8 softmax || shared gate/up SwiGLU + INT8 quant.
        try encodeRouterSoftmaxRows(dev, pcache, enc, rl_bf16, r_inds, r_scores, m_u32);
        _ = try fc_dispatch.encodeMoeDenseStage1SwigluQuantB256Checked(dev, pcache, enc, .{
            .xq = xq_m,
            .w_gu = sgu.w_q,
            .xs = xs_m,
            .ws_gu = sgu.w_s,
            .act_q = sh_q,
            .act_s = sh_s,
        });
        enc.memoryBarrierBuffers();
        telemetry.record(.moe_router);

        // Wave 2 (concurrent): route sort + inverse map || shared down INT8 NAX GEMM (`N=2048, K=512`).
        // `ta <= 512` (`m <= 64`): single-pass `ParFastInv`; `513 <= ta <= 1024` (`m = 65..128`): 2-pass `ParPass1` + `ParPass2Inv`.
        const ta_u32: u32 = @intCast(ta);
        if (ta_u32 <= turbonax_nax_int8.prefill_route_sort.PAR_FAST_MAX_PAIRS) {
            _ = try fc_dispatch.encodeMoeRouteParFastInv(dev, pcache, enc, .{
                .inds = r_inds_1d,
                .sorted_pair = reg_sp,
                .rmap = reg_rm,
                .tiles = reg_tiles,
                .tile_meta = reg_meta,
                .inv_pair = reg_ip,
            });
            _ = try fc_dispatch.encodeDenseFoldChecked(dev, pcache, enc, .{
                .x = sh_q,
                .w = sdn.w_q,
                .xs = sh_s,
                .ws = sdn.w_s,
                .y = sh_down,
            });
            enc.memoryBarrierBuffers();
        } else {
            const reg_lr = sc.regdir_local_rank orelse return error.UnifiedMoePreconditionFailed;
            const reg_bh = sc.regdir_block_hist orelse return error.UnifiedMoePreconditionFailed;
            _ = try fc_dispatch.encodeMoeRouteParPass1(dev, pcache, enc, .{
                .inds = r_inds_1d,
                .local_rank = reg_lr,
                .block_hist = reg_bh,
            });
            _ = try fc_dispatch.encodeDenseFoldChecked(dev, pcache, enc, .{
                .x = sh_q,
                .w = sdn.w_q,
                .xs = sh_s,
                .ws = sdn.w_s,
                .y = sh_down,
            });
            enc.memoryBarrierBuffers();
            _ = try fc_dispatch.encodeMoeRouteParPass2Inv(dev, pcache, enc, .{
                .inds = r_inds_1d,
                .local_rank = reg_lr,
                .block_hist = reg_bh,
                .sorted_pair = reg_sp,
                .rmap = reg_rm,
                .tiles = reg_tiles,
                .tile_meta = reg_meta,
                .inv_pair = reg_ip,
            });
            enc.memoryBarrierBuffers();
        }

        // Wave 3: HINT4v2 RegDirect Stage 1 + SwiGLU -> `moe_mid [P, 512] bf16`.
        _ = try fc_dispatch.encodeHint4v2MoeRegdirectS1(dev, pcache, enc, .{
            .xq = xq_m,
            .w_q = e4.gu_w,
            .w_m = e4.gu_m,
            .xs = xs_m,
            .ws = gu_s,
            .tiles = reg_tiles,
            .tile_meta = reg_meta,
            .rmap = reg_rm,
            .act_sw = moe_mid,
            .max_tiles = max_tiles,
        });
        enc.memoryBarrierBuffers();

        // Wave 4: FWHT-256 + INT8 quant (`K=512`) on `moe_mid -> (mid_q, mid_s)`.
        _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, .{
            .x = moe_mid,
            .q = mid_q,
            .s = mid_s,
            .variant = .auto,
        });
        enc.memoryBarrierBuffers();

        // Wave 5: HINT4v2 RegDirect Stage 2 -> `reg_y2 [P, 2048] bf16` (sorted pairs, score-weighted).
        _ = try fc_dispatch.encodeHint4v2MoeRegdirectS2(dev, pcache, enc, .{
            .act_q = mid_q,
            .w_dn_q = e4.dn_w,
            .w_dn_m = e4.dn_m,
            .act_s = mid_s,
            .ws_dn = dn_s,
            .tiles = reg_tiles,
            .tile_meta = reg_meta,
            .sorted_pair = reg_sp,
            .scores = r_scores_1d,
            .y2_sorted = reg_y2,
            .max_tiles = max_tiles,
        });
        enc.memoryBarrierBuffers();

        // Wave 6: inverse-gathered top-8 sum + gated shared expert -> `br_out [m, 2048] bf16`.
        _ = try fc_dispatch.encodeSumTopkSharedInvChecked(dev, pcache, enc, .{
            .y_pairs = reg_y2,
            .inv_pair = reg_ip,
            .shared = sh_down,
            .gate = r_sg_1d,
            .out = br_out,
        });
        enc.memoryBarrierBuffers();
        if (bctx.regdirect_moe_launches) |cnt| cnt.* += 1;
        telemetry.record(.moe_stage1);
        telemetry.record(.moe_stage2);
        return;
    }

    // Single-owner unified MoE resolver: fails closed with `error.UnifiedMoePreconditionFailed`
    // for HINT4L (`M = 1..16`) and served HINT8 (`M = 1..4`) if ANY precondition is missing —
    // never silently falls through to `encodeHint8SmallMMoe` or hybrid (`M >= 17`).
    const unified_moe_pack = try resolveValidatedUnifiedMoePack(moe, cfg, moe_rows, sh_inter, .{
        .has_moe_u_act = sc.moe_u_act != null,
        .has_moe_u_sw_f32 = sc.moe_u_sw_f32 != null,
        .has_rot_bf16 = lin_sc_h.rot_bf16 != null,
        .has_r_logits_bf16 = r_logits_bf16 != null,
        .has_r_logits_mlx = r_logits_mlx != null,
        .has_wsg_t = wsg_t != null,
        .r_scores_dtype = r_scores.dtype,
        .r_sg_dtype = r_sg.dtype,
    });

    if (unified_moe_pack) |u_pack| {
        // Unified KGDAG MoE (`turbonax_nax_int8.moe_unified`, Epic #208 + #250 Router-in-S1; `MoeServingPolicy`):
        //   - Form 2: HINT4L `M = 1..16`, HINT8 `M = 1..4`: Router Softmax + Top-8 folded into S1 prologue
        //     (`encodeMoeRotRouterGateEk -> barrier -> S1+Router -> MidFwht256 -> S2`, skipping standalone
        //     `encodeMoeRouterSoftmax` + barrier); HINT8 `M = 5..16` routes to `encodeHint8SmallMMoe`.
        //   - Form 1 (oQ4e): `M = 1` Router Top-8 folded into `DecodeS1FusedRouter -> DecodeS2` (skipping
        //     standalone `encodeMoeRouterTopkMlx` + barrier); `M = 2..16` standalone `encodeMoeRouterTopkMlx`
        //     -> verbatim `nax_bf16.moe_decode` (2 launches).
        const fuse_router_s1 = MoeServingPolicy.useFusedRouterInS1(u_pack, moe_rows);
        var fused_r_logits: ?qs.Tensor = null;
        const x_for_moe: qs.Tensor = switch (u_pack) {
            .hint8, .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => blk_hr: {
                const x_rot_m = lin_sc_h.rot_bf16.?;
                try encodeRotRouterGateRows(dev, pcache, enc, .{
                    .x_in = mixed,
                    .w_r = wr_t,
                    .w_sg = wsg_t.?,
                    .x_rot = x_rot_m,
                    .r_logits = r_logits_bf16.?,
                    .sg_logit = r_sg,
                }, m_u32);
                enc.memoryBarrierBuffers();
                if (fuse_router_s1) {
                    fused_r_logits = r_logits_bf16.?;
                } else {
                    try encodeRouterSoftmaxRows(dev, pcache, enc, r_logits_bf16.?, r_inds, r_scores, m_u32);
                    enc.memoryBarrierBuffers();
                }
                telemetry.record(.moe_router);
                break :blk_hr x_rot_m;
            },
            .oq4e => blk_or: {
                _ = try turbonax_nax_bf16.encodeRowExactBf16Gemv(dev, pcache.raw, enc, .{
                    .x_in = mixed,
                    .w_nk = wr_t,
                    .y_out = r_logits_mlx.?,
                });
                enc.memoryBarrierBuffers();
                if (fuse_router_s1) {
                    fused_r_logits = r_logits_mlx.?;
                } else {
                    _ = try qwen4_model.dispatch.encodeMoeRouterTopkMlx(dev, pcache.raw, enc, .{
                        .logits = r_logits_mlx.?,
                        .inds = r_inds,
                        .scores = r_scores,
                        .topk = topk,
                    });
                    enc.memoryBarrierBuffers();
                }
                telemetry.record(.moe_router);
                break :blk_or mixed;
            },
        };
        const r_inds_1d = try viewAs(r_inds, &.{ta}, .uint32);
        const r_scores_1d = try viewAs(r_scores, &.{ta}, .bfloat16);
        const r_sg_1d = try viewAs(r_sg, &.{m}, .bfloat16);
        if (m_u32 == 1) {
            try encodeMoeUnifiedM1Core(
                dev,
                pcache,
                enc,
                u_pack,
                moe,
                cfg,
                @intCast(sh_inter),
                x_for_moe,
                fused_r_logits,
                r_inds_1d,
                r_scores_1d,
                r_sg_1d,
                sc.moe_u_sw_f32,
                sc.moe_u_act.?,
                br_out,
            );
        } else {
            try encodeMoeUnifiedVerifyCore(
                dev,
                pcache,
                enc,
                u_pack,
                moe,
                cfg,
                m_u32,
                @intCast(sh_inter),
                x_for_moe,
                fused_r_logits,
                r_inds_1d,
                r_scores_1d,
                r_sg_1d,
                sc.moe_u_sw_f32,
                sc.moe_u_act.?,
                br_out,
            );
        }
        telemetry.record(.moe_stage1);
        telemetry.record(.moe_stage2);
    } else if (isHint8SmallMMoeShape(active_route, moe_rows, cfg) and
            r_logits_bf16 != null and
            moe_y1 != null and sh_act != null and
            sh_g != null and sh_u != null and
            sh_inter == @as(i32, @intCast(turbonax_nax_int8.swiglu_rot.SUPPORTED_INTER)) and
            r_scores.dtype == .bfloat16 and r_sg.dtype == .bfloat16 and
            lin_sc_h.rot_bf16 != null and
            moe.experts == .hint8 and
            moe.shared_down == .hint8)
        {
            try encodeHint8SmallMMoe(dev, pcache, enc, moe, wr_t, wsg_t.?, mixed, br_out, .{
                .x_rot_m = lin_sc_h.rot_bf16.?,
                .r_logits_bf16 = r_logits_bf16.?,
                .r_inds = r_inds,
                .r_scores = r_scores,
                .r_sg = r_sg,
                .moe_y1 = moe_y1.?,
                .moe_mid = moe_mid,
                .sh_gu = sc.sh_gu,
                .sh_g = sh_g.?,
                .sh_u = sh_u.?,
                .sh_act = sh_act.?,
                .sh_down = sh_down,
                .lin_sc_h = lin_sc_h,
                .lin_sc_sh = lin_sc_sh,
            }, &moe_cache, telemetry);
        } else if (profile.usesOq4eAffine() and
            r_logits_mlx != null and
            oq4e_moe_h != null and
            canUseOq4eMoeDecodeFolded(moe, m_u32, sh_inter))
        {
            const stride_i: i32 = @intCast(turbonax_nax_bf16.moe_decode.scratchStride(
                topk,
                cfg.moe_intermediate_size,
                @intCast(sh_inter),
                true,
            ));
            try encodeOq4eMoeDecodeFolded(
                dev,
                pcache,
                enc,
                mixed,
                moe,
                cfg,
                r_logits_mlx.?,
                r_inds,
                r_scores,
                try viewAs(oq4e_moe_h.?, &.{ m, stride_i }, .bfloat16),
                br_out,
                lin_sc_h,
            );
            telemetry.record(.moe_router);
            telemetry.record(.moe_stage1);
            telemetry.record(.moe_stage2);
        } else {
        const h4_views_opt = Hint4ExpertViews.from(moe.experts);
        const h4_is_v2 = h4_views_opt != null and h4_views_opt.?.is_v2;
        const hyb_upper_m: u32 = effectiveHint4CoopMinM(h4_is_v2, unpack_min_m);
        const v2_hyb_ok: bool = !h4_is_v2 or ((turbonax_nax_int8.selectHintPromptPath(h4_views_opt.?.prompt_fmt, .stage1, m_u32) catch null) == .hybrid and
            (turbonax_nax_int8.selectHintPromptPath(h4_views_opt.?.prompt_fmt, .stage2, m_u32) catch null) == .hybrid);
        const use_hint4l_smallm_w4a16 = profile.usesHint8Nax() and
            v2_hyb_ok and
            step_kernels.experts(profile.stepKernelPack() orelse .hint4l, m_u32) == null and
            m_u32 >= turbonax_nax_int8.hint4l_moe_hybrid.HYBRID_MIN_M and
            m_u32 < hyb_upper_m and
            m_u32 <= turbonax_nax_int8.hint4l_moe_hybrid.HYBRID_MAX_M and
            sc.hyb_active_exp != null and sc.hyb_exp_off != null and
            sc.hyb_num_active != null and sc.hyb_sorted_pair != null and
            sc.hyb_inv_pair != null and sc.hyb_hot_tiles != null and
            sc.hyb_hot_meta != null and sc.hyb_y2 != null and
            moe_y1 != null and
            num_e == turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM and
            r_scores.dtype == .bfloat16 and r_sg.dtype == .bfloat16 and
            lin_sc_h.rot_bf16 != null and
            h4_views_opt != null and
            h4_views_opt.?.gu_s_enb != null and
            h4_views_opt.?.dn_s_enb != null and
            isHintTrunkLinear(moe.shared_down);
        const use_dense_stage1_shared =
            profile.usesHint8Nax() and
            dev.info.supportsNax() and
            m_u32 > turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M and
            m_u32 <= turbonax_nax_int8.moe_dense_stage1.MAX_M and
            sh_inter == @as(i32, @intCast(turbonax_nax_int8.moe_dense_stage1.INTER_DIM)) and
            moe.shared_gate_up != null and isHintTrunkLinear(moe.shared_gate_up.?) and
            isHintTrunkLinear(moe.shared_down) and
            lin_sc_h.quant_i8 != null and lin_sc_h.quant_s != null and
            lin_sc_sh.quant_i8 != null and lin_sc_sh.quant_s != null;
        var sh_prequant = false;
        if (r_logits_bf16 != null and
            m_u32 <= turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M and
            num_e == turbonax_nax_int8.moe_route_gate.ROUTER_E_DIM and
            r_scores.dtype == .bfloat16 and r_sg.dtype == .bfloat16 and
            lin_sc_h.rot_bf16 != null)
        {
            // Composable `turbonax_nax_int8` decode router path (#41 `encodeMoeRotRouterGateEk` + #44 L29 `encodeMoeRouterSoftmax`).
            // Also populates `moe_cache.x_rot_bf16` so `shared_gate`/`shared_up` reuse the H256-rotated activation!
            const x_rot_m = lin_sc_h.rot_bf16.?;
            _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRotRouterGateEk(dev, pcache.raw, enc, .{
                .x_in = mixed,
                .w_r = wr_t,
                .w_sg = wsg_t.?,
                .x_rot = x_rot_m,
                .r_logits = r_logits_bf16.?,
                .sg_logit = r_sg,
            });
            moe_cache.x_rot_bf16 = x_rot_m;
            enc.memoryBarrierBuffers();
            _ = try turbonax_nax_int8.moe_route_gate.encodeMoeRouterSoftmax(dev, pcache.raw, enc, .{
                .logits = r_logits_bf16.?,
                .inds = try viewAs(r_inds, &.{ m, 8 }, .uint32),
                .scores = try viewAs(r_scores, &.{ m, 8 }, .bfloat16),
            });
            telemetry.record(.moe_router);
            // Launch shared_gate + shared_up concurrently with router softmax (both read x_rot_m only)!
            try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_gate, sh_g.?, &moe_cache, lin_sc_h);
            try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_up, sh_u.?, &moe_cache, lin_sc_h);
            enc.memoryBarrierBuffers();
        } else if (use_prefill_router_i8) {
            // Prefill INT8 router path (`#49` quant_fast -> `#45` encodeMoeRouterTopkGatePrefillI8),
            // sharing `(xq, xs)` across router, `#56` L129 shared Stage 1, and routed Stage 1 concurrently!
            const xq_m = lin_sc_h.quant_i8.?;
            const xs_m = lin_sc_h.quant_s.?;
            const q_i8_spec: turbonax_quant.quant_b256.QuantB256Spec = .{
                .x = mixed,
                .q = xq_m,
                .s = xs_m,
                .variant = .auto,
            };
            _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, q_i8_spec);
            moe_cache.x_q = xq_m;
            moe_cache.x_s = xs_m;
            if (use_hint4l_smallm_w4a16) {
                // Concurrently H256-rotate `mixed -> x_rot` in BF16 (W4A16) for `13 <= M < 512` HINT4L MoE.
                const rot_i8_spec: turbonax_quant.hint8_rot.Hint8RotSpec = .{
                    .x = mixed,
                    .x_rot = lin_sc_h.rot_bf16.?,
                };
                _ = try fc_dispatch.encodeHint8Rot(dev, pcache, enc, rot_i8_spec);
            }
            const sgu_i8_opt: ?ResolvedHintTrunkI8 = if (use_dense_stage1_shared)
                try resolveHintTrunkI8(dev, pcache.raw, enc, moe.shared_gate_up.?, sc.trunk_i8.shared_gu)
            else
                null;
            enc.memoryBarrierBuffers();
            if (gu_unpack_opt) |gu| {
                if (!unpack.gu_half0_unpacked and !unpack.gu_half1_unpacked) {
                    try encodeHint4lUnpackFull(dev, pcache.raw, enc, gu, .win2_router_shared_gu_half1);
                    unpack.gu_half0_unpacked = true;
                    unpack.gu_half1_unpacked = true;
                } else if (!unpack.gu_half0_unpacked and canSplitHint4lHalf(gu.w_pack, gu.m_scales)) {
                    try encodeHint4lUnpackHalf(dev, pcache.raw, enc, gu, 0, .win2_router_shared_gu_half1);
                    unpack.gu_half0_unpacked = true;
                } else if (!unpack.gu_half1_unpacked and canSplitHint4lHalf(gu.w_pack, gu.m_scales)) {
                    try encodeHint4lUnpackHalf(dev, pcache.raw, enc, gu, 1, .win2_router_shared_gu_half1);
                    unpack.gu_half1_unpacked = true;
                }
            }
            _ = try turbonax_nax_int8.encodeMoeRouterTopkGatePrefillI8(dev, pcache.raw, enc, .{
                .xq = xq_m,
                .xs = xs_m,
                .wr_q = moe.router_q.?,
                .wr_s = moe.router_s.?,
                .wsg_rot = moe.sg_rot_f32.?,
                .inds = r_inds,
                .scores = try viewAs(r_scores, &.{ m, 8 }, .bfloat16),
                .sg_logit = r_sg,
            });
            telemetry.record(.moe_router);
            if (sgu_i8_opt) |sgu_i8| {
                _ = try turbonax_nax_int8.encodeMoeDenseStage1SwigluQuantB256(dev, pcache.raw, enc, .{
                    .xq = xq_m,
                    .w_gu = sgu_i8.w_q,
                    .xs = xs_m,
                    .ws_gu = sgu_i8.w_s,
                    .act_q = lin_sc_sh.quant_i8.?,
                    .act_s = lin_sc_sh.quant_s.?,
                });
                sh_prequant = true;
            } else {
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_gate, sh_g.?, &moe_cache, lin_sc_h);
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_up, sh_u.?, &moe_cache, lin_sc_h);
            }
            enc.memoryBarrierBuffers();
        } else if (use_prefill_router_bf16) {
            // Recipe-selected BF16 prefill router (`prefill_router=bf16`) for HINT8/HINT4L:
            // scores `mixed @ router^T` in BF16 and selects top-k via stock MLX routing
            // while still pre-quantizing `(xq, xs)` concurrently for shared & routed Stage 1.
            if (lin_sc_h.quant_i8 != null and lin_sc_h.quant_s != null) {
                const xq_m = lin_sc_h.quant_i8.?;
                const xs_m = lin_sc_h.quant_s.?;
                const q_bf16_spec: turbonax_quant.quant_b256.QuantB256Spec = .{
                    .x = mixed,
                    .q = xq_m,
                    .s = xs_m,
                    .variant = .auto,
                };
                _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, q_bf16_spec);
                moe_cache.x_q = xq_m;
                moe_cache.x_s = xs_m;
            }
            if (use_hint4l_smallm_w4a16) {
                const rot_bf16_spec: turbonax_quant.hint8_rot.Hint8RotSpec = .{
                    .x = mixed,
                    .x_rot = lin_sc_h.rot_bf16.?,
                };
                _ = try fc_dispatch.encodeHint8Rot(dev, pcache, enc, rot_bf16_spec);
            }
            // Hoist packed-trunk `shared_gate_up` unpack into `PHASE_MOE`'s dedicated `shared_gu`
            // slot before `encodeStockRouting` so it rides behind `encodeStockRouting`'s internal
            // barrier and does not drain `win2_router_shared_gu_half1`. No-op on HINT8 trunks.
            const sgu_i8_opt: ?ResolvedHintTrunkI8 = if (use_dense_stage1_shared)
                try resolveHintTrunkI8(dev, pcache.raw, enc, moe.shared_gate_up.?, sc.trunk_i8.shared_gu)
            else
                null;
            var router_scratch = lin_sc_h;
            router_scratch.affine_splitk_scratch = sc.router_splitk_scratch;
            try encodeStockRouting(dev, pcache, enc, mixed, moe, r_logits_mlx.?, r_inds, r_scores, r_sg, topk, router_scratch);
            telemetry.record(.moe_router);
            if (gu_unpack_opt) |gu| {
                if (!unpack.gu_half0_unpacked and !unpack.gu_half1_unpacked) {
                    try encodeHint4lUnpackFull(dev, pcache.raw, enc, gu, .win2_router_shared_gu_half1);
                    unpack.gu_half0_unpacked = true;
                    unpack.gu_half1_unpacked = true;
                } else if (!unpack.gu_half0_unpacked and canSplitHint4lHalf(gu.w_pack, gu.m_scales)) {
                    try encodeHint4lUnpackHalf(dev, pcache.raw, enc, gu, 0, .win2_router_shared_gu_half1);
                    unpack.gu_half0_unpacked = true;
                } else if (!unpack.gu_half1_unpacked and canSplitHint4lHalf(gu.w_pack, gu.m_scales)) {
                    try encodeHint4lUnpackHalf(dev, pcache.raw, enc, gu, 1, .win2_router_shared_gu_half1);
                    unpack.gu_half1_unpacked = true;
                }
            }
            if (sgu_i8_opt) |sgu_i8| {
                _ = try turbonax_nax_int8.encodeMoeDenseStage1SwigluQuantB256(dev, pcache.raw, enc, .{
                    .xq = moe_cache.x_q.?,
                    .w_gu = sgu_i8.w_q,
                    .xs = moe_cache.x_s.?,
                    .ws_gu = sgu_i8.w_s,
                    .act_q = lin_sc_sh.quant_i8.?,
                    .act_s = lin_sc_sh.quant_s.?,
                });
                sh_prequant = true;
            } else {
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_gate, sh_g.?, &moe_cache, lin_sc_h);
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_up, sh_u.?, &moe_cache, lin_sc_h);
            }
            enc.memoryBarrierBuffers();
        } else {
            var sgu_i8_opt: ?ResolvedHintTrunkI8 = null;
            if (use_dense_stage1_shared) {
                const xq_m = lin_sc_h.quant_i8.?;
                const xs_m = lin_sc_h.quant_s.?;
                const q_ds_spec: turbonax_quant.quant_b256.QuantB256Spec = .{
                    .x = mixed,
                    .q = xq_m,
                    .s = xs_m,
                    .variant = .auto,
                };
                _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, q_ds_spec);
                moe_cache.x_q = xq_m;
                moe_cache.x_s = xs_m;
                sgu_i8_opt = try resolveHintTrunkI8(dev, pcache.raw, enc, moe.shared_gate_up.?, sc.trunk_i8.shared_gu);
                enc.memoryBarrierBuffers();
            }
            var router_scratch = lin_sc_h;
            router_scratch.affine_splitk_scratch = lin_sc_h.affine_splitk_scratch orelse sc.router_splitk_scratch;
            try encodeStockRouting(dev, pcache, enc, mixed, moe, r_logits_mlx.?, r_inds, r_scores, r_sg, topk, router_scratch);
            telemetry.record(.moe_router);
            if (use_hint4l_smallm_w4a16) {
                const rot_el_spec: turbonax_quant.hint8_rot.Hint8RotSpec = .{
                    .x = mixed,
                    .x_rot = lin_sc_h.rot_bf16.?,
                };
                _ = try fc_dispatch.encodeHint8Rot(dev, pcache, enc, rot_el_spec);
            }
            if (sgu_i8_opt) |sgu_i8| {
                _ = try turbonax_nax_int8.encodeMoeDenseStage1SwigluQuantB256(dev, pcache.raw, enc, .{
                    .xq = moe_cache.x_q.?,
                    .w_gu = sgu_i8.w_q,
                    .xs = moe_cache.x_s.?,
                    .ws_gu = sgu_i8.w_s,
                    .act_q = lin_sc_sh.quant_i8.?,
                    .act_s = lin_sc_sh.quant_s.?,
                });
                sh_prequant = true;
            } else {
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_gate, sh_g.?, &moe_cache, lin_sc_h);
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, moe.shared_up, sh_u.?, &moe_cache, lin_sc_h);
            }
            if (gu_unpack_opt) |gu| {
                if (!unpack.gu_half0_unpacked and !unpack.gu_half1_unpacked) {
                    try encodeHint4lUnpackFull(dev, pcache.raw, enc, gu, .win2_router_shared_gu_half1);
                    unpack.gu_half0_unpacked = true;
                    unpack.gu_half1_unpacked = true;
                } else if (!unpack.gu_half0_unpacked and canSplitHint4lHalf(gu.w_pack, gu.m_scales)) {
                    try encodeHint4lUnpackHalf(dev, pcache.raw, enc, gu, 0, .win2_router_shared_gu_half1);
                    unpack.gu_half0_unpacked = true;
                } else if (!unpack.gu_half1_unpacked and canSplitHint4lHalf(gu.w_pack, gu.m_scales)) {
                    try encodeHint4lUnpackHalf(dev, pcache.raw, enc, gu, 1, .win2_router_shared_gu_half1);
                    unpack.gu_half1_unpacked = true;
                }
            }
            enc.memoryBarrierBuffers();
        }

        // Pre-unpack packed-trunk `shared_down` during the route wave into `PHASE_MOE`'s dedicated
        // `trunk_i8.shared_dn` slot so Wave M3 (`dn_unpack` + `shared_down` GEMM + Stage 1) stays
        // barrier-free on packed trunks, identical to HINT8. Always false on HINT8 trunks.
        const preunpack_shared_dn = switch (moe.shared_down) {
            .hint_v2 => linear_dispatch.trunkLinearNeedsUnpack(m_u32),
            else => false,
        };

        if (use_hint4l_smallm_w4a16) {
            // Wave 11 Hybrid Hot/Cold HINT4L / HINT4v2 MoE dispatch for `17 <= M <= 511` (`T_HOT=4`,
            // sorted layout: `encodeMoeGroupSmallMHybrid` -> concurrent `ColdS1 + HotS1` ->
            // `SwigluRot` -> concurrent `ColdS2 + HotS2` -> `SumTopkSharedInv`).
            // `1 <= M <= 16` is owned exclusively by Form 2 `moe_unified` (enforced fail-closed above).
            const x_rot_all = lin_sc_h.rot_bf16.?;
            const e = h4_views_opt.?;
            const r_scores_2d = try viewAs(r_scores, &.{ m, 8 }, .bfloat16);
            const r_sg_1d = try viewAs(r_sg, &.{m}, .bfloat16);
            const hyb_ae = sc.hyb_active_exp.?;
            const hyb_eo = sc.hyb_exp_off.?;
            const hyb_na = sc.hyb_num_active.?;
            const hyb_sp = sc.hyb_sorted_pair.?;
            const hyb_ip = sc.hyb_inv_pair.?;
            const hyb_ht = sc.hyb_hot_tiles.?;
            const hyb_hm = sc.hyb_hot_meta.?;
            const hyb_y2 = sc.hyb_y2.?;
            const moe_y1_t = moe_y1.?;

            _ = try turbonax_nax_int8.moe_route_gate.encodeMoeGroupSmallMHybrid(dev, pcache.raw, enc, .{
                .inds = r_inds,
                .active_exp = hyb_ae,
                .exp_off = hyb_eo,
                .num_active = hyb_na,
                .sorted_pair = hyb_sp,
                .inv_pair = hyb_ip,
                .hot_tiles = hyb_ht,
                .hot_meta = hyb_hm,
            });
            const sdn_i8_opt: ?ResolvedHintTrunkI8 = if (preunpack_shared_dn)
                try resolveHintTrunkI8(dev, pcache.raw, enc, moe.shared_down, sc.trunk_i8.shared_dn)
            else
                null;
            if (!sh_prequant) {
                try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, sh_g.?, sh_u.?, sh_act.?, .silu_mul);
            }
            enc.memoryBarrierBuffers();
            // Overlap `shared_down` concurrently with `ColdS1 + HotS1` (disjoint inputs/outputs;
            // `sh_down` is not read until `encodeSumTopkSharedInv`).
            const sh_down_w: model_weights.LinearTensor = if (sdn_i8_opt) |s|
                .{ .hint8 = .{ .w_q = s.w_q, .w_s = s.w_s } }
            else
                moe.shared_down;
            if (sh_prequant) {
                var sh_cache: linear_dispatch.ActCache = .{
                    .x_q = lin_sc_sh.quant_i8.?,
                    .x_s = lin_sc_sh.quant_s.?,
                };
                try linear_dispatch.encodeLinear(dev, pcache, enc, lin_sc_sh.quant_i8.?, sh_down_w, sh_down, &sh_cache, lin_sc_sh);
            } else {
                var sh_cache: linear_dispatch.ActCache = .{};
                try linear_dispatch.encodeLinear(dev, pcache, enc, sh_act.?, sh_down_w, sh_down, &sh_cache, lin_sc_sh);
            }
            // Cold S1 (rows [EXP_OFF[num_hot]..P)) and Hot S1 (rows [0..EXP_OFF[num_hot]))
            // write disjoint sorted rows of `moe_y1_t` concurrently.
            _ = try turbonax_nax_int8.hint4l_moe_hybrid.encodeHint4lMoeColdS1(dev, pcache.raw, enc, .{
                .x_rot = x_rot_all,
                .w = e.gu_w,
                .ms = e.gu_m,
                .ws = e.gu_s_enb.?,
                .active_exp = hyb_ae,
                .exp_off = hyb_eo,
                .num_active = hyb_na,
                .sorted_pair = hyb_sp,
                .hot_meta = hyb_hm,
                .y = moe_y1_t,
                .format = e.prompt_fmt,
            });
            _ = try turbonax_nax_int8.hint4l_moe_hybrid.encodeHint4lMoeHotS1(dev, pcache.raw, enc, .{
                .x_rot = x_rot_all,
                .w = e.gu_w,
                .ms = e.gu_m,
                .ws = e.gu_s_enb.?,
                .sorted_pair = hyb_sp,
                .hot_tiles = hyb_ht,
                .hot_meta = hyb_hm,
                .y = moe_y1_t,
                .format = e.prompt_fmt,
            });
            enc.memoryBarrierBuffers();
            _ = try turbonax_nax_int8.swiglu_rot.encodeSwigluRot(dev, pcache.raw, enc, .{
                .y1 = moe_y1_t,
                .act_rot = moe_mid,
            });
            enc.memoryBarrierBuffers();
            // Cold S2 and Hot S2 write disjoint sorted rows of `hyb_y2` concurrently.
            _ = try turbonax_nax_int8.hint4l_moe_hybrid.encodeHint4lMoeColdS2(dev, pcache.raw, enc, .{
                .x_rot = moe_mid,
                .w = e.dn_w,
                .ms = e.dn_m,
                .ws = e.dn_s_enb.?,
                .active_exp = hyb_ae,
                .exp_off = hyb_eo,
                .num_active = hyb_na,
                .sorted_pair = hyb_sp,
                .scores = r_scores_2d,
                .hot_meta = hyb_hm,
                .y = hyb_y2,
                .format = e.prompt_fmt,
            });
            _ = try turbonax_nax_int8.hint4l_moe_hybrid.encodeHint4lMoeHotS2(dev, pcache.raw, enc, .{
                .act_rot = moe_mid,
                .w = e.dn_w,
                .ms = e.dn_m,
                .ws = e.dn_s_enb.?,
                .sorted_pair = hyb_sp,
                .scores = r_scores_2d,
                .hot_tiles = hyb_ht,
                .hot_meta = hyb_hm,
                .y = hyb_y2,
                .format = e.prompt_fmt,
            });
            enc.memoryBarrierBuffers();
            _ = try turbonax_nax_int8.sum_topk_shared.encodeSumTopkSharedInv(dev, pcache.raw, enc, .{
                .y_pairs = hyb_y2,
                .inv_pair = hyb_ip,
                .shared = sh_down,
                .gate = r_sg_1d,
                .out = br_out,
            });
            enc.memoryBarrierBuffers();
            telemetry.record(.moe_stage1);
            telemetry.record(.moe_stage2);
        } else {
        // Check if this layer can execute the fused `#45`/`#52`/`#50` Coop B256 prefill MoE path.
        const coop_weights: ?struct { w_gu: ?qs.Tensor, ws_gu: qs.Tensor, w_dn: ?qs.Tensor, ws_dn: qs.Tensor } = if (sc.coop_tiles != null and
            hasCoopB256Moe(active_route, m_u32, cfg) and
            r_scores.dtype == .bfloat16 and r_sg.dtype == .bfloat16 and
            lin_sc_h.quant_i8 != null and lin_sc_h.quant_s != null)
        blk_cw: {
            switch (moe.experts) {
                .hint8 => |e| {
                    if (e.gu_s_enb != null and e.dn_s_enb != null) {
                        break :blk_cw .{ .w_gu = e.gu_w, .ws_gu = e.gu_s_enb.?, .w_dn = e.dn_w, .ws_dn = e.dn_s_enb.? };
                    }
                    break :blk_cw null;
                },
                .hint4l, .hint_v2 => {
                    const e = Hint4ExpertViews.from(moe.experts).?;
                    if (!e.is_v2 and e.gu_w_i8 != null and e.gu_s_enb != null and e.dn_w_i8 != null and e.dn_s_enb != null) {
                        break :blk_cw .{ .w_gu = e.gu_w_i8.?, .ws_gu = e.gu_s_enb.?, .w_dn = e.dn_w_i8.?, .ws_dn = e.dn_s_enb.? };
                    }
                    if (transient_h4l != null) {
                        break :blk_cw .{
                            .w_gu = if (use_inline_h4l_s1) null else sc.moe_h4l_gu_i8.?,
                            .ws_gu = e.gu_s_enb.?,
                            .w_dn = if (use_inline_h4l_s2) null else sc.moe_h4l_dn_i8.?,
                            .ws_dn = e.dn_s_enb.?,
                        };
                    }
                    break :blk_cw null;
                },
                else => break :blk_cw null,
            }
        } else null;

        if (coop_weights) |cw| {
            // Fast composable `#45` B256 Route + `#52` Coop Stage 1 (fused Gate+Up+SwiGLU) +
            // `#49` quant_b256(.moe_fast2) + `#52` Coop Stage 2 DET5 + `#50` DET5 Table & Finalize.
            const ta_u32: u32 = @intCast(ta);
            const tiles_2d = sc.coop_tiles.?;
            const tiles_1d = try viewAs(tiles_2d, &.{tiles_2d.shape[0] * 4}, .uint32);
            const tcount = sc.coop_tcount.?;
            const rmap = sc.coop_rmap.?;
            const order = sc.coop_order.?;

            // Quantize mixed -> (xq, xs) if not already populated by prefill router / shared_gate.
            const xq = lin_sc_h.quant_i8.?;
            const xs = lin_sc_h.quant_s.?;
            if (moe_cache.x_q == null) {
                const q_coop_spec: turbonax_quant.quant_b256.QuantB256Spec = .{
                    .x = mixed,
                    .q = xq,
                    .s = xs,
                    .variant = .auto,
                };
                _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, q_coop_spec);
            }

            var sdn_i8_opt: ?ResolvedHintTrunkI8 = null;
            if (ta_u32 <= turbonax_nax_int8.prefill_route_sort.B256_SINGLE_TG_MAX_PAIRS) {
                _ = try turbonax_nax_int8.encodeMoeRouteTilesB256(dev, pcache.raw, enc, .{
                    .inds = r_inds,
                    .tiles = tiles_1d,
                    .tcount = tcount,
                    .rmap = rmap,
                    .order = order,
                });
                if (preunpack_shared_dn) {
                    sdn_i8_opt = try resolveHintTrunkI8(dev, pcache.raw, enc, moe.shared_down, sc.trunk_i8.shared_dn);
                }
                if (!sh_prequant) try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, sh_g.?, sh_u.?, sh_act.?, .silu_mul);
                enc.memoryBarrierBuffers();
            } else {
                const tg_cnt = sc.coop_tg_cnt.?;
                const tg_base = sc.coop_tg_base.?;
                const sg_off = sc.coop_sg_off.?;
                _ = try turbonax_nax_int8.encodeMoeRouteHistB256(dev, pcache.raw, enc, .{
                    .inds = r_inds,
                    .tg_cnt = tg_cnt,
                    .sg_off = sg_off,
                });
                if (!sh_prequant) try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, sh_g.?, sh_u.?, sh_act.?, .silu_mul);
                enc.memoryBarrierBuffers();
                _ = try turbonax_nax_int8.encodeMoeRouteScanB256(dev, pcache.raw, enc, .{
                    .total_pairs = ta_u32,
                    .tg_cnt = tg_cnt,
                    .tiles = tiles_1d,
                    .tcount = tcount,
                    .tg_base = tg_base,
                });
                // Unpack `shared_down` (1 MiB) concurrently with 1-TG `RouteScanB256` into
                // `PHASE_MOE`'s dedicated `shared_dn` slot before the scan barrier.
                if (preunpack_shared_dn) {
                    sdn_i8_opt = try resolveHintTrunkI8(dev, pcache.raw, enc, moe.shared_down, sc.trunk_i8.shared_dn);
                }
                enc.memoryBarrierBuffers();
                _ = try turbonax_nax_int8.encodeMoeRouteScatterB256(dev, pcache.raw, enc, .{
                    .inds = r_inds,
                    .tg_base = tg_base,
                    .sg_off = sg_off,
                    .rmap = rmap,
                    .order = order,
                });
                enc.memoryBarrierBuffers();
            }

            // Pre-enqueue persistent `dn_unpack` (`cosched40`) before `shared_down` + `moe_s1` so DRAM unpack
            // co-executes with NAX Stage-1 math instead of queuing behind Stage-1.
            if (transient_h4l) |e| {
                if (!use_inline_h4l_s2 and e.dn_w_i8 == null) {
                    try encodeHint4lUnpackFull(dev, pcache.raw, enc, .{
                        .w_pack = e.dn_w,
                        .m_scales = e.dn_m,
                        .q_out = sc.moe_h4l_dn_i8.?,
                        .format = e.prompt_fmt,
                    }, .win3_s1_dn_full);
                }
            }

            // Shared-down GEMM and Coop Stage-1 read disjoint buffers; when `sh_prequant` (`L129`),
            // `(act_q, act_s)` are already ready and `shared_down` was unpacked in the route wave,
            // so `shared_down` GEMM overlaps cleanly with `dn_unpack` and Coop Stage-1 with zero
            // barriers on both HINT8 and packed-trunk packs.
            const sh_down_w: model_weights.LinearTensor = if (sdn_i8_opt) |s|
                .{ .hint8 = .{ .w_q = s.w_q, .w_s = s.w_s } }
            else
                moe.shared_down;
            if (sh_prequant) {
                var sh_cache: linear_dispatch.ActCache = .{ .x_q = lin_sc_sh.quant_i8.?, .x_s = lin_sc_sh.quant_s.? };
                try linear_dispatch.encodeLinear(dev, pcache, enc, lin_sc_sh.quant_i8.?, sh_down_w, sh_down, &sh_cache, lin_sc_sh);
            } else {
                var sh_cache: linear_dispatch.ActCache = .{};
                try linear_dispatch.encodeLinear(dev, pcache, enc, sh_act.?, sh_down_w, sh_down, &sh_cache, lin_sc_sh);
            }

            if (use_inline_h4l_s1) {
                const e = transient_h4l.?;
                _ = try turbonax_nax_int8.encodeMoeCoopStage1Hint4lB256(dev, pcache.raw, enc, .{
                    .xq = xq,
                    .w_gu_pack = e.gu_w,
                    .ms_gu = e.gu_m,
                    .xs = xs,
                    .ws_gu = e.gu_s_enb.?,
                    .tiles = tiles_2d,
                    .tcount = tcount,
                    .rmap = rmap,
                    .act_sw = moe_mid,
                    .format = e.prompt_fmt,
                });
            } else {
                try verifyTransientGuUnpacked(gu_unpack_opt != null, unpack.gu_half0_unpacked, unpack.gu_half1_unpacked);
                _ = try turbonax_nax_int8.encodeMoeCoopStage1DirectB256(dev, pcache.raw, enc, .{
                    .xq = xq,
                    .w_gu = cw.w_gu.?,
                    .xs = xs,
                    .ws_gu = cw.ws_gu,
                    .tiles = tiles_2d,
                    .tcount = tcount,
                    .rmap = rmap,
                    .act_sw = moe_mid,
                });
            }
            // Hoist DET5 accumulator & table zeroing (`moe_y2_acc`, 145 MiB at 17.7K) into the
            // Stage-1 concurrent wave: every tensor lives in a disjoint `PHASE_MOE` slot untouched
            // by Stage 1, `shared_down`, or `dn_unpack`, hiding the zero-fill behind compute-bound
            // Stage 1 instead of stalling `quant_b256(.moe_fast2)` in the next wave (0-ULP identical).
            const det5_ovf_idx = sc.det5_ovf_idx orelse return error.VerifyUnsupported;
            const det5_ovf_val = sc.det5_ovf_val orelse return error.VerifyUnsupported;
            const det5_ovf_cnt = sc.det5_ovf_cnt orelse return error.VerifyUnsupported;
            const det5_ht_key = sc.det5_ht_key orelse return error.VerifyUnsupported;
            const det5_ht_val = sc.det5_ht_val orelse return error.VerifyUnsupported;
            const det5_ovf_bloom = sc.det5_ovf_bloom orelse return error.VerifyUnsupported;
            const det5_ht_stat = sc.det5_ht_stat orelse return error.VerifyUnsupported;
            const coop_y2_acc = moe_y2_acc orelse return error.VerifyUnsupported;
            const coop_mid_q = moe_mid_q orelse return error.VerifyUnsupported;
            const coop_mid_s = moe_mid_s orelse return error.VerifyUnsupported;

            try qs_ops.ops.fillU32(dev, pcache.raw, enc, try viewAs(coop_y2_acc, &.{m * h}, .uint32), 0);
            // `det5_ovf_idx` & `det5_ovf_val` are strictly append-only up to `det5_ovf_cnt[0]`;
            // zeroing `det5_ovf_cnt` suffices and saves 80 x 2 MiB fills per prefill.
            try qs_ops.ops.fillU32(dev, pcache.raw, enc, det5_ovf_cnt, 0);
            try qs_ops.ops.fillU32(dev, pcache.raw, enc, det5_ht_key, 0);
            try qs_ops.ops.fillU32(dev, pcache.raw, enc, try viewAs(det5_ht_val, &.{det5_ht_val.shape[0]}, .uint32), 0);
            try qs_ops.ops.fillU32(dev, pcache.raw, enc, det5_ovf_bloom, 0);
            try qs_ops.ops.fillU32(dev, pcache.raw, enc, det5_ht_stat, 0);
            telemetry.record(.moe_stage1);
            enc.memoryBarrierBuffers();

            // Mid quantization (`#49` moe_fast2) now runs uncontested without `moe_y2_acc` zero traffic.
            const q_mid_spec: turbonax_quant.quant_b256.QuantB256Spec = .{
                .x = moe_mid,
                .q = coop_mid_q,
                .s = coop_mid_s,
                .variant = .moe_fast2,
            };
            _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, q_mid_spec);
            enc.memoryBarrierBuffers();

            if (use_inline_h4l_s2) {
                const e = transient_h4l.?;
                const s2_variant: turbonax_nax_int8.moe_coop_b256.Stage2BmVariant = if (e.is_v2)
                    switch (try turbonax_nax_int8.selectHintPromptPath(e.prompt_fmt, .stage2, m_u32)) {
                        .coop_s2_bm32 => .bm32,
                        .coop_s2_bm64 => .bm64,
                        else => return error.UnsupportedLinearLayout,
                    }
                else
                    selectInlineHint4lStage2Variant(m_u32);
                _ = try turbonax_nax_int8.encodeMoeCoopStage2Det5Hint4lB256(dev, pcache.raw, enc, .{
                    .act_q = coop_mid_q,
                    .w_dn_pack = e.dn_w,
                    .ms_dn = e.dn_m,
                    .act_s = coop_mid_s,
                    .ws_dn = e.dn_s_enb.?,
                    .tiles = tiles_2d,
                    .tcount = tcount,
                    .order = order,
                    .scores = r_scores,
                    .y = coop_y2_acc,
                    .ovf_idx = det5_ovf_idx,
                    .ovf_val = det5_ovf_val,
                    .ovf_cnt = det5_ovf_cnt,
                    .variant = s2_variant,
                    .format = e.prompt_fmt,
                });
            } else {
                _ = try turbonax_nax_int8.encodeMoeCoopStage2Det5B256(dev, pcache.raw, enc, .{
                    .act_q = coop_mid_q,
                    .w_dn = cw.w_dn.?,
                    .act_s = coop_mid_s,
                    .ws_dn = cw.ws_dn,
                    .tiles = tiles_2d,
                    .tcount = tcount,
                    .order = order,
                    .scores = r_scores,
                    .y = coop_y2_acc,
                    .ovf_idx = det5_ovf_idx,
                    .ovf_val = det5_ovf_val,
                    .ovf_cnt = det5_ovf_cnt,
                    .variant = if (ta_u32 >= 32768) .bm64 else .bm32,
                });
            }
            enc.memoryBarrierBuffers();

            _ = try turbonax_nax_int8.encodeMoeDet5BuildTable(dev, pcache.raw, enc, .{
                .ovf_idx = det5_ovf_idx,
                .ovf_val = det5_ovf_val,
                .ovf_cnt = det5_ovf_cnt,
                .ht_key = det5_ht_key,
                .ht_val = det5_ht_val,
                .ovf_bloom = det5_ovf_bloom,
                .ht_stat = det5_ht_stat,
            });
            enc.memoryBarrierBuffers();

            _ = try turbonax_nax_int8.encodeMoeDetI32FinDet5SharedBf16(dev, pcache.raw, enc, .{
                .y_acc = coop_y2_acc,
                .ht_key = det5_ht_key,
                .ht_val = det5_ht_val,
                .ovf_bloom = det5_ovf_bloom,
                .ht_stat = det5_ht_stat,
                .shared = sh_down,
                .gate = r_sg,
                .y = br_out,
            });
            telemetry.record(.moe_stage2);
        } else if (hasOq4eCompactMoe(active_route, m_u32, cfg) and
            isOq4eCompactMoeCapable(dev.info.supportsNax(), moe.experts, weights.sigtab_bf16 != null) and
            r_scores.dtype == .bfloat16 and r_sg.dtype == .bfloat16 and
            hasOq4eCompactMoeSlots(sc))
        {
            // 6-launch compact active-tile NAX Q4-G64 MoE prefill (`turbonax_nax_bf16.moe_prefill_dispatch`):
            //   Wave 1: shared SiLU*mul || 3-launch deterministic GPU route pack (hist -> scan_tiles -> scatter)
            //   Wave 2: 1-launch NAX compact Gate+Up Q4-G64 + fused sigtab SwiGLU || shared_down
            //   Wave 3: 1-launch NAX compact Down Q4-G64
            //   Wave 4: 1-launch deterministic BF16 GatherReduce + fused sigtab shared-expert gate tail
            const e = moe.experts.q4_g64;
            const sigtab = weights.sigtab_bf16.?;
            const tiles = sc.oq4e_tiles.?;
            const tile_count = sc.oq4e_tile_count.?;
            const inv_order = sc.oq4e_inv_order.?;
            const row_map = sc.oq4e_row_map.?;
            const down_out = sc.oq4e_down_out.?;
            const sh_g_t = sh_g orelse return error.VerifyUnsupported;
            const sh_u_t = sh_u orelse return error.VerifyUnsupported;
            const sh_act_t = sh_act orelse return error.VerifyUnsupported;

            try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, sh_g_t, sh_u_t, sh_act_t, .silu_mul);
            const route_plan = try turbonax_nax_bf16.moe_prefill_dispatch.encodeMoePrefillRoutePack(dev, pcache.raw, enc, .{
                .r_inds = r_inds,
                .counts = sc.oq4e_route_counts.?,
                .offsets = sc.oq4e_route_offsets.?,
                .tiles = tiles,
                .tile_count = tile_count,
                .inv_order = inv_order,
                .row_map = row_map,
                .num_experts = num_e,
                .topk = topk,
            });
            enc.memoryBarrierBuffers();

            try turbonax_nax_bf16.moe_prefill_dispatch.encodeMoeCompactQ4G64GateUpSwiglu(dev, pcache.raw, enc, .{
                .x = mixed,
                .w_q = e.gu_w,
                .w_s = e.gu_s,
                .w_b = e.gu_b,
                .tiles = tiles,
                .tile_count = tile_count,
                .row_map = row_map,
                .sigtab = sigtab,
                .act_out = moe_mid,
                .plan = route_plan,
            });
            var sh_cache: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(dev, pcache, enc, sh_act_t, moe.shared_down, sh_down, &sh_cache, lin_sc_sh);
            telemetry.record(.moe_stage1);
            enc.memoryBarrierBuffers();

            try turbonax_nax_bf16.moe_prefill_dispatch.encodeMoeCompactQ4G64Down(dev, pcache.raw, enc, .{
                .act = moe_mid,
                .w_q = e.dn_w,
                .w_s = e.dn_s,
                .w_b = e.dn_b,
                .tiles = tiles,
                .tile_count = tile_count,
                .down_out = down_out,
                .plan = route_plan,
            });
            telemetry.record(.moe_stage2);
            enc.memoryBarrierBuffers();

            try turbonax_nax_bf16.moe_prefill_dispatch.encodeMoeGatherReduce(dev, pcache.raw, enc, .{
                .down_out = down_out,
                .inv_order = inv_order,
                .scores = r_scores,
                .shared = .{
                    .shared_down = sh_down,
                    .gate_logit = r_sg,
                    .sigtab = sigtab,
                },
                .y_out = br_out,
                .plan = route_plan,
            });
        } else {
        if (h4_views_opt != null and h4_views_opt.?.is_v2) return error.UnsupportedLinearLayout;
        const needs_mid_quant = switch (moe.experts) {
            .hint8, .hint4l => true,
            else => false,
        };
        const leg_moe = try LegacyMoeScratch.from(sc, needs_mid_quant);
        const moe_offs_t = leg_moe.moe_offs;
        const moe_toks_t = leg_moe.moe_toks;
        const moe_id_toks_t = leg_moe.moe_id_toks;
        const moe_rws_t = leg_moe.moe_rws;
        const moe_y1_t = leg_moe.moe_y1;
        const moe_g_t = leg_moe.moe_g;
        const moe_u_t = leg_moe.moe_u;
        const moe_y2_acc_t = leg_moe.moe_y2_acc;
        const moe_y2_hi_t = leg_moe.moe_y2_hi;
        const moe_y2_ovf_t = leg_moe.moe_y2_ovf;
        const moe_y2_rovf_t = leg_moe.moe_y2_rovf;
        const moe_y2_bf16_t = leg_moe.moe_y2_bf16;
        const sg_sig_bf16_t = leg_moe.sg_sig_bf16;
        const sh_gated_t = leg_moe.sh_gated;
        // Route sort AND shared-expert (L129 prequant -> `shared_down`, else SiLU*mul) run concurrently (disjoint buffers).
        _ = try qwen4_model.dispatch.encodeMoeRouteSort(dev, pcache.raw, enc, .{
            .r_inds = r_inds,
            .r_scores = r_scores,
            .expert_offsets = moe_offs_t,
            .token_indices = moe_toks_t,
            .sorted_weights = moe_rws_t,
            .m_tokens = m_u32,
            .topk = topk,
            .num_experts = num_e,
        });
        if (sh_prequant) {
            var sh_cache: linear_dispatch.ActCache = .{ .x_q = lin_sc_sh.quant_i8.?, .x_s = lin_sc_sh.quant_s.? };
            try linear_dispatch.encodeLinear(dev, pcache, enc, lin_sc_sh.quant_i8.?, moe.shared_down, sh_down, &sh_cache, lin_sc_sh);
            enc.memoryBarrierBuffers();
        } else {
            try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, sh_g.?, sh_u.?, sh_act.?, .silu_mul);
            enc.memoryBarrierBuffers();
            var sh_cache: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(dev, pcache, enc, sh_act.?, moe.shared_down, sh_down, &sh_cache, lin_sc_sh);
            enc.memoryBarrierBuffers();
        }

        // Routed experts (Stage 1 + SwiGLU + Stage 2 + shared-gate merge -> br_out)
        if (active_route != .oq4e or canUseOq4eMoeDecodeFolded(moe, m_u32, sh_inter) or
            (hasOq4eCompactMoe(active_route, m_u32, cfg) and dev.info.supportsNax() and moe.experts == .q4_g64))
        {
            try guardSlowFallback(.moe_trunk_generic, cfg, li, m_u32, active_route, moe.experts.name());
        }
        const max_m_tiles: u32 = @max((m_u32 + 31) / 32, 1);
        switch (moe.experts) {
            .hint_v2 => return error.UnsupportedLinearLayout,
            .hint8, .hint4l => {
                // Quantize mixed -> (xq, xs) if not already populated by router / shared_gate
                const xq = lin_sc_h.quant_i8.?;
                const xs = lin_sc_h.quant_s.?;
                if (moe_cache.x_q == null) {
                    const q_leg_spec: turbonax_quant.quant_b256.QuantB256Spec = if (turbonax_quant.quant_b256.R1_DOMAIN.accepts(m_u32, h_u32))
                        .{ .x = mixed, .q = xq, .s = xs, .variant = .auto }
                    else
                        .{ .x = mixed, .q = xq, .s = xs, .variant = .auto, .floor_s = 1e-20 };
                    _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, q_leg_spec);
                    enc.memoryBarrierBuffers();
                }
                const w1_spec: turbonax_nax_int8.generic_dispatch.WeightSpec = switch (moe.experts) {
                    .hint8 => |e| .{ .i8_b256f = .{ .w_q = try flatten3dTo2d(e.gu_w), .w_s = try flattenScales3dTo2d(e.gu_s) } },
                    .hint4l => |e| .{ .hint4l_g16 = .{ .w_packed = try flatten3dTo2d(e.gu_w), .mscales = try flatten3dTo2d(e.gu_m), .w_s = try flattenScales3dTo2d(e.gu_s) } },
                    else => unreachable,
                };
                const w2_spec: turbonax_nax_int8.generic_dispatch.WeightSpec = switch (moe.experts) {
                    .hint8 => |e| .{ .i8_b256f = .{ .w_q = try flatten3dTo2d(e.dn_w), .w_s = try flattenScales3dTo2d(e.dn_s) } },
                    .hint4l => |e| .{ .hint4l_g16 = .{ .w_packed = try flatten3dTo2d(e.dn_w), .mscales = try flatten3dTo2d(e.dn_m), .w_s = try flattenScales3dTo2d(e.dn_s) } },
                    else => unreachable,
                };
                _ = try turbonax_nax_int8.generic_dispatch.encodeMoe(dev, pcache.raw, enc, .{ .expert_offsets = moe_offs_t, .token_indices = moe_toks_t }, .{ .x_q = xq, .x_scales = xs }, w1_spec, .grouped_bf16, moe_y1_t, max_m_tiles);
                telemetry.record(.moe_stage1);
                enc.memoryBarrierBuffers();

                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, moe_y1_t, moe_g_t, @intCast(ta), 2, 0, 1, @intCast(i_moe));
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, moe_y1_t, moe_u_t, @intCast(ta), 2, 1, 1, @intCast(i_moe));
                enc.memoryBarrierBuffers();
                try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, moe_g_t, moe_u_t, moe_mid, .silu_mul);
                enc.memoryBarrierBuffers();
                const moe_mid_q_t = leg_moe.moe_mid_q.?;
                const moe_mid_s_t = leg_moe.moe_mid_s.?;
                const q_leg_mid: turbonax_quant.quant_b256.QuantB256Spec = if (ta >= 64 and turbonax_quant.quant_b256.MOE_FAST2_DOMAIN.accepts(@intCast(ta), @intCast(i_moe)))
                    .{ .x = moe_mid, .q = moe_mid_q_t, .s = moe_mid_s_t, .variant = .moe_fast2 }
                else
                    .{ .x = moe_mid, .q = moe_mid_q_t, .s = moe_mid_s_t, .variant = .auto, .floor_s = 1e-20 };
                _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, q_leg_mid);
                // Unbounded deterministic DET_I32=2 scatter + finalize (matches plugin Wave 17S;
                // avoids bounded DET_I32=5 262,144-entry log / 524,288-slot hash-table qNaN poison).
                try qs_ops.ops.fillU32(dev, pcache.raw, enc, try viewAs(moe_y2_acc_t, &.{m * h}, .uint32), 0);
                try qs_ops.ops.fillU32(dev, pcache.raw, enc, try viewAs(moe_y2_hi_t, &.{m * h}, .uint32), 0);
                try qs_ops.ops.fillU32(dev, pcache.raw, enc, moe_y2_ovf_t, 0);
                try qs_ops.ops.fillU32(dev, pcache.raw, enc, moe_y2_rovf_t, 0);
                enc.memoryBarrierBuffers();

                _ = try turbonax_nax_int8.generic_dispatch.encodeMoe(dev, pcache.raw, enc, .{ .expert_offsets = moe_offs_t, .token_indices = moe_id_toks_t }, .{ .x_q = moe_mid_q_t, .x_scales = moe_mid_s_t }, w2_spec, .{ .det_i32_scatter = .{
                    .scatter_indices = moe_toks_t,
                    .route_weights = moe_rws_t,
                    .y_hi = moe_y2_hi_t,
                    .y_ovf = moe_y2_ovf_t,
                    .y_row_ovf = moe_y2_rovf_t,
                } }, moe_y2_acc_t, max_m_tiles);
                enc.memoryBarrierBuffers();

                _ = try turbonax_nax_int8.moe_det_i32.encodeDetI32FinalizeShared(dev, pcache.raw, enc, .{
                    .y_acc = moe_y2_acc_t,
                    .y_hi = moe_y2_hi_t,
                    .y_ovf = moe_y2_ovf_t,
                    .y_row_ovf = moe_y2_rovf_t,
                    .shared = sh_down,
                    .gate = r_sg,
                    .y_out = br_out,
                });
                telemetry.record(.moe_stage2);
            },
            .bf16, .q4_g64 => {
                const w1_bf: turbonax_nax_bf16.moe_dispatch.MoeWeightSpec = switch (moe.experts) {
                    .bf16 => |e| .{ .dense_bf16_nt = .{ .weight = try flatten3dTo2d(e.gu_w) } },
                    .q4_g64 => |e| .{ .mlx_q4_g64 = .{ .qweight = try flatten3dTo2d(e.gu_w), .scales = try flatten3dTo2d(e.gu_s), .biases = try flatten3dTo2d(e.gu_b) } },
                    else => unreachable,
                };
                const w2_bf: turbonax_nax_bf16.moe_dispatch.MoeWeightSpec = switch (moe.experts) {
                    .bf16 => |e| .{ .dense_bf16_nt = .{ .weight = try flatten3dTo2d(e.dn_w) } },
                    .q4_g64 => |e| .{ .mlx_q4_g64 = .{ .qweight = try flatten3dTo2d(e.dn_w), .scales = try flatten3dTo2d(e.dn_s), .biases = try flatten3dTo2d(e.dn_b) } },
                    else => unreachable,
                };
                _ = try turbonax_nax_bf16.moe_dispatch.encodeMoe(dev, pcache.raw, enc, .{ .expert_offsets = moe_offs_t, .token_indices = moe_toks_t }, mixed, w1_bf, .grouped_bf16, moe_y1_t, max_m_tiles);
                telemetry.record(.moe_stage1);
                enc.memoryBarrierBuffers();

                if (weights.sigtab_bf16) |st| {
                    _ = try turbonax_nax_bf16.sigtab_gates.encodeSwigluJoined(dev, pcache.raw, enc, .{
                        .both = moe_y1_t,
                        .sigtab = st,
                        .y_out = moe_mid,
                    });
                } else {
                    try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, moe_y1_t, moe_g_t, @intCast(ta), 2, 0, 1, @intCast(i_moe));
                    try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, moe_y1_t, moe_u_t, @intCast(ta), 2, 1, 1, @intCast(i_moe));
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, moe_g_t, moe_u_t, moe_mid, .silu_mul);
                }
                // Unbounded deterministic DET_I32=2 scatter + finalize (`turbonax` #77; zero float atomics).
                try qs_ops.ops.fillU32(dev, pcache.raw, enc, try viewAs(moe_y2_acc_t, &.{m * h}, .uint32), 0);
                try qs_ops.ops.fillU32(dev, pcache.raw, enc, try viewAs(moe_y2_hi_t, &.{m * h}, .uint32), 0);
                try qs_ops.ops.fillU32(dev, pcache.raw, enc, moe_y2_ovf_t, 0);
                try qs_ops.ops.fillU32(dev, pcache.raw, enc, moe_y2_rovf_t, 0);
                enc.memoryBarrierBuffers();

                _ = try turbonax_nax_bf16.moe_dispatch.encodeMoe(dev, pcache.raw, enc, .{ .expert_offsets = moe_offs_t, .token_indices = moe_id_toks_t }, moe_mid, w2_bf, .{ .det_i32_scatter = .{
                    .scatter_indices = moe_toks_t,
                    .route_weights = moe_rws_t,
                    .y_hi = moe_y2_hi_t,
                    .y_ovf = moe_y2_ovf_t,
                    .y_row_ovf = moe_y2_rovf_t,
                } }, moe_y2_acc_t, max_m_tiles);
                telemetry.record(.moe_stage2);
                enc.memoryBarrierBuffers();

                _ = try turbonax_nax_int8.moe_det_i32.encodeDetI32FinalizePlain(dev, pcache.raw, enc, .{
                    .y_acc = moe_y2_acc_t,
                    .y_hi = moe_y2_hi_t,
                    .y_ovf = moe_y2_ovf_t,
                    .y_row_ovf = moe_y2_rovf_t,
                    .y_out = moe_y2_bf16_t,
                });
                try qs_ops.ops.sigmoid(dev, pcache.raw, enc, r_sg, sg_sig_bf16_t, .mlx);
                enc.memoryBarrierBuffers();
                try qs_ops.ops.elemwiseBroadcast(dev, pcache.raw, enc, sh_down, try viewAs(sg_sig_bf16_t, &.{ m, 1 }, .bfloat16), sh_gated_t, .mul);
                enc.memoryBarrierBuffers();
                try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, moe_y2_bf16_t, sh_gated_t, br_out, .add);
            },
        }
        }
        }
        }
        enc.memoryBarrierBuffers();
}

/// Dispatches the served final LM-head projection (`lm_rows` rows of `[vocab]` from `mix_final`).
/// Single owner for the `.hint8`/`.hint_v2` BF16 vs direct-F32 selection (`linear_dispatch.hintV2UsesMainGemv`
/// governs `.hint_v2` above `DENSE_GEMV_MAX_ROWS` so `M = 13..64` `decode_batch` stays on chunked F32 GEMV
/// without a 485 MiB trunk unpack scratch). Returns `true` when the direct-F32 path ran.
pub fn encodeServedLmHead(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    lm_head_kind: decoder_profile.LmHeadKind,
    lm_head: model_weights.LinearTensor,
    mix_final: qs.Tensor,
    logits_bf16_t: qs.Tensor,
    slot_logits_f32: qs.Tensor,
    lin_final: linear_dispatch.LinearScratch,
    lm_rows: i32,
    vocab: i32,
    h_u32: u32,
    lm_mode: LmHeadOutputMode,
) DataflowError!bool {
    var lm_cache: linear_dispatch.ActCache = .{};
    const n_lm: u32 = @intCast(vocab);
    const lm_rows_u32: u32 = @intCast(lm_rows);
    const lm_chunk_m: u32 = @min(lm_rows_u32, turbonax_nax_int8.dispatch.MAX_COMPILED_F32_BM);
    const oq4e_q6_direct = lm_head_kind == .oq4e_q6_g64 and
        lm_rows >= 1 and lm_rows <= 16 and
        model_weights.isAffineQ6G64(lm_head);
    const hint8_f32_max_m: i32 = if (lin_final.force_hint8_gemv_chunked)
        @intCast(step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS)
    else
        @intCast(step_kernels.DENSE_GEMV_MAX_ROWS);
    // Each launch reads the whole head, so the BF16 head takes as few as it can. A step of one request uses it for up
    // to 8 rows, a batch for up to 16 rows in one launch and for more in two halves; `isServedLmHeadPair` refuses 2
    // and 3. Other row counts run FP32.
    const bf16_launch_rows = linear_dispatch.lmHeadCheckRows(.bfloat16, lin_final.stepKind(), lm_rows_u32);
    const hint8_bf16_served = isHintTrunkLinear(lm_head) and
        lm_rows >= 1 and
        bf16_launch_rows <= step_kernels.bf16HeadMaxRows(lin_final.stepKind()) and
        turbonax_nax_int8.dispatch.isServedLmHeadPair(bf16_launch_rows, n_lm, h_u32, .bfloat16);
    const hint8_f32_served = !hint8_bf16_served and
        lm_rows > 1 and
        isHintTrunkLinear(lm_head) and
        ((lm_head != .hint_v2 and
            lm_rows <= hint8_f32_max_m and
            turbonax_nax_int8.dispatch.isServedLmHeadPair(lm_chunk_m, n_lm, h_u32, .float32)) or
            (lm_head == .hint_v2 and lin_final.rot_bf16 != null and
                linear_dispatch.hintV2UsesMainGemv(lm_rows_u32, n_lm, h_u32, .float32)));

    switch (lm_mode) {
        .bf16_only => {
            if (oq4e_q6_direct) {
                try encodeOq4eLmHeadDecode(dev, pcache.raw, enc, mix_final, lm_head, logits_bf16_t);
                return false;
            } else if (hint8_bf16_served) {
                try linear_dispatch.encodeLinear(dev, pcache, enc, mix_final, lm_head, logits_bf16_t, &lm_cache, lin_final);
                return false;
            } else if (hint8_f32_served) {
                const dst_logits = try viewAs(slot_logits_f32, &.{ lm_rows, vocab }, .float32);
                try encodeHint8LmHeadDirectF32ToBf16(dev, pcache, enc, mix_final, lm_head, dst_logits, logits_bf16_t, &lm_cache, lin_final);
                return true;
            } else {
                try linear_dispatch.encodeLinear(dev, pcache, enc, mix_final, lm_head, logits_bf16_t, &lm_cache, lin_final);
                return false;
            }
        },
        .f32_host => {
            const dst_logits = try viewAs(slot_logits_f32, &.{ lm_rows, vocab }, .float32);
            if (oq4e_q6_direct) {
                try encodeOq4eLmHeadDecode(dev, pcache.raw, enc, mix_final, lm_head, dst_logits);
                return true;
            } else if (hint8_bf16_served) {
                try linear_dispatch.encodeLinear(dev, pcache, enc, mix_final, lm_head, logits_bf16_t, &lm_cache, lin_final);
                enc.memoryBarrierBuffers();
                try qs_ops.ops.cast(dev, pcache.raw, enc, logits_bf16_t, dst_logits);
                return false;
            } else if (hint8_f32_served) {
                try encodeHint8LmHeadDirectF32Rounded(dev, pcache, enc, mix_final, lm_head, dst_logits, logits_bf16_t, &lm_cache, lin_final);
                return true;
            } else {
                try linear_dispatch.encodeLinear(dev, pcache, enc, mix_final, lm_head, logits_bf16_t, &lm_cache, lin_final);
                enc.memoryBarrierBuffers();
                try qs_ops.ops.cast(dev, pcache.raw, enc, logits_bf16_t, dst_logits);
                return false;
            }
        },
        .none => return error.InvalidShape,
    }
}

/// Canonical Block 7: Final Hyper-Connection Mixer + LM Head driven by `bctx.profile.lm_head_kind`.
/// For prefill (`m > 1`), slices only the final token row `m - 1` (`[1, hc, h]`) so we never waste
/// `M - 1` rows of `[vocab]` compute or scratch; decode/verify emits all `m` rows (`0..m-1`).
fn encodeFinalLmHead(
    bctx: *const BlockEncodeCtx,
    st: *const BlockLoopState,
    ctx_opt: ?*qs.Context,
    step_opt: ?*gpu_step.StepScope,
    prof_lm_split: bool,
    lm_mode: LmHeadOutputMode,
) DataflowError!FinalLmHeadResult {
    if (lm_mode == .none) return error.InvalidShape;
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const weights = bctx.weights;
    const cfg = bctx.cfg;
    const profile = bctx.profile;
    const regime = bctx.regime;
    const slot_state = bctx.slot_state;
    const telemetry = bctx.telemetry;
    const sc = bctx.sc;
    const hc_sc = bctx.hc_sc;
    const mixed = sc.mixed;
    const br_out = sc.br_out;
    const lin_sc_h = sc.lin_sc_h;
    const lin_sc_kh = sc.lin_sc_kh;
    const lin_sc_lr = sc.lin_sc_lr;
    const logits_bf16 = sc.logits_bf16;
    const m = bctx.m;
    const h_u32 = bctx.h_u32;
    const h = bctx.h;
    const hc = bctx.hc;
    const kh = bctx.kh;
    const lr = bctx.lr;
    const vocab = bctx.vocab;
    const lm_rows = bctx.lm_rows;
    const is_readonly_verify = bctx.is_readonly_verify;

    var res: FinalLmHeadResult = .{};
    var h_final = st.h_cur;
    var h_final_nxt = st.h_nxt;
    var br_final = br_out;
    var inj_final = st.inj_cur;
    var mix_final = mixed;
    var hc_final = hc_sc;
    var lin_final = lin_sc_h;
    if (regime == .prefill and m > 1) {
        const last_row_off_b: usize = @as(usize, @intCast(m - 1)) * @as(usize, @intCast(hc * h)) * 2;
        const last_br_off_b: usize = @as(usize, @intCast(m - 1)) * @as(usize, @intCast(h)) * 2;
        const last_inj_off_b: usize = @as(usize, @intCast(m - 1)) * @as(usize, @intCast(hc)) * 2;
        h_final = try viewAs(try st.h_cur.advanceBytes(last_row_off_b), &.{ 1, hc, h }, .bfloat16);
        h_final_nxt = try viewAs(try st.h_nxt.advanceBytes(last_row_off_b), &.{ 1, hc, h }, .bfloat16);
        br_final = try viewAs(try br_out.advanceBytes(last_br_off_b), &.{ 1, h }, .bfloat16);
        inj_final = try viewAs(try st.inj_cur.advanceBytes(last_inj_off_b), &.{ 1, hc }, .bfloat16);
        mix_final = try viewAs(mixed, &.{ 1, h }, .bfloat16);
        hc_final = .{
            .n4_unit = if (hc_sc.n4_unit) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
            .n4 = if (hc_sc.n4) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
            .down = if (hc_sc.down) |t| try viewAs(t, &.{ 1, lr }, .bfloat16) else null,
            .act = if (hc_sc.act) |t| try viewAs(t, &.{ 1, lr }, .bfloat16) else null,
            .ones_lr = if (hc_sc.ones_lr) |t| try viewAs(t, &.{ 1, lr }, .bfloat16) else null,
            .up = if (hc_sc.up) |t| try viewAs(t, &.{ 1, kh }, .bfloat16) else null,
            .mix = if (hc_sc.mix) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
            .prod = if (hc_sc.prod) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
            .raw_inj = if (hc_sc.raw_inj) |t| try viewAs(t, &.{ 1, hc }, .bfloat16) else null,
            .sig_inj = if (hc_sc.sig_inj) |t| try viewAs(t, &.{ 1, hc }, .bfloat16) else null,
            .two_s = hc_sc.two_s,
            .add4 = if (hc_sc.add4) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
            .lin_scratch_kh = .{
                .rot_bf16 = if (lin_sc_kh.rot_bf16) |t| try viewAs(t, &.{ 1, kh }, .bfloat16) else null,
                .quant_i8 = if (lin_sc_kh.quant_i8) |t| try viewAs(t, &.{ 1, kh }, .int8) else null,
                .quant_s = if (lin_sc_kh.quant_s) |t| try viewAs(t, &.{ @max(@divTrunc(kh, 256), 1), 1 }, .float32) else null,
                .affine_splitk_scratch = lin_sc_kh.affine_splitk_scratch,
            },
            .lin_scratch_lr = .{
                .rot_bf16 = if (lin_sc_lr.rot_bf16) |t| try viewAs(t, &.{ 1, lr }, .bfloat16) else null,
                .quant_i8 = if (lin_sc_lr.quant_i8) |t| try viewAs(t, &.{ 1, lr }, .int8) else null,
                .quant_s = if (lin_sc_lr.quant_s) |t| try viewAs(t, &.{ @max(@divTrunc(lr, 256), 1), 1 }, .float32) else null,
                .affine_splitk_scratch = lin_sc_lr.affine_splitk_scratch,
            },
            .down_part_f32 = hc_sc.down_part_f32,
            .inj_part_f32 = hc_sc.inj_part_f32,
            .affine_parts_f32 = hc_sc.affine_parts_f32,
            .sigtab_bf16 = hc_sc.sigtab_bf16,
        };
        lin_final = .{
            .rot_bf16 = if (lin_sc_h.rot_bf16) |t| try viewAs(t, &.{ 1, h }, .bfloat16) else null,
            .quant_i8 = if (lin_sc_h.quant_i8) |t| try viewAs(t, &.{ 1, h }, .int8) else null,
            .quant_s = if (lin_sc_h.quant_s) |t| try viewAs(t, &.{ @max(@divTrunc(h, 256), 1), 1 }, .float32) else null,
        };
    }
    const final_def: ?DeferredHcWrite = if (st.deferred_write) .{
        .prev_out = br_final,
        .prev_inj = inj_final,
        .h_next = h_final_nxt,
    } else null;
    var hc_final_eff = hc_final;
    hc_final_eff.trunk_hc_down = sc.trunk_i8.hc_down;
    hc_final_eff.trunk_hc_up = sc.trunk_i8.hc_up;
    try encodeHcReadFused(dev, pcache, enc, h_final, weights.final_mixer, cfg.rms_norm_eps, mix_final, null, final_def, hc_final_eff);
    // Capture post-Layer-39 pre-mixer trunk stream `[m, hc*h]` for read-only verify (`commitSpeculativeRound`)!
    if (is_readonly_verify) {
        const vc = &slot_state.verify_capture.?;
        if (vc.has_verify_h_stream) {
            const post_h = if (st.deferred_write) h_final_nxt else h_final;
            try qs_ops.ops.copyStrided(dev, pcache.raw, enc, try viewAs(post_h, &.{ m, kh }, .bfloat16), try viewAs(vc.verify_h_stream, &.{ m, kh }, .bfloat16));
        }
    }
    const do_lm_split = prof_lm_split and is_readonly_verify and ctx_opt != null and step_opt != null;
    var lm_enc: *qs.Encoder = enc;
    if (do_lm_split) {
        const tm_trunk = try step_opt.?.commitAndReopen(ctx_opt.?);
        res.prof_trunk_gpu_ms = tm_trunk.elapsedMs();
        lm_enc = &step_opt.?.enc;
        res.prof_split_active = true;
    }
    {
        const logits_bf16_t = logits_bf16 orelse return error.InvalidShape;
        res.prof_lm_direct_f32 = try encodeServedLmHead(
            dev,
            pcache,
            lm_enc,
            profile.lm_head_kind,
            weights.lm_head,
            mix_final,
            logits_bf16_t,
            slot_state.logits_f32,
            lin_final,
            lm_rows,
            vocab,
            h_u32,
            lm_mode,
        );
        if (lm_mode == .bf16_only) res.logits_bf16 = logits_bf16_t;
    }
    if (do_lm_split) {
        const tm_lm = try step_opt.?.commitAndReopen(ctx_opt.?);
        res.prof_lm_gpu_ms = tm_lm.elapsedMs();
    }
    telemetry.record(.lm_head);
    return res;
}

/// Callback sink receiving contiguous F32 logit rows (`[n_rows, vocab_size]`) emitted during
/// diagnostic all-rows prefill (`executePrefillAllLogits`).
pub const PromptLogitsSink = struct {
    ctx: *anyopaque,
    on_rows: *const fn (ctx: *anyopaque, row_start: usize, n_rows: usize, logits_f32: []const f32) anyerror!void,
};

/// Diagnostic all-rows prefill for KLD prompt-logits dumping:
/// 1. Runs the exact same trunk forward pass (`layers 0..L-1`) as normal serving prefill into
///    `PHASE_PERSISTENT` (`h_cur`, `br_out`, `inj_cur`, `h_nxt`).
/// 2. Projects `final_mixer` + `lm_head` one row at a time (`tile_cap = 1`) through the exact
///    same 1-row serving Section 7 path (`hc_sc` 1-row mixer + `M = 1` LM head including HINT8
///    BF16 logit rounding and oQ4e Q6 direct F32), reusing `slot_state.logits_f32` (zero extra
///    GPU arena allocation), checking finiteness, and streaming each row to `row_sink`.
/// 3. Advances persistent slot state only after all rows and sink writes succeed.
pub fn executePrefillAllLogits(
    fc_ctx: fc_dispatch.FcContext,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    tokens: []const u32,
    slot_state: *SlotDataflowState,
    ple_opt: ?gpu_step.PleStepBinding,
    cached_ple_opt: ?PleCachedStepInput,
    ple_ngram: ?*const ple_hash.NgramHash,
    telemetry: *telemetry_mod.CallTelemetry,
    row_sink: PromptLogitsSink,
) DataflowError!gpu_step.StepReceipt {
    const ctx = fc_ctx.ctx;
    const t_step_start_ns = gpu_step.monotonicNowNs();
    const m_u32: u32 = @intCast(tokens.len);
    const h: i32 = @intCast(cfg.hidden_size);
    const hc_u32: u32 = @max(cfg.hc_count, 1);
    const hc: i32 = @intCast(hc_u32);
    const kh: i32 = hc * h;
    const lr: i32 = @intCast(cfg.hc_lowrank);
    const vocab_u32: u32 = cfg.vocab_size;
    const vocab: i32 = @intCast(vocab_u32);

    try scratch.reset();
    const prep = try prepareForwardStepTreeWithCachedPle(
        ctx.dev,
        scratch,
        weights,
        cfg,
        active_route,
        .prefill,
        tokens,
        null,
        null,
        slot_state,
        true,
        ple_opt,
        cached_ple_opt,
        ple_ngram,
        null,
    );

    // 1. Run the exact serving trunk (layers 0..L-1) without Section 7 LM-head;
    //    `post_h_cur`, `post_br_out`, `post_inj_cur`, `post_h_nxt` remain intact in PHASE_PERSISTENT.
    var step = try gpu_step.StepScope.begin(ctx, scratch);
    errdefer step.abort();
    const meta = try encodeForwardStepIntoEncoder(
        ctx.dev,
        fc_ctx.cache(),
        &step.enc,
        ctx,
        &step,
        false,
        scratch,
        &prep,
        weights,
        cfg,
        active_route,
        .prefill,
        tokens,
        slot_state,
        .none,
        telemetry,
    );
    const t_before_commit_ns = gpu_step.monotonicNowNs();
    const tm = try step.commitAndWait();
    var total_cbs: u32 = step.total_cbs;

    // 2. Project each prompt row (`0..m_u32-1`) strictly 1 row at a time (`tile_cap = 1`),
    //    using the exact same 1-row `final_mixer` (`hc_sc`) and `M = 1` `lm_head` path that
    //    serving Section 7 uses for the last row of a prefill (including HINT8 BF16 rounding
    //    and oQ4e Q6 direct F32).
    const sc = prep.sc;
    const row_h_bytes: usize = @as(usize, @intCast(hc * h)) * 2;
    const row_br_bytes: usize = @as(usize, @intCast(h)) * 2;
    const row_inj_bytes: usize = @as(usize, @intCast(hc)) * 2;
    const lp_all = slot_state.logits_f32.hostSlice(f32) orelse return error.InvalidShape;

    const mix_one = try viewAs(sc.mixed, &.{ 1, h }, .bfloat16);
    const dst_logits = try viewAs(slot_state.logits_f32, &.{ 1, vocab }, .float32);
    const hc_one: HcScratch = .{
        .n4_unit = if (sc.hc_sc.n4_unit) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
        .n4 = if (sc.hc_sc.n4) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
        .down = if (sc.hc_sc.down) |t| try viewAs(t, &.{ 1, lr }, .bfloat16) else null,
        .act = if (sc.hc_sc.act) |t| try viewAs(t, &.{ 1, lr }, .bfloat16) else null,
        .ones_lr = if (sc.hc_sc.ones_lr) |t| try viewAs(t, &.{ 1, lr }, .bfloat16) else null,
        .up = if (sc.hc_sc.up) |t| try viewAs(t, &.{ 1, kh }, .bfloat16) else null,
        .mix = if (sc.hc_sc.mix) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
        .prod = if (sc.hc_sc.prod) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
        .raw_inj = if (sc.hc_sc.raw_inj) |t| try viewAs(t, &.{ 1, hc }, .bfloat16) else null,
        .sig_inj = if (sc.hc_sc.sig_inj) |t| try viewAs(t, &.{ 1, hc }, .bfloat16) else null,
        .two_s = sc.hc_sc.two_s,
        .add4 = if (sc.hc_sc.add4) |t| try viewAs(t, &.{ 1, hc, h }, .bfloat16) else null,
        .lin_scratch_kh = .{
            .rot_bf16 = if (sc.lin_sc_kh.rot_bf16) |t| try viewAs(t, &.{ 1, kh }, .bfloat16) else null,
            .quant_i8 = if (sc.lin_sc_kh.quant_i8) |t| try viewAs(t, &.{ 1, kh }, .int8) else null,
            .quant_s = if (sc.lin_sc_kh.quant_s) |t| try viewAs(t, &.{ @max(@divTrunc(kh, 256), 1), 1 }, .float32) else null,
        },
        .lin_scratch_lr = .{
            .rot_bf16 = if (sc.lin_sc_lr.rot_bf16) |t| try viewAs(t, &.{ 1, lr }, .bfloat16) else null,
            .quant_i8 = if (sc.lin_sc_lr.quant_i8) |t| try viewAs(t, &.{ 1, lr }, .int8) else null,
            .quant_s = if (sc.lin_sc_lr.quant_s) |t| try viewAs(t, &.{ @max(@divTrunc(lr, 256), 1), 1 }, .float32) else null,
        },
        .down_part_f32 = sc.hc_sc.down_part_f32,
        .inj_part_f32 = sc.hc_sc.inj_part_f32,
        .affine_parts_f32 = sc.hc_sc.affine_parts_f32,
    };
    const lin_one: linear_dispatch.LinearScratch = .{
        .rot_bf16 = if (sc.lin_sc_h.rot_bf16) |t| try viewAs(t, &.{ 1, h }, .bfloat16) else null,
        .quant_i8 = if (sc.lin_sc_h.quant_i8) |t| try viewAs(t, &.{ 1, h }, .int8) else null,
        .quant_s = if (sc.lin_sc_h.quant_s) |t| try viewAs(t, &.{ @max(@divTrunc(h, 256), 1), 1 }, .float32) else null,
    };
    const oq4e_q6_direct_f32 = active_route == .oq4e and model_weights.isAffineQ6G64(weights.lm_head);

    var row_idx: u32 = 0;
    while (row_idx < m_u32) : (row_idx += 1) {
        const h_off_b: usize = @as(usize, row_idx) * row_h_bytes;
        const br_off_b: usize = @as(usize, row_idx) * row_br_bytes;
        const inj_off_b: usize = @as(usize, row_idx) * row_inj_bytes;

        const h_one = try viewAs(try meta.post_h_cur.advanceBytes(h_off_b), &.{ 1, hc, h }, .bfloat16);
        const h_nxt_one = try viewAs(try meta.post_h_nxt.advanceBytes(h_off_b), &.{ 1, hc, h }, .bfloat16);
        const br_one = try viewAs(try meta.post_br_out.advanceBytes(br_off_b), &.{ 1, h }, .bfloat16);
        const inj_one = try viewAs(try meta.post_inj_cur.advanceBytes(inj_off_b), &.{ 1, hc }, .bfloat16);

        const final_def: ?DeferredHcWrite = if (meta.post_deferred_write) .{
            .prev_out = br_one,
            .prev_inj = inj_one,
            .h_next = h_nxt_one,
        } else null;

        var lm_step = try gpu_step.StepScope.begin(ctx, null);
        errdefer lm_step.abort();
        try encodeHcReadFused(ctx.dev, fc_ctx.cache(), &lm_step.enc, h_one, weights.final_mixer, cfg.rms_norm_eps, mix_one, null, final_def, hc_one);

        var lm_cache: linear_dispatch.ActCache = .{};
        if (oq4e_q6_direct_f32) {
            try encodeOq4eLmHeadDecode(ctx.dev, &ctx.pipelines, &lm_step.enc, mix_one, weights.lm_head, dst_logits);
        } else {
            try linear_dispatch.encodeLinear(ctx.dev, fc_ctx.cache(), &lm_step.enc, mix_one, weights.lm_head, sc.logits_bf16.?, &lm_cache, lin_one);
            lm_step.enc.memoryBarrierBuffers();
            try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &lm_step.enc, sc.logits_bf16.?, dst_logits);
        }
        _ = try lm_step.commitAndWait();
        total_cbs += lm_step.total_cbs;

        const row_logits = lp_all[0..@as(usize, vocab_u32)];
        try verifyFiniteLogits(row_logits);
        row_sink.on_rows(row_sink.ctx, row_idx, 1, row_logits) catch {
            return error.PromptLogitsSinkFailed;
        };
    }

    telemetry.record(.lm_head);
    const t_after_commit_ns = gpu_step.monotonicNowNs();

    slot_state.kv_pos += m_u32;
    slot_state.applyGdnPingPongFlip(meta.gdnWroteAltSlice());
    slot_state.applyQsaCursors(.{
        .nb_cached = meta.pending_qsa_nb[0..meta.full_idx],
        .tail_lens = meta.pending_qsa_rem[0..meta.full_idx],
        .pool_q_len = meta.pending_qsa_q_len[0..meta.full_idx],
    });
    if (meta.ple_conv_wrote_alt) slot_state.ple_conv_buf_idx ^= 1;
    if (meta.ple_conv_updated) slot_state.ple_conv_valid = true;
    if (meta.ple_prev_updated) {
        slot_state.ple_prev_toks = meta.ple_next_prev_toks;
        slot_state.ple_prev_valid = true;
    }
    if (meta.pending_mtp_cursor) |mc| {
        if (slot_state.mtp) |*m_st| {
            m_st.applyCursorState(mc);
            m_st.recordChainedScratchHighWater(meta.mtp_chained_used);
        }
    }

    try prep.plan.expected_calls.verify(telemetry);
    return .{
        .active_route = active_route,
        .command_buffers = total_cbs,
        .host_sync_drains = 0,
        .gpu_elapsed_ms = tm.elapsedMs(),
        .encode_elapsed_ms = gpu_step.elapsedMs(t_step_start_ns, t_before_commit_ns),
        .wall_elapsed_ms = gpu_step.elapsedMs(t_step_start_ns, t_after_commit_ns),
        .total_kernel_calls = telemetry.total(),
    };
}

/// Executes a complete, real mathematical single-CommandBuffer (`cmd_bufs == 1`, `drains == 0`)
/// forward step for `tokens` on `slot_state`, writing exact F32 logits into `slot_state.logits_f32`
/// (when `emit_logits == true`), updating persistent GDN/conv/KV/QSA states, and enforcing
/// fail-closed `CallTelemetry` floors.
pub const TopKOutSpec = struct {
    k_req: u32,
    out_vals: []f32,
    out_ids: []i32,
};

/// Returns true if layer `li` should flush the active CommandBuffer asynchronously to overlap
/// CPU command encoding of remaining layers behind GPU execution (0-ULP bit-exact, 0 drains).
///
/// Default (`verify_stride == null`) for `M = 1` decode, multi-row `.decode_batch` (`M >= 2`),
/// and speculative `tree_verify` (`2 <= M <= 16`) when `num_layers >= 8`: flush after L0
/// (immediate GPU kick) and mid-trunk (`num_layers / 2 - 1`, i.e. L19 on 40L and L3 on 8L) ->
/// 2 flushes, 3 CBs total, staying strictly below `HoldContext.MAX_INFLIGHT_CBS = 10`.
/// Explicit `verify_stride` overrides `tree_verify` (`0` = off, `>0` = L0 + multiples of stride).
pub fn shouldFlushLayerAsyncWithVerifyStride(
    regime: forward_plan.ExecRegime,
    m_u32: u32,
    num_layers: usize,
    li: usize,
    verify_stride: ?u32,
) bool {
    if (num_layers < 8 or li + 1 >= num_layers) return false;
    const mid_li = (num_layers / 2) - 1;
    if (m_u32 == 1) {
        return li == 0 or li == mid_li;
    }
    if (regime == .decode_batch and m_u32 >= 2) {
        return li == 0 or li == mid_li;
    }
    if (regime == .tree_verify and m_u32 >= 2 and m_u32 <= 16) {
        if (verify_stride) |stride| {
            if (stride == 0) return false;
            return li == 0 or (li % stride) == 0;
        }
        return li == 0 or li == mid_li;
    }
    if (regime == .prefill and m_u32 >= 64) {
        return li == 3;
    }
    return false;
}

pub fn shouldFlushLayerAsync(regime: forward_plan.ExecRegime, m_u32: u32, num_layers: usize, li: usize) bool {
    return shouldFlushLayerAsyncWithVerifyStride(regime, m_u32, num_layers, li, null);
}

pub fn executeForwardStep(
    fc_ctx: fc_dispatch.FcContext,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens: []const u32,
    slot_state: *SlotDataflowState,
    emit_logits: bool,
    ple_opt: ?gpu_step.PleStepBinding,
    ple_ngram: ?*const ple_hash.NgramHash,
    telemetry: *telemetry_mod.CallTelemetry,
) DataflowError!gpu_step.StepReceipt {
    return executeForwardStepTreeWithTopK(
        fc_ctx,
        scratch,
        weights,
        cfg,
        active_route,
        regime,
        tokens,
        null,
        slot_state,
        emit_logits,
        null,
        ple_opt,
        ple_ngram,
        telemetry,
        false,
    );
}

pub fn executeForwardStepTree(
    fc_ctx: fc_dispatch.FcContext,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens: []const u32,
    verify_tree_opt: ?*const spec_tree.SpecTree,
    slot_state: *SlotDataflowState,
    emit_logits: bool,
    ple_opt: ?gpu_step.PleStepBinding,
    ple_ngram: ?*const ple_hash.NgramHash,
    telemetry: *telemetry_mod.CallTelemetry,
) DataflowError!gpu_step.StepReceipt {
    return executeForwardStepTreeWithTopK(
        fc_ctx,
        scratch,
        weights,
        cfg,
        active_route,
        regime,
        tokens,
        verify_tree_opt,
        slot_state,
        emit_logits,
        null,
        ple_opt,
        ple_ngram,
        telemetry,
        false,
    );
}

comptime {
    const most = step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS;
    std.debug.assert(most == turbonax_gdn.request_table.MAX_REQUESTS);
    std.debug.assert(most == turbonax_qsa.many_requests.MAX_REQUESTS);
}

pub const BatchedDecodeLmMode = union(enum) {
    /// Writes full `[B, vocab]` F32 logits into `dst_logits`.
    f32_host: qs.Tensor,
    /// Runs `encodeServedLmHead` + in-CB GPU Top-K (`k_req in 1..64`, with `suppress_mask`)
    /// into `[B, k_req]` outputs. Uses `selectLmHeadOutputMode` so HINT8/HINT4L/HINTv2 and
    /// `k_req == 1` stay on `.bf16_only` + `encodeTopKFiniteBf16` (identical to solo plain
    /// decode), while oQ4e Q6-G64 multi-row `k_req > 1` uses `.f32_host` + `encodeTopKFiniteF32`.
    topk: struct {
        k_req: u32,
        out_idx: qs.Tensor,
        out_val: qs.Tensor,
        part_val: qs.Tensor,
        part_idx: qs.Tensor,
        nonfinite_flag: qs.Tensor,
        /// `[B, vocab] f32` scratch used when `encodeServedLmHead` runs `.f32_host` or `hint8_f32_served`.
        scratch_logits_f32: qs.Tensor,
    },
};

/// Which rows of a step for several requests belong to which request. A request with one row decodes, one with more
/// checks a chain of drafts: that only reads its state and fills its verify capture.
pub const GroupRows = struct {
    /// One entry for each request. The lists belong to the caller of `init`.
    first: []const u32,
    rows: []const u32,
    total: u32,

    /// Writes the first row of each request into `first`. `group_rows`: the most rows of a step (`MetalExecutor.groupRows`).
    pub fn init(first: []u32, rows: []const u32, group_rows: u32) error{InvalidShape}!GroupRows {
        if (rows.len < 2 or rows.len > step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS or rows.len > first.len) return error.InvalidShape;
        var total: u32 = 0;
        for (rows, first[0..rows.len]) |n, *at| {
            if (n == 0 or n > spec_decode.MAX_VERIFY_TOKENS) return error.InvalidShape;
            at.* = total;
            total += n;
        }
        if (total > group_rows) return error.InvalidShape;
        return .{ .first = first[0..rows.len], .rows = rows, .total = total };
    }

    pub fn checks(self: *const GroupRows, i: usize) bool {
        return self.rows[i] > 1;
    }

    pub fn anyChecks(self: *const GroupRows) bool {
        return self.total > self.rows.len;
    }
};

pub const GroupDeviceIdsInput = struct {
    ids_i32: qs.Tensor,
    ple_prev_hist: ?qs.Tensor,
    uniform_w: u32,
};

pub const PreparedBatchedDecodeStep = struct {
    m_u32: u32,
    group: GroupRows,
    /// Set by the caller if DFlash2 needs the target layers of this step.
    dflash2_tap: ?spec_decode.DFlash2TapSpec = null,
    /// Set by the caller if `sharesQsaRows` holds for this step.
    qsa_rows: ?GroupQsaRows = null,
    /// True on plain (`!group.anyChecks()`) `B >= 2` HINT8 steps where every slot is in sparse QSA
    /// (`sharesPlainQsaRows`), routing full-attention layers through `encodeBlockQsaShared` (`#378`)
    /// using per-layer `PHASE_ATTN` scratch (`batched_qsa_k_new`/`v_new`/`qsa_k_raw`, 0 extra bytes).
    use_plain_qsa_shared: bool = false,
    /// Set by the caller: all requests of the step are in the GDN rounds.
    gdn_rounds: bool = false,
    group_dense: step_kernels.GroupDense,
    group_gdn_quant: bool = false,
    /// Set by `prepareGroupStepWithDeviceIds` for 1-wait fused Draft+Verify CBs.
    device_ids_opt: ?GroupDeviceIdsInput = null,
    sc: StepScratchTensors,
    gdn_hv: u32,
    gdn_hk: u32,
    gdn_dk: u32,
    gdn_conv_k: u32,
    sh_inter: i32,
    ple_k_size_u32: u32,
    qsa_nb: i32,
    active_ple_bind: ?gpu_step.PleStepBinding,
    ple_zero_state_hoisted: ?qs.Tensor,
    /// One entry for each request: `BatchedDecodeMeta.requests` of the encoded step.
    batched_meta: []BatchedRequestMeta,
    lists: GroupStepLists,
    hint4l_thresholds: Hint4lThresholds,
    group_experts_regdirect: bool = false,
    group_q2_head: bool = false,
};

/// What a group step changes in one request. Its cursors move when the GPU has finished.
pub const BatchedRequestMeta = struct {
    gdn_wrote_alt: [SlotDataflowState.MAX_GDN_LAYERS]bool = @splat(false),
    ple_conv_updated: bool = false,
    ple_conv_wrote_alt: bool = false,
    ple_prev_updated: bool = false,
    ple_next_prev_toks: [8]u32 = @splat(0),
    pending_qsa_nb: [MAX_QSA_LAYERS]u32 = @splat(0),
    pending_qsa_rem: [MAX_QSA_LAYERS]u32 = @splat(0),
    pending_qsa_q_len: [MAX_QSA_LAYERS]u32 = @splat(0),

    const MAX_QSA_LAYERS = 128;
};

pub const BatchedDecodeMeta = struct {
    /// The `batched_meta` of `prepareGroupStep`.
    requests: []const BatchedRequestMeta,
    gdn_count: usize = 0,
    full_count: usize = 0,
    qsa_commit_requests_launches: u32 = 0,
    qsa_score_select_requests_launches: u32 = 0,
    qsa_attention_requests_launches: u32 = 0,
    qsa_prep_chunks_max: u32 = 0,
    gdn_round_launches: u32 = 0,
    gdn_round_quant_launches: u32 = 0,
    gdn_decode_pool_launches: u32 = 0,
    gdn_decode_pool_quant_launches: u32 = 0,
    /// Hyper connection reads that took all rows in one launch of each kernel.
    group_hc_reads: u32 = 0,
    regdirect_moe_launches: u32 = 0,
    q2_lm_head_used: bool = false,
    q2_lm_head_num_tgs: u32 = 0,
    q2_lm_head_bn: u32 = 128,
};

/// Host lists of a group step, with one entry for each request. They are made before the step changes anything, so that
/// no layer allocates. Every layer fills them again.
pub const GroupStepLists = struct {
    gdn_requests: []turbonax_gdn.request_table.Request,
    pools: []QsaLayerPools,
    attn_reqs: []turbonax_qsa.many_requests.Request,
    attn_extras: []u32,
    attn_specs: []turbonax_qsa.many_requests.AttentionRequestsSpec,
    score_reqs: []turbonax_qsa.many_requests.Request,
    score_extras: []u32,
    score_specs: []turbonax_qsa.many_requests.ScoreSelectRequestsSpec,
    commit_reqs: []turbonax_qsa.many_requests.Request,
    commit_specs: []turbonax_qsa.many_requests.CommitRequestsSpec,
    infos: []SlotAttnInfo,
    score_groups: []ScoreGroup,
    can_score: []bool,
    in_score_group: []bool,
    solo_score_off: []usize,
    dec_plans: []turbonax_qsa.QsaDecodeSplitPlan,
    check_splits: []u32,

    const SlotAttnInfo = struct {
        kv_pos: u32,
        total_kv: u32,
        tail_len: u32,
        nb_cached: u32,
        n_new: u32,
        rem: u32,
        n_new_clamped: u32,
        nb_after: u32,
        use_sparse: bool,
        block_topk: u32,
        pool_k_dispatch: QsaServingPolicy.PoolKDispatch,
        direct_tail_write: bool,
        use_unified_dense: bool,
    };

    /// Requests of one pool block whose scores take one launch.
    const ScoreGroup = struct {
        idx_pool: qs.Tensor,
        raw_tail: qs.Tensor,
        reqs: []const turbonax_qsa.many_requests.Request,
        extras: []const u32,
        max_nb: u32,
    };

    /// `work` is an arena.
    pub fn init(work: std.mem.Allocator, requests: usize) error{OutOfMemory}!GroupStepLists {
        return step_lists.alloc(GroupStepLists, work, requests);
    }
};

/// Refuses a group step for which this model has no kernels. What each request needs is checked before, in
/// `MetalExecutor.planGroupStep`.
pub fn checkGroupKernels(cfg: *const config.Config, active_route: route.ActiveRoute, rows: usize, requests: usize) DataflowError!void {
    if (served_model.firstUnserved(cfg) != null) return error.ModelValueNotServed;
    // Only the HINT packs have kernels for the second launch.
    const Policy = step_kernels.BatchGroupPolicy;
    if (rows > @as(usize, if (active_route == .hint8) Policy.SERVED_STEP_ROWS else Policy.A1_MAX_GROUP_ROWS)) return error.InvalidShape;
    // DFlash2 is off on oQ4e, and MTP drafts only for one request alone.
    if (rows > requests and active_route != .hint8) return error.VerifyUnsupported;
}

/// Prepares a batched Metal step inside an already-reset `scratch` arena BEFORE `beginCommandBuffer`. Zero new kernel
/// text; every slot may sit at an independent `kv_pos`. Request `i` has `group.rows[i]` tokens, one request after the
/// other in `tokens`: its next token and the drafts that follow it. The caller has checked each request
/// (`MetalExecutor.planGroupStep`). `group`, `batched_meta` and `lists` must stay until the step is encoded, and
/// `batched_meta` until its cursors have moved.
pub fn prepareGroupStep(
    dev: qs.Device,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    tokens: []const u32,
    group: GroupRows,
    slots: []const *SlotDataflowState,
    batched_meta: []BatchedRequestMeta,
    lists: GroupStepLists,
    cached_ple_disk: ?*ple_storage.PleDiskTable,
    ple_ngram: ?*const ple_hash.NgramHash,
    hint4l_thresholds_opt: ?Hint4lThresholds,
    group_dense: step_kernels.GroupDense,
    group_gdn_quant: bool,
    group_experts_regdirect: bool,
    group_q2_head: bool,
) DataflowError!PreparedBatchedDecodeStep {
    return prepareGroupStepImpl(dev, scratch, weights, cfg, active_route, tokens, null, 0, group, slots, batched_meta, lists, cached_ple_disk, ple_ngram, hint4l_thresholds_opt, group_dense, group_gdn_quant, group_experts_regdirect, group_q2_head);
}

/// Prepares a uniform-width batched verify step whose `[B * uniform_w] i32` token IDs are produced
/// directly on GPU earlier in the same CommandBuffer (`encodeDraftBlockBatch` -> `draft_ids_gpu`),
/// using `encodeEmbedTakeTile` + `encodePleGatherDevice` (`PleDeviceIdsHashLoader`, `[B, W]`) so
/// Draft + Verify run in ONE async CommandBuffer with ZERO host readbacks between them.
pub fn prepareGroupStepWithDeviceIds(
    dev: qs.Device,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    device_ids_i32: qs.Tensor,
    uniform_w: u32,
    group: GroupRows,
    slots: []const *SlotDataflowState,
    batched_meta: []BatchedRequestMeta,
    lists: GroupStepLists,
    ple_ngram: ?*const ple_hash.NgramHash,
    hint4l_thresholds_opt: ?Hint4lThresholds,
    group_dense: step_kernels.GroupDense,
    group_gdn_quant: bool,
    group_experts_regdirect: bool,
    group_q2_head: bool,
) DataflowError!PreparedBatchedDecodeStep {
    if (uniform_w < 2 or slots.len != group.rows.len) return error.InvalidShape;
    for (group.rows) |r| if (r != uniform_w) return error.InvalidShape;
    if (device_ids_i32.dtype != .int32 or device_ids_i32.elemCount() < group.total) return error.InvalidShape;
    return prepareGroupStepImpl(dev, scratch, weights, cfg, active_route, &.{}, device_ids_i32, uniform_w, group, slots, batched_meta, lists, null, ple_ngram, hint4l_thresholds_opt, group_dense, group_gdn_quant, group_experts_regdirect, group_q2_head);
}

fn prepareGroupStepImpl(
    dev: qs.Device,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    tokens: []const u32,
    device_ids_i32_opt: ?qs.Tensor,
    device_uniform_w: u32,
    group: GroupRows,
    slots: []const *SlotDataflowState,
    batched_meta: []BatchedRequestMeta,
    lists: GroupStepLists,
    cached_ple_disk: ?*ple_storage.PleDiskTable,
    ple_ngram: ?*const ple_hash.NgramHash,
    hint4l_thresholds_opt: ?Hint4lThresholds,
    group_dense: step_kernels.GroupDense,
    group_gdn_quant: bool,
    group_experts_regdirect: bool,
    group_q2_head: bool,
) DataflowError!PreparedBatchedDecodeStep {
    const total_toks: usize = if (device_ids_i32_opt != null) @as(usize, group.total) else tokens.len;
    if (total_toks != group.total or slots.len != group.rows.len) return error.InvalidShape;
    try checkGroupKernels(&cfg, active_route, total_toks, slots.len);
    if (batched_meta.len != slots.len or lists.infos.len < slots.len) return error.InvalidShape;

    const m_u32: u32 = @intCast(total_toks);
    const m: i32 = @intCast(m_u32);
    const h_u32: u32 = cfg.hidden_size;
    const h: i32 = @intCast(h_u32);
    const hc_u32: u32 = @max(cfg.hc_count, 1);
    const vocab: i32 = @intCast(cfg.vocab_size);
    const topk: u32 = cfg.num_experts_per_tok;
    const ta: i32 = @intCast(m_u32 * topk);

    var gdn_hv: u32 = @max(cfg.num_attention_heads * 2, 4);
    var gdn_hk: u32 = @max(gdn_hv / 2, 2);
    var gdn_dk: u32 = @min(cfg.head_dim, 128);
    var gdn_conv_k: u32 = 4;
    var sh_inter: i32 = @intCast(@max(cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size));
    var ple_emb_dim_i32: i32 = h;
    var ple_k_size_u32: u32 = @max(cfg.ple_conv_kernel, 2);
    var has_ple_layer = false;
    for (weights.layers) |lw| {
        sh_inter = linearOutDim(lw.moe.shared_gate);
        switch (lw.attn) {
            .linear => |g| {
                gdn_hv = @intCast(linearOutDim(g.in_proj_a));
                const z_dim: u32 = @intCast(linearOutDim(g.in_proj_z));
                gdn_dk = z_dim / gdn_hv;
                const qkv_dim: u32 = @intCast(linearOutDim(g.in_proj_qkv));
                gdn_hk = (qkv_dim - z_dim) / (2 * gdn_dk);
                gdn_conv_k = if (g.conv1d_w.ndim >= 2) @intCast(g.conv1d_w.shape[1]) else 4;
            },
            .full => {},
        }
        if (lw.ple) |pw| {
            has_ple_layer = true;
            ple_emb_dim_i32 = linearInDim(pw.key_proj);
            ple_k_size_u32 = @intCast(pw.conv_w.shape[1]);
        }
    }

    var qsa_nb: i32 = 16;
    var has_persistent_qsa_pool_q = true;
    var any_ple_cold = false;
    for (slots) |sl| {
        if (sl.qsa_k_pools.len > 0) {
            qsa_nb = @max(qsa_nb, sl.qsa_k_pools[0].shape[0]);
        }
        if (sl.qsa_k_pool_q.len == 0 or sl.qsa_k_pool_s.len == 0 or sl.qsa_k_pool_q_len.len == 0) {
            has_persistent_qsa_pool_q = false;
        }
        if (has_ple_layer and (sl.activePleConvState() == null or !sl.ple_conv_valid)) {
            any_ple_cold = true;
        }
    }

    const ple_n_heads_u32: u32 = if (ple_ngram) |nh| @max(nh.n_heads, 1) else 1;
    const ple_ngram_sz_u32: u32 = if (ple_ngram) |nh| @max(nh.ngram_size, 2) else @max(cfg.ple.ngram_size, 2);
    const use_cached_ple = weights.ple_table == null and cached_ple_disk != null;
    var fast_caps = FastWeightCaps.fromWeights(weights, dev.info.supportsNax());
    fast_caps.ple_host_rows = use_cached_ple;
    const hint4l_thresholds = hint4l_thresholds_opt orelse Hint4lThresholds.fromEnv();

    const step_scratch_plan = buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = active_route,
        .regime = .decode_batch,
        .tokens_in_step = m_u32,
        .qsa_nb = @intCast(@max(qsa_nb, 16)),
        .gdn_hv = gdn_hv,
        .gdn_hk = gdn_hk,
        .gdn_dk = gdn_dk,
        .sh_inter = @intCast(sh_inter),
        .ple_emb_dim = @intCast(ple_emb_dim_i32),
        .ple_k_size = ple_k_size_u32,
        .has_ple = has_ple_layer,
        .ple_n_heads = ple_n_heads_u32,
        .ple_ngram_size = ple_ngram_sz_u32,
        .emit_logits = true,
        .fast_caps = fast_caps,
        .prefill_router = weights.prefill_router,
        .has_persistent_qsa_pool_q = has_persistent_qsa_pool_q,
        .hint4l_thresholds = hint4l_thresholds,
        .gpu_cores = slots[0].planned_gpu_cores orelse dev.info.gpu_core_count,
        .max_decode_batch = m_u32,
        .group_experts_regdirect = group_experts_regdirect,
        .group_q2_head = group_q2_head,
    });
    const sc = try step_scratch_plan.allocTensors(scratch);

    // Stage embeddings for all B rows (skipped when `device_ids_i32_opt != null` since Wave 0 reads
    // `draft_ids_gpu` directly on GPU via `encodeEmbedTakeTile`).
    if (device_ids_i32_opt == null) {
        const v_u: usize = @intCast(vocab);
        switch (weights.embed_tokens) {
            .affine => {
                const dst_toks = sc.embed_tok_u32.?.hostSlice(u32).?;
                for (tokens, 0..) |raw_tok, r| dst_toks[r] = @intCast(raw_tok % v_u);
            },
            .bf16 => |emb_t| {
                if (sc.embed_tok_i32) |tok_i32| {
                    const dst_ids = tok_i32.hostSlice(i32).?;
                    for (tokens, 0..) |raw_tok, r| dst_ids[r] = @intCast(raw_tok % v_u);
                } else {
                    const emb_s = emb_t.hostSlice(u16).?;
                    const ha_s = sc.h_a.hostSlice(u16).?;
                    const h_u: usize = @intCast(h_u32);
                    for (tokens, 0..) |raw_tok, r| {
                        const tid: usize = @intCast(raw_tok % v_u);
                        const src_row = emb_s[tid * h_u .. (tid + 1) * h_u];
                        for (0..hc_u32) |si| {
                            const dst_off = (r * hc_u32 + si) * h_u;
                            @memcpy(ha_s[dst_off .. dst_off + h_u], src_row);
                        }
                    }
                }
            },
        }
    }

    if (sc.ones_lr) |ol| @memset(ol.hostSlice(u16).?, qs.f32ToBf16(1.0));
    if (sc.two_s) |ts| ts.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);
    if (sc.qsa_pos_i32) |qp| qp.hostSlice(i32).?[0] = 0;
    if (sc.moe_id_toks) |mit| {
        for (0..@as(usize, @intCast(ta))) |idx| mit.hostSlice(u32).?[idx] = @intCast(idx);
    }

    var active_ple_bind: ?gpu_step.PleStepBinding = null;
    var device_ple_prev_hist: ?qs.Tensor = null;
    for (slots, batched_meta) |sl, *rm| rm.* = .{ .ple_next_prev_toks = sl.ple_prev_toks };
    const ple_zero_state_hoisted: ?qs.Tensor = if (any_ple_cold) blk_pz: {
        const z = sc.ple_zero_state.?;
        @memset(z.hostSlice(u16).?, 0);
        break :blk_pz z;
    } else null;
    if (cached_ple_disk == null and weights.ple_has_table and weights.ple_table == null) return error.PleRowsMissing;
    if (has_ple_layer and ple_ngram != null and (weights.ple_table != null or cached_ple_disk != null)) {
        const nh = ple_ngram.?;
        const n_heads = nh.n_heads;
        const nsz = nh.ngram_size;
        if (n_heads > 0 and nsz >= 2 and nsz <= ple_hash.MAX_NGRAM_SIZE) {
            const emb_u32: u32 = @intCast(ple_emb_dim_i32);
            const ple_head_dim: u32 = @max(emb_u32 / n_heads, 1);
            const ple_toks = sc.ple_toks.?;
            const ple_params = sc.ple_params.?;
            const ple_out = sc.ple_out.?;
            const ctx_len: usize = @intCast(nsz - 1);
            const ple_fmt: qwen4_model.dispatch.PleRowFormat = @fromBackingInt(@intCast(@backingInt(weights.ple_format)));
            if (device_ids_i32_opt != null) {
                if (weights.ple_table == null) return error.VerifyUnsupported;
                const prev_hist = try scratch.allocTensor(&.{ @intCast(slots.len), @intCast(ctx_len) }, .uint32);
                const ph_s = prev_hist.hostSlice(u32).?;
                for (slots, 0..) |sl, bi| {
                    const base = bi * ctx_len;
                    for (0..ctx_len) |k| {
                        ph_s[base + k] = if (sl.ple_prev_valid) sl.ple_prev_toks[k] else nh.eos;
                    }
                }
                device_ple_prev_hist = prev_hist;
                const row_bytes: u64 = if (weights.ple_row_bytes > 0) weights.ple_row_bytes else @as(u64, ple_head_dim) * 2;
                const ps = ple_params.hostSlice(i64).?;
                fillPleParamsI64(ps, m, nh, ple_head_dim, row_bytes, ple_fmt);
                ps[80] = @intCast(device_uniform_w);
                active_ple_bind = .{
                    .table = weights.ple_table.?,
                    .toks = ple_toks,
                    .params_i64 = ple_params,
                    .out = ple_out,
                    .total_tokens = m_u32,
                    .n_heads = n_heads,
                    .dim = ple_head_dim,
                    .ngram_sz = nsz,
                    .format = ple_fmt,
                    .pregathered_host = false,
                };
            } else {
                const toks_s = ple_toks.hostSlice(u32).?;
                for (slots, 0..) |sl, bi| {
                    var prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32 = @splat(nh.eos);
                    if (sl.ple_prev_valid) {
                        for (0..ctx_len) |k| prev_ctx[k] = sl.ple_prev_toks[k];
                    }
                    const own = tokens[group.first[bi]..][0..group.rows[bi]];
                    for (0..own.len) |ti| {
                        const base_w = (group.first[bi] + ti) * @as(usize, @intCast(nsz));
                        ple_hash.buildLinearWindow(prev_ctx[0..ctx_len], own, ti, toks_s[base_w .. base_w + @as(usize, @intCast(nsz))]);
                    }
                    if (group.checks(bi)) continue;
                    ple_hash.advancePrevCtx(prev_ctx[0..ctx_len], own, batched_meta[bi].ple_next_prev_toks[0..ctx_len]);
                    batched_meta[bi].ple_prev_updated = true;
                }
                if (use_cached_ple) {
                    const ple_out_s = ple_out.hostSlice(u16) orelse return error.InvalidShape;
                    const need_u16: usize = @as(usize, m_u32) * @as(usize, n_heads) * @as(usize, ple_head_dim);
                    if (ple_out_s.len < need_u16) return error.InvalidShape;
                    try cached_ple_disk.?.gatherWindows(
                        nh,
                        toks_s[0 .. @as(usize, m_u32) * @as(usize, nsz)],
                        m_u32,
                        ple_head_dim,
                        ple_out_s[0..need_u16],
                    );
                    active_ple_bind = .{
                        .table = null,
                        .toks = ple_toks,
                        .params_i64 = ple_params,
                        .out = ple_out,
                        .total_tokens = m_u32,
                        .n_heads = n_heads,
                        .dim = ple_head_dim,
                        .ngram_sz = nsz,
                        .format = ple_fmt,
                        .pregathered_host = true,
                    };
                } else {
                    const row_bytes: u64 = if (weights.ple_row_bytes > 0) weights.ple_row_bytes else @as(u64, ple_head_dim) * 2;
                    fillPleParamsI64(ple_params.hostSlice(i64).?, m, nh, ple_head_dim, row_bytes, ple_fmt);
                    active_ple_bind = .{
                        .table = weights.ple_table.?,
                        .toks = ple_toks,
                        .params_i64 = ple_params,
                        .out = ple_out,
                        .total_tokens = m_u32,
                        .n_heads = n_heads,
                        .dim = ple_head_dim,
                        .ngram_sz = nsz,
                        .format = ple_fmt,
                        .pregathered_host = false,
                    };
                }
            }
        }
    }

    if (sc.attn_rope_probe) |probe_t| {
        const dst = probe_t.hostSlice(f32).?;
        for (0..@as(usize, @intCast(m_u32))) |s_i| {
            const row = dst[s_i * 64 .. (s_i + 1) * 64];
            @memset(row[0..32], 1.0);
            @memset(row[32..64], 0.0);
        }
    }
    if (sc.batched_qsa_extra_table) |t| @memset(t.hostSlice(u32).?, 0);
    if (sc.batched_qsa_acc_lens) |t| @memset(t.hostSlice(i32).?, 1);
    if (sc.batched_qsa_path) |t| @memset(t.hostSlice(i32).?, 0);
    if (sc.batched_qsa_vflags) |t| @memset(t.hostSlice(i32).?, 0);
    if (sc.batched_qsa_gids) |t| @memset(t.hostSlice(i32).?, 0);

    const use_plain_qsa_shared = sharesPlainQsaRows(&cfg, active_route, weights, &group, slots) and
        sc.attn_rope_angles != null and
        sc.batched_attn_oq_bhsd != null and
        sc.attn_qkvi != null and
        sc.lin_sc_attn.rot_bf16 != null and
        sc.batched_qsa_k_new != null and
        sc.batched_qsa_v_new != null and
        sc.batched_qsa_score_table != null and
        sc.batched_qsa_extra_table != null and
        sc.batched_qsa_commit_table != null and
        sc.batched_qsa_ancestors != null and
        sc.batched_qsa_acc_lens != null and
        sc.batched_qsa_path != null and
        sc.batched_qsa_vflags != null and
        sc.batched_qsa_gids != null and
        sc.verify_scores_f32 != null and
        sc.verify_qsa_pacc != null and
        sc.verify_qsa_pml != null and
        sc.qsa_ids.shape[1] == @as(i32, @intCast(turbonax_qsa.graphs.SELECT_F32_T512_K512_D11.topk));

    const blk_sz_qsa: u32 = @max(cfg.qsa.compress_ratio, 1);
    if (group.anyChecks()) {
        // A chain has no branches.
        @memset(sc.verify_qsa_ancb.?.hostSlice(u32).?, 0);
        for (slots, 0..) |sl, bi| {
            if (!group.checks(bi)) continue;
            const n = group.rows[bi];
            // The layers of a request have the same tail.
            const tail_len: u32 = if (sl.qsa_k_tail_lens.len > 0) sl.qsa_k_tail_lens[0] else (sl.kv_pos % blk_sz_qsa);
            for (sl.qsa_k_tail_lens) |other| if (other != tail_len) return error.InvalidShape;
            const n_new = (tail_len + n) / blk_sz_qsa;
            if (n_new == 0) continue;
            const t = try groupScoreTables(&sc, &group, bi, n_new, blk_sz_qsa);
            drafter_mtp.fillLinearScoreExtraTables(t.gids.hostSlice(i32).?, t.vflags.hostSlice(i32).?, n, tail_len, n_new, blk_sz_qsa);
        }
    }
    if ((group.anyChecks() or use_plain_qsa_shared) and blk_sz_qsa == 4) {
        // The same tables for `encodeBlockQsaShared` (both check steps and pooled plain `B >= 2` steps).
        for (slots, 0..) |sl, bi| {
            const n = group.rows[bi];
            const first: usize = group.first[bi];
            for (sc.batched_qsa_ancestors.?.hostSlice(u32).?[first..][0..n], 1..) |*seen, r| seen.* = (@as(u32, 1) << @intCast(r)) - 1;
            const n_new = (sl.kv_pos % 4 + n) / 4;
            const at = first * QSA_MAX_NEW_BLOCKS;
            drafter_mtp.fillLinearScoreExtraTables(sc.batched_qsa_gids.?.hostSlice(i32).?[at * 4 ..], sc.batched_qsa_vflags.?.hostSlice(i32).?[at..], n, sl.kv_pos % 4, n_new, 4);
        }
    }

    return .{
        .m_u32 = m_u32,
        .group = group,
        .group_dense = group_dense,
        .group_gdn_quant = group_gdn_quant,
        .use_plain_qsa_shared = use_plain_qsa_shared,
        .device_ids_opt = if (device_ids_i32_opt) |dids| .{
            .ids_i32 = dids,
            .ple_prev_hist = device_ple_prev_hist,
            .uniform_w = device_uniform_w,
        } else null,
        .sc = sc,
        .gdn_hv = gdn_hv,
        .gdn_hk = gdn_hk,
        .gdn_dk = gdn_dk,
        .gdn_conv_k = gdn_conv_k,
        .sh_inter = sh_inter,
        .ple_k_size_u32 = ple_k_size_u32,
        .qsa_nb = qsa_nb,
        .active_ple_bind = active_ple_bind,
        .ple_zero_state_hoisted = ple_zero_state_hoisted,
        .batched_meta = batched_meta,
        .lists = lists,
        .hint4l_thresholds = hint4l_thresholds,
        .group_experts_regdirect = group_experts_regdirect,
        .group_q2_head = group_q2_head,
    };
}

/// The tables of the blocks that the drafts of request `bi` complete, for `encodeScoreDecodeExtra`.
fn groupScoreTables(sc: *const StepScratchTensors, group: *const GroupRows, bi: usize, n_new: u32, blk_sz: u32) DataflowError!struct { gids: qs.Tensor, vflags: qs.Tensor } {
    if (n_new > 8) return error.VerifyUnsupported;
    const n = group.rows[bi];
    const at: usize = @as(usize, 8) * group.first[bi] * @sizeOf(i32);
    return .{
        .gids = try viewAs(try sc.verify_qsa_gids.?.advanceBytes(at * blk_sz), &.{@intCast(n_new * n * blk_sz)}, .int32),
        .vflags = try viewAs(try sc.verify_qsa_vflags.?.advanceBytes(at), &.{@intCast(n_new * n)}, .int32),
    };
}

/// Keeps the conv input of a checked chain, from which its commit takes the next PLE state.
fn encodeGroupPleCapture(bctx: *const BlockEncodeCtx, prep_b: *const PreparedBatchedDecodeStep, slots: []const *SlotDataflowState, gvn: qs.Tensor) DataflowError!void {
    for (slots, 0..) |sl, bi| {
        if (!prep_b.group.checks(bi)) continue;
        const cat = sl.verify_capture.?.ple_conv_cat orelse return error.VerifyUnsupported;
        const prev = sl.activePleConvState() orelse return error.InvalidShape;
        const n: i32 = @intCast(prep_b.group.rows[bi]);
        const state_len: i32 = prev.shape[1];
        const src = try resolveColdPlePrev2d(prep_b.ple_zero_state_hoisted, try viewAs(prev, &.{ state_len, bctx.kh }, .bfloat16), sl.ple_conv_valid, @intCast(state_len), bctx.kh);
        const row_bytes: usize = @as(usize, @intCast(bctx.kh)) * @sizeOf(u16);
        const own = try viewAs(try gvn.advanceBytes(prep_b.group.first[bi] * row_bytes), &.{ n, bctx.kh }, .bfloat16);
        try qs_ops.ops.concatAxis2(bctx.dev, bctx.pcache.raw, bctx.enc, src, own, try viewAs(cat, &.{ state_len + n, bctx.kh }, .bfloat16), 1, @intCast(state_len), @intCast(n), @intCast(bctx.kh));
    }
}

fn encodeBlockPleBatched(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    prep_b: *const PreparedBatchedDecodeStep,
    slots: []const *SlotDataflowState,
    pw: model_weights.PleLayerTensors,
) DataflowError!void {
    const p = prep_b.active_ple_bind orelse return;
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const weights = bctx.weights;
    const cfg = bctx.cfg;
    const profile = bctx.profile;
    const telemetry = bctx.telemetry;
    const sc = bctx.sc;
    const m_u32 = bctx.m_u32;
    const m = bctx.m;
    const h_u32 = bctx.h_u32;
    const h = bctx.h;
    const hc = bctx.hc;
    const kh = bctx.kh;
    const br_out = sc.br_out;
    const ple_dilation = bctx.ple_dilation_hoisted;
    const ple_tmp_a = sc.ple_tmp_a.?;
    const ple_tmp_b = sc.ple_tmp_b.?;
    const ple_tmp_c = sc.ple_tmp_c.?;
    const ple_gate_sum = sc.ple_gate_sum.?;
    const ple_g_sig = sc.ple_g_sig.?;

    if (!p.pregathered_host and !bctx.ple_gather_hoisted) {
        if (prep_b.device_ids_opt) |dev_in| {
            const prev_hist = dev_in.ple_prev_hist orelse return error.InvalidShape;
            _ = try qwen4_model.dispatch.encodePleGatherDevice(dev, pcache.raw, enc, .{
                .table = p.table.?,
                .ids_2d = try viewAs(dev_in.ids_i32, &.{ @intCast(slots.len), @intCast(dev_in.uniform_w) }, .int32),
                .prev_hist = prev_hist,
                .params_i64 = p.params_i64,
                .out = p.out,
            }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .w_len = dev_in.uniform_w, .format = p.format });
        } else {
            _ = try qwen4_model.dispatch.encodePleGatherHost(dev, pcache.raw, enc, .{
                .table = p.table.?,
                .toks = p.toks,
                .params_i64 = p.params_i64,
                .out = p.out,
            }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .format = p.format });
        }
        enc.memoryBarrierBuffers();
    }
    telemetry.record(.ple_gather);

    const emb_cols: i32 = @intCast(p.out.elemCount() / m_u32);
    var ple_emb = try viewAs(p.out, &.{ m, emb_cols }, .bfloat16);
    if (weights.ple_scale) |scale| {
        const scaled = try viewAs(sc.ple_scaled.?, &.{ m, emb_cols }, .bfloat16);
        try qs_ops.ops.elemwiseBroadcast(dev, pcache.raw, enc, ple_emb, scale, scaled, .mul);
        enc.memoryBarrierBuffers();
        ple_emb = scaled;
    }

    if (st.deferred_write) {
        try encodeBlockHcWrite(bctx, st.h_cur, br_out, st.inj_cur, st.h_nxt, ple_tmp_a);
        std.mem.swap(qs.Tensor, &st.h_cur, &st.h_nxt);
        st.deferred_write = false;
    }

    var lin_sc_ple = sc.lin_sc_ple;
    lin_sc_ple.trunk_i8 = sc.trunk_i8.ple;
    var ple_emb_cache: linear_dispatch.ActCache = .{};
    const has_joined_kv = pw.joined_kv != null and sc.ple_kv != null;
    const can_ple_joined = has_joined_kv and
        m_u32 >= turbonax_hc.ple.JOINED_MIN_M and m_u32 <= turbonax_hc.ple.JOINED_MAX_M;
    const row_kh_bytes: usize = @as(usize, @intCast(kh)) * @sizeOf(u16);

    if (can_ple_joined) {
        const pkv = sc.ple_kv.?;
        try linear_dispatch.encodeLinear(dev, pcache, enc, ple_emb, pw.joined_kv.?, pkv, &ple_emb_cache, lin_sc_ple);
        enc.memoryBarrierBuffers();
        _ = try turbonax_hc.encodePleGateNormJoined(dev, pcache.raw, enc, .{
            .j_out = pkv,
            .stream_in = st.h_cur,
            .norm_key = pw.norm_key,
            .norm_query = pw.norm_query,
            .norm_conv = pw.norm_conv,
            .gv = ple_tmp_a,
            .gvn = ple_tmp_c,
            .eps = cfg.rms_norm_eps,
        });
        enc.memoryBarrierBuffers();
        // Per-slot concurrent dilated conv (ZERO inter-slot barriers!).
        for (slots, 0..) |sl, bi| {
            const active_pcs = sl.activePleConvState() orelse return error.InvalidShape;
            const next_pcs = sl.nextPleConvState();
            const has_prev = sl.ple_conv_valid;
            const checks = prep_b.group.checks(bi);
            const can_pp = (has_prev or checks) and next_pcs != null;
            // A check must not write the live state. What it writes to the other one is never read.
            if (checks and !can_pp) return error.VerifyUnsupported;
            const dst_pcs = if (can_pp) next_pcs.? else active_pcs;
            const n: i32 = @intCast(prep_b.group.rows[bi]);
            const off = prep_b.group.first[bi] * row_kh_bytes;
            const gvn_bi = try viewAs(try ple_tmp_c.advanceBytes(off), &.{ n, hc, h }, .bfloat16);
            const gv_bi = try viewAs(try ple_tmp_a.advanceBytes(off), &.{ n, hc, h }, .bfloat16);
            const h_cur_bi = try viewAs(try st.h_cur.advanceBytes(off), &.{ n, hc, h }, .bfloat16);
            const h_nxt_bi = try viewAs(try st.h_nxt.advanceBytes(off), &.{ n, hc, h }, .bfloat16);
            _ = try turbonax_hc.encodePleDilatedConvAdd(dev, pcache.raw, enc, .{
                .prev_state = if (has_prev) active_pcs else null,
                .gvn = gvn_bi,
                .gv = gv_bi,
                .stream_in = h_cur_bi,
                .conv_w = pw.conv_w,
                .out = h_nxt_bi,
                .new_state = dst_pcs,
            });
            if (checks) continue;
            prep_b.batched_meta[bi].ple_conv_updated = true;
            prep_b.batched_meta[bi].ple_conv_wrote_alt = can_pp;
        }
        try encodeGroupPleCapture(bctx, prep_b, slots, ple_tmp_c);
    } else {
        // Every HINT pack has the joined matrix.
        if (prep_b.group.anyChecks()) return error.VerifyUnsupported;
        const ple_key_raw_2d = try viewAs(ple_tmp_a, &.{ m, kh }, .bfloat16);
        if (profile.ple_kind == .oq4e_affine_q8 and m_u32 >= 1 and m_u32 <= 16 and
            ple_emb.shape[1] >= 256 and @mod(ple_emb.shape[1], 256) == 0 and
            model_weights.isAffineQ8G64(pw.key_proj) and
            model_weights.isAffineQ8G64(pw.value_proj))
        {
            _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
                .x_in = ple_emb,
                .w_q = pw.key_proj.affine.w_q,
                .scales = pw.key_proj.affine.scales,
                .biases = pw.key_proj.affine.biases,
                .y_out = ple_key_raw_2d,
            });
            _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
                .x_in = ple_emb,
                .w_q = pw.value_proj.affine.w_q,
                .scales = pw.value_proj.affine.scales,
                .biases = pw.value_proj.affine.biases,
                .y_out = br_out,
            });
            enc.memoryBarrierBuffers();
        } else {
            try linear_dispatch.encodeLinear(dev, pcache, enc, ple_emb, pw.key_proj, ple_key_raw_2d, &ple_emb_cache, lin_sc_ple);
            try linear_dispatch.encodeLinear(dev, pcache, enc, ple_emb, pw.value_proj, br_out, &ple_emb_cache, lin_sc_ple);
            enc.memoryBarrierBuffers();
        }
        try encodeHcGroupNorm(dev, pcache.raw, enc, ple_tmp_a, pw.norm_key, cfg.rms_norm_eps, ple_tmp_b, ple_tmp_c);
        try encodeHcGroupNorm(dev, pcache.raw, enc, st.h_cur, pw.norm_query, cfg.rms_norm_eps, ple_tmp_b, ple_tmp_a);
        try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, ple_tmp_c, ple_tmp_a, ple_tmp_b, .mul);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.reduceAxis(dev, pcache.raw, enc, ple_tmp_b, ple_gate_sum, 2, .sum, .mlx);
        enc.memoryBarrierBuffers();
        const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(h_u32)));
        _ = try qwen4_model.dispatch.encodePleGateSig(dev, pcache.raw, enc, .{
            .gate_sum = ple_gate_sum,
            .g_sig_out = ple_g_sig,
            .inv_sqrt_h = inv_sqrt_h,
        });
        enc.memoryBarrierBuffers();
        const g_sig_3d = try viewAs(ple_g_sig, &.{ m, hc, 1 }, .bfloat16);
        const val_3d = try viewAs(br_out, &.{ m, 1, h }, .bfloat16);
        try qs_ops.ops.elemwiseBroadcast(dev, pcache.raw, enc, g_sig_3d, val_3d, ple_tmp_a, .mul);
        enc.memoryBarrierBuffers();
        try encodeHcGroupNorm(dev, pcache.raw, enc, ple_tmp_a, pw.norm_conv, cfg.rms_norm_eps, ple_tmp_b, ple_tmp_c);
        // Per-slot concurrent 1-row dilated conv (ZERO inter-slot barriers!).
        for (slots, 0..) |sl, bi| {
            const active_pcs = sl.activePleConvState() orelse return error.InvalidShape;
            const next_pcs = sl.nextPleConvState();
            const has_prev = sl.ple_conv_valid;
            const can_pp = has_prev and next_pcs != null;
            const prev_in = if (has_prev) active_pcs else prep_b.ple_zero_state_hoisted.?;
            const dst_pcs = if (can_pp) next_pcs.? else active_pcs;
            const gvn_bi = try viewAs(try ple_tmp_c.advanceBytes(bi * row_kh_bytes), &.{ 1, 1, kh }, .bfloat16);
            const gv_bi = try viewAs(try ple_tmp_a.advanceBytes(bi * row_kh_bytes), &.{ 1, 1, kh }, .bfloat16);
            const h_cur_bi = try viewAs(try st.h_cur.advanceBytes(bi * row_kh_bytes), &.{ 1, 1, kh }, .bfloat16);
            const h_nxt_bi = try viewAs(try st.h_nxt.advanceBytes(bi * row_kh_bytes), &.{ 1, 1, kh }, .bfloat16);
            _ = try turbonax_hc.encodePleConv(dev, pcache.raw, enc, .{
                .gvn_in = gvn_bi,
                .prev_state = prev_in,
                .conv_w = pw.conv_w,
                .gv_in = gv_bi,
                .stream_in = h_cur_bi,
                .out = h_nxt_bi,
                .next_state = dst_pcs,
                .dilation = ple_dilation,
                .has_prev = has_prev,
            });
            prep_b.batched_meta[bi].ple_conv_updated = true;
            prep_b.batched_meta[bi].ple_conv_wrote_alt = can_pp;
        }
    }
    enc.memoryBarrierBuffers();
    std.mem.swap(qs.Tensor, &st.h_cur, &st.h_nxt);
}

/// `encodeBlockGdnBatched` for a step whose requests are all in the GDN rounds: one launch for each pool, side and bank. Rows
/// without drafts are checks with one row.
fn encodeBlockGdnRounds(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    prep_b: *const PreparedBatchedDecodeStep,
    slots: []const *SlotDataflowState,
    meta: *BatchedDecodeMeta,
    g: *const model_weights.GdnTensorBlock,
) DataflowError!void {
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const weights = bctx.weights;
    const sc = bctx.sc;
    const m = bctx.m;
    if (!layerSupportsVerifyGdn(bctx.active_route, bctx.cfg, weights, g)) return error.VerifyUnsupported;
    const qkvz = sc.gdn_qkvz.?;
    const use_gdn_quant = prep_b.group_gdn_quant and canUseGroupOutProjI8(dev, bctx.m_u32, g.out_proj, prep_b.group_dense, sc.lin_sc_gdn);
    const x_rot = if (!use_gdn_quant)
        try viewAs(sc.lin_sc_gdn.rot_bf16 orelse return error.MissingActScratch, &.{ m, 4096 }, .bfloat16)
    else
        undefined;
    const xq = if (use_gdn_quant)
        try viewAs(sc.lin_sc_gdn.quant_i8.?, &.{ m, 4096 }, .int8)
    else
        undefined;
    const xs = if (use_gdn_quant)
        try viewAs(sc.lin_sc_gdn.quant_s.?, &.{ 16, m }, .float32)
    else
        undefined;

    var attn_cache: linear_dispatch.ActCache = .{};
    try linear_dispatch.encodeLinear(dev, pcache, enc, sc.mixed, g.in_proj_qkvz.?, qkvz, &attn_cache, sc.lin_sc_h);
    enc.memoryBarrierBuffers();
    var table_row = st.gdn_idx * slots.len;
    for (0..slots.len) |i| {
        const launch = try GdnLaunch.startingAt(slots, i, st.gdn_idx, &prep_b.group, prep_b.lists.gdn_requests) orelse continue;
        const rounds = &launch.round.rounds;
        const last = try rounds.layer(launch.round.bank, st.gdn_idx);
        const now = try rounds.layer(launch.round.bank ^ 1, st.gdn_idx);
        const req_tbl = try rowsAs(sc.batched_gdn_table.?, @intCast(table_row), &.{ @intCast(launch.requests.len), 4 }, .uint32);
        if (use_gdn_quant) {
            try fc_dispatch.encodeGdnLazyVerifyPoolQuant(dev, pcache, enc, .{
                .qkv = qkvz,
                .x_in = sc.mixed,
                .w_ab = g.in_proj_ab_t.?.raw,
                .state_in = launch.state,
                .prev_pk = last.pk,
                .prev_pv = last.pv,
                .prev_pg = last.pg,
                .prev_conv_in = last.conv_in,
                .prev_acc = rounds.acc,
                .prev_path = rounds.path,
                .conv_w = g.conv1d_w,
                .a_log = g.a_log_bf16.?,
                .dt_bias = g.dt_bias,
                .q_scale = weights.gdn_q_scale_bf16.?,
                .k_scale = weights.gdn_k_scale_bf16.?,
                .z_buf = qkvz,
                .norm_w = g.norm_w,
                .req_table = req_tbl,
                .state_out = launch.state,
                .cur_pk = now.pk,
                .cur_pv = now.pv,
                .cur_pg = now.pg,
                .cur_conv_in = now.conv_in,
                .xq = xq,
                .xs = xs,
                .requests = launch.requests,
                .eps = bctx.cfg.rms_norm_eps,
                .linear_prev_path = true,
                .verify_shape = .linear,
            });
            meta.gdn_round_quant_launches += 1;
        } else {
            try fc_dispatch.encodeGdnLazyVerifyPoolRot(dev, pcache, enc, .{
                .qkv = qkvz,
                .x_in = sc.mixed,
                .w_ab = g.in_proj_ab_t.?.raw,
                .state_in = launch.state,
                .prev_pk = last.pk,
                .prev_pv = last.pv,
                .prev_pg = last.pg,
                .prev_conv_in = last.conv_in,
                .prev_acc = rounds.acc,
                .prev_path = rounds.path,
                .conv_w = g.conv1d_w,
                .a_log = g.a_log_bf16.?,
                .dt_bias = g.dt_bias,
                .q_scale = weights.gdn_q_scale_bf16.?,
                .k_scale = weights.gdn_k_scale_bf16.?,
                .z_buf = qkvz,
                .norm_w = g.norm_w,
                .req_table = req_tbl,
                .state_out = launch.state,
                .cur_pk = now.pk,
                .cur_pv = now.pv,
                .cur_pg = now.pg,
                .cur_conv_in = now.conv_in,
                .x_rot = x_rot,
                .requests = launch.requests,
                .eps = bctx.cfg.rms_norm_eps,
                .linear_prev_path = true,
                .verify_shape = .linear,
            });
        }
        table_row += launch.requests.len;
        meta.gdn_round_launches += 1;
    }
    bctx.telemetry.record(.gdn_step);
    enc.memoryBarrierBuffers();
    if (use_gdn_quant) {
        try encodeGroupOutProjI8(dev, pcache, enc, xq, xs, g.out_proj, sc.br_out);
    } else {
        try encodeGroupOutProj(dev, pcache, enc, x_rot, g.out_proj, sc.br_out, prep_b.group_dense);
    }
    enc.memoryBarrierBuffers();
    st.gdn_idx += 1;
}

fn encodeBlockGdnBatched(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    prep_b: *const PreparedBatchedDecodeStep,
    slots: []const *SlotDataflowState,
    meta: *BatchedDecodeMeta,
    g_ptr: *const model_weights.GdnTensorBlock,
) DataflowError!void {
    const group = &prep_b.group;
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const weights = bctx.weights;
    const cfg = bctx.cfg;
    const profile = bctx.profile;
    const telemetry = bctx.telemetry;
    const sc = bctx.sc;
    const mixed = sc.mixed;
    const br_out = sc.br_out;
    const m = bctx.m;
    const gdn_hv = bctx.gdn_hv;
    const gdn_dk = bctx.gdn_dk;
    const gdn_idx = st.gdn_idx;
    const g = g_ptr.*;

    if (profile.gdn_kind == .hint8_bf16_state and
        sc.gdn_qkvz != null and
        g.in_proj_ab_t != null and g.in_proj_qkvz != null and
        g.a_log_bf16 != null and
        weights.gdn_q_scale_bf16 != null and weights.gdn_k_scale_bf16 != null and
        isHintTrunkLinear(g.out_proj))
    {
        // Shared input projections ONCE at M = B (chunked <= 12 via `force_hint8_gemv_chunked`).
        var attn_cache: linear_dispatch.ActCache = .{};
        const x_rot = sc.lin_sc_h.rot_bf16.?;
        const a_out = try viewAs(sc.gdn_a.?, &.{ 1, m, @intCast(gdn_hv) }, .bfloat16);
        const b_out = try viewAs(sc.gdn_b.?, &.{ 1, m, @intCast(gdn_hv) }, .bfloat16);
        _ = try turbonax_gdn.encodeRotAndAbParity(dev, pcache.raw, enc, .{
            .x = mixed,
            .w_ab = g.in_proj_ab_t.?.raw,
            .x_rot = x_rot,
            .a_out = a_out,
            .b_out = b_out,
        });
        attn_cache.x_rot_bf16 = x_rot;
        if (dev.info.supportsNax() and
            prep_b.group_dense == .int8 and
            prep_b.group_dense.inOneLaunch(bctx.m_u32) and
            sc.lin_sc_h.quant_i8 != null and
            sc.lin_sc_h.quant_s != null)
        {
            const xq_g = sc.lin_sc_h.quant_i8.?;
            const xs_g = sc.lin_sc_h.quant_s.?;
            _ = try fc_dispatch.encodeQuantB256(dev, pcache, enc, .{
                .x = mixed,
                .q = xq_g,
                .s = xs_g,
                .variant = .auto,
            });
            attn_cache.x_q = xq_g;
            attn_cache.x_s = xs_g;
        }
        enc.memoryBarrierBuffers();
        try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, g.in_proj_qkvz.?, sc.gdn_qkvz.?, &attn_cache, sc.lin_sc_h);
        enc.memoryBarrierBuffers();

        // Pooled plain GDN decode (`turbonax#375`): group plain slots sharing a `(PoolBlock, bank)`
        // into ONE launch/layer (`encodeDecode1DispPoolRotFc` 0-ULP vs solo, or fused INT8
        // `encodeDecode1DispPoolQuantFc` -> single-launch W8A8 `out_proj` when every slot is a
        // pooled plain decode under `GROUP_DENSE=2`). Remaining solo slots run concurrently below.
        const y_rot = sc.lin_sc_gdn.rot_bf16.?;
        var pooled_done: [step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS]bool = @splat(false);
        const can_pool_gdn = slots.len >= 2 and
            slots.len <= step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS and
            gdn_hv == turbonax_gdn.pool_dispatch.SUPPORTED_HV and
            gdn_dk == turbonax_gdn.pool_dispatch.SUPPORTED_DK and
            sc.batched_gdn_table != null and
            (gdn_idx + 1) * @as(usize, bctx.m_u32) <= @as(usize, @intCast(sc.batched_gdn_table.?.shape[0]));
        const all_plain_bf16: bool = blk: {
            if (!can_pool_gdn) break :blk false;
            for (slots, 0..) |sl, bi| {
                if (group.checks(bi) or group.rows[bi] != 1) break :blk false;
                if (sl.gdn_pool) |gp| {
                    if (gdn_idx >= gp.state_pools.len or gdn_idx >= gp.conv_pools.len or
                        gdn_idx >= gp.state_alt_pools.len or gdn_idx >= gp.conv_alt_pools.len) break :blk false;
                    const st_p = gp.state_pools[gdn_idx];
                    if (st_p.dtype != .bfloat16 or st_p.shape[0] > @as(i32, @intCast(turbonax_gdn.pool_dispatch.MAX_REQUESTS))) break :blk false;
                } else {
                    if (sl.gdn_states_alt == null or sl.gdn_conv_states_alt == null) break :blk false;
                    if (sl.gdn_states[gdn_idx].raw.dtype != .bfloat16 or sl.gdn_states_alt.?[gdn_idx].raw.dtype != .bfloat16) break :blk false;
                }
            }
            break :blk true;
        };
        const use_gdn_pool_quant = prep_b.group_gdn_quant and all_plain_bf16 and canUseGroupOutProjI8(dev, bctx.m_u32, g.out_proj, prep_b.group_dense, sc.lin_sc_gdn);
        const yq_gdn = if (use_gdn_pool_quant) try viewAs(sc.lin_sc_gdn.quant_i8.?, &.{ m, 4096 }, .int8) else undefined;
        const ys_gdn = if (use_gdn_pool_quant) try viewAs(sc.lin_sc_gdn.quant_s.?, &.{ 16, m }, .float32) else undefined;
        if (can_pool_gdn) {
            const qkvz_2d = try viewAs(sc.gdn_qkvz.?, &.{ m, 12288 }, .bfloat16);
            const a_2d = try viewAs(sc.gdn_a.?, &.{ m, @intCast(gdn_hv) }, .bfloat16);
            const b_2d = try viewAs(sc.gdn_b.?, &.{ m, @intCast(gdn_hv) }, .bfloat16);
            const y_rot_2d = try viewAs(y_rot, &.{ m, @intCast(gdn_hv * gdn_dk) }, .bfloat16);
            const min_grp: usize = if (use_gdn_pool_quant) 1 else 2;
            var table_row: usize = gdn_idx * @as(usize, bctx.m_u32);
            for (slots, 0..) |sl, bi| {
                if (pooled_done[bi] or group.checks(bi) or group.rows[bi] != 1) continue;
                const b_idx = sl.gdnBufIdx(gdn_idx);
                if (sl.gdn_pool == null) {
                    if (!use_gdn_pool_quant) continue;
                    // Block-0 slot (`gdn_pool == null`) is a valid `P = 1, place = 0` pool view:
                    // dispatch `encodeGdnDecode1DispPoolQuant` concurrently in the same wave so
                    // 100% of rows populate `(yq_gdn, ys_gdn)` with zero extra barrier.
                    const gdn_st_in = try viewAs(
                        if (b_idx == 1) sl.gdn_states_alt.?[gdn_idx].raw else sl.gdn_states[gdn_idx].raw,
                        &.{ 1, @intCast(gdn_hv), @intCast(gdn_dk), @intCast(gdn_dk) },
                        .bfloat16,
                    );
                    const gdn_conv_in = try viewAs(
                        if (b_idx == 1) sl.gdn_conv_states_alt.?[gdn_idx] else sl.gdn_conv_states[gdn_idx],
                        &.{ 1, 3, 8192 },
                        .bfloat16,
                    );
                    const gdn_st_out = try viewAs(
                        if (b_idx == 0) sl.gdn_states_alt.?[gdn_idx].raw else sl.gdn_states[gdn_idx].raw,
                        &.{ 1, @intCast(gdn_hv), @intCast(gdn_dk), @intCast(gdn_dk) },
                        .bfloat16,
                    );
                    const gdn_conv_out = try viewAs(
                        if (b_idx == 0) sl.gdn_conv_states_alt.?[gdn_idx] else sl.gdn_conv_states[gdn_idx],
                        &.{ 1, 3, 8192 },
                        .bfloat16,
                    );
                    prep_b.lists.gdn_requests[0] = .{
                        .place = 0,
                        .row0 = group.first[bi],
                        .rows = 1,
                        .pos = sl.kv_pos,
                    };
                    const req_tbl = try rowsAs(sc.batched_gdn_table.?, @intCast(table_row), &.{ 1, 4 }, .uint32);
                    try fc_dispatch.encodeGdnDecode1DispPoolQuant(dev, pcache, enc, .{
                        .qkv = qkvz_2d,
                        .a_in = a_2d,
                        .b_in = b_2d,
                        .conv_state = gdn_conv_in,
                        .state_in = gdn_st_in,
                        .conv_w = g.conv1d_w,
                        .a_log = g.a_log_bf16.?,
                        .dt_bias = g.dt_bias,
                        .q_scale = weights.gdn_q_scale_bf16.?,
                        .k_scale = weights.gdn_k_scale_bf16.?,
                        .z_buf = qkvz_2d,
                        .norm_w = g.norm_w,
                        .req_table = req_tbl,
                        .xq = yq_gdn,
                        .xs = ys_gdn,
                        .conv_out = gdn_conv_out,
                        .state_out = gdn_st_out,
                        .requests = prep_b.lists.gdn_requests[0..1],
                        .a_off = 0,
                        .b_off = 0,
                        .z_off = 8192,
                        .eps = cfg.rms_norm_eps,
                    });
                    pooled_done[bi] = true;
                    prep_b.batched_meta[bi].gdn_wrote_alt[gdn_idx] = true;
                    table_row += 1;
                    meta.gdn_decode_pool_launches += 1;
                    meta.gdn_decode_pool_quant_launches += 1;
                    continue;
                }
                const gp = sl.gdn_pool.?;
                if (gdn_idx >= gp.state_pools.len or gdn_idx >= gp.conv_pools.len or
                    gdn_idx >= gp.state_alt_pools.len or gdn_idx >= gp.conv_alt_pools.len) continue;
                const st_p = gp.state_pools[gdn_idx];
                if (st_p.dtype != .bfloat16 or st_p.shape[0] > @as(i32, @intCast(turbonax_gdn.pool_dispatch.MAX_REQUESTS))) continue;
                var n_grp: usize = 0;
                for (slots[bi..], bi..) |other, oi| {
                    if (pooled_done[oi] or group.checks(oi) or group.rows[oi] != 1) continue;
                    const ogp = other.gdn_pool orelse continue;
                    if (ogp.block_id != gp.block_id or other.gdnBufIdx(gdn_idx) != b_idx) continue;
                    prep_b.lists.gdn_requests[n_grp] = .{
                        .place = ogp.place,
                        .row0 = group.first[oi],
                        .rows = 1,
                        .pos = other.kv_pos,
                    };
                    n_grp += 1;
                }
                if (n_grp < min_grp) continue;
                for (slots[bi..], bi..) |other, oi| {
                    if (pooled_done[oi] or group.checks(oi) or group.rows[oi] != 1) continue;
                    const ogp = other.gdn_pool orelse continue;
                    if (ogp.block_id != gp.block_id or other.gdnBufIdx(gdn_idx) != b_idx) continue;
                    pooled_done[oi] = true;
                    prep_b.batched_meta[oi].gdn_wrote_alt[gdn_idx] = true;
                }
                const st_in = if (b_idx == 1) gp.state_alt_pools[gdn_idx] else gp.state_pools[gdn_idx];
                const conv_in = if (b_idx == 1) gp.conv_alt_pools[gdn_idx] else gp.conv_pools[gdn_idx];
                const st_out = if (b_idx == 0) gp.state_alt_pools[gdn_idx] else gp.state_pools[gdn_idx];
                const conv_out = if (b_idx == 0) gp.conv_alt_pools[gdn_idx] else gp.conv_pools[gdn_idx];
                const reqs = prep_b.lists.gdn_requests[0..n_grp];
                const req_tbl = try rowsAs(sc.batched_gdn_table.?, @intCast(table_row), &.{ @intCast(n_grp), 4 }, .uint32);
                if (use_gdn_pool_quant) {
                    try fc_dispatch.encodeGdnDecode1DispPoolQuant(dev, pcache, enc, .{
                        .qkv = qkvz_2d,
                        .a_in = a_2d,
                        .b_in = b_2d,
                        .conv_state = conv_in,
                        .state_in = st_in,
                        .conv_w = g.conv1d_w,
                        .a_log = g.a_log_bf16.?,
                        .dt_bias = g.dt_bias,
                        .q_scale = weights.gdn_q_scale_bf16.?,
                        .k_scale = weights.gdn_k_scale_bf16.?,
                        .z_buf = qkvz_2d,
                        .norm_w = g.norm_w,
                        .req_table = req_tbl,
                        .xq = yq_gdn,
                        .xs = ys_gdn,
                        .conv_out = conv_out,
                        .state_out = st_out,
                        .requests = reqs,
                        .a_off = 0,
                        .b_off = 0,
                        .z_off = 8192,
                        .eps = cfg.rms_norm_eps,
                    });
                    meta.gdn_decode_pool_quant_launches += 1;
                } else {
                    try fc_dispatch.encodeGdnDecode1DispPoolRot(dev, pcache, enc, .{
                        .qkv = qkvz_2d,
                        .a_in = a_2d,
                        .b_in = b_2d,
                        .conv_state = conv_in,
                        .state_in = st_in,
                        .conv_w = g.conv1d_w,
                        .a_log = g.a_log_bf16.?,
                        .dt_bias = g.dt_bias,
                        .q_scale = weights.gdn_q_scale_bf16.?,
                        .k_scale = weights.gdn_k_scale_bf16.?,
                        .z_buf = qkvz_2d,
                        .norm_w = g.norm_w,
                        .req_table = req_tbl,
                        .x_rot = y_rot_2d,
                        .conv_out = conv_out,
                        .state_out = st_out,
                        .requests = reqs,
                        .a_off = 0,
                        .b_off = 0,
                        .z_off = 8192,
                        .eps = cfg.rms_norm_eps,
                    });
                }
                table_row += n_grp;
                meta.gdn_decode_pool_launches += 1;
            }
        }

        // Per-slot concurrent 1-row GDN decode steps for remaining slots (ZERO inter-slot barriers!).
        const qkvz_row_bytes: usize = 12288 * @sizeOf(u16);
        const ab_row_bytes: usize = @as(usize, gdn_hv) * @sizeOf(u16);
        const y_row_bytes: usize = @as(usize, gdn_hv) * @as(usize, gdn_dk) * @sizeOf(u16);
        for (slots, 0..) |sl, bi| {
            if (bi < pooled_done.len and pooled_done[bi]) continue;
            const b_idx = sl.gdnBufIdx(gdn_idx);
            const gdn_st_in = if (b_idx == 1 and sl.gdn_states_alt != null) sl.gdn_states_alt.?[gdn_idx].raw else sl.gdn_states[gdn_idx].raw;
            const gdn_conv_in = if (b_idx == 1 and sl.gdn_conv_states_alt != null) sl.gdn_conv_states_alt.?[gdn_idx] else sl.gdn_conv_states[gdn_idx];
            const gdn_st_alt = if (sl.gdn_states_alt) |alt| (if (b_idx == 0) alt[gdn_idx].raw else sl.gdn_states[gdn_idx].raw) else return error.InvalidShape;
            const gdn_conv_alt = if (sl.gdn_conv_states_alt) |alt| (if (b_idx == 0) alt[gdn_idx] else sl.gdn_conv_states[gdn_idx]) else return error.InvalidShape;
            const row: usize = group.first[bi];
            if (group.checks(bi)) {
                // The state after the last draft goes into the other buffers: if all drafts are accepted, the commit
                // only has to switch to them.
                if (!layerSupportsVerifyGdn(bctx.active_route, cfg, weights, &g) or !turbonax_gdn.gdn_unified.isServedVerifyTl(group.rows[bi])) return error.VerifyUnsupported;
                const vc = &sl.verify_capture.?;
                const n: i32 = @intCast(group.rows[bi]);
                try encodeGdnLinearRows(bctx, &g, @intCast(row), n, .{
                    .conv_in = gdn_conv_in,
                    .state_in = gdn_st_in,
                    .conv_out = gdn_conv_alt,
                    .state_out = gdn_st_alt,
                    .pk = try viewAs(vc.gdn_pk[gdn_idx], &.{ n, 16, 128 }, .float32),
                    .pv = try viewAs(vc.gdn_pv[gdn_idx], &.{ n, 32, 128 }, .float32),
                    .pg = try viewAs(vc.gdn_pg[gdn_idx], &.{ n, 32, 2 }, .float32),
                    .conv_replay = try viewAs(vc.gdn_conv_in[gdn_idx], &.{ 3 + n, 8192 }, .bfloat16),
                });
                continue;
            }
            const qkvz_bi = try viewAs(try sc.gdn_qkvz.?.advanceBytes(row * qkvz_row_bytes), &.{ 1, 12288 }, .bfloat16);
            const a_bi = try viewAs(try sc.gdn_a.?.advanceBytes(row * ab_row_bytes), &.{ 1, @intCast(gdn_hv) }, .bfloat16);
            const b_bi = try viewAs(try sc.gdn_b.?.advanceBytes(row * ab_row_bytes), &.{ 1, @intCast(gdn_hv) }, .bfloat16);
            const y_bi = try viewAs(try sc.gdn_y.advanceBytes(row * y_row_bytes), &.{ 1, 1, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
            const y_rot_bi = try viewAs(try y_rot.advanceBytes(row * y_row_bytes), &.{ 1, @intCast(gdn_hv * gdn_dk) }, .bfloat16);
            _ = try fc_dispatch.encodeGdnDecodeStep(dev, pcache, enc, .{
                .step = .{
                    .qkv = qkvz_bi,
                    .a_in = a_bi,
                    .b_in = b_bi,
                    .conv_state = gdn_conv_in,
                    .state_in = gdn_st_in,
                    .conv_w = g.conv1d_w,
                    .a_log = g.a_log_bf16.?,
                    .dt_bias = g.dt_bias,
                    .q_scale = weights.gdn_q_scale_bf16.?,
                    .k_scale = weights.gdn_k_scale_bf16.?,
                    .y_out = y_bi,
                    .conv_out = gdn_conv_alt,
                    .state_out = gdn_st_alt,
                    .a_off = 0,
                    .b_off = 0,
                },
                .z_buf = qkvz_bi,
                .norm_w = g.norm_w,
                .out = y_rot_bi,
                .epilogue = .fwht256_rot,
                .z_off = 8192,
                .eps = cfg.rms_norm_eps,
            });
            prep_b.batched_meta[bi].gdn_wrote_alt[gdn_idx] = true;
        }
        telemetry.record(.gdn_step);
        enc.memoryBarrierBuffers();

        // Shared output projection ONCE at M = B (`GroupDense`).
        if (use_gdn_pool_quant) {
            try encodeGroupOutProjI8(dev, pcache, enc, yq_gdn, ys_gdn, g.out_proj, br_out);
        } else {
            try encodeGroupOutProj(dev, pcache, enc, y_rot, g.out_proj, br_out, prep_b.group_dense);
        }
        enc.memoryBarrierBuffers();
    } else if (profile.gdn_kind == .oq4e_f32_state and
        g.a_log_bf16 != null and
        sc.gdn_qkv != null and sc.gdn_z != null and sc.gdn_b != null and sc.gdn_a != null and sc.gdn_gated != null)
    {
        // Shared Group4 Q8-G64 projections ONCE at M = B.
        _ = try fc_dispatch.encodeGroup4Q8G64(dev, pcache, enc, .{
            .x_in = mixed,
            .m0 = .{ .w_q = g.in_proj_qkv.affine.w_q, .scales = g.in_proj_qkv.affine.scales, .biases = g.in_proj_qkv.affine.biases },
            .m1 = .{ .w_q = g.in_proj_z.affine.w_q, .scales = g.in_proj_z.affine.scales, .biases = g.in_proj_z.affine.biases },
            .m2 = .{ .w_q = g.in_proj_b.affine.w_q, .scales = g.in_proj_b.affine.scales, .biases = g.in_proj_b.affine.biases },
            .m3 = .{ .w_q = g.in_proj_a.affine.w_q, .scales = g.in_proj_a.affine.scales, .biases = g.in_proj_a.affine.biases },
            .y0 = sc.gdn_qkv.?,
            .y1 = sc.gdn_z.?,
            .y2 = sc.gdn_b.?,
            .y3 = sc.gdn_a.?,
        });
        enc.memoryBarrierBuffers();

        // Per-slot concurrent 1-row oQ4e F32 GDN decode steps (ZERO inter-slot barriers!).
        const qkv_dim: i32 = sc.gdn_qkv.?.shape[1];
        const val_dim: i32 = sc.gdn_z.?.shape[1];
        const qkv_row_bytes: usize = @as(usize, @intCast(qkv_dim)) * @sizeOf(u16);
        const val_row_bytes: usize = @as(usize, @intCast(val_dim)) * @sizeOf(u16);
        const ab_row_bytes: usize = @as(usize, gdn_hv) * @sizeOf(u16);
        for (slots, 0..) |sl, bi| {
            const b_idx = sl.gdnBufIdx(gdn_idx);
            const gdn_st_in = if (b_idx == 1 and sl.gdn_states_alt != null) sl.gdn_states_alt.?[gdn_idx].raw else sl.gdn_states[gdn_idx].raw;
            const gdn_conv_in = if (b_idx == 1 and sl.gdn_conv_states_alt != null) sl.gdn_conv_states_alt.?[gdn_idx] else sl.gdn_conv_states[gdn_idx];
            const gdn_st_alt = if (sl.gdn_states_alt) |alt| (if (b_idx == 0) alt[gdn_idx].raw else sl.gdn_states[gdn_idx].raw) else return error.InvalidShape;
            const gdn_conv_alt = if (sl.gdn_conv_states_alt) |alt| (if (b_idx == 0) alt[gdn_idx] else sl.gdn_conv_states[gdn_idx]) else return error.InvalidShape;
            const qkv_bi = try viewAs(try sc.gdn_qkv.?.advanceBytes(bi * qkv_row_bytes), &.{ 1, qkv_dim }, .bfloat16);
            const z_bi = try viewAs(try sc.gdn_z.?.advanceBytes(bi * val_row_bytes), &.{ 1, val_dim }, .bfloat16);
            const b_bi = try viewAs(try sc.gdn_b.?.advanceBytes(bi * ab_row_bytes), &.{ 1, @intCast(gdn_hv) }, .bfloat16);
            const a_bi = try viewAs(try sc.gdn_a.?.advanceBytes(bi * ab_row_bytes), &.{ 1, @intCast(gdn_hv) }, .bfloat16);
            const gated_bi = try viewAs(try sc.gdn_gated.?.advanceBytes(bi * val_row_bytes), &.{ 1, val_dim }, .bfloat16);
            _ = try turbonax_gdn.encodeOq4eDecodeStep(dev, pcache.raw, enc, .{
                .qkv = qkv_bi,
                .z_in = z_bi,
                .b_in = b_bi,
                .a_in = a_bi,
                .conv_state = gdn_conv_in,
                .conv_w = g.conv1d_w,
                .a_log = g.a_log_bf16.?,
                .dt_bias = g.dt_bias,
                .state_in = gdn_st_in,
                .norm_w = g.norm_w,
                .conv_out = try viewAs(gdn_conv_alt, &.{ 1, 3, qkv_dim }, .bfloat16),
                .state_out = gdn_st_alt,
                .out = gated_bi,
                .eps = cfg.rms_norm_eps,
            });
            prep_b.batched_meta[bi].gdn_wrote_alt[gdn_idx] = true;
        }
        telemetry.record(.gdn_step);
        telemetry.record(.sigtab_gate);
        telemetry.record(.affine_small_m);
        enc.memoryBarrierBuffers();

        // Shared Q8-G64 out_proj ONCE at M = B.
        _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
            .x_in = sc.gdn_gated.?,
            .w_q = g.out_proj.affine.w_q,
            .scales = g.out_proj.affine.scales,
            .biases = g.out_proj.affine.biases,
            .y_out = br_out,
        });
        enc.memoryBarrierBuffers();
    } else {
        return error.UnsupportedLinearLayout;
    }
    st.gdn_idx += 1;
}

pub const qsa_many_requests = turbonax_qsa.many_requests;

/// Single-owner geometry predicate for `turbonax#368`/`#372`/`#374` multi-request QSA kernels,
/// shared by load-time prewarm (`metal_executor.zig`) and batched decode dispatch.
pub fn canUseManyRequestsQsa(qsa_blk_sz: u32, qsa_rope_dim: u32) bool {
    return qsa_blk_sz == 4 and qsa_rope_dim == 64;
}

/// Returns the `[m, SELECT_LOCAL_IDS]` i32 view of `split_local_opt` when `selectRequestsSplit`
/// activates two-stage split selection (`turbonax#374`), or `null` for single-stage select.
pub fn selectRequestsLocalIdsView(
    requests: []const turbonax_qsa.many_requests.Request,
    extra_blocks: []const u32,
    m: i32,
    split_local_opt: ?qs.Tensor,
) qs.Error!?qs.Tensor {
    comptime std.debug.assert(
        turbonax_qsa.many_requests.SELECT_LOCAL_IDS ==
            turbonax_qsa.SELECT_SPLIT_G * turbonax_qsa.SELECT_SPLIT_TOPK,
    );
    if (!turbonax_qsa.many_requests.selectRequestsSplit(requests, extra_blocks)) return null;
    const split_local = split_local_opt orelse return error.InvalidShape;
    return try viewAs(
        split_local,
        &.{ m, @intCast(turbonax_qsa.many_requests.SELECT_LOCAL_IDS) },
        .int32,
    );
}

/// Blocks that one request can complete in a check: three waiting keys and `MAX_VERIFY_TOKENS` rows.
const QSA_MAX_NEW_BLOCKS: u32 = (3 + spec_decode.MAX_VERIFY_TOKENS) / 4;

/// The new keys, values and block keys of all rows of a check step, one set for each full attention layer. The check
/// writes them and the commit of every request reads its rows, so they must outlive the scratch of the step.
pub const GroupQsaRows = struct {
    /// `[layers, 2 * max_rows * 256]` bf16.
    k_new: qs.Tensor,
    v_new: qs.Tensor,
    /// `[layers, max_rows * 128]` bf16.
    k_raw: qs.Tensor,
    max_rows: i32,

    pub const Layer = struct { k_new: qs.Tensor, v_new: qs.Tensor, k_raw: qs.Tensor };

    /// The set of layer `full_idx` for a step with `rows` rows. Check and commit must ask with the same number.
    pub fn layer(self: GroupQsaRows, full_idx: usize, rows: i32) qs.Error!Layer {
        if (rows < 1 or rows > self.max_rows or full_idx >= @as(usize, @intCast(self.k_new.shape[0]))) return error.InvalidShape;
        const at: i32 = @intCast(full_idx);
        return .{
            .k_new = try rowsAs(self.k_new, at, &.{ 1, 2, rows, 256 }, .bfloat16),
            .v_new = try rowsAs(self.v_new, at, &.{ 1, 2, rows, 256 }, .bfloat16),
            .k_raw = try rowsAs(self.k_raw, at, &.{ rows, 128 }, .bfloat16),
        };
    }
};

/// The pools of one full attention layer that hold a request, and its place in them.
pub const QsaLayerPools = struct {
    block: usize,
    place: u32,
    k: qs.Tensor,
    v: qs.Tensor,
    idx: qs.Tensor,
    tail: qs.Tensor,

    /// A request outside the pool blocks is a pool with one place.
    pub fn of(sl: *const SlotDataflowState, full_idx: usize) qs.Error!QsaLayerPools {
        if (sl.qsa_pool) |pb| return .{
            .block = pb.block_id,
            .place = pb.place,
            .k = pb.kv_k_pools[full_idx],
            .v = pb.kv_v_pools[full_idx],
            .idx = pb.qsa_k_pools[full_idx],
            .tail = pb.qsa_k_raw_tails[full_idx],
        };
        const idx = sl.qsa_k_pools[full_idx];
        const tail = sl.qsa_k_raw_tails[full_idx];
        return .{
            .block = @intFromPtr(sl),
            .place = 0,
            .k = sl.kv_k_caches[full_idx],
            .v = sl.kv_v_caches[full_idx],
            .idx = try viewAs(idx, &.{ 1, idx.shape[0], idx.shape[1] }, .bfloat16),
            .tail = try viewAs(tail, &.{ 1, tail.shape[0], tail.shape[1] }, .bfloat16),
        };
    }

    /// Whether request `i` is the first one of its block. So each block is a part of one flat list.
    pub fn startsBlock(pools: []const QsaLayerPools, i: usize) bool {
        for (pools[0..i]) |before| if (before.block == pools[i].block) return false;
        return true;
    }
};

fn slotsShareQsaPools(cfg: *const config.Config, group: *const GroupRows, slots: []const *SlotDataflowState) bool {
    const mr = turbonax_qsa.many_requests;
    const ratio = @max(cfg.qsa.compress_ratio, 1);
    const topk: u32 = @intCast(turbonax_qsa.graphs.SELECT_F32_T512_K512_D11.topk);
    if (!canUseManyRequestsQsa(ratio, @min(@max(cfg.qsa.head_dim, 128), cfg.rotaryDims()))) return false;
    if (cfg.qsa.budget / ratio != topk) return false;
    for (slots, group.rows[0..slots.len]) |sl, rows| {
        const nb = sl.kv_pos / ratio;
        const nb_after = nb + (sl.kv_pos % ratio + rows) / ratio;
        // `nb`, not `nb_after`: the first row sees none of the new blocks.
        if (nb < topk or nb_after > turbonax_qsa.verify_score_decode.MAX_NB_HIST) return false;
        if (!useSparseQsaForChunk(cfg.qsa.budget, ratio, sl.kv_pos + rows, nb_after)) return false;
        const layers = sl.kv_k_caches.len;
        if (sl.qsa_nb_cached.len != layers or sl.qsa_k_tail_lens.len != layers) return false;
        for (0..layers) |fi| {
            if (sl.qsa_nb_cached[fi] != nb or sl.qsa_k_tail_lens[fi] != sl.kv_pos % ratio) return false;
            if (sl.kv_pos + rows > @as(u32, @intCast(sl.kv_k_caches[fi].shape[2]))) return false;
            if (nb_after > @as(u32, @intCast(sl.qsa_k_pools[fi].shape[0])) or sl.qsa_k_raw_tails[fi].shape[0] < ratio) return false;
            if (sl.qsa_pool) |pb| if (pb.kv_k_pools[fi].shape[0] > mr.MAX_REQUESTS) return false;
        }
    }
    return true;
}

/// Whether all requests of a check step go through the QSA launches for many requests (`encodeBlockQsaShared`). It is
/// all of them in all layers or none, so that the commit finds the new keys of a request in one place.
pub fn sharesQsaRows(cfg: *const config.Config, group: *const GroupRows, slots: []const *SlotDataflowState) bool {
    return group.anyChecks() and slotsShareQsaPools(cfg, group, slots);
}

/// Whether a plain (`!group.anyChecks()`) `B >= 2` HINT8 decode step can route all full-attention layers through
/// `encodeBlockQsaShared` (`#378`, one launch per pool block + single `encodeQsaDecodeMergeGate(.many_requests = true)`
/// + in-layer `encodeQsaCommitRequests`), reusing per-layer `PHASE_ATTN` scratch with zero extra bytes and leaving
/// solo `B == 1` untouched.
pub fn sharesPlainQsaRows(
    cfg: *const config.Config,
    active_route: route.ActiveRoute,
    weights: *const model_weights.LoadedQwen4Weights,
    group: *const GroupRows,
    slots: []const *SlotDataflowState,
) bool {
    if (group.anyChecks() or slots.len < 2 or active_route != .hint8) return false;
    var n_full: usize = 0;
    for (weights.layers, 0..) |*lw, li| {
        if (!cfg.isFullAttnLayer(@intCast(li))) continue;
        if (!layerSupportsVerifyFullAttn(active_route, cfg.*, &lw.attn.full)) return false;
        n_full += 1;
    }
    if (n_full == 0 or n_full > BatchedRequestMeta.MAX_QSA_LAYERS) return false;
    return slotsShareQsaPools(cfg, group, slots);
}

/// Encodes `encodeQsaAttnPrepJoinedDirectKv` across up to `2 * ATTN_PREP_JOINED_MAX_S` (`64`)
/// batched rows with zero extra scratch: `<= 32` rows run in one launch directly; `33..64` rows
/// split into two concurrent `<= 32`-row launches staged through `oq_stage`/`oq_idx_stage`
/// (`batched_attn_q_rot`/`batched_qsa_q_rot`, unused until after Wave A) and merged via
/// 128-bit coalesced `concatAxis2` while `kv_k_cache`/`kv_v_cache`/`ok_raw` write in-place.
fn encodeQsaAttnPrepJoinedDirectKvBatched(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.qsa_unified.AttnPrepJoinedDirectKvSpec,
    oq_stage: ?qs.Tensor,
    oq_idx_stage: ?qs.Tensor,
) DataflowError!u32 {
    const m_u32: u32 = @intCast(spec.j_all.shape[0]);
    const max_s = turbonax_qsa.qsa_unified.ATTN_PREP_JOINED_MAX_S;
    if (m_u32 <= max_s) {
        _ = try fc_dispatch.encodeQsaAttnPrepJoinedDirectKv(dev, pcache, enc, spec);
        return 1;
    }
    if (m_u32 > 8 * max_s) return error.InvalidShape;
    const oq_stg = oq_stage orelse return error.MissingActScratch;
    const idx_stg = oq_idx_stage orelse return error.MissingActScratch;
    const oq_idx = spec.oq_idx orelse return error.InvalidShape;
    const hq: u32 = @intCast(spec.oq.shape[1]);
    const hd: u32 = @intCast(spec.oq.shape[3]);
    const ih: u32 = @intCast(oq_idx.shape[1]);
    const id: u32 = @intCast(oq_idx.shape[3]);
    const qkvi_cols: i32 = spec.j_all.shape[1];
    const ang_cols: i32 = spec.angles.shape[1];
    const kraw_cols: i32 = spec.ok_raw.shape[1];
    const oq_row_bytes: usize = @as(usize, hq) * hd * @sizeOf(u16);
    const idx_row_bytes: usize = @as(usize, ih) * id * @sizeOf(u16);

    const launchChunk = struct {
        fn run(
            d: qs.Device,
            pc: fc_dispatch.FcCache,
            e: *qs.Encoder,
            base: turbonax_qsa.qsa_unified.AttnPrepJoinedDirectKvSpec,
            q_cols: i32,
            a_cols: i32,
            k_cols: i32,
            row0: u32,
            len: u32,
            oq_dst: qs.Tensor,
            idx_dst: qs.Tensor,
        ) DataflowError!void {
            var s = base;
            s.j_all = try rowsAs(base.j_all, @intCast(row0), &.{ @intCast(len), q_cols }, .bfloat16);
            s.angles = try rowsAs(base.angles, @intCast(row0), &.{ @intCast(len), a_cols }, .float32);
            s.oq = oq_dst;
            s.ok_raw = try rowsAs(base.ok_raw, @intCast(row0), &.{ @intCast(len), k_cols }, .bfloat16);
            s.oq_idx = idx_dst;
            s.kv_write_off = base.kv_write_off + row0;
            _ = try fc_dispatch.encodeQsaAttnPrepJoinedDirectKv(d, pc, e, s);
        }
    }.run;

    if (m_u32 <= 2 * max_s) {
        const m0: u32 = max_s;
        const m1: u32 = m_u32 - m0;
        const oq0 = try viewAs(oq_stg, &.{ 1, @intCast(hq), @intCast(m0), @intCast(hd) }, .bfloat16);
        const oq1 = try viewAs(try oq_stg.advanceBytes(@as(usize, m0) * oq_row_bytes), &.{ 1, @intCast(hq), @intCast(m1), @intCast(hd) }, .bfloat16);
        const idx0 = try viewAs(idx_stg, &.{ 1, @intCast(ih), @intCast(m0), @intCast(id) }, .bfloat16);
        const idx1 = try viewAs(try idx_stg.advanceBytes(@as(usize, m0) * idx_row_bytes), &.{ 1, @intCast(ih), @intCast(m1), @intCast(id) }, .bfloat16);
        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, 0, m0, oq0, idx0);
        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m0, m1, oq1, idx1);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq0, oq1, spec.oq, hq, m0, m1, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx0, idx1, oq_idx, ih, m0, m1, id);
        return 2;
    }

    if (m_u32 <= 4 * max_s) {
        // 65..128 rows (3 or 4 chunks of `<= 32` rows): zero-extra-scratch ping-pong `spec.oq` -> `oq_stg` -> `spec.oq`.
        const m0: u32 = max_s;
        const m1: u32 = max_s;
        const m_left: u32 = m0 + m1;
        const m_right: u32 = m_u32 - m_left;
        const oq_c0 = try viewAs(spec.oq, &.{ 1, @intCast(hq), @intCast(m0), @intCast(hd) }, .bfloat16);
        const oq_c1 = try viewAs(try spec.oq.advanceBytes(@as(usize, m0) * oq_row_bytes), &.{ 1, @intCast(hq), @intCast(m1), @intCast(hd) }, .bfloat16);
        const idx_c0 = try viewAs(oq_idx, &.{ 1, @intCast(ih), @intCast(m0), @intCast(id) }, .bfloat16);
        const idx_c1 = try viewAs(try oq_idx.advanceBytes(@as(usize, m0) * idx_row_bytes), &.{ 1, @intCast(ih), @intCast(m1), @intCast(id) }, .bfloat16);
        const oq_stg_l = try viewAs(oq_stg, &.{ 1, @intCast(hq), @intCast(m_left), @intCast(hd) }, .bfloat16);
        const oq_stg_r = try viewAs(try oq_stg.advanceBytes(@as(usize, m_left) * oq_row_bytes), &.{ 1, @intCast(hq), @intCast(m_right), @intCast(hd) }, .bfloat16);
        const idx_stg_l = try viewAs(idx_stg, &.{ 1, @intCast(ih), @intCast(m_left), @intCast(id) }, .bfloat16);
        const idx_stg_r = try viewAs(try idx_stg.advanceBytes(@as(usize, m_left) * idx_row_bytes), &.{ 1, @intCast(ih), @intCast(m_right), @intCast(id) }, .bfloat16);

        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, 0, m0, oq_c0, idx_c0);
        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m0, m1, oq_c1, idx_c1);
        if (m_right <= max_s) {
            try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m_left, m_right, oq_stg_r, idx_stg_r);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_c0, oq_c1, oq_stg_l, hq, m0, m1, hd);
            try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_c0, idx_c1, idx_stg_l, ih, m0, m1, id);
        } else {
            const m2: u32 = max_s;
            const m3: u32 = m_right - m2;
            const oq_c2 = try viewAs(try spec.oq.advanceBytes(@as(usize, m_left) * oq_row_bytes), &.{ 1, @intCast(hq), @intCast(m2), @intCast(hd) }, .bfloat16);
            const oq_c3 = try viewAs(try spec.oq.advanceBytes(@as(usize, m_left + m2) * oq_row_bytes), &.{ 1, @intCast(hq), @intCast(m3), @intCast(hd) }, .bfloat16);
            const idx_c2 = try viewAs(try oq_idx.advanceBytes(@as(usize, m_left) * idx_row_bytes), &.{ 1, @intCast(ih), @intCast(m2), @intCast(id) }, .bfloat16);
            const idx_c3 = try viewAs(try oq_idx.advanceBytes(@as(usize, m_left + m2) * idx_row_bytes), &.{ 1, @intCast(ih), @intCast(m3), @intCast(id) }, .bfloat16);
            try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m_left, m2, oq_c2, idx_c2);
            try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m_left + m2, m3, oq_c3, idx_c3);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_c0, oq_c1, oq_stg_l, hq, m0, m1, hd);
            try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_c2, oq_c3, oq_stg_r, hq, m2, m3, hd);
            try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_c0, idx_c1, idx_stg_l, ih, m0, m1, id);
            try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_c2, idx_c3, idx_stg_r, ih, m2, m3, id);
        }
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_stg_l, oq_stg_r, spec.oq, hq, m_left, m_right, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_stg_l, idx_stg_r, oq_idx, ih, m_left, m_right, id);
        return if (m_right <= max_s) 3 else 4;
    }

    // 129..256 rows (5..8 chunks of `<= 32` rows): zero-extra-scratch 3-level ping-pong tree ending in `spec.oq`.
    const n_chunks: u32 = (m_u32 + max_s - 1) / max_s;
    const m_left: u32 = 4 * max_s;
    const m_right: u32 = m_u32 - m_left;
    const m01: u32 = 2 * max_s;
    const m23: u32 = 2 * max_s;
    const mkOq = struct {
        fn slice(base: qs.Tensor, row0: u32, len: u32, h: u32, d: u32, row_b: usize) DataflowError!qs.Tensor {
            return viewAs(try base.advanceBytes(@as(usize, row0) * row_b), &.{ 1, @intCast(h), @intCast(len), @intCast(d) }, .bfloat16);
        }
    }.slice;

    // Level 0: launch all 5..8 chunks concurrently (disjoint destinations).
    for (0..4) |ci| {
        const r0: u32 = @as(u32, @intCast(ci)) * max_s;
        try launchChunk(
            dev,
            pcache,
            enc,
            spec,
            qkvi_cols,
            ang_cols,
            kraw_cols,
            r0,
            max_s,
            try mkOq(oq_stg, r0, max_s, hq, hd, oq_row_bytes),
            try mkOq(idx_stg, r0, max_s, ih, id, idx_row_bytes),
        );
    }
    const oq_p0 = try mkOq(spec.oq, 0, m01, hq, hd, oq_row_bytes);
    const oq_p1 = try mkOq(spec.oq, m01, m23, hq, hd, oq_row_bytes);
    const idx_p0 = try mkOq(oq_idx, 0, m01, ih, id, idx_row_bytes);
    const idx_p1 = try mkOq(oq_idx, m01, m23, ih, id, idx_row_bytes);
    const oq_stg_l = try mkOq(oq_stg, 0, m_left, hq, hd, oq_row_bytes);
    const oq_stg_r = try mkOq(oq_stg, m_left, m_right, hq, hd, oq_row_bytes);
    const idx_stg_l = try mkOq(idx_stg, 0, m_left, ih, id, idx_row_bytes);
    const idx_stg_r = try mkOq(idx_stg, m_left, m_right, ih, id, idx_row_bytes);

    if (n_chunks == 5) {
        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m_left, m_right, oq_stg_r, idx_stg_r);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 0, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, max_s, max_s, hq, hd, oq_row_bytes), oq_p0, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 2 * max_s, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, 3 * max_s, max_s, hq, hd, oq_row_bytes), oq_p1, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 0, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, max_s, max_s, ih, id, idx_row_bytes), idx_p0, ih, max_s, max_s, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 2 * max_s, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, 3 * max_s, max_s, ih, id, idx_row_bytes), idx_p1, ih, max_s, max_s, id);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_p0, oq_p1, oq_stg_l, hq, m01, m23, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_p0, idx_p1, idx_stg_l, ih, m01, m23, id);
    } else if (n_chunks == 6) {
        const m4: u32 = max_s;
        const m5: u32 = m_right - m4;
        const oq_c4 = try mkOq(spec.oq, m_left, m4, hq, hd, oq_row_bytes);
        const oq_c5 = try mkOq(spec.oq, m_left + m4, m5, hq, hd, oq_row_bytes);
        const idx_c4 = try mkOq(oq_idx, m_left, m4, ih, id, idx_row_bytes);
        const idx_c5 = try mkOq(oq_idx, m_left + m4, m5, ih, id, idx_row_bytes);
        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m_left, m4, oq_c4, idx_c4);
        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m_left + m4, m5, oq_c5, idx_c5);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 0, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, max_s, max_s, hq, hd, oq_row_bytes), oq_p0, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 2 * max_s, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, 3 * max_s, max_s, hq, hd, oq_row_bytes), oq_p1, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_c4, oq_c5, oq_stg_r, hq, m4, m5, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 0, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, max_s, max_s, ih, id, idx_row_bytes), idx_p0, ih, max_s, max_s, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 2 * max_s, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, 3 * max_s, max_s, ih, id, idx_row_bytes), idx_p1, ih, max_s, max_s, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_c4, idx_c5, idx_stg_r, ih, m4, m5, id);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_p0, oq_p1, oq_stg_l, hq, m01, m23, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_p0, idx_p1, idx_stg_l, ih, m01, m23, id);
    } else if (n_chunks == 7) {
        const m45: u32 = 2 * max_s;
        const m6: u32 = m_right - m45;
        const oq_p2 = try mkOq(spec.oq, m_left, m45, hq, hd, oq_row_bytes);
        const oq_c6 = try mkOq(spec.oq, m_left + m45, m6, hq, hd, oq_row_bytes);
        const idx_p2 = try mkOq(oq_idx, m_left, m45, ih, id, idx_row_bytes);
        const idx_c6 = try mkOq(oq_idx, m_left + m45, m6, ih, id, idx_row_bytes);
        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m_left, max_s, try mkOq(oq_stg, m_left, max_s, hq, hd, oq_row_bytes), try mkOq(idx_stg, m_left, max_s, ih, id, idx_row_bytes));
        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m_left + max_s, max_s, try mkOq(oq_stg, m_left + max_s, max_s, hq, hd, oq_row_bytes), try mkOq(idx_stg, m_left + max_s, max_s, ih, id, idx_row_bytes));
        try launchChunk(dev, pcache, enc, spec, qkvi_cols, ang_cols, kraw_cols, m_left + m45, m6, oq_c6, idx_c6);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 0, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, max_s, max_s, hq, hd, oq_row_bytes), oq_p0, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 2 * max_s, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, 3 * max_s, max_s, hq, hd, oq_row_bytes), oq_p1, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, m_left, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, m_left + max_s, max_s, hq, hd, oq_row_bytes), oq_p2, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 0, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, max_s, max_s, ih, id, idx_row_bytes), idx_p0, ih, max_s, max_s, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 2 * max_s, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, 3 * max_s, max_s, ih, id, idx_row_bytes), idx_p1, ih, max_s, max_s, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, m_left, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, m_left + max_s, max_s, ih, id, idx_row_bytes), idx_p2, ih, max_s, max_s, id);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_p0, oq_p1, oq_stg_l, hq, m01, m23, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_p2, oq_c6, oq_stg_r, hq, m45, m6, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_p0, idx_p1, idx_stg_l, ih, m01, m23, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_p2, idx_c6, idx_stg_r, ih, m45, m6, id);
    } else {
        // n_chunks == 8 (`225..256` rows)
        const m45: u32 = 2 * max_s;
        const m6: u32 = max_s;
        const m7: u32 = m_right - m45 - m6;
        const m67: u32 = m6 + m7;
        const oq_p2 = try mkOq(spec.oq, m_left, m45, hq, hd, oq_row_bytes);
        const oq_p3 = try mkOq(spec.oq, m_left + m45, m67, hq, hd, oq_row_bytes);
        const idx_p2 = try mkOq(oq_idx, m_left, m45, ih, id, idx_row_bytes);
        const idx_p3 = try mkOq(oq_idx, m_left + m45, m67, ih, id, idx_row_bytes);
        for (4..8) |ci| {
            const r0: u32 = @as(u32, @intCast(ci)) * max_s;
            const clen: u32 = if (ci == 7) m7 else max_s;
            try launchChunk(
                dev,
                pcache,
                enc,
                spec,
                qkvi_cols,
                ang_cols,
                kraw_cols,
                r0,
                clen,
                try mkOq(oq_stg, r0, clen, hq, hd, oq_row_bytes),
                try mkOq(idx_stg, r0, clen, ih, id, idx_row_bytes),
            );
        }
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 0, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, max_s, max_s, hq, hd, oq_row_bytes), oq_p0, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 2 * max_s, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, 3 * max_s, max_s, hq, hd, oq_row_bytes), oq_p1, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 4 * max_s, max_s, hq, hd, oq_row_bytes), try mkOq(oq_stg, 5 * max_s, max_s, hq, hd, oq_row_bytes), oq_p2, hq, max_s, max_s, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(oq_stg, 6 * max_s, m6, hq, hd, oq_row_bytes), try mkOq(oq_stg, 7 * max_s, m7, hq, hd, oq_row_bytes), oq_p3, hq, m6, m7, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 0, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, max_s, max_s, ih, id, idx_row_bytes), idx_p0, ih, max_s, max_s, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 2 * max_s, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, 3 * max_s, max_s, ih, id, idx_row_bytes), idx_p1, ih, max_s, max_s, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 4 * max_s, max_s, ih, id, idx_row_bytes), try mkOq(idx_stg, 5 * max_s, max_s, ih, id, idx_row_bytes), idx_p2, ih, max_s, max_s, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, try mkOq(idx_stg, 6 * max_s, m6, ih, id, idx_row_bytes), try mkOq(idx_stg, 7 * max_s, m7, ih, id, idx_row_bytes), idx_p3, ih, m6, m7, id);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_p0, oq_p1, oq_stg_l, hq, m01, m23, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_p2, oq_p3, oq_stg_r, hq, m45, m67, hd);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_p0, idx_p1, idx_stg_l, ih, m01, m23, id);
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_p2, idx_p3, idx_stg_r, ih, m45, m67, id);
    }
    enc.memoryBarrierBuffers();
    try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, oq_stg_l, oq_stg_r, spec.oq, hq, m_left, m_right, hd);
    try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, idx_stg_l, idx_stg_r, oq_idx, ih, m_left, m_right, id);
    return n_chunks;
}

/// `encodeBlockFullAttnBatched` for a step in which `sharesQsaRows` (check step) or `sharesPlainQsaRows`
/// (plain `B >= 2` sparse decode) holds: one launch per stage and pool block, not one per request.
/// The rows without drafts take the same launches, and their keys go into the pools here.
fn encodeBlockQsaShared(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    prep_b: *const PreparedBatchedDecodeStep,
    slots: []const *SlotDataflowState,
    meta: *BatchedDecodeMeta,
    f: *const model_weights.FullAttnTensorBlock,
    step: GroupQsaRows.Layer,
) DataflowError!void {
    const group = &prep_b.group;
    const mr = turbonax_qsa.many_requests;
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const cfg = bctx.cfg;
    const sc = bctx.sc;
    const m = bctx.m;
    const full_idx = st.full_idx;
    if (!layerSupportsVerifyFullAttn(bctx.active_route, cfg, f) or full_idx >= BatchedRequestMeta.MAX_QSA_LAYERS) return error.VerifyUnsupported;
    const q = sc.batched_attn_oq_bhsd.?;
    const qkvi = sc.attn_qkvi.?;
    const x_rot = sc.lin_sc_attn.rot_bf16 orelse return error.MissingActScratch;

    var attn_cache: linear_dispatch.ActCache = .{};
    try linear_dispatch.encodeLinear(dev, pcache, enc, sc.mixed, f.joined_qkvi.?, qkvi, &attn_cache, sc.lin_sc_h);
    enc.memoryBarrierBuffers();
    const prep_chunks = try encodeQsaAttnPrepJoinedDirectKvBatched(dev, pcache, enc, .{
        .j_all = qkvi,
        .qw = f.q_norm,
        .kw = f.k_norm,
        .iqw = f.idx_q_norm,
        .angles = sc.attn_rope_angles.?,
        .oq = q,
        .kv_k_cache = step.k_new,
        .kv_v_cache = step.v_new,
        .ok_raw = step.k_raw,
        .oq_idx = sc.qsa_q_rot,
        .kv_write_off = 0,
        .eps = cfg.rms_norm_eps,
    }, sc.batched_attn_q_rot, sc.batched_qsa_q_rot);
    meta.qsa_prep_chunks_max = @max(meta.qsa_prep_chunks_max, prep_chunks);
    enc.memoryBarrierBuffers();

    // The score and commit lists are parts of the attention lists. All lists keep the order of the rows.
    const attn_reqs = prep_b.lists.attn_reqs;
    const attn_extras = prep_b.lists.attn_extras;
    const attn_specs = prep_b.lists.attn_specs;
    const score_reqs = prep_b.lists.score_reqs;
    const score_extras = prep_b.lists.score_extras;
    const score_specs = prep_b.lists.score_specs;
    const commit_specs = prep_b.lists.commit_specs;
    var n_attn: usize = 0;
    var n_score: usize = 0;
    var n_blocks: usize = 0;
    var n_score_specs: usize = 0;
    var n_commits: usize = 0;
    var score_bytes: usize = 0;

    const pools = prep_b.lists.pools[0..slots.len];
    for (slots, pools) |sl, *p| p.* = try .of(sl, full_idx);
    const table_row = 2 * full_idx * slots.len;
    for (0..slots.len) |bi| {
        const own = pools[bi];
        if (QsaLayerPools.startsBlock(pools, bi)) {
            const attn_from = n_attn;
            for (slots, pools, 0..) |sl, p, i| {
                if (p.block != own.block) continue;
                attn_reqs[n_attn] = .{ .place = p.place, .row0 = group.first[i], .rows = group.rows[i], .pos = sl.kv_pos };
                attn_extras[n_attn] = (sl.kv_pos % 4 + group.rows[i]) / 4;
                n_attn += 1;
            }
            const block_reqs = attn_reqs[attn_from..n_attn];
            const block_extras = attn_extras[attn_from..n_attn];
            attn_specs[n_blocks] = .{
                .requests = block_reqs,
                .extra_blocks = block_extras,
                .table = try rowsAs(sc.batched_qsa_score_table.?, @intCast(table_row + attn_from), &.{ @intCast(block_reqs.len), mr.REQUEST_WORDS }, .uint32),
                .extra_table = try rowsAs(sc.batched_qsa_extra_table.?, @intCast(table_row + attn_from), &.{@intCast(block_reqs.len)}, .uint32),
                .q = q,
                .k_new = step.k_new,
                .v_new = step.v_new,
                .k_pool = own.k,
                .v_pool = own.v,
                .ids = try viewAs(sc.qsa_ids, &.{ m, sc.qsa_ids.shape[1] }, .int32),
                .ancestors = sc.batched_qsa_ancestors.?,
                .pacc = sc.verify_qsa_pacc.?,
                .pml = sc.verify_qsa_pml.?,
                .scale = bctx.sdpa_scale,
            };
            n_blocks += 1;

            // One launch for each number of rows: `scores` has the same number of rows for all requests of a launch,
            // so together they need no more than one line for each row of the step.
            for (1..spec_decode.MAX_VERIFY_TOKENS + 1) |w| {
                const from = n_score;
                var nb_max: u32 = 0;
                for (block_reqs, block_extras) |r, extra| {
                    if (r.rows != w) continue;
                    score_reqs[n_score] = r;
                    score_extras[n_score] = extra;
                    n_score += 1;
                    nb_max = @max(nb_max, r.pos / 4 + extra);
                }
                const reqs = score_reqs[from..n_score];
                if (reqs.len == 0) continue;
                const extras = score_extras[from..n_score];
                const n: i32 = @intCast(reqs.len);
                const at: i32 = @intCast(table_row + slots.len + from);
                nb_max = std.mem.alignForward(u32, nb_max, 4);
                score_specs[n_score_specs] = .{
                    .requests = reqs,
                    .extra_blocks = extras,
                    .table = try rowsAs(sc.batched_qsa_score_table.?, at, &.{ n, mr.REQUEST_WORDS }, .uint32),
                    .extra_table = try rowsAs(sc.batched_qsa_extra_table.?, at, &.{n}, .uint32),
                    .q = sc.qsa_q_rot,
                    .k_raw = step.k_raw,
                    .norm_w = f.idx_k_norm,
                    .idx_pool = own.idx,
                    .raw_tail = own.tail,
                    .vflags = sc.batched_qsa_vflags.?,
                    .gids = sc.batched_qsa_gids.?,
                    .scores = try viewAs(try sc.verify_scores_f32.?.advanceBytes(score_bytes), &.{ n, @intCast(w), @intCast(nb_max) }, .float32),
                    .ids = attn_specs[n_blocks - 1].ids,
                    .local_ids = try selectRequestsLocalIdsView(reqs, extras, m, sc.qsa_select_split_local),
                    .rope_dims = bctx.qsa_rope_dim,
                    .eps = cfg.rms_norm_eps,
                    .rope_theta = cfg.rope_theta,
                };
                n_score_specs += 1;
                score_bytes += reqs.len * w * nb_max * @sizeOf(f32);
                if (w > 1) continue;
                commit_specs[n_commits] = .{
                    .requests = reqs,
                    .table = try rowsAs(sc.batched_qsa_commit_table.?, @intCast(full_idx * slots.len + from), &.{ n, mr.REQUEST_WORDS }, .uint32),
                    .acc_lens = sc.batched_qsa_acc_lens.?,
                    .path = sc.batched_qsa_path.?,
                    .k_new = step.k_new,
                    .v_new = step.v_new,
                    .k_raw = step.k_raw,
                    .norm_w = f.idx_k_norm,
                    .k_pool = own.k,
                    .v_pool = own.v,
                    .idx_pool = own.idx,
                    .raw_tail = own.tail,
                    .eps = cfg.rms_norm_eps,
                    .rope_theta = cfg.rope_theta,
                };
                n_commits += 1;
            }
        }
    }

    for (score_specs[0..n_score_specs]) |spec| try fc_dispatch.encodeQsaScoreRequests(dev, pcache, enc, spec);
    enc.memoryBarrierBuffers();
    for (score_specs[0..n_score_specs]) |spec| try fc_dispatch.encodeQsaSelectRequests(dev, pcache, enc, spec);
    enc.memoryBarrierBuffers();
    for (attn_specs[0..n_blocks]) |spec| try fc_dispatch.encodeQsaAttentionRequests(dev, pcache, enc, spec);
    enc.memoryBarrierBuffers();
    _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
        .pacc = sc.verify_qsa_pacc.?,
        .pml = sc.verify_qsa_pml.?,
        .gate_in = qkvi,
        .x_rot = x_rot,
        .epilogue = .fwht256_rot,
        .gate_mode = .raw_exact_exp,
        .many_requests = true,
    });
    // After the attention: it reads the history, and the score reads the tail that a commit changes.
    for (commit_specs[0..n_commits]) |spec| try fc_dispatch.encodeQsaCommitRequests(dev, pcache, enc, spec);
    for (slots, 0..) |sl, bi| {
        if (group.checks(bi)) continue;
        const rm = &prep_b.batched_meta[bi];
        rm.pending_qsa_nb[full_idx] = (sl.kv_pos + 1) / 4;
        rm.pending_qsa_rem[full_idx] = (sl.kv_pos + 1) % 4;
        if (full_idx < sl.qsa_k_pool_q_len.len) rm.pending_qsa_q_len[full_idx] = @min(sl.qsa_k_pool_q_len[full_idx], sl.kv_pos / 4);
    }
    meta.qsa_score_select_requests_launches += @intCast(n_score_specs);
    meta.qsa_commit_requests_launches += @intCast(n_commits);
    meta.qsa_attention_requests_launches += @intCast(n_blocks);
    bctx.telemetry.record(.kv_append);
    bctx.telemetry.record(.qsa_attn);
    enc.memoryBarrierBuffers();

    try encodeGroupOutProj(dev, pcache, enc, x_rot, f.o_proj, sc.br_out, prep_b.group_dense);
    enc.memoryBarrierBuffers();
    st.full_idx += 1;
}

fn encodeBlockFullAttnBatched(
    bctx: *const BlockEncodeCtx,
    st: *BlockLoopState,
    prep_b: *const PreparedBatchedDecodeStep,
    slots: []const *SlotDataflowState,
    meta: *BatchedDecodeMeta,
    f_ptr: *const model_weights.FullAttnTensorBlock,
) DataflowError!void {
    const group = &prep_b.group;
    const lists = &prep_b.lists;
    const dev = bctx.dev;
    const pcache = bctx.pcache;
    const enc = bctx.enc;
    const weights = bctx.weights;
    const cfg = bctx.cfg;
    const profile = bctx.profile;
    const telemetry = bctx.telemetry;
    const sc = bctx.sc;
    const mixed = sc.mixed;
    const br_out = sc.br_out;
    const m = bctx.m;
    const hq = bctx.hq;
    const hd = bctx.hd;
    const q_tot = bctx.q_tot;
    const kv_tot = bctx.kv_tot;
    const qsa_nb = bctx.qsa_nb;
    const qsa_nh = bctx.qsa_nh;
    const qsa_hd = bctx.qsa_hd;
    const qsa_qk_dim = bctx.qsa_qk_dim;
    const qsa_blk_sz = bctx.qsa_blk_sz;
    const qsa_rope_dim = bctx.qsa_rope_dim;
    const sdpa_scale = bctx.sdpa_scale;
    const full_idx = st.full_idx;
    const f = f_ptr.*;
    if (linearOutDim(f.idx_qk) != qsa_qk_dim) return error.InvalidShape;

    const is_hint_attn = profile.qsa_kind == .hint8_joined_qkvi and f.joined_qkvi != null and sc.attn_qkvi != null and
        sc.attn_rope_angles != null and isHintTrunkLinear(f.o_proj) and sc.lin_sc_attn.rot_bf16 != null;
    const is_oq4e_attn = profile.qsa_kind == .oq4e_group4_q8 and layerFitsOq4eFullAttn(cfg, &f) and
        f.q_norm_f32 != null and f.k_norm_f32 != null and weights.attn_rope_inv_freq_f32 != null and
        sc.attn_q_full != null and sc.attn_k_raw != null and sc.attn_v_raw != null and
        sc.attn_q_gate != null and sc.attn_gated != null;
    if (!is_hint_attn and !is_oq4e_attn) return error.UnsupportedLinearLayout;

    const batched_q_rot = sc.batched_attn_q_rot orelse return error.MissingActScratch;
    const batched_qsa_q = sc.batched_qsa_q_rot orelse return error.MissingActScratch;
    const batched_sdpa = sc.batched_attn_sdpa orelse return error.MissingActScratch;
    const nb_cap: u32 = @intCast(qsa_nb);

    const infos = lists.infos;
    var any_sparse = false;
    var any_sparse_pool_new = false;
    var any_dense_legacy = false;

    for (slots, 0..) |sl, bi| {
        const kv_pos = sl.kv_pos;
        const total_kv = kv_pos + group.rows[bi];
        const tail_len: u32 = if (full_idx < sl.qsa_k_tail_lens.len) sl.qsa_k_tail_lens[full_idx] else 0;
        const nb_cached: u32 = if (full_idx < sl.qsa_nb_cached.len) sl.qsa_nb_cached[full_idx] else (kv_pos / qsa_blk_sz);
        if (group.checks(bi)) {
            if (!is_hint_attn or !layerSupportsVerifyFullAttn(bctx.active_route, cfg, &f)) return error.VerifyUnsupported;
            const n_new = (tail_len + group.rows[bi]) / qsa_blk_sz;
            const nb_after = nb_cached + n_new;
            const use_sparse = useSparseQsaForChunk(cfg.qsa.budget, qsa_blk_sz, total_kv, nb_after);
            if (use_sparse and (nb_cached == 0 or n_new > 8)) return error.VerifyUnsupported;
            const unified_dense = !use_sparse and
                !QsaServingPolicy.useLegacyHintDenseSdpa(true, group.rows[bi], kv_pos) and
                sc.oq4e_sdpa_maxs != null and sc.oq4e_sdpa_sums != null and sc.oq4e_sdpa_p1_outs != null and
                turbonax_qsa.selectDenseSdpaUnifiedPlan(kv_pos + 1, total_kv, .fwht256_rot) != null;
            if (use_sparse) any_sparse = true else if (!unified_dense) any_dense_legacy = true;
            infos[bi] = .{
                .kv_pos = kv_pos,
                .total_kv = total_kv,
                .tail_len = tail_len,
                .nb_cached = nb_cached,
                .n_new = n_new,
                .rem = 0,
                .n_new_clamped = 0,
                .nb_after = nb_after,
                .use_sparse = use_sparse,
                .block_topk = if (use_sparse) @min(@max(cfg.qsa.budget / qsa_blk_sz, 1), nb_after) else 0,
                .pool_k_dispatch = .tail_copy_only,
                .direct_tail_write = false,
                .use_unified_dense = unified_dense,
            };
            continue;
        }
        const cat_len: u32 = tail_len + 1;
        const n_new: u32 = cat_len / qsa_blk_sz;
        const rem: u32 = cat_len % qsa_blk_sz;
        const n_new_clamped: u32 = if (nb_cached < nb_cap) @min(n_new, nb_cap - nb_cached) else 0;
        const nb_after: u32 = nb_cached + n_new_clamped;
        if (full_idx < BatchedRequestMeta.MAX_QSA_LAYERS) {
            const rm = &prep_b.batched_meta[bi];
            rm.pending_qsa_nb[full_idx] = nb_after;
            rm.pending_qsa_rem[full_idx] = rem;
            if (full_idx < sl.qsa_k_pool_q_len.len) {
                rm.pending_qsa_q_len[full_idx] = @min(sl.qsa_k_pool_q_len[full_idx], nb_cached);
            }
        }
        const use_sparse = useSparseQsaForChunk(cfg.qsa.budget, qsa_blk_sz, total_kv, nb_after);
        const block_topk: u32 = if (use_sparse) @min(@max(cfg.qsa.budget / qsa_blk_sz, 1), nb_after) else 0;
        if (use_sparse and (!dev.info.supportsNax() or block_topk != turbonax_qsa.graphs.PREFILL_TOPK_CAP or nb_after > turbonax_qsa.verify_score_decode.MAX_NB_HIST)) {
            return error.VerifyUnsupported;
        }
        const tail_fits_block = full_idx < sl.qsa_k_raw_tails.len and
            tail_len < qsa_blk_sz and
            sl.qsa_k_raw_tails[full_idx].shape[0] >= @as(i32, @intCast(qsa_blk_sz));
        const pkd = QsaServingPolicy.selectPoolKDispatch(n_new, n_new_clamped, tail_fits_block);
        const direct_tail = (pkd == .tail_copy_only) and rem > 0 and full_idx < sl.qsa_k_raw_tails.len and
            tail_len + 1 <= @as(u32, @intCast(sl.qsa_k_raw_tails[full_idx].shape[0]));
        const unified_dense = !use_sparse and
            sc.oq4e_sdpa_maxs != null and sc.oq4e_sdpa_sums != null and sc.oq4e_sdpa_p1_outs != null and
            (!is_hint_attn or !QsaServingPolicy.useLegacyHintDenseSdpa(true, 1, kv_pos)) and
            turbonax_qsa.selectDenseSdpaUnifiedPlan(total_kv, total_kv, if (is_hint_attn) .fwht256_rot else .bf16) != null;
        if (use_sparse) {
            any_sparse = true;
            if (n_new_clamped > 0) any_sparse_pool_new = true;
        } else if (!unified_dense) {
            any_dense_legacy = true;
        }
        infos[bi] = .{
            .kv_pos = kv_pos,
            .total_kv = total_kv,
            .tail_len = tail_len,
            .nb_cached = nb_cached,
            .n_new = n_new,
            .rem = rem,
            .n_new_clamped = n_new_clamped,
            .nb_after = nb_after,
            .use_sparse = use_sparse,
            .block_topk = block_topk,
            .pool_k_dispatch = pkd,
            .direct_tail_write = direct_tail,
            .use_unified_dense = unified_dense,
        };
    }

    // 1. Shared Q/K/V/idx projections ONCE at M = B.
    var attn_cache: linear_dispatch.ActCache = .{};
    if (is_hint_attn) {
        try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.joined_qkvi.?, sc.attn_qkvi.?, &attn_cache, sc.lin_sc_h);
    } else {
        const k_raw_2d = try viewAs(sc.attn_k_raw.?, &.{ m, kv_tot }, .bfloat16);
        const v_raw_2d = try viewAs(sc.attn_v_raw.?, &.{ m, kv_tot }, .bfloat16);
        _ = try fc_dispatch.encodeGroup4Q8G64(dev, pcache, enc, .{
            .x_in = mixed,
            .m0 = .{ .w_q = f.q_proj.affine.w_q, .scales = f.q_proj.affine.scales, .biases = f.q_proj.affine.biases },
            .m1 = .{ .w_q = f.k_proj.affine.w_q, .scales = f.k_proj.affine.scales, .biases = f.k_proj.affine.biases },
            .m2 = .{ .w_q = f.v_proj.affine.w_q, .scales = f.v_proj.affine.scales, .biases = f.v_proj.affine.biases },
            .m3 = .{ .w_q = f.idx_qk.affine.w_q, .scales = f.idx_qk.affine.scales, .biases = f.idx_qk.affine.biases },
            .y0 = sc.attn_q_full.?,
            .y1 = k_raw_2d,
            .y2 = v_raw_2d,
            .y3 = sc.qsa_qk_raw,
        });
    }
    enc.memoryBarrierBuffers();

    // Plan per-pool-block groups for `turbonax#368` (commit) and `#372`/`#374` (score/select).
    const req_words = turbonax_qsa.many_requests.REQUEST_WORDS;
    const req_row_bytes: usize = req_words * @sizeOf(u32);
    const can_many_qsa_dims = canUseManyRequestsQsa(qsa_blk_sz, qsa_rope_dim);
    var has_any_check = false;
    for (0..slots.len) |bi| {
        if (group.checks(bi) or group.rows[bi] != 1) {
            has_any_check = true;
            break;
        }
    }
    var all_commit_eligible = !has_any_check and can_many_qsa_dims and is_hint_attn and
        sc.batched_attn_oq_bhsd != null and sc.batched_qsa_k_new != null and sc.batched_qsa_v_new != null and
        sc.batched_qsa_commit_table != null and sc.batched_qsa_acc_lens != null and sc.batched_qsa_path != null and
        (full_idx + 1) * slots.len <= @as(usize, @intCast(sc.batched_qsa_commit_table.?.shape[0]));
    var has_multi_commit_block = false;

    if (all_commit_eligible) {
        for (slots, 0..) |sl, bi| {
            const info = infos[bi];
            if (info.pool_k_dispatch == .legacy_pool_full_fallback or
                info.nb_cached != info.kv_pos / 4 or
                info.tail_len != info.kv_pos % 4 or
                info.n_new_clamped != info.n_new or
                full_idx >= sl.qsa_k_raw_tails.len or
                sl.qsa_k_raw_tails[full_idx].shape[0] < 4)
            {
                all_commit_eligible = false;
                break;
            }
            const kv_cap_u: u32 = @intCast(sl.kv_k_caches[full_idx].shape[2]);
            const pool_cap_u: u32 = @intCast(sl.qsa_k_pools[full_idx].shape[0]);
            const cap_eff = @min(kv_cap_u, pool_cap_u *| 4 +| 3);
            if (info.kv_pos + 1 > cap_eff) {
                all_commit_eligible = false;
                break;
            }
            if (sl.qsa_pool) |pb| {
                if (full_idx >= pb.kv_k_pools.len or full_idx >= pb.kv_v_pools.len or
                    full_idx >= pb.qsa_k_pools.len or full_idx >= pb.qsa_k_raw_tails.len or
                    pb.kv_k_pools[full_idx].shape[0] > @as(i32, @intCast(turbonax_qsa.many_requests.MAX_REQUESTS)))
                {
                    all_commit_eligible = false;
                    break;
                }
            }
        }
    }
    const pools = lists.pools[0..slots.len];
    if (all_commit_eligible) {
        for (slots, pools) |sl, *p| p.* = try .of(sl, full_idx);
        for (0..slots.len) |bi| {
            if (!QsaLayerPools.startsBlock(pools, bi)) has_multi_commit_block = true;
        }
    }
    const use_commit_requests = all_commit_eligible and has_multi_commit_block;

    const can_score = lists.can_score[0..slots.len];
    const slot_in_score_group = lists.in_score_group[0..slots.len];
    @memset(can_score, false);
    @memset(slot_in_score_group, false);
    const can_score_requests = can_many_qsa_dims and
        sc.qsa_ids.shape[1] == @as(i32, @intCast(turbonax_qsa.graphs.SELECT_F32_T512_K512_D11.topk)) and
        sc.batched_qsa_score_table != null and sc.batched_qsa_extra_table != null and
        sc.batched_qsa_vflags != null and sc.batched_qsa_gids != null and
        (full_idx + 1) * slots.len <= @as(usize, @intCast(sc.batched_qsa_score_table.?.shape[0]));
    if (can_score_requests and any_sparse) {
        for (slots, 0..) |sl, bi| {
            const info = infos[bi];
            if (!info.use_sparse or group.checks(bi) or group.rows[bi] != 1) continue;
            const pb = sl.qsa_pool orelse continue;
            if (full_idx >= pb.qsa_k_pools.len or full_idx >= pb.qsa_k_raw_tails.len) continue;
            const idx_pool = pb.qsa_k_pools[full_idx];
            const raw_tail = pb.qsa_k_raw_tails[full_idx];
            const pool_cap_u: u32 = @intCast(idx_pool.shape[1]);
            if (idx_pool.shape[0] > @as(i32, @intCast(turbonax_qsa.many_requests.MAX_REQUESTS)) or
                raw_tail.shape[1] < 4 or
                info.nb_after < turbonax_qsa.graphs.SELECT_F32_T512_K512_D11.topk or
                info.nb_after > turbonax_qsa.verify_score_decode.MAX_NB_HIST or
                info.nb_after > pool_cap_u)
            {
                continue;
            }
            can_score[bi] = true;
        }
    }
    var n_score_groups: usize = 0;
    var n_score_reqs: usize = 0;
    for (slots, 0..) |sl, bi| {
        if (!can_score[bi]) continue;
        const own = sl.qsa_pool.?;
        const from = n_score_reqs;
        var max_nb: u32 = 0;
        for (slots[bi..], bi..) |other, i| {
            if (!can_score[i] or other.qsa_pool.?.block_id != own.block_id) continue;
            can_score[i] = false;
            slot_in_score_group[i] = true;
            lists.score_reqs[n_score_reqs] = .{
                .place = other.qsa_pool.?.place,
                .row0 = group.first[i],
                .rows = 1,
                .pos = infos[i].nb_after * 4,
            };
            lists.score_extras[n_score_reqs] = 0;
            max_nb = @max(max_nb, infos[i].nb_after);
            n_score_reqs += 1;
        }
        // One request alone in its block takes the launches for one request.
        if (n_score_reqs - from < 2) {
            slot_in_score_group[bi] = false;
            n_score_reqs = from;
            continue;
        }
        const reqs = lists.score_reqs[from..n_score_reqs];
        const extras = lists.score_extras[from..n_score_reqs];
        if (turbonax_qsa.many_requests.selectRequestsSplit(reqs, extras) and sc.qsa_select_split_local == null) return error.InvalidShape;
        lists.score_groups[n_score_groups] = .{
            .idx_pool = own.qsa_k_pools[full_idx],
            .raw_tail = own.qsa_k_raw_tails[full_idx],
            .reqs = reqs,
            .extras = extras,
            .max_nb = max_nb,
        };
        n_score_groups += 1;
    }
    const any_score_group = n_score_groups > 0;
    const score_specs = lists.score_specs[0..n_score_groups];
    var any_solo_sparse = false;
    for (slots, 0..) |_, bi| {
        if (infos[bi].use_sparse and !slot_in_score_group[bi]) {
            any_solo_sparse = true;
            break;
        }
    }

    const stridedView3d = struct {
        fn make(src: qs.Tensor, dims: [3]i32, strides: [3]i64) qs.Tensor {
            var v = src;
            v.ndim = 3;
            v.shape = .{ dims[0], dims[1], dims[2], 0, 0, 0, 0, 0 };
            v.strides = .{ strides[0], strides[1], strides[2], 0, 0, 0, 0, 0 };
            return v;
        }
    }.make;

    // 2. Wave A: Q/K norm + RoPE + KV prep (1 launch at S=B when `#368` active, else per-slot 1-row).
    const q_rot_row_bytes: usize = @as(usize, hq) * @as(usize, hd) * @sizeOf(u16);
    const qsa_q_row_bytes: usize = @as(usize, qsa_nh) * @as(usize, qsa_hd) * @sizeOf(u16);
    const k_raw_row_bytes: usize = @as(usize, qsa_hd) * @sizeOf(u16);
    const qkvi_row_bytes: usize = 9856 * @sizeOf(u16);
    const ang_row_bytes: usize = 64 * @sizeOf(f32);
    const q_full_row_bytes: usize = @as(usize, @intCast(q_tot * 2)) * @sizeOf(u16);
    const kv_row_bytes: usize = @as(usize, @intCast(kv_tot)) * @sizeOf(u16);
    const qsa_qk_row_bytes: usize = @as(usize, @intCast(qsa_qk_dim)) * @sizeOf(u16);
    const gate_row_bytes: usize = @as(usize, @intCast(q_tot)) * @sizeOf(u16);

    if (use_commit_requests) {
        const prep_chunks = try encodeQsaAttnPrepJoinedDirectKvBatched(dev, pcache, enc, .{
            .j_all = sc.attn_qkvi.?,
            .qw = f.q_norm,
            .kw = f.k_norm,
            .iqw = f.idx_q_norm,
            .angles = sc.attn_rope_angles.?,
            .oq = sc.batched_attn_oq_bhsd.?,
            .kv_k_cache = sc.batched_qsa_k_new.?,
            .kv_v_cache = sc.batched_qsa_v_new.?,
            .ok_raw = sc.qsa_k_raw,
            .oq_idx = sc.qsa_q_rot,
            .kv_write_off = 0,
            .eps = cfg.rms_norm_eps,
        }, batched_q_rot, batched_qsa_q);
        meta.qsa_prep_chunks_max = @max(meta.qsa_prep_chunks_max, prep_chunks);
    } else {
        for (slots, 0..) |sl, bi| {
            const info = infos[bi];
            const row: usize = group.first[bi];
            const n: i32 = @intCast(group.rows[bi]);
            // A check puts its keys and values beside the cache, for the commit.
            const cand: ?*const spec_decode.VerifyCaptureState = if (group.checks(bi)) &sl.verify_capture.? else null;
            const cand_dims = [_]i32{ 1, @intCast(bctx.hkv), n, @intCast(hd) };
            const kv_k_dst = if (cand) |vc| try viewAs(vc.attn_cand_k[full_idx], &cand_dims, .bfloat16) else sl.kv_k_caches[full_idx];
            const kv_v_dst = if (cand) |vc| try viewAs(vc.attn_cand_v[full_idx], &cand_dims, .bfloat16) else sl.kv_v_caches[full_idx];
            const q_rot_bi = try viewAs(try batched_q_rot.advanceBytes(row * q_rot_row_bytes), &.{ 1, @intCast(hq), n, @intCast(hd) }, .bfloat16);
            const qsa_q_bi = try viewAs(try batched_qsa_q.advanceBytes(row * qsa_q_row_bytes), &.{ 1, @intCast(qsa_nh), n, @intCast(qsa_hd) }, .bfloat16);
            const k_raw_dst_bi: qs.Tensor = if (cand) |vc|
                try viewAs(vc.attn_cand_kraw[full_idx], &.{ n, @intCast(qsa_hd) }, .bfloat16)
            else if (info.direct_tail_write)
                try viewAs(try sl.qsa_k_raw_tails[full_idx].advanceBytes(@as(usize, info.tail_len) * k_raw_row_bytes), &.{ 1, @intCast(qsa_hd) }, .bfloat16)
            else
                try viewAs(try sc.qsa_k_raw.advanceBytes(row * k_raw_row_bytes), &.{ 1, @intCast(qsa_hd) }, .bfloat16);

            if (is_hint_attn) {
                const qkvi_bi = try viewAs(try sc.attn_qkvi.?.advanceBytes(row * qkvi_row_bytes), &.{ n, 9856 }, .bfloat16);
                const ang_bi = try viewAs(try sc.attn_rope_angles.?.advanceBytes(row * ang_row_bytes), &.{ n, 64 }, .float32);
                _ = try fc_dispatch.encodeQsaAttnPrepJoinedDirectKv(dev, pcache, enc, .{
                    .j_all = qkvi_bi,
                    .qw = f.q_norm,
                    .kw = f.k_norm,
                    .iqw = f.idx_q_norm,
                    .angles = ang_bi,
                    .oq = q_rot_bi,
                    .kv_k_cache = kv_k_dst,
                    .kv_v_cache = kv_v_dst,
                    .ok_raw = k_raw_dst_bi,
                    .oq_idx = qsa_q_bi,
                    .kv_write_off = if (cand == null) info.kv_pos else 0,
                    .eps = cfg.rms_norm_eps,
                });
            } else {
                const q_full_bi = try viewAs(try sc.attn_q_full.?.advanceBytes(bi * q_full_row_bytes), &.{ 1, q_tot * 2 }, .bfloat16);
                const k_raw_bi = try viewAs(try sc.attn_k_raw.?.advanceBytes(bi * kv_row_bytes), &.{ 1, kv_tot }, .bfloat16);
                const v_raw_bi = try viewAs(try sc.attn_v_raw.?.advanceBytes(bi * kv_row_bytes), &.{ 1, kv_tot }, .bfloat16);
                const gate_sig_bi = try viewAs(try sc.attn_q_gate.?.advanceBytes(bi * gate_row_bytes), &.{ 1, q_tot }, .bfloat16);
                const idx_qk_bi = try viewAs(try sc.qsa_qk_raw.advanceBytes(bi * qsa_qk_row_bytes), &.{ 1, qsa_qk_dim }, .bfloat16);
                _ = try turbonax_qsa.encodeOq4ePrepQk(dev, pcache.raw, enc, .{
                    .q_proj = q_full_bi,
                    .k_proj = k_raw_bi,
                    .v_proj = v_raw_bi,
                    .q_scale = f.q_norm_f32.?,
                    .k_scale = f.k_norm_f32.?,
                    .inv_freq = weights.attn_rope_inv_freq_f32.?,
                    .queries = q_rot_bi,
                    .kv_k_cache = kv_k_dst,
                    .kv_v_cache = kv_v_dst,
                    .gate_sig = gate_sig_bi,
                    .kv_pos = info.kv_pos,
                    .eps = cfg.rms_norm_eps,
                });
                if (info.use_sparse) {
                    _ = try fc_dispatch.encodeQsaPrepIdxQ(dev, pcache, enc, .{
                        .qk = try viewAs(idx_qk_bi, &.{ 1, 1, qsa_qk_dim }, .bfloat16),
                        .q_norm = f.idx_q_norm,
                        .pos = sc.qsa_pos_i32.?,
                        .out = qsa_q_bi,
                        .rope_dims = 64,
                        .rope_theta = cfg.rope_theta,
                        .eps = cfg.rms_norm_eps,
                        .use_offset = true,
                        .offset = @intCast(info.kv_pos),
                    });
                }
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, idx_qk_bi, k_raw_dst_bi, 1, qsa_nh + 1, qsa_nh, 1, qsa_hd);
            }
        }
    }
    telemetry.record(.kv_append);
    enc.memoryBarrierBuffers();

    // 3. Wave B: Pooled `#368` KV+PoolK commit (concurrent with `[1,H,B,D]` -> `[B,H,1,D]` transpose) or per-slot PoolK.
    if (use_commit_requests) {
        const oq_src = stridedView3d(
            sc.batched_attn_oq_bhsd.?,
            .{ m, @intCast(hq), @intCast(hd) },
            .{ @as(i64, @intCast(hd)), @as(i64, m) * @as(i64, @intCast(hd)), 1 },
        );
        const oq_dst = try viewAs(batched_q_rot, &.{ m, @intCast(hq), @intCast(hd) }, .bfloat16);
        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, oq_src, oq_dst);
        if (any_solo_sparse) {
            const qsa_q_src = stridedView3d(
                sc.qsa_q_rot,
                .{ m, @intCast(qsa_nh), @intCast(qsa_hd) },
                .{ @as(i64, @intCast(qsa_hd)), @as(i64, m) * @as(i64, @intCast(qsa_hd)), 1 },
            );
            const qsa_q_dst = try viewAs(batched_qsa_q, &.{ m, @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16);
            try qs_ops.ops.copyStrided(dev, pcache.raw, enc, qsa_q_src, qsa_q_dst);
        }
        var n_commit: usize = 0;
        for (pools, 0..) |own, bi| {
            if (!QsaLayerPools.startsBlock(pools, bi)) continue;
            const from = n_commit;
            for (pools[bi..], bi..) |p, i| {
                if (p.block != own.block) continue;
                lists.commit_reqs[n_commit] = .{ .place = p.place, .row0 = @intCast(i), .rows = 1, .pos = infos[i].kv_pos };
                n_commit += 1;
            }
            const reqs = lists.commit_reqs[from..n_commit];
            const tbl_g = try viewAs(
                try sc.batched_qsa_commit_table.?.advanceBytes((full_idx * slots.len + from) * req_row_bytes),
                &.{ @intCast(reqs.len), @intCast(req_words) },
                .uint32,
            );
            try fc_dispatch.encodeQsaCommitRequests(dev, pcache, enc, .{
                .requests = reqs,
                .table = tbl_g,
                .acc_lens = sc.batched_qsa_acc_lens.?,
                .path = sc.batched_qsa_path.?,
                .k_new = sc.batched_qsa_k_new.?,
                .v_new = sc.batched_qsa_v_new.?,
                .k_raw = sc.qsa_k_raw,
                .norm_w = f.idx_k_norm,
                .k_pool = own.k,
                .v_pool = own.v,
                .idx_pool = own.idx,
                .raw_tail = own.tail,
                .eps = cfg.rms_norm_eps,
                .rope_theta = cfg.rope_theta,
            });
            meta.qsa_commit_requests_launches += 1;
        }
        enc.memoryBarrierBuffers();
    } else {
        for (slots, 0..) |sl, bi| {
            if (group.checks(bi)) continue;
            const info = infos[bi];
            const k_raw_bi = try viewAs(try sc.qsa_k_raw.advanceBytes(group.first[bi] * k_raw_row_bytes), &.{ 1, @intCast(qsa_hd) }, .bfloat16);
            switch (info.pool_k_dispatch) {
                .unified_with_tail => {
                    _ = try fc_dispatch.encodeQsaPoolKPrepWithTail(dev, pcache, enc, .{
                        .raw_tail = sl.qsa_k_raw_tails[full_idx],
                        .k_raw = k_raw_bi,
                        .norm_w = f.idx_k_norm,
                        .k_pool = sl.qsa_k_pools[full_idx],
                        .t_len = info.tail_len,
                        .k_commit = 1,
                        .ratio = qsa_blk_sz,
                        .nb_cached = info.nb_cached,
                        .rope_dims = qsa_rope_dim,
                        .pos_base = 0,
                        .eps = cfg.rms_norm_eps,
                        .rope_theta = cfg.rope_theta,
                    });
                },
                .tail_copy_only => {
                    if (!info.direct_tail_write and info.rem > 0 and full_idx < sl.qsa_k_raw_tails.len) {
                        const tail_dst = try viewAs(try sl.qsa_k_raw_tails[full_idx].advanceBytes(@as(usize, info.tail_len) * k_raw_row_bytes), &.{ 1, @intCast(qsa_hd) }, .bfloat16);
                        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, k_raw_bi, tail_dst);
                    }
                },
                .legacy_pool_full_fallback => {
                    // Capacity-clamped tail: save remaining raw tail if any.
                    if (info.rem > 0 and full_idx < sl.qsa_k_raw_tails.len) {
                        const tail_dst = try viewAs(sl.qsa_k_raw_tails[full_idx], &.{ 1, @intCast(qsa_hd) }, .bfloat16);
                        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, k_raw_bi, tail_dst);
                    }
                },
            }
        }
        if (any_score_group) {
            const qsa_q_src = stridedView3d(
                batched_qsa_q,
                .{ @intCast(qsa_nh), m, @intCast(qsa_hd) },
                .{ @as(i64, @intCast(qsa_hd)), @as(i64, @intCast(qsa_nh)) * @as(i64, @intCast(qsa_hd)), 1 },
            );
            const qsa_q_dst = try viewAs(sc.qsa_q_rot, &.{ @intCast(qsa_nh), m, @intCast(qsa_hd) }, .bfloat16);
            try qs_ops.ops.copyStrided(dev, pcache.raw, enc, qsa_q_src, qsa_q_dst);
        }
        if (any_sparse_pool_new or any_score_group) enc.memoryBarrierBuffers();
    }

    // 4. Wave C: Per-slot SDPA + pooled `#372` Score/Select (mixed dense + sparse slots supported simultaneously!).
    const out_act_buf: qs.Tensor = if (is_hint_attn) sc.lin_sc_attn.rot_bf16.? else sc.attn_gated.?;
    const out_act_row_bytes: usize = @as(usize, @intCast(q_tot)) * @sizeOf(u16);
    const ids_stride_bytes: usize = @as(usize, @intCast(sc.qsa_ids.shape[1])) * @sizeOf(i32);
    const split_local_stride_bytes: usize = @as(usize, turbonax_qsa.SELECT_SPLIT_G * turbonax_qsa.SELECT_SPLIT_TOPK) * @sizeOf(i32);
    const pacc_slot_bytes: usize = @as(usize, 16) * @as(usize, turbonax_qsa.graphs.DECODE_NS_65) * 256 * @sizeOf(f32);
    const pml_slot_bytes: usize = @as(usize, 16) * @as(usize, turbonax_qsa.graphs.DECODE_NS_65) * 2 * @sizeOf(f32);
    const sdpa_blks: usize = if (sc.oq4e_sdpa_maxs) |mx| @intCast(mx.shape[2]) else 32;
    const sdpa_ms_row_bytes: usize = 16 * sdpa_blks * @sizeOf(f32);
    const sdpa_third_blks: usize = if (sc.oq4e_sdpa_p2_partials) |p2| @intCast(p2.shape[2]) else 64;
    const sdpa_third_row_bytes: usize = 16 * sdpa_third_blks * 256 * @sizeOf(u16);

    // Assign disjoint, 16-byte-aligned score buffer slices inside `verify_scores_f32` (`[1, B, qsa_nb + 8]`).
    var score_byte_cursor: usize = 0;
    var score_table_row_off: usize = full_idx * slots.len;
    if (any_score_group) {
        const qsa_q_4d = try viewAs(sc.qsa_q_rot, &.{ 1, 4, m, 128 }, .bfloat16);
        const k_raw_2d_qsa = try viewAs(sc.qsa_k_raw, &.{ m, 128 }, .bfloat16);
        const ids_2d = try viewAs(sc.qsa_ids, &.{ m, @intCast(turbonax_qsa.graphs.SELECT_F32_T512_K512_D11.topk) }, .int32);
        for (lists.score_groups[0..n_score_groups], score_specs) |*sg, *spec| {
            const count = sg.reqs.len;
            const nb_max_g: u32 = (sg.max_nb + 3) & ~@as(u32, 3);
            const scores_g = try viewAs(
                try sc.verify_scores_f32.?.advanceBytes(score_byte_cursor),
                &.{ @intCast(count), 1, @intCast(nb_max_g) },
                .float32,
            );
            score_byte_cursor += count * @as(usize, nb_max_g) * @sizeOf(f32);
            const tbl_g = try viewAs(
                try sc.batched_qsa_score_table.?.advanceBytes(score_table_row_off * req_row_bytes),
                &.{ @intCast(count), @intCast(req_words) },
                .uint32,
            );
            const ext_g = try viewAs(
                try sc.batched_qsa_extra_table.?.advanceBytes(score_table_row_off * @sizeOf(u32)),
                &.{@intCast(count)},
                .uint32,
            );
            score_table_row_off += count;
            const local_ids_g = try selectRequestsLocalIdsView(sg.reqs, sg.extras, m, sc.qsa_select_split_local);
            spec.* = .{
                .requests = sg.reqs,
                .extra_blocks = sg.extras,
                .table = tbl_g,
                .extra_table = ext_g,
                .q = qsa_q_4d,
                .k_raw = k_raw_2d_qsa,
                .norm_w = f.idx_k_norm,
                .idx_pool = sg.idx_pool,
                .raw_tail = sg.raw_tail,
                .vflags = sc.batched_qsa_vflags.?,
                .gids = sc.batched_qsa_gids.?,
                .scores = scores_g,
                .ids = ids_2d,
                .local_ids = local_ids_g,
                .rope_dims = 64,
                .eps = cfg.rms_norm_eps,
                .rope_theta = cfg.rope_theta,
            };
        }
    }
    const solo_score_off = lists.solo_score_off;
    for (slots, 0..) |_, bi| {
        if (infos[bi].use_sparse and !slot_in_score_group[bi]) {
            solo_score_off[bi] = score_byte_cursor;
            const nb_aligned: usize = (infos[bi].nb_after + 3) & ~@as(u32, 3);
            score_byte_cursor += @as(usize, group.rows[bi]) * nb_aligned * @sizeOf(f32);
        }
    }

    // Sub-wave C1: Dense slots run SDPA; sparse slots run `#372` ScoreRequests or solo ScoreDecode concurrently.
    for (slots, 0..) |sl, bi| {
        const info = infos[bi];
        const kv_k_dst = sl.kv_k_caches[full_idx];
        const kv_v_dst = sl.kv_v_caches[full_idx];
        const row: usize = group.first[bi];
        const n: i32 = @intCast(group.rows[bi]);
        const cand: ?*const spec_decode.VerifyCaptureState = if (group.checks(bi)) &sl.verify_capture.? else null;
        const cand_dims = [_]i32{ 1, @intCast(bctx.hkv), n, @intCast(hd) };
        const cand_k: ?qs.Tensor = if (cand) |vc| try viewAs(vc.attn_cand_k[full_idx], &cand_dims, .bfloat16) else null;
        const cand_v: ?qs.Tensor = if (cand) |vc| try viewAs(vc.attn_cand_v[full_idx], &cand_dims, .bfloat16) else null;
        const q_rot_bi = try viewAs(try batched_q_rot.advanceBytes(row * q_rot_row_bytes), &.{ 1, @intCast(hq), n, @intCast(hd) }, .bfloat16);
        const out_bi = try viewAs(try out_act_buf.advanceBytes(row * out_act_row_bytes), &.{ n, q_tot }, .bfloat16);
        if (!info.use_sparse) {
            if (info.use_unified_dense) {
                const maxs_bi = try viewAs(try sc.oq4e_sdpa_maxs.?.advanceBytes(row * sdpa_ms_row_bytes), &.{ n, 16, @intCast(sdpa_blks) }, .float32);
                const sums_bi = try viewAs(try sc.oq4e_sdpa_sums.?.advanceBytes(row * sdpa_ms_row_bytes), &.{ n, 16, @intCast(sdpa_blks) }, .float32);
                const third_bi = try sc.oq4e_sdpa_p2_partials.?.advanceBytes(row * sdpa_third_row_bytes);
                const p1_bi = try viewAs(third_bi, &.{ n, 16, 32, 256 }, .float32);
                const p2_bi = try viewAs(third_bi, &.{ n, 16, @intCast(sdpa_third_blks), 256 }, .bfloat16);
                if (is_hint_attn) {
                    const qkvi_bi = try viewAs(try sc.attn_qkvi.?.advanceBytes(row * qkvi_row_bytes), &.{ n, 9856 }, .bfloat16);
                    _ = try fc_dispatch.encodeQsaDenseSdpaUnified(dev, pcache, enc, .{
                        .queries = q_rot_bi,
                        .kv_k_cache = kv_k_dst,
                        .kv_v_cache = kv_v_dst,
                        .k_cand = cand_k,
                        .v_cand = cand_v,
                        .kv_pos = info.kv_pos,
                        .gate_in = qkvi_bi,
                        .x_rot = out_bi,
                        .n_keys = info.total_kv,
                        .scale = sdpa_scale,
                        .epilogue = .fwht256_rot,
                        .gate_mode = .raw_exact_exp,
                        .scratch = .{ .maxs = maxs_bi, .sums = sums_bi, .p1_outs = p1_bi },
                    });
                } else {
                    const gate_sig_bi = try viewAs(try sc.attn_q_gate.?.advanceBytes(row * gate_row_bytes), &.{ 1, q_tot }, .bfloat16);
                    _ = try fc_dispatch.encodeQsaDenseSdpaUnified(dev, pcache, enc, .{
                        .queries = q_rot_bi,
                        .kv_k_cache = kv_k_dst,
                        .kv_v_cache = kv_v_dst,
                        .gate_in = gate_sig_bi,
                        .out = out_bi,
                        .n_keys = info.total_kv,
                        .scale = sdpa_scale,
                        .epilogue = .bf16,
                        .gate_mode = .pre_sigmoid_bf16,
                        .scratch = .{ .maxs = maxs_bi, .sums = sums_bi, .p1_outs = p1_bi, .p2_partials = p2_bi },
                    });
                }
            } else if (cand != null) {
                _ = try qwen4_model.dispatch.encodeDenseSdpaTreeD256(dev, pcache.raw, enc, .{
                    .q = q_rot_bi,
                    .k_hist = kv_k_dst,
                    .v_hist = kv_v_dst,
                    .k_cand = cand_k.?,
                    .v_cand = cand_v.?,
                    .anc_masks = try rowsAs(sc.verify_qsa_ancb.?, @intCast(row), &.{n}, .uint32),
                    .out = try viewAs(try batched_sdpa.advanceBytes(row * q_rot_row_bytes), &.{ 1, @intCast(hq), n, @intCast(hd) }, .bfloat16),
                    .kv_pos = info.kv_pos,
                    .scale = sdpa_scale,
                });
            } else {
                const sdpa_bi = try viewAs(try batched_sdpa.advanceBytes(row * q_rot_row_bytes), &.{ 1, @intCast(hq), 1, @intCast(hd) }, .bfloat16);
                try qs_ops.ops.sdpa(dev, pcache.raw, enc, q_rot_bi, sliceKvActive(kv_k_dst, @intCast(info.total_kv)), sliceKvActive(kv_v_dst, @intCast(info.total_kv)), sdpa_bi, sdpa_scale, true, info.kv_pos, .mlx);
            }
        } else if (!slot_in_score_group[bi]) {
            const qsa_q_bi = try viewAs(try batched_qsa_q.advanceBytes(row * qsa_q_row_bytes), &.{ 1, @intCast(qsa_nh), n, @intCast(qsa_hd) }, .bfloat16);
            const scores_bi = try viewAs(try sc.verify_scores_f32.?.advanceBytes(solo_score_off[bi]), &.{ 1, n, @intCast(info.nb_after) }, .float32);
            if (cand != null and info.n_new > 0) {
                const t = try groupScoreTables(&sc, group, bi, info.n_new, qsa_blk_sz);
                _ = try turbonax_qsa.encodeScoreDecodeExtra(dev, pcache.raw, enc, .{
                    .q = qsa_q_bi,
                    .pool = try viewAs(sl.qsa_k_pools[full_idx], &.{ 1, @intCast(info.nb_cached), 128 }, .bfloat16),
                    .tail = try viewAs(sl.qsa_k_raw_tails[full_idx], &.{ 1, @intCast(@max(info.tail_len, 1)), 128 }, .bfloat16),
                    .kraw = try viewAs(cand.?.attn_cand_kraw[full_idx], &.{ 1, n, 128 }, .bfloat16),
                    .knorm = f.idx_k_norm,
                    .gids = t.gids,
                    .vflags = t.vflags,
                    .out = scores_bi,
                    .nb_hist = info.nb_cached,
                    .n_extra = info.n_new,
                    .ratio = qsa_blk_sz,
                    .n_htail = info.tail_len,
                    .rope_dims = 64,
                    .abs_blk0 = @intCast(info.nb_cached * qsa_blk_sz),
                    .rope_theta = cfg.rope_theta,
                    .eps = cfg.rms_norm_eps,
                });
                continue;
            }
            const pool_bi = try viewAs(sl.qsa_k_pools[full_idx], &.{ 1, @intCast(info.nb_after), 128 }, .bfloat16);
            _ = try turbonax_qsa.encodeScoreDecode(dev, pcache.raw, enc, .{
                .q = qsa_q_bi,
                .pool = pool_bi,
                .out = scores_bi,
            });
        }
    }
    for (score_specs) |spec| try fc_dispatch.encodeQsaScoreRequests(dev, pcache, enc, spec);

    if (any_dense_legacy or any_sparse) {
        enc.memoryBarrierBuffers();
        // Finish dense legacy gate epilogue concurrently with `#372` SelectRequests and solo SelectAuto.
        for (slots, 0..) |sl, bi| {
            const info = infos[bi];
            const row: usize = group.first[bi];
            const n: i32 = @intCast(group.rows[bi]);
            const out_bi = try viewAs(try out_act_buf.advanceBytes(row * out_act_row_bytes), &.{ n, q_tot }, .bfloat16);
            if (!info.use_sparse and !info.use_unified_dense) {
                const sdpa_bi = try viewAs(try batched_sdpa.advanceBytes(row * q_rot_row_bytes), &.{ 1, @intCast(hq), n, @intCast(hd) }, .bfloat16);
                if (is_hint_attn) {
                    const qkvi_bi = try viewAs(try sc.attn_qkvi.?.advanceBytes(row * qkvi_row_bytes), &.{ n, 9856 }, .bfloat16);
                    _ = try fc_dispatch.encodeQsaAttnGateEpilogue(dev, pcache, enc, .{
                        .attn_out = sdpa_bi,
                        .gate_in = qkvi_bi,
                        .x_rot = out_bi,
                        .epilogue = .fwht256_rot,
                        .gate_mode = .raw_exact_exp,
                    });
                } else {
                    const gate_sig_bi = try viewAs(try sc.attn_q_gate.?.advanceBytes(row * gate_row_bytes), &.{ 1, q_tot }, .bfloat16);
                    _ = try fc_dispatch.encodeQsaAttnGateEpilogue(dev, pcache, enc, .{
                        .attn_out = sdpa_bi,
                        .gate_in = gate_sig_bi,
                        .out = out_bi,
                        .epilogue = .bf16,
                        .gate_mode = .pre_sigmoid_bf16,
                    });
                }
            } else if (info.use_sparse and !slot_in_score_group[bi]) {
                const scores_bi = try viewAs(try sc.verify_scores_f32.?.advanceBytes(solo_score_off[bi]), &.{ 1, n, @intCast(info.nb_after) }, .float32);
                const ids_bi = try viewAs(try sc.qsa_ids.advanceBytes(row * ids_stride_bytes), &.{ 1, n, @intCast(info.block_topk) }, .int32);
                const split_local_bi: ?qs.Tensor = if (turbonax_qsa.shouldUseSplitSelect(.float32, group.rows[bi], info.nb_after, info.block_topk))
                    try viewAs(try sc.qsa_select_split_local.?.advanceBytes(row * split_local_stride_bytes), &.{ 1, n, @intCast(turbonax_qsa.SELECT_SPLIT_G * turbonax_qsa.SELECT_SPLIT_TOPK) }, .int32)
                else
                    null;
                _ = try fc_dispatch.encodeQsaSelectAuto(dev, pcache, enc, .{
                    .scores = scores_bi,
                    .ids = ids_bi,
                    .local_ids = split_local_bi,
                    // In a check, every block is allowed: the scores of the unfinished ones are -inf.
                    .q_offset = @intCast(if (group.checks(bi)) info.nb_after * qsa_blk_sz else sl.kv_pos),
                    .ratio = 4,
                    .policy = .f32_t512_k512_d11,
                });
            }
        }
        for (score_specs) |spec| {
            try fc_dispatch.encodeQsaSelectRequests(dev, pcache, enc, spec);
            meta.qsa_score_select_requests_launches += 1;
        }
    }

    if (any_sparse) {
        enc.memoryBarrierBuffers();
        // Sub-wave C3: Sparse DecodeParts concurrently across all sparse slots.
        const dec_plans = lists.dec_plans;
        const check_splits = lists.check_splits;
        for (slots, 0..) |sl, bi| {
            const info = infos[bi];
            if (!info.use_sparse) continue;
            const row: usize = group.first[bi];
            const n: i32 = @intCast(group.rows[bi]);
            const q_rot_bi = try viewAs(try batched_q_rot.advanceBytes(row * q_rot_row_bytes), &.{ 1, @intCast(hq), n, @intCast(hd) }, .bfloat16);
            const ids_bi = try viewAs(try sc.qsa_ids.advanceBytes(row * ids_stride_bytes), &.{ 1, n, @intCast(info.block_topk) }, .int32);
            if (group.checks(bi)) {
                const vc = &sl.verify_capture.?;
                const cand_dims = [_]i32{ 1, @intCast(bctx.hkv), n, @intCast(hd) };
                const plan = try turbonax_qsa.QsaDecodeTreeSplitPlan.init(info.kv_pos, group.rows[bi], group.rows[bi], info.nb_after, false, info.block_topk, qsa_blk_sz);
                check_splits[bi] = plan.n_splits;
                _ = try turbonax_qsa.encodeDecodePartsTree(dev, pcache.raw, enc, .{
                    .q = q_rot_bi,
                    .k = sl.kv_k_caches[full_idx],
                    .v = sl.kv_v_caches[full_idx],
                    .nk = try viewAs(vc.attn_cand_k[full_idx], &cand_dims, .bfloat16),
                    .nv = try viewAs(vc.attn_cand_v[full_idx], &cand_dims, .bfloat16),
                    .blocks = ids_bi,
                    .ancb = try rowsAs(sc.verify_qsa_ancb.?, @intCast(row), &.{n}, .uint32),
                    .pacc = try viewAs(try sc.verify_qsa_pacc.?.advanceBytes(row * pacc_slot_bytes), &.{ n, 16, @intCast(plan.n_splits), 256 }, .float32),
                    .pml = try viewAs(try sc.verify_qsa_pml.?.advanceBytes(row * pml_slot_bytes), &.{ n, 16, @intCast(plan.n_splits), 2 }, .float32),
                    .scale = sdpa_scale,
                    .plan = plan,
                });
                continue;
            }
            dec_plans[bi] = try turbonax_qsa.QsaDecodeSplitPlan.init(info.total_kv, 512, 4);
            const pacc_bi = try viewAs(try sc.verify_qsa_pacc.?.advanceBytes(row * pacc_slot_bytes), &.{ 16, @intCast(dec_plans[bi].n_splits), 256 }, .float32);
            const pml_bi = try viewAs(try sc.verify_qsa_pml.?.advanceBytes(row * pml_slot_bytes), &.{ 16, @intCast(dec_plans[bi].n_splits), 2 }, .float32);
            _ = try fc_dispatch.encodeQsaDecodeParts(dev, pcache, enc, .{
                .q = q_rot_bi,
                .k = sl.kv_k_caches[full_idx],
                .v = sl.kv_v_caches[full_idx],
                .blocks = ids_bi,
                .pacc = pacc_bi,
                .pml = pml_bi,
                .scale = sdpa_scale,
                .plan = dec_plans[bi],
            });
        }
        enc.memoryBarrierBuffers();
        // Sub-wave C4: Sparse DecodeMergeGate concurrently across all sparse slots.
        for (slots, 0..) |_, bi| {
            const info = infos[bi];
            if (!info.use_sparse) continue;
            const row: usize = group.first[bi];
            const n: i32 = @intCast(group.rows[bi]);
            const pacc_at = try sc.verify_qsa_pacc.?.advanceBytes(row * pacc_slot_bytes);
            const pml_at = try sc.verify_qsa_pml.?.advanceBytes(row * pml_slot_bytes);
            const checks = group.checks(bi);
            const pacc_bi = if (checks)
                try viewAs(pacc_at, &.{ n, 16, @intCast(check_splits[bi]), 256 }, .float32)
            else
                try viewAs(pacc_at, &.{ 16, @intCast(dec_plans[bi].n_splits), 256 }, .float32);
            const pml_bi = if (checks)
                try viewAs(pml_at, &.{ n, 16, @intCast(check_splits[bi]), 2 }, .float32)
            else
                try viewAs(pml_at, &.{ 16, @intCast(dec_plans[bi].n_splits), 2 }, .float32);
            const out_bi = try viewAs(try out_act_buf.advanceBytes(row * out_act_row_bytes), &.{ n, q_tot }, .bfloat16);
            if (is_hint_attn) {
                const qkvi_bi = try viewAs(try sc.attn_qkvi.?.advanceBytes(row * qkvi_row_bytes), &.{ n, 9856 }, .bfloat16);
                _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
                    .pacc = pacc_bi,
                    .pml = pml_bi,
                    .gate_in = qkvi_bi,
                    .x_rot = out_bi,
                    .epilogue = .fwht256_rot,
                    .gate_mode = .raw_exact_exp,
                });
            } else {
                const gate_sig_bi = try viewAs(try sc.attn_q_gate.?.advanceBytes(bi * gate_row_bytes), &.{ 1, q_tot }, .bfloat16);
                _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
                    .pacc = pacc_bi,
                    .pml = pml_bi,
                    .gate_in = gate_sig_bi,
                    .out = out_bi,
                    .epilogue = .bf16,
                    .gate_mode = .pre_sigmoid_bf16,
                });
            }
        }
    }
    telemetry.record(.qsa_attn);
    enc.memoryBarrierBuffers();

    // 5. Shared `o_proj` ONCE at M = B.
    if (is_hint_attn) {
        try encodeGroupOutProj(dev, pcache, enc, out_act_buf, f.o_proj, br_out, prep_b.group_dense);
    } else {
        telemetry.record(.sigtab_gate);
        _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
            .x_in = out_act_buf,
            .w_q = f.o_proj.affine.w_q,
            .scales = f.o_proj.affine.scales,
            .biases = f.o_proj.affine.biases,
            .y_out = br_out,
        });
        telemetry.record(.affine_small_m);
    }
    enc.memoryBarrierBuffers();
    st.full_idx += 1;
}

/// Encodes a batched Metal decode step for 2 or more requests into an active encoder:
/// - Shared weights run ONCE at `M = B` (`HINT8`/`HINTv2` dense trunk chunks `13..16` at `<= 12`).
/// - Per-slot `PLE`, `GDN`, and `Full-Attn/QSA` launch `B` concurrent 1-row dispatches with zero
///   inter-slot barriers, supporting independent `kv_pos` (including mixed dense + sparse slots).
pub fn encodeBatchedDecodeStepIntoEncoder(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    ctx_opt: ?*qs.Context,
    step_opt: ?*gpu_step.StepScope,
    scratch: *qs.Arena,
    prep_b: *const PreparedBatchedDecodeStep,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    slots: []const *SlotDataflowState,
    lm_mode: BatchedDecodeLmMode,
    telemetry: *telemetry_mod.CallTelemetry,
) DataflowError!BatchedDecodeMeta {
    if (step_opt) |stp| {
        if (enc != &stp.enc) return error.InvalidShape;
    }
    if (slots.len != prep_b.group.rows.len) return error.InvalidShape;

    const m_u32 = prep_b.m_u32;
    const m: i32 = @intCast(m_u32);
    const h_u32: u32 = cfg.hidden_size;
    const h: i32 = @intCast(h_u32);
    const hc_u32: u32 = @max(cfg.hc_count, 1);
    const hc: i32 = @intCast(hc_u32);
    const kh: i32 = hc * h;
    const lr: i32 = @intCast(cfg.hc_lowrank);
    const vocab: i32 = @intCast(cfg.vocab_size);
    const topk: u32 = cfg.num_experts_per_tok;
    const num_e: u32 = cfg.num_experts;
    const i_moe: i32 = @intCast(cfg.moe_intermediate_size);
    const ta: i32 = @intCast(m_u32 * topk);
    const hq: u32 = cfg.num_attention_heads;
    const hkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;

    var sc = prep_b.sc;
    const force_chunked = step_kernels.forceChunkedDenseGemv(.batched_decode);
    sc.lin_sc_h.force_hint8_gemv_chunked = force_chunked;
    sc.lin_sc_kh.force_hint8_gemv_chunked = force_chunked;
    sc.lin_sc_lr.force_hint8_gemv_chunked = force_chunked;
    sc.lin_sc_gdn.force_hint8_gemv_chunked = force_chunked;
    sc.lin_sc_attn.force_hint8_gemv_chunked = force_chunked;
    sc.lin_sc_sh.force_hint8_gemv_chunked = force_chunked;
    sc.lin_sc_ple.force_hint8_gemv_chunked = force_chunked;
    // The other scratches have no HINT8 dense layer of the trunk, or call `encodeGroupOutProj`.
    sc.lin_sc_h.group_dense = prep_b.group_dense;
    sc.lin_sc_ple.group_dense = prep_b.group_dense;
    var hc_sc = sc.hc_sc;
    hc_sc.sigtab_bf16 = weights.sigtab_bf16;
    hc_sc.lin_scratch_kh.force_hint8_gemv_chunked = force_chunked;
    hc_sc.lin_scratch_lr.force_hint8_gemv_chunked = force_chunked;
    hc_sc.is_batched_decode = true;

    const profile = decoder_profile.DecoderProfile.resolve(active_route, cfg, weights);
    const q_tot: i32 = @intCast(hq * hd);
    const kv_tot: i32 = @intCast(hkv * hd);
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_qk_dim: i32 = @intCast((qsa_nh + 1) * qsa_hd);
    const qsa_q_dim: i32 = @intCast(qsa_nh * qsa_hd);
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    const qsa_rope_dim: u32 = @min(qsa_hd, cfg.rotaryDims());
    const qsa_l_pad_cap: i32 = prep_b.qsa_nb * 4;
    const ple_dilation_hoisted: u32 = @max(cfg.ple.ngram_size, 1);
    const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const rotary_dim: u32 = cfg.rotaryDims();

    // Wave 0: Embed || B concurrent per-slot RoPE angles || hoisted resident PLE Gather.
    var wave0_launched = false;
    var ple_gather_hoisted = false;
    if (shouldHoistPleGatherToWave0(m_u32)) {
        if (prep_b.active_ple_bind) |p| {
            if (!p.pregathered_host) {
                if (prep_b.device_ids_opt) |dev_in| {
                    const prev_hist = dev_in.ple_prev_hist orelse return error.InvalidShape;
                    _ = try qwen4_model.dispatch.encodePleGatherDevice(dev, pcache.raw, enc, .{
                        .table = p.table.?,
                        .ids_2d = try viewAs(dev_in.ids_i32, &.{ @intCast(slots.len), @intCast(dev_in.uniform_w) }, .int32),
                        .prev_hist = prev_hist,
                        .params_i64 = p.params_i64,
                        .out = p.out,
                    }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .w_len = dev_in.uniform_w, .format = p.format });
                } else {
                    _ = try qwen4_model.dispatch.encodePleGatherHost(dev, pcache.raw, enc, .{
                        .table = p.table.?,
                        .toks = p.toks,
                        .params_i64 = p.params_i64,
                        .out = p.out,
                    }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .format = p.format });
                }
                ple_gather_hoisted = true;
                wave0_launched = true;
            }
        }
    }
    if (sc.attn_rope_angles) |ang_t| {
        if (sc.attn_rope_probe) |probe_t| {
            for (slots, 0..) |sl, bi| {
                const n: i32 = @intCast(prep_b.group.rows[bi]);
                const off: usize = @as(usize, prep_b.group.first[bi]) * 64 * @sizeOf(f32);
                const probe_bi = try viewAs(try probe_t.advanceBytes(off), &.{ 1, 1, n, 64 }, .float32);
                const ang_bi = try viewAs(try ang_t.advanceBytes(off), &.{ 1, 1, n, 64 }, .float32);
                try qs_ops.ops.rope(dev, pcache.raw, enc, probe_bi, ang_bi, 64, false, cfg.rope_theta, 1.0, @intCast(sl.kv_pos), .mlx);
            }
            wave0_launched = true;
        }
    }
    if (weights.embed_tokens == .affine) {
        const emb_toks = if (prep_b.device_ids_opt) |dev_in|
            try viewAs(dev_in.ids_i32, &.{m}, .uint32)
        else
            sc.embed_tok_u32.?;
        try linear_dispatch.encodeEmbedTakeTile(dev, pcache.raw, enc, weights, emb_toks, sc.h_a, hc_u32, sc.mixed);
        wave0_launched = true;
    } else if (weights.embed_tokens == .bf16 and (prep_b.device_ids_opt != null or sc.embed_tok_i32 != null)) {
        const emb_toks = if (prep_b.device_ids_opt) |dev_in|
            try viewAs(dev_in.ids_i32, &.{m}, .int32)
        else
            sc.embed_tok_i32.?;
        try linear_dispatch.encodeEmbedTakeTile(dev, pcache.raw, enc, weights, emb_toks, sc.h_a, hc_u32, null);
        wave0_launched = true;
    }
    if (wave0_launched) enc.memoryBarrierBuffers();

    // Non-tapping dummy slot for shared HC / MoE block encoders so they never touch per-slot state.
    var shared_slot_dummy = slots[0].*;
    // One copy of the target layers for all rows. The caller gives each request its rows.
    shared_slot_dummy.dflash2_tap = prep_b.dflash2_tap;
    shared_slot_dummy.state_tap = null;
    shared_slot_dummy.verify_capture = null;
    shared_slot_dummy.mtp = null;

    const dummy_prep: PreparedForwardStep = .{
        .m_u32 = m_u32,
        .is_branching_tree = false,
        .verify_tree = null,
        .plan = forward_plan.planStep(cfg, active_route, .decode_batch, m_u32, true) catch return error.InvalidShape,
        .sc = sc,
        .gdn_hv = prep_b.gdn_hv,
        .gdn_hk = prep_b.gdn_hk,
        .gdn_dk = prep_b.gdn_dk,
        .gdn_conv_k = prep_b.gdn_conv_k,
        .sh_inter = prep_b.sh_inter,
        .ple_k_size_u32 = prep_b.ple_k_size_u32,
        .has_ple_layer = prep_b.active_ple_bind != null,
        .qsa_nb = prep_b.qsa_nb,
        .active_ple_bind = prep_b.active_ple_bind,
        .ple_prev_updated = false,
        .ple_next_prev_toks = @splat(0),
        .ple_zero_state_hoisted = prep_b.ple_zero_state_hoisted,
        .device_ids_opt = null,
        .tree_rope_depth_angles = null,
        .tree_rope_depths = null,
        .tree_rope_n_depths = 0,
        .tree_gdn_parents = null,
        .tree_ple_taps = null,
        .tree_qsa_ancb = null,
        .tree_qsa_gids = null,
        .tree_qsa_vflags = null,
        .tree_qsa_tail_len = 0,
        .tree_qsa_n_new = 0,
        .hint4l_thresholds = prep_b.hint4l_thresholds,
    };
    var meta: BatchedDecodeMeta = .{ .requests = prep_b.batched_meta };
    const block_plan = profile.blockPlanForStep(m_u32, false, false, null);
    const bctx: BlockEncodeCtx = .{
        .dev = dev,
        .pcache = pcache,
        .enc = enc,
        .scratch = scratch,
        .prep = &dummy_prep,
        .weights = weights,
        .cfg = cfg,
        .active_route = active_route,
        .profile = profile,
        .block_plan = block_plan,
        .regime = .decode_batch,
        .slot_state = &shared_slot_dummy,
        .telemetry = telemetry,
        .sc = sc,
        .hc_sc = hc_sc,
        .is_readonly_verify = false,
        .is_branching_tree = false,
        .check_kernels = null,
        .m_u32 = m_u32,
        .m = m,
        .h_u32 = h_u32,
        .h = h,
        .hc_u32 = hc_u32,
        .hc = hc,
        .kh = kh,
        .lr = lr,
        .vocab = vocab,
        .topk = topk,
        .num_e = num_e,
        .i_moe = i_moe,
        .ta = ta,
        .gdn_hv = prep_b.gdn_hv,
        .gdn_hk = prep_b.gdn_hk,
        .gdn_dk = prep_b.gdn_dk,
        .gdn_conv_k = prep_b.gdn_conv_k,
        .sh_inter = prep_b.sh_inter,
        .ple_k_size_u32 = prep_b.ple_k_size_u32,
        .qsa_nb = prep_b.qsa_nb,
        .hq = hq,
        .hkv = hkv,
        .hd = hd,
        .has_tnx_gdn = false,
        .has_tnx_gdn_dec_1disp = profile.gdn_kind == .hint8_bf16_state,
        .q_tot = q_tot,
        .kv_tot = kv_tot,
        .qsa_nh = qsa_nh,
        .qsa_hd = qsa_hd,
        .qsa_qk_dim = qsa_qk_dim,
        .qsa_q_dim = qsa_q_dim,
        .qsa_blk_sz = qsa_blk_sz,
        .qsa_rope_dim = qsa_rope_dim,
        .qsa_l_pad_cap = qsa_l_pad_cap,
        .ple_dilation_hoisted = ple_dilation_hoisted,
        .lm_rows = m,
        .total_kv = 1,
        .sdpa_scale = sdpa_scale,
        .rotary_dim = rotary_dim,
        .unpack_min_m = prep_b.hint4l_thresholds.unpack_min_m,
        .inline_s1_eligible = false,
        .inline_s2_eligible = false,
        .ple_gather_hoisted = ple_gather_hoisted,
        .group_experts_regdirect = prep_b.group_experts_regdirect,
        .regdirect_moe_launches = &meta.regdirect_moe_launches,
    };
    var st: BlockLoopState = .{
        .h_cur = sc.h_a,
        .h_nxt = sc.h_b,
        .inj_cur = sc.inj,
        .inj_nxt = sc.inj_b,
        .vc_gdn_full_accept = false,
    };

    for (weights.layers, 0..) |lw, li| {
        const is_full = cfg.isFullAttnLayer(@intCast(li));
        if (lw.ple) |pw| {
            try encodeBlockPleBatched(&bctx, &st, prep_b, slots, pw);
        }
        try encodeBlockHcRead(&bctx, &st, lw.hc_attn, li);
        var unpack: LayerUnpackOverlap = .{};
        if (!is_full and prep_b.gdn_rounds) {
            try encodeBlockGdnRounds(&bctx, &st, prep_b, slots, &meta, &lw.attn.linear);
        } else if (!is_full) {
            try encodeBlockGdnBatched(&bctx, &st, prep_b, slots, &meta, &lw.attn.linear);
        } else if (prep_b.qsa_rows) |rows| {
            try encodeBlockQsaShared(&bctx, &st, prep_b, slots, &meta, &lw.attn.full, try rows.layer(st.full_idx, bctx.m));
        } else if (prep_b.use_plain_qsa_shared) {
            const plain_step: GroupQsaRows.Layer = .{
                .k_new = sc.batched_qsa_k_new.?,
                .v_new = sc.batched_qsa_v_new.?,
                .k_raw = try viewAs(sc.qsa_k_raw, &.{ bctx.m, 128 }, .bfloat16),
            };
            try encodeBlockQsaShared(&bctx, &st, prep_b, slots, &meta, &lw.attn.full, plain_step);
        } else {
            try encodeBlockFullAttnBatched(&bctx, &st, prep_b, slots, &meta, &lw.attn.full);
        }
        try encodeBlockPostAttnHcRead(&bctx, &st, lw.hc_mlp, li);
        try encodeBlockMoe(&bctx, &lw.moe, &unpack, li);
        st.deferred_write = true;
        telemetry.record(.hc_mix);

        if (step_opt) |stp| {
            if (ctx_opt) |ctx_p| {
                if (!stp.disable_async_flush and shouldFlushLayerAsyncWithVerifyStride(.decode_batch, m_u32, weights.layers.len, li, stp.verify_flush_stride)) {
                    try stp.flushAsync(ctx_p);
                }
            }
        }
    }

    // Final Hyper-Connection Mixer ONCE at M = B.
    const final_def: ?DeferredHcWrite = if (st.deferred_write) .{
        .prev_out = sc.br_out,
        .prev_inj = st.inj_cur,
        .h_next = st.h_nxt,
    } else null;
    var hc_final_eff = hc_sc;
    hc_final_eff.trunk_hc_down = sc.trunk_i8.hc_down;
    hc_final_eff.trunk_hc_up = sc.trunk_i8.hc_up;
    try encodeHcReadFused(dev, pcache, enc, st.h_cur, weights.final_mixer, cfg.rms_norm_eps, sc.mixed, null, final_def, hc_final_eff);
    if (hc_sc.group_xq_i8 != null) meta.group_hc_reads = @intCast(2 * weights.layers.len + 1);

    // Final LM Head ONCE at M = B.
    switch (lm_mode) {
        .f32_host => |dst_logits_f32| {
            const logits_bf16_t = sc.logits_bf16 orelse return error.InvalidShape;
            _ = try encodeServedLmHead(
                dev,
                pcache,
                enc,
                profile.lm_head_kind,
                weights.lm_head,
                sc.mixed,
                logits_bf16_t,
                dst_logits_f32,
                sc.lin_sc_h,
                m,
                vocab,
                h_u32,
                .f32_host,
            );
        },
        .topk => |g| {
            if (g.k_req == 0 or g.k_req > qwen4_model.dispatch.MAX_GPU_TOPK) return error.InvalidShape;
            const use_group_q2_head = shouldDispatchGroupQ2Head(
                sc.q2_lm_out_v != null,
                active_route,
                m_u32,
                g.k_req,
                prep_b.group_q2_head,
                weights.lm_head_q2 != null,
                weights.lm_head == .hint8 or weights.lm_head == .hint_v2,
            );
            if (use_group_q2_head) {
                const q2 = weights.lm_head_q2.?;
                const q2_x = sc.q2_lm_x_rot_f16 orelse return error.InvalidShape;
                const q2_x_bf16 = sc.lin_sc_h.rot_bf16 orelse return error.InvalidShape;
                const q2_ov = sc.q2_lm_out_v orelse return error.InvalidShape;
                const q2_oi = sc.q2_lm_out_i orelse return error.InvalidShape;
                const q2_omax = sc.q2_lm_out_max orelse return error.InvalidShape;
                const q2_osum = sc.q2_lm_out_sum orelse return error.InvalidShape;
                const q2_tlps = sc.q2_lm_top_lps orelse return error.InvalidShape;
                const need_lse = q2RerankK32Enabled();
                const q2_kernel = step_kernels.Q2LmHeadPolicy.selectPass1Kernel(.hint, m_u32, q2.k_dim, need_lse) orelse return error.InvalidShape;
                try encodeQ2LmHeadGreedyArgmaxWithK(
                    dev,
                    pcache,
                    enc,
                    sc.mixed,
                    weights.lm_head,
                    q2,
                    try viewAs(g.out_idx, &.{m}, .int32),
                    g.nonfinite_flag,
                    .{
                        .x_rot_f16 = q2_x,
                        .x_rot_bf16 = q2_x_bf16,
                        .out_v = q2_ov,
                        .out_i = q2_oi,
                        .out_max = q2_omax,
                        .out_sum = q2_osum,
                        .top_lps = q2_tlps,
                        .part_val = g.part_val,
                        .part_idx = g.part_idx,
                    },
                    need_lse,
                );
                meta.q2_lm_head_used = true;
                meta.q2_lm_head_num_tgs = turbonax_nax_int8.q2_lm_head.numTgsForPass1Kernel(q2_kernel, q2.vocab);
                meta.q2_lm_head_bn = step_kernels.Q2LmHeadPolicy.bnForKernel(q2_kernel);
            } else {
                const logits_bf16_t = sc.logits_bf16 orelse return error.InvalidShape;
                const out_mode = selectLmHeadOutputMode(weights.lm_head, m_u32, false, g.k_req);
                _ = try encodeServedLmHead(
                    dev,
                    pcache,
                    enc,
                    profile.lm_head_kind,
                    weights.lm_head,
                    sc.mixed,
                    logits_bf16_t,
                    g.scratch_logits_f32,
                    sc.lin_sc_h,
                    m,
                    vocab,
                    h_u32,
                    out_mode,
                );
                enc.memoryBarrierBuffers();
                if (out_mode == .bf16_only) {
                    _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(dev, pcache.raw, enc, .{
                        .logits = logits_bf16_t,
                        .part_val = g.part_val,
                        .part_idx = g.part_idx,
                        .out_val = g.out_val,
                        .out_idx = g.out_idx,
                        .nonfinite_flag = g.nonfinite_flag,
                        .k_req = g.k_req,
                        .suppress_mask = weights.suppressMaskGpuOpt(),
                    });
                } else {
                    const logits_m = try viewAs(g.scratch_logits_f32, &.{ m, vocab }, .float32);
                    _ = try qwen4_model.dispatch.encodeTopKFiniteF32(dev, pcache.raw, enc, .{
                        .logits = logits_m,
                        .part_val = g.part_val,
                        .part_idx = g.part_idx,
                        .out_val = g.out_val,
                        .out_idx = g.out_idx,
                        .nonfinite_flag = g.nonfinite_flag,
                        .k_req = g.k_req,
                        .suppress_mask = weights.suppressMaskGpuOpt(),
                    });
                }
            }
        },
    }
    telemetry.record(.lm_head);

    meta.gdn_count = st.gdn_idx;
    meta.full_count = st.full_idx;
    return meta;
}

/// Advances a single slot's host cursors from `meta` at batch index `bi` (used for per-request
/// NaN isolation so healthy slots commit while a non-finite row is dropped and reset).
/// Delegates directly to `SlotDataflowState.applyStepCursors` (single cursor owner, `hunt-1231ms`).
pub fn advanceBatchedSlotCursorOne(sl: *SlotDataflowState, meta: *const BatchedDecodeMeta, bi: usize) void {
    const rm = &meta.requests[bi];
    sl.dirty = true;
    sl.applyStepCursors(.{
        .next_kv_pos = sl.kv_pos + 1,
        .gdn_wrote_alt = rm.gdn_wrote_alt[0..meta.gdn_count],
        .qsa = .{
            .nb_cached = rm.pending_qsa_nb[0..meta.full_count],
            .tail_lens = rm.pending_qsa_rem[0..meta.full_count],
            .pool_q_len = rm.pending_qsa_q_len[0..meta.full_count],
        },
        .ple_conv_updated = rm.ple_conv_updated,
        .ple_conv_wrote_alt = rm.ple_conv_updated and rm.ple_conv_wrote_alt,
        .ple_prev_toks = if (rm.ple_prev_updated) rm.ple_next_prev_toks else null,
    });
}

/// Advances all per-slot host cursors after a committed `encodeBatchedDecodeStepIntoEncoder`.
pub fn advanceBatchedSlotCursors(slots: []const *SlotDataflowState, meta: *const BatchedDecodeMeta) void {
    for (slots, 0..) |sl, bi| {
        advanceBatchedSlotCursorOne(sl, meta, bi);
    }
}

pub fn executeForwardStepTreeWithTopK(
    fc_ctx: fc_dispatch.FcContext,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens: []const u32,
    verify_tree_opt: ?*const spec_tree.SpecTree,
    slot_state: *SlotDataflowState,
    emit_logits: bool,
    topk_out_opt: ?TopKOutSpec,
    ple_opt: ?gpu_step.PleStepBinding,
    ple_ngram: ?*const ple_hash.NgramHash,
    telemetry: *telemetry_mod.CallTelemetry,
    track_inflight: bool,
) DataflowError!gpu_step.StepReceipt {
    return executeForwardStepTreeWithTopKAndCachedPle(
        fc_ctx,
        scratch,
        weights,
        cfg,
        active_route,
        regime,
        tokens,
        verify_tree_opt,
        slot_state,
        emit_logits,
        topk_out_opt,
        ple_opt,
        null,
        null,
        ple_ngram,
        telemetry,
        track_inflight,
        null,
    );
}

pub fn executeForwardStepTreeWithTopKAndCachedPle(
    fc_ctx: fc_dispatch.FcContext,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens: []const u32,
    verify_tree_opt: ?*const spec_tree.SpecTree,
    slot_state: *SlotDataflowState,
    emit_logits: bool,
    topk_out_opt: ?TopKOutSpec,
    ple_opt: ?gpu_step.PleStepBinding,
    cached_ple_opt: ?PleCachedStepInput,
    post_commit_prefetch: ?PostCommitPlePrefetch,
    ple_ngram: ?*const ple_hash.NgramHash,
    telemetry: *telemetry_mod.CallTelemetry,
    track_inflight: bool,
    hint4l_thresholds_opt: ?Hint4lThresholds,
) DataflowError!gpu_step.StepReceipt {
    const ctx = fc_ctx.ctx;
    const t_step_start_ns = gpu_step.monotonicNowNs();
    const eff_tokens: []const u32 = if (verify_tree_opt) |vt| vt.tokens[0..vt.len] else tokens;
    const m_u32: u32 = @intCast(eff_tokens.len);
    const vocab: i32 = @intCast(cfg.vocab_size);

    try scratch.reset();
    var tk_part_val: ?qs.Tensor = null;
    var tk_part_idx: ?qs.Tensor = null;
    var tk_out_val: ?qs.Tensor = null;
    var tk_out_idx: ?qs.Tensor = null;
    var tk_nonfinite: ?qs.Tensor = null;
    if (topk_out_opt) |tk| {
        if (!emit_logits or tk.k_req == 0 or tk.k_req > qwen4_model.dispatch.MAX_GPU_TOPK) return error.InvalidShape;
        const lm_rows_est: usize = if (regime == .tree_verify) eff_tokens.len else 1;
        const need = lm_rows_est * @as(usize, tk.k_req);
        if (tk.out_vals.len < need or tk.out_ids.len < need) return error.InvalidShape;
        tk_nonfinite = try scratch.allocTensor(&.{1}, .uint32);
        tk_nonfinite.?.hostSlice(u32).?[0] = 0;
        const k_i: i32 = @intCast(tk.k_req);
        const rows_i: i32 = @intCast(lm_rows_est);
        tk_part_val = try scratch.allocTensor(&.{ rows_i, 64 * k_i }, .float32);
        tk_part_idx = try scratch.allocTensor(&.{ rows_i, 64 * k_i }, .int32);
        tk_out_val = try scratch.allocTensor(&.{ rows_i, k_i }, .float32);
        tk_out_idx = try scratch.allocTensor(&.{ rows_i, k_i }, .int32);
    }
    const prep = try prepareForwardStepTreeWithCachedPle(
        ctx.dev,
        scratch,
        weights,
        cfg,
        active_route,
        regime,
        eff_tokens,
        null,
        verify_tree_opt,
        slot_state,
        emit_logits,
        ple_opt,
        cached_ple_opt,
        ple_ngram,
        hint4l_thresholds_opt,
    );

    // ── Encode ENTIRE forward pass into ONE single CommandBuffer (0 drains!) ─
    var step = try gpu_step.StepScope.begin(ctx, scratch);
    step.track_inflight = track_inflight;
    errdefer step.abort();
    const lm_rows_u32: u32 = if (regime == .tree_verify) m_u32 else 1;
    const lm_mode: LmHeadOutputMode = if (!emit_logits)
        .none
    else
        selectLmHeadOutputMode(
            weights.lm_head,
            lm_rows_u32,
            topk_out_opt == null,
            if (topk_out_opt) |tk| tk.k_req else null,
        );
    const meta = try encodeForwardStepIntoEncoder(
        ctx.dev,
        fc_ctx.cache(),
        &step.enc,
        ctx,
        &step,
        false,
        scratch,
        &prep,
        weights,
        cfg,
        active_route,
        regime,
        eff_tokens,
        slot_state,
        lm_mode,
        telemetry,
    );

    if (topk_out_opt) |tk| {
        step.enc.memoryBarrierBuffers();
        if (lm_mode == .bf16_only) {
            const logits_bf16 = meta.logits_bf16 orelse return error.InvalidShape;
            _ = try qwen4_model.dispatch.encodeTopKFiniteBf16(ctx.dev, &ctx.pipelines, &step.enc, .{
                .logits = logits_bf16,
                .part_val = tk_part_val.?,
                .part_idx = tk_part_idx.?,
                .out_val = tk_out_val.?,
                .out_idx = tk_out_idx.?,
                .nonfinite_flag = tk_nonfinite.?,
                .k_req = tk.k_req,
                .suppress_mask = weights.suppressMaskGpuOpt(),
            });
        } else {
            var logits_m = try qs.Tensor.initContiguous(
                slot_state.logits_f32.mtlBuf(),
                slot_state.logits_f32.byteOffset(),
                slot_state.logits_f32.hostPtr(),
                &.{ meta.lm_rows, vocab },
                .float32,
            );
            logits_m.owner = slot_state.logits_f32.owner;
            _ = try qwen4_model.dispatch.encodeTopKFiniteF32(ctx.dev, &ctx.pipelines, &step.enc, .{
                .logits = logits_m,
                .part_val = tk_part_val.?,
                .part_idx = tk_part_idx.?,
                .out_val = tk_out_val.?,
                .out_idx = tk_out_idx.?,
                .nonfinite_flag = tk_nonfinite.?,
                .k_req = tk.k_req,
                .suppress_mask = weights.suppressMaskGpuOpt(),
            });
        }
    }

    var ple_prefetch_submitted = false;
    errdefer if (ple_prefetch_submitted) {
        if (post_commit_prefetch) |pf| pf.ple_disk.waitGatherAsync() catch {};
    };
    const t_before_commit_ns = gpu_step.monotonicNowNs();
    const tm = if (post_commit_prefetch) |pf| blk_pf: {
        try step.commitAsyncFinal();
        pf.ple_disk.submitGatherLinearAsync(pf.nh, pf.prev_ctx, pf.next_tokens, pf.head_dim, pf.out_bf16);
        ple_prefetch_submitted = true;
        break :blk_pf try step.waitSubmitted();
    } else try step.commitAndWait();
    const t_after_commit_ns = gpu_step.monotonicNowNs();

    // Fail closed loudly if any emitted logit is NaN/Inf before advancing persistent slot state.
    if (topk_out_opt) |tk| {
        if (tk_nonfinite.?.hostSlice(u32).?[0] != 0) return error.NonFiniteLogits;
        const n_out: usize = @as(usize, @intCast(meta.lm_rows)) * @as(usize, tk.k_req);
        const gv = tk_out_val.?.hostSlice(f32) orelse return error.InvalidShape;
        const gi = tk_out_idx.?.hostSlice(i32) orelse return error.InvalidShape;
        try gpu_token_ids.readTopK(gi[0..n_out], cfg.vocab_size, tk.out_ids);
        @memcpy(tk.out_vals[0..n_out], gv[0..n_out]);
    } else if (emit_logits) {
        const n_emitted: usize = @as(usize, @intCast(meta.lm_rows)) * @as(usize, @intCast(vocab));
        const lp = slot_state.logits_f32.hostSlice(f32) orelse return error.InvalidShape;
        try verifyFiniteLogits(lp[0..n_emitted]);
    }

    if (meta.is_readonly_verify) {
        // Strictly READ-ONLY verify: live `kv_pos`, `gdn_buf_idx`, QSA pool/tail, and PLE cursors
        // remain UNTOUCHED; only the capture descriptor is populated for `commitSpeculativeRound`.
        const vc = &slot_state.verify_capture.?;
        vc.qsa_group_rows = null;
        vc.active_len = m_u32;
        vc.active_kv_pos = slot_state.kv_pos;
        @memcpy(vc.active_tokens[0..eff_tokens.len], eff_tokens);
        vc.gdn_full_accept_valid = meta.vc_gdn_full_accept;
        vc.gdn_replay_valid = meta.vc_gdn_replay_valid;
    } else {
        // Advance persistent KV, per-layer GDN ping-pong, QSA pool/tail, and PLE state cursors AFTER GPU completion.
        slot_state.applyForwardStepMeta(&meta, m_u32);
    }

    try prep.plan.expected_calls.verify(telemetry);
    return .{
        .active_route = active_route,
        .command_buffers = step.total_cbs,
        .host_sync_drains = 0,
        .gpu_elapsed_ms = tm.elapsedMs(),
        .encode_elapsed_ms = gpu_step.elapsedMs(t_step_start_ns, t_before_commit_ns),
        .wall_elapsed_ms = gpu_step.elapsedMs(t_step_start_ns, t_after_commit_ns),
        .total_kernel_calls = telemetry.total(),
        .max_inflight = step.max_inflight,
        .cap_waits = step.cap_waits,
    };
}

/// Single-owner QSA dense-vs-sparse route gate matching upstream `mlx-serve`
/// (`transformer.zig:12067`: `if (kv <= budget + ratio - 1) return dense`).
/// Decided on the end-of-chunk `total_kv = kv_pos + chunk_tokens` (NOT per-token), so at
/// large prefill chunks (e.g. `18432`) a long prompt runs in one sparse pass rather than
/// splitting tokens `0..budget-1` into a separate dense pass.
pub fn useSparseQsaForChunk(budget: u32, blk_sz: u32, total_kv: u32, nb_after: u32) bool {
    return nb_after > 0 and total_kv > denseTokens(budget, blk_sz);
}

/// Attention is dense up to this many tokens.
pub fn denseTokens(budget: u32, blk_sz: u32) u32 {
    if (budget == 0 or blk_sz == 0) return std.math.maxInt(u32);
    return budget + blk_sz - 1;
}

test "forward_dataflow: useSparseQsaForChunk matches upstream end-of-chunk rule at 2047..2052 and chunks 512 vs 18432" {
    const testing = std.testing;
    const budget: u32 = 2048;
    const blk_sz: u32 = 4;

    // Exact boundary tokens (2047, 2048, 2051 -> dense; 2052 -> sparse).
    try testing.expect(!useSparseQsaForChunk(budget, blk_sz, 2047, 2047 / blk_sz));
    try testing.expect(!useSparseQsaForChunk(budget, blk_sz, 2048, 2048 / blk_sz));
    try testing.expect(!useSparseQsaForChunk(budget, blk_sz, 2051, 2051 / blk_sz));
    try testing.expect(useSparseQsaForChunk(budget, blk_sz, 2052, 2052 / blk_sz));
    // Budget == 0 or nb_after == 0 always stays dense.
    try testing.expect(!useSparseQsaForChunk(0, blk_sz, 4096, 1024));
    try testing.expect(!useSparseQsaForChunk(budget, blk_sz, 4096, 0));

    // Chunk 512 over a 17,725-token prompt: first 4 chunks (512, 1024, 1536, 2048) are dense,
    // chunk 5 (2560) and onward are sparse.
    var kv: u32 = 0;
    var dense_chunks: u32 = 0;
    var sparse_chunks: u32 = 0;
    while (kv < 17725) {
        const step = @min(@as(u32, 512), 17725 - kv);
        kv += step;
        if (useSparseQsaForChunk(budget, blk_sz, kv, kv / blk_sz)) {
            sparse_chunks += 1;
        } else {
            dense_chunks += 1;
        }
    }
    try testing.expectEqual(@as(u32, 4), dense_chunks);
    try testing.expectEqual(@as(u32, 31), sparse_chunks);

    // Chunk 18,432 over a 17,725-token prompt: single chunk ends at 17,725 > 2051 -> 1 sparse pass
    // (matches upstream plugin's recorded single-pass `c1:16=[1,16,17724,256]` sparse prefill).
    try testing.expect(useSparseQsaForChunk(budget, blk_sz, 17725, 17725 / blk_sz));
}

/// Fail-closed check rejecting any non-finite (`NaN`/`+Inf`/`-Inf`) emitted logit so
/// numerical overflow or poisoned kernel output never returns silently from the server.
pub fn verifyFiniteLogits(logits: []const f32) DataflowError!void {
    for (logits) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
    }
}

test "forward_dataflow: verifyFiniteLogits rejects NaN/Inf and BufferPlan uses unbounded DET_I32=2 without det5 slots" {
    const testing = std.testing;
    try verifyFiniteLogits(&.{ -12.5, 0.0, 42.25 });
    try testing.expectError(error.NonFiniteLogits, verifyFiniteLogits(&.{ 1.0, std.math.nan(f32), 2.0 }));
    try testing.expectError(error.NonFiniteLogits, verifyFiniteLogits(&.{ 1.0, std.math.inf(f32) }));
    try testing.expectError(error.NonFiniteLogits, verifyFiniteLogits(&.{ -std.math.inf(f32), 0.0 }));

    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    const sp = buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .prefill,
        .tokens_in_step = 18432,
        .qsa_nb = 8192,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 2,
        .emit_logits = true,
    });
    var saw_hi = false;
    var saw_ovf = false;
    var saw_rovf = false;
    for (sp.plan.slots[0..sp.plan.len]) |slot| {
        try testing.expect(!std.mem.startsWith(u8, slot.name, "d5_"));
        if (std.mem.eql(u8, slot.name, "moe_y2_hi")) saw_hi = slot.enabled;
        if (std.mem.eql(u8, slot.name, "moe_y2_ovf")) saw_ovf = slot.enabled;
        if (std.mem.eql(u8, slot.name, "moe_y2_rovf")) saw_rovf = slot.enabled;
    }
    try testing.expect(saw_hi and saw_ovf and saw_rovf);

    // Real Qwen4-35B-A3B `hint8` prefill (chunk=18432, ctx=32768) with fast weight caps MUST stay
    // under 2.5 GiB via phase overlay + dead-fallback gating (down from 10.1 GiB!).
    const fast_spec: StepScratchSpec = .{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .prefill,
        .tokens_in_step = 18432,
        .qsa_nb = 8192,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 6,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 5,
        .emit_logits = true,
        .fast_caps = FastWeightCaps.all_fast,
    };
    const fast_sp = buildScratchBufferPlan(fast_spec);
    const fast_bytes = fast_sp.plan.exactBytes();
    try testing.expect(fast_bytes < 2500 * 1024 * 1024);
    try testing.expect(!fast_sp.plan.slots[fast_sp.hc_n4_unit].enabled);
    try testing.expect(!fast_sp.plan.slots[fast_sp.gdn_qkv].enabled);
    try testing.expect(!fast_sp.plan.slots[fast_sp.attn_q_full].enabled);
    try testing.expect(!fast_sp.plan.slots[fast_sp.moe_y1].enabled);
    try testing.expectEqual(qs.DType.float16, fast_sp.plan.slots[fast_sp.qsa_scores].dtype);

    // Rows the host writes before the step must not share memory with the layers before the PLE layer.
    try testing.expectEqual(PHASE_PLE, fast_sp.plan.slots[fast_sp.ple_out].phase);
    var host_rows_spec = fast_spec;
    host_rows_spec.fast_caps.ple_host_rows = true;
    const host_rows_sp = buildScratchBufferPlan(host_rows_spec);
    const host_rows_slot = host_rows_sp.plan.slots[host_rows_sp.ple_out];
    try testing.expectEqual(PHASE_PERSISTENT, host_rows_slot.phase);
    try testing.expect(host_rows_sp.plan.exactBytes() <= fast_bytes + host_rows_slot.elemBytes() + 4096);
}

test "forward_dataflow: fallback debug mode (strict fails closed, warn logs once, off & synthetic skip)" {
    const testing = std.testing;
    defer setFallbackDebugModeForTest(null);

    // Not served configs: the guard reads only the hidden size.
    var real_cfg: config.Config = .{};
    real_cfg.hidden_size = 2048;
    var tiny_cfg: config.Config = .{};
    tiny_cfg.hidden_size = 256;

    setFallbackDebugModeForTest(.strict);
    try testing.expectError(
        error.SlowFallbackRefused,
        guardSlowFallback(.moe_m1_generic, real_cfg, null, 1, .hint8, "hint8"),
    );
    try testing.expectError(
        error.SlowFallbackRefused,
        guardSlowFallback(.moe_trunk_generic, real_cfg, 0, 67, .hint8, "hint4l"),
    );
    // Compact synthetic geometry (`H < 2048`) is never tripped.
    try guardSlowFallback(.moe_m1_generic, tiny_cfg, null, 1, .hint8, "bf16");

    setFallbackDebugModeForTest(.warn);
    try guardSlowFallback(.moe_m1_generic, real_cfg, null, 1, .hint8, "hint8");

    setFallbackDebugModeForTest(.off);
    try guardSlowFallback(.moe_m1_generic, real_cfg, null, 1, .hint8, "hint8");
}

test "forward_dataflow: o_proj unpack overlap (Step A, +0 GiB) BufferPlan non-aliasing" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    var caps = FastWeightCaps.all_fast;
    caps.transient_hint4l_unpack = true;

    const test_ms = [_]u32{ 17, 511, 512, 1024, 4096, 8192, 17725, 18432 };
    for ([_]bool{ false, true }) |packed_trunk| for (test_ms) |m_val| {
        caps.packed_trunk = packed_trunk;
        const sp = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .prefill,
            .tokens_in_step = m_val,
            .qsa_nb = 8192,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 2048,
            .ple_k_size = 6,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 5,
            .emit_logits = true,
            .fast_caps = caps,
        });

        // Both unpack slabs stay in PHASE_MOE (+0 extra scratch bytes).
        try testing.expectEqual(@as(u8, PHASE_MOE), sp.plan.slots[sp.moe_h4l_gu_i8].phase);
        try testing.expectEqual(@as(u8, PHASE_MOE), sp.plan.slots[sp.moe_h4l_dn_i8].phase);

        // Shorter steps read the packed experts, so nothing can lie over unpacked ones.
        const experts_unpacked = m_val >= 512;
        try testing.expectEqual(experts_unpacked, sp.plan.slots[sp.moe_h4l_gu_i8].enabled);
        try testing.expectEqual(experts_unpacked, sp.plan.slots[sp.moe_h4l_dn_i8].enabled);
        if (!experts_unpacked) continue;
        inline for (@typeInfo(@TypeOf(sp.trunk_i8)).@"struct".field_names) |name| {
            try testing.expectEqual(packed_trunk, sp.plan.slots[@field(sp.trunk_i8, name)].enabled);
        }

        // Simulate `allocAll` offsets at 4096-byte alignment to prove exact byte-range disjointness.
        const simOffsets = struct {
            fn compute(plan: *const quickweights.BufferPlan(SCRATCH_PLAN_CAP)) struct {
                offsets: [SCRATCH_PLAN_CAP]u64,
                phase_ends: [quickweights.MAX_PHASES]u64,
            } {
                var offsets: [SCRATCH_PLAN_CAP]u64 = @splat(0);
                var phase_ends: [quickweights.MAX_PHASES]u64 = @splat(0);
                var cur: u64 = 0;
                for (plan.slots[0..plan.len], 0..) |s, i| {
                    if (!s.enabled or s.phase != 0) continue;
                    offsets[i] = cur;
                    cur += alignUp4096(@max(s.elemBytes(), 16));
                }
                phase_ends[0] = cur;
                for (1..quickweights.MAX_PHASES) |p_usize| {
                    const p: u8 = @intCast(p_usize);
                    var pcur: u64 = cur;
                    for (plan.slots[0..plan.len], 0..) |s, i| {
                        if (!s.enabled or s.phase != p) continue;
                        offsets[i] = pcur;
                        pcur += alignUp4096(@max(s.elemBytes(), 16));
                    }
                    phase_ends[p] = pcur;
                }
                return .{ .offsets = offsets, .phase_ends = phase_ends };
            }
        }.compute;

        // Prove Step A non-aliasing: `moe_h4l_gu_i8` offset sits strictly past
        // `hc_phase_end`, `lin_gdn.{q, s}`, and `lin_attn.{q, s}`.
        const layout = simOffsets(&sp.plan);
        const gu_off = layout.offsets[sp.moe_h4l_gu_i8];
        try testing.expect(gu_off >= layout.phase_ends[PHASE_HC]);
        const gdn_q_end = layout.offsets[sp.lin_gdn.q] + sp.plan.slots[sp.lin_gdn.q].elemBytes();
        const gdn_s_end = layout.offsets[sp.lin_gdn.s] + sp.plan.slots[sp.lin_gdn.s].elemBytes();
        const att_q_end = layout.offsets[sp.lin_attn.q] + sp.plan.slots[sp.lin_attn.q].elemBytes();
        const att_s_end = layout.offsets[sp.lin_attn.s] + sp.plan.slots[sp.lin_attn.s].elemBytes();
        try testing.expect(gu_off >= gdn_q_end);
        try testing.expect(gu_off >= gdn_s_end);
        try testing.expect(gu_off >= att_q_end);
        try testing.expect(gu_off >= att_s_end);

        // An unpacked trunk matrix must not touch experts that are unpacked at the same time: gate_up beside
        // `o_proj`, the hyper connections and the shared expert, down_proj beside `shared_down`.
        const dn_off = layout.offsets[sp.moe_h4l_dn_i8];
        inline for (@typeInfo(@TypeOf(sp.trunk_i8)).@"struct".field_names) |name| {
            const slot = sp.plan.slots[@field(sp.trunk_i8, name)];
            errdefer std.debug.print("trunk_i8.{s}, {d} rows\n", .{ name, m_val });
            const end = layout.offsets[@field(sp.trunk_i8, name)] + slot.elemBytes();
            if (packed_trunk) try testing.expect(end <= gu_off);
            if (packed_trunk and slot.phase == PHASE_MOE) try testing.expect(end <= dn_off);
        }
    };
}

test "forward_dataflow (#349): the shared expert may be unpacked beside any step of the MoE" {
    @setEvalBranchQuota(100_000);
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    var caps = FastWeightCaps.all_fast;
    caps.transient_hint4l_unpack = true;
    caps.hint4v2_experts = true;
    caps.packed_trunk = true;
    for ([_]u32{ 17, 511, 512, 5120, 8192, 18432 }) |rows| for ([_]route.PrefillRouter{ .bf16, .int8 }) |router| {
        const sp = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .prefill,
            .tokens_in_step = rows,
            .qsa_nb = 8192,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 2048,
            .ple_k_size = 6,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 5,
            .emit_logits = true,
            .fast_caps = caps,
            .prefill_router = router,
        });
        // Slots of one phase, and those outside the phases, never share bytes. So the two slots are safe from the router
        // to the end of the layer while everything that the MoE uses is in its phase or outside the phases.
        for ([_]usize{ sp.trunk_i8.shared_gu, sp.trunk_i8.shared_dn }) |i| {
            try testing.expect(sp.plan.slots[i].enabled);
            try testing.expectEqual(PHASE_MOE, sp.plan.slots[i].phase);
        }
        try testing.expect(sp.trunk_i8.shared_gu != sp.trunk_i8.shared_dn);
        var used: usize = 0;
        const info = @typeInfo(StepScratchPlan).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            const of_moe = comptime for ([_][]const u8{ "mixed", "br_out", "lin_h", "lin_sh", "r_", "router_", "coop_", "hyb_", "moe_", "det5_", "sh_" }) |start| {
                if (std.mem.startsWith(u8, name, start)) break true;
            } else false;
            if (!of_moe) continue;
            errdefer std.debug.print("{s}, {d} rows\n", .{ name, rows });
            const ids = if (T == usize) [_]usize{@field(sp, name)} else ids: {
                const parts = @typeInfo(T).@"struct".field_names;
                var all: [parts.len]usize = undefined;
                inline for (parts, &all) |part, *id| id.* = @field(@field(sp, name), part);
                break :ids all;
            };
            for (ids) |id| {
                const slot = sp.plan.slots[id];
                if (!slot.enabled) continue;
                used += 1;
                try testing.expect(slot.phase == PHASE_MOE or slot.phase == PHASE_PERSISTENT);
            }
        }
        try testing.expect(used >= 15);
    };
}

test "forward_dataflow (#349): one row of an INT8 GDN matrix rotates inside the matrix, and its three outputs share no bytes" {
    const testing = std.testing;
    const lin = struct {
        fn t(dims: []const i32, dtype: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(null, 0, null, dims, dtype) catch unreachable;
        }
    };
    var g: model_weights.GdnTensorBlock = undefined;
    g.in_proj_qkvz = .{ .hint8 = .{ .w_q = lin.t(&.{ 12288, 2048 }, .int8), .w_s = lin.t(&.{ 8, 12288 }, .float32) } };
    for (1..18) |rows| {
        const want: turbonax_gdn.GdnInRoute = if (rows == 1) .inline_rot_m1 else .rot_and_ab_gemv;
        try testing.expectEqual(want, try gdnInRoute(&g, @intCast(rows)));
    }
    for ([_]config.Hint8ExpertFormat{ .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 }) |format| {
        g.in_proj_qkvz = .{ .hint_v2 = .{
            .format = format,
            .w_q = lin.t(&.{ 12288, 1024 }, .uint8),
            .w_m = lin.t(&.{ 12288, 128 }, .uint8),
            .w_s = lin.t(&.{ 8, 12288 }, .float32),
        } };
        if (format == .hint3v2_s16d16) {
            try testing.expectError(error.UnsupportedGdnInFormat, gdnInRoute(&g, 1));
        } else {
            try testing.expectEqual(.rot_first_m1, try gdnInRoute(&g, 1));
            for (2..18) |rows| try testing.expectEqual(.rot_and_ab_gemv, try gdnInRoute(&g, @intCast(rows)));
        }
    }
    g.in_proj_qkvz = .{ .bf16 = lin.t(&.{ 12288, 2048 }, .bfloat16) };
    try testing.expectError(error.UnsupportedGdnInFormat, gdnInRoute(&g, 1));
    g.in_proj_qkvz = null;
    try testing.expectError(error.UnsupportedGdnInFormat, gdnInRoute(&g, 1));

    const sp = buildScratchBufferPlan(.{
        .cfg = .{
            .vocab_size = 248320,
            .hidden_size = 2048,
            .num_hidden_layers = 40,
            .num_attention_heads = 16,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .hc_count = 4,
            .hc_lowrank = 256,
            .num_experts = 256,
            .num_experts_per_tok = 8,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .qsa = .{ .n_heads = 4, .head_dim = 128, .compress_ratio = 4, .budget = 2048 },
        },
        .active_route = .hint8,
        .regime = .decode_batch,
        .tokens_in_step = 1,
        .qsa_nb = 8192,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 6,
        .has_ple = false,
        .ple_n_heads = 16,
        .ple_ngram_size = 5,
        .emit_logits = true,
        .fast_caps = FastWeightCaps.all_fast,
    });
    // Slots of one phase never share bytes, nor do they with a slot outside the phases.
    const outputs = [_]usize{ sp.gdn_qkvz, sp.gdn_a, sp.gdn_b };
    for (outputs, 0..) |id, i| {
        try testing.expect(sp.plan.slots[id].enabled);
        try testing.expectEqual(PHASE_GDN, sp.plan.slots[id].phase);
        for (outputs[i + 1 ..]) |other| try testing.expect(id != other);
    }
    try testing.expectEqual(PHASE_PERSISTENT, sp.plan.slots[sp.mixed].phase);
}

test "forward_dataflow (#349): what the unpack of a packed trunk adds to the scratch" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    const MiB = 1024 * 1024;
    for ([_]u32{ 1, 12, 13, 16, 17, 64, 65, 511, 512, 5120, 18432 }) |rows| {
        var total: [2]u64 = undefined;
        for ([_]bool{ false, true }, &total) |packed_trunk, *bytes| {
            var caps = FastWeightCaps.all_fast;
            caps.transient_hint4l_unpack = true;
            caps.hint4v2_experts = true;
            caps.packed_trunk = packed_trunk;
            const sp = buildScratchBufferPlan(.{
                .cfg = cfg,
                .active_route = .hint8,
                .regime = if (rows == 1) .decode_batch else if (rows <= 16) .tree_verify else .prefill,
                .tokens_in_step = rows,
                .qsa_nb = 8192,
                .gdn_hv = 32,
                .gdn_hk = 16,
                .gdn_dk = 128,
                .sh_inter = 512,
                .ple_emb_dim = 2048,
                .ple_k_size = 6,
                .has_ple = true,
                .ple_n_heads = 16,
                .ple_ngram_size = 5,
                .emit_logits = true,
                .fast_caps = caps,
            });
            var phases: [quickweights.MAX_PHASES]u64 = @splat(0);
            for (sp.plan.slots[0..sp.plan.len]) |s| if (s.enabled) {
                phases[s.phase] += alignUp4096(@max(s.elemBytes(), 16));
            };
            bytes.* = phases[PHASE_PERSISTENT] + std.mem.max(u64, phases[1..]);

            const last_packed: TrunkUnpackSlots(u32) = .{ .gdn = 12, .attn = 12, .ple = 12, .shared_gu = 16, .shared_dn = 16, .hc_down = 64, .hc_up = 64 };
            inline for (@typeInfo(@TypeOf(sp.trunk_i8)).@"struct".field_names) |name| {
                errdefer std.debug.print("trunk_i8.{s}, {d} rows\n", .{ name, rows });
                try testing.expectEqual(packed_trunk and rows > @field(last_packed, name), sp.plan.slots[@field(sp.trunk_i8, name)].enabled);
            }
        }
        const added = total[1] - total[0];
        std.debug.print("[#349 trunk scratch] {d} rows: {d:.1} MiB, with a packed trunk {d:.1} MiB more\n", .{ rows, @as(f64, @floatFromInt(total[0])) / MiB, @as(f64, @floatFromInt(added)) / MiB });
        if (rows <= 12) try testing.expectEqual(@as(u64, 0), added);
        try testing.expect(added <= 25 * MiB);
    }

    // Hyper connections without the fused kernels (12, 13, 65 rows), and engrams wider than the model.
    for ([_]u32{ 12, 13, 65 }) |rows| {
        var caps = FastWeightCaps.all_fast;
        caps.joined_hc = false;
        caps.packed_trunk = true;
        const sp = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .prefill,
            .tokens_in_step = rows,
            .qsa_nb = 8192,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 4096,
            .ple_k_size = 6,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 5,
            .emit_logits = true,
            .fast_caps = caps,
        });
        for ([_]usize{ sp.trunk_i8.hc_down, sp.trunk_i8.hc_up }) |i| try testing.expectEqual(rows > 12, sp.plan.slots[i].enabled);
        try testing.expectEqual(@as(usize, if (rows > 12) 10240 * 4096 else 0), sp.plan.slots[sp.trunk_i8.ple].elemBytes());
    }
}

test "forward_dataflow: verifyTransientGuUnpacked fails closed when either half was not unpacked" {
    const testing = std.testing;
    try verifyTransientGuUnpacked(false, false, false);
    try verifyTransientGuUnpacked(true, true, true);
    try testing.expectError(error.TransientExpertsNotUnpacked, verifyTransientGuUnpacked(true, false, false));
    try testing.expectError(error.TransientExpertsNotUnpacked, verifyTransientGuUnpacked(true, true, false));
    try testing.expectError(error.TransientExpertsNotUnpacked, verifyTransientGuUnpacked(true, false, true));
}

test "forward_dataflow: shouldUseInlineHint4lStage1/2 bounds (S1 512..5120, S2 512..7168)" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40 });
    try testing.expectEqual(@as(u32, 5120), HINT4L_INLINE_S1_MAX_M);
    try testing.expectEqual(@as(u32, 7168), HINT4L_INLINE_S2_MAX_M);
    try testing.expect(!shouldUseInlineHint4lStage1(511, cfg, HINT4L_INLINE_S1_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage1(512, cfg, HINT4L_INLINE_S1_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage1(1004, cfg, HINT4L_INLINE_S1_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage1(2048, cfg, HINT4L_INLINE_S1_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage1(4096, cfg, HINT4L_INLINE_S1_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage1(5120, cfg, HINT4L_INLINE_S1_MAX_M));
    try testing.expect(!shouldUseInlineHint4lStage1(5121, cfg, HINT4L_INLINE_S1_MAX_M));
    try testing.expect(!shouldUseInlineHint4lStage1(5632, cfg, HINT4L_INLINE_S1_MAX_M));
    try testing.expect(!shouldUseInlineHint4lStage1(17725, cfg, HINT4L_INLINE_S1_MAX_M));
    // Override cap clamps cleanly and 0 disables inline Stage 1.
    try testing.expect(!shouldUseInlineHint4lStage1(512, cfg, 0));
    try testing.expect(shouldUseInlineHint4lStage1(3072, cfg, 3072));
    try testing.expect(!shouldUseInlineHint4lStage1(4096, cfg, 3072));
    try testing.expect(!shouldUseInlineHint4lStage1(5121, cfg, 8192));

    // Inline Stage-2 DET5 bounds (512..7168) and variant switch (bm32 <= 1004, bm64 > 1004).
    try testing.expect(!shouldUseInlineHint4lStage2(511, cfg, HINT4L_INLINE_S2_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage2(512, cfg, HINT4L_INLINE_S2_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage2(1004, cfg, HINT4L_INLINE_S2_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage2(2048, cfg, HINT4L_INLINE_S2_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage2(4096, cfg, HINT4L_INLINE_S2_MAX_M));
    try testing.expect(shouldUseInlineHint4lStage2(7168, cfg, HINT4L_INLINE_S2_MAX_M));
    try testing.expect(!shouldUseInlineHint4lStage2(7169, cfg, HINT4L_INLINE_S2_MAX_M));
    try testing.expect(!shouldUseInlineHint4lStage2(7680, cfg, HINT4L_INLINE_S2_MAX_M));
    try testing.expect(!shouldUseInlineHint4lStage2(17725, cfg, HINT4L_INLINE_S2_MAX_M));
    try testing.expect(!shouldUseInlineHint4lStage2(512, cfg, 0));
    try testing.expect(shouldUseInlineHint4lStage2(3072, cfg, 3072));
    try testing.expect(!shouldUseInlineHint4lStage2(4096, cfg, 3072));
    try testing.expect(!shouldUseInlineHint4lStage2(7169, cfg, 8192));
    try testing.expectEqual(turbonax_nax_int8.moe_coop_b256.Stage2BmVariant.bm32, selectInlineHint4lStage2Variant(512));
    try testing.expectEqual(turbonax_nax_int8.moe_coop_b256.Stage2BmVariant.bm32, selectInlineHint4lStage2Variant(1004));
    try testing.expectEqual(turbonax_nax_int8.moe_coop_b256.Stage2BmVariant.bm64, selectInlineHint4lStage2Variant(1005));
    try testing.expectEqual(turbonax_nax_int8.moe_coop_b256.Stage2BmVariant.bm64, selectInlineHint4lStage2Variant(7168));
}

test "forward_dataflow: shouldFlushLayerAsync covers M=1 decode, speculative verify, and 2-CB prefill encoding overlap" {
    const testing = std.testing;
    // Tiny test models (< 8 layers, e.g. 4L) stay strictly 1-CB (0 flushes).
    for (0..4) |li| {
        try testing.expect(!shouldFlushLayerAsync(.decode_batch, 1, 4, li));
        try testing.expect(!shouldFlushLayerAsync(.tree_verify, 4, 4, li));
        try testing.expect(!shouldFlushLayerAsync(.prefill, 17724, 4, li));
    }

    // 8-layer model: L0 and L3 (8/2 - 1) -> 2 flushes (3 CBs) for both M=1 and tree_verify M=2..16.
    var dec8_flushes: usize = 0;
    for (0..8) |li| {
        const f = shouldFlushLayerAsync(.decode_batch, 1, 8, li);
        try testing.expectEqual(li == 0 or li == 3, f);
        if (f) dec8_flushes += 1;
    }
    try testing.expectEqual(@as(usize, 2), dec8_flushes);
    for (2..17) |m_us| {
        const m: u32 = @intCast(m_us);
        var ver8_flushes: usize = 0;
        for (0..8) |li| {
            const f = shouldFlushLayerAsync(.tree_verify, m, 8, li);
            try testing.expectEqual(li == 0 or li == 3, f);
            if (f) ver8_flushes += 1;
        }
        try testing.expectEqual(@as(usize, 2), ver8_flushes);
    }

    // Real 40-layer M=1 decode: L0 and L19 (40/2 - 1) -> 2 flushes (3 CBs/tok, < MAX_INFLIGHT_CBS=10).
    var dec_flushes: usize = 0;
    for (0..40) |li| {
        const f = shouldFlushLayerAsync(.decode_batch, 1, 40, li);
        try testing.expectEqual(li == 0 or li == 19, f);
        if (f) dec_flushes += 1;
    }
    try testing.expectEqual(@as(usize, 2), dec_flushes);
    try testing.expect(1 + dec_flushes <= 3);
    try testing.expect(1 + dec_flushes < qs.HoldContext.MAX_INFLIGHT_CBS);

    // Real 40-layer speculative verify (2 <= M <= 16): L0 and L19 -> 2 flushes (3 CBs, < MAX_INFLIGHT_CBS=10).
    for (2..17) |m_us| {
        const m: u32 = @intCast(m_us);
        var ver_flushes: usize = 0;
        for (0..40) |li| {
            const f = shouldFlushLayerAsync(.tree_verify, m, 40, li);
            try testing.expectEqual(li == 0 or li == 19, f);
            if (f) ver_flushes += 1;
        }
        try testing.expectEqual(@as(usize, 2), ver_flushes);
        try testing.expect(1 + ver_flushes <= 3);
        try testing.expect(1 + ver_flushes < qs.HoldContext.MAX_INFLIGHT_CBS);
    }

    // Real 40-layer prefill (M >= 64): single flush after L3 -> 2 CBs total.
    for ([_]u32{ 64, 130, 562, 1779, 3401, 17724 }) |m| {
        var pf_flushes: usize = 0;
        for (0..40) |li| {
            const f = shouldFlushLayerAsync(.prefill, m, 40, li);
            try testing.expectEqual(li == 3, f);
            if (f) pf_flushes += 1;
        }
        try testing.expectEqual(@as(usize, 1), pf_flushes);
    }

    // Verify flush stride parameterisation (null = default L0+L19 = 2 flushes, 0 = off,
    // 2 = 20 flushes, 3 = 13 flushes, 4 = 10 flushes on 40L).
    for ([_]struct { stride: ?u32, want: usize }{
        .{ .stride = null, .want = 2 },
        .{ .stride = 0, .want = 0 },
        .{ .stride = 2, .want = 20 },
        .{ .stride = 3, .want = 13 },
        .{ .stride = 4, .want = 10 },
    }) |tc| {
        var cnt: usize = 0;
        for (0..40) |li| {
            if (shouldFlushLayerAsyncWithVerifyStride(.tree_verify, 8, 40, li, tc.stride)) cnt += 1;
        }
        try testing.expectEqual(tc.want, cnt);
    }

    // Multi-row batched decode (`M >= 2`) on 8L and 40L: L0 + mid_li -> 2 flushes (3 CBs total,
    // strictly below `HoldContext.MAX_INFLIGHT_CBS = 10`), overlapping CPU command encoding of
    // remaining layers behind GPU execution; 4L and M = 0 stay strictly 1-CB.
    for ([_]u32{ 2, 4, 8, 9, 16, 32 }) |m| {
        for (0..4) |li| {
            try testing.expect(!shouldFlushLayerAsync(.decode_batch, m, 4, li));
        }
        var dec8_b_flushes: usize = 0;
        for (0..8) |li| {
            const f = shouldFlushLayerAsync(.decode_batch, m, 8, li);
            try testing.expectEqual(li == 0 or li == 3, f);
            if (f) dec8_b_flushes += 1;
        }
        try testing.expectEqual(@as(usize, 2), dec8_b_flushes);

        var dec40_b_flushes: usize = 0;
        for (0..40) |li| {
            const f = shouldFlushLayerAsync(.decode_batch, m, 40, li);
            try testing.expectEqual(li == 0 or li == 19, f);
            if (f) dec40_b_flushes += 1;
        }
        try testing.expectEqual(@as(usize, 2), dec40_b_flushes);
        try testing.expect(1 + dec40_b_flushes < qs.HoldContext.MAX_INFLIGHT_CBS);
    }

    // Small prefill (M < 64), out-of-range verify (M > 16), and M = 0 stay strictly 1-CB.
    try testing.expect(!shouldFlushLayerAsync(.prefill, 32, 40, 3));
    try testing.expect(!shouldFlushLayerAsync(.tree_verify, 17, 40, 0));
    try testing.expect(!shouldFlushLayerAsync(.tree_verify, 17, 40, 19));
    try testing.expect(!shouldFlushLayerAsync(.decode_batch, 0, 40, 0));
    try testing.expect(!shouldFlushLayerAsync(.decode_batch, 0, 40, 19));
}

test "forward_dataflow: the fused oQ4e layers take Q8-G64 weights only (#146)" {
    const testing = std.testing;
    const Lin = struct {
        fn make(n: i32, bits: u8) model_weights.LinearTensor {
            var w: qs.Tensor = .{};
            w.ndim = 2;
            w.shape[0] = n;
            return .{ .affine = .{ .w_q = w, .scales = .{}, .biases = .{}, .bits = bits, .group_size = 64 } };
        }
        fn bf16(n: i32) model_weights.LinearTensor {
            var w: qs.Tensor = .{};
            w.ndim = 2;
            w.shape[0] = n;
            w.dtype = .bfloat16;
            return .{ .bf16 = w };
        }
    };
    const cfg = served_model.withServedSizes(.{});
    const z: qs.Tensor = .{};

    const gdn: model_weights.GdnTensorBlock = .{
        .in_proj_qkv = Lin.make(8192, 8),
        .in_proj_z = Lin.make(4096, 8),
        .in_proj_a = Lin.make(32, 8),
        .in_proj_b = Lin.make(32, 8),
        .out_proj = Lin.make(2048, 8),
        .conv1d_w = z,
        .a_log = z,
        .dt_bias = z,
        .norm_w = z,
    };
    try testing.expect(layerFitsOq4eGdn(&gdn));
    inline for (.{ "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj" }) |name| {
        const rows = linearOutDim(@field(gdn, name));
        for ([_]model_weights.LinearTensor{ Lin.bf16(rows), Lin.make(rows, 6) }) |other| {
            var g = gdn;
            @field(g, name) = other;
            try testing.expect(!layerFitsOq4eGdn(&g));
        }
    }

    const attn: model_weights.FullAttnTensorBlock = .{
        .q_proj = Lin.make(8192, 8),
        .k_proj = Lin.make(512, 8),
        .v_proj = Lin.make(512, 8),
        .o_proj = Lin.make(2048, 8),
        .q_norm = z,
        .k_norm = z,
        .idx_qk = Lin.make(640, 8),
        .idx_q_norm = z,
        .idx_k_norm = z,
    };
    try testing.expect(layerFitsOq4eFullAttn(cfg, &attn));
    inline for (.{ "q_proj", "k_proj", "v_proj", "idx_qk", "o_proj" }) |name| {
        const rows = linearOutDim(@field(attn, name));
        for ([_]model_weights.LinearTensor{ Lin.bf16(rows), Lin.make(rows, 6) }) |other| {
            var f = attn;
            @field(f, name) = other;
            try testing.expect(!layerFitsOq4eFullAttn(cfg, &f));
        }
    }
}

test "forward_dataflow: [verify-ready] V01-V06 single-owner verifyReady accepts HINT4L and refuses every failing TSV path" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const dummyHint8 = struct {
        fn make(n: i32, k: i32) model_weights.LinearTensor {
            var wq: qs.Tensor = .{};
            wq.ndim = 2;
            wq.shape[0] = n;
            wq.shape[1] = k;
            wq.dtype = .int8;
            var ws: qs.Tensor = .{};
            ws.ndim = 2;
            ws.shape[0] = n;
            ws.shape[1] = @max(@divTrunc(k, 256), 1);
            ws.dtype = .float32;
            return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
        }
        fn makeBf16(n: i32, k: i32) model_weights.LinearTensor {
            var t: qs.Tensor = .{};
            t.ndim = 2;
            t.shape[0] = n;
            t.shape[1] = k;
            t.dtype = .bfloat16;
            return .{ .bf16 = t };
        }
    };

    const base_cfg = served_model.withServedSizes(.{
        .vocab_size = 248320,
        .num_hidden_layers = 4,
        .full_attention_interval = 4,
        .gdn_state_f32 = false,
        .hint8 = .{ .enabled = true, .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
    });

    const makeValidLayers = struct {
        fn dummyHc() model_weights.HcTensorBlock {
            const z: qs.Tensor = .{};
            return .{
                .hc_norm = z,
                .down = dummyHint8.makeBf16(256, 8192),
                .up = dummyHint8.makeBf16(8192, 256),
            };
        }
        fn dummyMoe() model_weights.MoeTensorBlock {
            const z: qs.Tensor = .{};
            return .{
                .router = dummyHint8.makeBf16(256, 2048),
                .experts = .{ .bf16 = .{ .gu_w = z, .dn_w = z } },
                .shared_gate = dummyHint8.makeBf16(512, 2048),
                .shared_up = dummyHint8.makeBf16(512, 2048),
                .shared_down = dummyHint8.makeBf16(2048, 512),
                .shared_expert_gate = dummyHint8.makeBf16(1, 2048),
            };
        }
        fn build(a: std.mem.Allocator) ![]model_weights.LayerTensors {
            const z: qs.Tensor = .{};
            const layers = try a.alloc(model_weights.LayerTensors, 4);
            for (layers, 0..) |*lw, li| {
                if (li < 3) {
                    lw.* = .{
                        .hc_attn = dummyHc(),
                        .hc_mlp = dummyHc(),
                        .attn = .{ .linear = .{
                            .in_proj_qkv = dummyHint8.make(8192, 2048),
                            .in_proj_z = dummyHint8.make(4096, 2048),
                            .in_proj_a = dummyHint8.makeBf16(32, 2048),
                            .in_proj_b = dummyHint8.makeBf16(32, 2048),
                            .in_proj_qkvz = dummyHint8.make(12288, 2048),
                            .in_proj_ab_t = .{ .raw = z },
                            .out_proj = dummyHint8.make(2048, 4096),
                            .conv1d_w = z,
                            .a_log = z,
                            .a_log_bf16 = z,
                            .dt_bias = z,
                            .norm_w = z,
                        } },
                        .moe = dummyMoe(),
                    };
                } else {
                    lw.* = .{
                        .hc_attn = dummyHc(),
                        .hc_mlp = dummyHc(),
                        .attn = .{ .full = .{
                            .q_proj = dummyHint8.make(8192, 2048),
                            .k_proj = dummyHint8.make(512, 2048),
                            .v_proj = dummyHint8.make(512, 2048),
                            .o_proj = dummyHint8.make(2048, 4096),
                            .q_norm = z,
                            .k_norm = z,
                            .idx_qk = dummyHint8.make(640, 2048),
                            .idx_q_norm = z,
                            .idx_k_norm = z,
                            .joined_qkvi = dummyHint8.make(9856, 2048),
                        } },
                        .moe = dummyMoe(),
                    };
                }
            }
            return layers;
        }
    };

    const zt: qs.Tensor = .{};
    var base_w: model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = zt },
        .lm_head = dummyHint8.make(248320, 2048),
        .final_mixer = makeValidLayers.dummyHc(),
        .layers = try makeValidLayers.build(alloc),
        .gdn_q_scale_bf16 = zt,
        .gdn_k_scale_bf16 = zt,
    };
    defer alloc.free(base_w.layers);

    // Baseline: shipped HINT4L pack is verify-ready up to MAX_NB_HIST blocks.
    try testing.expect(verifyReady(.hint8, base_cfg, &base_w, turbonax_qsa.verify_score_decode.MAX_NB_HIST) == .ready);

    // B1: QSA indexer budget != 2048 -> refused naming the value.
    {
        var cfg_b1 = base_cfg;
        cfg_b1.qsa.budget = 1024;
        const r = verifyReady(.hint8, cfg_b1, &base_w, 8192);
        try testing.expect(r == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.model_value_not_served, r.unsupported.kind);
        try testing.expectEqualStrings("indexer_budget", r.unsupported.detail);
    }

    // B2: Context window exceeding BF16 verify_score_decode MAX_NB_HIST -> refused naming unsupported_context_window.
    {
        const r = verifyReady(.hint8, base_cfg, &base_w, turbonax_qsa.verify_score_decode.MAX_NB_HIST + 1);
        try testing.expect(r == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.unsupported_context_window, r.unsupported.kind);
        try testing.expectEqualStrings("QSA history blocks exceed BF16 verify_score_decode MAX_NB_HIST (262144 blocks / 1048576 tokens)", r.unsupported.detail);
    }

    // Weight-derived GDN geometry mismatch (non-blocking 1): non-32 in_proj_a -> refused even if cfg has hq=16.
    {
        var w_gdn_geom = base_w;
        const layers_g = try makeValidLayers.build(alloc);
        defer alloc.free(layers_g);
        layers_g[2].attn.linear.in_proj_a = dummyHint8.makeBf16(16, 2048);
        w_gdn_geom.layers = layers_g;
        const r = verifyReady(.hint8, base_cfg, &w_gdn_geom, 8192);
        try testing.expect(r == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.unsupported_gdn_geometry, r.unsupported.kind);
        try testing.expectEqual(@as(?u32, 2), r.unsupported.layer);
    }

    // V01: Pure HINT8 pack with F32 GDN state -> refused naming f32_gdn_state.
    {
        var cfg_v01 = base_cfg;
        cfg_v01.gdn_state_f32 = true;
        const r = verifyReady(.hint8, cfg_v01, &base_w, 8192);
        try testing.expect(r == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.f32_gdn_state, r.unsupported.kind);
    }

    // V02 / V06: HINT4L with quantized in_proj_a/b (in_proj_ab_t == null) or non-hint8 out_proj -> refused naming layer 1.
    {
        var w_v02 = base_w;
        const layers_v02 = try makeValidLayers.build(alloc);
        defer alloc.free(layers_v02);
        layers_v02[1].attn.linear.in_proj_ab_t = null;
        w_v02.layers = layers_v02;
        const r = verifyReady(.hint8, base_cfg, &w_v02, 8192);
        try testing.expect(r == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.layer_gdn_not_verify_ready, r.unsupported.kind);
        try testing.expectEqual(@as(?u32, 1), r.unsupported.layer);
    }
    {
        var w_out = base_w;
        const layers_out = try makeValidLayers.build(alloc);
        defer alloc.free(layers_out);
        layers_out[0].attn.linear.out_proj = dummyHint8.makeBf16(2048, 4096);
        w_out.layers = layers_out;
        const r = verifyReady(.hint8, base_cfg, &w_out, 8192);
        try testing.expect(r == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.layer_gdn_not_verify_ready, r.unsupported.kind);
        try testing.expectEqual(@as(?u32, 0), r.unsupported.layer);
    }

    // V03 / V04: HINT4L pack (`gdn_state_f32 == false`) checked under `.oq4e` is refused (`f32_gdn_state`),
    // while a complete oQ4e pack (`gdn_state_f32 == true`, Q8-G64 GDN/Attn, F32 Q/K norm, Q6-G64 LM head,
    // folded Q4-G64/Q8-G128 MoE) passes `verifyReady(.oq4e, ...)` and refuses missing oQ4e invariants.
    {
        const r = verifyReady(.oq4e, base_cfg, &base_w, 8192);
        try testing.expect(r == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.f32_gdn_state, r.unsupported.kind);
    }
    {
        const makeAffine = struct {
            fn tensor(n: i32, k: i32, bits: u8, gs: u16) model_weights.LinearTensor {
                const w_cols: i32 = @divExact(k * @as(i32, bits), 32);
                const g_cols: i32 = @divExact(k, @as(i32, gs));
                return .{ .affine = .{
                    .w_q = qs.Tensor.initContiguous(null, 0, null, &.{ n, w_cols }, .uint32) catch unreachable,
                    .scales = qs.Tensor.initContiguous(null, 0, null, &.{ n, g_cols }, .bfloat16) catch unreachable,
                    .biases = qs.Tensor.initContiguous(null, 0, null, &.{ n, g_cols }, .bfloat16) catch unreachable,
                    .bits = bits,
                    .group_size = gs,
                } };
            }
        }.tensor;

        var oq4e_cfg = base_cfg;
        oq4e_cfg.gdn_state_f32 = true;
        oq4e_cfg.num_experts_per_tok = 8;
        oq4e_cfg.moe_intermediate_size = 512;
        oq4e_cfg.shared_expert_intermediate_size = 512;

        const q4_experts: model_weights.RoutedExpertsTensor = .{ .q4_g64 = .{
            .gu_w = qs.Tensor.initContiguous(null, 0, null, &.{ 256, 1024, 256 }, .uint32) catch unreachable,
            .gu_s = qs.Tensor.initContiguous(null, 0, null, &.{ 256, 1024, 32 }, .bfloat16) catch unreachable,
            .gu_b = qs.Tensor.initContiguous(null, 0, null, &.{ 256, 1024, 32 }, .bfloat16) catch unreachable,
            .dn_w = qs.Tensor.initContiguous(null, 0, null, &.{ 256, 2048, 64 }, .uint32) catch unreachable,
            .dn_s = qs.Tensor.initContiguous(null, 0, null, &.{ 256, 2048, 8 }, .bfloat16) catch unreachable,
            .dn_b = qs.Tensor.initContiguous(null, 0, null, &.{ 256, 2048, 8 }, .bfloat16) catch unreachable,
        } };
        const oq4e_moe: model_weights.MoeTensorBlock = .{
            .router = dummyHint8.makeBf16(256, 2048),
            .shared_expert_gate = makeAffine(1, 2048, 8, 64),
            .shared_gate = makeAffine(512, 2048, 8, 128),
            .shared_up = makeAffine(512, 2048, 8, 128),
            .shared_down = makeAffine(2048, 512, 8, 128),
            .experts = q4_experts,
        };
        const f32_d256 = qs.Tensor.initContiguous(null, 0, null, &.{256}, .float32) catch unreachable;
        const f32_inv = qs.Tensor.initContiguous(null, 0, null, &.{32}, .float32) catch unreachable;
        const oq4e_layers = try alloc.alloc(model_weights.LayerTensors, 4);
        defer alloc.free(oq4e_layers);
        for (0..3) |li| {
            oq4e_layers[li] = .{
                .hc_attn = makeValidLayers.dummyHc(),
                .hc_mlp = makeValidLayers.dummyHc(),
                .attn = .{ .linear = .{
                    .in_proj_qkv = makeAffine(8192, 2048, 8, 64),
                    .in_proj_z = makeAffine(4096, 2048, 8, 64),
                    .in_proj_a = makeAffine(32, 2048, 8, 64),
                    .in_proj_b = makeAffine(32, 2048, 8, 64),
                    .out_proj = makeAffine(2048, 4096, 8, 64),
                    .conv1d_w = zt,
                    .a_log = zt,
                    .a_log_bf16 = dummyHint8.makeBf16(1, 32).bf16,
                    .dt_bias = zt,
                    .norm_w = zt,
                } },
                .moe = oq4e_moe,
            };
        }
        oq4e_layers[3] = .{
            .hc_attn = makeValidLayers.dummyHc(),
            .hc_mlp = makeValidLayers.dummyHc(),
            .attn = .{ .full = .{
                .q_proj = makeAffine(8192, 2048, 8, 64),
                .k_proj = makeAffine(512, 2048, 8, 64),
                .v_proj = makeAffine(512, 2048, 8, 64),
                .o_proj = makeAffine(2048, 4096, 8, 64),
                .idx_qk = makeAffine(640, 2048, 8, 64),
                .q_norm = zt,
                .k_norm = zt,
                .q_norm_f32 = f32_d256,
                .k_norm_f32 = f32_d256,
                .idx_q_norm = zt,
                .idx_k_norm = zt,
            } },
            .moe = oq4e_moe,
        };

        var oq4e_w = base_w;
        oq4e_w.layers = oq4e_layers;
        oq4e_w.attn_rope_inv_freq_f32 = f32_inv;
        oq4e_w.lm_head = makeAffine(248320, 2048, 6, 64);

        try testing.expect(verifyReady(.oq4e, oq4e_cfg, &oq4e_w, turbonax_qsa.verify_score_decode.MAX_NB_HIST) == .ready);

        const r_ctx = verifyReady(.oq4e, oq4e_cfg, &oq4e_w, turbonax_qsa.verify_score_decode.MAX_NB_HIST + 1);
        try testing.expect(r_ctx == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.unsupported_context_window, r_ctx.unsupported.kind);
        try testing.expectEqualStrings("QSA history blocks exceed BF16 verify_score_decode MAX_NB_HIST (262144 blocks / 1048576 tokens)", r_ctx.unsupported.detail);

        // Missing F32 Q-norm -> refused naming layer 3.
        oq4e_layers[3].attn.full.q_norm_f32 = null;
        const r_qn = verifyReady(.oq4e, oq4e_cfg, &oq4e_w, 8192);
        try testing.expect(r_qn == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.layer_full_attn_not_verify_ready, r_qn.unsupported.kind);
        try testing.expectEqual(@as(?u32, 3), r_qn.unsupported.layer);
        oq4e_layers[3].attn.full.q_norm_f32 = f32_d256;

        // Non-Q8-G64 GDN out_proj -> refused naming layer 1.
        oq4e_layers[1].attn.linear.out_proj = dummyHint8.makeBf16(2048, 4096);
        const r_gdn = verifyReady(.oq4e, oq4e_cfg, &oq4e_w, 8192);
        try testing.expect(r_gdn == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.layer_gdn_not_verify_ready, r_gdn.unsupported.kind);
        try testing.expectEqual(@as(?u32, 1), r_gdn.unsupported.layer);
        oq4e_layers[1].attn.linear.out_proj = makeAffine(2048, 4096, 8, 64);

        // Non-Q6-G64 LM head -> refused.
        oq4e_w.lm_head = dummyHint8.makeBf16(248320, 2048);
        const r_lm = verifyReady(.oq4e, oq4e_cfg, &oq4e_w, 8192);
        try testing.expect(r_lm == .unsupported);
    }

    // V05: HINT8 with unjoined Q/K/V (joined_qkvi == null) or non-16x256 geometry -> refused.
    {
        var w_v05 = base_w;
        const layers_v05 = try makeValidLayers.build(alloc);
        defer alloc.free(layers_v05);
        layers_v05[3].attn.full.joined_qkvi = null;
        w_v05.layers = layers_v05;
        const r = verifyReady(.hint8, base_cfg, &w_v05, 8192);
        try testing.expect(r == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.layer_full_attn_not_verify_ready, r.unsupported.kind);
        try testing.expectEqual(@as(?u32, 3), r.unsupported.layer);
    }
    {
        var cfg_v05g = base_cfg;
        cfg_v05g.head_dim = 128;
        const r = verifyReady(.hint8, cfg_v05g, &base_w, 8192);
        try testing.expect(r == .unsupported);
        try testing.expectEqual(VerifyRefusalKind.model_value_not_served, r.unsupported.kind);
        try testing.expectEqualStrings("head_dim", r.unsupported.detail);
    }
}

test "forward_dataflow: QSA score sub-chunk tiling keeps 48 MiB cap with GPU core floor and prevents i32 overflow up to 1M" {
    const testing = std.testing;
    try testing.expectEqual(@as(u32, 64), qsaScoreCoreFloorRows(0));
    try testing.expectEqual(@as(u32, 64), qsaScoreCoreFloorRows(10));
    try testing.expectEqual(@as(u32, 64), qsaScoreCoreFloorRows(40));
    try testing.expectEqual(@as(u32, 64), qsaScoreCoreFloorRows(64));
    try testing.expectEqual(@as(u32, 128), qsaScoreCoreFloorRows(76));
    try testing.expectEqual(@as(u32, 128), qsaScoreCoreFloorRows(80));
    try testing.expectEqual(@as(u32, 128), qsaScoreCoreFloorRows(128));
    try testing.expectEqual(@as(u32, 192), qsaScoreCoreFloorRows(129));

    // Below 512K (nb <= 131072): identical 48 MiB tiling on both <=64-core Macs and 80-core M5 Ultra.
    for ([_]u32{ 0, 40, 64, 80 }) |cores| {
        try testing.expectEqual(@as(u32, 4096), computeQsaScoreTileRows(4096, 4096, .float16, cores));
        try testing.expectEqual(@as(u32, 1536), computeQsaScoreTileRows(18432, 16384, .float16, cores));
        try testing.expectEqual(@as(u32, 768), computeQsaScoreTileRows(18432, 32768, .float16, cores));
        try testing.expectEqual(@as(u32, 384), computeQsaScoreTileRows(18432, 65536, .float16, cores));
        try testing.expectEqual(@as(u32, 192), computeQsaScoreTileRows(18432, 131072, .float16, cores));
    }

    // Above 512K (nb > 131072, up to 1M): <=64 cores stays 64 rows (32 MiB at 1M);
    // 80 cores lifts to 128 rows (64 MiB at 1M) so all 80 GPU cores stay fed.
    const tile_1m_40c = computeQsaScoreTileRows(18432, 262144, .float16, 40);
    try testing.expectEqual(@as(u32, 64), tile_1m_40c);
    try testing.expectEqual(@as(u32, 64), computeQsaScoreTileRows(18432, 262144, .float16, 64));
    try testing.expect(@as(u64, tile_1m_40c) * 262144 * 2 <= QSA_SCORE_MAX_BYTES);

    const tile_1m_80c = computeQsaScoreTileRows(18432, 262144, .float16, 80);
    try testing.expectEqual(@as(u32, 128), tile_1m_80c);
    try testing.expectEqual(@as(u32, 0), tile_1m_80c % 64);
    try testing.expectEqual(@as(u32, 128), computeQsaScoreTileRows(18432, 131073, .float16, 80));
    try testing.expectEqual(@as(u32, 128), computeQsaScoreTileRows(18432, 196608, .float16, 80));
    try testing.expect(@as(u64, tile_1m_80c) * 262144 <= @as(u64, std.math.maxInt(i32)));

    // Non-NAX float32 score path (e.g. M2/M3 Ultra 76-80 cores): stays identical to trunk (64 rows).
    try testing.expectEqual(@as(u32, 64), computeQsaScoreTileRows(18432, 131072, .float32, 80));
    try testing.expectEqual(@as(u32, 64), computeQsaScoreTileRows(18432, 262144, .float32, 80));
    try testing.expectEqual(@as(u32, 64), computeQsaScoreTileRows(18432, 131072, .float32, 76));
    try testing.expectEqual(@as(u32, 64), computeQsaScoreTileRows(18432, 262144, .float32, 76));

    // Runtime tiling inside 1M buffers: 40c (32 MiB) -> 512/64; 80c (64 MiB) -> 1024/192/128.
    const buf_elems_40c: usize = @as(usize, tile_1m_40c) * 262144;
    try testing.expectEqual(@as(u32, 512), computeQsaScoreRuntimeTileRows(18432, 32768, buf_elems_40c));
    try testing.expectEqual(@as(u32, 64), computeQsaScoreRuntimeTileRows(18432, 262144, buf_elems_40c));
    const buf_elems_80c: usize = @as(usize, tile_1m_80c) * 262144;
    try testing.expectEqual(@as(u32, 1024), computeQsaScoreRuntimeTileRows(18432, 32768, buf_elems_80c));
    try testing.expectEqual(@as(u32, 192), computeQsaScoreRuntimeTileRows(18432, 131073, buf_elems_80c));
    try testing.expectEqual(@as(u32, 128), computeQsaScoreRuntimeTileRows(18432, 262144, buf_elems_80c));

    // Exact scratch accounting at 1M for 40c vs 80c: 512K identical, 1M differs by exact +32 MiB.
    const cfg_35b = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    const spec_512k_40c: StepScratchSpec = .{
        .cfg = cfg_35b,
        .active_route = .hint8,
        .regime = .prefill,
        .tokens_in_step = 18_432,
        .qsa_nb = 131_072,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = true,
        .ple_n_heads = 4,
        .ple_ngram_size = 2,
        .emit_logits = true,
        .fast_caps = .all_fast,
        .gpu_cores = 40,
    };
    var spec_512k_80c = spec_512k_40c;
    spec_512k_80c.gpu_cores = 80;
    try testing.expectEqual(exactStepScratchBytes(spec_512k_40c), exactStepScratchBytes(spec_512k_80c));

    var spec_1m_40c = spec_512k_40c;
    spec_1m_40c.qsa_nb = 262_144;
    var spec_1m_80c = spec_1m_40c;
    spec_1m_80c.gpu_cores = 80;
    const b40 = exactStepScratchBytes(spec_1m_40c);
    const b80 = exactStepScratchBytes(spec_1m_80c);
    try testing.expectEqual(b40 + 32 * 1024 * 1024, b80);
    try testing.expectEqual(buildScratchBufferPlan(spec_1m_80c).plan.exactBytes(), b80);
    try testing.expect(b80 < 3 * 1024 * 1024 * 1024);
}

test "forward_dataflow (#21): prefill_router=bf16 default sizes r_logits_mlx and split-K scratch; int8 override disables both" {
    const testing = std.testing;
    const cfg_35b = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    for ([_]u32{ 32, 65, 512, 1024 }) |m| {
        const spec_default: StepScratchSpec = .{
            .cfg = cfg_35b,
            .active_route = .hint8,
            .regime = .prefill,
            .tokens_in_step = m,
            .qsa_nb = 128,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 1024,
            .ple_k_size = 4,
            .has_ple = true,
            .ple_n_heads = 8,
            .ple_ngram_size = 3,
            .emit_logits = true,
            .fast_caps = FastWeightCaps.all_fast,
        };
        const sp_bf = buildScratchBufferPlan(spec_default);
        try testing.expect(sp_bf.plan.slots[sp_bf.r_logits_mlx].enabled);
        try testing.expectEqual(PHASE_MOE, sp_bf.plan.slots[sp_bf.r_logits_mlx].phase);
        const expect_splitk = (m >= 65 and m <= 1023);
        try testing.expectEqual(expect_splitk, sp_bf.plan.slots[sp_bf.router_splitk_scratch].enabled);
        if (expect_splitk) {
            try testing.expectEqual(PHASE_MOE, sp_bf.plan.slots[sp_bf.router_splitk_scratch].phase);
        }

        var spec_i8 = spec_default;
        spec_i8.prefill_router = .int8;
        const sp_i8 = buildScratchBufferPlan(spec_i8);
        try testing.expect(!sp_i8.plan.slots[sp_i8.r_logits_mlx].enabled);
        try testing.expect(!sp_i8.plan.slots[sp_i8.router_splitk_scratch].enabled);
    }
    const sc_default = computeExecutorScratchBytesWithDrafter(cfg_35b, .hint8, 32768, 1024, 8, 32, 16, 128, 512, 1024, 4, true, 8, FastWeightCaps.all_fast, 0, 0);
    const sc_bf = computeExecutorScratchBytesFull(cfg_35b, .hint8, 32768, 1024, 8, 32, 16, 128, 512, 1024, 4, true, 8, FastWeightCaps.all_fast, 0, 0, .bf16);
    try testing.expectEqual(sc_default, sc_bf);
}

test "forward_dataflow: oq4e_compact_moe scratch plan enables compact slots, drops legacy MoE, and cuts PHASE_MOE bytes" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40 });
    try testing.expect(!hasOq4eCompactMoe(.oq4e, 1, cfg));
    try testing.expect(!hasOq4eCompactMoe(.oq4e, 16, cfg));
    try testing.expect(hasOq4eCompactMoe(.oq4e, 17, cfg));
    try testing.expect(hasOq4eCompactMoe(.oq4e, 512, cfg));
    try testing.expect(hasOq4eCompactMoe(.oq4e, 17725, cfg));
    try testing.expect(!hasOq4eCompactMoe(.hint8, 512, cfg));

    const phaseBytes = struct {
        fn calc(plan: *const quickweights.BufferPlan(SCRATCH_PLAN_CAP), phase: u8) u64 {
            var total: u64 = 0;
            for (plan.slots[0..plan.len]) |s| {
                if (s.enabled and s.phase == phase) total += alignUp4096(@max(s.elemBytes(), 16));
            }
            return total;
        }
    }.calc;

    const compact_caps: FastWeightCaps = .{ .oq4e_compact_moe = true, .nax_qsa = true };
    const legacy_caps: FastWeightCaps = .{ .oq4e_compact_moe = false, .nax_qsa = true };

    for ([_]u32{ 512, 4096, 17725 }) |m| {
        const sp_new = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .oq4e,
            .regime = .prefill,
            .tokens_in_step = m,
            .qsa_nb = 8192,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 2048,
            .ple_k_size = 4,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 3,
            .emit_logits = true,
            .fast_caps = compact_caps,
        });
        const sp_old = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .oq4e,
            .regime = .prefill,
            .tokens_in_step = m,
            .qsa_nb = 8192,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 2048,
            .ple_k_size = 4,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 3,
            .emit_logits = true,
            .fast_caps = legacy_caps,
        });
        try testing.expect(sp_new.plan.slots[sp_new.oq4e_route_counts].enabled);
        try testing.expect(sp_new.plan.slots[sp_new.oq4e_route_offsets].enabled);
        try testing.expect(sp_new.plan.slots[sp_new.oq4e_tiles].enabled);
        try testing.expect(sp_new.plan.slots[sp_new.oq4e_tile_count].enabled);
        try testing.expect(sp_new.plan.slots[sp_new.oq4e_inv_order].enabled);
        try testing.expect(sp_new.plan.slots[sp_new.oq4e_row_map].enabled);
        try testing.expect(sp_new.plan.slots[sp_new.oq4e_down_out].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.moe_id_toks].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.moe_y1].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.moe_g].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.moe_u].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.moe_mid_q].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.moe_mid_s].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.moe_y2_acc].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.moe_y2_hi].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.moe_y2_bf16].enabled);
        try testing.expect(!sp_new.plan.slots[sp_new.sh_gated].enabled);
        try testing.expect(!sp_old.plan.slots[sp_old.oq4e_down_out].enabled);
        try testing.expect(sp_old.plan.slots[sp_old.moe_y1].enabled);
        try testing.expect(phaseBytes(&sp_new.plan, PHASE_MOE) < phaseBytes(&sp_old.plan, PHASE_MOE));
    }

    const sp_dec = buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .oq4e,
        .regime = .decode_batch,
        .tokens_in_step = 16,
        .qsa_nb = 8192,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 3,
        .emit_logits = true,
        .fast_caps = compact_caps,
    });
    try testing.expect(!sp_dec.plan.slots[sp_dec.oq4e_down_out].enabled);
    try testing.expect(sp_dec.plan.slots[sp_dec.oq4e_moe_h].enabled);
    try testing.expect(sp_dec.plan.slots[sp_dec.moe_y2_acc].enabled);
    try testing.expect(sp_dec.plan.slots[sp_dec.moe_id_toks].enabled);
}

test "forward_dataflow: cold-PLE verify reuses hoisted PHASE_PERSISTENT ple_zero_state without scratch alloc (#68 item 3)" {
    const testing = std.testing;
    const dummy_zero_buf: ?*anyopaque = @ptrFromInt(0x200000);
    const dummy_prev_buf: ?*anyopaque = @ptrFromInt(0x300000);
    const hoisted_zero = try qs.Tensor.initContiguous(dummy_zero_buf, 0, null, &.{ 1, 9, 8192 }, .bfloat16);
    const warm_prev = try qs.Tensor.initContiguous(dummy_prev_buf, 0, null, &.{ 9, 8192 }, .bfloat16);

    // Cold PLE (!has_prev): zero-copy view of pre-planned hoisted zero state, zero arena allocation.
    const cold_v = try resolveColdPlePrev2d(hoisted_zero, warm_prev, false, 9, 8192);
    try testing.expectEqual(dummy_zero_buf, cold_v.mtlBuf());
    try testing.expectEqualSlices(i32, &.{ 9, 8192 }, cold_v.shape[0..2]);

    // Warm PLE (has_prev): returns live prev_2d directly even when hoisted zero is null.
    const warm_v = try resolveColdPlePrev2d(null, warm_prev, true, 9, 8192);
    try testing.expectEqual(dummy_prev_buf, warm_v.mtlBuf());

    // Fail-closed when hoisted zero is missing or shape mismatches on cold PLE.
    try testing.expectError(error.InvalidShape, resolveColdPlePrev2d(null, warm_prev, false, 9, 8192));
    try testing.expectError(error.InvalidShape, resolveColdPlePrev2d(hoisted_zero, warm_prev, false, 10, 8192));

    // Confirm StepScratchPlan always plans `ple_zero_state` in PHASE_PERSISTENT for tree_verify with PLE.
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40, .has_ple = true });
    const sp = buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .tree_verify,
        .tokens_in_step = 8,
        .qsa_nb = 128,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 1024,
        .ple_k_size = 4,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 3,
        .emit_logits = true,
        .fast_caps = FastWeightCaps.all_fast,
    });
    try testing.expect(sp.plan.slots[sp.ple_zero_state].enabled);
    try testing.expectEqual(PHASE_PERSISTENT, sp.plan.slots[sp.ple_zero_state].phase);
}

test "forward_dataflow: plan-vs-encoder mismatch fails closed with VerifyUnsupported" {
    const testing = std.testing;
    const dummy_buf: ?*anyopaque = @ptrFromInt(0x100000);
    const makeT = struct {
        fn f(shape: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(dummy_buf, 0, null, shape, dt) catch unreachable;
        }
    }.f;
    const makeAffine = struct {
        fn f(out_d: i32, in_d: i32, bits: u8, gs: u16) model_weights.LinearTensor {
            return .{ .affine = .{
                .w_q = makeT(&.{ out_d, @divExact(in_d * @as(i32, bits), 32) }, .uint32),
                .scales = makeT(&.{ out_d, @divExact(in_d, @as(i32, gs)) }, .bfloat16),
                .biases = makeT(&.{ out_d, @divExact(in_d, @as(i32, gs)) }, .bfloat16),
                .bits = bits,
                .group_size = gs,
            } };
        }
    }.f;

    // 1. Shared HC affine predicate checks: Q8-G64 block dimensions & inject.
    const good_hc: model_weights.HcTensorBlock = .{
        .hc_norm = makeT(&.{ 4, 2048 }, .bfloat16),
        .down = makeAffine(256, 8192, 8, 64),
        .up = makeAffine(8192, 256, 8, 64),
        .inject = makeAffine(4, 8192, 8, 64),
    };
    try testing.expect(isAffineQ8HcBlock(good_hc, true));
    try testing.expect(isAffineQ8HcBlock(good_hc, false));

    var bad_lr_hc = good_hc;
    bad_lr_hc.down = makeAffine(128, 8192, 8, 64);
    try testing.expect(!isAffineQ8HcBlock(bad_lr_hc, false));

    var no_inj_hc = good_hc;
    no_inj_hc.inject = null;
    try testing.expect(isAffineQ8HcBlock(no_inj_hc, false));
    try testing.expect(!isAffineQ8HcBlock(no_inj_hc, true));

    // 2. Legacy HC scratch fails closed when fast affine HC plan disabled legacy slots.
    const affine_only_hc_sc: HcScratch = .{
        .n4 = makeT(&.{ 65, 4, 2048 }, .bfloat16),
        .down = makeT(&.{ 65, 256 }, .bfloat16),
        .act = makeT(&.{ 65, 256 }, .bfloat16),
        .ones_lr = makeT(&.{ 65, 256 }, .bfloat16),
        .sigtab_bf16 = makeT(&.{65536}, .bfloat16),
    };
    try testing.expectError(error.VerifyUnsupported, LegacyHcScratch.from(affine_only_hc_sc));

    // Falling through `encodeHcReadFused` (e.g. non-affine weight or missing `sigtab_bf16`)
    // must return `error.VerifyUnsupported` rather than panicking on `sc.n4_unit.?` / `sc.add4.?`.
    const bf16_hc: model_weights.HcTensorBlock = .{
        .hc_norm = makeT(&.{ 4, 2048 }, .bfloat16),
        .down = .{ .bf16 = makeT(&.{ 256, 8192 }, .bfloat16) },
        .up = .{ .bf16 = makeT(&.{ 8192, 256 }, .bfloat16) },
        .inject = .{ .bf16 = makeT(&.{ 4, 8192 }, .bfloat16) },
    };
    const dummy_dev: qs.Device = undefined;
    var dummy_cache: qs.PipelineCache = undefined;
    var dummy_enc: qs.Encoder = undefined;
    const h_in = makeT(&.{ 65, 4, 2048 }, .bfloat16);
    const mixed_out = makeT(&.{ 65, 2048 }, .bfloat16);
    const inj_out = makeT(&.{ 65, 4 }, .bfloat16);
    try testing.expectError(
        error.VerifyUnsupported,
        encodeHcReadFused(dummy_dev, fc_dispatch.FcCache.runtimeOnly(&dummy_cache), &dummy_enc, h_in, bf16_hc, 1e-6, mixed_out, inj_out, null, affine_only_hc_sc),
    );
    const deferred: DeferredHcWrite = .{
        .prev_out = makeT(&.{ 65, 2048 }, .bfloat16),
        .prev_inj = makeT(&.{ 65, 4 }, .bfloat16),
        .h_next = makeT(&.{ 65, 4, 2048 }, .bfloat16),
    };
    try testing.expectError(
        error.VerifyUnsupported,
        encodeHcReadFused(dummy_dev, fc_dispatch.FcCache.runtimeOnly(&dummy_cache), &dummy_enc, h_in, bf16_hc, 1e-6, mixed_out, inj_out, deferred, affine_only_hc_sc),
    );
    var missing_sigtab_hc_sc = affine_only_hc_sc;
    missing_sigtab_hc_sc.sigtab_bf16 = null;
    try testing.expectError(
        error.VerifyUnsupported,
        encodeHcReadFused(dummy_dev, fc_dispatch.FcCache.runtimeOnly(&dummy_cache), &dummy_enc, h_in, good_hc, 1e-6, mixed_out, inj_out, deferred, missing_sigtab_hc_sc),
    );

    // 3. MoE compact/legacy mismatch: when `StepScratchPlan` enables compact oQ4e MoE slots
    //    (disabling `moe_y2_acc`, `moe_offs`, etc.), falling into legacy MoE refuses cleanly.
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .num_hidden_layers = 40 });
    const bindDummyMoe = struct {
        fn f(sp: *const StepScratchPlan, t: qs.Tensor) StepScratchTensors {
            var sc: StepScratchTensors = undefined;
            const en = struct {
                fn g(p: *const StepScratchPlan, idx: usize, tok: qs.Tensor) ?qs.Tensor {
                    return if (p.plan.slots[idx].enabled) tok else null;
                }
            }.g;
            sc.hc_sc = .{
                .n4_unit = en(sp, sp.hc_n4_unit, t),
                .n4 = en(sp, sp.hc_n4, t),
                .down = en(sp, sp.hc_down, t),
                .act = en(sp, sp.hc_act, t),
                .ones_lr = en(sp, sp.hc_ones_lr, t),
                .up = en(sp, sp.hc_up, t),
                .mix = en(sp, sp.hc_mix, t),
                .prod = en(sp, sp.hc_prod, t),
                .raw_inj = en(sp, sp.hc_raw_inj, t),
                .sig_inj = en(sp, sp.hc_sig_inj, t),
                .two_s = en(sp, sp.hc_two_s, t),
                .add4 = en(sp, sp.hc_add4, t),
                .affine_parts_f32 = en(sp, sp.hc_affine_parts_f32, t),
            };
            sc.moe_offs = en(sp, sp.moe_offs, t);
            sc.moe_toks = en(sp, sp.moe_toks, t);
            sc.moe_id_toks = en(sp, sp.moe_id_toks, t);
            sc.moe_rws = en(sp, sp.moe_rws, t);
            sc.moe_y1 = en(sp, sp.moe_y1, t);
            sc.moe_g = en(sp, sp.moe_g, t);
            sc.moe_u = en(sp, sp.moe_u, t);
            sc.moe_mid_q = en(sp, sp.moe_mid_q, t);
            sc.moe_mid_s = en(sp, sp.moe_mid_s, t);
            sc.moe_y2_acc = en(sp, sp.moe_y2_acc, t);
            sc.moe_y2_hi = en(sp, sp.moe_y2_hi, t);
            sc.moe_y2_ovf = en(sp, sp.moe_y2_ovf, t);
            sc.moe_y2_rovf = en(sp, sp.moe_y2_rovf, t);
            sc.moe_y2_bf16 = en(sp, sp.moe_y2_bf16, t);
            sc.sg_sig_bf16 = en(sp, sp.sg_sig_bf16, t);
            sc.sh_gated = en(sp, sp.sh_gated, t);
            sc.oq4e_route_counts = en(sp, sp.oq4e_route_counts, t);
            sc.oq4e_route_offsets = en(sp, sp.oq4e_route_offsets, t);
            sc.oq4e_tiles = en(sp, sp.oq4e_tiles, t);
            sc.oq4e_tile_count = en(sp, sp.oq4e_tile_count, t);
            sc.oq4e_inv_order = en(sp, sp.oq4e_inv_order, t);
            sc.oq4e_row_map = en(sp, sp.oq4e_row_map, t);
            sc.oq4e_down_out = en(sp, sp.oq4e_down_out, t);
            return sc;
        }
    }.f;

    const dummy_t = makeT(&.{16}, .bfloat16);
    const compact_plan = buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .oq4e,
        .regime = .prefill,
        .tokens_in_step = 65,
        .qsa_nb = 128,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 3,
        .emit_logits = true,
        .fast_caps = .{ .oq4e_compact_moe = true, .affine_q8_hc = true, .nax_qsa = true },
    });
    const compact_sc = bindDummyMoe(&compact_plan, dummy_t);
    try testing.expect(hasOq4eCompactMoeSlots(compact_sc));
    try testing.expect(hasAnyOq4eCompactMoeSlot(compact_sc));
    try testing.expectError(error.VerifyUnsupported, LegacyMoeScratch.from(compact_sc, false));
    try testing.expectError(error.VerifyUnsupported, LegacyMoeScratch.from(compact_sc, true));
    try testing.expectError(error.VerifyUnsupported, LegacyHcScratch.from(compact_sc.hc_sc));

    // Legacy plan succeeds in `LegacyMoeScratch.from`, unless any compact `oq4e_*` slot is also set.
    const legacy_plan = buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .oq4e,
        .regime = .prefill,
        .tokens_in_step = 65,
        .qsa_nb = 128,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 2048,
        .ple_k_size = 4,
        .has_ple = true,
        .ple_n_heads = 16,
        .ple_ngram_size = 3,
        .emit_logits = true,
        .fast_caps = .{ .oq4e_compact_moe = false, .affine_q8_hc = false, .nax_qsa = true },
    });
    var legacy_sc = bindDummyMoe(&legacy_plan, dummy_t);
    try testing.expect(!hasAnyOq4eCompactMoeSlot(legacy_sc));
    _ = try LegacyMoeScratch.from(legacy_sc, false);
    _ = try LegacyMoeScratch.from(legacy_sc, true);
    _ = try LegacyHcScratch.from(legacy_sc.hc_sc);

    // Defensive invariant: if any `sc.oq4e_*` slot is set, legacy fallback still refuses even when legacy slots exist.
    legacy_sc.oq4e_tiles = compact_sc.oq4e_tiles;
    try testing.expect(hasAnyOq4eCompactMoeSlot(legacy_sc));
    try testing.expectError(error.VerifyUnsupported, LegacyMoeScratch.from(legacy_sc, false));
}

test "forward_dataflow: SlotDataflowState.applyQsaCursors single-owner writeback, clamping, and reset" {
    const testing = std.testing;
    const dummy_t = try qs.Tensor.initContiguous(null, 0, null, &.{1}, .float32);
    var nb = [_]u32{ 0, 0 };
    var tl = [_]u32{ 0, 0 };
    var ql = [_]u32{ 0, 0 };
    var sl: SlotDataflowState = .{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .qsa_k_pool_q_len = &ql,
        .qsa_k_raw_tails = &.{},
        .qsa_k_tail_lens = &tl,
        .qsa_nb_cached = &nb,
        .logits_f32 = dummy_t,
    };

    // 1. Full writeback (prefill / executePrefillAllLogits / TurnState.restore): updates all 3 fields and clamps q_len <= nb.
    sl.applyQsaCursors(.{
        .nb_cached = &.{ 120, 80 },
        .tail_lens = &.{ 2, 3 },
        .pool_q_len = &.{ 120, 99 }, // layer 1 exceeds nb=80 -> clamped to 80
    });
    try testing.expectEqualSlices(u32, &.{ 120, 80 }, sl.qsa_nb_cached);
    try testing.expectEqualSlices(u32, &.{ 2, 3 }, sl.qsa_k_tail_lens);
    try testing.expectEqualSlices(u32, &.{ 120, 80 }, sl.qsa_k_pool_q_len);

    // 2. Speculative commit (`pool_q_len == null`): advances nb/tail while preserving existing q_len
    //    (gap quantized once on the next NAX sparse prefill).
    sl.applyQsaCursors(.{
        .nb_cached = &.{ 124, 82 },
        .tail_lens = &.{ 1, 0 },
        .pool_q_len = null,
    });
    try testing.expectEqualSlices(u32, &.{ 124, 82 }, sl.qsa_nb_cached);
    try testing.expectEqualSlices(u32, &.{ 1, 0 }, sl.qsa_k_tail_lens);
    try testing.expectEqualSlices(u32, &.{ 120, 80 }, sl.qsa_k_pool_q_len);

    // 3. Rewind/truncation with `pool_q_len == null`: clamps existing q_len down to new nb_cached.
    sl.applyQsaCursors(.{
        .nb_cached = &.{ 64, 50 },
        .tail_lens = &.{ 0, 1 },
        .pool_q_len = null,
    });
    try testing.expectEqualSlices(u32, &.{ 64, 50 }, sl.qsa_nb_cached);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, sl.qsa_k_tail_lens);
    try testing.expectEqualSlices(u32, &.{ 64, 50 }, sl.qsa_k_pool_q_len);

    // 4. Single-owner reset zeroes all 3 cursor arrays.
    sl.resetQsaCursors();
    try testing.expectEqualSlices(u32, &.{ 0, 0 }, sl.qsa_nb_cached);
    try testing.expectEqualSlices(u32, &.{ 0, 0 }, sl.qsa_k_tail_lens);
    try testing.expectEqualSlices(u32, &.{ 0, 0 }, sl.qsa_k_pool_q_len);
}

test "forward_dataflow: MoeServingPolicy edge table (HINT8/HINT4L/oQ4e)" {
    const testing = std.testing;
    // Out-of-range widths (0 and >16) always return false across every pack.
    for ([_]turbonax_nax_int8.MoeUnifiedPack{ .hint8, .hint4l, .hint4v2_s16d16, .oq4e }) |pk| {
        try testing.expect(!MoeServingPolicy.useUnifiedMoe(pk, 0));
        try testing.expect(!MoeServingPolicy.useUnifiedMoe(pk, 17));
    }

    // HINT8: Form 2 unified at rows 1..4; rows 5..16 route to `main`'s HINT8 MoE path.
    try testing.expect(MoeServingPolicy.useUnifiedMoe(.hint8, 1));
    try testing.expect(MoeServingPolicy.useUnifiedMoe(.hint8, 4));
    try testing.expect(!MoeServingPolicy.useUnifiedMoe(.hint8, 5));
    try testing.expect(!MoeServingPolicy.useUnifiedMoe(.hint8, 8));
    try testing.expect(!MoeServingPolicy.useUnifiedMoe(.hint8, 9));
    try testing.expect(!MoeServingPolicy.useUnifiedMoe(.hint8, 16));

    // HINT4L / HINT4v2 (s16d16): Form 2 unified across all 1..16 rows.
    var rows: u32 = 1;
    while (rows <= 16) : (rows += 1) {
        try testing.expectEqual(rows <= 4, MoeServingPolicy.useUnifiedMoe(.hint8, rows));
        try testing.expect(MoeServingPolicy.useUnifiedMoe(.hint4l, rows));
        try testing.expect(MoeServingPolicy.useUnifiedMoe(.hint4v2_s16d16, rows));
        try testing.expect(MoeServingPolicy.useUnifiedMoe(.oq4e, rows));
    }

    // Explicit oQ4e edge points (1, 2, 16) + policy-derived prewarm `maxUnifiedM` + #250 Router-in-S1.
    try testing.expect(MoeServingPolicy.useUnifiedMoe(.oq4e, 1));
    try testing.expect(MoeServingPolicy.useUnifiedMoe(.oq4e, 2));
    try testing.expect(MoeServingPolicy.useUnifiedMoe(.oq4e, 16));
    try testing.expectEqual(@as(u32, 4), MoeServingPolicy.maxUnifiedM(.hint8));
    try testing.expectEqual(@as(u32, 16), MoeServingPolicy.maxUnifiedM(.hint4l));
    try testing.expectEqual(@as(u32, 16), MoeServingPolicy.maxUnifiedM(.hint4v2_s16d16));
    try testing.expectEqual(@as(u32, 1), MoeServingPolicy.maxUnifiedM(.oq4e));

    // #250 Router-in-S1 edge table (restricted to timed rows; untimed rows keep standalone router):
    //   - HINT8: M in {1, 2, 4} (`M=3` and `M=5..16` -> false)
    //   - HINT4L / HINT4v2 (s16d16): M in 1..8 (`M=9..16` -> false)
    //   - oQ4e: M == 1 ONLY (`M=2..16` Form 1 -> false)
    for ([_]turbonax_nax_int8.MoeUnifiedPack{ .hint8, .hint4l, .hint4v2_s16d16, .oq4e }) |pk| {
        try testing.expect(!MoeServingPolicy.useFusedRouterInS1(pk, 0));
        try testing.expect(!MoeServingPolicy.useFusedRouterInS1(pk, 17));
    }
    try testing.expect(!MoeServingPolicy.useFusedRouterInS1(.hint8, 3));
    try testing.expect(!MoeServingPolicy.useFusedRouterInS1(.hint4l, 9));
    try testing.expect(!MoeServingPolicy.useFusedRouterInS1(.hint4l, 16));
    try testing.expect(!MoeServingPolicy.useFusedRouterInS1(.hint4v2_s16d16, 9));
    rows = 1;
    while (rows <= 16) : (rows += 1) {
        try testing.expectEqual(rows == 1 or rows == 2 or rows == 4, MoeServingPolicy.useFusedRouterInS1(.hint8, rows));
        try testing.expectEqual(rows <= 8, MoeServingPolicy.useFusedRouterInS1(.hint4l, rows));
        try testing.expectEqual(rows <= 8, MoeServingPolicy.useFusedRouterInS1(.hint4v2_s16d16, rows));
        try testing.expectEqual(rows == 1, MoeServingPolicy.useFusedRouterInS1(.oq4e, rows));
    }
}

test "forward_dataflow: resolveValidatedUnifiedMoePack fails closed for HINT4L M=1..16 and HINT8 M=1..4" {
    const testing = std.testing;
    const dummy = struct {
        fn t(shape: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(null, 0, null, shape, dt) catch unreachable;
        }
        fn h8(n: i32, k: i32) model_weights.LinearTensor {
            return .{ .hint8 = .{ .w_q = t(&.{ n, k }, .int8), .w_s = t(&.{ @divExact(k, 256), n }, .float32) } };
        }
    };

    const base_cfg = served_model.withServedSizes(.{});

    const base_h4l_moe: model_weights.MoeTensorBlock = .{
        .router = .{ .bf16 = dummy.t(&.{ 256, 2048 }, .bfloat16) },
        .experts = .{ .hint4l = .{
            .gu_w = dummy.t(&.{ 256, 1024, 1024 }, .uint8),
            .gu_m = dummy.t(&.{ 256, 1024, 8 }, .uint64),
            .gu_s = dummy.t(&.{ 256, 8, 1024 }, .float32),
            .gu_s_enb = dummy.t(&.{ 256, 1024, 8 }, .float32),
            .dn_w = dummy.t(&.{ 256, 2048, 256 }, .uint8),
            .dn_m = dummy.t(&.{ 256, 2048, 2 }, .uint64),
            .dn_s = dummy.t(&.{ 256, 2, 2048 }, .float32),
            .dn_s_enb = dummy.t(&.{ 256, 2048, 2 }, .float32),
        } },
        .shared_gate = dummy.h8(512, 2048),
        .shared_up = dummy.h8(512, 2048),
        .shared_gate_up = dummy.h8(1024, 2048),
        .shared_down = dummy.h8(2048, 512),
        .shared_expert_gate = .{ .bf16 = dummy.t(&.{ 1, 2048 }, .bfloat16) },
    };
    const base_h8_moe: model_weights.MoeTensorBlock = .{
        .router = .{ .bf16 = dummy.t(&.{ 256, 2048 }, .bfloat16) },
        .experts = .{ .hint8 = .{
            .gu_w = dummy.t(&.{ 256, 1024, 2048 }, .int8),
            .gu_s = dummy.t(&.{ 256, 8, 1024 }, .float32),
            .dn_w = dummy.t(&.{ 256, 2048, 512 }, .int8),
            .dn_s = dummy.t(&.{ 256, 2, 2048 }, .float32),
        } },
        .shared_gate = dummy.h8(512, 2048),
        .shared_up = dummy.h8(512, 2048),
        .shared_gate_up = dummy.h8(1024, 2048),
        .shared_down = dummy.h8(2048, 512),
        .shared_expert_gate = .{ .bf16 = dummy.t(&.{ 1, 2048 }, .bfloat16) },
    };
    const base_ctx: UnifiedMoePreconditions = .{
        .has_moe_u_act = true,
        .has_moe_u_sw_f32 = true,
        .has_rot_bf16 = true,
        .has_r_logits_bf16 = true,
        .has_r_logits_mlx = false,
        .has_wsg_t = true,
        .r_scores_dtype = .bfloat16,
        .r_sg_dtype = .bfloat16,
    };
    const empty_ctx: UnifiedMoePreconditions = .{
        .has_moe_u_act = false,
        .has_moe_u_sw_f32 = false,
        .has_rot_bf16 = false,
        .has_r_logits_bf16 = false,
        .has_r_logits_mlx = false,
        .has_wsg_t = false,
    };

    const base_h4v2_s16d16_moe: model_weights.MoeTensorBlock = .{
        .router = .{ .bf16 = dummy.t(&.{ 256, 2048 }, .bfloat16) },
        .experts = .{ .hint_v2 = .{
            .format = .hint4v2_s16d16,
            .gu_w = dummy.t(&.{ 256, 1024, 1024 }, .uint8),
            .gu_m = dummy.t(&.{ 256, 1024, 128 }, .uint8),
            .gu_s = dummy.t(&.{ 256, 8, 1024 }, .float32),
            .gu_s_enb = dummy.t(&.{ 256, 1024, 8 }, .float32),
            .dn_w = dummy.t(&.{ 256, 2048, 256 }, .uint8),
            .dn_m = dummy.t(&.{ 256, 2048, 32 }, .uint8),
            .dn_s = dummy.t(&.{ 256, 2, 2048 }, .float32),
            .dn_s_enb = dummy.t(&.{ 256, 2048, 2 }, .float32),
        } },
        .shared_gate = dummy.h8(512, 2048),
        .shared_up = dummy.h8(512, 2048),
        .shared_gate_up = dummy.h8(1024, 2048),
        .shared_down = dummy.h8(2048, 512),
        .shared_expert_gate = .{ .bf16 = dummy.t(&.{ 1, 2048 }, .bfloat16) },
    };

    // ── HINT4L / HINT4v2 (s16d16): unified across M = 1..16; M = 17 returns null (hybrid/coop domain). ──
    for (1..17) |m| {
        try testing.expectEqual(
            @as(?turbonax_nax_int8.MoeUnifiedPack, .hint4l),
            try resolveValidatedUnifiedMoePack(&base_h4l_moe, base_cfg, @intCast(m), 512, base_ctx),
        );
        try testing.expectEqual(
            @as(?turbonax_nax_int8.MoeUnifiedPack, .hint4v2_s16d16),
            try resolveValidatedUnifiedMoePack(&base_h4v2_s16d16_moe, base_cfg, @intCast(m), 512, base_ctx),
        );
    }
    try testing.expectEqual(
        @as(?turbonax_nax_int8.MoeUnifiedPack, null),
        try resolveValidatedUnifiedMoePack(&base_h4l_moe, base_cfg, 17, 512, empty_ctx),
    );
    try testing.expectEqual(
        @as(?turbonax_nax_int8.MoeUnifiedPack, null),
        try resolveValidatedUnifiedMoePack(&base_h4v2_s16d16_moe, base_cfg, 17, 512, empty_ctx),
    );

    // ── HINT8: unified across M = 1..4; M = 5..16 returns null (main's small-M kernel); M = 17 returns null. ──
    for (1..5) |m| {
        try testing.expectEqual(
            @as(?turbonax_nax_int8.MoeUnifiedPack, .hint8),
            try resolveValidatedUnifiedMoePack(&base_h8_moe, base_cfg, @intCast(m), 512, base_ctx),
        );
    }
    for (5..18) |m| {
        try testing.expectEqual(
            @as(?turbonax_nax_int8.MoeUnifiedPack, null),
            try resolveValidatedUnifiedMoePack(&base_h8_moe, base_cfg, @intCast(m), 512, empty_ctx),
        );
    }
    // HINT8 with fewer experts than the unified kernels take returns null.
    {
        var cfg = base_cfg;
        cfg.num_experts = 128;
        try testing.expectEqual(
            @as(?turbonax_nax_int8.MoeUnifiedPack, null),
            try resolveValidatedUnifiedMoePack(&base_h8_moe, cfg, 1, 512, empty_ctx),
        );
    }

    // ── Shared refusal matrix for HINT4L, HINT4v2 (s16d16) (M=1..16) and served HINT8 (M=1..4). ──
    const cases = [_]struct { moe: *const model_weights.MoeTensorBlock, m_probe: u32 }{
        .{ .moe = &base_h4l_moe, .m_probe = 4 },
        .{ .moe = &base_h4l_moe, .m_probe = 16 },
        .{ .moe = &base_h4v2_s16d16_moe, .m_probe = 4 },
        .{ .moe = &base_h4v2_s16d16_moe, .m_probe = 16 },
        .{ .moe = &base_h8_moe, .m_probe = 1 },
        .{ .moe = &base_h8_moe, .m_probe = 4 },
    };
    for (cases) |tc| {
        // 1. Missing scratch / activation buffers (`moe_u_act`, `moe_u_sw_f32`, `rot_bf16`, `r_logits_bf16`, `wsg_t`).
        {
            var c = base_ctx;
            c.has_moe_u_act = false;
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(tc.moe, base_cfg, tc.m_probe, 512, c));
        }
        {
            var c = base_ctx;
            c.has_moe_u_sw_f32 = false;
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(tc.moe, base_cfg, tc.m_probe, 512, c));
        }
        {
            var c = base_ctx;
            c.has_rot_bf16 = false;
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(tc.moe, base_cfg, tc.m_probe, 512, c));
        }
        {
            var c = base_ctx;
            c.has_r_logits_bf16 = false;
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(tc.moe, base_cfg, tc.m_probe, 512, c));
        }
        {
            var c = base_ctx;
            c.has_wsg_t = false;
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(tc.moe, base_cfg, tc.m_probe, 512, c));
        }
        // 2. Wrong router score / shared gate dtypes & layouts.
        {
            var c = base_ctx;
            c.r_scores_dtype = .float32;
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(tc.moe, base_cfg, tc.m_probe, 512, c));
        }
        {
            var c = base_ctx;
            c.r_sg_dtype = .float32;
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(tc.moe, base_cfg, tc.m_probe, 512, c));
        }
        {
            var m = tc.moe.*;
            m.shared_expert_gate = .{ .bf16 = dummy.t(&.{ 1, 2048 }, .float32) };
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(&m, base_cfg, tc.m_probe, 512, base_ctx));
        }
        {
            var m = tc.moe.*;
            m.shared_expert_gate = dummy.h8(1, 2048);
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(&m, base_cfg, tc.m_probe, 512, base_ctx));
        }
        // 3. Missing joined shared_gate_up, non-HINT8 shared_down, non-BF16 router.
        {
            var m = tc.moe.*;
            m.shared_gate_up = null;
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(&m, base_cfg, tc.m_probe, 512, base_ctx));
        }
        {
            var m = tc.moe.*;
            m.shared_down = .{ .bf16 = dummy.t(&.{ 2048, 512 }, .bfloat16) };
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(&m, base_cfg, tc.m_probe, 512, base_ctx));
        }
        {
            var m = tc.moe.*;
            m.router = dummy.h8(256, 2048);
            try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(&m, base_cfg, tc.m_probe, 512, base_ctx));
        }
        // 4. Invalid shared-intermediate dimension.
        try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(tc.moe, base_cfg, tc.m_probe, 384, base_ctx));
    }

    // 5. HINT4L-specific ENB scales & fewer experts.
    {
        var m = base_h4l_moe;
        m.experts.hint4l.gu_s_enb = null;
        try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(&m, base_cfg, 2, 512, base_ctx));
    }
    {
        var m = base_h4l_moe;
        m.experts.hint4l.dn_s_enb = null;
        try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(&m, base_cfg, 2, 512, base_ctx));
    }
    {
        var cfg = base_cfg;
        cfg.num_experts = 128;
        try testing.expectError(error.UnifiedMoePreconditionFailed, resolveValidatedUnifiedMoePack(&base_h4l_moe, cfg, 4, 512, base_ctx));
    }
}

test "forward_dataflow: encodeBlockMoe call-site fails closed before GPU dispatch on missing unified scratch (HINT4L M=1..16 & HINT8 M=1..4)" {
    const testing = std.testing;
    const dummy_buf: ?*anyopaque = @ptrFromInt(0x400000);
    const dummy = struct {
        fn t(buf: ?*anyopaque, shape: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(buf, 0, null, shape, dt) catch unreachable;
        }
        fn h8(buf: ?*anyopaque, n: i32, k: i32) model_weights.LinearTensor {
            return .{ .hint8 = .{
                .w_q = t(buf, &.{ n, k }, .int8),
                .w_s = t(buf, &.{ @divExact(k, 256), n }, .float32),
            } };
        }
    };

    const cfg = served_model.withServedSizes(.{});

    const h4l_moe: model_weights.MoeTensorBlock = .{
        .router = .{ .bf16 = dummy.t(dummy_buf, &.{ 256, 2048 }, .bfloat16) },
        .experts = .{ .hint4l = .{
            .gu_w = dummy.t(dummy_buf, &.{ 256, 1024, 1024 }, .uint8),
            .gu_m = dummy.t(dummy_buf, &.{ 256, 1024, 8 }, .uint64),
            .gu_s = dummy.t(dummy_buf, &.{ 256, 8, 1024 }, .float32),
            .gu_s_enb = dummy.t(dummy_buf, &.{ 256, 1024, 8 }, .float32),
            .dn_w = dummy.t(dummy_buf, &.{ 256, 2048, 256 }, .uint8),
            .dn_m = dummy.t(dummy_buf, &.{ 256, 2048, 2 }, .uint64),
            .dn_s = dummy.t(dummy_buf, &.{ 256, 2, 2048 }, .float32),
            .dn_s_enb = dummy.t(dummy_buf, &.{ 256, 2048, 2 }, .float32),
        } },
        .shared_gate = dummy.h8(dummy_buf, 512, 2048),
        .shared_up = dummy.h8(dummy_buf, 512, 2048),
        .shared_gate_up = dummy.h8(dummy_buf, 1024, 2048),
        .shared_down = dummy.h8(dummy_buf, 2048, 512),
        .shared_expert_gate = .{ .bf16 = dummy.t(dummy_buf, &.{ 1, 2048 }, .bfloat16) },
    };
    const h8_moe: model_weights.MoeTensorBlock = .{
        .router = .{ .bf16 = dummy.t(dummy_buf, &.{ 256, 2048 }, .bfloat16) },
        .experts = .{ .hint8 = .{
            .gu_w = dummy.t(dummy_buf, &.{ 256, 1024, 2048 }, .int8),
            .gu_s = dummy.t(dummy_buf, &.{ 256, 8, 1024 }, .float32),
            .dn_w = dummy.t(dummy_buf, &.{ 256, 2048, 512 }, .int8),
            .dn_s = dummy.t(dummy_buf, &.{ 256, 2, 2048 }, .float32),
        } },
        .shared_gate = dummy.h8(dummy_buf, 512, 2048),
        .shared_up = dummy.h8(dummy_buf, 512, 2048),
        .shared_gate_up = dummy.h8(dummy_buf, 1024, 2048),
        .shared_down = dummy.h8(dummy_buf, 2048, 512),
        .shared_expert_gate = .{ .bf16 = dummy.t(dummy_buf, &.{ 1, 2048 }, .bfloat16) },
    };

    var weights: model_weights.LoadedQwen4Weights = .forTest(.hint8);
    weights.prefill_router = .bf16;

    // Deliberately leave `dev`/`pcache`/`enc` undefined: any attempt to encode a GPU command
    // instead of returning `error.UnifiedMoePreconditionFailed` upfront would crash immediately.
    const dummy_dev: qs.Device = undefined;
    var dummy_cache: qs.PipelineCache = undefined;
    var dummy_enc: qs.Encoder = undefined;
    var tel: telemetry_mod.CallTelemetry = .{};

    const call_cases = [_]struct {
        moe: *const model_weights.MoeTensorBlock,
        is_hint4l: bool,
        ms: []const u32,
    }{
        .{ .moe = &h4l_moe, .is_hint4l = true, .ms = &.{ 1, 4, 8, 16 } },
        .{ .moe = &h8_moe, .is_hint4l = false, .ms = &.{ 1, 2, 4 } },
    };

    for (call_cases) |cc| {
        var c = cfg;
        c.hint8.is_hint4l_experts = cc.is_hint4l;
        const prof = decoder_profile.DecoderProfile.resolveFromConfig(.hint8, c);
        for (cc.ms) |m_u32| {
            const m_i32: i32 = @intCast(m_u32);
            const ta_i32: i32 = m_i32 * 8;
            var base_sc: StepScratchTensors = undefined;
            base_sc.mixed = dummy.t(dummy_buf, &.{ m_i32, 2048 }, .bfloat16);
            base_sc.br_out = dummy.t(dummy_buf, &.{ m_i32, 2048 }, .bfloat16);
            base_sc.lin_sc_h = .{ .rot_bf16 = dummy.t(dummy_buf, &.{ m_i32, 2048 }, .bfloat16) };
            base_sc.lin_sc_sh = .{ .rot_bf16 = dummy.t(dummy_buf, &.{ m_i32, 512 }, .bfloat16) };
            base_sc.r_inds = dummy.t(dummy_buf, &.{ta_i32}, .uint32);
            base_sc.r_scores = dummy.t(dummy_buf, &.{ta_i32}, .bfloat16);
            base_sc.r_sg = dummy.t(dummy_buf, &.{m_i32}, .bfloat16);
            base_sc.r_logits_mlx = null;
            base_sc.r_logits_bf16 = dummy.t(dummy_buf, &.{ m_i32, 256 }, .bfloat16);
            base_sc.oq4e_moe_h = null;
            base_sc.moe_u_act = dummy.t(dummy_buf, &.{ m_i32 * 9, 512 }, .bfloat16);
            base_sc.moe_u_sw_f32 = dummy.t(dummy_buf, &.{ m_i32 * 9, 512 }, .float32);
            base_sc.moe_y1 = dummy.t(dummy_buf, &.{ ta_i32, 1024 }, .bfloat16);
            base_sc.moe_mid = dummy.t(dummy_buf, &.{ ta_i32, 512 }, .bfloat16);
            base_sc.moe_mid_q = null;
            base_sc.moe_mid_s = null;
            base_sc.moe_y2_acc = null;
            base_sc.sh_g = dummy.t(dummy_buf, &.{ m_i32, 512 }, .bfloat16);
            base_sc.sh_u = dummy.t(dummy_buf, &.{ m_i32, 512 }, .bfloat16);
            base_sc.sh_act = dummy.t(dummy_buf, &.{ m_i32, 512 }, .bfloat16);
            base_sc.sh_down = dummy.t(dummy_buf, &.{ m_i32, 2048 }, .bfloat16);

            // Drop one required unified scratch slot at a time; EVERY case must fail closed
            // inside `encodeBlockMoe` before reaching `encodeHint8SmallMMoe` / hybrid / GPU encode.
            for (0..4) |drop_idx| {
                var sc = base_sc;
                switch (drop_idx) {
                    0 => sc.moe_u_act = null,
                    1 => sc.moe_u_sw_f32 = null,
                    2 => sc.lin_sc_h.rot_bf16 = null,
                    3 => sc.r_logits_bf16 = null,
                    else => unreachable,
                }
                var bctx: BlockEncodeCtx = undefined;
                bctx.dev = dummy_dev;
                bctx.pcache = fc_dispatch.FcCache.runtimeOnly(&dummy_cache);
                bctx.enc = &dummy_enc;
                bctx.weights = &weights;
                bctx.cfg = c;
                bctx.active_route = .hint8;
                bctx.profile = prof;
                bctx.telemetry = &tel;
                bctx.sc = sc;
                bctx.m_u32 = m_u32;
                bctx.m = m_i32;
                bctx.h_u32 = 2048;
                bctx.h = 2048;
                bctx.topk = 8;
                bctx.num_e = 256;
                bctx.i_moe = 512;
                bctx.ta = ta_i32;
                bctx.sh_inter = 512;
                bctx.unpack_min_m = 64;
                var unpack: LayerUnpackOverlap = .{};
                try testing.expectError(
                    error.UnifiedMoePreconditionFailed,
                    encodeBlockMoe(&bctx, cc.moe, &unpack, 0),
                );
            }
        }
    }
}

test "forward_dataflow: QsaServingPolicy edge table (dense, prompt epilogue, merge, PoolK, prewarm)" {
    const testing = std.testing;
    // Rule 1: Dense SDPA (rows=1..16 x kv_pos=799,800 x is_hint)
    // HINT: 1 -> unified, 2..4 -> legacy (<800) / unified (>=800), 5 -> legacy, 6..8 -> unified, 9..16 -> legacy.
    // oQ4e: always unified (internally sliced <=8 rows for 9..16).
    const expected_hint_799 = [_]bool{
        false, true, true, true, true, false, false, false,
        true,  true, true, true, true, true,  true,  true,
    };
    const expected_hint_800 = [_]bool{
        false, false, false, false, true, false, false, false,
        true,  true,  true,  true,  true, true,  true,  true,
    };
    var rows: u32 = 1;
    while (rows <= 16) : (rows += 1) {
        const idx: usize = rows - 1;
        try testing.expectEqual(expected_hint_799[idx], QsaServingPolicy.useLegacyHintDenseSdpa(true, rows, 799));
        try testing.expectEqual(expected_hint_800[idx], QsaServingPolicy.useLegacyHintDenseSdpa(true, rows, 800));
        try testing.expect(!QsaServingPolicy.useLegacyHintDenseSdpa(false, rows, 799));
        try testing.expect(!QsaServingPolicy.useLegacyHintDenseSdpa(false, rows, 800));
    }

    // Rule 2: HINT Prompt Epilogue — pin that NO HINT chunk of ANY size (`1..65536`) routes to
    // `qsa_attn_gate_epi_quant_i8`: `1..12` -> `.unified_fwht256_rot`, `13..65536` -> `.main_attn_gate_mul_quant_prefill`.
    var chunk_m: u32 = 1;
    while (chunk_m <= 65536) : (chunk_m += 1) {
        if (chunk_m <= step_kernels.DENSE_GEMV_MAX_ROWS) {
            try testing.expectEqual(QsaServingPolicy.HintGateEpilogue.unified_fwht256_rot, QsaServingPolicy.hintGateEpilogue(chunk_m));
            try testing.expect(!QsaServingPolicy.useMainAttnGateMulQuantPrefill(chunk_m));
        } else {
            try testing.expectEqual(QsaServingPolicy.HintGateEpilogue.main_attn_gate_mul_quant_prefill, QsaServingPolicy.hintGateEpilogue(chunk_m));
            try testing.expect(QsaServingPolicy.useMainAttnGateMulQuantPrefill(chunk_m));
        }
    }
    // Prewarm table only includes active QSA epilogues (`.bf16` / `.fwht256_rot`; dead `.fwht256_quant_i8` removed in turbonax#236).
    for ([_]bool{ false, true }) |is_hint| {
        const specs = QsaServingPolicy.gateEpiloguePrewarmSpecs(is_hint);
        try testing.expectEqual(@as(usize, 2), specs.len);
        for (specs) |sp| {
            try testing.expect(sp.epi == .bf16 or sp.epi == .fwht256_rot);
        }
    }

    // Rule 4: PoolK (`tail_copy_only` / `unified_with_tail` / `legacy_pool_full_fallback`).
    try testing.expect(!QsaServingPolicy.usePoolKWithTail(0));
    try testing.expect(QsaServingPolicy.usePoolKWithTail(1));
    try testing.expect(QsaServingPolicy.usePoolKWithTail(4));
    try testing.expectEqual(QsaServingPolicy.PoolKDispatch.tail_copy_only, QsaServingPolicy.selectPoolKDispatch(0, 0, true));
    try testing.expectEqual(QsaServingPolicy.PoolKDispatch.unified_with_tail, QsaServingPolicy.selectPoolKDispatch(2, 2, true));
    try testing.expectEqual(QsaServingPolicy.PoolKDispatch.legacy_pool_full_fallback, QsaServingPolicy.selectPoolKDispatch(2, 1, true));
    try testing.expectEqual(QsaServingPolicy.PoolKDispatch.legacy_pool_full_fallback, QsaServingPolicy.selectPoolKDispatch(2, 2, false));
}

test "forward_dataflow: StepScratchPlan eliminates dead QSA prefill KV & M=1 split-K scratch across oQ4e/HINT8/HINT4L" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .ple = .{ .ngram_size = 3 } });
    const pack_cases = [_]struct {
        name: []const u8,
        active_route: route.ActiveRoute,
        fast_caps: FastWeightCaps,
    }{
        .{
            .name = "oQ4e",
            .active_route = .oq4e,
            .fast_caps = .{
                .nax_qsa = true,
                .affine_embed = true,
                .affine_q8_hc = true,
                .oq4e_compact_moe = true,
                .oq4e_joined_gdn_m1 = true,
                .oq4e_joined_attn_m1 = true,
            },
        },
        .{
            .name = "HINT8",
            .active_route = .hint8,
            .fast_caps = .{
                .nax_qsa = true,
                .joined_hc = true,
                .joined_gdn = true,
                .joined_qkvi = true,
                .hint8_o_proj = true,
                .joined_shared_gu = true,
                .coop_moe = true,
            },
        },
        .{
            .name = "HINT4L",
            .active_route = .hint8,
            .fast_caps = .{
                .nax_qsa = true,
                .joined_hc = true,
                .joined_gdn = true,
                .joined_qkvi = true,
                .hint8_o_proj = true,
                .joined_shared_gu = true,
                .coop_moe = true,
                .transient_hint4l_unpack = true,
            },
        },
    };

    const prefill_qsa_slot_ids = struct {
        fn bytes(sp: *const StepScratchPlan) u64 {
            const ids = [_]usize{
                sp.qsa_kv_part,
                sp.qsa_k_mu,
                sp.qsa_vm,
                sp.qsa_kv_kq,
                sp.qsa_kv_vq,
                sp.qsa_kv_ks,
                sp.qsa_attn_qq,
                sp.qsa_attn_qs,
            };
            var sum: u64 = 0;
            for (ids) |id| {
                if (sp.plan.slots[id].enabled) sum += sp.plan.slots[id].elemBytes();
            }
            return sum;
        }
    };

    for (pack_cases) |pc| {
        const base_spec: StepScratchSpec = .{
            .cfg = cfg,
            .active_route = pc.active_route,
            .regime = .decode_batch,
            .tokens_in_step = 1,
            .qsa_nb = 4096, // 16K context
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 512,
            .ple_k_size = 4,
            .has_ple = true,
            .ple_n_heads = 8,
            .ple_ngram_size = 3,
            .emit_logits = true,
            .fast_caps = pc.fast_caps,
            .has_persistent_qsa_pool_q = true,
        };

        // 1. M=1 decode: 0 bytes for all 8 QSA prefill KV slots AND 0 bytes for affine_splitk_scratch;
        //    M=1 joined Q8 output buffers (`gdn_qkvab_m1` [1,12352], `attn_qkvi_m1` [1,9856]) enabled iff
        //    loaded weights advertise `fast_caps.oq4e_joined_{gdn,attn}_m1`.
        {
            const sp1 = buildScratchBufferPlan(base_spec);
            try testing.expectEqual(@as(u64, 0), prefill_qsa_slot_ids.bytes(&sp1));
            try testing.expect(!sp1.plan.slots[sp1.affine_splitk_scratch].enabled);
            try testing.expectEqual(pc.fast_caps.oq4e_joined_gdn_m1, sp1.plan.slots[sp1.gdn_qkvab_m1].enabled);
            try testing.expectEqual(pc.fast_caps.oq4e_joined_attn_m1, sp1.plan.slots[sp1.attn_qkvi_m1].enabled);
            if (pc.fast_caps.oq4e_joined_gdn_m1) {
                try testing.expectEqual(@as(u64, Oq4eJoinedM1Policy.GDN_TOTAL_ROWS * 2), sp1.plan.slots[sp1.gdn_qkvab_m1].elemBytes());
                try testing.expectEqual(PHASE_GDN, sp1.plan.slots[sp1.gdn_qkvab_m1].phase);
            }
            if (pc.fast_caps.oq4e_joined_attn_m1) {
                try testing.expectEqual(@as(u64, Oq4eJoinedM1Policy.ATTN_TOTAL_ROWS * 2), sp1.plan.slots[sp1.attn_qkvi_m1].elemBytes());
                try testing.expectEqual(PHASE_ATTN, sp1.plan.slots[sp1.attn_qkvi_m1].phase);
            }
            if (pc.active_route == .oq4e) {
                var unjoined_spec = base_spec;
                unjoined_spec.fast_caps.oq4e_joined_gdn_m1 = false;
                unjoined_spec.fast_caps.oq4e_joined_attn_m1 = false;
                const sp_unjoined = buildScratchBufferPlan(unjoined_spec);
                try testing.expect(!sp_unjoined.plan.slots[sp_unjoined.gdn_qkvab_m1].enabled);
                try testing.expect(!sp_unjoined.plan.slots[sp_unjoined.attn_qkvi_m1].enabled);
            }
        }

        // 2. M=2..16 read-only tree_verify: 0 bytes for all 8 QSA prefill KV slots across 16K & 128K;
        //    affine_splitk_scratch enabled iff oQ4e (M >= 2); M=1 joined buffers always disabled for M >= 2.
        for ([_]u32{ 4096, 32768 }) |nb_ctx| {
            var m_v: u32 = 2;
            while (m_v <= 16) : (m_v += 1) {
                var v_spec = base_spec;
                v_spec.regime = .tree_verify;
                v_spec.tokens_in_step = m_v;
                v_spec.qsa_nb = nb_ctx;
                const spv = buildScratchBufferPlan(v_spec);
                try testing.expectEqual(@as(u64, 0), prefill_qsa_slot_ids.bytes(&spv));
                try testing.expect(!spv.plan.slots[spv.gdn_qkvab_m1].enabled);
                try testing.expect(!spv.plan.slots[spv.attn_qkvi_m1].enabled);
                const sk_slot = spv.plan.slots[spv.affine_splitk_scratch];
                try testing.expectEqual(pc.active_route == .oq4e, sk_slot.enabled);
                if (pc.active_route == .oq4e) {
                    try testing.expectEqual(
                        @as(u64, @intCast(linear_dispatch.TRUNK_SPLITK_FLOATS)) * @sizeOf(f32),
                        sk_slot.elemBytes(),
                    );
                }
            }
        }

        // 3. Prefill (M=64, 512, 2048): all 8 QSA prefill KV slots enabled with exact byte counts,
        //    and affine_splitk_scratch enabled iff oQ4e.
        for ([_]u32{ 64, 512, 2048 }) |m_p| {
            var p_spec = base_spec;
            p_spec.regime = .prefill;
            p_spec.tokens_in_step = m_p;
            const spp = buildScratchBufferPlan(p_spec);
            const l_pad: u64 = @as(u64, p_spec.qsa_nb) * 4;
            const expected_qsa_bytes: u64 =
                (2 * 2 * 64 * 256 * 4) + // qsa_kv_part
                (2 * 256 * 4) + // qsa_k_mu
                (2 * 256 * 4) + // qsa_vm
                (2 * l_pad * 256) + // qsa_kv_kq
                (2 * l_pad * 256) + // qsa_kv_vq
                (2 * l_pad * 4) + // qsa_kv_ks
                (16 * @as(u64, m_p) * 256) + // qsa_attn_qq
                (16 * @as(u64, m_p) * 4); // qsa_attn_qs
            try testing.expectEqual(expected_qsa_bytes, prefill_qsa_slot_ids.bytes(&spp));
            try testing.expectEqual(pc.active_route == .oq4e, spp.plan.slots[spp.affine_splitk_scratch].enabled);
        }
    }

    // 4. Fail-closed negative check: dropping ANY of the 8 prefill QSA scratch slots returns MissingActScratch.
    const dummy_t: qs.Tensor = .{};
    var full_sc: StepScratchTensors = undefined;
    full_sc.qsa_kv_part = dummy_t;
    full_sc.qsa_k_mu = dummy_t;
    full_sc.qsa_vm = dummy_t;
    full_sc.qsa_kv_kq = dummy_t;
    full_sc.qsa_kv_vq = dummy_t;
    full_sc.qsa_kv_ks = dummy_t;
    full_sc.qsa_attn_qq = dummy_t;
    full_sc.qsa_attn_qs = dummy_t;
    try validateTnxQsaPrefillScratch(&full_sc);

    for (0..8) |drop_i| {
        var broken = full_sc;
        switch (drop_i) {
            0 => broken.qsa_kv_part = null,
            1 => broken.qsa_k_mu = null,
            2 => broken.qsa_vm = null,
            3 => broken.qsa_kv_kq = null,
            4 => broken.qsa_kv_vq = null,
            5 => broken.qsa_kv_ks = null,
            6 => broken.qsa_attn_qq = null,
            7 => broken.qsa_attn_qs = null,
            else => unreachable,
        }
        try testing.expectError(error.MissingActScratch, validateTnxQsaPrefillScratch(&broken));
    }
}

test "forward_dataflow: Wave-0 PLE gather hoist phase & SlotDataflowState PLE conv ping-pong" {
    const testing = std.testing;
    const cfg = served_model.withServedSizes(.{ .vocab_size = 248320, .ple = .{ .ngram_size = 3 } });

    // Decode & verify (M <= 16) keep `ple_out` in PHASE_PERSISTENT so Wave-0 PLE gather
    // cannot be clobbered by Layers 0..1; prefill (M > 16) keeps `ple_out` in PHASE_PLE.
    for ([_]u32{ 1, 2, 4, 8, 16 }) |m_small| {
        try testing.expect(shouldHoistPleGatherToWave0(m_small));
        const sp = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = if (m_small == 1) .decode_batch else .tree_verify,
            .tokens_in_step = m_small,
            .qsa_nb = 4096,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 512,
            .ple_k_size = 4,
            .has_ple = true,
            .ple_n_heads = 8,
            .ple_ngram_size = 3,
            .emit_logits = true,
        });
        try testing.expectEqual(PHASE_PERSISTENT, sp.plan.slots[sp.ple_out].phase);
    }
    for ([_]u32{ 17, 64, 512 }) |m_big| {
        try testing.expect(!shouldHoistPleGatherToWave0(m_big));
        const sp = buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .prefill,
            .tokens_in_step = m_big,
            .qsa_nb = 4096,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 512,
            .ple_k_size = 4,
            .has_ple = true,
            .ple_n_heads = 8,
            .ple_ngram_size = 3,
            .emit_logits = true,
        });
        try testing.expectEqual(PHASE_PLE, sp.plan.slots[sp.ple_out].phase);
    }

    // SlotDataflowState PLE conv ping-pong flips cleanly via applyStepCursors.
    const t0 = try qs.Tensor.initContiguous(@ptrFromInt(0x10000), 0x1000, null, &.{ 1, 9, 8192 }, .bfloat16);
    const t1 = try qs.Tensor.initContiguous(@ptrFromInt(0x10000), 0x2000, null, &.{ 1, 9, 8192 }, .bfloat16);
    var sl: SlotDataflowState = .{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .ple_conv_state = t0,
        .ple_conv_state_alt = t1,
        .logits_f32 = .{},
    };
    try testing.expectEqual(@as(usize, 0x1000), sl.activePleConvState().?.byteOffset());
    try testing.expectEqual(@as(usize, 0x2000), sl.nextPleConvState().?.byteOffset());
    sl.applyStepCursors(.{
        .next_kv_pos = 1,
        .gdn_wrote_alt = &.{},
        .qsa = .{ .nb_cached = &.{}, .tail_lens = &.{}, .pool_q_len = &.{} },
        .ple_conv_updated = true,
        .ple_conv_wrote_alt = true,
    });
    try testing.expect(sl.ple_conv_valid);
    try testing.expectEqual(@as(u1, 1), sl.ple_conv_buf_idx);
    try testing.expectEqual(@as(usize, 0x2000), sl.activePleConvState().?.byteOffset());
    try testing.expectEqual(@as(usize, 0x1000), sl.nextPleConvState().?.byteOffset());
    // Without `ple_conv_state_alt`, falls back cleanly to primary buffer.
    sl.ple_conv_state_alt = null;
    try testing.expectEqual(@as(usize, 0x1000), sl.activePleConvState().?.byteOffset());
    try testing.expect(sl.nextPleConvState() == null);
}

test "forward_dataflow: selectLmHeadOutputMode pins Q6 sampled TopK M>=2 to f32_host and keeps M=1, k1, argmax, HINT8 on bf16_only" {
    const testing = std.testing;
    const q6_lm: model_weights.LinearTensor = .{
        .affine = .{ .w_q = .{}, .scales = .{}, .biases = .{}, .bits = 6, .group_size = 64 },
    };
    const hint8_lm: model_weights.LinearTensor = .{
        .hint8 = .{ .w_q = .{}, .w_s = .{} },
    };
    const bf16_lm: model_weights.LinearTensor = .{ .bf16 = .{} };

    // Q6-G64 sampled TopK (`k > 1`): M=1 stays direct BF16; M=2..16 stay on main's FP32 path.
    for ([_]u32{ 2, 8, 20, 64 }) |k| {
        try testing.expectEqual(LmHeadOutputMode.bf16_only, selectLmHeadOutputMode(q6_lm, 1, false, k));
        var m: u32 = 2;
        while (m <= 16) : (m += 1) {
            try testing.expectEqual(LmHeadOutputMode.f32_host, selectLmHeadOutputMode(q6_lm, m, false, k));
        }
    }
    // Q6-G64 argmax (`null`) and greedy TopK (`k == 1`): direct BF16 across all row counts.
    var m: u32 = 1;
    while (m <= 16) : (m += 1) {
        try testing.expectEqual(LmHeadOutputMode.bf16_only, selectLmHeadOutputMode(q6_lm, m, false, null));
        try testing.expectEqual(LmHeadOutputMode.bf16_only, selectLmHeadOutputMode(q6_lm, m, false, 1));
    }
    // HINT8 and BF16 LM heads: direct BF16 across all row counts and TopK widths when host F32 is not requested.
    for ([_]model_weights.LinearTensor{ hint8_lm, bf16_lm }) |lm| {
        var r: u32 = 1;
        while (r <= 16) : (r += 1) {
            try testing.expectEqual(LmHeadOutputMode.bf16_only, selectLmHeadOutputMode(lm, r, false, null));
            try testing.expectEqual(LmHeadOutputMode.bf16_only, selectLmHeadOutputMode(lm, r, false, 1));
            try testing.expectEqual(LmHeadOutputMode.bf16_only, selectLmHeadOutputMode(lm, r, false, 8));
            try testing.expectEqual(LmHeadOutputMode.bf16_only, selectLmHeadOutputMode(lm, r, false, 64));
        }
    }
    // Explicit host FP32 logit request always forces `.f32_host`.
    for ([_]model_weights.LinearTensor{ q6_lm, hint8_lm, bf16_lm }) |lm| {
        try testing.expectEqual(LmHeadOutputMode.f32_host, selectLmHeadOutputMode(lm, 1, true, null));
        try testing.expectEqual(LmHeadOutputMode.f32_host, selectLmHeadOutputMode(lm, 1, true, 1));
        try testing.expectEqual(LmHeadOutputMode.f32_host, selectLmHeadOutputMode(lm, 4, true, 8));
    }
    // `requireBf16LmHeadOutputMode` fails closed with `error.UnsupportedLmHeadOutputMode` when
    // the selector chooses `.f32_host`, and accepts every `.bf16_only` case.
    for ([_]u32{ 2, 8, 20, 64 }) |k| {
        try testing.expectEqual(LmHeadOutputMode.bf16_only, try requireBf16LmHeadOutputMode(q6_lm, 1, k));
        var r: u32 = 2;
        while (r <= 16) : (r += 1) {
            try testing.expectError(error.UnsupportedLmHeadOutputMode, requireBf16LmHeadOutputMode(q6_lm, r, k));
        }
    }
    var r: u32 = 1;
    while (r <= 16) : (r += 1) {
        try testing.expectEqual(LmHeadOutputMode.bf16_only, try requireBf16LmHeadOutputMode(q6_lm, r, null));
        try testing.expectEqual(LmHeadOutputMode.bf16_only, try requireBf16LmHeadOutputMode(q6_lm, r, 1));
        try testing.expectEqual(LmHeadOutputMode.bf16_only, try requireBf16LmHeadOutputMode(hint8_lm, r, null));
        try testing.expectEqual(LmHeadOutputMode.bf16_only, try requireBf16LmHeadOutputMode(hint8_lm, r, 1));
        try testing.expectEqual(LmHeadOutputMode.bf16_only, try requireBf16LmHeadOutputMode(hint8_lm, r, 8));
    }
}

test "forward_dataflow: hint4UnpackCoschedBlocks pins every (window, format) border" {
    const testing = std.testing;
    const windows = [_]Hint4UnpackWindow{
        .win1_oproj_gu_half0,
        .win2_router_shared_gu_half1,
        .win3_s1_dn_full,
    };
    for (windows) |win| {
        try testing.expectEqual(@as(u32, 40), hint4UnpackCoschedBlocks(win, .hint4l));
    }
    for ([_]turbonax_nax_int8.HintPromptFormat{ .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        try testing.expectEqual(@as(u32, 40), hint4UnpackCoschedBlocks(.win1_oproj_gu_half0, fmt));
        try testing.expectEqual(@as(u32, 80), hint4UnpackCoschedBlocks(.win2_router_shared_gu_half1, fmt));
        try testing.expectEqual(@as(u32, 20), hint4UnpackCoschedBlocks(.win3_s1_dn_full, fmt));
    }
}

test "forward_dataflow (#349): HINT2/3/4/5/6v2 single-owner route mapping" {
    const testing = std.testing;
    try testing.expectEqual(@as(?turbonax_nax_int8.HintPromptFormat, .hint2v2_g8m5), hintPromptFormatFor(.hint2v2_s4d8));
    try testing.expectEqual(@as(?turbonax_nax_int8.HintPromptFormat, .hint3v2_s16d16), hintPromptFormatFor(.hint3v2_s16d16));
    try testing.expectEqual(@as(?turbonax_nax_int8.HintPromptFormat, .hint4v2_s16d16), hintPromptFormatFor(.hint4v2_s16d16));
    try testing.expectEqual(@as(?turbonax_nax_int8.HintPromptFormat, .hint5v2_s16d16), hintPromptFormatFor(.hint5v2_s16d16));
    try testing.expectEqual(@as(?turbonax_nax_int8.HintPromptFormat, .hint6v2_s16d16), hintPromptFormatFor(.hint6v2_s16d16));

    for ([_]turbonax_nax_int8.MoeUnifiedPack{ .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |pk| {
        try testing.expectEqual(@as(u32, 16), MoeServingPolicy.maxUnifiedM(pk));
        for (1..17) |m| {
            const rows: u32 = @intCast(m);
            try testing.expect(MoeServingPolicy.useUnifiedMoe(pk, rows));
            try testing.expectEqual(rows <= 8, MoeServingPolicy.useFusedRouterInS1(pk, rows));
        }
    }
}

test "forward_dataflow: QSA many-requests predicate & #374 split local_ids border contract" {
    const testing = std.testing;
    const mr = turbonax_qsa.many_requests;

    // Single-owner predicate borders shared by prewarm and dispatch.
    try testing.expect(canUseManyRequestsQsa(4, 64));
    try testing.expect(!canUseManyRequestsQsa(4, 32));
    try testing.expect(!canUseManyRequestsQsa(8, 64));
    try testing.expect(!canUseManyRequestsQsa(2, 64));

    const fake_local: qs.Tensor = .{
        .dtype = .int32,
        .ndim = 3,
        .shape = .{ 1, 4, @intCast(mr.SELECT_LOCAL_IDS), 0, 0, 0, 0, 0 },
        .strides = .{ @as(i64, 4) * @as(i64, mr.SELECT_LOCAL_IDS), @as(i64, mr.SELECT_LOCAL_IDS), 1, 0, 0, 0, 0, 0 },
    };
    const fake_local_5: qs.Tensor = .{
        .dtype = .int32,
        .ndim = 3,
        .shape = .{ 1, 5, @intCast(mr.SELECT_LOCAL_IDS), 0, 0, 0, 0, 0 },
        .strides = .{ @as(i64, 5) * @as(i64, mr.SELECT_LOCAL_IDS), @as(i64, mr.SELECT_LOCAL_IDS), 1, 0, 0, 0, 0, 0 },
    };

    const extras4 = [_]u32{ 0, 0, 0, 0 };
    const extras5 = [_]u32{ 0, 0, 0, 0, 0 };

    // 1. Below #374 split border (`16,384` blocks and `65,535` blocks): no split -> `local_ids == null`.
    for ([_]u32{ 16_384, mr.SPLIT_MIN_BLOCKS - 1 }) |nb| {
        const reqs = [_]mr.Request{
            .{ .place = 0, .row0 = 0, .rows = 1, .pos = nb * 4 },
            .{ .place = 1, .row0 = 1, .rows = 1, .pos = nb * 4 },
        };
        try testing.expectEqual(@as(?qs.Tensor, null), try selectRequestsLocalIdsView(&reqs, extras4[0..2], 4, fake_local));
        try testing.expectEqual(@as(?qs.Tensor, null), try selectRequestsLocalIdsView(&reqs, extras4[0..2], 4, null));
    }

    // 2. At #374 split border (`n = 2` and `n = 4`, `nb = SPLIT_MIN_BLOCKS = 65,536`): split active ->
    //    `local_ids` shaped `[m, SELECT_LOCAL_IDS]`, and missing buffer refuses `error.InvalidShape`.
    const reqs_split4 = [_]mr.Request{
        .{ .place = 0, .row0 = 0, .rows = 1, .pos = mr.SPLIT_MIN_BLOCKS * 4 },
        .{ .place = 1, .row0 = 1, .rows = 1, .pos = mr.SPLIT_MIN_BLOCKS * 4 },
        .{ .place = 2, .row0 = 2, .rows = 1, .pos = mr.SPLIT_MIN_BLOCKS * 4 },
        .{ .place = 3, .row0 = 3, .rows = 1, .pos = mr.SPLIT_MIN_BLOCKS * 4 },
    };
    const v2 = (try selectRequestsLocalIdsView(reqs_split4[0..2], extras4[0..2], 4, fake_local)).?;
    try testing.expectEqual(@as(u8, 2), v2.ndim);
    try testing.expectEqual(@as(i32, 4), v2.shape[0]);
    try testing.expectEqual(@as(i32, @intCast(mr.SELECT_LOCAL_IDS)), v2.shape[1]);
    const v4 = (try selectRequestsLocalIdsView(&reqs_split4, &extras4, 4, fake_local)).?;
    try testing.expectEqual(@as(i32, 4), v4.shape[0]);
    try testing.expectEqual(@as(i32, @intCast(mr.SELECT_LOCAL_IDS)), v4.shape[1]);
    try testing.expectError(error.InvalidShape, selectRequestsLocalIdsView(reqs_split4[0..2], extras4[0..2], 4, null));

    // 3. Above #374 request-count border (`n = 5` at `65,536` blocks): no split -> `local_ids == null`.
    const reqs_5 = [_]mr.Request{
        .{ .place = 0, .row0 = 0, .rows = 1, .pos = mr.SPLIT_MIN_BLOCKS * 4 },
        .{ .place = 1, .row0 = 1, .rows = 1, .pos = mr.SPLIT_MIN_BLOCKS * 4 },
        .{ .place = 2, .row0 = 2, .rows = 1, .pos = mr.SPLIT_MIN_BLOCKS * 4 },
        .{ .place = 3, .row0 = 3, .rows = 1, .pos = mr.SPLIT_MIN_BLOCKS * 4 },
        .{ .place = 4, .row0 = 4, .rows = 1, .pos = mr.SPLIT_MIN_BLOCKS * 4 },
    };
    try testing.expectEqual(@as(?qs.Tensor, null), try selectRequestsLocalIdsView(&reqs_5, &extras5, 5, fake_local_5));

    // 4. Scratch planner allocates `qsa_select_split_local` for batched decode at 256K+ context.
    const cfg = try config.parseConfigJson(testing.allocator,
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":512,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262152,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    );
    const plan = buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .decode_batch,
        .tokens_in_step = 4,
        .qsa_nb = mr.SPLIT_MIN_BLOCKS,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .sh_inter = 512,
        .ple_emb_dim = 0,
        .ple_k_size = 4,
        .has_ple = false,
        .ple_n_heads = 0,
        .ple_ngram_size = 3,
        .emit_logits = true,
        .max_decode_batch = 4,
    });
    const split_slot = plan.plan.slots[plan.qsa_select_split_local];
    try testing.expect(split_slot.enabled);
    try testing.expectEqual(@as(u64, 4 * @as(u64, mr.SELECT_LOCAL_IDS) * @sizeOf(i32)), split_slot.elemBytes());
}

test "forward_dataflow: only a check step of long requests shares the QSA launches" {
    const testing = std.testing;
    const cfg = try config.parseConfigJson(testing.allocator,
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":512,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":4096,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
        \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}}
    );
    const Case = struct { pos: u32, tail: ?u32 = null, rows: u32 = 2, other_rows: u32 = 1, shares: bool };
    for ([_]Case{
        .{ .pos = 2600, .shares = true },
        .{ .pos = 2052, .shares = true },
        .{ .pos = 2600, .rows = 8, .other_rows = 8, .shares = true },
        .{ .pos = 4092, .rows = 4, .shares = true },
        .{ .pos = 2600, .rows = 1, .shares = false }, // no drafts
        .{ .pos = 2047, .rows = 8, .shares = false }, // 511 blocks before the step
        .{ .pos = 2600, .tail = 1, .shares = false }, // cursors that do not match the tokens
        .{ .pos = 4092, .rows = 5, .shares = false }, // past the cache
    }) |c| {
        var k = [_]qs.Tensor{try qs.Tensor.initContiguous(null, 0, null, &.{ 1, 2, 4096, 256 }, .bfloat16)};
        var pool = [_]qs.Tensor{try qs.Tensor.initContiguous(null, 0, null, &.{ 1024, 128 }, .bfloat16)};
        var tail = [_]qs.Tensor{try qs.Tensor.initContiguous(null, 0, null, &.{ 4, 128 }, .bfloat16)};
        var states: [2]SlotDataflowState = undefined;
        var nb: [2][1]u32 = undefined;
        var tails: [2][1]u32 = undefined;
        for (&states, &nb, &tails, [_]u32{ 2600, c.pos }, [_]?u32{ null, c.tail }) |*sl, *n, *t, pos, bad_tail| {
            n.* = .{pos / 4};
            t.* = .{bad_tail orelse pos % 4};
            sl.kv_pos = pos;
            sl.kv_k_caches = &k;
            sl.qsa_k_pools = &pool;
            sl.qsa_k_raw_tails = &tail;
            sl.qsa_nb_cached = n;
            sl.qsa_k_tail_lens = t;
            sl.qsa_pool = null;
        }
        var first_rows: [2]u32 = undefined;
        const group = try GroupRows.init(&first_rows, &.{ c.other_rows, c.rows }, 16);
        try testing.expectEqual(c.shares, sharesQsaRows(&cfg, &group, &.{ &states[0], &states[1] }));
    }

    // The sets of two layers do not overlap, and a step cannot take more rows than there are.
    const memory = try testing.allocator.alloc(u16, 2 * 2 * 16 * 256);
    defer testing.allocator.free(memory);
    const host: [*]u8 = @ptrCast(memory.ptr);
    const rows: GroupQsaRows = .{
        .k_new = try qs.Tensor.initContiguous(null, 0, host, &.{ 2, 2 * 16 * 256 }, .bfloat16),
        .v_new = try qs.Tensor.initContiguous(null, 0, host, &.{ 2, 2 * 16 * 256 }, .bfloat16),
        .k_raw = try qs.Tensor.initContiguous(null, 0, host, &.{ 2, 16 * 128 }, .bfloat16),
        .max_rows = 16,
    };
    const first = try rows.layer(0, 16);
    const second = try rows.layer(1, 16);
    try testing.expectEqual(first.k_new.hostPtr().? + first.k_new.nbytes(), second.k_new.hostPtr().?);
    try testing.expectEqual(first.k_raw.hostPtr().? + first.k_raw.nbytes(), second.k_raw.hostPtr().?);
    try testing.expectError(error.InvalidShape, rows.layer(0, 17));
    try testing.expectError(error.InvalidShape, rows.layer(2, 1));

    // Plain `B >= 2` HINT8 sparse decode (`sharesPlainQsaRows`) shares QSA launches without drafts,
    // while `B == 1`, `oq4e`, check steps, and mixed short+long steps stay excluded.
    const dummy_h8: model_weights.LinearTensor = .{ .hint8 = .{
        .w_q = try qs.Tensor.initContiguous(null, 0, null, &.{ 9856, 2048 }, .int8),
        .w_s = try qs.Tensor.initContiguous(null, 0, null, &.{ 8, 9856 }, .float32),
    } };
    const dummy_o: model_weights.LinearTensor = .{ .hint8 = .{
        .w_q = try qs.Tensor.initContiguous(null, 0, null, &.{ 2048, 4096 }, .int8),
        .w_s = try qs.Tensor.initContiguous(null, 0, null, &.{ 16, 2048 }, .float32),
    } };
    var full_layers: [4]model_weights.LayerTensors = undefined;
    full_layers[3].attn = .{ .full = .{
        .q_proj = dummy_h8,
        .k_proj = dummy_h8,
        .v_proj = dummy_h8,
        .o_proj = dummy_o,
        .q_norm = try qs.Tensor.initContiguous(null, 0, null, &.{256}, .bfloat16),
        .k_norm = try qs.Tensor.initContiguous(null, 0, null, &.{256}, .bfloat16),
        .idx_qk = dummy_h8,
        .idx_q_norm = try qs.Tensor.initContiguous(null, 0, null, &.{128}, .bfloat16),
        .idx_k_norm = try qs.Tensor.initContiguous(null, 0, null, &.{128}, .bfloat16),
        .joined_qkvi = dummy_h8,
    } };
    var w: model_weights.LoadedQwen4Weights = undefined;
    w.layers = &full_layers;

    var pk = [_]qs.Tensor{try qs.Tensor.initContiguous(null, 0, null, &.{ 1, 2, 4096, 256 }, .bfloat16)};
    var ppool = [_]qs.Tensor{try qs.Tensor.initContiguous(null, 0, null, &.{ 1024, 128 }, .bfloat16)};
    var ptail = [_]qs.Tensor{try qs.Tensor.initContiguous(null, 0, null, &.{ 4, 128 }, .bfloat16)};
    var pstates: [2]SlotDataflowState = undefined;
    var pnb: [2][1]u32 = undefined;
    var ptails: [2][1]u32 = undefined;
    for (&pstates, &pnb, &ptails, [_]u32{ 2600, 2603 }) |*sl, *n, *t, pos| {
        n.* = .{pos / 4};
        t.* = .{pos % 4};
        sl.kv_pos = pos;
        sl.kv_k_caches = &pk;
        sl.qsa_k_pools = &ppool;
        sl.qsa_k_raw_tails = &ptail;
        sl.qsa_nb_cached = n;
        sl.qsa_k_tail_lens = t;
        sl.qsa_pool = null;
    }
    var pfirst: [2]u32 = undefined;
    const pcfg = served_model.withServedSizes(cfg);
    const g_plain2 = try GroupRows.init(&pfirst, &.{ 1, 1 }, 16);
    try testing.expect(sharesPlainQsaRows(&pcfg, .hint8, &w, &g_plain2, &.{ &pstates[0], &pstates[1] }));
    try testing.expect(!sharesPlainQsaRows(&pcfg, .oq4e, &w, &g_plain2, &.{ &pstates[0], &pstates[1] }));
    const g_solo: GroupRows = .{ .first = &.{0}, .rows = &.{1}, .total = 1 };
    try testing.expect(!sharesPlainQsaRows(&pcfg, .hint8, &w, &g_solo, &.{&pstates[0]}));
    const g_check = try GroupRows.init(&pfirst, &.{ 1, 2 }, 16);
    try testing.expect(!sharesPlainQsaRows(&pcfg, .hint8, &w, &g_check, &.{ &pstates[0], &pstates[1] }));
    pstates[1].kv_pos = 100;
    pnb[1][0] = 25;
    ptails[1][0] = 0;
    try testing.expect(!sharesPlainQsaRows(&pcfg, .hint8, &w, &g_plain2, &.{ &pstates[0], &pstates[1] }));
}

test "forward_dataflow: a group step takes the rows of the run-time limit" {
    const testing = std.testing;
    var first: [5]u32 = undefined;
    const rows = [_]u32{ 8, 1, 4, 4 };
    try testing.expectError(error.InvalidShape, GroupRows.init(&first, &rows, 16));
    const group = try GroupRows.init(&first, &rows, 32);
    try testing.expectEqual(17, group.total);
    try testing.expectEqualSlices(u32, &.{ 0, 8, 9, 13 }, group.first);
    try testing.expectError(error.InvalidShape, GroupRows.init(first[0..3], &rows, 32));
    try testing.expectError(error.InvalidShape, GroupRows.init(&first, &.{1}, 32));
}

test "forward_dataflow: the lists of a group step report a failed allocation" {
    const Once = struct {
        fn run(gpa: std.mem.Allocator) !void {
            var work: std.heap.ArenaAllocator = .init(gpa);
            defer work.deinit();
            const lists = try GroupStepLists.init(work.allocator(), 256);
            try std.testing.expectEqual(256, lists.score_specs.len);
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Once.run, .{});
}

test "forward_dataflow (#489 B2): GdnRounds prefixView + singleView keep Block 1 grouped in 1 launch/layer" {
    const testing = std.testing;
    const HostSink = struct {
        gpa: std.mem.Allocator,
        bufs: std.ArrayListUnmanaged([]u8) = .empty,
        fn allocTensor(self: *@This(), dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
            var elems: usize = 1;
            for (dims) |d| elems *= @intCast(d);
            const nb = elems * dtype.byteSize();
            const raw = self.gpa.alloc(u8, nb) catch return error.OutOfMemory;
            @memset(raw, 0);
            self.bufs.append(self.gpa, raw) catch {
                self.gpa.free(raw);
                return error.OutOfMemory;
            };
            return qs.Tensor.initContiguous(null, 0, raw.ptr, dims, dtype);
        }
        fn deinit(self: *@This()) void {
            for (self.bufs.items) |b| self.gpa.free(b);
            self.bufs.deinit(self.gpa);
        }
    };
    var sink: HostSink = .{ .gpa = testing.allocator };
    defer sink.deinit();

    // 4 drafting requests (`P_gdn = 4`) across 2 GDN layers; Block 1 has 8 places (`k = min(8, 4) = 4`).
    const base = try GdnRounds.init(&sink, 2, 4);
    const pfx = try base.prefixView(4);
    const s3 = try base.singleView(3);

    // Non-overlapping host slices for `acc` and `conv_in` between places 0..2 and singleView(3).
    const l0_pfx = try pfx.layer(0, 0);
    const l0_s3 = try s3.layer(0, 0);
    const l1_pfx = try pfx.layer(0, 1);
    const l1_s3 = try s3.layer(0, 1);
    const conv_place_bytes: usize = (3 + GDN_ROUND_ROWS) * 8192 * 2;
    try testing.expectEqual(l0_pfx.conv_in.hostPtr().? + 3 * conv_place_bytes, l0_s3.conv_in.hostPtr().?);
    try testing.expectEqual(l1_pfx.conv_in.hostPtr().? + 3 * conv_place_bytes, l1_s3.conv_in.hostPtr().?);
    try testing.expectEqual(pfx.acc.hostPtr().? + 3 * 4, s3.acc.hostPtr().?);
    try testing.expectEqual(@as(i32, 4), l0_pfx.pk.shape[0]);
    try testing.expectEqual(@as(i32, 1), l0_s3.pk.shape[0]);

    // Build 4 slots: slot 0 in Block 0 (`singleView(3)`), slots 1..3 in Block 1 (`prefixView(4)`).
    const blk1_state = [_]qs.Tensor{
        try qs.Tensor.initContiguous(null, 0, null, &.{ 8, 32, 128, 128 }, .bfloat16),
        try qs.Tensor.initContiguous(null, 0, null, &.{ 8, 32, 128, 128 }, .bfloat16),
    };
    const blk1_conv = [_]qs.Tensor{
        try qs.Tensor.initContiguous(null, 0, null, &.{ 8, 3, 8192 }, .bfloat16),
        try qs.Tensor.initContiguous(null, 0, null, &.{ 8, 3, 8192 }, .bfloat16),
    };
    const solo_state = [_]quickweights.GdnStateDvDk{
        .{ .raw = try qs.Tensor.initContiguous(null, 0, null, &.{ 1, 32, 128, 128 }, .bfloat16) },
        .{ .raw = try qs.Tensor.initContiguous(null, 0, null, &.{ 1, 32, 128, 128 }, .bfloat16) },
    };
    const solo_conv = [_]qs.Tensor{
        try qs.Tensor.initContiguous(null, 0, null, &.{ 3, 8192 }, .bfloat16),
        try qs.Tensor.initContiguous(null, 0, null, &.{ 3, 8192 }, .bfloat16),
    };
    const blk1_id: usize = 0xB10C_0001;
    var slots: [4]SlotDataflowState = @splat(.{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        // Not read here.
        .logits_f32 = blk1_state[0],
    });
    slots[0].gdn_states = @constCast(&solo_state);
    slots[0].gdn_conv_states = @constCast(&solo_conv);
    slots[0].gdn_round = .{ .rounds = s3, .block = 0x5010_0003, .place = 0, .pools = null, .entered = true };
    for (1..4) |i| {
        slots[i].gdn_states = @constCast(&solo_state);
        slots[i].gdn_conv_states = @constCast(&solo_conv);
        slots[i].gdn_round = .{
            .rounds = pfx,
            .block = blk1_id,
            .place = @intCast(i - 1),
            .pools = .{ .states = .{ &blk1_state, &blk1_state }, .convs = .{ &blk1_conv, &blk1_conv } },
            .entered = true,
        };
    }
    const ptrs = [_]*SlotDataflowState{ &slots[0], &slots[1], &slots[2], &slots[3] };
    var first_rows: [4]u32 = undefined;
    const group = try GroupRows.init(&first_rows, &.{ 4, 4, 4, 4 }, 16);
    var req_buf: [4]turbonax_gdn.request_table.Request = undefined;

    // 4 drafting requests -> exactly 2 launches/layer (1 solo Block 0 + 1 grouped Block 1 with 3 requests).
    var launches: usize = 0;
    for (0..4) |i| {
        const launch = try GdnLaunch.startingAt(&ptrs, i, 0, &group, &req_buf) orelse continue;
        launches += 1;
        if (i == 0) {
            try testing.expectEqual(@as(usize, 1), launch.requests.len);
            try testing.expectEqual(@as(i32, 1), launch.state.shape[0]);
            try testing.expectEqual(@as(u32, 0), launch.requests[0].place);
        } else {
            try testing.expectEqual(@as(usize, 3), launch.requests.len);
            try testing.expectEqual(@as(i32, 4), launch.state.shape[0]);
            try testing.expectEqual(@as(i32, 4), launch.conv.shape[0]);
            try testing.expectEqual(@as(u32, 0), launch.requests[0].place);
            try testing.expectEqual(@as(u32, 1), launch.requests[1].place);
            try testing.expectEqual(@as(u32, 2), launch.requests[2].place);
        }
    }
    try testing.expectEqual(@as(usize, 2), launches);
}

test "forward_dataflow: compiles cleanly against quicksilver ops, turbonax, and qwen4_model" {
    _ = &executeForwardStep;
    _ = &encodeHcRead;
    _ = &encodeHcWrite;
}
