// SPDX-License-Identifier: Apache-2.0
//! Single-owner function-constant (FC) dispatch wrapper for `quicksilver-ai/qwen4`.
//!
//! Every served `encode*Fc` call site in `src/` routes through this file (enforced by a
//! static host audit test in `tests/model_kernel_audit_test.zig`).
//!
//! Single-owner prewarm state:
//! - Callers never pass a per-call `require_fc: bool` or carry `require_fc: bool = false`
//!   defaults on scratch structs. Instead, every FC-capable dispatcher accepts an `FcCache`
//!   (or `FcContext` for step runners) that carries the `*qs.PipelineCache` together with
//!   its prewarmed state (`is_prewarmed`), owned in one place by `MetalExecutor`.
//! - `cache.is_prewarmed == false`: dispatches the runtime-params `encode*` entry point directly.
//! - `cache.is_prewarmed == true`: calls the family's `encode*Fc` (single-lookup fast path)
//!   and tracks any unexpected `PipelineCache.count()` growth on unified static-FC kernels.
//!   If the load-time prewarm missed a shape (`error.PipelineNotPrepared`), this wrapper
//!   NEVER fails the user request: it increments `lateFcSpecializations()`, logs one
//!   warning naming the exact kernel & key, specializes once from the already-registered
//!   prebuilt `.metallib` via the family's own `prewarm*Fc` (`rt_jit == 0`; `PipelineCache.mu`
//!   is unlocked across Metal PSO creation so other threads do not stall), caches the PSO,
//!   and retries `encode*Fc`. Real errors (missing function, wrong constants, contract
//!   violations) still fail closed.
//!
//! Tests assert `lateFcSpecializations() == 0` and `rt_jit == 0` across every served shape
//! so the load-time prewarm list stays complete without turning an unforeseen shape into a
//! served outage.

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_dense_int8 = @import("turbonax_dense_int8");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_hc = @import("turbonax_hc");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_quant = @import("turbonax_quant");
const turbonax_dflash2 = @import("turbonax_dflash2");
const qwen4_model = @import("qwen4_model");

/// Single-owner handle binding a `*qs.PipelineCache` to its prewarmed state.
///
/// Constructed by `MetalExecutor.fcCache()` for live serving (or `FcCache.runtimeOnly` in
/// offline AOT capture / tests). Dispatch helpers in `src/routes/` and `src/shared/` forward
/// this handle directly without constructing it or carrying per-call booleans.
pub const FcCache = struct {
    raw: *qs.PipelineCache,
    is_prewarmed: bool,

    pub inline fn fromOwner(raw: *qs.PipelineCache, is_prewarmed: bool) FcCache {
        return .{ .raw = raw, .is_prewarmed = is_prewarmed };
    }

    pub inline fn runtimeOnly(raw: *qs.PipelineCache) FcCache {
        return .{ .raw = raw, .is_prewarmed = false };
    }

    pub inline fn prewarmed(raw: *qs.PipelineCache) FcCache {
        return .{ .raw = raw, .is_prewarmed = true };
    }

    pub inline fn count(self: FcCache) usize {
        return self.raw.count();
    }
};

/// Single-owner handle binding a `*qs.Context` to its pipeline cache's prewarmed state,
/// used by step runners (`executeForwardStep*`, `executePrefillAllLogits`, `runMtpDraftStep`).
pub const FcContext = struct {
    ctx: *qs.Context,
    is_prewarmed: bool,

    pub inline fn fromOwner(ctx: *qs.Context, is_prewarmed: bool) FcContext {
        return .{ .ctx = ctx, .is_prewarmed = is_prewarmed };
    }

    pub inline fn runtimeOnly(ctx: *qs.Context) FcContext {
        return .{ .ctx = ctx, .is_prewarmed = false };
    }

    pub inline fn cache(self: FcContext) FcCache {
        return .{ .raw = &self.ctx.pipelines, .is_prewarmed = self.is_prewarmed };
    }
};

var g_late_fc_specializations = std.atomic.Value(u64).init(0);

/// Monotonic count of late FC specializations performed on the request path because the
/// load-time prewarm missed a key. Model tests assert delta == 0 after prewarm.
pub fn lateFcSpecializations() u64 {
    return g_late_fc_specializations.load(.monotonic);
}

fn noteLateFc() void {
    _ = g_late_fc_specializations.fetchAdd(1, .monotonic);
}

pub fn encodeGemv(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.dispatch.GemvSpec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_nax_int8.encodeGemv(dev, cache.raw, enc, spec);
    return turbonax_nax_int8.encodeGemvFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const n: u32 = @intCast(spec.w_q.shape[0]);
            const k: u32 = @intCast(spec.w_q.shape[1]);
            const bm: u32 = @intCast(@divExact(spec.x_in.elemCount(), k));
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization gemv bm={d} n={d} k={d} y_dtype={s}", .{ bm, n, k, @tagName(spec.y_out.dtype) });
            _ = try turbonax_nax_int8.prewarmGemvFc(dev, cache.raw, bm, n, k, spec.y_out.dtype);
            return turbonax_nax_int8.encodeGemvFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeW8A16B256PreRotated(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.W8A16B256Spec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.raw.count();
    const res = try turbonax_nax_int8.encodeW8A16B256PreRotated(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "w8a16_b256_pre_rotated");
    return res;
}

pub fn encodeHintGemv(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.dispatch.HintGemvSpec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_nax_int8.encodeHintGemv(dev, cache.raw, enc, spec);
    return turbonax_nax_int8.encodeHintGemvFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const n: u32 = @intCast(spec.w_q.shape[0]);
            const k: u32 = @intCast(spec.w_s.shape[0] * 256);
            const bm: u32 = @intCast(@divExact(spec.x_in.elemCount(), k));
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization hint_gemv fmt={s} bm={d} n={d} k={d} y_dtype={s}", .{ @tagName(spec.format), bm, n, k, @tagName(spec.y_out.dtype) });
            _ = try turbonax_nax_int8.prewarmHintGemvFc(dev, cache.raw, spec.format, bm, n, k, spec.y_out.dtype);
            return turbonax_nax_int8.encodeHintGemvFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQ8G64(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_bf16.row_exact_qmv.SingleSpec,
) !turbonax_nax_bf16.row_exact_qmv.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(dev, cache.raw, enc, spec);
    return turbonax_nax_bf16.row_exact_qmv.encodeQ8G64Fc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const n: u32 = @intCast(spec.w_q.shape[0]);
            const k: u32 = @intCast(@as(u64, @intCast(spec.w_q.shape[1])) * 4);
            const m_rows: u32 = @intCast(@divExact(spec.x_in.elemCount(), k));
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization q8_g64 m={d} n={d} k={d}", .{ m_rows, n, k });
            _ = try turbonax_nax_bf16.prewarmQ8G64Fc(dev, cache.raw, m_rows, n, k);
            return turbonax_nax_bf16.row_exact_qmv.encodeQ8G64Fc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeGroup4Q8G64(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_bf16.row_exact_qmv.Group4Spec,
) !turbonax_nax_bf16.row_exact_qmv.DispatchResult {
    // Group4 FC is M=1 only (`qwen4#73`: M>=2 stays runtime).
    const k_g4: u64 = @as(u64, @intCast(spec.m0.w_q.shape[1])) * 4;
    if (!cache.is_prewarmed or spec.x_in.elemCount() != k_g4) {
        return turbonax_nax_bf16.row_exact_qmv.encodeGroup4Q8G64(dev, cache.raw, enc, spec);
    }
    return turbonax_nax_bf16.row_exact_qmv.encodeGroup4Q8G64Fc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const k: u32 = @intCast(@as(u64, @intCast(spec.m0.w_q.shape[1])) * 4);
            const n0: u32 = @intCast(spec.m0.w_q.shape[0]);
            const n1: u32 = @intCast(spec.m1.w_q.shape[0]);
            const n2: u32 = @intCast(spec.m2.w_q.shape[0]);
            const n3: u32 = @intCast(spec.m3.w_q.shape[0]);
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization group4_q8_g64_m1 k={d} n=({d},{d},{d},{d})", .{ k, n0, n1, n2, n3 });
            _ = try turbonax_nax_bf16.prewarmGroup4Q8G64M1Fc(dev, cache.raw, k, n0, n1, n2, n3);
            return turbonax_nax_bf16.row_exact_qmv.encodeGroup4Q8G64Fc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQ4RowInv(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_bf16.q4_row_inv.Q4RowInvSpec,
) !turbonax_nax_bf16.q4_row_inv.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_nax_bf16.q4_row_inv.encode(dev, cache.raw, enc, spec);
    return turbonax_nax_bf16.q4_row_inv.encodeFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const n: u32 = @intCast(spec.w_q.shape[0]);
            const k: u32 = @intCast(@as(u64, @intCast(spec.w_q.shape[1])) * 8);
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization q4_row_inv n={d} k={d} out={s}", .{ n, k, @tagName(spec.y_out.dtype) });
            const out_dt: turbonax_nax_bf16.q4_row_inv.DTypeKind = switch (spec.y_out.dtype) {
                .float32 => .f32,
                .float16 => .f16,
                .bfloat16 => .bf16,
                else => return error.InvalidDType,
            };
            _ = try turbonax_nax_bf16.q4_row_inv.prewarmQ4RowInvFc(dev, cache.raw, out_dt, n, k);
            return turbonax_nax_bf16.q4_row_inv.encodeFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeHint8Rot(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_quant.hint8_rot.Hint8RotSpec,
) !turbonax_quant.common.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_quant.encodeHint8Rot(dev, cache.raw, enc, spec);
    return turbonax_quant.encodeHint8RotFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const k: u32 = @intCast(spec.x.shape[spec.x.ndim - 1]);
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization hint8_rot_generic k={d} out={s}", .{ k, @tagName(spec.x_rot.dtype) });
            _ = try turbonax_quant.prewarmHint8RotGenericFc(dev, cache.raw, k, spec.x_rot.dtype);
            return turbonax_quant.encodeHint8RotFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQuantB256(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_quant.quant_b256.QuantB256Spec,
) !turbonax_quant.common.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_quant.encodeQuantB256(dev, cache.raw, enc, spec);
    return turbonax_quant.encodeQuantB256Fc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const k: u32 = @intCast(spec.x.shape[spec.x.ndim - 1]);
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization quant_b256_generic k={d}", .{k});
            _ = try turbonax_quant.prewarmQuantB256GenericFc(dev, cache.raw, k);
            return turbonax_quant.encodeQuantB256Fc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeHcSiluQuantRfPart(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_hc.silu_quant_rf_part.HcSiluQuantRfPartSpec,
) !turbonax_hc.common.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_hc.encodeHcSiluQuantRfPart(dev, cache.raw, enc, spec);
    return turbonax_hc.encodeHcSiluQuantRfPartFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const with_inj: bool = (spec.inj != null);
            const sk_cnt: u32 = @intCast(spec.down_part.shape[0]);
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization hc_silu_quant_rf_part with_inj={} sk_cnt={d}", .{ with_inj, sk_cnt });
            _ = try turbonax_hc.prewarmHcSiluQuantRfPartFc(dev, cache.raw, with_inj, sk_cnt);
            return turbonax_hc.encodeHcSiluQuantRfPartFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQsaPrepIdxQ(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.prep.PrepIdxQSpec,
) !turbonax_qsa.prep.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_qsa.encodePrepIdxQ(dev, cache.raw, enc, spec);
    return turbonax_qsa.encodePrepIdxQFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const qk_s1: u32 = @intCast(spec.qk.strides[1]);
            const qk_s2: u32 = @intCast(spec.qk.strides[2]);
            const pos_s0: u32 = @intCast(spec.pos.strides[0]);
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization qsa_prep_idx_q rope_dims={d} use_offset={} qk_s1={d} qk_s2={d} pos_s0={d}", .{ spec.rope_dims, spec.use_offset, qk_s1, qk_s2, pos_s0 });
            _ = try turbonax_qsa.prewarmPrepIdxQFc(dev, cache.raw, spec.rope_dims, spec.use_offset, qk_s1, qk_s2, pos_s0);
            return turbonax_qsa.encodePrepIdxQFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQsaSelectPacked(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.SelectPackedSpec,
) !turbonax_qsa.prep.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_qsa.encodeSelectPacked(dev, cache.raw, enc, spec);
    return turbonax_qsa.encodeSelectPackedFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization qsa_select_packed policy={s} ratio={d}", .{ @tagName(spec.policy), spec.ratio });
            _ = try turbonax_qsa.prewarmSelectPackedFc(dev, cache.raw, spec.policy, spec.ratio);
            return turbonax_qsa.encodeSelectPackedFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQsaSelectAuto(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.SelectAutoSpec,
) !turbonax_qsa.SelectAutoResult {
    if (!cache.is_prewarmed) return turbonax_qsa.encodeSelectAuto(dev, cache.raw, enc, spec);
    return turbonax_qsa.encodeSelectAutoFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization qsa_select_auto policy={s} ratio={d}", .{ @tagName(spec.policy), spec.ratio });
            _ = try turbonax_qsa.prewarmSelectPackedFc(dev, cache.raw, spec.policy, spec.ratio);
            return turbonax_qsa.encodeSelectAutoFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQsaDecodeParts(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.decode.DecodePartsSpec,
) !turbonax_qsa.prep.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_qsa.encodeDecodeParts(dev, cache.raw, enc, spec);
    return turbonax_qsa.encodeDecodePartsFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const key: turbonax_qsa.DecodePartsFcKey = .{
                .ratio = spec.plan.ratio,
                .kb = spec.plan.kb,
                .bl_s2 = @intCast(spec.blocks.strides[2]),
                .q_s1 = @intCast(spec.q.strides[1]),
                .q_s3 = @intCast(spec.q.strides[3]),
                .k_s2 = @intCast(spec.k.strides[2]),
                .k_s3 = @intCast(spec.k.strides[3]),
                .v_s2 = @intCast(spec.v.strides[2]),
                .v_s3 = @intCast(spec.v.strides[3]),
            };
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization qsa_decode_parts ratio={d} kb={d}", .{ key.ratio, key.kb });
            _ = try turbonax_qsa.prewarmDecodePartsFc(dev, cache.raw, key);
            return turbonax_qsa.encodeDecodePartsFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQsaPrefillNaxI8Paired(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.prefill.PrefillNaxI8PairedSpec,
) !turbonax_qsa.prep.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_qsa.encodePrefillNaxI8Paired(dev, cache.raw, enc, spec);
    return turbonax_qsa.encodePrefillNaxI8PairedFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const key: turbonax_qsa.PrefillNaxI8PairedFcKey = .{
                .kb = @intCast(spec.blocks.shape[2]),
                .bl_s1 = @intCast(spec.blocks.strides[1]),
                .bl_s2 = @intCast(spec.blocks.strides[2]),
                .vm_s1 = @intCast(spec.vm.strides[1]),
                .vm_s2 = @intCast(spec.vm.strides[2]),
            };
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization qsa_prefill_nax_i8_paired kb={d} bl_s1={d} vm_s1={d}", .{ key.kb, key.bl_s1, key.vm_s1 });
            _ = try turbonax_qsa.prewarmPrefillNaxI8PairedFc(dev, cache.raw, key);
            return turbonax_qsa.encodePrefillNaxI8PairedFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQ2RerankBlkLse(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.q2_lm_head.Q2RerankBlkSpec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max: qs.Tensor,
    out_sum: qs.Tensor,
    top_ids: qs.Tensor,
    top_lps: qs.Tensor,
) !void {
    if (!cache.is_prewarmed) {
        const bundle = try turbonax_nax_int8.q2_lm_head.q2RerankBlkBundleFor(true, x_rot.dtype);
        const pso = try cache.raw.getOrCompileBundle(dev, bundle);
        return turbonax_nax_int8.q2_lm_head.encodeQ2RerankBlkWithPso(enc, pso, spec, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
    }
    return turbonax_nax_int8.q2_lm_head.encodeQ2RerankBlkLseFc(dev, cache.raw, enc, spec, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const key: turbonax_nax_int8.q2_lm_head.Q2RerankBlkFcKey = .{
                .vocab = spec.vocab,
                .num_tgs = spec.num_tgs,
                .n_tot = spec.n_tot,
                .k_dim = spec.k_dim,
                .topk = spec.topk,
            };
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization q2_rerank_lse dtype={s} vocab={d} num_tgs={d} k={d} topk={d}", .{ @tagName(x_rot.dtype), key.vocab, key.num_tgs, key.k_dim, key.topk });
            _ = try turbonax_nax_int8.q2_lm_head.prewarmQ2RerankBlkLseFc(dev, cache.raw, x_rot.dtype, key);
            return turbonax_nax_int8.q2_lm_head.encodeQ2RerankBlkLseFc(dev, cache.raw, enc, spec, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
        },
        else => return err,
    };
}

/// The one pipeline of a drafter is made at load (`dflash2_sampled_select` in `warmModelFixedFcPipelines`).
pub fn encodeDflash2SampledSelect(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_dflash2.SampledSelectSpec,
    cands: qs.Tensor,
    unary: qs.Tensor,
    hp: qs.Tensor,
    pred: qs.Tensor,
    succ: qs.Tensor,
    anchor: qs.Tensor,
    inv_temps: qs.Tensor,
    fmeta: qs.Tensor,
    seeds: qs.Tensor,
    picks: qs.Tensor,
    out_probs: qs.Tensor,
    chosen_q: qs.Tensor,
) !void {
    const before = cache.count();
    const pso = try turbonax_dflash2.compileSampledSelectPipeline(dev, cache.raw, spec);
    if (cache.is_prewarmed and cache.count() > before) {
        noteLateFc();
        std.log.warn("qwen4[fc]: late specialization dflash2_sampled_select k={d} top_k={d}", .{ spec.k_sel, spec.top_k });
    }
    return turbonax_dflash2.encodeSampledSelectWithPso(enc, pso, spec, cands, unary, hp, pred, succ, anchor, inv_temps, fmeta, seeds, picks, out_probs, chosen_q);
}

pub fn encodeQ2RerankBlkHintV2Lse(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.q2_lm_head.Q2RerankBlkHintV2Spec,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    w_ms: qs.Tensor,
    ws: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max: qs.Tensor,
    out_sum: qs.Tensor,
    top_ids: qs.Tensor,
    top_lps: qs.Tensor,
) !void {
    if (!cache.is_prewarmed) {
        const bundle = try turbonax_nax_int8.q2_lm_head.q2RerankBlkHintV2BundleFor(spec.format, true, x_rot.dtype);
        const pso = try cache.raw.getOrCompileBundle(dev, bundle);
        return turbonax_nax_int8.q2_lm_head.encodeQ2RerankBlkHintV2WithPso(enc, pso, spec, x_rot, wq, w_ms, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
    }
    return turbonax_nax_int8.q2_lm_head.encodeQ2RerankBlkHintV2LseFc(dev, cache.raw, enc, spec, x_rot, wq, w_ms, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const key: turbonax_nax_int8.q2_lm_head.Q2RerankBlkFcKey = .{
                .vocab = spec.vocab,
                .num_tgs = spec.num_tgs,
                .n_tot = spec.n_tot,
                .k_dim = spec.k_dim,
                .topk = spec.topk,
            };
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization q2_rerank_hintv2_lse fmt={s} vocab={d} num_tgs={d} k={d} topk={d}", .{ @tagName(spec.format), key.vocab, key.num_tgs, key.k_dim, key.topk });
            _ = try turbonax_nax_int8.q2_lm_head.prewarmQ2RerankBlkHintV2LseFc(dev, cache.raw, spec.format, x_rot.dtype, key);
            return turbonax_nax_int8.q2_lm_head.encodeQ2RerankBlkHintV2LseFc(dev, cache.raw, enc, spec, x_rot, wq, w_ms, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
        },
        else => return err,
    };
}

pub fn encodeHint8MoeDecodeS1(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: qwen4_model.dispatch.Hint8MoeDecodeS1Spec,
) !qwen4_model.dispatch.DispatchResult {
    if (!cache.is_prewarmed) return qwen4_model.dispatch.encodeHint8MoeDecodeS1(dev, cache.raw, enc, spec);
    return qwen4_model.dispatch.encodeHint8MoeDecodeS1Fc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const e: u32 = @intCast(spec.w_q.shape[0]);
            const n: u32 = @intCast(spec.w_q.shape[1]);
            const k: u32 = @intCast(spec.w_q.shape[2]);
            const m: u32 = @intCast(@divExact(spec.x_rot.elemCount(), k));
            const topk: u32 = @intCast(@divExact(spec.inds.elemCount(), m));
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization hint8_moe_s1 e={d} n={d} k={d} topk={d}", .{ e, n, k, topk });
            _ = try qwen4_model.dispatch.prewarmHint8MoeDecodeS1Fc(dev, cache.raw, e, n, k, topk);
            return qwen4_model.dispatch.encodeHint8MoeDecodeS1Fc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeHint8MoeDecodeS2WsumShared(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: qwen4_model.dispatch.Hint8MoeDecodeS2WsumSharedSpec,
) !qwen4_model.dispatch.DispatchResult {
    if (!cache.is_prewarmed) return qwen4_model.dispatch.encodeHint8MoeDecodeS2WsumShared(dev, cache.raw, enc, spec);
    return qwen4_model.dispatch.encodeHint8MoeDecodeS2WsumSharedFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const e: u32 = @intCast(spec.w_q.shape[0]);
            const h: u32 = @intCast(spec.w_q.shape[1]);
            const i_dim: u32 = @intCast(spec.w_q.shape[2]);
            const m: u32 = @intCast(@divExact(spec.y_out.elemCount(), h));
            const topk: u32 = @intCast(@divExact(spec.inds.elemCount(), m));
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization hint8_moe_s2 e={d} h={d} i={d} topk={d}", .{ e, h, i_dim, topk });
            _ = try qwen4_model.dispatch.prewarmHint8MoeDecodeS2Fc(dev, cache.raw, e, h, i_dim, topk);
            return qwen4_model.dispatch.encodeHint8MoeDecodeS2WsumSharedFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQ4G64MoeDecodeS1Swiglu(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: qwen4_model.dispatch.Q4G64MoeDecodeS1SwigluSpec,
) !qwen4_model.dispatch.DispatchResult {
    if (!cache.is_prewarmed) return qwen4_model.dispatch.encodeQ4G64MoeDecodeS1Swiglu(dev, cache.raw, enc, spec);
    return qwen4_model.dispatch.encodeQ4G64MoeDecodeS1SwigluFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const e: u32 = @intCast(spec.w_q.shape[0]);
            const i_dim: u32 = @intCast(@divExact(@as(u32, @intCast(spec.w_q.shape[1])), 2));
            const h_dim: u32 = @intCast(@as(u64, @intCast(spec.w_q.shape[2])) * 8);
            const topk: u32 = @intCast(spec.inds.elemCount());
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization q4_g64_moe_s1 e={d} i={d} h={d} topk={d}", .{ e, i_dim, h_dim, topk });
            _ = try qwen4_model.dispatch.prewarmQ4G64MoeDecodeS1Fc(dev, cache.raw, e, i_dim, h_dim, topk);
            return qwen4_model.dispatch.encodeQ4G64MoeDecodeS1SwigluFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeQ4G64MoeDecodeS2SumShared(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: qwen4_model.dispatch.Q4G64MoeDecodeS2SumSharedSpec,
) !qwen4_model.dispatch.DispatchResult {
    if (!cache.is_prewarmed) return qwen4_model.dispatch.encodeQ4G64MoeDecodeS2SumShared(dev, cache.raw, enc, spec);
    return qwen4_model.dispatch.encodeQ4G64MoeDecodeS2SumSharedFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const e: u32 = @intCast(spec.w_q.shape[0]);
            const h_dim: u32 = @intCast(spec.w_q.shape[1]);
            const i_dim: u32 = @intCast(@as(u64, @intCast(spec.w_q.shape[2])) * 8);
            const topk: u32 = @intCast(spec.inds.elemCount());
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization q4_g64_moe_s2 e={d} h={d} i={d} topk={d}", .{ e, h_dim, i_dim, topk });
            _ = try qwen4_model.dispatch.prewarmQ4G64MoeDecodeS2Fc(dev, cache.raw, e, h_dim, i_dim, topk);
            return qwen4_model.dispatch.encodeQ4G64MoeDecodeS2SumSharedFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

// =============================================================================
// Epic #208 Unified KGDAG Wrappers (MoE, GDN, QSA, HC)
// =============================================================================
// All unified kernels compile/bind strictly through `fc_pipeline.compileStaticFc`
// against the prebuilt `.metallib` (`rt_jit == 0`). When `cache.is_prewarmed == true`
// (load-time prewarm completed), any `PipelineCache.count()` increase on the
// request path is recorded via `noteLateFc()` so `gpu-fc-prewarm-parity` catches
// any prewarm omission without failing a live user request.

fn checkLateCacheGrowth(
    cache: FcCache,
    before: usize,
    comptime label: []const u8,
) void {
    if (cache.is_prewarmed and cache.raw.count() > before) {
        noteLateFc();
        std.log.warn("qwen4[fc]: late specialization {s} (cache {d} -> {d})", .{ label, before, cache.raw.count() });
    }
}

pub fn encodeMoeUnifiedDecodeS1(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.MoeUnifiedS1Spec,
) !turbonax_nax_int8.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.encodeMoeUnifiedDecodeS1(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "moe_unified_decode_s1");
    return res;
}

pub fn encodeMoeUnifiedDecodeS1FusedRouter(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.MoeUnifiedS1RouterSpec,
) !turbonax_nax_int8.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.encodeMoeUnifiedDecodeS1FusedRouter(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "moe_unified_decode_s1_router");
    return res;
}

/// Stage 1 for `encodeMoeUnifiedDecodeS2MidFused`, which rotates the activations itself.
pub fn encodeMoeUnifiedDecodeS1FusedRouterNoMid(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.MoeUnifiedS1RouterSpec,
) !turbonax_nax_int8.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.encodeMoeUnifiedDecodeS1FusedRouterNoMid(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "moe_unified_decode_s1_router");
    return res;
}

pub fn encodeMoeUnifiedDecodeS2MidFused(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.MoeUnifiedS2MidFusedSpec,
) !turbonax_nax_int8.DispatchResult {
    return turbonax_nax_int8.encodeMoeUnifiedDecodeS2MidFused(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const before = cache.count();
            _ = try turbonax_nax_int8.prewarmMoeUnifiedPack(dev, cache.raw, spec.pack, .{
                .k_dim = spec.h_dim,
                .h_dim = spec.h_dim,
                .inter = spec.inter,
                .ns = spec.ns,
                .e_dim = spec.e_dim,
                .max_m = 1,
                .shared_format = spec.shared_format,
            });
            checkLateCacheGrowth(cache, before, "moe_unified_decode_s2_mid");
            return turbonax_nax_int8.encodeMoeUnifiedDecodeS2MidFused(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeMoeUnifiedDecodeS2(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.MoeUnifiedS2Spec,
) !turbonax_nax_int8.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.encodeMoeUnifiedDecodeS2(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "moe_unified_decode_s2");
    return res;
}

fn sliceMoeVerifySpecRows(
    spec: turbonax_nax_int8.MoeUnifiedVerifySpec,
    start: u32,
    rows: u32,
) qs.Error!turbonax_nax_int8.MoeUnifiedVerifySpec {
    const topk: u32 = 8;
    const sc_len = turbonax_nax_int8.moe_unified.verifyActScratchElems(spec.pack, rows, spec.inter, spec.ns);
    const slice1d = struct {
        fn run(t: qs.Tensor, off: usize, len: usize) qs.Error!qs.Tensor {
            var sub = try t.advanceBytes(off * t.dtype.byteSize());
            sub.ndim = 1;
            sub.shape[0] = @intCast(len);
            sub.strides[0] = 1;
            return sub;
        }
    }.run;
    const slice2d = struct {
        fn run(t: qs.Tensor, off_rows: usize, n_rows: usize) qs.Error!qs.Tensor {
            const cols: usize = @intCast(t.shape[1]);
            var sub = try t.advanceBytes(off_rows * cols * t.dtype.byteSize());
            sub.ndim = 2;
            sub.shape[0] = @intCast(n_rows);
            sub.shape[1] = @intCast(cols);
            sub.strides[0] = @intCast(cols);
            sub.strides[1] = 1;
            return sub;
        }
    }.run;
    var sub = spec;
    sub.m_rows = rows;
    sub.x_in = try slice2d(spec.x_in, start, rows);
    sub.r_logits = if (spec.r_logits) |t| try slice2d(t, start, rows) else null;
    sub.inds = try slice1d(spec.inds, @as(usize, start) * topk, @as(usize, rows) * topk);
    sub.scores = try slice1d(spec.scores, @as(usize, start) * topk, @as(usize, rows) * topk);
    sub.gate = if (spec.gate) |t| try slice1d(t, start, rows) else null;
    sub.sw_scratch_f32 = if (spec.sw_scratch_f32) |t| try slice1d(t, 0, @intCast(sc_len)) else null;
    sub.act_scratch = if (spec.act_scratch) |t| try slice1d(t, 0, @intCast(sc_len)) else null;
    sub.out = try slice2d(spec.out, start, rows);
    return sub;
}

pub fn encodeMoeUnifiedVerify(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.MoeUnifiedVerifySpec,
) !turbonax_nax_int8.DispatchResult {
    const before = cache.count();
    const res = if (spec.m_rows <= turbonax_nax_int8.moe_unified.VERIFY_DISPATCH_MAX_M)
        try turbonax_nax_int8.encodeMoeUnifiedVerify(dev, cache.raw, enc, spec)
    else if (spec.m_rows <= turbonax_nax_int8.moe_unified.VERIFY_HALVES_MAX_M)
        try turbonax_nax_int8.encodeMoeUnifiedVerifyHalves(dev, cache.raw, enc, spec)
    else blk_wide: {
        const max_chunk: u32 = turbonax_nax_int8.moe_unified.VERIFY_HALVES_MAX_M;
        const n_chunks: u32 = (spec.m_rows + max_chunk - 1) / max_chunk;
        const base: u32 = spec.m_rows / n_chunks;
        const rem: u32 = spec.m_rows % n_chunks;
        var row: u32 = 0;
        var first_res: turbonax_nax_int8.DispatchResult = undefined;
        for (0..n_chunks) |ci| {
            const chunk: u32 = base + @as(u32, if (ci < rem) 1 else 0);
            const sub = try sliceMoeVerifySpecRows(spec, row, chunk);
            const r = if (chunk <= turbonax_nax_int8.moe_unified.VERIFY_DISPATCH_MAX_M)
                try turbonax_nax_int8.encodeMoeUnifiedVerify(dev, cache.raw, enc, sub)
            else
                try turbonax_nax_int8.encodeMoeUnifiedVerifyHalves(dev, cache.raw, enc, sub);
            if (ci == 0) first_res = r;
            if (ci + 1 < n_chunks) enc.memoryBarrierBuffers();
            row += chunk;
        }
        break :blk_wide first_res;
    };
    checkLateCacheGrowth(cache, before, "moe_unified_verify");
    return res;
}

pub fn encodeGdnNormGateUnifiedBf16(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.NormGateUnifiedBf16Spec,
) !turbonax_gdn.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_gdn.encodeNormGateUnifiedBf16(dev, cache.raw, enc, spec);
    const before = cache.count();
    const res = try turbonax_gdn.encodeNormGateUnifiedBf16Fc(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "gdn_norm_gate_unified_bf16");
    return res;
}

pub fn encodeGdnNormGateUnifiedRot(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.NormGateUnifiedRotSpec,
) !turbonax_gdn.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_gdn.encodeNormGateUnifiedRot(dev, cache.raw, enc, spec);
    const before = cache.count();
    const res = try turbonax_gdn.encodeNormGateUnifiedRotFc(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "gdn_norm_gate_unified_rot");
    return res;
}

pub fn encodeGdnNormGateUnifiedQuant(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.NormGateUnifiedQuantSpec,
) !turbonax_gdn.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_gdn.encodeNormGateUnifiedQuant(dev, cache.raw, enc, spec);
    const before = cache.count();
    const res = try turbonax_gdn.encodeNormGateUnifiedQuantFc(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "gdn_norm_gate_unified_quant");
    return res;
}

pub fn encodeGdnInInlineRot(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.GdnInInlineRotM1Spec,
) !turbonax_gdn.GdnInInlineRotM1Result {
    if (!cache.is_prewarmed) return turbonax_gdn.encodeGdnInInlineRotM1(dev, cache.raw, enc, spec);
    return turbonax_gdn.encodeGdnInInlineRotM1Fc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const n: u32 = @intCast(spec.w_q.shape[0]);
            const k: u32 = @intCast(spec.w_q.shape[1]);
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization gdn_in_inline_rot n={d} k={d}", .{ n, k });
            try turbonax_gdn.prewarmGdnInInlineRotM1Fc(dev, cache.raw, n, k);
            return turbonax_gdn.encodeGdnInInlineRotM1Fc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

/// One row of a packed GDN input: the rotation, a barrier, then the gate inputs beside the packed matrix.
pub fn encodeGdnInRotFirst(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.GdnInRotFirstM1Spec,
) !turbonax_gdn.GdnInRotFirstM1Result {
    const n: u32 = @intCast(spec.w_q.shape[0]);
    const k: u32 = @intCast(spec.w_s.shape[0] * 256);
    // This entry has only the prepared form.
    if (!cache.is_prewarmed) try turbonax_gdn.prewarmGdnInRotFirstM1Fc(dev, cache.raw, spec.format, n, k);
    return turbonax_gdn.encodeGdnInRotFirstM1Fc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization gdn_in_rot_first fmt={s} n={d} k={d}", .{ @tagName(spec.format), n, k });
            try turbonax_gdn.prewarmGdnInRotFirstM1Fc(dev, cache.raw, spec.format, n, k);
            return turbonax_gdn.encodeGdnInRotFirstM1Fc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

/// The GDN step of plain decode with its norm, gate and output rotation, in one launch or in two. turbonax decides.
pub fn encodeGdnDecodeStep(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.StepSplit4Decode2DispSpec,
) !turbonax_gdn.DispatchResult {
    const step = spec.step;
    const rows: u32 = @intCast(step.qkv.shape[step.qkv.ndim - 2]);
    if ((try turbonax_gdn.selectDecodeRoute(rows, spec.epilogue)).route == .step_split4_2disp) {
        return encodeGdnStepSplit4Decode2Disp(dev, cache, enc, spec);
    }
    const one: turbonax_gdn.Decode1DispTl1Spec = .{
        .qkv = step.qkv,
        .a_in = step.a_in,
        .b_in = step.b_in,
        .conv_state = step.conv_state,
        .state_in = step.state_in,
        .conv_w = step.conv_w,
        .a_log = step.a_log,
        .dt_bias = step.dt_bias,
        .q_scale = step.q_scale,
        .k_scale = step.k_scale,
        .z_buf = spec.z_buf,
        .norm_w = spec.norm_w,
        .x_rot = spec.out,
        .conv_out = step.conv_out,
        .state_out = step.state_out,
        .a_off = step.a_off,
        .b_off = step.b_off,
        .z_off = spec.z_off,
        .eps = spec.eps,
    };
    if (!cache.is_prewarmed) return turbonax_gdn.encodeDecode1DispTl1(dev, cache.raw, enc, one);
    return turbonax_gdn.encodeDecode1DispTl1Fc(dev, cache.raw, enc, one) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            const key: turbonax_gdn.Decode1DispTl1FcKey = .{
                .qs_stride = @intCast(step.qkv.shape[step.qkv.ndim - 1]),
                .ab_stride = @intCast(step.a_in.shape[step.a_in.ndim - 1]),
                .a_off = step.a_off,
                .b_off = step.b_off,
                .z_off = spec.z_off,
                .z_stride = @intCast(spec.z_buf.shape[spec.z_buf.ndim - 1]),
                .eps_bits = @bitCast(spec.eps),
            };
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization gdn_decode_1disp_tl1 {any}", .{key});
            _ = try turbonax_gdn.prewarmDecode1DispTl1Fc(dev, cache.raw, key);
            return turbonax_gdn.encodeDecode1DispTl1Fc(dev, cache.raw, enc, one);
        },
        else => return err,
    };
}

pub fn gdnLazyVerifyKey(eps: f32) turbonax_gdn.LazyVerifyPoolRotFcKey {
    return .{ .bucket = .tl4, .eps_bits = @bitCast(eps) };
}

pub fn gdnLazyVerifyQuantKey(eps: f32) turbonax_gdn.LazyVerifyPoolQuantFcKey {
    return .{
        .bucket = .tl4,
        .eps_bits = @bitCast(eps),
        .floor_s_bits = @bitCast(turbonax_gdn.pool_dispatch.DEFAULT_QUANT_SCALE_FLOOR),
    };
}

fn gdnLazyVerifyQuantKeyFromSpec(spec: turbonax_gdn.LazyVerifyPoolQuantSpec) turbonax_gdn.LazyVerifyPoolQuantFcKey {
    const z_stride: u32 = if (spec.z_buf.ndim == 2) @intCast(spec.z_buf.shape[1]) else turbonax_gdn.pool_dispatch.SUPPORTED_ROW_DIM;
    return .{
        .bucket = if (spec.cur_pk.shape[1] <= 4) .tl4 else .tl8,
        .k_dim = @intCast(spec.x_in.shape[1]),
        .qs_stride = @intCast(spec.qkv.shape[1]),
        .z_off = spec.z_off,
        .z_stride = z_stride,
        .eps_bits = @bitCast(spec.eps),
        .floor_s_bits = @bitCast(spec.scale_floor),
    };
}

pub fn encodeGdnLazyVerifyPoolRot(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.LazyVerifyPoolRotSpec,
) !void {
    if (!cache.is_prewarmed) {
        _ = try turbonax_gdn.encodeLazyVerifyPoolRot(dev, cache.raw, enc, spec);
        return;
    }
    _ = turbonax_gdn.encodeLazyVerifyPoolRotFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization gdn_lazy_verify_pool", .{});
            _ = try turbonax_gdn.prewarmLazyVerifyPoolRotFc(dev, cache.raw, gdnLazyVerifyKey(spec.eps));
            _ = try turbonax_gdn.encodeLazyVerifyPoolRotFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeGdnLazyVerifyPoolQuant(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.LazyVerifyPoolQuantSpec,
) !void {
    if (!cache.is_prewarmed) {
        _ = try turbonax_gdn.encodeLazyVerifyPoolQuant(dev, cache.raw, enc, spec);
        return;
    }
    _ = turbonax_gdn.encodeLazyVerifyPoolQuantFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization gdn_lazy_verify_pool_quant", .{});
            _ = try turbonax_gdn.prewarmLazyVerifyPoolQuantFc(dev, cache.raw, gdnLazyVerifyQuantKeyFromSpec(spec));
            _ = try turbonax_gdn.encodeLazyVerifyPoolQuantFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeGdnDecodeReplayPool(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.DecodeReplayPoolSpec,
) !void {
    const before = cache.count();
    _ = try turbonax_gdn.encodeDecodeReplayPool(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "gdn_decode_replay_pool");
}

pub fn encodeGdnDecode1DispPoolRot(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.pool_dispatch.Decode1DispPoolRotSpec,
) !void {
    if (!cache.is_prewarmed) {
        _ = try turbonax_gdn.pool_dispatch.encodeDecode1DispPoolRot(dev, cache.raw, enc, spec);
        return;
    }
    _ = turbonax_gdn.pool_dispatch.encodeDecode1DispPoolRotFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization gdn_decode_1disp_pool_rot", .{});
            const z_stride: u32 = if (spec.z_buf.ndim == 2) @intCast(spec.z_buf.shape[1]) else turbonax_gdn.pool_dispatch.SUPPORTED_ROW_DIM;
            _ = try turbonax_gdn.pool_dispatch.prewarmDecode1DispPoolRotFc(dev, cache.raw, .{
                .qs_stride = @intCast(spec.qkv.shape[1]),
                .ab_stride = @intCast(spec.a_in.shape[1]),
                .a_off = spec.a_off,
                .b_off = spec.b_off,
                .z_off = spec.z_off,
                .z_stride = z_stride,
                .eps_bits = @bitCast(spec.eps),
            });
            _ = try turbonax_gdn.pool_dispatch.encodeDecode1DispPoolRotFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeGdnDecode1DispPoolQuant(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.pool_dispatch.Decode1DispPoolQuantSpec,
) !void {
    if (!cache.is_prewarmed) {
        _ = try turbonax_gdn.pool_dispatch.encodeDecode1DispPoolQuant(dev, cache.raw, enc, spec);
        return;
    }
    _ = turbonax_gdn.pool_dispatch.encodeDecode1DispPoolQuantFc(dev, cache.raw, enc, spec) catch |err| switch (err) {
        error.PipelineNotPrepared => {
            noteLateFc();
            std.log.warn("qwen4[fc]: late specialization gdn_decode_1disp_pool_quant", .{});
            const z_stride: u32 = if (spec.z_buf.ndim == 2) @intCast(spec.z_buf.shape[1]) else turbonax_gdn.pool_dispatch.SUPPORTED_ROW_DIM;
            _ = try turbonax_gdn.pool_dispatch.prewarmDecode1DispPoolQuantFc(dev, cache.raw, .{
                .qs_stride = @intCast(spec.qkv.shape[1]),
                .ab_stride = @intCast(spec.a_in.shape[1]),
                .a_off = spec.a_off,
                .b_off = spec.b_off,
                .z_off = spec.z_off,
                .z_stride = z_stride,
                .eps_bits = @bitCast(spec.eps),
                .floor_s_bits = @bitCast(spec.floor_s),
            });
            _ = try turbonax_gdn.pool_dispatch.encodeDecode1DispPoolQuantFc(dev, cache.raw, enc, spec);
        },
        else => return err,
    };
}

pub fn encodeGdnStepSplit4Decode2Disp(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.StepSplit4Decode2DispSpec,
) !turbonax_gdn.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_gdn.encodeStepSplit4Decode2Disp(dev, cache.raw, enc, spec);
    // Upfront Stage 2 validation before launching Stage 1 (preserves fail-closed atomicity).
    switch (spec.epilogue) {
        .bf16 => {
            const f2: qs.op_contract.Facts(turbonax_gdn.gdn_unified.NormGateUnifiedBf16Arg) = .init(.{
                .y_in = spec.step.y_out.facts(),
                .z_buf = spec.z_buf.facts(),
                .norm_w = spec.norm_w.facts(),
                .y_out = spec.out.facts(),
            });
            _ = try qs.op_contract.validate(&turbonax_gdn.gdn_unified.NORM_GATE_UNIFIED_BF16_CONTRACT, .metal, &f2, .{
                .z_off = spec.z_off,
                .eps = spec.eps,
            });
        },
        .fwht256_rot => {
            const f2: qs.op_contract.Facts(turbonax_gdn.gdn_unified.NormGateUnifiedRotArg) = .init(.{
                .y_in = spec.step.y_out.facts(),
                .z_buf = spec.z_buf.facts(),
                .norm_w = spec.norm_w.facts(),
                .x_rot = spec.out.facts(),
            });
            _ = try qs.op_contract.validate(&turbonax_gdn.gdn_unified.NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &f2, .{
                .z_off = spec.z_off,
                .eps = spec.eps,
            });
        },
    }
    const before1 = cache.count();
    const res1 = try turbonax_gdn.encodeStepSplit4DecodeFc(dev, cache.raw, enc, spec.step);
    checkLateCacheGrowth(cache, before1, "gdn_step_split4_dec");
    enc.memoryBarrierBuffers();
    switch (spec.epilogue) {
        .bf16 => _ = try encodeGdnNormGateUnifiedBf16(dev, cache, enc, .{
            .y_in = spec.step.y_out,
            .z_buf = spec.z_buf,
            .norm_w = spec.norm_w,
            .y_out = spec.out,
            .z_off = spec.z_off,
            .eps = spec.eps,
        }),
        .fwht256_rot => _ = try encodeGdnNormGateUnifiedRot(dev, cache, enc, .{
            .y_in = spec.step.y_out,
            .z_buf = spec.z_buf,
            .norm_w = spec.norm_w,
            .x_rot_out = spec.out,
            .z_off = spec.z_off,
            .eps = spec.eps,
        }),
    }
    return res1;
}

pub fn encodeGdnStepSplit4VerifyLinear2Disp(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.StepSplit4VerifyLinear2DispSpec,
) !turbonax_gdn.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_gdn.encodeStepSplit4VerifyLinear2Disp(dev, cache.raw, enc, spec);
    const f2: qs.op_contract.Facts(turbonax_gdn.gdn_unified.NormGateUnifiedRotArg) = .init(.{
        .y_in = spec.step.y_out.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    _ = try qs.op_contract.validate(&turbonax_gdn.gdn_unified.NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &f2, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const before1 = cache.count();
    const res1 = try turbonax_gdn.encodeStepSplit4VerifyLinear(dev, cache.raw, enc, spec.step);
    checkLateCacheGrowth(cache, before1, "gdn_step_split4_ver_lin");
    enc.memoryBarrierBuffers();
    _ = try encodeGdnNormGateUnifiedRot(dev, cache, enc, .{
        .y_in = spec.step.y_out,
        .z_buf = spec.z_buf,
        .norm_w = spec.norm_w,
        .x_rot_out = spec.x_rot,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    return res1;
}

pub fn encodeGdnStepSplit4VerifyTree2Disp(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_gdn.StepSplit4VerifyTree2DispSpec,
) !turbonax_gdn.DispatchResult {
    if (!cache.is_prewarmed) return turbonax_gdn.encodeStepSplit4VerifyTree2Disp(dev, cache.raw, enc, spec);
    const f2: qs.op_contract.Facts(turbonax_gdn.gdn_unified.NormGateUnifiedRotArg) = .init(.{
        .y_in = spec.step.y_out.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    _ = try qs.op_contract.validate(&turbonax_gdn.gdn_unified.NORM_GATE_UNIFIED_ROT_CONTRACT, .metal, &f2, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    const before1 = cache.count();
    const res1 = try turbonax_gdn.encodeStepSplit4VerifyTree(dev, cache.raw, enc, spec.step);
    checkLateCacheGrowth(cache, before1, "gdn_step_split4_ver_tree");
    enc.memoryBarrierBuffers();
    _ = try encodeGdnNormGateUnifiedRot(dev, cache, enc, .{
        .y_in = spec.step.y_out,
        .z_buf = spec.z_buf,
        .norm_w = spec.norm_w,
        .x_rot_out = spec.x_rot,
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    return res1;
}

pub fn encodeQsaDecodeMergeGate(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.DecodeMergeGateSpec,
) !turbonax_qsa.prep.DispatchResult {
    const before = cache.count();
    const res = try turbonax_qsa.encodeDecodeMergeGate(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "qsa_decode_merge_gate");
    return res;
}

pub fn encodeQsaAttnGateEpilogue(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.AttnGateEpilogueSpec,
) !turbonax_qsa.prep.DispatchResult {
    const before = cache.count();
    const res = try turbonax_qsa.encodeAttnGateEpilogue(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "qsa_attn_gate_epilogue");
    return res;
}

pub fn encodeQsaDenseSdpaUnified(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.DenseSdpaUnifiedSpec,
) !turbonax_qsa.prep.DispatchResult {
    const before = cache.count();
    const res = try turbonax_qsa.encodeDenseSdpaUnified(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "qsa_dense_sdpa_unified");
    return res;
}

pub fn encodeQsaPoolKPrepWithTail(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.PoolKPrepWithTailSpec,
) !turbonax_qsa.prep.DispatchResult {
    const before = cache.count();
    const res = try turbonax_qsa.encodePoolKPrepWithTail(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "qsa_pool_k_prep_with_tail");
    return res;
}

pub fn encodeQsaPoolKPrepWithTailDyn(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.PoolKPrepWithTailDynSpec,
) !turbonax_qsa.prep.DispatchResult {
    const before = cache.count();
    const res = try turbonax_qsa.encodePoolKPrepWithTailDyn(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "qsa_pool_k_prep_with_tail_dyn");
    return res;
}

pub fn encodeQsaAttnPrepJoinedDirectKv(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.AttnPrepJoinedDirectKvSpec,
) !turbonax_qsa.prep.DispatchResult {
    const before = cache.count();
    const res = try turbonax_qsa.encodeAttnPrepJoinedDirectKv(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "qsa_attn_prep_joined_direct_kv");
    return res;
}

pub fn encodeQsaCommitRequests(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.many_requests.CommitRequestsSpec,
) !void {
    const before = cache.count();
    const psos = try turbonax_qsa.many_requests.prewarmCommitRequests(dev, cache.raw);
    try turbonax_qsa.many_requests.encodeCommitRequestsWithPsos(enc, psos, spec);
    checkLateCacheGrowth(cache, before, "qsa_commit_requests");
}

pub fn encodeQsaScoreRequests(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.many_requests.ScoreSelectRequestsSpec,
) !void {
    const before = cache.count();
    const psos = try turbonax_qsa.many_requests.prewarmScoreSelectRequests(dev, cache.raw);
    try turbonax_qsa.many_requests.encodeScoreRequestsWithPso(enc, psos.score, spec);
    checkLateCacheGrowth(cache, before, "qsa_score_requests");
}

pub fn encodeQsaSelectRequests(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.many_requests.ScoreSelectRequestsSpec,
) !void {
    const before = cache.count();
    const psos = try turbonax_qsa.many_requests.prewarmScoreSelectRequests(dev, cache.raw);
    try turbonax_qsa.many_requests.encodeSelectRequestsWithPsos(enc, psos, spec);
    checkLateCacheGrowth(cache, before, "qsa_select_requests");
}

pub fn encodeQsaAttentionRequests(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_qsa.many_requests.AttentionRequestsSpec,
) !void {
    const before = cache.count();
    const pso = try turbonax_qsa.many_requests.prewarmAttentionRequests(dev, cache.raw);
    try turbonax_qsa.many_requests.encodeAttentionRequestsWithPso(enc, pso, spec);
    checkLateCacheGrowth(cache, before, "qsa_attention_requests");
}

pub fn encodeHcL1Unified(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_hc.HcL1UnifiedSpec,
) !turbonax_hc.DispatchResult {
    const before = cache.count();
    const res = try turbonax_hc.encodeHcL1Unified(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hc_l1_unified");
    return res;
}

pub fn encodeHcL2Unified(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_hc.HcL2UnifiedSpec,
) !turbonax_hc.DispatchResult {
    const before = cache.count();
    const res = try turbonax_hc.encodeHcL2Unified(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hc_l2_unified");
    return res;
}

pub fn encodeDenseNarrow(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_dense_int8.DenseNarrowSpec,
) !turbonax_dense_int8.common.DispatchResult {
    const before = cache.count();
    const res = try turbonax_dense_int8.encodeDenseNarrow(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "dense_narrow");
    return res;
}

pub fn encodeDenseFoldChecked(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_dense_int8.DenseFoldSpec,
) !turbonax_dense_int8.common.DispatchResult {
    const before = cache.count();
    const res = try turbonax_dense_int8.encodeDenseFold(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "dense_fold");
    return res;
}

pub fn encodeHcSmallMNormQuant(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_hc.legacy_hc.HcSmallMNormQuantSpec,
) !turbonax_hc.common.DispatchResult {
    const before = cache.count();
    const res = try turbonax_hc.legacy_hc.encodeHcSmallMNormQuant(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hc_smallm_norm_quant");
    return res;
}

pub fn encodeHcSmallMDownSplitKF16(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_hc.legacy_hc.HcSmallMDownSplitKF16Spec,
) !turbonax_hc.common.DispatchResult {
    const before = cache.count();
    const res = try turbonax_hc.legacy_hc.encodeHcSmallMDownSplitKF16(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hc_smallm_down_splitk_f16");
    return res;
}

pub fn encodeHcSmallMSiluQuantRfF16(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_hc.legacy_hc.HcSmallMSiluQuantRfF16Spec,
) !turbonax_hc.common.DispatchResult {
    const before = cache.count();
    const res = try turbonax_hc.legacy_hc.encodeHcSmallMSiluQuantRfF16(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hc_smallm_silu_quant_rf_f16");
    return res;
}

pub fn encodeHcUpMixPrefillFromH(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_hc.up_mix_prefill.HcUpMixPrefillFromHSpec,
) !turbonax_hc.common.DispatchResult {
    const before = cache.count();
    const res = try turbonax_hc.encodeHcUpMixPrefillFromH(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hc_up_mix_prefill_from_h");
    return res;
}

pub fn encodeMoeRouteParFastInv(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.prefill_route_sort.RouteParFastInvSpec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.prefill_route_sort.encodeMoeRouteParFastInv(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "moe_route_par_fast_inv");
    return res;
}

pub fn encodeMoeRouteParPass1(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.prefill_route_sort.RouteParPass1Spec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.prefill_route_sort.encodeMoeRouteParPass1(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "moe_route_par_pass1");
    return res;
}

pub fn encodeMoeRouteParPass2Inv(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.prefill_route_sort.RouteParPass2InvSpec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.prefill_route_sort.encodeMoeRouteParPass2Inv(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "moe_route_par_pass2_inv");
    return res;
}

pub fn encodeMoeDenseStage1SwigluQuantB256Checked(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.moe_dense_stage1.DenseStage1Spec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.encodeMoeDenseStage1SwigluQuantB256(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "moe_dense_stage1_swiglu_quant_b256");
    return res;
}

pub fn encodeHint4v2MoeRegdirectS1(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.legacy_moe.Hint4v2MoeRegdirectS1Spec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.encodeHint4v2MoeRegdirectS1(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hint4v2_moe_regdirect_s1");
    return res;
}

pub fn encodeHint4v2MoeRegdirectS2(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.legacy_moe.Hint4v2MoeRegdirectS2Spec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.encodeHint4v2MoeRegdirectS2(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hint4v2_moe_regdirect_s2");
    return res;
}

pub fn encodeHintV2MoeRegdirectS1(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.legacy_moe.HintV2MoeRegdirectS1Spec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.encodeHintV2MoeRegdirectS1(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hintv2_moe_regdirect_s1");
    return res;
}

pub fn encodeHintV2MoeRegdirectS2(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.legacy_moe.HintV2MoeRegdirectS2Spec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.encodeHintV2MoeRegdirectS2(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "hintv2_moe_regdirect_s2");
    return res;
}

pub fn encodeSumTopkSharedInvChecked(
    dev: qs.Device,
    cache: FcCache,
    enc: *qs.Encoder,
    spec: turbonax_nax_int8.sum_topk_shared.SumTopkInvSpec,
) !turbonax_nax_int8.dispatch.DispatchResult {
    const before = cache.count();
    const res = try turbonax_nax_int8.sum_topk_shared.encodeSumTopkSharedInv(dev, cache.raw, enc, spec);
    checkLateCacheGrowth(cache, before, "sum_topk_shared_inv");
    return res;
}
