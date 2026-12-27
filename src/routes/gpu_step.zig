// SPDX-License-Identifier: Apache-2.0
//! Single-CommandBuffer (`cmd_bufs == 1`, zero `syncAll`/`commitAndWait` drains) live Metal 4.0
//! KGDAG execution drivers for BOTH `routes/hint8` (INT8 NAX + HINT4L MoE + DET_I32=2 + DFlash2)
//! and `routes/oq4e` (BF16 affine + `Q4G64RowInvariantGemvCore` + `sigtab[65536]` + MTP).
//!
//! Zero MLX, zero vendoring: dispatches directly into `davidtai/turbonax` and `qwen4_model`
//! KGDAG kernels on ONE active `qs.Encoder` and verifies fail-closed `CallTelemetry` floors.

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_hc = @import("turbonax_hc");
const qwen4_model = @import("qwen4_model");

const config = @import("../config.zig");
const route = @import("../route.zig");
const forward_plan = @import("forward_plan.zig");
const telemetry_mod = @import("../shared/call_telemetry.zig");

pub const monotonicNowNs = @import("../shared/clock.zig").monotonicNowNs;

pub fn elapsedMs(start_ns: u64, end_ns: u64) f64 {
    return @as(f64, @floatFromInt(end_ns -| start_ns)) / 1_000_000.0;
}

pub const StepReceipt = struct {
    active_route: route.ActiveRoute,
    command_buffers: u32,
    host_sync_drains: u32,
    gpu_elapsed_ms: f64,
    encode_elapsed_ms: f64 = 0.0,
    wall_elapsed_ms: f64 = 0.0,
    total_kernel_calls: u64,
    max_inflight: u32 = 0,
    cap_waits: u32 = 0,
};

/// Single owner for a step's Metal `CommandBuffer` sequence, active `Encoder`, and optional scratch
/// `Arena`. Supports zero-drain multi-CB async commit pipelining (`flushAsync`) on decode steps so
/// the GPU executes early layers while the CPU encodes remaining layers, while guaranteeing that
/// ANY error path between `begin` and `commitAndWait` drains any already-committed CBs before
/// resetting `scratch` so GPU work can never race against a reset or leave the executor `Busy`.
pub const StepScope = struct {
    pub const MAX_PENDING_CBS: usize = 32;

    cb: qs.CommandBuffer,
    enc: qs.Encoder,
    enc_open: bool = true,
    scratch: ?*qs.Arena = null,
    pending_cbs: [MAX_PENDING_CBS]qs.CommandBuffer = undefined,
    pending_count: usize = 0,
    total_cbs: u32 = 1,
    /// When true (only on steps that will emit `qwen4[step_timing]`), `flushAsync` samples
    /// `ctx.holdContext().inflightHandlers()` to record peak in-flight handler depth and
    /// `MAX_INFLIGHT_CBS` capacity waits. Defaults to `false` for zero hot-path overhead.
    track_inflight: bool = false,
    max_inflight: u32 = 0,
    cap_waits: u32 = 0,
    /// Optional verify flush-interval override (null = default `shouldFlushLayerAsync`,
    /// 0 = disable verify flush, >0 = flush at L0 and every N layers) for controlled
    /// stride measurement without production env vars.
    verify_flush_stride: ?u32 = null,

    pub fn begin(ctx: *qs.Context, scratch: ?*qs.Arena) qs.Error!StepScope {
        var cb = try ctx.beginCommandBuffer(true);
        errdefer cb.release();
        const enc = try cb.beginComputeConcurrent();
        return .{ .cb = cb, .enc = enc, .enc_open = true, .scratch = scratch, .pending_count = 0, .total_cbs = 1 };
    }

    /// Ends the active compute encoder, commits the current command buffer asynchronously to the
    /// Metal FIFO queue (zero CPU wait), and opens a fresh command buffer + concurrent encoder.
    pub fn flushAsync(self: *StepScope, ctx: *qs.Context) qs.Error!void {
        if (self.pending_count >= MAX_PENDING_CBS) return;
        if (self.enc_open) {
            self.enc.end();
            self.enc_open = false;
        }
        const pre_inflight: u32 = if (self.track_inflight) ctx.holdContext().inflightHandlers() else 0;
        try self.cb.commitAsync();
        if (self.track_inflight) {
            const post_inflight = ctx.holdContext().inflightHandlers();
            const depth = @max(pre_inflight + 1, post_inflight);
            if (depth > self.max_inflight) self.max_inflight = depth;
            if (pre_inflight >= qs.HoldContext.MAX_INFLIGHT_CBS) self.cap_waits += 1;
        }
        self.pending_cbs[self.pending_count] = self.cb;
        self.pending_count += 1;
        self.cb.raw = null;

        var next_cb = try ctx.beginCommandBuffer(true);
        errdefer next_cb.release();
        const next_enc = try next_cb.beginComputeConcurrent();
        self.cb = next_cb;
        self.enc = next_enc;
        self.enc_open = true;
        self.total_cbs += 1;
    }

    /// Opens a fresh command buffer + concurrent encoder after `commitAndWait()` while preserving
    /// `scratch` and accumulating `total_cbs`.
    pub fn reopen(self: *StepScope, ctx: *qs.Context) qs.Error!void {
        var next_cb = try ctx.beginCommandBuffer(true);
        errdefer next_cb.release();
        const next_enc = try next_cb.beginComputeConcurrent();
        self.cb = next_cb;
        self.enc = next_enc;
        self.enc_open = true;
        self.total_cbs += 1;
    }

    /// Commits the current command buffer (and any pending async CBs), waits for GPU completion,
    /// and reopens a fresh command buffer + concurrent encoder while preserving `scratch` and
    /// accumulating `total_cbs`.
    pub fn commitAndReopen(self: *StepScope, ctx: *qs.Context) qs.Error!qs.GpuTiming {
        const tm = try self.commitAndWait();
        try self.reopen(ctx);
        return tm;
    }

    pub fn abort(self: *StepScope) void {
        if (self.enc_open) {
            self.enc.end();
            self.enc_open = false;
        }
        self.cb.release();
        if (self.pending_count > 0) {
            _ = self.pending_cbs[self.pending_count - 1].wait() catch {};
            for (self.pending_cbs[0 .. self.pending_count - 1]) |*pcb| {
                pcb.release();
            }
            self.pending_count = 0;
        }
        if (self.scratch) |sc| sc.reset() catch {};
    }

    pub fn commitAndWait(self: *StepScope) qs.Error!qs.GpuTiming {
        if (self.enc_open) {
            self.enc.end();
            self.enc_open = false;
        }
        var final_tm = try self.cb.commitAndWait();
        var first_err: ?qs.Error = null;
        for (self.pending_cbs[0..self.pending_count], 0..) |*pcb, idx| {
            if (pcb.wait()) |ptm| {
                if (idx == 0 and ptm.start_s > 0.0 and (final_tm.start_s == 0.0 or ptm.start_s < final_tm.start_s)) {
                    final_tm.start_s = ptm.start_s;
                }
            } else |err| {
                if (first_err == null) first_err = err;
            }
        }
        self.pending_count = 0;
        if (first_err) |e| return e;
        return final_tm;
    }

    /// Ends the active compute encoder and submits the final command buffer asynchronously
    /// so the host can overlap next-chunk PLE disk reads while the GPU executes this step.
    /// Must be followed by `waitSubmitted()` (or `abort()` on error).
    pub fn commitAsyncFinal(self: *StepScope) qs.Error!void {
        if (self.enc_open) {
            self.enc.end();
            self.enc_open = false;
        }
        try self.cb.commitAsync();
        if (self.pending_count < MAX_PENDING_CBS) {
            self.pending_cbs[self.pending_count] = self.cb;
            self.pending_count += 1;
            self.cb.raw = null;
        }
    }

    /// Waits for all command buffers submitted via `flushAsync` / `commitAsyncFinal`.
    pub fn waitSubmitted(self: *StepScope) qs.Error!qs.GpuTiming {
        var merged_tm: qs.GpuTiming = .{};
        var first_err: ?qs.Error = null;
        for (self.pending_cbs[0..self.pending_count], 0..) |*pcb, idx| {
            if (pcb.wait()) |ptm| {
                if (idx == 0 and ptm.start_s > 0.0) {
                    merged_tm.start_s = ptm.start_s;
                }
                if (ptm.end_s > merged_tm.end_s) {
                    merged_tm.end_s = ptm.end_s;
                }
            } else |err| {
                if (first_err == null) first_err = err;
            }
        }
        self.pending_count = 0;
        if (self.cb.raw != null) {
            if (self.cb.wait()) |ftm| {
                if (merged_tm.start_s == 0.0 and ftm.start_s > 0.0) merged_tm.start_s = ftm.start_s;
                if (ftm.end_s > merged_tm.end_s) merged_tm.end_s = ftm.end_s;
            } else |err| {
                if (first_err == null) first_err = err;
            }
        }
        if (first_err) |e| return e;
        return merged_tm;
    }
};

pub const PleStepBinding = struct {
    table: ?qs.Tensor = null,
    toks: qs.Tensor,
    params_i64: qs.Tensor,
    out: qs.Tensor,
    total_tokens: u32,
    n_heads: u32,
    dim: u32,
    ngram_sz: u32,
    format: qwen4_model.dispatch.PleRowFormat,
    /// When `true`, `out` was already populated on host by `PleDiskTable` (`.cached` mode),
    /// so `encodeForwardStepIntoEncoder` skips the GPU `ple_gather` dispatch while still
    /// recording telemetry and feeding `out` directly into downstream PLE layers.
    pregathered_host: bool = false,
};

pub const HcMixStepBinding = struct {
    h_in: qs.Tensor,
    branch_out: qs.Tensor,
    inj_w: qs.Tensor,
    mix_w: qs.Tensor,
    norm_w: qs.Tensor,
    h_next: qs.Tensor,
    mixed_out: qs.Tensor,
    eps: f32,
};

pub const MoeStage2DetMode = union(enum) {
    /// `DET_I32=2`: HINT4L direct prefill (`17 <= M < 512`) & decode fallback.
    det_i32_2: struct {
        y_hi: qs.Tensor,
        y_ovf: qs.Tensor,
        y_row_ovf: qs.Tensor,
    },
    /// `DET_I32=5`: served INT8 prefill (`M >= 512`) compact overflow log -> `MODE 46`
    /// 524,288-slot hash table + 4,096-word bloom filter -> shared-gate BF16 finalize.
    det_i32_5: struct {
        ovf_idx: qs.Tensor,
        ovf_val: qs.Tensor,
        ovf_cnt: qs.Tensor,
        ht_key: qs.Tensor,
        ht_val: qs.Tensor,
        ovf_bloom: qs.Tensor,
        ht_stat: qs.Tensor,
    },
};

pub const RouterStepBinding = struct {
    x_in: qs.Tensor,
    w_r: qs.Tensor,
    w_sg: qs.Tensor,
    logits: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    sg_logit: qs.Tensor,
    topk: u32,
};

fn encodeRouterStep(ctx: *qs.Context, enc: *qs.Encoder, r: RouterStepBinding) !void {
    try qs_ops.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, enc, r.x_in, r.w_r, r.logits, .mlx);
    const w_sg_2d = try qs.Tensor.initContiguous(
        r.w_sg.mtlBuf(),
        r.w_sg.byteOffset(),
        r.w_sg.hostPtr(),
        &.{ 1, r.x_in.shape[1] },
        .bfloat16,
    );
    const sg_2d = try qs.Tensor.initContiguous(
        r.sg_logit.mtlBuf(),
        r.sg_logit.byteOffset(),
        r.sg_logit.hostPtr(),
        &.{ r.x_in.shape[0], 1 },
        .bfloat16,
    );
    try qs_ops.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, enc, r.x_in, w_sg_2d, sg_2d, .mlx);
    enc.memoryBarrierBuffers();
    _ = try qwen4_model.dispatch.encodeMoeRouterTopkMlx(ctx.dev, &ctx.pipelines, enc, .{
        .logits = r.logits,
        .inds = r.inds,
        .scores = r.scores,
        .topk = r.topk,
    });
}

pub const Hint8LayerExecution = struct {
    is_full_attn: bool,
    pre_attn_hc: HcMixStepBinding,
    // Attention or GDN
    gdn: ?turbonax_gdn.GdnChunkSpec = null,
    qsa_q_idx: ?qs.Tensor = null,
    qsa_k_pool: ?qs.Tensor = null,
    qsa_scores: ?qs.Tensor = null,
    qsa_ids: ?qs.Tensor = null,
    qsa_blk_size: u32 = 4,
    qsa_q_offset: u32 = 0,
    // Pre-MLP HC
    pre_mlp_hc: HcMixStepBinding,
    // General BF16 router + stock MLX top-K softmax
    router: RouterStepBinding,
    // MoE Stage-1 (grouped BF16) + Stage-2 (`DET_I32=2` or served `DET_I32=5` + shared-gate finalize)
    moe_routing: turbonax_nax_int8.generic_dispatch.MoeRoutingSpec,
    moe_act: turbonax_nax_int8.generic_dispatch.Int8ActSpec,
    moe_w1: turbonax_nax_int8.generic_dispatch.WeightSpec,
    moe_y1: qs.Tensor,
    moe_w2: turbonax_nax_int8.generic_dispatch.WeightSpec,
    moe_y2_acc: qs.Tensor,
    moe_det_mode: MoeStage2DetMode,
    moe_route_weights: qs.Tensor,
    moe_shared_out: qs.Tensor,
    moe_y2_final: qs.Tensor,
    moe_max_m_tiles: u32,
};

pub const Hint8LmHeadBinding = struct {
    x_rot: qs.Tensor,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    logits_out: qs.Tensor,
};

/// Encodes an entire Qwen4 HINT8 forward step into ONE active `qs.Encoder` (0 mid-step drains!),
/// updates `telemetry` on every real KGDAG dispatch, and verifies the fail-closed call floor.
pub fn executeHint8SingleCmdBufStep(
    ctx: *qs.Context,
    cfg: config.Config,
    regime: forward_plan.ExecRegime,
    tokens_in_step: u32,
    ple: ?PleStepBinding,
    layers: []const Hint8LayerExecution,
    lm_head: ?Hint8LmHeadBinding,
    telemetry: *telemetry_mod.CallTelemetry,
) !StepReceipt {
    const plan = try forward_plan.planStep(cfg, .hint8, regime, tokens_in_step, lm_head != null);
    std.debug.assert(plan.command_buffers == 1 and plan.host_sync_drains == 0);

    var step = try StepScope.begin(ctx, null);
    errdefer step.abort();
    const enc = &step.enc;

    if (ple) |p| {
        if (!p.pregathered_host) {
            _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, enc, .{
                .table = p.table.?,
                .toks = p.toks,
                .params_i64 = p.params_i64,
                .out = p.out,
            }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .format = p.format });
        }
        telemetry.record(.ple_gather);
        enc.memoryBarrierBuffers();
    }

    for (layers) |layer| {
        // 1. Pre-attention Hyper-Connection mix + RMSNorm
        _ = try turbonax_hc.encodeHcMix(ctx.dev, &ctx.pipelines, enc, .{
            .h_in = layer.pre_attn_hc.h_in,
            .branch_out = layer.pre_attn_hc.branch_out,
            .inj_w = layer.pre_attn_hc.inj_w,
            .mix_w = layer.pre_attn_hc.mix_w,
            .norm_w = layer.pre_attn_hc.norm_w,
            .h_next = layer.pre_attn_hc.h_next,
            .mixed_out = layer.pre_attn_hc.mixed_out,
            .eps = layer.pre_attn_hc.eps,
        });
        telemetry.record(.hc_mix);
        enc.memoryBarrierBuffers();

        // 2. Attention (QSA) or GDN linear recurrence
        if (layer.is_full_attn) {
            _ = try turbonax_qsa.bf16.encodeQsaScore(
                ctx.dev,
                &ctx.pipelines,
                enc,
                .{ .q_idx = layer.qsa_q_idx.?, .k_pool = layer.qsa_k_pool.?, .scores = layer.qsa_scores.? },
                .{ .blk_size = layer.qsa_blk_size, .q_offset = layer.qsa_q_offset, .is_causal = true },
            );
            enc.memoryBarrierBuffers();
            _ = try turbonax_qsa.bf16.encodeQsaSelectTopK(
                ctx.dev,
                &ctx.pipelines,
                enc,
                .{ .scores = layer.qsa_scores.?, .ids = layer.qsa_ids.? },
                .{ .q_offset = @intCast(layer.qsa_q_offset), .ratio = layer.qsa_blk_size },
            );
            telemetry.record(.qsa_attn);
            telemetry.record(.kv_append);
            enc.memoryBarrierBuffers();
        } else {
            _ = try turbonax_gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, enc, layer.gdn.?);
            telemetry.record(.gdn_step);
            enc.memoryBarrierBuffers();
        }

        // 3. Pre-MLP Hyper-Connection mix + RMSNorm
        _ = try turbonax_hc.encodeHcMix(ctx.dev, &ctx.pipelines, enc, .{
            .h_in = layer.pre_mlp_hc.h_in,
            .branch_out = layer.pre_mlp_hc.branch_out,
            .inj_w = layer.pre_mlp_hc.inj_w,
            .mix_w = layer.pre_mlp_hc.mix_w,
            .norm_w = layer.pre_mlp_hc.norm_w,
            .h_next = layer.pre_mlp_hc.h_next,
            .mixed_out = layer.pre_mlp_hc.mixed_out,
            .eps = layer.pre_mlp_hc.eps,
        });
        telemetry.record(.hc_mix);
        enc.memoryBarrierBuffers();

        // 4. General BF16 MoE Router (BF16 GEMM + stock MLX top-K softmax)
        try encodeRouterStep(ctx, enc, layer.router);
        telemetry.record(.moe_router);
        enc.memoryBarrierBuffers();

        // 5. MoE Stage-1 (grouped BF16) + Stage-2 (unbounded DET_I32=2 scatter -> shared-gate BF16 finalize)
        _ = try turbonax_nax_int8.generic_dispatch.encodeMoe(
            ctx.dev,
            &ctx.pipelines,
            enc,
            layer.moe_routing,
            layer.moe_act,
            layer.moe_w1,
            .grouped_bf16,
            layer.moe_y1,
            layer.moe_max_m_tiles,
        );
        telemetry.record(.moe_stage1);
        enc.memoryBarrierBuffers();

        switch (layer.moe_det_mode) {
            .det_i32_2 => |d2| {
                _ = try turbonax_nax_int8.generic_dispatch.encodeMoe(
                    ctx.dev,
                    &ctx.pipelines,
                    enc,
                    layer.moe_routing,
                    layer.moe_act,
                    layer.moe_w2,
                    .{ .det_i32_scatter = .{
                        .scatter_indices = layer.moe_routing.token_indices,
                        .route_weights = layer.moe_route_weights,
                        .y_hi = d2.y_hi,
                        .y_ovf = d2.y_ovf,
                        .y_row_ovf = d2.y_row_ovf,
                    } },
                    layer.moe_y2_acc,
                    layer.moe_max_m_tiles,
                );
                enc.memoryBarrierBuffers();

                _ = try turbonax_nax_int8.moe_det_i32.encodeDetI32FinalizeShared(ctx.dev, &ctx.pipelines, enc, .{
                    .y_acc = layer.moe_y2_acc,
                    .y_hi = d2.y_hi,
                    .y_ovf = d2.y_ovf,
                    .y_row_ovf = d2.y_row_ovf,
                    .shared = layer.moe_shared_out,
                    .gate = layer.router.sg_logit,
                    .y_out = layer.moe_y2_final,
                });
            },
            .det_i32_5 => |d5| {
                _ = try turbonax_nax_int8.generic_dispatch.encodeMoe(
                    ctx.dev,
                    &ctx.pipelines,
                    enc,
                    layer.moe_routing,
                    layer.moe_act,
                    layer.moe_w2,
                    .{ .det5_scatter = .{
                        .scatter_indices = layer.moe_routing.token_indices,
                        .route_weights = layer.moe_route_weights,
                        .ovf_idx = d5.ovf_idx,
                        .ovf_val = d5.ovf_val,
                        .ovf_cnt = d5.ovf_cnt,
                    } },
                    layer.moe_y2_acc,
                    layer.moe_max_m_tiles,
                );
                enc.memoryBarrierBuffers();

                _ = try turbonax_nax_int8.moe_det_i32.encodeDet5HashBuild(ctx.dev, &ctx.pipelines, enc, .{
                    .ovf_idx = d5.ovf_idx,
                    .ovf_val = d5.ovf_val,
                    .ovf_cnt = d5.ovf_cnt,
                    .ht_key = d5.ht_key,
                    .ht_val = d5.ht_val,
                    .ovf_bloom = d5.ovf_bloom,
                    .ht_stat = d5.ht_stat,
                });
                enc.memoryBarrierBuffers();

                _ = try turbonax_nax_int8.moe_det_i32.encodeDet5FinalizeShared(ctx.dev, &ctx.pipelines, enc, .{
                    .y_acc = layer.moe_y2_acc,
                    .ht_key = d5.ht_key,
                    .ht_val = d5.ht_val,
                    .ovf_bloom = d5.ovf_bloom,
                    .ht_stat = d5.ht_stat,
                    .shared = layer.moe_shared_out,
                    .gate = layer.router.sg_logit,
                    .y_out = layer.moe_y2_final,
                });
            },
        }
        telemetry.record(.moe_stage2);
        enc.memoryBarrierBuffers();
    }

    if (lm_head) |lm| {
        _ = try turbonax_nax_int8.generic_dispatch.encodeGemv(
            ctx.dev,
            &ctx.pipelines,
            enc,
            lm.x_rot,
            .{ .i8_b256f = .{ .w_q = lm.w_q, .w_s = lm.w_s } },
            .none,
            lm.logits_out,
        );
        telemetry.record(.lm_head);
    }

    const tm = try step.commitAndWait();

    try plan.expected_calls.verify(telemetry);
    return .{
        .active_route = .hint8,
        .command_buffers = 1,
        .host_sync_drains = 0,
        .gpu_elapsed_ms = tm.elapsedMs(),
        .total_kernel_calls = telemetry.total(),
    };
}

pub const Oq4eLayerExecution = struct {
    is_full_attn: bool,
    pre_attn_hc: HcMixStepBinding,
    // Row-invariant Q4-G64 projection (`M <= 16` decode/verify)
    q4_proj: turbonax_nax_bf16.q4_row_inv.Q4RowInvSpec,
    // Attention or GDN + exact sigtab[65536] BF16 gate
    gdn: ?turbonax_gdn.GdnChunkSpec = null,
    qsa_q_idx: ?qs.Tensor = null,
    qsa_k_pool: ?qs.Tensor = null,
    qsa_scores: ?qs.Tensor = null,
    qsa_ids: ?qs.Tensor = null,
    qsa_blk_size: u32 = 4,
    qsa_q_offset: u32 = 0,
    sigtab_gate: turbonax_nax_bf16.sigtab_gates.SigmoidGateMulSpec,
    // Pre-MLP HC
    pre_mlp_hc: HcMixStepBinding,
    // General BF16 Router + BF16/Affine MoE Stage-1 -> sigtab_swiglu -> Stage-2
    router: RouterStepBinding,
    swiglu: turbonax_nax_bf16.sigtab_gates.SwigluSpec,
    moe_x: qs.Tensor,
    moe_w1: qs.Tensor,
    moe_y1: qs.Tensor,
    moe_w2: qs.Tensor,
    moe_y2: qs.Tensor,
};

pub const Oq4eLmHeadBinding = struct {
    q4_lm: turbonax_nax_bf16.q4_row_inv.Q4RowInvSpec,
};

/// Encodes an entire Qwen4 oq4e (BF16 affine + `Q4G64RowInvariantGemvCore` + `sigtab[65536]`)
/// forward step into ONE active `qs.Encoder` (0 mid-step drains!) and verifies fail-closed
/// `CallTelemetry` floors.
pub fn executeOq4eSingleCmdBufStep(
    ctx: *qs.Context,
    cfg: config.Config,
    regime: forward_plan.ExecRegime,
    tokens_in_step: u32,
    ple: ?PleStepBinding,
    layers: []const Oq4eLayerExecution,
    lm_head: ?Oq4eLmHeadBinding,
    telemetry: *telemetry_mod.CallTelemetry,
) !StepReceipt {
    const plan = try forward_plan.planStep(cfg, .oq4e, regime, tokens_in_step, lm_head != null);
    std.debug.assert(plan.command_buffers == 1 and plan.host_sync_drains == 0);

    var step = try StepScope.begin(ctx, null);
    errdefer step.abort();
    const enc = &step.enc;

    if (ple) |p| {
        if (!p.pregathered_host) {
            _ = try qwen4_model.dispatch.encodePleGatherHost(ctx.dev, &ctx.pipelines, enc, .{
                .table = p.table.?,
                .toks = p.toks,
                .params_i64 = p.params_i64,
                .out = p.out,
            }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .dim = p.dim, .ngram_sz = p.ngram_sz, .format = p.format });
        }
        telemetry.record(.ple_gather);
        enc.memoryBarrierBuffers();
    }

    for (layers) |layer| {
        // 1. Pre-attention Hyper-Connection mix + RMSNorm
        _ = try turbonax_hc.encodeHcMix(ctx.dev, &ctx.pipelines, enc, .{
            .h_in = layer.pre_attn_hc.h_in,
            .branch_out = layer.pre_attn_hc.branch_out,
            .inj_w = layer.pre_attn_hc.inj_w,
            .mix_w = layer.pre_attn_hc.mix_w,
            .norm_w = layer.pre_attn_hc.norm_w,
            .h_next = layer.pre_attn_hc.h_next,
            .mixed_out = layer.pre_attn_hc.mixed_out,
            .eps = layer.pre_attn_hc.eps,
        });
        telemetry.record(.hc_mix);
        enc.memoryBarrierBuffers();

        // 2. Row-invariant Q4-G64 GEMV (`M <= 16`)
        _ = try turbonax_nax_bf16.q4_row_inv.encode(ctx.dev, &ctx.pipelines, enc, layer.q4_proj);
        telemetry.record(.q4_row_inv);
        enc.memoryBarrierBuffers();

        // 3. Attention (QSA) or GDN + exact `sigtab[65536]` BF16 sigmoid gate-mul
        if (layer.is_full_attn) {
            _ = try turbonax_qsa.bf16.encodeQsaScore(
                ctx.dev,
                &ctx.pipelines,
                enc,
                .{ .q_idx = layer.qsa_q_idx.?, .k_pool = layer.qsa_k_pool.?, .scores = layer.qsa_scores.? },
                .{ .blk_size = layer.qsa_blk_size, .q_offset = layer.qsa_q_offset, .is_causal = true },
            );
            enc.memoryBarrierBuffers();
            _ = try turbonax_qsa.bf16.encodeQsaSelectTopK(
                ctx.dev,
                &ctx.pipelines,
                enc,
                .{ .scores = layer.qsa_scores.?, .ids = layer.qsa_ids.? },
                .{ .q_offset = @intCast(layer.qsa_q_offset), .ratio = layer.qsa_blk_size },
            );
            telemetry.record(.qsa_attn);
            telemetry.record(.kv_append);
            enc.memoryBarrierBuffers();
        } else {
            _ = try turbonax_gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, enc, layer.gdn.?);
            telemetry.record(.gdn_step);
            enc.memoryBarrierBuffers();
        }

        _ = try turbonax_nax_bf16.sigtab_gates.encodeSigmoidGateMul(ctx.dev, &ctx.pipelines, enc, layer.sigtab_gate);
        telemetry.record(.sigtab_gate);
        enc.memoryBarrierBuffers();

        // 4. Pre-MLP HC mix + RMSNorm
        _ = try turbonax_hc.encodeHcMix(ctx.dev, &ctx.pipelines, enc, .{
            .h_in = layer.pre_mlp_hc.h_in,
            .branch_out = layer.pre_mlp_hc.branch_out,
            .inj_w = layer.pre_mlp_hc.inj_w,
            .mix_w = layer.pre_mlp_hc.mix_w,
            .norm_w = layer.pre_mlp_hc.norm_w,
            .h_next = layer.pre_mlp_hc.h_next,
            .mixed_out = layer.pre_mlp_hc.mixed_out,
            .eps = layer.pre_mlp_hc.eps,
        });
        telemetry.record(.hc_mix);
        enc.memoryBarrierBuffers();

        // 5. BF16 Router + BF16 Stage-1 + exact `sigtab[65536]` SwiGLU + Stage-2
        try encodeRouterStep(ctx, enc, layer.router);
        telemetry.record(.moe_router);
        enc.memoryBarrierBuffers();

        _ = try turbonax_nax_bf16.dispatch.encode(
            ctx.dev,
            &ctx.pipelines,
            enc,
            layer.moe_x,
            .{ .dense_bf16_nt = .{ .weight = layer.moe_w1 } },
            .none,
            layer.moe_y1,
        );
        telemetry.record(.moe_stage1);
        enc.memoryBarrierBuffers();

        _ = try turbonax_nax_bf16.sigtab_gates.encodeSwiglu(ctx.dev, &ctx.pipelines, enc, layer.swiglu);
        enc.memoryBarrierBuffers();

        _ = try turbonax_nax_bf16.dispatch.encode(
            ctx.dev,
            &ctx.pipelines,
            enc,
            layer.swiglu.y_out,
            .{ .dense_bf16_nt = .{ .weight = layer.moe_w2 } },
            .none,
            layer.moe_y2,
        );
        telemetry.record(.moe_stage2);
        enc.memoryBarrierBuffers();
    }

    if (lm_head) |lm| {
        _ = try turbonax_nax_bf16.q4_row_inv.encode(ctx.dev, &ctx.pipelines, enc, lm.q4_lm);
        telemetry.record(.lm_head);
    }

    const tm = try step.commitAndWait();

    try plan.expected_calls.verify(telemetry);
    return .{
        .active_route = .oq4e,
        .command_buffers = 1,
        .host_sync_drains = 0,
        .gpu_elapsed_ms = tm.elapsedMs(),
        .total_kernel_calls = telemetry.total(),
    };
}

test "gpu_step: StepScope.commitAndReopen preserves scratch and accumulates total_cbs (#68 item 5)" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const Mock = struct {
        var dev_tok: u8 = 1;
        var stream_tok: u8 = 2;
        var cmd_tok: u8 = 3;
        var enc_tok: u8 = 4;
        var buf_tok: u8 = 5;
        var backing: [16384]u8 align(64) = @splat(0);

        fn deviceInitDefault(_: qs.backend.BackendConfig, out_info: *qs.DeviceInfo) qs.Error!*anyopaque {
            out_info.* = .{};
            return @ptrCast(&dev_tok);
        }
        fn noop1(_: *anyopaque) void {}
        fn noop2(_: *anyopaque, _: *anyopaque) void {}
        fn archName(_: *anyopaque, _: []u8) []const u8 {
            return "mock";
        }
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&stream_tok);
        }
        fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            if (len > backing.len) return qs.Error.BufferAllocFailed;
            return .{ .raw = @ptrCast(&buf_tok), .host_ptr = @ptrCast(&backing), .len = len, .domain = domain };
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, ptr: *anyopaque, _: usize) qs.Error!*anyopaque {
            return ptr;
        }
        fn bufferRetain(buf: *anyopaque) ?*anyopaque {
            return buf;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernelCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn kernelCompileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn eventCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&dev_tok);
        }
        fn eventValue(_: *anyopaque) u64 {
            return 0;
        }
        fn eventSignalCpu(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrCast(&cmd_tok);
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&enc_tok);
        }
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBuffers(_: *anyopaque, _: [*]const *anyopaque, _: [*]const usize, _: u32, _: u32) qs.Error!void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
        fn encLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn cmdAddCompletedHandler(_: *anyopaque, fn_ptr: qs.backend.CmdCompletedFn, ctx_ptr: ?*anyopaque) qs.Error!void {
            fn_ptr(ctx_ptr, 0);
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {}
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            return .{};
        }
        fn lastError() []const u8 {
            return "gpu_step mock";
        }
    };

    var vt: qs.backend.VTable = undefined;
    vt.kind = .metal;
    vt.deviceInitDefault = Mock.deviceInitDefault;
    vt.deviceRelease = Mock.noop1;
    vt.deviceArchName = Mock.archName;
    vt.streamCreate = Mock.streamCreate;
    vt.streamRelease = Mock.noop1;
    vt.residencyAdd = null;
    vt.residencyRemove = null;
    vt.residencyCommit = null;
    vt.bufferAlloc = Mock.bufferAlloc;
    vt.bufferWrapHostNoCopy = Mock.bufferWrapHostNoCopy;
    vt.bufferRetain = Mock.bufferRetain;
    vt.bufferRelease = Mock.noop1;
    vt.copyH2D = Mock.copyH2D;
    vt.copyD2H = Mock.copyD2H;
    vt.kernelCompile = Mock.kernelCompile;
    vt.kernelCompileFc = Mock.kernelCompileFc;
    if (@hasField(qs.backend.VTable, "kernelRegisterPrecompiled")) vt.kernelRegisterPrecompiled = null;
    if (@hasField(qs.backend.VTable, "kernelRuntimeCompileEntry")) vt.kernelRuntimeCompileEntry = null;
    vt.kernelRelease = Mock.noop1;
    vt.eventCreate = Mock.eventCreate;
    vt.eventRelease = Mock.noop1;
    vt.eventValue = Mock.eventValue;
    vt.eventSignalCpu = Mock.eventSignalCpu;
    vt.cmdBegin = Mock.cmdBegin;
    vt.cmdWaitEvent = Mock.cmdEv;
    vt.cmdSignalEvent = Mock.cmdEv;
    vt.cmdBeginCompute = Mock.cmdBeginCompute;
    vt.cmdBeginComputeConcurrent = Mock.cmdBeginCompute;
    vt.encSetKernel = Mock.noop2;
    vt.encSetBuffer = Mock.encSetBuffer;
    vt.encSetBuffers = Mock.encSetBuffers;
    vt.encReplayBatch = null;
    vt.encSetBytes = Mock.encSetBytes;
    vt.encSetSharedMem = Mock.encSetSharedMem;
    vt.encBarrier = Mock.noop1;
    vt.encLaunchBlocks = Mock.encLaunch;
    vt.encLaunchThreads = Mock.encLaunch;
    vt.encEnd = Mock.noop1;
    vt.cmdAddCompletedHandler = Mock.cmdAddCompletedHandler;
    vt.cmdCommitAsync = Mock.cmdCommitAsync;
    vt.cmdWait = Mock.cmdWait;
    vt.cmdCommitAndWait = Mock.cmdWait;
    vt.cmdRelease = Mock.noop1;
    vt.lastError = Mock.lastError;

    var info: qs.DeviceInfo = .{};
    const dev_raw = try vt.deviceInitDefault(.{}, &info);
    var prof: qs.quickdevice.DeviceProfile = .{};
    try prof.setField(alloc, .page_size, 16384, .host);
    try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .total_memory_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .unified_memory, true, .host);
    var facts: qs.DeviceFacts = .{
        .join_key_buf = @splat(0),
        .join_key_len = 0,
        .profile = prof,
        .ledger = qs.MemoryLedger.init(64 * 1024 * 1024),
        .is_test = true,
    };
    defer {
        facts.profile.deinit(alloc);
        facts.ledger.deinit();
    }
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = dev_raw,
        .info = info,
        .env = try qs.config.snapshot(),
        .facts = &facts,
    };
    const stream = try dev.createStream();
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, stream);
    defer ctx.deinit();

    var scratch = try ctx.createArena(4096);
    defer scratch.deinit();
    _ = try scratch.allocTensor(&.{16}, .float32);
    try testing.expect(scratch.offset > 0);

    var step = try StepScope.begin(&ctx, &scratch);
    try testing.expectEqual(@as(u32, 1), step.total_cbs);
    try testing.expectEqual(@as(?*qs.Arena, &scratch), step.scratch);

    _ = try step.commitAndReopen(&ctx);
    try testing.expectEqual(@as(u32, 2), step.total_cbs);
    try testing.expectEqual(@as(?*qs.Arena, &scratch), step.scratch);
    try testing.expect(step.enc_open);

    _ = try step.commitAndReopen(&ctx);
    try testing.expectEqual(@as(u32, 3), step.total_cbs);
    try testing.expectEqual(@as(?*qs.Arena, &scratch), step.scratch);

    // Abort after reopen must still reset the preserved scratch arena.
    step.abort();
    try testing.expectEqual(@as(usize, 0), scratch.offset);
}

test "gpu_step: StepScope.flushAsync tracks max_inflight/cap_waits only when track_inflight=true" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const DeferredMock = struct {
        const PendingCb = struct {
            cb_fn: qs.backend.CmdCompletedFn,
            cb_ctx: ?*anyopaque,
        };
        var dev_tok: u8 = 1;
        var stream_tok: u8 = 2;
        var cmd_tok: u8 = 3;
        var enc_tok: u8 = 4;
        var buf_tok: u8 = 5;
        var backing: [16384]u8 align(64) = @splat(0);
        var deferred: [16]PendingCb = undefined;
        var deferred_len: usize = 0;

        fn drainDeferred() void {
            for (deferred[0..deferred_len]) |d| d.cb_fn(d.cb_ctx, 0);
            deferred_len = 0;
        }

        fn deviceInitDefault(_: qs.backend.BackendConfig, out_info: *qs.DeviceInfo) qs.Error!*anyopaque {
            out_info.* = .{};
            return @ptrCast(&dev_tok);
        }
        fn noop1(_: *anyopaque) void {}
        fn noop2(_: *anyopaque, _: *anyopaque) void {}
        fn archName(_: *anyopaque, _: []u8) []const u8 {
            return "mock";
        }
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&stream_tok);
        }
        fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            if (len > backing.len) return qs.Error.BufferAllocFailed;
            return .{ .raw = @ptrCast(&buf_tok), .host_ptr = @ptrCast(&backing), .len = len, .domain = domain };
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, ptr: *anyopaque, _: usize) qs.Error!*anyopaque {
            return ptr;
        }
        fn bufferRetain(buf: *anyopaque) ?*anyopaque {
            return buf;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernelCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn kernelCompileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn eventCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&dev_tok);
        }
        fn eventValue(_: *anyopaque) u64 {
            return 0;
        }
        fn eventSignalCpu(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrCast(&cmd_tok);
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&enc_tok);
        }
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBuffers(_: *anyopaque, _: [*]const *anyopaque, _: [*]const usize, _: u32, _: u32) qs.Error!void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
        fn encLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn cmdAddCompletedHandler(_: *anyopaque, fn_ptr: qs.backend.CmdCompletedFn, ctx_ptr: ?*anyopaque) qs.Error!void {
            deferred[deferred_len] = .{ .cb_fn = fn_ptr, .cb_ctx = ctx_ptr };
            deferred_len += 1;
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {}
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            drainDeferred();
            return .{};
        }
        fn lastError() []const u8 {
            return "gpu_step deferred mock";
        }
    };
    DeferredMock.deferred_len = 0;

    var vt: qs.backend.VTable = undefined;
    vt.kind = .metal;
    vt.deviceInitDefault = DeferredMock.deviceInitDefault;
    vt.deviceRelease = DeferredMock.noop1;
    vt.deviceArchName = DeferredMock.archName;
    vt.streamCreate = DeferredMock.streamCreate;
    vt.streamRelease = DeferredMock.noop1;
    vt.residencyAdd = null;
    vt.residencyRemove = null;
    vt.residencyCommit = null;
    vt.bufferAlloc = DeferredMock.bufferAlloc;
    vt.bufferWrapHostNoCopy = DeferredMock.bufferWrapHostNoCopy;
    vt.bufferRetain = DeferredMock.bufferRetain;
    vt.bufferRelease = DeferredMock.noop1;
    vt.copyH2D = DeferredMock.copyH2D;
    vt.copyD2H = DeferredMock.copyD2H;
    vt.kernelCompile = DeferredMock.kernelCompile;
    vt.kernelCompileFc = DeferredMock.kernelCompileFc;
    if (@hasField(qs.backend.VTable, "kernelRegisterPrecompiled")) vt.kernelRegisterPrecompiled = null;
    if (@hasField(qs.backend.VTable, "kernelRuntimeCompileEntry")) vt.kernelRuntimeCompileEntry = null;
    vt.kernelRelease = DeferredMock.noop1;
    vt.eventCreate = DeferredMock.eventCreate;
    vt.eventRelease = DeferredMock.noop1;
    vt.eventValue = DeferredMock.eventValue;
    vt.eventSignalCpu = DeferredMock.eventSignalCpu;
    vt.cmdBegin = DeferredMock.cmdBegin;
    vt.cmdWaitEvent = DeferredMock.cmdEv;
    vt.cmdSignalEvent = DeferredMock.cmdEv;
    vt.cmdBeginCompute = DeferredMock.cmdBeginCompute;
    vt.cmdBeginComputeConcurrent = DeferredMock.cmdBeginCompute;
    vt.encSetKernel = DeferredMock.noop2;
    vt.encSetBuffer = DeferredMock.encSetBuffer;
    vt.encSetBuffers = DeferredMock.encSetBuffers;
    vt.encReplayBatch = null;
    vt.encSetBytes = DeferredMock.encSetBytes;
    vt.encSetSharedMem = DeferredMock.encSetSharedMem;
    vt.encBarrier = DeferredMock.noop1;
    vt.encLaunchBlocks = DeferredMock.encLaunch;
    vt.encLaunchThreads = DeferredMock.encLaunch;
    vt.encEnd = DeferredMock.noop1;
    vt.cmdAddCompletedHandler = DeferredMock.cmdAddCompletedHandler;
    vt.cmdCommitAsync = DeferredMock.cmdCommitAsync;
    vt.cmdWait = DeferredMock.cmdWait;
    vt.cmdCommitAndWait = DeferredMock.cmdWait;
    vt.cmdRelease = DeferredMock.noop1;
    vt.lastError = DeferredMock.lastError;

    var info: qs.DeviceInfo = .{};
    const dev_raw = try vt.deviceInitDefault(.{}, &info);
    var prof: qs.quickdevice.DeviceProfile = .{};
    try prof.setField(alloc, .page_size, 16384, .host);
    try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .total_memory_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .unified_memory, true, .host);
    var facts: qs.DeviceFacts = .{
        .join_key_buf = @splat(0),
        .join_key_len = 0,
        .profile = prof,
        .ledger = qs.MemoryLedger.init(64 * 1024 * 1024),
        .is_test = true,
    };
    defer {
        facts.profile.deinit(alloc);
        facts.ledger.deinit();
    }
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = dev_raw,
        .info = info,
        .env = try qs.config.snapshot(),
        .facts = &facts,
    };
    const stream = try dev.createStream();
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, stream);
    defer ctx.deinit();

    // 1. Default hot path (`track_inflight = false`): 2 flushes -> 3 CBs, zero tracking overhead.
    {
        var step = try StepScope.begin(&ctx, null);
        errdefer step.abort();
        try step.flushAsync(&ctx);
        try step.flushAsync(&ctx);
        _ = try step.commitAndWait();
        try testing.expectEqual(@as(u32, 3), step.total_cbs);
        try testing.expectEqual(@as(u32, 0), step.max_inflight);
        try testing.expectEqual(@as(u32, 0), step.cap_waits);
        try testing.expectEqual(@as(u32, 0), ctx.holdContext().inflightHandlers());
    }

    // 2. Instrumented path (`track_inflight = true`): 2 flushes -> 3 CBs, max_inflight=2 < 10, cap_waits=0.
    {
        var step = try StepScope.begin(&ctx, null);
        step.track_inflight = true;
        errdefer step.abort();
        try step.flushAsync(&ctx);
        try step.flushAsync(&ctx);
        _ = try step.commitAndWait();
        try testing.expectEqual(@as(u32, 3), step.total_cbs);
        try testing.expectEqual(@as(u32, 2), step.max_inflight);
        try testing.expect(step.max_inflight < qs.HoldContext.MAX_INFLIGHT_CBS);
        try testing.expectEqual(@as(u32, 0), step.cap_waits);
        try testing.expectEqual(@as(u32, 0), ctx.holdContext().inflightHandlers());
    }
}

test "gpu_step: both hint8 and oq4e single-CommandBuffer executors compile against turbonax & qwen4_model" {
    _ = &executeHint8SingleCmdBufStep;
    _ = &executeOq4eSingleCmdBufStep;
    try std.testing.expectEqual(@as(usize, @sizeOf(StepReceipt)), @sizeOf(StepReceipt));
}
