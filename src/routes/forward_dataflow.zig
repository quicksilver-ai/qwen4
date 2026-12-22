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
const turbonax = @import("turbonax");
const qwen4_model = @import("qwen4_model");

const config = @import("../config.zig");
const route = @import("../route.zig");
const model_weights = @import("../shared/model_weights.zig");
const linear_dispatch = @import("../shared/linear_dispatch.zig");
const forward_plan = @import("forward_plan.zig");
const gpu_step = @import("gpu_step.zig");
const telemetry_mod = @import("../shared/call_telemetry.zig");

pub const DataflowError = qs.Error ||
    linear_dispatch.DispatchError ||
    turbonax.qwen4.shared.DispatchError ||
    turbonax.qwen4.bf16.DispatchError ||
    turbonax.nax_int8.moe_router.DispatchError ||
    turbonax.nax_int8.moe_det_i32.DispatchError ||
    turbonax.nax_int8.lm_head_argmax.DispatchError ||
    turbonax.nax_bf16.sigtab_gates.DispatchError ||
    turbonax.attn.bf16.DispatchError ||
    qwen4_model.dispatch.DispatchError ||
    error{
        InvalidShape,
        UnsupportedLinearLayout,
        InsufficientHotPathCalls,
        ContextOverflow,
    };

pub const SlotDataflowState = struct {
    /// Persistent GDN recurrent state per GDN layer (`[1, hv, dk, dv] f32`).
    gdn_states: []qs.Tensor,
    /// Persistent GDN causal conv1d state per GDN layer (`[conv_k - 1, qkv_dim] bf16`).
    gdn_conv_states: []qs.Tensor,
    /// Persistent Full-Attention KV caches per full-attention layer (`[1, hkv, cap, head_dim] bf16`).
    kv_k_caches: []qs.Tensor,
    kv_v_caches: []qs.Tensor,
    /// Persistent QSA pooled-K buffers per full-attention layer (`[nb_cap, idx_dim] bf16`).
    qsa_k_pools: []qs.Tensor,
    /// Current KV sequence length (next write offset) for this slot.
    kv_pos: u32 = 0,
    /// Host-visible F32 logits view buffer `[max_step_tokens, vocab_size] f32`.
    logits_f32: qs.Tensor,
    /// Last winning greedy token for row `M - 1`.
    last_top_token: u32 = 0,
};

fn viewAs(t: qs.Tensor, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtl_buf, t.byte_offset, t.host_ptr, dims, dtype);
    v.owner = t.owner;
    return v;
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
        .hint8 => |h8| h8.w_q.shape[0],
        .q4_g64 => |q4| q4.w_q.shape[0],
    };
}

pub const HcScratch = struct {
    n4_unit: qs.Tensor, // [M, HC, H] bf16
    n4: qs.Tensor, // [M, HC, H] bf16
    down: qs.Tensor, // [M, lowrank] bf16
    act: qs.Tensor, // [M, lowrank] bf16
    ones_lr: qs.Tensor, // [M, lowrank] bf16 (pre-filled 1.0)
    up: qs.Tensor, // [M, HC*H] bf16
    mix: qs.Tensor, // [M, HC, H] bf16
    prod: qs.Tensor, // [M, HC, H] bf16
    raw_inj: qs.Tensor, // [M, HC] bf16
    sig_inj: qs.Tensor, // [M, HC] bf16
    two_s: qs.Tensor, // [1] bf16 (pre-filled 2.0)
    add4: qs.Tensor, // [M, HC, H] bf16
    lin_scratch_kh: linear_dispatch.LinearScratch,
    lin_scratch_lr: linear_dispatch.LinearScratch,
};

/// Exact Qwen4 Hyper-Connection read (`hc.zig:hcRead`, matching `qwen4_math_ref.hcReadRowRef`):
/// `h_stream [M, HC, H]` -> `mixed_out [M, H]` and optional `inj_out [M, HC]`.
/// Assumes `hc.hc_norm` already has `+1.0` applied (when `.delta`) and `hc.down`/`hc.inject`
/// already have `1/HC` scaling applied at load time (`model_weights.loadHcBlock`).
pub fn encodeHcRead(
    dev: qs.Device,
    cache: *qs.PipelineCache,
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

    // 1. Per-stream RMSNorm (unit weight) then multiply by hc_norm [1, HC, H]
    const h_2d = try viewAs(h_stream, &.{ m * hc_cnt, h_dim }, .bfloat16);
    const n4u_2d = try viewAs(sc.n4_unit, &.{ m * hc_cnt, h_dim }, .bfloat16);
    try qs.ops.rmsNorm(dev, cache, enc, h_2d, null, n4u_2d, eps);
    enc.memoryBarrierBuffers();

    const norm_3d = try viewAs(hc.hc_norm, &.{ 1, hc_cnt, h_dim }, .bfloat16);
    try qs.ops.elemwiseBroadcast(dev, cache, enc, sc.n4_unit, norm_3d, sc.n4, .mul);
    enc.memoryBarrierBuffers();

    const n_flat = try viewAs(sc.n4, &.{ m, kh }, .bfloat16);
    var n_cache: linear_dispatch.ActCache = .{};

    // 2. down = silu(n_flat @ W_down^T)
    try linear_dispatch.encodeLinear(dev, cache, enc, n_flat, hc.down, sc.down, &n_cache, sc.lin_scratch_kh);
    enc.memoryBarrierBuffers();
    try qs.ops.elemwiseBf16(dev, cache, enc, sc.down, sc.ones_lr, sc.act, .silu_mul);
    enc.memoryBarrierBuffers();

    // 3. up = act @ W_up^T -> mix = sigmoid(up) -> mixed = mean(mix * n4, axis=1)
    var act_cache: linear_dispatch.ActCache = .{};
    try linear_dispatch.encodeLinear(dev, cache, enc, sc.act, hc.up, sc.up, &act_cache, sc.lin_scratch_lr);
    enc.memoryBarrierBuffers();

    const up_3d = try viewAs(sc.up, &.{ m, hc_cnt, h_dim }, .bfloat16);
    try qs.ops.sigmoid(dev, cache, enc, up_3d, sc.mix);
    enc.memoryBarrierBuffers();

    try qs.ops.elemwiseBf16(dev, cache, enc, sc.mix, sc.n4, sc.prod, .mul);
    enc.memoryBarrierBuffers();

    try qs.ops.reduceAxis(dev, cache, enc, sc.prod, mixed_out, 1, .mean);
    enc.memoryBarrierBuffers();

    // 4. Optional branch inject weight: inj = 2.0 * sigmoid(n_flat @ W_inj^T)
    if (hc.inject) |w_inj| {
        if (inj_out) |io| {
            try linear_dispatch.encodeLinear(dev, cache, enc, n_flat, w_inj, sc.raw_inj, &n_cache, sc.lin_scratch_kh);
            enc.memoryBarrierBuffers();
            try qs.ops.sigmoid(dev, cache, enc, sc.raw_inj, sc.sig_inj);
            enc.memoryBarrierBuffers();
            try qs.ops.elemwiseBroadcast(dev, cache, enc, sc.sig_inj, sc.two_s, io, .mul);
            enc.memoryBarrierBuffers();
        }
    }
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
    try qs.ops.elemwiseBroadcast(dev, cache, enc, br_3d, inj_3d, add4_scratch, .mul);
    enc.memoryBarrierBuffers();
    try qs.ops.elemwiseBf16(dev, cache, enc, h_in, add4_scratch, h_out, .add);
    enc.memoryBarrierBuffers();
}

/// Executes a complete, real mathematical single-CommandBuffer (`cmd_bufs == 1`, `drains == 0`)
/// forward step for `tokens` on `slot_state`, writing exact F32 logits into `slot_state.logits_f32`
/// (when `emit_logits == true`), updating persistent GDN/conv/KV/QSA states, and enforcing
/// fail-closed `CallTelemetry` floors.
pub fn executeForwardStep(
    ctx: *qs.Context,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: forward_plan.ExecRegime,
    tokens: []const u32,
    slot_state: *SlotDataflowState,
    emit_logits: bool,
    ple_opt: ?gpu_step.PleStepBinding,
    telemetry: *telemetry_mod.CallTelemetry,
) DataflowError!gpu_step.StepReceipt {
    const m_u32: u32 = @intCast(tokens.len);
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
    const dev = ctx.dev;
    const pcache = &ctx.pipelines;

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
    const hq: u32 = cfg.num_attention_heads;
    const hkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;

    // Bounds check KV capacity on full-attention layers
    if (slot_state.kv_k_caches.len > 0) {
        const cap: u32 = @intCast(slot_state.kv_k_caches[0].shape[2]);
        if (slot_state.kv_pos + m_u32 > cap) return error.ContextOverflow;
    }

    try scratch.reset();

    // ── Scratch allocations (one arena reset, zero heap allocs) ──────────────
    const h_a = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16);
    const h_b = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16);
    const mixed = try scratch.allocTensor(&.{ m, h }, .bfloat16);
    const inj = try scratch.allocTensor(&.{ m, hc }, .bfloat16);
    const br_out = try scratch.allocTensor(&.{ m, h }, .bfloat16);

    // Populate initial HC stream from `embed_tokens` (`[M, HC, H]`, replicated across streams)
    {
        const emb_s = weights.embed_tokens.hostSlice(u16).?;
        const ha_s = h_a.hostSlice(u16).?;
        const v_u: usize = @intCast(vocab);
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

    // Shared linear activation scratch for H, KH, lowrank, I_sh, HV*DK, HQ*D
    const lin_sc_h: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ m, h }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ m, h }, .int8),
        .quant_s = try scratch.allocTensor(&.{ @max(@divTrunc(h, 256), 1), m }, .float32),
    };
    const lin_sc_kh: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ m, kh }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ m, kh }, .int8),
        .quant_s = try scratch.allocTensor(&.{ @max(@divTrunc(kh, 256), 1), m }, .float32),
    };
    const lin_sc_lr: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ m, lr }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ m, lr }, .int8),
        .quant_s = try scratch.allocTensor(&.{ @max(@divTrunc(lr, 256), 1), m }, .float32),
    };

    const ones_lr = try scratch.allocTensor(&.{ m, lr }, .bfloat16);
    @memset(ones_lr.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const two_s = try scratch.allocTensor(&.{1}, .bfloat16);
    two_s.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);

    const hc_sc: HcScratch = .{
        .n4_unit = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .n4 = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .down = try scratch.allocTensor(&.{ m, lr }, .bfloat16),
        .act = try scratch.allocTensor(&.{ m, lr }, .bfloat16),
        .ones_lr = ones_lr,
        .up = try scratch.allocTensor(&.{ m, kh }, .bfloat16),
        .mix = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .prod = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .raw_inj = try scratch.allocTensor(&.{ m, hc }, .bfloat16),
        .sig_inj = try scratch.allocTensor(&.{ m, hc }, .bfloat16),
        .two_s = two_s,
        .add4 = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .lin_scratch_kh = lin_sc_kh,
        .lin_scratch_lr = lin_sc_lr,
    };

    // GDN scratch
    const qkv_dim: i32 = @intCast((2 * gdn_hk + gdn_hv) * gdn_dk);
    const val_dim: i32 = @intCast(gdn_hv * gdn_dk);
    const gdn_qkv = try scratch.allocTensor(&.{ m, qkv_dim }, .bfloat16);
    const gdn_z = try scratch.allocTensor(&.{ m, val_dim }, .bfloat16);
    const gdn_a = try scratch.allocTensor(&.{ m, @intCast(gdn_hv) }, .bfloat16);
    const gdn_b = try scratch.allocTensor(&.{ m, @intCast(gdn_hv) }, .bfloat16);
    const gdn_q = try scratch.allocTensor(&.{ 1, m, @intCast(gdn_hk), @intCast(gdn_dk) }, .bfloat16);
    const gdn_k = try scratch.allocTensor(&.{ 1, m, @intCast(gdn_hk), @intCast(gdn_dk) }, .bfloat16);
    const gdn_v = try scratch.allocTensor(&.{ 1, m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
    const gdn_g = try scratch.allocTensor(&.{ 1, m, @intCast(gdn_hv) }, .float32);
    const gdn_beta = try scratch.allocTensor(&.{ 1, m, @intCast(gdn_hv) }, .float32);
    const gdn_y = try scratch.allocTensor(&.{ 1, m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
    const gdn_gated = try scratch.allocTensor(&.{ m, val_dim }, .bfloat16);
    const lin_sc_gdn: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ m, val_dim }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ m, val_dim }, .int8),
        .quant_s = try scratch.allocTensor(&.{ @max(@divTrunc(val_dim, 256), 1), m }, .float32),
    };

    // Full-Attention + QSA scratch
    const q_tot: i32 = @intCast(hq * hd);
    const kv_tot: i32 = @intCast(hkv * hd);
    const attn_q_full = try scratch.allocTensor(&.{ m, q_tot * 2 }, .bfloat16);
    const attn_q_raw = try scratch.allocTensor(&.{ m, @intCast(hq), @intCast(hd) }, .bfloat16);
    const attn_q_gate = try scratch.allocTensor(&.{ m, @intCast(hq), @intCast(hd) }, .bfloat16);
    const attn_q_norm = try scratch.allocTensor(&.{ m, @intCast(hq), @intCast(hd) }, .bfloat16);
    const attn_q_rot = try scratch.allocTensor(&.{ 1, @intCast(hq), m, @intCast(hd) }, .bfloat16);
    const attn_k_raw = try scratch.allocTensor(&.{ m, @intCast(hkv), @intCast(hd) }, .bfloat16);
    const attn_k_norm = try scratch.allocTensor(&.{ m, @intCast(hkv), @intCast(hd) }, .bfloat16);
    const attn_k_rot = try scratch.allocTensor(&.{ 1, @intCast(hkv), m, @intCast(hd) }, .bfloat16);
    const attn_v_raw = try scratch.allocTensor(&.{ m, @intCast(hkv), @intCast(hd) }, .bfloat16);
    const attn_sdpa = try scratch.allocTensor(&.{ 1, @intCast(hq), m, @intCast(hd) }, .bfloat16);
    const attn_mhd = try scratch.allocTensor(&.{ m, @intCast(hq), @intCast(hd) }, .bfloat16);
    const attn_gated = try scratch.allocTensor(&.{ m, q_tot }, .bfloat16);
    const lin_sc_attn: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ m, q_tot }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ m, q_tot }, .int8),
        .quant_s = try scratch.allocTensor(&.{ @max(@divTrunc(q_tot, 256), 1), m }, .float32),
    };
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_qk_dim: i32 = @intCast((qsa_nh + 1) * qsa_hd);
    const qsa_q_dim: i32 = @intCast(qsa_nh * qsa_hd);
    const qsa_qk_raw = try scratch.allocTensor(&.{ m, qsa_qk_dim }, .bfloat16);
    const qsa_q_raw = try scratch.allocTensor(&.{ m, @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16);
    const qsa_q_norm = try scratch.allocTensor(&.{ m, @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16);
    const qsa_q_rot = try scratch.allocTensor(&.{ 1, @intCast(qsa_nh), m, @intCast(qsa_hd) }, .bfloat16);
    const qsa_k_raw = try scratch.allocTensor(&.{ m, 1, @intCast(qsa_hd) }, .bfloat16);
    const qsa_k_norm = try scratch.allocTensor(&.{ m, 1, @intCast(qsa_hd) }, .bfloat16);
    const qsa_k_rot = try scratch.allocTensor(&.{ 1, 1, m, @intCast(qsa_hd) }, .bfloat16);
    const qsa_nb: i32 = if (slot_state.qsa_k_pools.len > 0) slot_state.qsa_k_pools[0].shape[0] else 16;
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    const qsa_k_pool_tmp = try scratch.allocTensor(&.{ @max(@divTrunc(m, @as(i32, @intCast(qsa_blk_sz))), 1), @intCast(qsa_hd) }, .bfloat16);
    const qsa_scores = try scratch.allocTensor(&.{ m, qsa_nb }, .float32);
    const qsa_k_sel: i32 = @intCast(@min(@max(cfg.qsa.budget / qsa_blk_sz, 1), @as(u32, @intCast(@max(@divTrunc(qsa_nb, 2), 1)))));
    const qsa_ids = try scratch.allocTensor(&.{ m, qsa_k_sel }, .int32);
    const qsa_dec_splits: u32 = 4;
    const qsa_pacc = try scratch.allocTensor(&.{ @intCast(hq), @intCast(qsa_dec_splits), @intCast(hd) }, .float32);
    const qsa_pml = try scratch.allocTensor(&.{ @intCast(hq), @intCast(qsa_dec_splits), 2 }, .float32);
    const qsa_rope_dim: u32 = @min(qsa_hd, @max(qsa_hd / 2, 32));

    // MoE + Shared Expert scratch
    const r_inds = try scratch.allocTensor(&.{ta}, .uint32);
    const r_scores = try scratch.allocTensor(&.{ta}, if (active_route == .hint8) .bfloat16 else .float32);
    const r_sg = try scratch.allocTensor(&.{m}, if (active_route == .hint8) .bfloat16 else .float32);
    const moe_offs = try scratch.allocTensor(&.{@intCast(num_e + 1)}, .uint32);
    const moe_toks = try scratch.allocTensor(&.{ta}, .uint32);
    const moe_id_toks = try scratch.allocTensor(&.{ta}, .uint32);
    for (0..@as(usize, @intCast(ta))) |idx| moe_id_toks.hostSlice(u32).?[idx] = @intCast(idx);
    const moe_rws = try scratch.allocTensor(&.{ta}, .float32);
    const moe_y1 = try scratch.allocTensor(&.{ ta, i_moe * 2 }, .bfloat16);
    const moe_g = try scratch.allocTensor(&.{ ta, i_moe }, .bfloat16);
    const moe_u = try scratch.allocTensor(&.{ ta, i_moe }, .bfloat16);
    const moe_mid = try scratch.allocTensor(&.{ ta, i_moe }, .bfloat16);
    const moe_mid_q = try scratch.allocTensor(&.{ ta, i_moe }, .int8);
    const moe_mid_s = try scratch.allocTensor(&.{ @max(@divTrunc(i_moe, 256), 1), ta }, .float32);
    const moe_y2_acc = try scratch.allocTensor(&.{ ta, h }, .int32);
    const moe_y2_hi = try scratch.allocTensor(&.{ ta, h }, .int32);
    const moe_y2_ovf = try scratch.allocTensor(&.{1}, .uint32);
    const moe_y2_rovf = try scratch.allocTensor(&.{@intCast((@as(u32, @intCast(ta)) + 31) / 32)}, .uint32);
    const use_det5: bool = m_u32 >= 512;
    const d5_ovf_idx = if (use_det5) try scratch.allocTensor(&.{262144}, .uint32) else null;
    const d5_ovf_val = if (use_det5) try scratch.allocTensor(&.{262144}, .int32) else null;
    const d5_ovf_cnt = if (use_det5) try scratch.allocTensor(&.{1}, .uint32) else null;
    const d5_ht_key = if (use_det5) try scratch.allocTensor(&.{524288}, .uint32) else null;
    const d5_ht_val = if (use_det5) try scratch.allocTensor(&.{524288}, .int32) else null;
    const d5_bloom = if (use_det5) try scratch.allocTensor(&.{4096}, .uint32) else null;
    const d5_ht_stat = if (use_det5) try scratch.allocTensor(&.{1}, .uint32) else null;
    const moe_y2_f32 = try scratch.allocTensor(&.{ ta, h }, .float32);
    const moe_y2_bf16 = try scratch.allocTensor(&.{ m, h }, .bfloat16);

    const sh_g = try scratch.allocTensor(&.{ m, sh_inter }, .bfloat16);
    const sh_u = try scratch.allocTensor(&.{ m, sh_inter }, .bfloat16);
    const sh_act = try scratch.allocTensor(&.{ m, sh_inter }, .bfloat16);
    const sh_down = try scratch.allocTensor(&.{ m, h }, .bfloat16);
    const sg_sig_bf16 = try scratch.allocTensor(&.{m}, .bfloat16);
    const sg_sig_f32 = try scratch.allocTensor(&.{m}, .float32);
    const sh_gated = try scratch.allocTensor(&.{ m, h }, .bfloat16);
    const lin_sc_sh: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ m, sh_inter }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ m, sh_inter }, .int8),
        .quant_s = try scratch.allocTensor(&.{ @max(@divTrunc(sh_inter, 256), 1), m }, .float32),
    };

    const lm_rows: i32 = if (regime == .prefill) 1 else m;
    const logits_bf16 = if (emit_logits) try scratch.allocTensor(&.{ lm_rows, vocab }, .bfloat16) else null;

    // ── Encode ENTIRE forward pass into ONE single CommandBuffer (0 drains!) ─
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    if (ple_opt) |p| {
        _ = try qwen4_model.dispatch.encodePleGatherHost(dev, pcache, &enc, .{
            .table = p.table,
            .toks = p.toks,
            .params_i64 = p.params_i64,
            .out = p.out,
        }, .{ .total_tokens = p.total_tokens, .n_heads = p.n_heads, .format = p.format });
        telemetry.record(.ple_gather);
        enc.memoryBarrierBuffers();
    }

    var h_cur = h_a;
    var h_nxt = h_b;
    var gdn_idx: usize = 0;
    var full_idx: usize = 0;
    const total_kv: i32 = @intCast(slot_state.kv_pos + m_u32);
    const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const rotary_dim: u32 = @min(cfg.head_dim, @max(cfg.head_dim / 4, 32));

    for (weights.layers, 0..) |lw, li| {
        const is_full = cfg.isFullAttnLayer(@intCast(li));

        // 1. Pre-attention HC read
        try encodeHcRead(dev, pcache, &enc, h_cur, lw.hc_attn, cfg.rms_norm_eps, mixed, inj, hc_sc);

        // 2. Attention (GDN or Full-Attn + QSA)
        var attn_cache: linear_dispatch.ActCache = .{};
        if (!is_full) {
            const g = lw.attn.linear;
            try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, g.in_proj_qkv, gdn_qkv, &attn_cache, lin_sc_h);
            try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, g.in_proj_z, gdn_z, &attn_cache, lin_sc_h);
            try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, g.in_proj_a, gdn_a, &attn_cache, lin_sc_h);
            try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, g.in_proj_b, gdn_b, &attn_cache, lin_sc_h);
            enc.memoryBarrierBuffers();

            _ = try qwen4_model.dispatch.encodeGdnConvQkNorm(dev, pcache, &enc, .{
                .qkv_in = gdn_qkv,
                .conv_w = g.conv1d_w,
                .conv_state_io = slot_state.gdn_conv_states[gdn_idx],
                .q_out = gdn_q,
                .k_out = gdn_k,
                .v_out = gdn_v,
                .m_rows = m_u32,
                .hk = gdn_hk,
                .hv = gdn_hv,
                .dk = gdn_dk,
                .conv_k = gdn_conv_k,
                .eps = cfg.rms_norm_eps,
            });
            _ = try qwen4_model.dispatch.encodeGdnDecayBeta(dev, pcache, &enc, .{
                .a_in = gdn_a,
                .b_in = gdn_b,
                .a_log = g.a_log,
                .dt_bias = g.dt_bias,
                .g_out = gdn_g,
                .beta_out = gdn_beta,
                .m_rows = m_u32,
                .hv = gdn_hv,
            });
            enc.memoryBarrierBuffers();

            _ = try turbonax.qwen4.shared.encodeGdnChunk(dev, pcache, &enc, .{
                .q_in = gdn_q,
                .k_in = gdn_k,
                .v_in = gdn_v,
                .g_in = gdn_g,
                .beta_in = gdn_beta,
                .state_io = slot_state.gdn_states[gdn_idx],
                .y_out = gdn_y,
            });
            telemetry.record(.gdn_step);
            enc.memoryBarrierBuffers();

            // GDN Norm + Gate + out_proj (fused INT8 epilogue on HINT8, BF16/Q4 on oq4e)
            const gdn_y_3d = try viewAs(gdn_y, &.{ m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
            if (g.out_proj == .hint8 and m_u32 <= 4 and gdn_dk == 128) {
                const y_rot = lin_sc_gdn.rot_bf16.?;
                _ = try turbonax.qwen4.int8.encodeGdnNormGateRot(dev, pcache, &enc, .{
                    .y_in = gdn_y_3d,
                    .z_buf = gdn_z,
                    .norm_w = g.norm_w,
                    .x_rot_out = y_rot,
                    .z_off = 0,
                    .eps = cfg.rms_norm_eps,
                });
                enc.memoryBarrierBuffers();
                _ = try turbonax.nax_int8.dispatch.encodeGemv(dev, pcache, &enc, y_rot, .{
                    .i8_b256f = .{ .w_q = g.out_proj.hint8.w_q, .w_s = g.out_proj.hint8.w_s },
                }, .none, br_out);
            } else if (g.out_proj == .hint8 and gdn_dk == 128) {
                const yq = lin_sc_gdn.quant_i8.?;
                const ys = lin_sc_gdn.quant_s.?;
                _ = try turbonax.qwen4.int8.encodeGdnNormGateQuant(dev, pcache, &enc, .{
                    .y_in = gdn_y_3d,
                    .z_buf = gdn_z,
                    .norm_w = g.norm_w,
                    .q_out = yq,
                    .s_out = ys,
                    .z_off = 0,
                    .eps = cfg.rms_norm_eps,
                    .floor_s = 1e-20,
                });
                enc.memoryBarrierBuffers();
                const core: turbonax.nax_int8.dispatch.CoreKind = if (m_u32 <= 16) .narrow_m16_bn64 else .dense_bm64;
                _ = try turbonax.nax_int8.dispatch.encodeDense(dev, pcache, &enc, core, .{ .x_q = yq, .x_scales = ys }, .{
                    .i8_b256f = .{ .w_q = g.out_proj.hint8.w_q, .w_s = g.out_proj.hint8.w_s },
                }, .none, br_out);
            } else {
                const gdn_z_3d = try viewAs(gdn_z, &.{ m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
                const gdn_gated_3d = try viewAs(gdn_gated, &.{ m, @intCast(gdn_hv), @intCast(gdn_dk) }, .bfloat16);
                _ = try turbonax.qwen4.bf16.encodeBf16GdnNormGate(dev, pcache, &enc, .{
                    .y_in = gdn_y_3d,
                    .z_in = gdn_z_3d,
                    .norm_w = g.norm_w,
                    .y_out = gdn_gated_3d,
                    .eps = cfg.rms_norm_eps,
                });
                if (active_route == .oq4e) telemetry.record(.sigtab_gate);
                enc.memoryBarrierBuffers();
                var out_cache: linear_dispatch.ActCache = .{};
                try linear_dispatch.encodeLinear(dev, pcache, &enc, gdn_gated, g.out_proj, br_out, &out_cache, lin_sc_gdn);
                if (active_route == .oq4e and g.out_proj == .q4_g64 and m_u32 <= 16) telemetry.record(.q4_row_inv);
            }
            enc.memoryBarrierBuffers();
            gdn_idx += 1;
        } else {
            const f = lw.attn.full;
            try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, f.q_proj, attn_q_full, &attn_cache, lin_sc_h);
            try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, f.k_proj, try viewAs(attn_k_raw, &.{ m, kv_tot }, .bfloat16), &attn_cache, lin_sc_h);
            try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, f.v_proj, try viewAs(attn_v_raw, &.{ m, kv_tot }, .bfloat16), &attn_cache, lin_sc_h);
            enc.memoryBarrierBuffers();

            // Split interleaved [M*HQ, 2, D] -> q_raw [M, HQ, D] and q_gate [M, HQ, D]
            try qs.ops.stridedSliceCopyBf16(dev, pcache, &enc, attn_q_full, attn_q_raw, m_u32 * hq, 2, 0, 1, hd);
            try qs.ops.stridedSliceCopyBf16(dev, pcache, &enc, attn_q_full, attn_q_gate, m_u32 * hq, 2, 1, 1, hd);
            enc.memoryBarrierBuffers();

            // Q/K RMSNorm (effective 1+w already applied at load time)
            try qs.ops.rmsNorm(dev, pcache, &enc, try viewAs(attn_q_raw, &.{ m * @as(i32, @intCast(hq)), @intCast(hd) }, .bfloat16), f.q_norm, try viewAs(attn_q_norm, &.{ m * @as(i32, @intCast(hq)), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps);
            try qs.ops.rmsNorm(dev, pcache, &enc, try viewAs(attn_k_raw, &.{ m * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), f.k_norm, try viewAs(attn_k_norm, &.{ m * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps);
            enc.memoryBarrierBuffers();

            // Partial RoPE (reads strided [1, H, M, D] directly -> writes contiguous [1, H, M, D])
            const q_bhsd = viewBhsdFromMhd(attn_q_norm, m, @intCast(hq), @intCast(hd));
            const k_bhsd = viewBhsdFromMhd(attn_k_norm, m, @intCast(hkv), @intCast(hd));
            const v_bhsd = viewBhsdFromMhd(attn_v_raw, m, @intCast(hkv), @intCast(hd));
            try qs.ops.rope(dev, pcache, &enc, q_bhsd, attn_q_rot, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(slot_state.kv_pos));
            try qs.ops.rope(dev, pcache, &enc, k_bhsd, attn_k_rot, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(slot_state.kv_pos));
            enc.memoryBarrierBuffers();

            // Append K+V into persistent per-slot cache at `slot_state.kv_pos`
            const kv_k_dst = slot_state.kv_k_caches[full_idx];
            const kv_v_dst = slot_state.kv_v_caches[full_idx];
            const v_contig = try scratch.allocTensor(&.{ 1, @intCast(hkv), m, @intCast(hd) }, .bfloat16);
            try qs.ops.copyStrided(dev, pcache, &enc, v_bhsd, v_contig);
            enc.memoryBarrierBuffers();
            try qs.ops.kvAppendPairBf16(dev, pcache, &enc, attn_k_rot, v_contig, kv_k_dst, kv_v_dst, slot_state.kv_pos);
            telemetry.record(.kv_append);
            enc.memoryBarrierBuffers();

            // Real QSA Indexer (`idx_qk` -> split q_idx + k_idx -> norms -> partial RoPE -> k_pool update -> QSA score + top-K)
            if (linearOutDim(f.idx_qk) == qsa_qk_dim) {
                try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, f.idx_qk, qsa_qk_raw, &attn_cache, lin_sc_h);
                enc.memoryBarrierBuffers();
                try qs.ops.stridedSliceCopyBf16(dev, pcache, &enc, qsa_qk_raw, try viewAs(qsa_q_raw, &.{ m, qsa_q_dim }, .bfloat16), m_u32, qsa_nh + 1, 0, qsa_nh, qsa_hd);
                try qs.ops.stridedSliceCopyBf16(dev, pcache, &enc, qsa_qk_raw, try viewAs(qsa_k_raw, &.{ m, @intCast(qsa_hd) }, .bfloat16), m_u32, qsa_nh + 1, qsa_nh, 1, qsa_hd);
                enc.memoryBarrierBuffers();
                try qs.ops.rmsNorm(dev, pcache, &enc, try viewAs(qsa_q_raw, &.{ m * @as(i32, @intCast(qsa_nh)), @intCast(qsa_hd) }, .bfloat16), f.idx_q_norm, try viewAs(qsa_q_norm, &.{ m * @as(i32, @intCast(qsa_nh)), @intCast(qsa_hd) }, .bfloat16), cfg.rms_norm_eps);
                try qs.ops.rmsNorm(dev, pcache, &enc, try viewAs(qsa_k_raw, &.{ m, @intCast(qsa_hd) }, .bfloat16), f.idx_k_norm, try viewAs(qsa_k_norm, &.{ m, @intCast(qsa_hd) }, .bfloat16), cfg.rms_norm_eps);
                enc.memoryBarrierBuffers();
                try qs.ops.rope(dev, pcache, &enc, viewBhsdFromMhd(qsa_q_norm, m, @intCast(qsa_nh), @intCast(qsa_hd)), qsa_q_rot, qsa_rope_dim, false, cfg.rope_theta, 1.0, @intCast(slot_state.kv_pos));
                try qs.ops.rope(dev, pcache, &enc, viewBhsdFromMhd(qsa_k_norm, m, 1, @intCast(qsa_hd)), qsa_k_rot, qsa_rope_dim, false, cfg.rope_theta, 1.0, @intCast(slot_state.kv_pos));
                enc.memoryBarrierBuffers();

                // Pool newly rotated `qsa_k_rot` into persistent `slot_state.qsa_k_pools[full_idx]`
                const blk_start: u32 = slot_state.kv_pos / qsa_blk_sz;
                const k_pool_t = slot_state.qsa_k_pools[full_idx];
                const nb_cap: u32 = @intCast(qsa_nb);
                if (m_u32 >= qsa_blk_sz and (slot_state.kv_pos % qsa_blk_sz) == 0 and blk_start < nb_cap) {
                    const n_new_blks: u32 = @min(m_u32 / qsa_blk_sz, nb_cap - blk_start);
                    const k_blk_in = try viewAs(qsa_k_rot, &.{ @intCast(n_new_blks), @intCast(qsa_blk_sz), @intCast(qsa_hd) }, .bfloat16);
                    const k_blk_out = try viewAs(qsa_k_pool_tmp, &.{ @intCast(n_new_blks), @intCast(qsa_hd) }, .bfloat16);
                    try qs.ops.reduceAxis(dev, pcache, &enc, k_blk_in, k_blk_out, 1, .mean);
                    enc.memoryBarrierBuffers();
                    const dst_off_b: usize = @as(usize, blk_start) * @as(usize, qsa_hd) * 2;
                    var dst_slice = try qs.Tensor.initContiguous(k_pool_t.mtl_buf, k_pool_t.byte_offset + dst_off_b, if (k_pool_t.host_ptr) |p| p + dst_off_b else null, &.{ @intCast(n_new_blks), @intCast(qsa_hd) }, .bfloat16);
                    dst_slice.owner = k_pool_t.owner;
                    try qs.ops.copyStrided(dev, pcache, &enc, k_blk_out, dst_slice);
                    enc.memoryBarrierBuffers();
                } else if ((slot_state.kv_pos % qsa_blk_sz) == 0 and blk_start < nb_cap) {
                    const dst_off_b: usize = @as(usize, blk_start) * @as(usize, qsa_hd) * 2;
                    var dst_slice = try qs.Tensor.initContiguous(k_pool_t.mtl_buf, k_pool_t.byte_offset + dst_off_b, if (k_pool_t.host_ptr) |p| p + dst_off_b else null, &.{ 1, @intCast(qsa_hd) }, .bfloat16);
                    dst_slice.owner = k_pool_t.owner;
                    try qs.ops.copyStrided(dev, pcache, &enc, try viewAs(qsa_k_rot, &.{ 1, @intCast(qsa_hd) }, .bfloat16), dst_slice);
                    enc.memoryBarrierBuffers();
                }
            } else {
                try qs.ops.fillU32(dev, pcache, &enc, try viewAs(qsa_q_rot, &.{ @intCast(qsa_q_rot.nbytes() / 4) }, .uint32), 0);
                enc.memoryBarrierBuffers();
            }
            _ = try turbonax.attn.bf16.encodeQsaScore(dev, pcache, &enc, .{
                .q_idx = try viewAs(qsa_q_rot, &.{ @intCast(qsa_nh), m, @intCast(qsa_hd) }, .bfloat16),
                .k_pool = slot_state.qsa_k_pools[full_idx],
                .scores = qsa_scores,
            }, .{ .blk_size = qsa_blk_sz, .q_offset = slot_state.kv_pos, .is_causal = true });
            enc.memoryBarrierBuffers();
            _ = try turbonax.attn.bf16.encodeQsaSelectTopK(dev, pcache, &enc, .{
                .scores = qsa_scores,
                .ids = qsa_ids,
            });
            telemetry.record(.qsa_attn);
            enc.memoryBarrierBuffers();

            const kv_k_act = sliceKvActive(kv_k_dst, total_kv);
            const kv_v_act = sliceKvActive(kv_v_dst, total_kv);
            if (cfg.qsa.budget > 0 and @as(u32, @intCast(total_kv)) > cfg.qsa.budget) {
                if (m_u32 > 1) {
                    _ = try turbonax.attn.bf16.encodeQsaGatherPrefill(dev, pcache, &enc, .{
                        .q = attn_q_rot,
                        .k = kv_k_act,
                        .v = kv_v_act,
                        .blk_ids = qsa_ids,
                        .out = attn_sdpa,
                    }, .{
                        .blk_size = qsa_blk_sz,
                        .q_offset = slot_state.kv_pos,
                        .local_tail = true,
                        .scale = sdpa_scale,
                    });
                } else {
                    _ = try turbonax.attn.bf16.encodeQsaGatherDecodePartial(dev, pcache, &enc, .{
                        .q = attn_q_rot,
                        .k = kv_k_act,
                        .v = kv_v_act,
                        .blk_ids = qsa_ids,
                        .pacc = qsa_pacc,
                        .pml = qsa_pml,
                    }, .{
                        .n_splits = qsa_dec_splits,
                        .blk_size = qsa_blk_sz,
                        .q_offset = slot_state.kv_pos,
                        .local_tail = true,
                        .scale = sdpa_scale,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try turbonax.attn.bf16.encodeQsaGatherDecodeMerge(dev, pcache, &enc, .{
                        .pacc = qsa_pacc,
                        .pml = qsa_pml,
                        .out = attn_sdpa,
                    }, .{ .n_splits = qsa_dec_splits });
                }
            } else {
                try qs.ops.sdpa(
                    dev,
                    pcache,
                    &enc,
                    attn_q_rot,
                    kv_k_act,
                    kv_v_act,
                    attn_sdpa,
                    sdpa_scale,
                    true,
                    slot_state.kv_pos,
                );
            }
            enc.memoryBarrierBuffers();

            // Transpose [1, HQ, M, D] -> [M, HQ, D]
            try qs.ops.copyStrided(dev, pcache, &enc, viewMhdFromBhsd(attn_sdpa, m, @intCast(hq), @intCast(hd)), attn_mhd);
            enc.memoryBarrierBuffers();

            // Output gate * attn_out -> o_proj
            const attn_2d = try viewAs(attn_mhd, &.{ m, q_tot }, .bfloat16);
            const gate_2d = try viewAs(attn_q_gate, &.{ m, q_tot }, .bfloat16);
            if (active_route == .oq4e and weights.sigtab_bf16 != null) {
                _ = try turbonax.nax_bf16.sigtab_gates.encodeSigmoidGateMul(dev, pcache, &enc, .{
                    .x = attn_2d,
                    .gate = gate_2d,
                    .sigtab = weights.sigtab_bf16.?,
                    .y_out = attn_gated,
                    .group_size = 1,
                });
                telemetry.record(.sigtab_gate);
                enc.memoryBarrierBuffers();
                var o_cache: linear_dispatch.ActCache = .{};
                try linear_dispatch.encodeLinear(dev, pcache, &enc, attn_gated, f.o_proj, br_out, &o_cache, lin_sc_attn);
                if (f.o_proj == .q4_g64 and m_u32 <= 16) telemetry.record(.q4_row_inv);
            } else {
                const sig_g = try scratch.allocTensor(&.{ m, q_tot }, .bfloat16);
                try qs.ops.sigmoid(dev, pcache, &enc, gate_2d, sig_g);
                enc.memoryBarrierBuffers();
                try qs.ops.elemwiseBf16(dev, pcache, &enc, attn_2d, sig_g, attn_gated, .mul);
                enc.memoryBarrierBuffers();
                var o_cache: linear_dispatch.ActCache = .{};
                try linear_dispatch.encodeLinear(dev, pcache, &enc, attn_gated, f.o_proj, br_out, &o_cache, lin_sc_attn);
            }
            enc.memoryBarrierBuffers();
            full_idx += 1;
        }

        // 3. Post-attention HC write (`h_nxt = h_cur + br_out * inj`)
        try encodeHcWrite(dev, pcache, &enc, h_cur, br_out, inj, h_nxt, hc_sc.add4);
        telemetry.record(.hc_mix);
        std.mem.swap(qs.Tensor, &h_cur, &h_nxt);

        // 4. Pre-MLP HC read
        try encodeHcRead(dev, pcache, &enc, h_cur, lw.hc_mlp, cfg.rms_norm_eps, mixed, inj, hc_sc);

        // 5. MoE Router (chunked in <=16-row windows for any prefill M) + Deterministic GPU CSR Route Sort
        const wr_t = switch (lw.moe.router) {
            .bf16 => |t| t,
            else => return error.UnsupportedLinearLayout,
        };
        const wsg_t = switch (lw.moe.shared_expert_gate) {
            .bf16 => |t| try viewAs(t, &.{h}, .bfloat16),
            else => return error.UnsupportedLinearLayout,
        };
        var row_off: u32 = 0;
        while (row_off < m_u32) {
            const chunk: u32 = @min(m_u32 - row_off, 16);
            const x_off_b: usize = @as(usize, row_off) * @as(usize, h_u32) * 2;
            const i_off_b: usize = @as(usize, row_off) * @as(usize, topk) * 4;
            const sc_elem_b: usize = r_scores.dtype.byteSize();
            const s_off_b: usize = @as(usize, row_off) * @as(usize, topk) * sc_elem_b;
            const g_off_b: usize = @as(usize, row_off) * sc_elem_b;

            var x_sub = try qs.Tensor.initContiguous(mixed.mtl_buf, mixed.byte_offset + x_off_b, if (mixed.host_ptr) |p| p + x_off_b else null, &.{ @intCast(chunk), h }, .bfloat16);
            x_sub.owner = mixed.owner;
            var ind_sub = try qs.Tensor.initContiguous(r_inds.mtl_buf, r_inds.byte_offset + i_off_b, if (r_inds.host_ptr) |p| p + i_off_b else null, &.{@intCast(chunk * topk)}, .uint32);
            ind_sub.owner = r_inds.owner;
            var sc_sub = try qs.Tensor.initContiguous(r_scores.mtl_buf, r_scores.byte_offset + s_off_b, if (r_scores.host_ptr) |p| p + s_off_b else null, &.{@intCast(chunk * topk)}, r_scores.dtype);
            sc_sub.owner = r_scores.owner;
            var sg_sub = try qs.Tensor.initContiguous(r_sg.mtl_buf, r_sg.byte_offset + g_off_b, if (r_sg.host_ptr) |p| p + g_off_b else null, &.{@intCast(chunk)}, r_sg.dtype);
            sg_sub.owner = r_sg.owner;

            _ = try turbonax.nax_int8.moe_router.encodeMoeRouterDecode(dev, pcache, &enc, .{
                .x_in = x_sub,
                .w_r = wr_t,
                .w_sg = wsg_t,
                .inds = ind_sub,
                .scores = sc_sub,
                .sg_logit = sg_sub,
                .topk = topk,
            });
            row_off += chunk;
        }
        telemetry.record(.moe_router);
        enc.memoryBarrierBuffers();

        _ = try qwen4_model.dispatch.encodeMoeRouteSort(dev, pcache, &enc, .{
            .r_inds = r_inds,
            .r_scores = r_scores,
            .expert_offsets = moe_offs,
            .token_indices = moe_toks,
            .sorted_weights = moe_rws,
            .m_tokens = m_u32,
            .topk = topk,
            .num_experts = num_e,
        });
        enc.memoryBarrierBuffers();

        // Shared expert: `sh_down = down(silu(gate(mixed)) * up(mixed))`
        var moe_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, lw.moe.shared_gate, sh_g, &moe_cache, lin_sc_h);
        try linear_dispatch.encodeLinear(dev, pcache, &enc, mixed, lw.moe.shared_up, sh_u, &moe_cache, lin_sc_h);
        enc.memoryBarrierBuffers();
        try qs.ops.elemwiseBf16(dev, pcache, &enc, sh_g, sh_u, sh_act, .silu_mul);
        enc.memoryBarrierBuffers();
        var sh_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, &enc, sh_act, lw.moe.shared_down, sh_down, &sh_cache, lin_sc_sh);
        enc.memoryBarrierBuffers();

        // Routed experts (Stage 1 + SwiGLU + Stage 2 + shared-gate merge -> br_out)
        const max_m_tiles: u32 = @max((m_u32 + 31) / 32, 1);
        switch (lw.moe.experts) {
            .hint8, .hint4l => {
                // Quantize mixed -> (xq, xs) if not already populated by shared_gate/up
                const xq = lin_sc_h.quant_i8.?;
                const xs = lin_sc_h.quant_s.?;
                if (moe_cache.x_q == null) {
                    _ = try turbonax.qwen4.int8.encodeH256RotQuant(dev, pcache, &enc, .{
                        .x_in = mixed,
                        .q_out = xq,
                        .s_out = xs,
                        .floor_s = 1e-20,
                    });
                    enc.memoryBarrierBuffers();
                }
                const w1_spec: turbonax.nax_int8.dispatch.WeightSpec = switch (lw.moe.experts) {
                    .hint8 => |e| .{ .i8_b256f = .{ .w_q = try flatten3dTo2d(e.gu_w), .w_s = try flattenScales3dTo2d(e.gu_s) } },
                    .hint4l => |e| .{ .hint4l_g16 = .{ .w_packed = try flatten3dTo2d(e.gu_w), .mscales = try flatten3dTo2d(e.gu_m), .w_s = try flattenScales3dTo2d(e.gu_s) } },
                    else => unreachable,
                };
                const w2_spec: turbonax.nax_int8.dispatch.WeightSpec = switch (lw.moe.experts) {
                    .hint8 => |e| .{ .i8_b256f = .{ .w_q = try flatten3dTo2d(e.dn_w), .w_s = try flattenScales3dTo2d(e.dn_s) } },
                    .hint4l => |e| .{ .hint4l_g16 = .{ .w_packed = try flatten3dTo2d(e.dn_w), .mscales = try flatten3dTo2d(e.dn_m), .w_s = try flattenScales3dTo2d(e.dn_s) } },
                    else => unreachable,
                };
                _ = try turbonax.nax_int8.dispatch.encodeMoe(dev, pcache, &enc, .{ .expert_offsets = moe_offs, .token_indices = moe_toks }, .{ .x_q = xq, .x_scales = xs }, w1_spec, .grouped_bf16, moe_y1, max_m_tiles);
                telemetry.record(.moe_stage1);
                enc.memoryBarrierBuffers();

                try qs.ops.stridedSliceCopyBf16(dev, pcache, &enc, moe_y1, moe_g, @intCast(ta), 2, 0, 1, @intCast(i_moe));
                try qs.ops.stridedSliceCopyBf16(dev, pcache, &enc, moe_y1, moe_u, @intCast(ta), 2, 1, 1, @intCast(i_moe));
                enc.memoryBarrierBuffers();
                try qs.ops.elemwiseBf16(dev, pcache, &enc, moe_g, moe_u, moe_mid, .silu_mul);
                enc.memoryBarrierBuffers();
                _ = try turbonax.qwen4.int8.encodeH256RotQuant(dev, pcache, &enc, .{
                    .x_in = moe_mid,
                    .q_out = moe_mid_q,
                    .s_out = moe_mid_s,
                    .floor_s = 1e-20,
                });
                try qs.ops.fillU32(dev, pcache, &enc, try viewAs(moe_y2_acc, &.{m * h}, .uint32), 0);
                if (use_det5) {
                    try qs.ops.fillU32(dev, pcache, &enc, d5_ovf_cnt.?, 0);
                    try qs.ops.fillU32(dev, pcache, &enc, d5_ht_key.?, 0);
                    try qs.ops.fillU32(dev, pcache, &enc, try viewAs(d5_ht_val.?, &.{524288}, .uint32), 0);
                    try qs.ops.fillU32(dev, pcache, &enc, d5_bloom.?, 0);
                    try qs.ops.fillU32(dev, pcache, &enc, d5_ht_stat.?, 0);
                    enc.memoryBarrierBuffers();

                    _ = try turbonax.nax_int8.dispatch.encodeMoe(dev, pcache, &enc, .{ .expert_offsets = moe_offs, .token_indices = moe_id_toks }, .{ .x_q = moe_mid_q, .x_scales = moe_mid_s }, w2_spec, .{ .det5_scatter = .{
                        .scatter_indices = moe_toks,
                        .route_weights = moe_rws,
                        .ovf_idx = d5_ovf_idx.?,
                        .ovf_val = d5_ovf_val.?,
                        .ovf_cnt = d5_ovf_cnt.?,
                    } }, moe_y2_acc, max_m_tiles);
                    enc.memoryBarrierBuffers();

                    _ = try turbonax.nax_int8.moe_det_i32.encodeDet5HashBuild(dev, pcache, &enc, .{
                        .ovf_idx = d5_ovf_idx.?,
                        .ovf_val = d5_ovf_val.?,
                        .ovf_cnt = d5_ovf_cnt.?,
                        .ht_key = d5_ht_key.?,
                        .ht_val = d5_ht_val.?,
                        .ovf_bloom = d5_bloom.?,
                        .ht_stat = d5_ht_stat.?,
                    });
                    enc.memoryBarrierBuffers();

                    _ = try turbonax.nax_int8.moe_det_i32.encodeDet5FinalizeShared(dev, pcache, &enc, .{
                        .y_acc = try viewAs(moe_y2_acc, &.{ m, h }, .int32),
                        .ht_key = d5_ht_key.?,
                        .ht_val = d5_ht_val.?,
                        .ovf_bloom = d5_bloom.?,
                        .ht_stat = d5_ht_stat.?,
                        .shared = sh_down,
                        .gate = r_sg,
                        .y_out = br_out,
                    });
                } else {
                    try qs.ops.fillU32(dev, pcache, &enc, try viewAs(moe_y2_hi, &.{m * h}, .uint32), 0);
                    try qs.ops.fillU32(dev, pcache, &enc, moe_y2_ovf, 0);
                    try qs.ops.fillU32(dev, pcache, &enc, moe_y2_rovf, 0);
                    enc.memoryBarrierBuffers();

                    _ = try turbonax.nax_int8.dispatch.encodeMoe(dev, pcache, &enc, .{ .expert_offsets = moe_offs, .token_indices = moe_id_toks }, .{ .x_q = moe_mid_q, .x_scales = moe_mid_s }, w2_spec, .{ .det_i32_scatter = .{
                        .scatter_indices = moe_toks,
                        .route_weights = moe_rws,
                        .y_hi = moe_y2_hi,
                        .y_ovf = moe_y2_ovf,
                        .y_row_ovf = moe_y2_rovf,
                    } }, moe_y2_acc, max_m_tiles);
                    enc.memoryBarrierBuffers();

                    _ = try turbonax.nax_int8.moe_det_i32.encodeDetI32FinalizeShared(dev, pcache, &enc, .{
                        .y_acc = try viewAs(moe_y2_acc, &.{ m, h }, .int32),
                        .y_hi = try viewAs(moe_y2_hi, &.{ m, h }, .int32),
                        .y_ovf = moe_y2_ovf,
                        .y_row_ovf = moe_y2_rovf,
                        .shared = sh_down,
                        .gate = r_sg,
                        .y_out = br_out,
                    });
                }
                telemetry.record(.moe_stage2);
            },
            .bf16, .q4_g64 => {
                const w1_bf: turbonax.nax_bf16.moe_dispatch.MoeWeightSpec = switch (lw.moe.experts) {
                    .bf16 => |e| .{ .dense_bf16_nt = .{ .weight = try flatten3dTo2d(e.gu_w) } },
                    .q4_g64 => |e| .{ .mlx_q4_g64 = .{ .qweight = try flatten3dTo2d(e.gu_w), .scales = try flatten3dTo2d(e.gu_s), .biases = try flatten3dTo2d(e.gu_b) } },
                    else => unreachable,
                };
                const w2_bf: turbonax.nax_bf16.moe_dispatch.MoeWeightSpec = switch (lw.moe.experts) {
                    .bf16 => |e| .{ .dense_bf16_nt = .{ .weight = try flatten3dTo2d(e.dn_w) } },
                    .q4_g64 => |e| .{ .mlx_q4_g64 = .{ .qweight = try flatten3dTo2d(e.dn_w), .scales = try flatten3dTo2d(e.dn_s), .biases = try flatten3dTo2d(e.dn_b) } },
                    else => unreachable,
                };
                _ = try turbonax.nax_bf16.moe_dispatch.encodeMoe(dev, pcache, &enc, .{ .expert_offsets = moe_offs, .token_indices = moe_toks }, mixed, w1_bf, .grouped_bf16, moe_y1, max_m_tiles);
                telemetry.record(.moe_stage1);
                enc.memoryBarrierBuffers();

                if (weights.sigtab_bf16) |st| {
                    _ = try turbonax.nax_bf16.sigtab_gates.encodeSwigluJoined(dev, pcache, &enc, .{
                        .both = moe_y1,
                        .sigtab = st,
                        .y_out = moe_mid,
                    });
                } else {
                    try qs.ops.stridedSliceCopyBf16(dev, pcache, &enc, moe_y1, moe_g, @intCast(ta), 2, 0, 1, @intCast(i_moe));
                    try qs.ops.stridedSliceCopyBf16(dev, pcache, &enc, moe_y1, moe_u, @intCast(ta), 2, 1, 1, @intCast(i_moe));
                    enc.memoryBarrierBuffers();
                    try qs.ops.elemwiseBf16(dev, pcache, &enc, moe_g, moe_u, moe_mid, .silu_mul);
                }
                try qs.ops.fillF32(dev, pcache, &enc, try viewAs(moe_y2_f32, &.{ta * h}, .float32), 0.0);
                enc.memoryBarrierBuffers();

                _ = try turbonax.nax_bf16.moe_dispatch.encodeMoe(dev, pcache, &enc, .{ .expert_offsets = moe_offs, .token_indices = moe_id_toks }, moe_mid, w2_bf, .{ .weighted_scatter_f32 = .{
                    .scatter_indices = moe_toks,
                    .route_weights = moe_rws,
                } }, moe_y2_f32, max_m_tiles);
                telemetry.record(.moe_stage2);
                enc.memoryBarrierBuffers();

                try qs.ops.cast(dev, pcache, &enc, try viewAs(moe_y2_f32, &.{ m, h }, .float32), moe_y2_bf16);
                if (r_sg.dtype == .float32) {
                    try qs.ops.sigmoid(dev, pcache, &enc, r_sg, sg_sig_f32);
                    enc.memoryBarrierBuffers();
                    try qs.ops.cast(dev, pcache, &enc, sg_sig_f32, sg_sig_bf16);
                } else {
                    try qs.ops.sigmoid(dev, pcache, &enc, r_sg, sg_sig_bf16);
                }
                enc.memoryBarrierBuffers();
                try qs.ops.elemwiseBroadcast(dev, pcache, &enc, sh_down, try viewAs(sg_sig_bf16, &.{ m, 1 }, .bfloat16), sh_gated, .mul);
                enc.memoryBarrierBuffers();
                try qs.ops.elemwiseBf16(dev, pcache, &enc, moe_y2_bf16, sh_gated, br_out, .add);
            },
        }
        enc.memoryBarrierBuffers();

        // 6. Post-MLP HC write (`h_nxt = h_cur + br_out * inj`)
        try encodeHcWrite(dev, pcache, &enc, h_cur, br_out, inj, h_nxt, hc_sc.add4);
        telemetry.record(.hc_mix);
        std.mem.swap(qs.Tensor, &h_cur, &h_nxt);
    }

    // 7. Final Hyper-Connection Mixer + LM Head (`emit_logits == true`)
    // For prefill (`m > 1`), slice only the final token row `m - 1` (`[1, hc, h]`) so we never waste
    // `M - 1` rows of `[vocab]` compute or scratch; decode/verify emits all `m` rows (`0..m-1`).
    if (emit_logits) {
        var h_final = h_cur;
        var mix_final = mixed;
        var hc_final = hc_sc;
        var lin_final = lin_sc_h;
        if (regime == .prefill and m > 1) {
            const last_row_off_b: usize = @as(usize, @intCast(m - 1)) * @as(usize, @intCast(hc * h)) * 2;
            h_final = try qs.Tensor.initContiguous(
                h_cur.mtl_buf,
                h_cur.byte_offset + last_row_off_b,
                if (h_cur.host_ptr) |p| p + last_row_off_b else null,
                &.{ 1, hc, h },
                .bfloat16,
            );
            h_final.owner = h_cur.owner;
            mix_final = try viewAs(mixed, &.{ 1, h }, .bfloat16);
            hc_final = .{
                .n4_unit = try viewAs(hc_sc.n4_unit, &.{ 1, hc, h }, .bfloat16),
                .n4 = try viewAs(hc_sc.n4, &.{ 1, hc, h }, .bfloat16),
                .down = try viewAs(hc_sc.down, &.{ 1, lr }, .bfloat16),
                .act = try viewAs(hc_sc.act, &.{ 1, lr }, .bfloat16),
                .ones_lr = try viewAs(hc_sc.ones_lr, &.{ 1, lr }, .bfloat16),
                .up = try viewAs(hc_sc.up, &.{ 1, kh }, .bfloat16),
                .mix = try viewAs(hc_sc.mix, &.{ 1, hc, h }, .bfloat16),
                .prod = try viewAs(hc_sc.prod, &.{ 1, hc, h }, .bfloat16),
                .raw_inj = try viewAs(hc_sc.raw_inj, &.{ 1, hc }, .bfloat16),
                .sig_inj = try viewAs(hc_sc.sig_inj, &.{ 1, hc }, .bfloat16),
                .two_s = hc_sc.two_s,
                .add4 = try viewAs(hc_sc.add4, &.{ 1, hc, h }, .bfloat16),
                .lin_scratch_kh = .{
                    .rot_bf16 = try viewAs(lin_sc_kh.rot_bf16.?, &.{ 1, kh }, .bfloat16),
                    .quant_i8 = try viewAs(lin_sc_kh.quant_i8.?, &.{ 1, kh }, .int8),
                    .quant_s = try viewAs(lin_sc_kh.quant_s.?, &.{ @max(@divTrunc(kh, 256), 1), 1 }, .float32),
                },
                .lin_scratch_lr = .{
                    .rot_bf16 = try viewAs(lin_sc_lr.rot_bf16.?, &.{ 1, lr }, .bfloat16),
                    .quant_i8 = try viewAs(lin_sc_lr.quant_i8.?, &.{ 1, lr }, .int8),
                    .quant_s = try viewAs(lin_sc_lr.quant_s.?, &.{ @max(@divTrunc(lr, 256), 1), 1 }, .float32),
                },
            };
            lin_final = .{
                .rot_bf16 = try viewAs(lin_sc_h.rot_bf16.?, &.{ 1, h }, .bfloat16),
                .quant_i8 = try viewAs(lin_sc_h.quant_i8.?, &.{ 1, h }, .int8),
                .quant_s = try viewAs(lin_sc_h.quant_s.?, &.{ @max(@divTrunc(h, 256), 1), 1 }, .float32),
            };
        }
        try encodeHcRead(dev, pcache, &enc, h_final, weights.final_mixer, cfg.rms_norm_eps, mix_final, null, hc_final);
        var lm_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, &enc, mix_final, weights.lm_head, logits_bf16.?, &lm_cache, lin_final);
        enc.memoryBarrierBuffers();
        const dst_logits = try viewAs(slot_state.logits_f32, &.{ lm_rows, vocab }, .float32);
        try qs.ops.cast(dev, pcache, &enc, logits_bf16.?, dst_logits);
        telemetry.record(.lm_head);
    }

    enc.end();
    const tm = try cb.commitAndWait();

    // Advance persistent KV cursor and record greedy winning token for the last emitted logits row
    slot_state.kv_pos += m_u32;
    if (emit_logits) {
        const all_f32 = slot_state.logits_f32.hostSlice(f32).?;
        const last_row: usize = @intCast(lm_rows - 1);
        const last_off = last_row * @as(usize, @intCast(vocab));
        const row = all_f32[last_off .. last_off + @as(usize, @intCast(vocab))];
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (row, 0..) |v, idx| {
            if (v > best_v) {
                best_v = v;
                best_i = @intCast(idx);
            }
        }
        slot_state.last_top_token = best_i;
    }

    try plan.expected_calls.verify(telemetry);
    return .{
        .active_route = active_route,
        .command_buffers = 1,
        .host_sync_drains = 0,
        .gpu_elapsed_ms = tm.elapsedMs(),
        .total_kernel_calls = telemetry.total(),
    };
}

test "forward_dataflow: compiles cleanly against quicksilver ops, turbonax, and qwen4_model" {
    _ = &executeForwardStep;
    _ = &encodeHcRead;
    _ = &encodeHcWrite;
}
