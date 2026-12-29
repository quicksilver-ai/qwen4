// SPDX-License-Identifier: Apache-2.0
//! Single-CommandBuffer (`cmd_bufs == 1`, zero `syncAll`/`commitAndWait` drains)
//! per-step execution plan, exact scratch-arena byte sizing, and fail-closed
//! hot-path `CallTelemetry` expectations for BOTH `routes/hint8` and `routes/oq4e`.

const std = @import("std");
const config = @import("../config.zig");
const route = @import("../route.zig");
const telemetry = @import("../shared/call_telemetry.zig");

pub const ExecRegime = enum(u8) {
    prefill,
    decode_batch,
    tree_verify,
};

pub const ExpectedCallFloor = struct {
    ple_gather: u64 = 0,
    hc_mix: u64 = 0,
    gdn_step: u64 = 0,
    qsa_attn: u64 = 0,
    kv_append: u64 = 0,
    moe_router: u64 = 0,
    moe_stage1: u64 = 0,
    moe_stage2: u64 = 0,
    lm_head: u64 = 0,
    sigtab_gate: u64 = 0,
    q4_row_inv: u64 = 0,

    pub fn verify(self: ExpectedCallFloor, t: *const telemetry.CallTelemetry) error{InsufficientHotPathCalls}!void {
        if (self.ple_gather > 0) try t.requireAtLeast(.ple_gather, self.ple_gather);
        if (self.hc_mix > 0) try t.requireAtLeast(.hc_mix, self.hc_mix);
        if (self.gdn_step > 0) try t.requireAtLeast(.gdn_step, self.gdn_step);
        if (self.qsa_attn > 0) try t.requireAtLeast(.qsa_attn, self.qsa_attn);
        if (self.kv_append > 0) try t.requireAtLeast(.kv_append, self.kv_append);
        if (self.moe_router > 0) try t.requireAtLeast(.moe_router, self.moe_router);
        if (self.moe_stage1 > 0) try t.requireAtLeast(.moe_stage1, self.moe_stage1);
        if (self.moe_stage2 > 0) try t.requireAtLeast(.moe_stage2, self.moe_stage2);
        if (self.lm_head > 0) try t.requireAtLeast(.lm_head, self.lm_head);
        if (self.sigtab_gate > 0) try t.requireAtLeast(.sigtab_gate, self.sigtab_gate);
        if (self.q4_row_inv > 0) try t.requireCombinedAtLeast(.q4_row_inv, .affine_small_m, self.q4_row_inv);
    }
};

pub const StepExecutionPlan = struct {
    active_route: route.ActiveRoute,
    regime: ExecRegime,
    tokens_in_step: u32,
    /// Hard architectural invariant: every forward step encodes into ONE active CommandBuffer.
    command_buffers: u32 = 1,
    /// Hard architectural invariant: zero mid-step `syncAll`/`commitAndWait` drains.
    host_sync_drains: u32 = 0,
    /// Exact scratch arena bytes computed from real intermediate dtypes (including F32 MoE accumulators).
    scratch_bytes: u64,
    /// Minimum required hot-path kernel call counts per step (fail-closed exit telemetry gate).
    expected_calls: ExpectedCallFloor,
};

fn alignUp(v: u64, align_bytes: u64) u64 {
    return (v + align_bytes - 1) & ~(align_bytes - 1);
}

/// Computes the exact single-CommandBuffer execution plan, scratch-arena size, and
/// fail-closed expected kernel call counts for a Qwen4 forward step.
pub fn planStep(
    cfg: config.Config,
    active_route: route.ActiveRoute,
    regime: ExecRegime,
    tokens_in_step: u32,
    emit_logits: bool,
) error{InvalidTokenCount}!StepExecutionPlan {
    if (tokens_in_step == 0) return error.InvalidTokenCount;

    var full_layers: u64 = 0;
    var gdn_layers: u64 = 0;
    for (0..cfg.num_hidden_layers) |li| {
        if (cfg.isFullAttnLayer(@intCast(li))) {
            full_layers += 1;
        } else {
            gdn_layers += 1;
        }
    }

    const m: u64 = tokens_in_step;
    const h: u64 = cfg.hidden_size;
    const hc: u64 = @max(@as(u64, cfg.hc_count), 1);
    const num_e: u64 = cfg.num_experts;
    const top_k: u64 = cfg.num_experts_per_tok;
    const i_moe: u64 = cfg.moe_intermediate_size;
    const is_moe = cfg.isMoe();

    // Real intermediate dtype sizing (never under-sizing prefill F32 MoE scatter/combine!):
    // - HC residual streams: `[M, HC, H]` bf16 (2 B) x 2 ping-pong buffers
    const hc_bytes = alignUp(2 * m * hc * h * 2, 4096);
    // - Attention/GDN scratch: QKV + attn_out (`[M, 4*H]` bf16) + F32 router logits (`[M, E]` f32)
    const attn_bytes = alignUp(m * h * 4 * 2 + m * num_e * 4, 4096);
    // - MoE grouped scratch: `[M * topk, 2 * I]` bf16 + F32 gated/combine (`[M * topk, I]` f32 + `[M, H]` f32)
    const moe_bytes: u64 = if (is_moe)
        alignUp(m * top_k * (2 * i_moe * 2 + i_moe * 4) + m * h * 4, 4096)
    else
        alignUp(m * @max(@as(u64, cfg.shared_expert_intermediate_size), h * 4) * 4, 4096);
    // - Route-specific activation scratch (HINT8: x_q `[M, H]` i8 + x_s `[H/256, M]` f32 + x_rot `[M, H]` bf16)
    const route_extra: u64 = switch (active_route) {
        .hint8 => alignUp(m * h * 3 + (h / 256) * m * 4, 4096),
        .oq4e => alignUp(m * h * 2, 4096),
        // RDNA GGUF: 40-byte Q8_1 activations (`m * (h/32) * 40`) + 64 KiB `einfo` worklists + slot tables.
        .rdna_gguf => alignUp(m * (h / 32) * 40 + 65536 + m * top_k * 12, 4096),
        // CUDA Basalt NVFP4: per-row INT8/FP8 activation planes + zero-drain MoE plan buffers.
        .cuda_basalt => alignUp(m * h * 2 + m * top_k * 16 + 65536, 4096),
    };
    // - Logits / block-argmax scratch (prefill only computes final-token logits; decode/verify computes all M rows)
    const logits_rows: u64 = if (regime == .prefill) 1 else m;
    const logits_bytes: u64 = if (emit_logits)
        alignUp(logits_rows * @as(u64, cfg.vocab_size) * 4, 4096)
    else
        0;

    const total_scratch = hc_bytes + attn_bytes + moe_bytes + route_extra + logits_bytes + (2 * 1024 * 1024);

    const is_decode_or_verify = (regime == .decode_batch or regime == .tree_verify);
    const uses_q4_row_inv = (active_route == .oq4e) and cfg.affine.enabled and cfg.affine.bits == 4 and is_decode_or_verify and tokens_in_step <= 16;

    const expected: ExpectedCallFloor = .{
        .ple_gather = if (cfg.has_ple) 1 else 0,
        .hc_mix = @as(u64, cfg.num_hidden_layers) * 2,
        .gdn_step = gdn_layers,
        .qsa_attn = full_layers,
        .kv_append = full_layers,
        .moe_router = if (is_moe) @as(u64, cfg.num_hidden_layers) else 0,
        .moe_stage1 = if (is_moe) @as(u64, cfg.num_hidden_layers) else 0,
        .moe_stage2 = if (is_moe) @as(u64, cfg.num_hidden_layers) else 0,
        .lm_head = if (emit_logits) 1 else 0,
        .sigtab_gate = if (active_route == .oq4e) full_layers + gdn_layers else 0,
        .q4_row_inv = if (uses_q4_row_inv) @as(u64, cfg.num_hidden_layers) else 0,
    };

    return .{
        .active_route = active_route,
        .regime = regime,
        .tokens_in_step = tokens_in_step,
        .command_buffers = 1,
        .host_sync_drains = 0,
        .scratch_bytes = total_scratch,
        .expected_calls = expected,
    };
}
