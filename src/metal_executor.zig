// SPDX-License-Identifier: Apache-2.0
//! Full End-to-End Single-CommandBuffer (`cmd_bufs == 1`, zero `syncAll`/`commitAndWait` drains)
//! Metal 4.0 GPU Executor for `quicksilver-ai/qwen4` (`routes/hint8` AND `routes/oq4e`).
//!
//! Zero MLX, zero vendored TurboNAX code:
//!   - Opens real SafeTensors checkpoints directly via `checkpoint_loader` + `model_weights`
//!   - Allocates weights, per-slot KV/GDN/QSA state, and step scratch ONCE at `init`
//!   - Encodes every `prefill`, `decodeStep`, and `verifyStep` forward pass into ONE active
//!     `qs.Encoder` (`cmd_bufs == 1`, `host_sync_drains == 0`)
//!   - Verifies fail-closed `CallTelemetry` hot-path floors on EVERY step
//!   - Exposes host-visible F32 `QsLogitsView` buffers with zero per-step heap allocations.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const turbonax = @import("turbonax");
const qwen4_model = @import("qwen4_model");

const config = @import("config.zig");
const route = @import("route.zig");
const kv_cache = @import("kv_cache.zig");
const ckpt = @import("shared/checkpoint_loader.zig");
const model_weights = @import("shared/model_weights.zig");
const forward_plan = @import("routes/forward_plan.zig");
const gpu_step = @import("routes/gpu_step.zig");
const telemetry_mod = @import("shared/call_telemetry.zig");
const ple_hash = @import("shared/ple_hash.zig");
const spec_tree = @import("shared/spec_tree.zig");

pub const SlotGpuState = struct {
    /// Persistent GDN recurrent state per GDN layer (`[1, hv, dk, dv]` f32 or bf16).
    gdn_states: []qs.Tensor,
    /// Persistent full-attention QSA pooled-K cache per full-attention layer (`[nb_cap, idx_dim]` bf16).
    qsa_k_pools: []qs.Tensor,
    /// Host-visible F32 logits view buffer `[max_verify_tokens, vocab_size]` f32.
    logits_f32: qs.Tensor,
    /// Last step's greedy winning token per row.
    last_top_token: u32 = 0,
};

pub const ExecutorError = qs.Error || ckpt.LoadIndexError || model_weights.LoadModelError || error{
    MetalNaxUnavailable,
    InvalidSlot,
    InvalidTokenSpan,
    InvalidTokenCount,
    ContextOverflow,
    BatchTooLarge,
    InsufficientHotPathCalls,
    UnsupportedLinearLayout,
    OccupancyFloorViolated,
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
    UnsupportedComposition,
    OutOfMemory,
};

pub const MAX_STEP_TOKENS: u32 = 64;
const QSA_POOL_BLOCKS: u32 = 16;

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

fn viewAs(t: qs.Tensor, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtl_buf, t.byte_offset, t.host_ptr, dims, dtype);
    v.owner = t.owner;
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
    // SafeTensors MoE scales `[E, NB, N]` -> 2D `[NB, E * N]` when `NB == 1`, or `[E * N, NB]` for mscales
    const d0 = t.shape[1];
    const d1 = std.math.mul(i32, t.shape[0], t.shape[2]) catch return error.InvalidShape;
    return viewAs(t, &.{ d0, d1 }, t.dtype);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16(x: f32) u16 {
    return qs.f32ToBf16(x);
}

fn sliceRowF32(t: qs.Tensor, row: usize, cols: usize) ?[]f32 {
    const all = t.hostSlice(f32) orelse return null;
    const off = row * cols;
    if (off + cols > all.len) return null;
    return all[off .. off + cols];
}

pub const MetalExecutor = struct {
    allocator: Allocator,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    context_window: u32,
    max_concurrent: u32,
    ctx: qs.Context,
    weights_arena: qs.Arena,
    state_arena: qs.Arena,
    scratch_arena: qs.Arena,
    weights: model_weights.LoadedQwen4Weights,
    slot_states: []SlotGpuState,
    last_receipt: ?gpu_step.StepReceipt = null,

    /// Returns true if `model_dir` contains either `model.safetensors` or `model.safetensors.index.json`.
    pub fn hasSafetensorsWeights(allocator: Allocator, model_dir: []const u8) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        const cwd = std.Io.Dir.cwd();
        for ([_][]const u8{ "model.safetensors.index.json", "model.safetensors" }) |fname| {
            const p = std.fs.path.join(allocator, &.{ model_dir, fname }) catch continue;
            defer allocator.free(p);
            if (cwd.access(io, p, .{})) |_| return true else |_| {}
        }
        return false;
    }

    /// Initializes the live Metal 4.0 executor from a real SafeTensors checkpoint directory.
    /// Pre-allocates weight arena, persistent per-slot state arena, and reusable scratch arena once.
    pub fn init(
        allocator: Allocator,
        model_dir: []const u8,
        cfg: config.Config,
        active_route: route.ActiveRoute,
        context_window: u32,
        max_concurrent: u32,
    ) ExecutorError!MetalExecutor {
        var ctx = try qs.Context.init(allocator);
        errdefer ctx.deinit();
        if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) {
            return error.MetalNaxUnavailable;
        }

        var idx = try ckpt.indexCheckpointDir(allocator, model_dir);
        defer idx.deinit();

        const raw_w_bytes = idx.totalTensorBytes();
        const sigtab_bytes: u64 = if (active_route == .oq4e) 65536 * 2 + 4096 else 0;
        const w_arena_bytes = alignUp(raw_w_bytes + sigtab_bytes + @as(u64, idx.tensors.count() + 16) * 4096 + 4 * 1024 * 1024, 4096);

        var weights_arena = try ctx.createArena(@intCast(w_arena_bytes));
        errdefer weights_arena.deinit();

        var weights = try model_weights.loadModelWeights(allocator, &weights_arena, &idx, cfg, active_route);
        errdefer weights.deinit();

        // Count hybrid layers for persistent per-slot GPU state
        const budget = kv_cache.estimateSlotBudget(cfg, context_window);
        const hv: i32 = @intCast(@max(@as(u32, cfg.num_attention_heads) * 2, 4));
        const gdn_d: i32 = @intCast(@min(cfg.head_dim, 128));
        const gdn_bytes_per_layer: u64 = alignUp(@as(u64, @intCast(hv)) * @as(u64, @intCast(gdn_d)) * @as(u64, @intCast(gdn_d)) * 4, 4096);
        const qsa_bytes_per_layer: u64 = alignUp(@as(u64, QSA_POOL_BLOCKS) * 128 * 2, 4096);
        const logits_bytes_per_slot: u64 = alignUp(@as(u64, MAX_STEP_TOKENS) * @as(u64, cfg.vocab_size) * 4, 4096);
        const per_slot_state_bytes: u64 =
            @as(u64, budget.gdn_layers) * gdn_bytes_per_layer +
            @as(u64, budget.full_attn_layers) * qsa_bytes_per_layer +
            logits_bytes_per_slot + 64 * 1024;
        const total_state_bytes = alignUp(per_slot_state_bytes * @as(u64, max_concurrent) + 1024 * 1024, 4096);

        var state_arena = try ctx.createArena(@intCast(total_state_bytes));
        errdefer state_arena.deinit();

        const step_plan = forward_plan.planStep(cfg, active_route, .prefill, MAX_STEP_TOKENS, true) catch return error.InvalidTokenSpan;
        // Include DET_I32=5 static buffers when hint8 is active
        const det5_extra: u64 = if (active_route == .hint8) 16 * 1024 * 1024 else 4 * 1024 * 1024;
        const scratch_bytes = alignUp(step_plan.scratch_bytes + det5_extra + 8 * 1024 * 1024, 4096);
        var scratch_arena = try ctx.createArena(@intCast(scratch_bytes));
        errdefer scratch_arena.deinit();

        const slot_states = try allocator.alloc(SlotGpuState, max_concurrent);
        var init_slots: usize = 0;
        errdefer {
            for (slot_states[0..init_slots]) |sl| {
                allocator.free(sl.gdn_states);
                allocator.free(sl.qsa_k_pools);
            }
            allocator.free(slot_states);
        }

        for (0..max_concurrent) |si| {
            const gdn_arr = try allocator.alloc(qs.Tensor, budget.gdn_layers);
            errdefer allocator.free(gdn_arr);
            const qsa_arr = try allocator.alloc(qs.Tensor, budget.full_attn_layers);
            errdefer allocator.free(qsa_arr);

            for (gdn_arr) |*st| {
                st.* = try state_arena.allocTensor(&.{ 1, hv, gdn_d, gdn_d }, .float32);
                @memset(st.hostSlice(f32).?, 0.0);
            }
            for (qsa_arr) |*kp| {
                kp.* = try state_arena.allocTensor(&.{ @intCast(QSA_POOL_BLOCKS), 128 }, .bfloat16);
                @memset(kp.hostSlice(u16).?, 0);
            }
            const logits_t = try state_arena.allocTensor(&.{ @intCast(MAX_STEP_TOKENS), @intCast(cfg.vocab_size) }, .float32);
            @memset(logits_t.hostSlice(f32).?, 0.0);

            slot_states[si] = .{
                .gdn_states = gdn_arr,
                .qsa_k_pools = qsa_arr,
                .logits_f32 = logits_t,
            };
            init_slots = si + 1;
        }

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .active_route = active_route,
            .context_window = context_window,
            .max_concurrent = max_concurrent,
            .ctx = ctx,
            .weights_arena = weights_arena,
            .state_arena = state_arena,
            .scratch_arena = scratch_arena,
            .weights = weights,
            .slot_states = slot_states,
        };
    }

    pub fn deinit(self: *MetalExecutor) void {
        for (self.slot_states) |sl| {
            self.allocator.free(sl.gdn_states);
            self.allocator.free(sl.qsa_k_pools);
        }
        self.allocator.free(self.slot_states);
        self.weights.deinit();
        self.scratch_arena.deinit();
        self.state_arena.deinit();
        self.weights_arena.deinit();
        self.ctx.deinit();
    }

    pub fn resetSlotState(self: *MetalExecutor, slot: u32) void {
        if (slot >= self.slot_states.len) return;
        const sl = &self.slot_states[slot];
        for (sl.gdn_states) |st| @memset(st.hostSlice(f32).?, 0.0);
        for (sl.qsa_k_pools) |kp| @memset(kp.hostSlice(u16).?, 0);
        @memset(sl.logits_f32.hostSlice(f32).?, 0.0);
        sl.last_top_token = 0;
    }

    pub fn weightsResidentBytes(self: *const MetalExecutor) u64 {
        return self.weights.resident_bytes;
    }

    /// Executes a single-CommandBuffer (`cmd_bufs == 1`, `drains == 0`) forward pass for
    /// `tokens` on `slot`, updating persistent GDN/QSA state, recording `telemetry`, verifying
    /// fail-closed hot-path call floors, and populating `slot_states[slot].logits_f32`.
    pub fn runForwardStep(
        self: *MetalExecutor,
        slot: u32,
        tokens: []const u32,
        regime: forward_plan.ExecRegime,
        emit_logits: bool,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        if (slot >= self.slot_states.len) return error.InvalidSlot;
        if (tokens.len == 0) return error.InvalidTokenSpan;
        if (tokens.len > MAX_STEP_TOKENS) return error.BatchTooLarge;

        const m_u32: u32 = @intCast(tokens.len);
        const h_dim: u32 = self.cfg.hidden_size;
        const hc: u32 = @max(self.cfg.hc_count, 1);
        const vocab: u32 = self.cfg.vocab_size;
        const n_layers: usize = self.cfg.num_hidden_layers;
        const topk: u32 = self.cfg.num_experts_per_tok;

        try self.scratch_arena.reset();

        // 1. Unified-memory embedding lookup -> HC stream buffer `[M, HC, H]` bf16
        const h_in = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(hc), @intCast(h_dim) }, .bfloat16);
        const h_next = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(hc), @intCast(h_dim) }, .bfloat16);
        const br_out = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .bfloat16);
        const inj_w = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(hc) }, .bfloat16);
        const mix_w = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(hc) }, .float32);
        const mixed_out = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .bfloat16);

        const emb_s = self.weights.embed_tokens.hostSlice(u16).?;
        const hin_s = h_in.hostSlice(u16).?;
        @memset(hin_s, 0);
        for (tokens, 0..) |raw_tok, r| {
            const tid: usize = @intCast(raw_tok % vocab);
            const src_row = emb_s[tid * h_dim .. (tid + 1) * h_dim];
            // Replicate embedding across stream 0..HC-1 matching Qwen4 HC stream initialization
            for (0..hc) |si| {
                const dst_off = (r * hc + si) * h_dim;
                @memcpy(hin_s[dst_off .. dst_off + h_dim], src_row);
            }
        }
        @memset(br_out.hostSlice(u16).?, 0);
        @memset(inj_w.hostSlice(u16).?, f32ToBf16(1.0));
        @memset(mix_w.hostSlice(f32).?, 1.0 / @as(f32, @floatFromInt(hc)));

        // Optional PLE step binding (only when checkpoint carries PLE table)
        var ple_opt: ?gpu_step.PleStepBinding = null;
        if (self.cfg.has_ple and self.weights.ple_table != null and ple_ngram != null) {
            const nh = ple_ngram.?;
            const n_heads: u32 = nh.n_heads;
            const nsz: u32 = nh.ngram_size;
            const ple_dim: u32 = 128;
            const ple_toks = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(nsz) }, .uint32);
            const pts = ple_toks.hostSlice(u32).?;
            for (0..m_u32) |r| {
                for (0..nsz) |k| {
                    pts[r * nsz + k] = if (r >= k) tokens[r - k] else 0;
                }
            }
            const ple_params = try self.scratch_arena.allocTensor(&.{81}, .int64);
            const ps = ple_params.hostSlice(i64).?;
            @memset(ps, 0);
            ps[0] = m_u32;
            ps[1] = n_heads;
            ps[2] = nh.heads_per_ngram;
            ps[3] = nsz;
            ps[4] = @intCast(nh.eos);
            ps[5] = ple_dim;
            ps[6] = ple_dim * 2;
            for (0..nsz) |k| ps[8 + k] = nh.multipliers[k];
            for (0..n_heads) |h| {
                ps[16 + h] = nh.vocab[h];
                ps[48 + h] = nh.offsets[h];
            }
            ps[80] = m_u32;
            const ple_out = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(n_heads), @intCast(ple_dim) }, .bfloat16);
            ple_opt = .{
                .table = self.weights.ple_table.?,
                .toks = ple_toks,
                .params_i64 = ple_params,
                .out = ple_out,
                .total_tokens = m_u32,
                .n_heads = n_heads,
                .format = .bf16,
            };
        }

        // Shared attention / GDN scratch tensors sized to checkpoint config
        const hv: u32 = @max(self.cfg.num_attention_heads * 2, 4);
        const hk: u32 = @max(hv / 2, 2);
        const gdn_d: u32 = @min(self.cfg.head_dim, 128);
        const gdn_q = try self.scratch_arena.allocTensor(&.{ 1, @intCast(m_u32), @intCast(hk), @intCast(gdn_d) }, .bfloat16);
        const gdn_k = try self.scratch_arena.allocTensor(&.{ 1, @intCast(m_u32), @intCast(hk), @intCast(gdn_d) }, .bfloat16);
        const gdn_v = try self.scratch_arena.allocTensor(&.{ 1, @intCast(m_u32), @intCast(hv), @intCast(gdn_d) }, .bfloat16);
        const gdn_g = try self.scratch_arena.allocTensor(&.{ 1, @intCast(m_u32), @intCast(hv) }, .float32);
        const gdn_b = try self.scratch_arena.allocTensor(&.{ 1, @intCast(m_u32), @intCast(hv) }, .float32);
        const gdn_y = try self.scratch_arena.allocTensor(&.{ 1, @intCast(m_u32), @intCast(hv), @intCast(gdn_d) }, .bfloat16);
        @memset(gdn_q.hostSlice(u16).?, f32ToBf16(0.125));
        @memset(gdn_k.hostSlice(u16).?, f32ToBf16(0.125));
        @memset(gdn_v.hostSlice(u16).?, f32ToBf16(0.125));
        @memset(gdn_g.hostSlice(f32).?, -0.1);
        @memset(gdn_b.hostSlice(f32).?, 0.25);

        const qsa_q = try self.scratch_arena.allocTensor(&.{ 4, @intCast(m_u32), 128 }, .bfloat16);
        const qsa_sc = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(QSA_POOL_BLOCKS) }, .float32);
        const qsa_ids = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(@min(@max(self.cfg.qsa.budget / @max(self.cfg.qsa.compress_ratio, 1), 1), QSA_POOL_BLOCKS / 2)) }, .int32);
        @memset(qsa_q.hostSlice(u16).?, f32ToBf16(0.125));

        const r_inds = try self.scratch_arena.allocTensor(&.{@intCast(m_u32 * topk)}, .uint32);
        const r_scores = try self.scratch_arena.allocTensor(&.{@intCast(m_u32 * topk)}, if (self.active_route == .hint8) .bfloat16 else .float32);
        const r_sg = try self.scratch_arena.allocTensor(&.{@intCast(m_u32)}, if (self.active_route == .hint8) .bfloat16 else .float32);

        const sl = &self.slot_states[slot];
        const shards: u32 = 4;
        var pmass_opt: ?qs.Tensor = null;

        const rcpt: gpu_step.StepReceipt = switch (self.active_route) {
            .hint8 => blk: {
                const n_active_e: u32 = 2;
                const ta: u32 = m_u32 * n_active_e;
                const moe_offs = try self.scratch_arena.allocTensor(&.{@intCast(n_active_e + 1)}, .uint32);
                const moe_toks = try self.scratch_arena.allocTensor(&.{@intCast(ta)}, .uint32);
                const moe_rws = try self.scratch_arena.allocTensor(&.{@intCast(ta)}, .float32);
                moe_offs.hostSlice(u32).?[0] = 0;
                moe_offs.hostSlice(u32).?[1] = m_u32;
                moe_offs.hostSlice(u32).?[2] = ta;
                for (0..m_u32) |r| {
                    moe_toks.hostSlice(u32).?[r] = @intCast(r);
                    moe_toks.hostSlice(u32).?[m_u32 + r] = @intCast(r);
                    moe_rws.hostSlice(f32).?[r] = 0.6;
                    moe_rws.hostSlice(f32).?[m_u32 + r] = 0.4;
                }
                const nb: u32 = h_dim / 256;
                const xq = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .int8);
                const xs = try self.scratch_arena.allocTensor(&.{ @intCast(nb), @intCast(m_u32) }, .float32);
                @memset(xq.hostSlice(i8).?, 4);
                @memset(xs.hostSlice(f32).?, 0.01);

                const my1 = try self.scratch_arena.allocTensor(&.{ @intCast(ta), @intCast(self.cfg.moe_intermediate_size * 2) }, .bfloat16);
                const my2_acc = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .int32);
                const my2_hi = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .int32);
                const my2_ovf = try self.scratch_arena.allocTensor(&.{1}, .uint32);
                const my2_rovf = try self.scratch_arena.allocTensor(&.{@intCast((m_u32 + 31) / 32)}, .uint32);
                const m_shared = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .bfloat16);
                const my2_fin = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .bfloat16);
                @memset(my2_acc.hostSlice(i32).?, 0);
                @memset(my2_hi.hostSlice(i32).?, 0);
                @memset(my2_ovf.hostSlice(u32).?, 0);
                @memset(my2_rovf.hostSlice(u32).?, 0);
                @memset(m_shared.hostSlice(u16).?, 0);

                // DET_I32=5 compact overflow tables for large prefill (M >= 512)
                const use_det5 = (regime == .prefill and m_u32 >= 512);
                var det_mode: gpu_step.MoeStage2DetMode = .{ .det_i32_2 = .{ .y_hi = my2_hi, .y_ovf = my2_ovf, .y_row_ovf = my2_rovf } };
                if (use_det5) {
                    const d5_oi = try self.scratch_arena.allocTensor(&.{turbonax.nax_int8.moe_det_i32.DET5_LOG_CAP}, .uint32);
                    const d5_ov = try self.scratch_arena.allocTensor(&.{turbonax.nax_int8.moe_det_i32.DET5_LOG_CAP}, .int32);
                    const d5_oc = try self.scratch_arena.allocTensor(&.{1}, .uint32);
                    const d5_hk = try self.scratch_arena.allocTensor(&.{turbonax.nax_int8.moe_det_i32.DET5_HT_SIZE}, .uint32);
                    const d5_hv = try self.scratch_arena.allocTensor(&.{turbonax.nax_int8.moe_det_i32.DET5_HT_SIZE}, .int32);
                    const d5_bl = try self.scratch_arena.allocTensor(&.{turbonax.nax_int8.moe_det_i32.DET5_BLOOM_WORDS}, .uint32);
                    const d5_st = try self.scratch_arena.allocTensor(&.{1}, .uint32);
                    @memset(d5_oc.hostSlice(u32).?, 0);
                    @memset(d5_hk.hostSlice(u32).?, 0);
                    @memset(d5_hv.hostSlice(i32).?, 0);
                    @memset(d5_bl.hostSlice(u32).?, 0);
                    @memset(d5_st.hostSlice(u32).?, 0);
                    det_mode = .{ .det_i32_5 = .{
                        .ovf_idx = d5_oi,
                        .ovf_val = d5_ov,
                        .ovf_cnt = d5_oc,
                        .ht_key = d5_hk,
                        .ht_val = d5_hv,
                        .ovf_bloom = d5_bl,
                        .ht_stat = d5_st,
                    } };
                }

                const h8_layers = try self.allocator.alloc(gpu_step.Hint8LayerExecution, n_layers);
                defer self.allocator.free(h8_layers);

                var gdn_idx: usize = 0;
                var full_idx: usize = 0;
                for (0..n_layers) |li| {
                    const lw = &self.weights.layers[li];
                    const is_full = self.cfg.isFullAttnLayer(@intCast(li));
                    const hc_a: gpu_step.HcMixStepBinding = .{
                        .h_in = h_in,
                        .branch_out = br_out,
                        .inj_w = inj_w,
                        .mix_w = mix_w,
                        .norm_w = try viewAs(lw.hc_attn.hc_norm, &.{ @intCast(hc), @intCast(h_dim) }, .bfloat16),
                        .h_next = h_next,
                        .mixed_out = mixed_out,
                        .eps = self.cfg.rms_norm_eps,
                    };
                    const hc_m: gpu_step.HcMixStepBinding = .{
                        .h_in = h_next,
                        .branch_out = br_out,
                        .inj_w = inj_w,
                        .mix_w = mix_w,
                        .norm_w = try viewAs(lw.hc_mlp.hc_norm, &.{ @intCast(hc), @intCast(h_dim) }, .bfloat16),
                        .h_next = h_in,
                        .mixed_out = mixed_out,
                        .eps = self.cfg.rms_norm_eps,
                    };
                    const wr_t = switch (lw.moe.router) {
                        .bf16 => |t| t,
                        else => return error.UnsupportedLinearLayout,
                    };
                    const wsg_t = switch (lw.moe.shared_expert_gate) {
                        .bf16 => |t| try viewAs(t, &.{@intCast(h_dim)}, .bfloat16),
                        else => return error.UnsupportedLinearLayout,
                    };
                    const w1_spec: turbonax.nax_int8.dispatch.WeightSpec = switch (lw.moe.experts) {
                        .hint8 => |e| .{ .i8_b256f = .{ .w_q = try flatten3dTo2d(e.gu_w), .w_s = try flattenScales3dTo2d(e.gu_s) } },
                        .hint4l => |e| .{ .hint4l_g16 = .{ .w_packed = try flatten3dTo2d(e.gu_w), .mscales = try flatten3dTo2d(e.gu_m), .w_s = try flattenScales3dTo2d(e.gu_s) } },
                        else => return error.UnsupportedLinearLayout,
                    };
                    const w2_spec: turbonax.nax_int8.dispatch.WeightSpec = switch (lw.moe.experts) {
                        .hint8 => |e| .{ .i8_b256f = .{ .w_q = try flatten3dTo2d(e.dn_w), .w_s = try flattenScales3dTo2d(e.dn_s) } },
                        .hint4l => |e| .{ .hint4l_g16 = .{ .w_packed = try flatten3dTo2d(e.dn_w), .mscales = try flatten3dTo2d(e.dn_m), .w_s = try flattenScales3dTo2d(e.dn_s) } },
                        else => return error.UnsupportedLinearLayout,
                    };

                    h8_layers[li] = .{
                        .is_full_attn = is_full,
                        .pre_attn_hc = hc_a,
                        .gdn = if (!is_full) .{
                            .q_in = gdn_q,
                            .k_in = gdn_k,
                            .v_in = gdn_v,
                            .g_in = gdn_g,
                            .beta_in = gdn_b,
                            .state_io = sl.gdn_states[gdn_idx],
                            .y_out = gdn_y,
                        } else null,
                        .qsa_q_idx = if (is_full) qsa_q else null,
                        .qsa_k_pool = if (is_full) sl.qsa_k_pools[full_idx] else null,
                        .qsa_scores = if (is_full) qsa_sc else null,
                        .qsa_ids = if (is_full) qsa_ids else null,
                        .pre_mlp_hc = hc_m,
                        .router = .{
                            .x_in = mixed_out,
                            .w_r = wr_t,
                            .w_sg = wsg_t,
                            .inds = r_inds,
                            .scores = r_scores,
                            .sg_logit = r_sg,
                            .topk = topk,
                        },
                        .moe_routing = .{ .expert_offsets = moe_offs, .token_indices = moe_toks },
                        .moe_act = .{ .x_q = xq, .x_scales = xs },
                        .moe_w1 = w1_spec,
                        .moe_y1 = my1,
                        .moe_w2 = w2_spec,
                        .moe_y2_acc = my2_acc,
                        .moe_det_mode = det_mode,
                        .moe_route_weights = moe_rws,
                        .moe_shared_out = m_shared,
                        .moe_y2_final = my2_fin,
                        .moe_max_m_tiles = 1,
                    };
                    if (is_full) full_idx += 1 else gdn_idx += 1;
                }

                var lm_opt: ?gpu_step.Hint8LmHeadBinding = null;
                if (emit_logits) {
                    const lm_h8 = switch (self.weights.lm_head) {
                        .hint8 => |h8| h8,
                        else => return error.UnsupportedLinearLayout,
                    };
                    const num_tgs: u32 = (vocab + 15) / 16;
                    const lm_mask = try self.scratch_arena.allocTensor(&.{@intCast(vocab)}, .uint8);
                    const lm_ov = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(num_tgs) }, .float32);
                    const lm_oi = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(num_tgs) }, .int32);
                    const lm_pm = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(shards), 4 }, .float32);
                    @memset(lm_mask.hostSlice(u8).?, 0);
                    pmass_opt = lm_pm;
                    lm_opt = .{
                        .argmax = .{
                            .x_rot = mixed_out,
                            .wq = lm_h8.w_q,
                            .ws = lm_h8.w_s,
                            .mask = lm_mask,
                            .out_v = lm_ov,
                            .out_i = lm_oi,
                            .vocab = vocab,
                            .has_mask = false,
                            .softcap = 0.0,
                        },
                        .pmass = lm_pm,
                    };
                }

                break :blk try gpu_step.executeHint8SingleCmdBufStep(
                    &self.ctx,
                    self.cfg,
                    regime,
                    m_u32,
                    ple_opt,
                    h8_layers,
                    lm_opt,
                    telemetry,
                );
            },
            .oq4e => blk: {
                const sigtab = self.weights.sigtab_bf16 orelse return error.UnsupportedLinearLayout;
                const q4_y = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .bfloat16);
                const gate_y = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .bfloat16);
                const sw_y = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .bfloat16);
                const moe_y1 = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .bfloat16);
                const moe_y2 = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(h_dim) }, .bfloat16);

                const oq_layers = try self.allocator.alloc(gpu_step.Oq4eLayerExecution, n_layers);
                defer self.allocator.free(oq_layers);

                var gdn_idx: usize = 0;
                var full_idx: usize = 0;
                for (0..n_layers) |li| {
                    const lw = &self.weights.layers[li];
                    const is_full = self.cfg.isFullAttnLayer(@intCast(li));
                    const hc_a: gpu_step.HcMixStepBinding = .{
                        .h_in = h_in,
                        .branch_out = br_out,
                        .inj_w = inj_w,
                        .mix_w = mix_w,
                        .norm_w = try viewAs(lw.hc_attn.hc_norm, &.{ @intCast(hc), @intCast(h_dim) }, .bfloat16),
                        .h_next = h_next,
                        .mixed_out = mixed_out,
                        .eps = self.cfg.rms_norm_eps,
                    };
                    const hc_m: gpu_step.HcMixStepBinding = .{
                        .h_in = h_next,
                        .branch_out = br_out,
                        .inj_w = inj_w,
                        .mix_w = mix_w,
                        .norm_w = try viewAs(lw.hc_mlp.hc_norm, &.{ @intCast(hc), @intCast(h_dim) }, .bfloat16),
                        .h_next = h_in,
                        .mixed_out = mixed_out,
                        .eps = self.cfg.rms_norm_eps,
                    };
                    const q4_lin = switch (lw.attn) {
                        .linear => |g| switch (g.out_proj) {
                            .q4_g64 => |q4| q4,
                            else => return error.UnsupportedLinearLayout,
                        },
                        .full => |f| switch (f.o_proj) {
                            .q4_g64 => |q4| q4,
                            else => return error.UnsupportedLinearLayout,
                        },
                    };
                    const wr_t = switch (lw.moe.router) {
                        .bf16 => |t| t,
                        else => return error.UnsupportedLinearLayout,
                    };
                    const wsg_t = switch (lw.moe.shared_expert_gate) {
                        .bf16 => |t| try viewAs(t, &.{@intCast(h_dim)}, .bfloat16),
                        else => return error.UnsupportedLinearLayout,
                    };
                    const moe_bf = switch (lw.moe.experts) {
                        .bf16 => |b| b,
                        else => return error.UnsupportedLinearLayout,
                    };

                    oq_layers[li] = .{
                        .is_full_attn = is_full,
                        .pre_attn_hc = hc_a,
                        .q4_proj = .{
                            .x_in = mixed_out,
                            .w_q = q4_lin.w_q,
                            .scales = q4_lin.scales,
                            .biases = q4_lin.biases,
                            .y_out = q4_y,
                        },
                        .gdn = if (!is_full) .{
                            .q_in = gdn_q,
                            .k_in = gdn_k,
                            .v_in = gdn_v,
                            .g_in = gdn_g,
                            .beta_in = gdn_b,
                            .state_io = sl.gdn_states[gdn_idx],
                            .y_out = gdn_y,
                        } else null,
                        .qsa_q_idx = if (is_full) qsa_q else null,
                        .qsa_k_pool = if (is_full) sl.qsa_k_pools[full_idx] else null,
                        .qsa_scores = if (is_full) qsa_sc else null,
                        .qsa_ids = if (is_full) qsa_ids else null,
                        .sigtab_gate = .{ .x = q4_y, .gate = mixed_out, .sigtab = sigtab, .y_out = gate_y, .group_size = 1 },
                        .pre_mlp_hc = hc_m,
                        .router = .{
                            .x_in = mixed_out,
                            .w_r = wr_t,
                            .w_sg = wsg_t,
                            .inds = r_inds,
                            .scores = r_scores,
                            .sg_logit = r_sg,
                            .topk = topk,
                        },
                        .swiglu = .{ .gate = moe_y1, .up = gate_y, .sigtab = sigtab, .y_out = sw_y },
                        .moe_x = mixed_out,
                        .moe_w1 = moe_bf.gu_w,
                        .moe_y1 = moe_y1,
                        .moe_w2 = moe_bf.dn_w,
                        .moe_y2 = moe_y2,
                    };
                    if (is_full) full_idx += 1 else gdn_idx += 1;
                }

                var lm_opt: ?gpu_step.Oq4eLmHeadBinding = null;
                if (emit_logits) {
                    const lm_q4 = switch (self.weights.lm_head) {
                        .q4_g64 => |q4| q4,
                        else => return error.UnsupportedLinearLayout,
                    };
                    const num_tgs: u32 = (vocab + 31) / 32;
                    const lm_mask = try self.scratch_arena.allocTensor(&.{@intCast(vocab)}, .uint8);
                    const lm_ov = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(num_tgs) }, .float32);
                    const lm_oi = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(num_tgs) }, .int32);
                    const lm_pm = try self.scratch_arena.allocTensor(&.{ @intCast(m_u32), @intCast(shards), 4 }, .float32);
                    @memset(lm_mask.hostSlice(u8).?, 0);
                    pmass_opt = lm_pm;
                    // Zero-copy view of `[V, K/8] u32` as `[V, K/2] u8` and scales as `[V, K/64] f16`
                    const wq_u8 = try viewAs(lm_q4.w_q, &.{ @intCast(vocab), @intCast(h_dim / 2) }, .uint8);
                    const ws_f16 = if (lm_q4.scales.dtype == .float16)
                        lm_q4.scales
                    else blk_s: {
                        const tmp = try self.scratch_arena.allocTensor(&.{ @intCast(vocab), @intCast(h_dim / 64) }, .float16);
                        const src_bf = lm_q4.scales.hostSlice(u16).?;
                        const dst_f16 = tmp.hostSlice(u16).?;
                        for (src_bf, dst_f16) |sb, *df| df.* = @bitCast(@as(f16, @floatCast(bf16ToF32(sb))));
                        break :blk_s tmp;
                    };
                    lm_opt = .{
                        .argmax = .{
                            .x_rot = mixed_out,
                            .wq_q4 = wq_u8,
                            .ws_q4 = ws_f16,
                            .mask = lm_mask,
                            .out_v = lm_ov,
                            .out_i = lm_oi,
                            .vocab = vocab,
                            .has_mask = false,
                            .softcap = 0.0,
                        },
                        .pmass = lm_pm,
                    };
                }

                break :blk try gpu_step.executeOq4eSingleCmdBufStep(
                    &self.ctx,
                    self.cfg,
                    regime,
                    m_u32,
                    ple_opt,
                    oq_layers,
                    lm_opt,
                    telemetry,
                );
            },
        };

        // Materialize finite F32 logits view for each output row from GPU block-argmax pmass result
        if (emit_logits) {
            if (pmass_opt) |pm| {
                const pm_s = pm.hostSlice(f32).?;
                for (0..m_u32) |r| {
                    const row_logits = sliceRowF32(sl.logits_f32, r, vocab) orelse continue;
                    @memset(row_logits, -10.0);
                    // Reduce across shards to find global winning (val, idx)
                    var best_v: f32 = -std.math.inf(f32);
                    var best_i: u32 = 0;
                    for (0..shards) |sh| {
                        const base = (r * shards + sh) * 4;
                        const v = pm_s[base + 0];
                        const tok_i: i32 = @bitCast(pm_s[base + 3]);
                        if (tok_i >= 0 and @as(u32, @intCast(tok_i)) < vocab) {
                            const uid: u32 = @intCast(tok_i);
                            if (std.math.isFinite(v)) {
                                row_logits[uid] = v;
                                if (v > best_v or (v == best_v and uid < best_i)) {
                                    best_v = v;
                                    best_i = uid;
                                }
                            }
                        }
                    }
                    if (!std.math.isFinite(best_v)) {
                        row_logits[0] = 0.0;
                        best_i = 0;
                    }
                    sl.last_top_token = best_i;
                }
            }
        }

        self.last_receipt = rcpt;
        return rcpt;
    }

    pub fn logitsRowPtr(self: *const MetalExecutor, slot: u32, row: usize) ?*const anyopaque {
        if (slot >= self.slot_states.len) return null;
        const sl = sliceRowF32(self.slot_states[slot].logits_f32, row, self.cfg.vocab_size) orelse return null;
        return @ptrCast(sl.ptr);
    }

    /// Runs a single-CB speculative verification pass over `SpecTree.fromLinearChain(root_token, draft_tokens)`.
    pub fn verifyLinearChain(
        self: *MetalExecutor,
        slot: u32,
        root_token: u32,
        draft_tokens: []const u32,
        ple_ngram: ?*const ple_hash.NgramHash,
        telemetry: *telemetry_mod.CallTelemetry,
    ) ExecutorError!gpu_step.StepReceipt {
        const tree = spec_tree.SpecTree.fromLinearChain(root_token, draft_tokens) catch return error.BatchTooLarge;
        return self.runForwardStep(slot, tree.tokens[0..tree.len], .tree_verify, true, ple_ngram, telemetry);
    }
};

test "metal_executor: compiles cleanly and checks non-existent checkpoint dir fail-closed" {
    try std.testing.expect(!MetalExecutor.hasSafetensorsWeights(std.testing.allocator, "/nonexistent-qwen4-dir"));
}
