// SPDX-License-Identifier: Apache-2.0
//! Full End-to-End Single-CommandBuffer (`cmd_bufs == 1`, zero `syncAll`/`commitAndWait` drains)
//! Metal 4.0 GPU Executor for `quicksilver-ai/qwen4` (`routes/hint8` AND `routes/oq4e`).
//!
//! Zero MLX, zero vendored TurboNAX code:
//!   - Opens real SafeTensors checkpoints directly via `checkpoint_loader` + `model_weights`
//!   - Allocates weights, per-slot KV/GDN/conv/QSA state, and step scratch ONCE at `init`
//!   - Encodes every `prefill`, `decodeStep`, and `verifyStep` forward pass into ONE active
//!     `qs.Encoder` (`cmd_bufs == 1`, `host_sync_drains == 0`) via `forward_dataflow`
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
const mw = @import("shared/metal_weights.zig");
const model_weights = @import("shared/model_weights.zig");
const forward_plan = @import("routes/forward_plan.zig");
const forward_dataflow = @import("routes/forward_dataflow.zig");
const gpu_step = @import("routes/gpu_step.zig");
const telemetry_mod = @import("shared/call_telemetry.zig");
const ple_hash = @import("shared/ple_hash.zig");
const spec_tree = @import("shared/spec_tree.zig");

pub const SlotGpuState = forward_dataflow.SlotDataflowState;

pub const ExecutorError = qs.Error || ckpt.LoadIndexError || model_weights.LoadModelError || forward_dataflow.DataflowError || error{
    MetalNaxUnavailable,
    InvalidSlot,
    InvalidTokenSpan,
    InvalidTokenCount,
    BatchTooLarge,
    OutOfMemory,
};

pub const MAX_STEP_TOKENS: u32 = 64;
pub const MAX_PREFILL_CHUNK: u32 = 512;
const MIN_QSA_POOL_BLOCKS: u32 = 16;

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

fn sliceRowF32(t: qs.Tensor, row: usize, cols: usize) ?[]f32 {
    const all = t.hostSlice(f32) orelse return null;
    const off = row * cols;
    if (off + cols > all.len) return null;
    return all[off .. off + cols];
}

fn linearOutDim(lin: model_weights.LinearTensor) u32 {
    return switch (lin) {
        .bf16 => |w| @intCast(w.shape[0]),
        .hint8 => |h8| @intCast(h8.w_q.shape[0]),
        .q4_g64 => |q4| @intCast(q4.w_q.shape[0]),
    };
}

pub const MetalExecutor = struct {
    allocator: Allocator,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    context_window: u32,
    max_concurrent: u32,
    ctx: qs.Context,
    weights_arena: qs.Arena,
    ple_arena: ?qs.Arena = null,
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
        ple_ngram_mut: ?*ple_hash.NgramHash,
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
        // Include 64 MiB headroom for in-arena router [E,K]->[K,E] transposes and f32->bf16 norm casts.
        const w_arena_bytes = alignUp(raw_w_bytes + sigtab_bytes + @as(u64, idx.tensors.count() + 16) * 4096 + 64 * 1024 * 1024, 4096);

        var weights_arena = try ctx.createArena(@intCast(w_arena_bytes));
        errdefer weights_arena.deinit();

        var weights = try model_weights.loadModelWeights(allocator, &weights_arena, &idx, cfg, active_route);
        errdefer weights.deinit();

        // Optional external PLE table directory (env `MLX_SERVE_QWEN4_NGRAM_TABLE` or sibling `ple_ngram_table.dir`)
        var ple_arena_opt: ?qs.Arena = null;
        errdefer if (ple_arena_opt) |*pa| pa.deinit();
        if (cfg.has_ple and weights.ple_table == null) {
            var sib_buf: [1024]u8 = undefined;
            const ext_dir_opt: ?[]const u8 = blk_ext: {
                if (std.c.getenv("MLX_SERVE_QWEN4_NGRAM_TABLE")) |raw| {
                    const s = std.mem.sliceTo(raw, 0);
                    if (s.len > 0) break :blk_ext s;
                }
                if (cfg.pleTableDir()) |rel| {
                    var end = model_dir.len;
                    while (end > 1 and model_dir[end - 1] == '/') end -= 1;
                    const parent = if (std.mem.lastIndexOfScalar(u8, model_dir[0..end], '/')) |i|
                        (if (i == 0) "/" else model_dir[0..i])
                    else
                        ".";
                    if (std.fmt.bufPrint(&sib_buf, "{s}/{s}", .{ parent, rel })) |p| break :blk_ext p else |_| {}
                }
                break :blk_ext null;
            };
            if (ext_dir_opt) |ext_dir| {
                if (hasSafetensorsWeights(allocator, ext_dir)) {
                    var ext_idx = try ckpt.indexCheckpointDir(allocator, ext_dir);
                    defer ext_idx.deinit();
                    const ext_bytes = alignUp(ext_idx.totalTensorBytes() + 64 * 1024, 4096);
                    var pa = try ctx.createArena(@intCast(ext_bytes));
                    errdefer pa.deinit();
                    var lb_ext: [256]u8 = undefined;
                    const ple_li: u32 = cfg.ple_layer_idx orelse 1;
                    const ext_prefixes = [_][]const u8{ weights.prefix, "model.language_model", "language_model.model", "model" };
                    var loaded_ext = false;
                    for (ext_prefixes) |epfx| {
                        const lbase = std.fmt.bufPrint(&lb_ext, "{s}.layers.{d}", .{ epfx, ple_li }) catch continue;
                        if (try mw.loadWrappedPleTableAny(&pa, &ext_idx, lbase)) |res| {
                            weights.ple_table = res.table;
                            weights.ple_format = res.format;
                            weights.ple_row_bytes = res.row_bytes;
                            weights.loaded_tensors += res.shard_count;
                            weights.resident_bytes += res.table.nbytes();
                            ple_arena_opt = pa;
                            loaded_ext = true;
                            break;
                        }
                    }
                    if (!loaded_ext) pa.deinit();
                }
            }
        }

        if (ple_ngram_mut) |nh| {
            if (cfg.has_ple) {
                var lb: [256]u8 = undefined;
                const ple_li: u32 = cfg.ple_layer_idx orelse 1;
                if (std.fmt.bufPrint(&lb, "{s}.layers.{d}", .{ weights.prefix, ple_li })) |lbase| {
                    model_weights.maybeOverridePleHash(&idx, lbase, nh) catch {};
                } else |_| {}
            }
        }

        // Infer exact GDN geometry from loaded weights (supports both 35B and compact synthetic checkpoints)
        var gdn_hv: u32 = @max(cfg.num_attention_heads * 2, 4);
        var gdn_dk: u32 = @min(cfg.head_dim, 128);
        var gdn_qkv_dim: u32 = (2 * @max(gdn_hv / 2, 2) + gdn_hv) * gdn_dk;
        var gdn_conv_k: u32 = 4;
        for (weights.layers) |lw| {
            switch (lw.attn) {
                .linear => |g| {
                    gdn_hv = linearOutDim(g.in_proj_a);
                    const z_dim = linearOutDim(g.in_proj_z);
                    gdn_dk = z_dim / gdn_hv;
                    gdn_qkv_dim = linearOutDim(g.in_proj_qkv);
                    gdn_conv_k = if (g.conv1d_w.ndim >= 2) @intCast(g.conv1d_w.shape[1]) else 4;
                },
                .full => {},
            }
        }

        const budget = kv_cache.estimateSlotBudget(cfg, context_window);
        const kv_cap: u32 = @max(context_window, MAX_PREFILL_CHUNK);
        const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
        const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
        const qsa_pool_blocks: u32 = @max((kv_cap + qsa_blk_sz - 1) / qsa_blk_sz, MIN_QSA_POOL_BLOCKS);
        var ple_k_size: u32 = @max(cfg.ple_conv_kernel, 2);
        var has_ple_layer = cfg.has_ple;
        for (weights.layers) |lw| {
            if (lw.ple) |pw| {
                has_ple_layer = true;
                ple_k_size = @intCast(pw.conv_w.shape[1]);
                break;
            }
        }
        const ple_dilation: u32 = @max(cfg.ple.ngram_size, 1);
        const ple_state_len: u32 = @max((ple_k_size -| 1) * ple_dilation, 1);
        const ple_c_tot: u32 = @max(cfg.hc_count, 1) * cfg.hidden_size;
        const ple_state_bytes: u64 = if (has_ple_layer)
            alignUp(@as(u64, ple_state_len) * @as(u64, ple_c_tot) * 2, 4096)
        else
            0;
        const gdn_bytes_per_layer: u64 =
            alignUp(@as(u64, gdn_hv) * @as(u64, gdn_dk) * @as(u64, gdn_dk) * 4, 4096) +
            alignUp(@as(u64, @max(gdn_conv_k -| 1, 1)) * @as(u64, gdn_qkv_dim) * 2, 4096);
        const kv_bytes_per_layer: u64 =
            2 * alignUp(@as(u64, cfg.num_key_value_heads) * @as(u64, kv_cap) * @as(u64, cfg.head_dim) * 2, 4096) +
            alignUp(@as(u64, qsa_pool_blocks) * @as(u64, qsa_hd) * 2, 4096) +
            alignUp(@as(u64, qsa_blk_sz) * @as(u64, qsa_hd) * 2, 4096);
        const logits_bytes_per_slot: u64 = alignUp(@as(u64, MAX_STEP_TOKENS) * @as(u64, cfg.vocab_size) * 4, 4096);
        const per_slot_state_bytes: u64 =
            @as(u64, budget.gdn_layers) * gdn_bytes_per_layer +
            @as(u64, budget.full_attn_layers) * kv_bytes_per_layer +
            ple_state_bytes +
            logits_bytes_per_slot + 256 * 1024;
        const total_state_bytes = alignUp(per_slot_state_bytes * @as(u64, max_concurrent) + 2 * 1024 * 1024, 4096);

        var state_arena = try ctx.createArena(@intCast(total_state_bytes));
        errdefer state_arena.deinit();

        const prefill_plan = forward_plan.planStep(cfg, active_route, .prefill, MAX_PREFILL_CHUNK, true) catch return error.InvalidTokenSpan;
        const verify_plan = forward_plan.planStep(cfg, active_route, .tree_verify, MAX_STEP_TOKENS, true) catch return error.InvalidTokenSpan;
        const base_scratch = @max(prefill_plan.scratch_bytes, verify_plan.scratch_bytes);
        const extra_scratch: u64 = 64 * 1024 * 1024;
        const scratch_bytes = alignUp(base_scratch * 4 + extra_scratch, 4096);
        var scratch_arena = try ctx.createArena(@intCast(scratch_bytes));
        errdefer scratch_arena.deinit();

        const slot_states = try allocator.alloc(SlotGpuState, max_concurrent);
        var init_slots: usize = 0;
        errdefer {
            for (slot_states[0..init_slots]) |sl| {
                allocator.free(sl.gdn_states);
                allocator.free(sl.gdn_conv_states);
                allocator.free(sl.kv_k_caches);
                allocator.free(sl.kv_v_caches);
                allocator.free(sl.qsa_k_pools);
                allocator.free(sl.qsa_k_raw_tails);
                allocator.free(sl.qsa_k_tail_lens);
                allocator.free(sl.qsa_nb_cached);
            }
            allocator.free(slot_states);
        }

        const conv_hist: i32 = @intCast(@max(gdn_conv_k -| 1, 1));
        for (0..max_concurrent) |si| {
            const gdn_arr = try allocator.alloc(qs.Tensor, budget.gdn_layers);
            errdefer allocator.free(gdn_arr);
            const conv_arr = try allocator.alloc(qs.Tensor, budget.gdn_layers);
            errdefer allocator.free(conv_arr);
            const kvk_arr = try allocator.alloc(qs.Tensor, budget.full_attn_layers);
            errdefer allocator.free(kvk_arr);
            const kvv_arr = try allocator.alloc(qs.Tensor, budget.full_attn_layers);
            errdefer allocator.free(kvv_arr);
            const qsa_arr = try allocator.alloc(qs.Tensor, budget.full_attn_layers);
            errdefer allocator.free(qsa_arr);
            const qsa_tail_arr = try allocator.alloc(qs.Tensor, budget.full_attn_layers);
            errdefer allocator.free(qsa_tail_arr);
            const qsa_tail_lens = try allocator.alloc(u32, budget.full_attn_layers);
            errdefer allocator.free(qsa_tail_lens);
            const qsa_nb_arr = try allocator.alloc(u32, budget.full_attn_layers);
            errdefer allocator.free(qsa_nb_arr);
            @memset(qsa_tail_lens, 0);
            @memset(qsa_nb_arr, 0);

            for (gdn_arr, conv_arr) |*st, *cs| {
                st.* = try state_arena.allocTensor(&.{ 1, @intCast(gdn_hv), @intCast(gdn_dk), @intCast(gdn_dk) }, .float32);
                @memset(st.hostSlice(f32).?, 0.0);
                cs.* = try state_arena.allocTensor(&.{ conv_hist, @intCast(gdn_qkv_dim) }, .bfloat16);
                @memset(cs.hostSlice(u16).?, 0);
            }
            for (kvk_arr, kvv_arr, qsa_arr, qsa_tail_arr) |*kc, *vc, *kp, *kt| {
                kc.* = try state_arena.allocTensor(&.{ 1, @intCast(cfg.num_key_value_heads), @intCast(kv_cap), @intCast(cfg.head_dim) }, .bfloat16);
                vc.* = try state_arena.allocTensor(&.{ 1, @intCast(cfg.num_key_value_heads), @intCast(kv_cap), @intCast(cfg.head_dim) }, .bfloat16);
                kp.* = try state_arena.allocTensor(&.{ @intCast(qsa_pool_blocks), @intCast(qsa_hd) }, .bfloat16);
                kt.* = try state_arena.allocTensor(&.{ @intCast(qsa_blk_sz), @intCast(qsa_hd) }, .bfloat16);
                @memset(kc.hostSlice(u16).?, 0);
                @memset(vc.hostSlice(u16).?, 0);
                @memset(kp.hostSlice(u16).?, 0);
                @memset(kt.hostSlice(u16).?, 0);
            }
            var ple_cs: ?qs.Tensor = null;
            if (has_ple_layer) {
                const pcs = try state_arena.allocTensor(&.{ 1, @intCast(ple_state_len), @intCast(ple_c_tot) }, .bfloat16);
                @memset(pcs.hostSlice(u16).?, 0);
                ple_cs = pcs;
            }
            const logits_t = try state_arena.allocTensor(&.{ @intCast(MAX_STEP_TOKENS), @intCast(cfg.vocab_size) }, .float32);
            @memset(logits_t.hostSlice(f32).?, 0.0);

            slot_states[si] = .{
                .gdn_states = gdn_arr,
                .gdn_conv_states = conv_arr,
                .kv_k_caches = kvk_arr,
                .kv_v_caches = kvv_arr,
                .qsa_k_pools = qsa_arr,
                .qsa_k_raw_tails = qsa_tail_arr,
                .qsa_k_tail_lens = qsa_tail_lens,
                .qsa_nb_cached = qsa_nb_arr,
                .ple_conv_state = ple_cs,
                .ple_conv_valid = false,
                .ple_prev_toks = @splat(0),
                .ple_prev_valid = false,
                .kv_pos = 0,
                .logits_f32 = logits_t,
                .last_top_token = 0,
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
            .ple_arena = ple_arena_opt,
            .state_arena = state_arena,
            .scratch_arena = scratch_arena,
            .weights = weights,
            .slot_states = slot_states,
        };
    }

    pub fn deinit(self: *MetalExecutor) void {
        for (self.slot_states) |sl| {
            self.allocator.free(sl.gdn_states);
            self.allocator.free(sl.gdn_conv_states);
            self.allocator.free(sl.kv_k_caches);
            self.allocator.free(sl.kv_v_caches);
            self.allocator.free(sl.qsa_k_pools);
            self.allocator.free(sl.qsa_k_raw_tails);
            self.allocator.free(sl.qsa_k_tail_lens);
            self.allocator.free(sl.qsa_nb_cached);
        }
        self.allocator.free(self.slot_states);
        self.weights.deinit();
        self.scratch_arena.deinit();
        self.state_arena.deinit();
        if (self.ple_arena) |*pa| pa.deinit();
        self.weights_arena.deinit();
        self.ctx.deinit();
    }

    pub fn resetSlotState(self: *MetalExecutor, slot: u32) void {
        if (slot >= self.slot_states.len) return;
        const sl = &self.slot_states[slot];
        for (sl.gdn_states) |st| @memset(st.hostSlice(f32).?, 0.0);
        for (sl.gdn_conv_states) |cs| @memset(cs.hostSlice(u16).?, 0);
        for (sl.kv_k_caches) |kc| @memset(kc.hostSlice(u16).?, 0);
        for (sl.kv_v_caches) |vc| @memset(vc.hostSlice(u16).?, 0);
        for (sl.qsa_k_pools) |kp| @memset(kp.hostSlice(u16).?, 0);
        for (sl.qsa_k_raw_tails) |kt| @memset(kt.hostSlice(u16).?, 0);
        @memset(sl.qsa_k_tail_lens, 0);
        @memset(sl.qsa_nb_cached, 0);
        if (sl.ple_conv_state) |pcs| @memset(pcs.hostSlice(u16).?, 0);
        sl.ple_conv_valid = false;
        sl.ple_prev_toks = @splat(0);
        sl.ple_prev_valid = false;
        @memset(sl.logits_f32.hostSlice(f32).?, 0.0);
        sl.kv_pos = 0;
        sl.last_top_token = 0;
    }

    pub fn rewindSlotState(self: *MetalExecutor, slot: u32, new_len: u32) void {
        if (slot >= self.slot_states.len) return;
        const sl = &self.slot_states[slot];
        if (new_len <= sl.kv_pos) {
            sl.kv_pos = new_len;
            const qsa_blk_sz: u32 = @max(self.cfg.qsa.compress_ratio, 1);
            const keep_nb: u32 = new_len / qsa_blk_sz;
            const keep_rem: u32 = new_len % qsa_blk_sz;
            for (sl.qsa_nb_cached, sl.qsa_k_tail_lens) |*nb, *tl| {
                if (keep_nb < nb.*) {
                    nb.* = keep_nb;
                    tl.* = 0;
                } else if (keep_nb == nb.* and keep_rem < tl.*) {
                    tl.* = keep_rem;
                }
            }
            if (new_len == 0) {
                if (sl.ple_conv_state) |pcs| @memset(pcs.hostSlice(u16).?, 0);
                sl.ple_conv_valid = false;
                sl.ple_prev_toks = @splat(0);
                sl.ple_prev_valid = false;
            }
        }
    }

    pub fn weightsResidentBytes(self: *const MetalExecutor) u64 {
        return self.weights.resident_bytes;
    }

    /// Executes a single-CommandBuffer (`cmd_bufs == 1`, `drains == 0`) real mathematical
    /// forward pass for `tokens` on `slot`, updating persistent GDN/conv/KV/QSA state,
    /// recording `telemetry`, verifying fail-closed hot-path call floors, and populating
    /// `slot_states[slot].logits_f32`.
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
        if (regime != .prefill and tokens.len > MAX_STEP_TOKENS) return error.BatchTooLarge;

        if (regime == .prefill and tokens.len > MAX_PREFILL_CHUNK) {
            var pos: usize = 0;
            var last_rcpt: gpu_step.StepReceipt = undefined;
            while (pos < tokens.len) {
                const end = @min(pos + MAX_PREFILL_CHUNK, tokens.len);
                const chunk_emit = emit_logits and (end == tokens.len);
                last_rcpt = try forward_dataflow.executeForwardStep(
                    &self.ctx,
                    &self.scratch_arena,
                    &self.weights,
                    self.cfg,
                    self.active_route,
                    .prefill,
                    tokens[pos..end],
                    &self.slot_states[slot],
                    chunk_emit,
                    null,
                    ple_ngram,
                    telemetry,
                );
                pos = end;
            }
            self.last_receipt = last_rcpt;
            return last_rcpt;
        }

        const rcpt = try forward_dataflow.executeForwardStep(
            &self.ctx,
            &self.scratch_arena,
            &self.weights,
            self.cfg,
            self.active_route,
            regime,
            tokens,
            &self.slot_states[slot],
            emit_logits,
            null,
            ple_ngram,
            telemetry,
        );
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
