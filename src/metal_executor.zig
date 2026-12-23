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
const turbonax_quant = @import("turbonax_quant");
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
const quickweights = @import("shared/quickweights.zig");
const spec_tree = @import("shared/spec_tree.zig");

pub const SlotGpuState = forward_dataflow.SlotDataflowState;

pub const ExecutorError = qs.Error || ckpt.LoadIndexError || model_weights.LoadModelError || forward_dataflow.DataflowError || error{
    MetalNaxUnavailable,
    InvalidSlot,
    InvalidTokenSpan,
    InvalidTokenCount,
    BatchTooLarge,
    MemoryBudgetExceeded,
    OutOfMemory,
};

pub const MAX_STEP_TOKENS: u32 = 64;
pub const MAX_PREFILL_CHUNK: u32 = route.DEFAULT_PREFILL_CHUNK;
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
    prefill_chunk: u32,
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
        prefill_chunk: u32,
        max_concurrent: u32,
        memory_budget_bytes: u64,
        ple_ngram_mut: ?*ple_hash.NgramHash,
    ) ExecutorError!MetalExecutor {
        const resolved_chunk: u32 = route.resolvePrefillChunk(prefill_chunk, context_window);
        var ctx = try qs.Context.init(allocator);
        errdefer ctx.deinit();
        if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) {
            return error.MetalNaxUnavailable;
        }

        var idx = try ckpt.indexCheckpointDir(allocator, model_dir);
        defer idx.deinit();

        const raw_w_bytes = idx.totalTensorBytes();
        const sigtab_bytes: u64 = if (active_route == .oq4e) 65536 * 2 + 4096 else 0;
        // Exact extra weight-arena bytes for HC JHS up_q/up_s + inject_t transposes across all (2*L + 1) HC blocks.
        const hc_jhs_extra_bytes: u64 = if (active_route == .hint8 and cfg.hc_count == 4 and cfg.hidden_size == 2048 and cfg.hc_lowrank == 256)
            (@as(u64, cfg.num_hidden_layers) * 2 + 1) * (2048 * 4 * 256 + 2048 * 4 * 4 + 8192 * 4 * 2 + 4 * 4096)
        else
            0;
        // Include 256 MiB headroom for in-arena router [E,K]->[K,E] transposes, GDN joined projections, and f32/bf16 casts.
        const w_arena_bytes = alignUp(raw_w_bytes + sigtab_bytes + hc_jhs_extra_bytes + @as(u64, idx.tensors.count() + 16) * 4096 + 256 * 1024 * 1024, 4096);

        var weights_arena = try ctx.createArena(@intCast(w_arena_bytes));
        errdefer weights_arena.deinit();

        var weights = try model_weights.loadModelWeights(allocator, &weights_arena, &idx, cfg, active_route);
        errdefer weights.deinit();

        // Load-time GPU pre-quantization of MoE routers & H=256 rotation of shared_expert_gate
        // via `#49` `turbonax_quant` (1 startup CB, ~2 ms) for `#45` `encodeMoeRouterTopkGatePrefillI8`.
        {
            var has_prep = false;
            for (weights.layers) |lw| {
                if (lw.moe.router_ek != null and lw.moe.router_q != null and lw.moe.router_s != null and lw.moe.sg_rot_f32 != null) {
                    has_prep = true;
                    break;
                }
            }
            if (has_prep) {
                var prep_cb = try ctx.beginCommandBuffer(false);
                errdefer prep_cb.release();
                var prep_enc = try prep_cb.beginComputeConcurrent();
                for (weights.layers) |lw| {
                    if (lw.moe.router_ek) |rek| {
                        const rq = lw.moe.router_q orelse continue;
                        const rs = lw.moe.router_s orelse continue;
                        const sgr = lw.moe.sg_rot_f32 orelse continue;
                        const seg_bf16 = switch (lw.moe.shared_expert_gate) {
                            .bf16 => |t| t,
                            else => continue,
                        };
                        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &prep_enc, .{
                            .x = rek,
                            .q = rq,
                            .s = rs,
                            .variant = .r1,
                        });
                        var seg_2d = try qs.Tensor.initContiguous(seg_bf16.mtlBuf(), seg_bf16.byteOffset(), seg_bf16.hostPtr(), &.{ 1, 2048 }, .bfloat16);
                        seg_2d.owner = seg_bf16.owner;
                        var sgr_2d = try qs.Tensor.initContiguous(sgr.mtlBuf(), sgr.byteOffset(), sgr.hostPtr(), &.{ 1, 2048 }, .float32);
                        sgr_2d.owner = sgr.owner;
                        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &prep_enc, .{
                            .x = seg_2d,
                            .x_rot = sgr_2d,
                        });
                    }
                }
                prep_enc.end();
                _ = try prep_cb.commitAndWait();
            }
        }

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
                const lbase = std.fmt.bufPrint(&lb, "{s}.layers.{d}", .{ weights.prefix, ple_li }) catch return error.InvalidPleHashOverride;
                try model_weights.maybeOverridePleHash(&idx, lbase, nh);
            }
        }

        // Infer exact GDN / shared-expert / PLE geometry from loaded weights (supports both 35B and compact synthetic checkpoints)
        var gdn_hv: u32 = @max(cfg.num_attention_heads * 2, 4);
        var gdn_hk: u32 = @max(gdn_hv / 2, 2);
        var gdn_dk: u32 = @min(cfg.head_dim, 128);
        var gdn_qkv_dim: u32 = (2 * gdn_hk + gdn_hv) * gdn_dk;
        var gdn_conv_k: u32 = 4;
        var sh_inter: u32 = @max(cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size);
        var ple_emb_dim: u32 = cfg.hidden_size;
        for (weights.layers) |lw| {
            sh_inter = linearOutDim(lw.moe.shared_gate);
            if (lw.ple) |pw| {
                ple_emb_dim = switch (pw.key_proj) {
                    .bf16 => |w| @intCast(w.shape[1]),
                    .hint8 => |h8| @intCast(h8.w_q.shape[1]),
                    .q4_g64 => |q4| @intCast(q4.w_q.shape[1] * 8),
                };
            }
            switch (lw.attn) {
                .linear => |g| {
                    gdn_hv = linearOutDim(g.in_proj_a);
                    const z_dim = linearOutDim(g.in_proj_z);
                    gdn_dk = z_dim / gdn_hv;
                    gdn_qkv_dim = linearOutDim(g.in_proj_qkv);
                    gdn_hk = (gdn_qkv_dim - z_dim) / (2 * gdn_dk);
                    gdn_conv_k = if (g.conv1d_w.ndim >= 2) @intCast(g.conv1d_w.shape[1]) else 4;
                },
                .full => {},
            }
        }

        const budget = kv_cache.estimateSlotBudget(cfg, context_window);
        const kv_cap: u32 = @max(context_window, resolved_chunk);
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

        const ple_n_heads: u32 = if (ple_ngram_mut) |nh| nh.n_heads else @max(cfg.ple.heads_per_ngram * @max(cfg.ple.ngram_size -| 1, 1), 1);
        const scratch_bytes = forward_dataflow.computeExecutorScratchBytes(
            cfg,
            active_route,
            context_window,
            resolved_chunk,
            MAX_STEP_TOKENS,
            gdn_hv,
            gdn_hk,
            gdn_dk,
            sh_inter,
            ple_emb_dim,
            ple_k_size,
            has_ple_layer,
            ple_n_heads,
        );
        const ple_arena_bytes: u64 = if (ple_arena_opt) |pa| pa.capacity() else 0;
        const total_gpu_bytes: u64 = w_arena_bytes + ple_arena_bytes + total_state_bytes + scratch_bytes;
        if (memory_budget_bytes > 0 and total_gpu_bytes > memory_budget_bytes) {
            std.log.err(
                "qwen4: memory budget exceeded for ctx={d} chunk={d}: needed={d} bytes (weights={d} ple={d} state={d} scratch={d}) > budget={d} bytes",
                .{ context_window, resolved_chunk, total_gpu_bytes, w_arena_bytes, ple_arena_bytes, total_state_bytes, scratch_bytes, memory_budget_bytes },
            );
            return error.MemoryBudgetExceeded;
        }
        var scratch_arena = ctx.createArena(@intCast(scratch_bytes)) catch |err| {
            std.log.err(
                "qwen4: scratch arena alloc failed for ctx={d} chunk={d}: requested={d} bytes ({s})",
                .{ context_window, resolved_chunk, scratch_bytes, @errorName(err) },
            );
            return err;
        };
        errdefer scratch_arena.deinit();

        // Startup fail-closed dry-run proof: verify the scratch arena can hold BOTH a full
        // `resolved_chunk` step at full `context_window` (`qsa_pool_blocks`) AND a full
        // `MAX_STEP_TOKENS` verify/decode step. Refuses cleanly at load (`ArenaOutOfMemory`)
        // so OOM can never occur on a request that fits the declared context.
        const prefill_spec: forward_dataflow.StepScratchSpec = .{
            .cfg = cfg,
            .active_route = active_route,
            .regime = .prefill,
            .tokens_in_step = resolved_chunk,
            .qsa_nb = qsa_pool_blocks,
            .gdn_hv = gdn_hv,
            .gdn_hk = gdn_hk,
            .gdn_dk = gdn_dk,
            .sh_inter = sh_inter,
            .ple_emb_dim = ple_emb_dim,
            .ple_k_size = ple_k_size,
            .has_ple = has_ple_layer,
            .ple_n_heads = ple_n_heads,
            .ple_ngram_size = @max(cfg.ple.ngram_size, 2),
            .emit_logits = true,
        };
        _ = try forward_dataflow.dryRunVerifyScratch(&scratch_arena, prefill_spec);
        var verify_spec = prefill_spec;
        verify_spec.regime = .tree_verify;
        verify_spec.tokens_in_step = MAX_STEP_TOKENS;
        _ = try forward_dataflow.dryRunVerifyScratch(&scratch_arena, verify_spec);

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
            const gdn_arr = try allocator.alloc(quickweights.GdnStateDvDk, budget.gdn_layers);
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
                const raw_st = try state_arena.allocTensor(&.{ 1, @intCast(gdn_hv), @intCast(gdn_dk), @intCast(gdn_dk) }, .float32);
                @memset(raw_st.hostSlice(f32).?, 0.0);
                st.* = .{ .raw = raw_st };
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
            };
            init_slots = si + 1;
        }

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .active_route = active_route,
            .context_window = context_window,
            .prefill_chunk = resolved_chunk,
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
        for (sl.gdn_states) |st| @memset(st.raw.hostSlice(f32).?, 0.0);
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

    /// Single source of truth for splitting a prefill-with-logits call into Phase 1A (prefix
    /// chunks with `.prefill`, `emit_logits=false`) + Phase 1B (final prompt token alone with
    /// `.decode_batch`, `m=1`, `emit_logits=true`), matching upstream `qwen4_hint8`
    /// (`plugins/qwen4_hint8/src/qs_engine_v1.zig:1058-1176`) and `mlx-serve`
    /// (`generate/init.zig:573`, `plugin/driver.zig:1356-1361,1600-1619`).
    pub const PrefillSplit = struct {
        prefix_len: usize,
        tail_decode_one: bool,
    };

    pub fn planPrefillSplit(regime: forward_plan.ExecRegime, emit_logits: bool, token_len: usize) PrefillSplit {
        if (regime == .prefill and emit_logits and token_len > 0) {
            return .{
                .prefix_len = token_len - 1,
                .tail_decode_one = true,
            };
        }
        return .{
            .prefix_len = token_len,
            .tail_decode_one = false,
        };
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
        if (@as(u64, self.slot_states[slot].kv_pos) + @as(u64, tokens.len) > @as(u64, self.context_window)) {
            return error.ContextOverflow;
        }

        const split = planPrefillSplit(regime, emit_logits, tokens.len);
        if (split.tail_decode_one) {
            // Phase 1A: prefill prefix tokens[0 .. tokens.len - 1] in chunks of self.prefill_chunk.
            const prefix = tokens[0..split.prefix_len];
            var pos: usize = 0;
            while (pos < prefix.len) {
                const end = @min(pos + self.prefill_chunk, prefix.len);
                _ = try forward_dataflow.executeForwardStep(
                    &self.ctx,
                    &self.scratch_arena,
                    &self.weights,
                    self.cfg,
                    self.active_route,
                    .prefill,
                    prefix[pos..end],
                    &self.slot_states[slot],
                    false,
                    null,
                    ple_ngram,
                    telemetry,
                );
                pos = end;
            }
            // Phase 1B: forward final prompt token alone (`m = 1`, `.decode_batch`, `emit_logits = true`).
            const rcpt = try forward_dataflow.executeForwardStep(
                &self.ctx,
                &self.scratch_arena,
                &self.weights,
                self.cfg,
                self.active_route,
                .decode_batch,
                tokens[tokens.len - 1 .. tokens.len],
                &self.slot_states[slot],
                true,
                null,
                ple_ngram,
                telemetry,
            );
            self.last_receipt = rcpt;
            return rcpt;
        }

        if (regime == .prefill and tokens.len > self.prefill_chunk) {
            var pos: usize = 0;
            var last_rcpt: gpu_step.StepReceipt = undefined;
            while (pos < tokens.len) {
                const end = @min(pos + self.prefill_chunk, tokens.len);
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

test "metal_executor: planPrefillSplit splits final prompt token to 1-token decode matching upstream qwen4_hint8" {
    const testing = std.testing;
    // p14 single-chunk prefill (17,787 tok at chunk=18432): Phase 1A = 17,786 + Phase 1B = 1 decode token.
    const s_p14 = MetalExecutor.planPrefillSplit(.prefill, true, 17787);
    try testing.expectEqual(@as(usize, 17786), s_p14.prefix_len);
    try testing.expect(s_p14.tail_decode_one);

    // Last chunk of chunk=512 (379 tok): Phase 1A = 378 + Phase 1B = 1 decode token.
    const s_tail = MetalExecutor.planPrefillSplit(.prefill, true, 379);
    try testing.expectEqual(@as(usize, 378), s_tail.prefix_len);
    try testing.expect(s_tail.tail_decode_one);

    // Single-token prompt or prompt_len % chunk == 1: Phase 1A empty, Phase 1B = 1 decode token.
    const s_one = MetalExecutor.planPrefillSplit(.prefill, true, 1);
    try testing.expectEqual(@as(usize, 0), s_one.prefix_len);
    try testing.expect(s_one.tail_decode_one);

    // Non-final prefill chunk (emit_logits=false): never splits.
    const s_mid = MetalExecutor.planPrefillSplit(.prefill, false, 512);
    try testing.expectEqual(@as(usize, 512), s_mid.prefix_len);
    try testing.expect(!s_mid.tail_decode_one);

    // Decode & tree_verify regimes: never split.
    const s_dec = MetalExecutor.planPrefillSplit(.decode_batch, true, 4);
    try testing.expectEqual(@as(usize, 4), s_dec.prefix_len);
    try testing.expect(!s_dec.tail_decode_one);
    const s_ver = MetalExecutor.planPrefillSplit(.tree_verify, true, 8);
    try testing.expectEqual(@as(usize, 8), s_ver.prefix_len);
    try testing.expect(!s_ver.tail_decode_one);
}

test "metal_executor: scratch arena sized from (context=32768, chunk=512) holds multi-chunk prefill up to full context and refuses undersized arena at load" {
    const testing = std.testing;
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":1048576,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ple_conv_kernel_size":6,
        \\"ngram_size":5,"heads_per_ngram":4,"num_experts":256,"num_experts_per_tok":8,
        \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    const cfg = try config.parseConfigJson(testing.allocator, cfg_json);
    const context_window: u32 = 32768;
    const qsa_nb: u32 = (context_window + cfg.qsa.compress_ratio - 1) / cfg.qsa.compress_ratio;
    const gdn_hv: u32 = 32;
    const gdn_hk: u32 = 16;
    const gdn_dk: u32 = 128;

    const arena_bytes = forward_dataflow.computeExecutorScratchBytes(
        cfg,
        .hint8,
        context_window,
        MAX_PREFILL_CHUNK,
        MAX_STEP_TOKENS,
        gdn_hv,
        gdn_hk,
        gdn_dk,
        cfg.shared_expert_intermediate_size,
        cfg.hidden_size,
        cfg.ple_conv_kernel,
        cfg.has_ple,
        16,
    );
    // Must exceed 200 MiB for full 35B M=512 + ctx=32768 (regression guard against old ~200 MiB under-sizing
    // while reflecting the 84 MiB saved after fixing Stage-2 MoE scatter outputs from [ta, H] to [M, H]).
    try testing.expect(arena_bytes > 200 * 1024 * 1024);

    // Dry-run every chunk of a 17,725-token prompt AND a full 32,768-token prompt on a real arena.
    var ctx = qs.Context.init(testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();

    // 1) Undersized arena MUST fail cleanly at startup dry-run with `ArenaOutOfMemory`.
    var too_small = try ctx.createArena(@intCast(arena_bytes / 2));
    defer too_small.deinit();
    const worst_spec: forward_dataflow.StepScratchSpec = .{
        .cfg = cfg,
        .active_route = .hint8,
        .regime = .prefill,
        .tokens_in_step = MAX_PREFILL_CHUNK,
        .qsa_nb = qsa_nb,
        .gdn_hv = gdn_hv,
        .gdn_hk = gdn_hk,
        .gdn_dk = gdn_dk,
        .sh_inter = cfg.shared_expert_intermediate_size,
        .ple_emb_dim = cfg.hidden_size,
        .ple_k_size = cfg.ple_conv_kernel,
        .has_ple = cfg.has_ple,
        .ple_n_heads = 16,
        .ple_ngram_size = cfg.ple.ngram_size,
        .emit_logits = true,
    };
    try testing.expectError(error.ArenaOutOfMemory, forward_dataflow.dryRunVerifyScratch(&too_small, worst_spec));

    // 2) Properly sized arena succeeds across ALL chunks of a 17,725-token AND full 32,768-token prompt + verify.
    var ok_arena = try ctx.createArena(@intCast(arena_bytes));
    defer ok_arena.deinit();
    for ([_]u32{ 17725, context_window }) |prompt_len| {
        var pos: u32 = 0;
        var chunks: u32 = 0;
        while (pos < prompt_len) {
            const chunk_len: u32 = @min(MAX_PREFILL_CHUNK, prompt_len - pos);
            var sp = worst_spec;
            sp.tokens_in_step = chunk_len;
            sp.emit_logits = (pos + chunk_len == prompt_len);
            const used = try forward_dataflow.dryRunVerifyScratch(&ok_arena, sp);
            try testing.expect(used <= arena_bytes);
            pos += chunk_len;
            chunks += 1;
        }
        try testing.expect(chunks > 1);
    }
    var ver_spec = worst_spec;
    ver_spec.regime = .tree_verify;
    ver_spec.tokens_in_step = MAX_STEP_TOKENS;
    _ = try forward_dataflow.dryRunVerifyScratch(&ok_arena, ver_spec);

    // 3) Large recipe prefill chunks (`2048`, `4096`, `8192`, `18432`) size monotonically and
    //    `18432` dry-runs across a full 32,768-token prompt (2 chunks: 18432 + 14336).
    var prev_bytes: u64 = arena_bytes;
    for ([_]u32{ 2048, 4096, 8192, 18432 }) |chunk_sz| {
        const b = forward_dataflow.computeExecutorScratchBytes(
            cfg,
            .hint8,
            context_window,
            chunk_sz,
            MAX_STEP_TOKENS,
            gdn_hv,
            gdn_hk,
            gdn_dk,
            cfg.shared_expert_intermediate_size,
            cfg.hidden_size,
            cfg.ple_conv_kernel,
            cfg.has_ple,
            16,
        );
        try testing.expect(b > prev_bytes);
        prev_bytes = b;
    }
    const chunk_18k: u32 = 18432;
    var ok_18k = try ctx.createArena(@intCast(prev_bytes));
    defer ok_18k.deinit();
    var pos32: u32 = 0;
    var chunks32: u32 = 0;
    while (pos32 < context_window) {
        const clen: u32 = @min(chunk_18k, context_window - pos32);
        var sp = worst_spec;
        sp.tokens_in_step = clen;
        sp.emit_logits = (pos32 + clen == context_window);
        const used = try forward_dataflow.dryRunVerifyScratch(&ok_18k, sp);
        try testing.expect(used <= prev_bytes);
        pos32 += clen;
        chunks32 += 1;
    }
    try testing.expectEqual(@as(u32, 2), chunks32);
}
