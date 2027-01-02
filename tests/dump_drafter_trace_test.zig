// SPDX-License-Identifier: Apache-2.0
//! Standalone base-commit drafter golden launch-trace generator (`081b7502` + `launch_trace.zig` only).
//!
//! Run on branch `test/step-forms-drafter-golden-gen-081b7502`:
//!   QWEN4_DRAFTER_GOLDEN_OUT=<path> zig build test -Dprecompile-metal=false -Dfilter="golden_drafter_trace"
//!
//! Records every GPU dispatch (`fn_name`, `math_mode`, FCs, 3D grid/TG, barrier epoch, and
//! `binds_hash`) emitted by unmodified `081b7502` across MTP (`encodeObserveTrunk`) and DFlash2
//! (`encodeDraftBlock`, `encodeDraftSelector`, `encodeDraftBlockBatch`) for both `HINT8-E4` and
//! `oQ4e`, crossing `HC_DEC_MAX_M=64`, `AFFINE_Q8G64_MAX_M=16`, Q2 Pass-1 `64/65` (`wide_nax` vs
//! `wide_nax_m128_bn64` up to `m_draft=128`), and Q2-on vs full-head fallback.

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");

const launch_trace = @import("support/launch_trace.zig");
const served_capture = qwen4.served_capture;
const fc_dispatch = qwen4.fc_dispatch;
const model_weights = qwen4.model_weights;
const spec_decode = qwen4.spec_decode;
const drafter_mtp = qwen4.drafter_mtp;
const drafter_dflash2 = qwen4.drafter_dflash2;

fn allocHint8Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
    const wq = try arena.allocTensor(&.{ out_dim, in_dim }, .int8);
    const ws = try arena.allocTensor(&.{ @divExact(in_dim, 256), out_dim }, .float32);
    return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
}

fn allocQ4G64Linear(arena: *qs.Arena, out_dim: i32, in_dim: i32) !model_weights.LinearTensor {
    const wq = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 8) }, .uint32);
    const sc = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 64) }, .bfloat16);
    const bi = try arena.allocTensor(&.{ out_dim, @divExact(in_dim, 64) }, .bfloat16);
    return .{ .q4_g64 = .{ .w_q = wq, .scales = sc, .biases = bi } };
}

fn dumpDrafterVariant(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    pack_name: []const u8,
    v: served_capture.SyntheticVariant,
    mtp_n_toks: []const usize,
    df2_batch_cases: []const struct { b: u32, w: u32, use_q2: bool },
    run_selector: bool,
) !void {
    var rec = try launch_trace.RecordingContext.init(allocator);
    defer rec.deinit();

    var cfg = served_capture.makeConfig();
    cfg.gdn_state_f32 = (v.active_route == .oq4e);
    cfg.hint8.trunk_format = v.trunk_format;
    cfg.hint8.expert_format = switch (v.expert_kind) {
        .hint4l => .hint4l_g16,
        .hint8 => .hint8,
        .hint4v2_s16d16 => .hint4v2_s16d16,
        .hint5v2_s16d16 => .hint5v2_s16d16,
        else => .unspecified,
    };
    cfg.hint8.is_hint4l_experts = (v.expert_kind == .hint4l);
    if (v.ple_emb_dim == 2048) cfg.ple.heads_per_ngram = 8;

    const ctx_win: u32 = 4096;
    var w_arena = try rec.ctx.createArena(8 * 1024 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try rec.ctx.createArena(1024 * 1024 * 1024);
    defer s_arena.deinit();
    var sc_arena = try rec.ctx.createArena(2 * 1024 * 1024 * 1024);
    defer sc_arena.deinit();

    var weights = try served_capture.buildSyntheticWeights(allocator, &w_arena, cfg, v);
    defer weights.deinit();

    // ── 1. MTP `encodeObserveTrunk` across HC row borders ──
    const mtp_w: model_weights.MtpTensorBlock = if (v.active_route == .oq4e) blk_q4: {
        var self_q4 = weights.layers[3].attn.full;
        self_q4.q_proj = try allocQ4G64Linear(&w_arena, 8192, 2048);
        self_q4.k_proj = try allocQ4G64Linear(&w_arena, 512, 2048);
        self_q4.v_proj = try allocQ4G64Linear(&w_arena, 512, 2048);
        self_q4.idx_qk = try allocQ4G64Linear(&w_arena, 640, 2048);
        self_q4.joined_qkvi = try allocQ4G64Linear(&w_arena, 9856, 2048);
        self_q4.o_proj = try allocQ4G64Linear(&w_arena, 2048, 4096);
        var moe_q4 = weights.layers[3].moe;
        moe_q4.shared_gate = try allocQ4G64Linear(&w_arena, 512, 2048);
        moe_q4.shared_up = try allocQ4G64Linear(&w_arena, 512, 2048);
        moe_q4.shared_gate_up = try allocQ4G64Linear(&w_arena, 1024, 2048);
        moe_q4.shared_down = try allocQ4G64Linear(&w_arena, 2048, 512);
        break :blk_q4 .{
            .prefix = "mtp",
            .pre_norm_emb = try w_arena.allocTensor(&.{2048}, .bfloat16),
            .pre_norm_hid = try w_arena.allocTensor(&.{8192}, .bfloat16),
            .fc_emb = try allocQ4G64Linear(&w_arena, 2048, 2048),
            .fc_hid = try allocQ4G64Linear(&w_arena, 2048, 2048),
            .fc_hid_flat = false,
            .hc_attn = weights.layers[3].hc_attn,
            .self_attn = self_q4,
            .idx_k = try allocQ4G64Linear(&w_arena, 128, 2048),
            .hc_mlp = weights.layers[3].hc_mlp,
            .moe = moe_q4,
            .mixer = weights.final_mixer,
        };
    } else .{
        .prefix = "mtp",
        .pre_norm_emb = try w_arena.allocTensor(&.{2048}, .bfloat16),
        .pre_norm_hid = try w_arena.allocTensor(&.{8192}, .bfloat16),
        .fc_emb = try allocHint8Linear(&w_arena, 2048, 2048),
        .fc_hid = try allocHint8Linear(&w_arena, 2048, 2048),
        .fc_hid_flat = false,
        .hc_attn = weights.layers[3].hc_attn,
        .self_attn = weights.layers[3].attn.full,
        .idx_k = try allocHint8Linear(&w_arena, 128, 2048),
        .hc_mlp = weights.layers[3].hc_mlp,
        .moe = weights.layers[3].moe,
        .mixer = weights.final_mixer,
    };
    weights.mtp = mtp_w;

    const vh_stream = try s_arena.allocTensor(&.{ 80, 8192 }, .bfloat16);
    var mtp_st: spec_decode.MtpSlotState = .{
        .k_cache = try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16),
        .v_cache = try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16),
        .qsa_k_pool = try s_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16),
        .qsa_k_raw_tail = try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16),
        .last_stream = try s_arena.allocTensor(&.{ 1, 8192 }, .bfloat16),
        .draft_k = try s_arena.allocTensor(&.{ 1, 2, 7, 256 }, .bfloat16),
        .draft_v = try s_arena.allocTensor(&.{ 1, 2, 7, 256 }, .bfloat16),
        .draft_kraw = try s_arena.allocTensor(&.{ 7, 128 }, .bfloat16),
        .draft_stream = try s_arena.allocTensor(&.{ 1, 8192 }, .bfloat16),
        .head_pos_base = 1,
    };
    var tok_buf: [80]u32 = @splat(3);
    var id_buf: [160]u8 = undefined;

    for (mtp_n_toks) |n_tok| {
        mtp_st.reset();
        try sc_arena.reset();
        rec.resetTrace();
        const host_sc: drafter_mtp.MtpHostScratch = .{
            .tok_ids = try sc_arena.allocTensor(&.{@intCast(n_tok)}, .int32),
            .ones_lr = try sc_arena.allocTensor(&.{ @intCast(n_tok), 256 }, .bfloat16),
            .two_s = try sc_arena.allocTensor(&.{1}, .bfloat16),
        };
        var sc_cur = drafter_mtp.ScratchCursor.fromArena(&sc_arena);
        var cb = try rec.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try drafter_mtp.encodeObserveTrunk(
            rec.ctx.dev,
            fc_dispatch.FcCache.runtimeOnly(&rec.ctx.pipelines),
            &enc,
            &sc_cur,
            host_sc,
            &weights,
            &mtp_w,
            cfg,
            v.active_route,
            &mtp_st,
            vh_stream,
            tok_buf[0..n_tok],
            0,
            null,
        );
        enc.end();
        _ = try cb.commitAndWait();
        try testing.expect(rec.trace().launches.items.len > 0);
        const cid = try std.fmt.bufPrint(&id_buf, "{s}/mtp_observe/m{d}", .{ pack_name, n_tok - 1 });
        try rec.trace().appendGoldenCase(allocator, out, cid);
    }

    // ── 2. DFlash2 synthetic weights + Q2 LM head ──
    const df2_cfg: drafter_dflash2.DFlash2Config = .{
        .hidden_size = 2048,
        .vocab_size = cfg.vocab_size,
        .num_hidden_layers = 1,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 128,
        .intermediate_size = 6144,
        .sliding_window = 2048,
        .block_size = 8,
        .mask_token_id = 248077,
        .num_target_layers = 5,
        .conv_kernel_size = 2,
        .conv_group_size = 16,
    };
    const df2_ring_cap: u32 = 2048;
    var df2_k_rings = [_]qs.Tensor{try s_arena.allocTensor(&.{ 2, @intCast(df2_ring_cap), 128 }, .bfloat16)};
    var df2_v_rings = [_]qs.Tensor{try s_arena.allocTensor(&.{ 2, @intCast(df2_ring_cap), 128 }, .bfloat16)};
    var df2_taps: [5]qs.Tensor = undefined;
    for (0..5) |ti| {
        df2_taps[ti] = try s_arena.allocTensor(&.{ 16, 2048 }, .bfloat16);
    }
    const df2_conv_base = try w_arena.allocTensor(&.{ 2, 2, 2048 }, .bfloat16);
    const df2_conv_proj: model_weights.LinearTensor = .{ .bf16 = try w_arena.allocTensor(&served_capture.CAPTURED_DFLASH2_CONV_PROJ_SHAPE, .bfloat16) };
    const df2_ln = try w_arena.allocTensor(&.{2048}, .bfloat16);
    const df2_qk_norm = try w_arena.allocTensor(&.{128}, .bfloat16);
    const df2_selector: drafter_dflash2.CandidateSelectorWeights = .{
        .hidden_projection = .{ .bf16 = try w_arena.allocTensor(&.{ 256, 2048 }, .bfloat16) },
        .predecessor_codebook = try w_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 256 }, .bfloat16),
        .successor_codebook = try w_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 256 }, .bfloat16),
    };
    var df2_layers = [_]drafter_dflash2.DFlash2LayerWeights{.{
        .input_layernorm = df2_ln,
        .post_attention_layernorm = df2_ln,
        .qkv_proj = try allocQ4G64Linear(&w_arena, 2560, 2048),
        .kv_proj = try allocQ4G64Linear(&w_arena, 512, 2048),
        .o_proj = try allocQ4G64Linear(&w_arena, 2048, 2048),
        .q_norm = df2_qk_norm,
        .k_norm = df2_qk_norm,
        .attention_conv = .{ .base_kernel = df2_conv_base, .kernel_projection = df2_conv_proj },
        .gate_up_proj = try allocQ4G64Linear(&w_arena, 12288, 2048),
        .mlp_down = try allocQ4G64Linear(&w_arena, 2048, 6144),
        .mlp_conv = .{ .base_kernel = df2_conv_base, .kernel_projection = df2_conv_proj },
    }};
    const df2_w: drafter_dflash2.DFlash2Weights = .{
        .allocator = allocator,
        .config = df2_cfg,
        .quantized_q4 = true,
        .fc = try allocQ4G64Linear(&w_arena, 2048, 10240),
        .hidden_norm = df2_ln,
        .norm = df2_ln,
        .layers = &df2_layers,
        .selector = df2_selector,
    };
    const df2_lm_q2: model_weights.LmHeadQ2 = .{
        .wq_q2 = try w_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 512 }, .uint8),
        .ws_q2 = try w_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 32 }, .float16),
        .wb_q2 = try w_arena.allocTensor(&.{ @intCast(cfg.vocab_size), 32 }, .float16),
        .suppress_mask = try w_arena.allocTensor(&.{1}, .uint8),
        .vocab = cfg.vocab_size,
        .k_dim = 2048,
    };
    const df2_qpos = try s_arena.allocTensor(&.{1}, .int32);
    const df2_meta5 = try s_arena.allocTensor(&.{5}, .int32);
    const df2_ids8 = try s_arena.allocTensor(&.{8}, .int32);
    const df2_nf = try s_arena.allocTensor(&.{1}, .uint32);

    var df2_slot: drafter_dflash2.DFlash2SlotState = .{
        .k_rings = &df2_k_rings,
        .v_rings = &df2_v_rings,
        .prefill_taps = &df2_taps,
        .ring_cap = df2_ring_cap,
        .sliding_window = df2_cfg.sliding_window,
    };

    // 2a. `encodeDraftBlock` solo (Q2 on & off, splits=1 & splits>=2).
    const saved_q2 = weights.lm_head_q2;
    defer weights.lm_head_q2 = saved_q2;
    for ([_]struct { q_len: u32, ctx_len: u32, use_q2: bool }{
        .{ .q_len = 2, .ctx_len = 16, .use_q2 = true },
        .{ .q_len = 4, .ctx_len = 16, .use_q2 = true },
        .{ .q_len = 8, .ctx_len = 16, .use_q2 = true },
        .{ .q_len = 8, .ctx_len = 2048, .use_q2 = true },
        .{ .q_len = 8, .ctx_len = 16, .use_q2 = false },
    }) |dc| {
        weights.lm_head_q2 = if (dc.use_q2) df2_lm_q2 else null;
        df2_slot.head = 0;
        df2_slot.ctx_len = dc.ctx_len;
        df2_slot.base_pos = 0;
        const attn_plan = try drafter_dflash2.planDraftAttn(&df2_slot, dc.ctx_len, dc.q_len, df2_cfg.sliding_window);
        try sc_arena.reset();
        rec.resetTrace();
        var df2_sc = drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
        var cb = try rec.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try drafter_dflash2.encodeDraftBlock(
            rec.ctx.dev,
            fc_dispatch.FcCache.runtimeOnly(&rec.ctx.pipelines),
            &enc,
            &df2_sc,
            df2_qpos,
            df2_meta5,
            attn_plan,
            &weights,
            &df2_w,
            cfg,
            &df2_slot,
            df2_ids8,
            dc.q_len,
            df2_nf,
        );
        enc.end();
        _ = try cb.commitAndWait();
        try testing.expect(rec.trace().launches.items.len > 0);
        const cid = try std.fmt.bufPrint(&id_buf, "{s}/df2_solo/q{d}/ctx{d}/q2_{d}", .{
            pack_name, dc.q_len, dc.ctx_len, @intFromBool(dc.use_q2),
        });
        try rec.trace().appendGoldenCase(allocator, out, cid);
    }

    // 2b. `encodeDraftSelector` (Q2 top-k selector).
    if (run_selector) {
        weights.lm_head_q2 = df2_lm_q2;
        for ([_]u32{ 2, 4, 8 }) |q_len| {
            df2_slot.head = 0;
            df2_slot.ctx_len = 16;
            df2_slot.base_pos = 0;
            const attn_plan = try drafter_dflash2.planDraftAttn(&df2_slot, 16, q_len, df2_cfg.sliding_window);
            try sc_arena.reset();
            rec.resetTrace();
            const r_i32: i32 = @intCast(q_len - 1);
            const k_sel_i32: i32 = @intCast(df2_cfg.selector_top_k);
            const out_cands = try sc_arena.allocTensor(&.{ r_i32, k_sel_i32 }, .int32);
            const out_probs = try sc_arena.allocTensor(&.{ r_i32, k_sel_i32, k_sel_i32 }, .float32);
            var df2_sc = drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
            var cb = try rec.ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try drafter_dflash2.encodeDraftSelector(
                rec.ctx.dev,
                fc_dispatch.FcCache.runtimeOnly(&rec.ctx.pipelines),
                &enc,
                &df2_sc,
                df2_qpos,
                df2_meta5,
                attn_plan,
                &weights,
                &df2_w,
                cfg,
                &df2_slot,
                df2_ids8,
                q_len,
                out_cands,
                out_probs,
                df2_nf,
            );
            enc.end();
            _ = try cb.commitAndWait();
            try testing.expect(rec.trace().launches.items.len > 0);
            const cid = try std.fmt.bufPrint(&id_buf, "{s}/df2_selector/q{d}", .{ pack_name, q_len });
            try rec.trace().appendGoldenCase(allocator, out, cid);
        }
    }

    // 2c. `encodeDraftBlockBatch` across Q2 Pass-1 borders (`m_draft = 6, 48, 64, 68, 96, 128`).
    const max_places: u32 = 32;
    const pool_ring_cap: u32 = 64;
    var pool_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(max_places), 2, @intCast(pool_ring_cap), 128 }, .bfloat16)};
    var pool_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(max_places), 2, @intCast(pool_ring_cap), 128 }, .bfloat16)};
    const AttnMeta = @TypeOf(drafter_dflash2.planAttnPoolReqMeta(&df2_slot, 16, df2_cfg.sliding_window));
    var all_reqs_buf: [32]drafter_dflash2.PoolRequest = undefined;
    var attn_metas_buf: [32]AttnMeta = undefined;

    for (df2_batch_cases) |bc| {
        weights.lm_head_q2 = if (bc.use_q2) df2_lm_q2 else null;
        const total_rows: u32 = bc.b * bc.w;
        const m_draft: u32 = bc.b * (bc.w - 1);
        for (0..bc.b) |bi| {
            all_reqs_buf[bi] = .{
                .place = @intCast(bi),
                .row0 = @intCast(bi * @as(usize, bc.w)),
                .rows = bc.w,
                .pos = 16,
            };
            attn_metas_buf[bi] = .{ .ctx_start = 0, .eff_ctx_len = 16 };
        }
        try sc_arena.reset();
        rec.resetTrace();
        const req_table_gpu = try sc_arena.allocTensor(&.{ @intCast(bc.b), 4 }, .uint32);
        const attn_meta_gpu = try sc_arena.allocTensor(&.{ @intCast(bc.b), 4 }, .int32);
        var groups = [_]drafter_dflash2.AttnPoolBlockGroup{.{
            .places = max_places,
            .ring_cap = pool_ring_cap,
            .k_rings = &pool_k,
            .v_rings = &pool_v,
            .requests = all_reqs_buf[0..bc.b],
            .attn_reqs = attn_metas_buf[0..bc.b],
            .req_table_gpu = req_table_gpu,
            .attn_meta_gpu = attn_meta_gpu,
        }};
        const plan = try drafter_dflash2.planDraftBatch(&groups, total_rows, bc.w);
        const draft_ids_gpu = try sc_arena.allocTensor(&.{@intCast(total_rows)}, .int32);
        @memset(draft_ids_gpu.hostSlice(i32).?, 3);
        const pos_arr_gpu = try sc_arena.allocTensor(&.{@intCast(total_rows)}, .int32);
        const row_pos_gpu = try sc_arena.allocTensor(&.{@intCast(total_rows)}, .uint32);
        const nf_batch = try sc_arena.allocTensor(&.{1}, .uint32);
        nf_batch.hostSlice(u32).?[0] = 0;

        var df2_sc = drafter_dflash2.ScratchCursor.fromArena(&sc_arena);
        var cb = try rec.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try drafter_dflash2.encodeDraftBlockBatch(
            rec.ctx.dev,
            fc_dispatch.FcCache.runtimeOnly(&rec.ctx.pipelines),
            &enc,
            &df2_sc,
            all_reqs_buf[0..bc.b],
            &groups,
            plan,
            pos_arr_gpu,
            row_pos_gpu,
            null,
            &weights,
            &df2_w,
            cfg,
            draft_ids_gpu,
            nf_batch,
            null,
        );
        enc.end();
        _ = try cb.commitAndWait();
        try testing.expect(rec.trace().launches.items.len > 0);
        const cid = try std.fmt.bufPrint(&id_buf, "{s}/df2_batch/b{d}_w{d}_m{d}/q2_{d}", .{
            pack_name, bc.b, bc.w, m_draft, @intFromBool(bc.use_q2),
        });
        try rec.trace().appendGoldenCase(allocator, out, cid);
    }
}

test "golden_drafter_trace: record unmodified 081b7502 drafter traces" {
    const out_z = std.c.getenv("QWEN4_DRAFTER_GOLDEN_OUT") orelse return;
    const out_path = std.mem.span(out_z);
    if (out_path.len == 0) return;

    const alloc = testing.allocator;
    var tsv: std.ArrayListUnmanaged(u8) = .empty;
    defer tsv.deinit(alloc);
    try tsv.appendSlice(alloc, "# golden drafter launch traces recorded on base 081b750219359f3dc3e4baf847d312e1f37878da via test/step-forms-drafter-golden-gen-081b7502\n");

    // 1. HINT8-E4: MTP observe (`s_len = 1, 8, 16, 64, 65`) + DFlash2 solo/selector/batch (`m_draft = 6, 48, 64, 68, 96, 128`).
    try dumpDrafterVariant(
        alloc,
        &tsv,
        "HINT8-E4",
        .{
            .active_route = .hint8,
            .expert_kind = .hint4v2_s16d16,
            .trunk_format = .hint8,
            .joined = true,
            .ple_format = .hint4v2_s16d16,
            .ple_emb_dim = 2048,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        &.{ 2, 9, 17, 65, 66 },
        &.{
            .{ .b = 2, .w = 4, .use_q2 = true }, // m_draft=6 (q2_m64)
            .{ .b = 16, .w = 5, .use_q2 = true }, // m_draft=64 (q2_m64 boundary)
            .{ .b = 17, .w = 5, .use_q2 = true }, // m_draft=68 (q2_m128 boundary)
            .{ .b = 32, .w = 4, .use_q2 = true }, // m_draft=96 (q2_m128)
            .{ .b = 32, .w = 5, .use_q2 = true }, // m_draft=128 (q2_m128 max)
            .{ .b = 16, .w = 4, .use_q2 = false }, // m_draft=48 (full head fallback)
        },
        true,
    );

    // 2. oQ4e: MTP observe (`s_len = 1, 8, 16, 17, 64, 65`) + DFlash2 solo/batch (`m_draft = 6, 12`).
    try dumpDrafterVariant(
        alloc,
        &tsv,
        "oQ4e",
        .{
            .active_route = .oq4e,
            .expert_kind = .q4_g64,
            .joined = true,
            .quant_gate = true,
            .ple_format = .q4_g32,
            .ple_emb_dim = 1024,
            .ms = &.{1},
            .kv_positions = &.{1},
        },
        &.{ 2, 9, 17, 18, 65, 66 },
        &.{
            .{ .b = 2, .w = 4, .use_q2 = true }, // m_draft=6 (q2_oq4e_m64)
            .{ .b = 4, .w = 4, .use_q2 = true }, // m_draft=12 (q2_oq4e_m64)
        },
        false,
    );

    const io = std.Io.Threaded.global_single_threaded.io();
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = tsv.items });
    std.debug.print("golden_drafter_trace: wrote {d} bytes to {s}\n", .{ tsv.items.len, out_path });
}
