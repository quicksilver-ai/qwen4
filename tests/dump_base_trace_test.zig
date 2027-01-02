// SPDX-License-Identifier: Apache-2.0
//! Standalone base-commit golden launch-trace generator (`3f467755` + `launch_trace.zig` only).
//!
//! Run on branch `test/step-forms-golden-gen-3f467755`:
//!   QWEN4_GOLDEN_TRACE_OUT=<path> zig build test -Dprecompile-metal=false -Dfilter="golden_base_trace"
//!
//! Records every GPU dispatch (`fn_name`, `math_mode`, FCs, 3D grid/TG, barrier epoch, and
//! `binds_hash`) emitted by unmodified `3f467755` across all 7 weight-class/switch configs,
//! `tree_verify` (`2..8` dense & sparse), `decode_batch` (`1..128`), and high-M prompt borders
//! (`511/512/513`, `2047/2048/2049`, `5120/5121`, `5632`).

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const forward_dataflow = qwen4.routes.forward_dataflow;
const forward_plan = qwen4.routes.forward_plan;
const fc_dispatch = qwen4.fc_dispatch;
const launch_trace = qwen4.launch_trace;
const ple_hash = qwen4.ple_hash;
const quickweights = qwen4.quickweights;
const served_capture = qwen4.served_capture;
const step_kernels = qwen4.step_kernels;
const call_telemetry = qwen4.call_telemetry;

fn dumpVariant(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    pack_name: []const u8,
    v: served_capture.SyntheticVariant,
    group_hc: bool,
    group_dense: step_kernels.GroupDense,
    group_gdn_quant: bool,
    group_regdirect: bool,
    solo_ms: []const u32,
    run_sparse_solo: bool,
    run_verify: bool,
    batch_ms: []const u32,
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

    const nh = try ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );

    var max_solo_m: u32 = 128;
    for (solo_ms) |m| max_solo_m = @max(max_solo_m, m);
    const max_step_tokens: u32 = @max(@as(u32, 512), max_solo_m);
    const ctx_win: u32 = if (max_step_tokens > 3840) 8192 else 4096;

    var w_arena = try rec.ctx.createArena(8 * 1024 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try rec.ctx.createArena(1024 * 1024 * 1024);
    defer s_arena.deinit();
    var weights = try served_capture.buildSyntheticWeights(allocator, &w_arena, cfg, v);
    defer weights.deinit();
    weights.group_hc = group_hc;

    const fast_caps = forward_dataflow.FastWeightCaps.fromWeights(&weights, true);
    const max_batch: u32 = if (v.active_route == .hint8) 128 else 16;
    const sc_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(
        cfg,
        v.active_route,
        ctx_win,
        max_step_tokens,
        max_batch,
        32,
        16,
        128,
        cfg.shared_expert_intermediate_size,
        @intCast(v.ple_emb_dim),
        cfg.ple_conv_kernel,
        true,
        nh.n_heads,
        fast_caps,
    );
    var sc_arena = try rec.ctx.createArena(@intCast(sc_bytes * 2));
    defer sc_arena.deinit();

    const gdn_dtype: qs.DType = if (cfg.gdn_state_f32) .float32 else .bfloat16;
    var states: [2][3]quickweights.GdnStateDvDk = undefined;
    var convs: [2][3]qs.Tensor = undefined;
    for (&states, &convs) |*st_arr, *cv_arr| {
        for (st_arr) |*t| t.* = .{ .raw = try s_arena.allocTensor(&.{ 1, 32, 128, 128 }, gdn_dtype) };
        for (cv_arr) |*t| t.* = try s_arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
    }
    var kv_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
    var kv_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, @intCast(ctx_win), 256 }, .bfloat16)};
    var pool = [_]qs.Tensor{try s_arena.allocTensor(&.{ @intCast(ctx_win / 4), 128 }, .bfloat16)};
    var tail = [_]qs.Tensor{try s_arena.allocTensor(&.{ 4, 128 }, .bfloat16)};
    var tail_len = [_]u32{1};
    var blocks = [_]u32{0};
    const ple_st_len: i32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple.ngram_size);
    const ple_cs = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16);
    const ple_cs_alt = try s_arena.allocTensor(&.{ 1, ple_st_len, 8192 }, .bfloat16);
    const logits_f32 = try s_arena.allocTensor(&.{ @intCast(max_batch), @intCast(cfg.vocab_size) }, .float32);
    const tok_buf = try allocator.alloc(u32, max_solo_m);
    defer allocator.free(tok_buf);
    @memset(tok_buf, 3);
    var id_buf: [128]u8 = undefined;

    for (solo_ms) |m| {
        const regime: forward_plan.ExecRegime = if (m == 1) .decode_batch else .prefill;
        tail_len[0] = 1;
        blocks[0] = 0;
        var slot: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &states[0],
            .gdn_conv_states = &convs[0],
            .gdn_states_alt = &states[1],
            .gdn_conv_states_alt = &convs[1],
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kv_k,
            .kv_v_caches = &kv_v,
            .qsa_k_pools = &pool,
            .qsa_k_raw_tails = &tail,
            .qsa_k_tail_lens = &tail_len,
            .qsa_nb_cached = &blocks,
            .ple_conv_state = ple_cs,
            .ple_conv_state_alt = ple_cs_alt,
            .ple_conv_valid = true,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = true,
            .kv_pos = 1,
            .logits_f32 = logits_f32,
        };
        var tel: call_telemetry.CallTelemetry = .{};
        rec.resetTrace();
        _ = try forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
            fc_dispatch.FcContext.runtimeOnly(&rec.ctx),
            &sc_arena,
            &weights,
            cfg,
            v.active_route,
            regime,
            tok_buf[0..m],
            null,
            &slot,
            true,
            null,
            null,
            null,
            null,
            &nh,
            &tel,
            false,
            null,
        );
        const cid = try std.fmt.bufPrint(&id_buf, "{s}/{s}/m{d}/kv1", .{ pack_name, @tagName(regime), m });
        try rec.trace().appendGoldenCase(allocator, out, cid);
    }

    if (run_sparse_solo) {
        for ([_]u32{ 1, 64 }) |m| {
            const regime: forward_plan.ExecRegime = if (m == 1) .decode_batch else .prefill;
            tail_len[0] = 0;
            blocks[0] = 2052 / 4;
            var slot: forward_dataflow.SlotDataflowState = .{
                .gdn_states = &states[0],
                .gdn_conv_states = &convs[0],
                .gdn_states_alt = &states[1],
                .gdn_conv_states_alt = &convs[1],
                .gdn_buf_idx = @splat(0),
                .kv_k_caches = &kv_k,
                .kv_v_caches = &kv_v,
                .qsa_k_pools = &pool,
                .qsa_k_raw_tails = &tail,
                .qsa_k_tail_lens = &tail_len,
                .qsa_nb_cached = &blocks,
                .ple_conv_state = ple_cs,
                .ple_conv_state_alt = ple_cs_alt,
                .ple_conv_valid = true,
                .ple_prev_toks = @splat(1),
                .ple_prev_valid = true,
                .kv_pos = 2052,
                .logits_f32 = logits_f32,
            };
            var tel: call_telemetry.CallTelemetry = .{};
            rec.resetTrace();
            _ = try forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
                fc_dispatch.FcContext.runtimeOnly(&rec.ctx),
                &sc_arena,
                &weights,
                cfg,
                v.active_route,
                regime,
                tok_buf[0..m],
                null,
                &slot,
                true,
                null,
                null,
                null,
                null,
                &nh,
                &tel,
                false,
                null,
            );
            const cid = try std.fmt.bufPrint(&id_buf, "{s}/{s}/m{d}/kv2052", .{ pack_name, @tagName(regime), m });
            try rec.trace().appendGoldenCase(allocator, out, cid);
        }
    }

    if (run_verify) {
        var gdn_pk: [3]qs.Tensor = undefined;
        var gdn_pv: [3]qs.Tensor = undefined;
        var gdn_pg: [3]qs.Tensor = undefined;
        var gdn_ci: [3]qs.Tensor = undefined;
        var oq_qkv: [3]qs.Tensor = undefined;
        var oq_z: [3]qs.Tensor = undefined;
        var oq_b: [3]qs.Tensor = undefined;
        var oq_a: [3]qs.Tensor = undefined;
        for (0..3) |gi| {
            gdn_pk[gi] = try s_arena.allocTensor(&.{ 8, 16, 128 }, .float32);
            gdn_pv[gi] = try s_arena.allocTensor(&.{ 8, 32, 128 }, .float32);
            gdn_pg[gi] = try s_arena.allocTensor(&.{ 8, 32, 2 }, .float32);
            gdn_ci[gi] = try s_arena.allocTensor(&.{ 11, 8192 }, .bfloat16);
            oq_qkv[gi] = try s_arena.allocTensor(&.{ 8, 8192 }, .bfloat16);
            oq_z[gi] = try s_arena.allocTensor(&.{ 8, 4096 }, .bfloat16);
            oq_b[gi] = try s_arena.allocTensor(&.{ 8, 32 }, .bfloat16);
            oq_a[gi] = try s_arena.allocTensor(&.{ 8, 32 }, .bfloat16);
        }
        var cand_k = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
        var cand_v = [_]qs.Tensor{try s_arena.allocTensor(&.{ 1, 2, 8, 256 }, .bfloat16)};
        var cand_kr = [_]qs.Tensor{try s_arena.allocTensor(&.{ 8, 128 }, .bfloat16)};
        const ple_cat = try s_arena.allocTensor(&.{ 1, ple_st_len + 8, 8192 }, .bfloat16);
        const vh_stream = try s_arena.allocTensor(&.{ 8, 8192 }, .bfloat16);

        const v_cases = [_]struct { m: u32, kv: u32 }{
            .{ .m = 2, .kv = 16 },
            .{ .m = 3, .kv = 16 },
            .{ .m = 4, .kv = 16 },
            .{ .m = 5, .kv = 16 },
            .{ .m = 6, .kv = 16 },
            .{ .m = 7, .kv = 16 },
            .{ .m = 8, .kv = 16 },
            .{ .m = 2, .kv = 2052 },
            .{ .m = 4, .kv = 2052 },
            .{ .m = 8, .kv = 2052 },
        };
        for (v_cases) |vc| {
            tail_len[0] = vc.kv % 4;
            blocks[0] = vc.kv / 4;
            var slot_v: forward_dataflow.SlotDataflowState = .{
                .gdn_states = &states[0],
                .gdn_conv_states = &convs[0],
                .gdn_states_alt = &states[1],
                .gdn_conv_states_alt = &convs[1],
                .gdn_buf_idx = @splat(0),
                .kv_k_caches = &kv_k,
                .kv_v_caches = &kv_v,
                .qsa_k_pools = &pool,
                .qsa_k_raw_tails = &tail,
                .qsa_k_tail_lens = &tail_len,
                .qsa_nb_cached = &blocks,
                .ple_conv_state = ple_cs,
                .ple_conv_state_alt = ple_cs_alt,
                .ple_conv_valid = true,
                .ple_prev_toks = @splat(1),
                .ple_prev_valid = true,
                .kv_pos = vc.kv,
                .logits_f32 = logits_f32,
                .verify_capture = .{
                    .gdn_pk = &gdn_pk,
                    .gdn_pv = &gdn_pv,
                    .gdn_pg = &gdn_pg,
                    .gdn_conv_in = &gdn_ci,
                    .oq4e_gdn_qkv = &oq_qkv,
                    .oq4e_gdn_z = &oq_z,
                    .oq4e_gdn_b = &oq_b,
                    .oq4e_gdn_a = &oq_a,
                    .attn_cand_k = &cand_k,
                    .attn_cand_v = &cand_v,
                    .attn_cand_kraw = &cand_kr,
                    .ple_conv_cat = ple_cat,
                    .verify_h_stream = vh_stream,
                    .has_verify_h_stream = true,
                },
            };
            var tel: call_telemetry.CallTelemetry = .{};
            rec.resetTrace();
            _ = try forward_dataflow.executeForwardStepTreeWithTopKAndCachedPle(
                fc_dispatch.FcContext.runtimeOnly(&rec.ctx),
                &sc_arena,
                &weights,
                cfg,
                v.active_route,
                .tree_verify,
                tok_buf[0..vc.m],
                null,
                &slot_v,
                true,
                null,
                null,
                null,
                null,
                &nh,
                &tel,
                false,
                null,
            );
            const cid = try std.fmt.bufPrint(&id_buf, "{s}/tree_verify/m{d}/kv{d}", .{ pack_name, vc.m, vc.kv });
            try rec.trace().appendGoldenCase(allocator, out, cid);
        }
    }
    tail_len[0] = 1;
    blocks[0] = 0;

    for (batch_ms) |rows| {
        var host = std.heap.ArenaAllocator.init(allocator);
        defer host.deinit();
        const ha = host.allocator();

        const first: forward_dataflow.SlotDataflowState = .{
            .gdn_states = &states[0],
            .gdn_conv_states = &convs[0],
            .gdn_states_alt = &states[1],
            .gdn_conv_states_alt = &convs[1],
            .gdn_buf_idx = @splat(0),
            .kv_k_caches = &kv_k,
            .kv_v_caches = &kv_v,
            .qsa_k_pools = &pool,
            .qsa_k_raw_tails = &tail,
            .qsa_k_tail_lens = &tail_len,
            .qsa_nb_cached = &blocks,
            .ple_conv_state = ple_cs,
            .ple_conv_state_alt = ple_cs_alt,
            .ple_conv_valid = true,
            .ple_prev_toks = @splat(1),
            .ple_prev_valid = true,
            .kv_pos = 1,
            .logits_f32 = logits_f32,
        };
        const slot_states = try ha.alloc(forward_dataflow.SlotDataflowState, rows);
        const slot_ptrs = try ha.alloc(*forward_dataflow.SlotDataflowState, rows);
        for (slot_ptrs, slot_states) |*p, *s| {
            s.* = first;
            p.* = s;
        }
        const tokens = try ha.alloc(u32, rows);
        @memset(tokens, 3);
        const one_each = try ha.alloc(u32, rows);
        @memset(one_each, 1);
        const group: forward_dataflow.GroupRows = try .init(try ha.alloc(u32, rows), one_each, @intCast(rows));
        const n: i32 = @intCast(rows);

        try sc_arena.reset();
        const prep = try forward_dataflow.prepareGroupStep(
            rec.ctx.dev,
            &sc_arena,
            &weights,
            cfg,
            v.active_route,
            tokens,
            group,
            slot_ptrs,
            try ha.alloc(forward_dataflow.BatchedRequestMeta, rows),
            try .init(ha, rows),
            null,
            &nh,
            null,
            group_dense,
            group_gdn_quant,
            group_regdirect,
            false,
        );
        const head: forward_dataflow.BatchedDecodeLmMode = .{ .topk = .{
            .k_req = 1,
            .out_idx = try sc_arena.allocTensor(&.{ n, 1 }, .int32),
            .out_val = try sc_arena.allocTensor(&.{ n, 1 }, .float32),
            .part_val = try sc_arena.allocTensor(&.{ n, 64 }, .float32),
            .part_idx = try sc_arena.allocTensor(&.{ n, 64 }, .int32),
            .nonfinite_flag = try sc_arena.allocTensor(&.{1}, .uint32),
            .scratch_logits_f32 = logits_f32,
        } };
        rec.resetTrace();
        var cb = try rec.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        var tel: call_telemetry.CallTelemetry = .{};
        _ = try forward_dataflow.encodeBatchedDecodeStepIntoEncoder(
            rec.ctx.dev,
            fc_dispatch.FcContext.runtimeOnly(&rec.ctx).cache(),
            &enc,
            null,
            null,
            &sc_arena,
            &prep,
            &weights,
            cfg,
            v.active_route,
            slot_ptrs,
            head,
            &tel,
        );
        enc.end();
        _ = try cb.commitAndWait();
        const cid = try std.fmt.bufPrint(&id_buf, "{s}/decode_batch/m{d}/kv1", .{ pack_name, rows });
        try rec.trace().appendGoldenCase(allocator, out, cid);
    }
}

test "golden_base_trace: record unmodified 3f467755 launch traces" {
    const alloc = testing.allocator;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(alloc);
    try out.appendSlice(alloc, "# golden launch traces recorded on base 3f46775557943072616fdd558b6413aa70fc3584 via test/step-forms-golden-gen-3f467755\n");

    // 1. HINT8-E4 (`hint4v2_s16d16`, switches ON + high-M prompt borders + tree_verify 2..8).
    try dumpVariant(
        alloc,
        &out,
        "HINT8-E4-on",
        .{ .active_route = .hint8, .expert_kind = .hint4v2_s16d16, .trunk_format = .hint8, .joined = true, .ple_format = .hint4v2_s16d16, .ple_emb_dim = 2048, .ms = &.{1}, .kv_positions = &.{1} },
        true,
        .one_launch_i8,
        false,
        true,
        &.{ 1, 4, 8, 12, 13, 16, 17, 32, 33, 63, 64, 65, 511, 512, 513, 2047, 2048, 2049, 5120, 5121, 5632 },
        true,
        true,
        &.{ 2, 12, 13, 16, 17, 23, 24, 32, 64, 65, 96, 128 },
    );
    // 2. HINT8-E4 with switches OFF.
    try dumpVariant(
        alloc,
        &out,
        "HINT8-E4-off",
        .{ .active_route = .hint8, .expert_kind = .hint4v2_s16d16, .trunk_format = .hint8, .joined = true, .ple_format = .hint4v2_s16d16, .ple_emb_dim = 2048, .ms = &.{1}, .kv_positions = &.{1} },
        false,
        .pieces,
        false,
        false,
        &.{ 1, 16, 64, 65 },
        false,
        false,
        &.{ 2, 16, 17, 64, 65, 96, 128 },
    );
    // 3. HINT8-E5 (`hint5v2_s16d16`, non-hint4v2 v2 expert pack: unified_chunked in groups + high-M prompt borders).
    try dumpVariant(
        alloc,
        &out,
        "HINT8-E5",
        .{ .active_route = .hint8, .expert_kind = .hint5v2_s16d16, .trunk_format = .hint8, .joined = true, .ple_format = .hint4v2_s16d16, .ple_emb_dim = 2048, .ms = &.{1}, .kv_positions = &.{1} },
        true,
        .one_launch_i8,
        false,
        true,
        &.{ 1, 4, 16, 17, 64, 65, 511, 512, 513, 2047, 2048, 2049, 5120, 5121, 5632 },
        true,
        false,
        &.{ 2, 12, 13, 16, 17, 23, 24, 32, 64, 65, 96, 128 },
    );
    // 4. HINT8-E8 (`hint8` experts).
    try dumpVariant(
        alloc,
        &out,
        "HINT8-E8",
        .{ .active_route = .hint8, .expert_kind = .hint8, .trunk_format = .hint8, .joined = true, .ple_format = .hint4l_g16, .ple_emb_dim = 1024, .ms = &.{1}, .kv_positions = &.{1} },
        true,
        .one_launch_i8,
        false,
        false,
        &.{ 1, 4, 5, 16, 17, 64, 65, 511, 512, 2048, 5120, 5121, 5632 },
        true,
        false,
        &.{ 2, 4, 5, 16, 17, 32, 64 },
    );
    // 5. HINT4L (`hint4l` experts + HINT8 trunk, crossing h4l_unpack_min_m=512 and h4l_inline_s1_max_m=5120).
    try dumpVariant(
        alloc,
        &out,
        "HINT4L",
        .{ .active_route = .hint8, .expert_kind = .hint4l, .trunk_format = .hint8, .joined = true, .ple_format = .hint4l_g16, .ple_emb_dim = 1024, .ms = &.{1}, .kv_positions = &.{1} },
        true,
        .one_launch_i8,
        false,
        false,
        &.{ 1, 4, 16, 17, 64, 65, 511, 512, 513, 2047, 2048, 2049, 5120, 5121, 5632 },
        true,
        false,
        &.{ 2, 16, 17, 32, 64 },
    );
    // 6. Packed trunk HINT6-E4 (`hint6v2_s16d16` trunk + `hint4v2_s16d16` experts).
    try dumpVariant(
        alloc,
        &out,
        "HINT6-E4-packed",
        .{ .active_route = .hint8, .expert_kind = .hint4v2_s16d16, .trunk_format = .hint6v2_s16d16, .joined = true, .ple_format = .hint4v2_s16d16, .ple_emb_dim = 2048, .ms = &.{1}, .kv_positions = &.{1} },
        false,
        .one_launch_i8,
        false,
        false,
        &.{ 1, 12, 13, 16, 64, 65, 511, 512, 513, 2048, 5120, 5121 },
        true,
        false,
        &.{ 2, 16, 17, 32, 64 },
    );
    // 7. oQ4e (`q4_g64` experts + affine Q8-G64 trunk + Q6-G64 LM head + tree_verify 2..8 + 511/512/513).
    try dumpVariant(
        alloc,
        &out,
        "oQ4e",
        .{ .active_route = .oq4e, .expert_kind = .q4_g64, .joined = true, .quant_gate = true, .ple_format = .q4_g32, .ple_emb_dim = 1024, .ms = &.{1}, .kv_positions = &.{1} },
        false,
        .pieces,
        false,
        false,
        &.{ 1, 4, 16, 17, 32, 63, 64, 65, 511, 512, 513 },
        true,
        true,
        &.{ 2, 8, 16 },
    );

    const out_path: []const u8 = if (std.c.getenv("QWEN4_GOLDEN_TRACE_OUT")) |p|
        std.mem.span(p)
    else
        "tests/fixtures/step_forms_launch_trace_3f467755.tsv";
    const io = std.Io.Threaded.global_single_threaded.io();
    if (std.fs.path.dirname(out_path)) |dir| {
        std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    }
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = out_path,
        .data = out.items,
    });
}
