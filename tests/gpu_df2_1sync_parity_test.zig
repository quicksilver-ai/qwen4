// SPDX-License-Identifier: Apache-2.0
//! Issue #207 Item 2 Part 2 GPU Parity & Contract Tests: Single-Sync Greedy DFlash2 Rounds.
//!
//! Proves on live Metal GPU (`rt_jit == 0`, 0-ULP bit-exact):
//!   1. Direct KGDAG unit parity & abort zero-write proofs for all 3 new kernels:
//!      - `qwen4_spec_verify_greedy`: branching trees, lowest-index child tie-break, linear chains,
//!        EOS stop, `rem_budget` cap, `ToolGateState` `think_end` truncation, DFlash2 ring wrap +
//!        sliding-window eviction, and non-finite / out-of-range abort (`out_n_path[0] == 0`,
//!        `out_df2_pos[1] == 0`, `out_meta[7] == 1`).
//!      - `qwen4_kv_path_gather_append_dyn_bf16`: 0-ULP vs static `encodeKvPathGatherAppend` across
//!        `k_commit = 1, 3, 5, 8` on branching paths, plus `n_path[0] == 0` canary zero-write proof.
//!      - `turbonax_qsa.qsa_pool_k_prep_with_tail_dyn_bf16`: 0-ULP vs served `fc_dispatch.encodeQsaPoolKPrepWithTail`
//!        (both `k_pool` and updated `raw_tail`) across ALL `t_len in 0..3`, `k_commit in 0..8`,
//!        `rope_dims in {0, 64, 128}`, plus `n_path[0] == 0` canary zero-write proof.
//!   2. Full 2-layer HINT8/HINT4L + resident PLE + DFlash2 Selector Tree live GPU E2E parity:
//!      - Slot 0 (`verifyCommitAndDraftNextTree`, 1 sync/round) vs Slot 1 (unfused
//!        `verifySpeculativeTree + quickdraft.verifyGreedy + commitAndDraftNextTree`, 2 syncs/round)
//!        across 4 consecutive branching rounds (crossing QSA `t_len` block boundaries & DFlash2 ring
//!        wrap): 0-ULP bit-identical tokens, `next_tree`, cursors, AND every live persistent buffer
//!        byte (`kv_{k,v}_caches`, `qsa_k_pools`, `qsa_k_raw_tails`, active GDN state & conv,
//!        `ple_conv_state`, `dflash2_slots.{k,v}_rings`), with `rt_jit == 0` and `late_fc == 0`.
//!      - Mid-round EOS stop & `ToolGateState` `think_end` truncation: exact truncation & `next_tree == null`.
//!      - Real GPU BF16 NaN in target verify: `error.NonFiniteLogits`, zero cursor advance, zero live
//!        buffer mutation across KV/QSA/PLE/DFlash2 ring.
//!      - Real GPU BF16 NaN ONLY in Round `N+1` DFlash2 draft (`#237` B1 rule): Round `N` STILL succeeds
//!        with exact Round `N` tokens & cursors and returns `next_tree == null`.

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const turbonax_quant = @import("turbonax_quant");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_qsa = @import("turbonax_qsa");

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| {
        const f: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
        v.* = qs.f32ToBf16(f);
    }
}

fn fillI8(t: qs.Tensor, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (t.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -32, 32));
}

fn fillU8(t: qs.Tensor, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    rng.random().bytes(t.hostSlice(u8).?);
}

fn fillU64(t: qs.Tensor, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    for (t.hostSlice(u64).?) |*v| v.* = rng.random().int(u64);
}

fn allocH8(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
    const wq = try a.allocTensor(&.{ n, k }, .int8);
    const ws = try a.allocTensor(&.{ @divExact(k, 256), n }, .float32);
    fillI8(wq, seed);
    @memset(ws.hostSlice(f32).?, sc);
    return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
}

fn allocBf(a: *qs.Arena, n: i32, k: i32, seed: u64, sc: f32) !qwen4.model_weights.LinearTensor {
    const w = try a.allocTensor(&.{ n, k }, .bfloat16);
    fillBf16(w.hostSlice(u16).?, seed, sc);
    return .{ .bf16 = w };
}

test "GPU unit parity: qwen4_spec_verify_greedy, qwen4_kv_path_gather_append_dyn_bf16, qsa_pool_k_prep_with_tail_dyn_bf16 (0-ULP, abort zero-write, rt_jit==0)" {
    const alloc = testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8);
    // Prewarm the FC-specialized static & dyn `QsaPoolKPrepWithTailCore` variants across all tested `rope_dims`.
    for ([_]u32{ 0, 64, 128 }) |rd| {
        _ = try turbonax_qsa.prewarmPoolKPrepWithTail(ctx.dev, &ctx.pipelines, 4, rd);
        _ = try turbonax_qsa.prewarmPoolKPrepWithTailDyn(ctx.dev, &ctx.pipelines, 4, rd);
    }
    const fc_cache = qwen4.fc_dispatch.FcCache.prewarmed(&ctx.pipelines);
    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) ctx.dev.runtimeCompileCount() else 0;
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // ── 1. `qwen4_spec_verify_greedy` vs CPU `quickdraft.verifyGreedy` + `ToolGateState` + `planDraftAttn` ──
    {
        const tokens = [_]u32{ 10, 20, 30, 40, 20, 50, 60, 70 };
        const parents = [_]i16{ -1, 0, 0, 1, 0, 2, 5, 5 }; // note duplicate token 20 at children 1 and 4 -> lowest index (1) wins!
        const tree = try qwen4.spec_tree.SpecTree.fromNodes(&tokens, &parents);
        const Case = struct {
            name: []const u8,
            argmax: [8]i32,
            nf: u32 = 0,
            eos: []const i32 = &.{},
            rem_budget: u32 = 16,
            max_tokens_rem: u32 = 16,
            think_end: u32 = qwen4.engine_entry.no_token,
            base_pos: u32 = 100,
            df2_head: u32 = 508,
            df2_ctx_len: u32 = 510,
            df2_base_pos: u32 = 10,
            exp_abort: bool = false,
        };
        const cases = [_]Case{
            // Branching path 0 -> 2 -> 5 -> 7, bonus 99 (triggers DFlash2 ring wrap & eviction).
            .{ .name = "branch_wrap", .argmax = .{ 30, 40, 50, 91, 92, 70, 93, 99 } },
            // Lowest-index child tie-break: children 1 and 4 both have token 20 -> must pick child 1, then 3 (40).
            .{ .name = "tie_lowest_child", .argmax = .{ 20, 40, 50, 88, 92, 70, 93, 99 } },
            // EOS mid-tree on node 2 (want = 50 is EOS).
            .{ .name = "eos_mid", .argmax = .{ 30, 40, 50, 91, 92, 70, 93, 99 }, .eos = &.{50} },
            // `rem_budget == 2` caps at 1 accepted draft + 1 bonus (emitted_len == 2).
            .{ .name = "budget_cap", .argmax = .{ 30, 40, 50, 91, 92, 70, 93, 99 }, .rem_budget = 2 },
            // `think_end` at emitted[0] == 30 truncates 4-token path to keep = 1 (`hit_think_end == 2`).
            .{ .name = "think_end_trunc", .argmax = .{ 30, 40, 50, 91, 92, 70, 93, 99 }, .think_end = 30 },
            // Non-finite verify flag -> abort (`out_n_path = 0`, `out_df2_pos[1] = 0`, `out_meta[7] = 1`).
            .{ .name = "abort_nonfinite", .argmax = .{ 30, 40, 50, 91, 92, 70, 93, 99 }, .nf = 1, .exp_abort = true },
            // Out-of-range argmax >= vocab_size -> abort.
            .{ .name = "abort_oob", .argmax = .{ 30, 40, 1024, 91, 92, 70, 93, 99 }, .exp_abort = true },
        };

        const ple_state_len: u32 = 6;
        const ring_cap: u32 = 512;
        const sw: u32 = 512;
        const q_len: u32 = 8;

        for (cases) |tc| {
            try arena.reset();
            const verify_in = try arena.allocTensor(&.{80}, .int32);
            const vis = verify_in.hostSlice(i32).?;
            @memset(vis, 0);
            for (0..8) |i| {
                vis[i] = @intCast(tokens[i]);
                vis[8 + i] = @intCast(parents[i]);
            }
            for (tc.eos, 0..) |e, ei| vis[16 + ei] = e;

            const am = try arena.allocTensor(&.{8}, .int32);
            @memcpy(am.hostSlice(i32).?, &tc.argmax);
            const nf = try arena.allocTensor(&.{1}, .uint32);
            nf.hostSlice(u32).?[0] = tc.nf;

            const out_path = try arena.allocTensor(&.{8}, .int32);
            const out_n_path = try arena.allocTensor(&.{1}, .int32);
            const out_conv = try arena.allocTensor(&.{3}, .int32);
            const out_ple = try arena.allocTensor(&.{@intCast(ple_state_len)}, .int32);
            const out_df2_pos = try arena.allocTensor(&.{2}, .int32);
            const out_df2_ids = try arena.allocTensor(&.{@intCast(q_len)}, .int32);
            @memset(out_df2_ids.hostSlice(i32).?, 777);
            const out_df2_qpos = try arena.allocTensor(&.{1}, .int32);
            const out_df2_ameta = try arena.allocTensor(&.{5}, .int32);
            const out_meta = try arena.allocTensor(&.{16}, .uint32);

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeSpecVerifyGreedy(ctx.dev, &ctx.pipelines, &enc, .{
                .verify_in_i32 = verify_in,
                .verify_argmax = am,
                .verify_nonfinite = nf,
                .out_path = out_path,
                .out_n_path = out_n_path,
                .out_conv_rows = out_conv,
                .out_ple_rows = out_ple,
                .out_df2_pos = out_df2_pos,
                .out_df2_draft_ids = out_df2_ids,
                .out_df2_q_pos = out_df2_qpos,
                .out_df2_attn_meta = out_df2_ameta,
                .out_meta = out_meta,
                .active_len = 8,
                .vocab_size = 1024,
                .n_eos = @intCast(tc.eos.len),
                .rem_budget = tc.rem_budget,
                .max_tokens_rem = tc.max_tokens_rem,
                .think_end_tok = tc.think_end,
                .base_pos = tc.base_pos,
                .ple_state_len = ple_state_len,
                .df2_head = tc.df2_head,
                .df2_ctx_len = tc.df2_ctx_len,
                .df2_base_pos = tc.df2_base_pos,
                .df2_ring_cap = ring_cap,
                .df2_sliding_window = sw,
                .df2_q_len = q_len,
                .df2_attn_want = qwen4.drafter_dflash2.defaultAttnSplitWant(),
            });
            enc.end();
            _ = try cb.commitAndWait();

            const ms = out_meta.hostSlice(u32).?;
            if (tc.exp_abort) {
                try testing.expectEqual(@as(u32, 1), ms[7]);
                try testing.expectEqual(@as(i32, 0), out_n_path.hostSlice(i32).?[0]);
                try testing.expectEqual(@as(i32, 0), out_df2_pos.hostSlice(i32).?[1]);
                for (0..ple_state_len) |dr| {
                    try testing.expectEqual(@as(i32, @intCast(dr)), out_ple.hostSlice(i32).?[dr]);
                }
                continue;
            }

            try testing.expectEqual(@as(u32, 0), ms[7]);
            const ref_df2_cfg: qwen4.drafter_dflash2.DFlash2Config = .{ .block_size = 8, .sliding_window = sw };
            const qd_sess = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, tc.base_pos, 64, tokens[0], ref_df2_cfg.toQuickDraftConfig(8));
            defer qd_sess.destroy();
            const qdt = tree.toQuickDraftTree();
            const pr = try qd_sess.packTreeRound(&qdt);
            var am_u32: [8]u32 = undefined;
            for (tc.argmax, 0..) |v, i| am_u32[i] = @intCast(v);
            var verdict = try qd_sess.verifyGreedy(&pr, &am_u32, tc.eos, tc.rem_budget);
            var tg = qwen4.engine_entry.ToolGateState.init(if (tc.think_end != qwen4.engine_entry.no_token) &.{ 111, 222 } else &.{}, tc.think_end);
            if (tg.waitingForThinkEnd()) {
                const pre_emit = if (verdict.stopped_on_eos)
                    (if (verdict.emitted_len > 0) verdict.emitted_len - 1 else 0)
                else
                    @min(verdict.emitted_len, @as(usize, tc.max_tokens_rem));
                _ = tg.applyToSpeculativeVerdict(&verdict, pre_emit);
            }

            try testing.expectEqual(verdict.accepted, ms[0]);
            try testing.expectEqual(verdict.k_commit, ms[1]);
            try testing.expectEqual(verdict.bonus_token, ms[2]);
            try testing.expectEqual(@as(u32, if (verdict.stopped_on_eos) 1 else 0), ms[3]);
            try testing.expectEqual(@as(u32, @intCast(verdict.emitted_len)), ms[5]);
            try testing.expectEqual(@as(u32, verdict.raw.terminal_node), ms[6]);
            try testing.expectEqual(@as(i32, @intCast(verdict.k_commit)), out_n_path.hostSlice(i32).?[0]);
            for (verdict.acceptedPathSlice(), 0..) |node, pi| {
                try testing.expectEqual(@as(i32, @intCast(node)), out_path.hostSlice(i32).?[pi]);
            }
            for (0..verdict.emitted_len) |ei| {
                try testing.expectEqual(verdict.emitted[ei], ms[8 + ei]);
            }
            // Verify DFlash2 ring plan + `attn_meta` matches `planAppend` + `planDraftAttn` bit-exact!
            var ds_ref: qwen4.drafter_dflash2.DFlash2SlotState = .{
                .k_rings = &.{},
                .v_rings = &.{},
                .ring_cap = ring_cap,
                .sliding_window = sw,
                .head = tc.df2_head,
                .ctx_len = tc.df2_ctx_len,
                .base_pos = tc.df2_base_pos,
            };
            const pl = try ds_ref.planAppend(verdict.k_commit);
            ds_ref.commitAppendPlan(pl);
            var dummy_rings = [_]qs.Tensor{out_meta};
            ds_ref.k_rings = &dummy_rings;
            const ap = try qwen4.drafter_dflash2.planDraftAttn(&ds_ref, ds_ref.absLen(), q_len, sw);
            try testing.expectEqual(@as(i32, @intCast(tc.base_pos)), out_df2_pos.hostSlice(i32).?[0]);
            try testing.expectEqual(@as(i32, @intCast(verdict.k_commit)), out_df2_pos.hostSlice(i32).?[1]);
            try testing.expectEqual(@as(i32, @intCast(verdict.bonus_token)), out_df2_ids.hostSlice(i32).?[0]);
            try testing.expectEqual(@as(i32, 777), out_df2_ids.hostSlice(i32).?[1]);
            try testing.expectEqual(@as(i32, @intCast(ds_ref.absLen())), out_df2_qpos.hostSlice(i32).?[0]);
            try testing.expectEqualSlices(i32, &ap.meta, out_df2_ameta.hostSlice(i32).?);
        }
    }

    // ── 2. `qwen4_kv_path_gather_append_dyn_bf16` 0-ULP vs static + abort canary ──
    {
        const hkv: u32 = 2;
        const hd: u32 = 256;
        const qsa_hd: u32 = 128;
        const active_len: u32 = 8;
        const ctx_win: u32 = 64;
        const base_pos: u32 = 17;
        const branch_path = [_]i32{ 0, 2, 5, 7, 1, 3, 4, 6 };

        for ([_]i32{ 0, 1, 3, 5, 8 }) |kc| {
            try arena.reset();
            const ck = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(active_len), @intCast(hd) }, .bfloat16);
            const cv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(active_len), @intCast(hd) }, .bfloat16);
            const ckr = try arena.allocTensor(&.{ @intCast(active_len), @intCast(qsa_hd) }, .bfloat16);
            fillBf16(ck.hostSlice(u16).?, 0xC100 + @as(u64, @intCast(kc)), 1.0);
            fillBf16(cv.hostSlice(u16).?, 0xC200 + @as(u64, @intCast(kc)), 1.0);
            fillBf16(ckr.hostSlice(u16).?, 0xC300 + @as(u64, @intCast(kc)), 1.0);

            const path_t = try arena.allocTensor(&.{@intCast(active_len)}, .int32);
            @memcpy(path_t.hostSlice(i32).?, &branch_path);
            const n_path_t = try arena.allocTensor(&.{1}, .int32);
            n_path_t.hostSlice(i32).?[0] = kc;

            const k_dyn = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ctx_win), @intCast(hd) }, .bfloat16);
            const v_dyn = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ctx_win), @intCast(hd) }, .bfloat16);
            const r_dyn = try arena.allocTensor(&.{ @intCast(active_len), @intCast(qsa_hd) }, .bfloat16);
            @memset(k_dyn.hostSlice(u16).?, 0xABCD);
            @memset(v_dyn.hostSlice(u16).?, 0xBCDE);
            @memset(r_dyn.hostSlice(u16).?, 0xCDEF);

            const k_ref = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ctx_win), @intCast(hd) }, .bfloat16);
            const v_ref = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ctx_win), @intCast(hd) }, .bfloat16);
            const r_ref = try arena.allocTensor(&.{ @intCast(active_len), @intCast(qsa_hd) }, .bfloat16);
            @memset(k_ref.hostSlice(u16).?, 0xABCD);
            @memset(v_ref.hostSlice(u16).?, 0xBCDE);
            @memset(r_ref.hostSlice(u16).?, 0xCDEF);

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qwen4_model.dispatch.encodeKvPathGatherAppendDyn(ctx.dev, &ctx.pipelines, &enc, .{
                .cand_k = ck,
                .cand_v = cv,
                .cand_kraw = ckr,
                .path = path_t,
                .n_path = n_path_t,
                .kv_k_dst = k_dyn,
                .kv_v_dst = v_dyn,
                .kraw_dst = r_dyn,
                .max_k_commit = active_len,
                .hkv = hkv,
                .hd = hd,
                .qsa_hd = qsa_hd,
                .active_len = active_len,
                .ctx_win = ctx_win,
                .base_pos = base_pos,
            });
            if (kc > 0) {
                const r_ref_v = try qwen4.routes.forward_dataflow.viewAs(r_ref, &.{ kc, @intCast(qsa_hd) }, .bfloat16);
                _ = try qwen4_model.dispatch.encodeKvPathGatherAppend(ctx.dev, &ctx.pipelines, &enc, .{
                    .cand_k = ck,
                    .cand_v = cv,
                    .cand_kraw = ckr,
                    .path = path_t,
                    .kv_k_dst = k_ref,
                    .kv_v_dst = v_ref,
                    .kraw_dst = r_ref_v,
                    .k_commit = @intCast(kc),
                    .hkv = hkv,
                    .hd = hd,
                    .qsa_hd = qsa_hd,
                    .active_len = active_len,
                    .ctx_win = ctx_win,
                    .base_pos = base_pos,
                });
            }
            enc.end();
            _ = try cb.commitAndWait();

            try testing.expectEqualSlices(u16, k_ref.hostSlice(u16).?, k_dyn.hostSlice(u16).?);
            try testing.expectEqualSlices(u16, v_ref.hostSlice(u16).?, v_dyn.hostSlice(u16).?);
            try testing.expectEqualSlices(u16, r_ref.hostSlice(u16).?, r_dyn.hostSlice(u16).?);
        }
    }

    // ── 3. `turbonax_qsa` `encodeQsaPoolKPrepWithTailDyn` 0-ULP vs served `encodeQsaPoolKPrepWithTail` + abort canary ──
    {
        const ratio: u32 = 4;
        const pool_cap: u32 = 32;
        const nb_cached: u32 = 5;
        for ([_]u32{ 0, 64, 128 }) |rope_dims| {
            for (0..4) |t_len_u| {
                const t_len: u32 = @intCast(t_len_u);
                for ([_]i32{ 0, 1, 2, 3, 4, 5, 7, 8 }) |kc| {
                    try arena.reset();
                    const raw_tail_dyn = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
                    const raw_tail_ref = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
                    const k_raw = try arena.allocTensor(&.{ 8, 128 }, .bfloat16);
                    const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
                    const n_path = try arena.allocTensor(&.{1}, .int32);
                    const k_pool_dyn = try arena.allocTensor(&.{ @intCast(pool_cap), 128 }, .bfloat16);
                    const k_pool_ref = try arena.allocTensor(&.{ @intCast(pool_cap), 128 }, .bfloat16);

                    fillBf16(raw_tail_dyn.hostSlice(u16).?, 0xD100 + t_len * 17 + @as(u64, @intCast(kc)), 0.7);
                    @memcpy(raw_tail_ref.hostSlice(u16).?, raw_tail_dyn.hostSlice(u16).?);
                    fillBf16(k_raw.hostSlice(u16).?, 0xD200 + t_len * 17 + @as(u64, @intCast(kc)), 0.7);
                    fillBf16(norm_w.hostSlice(u16).?, 0xD300 + rope_dims, 1.1);
                    @memset(k_pool_dyn.hostSlice(u16).?, 0x5A5A);
                    @memset(k_pool_ref.hostSlice(u16).?, 0x5A5A);
                    n_path.hostSlice(i32).?[0] = kc;

                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginComputeConcurrent();
                    _ = try qwen4.fc_dispatch.encodeQsaPoolKPrepWithTailDyn(ctx.dev, fc_cache, &enc, .{
                        .raw_tail = raw_tail_dyn,
                        .k_raw = k_raw,
                        .norm_w = norm_w,
                        .n_path = n_path,
                        .k_pool = k_pool_dyn,
                        .t_len = t_len,
                        .active_len = 8,
                        .ratio = ratio,
                        .nb_cached = nb_cached,
                        .pool_cap = pool_cap,
                        .rope_dims = rope_dims,
                        .pos_base = 0,
                        .eps = 1e-6,
                        .rope_theta = 10_000_000.0,
                    });
                    if (kc > 0) {
                        _ = try qwen4.fc_dispatch.encodeQsaPoolKPrepWithTail(ctx.dev, fc_cache, &enc, .{
                            .raw_tail = raw_tail_ref,
                            .k_raw = k_raw,
                            .norm_w = norm_w,
                            .k_pool = k_pool_ref,
                            .t_len = t_len,
                            .k_commit = @intCast(kc),
                            .ratio = ratio,
                            .nb_cached = nb_cached,
                            .rope_dims = rope_dims,
                            .pos_base = 0,
                            .eps = 1e-6,
                            .rope_theta = 10_000_000.0,
                        });
                    }
                    enc.end();
                    _ = try cb.commitAndWait();

                    try testing.expectEqualSlices(u16, k_pool_ref.hostSlice(u16).?, k_pool_dyn.hostSlice(u16).?);
                    const check_tail_rows: usize = if (kc == 0) 4 else @as(usize, (t_len + @as(u32, @intCast(kc))) % ratio);
                    if (check_tail_rows > 0) {
                        try testing.expectEqualSlices(u16, raw_tail_ref.hostSlice(u16).?[0 .. check_tail_rows * 128], raw_tail_dyn.hostSlice(u16).?[0 .. check_tail_rows * 128]);
                    }
                }
            }
        }
    }

    const rt_after = if (@hasDecl(qs.Device, "runtimeCompileCount")) ctx.dev.runtimeCompileCount() else 0;
    try testing.expectEqual(rt_before, rt_after);
    try testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
}

test "GPU E2E: MetalExecutor.verifyCommitAndDraftNextTree 0-ULP parity vs unfused, EOS, ToolGate, verify NaN, and N+1 draft NaN (#237 B1)" {
    const alloc = testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    var exec_owned = false;
    errdefer if (!exec_owned) ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) {
        ctx.deinit();
        return error.SkipZigTest;
    }

    try qwen4.metal_executor.registerServedMetallib(ctx.dev);
    _ = try qwen4.served_capture.warmServedPipelines(alloc, &ctx, .hint8);

    const vocab: usize = 1024;
    const ctx_win: u32 = 256;
    const cfg: qwen4.config.Config = .{
        .vocab_size = @intCast(vocab),
        .hidden_size = 2048,
        .num_hidden_layers = 2, // L0 = GDN + PLE, L1 = Full-Attn
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .max_position_embeddings = ctx_win,
        .full_attention_interval = 2,
        .rms_norm_eps = 1e-6,
        .hc_count = 4,
        .hc_lowrank = 256,
        .has_ple = true,
        .ple_layer_idx = 0,
        .ple_conv_kernel = 4,
        .ple = .{
            .ngram_size = 3,
            .heads_per_ngram = 4,
            .ngram_vocab_size_base = 1024,
            .divisible_by = 512,
            .split_parts = 1,
            .seed = 10007,
        },
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .gdn_state_f32 = qwen4.config.gdnStateF32ForTrunk(.hint8),
        .qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 },
        .hint8 = .{ .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
    };

    var w_arena = try ctx.createArena(768 * 1024 * 1024);
    errdefer if (!exec_owned) w_arena.deinit();

    const makeHc = struct {
        fn build(a: *qs.Arena, with_inj: bool, seed: u64) !qwen4.model_weights.HcTensorBlock {
            const norm = try a.allocTensor(&.{ 4, 2048 }, .bfloat16);
            @memset(norm.hostSlice(u16).?, qs.f32ToBf16(1.0));
            const down = try allocH8(a, 256, 8192, seed + 1, 0.002);
            const up = try allocH8(a, 8192, 256, seed + 2, 0.002);
            const jhs_q = try a.allocTensor(&.{ 2048, 4, 256 }, .int8);
            const jhs_s = try a.allocTensor(&.{ 2048, 4 }, .float32);
            const src_q = up.hint8.w_q.hostSlice(i8).?;
            const dst_q = jhs_q.hostSlice(i8).?;
            const src_s = up.hint8.w_s.hostSlice(f32).?;
            const dst_s = jhs_s.hostSlice(f32).?;
            for (0..4) |s_i| {
                for (0..2048) |j_i| {
                    const sr = s_i * 2048 + j_i;
                    const dr = j_i * 4 + s_i;
                    @memcpy(dst_q[dr * 256 .. (dr + 1) * 256], src_q[sr * 256 .. (sr + 1) * 256]);
                    dst_s[dr] = src_s[sr];
                }
            }
            var inj: ?qwen4.model_weights.LinearTensor = null;
            var inj_t: ?qwen4.quickweights.WeightKN = null;
            if (with_inj) {
                const ij = try allocBf(a, 4, 8192, seed + 3, 0.04);
                const it = try a.allocTensor(&.{ 8192, 4 }, .bfloat16);
                const is = ij.bf16.hostSlice(u16).?;
                const id = it.hostSlice(u16).?;
                for (0..4) |r| {
                    for (0..8192) |c| id[c * 4 + r] = is[r * 8192 + c];
                }
                inj = ij;
                inj_t = .{ .raw = it };
            }
            return .{
                .hc_norm = norm,
                .down = down,
                .up = up,
                .inject = inj,
                .up_jhs_q = jhs_q,
                .up_jhs_s = jhs_s,
                .inject_t = inj_t,
            };
        }
    }.build;

    const embed_t = try w_arena.allocTensor(&.{ @intCast(vocab), 2048 }, .bfloat16);
    fillBf16(embed_t.hostSlice(u16).?, 0xE001, 0.25);
    const lm_head = try allocH8(&w_arena, @intCast(vocab), 2048, 0xE002, 0.004);
    const lm_q2_wq = try w_arena.allocTensor(&.{ @intCast(vocab), 512 }, .uint8);
    const lm_q2_ws = try w_arena.allocTensor(&.{ @intCast(vocab), 32 }, .float16);
    const lm_q2_wb = try w_arena.allocTensor(&.{ @intCast(vocab), 32 }, .float16);
    const lm_q2_mask = try w_arena.allocTensor(&.{1}, .uint8);
    lm_q2_mask.hostSlice(u8).?[0] = 0;
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_nax_int8.q2_lm_head.hint8_to_q2_bundle);
        try turbonax_nax_int8.q2_lm_head.encodeHint8ToQ2WithPso(
            &enc,
            pso,
            .{ .n_rows = @intCast(vocab), .k_dim = 2048 },
            lm_head.hint8.w_q,
            lm_head.hint8.w_s,
            lm_q2_wq,
            lm_q2_ws,
            lm_q2_wb,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    const final_mixer = try makeHc(&w_arena, false, 0xE010);
    const hc_attn = try makeHc(&w_arena, true, 0xE020);
    const hc_mlp = try makeHc(&w_arena, true, 0xE030);

    // GDN block (L0)
    const gdn_qkv = try allocH8(&w_arena, 8192, 2048, 0xE100, 0.002);
    const gdn_z = try allocH8(&w_arena, 4096, 2048, 0xE101, 0.002);
    const gdn_a = try allocBf(&w_arena, 32, 2048, 0xE102, 0.04);
    const gdn_b = try allocBf(&w_arena, 32, 2048, 0xE103, 0.04);
    const gdn_j = try allocH8(&w_arena, 12288, 2048, 0xE100, 0.002);
    @memcpy(gdn_j.hint8.w_q.hostSlice(i8).?[0 .. 8192 * 2048], gdn_qkv.hint8.w_q.hostSlice(i8).?);
    @memcpy(gdn_j.hint8.w_q.hostSlice(i8).?[8192 * 2048 ..], gdn_z.hint8.w_q.hostSlice(i8).?);
    const gdn_ab = try allocBf(&w_arena, 64, 2048, 0xE102, 0.04);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[0 .. 32 * 2048], gdn_a.bf16.hostSlice(u16).?);
    @memcpy(gdn_ab.bf16.hostSlice(u16).?[32 * 2048 ..], gdn_b.bf16.hostSlice(u16).?);
    const gdn_ab_t = try w_arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
    {
        const s = gdn_ab.bf16.hostSlice(u16).?;
        const d = gdn_ab_t.hostSlice(u16).?;
        for (0..64) |r| {
            for (0..2048) |c| d[c * 64 + r] = s[r * 2048 + c];
        }
    }
    const gdn_cw = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    fillBf16(gdn_cw.hostSlice(u16).?, 0xE104, 0.15);
    const gdn_al = try w_arena.allocTensor(&.{32}, .float32);
    const gdn_al_bf16 = try w_arena.allocTensor(&.{32}, .bfloat16);
    @memset(gdn_al.hostSlice(f32).?, -0.25);
    @memset(gdn_al_bf16.hostSlice(u16).?, qs.f32ToBf16(-0.25));
    const gdn_dt = try w_arena.allocTensor(&.{32}, .bfloat16);
    @memset(gdn_dt.hostSlice(u16).?, qs.f32ToBf16(0.1));
    const gdn_nw = try w_arena.allocTensor(&.{128}, .bfloat16);
    @memset(gdn_nw.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const gdn_block: qwen4.model_weights.GdnTensorBlock = .{
        .in_proj_qkv = gdn_qkv,
        .in_proj_z = gdn_z,
        .in_proj_a = gdn_a,
        .in_proj_b = gdn_b,
        .in_proj_qkvz = gdn_j,
        .in_proj_ab = gdn_ab,
        .in_proj_ab_t = .{ .raw = gdn_ab_t },
        .conv1d_w = gdn_cw,
        .a_log = gdn_al,
        .a_log_bf16 = gdn_al_bf16,
        .dt_bias = gdn_dt,
        .norm_w = gdn_nw,
        .out_proj = try allocH8(&w_arena, 2048, 4096, 0xE105, 0.002),
    };

    // Full-Attn block (L1)
    const f_q = try allocH8(&w_arena, 8192, 2048, 0xE200, 0.002);
    const f_k = try allocH8(&w_arena, 512, 2048, 0xE201, 0.002);
    const f_v = try allocH8(&w_arena, 512, 2048, 0xE202, 0.002);
    const f_idx = try allocH8(&w_arena, 640, 2048, 0xE203, 0.002);
    const f_j = try allocH8(&w_arena, 9856, 2048, 0xE200, 0.002);
    @memcpy(f_j.hint8.w_q.hostSlice(i8).?[0 .. 8192 * 2048], f_q.hint8.w_q.hostSlice(i8).?);
    @memcpy(f_j.hint8.w_q.hostSlice(i8).?[8192 * 2048 .. 8704 * 2048], f_k.hint8.w_q.hostSlice(i8).?);
    @memcpy(f_j.hint8.w_q.hostSlice(i8).?[8704 * 2048 .. 9216 * 2048], f_v.hint8.w_q.hostSlice(i8).?);
    @memcpy(f_j.hint8.w_q.hostSlice(i8).?[9216 * 2048 .. 9856 * 2048], f_idx.hint8.w_q.hostSlice(i8).?);
    const f_qn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const f_kn = try w_arena.allocTensor(&.{256}, .bfloat16);
    const f_ikn = try w_arena.allocTensor(&.{128}, .bfloat16);
    const f_iqn = try w_arena.allocTensor(&.{128}, .bfloat16);
    @memset(f_qn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(f_kn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(f_ikn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(f_iqn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const full_block: qwen4.model_weights.FullAttnTensorBlock = .{
        .q_proj = f_q,
        .k_proj = f_k,
        .v_proj = f_v,
        .o_proj = try allocH8(&w_arena, 2048, 4096, 0xE205, 0.002),
        .q_norm = f_qn,
        .k_norm = f_kn,
        .idx_qk = f_idx,
        .idx_k_norm = f_ikn,
        .idx_q_norm = f_iqn,
        .joined_qkvi = f_j,
    };

    // HINT4L MoE block
    const gu_w = try w_arena.allocTensor(&.{ 256, 1024, 1024 }, .uint8);
    const gu_m = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .uint64);
    const gu_s = try w_arena.allocTensor(&.{ 256, 8, 1024 }, .float32);
    const gu_s_enb = try w_arena.allocTensor(&.{ 256, 1024, 8 }, .float32);
    const dn_w = try w_arena.allocTensor(&.{ 256, 2048, 256 }, .uint8);
    const dn_m = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .uint64);
    const dn_s = try w_arena.allocTensor(&.{ 256, 2, 2048 }, .float32);
    const dn_s_enb = try w_arena.allocTensor(&.{ 256, 2048, 2 }, .float32);
    fillU8(gu_w, 0xE301);
    fillU64(gu_m, 0xE302);
    @memset(gu_s.hostSlice(f32).?, 0.0015);
    @memset(gu_s_enb.hostSlice(f32).?, 0.0015);
    fillU8(dn_w, 0xE303);
    fillU64(dn_m, 0xE304);
    @memset(dn_s.hostSlice(f32).?, 0.0015);
    @memset(dn_s_enb.hostSlice(f32).?, 0.0015);
    const r_ke = try allocBf(&w_arena, 2048, 256, 0xE310, 0.04);
    const r_ek = try w_arena.allocTensor(&.{ 256, 2048 }, .bfloat16);
    {
        const s = r_ke.bf16.hostSlice(u16).?;
        const d = r_ek.hostSlice(u16).?;
        for (0..2048) |k| for (0..256) |e| {
            d[e * 2048 + k] = s[k * 256 + e];
        };
    }
    const r_q = try w_arena.allocTensor(&.{ 256, 2048 }, .int8);
    const r_s = try w_arena.allocTensor(&.{ 8, 256 }, .float32);
    const seg_bf = try allocBf(&w_arena, 1, 2048, 0xE311, 0.04);
    const sg_rot = try w_arena.allocTensor(&.{2048}, .float32);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try turbonax_quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = r_ek, .q = r_q, .s = r_s, .variant = .r1 });
        _ = try turbonax_quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{
            .x = seg_bf.bf16,
            .x_rot = try qwen4.routes.forward_dataflow.viewAs(sg_rot, &.{ 1, 2048 }, .float32),
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const sh_g = try allocH8(&w_arena, 512, 2048, 0xE320, 0.0025);
    const sh_u = try allocH8(&w_arena, 512, 2048, 0xE321, 0.0025);
    const sh_gu = try allocH8(&w_arena, 1024, 2048, 0xE320, 0.0025);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[0 .. 512 * 2048], sh_g.hint8.w_q.hostSlice(i8).?);
    @memcpy(sh_gu.hint8.w_q.hostSlice(i8).?[512 * 2048 ..], sh_u.hint8.w_q.hostSlice(i8).?);
    const moe_block: qwen4.model_weights.MoeTensorBlock = .{
        .router = r_ke,
        .router_ek = r_ek,
        .router_q = r_q,
        .router_s = r_s,
        .sg_rot_f32 = sg_rot,
        .experts = .{ .hint4l = .{
            .gu_w = gu_w,
            .gu_m = gu_m,
            .gu_s = gu_s,
            .gu_s_enb = gu_s_enb,
            .gu_w_i8 = null,
            .dn_w = dn_w,
            .dn_m = dn_m,
            .dn_s = dn_s,
            .dn_s_enb = dn_s_enb,
            .dn_w_i8 = null,
        } },
        .shared_gate = sh_g,
        .shared_up = sh_u,
        .shared_gate_up = sh_gu,
        .shared_down = try allocH8(&w_arena, 2048, 512, 0xE322, 0.0025),
        .shared_expert_gate = seg_bf,
    };

    // PLE block (L0)
    const ple_nh = try qwen4.ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    );
    const ple_emb_dim: i32 = @intCast(ple_nh.n_heads * 128);
    const ple_kp = try allocH8(&w_arena, 8192, ple_emb_dim, 0xE401, 0.0025);
    const ple_vp = try allocH8(&w_arena, 2048, ple_emb_dim, 0xE402, 0.0025);
    const ple_jkv = try allocH8(&w_arena, 10240, ple_emb_dim, 0xE401, 0.0025);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[0 .. 8192 * @as(usize, @intCast(ple_emb_dim))], ple_kp.hint8.w_q.hostSlice(i8).?);
    @memcpy(ple_jkv.hint8.w_q.hostSlice(i8).?[8192 * @as(usize, @intCast(ple_emb_dim)) ..], ple_vp.hint8.w_q.hostSlice(i8).?);
    const ple_nk = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nq = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_nc = try w_arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const ple_cw = try w_arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    @memset(ple_nk.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(ple_nq.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(ple_nc.hostSlice(u16).?, qs.f32ToBf16(1.0));
    fillBf16(ple_cw.hostSlice(u16).?, 0xE403, 0.12);
    const ple_block: qwen4.model_weights.PleLayerTensors = .{
        .key_proj = ple_kp,
        .value_proj = ple_vp,
        .joined_kv = ple_jkv,
        .norm_key = ple_nk,
        .norm_query = ple_nq,
        .norm_conv = ple_nc,
        .conv_w = ple_cw,
    };
    const ple_pages: i32 = @intCast((@as(usize, @intCast(ple_nh.total_rows)) * 256 + 4095) / 4096);
    const ple_tbl = try w_arena.allocTensor(&.{ ple_pages, 512 }, .uint64);
    fillBf16(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(ple_tbl.hostSlice(u64).?)), 0xE410, 0.08);

    const layers = try alloc.alloc(qwen4.model_weights.LayerTensors, 2);
    layers[0] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .linear = gdn_block }, .moe = moe_block, .ple = ple_block };
    layers[1] = .{ .hc_attn = hc_attn, .hc_mlp = hc_mlp, .attn = .{ .full = full_block }, .moe = moe_block, .ple = null };

    const gdn_qs = try w_arena.allocTensor(&.{1}, .bfloat16);
    const gdn_ks = try w_arena.allocTensor(&.{1}, .bfloat16);
    @memset(gdn_qs.hostSlice(u16).?, qs.f32ToBf16(1.0 / 128.0));
    @memset(gdn_ks.hostSlice(u16).?, qs.f32ToBf16(1.0 / @sqrt(128.0)));

    var weights: qwen4.model_weights.LoadedQwen4Weights = .{
        .allocator = alloc,
        .prefix = "model",
        .active_route = .hint8,
        .embed_tokens = .{ .bf16 = embed_t },
        .lm_head = lm_head,
        .lm_head_q2 = .{
            .wq_q2 = lm_q2_wq,
            .ws_q2 = lm_q2_ws,
            .wb_q2 = lm_q2_wb,
            .suppress_mask = lm_q2_mask,
            .vocab = @intCast(vocab),
            .k_dim = 2048,
        },
        .final_mixer = final_mixer,
        .layers = layers,
        .gdn_q_scale_bf16 = gdn_qs,
        .gdn_k_scale_bf16 = gdn_ks,
        .ple_table = ple_tbl,
        .ple_has_table = true,
        .ple_table_bytes = ple_tbl.nbytes(),
        .ple_total_rows = ple_nh.total_rows,
        .ple_raw_bytes = @as(u64, @intCast(ple_nh.total_rows)) * 256,
        .ple_format = .bf16,
        .ple_row_bytes = 256,
    };

    // 1-layer BF16 DFlash2 selector drafter (`num_target_layers = 2`, `sliding_window = 64` so
    // `prompt = 57` exercises BOTH `max_splits > actual_2wait_splits` AND sliding-window ring wrap!).
    const df2_cfg: qwen4.drafter_dflash2.DFlash2Config = .{
        .hidden_size = 2048,
        .vocab_size = @intCast(vocab),
        .num_hidden_layers = 1,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 128,
        .intermediate_size = 6144,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000_000.0,
        .block_size = 8,
        .mask_token_id = @intCast(vocab - 1),
        .sliding_window = 64,
        .is_causal = true,
        .conv_kernel_size = 2,
        .conv_group_size = 16,
        .selector_rank = 256,
        .selector_top_k = 16,
        .num_target_layers = 2,
        .target_layer_ids = .{ 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    };
    const df2_layers = try alloc.alloc(qwen4.drafter_dflash2.DFlash2LayerWeights, 1);
    const df2_in_norm = try w_arena.allocTensor(&.{2048}, .bfloat16);
    const df2_post_norm = try w_arena.allocTensor(&.{2048}, .bfloat16);
    const df2_qn = try w_arena.allocTensor(&.{128}, .bfloat16);
    const df2_kn = try w_arena.allocTensor(&.{128}, .bfloat16);
    @memset(df2_in_norm.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(df2_post_norm.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(df2_qn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(df2_kn.hostSlice(u16).?, qs.f32ToBf16(1.0));
    const df2_base_k = try w_arena.allocTensor(&.{ 2, 2, 2048 }, .bfloat16);
    fillBf16(df2_base_k.hostSlice(u16).?, 0xF101, 0.1);
    df2_layers[0] = .{
        .input_layernorm = df2_in_norm,
        .post_attention_layernorm = df2_post_norm,
        .qkv_proj = try allocBf(&w_arena, 2560, 2048, 0xF102, 0.04),
        .kv_proj = try allocBf(&w_arena, 512, 2048, 0xF103, 0.04),
        .q_norm = df2_qn,
        .k_norm = df2_kn,
        .o_proj = try allocBf(&w_arena, 2048, 2048, 0xF104, 0.04),
        .gate_up_proj = try allocBf(&w_arena, 12288, 2048, 0xF105, 0.03),
        .mlp_down = try allocBf(&w_arena, 2048, 6144, 0xF106, 0.03),
        .attention_conv = .{
            .base_kernel = df2_base_k,
            .kernel_projection = try allocBf(&w_arena, 512, 2048, 0xF107, 0.05),
        },
    };
    const df2_hid_norm = try w_arena.allocTensor(&.{2048}, .bfloat16);
    const df2_fin_norm = try w_arena.allocTensor(&.{2048}, .bfloat16);
    const df2_sel_pred = try w_arena.allocTensor(&.{ @intCast(vocab), 256 }, .bfloat16);
    const df2_sel_succ = try w_arena.allocTensor(&.{ @intCast(vocab), 256 }, .bfloat16);
    @memset(df2_hid_norm.hostSlice(u16).?, qs.f32ToBf16(1.0));
    @memset(df2_fin_norm.hostSlice(u16).?, qs.f32ToBf16(1.0));
    fillBf16(df2_sel_pred.hostSlice(u16).?, 0xF210, 0.12);
    fillBf16(df2_sel_succ.hostSlice(u16).?, 0xF211, 0.12);
    const df2_weights: qwen4.drafter_dflash2.DFlash2Weights = .{
        .allocator = alloc,
        .config = df2_cfg,
        .fc = try allocBf(&w_arena, 2048, 4096, 0xF201, 0.04),
        .hidden_norm = df2_hid_norm,
        .norm = df2_fin_norm,
        .layers = df2_layers,
        .selector = .{
            .hidden_projection = try allocBf(&w_arena, 256, 2048, 0xF202, 0.04),
            .predecessor_codebook = df2_sel_pred,
            .successor_codebook = df2_sel_succ,
        },
    };

    const state_spec: qwen4.metal_executor.SlotStateSpec = .{
        .max_concurrent = 2,
        .active_route = .hint8,
        .gdn_layers = 1,
        .full_attn_layers = 1,
        .use_gdn_pingpong = true,
        .gdn_state_f32 = cfg.gdn_state_f32,
        .gdn_hv = 32,
        .gdn_hk = 16,
        .gdn_dk = 128,
        .conv_hist = 3,
        .gdn_qkv_dim = 8192,
        .num_key_value_heads = 2,
        .kv_cap = ctx_win,
        .head_dim = 256,
        .qsa_pool_blocks = @max((ctx_win + 3) / 4, 512),
        .qsa_hd = 128,
        .qsa_blk_sz = 4,
        .has_ple_layer = true,
        .ple_state_len = 9,
        .ple_c_tot = 8192,
        .vocab_size = @intCast(vocab),
        .hidden_size = 2048,
        .hc_count = 4,
        .hc_lowrank = 256,
        .num_experts_per_tok = 8,
        .has_dflash2 = true,
        .df2_layers = 1,
        .df2_num_taps = 2,
        .df2_ring_cap = df2_cfg.sliding_window,
        .df2_sliding_window = df2_cfg.sliding_window,
    };
    const state_bytes = try qwen4.metal_executor.planStateArenaBytes(alloc, state_spec);
    var state_arena = try ctx.createArena(@intCast(@max(state_bytes, 64 * 1024 * 1024)));
    var state_sink: qwen4.metal_executor.StateArenaSink = .{ .load = &state_arena };
    const slot_states = try qwen4.metal_executor.buildSlotStatesWithSink(alloc, &state_sink, state_spec);

    // Allocate DFlash2 slot rings + prefill taps for 2 slots directly in `state_arena`.
    const df2_slots = try alloc.alloc(qwen4.drafter_dflash2.DFlash2SlotState, 2);
    for (0..2) |si| {
        const kr = try alloc.alloc(qs.Tensor, 1);
        const vr = try alloc.alloc(qs.Tensor, 1);
        const pt = try alloc.alloc(qs.Tensor, df2_cfg.num_target_layers);
        kr[0] = try state_arena.allocTensor(&.{ 2, @intCast(df2_cfg.sliding_window), 128 }, .bfloat16);
        vr[0] = try state_arena.allocTensor(&.{ 2, @intCast(df2_cfg.sliding_window), 128 }, .bfloat16);
        @memset(kr[0].hostSlice(u16).?, 0);
        @memset(vr[0].hostSlice(u16).?, 0);
        for (0..df2_cfg.num_target_layers) |ti| {
            pt[ti] = try state_arena.allocTensor(&.{ @intCast(df2_cfg.sliding_window), 2048 }, .bfloat16);
            @memset(pt[ti].hostSlice(u16).?, 0);
        }
        df2_slots[si] = .{
            .k_rings = kr,
            .v_rings = vr,
            .prefill_taps = pt,
            .ring_cap = df2_cfg.sliding_window,
            .sliding_window = df2_cfg.sliding_window,
        };
    }

    const fast_caps = qwen4.routes.forward_dataflow.FastWeightCaps.fromWeights(&weights, true);
    const scratch_bytes = @max(
        qwen4.routes.forward_dataflow.computeExecutorScratchBytesWithCaps(
            cfg,
            .hint8,
            ctx_win,
            64,
            8,
            32,
            16,
            128,
            512,
            @intCast(ple_emb_dim),
            4,
            true,
            ple_nh.n_heads,
            fast_caps,
        ),
        64 * 1024 * 1024,
    );
    const scratch_arena = try ctx.createArena(@intCast(scratch_bytes));

    var exec: qwen4.metal_executor.MetalExecutor = .{
        .allocator = alloc,
        .ctx = ctx,
        .memory = try .init(16384, true),
        .cfg = cfg,
        .active_route = .hint8,
        .context_window = ctx_win,
        .prefill_chunk = 64,
        .max_concurrent = 2,
        .ple_mode = .resident,
        .ple_emb_dim = @intCast(ple_emb_dim),
        .ple_table_bytes = ple_tbl.nbytes(),
        .verify_ready = true,
        .weights_arena = w_arena,
        .state_arena = state_arena,
        .scratch_arena = scratch_arena,
        .weights = weights,
        .dflash2 = df2_weights,
        .dflash2_slots = df2_slots,
        .dflash2_layer_shift = 0,
        .slot_states = slot_states,
    };
    exec_owned = true;
    defer exec.deinit();

    _ = try qwen4.metal_executor.warmModelFixedFcPipelines(
        exec.ctx.dev,
        &exec.ctx.pipelines,
        exec.cfg,
        &exec.weights,
        &exec.dflash2.?,
    );
    exec.fc_pipelines_prewarmed = true;

    // ── Prefill 53 tokens on BOTH slots (leaves `t_len = 1`, `ds.ctx_len = 53` near `sw = 64` so
    //    Part A0 (`k_commit = 4, m_verify = 8, q_len = 7`) exercises `max_splits = 3 > actual_2wait_splits = 2`
    //    with 0-ULP active `k_rings`/`v_rings` + `next_tree`, and Part A2 triggers ring wrap!) ──
    var prompt: [53]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 3) % vocab);
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    exec.resetSlotStateForce(0);
    exec.resetSlotStateForce(1);
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    _ = try exec.runForwardStep(1, &prompt, .prefill, true, &ple_nh, &tel);

    var cur_root: u32 = 17;
    var tree0 = try exec.draftSpeculativeTree(0, cur_root, 7, &.{}, &tel);
    var tree1 = try exec.draftSpeculativeTree(1, cur_root, 7, &.{}, &tel);
    try testing.expectEqual(tree1.len, tree0.len);
    try testing.expectEqualSlices(u32, tree1.tokens[0..tree1.len], tree0.tokens[0..tree0.len]);

    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();

    // ── Part A: 0-ULP parity across (A1) full-accept `k_commit == m_verify == 4` (including 0-ULP
    //    `k_rings`/`v_rings` + `next_tree`), (A2) non-sequential branching `[0, 2, 5, 7]` (`k_commit = 4`
    //    out of `m_verify = 8`), and (A3) 4 live selector rounds crossing QSA block boundary & DFlash2 ring wrap! ──
    const assertTargetStatesBitExact = struct {
        fn check(e: *const qwen4.metal_executor.MetalExecutor, cw: u32) !void {
            const sl0 = &e.slot_states[0];
            const sl1 = &e.slot_states[1];
            try testing.expectEqual(sl1.kv_pos, sl0.kv_pos);
            try testing.expectEqualSlices(u1, &sl1.gdn_buf_idx, &sl0.gdn_buf_idx);
            try testing.expectEqualSlices(u32, sl1.qsa_nb_cached, sl0.qsa_nb_cached);
            try testing.expectEqualSlices(u32, sl1.qsa_k_tail_lens, sl0.qsa_k_tail_lens);
            try testing.expectEqualSlices(u32, &sl1.ple_prev_toks, &sl0.ple_prev_toks);
            try testing.expectEqual(e.dflash2_slots[1].head, e.dflash2_slots[0].head);
            try testing.expectEqual(e.dflash2_slots[1].ctx_len, e.dflash2_slots[0].ctx_len);
            try testing.expectEqual(e.dflash2_slots[1].base_pos, e.dflash2_slots[0].base_pos);

            const kv_stride: usize = @as(usize, cw) * 256;
            const pos_u: usize = sl0.kv_pos;
            for (0..2) |h_i| {
                try testing.expectEqualSlices(
                    u16,
                    sl1.kv_k_caches[0].hostSlice(u16).?[h_i * kv_stride .. h_i * kv_stride + pos_u * 256],
                    sl0.kv_k_caches[0].hostSlice(u16).?[h_i * kv_stride .. h_i * kv_stride + pos_u * 256],
                );
                try testing.expectEqualSlices(
                    u16,
                    sl1.kv_v_caches[0].hostSlice(u16).?[h_i * kv_stride .. h_i * kv_stride + pos_u * 256],
                    sl0.kv_v_caches[0].hostSlice(u16).?[h_i * kv_stride .. h_i * kv_stride + pos_u * 256],
                );
            }
            try testing.expectEqualSlices(
                u16,
                sl1.qsa_k_pools[0].hostSlice(u16).?[0 .. @as(usize, sl0.qsa_nb_cached[0]) * 128],
                sl0.qsa_k_pools[0].hostSlice(u16).?[0 .. @as(usize, sl0.qsa_nb_cached[0]) * 128],
            );
            if (sl0.qsa_k_tail_lens[0] > 0) {
                try testing.expectEqualSlices(
                    u16,
                    sl1.qsa_k_raw_tails[0].hostSlice(u16).?[0 .. @as(usize, sl0.qsa_k_tail_lens[0]) * 128],
                    sl0.qsa_k_raw_tails[0].hostSlice(u16).?[0 .. @as(usize, sl0.qsa_k_tail_lens[0]) * 128],
                );
            }
            const g_idx = sl0.gdnBufIdx(0);
            const g0 = if (g_idx == 1) sl0.gdn_states_alt.?[0].raw else sl0.gdn_states[0].raw;
            const g1 = if (g_idx == 1) sl1.gdn_states_alt.?[0].raw else sl1.gdn_states[0].raw;
            try testing.expectEqualSlices(f32, g1.hostSlice(f32).?, g0.hostSlice(f32).?);
            const c0 = if (g_idx == 1) sl0.gdn_conv_states_alt.?[0] else sl0.gdn_conv_states[0];
            const c1 = if (g_idx == 1) sl1.gdn_conv_states_alt.?[0] else sl1.gdn_conv_states[0];
            try testing.expectEqualSlices(u16, c1.hostSlice(u16).?, c0.hostSlice(u16).?);
            try testing.expectEqualSlices(u16, sl1.activePleConvState().?.hostSlice(u16).?, sl0.activePleConvState().?.hostSlice(u16).?);
        }
    }.check;

    // Checks every active DFlash2 KV ring slot `(head + ri) % ring_cap` across both heads at 0-ULP
    // (holds whenever `encodeAppendContext` takes the same BF16 GEMM path on both slots, e.g. `M=4..8`).
    const assertActiveRingsBitExact = struct {
        fn check(e: *const qwen4.metal_executor.MetalExecutor) !void {
            const ds0 = &e.dflash2_slots[0];
            const ds1 = &e.dflash2_slots[1];
            try testing.expectEqual(ds1.head, ds0.head);
            try testing.expectEqual(ds1.ctx_len, ds0.ctx_len);
            const rcap: usize = ds0.ring_cap;
            const k0_ring = ds0.k_rings[0].hostSlice(u16).?;
            const k1_ring = ds1.k_rings[0].hostSlice(u16).?;
            const v0_ring = ds0.v_rings[0].hostSlice(u16).?;
            const v1_ring = ds1.v_rings[0].hostSlice(u16).?;
            for (0..2) |h_i| {
                const h_base = h_i * rcap * 128;
                for (0..ds0.ctx_len) |ri| {
                    const slot_i = (ds0.head + ri) % rcap;
                    const off = h_base + slot_i * 128;
                    try testing.expectEqualSlices(u16, k1_ring[off .. off + 128], k0_ring[off .. off + 128]);
                    try testing.expectEqualSlices(u16, v1_ring[off .. off + 128], v0_ring[off .. off + 128]);
                }
            }
        }
    }.check;

    // Helper: probe 3 consecutive target greedy continuations from `root` on slot 1 (read-only).
    const probeChain4 = struct {
        fn run(e: *qwen4.metal_executor.MetalExecutor, root: u32, nh: *const qwen4.ple_hash.NgramHash, t: *qwen4.call_telemetry.CallTelemetry) ![4]u32 {
            var seq: [4]u32 = .{ root, 0, 0, 0 };
            var am: [4]u32 = @splat(0);
            const t2 = try qwen4.spec_tree.SpecTree.fromLinearChain(seq[0], &.{0});
            _ = try e.verifySpeculativeTree(1, &t2, am[0..2], nh, t);
            seq[1] = am[0];
            const t3 = try qwen4.spec_tree.SpecTree.fromLinearChain(seq[0], &.{ seq[1], 0 });
            _ = try e.verifySpeculativeTree(1, &t3, am[0..3], nh, t);
            seq[2] = am[1];
            const t4 = try qwen4.spec_tree.SpecTree.fromLinearChain(seq[0], &.{ seq[1], seq[2], 0 });
            _ = try e.verifySpeculativeTree(1, &t4, am[0..4], nh, t);
            seq[3] = am[2];
            return seq;
        }
    }.run;

    // (A1) Full-accept 4-node chain (`k_commit == m_verify == 4`): proves 0-ULP on ALL target states
    //      AND 0-ULP bit-exact active `k_rings`, `v_rings`, and `next_tree`!
    {
        const seq4 = try probeChain4(&exec, cur_root, &ple_nh, &tel);
        const full_t = try qwen4.spec_tree.SpecTree.fromLinearChain(seq4[0], seq4[1..4]);
        try testing.expect(exec.canVerifyCommitAndDraftNextTree(0, &full_t, 0, false));
        const res0 = try exec.verifyCommitAndDraftNextTree(0, &full_t, &.{}, 32, 32, qwen4.engine_entry.no_token, 7, false, &ple_nh, &tel);

        var am1: [8]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(1, &full_t, am1[0..full_t.len], &ple_nh, &tel);
        const qd_sess = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, full_t.tokens[0], df2_cfg.toQuickDraftConfig(8));
        defer qd_sess.destroy();
        const qdt1 = full_t.toQuickDraftTree();
        const pr1 = try qd_sess.packTreeRound(&qdt1);
        const v1 = try qd_sess.verifyGreedy(&pr1, am1[0..full_t.len], &.{}, 32);
        const nt1 = try exec.commitAndDraftNextTree(1, v1.accepted, v1.committed_tokens[0..v1.k_commit], v1.acceptedPathSlice(), v1.bonus_token, 7, &.{}, &ple_nh, &tel);

        try testing.expectEqual(@as(u32, 4), v1.k_commit);
        try testing.expectEqual(v1.k_commit, res0.k_commit);
        try testing.expectEqual(v1.bonus_token, res0.bonus_token);
        try testing.expectEqualSlices(u32, v1.emitted[0..v1.emitted_len], res0.emitted[0..res0.emitted_len]);
        try testing.expectEqualSlices(u32, v1.acceptedPathSlice(), res0.accepted_path[0..res0.k_commit]);
        try testing.expect(res0.next_tree != null);
        const nt0 = res0.next_tree.?;
        try testing.expectEqual(nt1.len, nt0.len);
        try testing.expectEqualSlices(u32, nt1.tokens[0..nt1.len], nt0.tokens[0..nt0.len]);
        try testing.expectEqualSlices(i16, nt1.parents[0..nt1.len], nt0.parents[0..nt0.len]);
        try assertTargetStatesBitExact(&exec, ctx_win);
        try assertActiveRingsBitExact(&exec);
        cur_root = res0.bonus_token;
    }

    // (A1b) Extra-empty-split E2E proof (#274 kernel review ask #5): `ctx_len = 57`, `m_verify = 8`,
    //       `k_commit = 4`, `next_max_draft = 2` (`q_len = 3`) -> 1-sync launches `max_splits = 3` while
    //       2-wait launches `actual_2wait_splits = 2`; proves `max_splits > actual_2wait_splits` AND
    //       0-ULP target states + `next_tree`!
    {
        const seq4 = try probeChain4(&exec, cur_root, &ple_nh, &tel);
        const decoy_tok: u32 = (seq4[3] + 1) % @as(u32, @intCast(vocab));
        const a0_toks = [_]u32{ seq4[0], seq4[1], seq4[2], seq4[3], decoy_tok, decoy_tok, decoy_tok, decoy_tok };
        const a0_pars = [_]i16{ -1, 0, 1, 2, 0, 1, 2, 0 };
        const a0_t = try qwen4.spec_tree.SpecTree.fromNodes(&a0_toks, &a0_pars);
        const a0_q_len: u32 = 3; // next_max_draft = 2 -> q_len = 3

        var max_splits_a0: u32 = 2;
        for (1..@as(usize, a0_t.len) + 1) |kc| {
            var ds_tmp = exec.dflash2_slots[0];
            const pl = try ds_tmp.planAppend(@intCast(kc));
            ds_tmp.commitAppendPlan(pl);
            const ap = try qwen4.drafter_dflash2.planDraftAttn(&ds_tmp, ds_tmp.absLen(), a0_q_len, df2_cfg.sliding_window);
            if (ap.splits > max_splits_a0) max_splits_a0 = ap.splits;
        }
        var ds_actual = exec.dflash2_slots[1];
        const pl_act = try ds_actual.planAppend(4);
        ds_actual.commitAppendPlan(pl_act);
        const ap_act = try qwen4.drafter_dflash2.planDraftAttn(&ds_actual, ds_actual.absLen(), a0_q_len, df2_cfg.sliding_window);
        try testing.expect(max_splits_a0 > ap_act.splits);

        const res0 = try exec.verifyCommitAndDraftNextTree(0, &a0_t, &.{}, 32, 32, qwen4.engine_entry.no_token, 2, false, &ple_nh, &tel);

        var am1: [8]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(1, &a0_t, am1[0..a0_t.len], &ple_nh, &tel);
        const qd_sess = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, a0_t.tokens[0], df2_cfg.toQuickDraftConfig(8));
        defer qd_sess.destroy();
        const qdt1 = a0_t.toQuickDraftTree();
        const pr1 = try qd_sess.packTreeRound(&qdt1);
        const v1 = try qd_sess.verifyGreedy(&pr1, am1[0..a0_t.len], &.{}, 32);
        const nt1 = try exec.commitAndDraftNextTree(1, v1.accepted, v1.committed_tokens[0..v1.k_commit], v1.acceptedPathSlice(), v1.bonus_token, 2, &.{}, &ple_nh, &tel);

        try testing.expectEqual(@as(u32, 4), v1.k_commit);
        try testing.expectEqual(v1.k_commit, res0.k_commit);
        try testing.expectEqual(v1.bonus_token, res0.bonus_token);
        try testing.expectEqualSlices(u32, v1.emitted[0..v1.emitted_len], res0.emitted[0..res0.emitted_len]);
        try testing.expect(res0.next_tree != null);
        const nt0 = res0.next_tree.?;
        try testing.expectEqual(nt1.len, nt0.len);
        try testing.expectEqualSlices(u32, nt1.tokens[0..nt1.len], nt0.tokens[0..nt0.len]);
        try testing.expectEqualSlices(i16, nt1.parents[0..nt1.len], nt0.parents[0..nt0.len]);
        try assertTargetStatesBitExact(&exec, ctx_win);
        cur_root = res0.bonus_token;
    }

    // (A2) Non-sequential 8-node branching tree (`path = [0, 2, 5, 7]`, `k_commit = 4 < m_verify = 8`),
    //      crossing QSA block boundary AND DFlash2 `sw = 32` ring wrap (`25 + 4 + 4 = 33 > 32`)!
    {
        const seq4 = try probeChain4(&exec, cur_root, &ple_nh, &tel);
        const vocab_u32: u32 = @intCast(vocab);
        const decoy1 = (seq4[1] + 1) % vocab_u32;
        const decoy2 = (seq4[2] + 1) % vocab_u32;
        const decoy3 = (seq4[3] + 1) % vocab_u32;
        const br_toks = [_]u32{ seq4[0], decoy1, seq4[1], decoy2, decoy2, seq4[2], decoy3, seq4[3] };
        const br_pars = [_]i16{ -1, 0, 0, 1, 1, 2, 3, 5 };
        const br_t = try qwen4.spec_tree.SpecTree.fromNodes(&br_toks, &br_pars);
        try testing.expect(!br_t.isLinearChain());

        const res0 = try exec.verifyCommitAndDraftNextTree(0, &br_t, &.{}, 32, 32, qwen4.engine_entry.no_token, 7, false, &ple_nh, &tel);

        var am1: [8]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(1, &br_t, am1[0..br_t.len], &ple_nh, &tel);
        const qd_sess = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, br_t.tokens[0], df2_cfg.toQuickDraftConfig(8));
        defer qd_sess.destroy();
        const qdt1 = br_t.toQuickDraftTree();
        const pr1 = try qd_sess.packTreeRound(&qdt1);
        const v1 = try qd_sess.verifyGreedy(&pr1, am1[0..br_t.len], &.{}, 32);
        _ = try exec.commitAndDraftNextTree(1, v1.accepted, v1.committed_tokens[0..v1.k_commit], v1.acceptedPathSlice(), v1.bonus_token, 7, &.{}, &ple_nh, &tel);

        try testing.expectEqual(@as(u32, 4), v1.k_commit);
        try testing.expectEqualSlices(u32, &[_]u32{ 0, 2, 5, 7 }, res0.accepted_path[0..res0.k_commit]);
        try testing.expectEqual(v1.k_commit, res0.k_commit);
        try testing.expectEqual(v1.bonus_token, res0.bonus_token);
        try testing.expectEqualSlices(u32, v1.emitted[0..v1.emitted_len], res0.emitted[0..res0.emitted_len]);
        try testing.expect(res0.next_tree != null);
        try testing.expectEqual(res0.bonus_token, res0.next_tree.?.tokens[0]);
        try testing.expect(exec.dflash2_slots[0].head > 0); // ring actually wrapped!
        try assertTargetStatesBitExact(&exec, ctx_win);

        tree0 = res0.next_tree.?;
        tree1 = tree0;
        cur_root = res0.bonus_token;
    }

    // (A3) 4 consecutive live selector rounds (feeds identical `tree0` to both slots so every target
    //      buffer, cursor, and emitted token is bit-exact 0-ULP even when `k_commit < m_verify`!).
    for (0..4) |_| {
        try testing.expect(exec.canVerifyCommitAndDraftNextTree(0, &tree0, 0, false));
        const res0 = try exec.verifyCommitAndDraftNextTree(
            0,
            &tree0,
            &.{},
            32,
            32,
            qwen4.engine_entry.no_token,
            7,
            false,
            &ple_nh,
            &tel,
        );

        var am1: [8]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(1, &tree0, am1[0..tree0.len], &ple_nh, &tel);
        const qd_sess = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, tree0.tokens[0], df2_cfg.toQuickDraftConfig(8));
        defer qd_sess.destroy();
        const qdt1 = tree0.toQuickDraftTree();
        const pr1 = try qd_sess.packTreeRound(&qdt1);
        const v1 = try qd_sess.verifyGreedy(&pr1, am1[0..tree0.len], &.{}, 32);
        _ = try exec.commitAndDraftNextTree(
            1,
            v1.accepted,
            v1.committed_tokens[0..v1.k_commit],
            v1.acceptedPathSlice(),
            v1.bonus_token,
            7,
            &.{},
            &ple_nh,
            &tel,
        );

        try testing.expectEqual(v1.k_commit, res0.k_commit);
        try testing.expectEqual(v1.bonus_token, res0.bonus_token);
        try testing.expectEqualSlices(u32, v1.emitted[0..v1.emitted_len], res0.emitted[0..res0.emitted_len]);
        try testing.expectEqualSlices(u32, v1.acceptedPathSlice(), res0.accepted_path[0..res0.k_commit]);
        try testing.expect(res0.next_tree != null);
        try testing.expectEqual(res0.bonus_token, res0.next_tree.?.tokens[0]);
        try assertTargetStatesBitExact(&exec, ctx_win);

        tree0 = res0.next_tree.?;
        tree1 = tree0;
        cur_root = res0.bonus_token;
    }

    try testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
    if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
        try testing.expectEqual(rt_before, exec.ctx.dev.runtimeCompileCount());
    }

    // ── Part B: Mid-round EOS stop & `ToolGateState` `think_end` truncation -> `next_tree == null` ──
    {
        // Probe next target argmax on slot 1 (read-only) to plant EOS & `think_end` at emitted[0].
        var probe_am: [8]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(1, &tree1, probe_am[0..tree1.len], &ple_nh, &tel);
        const eos_arr = [_]i32{@intCast(probe_am[0])};

        const res_eos = try exec.verifyCommitAndDraftNextTree(
            0,
            &tree0,
            &eos_arr,
            32,
            32,
            qwen4.engine_entry.no_token,
            7,
            false,
            &ple_nh,
            &tel,
        );
        try testing.expect(res_eos.stopped_on_eos);
        try testing.expectEqual(@as(u32, 1), res_eos.k_commit);
        try testing.expectEqual(probe_am[0], res_eos.bonus_token);
        try testing.expect(res_eos.next_tree == null);

        // Now test `think_end` on slot 1 using a fresh prefill so both slots start identical again.
        exec.resetSlotStateForce(0);
        exec.resetSlotStateForce(1);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        _ = try exec.runForwardStep(1, &prompt, .prefill, true, &ple_nh, &tel);
        const t_te0 = try exec.draftSpeculativeTree(0, 17, 7, &.{}, &tel);
        const t_te1 = try exec.draftSpeculativeTree(1, 17, 7, &.{}, &tel);
        var te_am: [8]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(1, &t_te1, te_am[0..t_te1.len], &ple_nh, &tel);
        const res_te = try exec.verifyCommitAndDraftNextTree(
            0,
            &t_te0,
            &.{},
            32,
            32,
            te_am[0],
            7,
            false,
            &ple_nh,
            &tel,
        );
        try testing.expect(res_te.hit_think_end > 0);
        try testing.expectEqual(@as(u32, 1), res_te.k_commit);
        try testing.expectEqual(te_am[0], res_te.bonus_token);
        try testing.expect(res_te.next_tree == null);
    }

    // ── Part C: Real GPU BF16 NaN in target verify -> `error.NonFiniteLogits`, 0 live buffer mutation ──
    {
        exec.resetSlotStateForce(0);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        const t_nan = try exec.draftSpeculativeTree(0, 17, 7, &.{}, &tel);
        const sl0 = &exec.slot_states[0];
        const kv_before = sl0.kv_pos;
        const gdn_before = sl0.gdn_buf_idx;
        const nb_before = sl0.qsa_nb_cached[0];
        const tl_before = sl0.qsa_k_tail_lens[0];
        const df2_ctx_before = exec.dflash2_slots[0].ctx_len;
        const k_snap = try alloc.dupe(u16, sl0.kv_k_caches[0].hostSlice(u16).?);
        defer alloc.free(k_snap);
        const pool_snap = try alloc.dupe(u16, sl0.qsa_k_pools[0].hostSlice(u16).?);
        defer alloc.free(pool_snap);
        const tail_snap = try alloc.dupe(u16, sl0.qsa_k_raw_tails[0].hostSlice(u16).?);
        defer alloc.free(tail_snap);
        const ple_snap = try alloc.dupe(u16, sl0.activePleConvState().?.hostSlice(u16).?);
        defer alloc.free(ple_snap);
        const ring_snap = try alloc.dupe(u16, exec.dflash2_slots[0].k_rings[0].hostSlice(u16).?);
        defer alloc.free(ring_snap);

        const fm_s = exec.weights.final_mixer.hc_norm.hostSlice(u16).?;
        const saved_fm0 = fm_s[0];
        fm_s[0] = 0x7FC0; // BF16 quiet NaN
        defer fm_s[0] = saved_fm0;

        try testing.expectError(
            error.NonFiniteLogits,
            exec.verifyCommitAndDraftNextTree(0, &t_nan, &.{}, 32, 32, qwen4.engine_entry.no_token, 7, false, &ple_nh, &tel),
        );
        try testing.expectEqual(kv_before, sl0.kv_pos);
        try testing.expectEqualSlices(u1, &gdn_before, &sl0.gdn_buf_idx);
        try testing.expectEqual(nb_before, sl0.qsa_nb_cached[0]);
        try testing.expectEqual(tl_before, sl0.qsa_k_tail_lens[0]);
        try testing.expectEqual(df2_ctx_before, exec.dflash2_slots[0].ctx_len);
        try testing.expectEqualSlices(u16, k_snap, sl0.kv_k_caches[0].hostSlice(u16).?);
        try testing.expectEqualSlices(u16, pool_snap, sl0.qsa_k_pools[0].hostSlice(u16).?);
        try testing.expectEqualSlices(u16, tail_snap, sl0.qsa_k_raw_tails[0].hostSlice(u16).?);
        try testing.expectEqualSlices(u16, ple_snap, sl0.activePleConvState().?.hostSlice(u16).?);
        try testing.expectEqualSlices(u16, ring_snap, exec.dflash2_slots[0].k_rings[0].hostSlice(u16).?);
        fm_s[0] = saved_fm0;
    }

    // ── Part D: Real GPU BF16 NaN ONLY in Round `N+1` DFlash2 draft (#237 B1 rule) ──
    {
        exec.resetSlotStateForce(0);
        exec.resetSlotStateForce(1);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        _ = try exec.runForwardStep(1, &prompt, .prefill, true, &ple_nh, &tel);
        const t_b0 = try exec.draftSpeculativeTree(0, 17, 7, &.{}, &tel);
        const t_b1 = try exec.draftSpeculativeTree(1, 17, 7, &.{}, &tel);

        var am_ref: [8]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(1, &t_b1, am_ref[0..t_b1.len], &ple_nh, &tel);
        const qd_sess = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, t_b1.tokens[0], df2_cfg.toQuickDraftConfig(8));
        defer qd_sess.destroy();
        const qdt_ref = t_b1.toQuickDraftTree();
        const pr_ref = try qd_sess.packTreeRound(&qdt_ref);
        const v_ref = try qd_sess.verifyGreedy(&pr_ref, am_ref[0..t_b1.len], &.{}, 32);

        // Poison DFlash2 `norm` (runs ONLY in Round `N+1` selector draft, NOT in Round `N` append/verify!).
        const df2_norm_s = exec.dflash2.?.norm.hostSlice(u16).?;
        const saved_dn0 = df2_norm_s[0];
        df2_norm_s[0] = 0x7FC0;
        defer df2_norm_s[0] = saved_dn0;

        // Round `N` MUST STILL SUCCEED, advance Round `N` cursors identically to unfused, and return `next_tree == null`!
        const res_b1 = try exec.verifyCommitAndDraftNextTree(
            0,
            &t_b0,
            &.{},
            32,
            32,
            qwen4.engine_entry.no_token,
            7,
            false,
            &ple_nh,
            &tel,
        );
        try testing.expectEqual(v_ref.k_commit, res_b1.k_commit);
        try testing.expectEqual(v_ref.bonus_token, res_b1.bonus_token);
        try testing.expectEqualSlices(u32, v_ref.emitted[0..v_ref.emitted_len], res_b1.emitted[0..res_b1.emitted_len]);
        try testing.expect(res_b1.next_tree == null);
        try testing.expectEqual(@as(u32, @intCast(prompt.len)) + v_ref.k_commit, exec.slot_states[0].kv_pos);
        df2_norm_s[0] = saved_dn0;
    }

    // ── Part E: >64 EOS tokens falls back cleanly to 2-wait path & host check honors index >= 64 ──
    {
        exec.resetSlotStateForce(0);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        const t_e = try exec.draftSpeculativeTree(0, 17, 7, &.{}, &tel);
        var am_e: [8]u32 = @splat(0);
        _ = try exec.verifySpeculativeTree(0, &t_e, am_e[0..t_e.len], &ple_nh, &tel);

        var eos_65: [65]i32 = undefined;
        for (0..64) |i| eos_65[i] = @intCast(5000 + i);
        eos_65[64] = @intCast(am_e[0]); // real EOS sits past GPU kernel's 64-entry table!

        try testing.expect(!exec.canVerifyCommitAndDraftNextTree(0, &t_e, eos_65.len, false));
        try testing.expectError(
            error.VerifyUnsupported,
            exec.validateVerifyCommitAndDraftNextTree(0, &t_e, &eos_65, 32, 32, false),
        );
        const qd_e = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[0].kv_pos, 64, t_e.tokens[0], df2_cfg.toQuickDraftConfig(8));
        defer qd_e.destroy();
        const qdt_e = t_e.toQuickDraftTree();
        const pr_e = try qd_e.packTreeRound(&qdt_e);
        const v_e = try qd_e.verifyGreedy(&pr_e, am_e[0..t_e.len], &eos_65, 32);
        try testing.expect(v_e.stopped_on_eos);
        try testing.expectEqual(@as(u32, 0), v_e.accepted);
        try testing.expectEqual(am_e[0], v_e.bonus_token);
    }

    // ── Part F: DFlash2 Prompt-Copy V1 calibration + interleaved Round-0 `.copy(7) -> .draft -> .copy(7) -> .copy(7) -> .draft`
    //    (partial accept + full 7/7 accept + ring wrap): 0-ULP tokens, target states, DFlash2 ring cursors & active rings,
    //    `rt_jit == 0`, `prewarm_late_fc == 0`! ──
    {
        const rt_f0 = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
        const late_f0 = qwen4.fc_dispatch.lateFcSpecializations();

        // 1. Live DFlash2 startup calibration on idle slot 0.
        exec.resetSlotStateForce(0);
        exec.calibrateMtpRounds(0, &ple_nh);
        try testing.expectEqual(@as(u32, 7), exec.maxCopyDraftTokens());
        const cal_lad = exec.mtpRoundLadderAt(0) orelse return error.TestUnexpectedResult;
        try testing.expect(std.math.isFinite(cal_lad.plain) and cal_lad.plain > 0);
        try testing.expectEqual(@as(u32, 7), cal_lad.block);
        for (1..8) |k| {
            try testing.expect(std.math.isFinite(cal_lad.copies[k]) and cal_lad.copies[k] > 0);
            try testing.expect(std.math.isFinite(cal_lad.drafts[k]) and cal_lad.drafts[k] > 0);
        }

        // Helper: probe 7 consecutive greedy target continuations from `root` on slot 1 (read-only).
        const probeChain8 = struct {
            fn run(e: *qwen4.metal_executor.MetalExecutor, root: u32, nh: *const qwen4.ple_hash.NgramHash, t: *qwen4.call_telemetry.CallTelemetry) ![8]u32 {
                var seq: [8]u32 = @splat(0);
                seq[0] = root;
                var am: [8]u32 = @splat(0);
                for (1..8) |step_i| {
                    var drafts_tmp: [7]u32 = @splat(0);
                    for (0..step_i - 1) |j| drafts_tmp[j] = seq[j + 1];
                    const tr = try qwen4.spec_tree.SpecTree.fromLinearChain(seq[0], drafts_tmp[0..step_i]);
                    _ = try e.verifySpeculativeTree(1, &tr, am[0 .. step_i + 1], nh, t);
                    seq[step_i] = am[step_i - 1];
                }
                return seq;
            }
        }.run;

        // 2. Collect plain M=1 greedy oracle on slot 0 for 28 tokens after `prompt`.
        exec.resetSlotStateForce(0);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        const argmaxRow = struct {
            fn f(s: []const f32) u32 {
                var bi: usize = 0;
                var bv = s[0];
                for (s[1..], 1..) |v, i| {
                    if (v > bv) {
                        bv = v;
                        bi = i;
                    }
                }
                return @intCast(bi);
            }
        }.f;
        var plain_oracle: [32]u32 = @splat(0);
        plain_oracle[0] = argmaxRow(exec.slot_states[0].logits_f32.hostSlice(f32).?[0..vocab]);
        for (1..plain_oracle.len) |pi| {
            const one = [_]u32{plain_oracle[pi - 1]};
            _ = try exec.runForwardStep(0, &one, .decode_batch, true, &ple_nh, &tel);
            plain_oracle[pi] = argmaxRow(exec.slot_states[0].logits_f32.hostSlice(f32).?[0..vocab]);
        }

        // 3. Reset both slots, prefill `prompt` (leaves `pending_append_rows = 53`), and interleave:
        //    R0: Round-0 `.copy(7)` (partial accept 3/7 -> flushes prefill append + skips Wave 3)
        //    R1: `.draft` (standalone `draftSpeculativeTree` re-entry + 1-sync vs 2-sync)
        //    R2: `.copy(7)` (partial accept 2/7 -> skips Wave 3)
        //    R3: `.copy(7)` (consecutive `.copy -> .copy`, full 7/7 accept -> 0-ULP active rings + ring wrap!)
        //    R4: `.draft` (standalone `draftSpeculativeTree` re-entry after `.copy(7)` -> 0-ULP parity)
        exec.resetSlotStateForce(0);
        exec.resetSlotStateForce(1);
        _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
        _ = try exec.runForwardStep(1, &prompt, .prefill, true, &ple_nh, &tel);

        var out_toks: [64]u32 = @splat(0);
        var out_len: usize = 0;
        var root_f: u32 = plain_oracle[0];
        out_toks[out_len] = root_f;
        out_len += 1;
        const vocab_u32: u32 = @intCast(vocab);

        // R0: Round-0 `.copy(7)` with 3/7 partial accept.
        {
            const seq8 = try probeChain8(&exec, root_f, &ple_nh, &tel);
            const c_drafts = [_]u32{
                seq8[1],
                seq8[2],
                seq8[3],
                (seq8[4] + 1) % vocab_u32,
                (seq8[5] + 1) % vocab_u32,
                (seq8[6] + 1) % vocab_u32,
                (seq8[7] + 1) % vocab_u32,
            };
            const c_tree = try qwen4.spec_tree.SpecTree.fromLinearChain(root_f, &c_drafts);
            try testing.expect(exec.canVerifyCommitAndDraftNextTree(0, &c_tree, 0, false));
            const res0 = try exec.verifyCommitAndDraftNextTree(0, &c_tree, &.{}, 32, 32, qwen4.engine_entry.no_token, 0, false, &ple_nh, &tel);
            try testing.expect(res0.next_tree == null);
            try testing.expectEqual(@as(u32, 3), res0.accepted);

            var am1: [8]u32 = @splat(0);
            _ = try exec.verifySpeculativeTree(1, &c_tree, am1[0..8], &ple_nh, &tel);
            const qd1 = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, root_f, df2_cfg.toQuickDraftConfig(8));
            defer qd1.destroy();
            const qdt1 = c_tree.toQuickDraftTree();
            const pr1 = try qd1.packTreeRound(&qdt1);
            const v1 = try qd1.verifyGreedy(&pr1, am1[0..8], &.{}, 32);
            try exec.commitSpeculativeTree(1, v1.accepted, v1.committed_tokens[0..v1.k_commit], v1.acceptedPathSlice(), &ple_nh, &tel);

            try testing.expectEqual(v1.k_commit, res0.k_commit);
            try testing.expectEqual(v1.bonus_token, res0.bonus_token);
            try testing.expectEqualSlices(u32, v1.emitted[0..v1.emitted_len], res0.emitted[0..res0.emitted_len]);
            try assertTargetStatesBitExact(&exec, ctx_win);
            try assertActiveRingsBitExact(&exec);
            @memcpy(out_toks[out_len .. out_len + res0.emitted_len], res0.emitted[0..res0.emitted_len]);
            out_len += res0.emitted_len;
            root_f = res0.bonus_token;
        }

        // R1: `.draft` re-entry after Round-0 `.copy(7)`.
        {
            const dt0 = try exec.draftSpeculativeTree(0, root_f, 7, &.{}, &tel);
            const dt1 = try exec.draftSpeculativeTree(1, root_f, 7, &.{}, &tel);
            try testing.expectEqual(dt1.len, dt0.len);
            try testing.expectEqualSlices(u32, dt1.tokens[0..dt1.len], dt0.tokens[0..dt0.len]);

            const res0 = try exec.verifyCommitAndDraftNextTree(0, &dt0, &.{}, 32, 32, qwen4.engine_entry.no_token, 7, false, &ple_nh, &tel);
            var am1: [8]u32 = @splat(0);
            _ = try exec.verifySpeculativeTree(1, &dt0, am1[0..dt0.len], &ple_nh, &tel);
            const qd1 = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, root_f, df2_cfg.toQuickDraftConfig(8));
            defer qd1.destroy();
            const qdt1 = dt0.toQuickDraftTree();
            const pr1 = try qd1.packTreeRound(&qdt1);
            const v1 = try qd1.verifyGreedy(&pr1, am1[0..dt0.len], &.{}, 32);
            _ = try exec.commitAndDraftNextTree(1, v1.accepted, v1.committed_tokens[0..v1.k_commit], v1.acceptedPathSlice(), v1.bonus_token, 7, &.{}, &ple_nh, &tel);

            try testing.expectEqual(v1.k_commit, res0.k_commit);
            try testing.expectEqual(v1.bonus_token, res0.bonus_token);
            try testing.expect(res0.next_tree != null);
            try assertTargetStatesBitExact(&exec, ctx_win);
            @memcpy(out_toks[out_len .. out_len + res0.emitted_len], res0.emitted[0..res0.emitted_len]);
            out_len += res0.emitted_len;
            root_f = res0.bonus_token;
        }

        // R2: `.draft -> .copy(7)` (discard unused `next_tree`, 2/7 partial accept).
        {
            const seq8 = try probeChain8(&exec, root_f, &ple_nh, &tel);
            const c_drafts = [_]u32{
                seq8[1],
                seq8[2],
                (seq8[3] + 1) % vocab_u32,
                (seq8[4] + 1) % vocab_u32,
                (seq8[5] + 1) % vocab_u32,
                (seq8[6] + 1) % vocab_u32,
                (seq8[7] + 1) % vocab_u32,
            };
            const c_tree = try qwen4.spec_tree.SpecTree.fromLinearChain(root_f, &c_drafts);
            const res0 = try exec.verifyCommitAndDraftNextTree(0, &c_tree, &.{}, 32, 32, qwen4.engine_entry.no_token, 0, false, &ple_nh, &tel);
            try testing.expect(res0.next_tree == null);
            try testing.expectEqual(@as(u32, 2), res0.accepted);

            var am1: [8]u32 = @splat(0);
            _ = try exec.verifySpeculativeTree(1, &c_tree, am1[0..8], &ple_nh, &tel);
            const qd1 = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, root_f, df2_cfg.toQuickDraftConfig(8));
            defer qd1.destroy();
            const qdt1 = c_tree.toQuickDraftTree();
            const pr1 = try qd1.packTreeRound(&qdt1);
            const v1 = try qd1.verifyGreedy(&pr1, am1[0..8], &.{}, 32);
            try exec.commitSpeculativeTree(1, v1.accepted, v1.committed_tokens[0..v1.k_commit], v1.acceptedPathSlice(), &ple_nh, &tel);

            try testing.expectEqual(v1.k_commit, res0.k_commit);
            try testing.expectEqual(v1.bonus_token, res0.bonus_token);
            try assertTargetStatesBitExact(&exec, ctx_win);
            @memcpy(out_toks[out_len .. out_len + res0.emitted_len], res0.emitted[0..res0.emitted_len]);
            out_len += res0.emitted_len;
            root_f = res0.bonus_token;
        }

        // R3: `.copy(7) -> .copy(7)` full 7/7 accept (crosses `sw = 64` ring wrap -> 0-ULP active rings!).
        {
            const seq8 = try probeChain8(&exec, root_f, &ple_nh, &tel);
            const c_tree = try qwen4.spec_tree.SpecTree.fromLinearChain(root_f, seq8[1..8]);
            const res0 = try exec.verifyCommitAndDraftNextTree(0, &c_tree, &.{}, 32, 32, qwen4.engine_entry.no_token, 0, false, &ple_nh, &tel);
            try testing.expect(res0.next_tree == null);
            try testing.expectEqual(@as(u32, 7), res0.accepted);
            try testing.expectEqual(@as(u32, 8), res0.k_commit);

            var am1: [8]u32 = @splat(0);
            _ = try exec.verifySpeculativeTree(1, &c_tree, am1[0..8], &ple_nh, &tel);
            const qd1 = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, root_f, df2_cfg.toQuickDraftConfig(8));
            defer qd1.destroy();
            const qdt1 = c_tree.toQuickDraftTree();
            const pr1 = try qd1.packTreeRound(&qdt1);
            const v1 = try qd1.verifyGreedy(&pr1, am1[0..8], &.{}, 32);
            try exec.commitSpeculativeTree(1, v1.accepted, v1.committed_tokens[0..v1.k_commit], v1.acceptedPathSlice(), &ple_nh, &tel);

            try testing.expectEqual(v1.k_commit, res0.k_commit);
            try testing.expectEqual(v1.bonus_token, res0.bonus_token);
            try testing.expect(exec.dflash2_slots[0].head > 0); // wrapped!
            try assertTargetStatesBitExact(&exec, ctx_win);
            @memcpy(out_toks[out_len .. out_len + res0.emitted_len], res0.emitted[0..res0.emitted_len]);
            out_len += res0.emitted_len;
            root_f = res0.bonus_token;
        }

        // R4: `.copy(7) -> .draft` re-entry after ring wrap!
        {
            const dt0 = try exec.draftSpeculativeTree(0, root_f, 7, &.{}, &tel);
            const dt1 = try exec.draftSpeculativeTree(1, root_f, 7, &.{}, &tel);
            try testing.expectEqual(dt1.len, dt0.len);
            try testing.expectEqualSlices(u32, dt1.tokens[0..dt1.len], dt0.tokens[0..dt0.len]);

            const res0 = try exec.verifyCommitAndDraftNextTree(0, &dt0, &.{}, 32, 32, qwen4.engine_entry.no_token, 7, false, &ple_nh, &tel);
            var am1: [8]u32 = @splat(0);
            _ = try exec.verifySpeculativeTree(1, &dt0, am1[0..dt0.len], &ple_nh, &tel);
            const qd1 = try qwen4.spec_decode.QuickDraftSession.createDFlash2(alloc, exec.slot_states[1].kv_pos, 64, root_f, df2_cfg.toQuickDraftConfig(8));
            defer qd1.destroy();
            const qdt1 = dt0.toQuickDraftTree();
            const pr1 = try qd1.packTreeRound(&qdt1);
            const v1 = try qd1.verifyGreedy(&pr1, am1[0..dt0.len], &.{}, 32);
            _ = try exec.commitAndDraftNextTree(1, v1.accepted, v1.committed_tokens[0..v1.k_commit], v1.acceptedPathSlice(), v1.bonus_token, 7, &.{}, &ple_nh, &tel);

            try testing.expectEqual(v1.k_commit, res0.k_commit);
            try testing.expectEqual(v1.bonus_token, res0.bonus_token);
            try assertTargetStatesBitExact(&exec, ctx_win);
            @memcpy(out_toks[out_len .. out_len + res0.emitted_len], res0.emitted[0..res0.emitted_len]);
            out_len += res0.emitted_len;
        }

        // Assert ALL emitted tokens across R0..R4 match plain M=1 greedy decode bit-exact!
        const check_n = @min(out_len, plain_oracle.len);
        try testing.expect(check_n >= 16);
        try testing.expectEqualSlices(u32, plain_oracle[0..check_n], out_toks[0..check_n]);

        try testing.expectEqual(late_f0, qwen4.fc_dispatch.lateFcSpecializations());
        if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
            try testing.expectEqual(rt_f0, exec.ctx.dev.runtimeCompileCount());
        }
    }
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn noopLog(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
fn noopWake(_: *anyopaque) callconv(.c) void {}

const SynthTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    bytes: []const u8,
};

fn writeSyntheticSafetensors(alloc: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, tensors: []const SynthTensor) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(alloc);
    try hdr.append(alloc, '{');
    var offset: u64 = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr.append(alloc, ',');
        const end = offset + t.bytes.len;
        var sb: [128]u8 = undefined;
        var s_len: usize = 0;
        for (t.shape, 0..) |d, di| {
            const part = try std.fmt.bufPrint(sb[s_len..], "{s}{d}", .{ if (di > 0) "," else "", d });
            s_len += part.len;
        }
        const entry = try std.fmt.allocPrint(alloc, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{
            t.name, t.dtype, sb[0..s_len], offset, end,
        });
        defer alloc.free(entry);
        try hdr.appendSlice(alloc, entry);
        offset = end;
    }
    try hdr.append(alloc, '}');

    const total = 8 + hdr.items.len + @as(usize, @intCast(offset));
    const buf = try alloc.alloc(u8, total);
    defer alloc.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.items.len, .little);
    @memcpy(buf[8 .. 8 + hdr.items.len], hdr.items);
    var pos = 8 + hdr.items.len;
    for (tensors) |t| {
        @memcpy(buf[pos .. pos + t.bytes.len], t.bytes);
        pos += t.bytes.len;
    }
    const f = try dir.createFile(io, sub_path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, buf);
}

fn buildSynthHintDFlash2Packs(
    alloc: std.mem.Allocator,
    io: std.Io,
    model_dir: std.Io.Dir,
    df2_dir: std.Io.Dir,
    is_hint4l: bool,
) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    const vocab: usize = 1024;
    const experts: usize = if (is_hint4l) 256 else 16;
    const ple_nh = try qwen4.ple_hash.NgramHash.init(vocab, 3, 4, 1024, 512, 10007, 0, 248044);
    const ple_emb_dim: usize = ple_nh.n_heads * 128;

    const exp_fmt = if (is_hint4l) "hint4l-g16" else "hint8";
    const cfg_json = try std.fmt.allocPrint(
        alloc,
        "{{\"model_type\":\"qwen4_moe\",\"vocab_size\":{d},\"hidden_size\":2048,\"num_hidden_layers\":2," ++
            "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"max_position_embeddings\":4096," ++
            "\"full_attention_interval\":2,\"hc_count\":4,\"hc_lowrank\":256," ++
            "\"ple_layer_ids\":[1],\"ple_conv_kernel_size\":4,\"ngram_size\":3,\"heads_per_ngram\":4,\"ngram_vocab_size_base\":1024,\"make_ngram_vocab_size_divisible_by\":512,\"ngram_seed\":10007," ++
            "\"num_experts\":{d},\"num_experts_per_tok\":8,\"moe_intermediate_size\":512,\"shared_expert_intermediate_size\":512," ++
            "\"indexer_n_heads\":4,\"indexer_head_dim\":128,\"indexer_budget\":2048,\"indexer_compress_ratio\":4," ++
            "\"hint4l_quant\":{{\"expert_format\":\"{s}\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256}}}}",
        .{ vocab, experts, exp_fmt },
    );
    errdefer alloc.free(cfg_json);
    try model_dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    var tensors: std.ArrayList(SynthTensor) = .empty;
    const addBf16 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensor), name: []const u8, shape: []const u64, seed: u64, scale: f32) !void {
            var elems: usize = 1;
            for (shape) |d| elems *= @intCast(d);
            const u16s = try al.alloc(u16, elems);
            fillBf16(u16s, seed, scale);
            try list.append(al, .{ .name = try al.dupe(u8, name), .dtype = "BF16", .shape = try al.dupe(u64, shape), .bytes = std.mem.sliceAsBytes(u16s) });
        }
    }.go;
    const addConstBf16 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensor), name: []const u8, shape: []const u64, val: f32) !void {
            var elems: usize = 1;
            for (shape) |d| elems *= @intCast(d);
            const u16s = try al.alloc(u16, elems);
            @memset(u16s, qs.f32ToBf16(val));
            try list.append(al, .{ .name = try al.dupe(u8, name), .dtype = "BF16", .shape = try al.dupe(u64, shape), .bytes = std.mem.sliceAsBytes(u16s) });
        }
    }.go;
    const addConstF32 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensor), name: []const u8, shape: []const u64, val: f32) !void {
            var elems: usize = 1;
            for (shape) |d| elems *= @intCast(d);
            const fs = try al.alloc(f32, elems);
            @memset(fs, val);
            try list.append(al, .{ .name = try al.dupe(u8, name), .dtype = "F32", .shape = try al.dupe(u64, shape), .bytes = std.mem.sliceAsBytes(fs) });
        }
    }.go;
    const addHint8 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensor), base: []const u8, n: usize, k: usize, seed: u64, sc: f32) !void {
            const w = try al.alloc(u8, n * k);
            var rng = std.Random.DefaultPrng.init(seed);
            const r = rng.random();
            for (w) |*b| b.* = @bitCast(@as(i8, @intCast(r.intRangeAtMost(i32, -24, 24))));
            try list.append(al, .{
                .name = try std.fmt.allocPrint(al, "{s}.weight", .{base}),
                .dtype = "I8",
                .shape = try al.dupe(u64, &.{ @intCast(n), @intCast(k) }),
                .bytes = w,
            });
            try addConstF32(al, list, try std.fmt.allocPrint(al, "{s}.scales", .{base}), &.{ @intCast(k / 256), @intCast(n) }, sc);
        }
    }.go;
    const addHc = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensor), base: []const u8, with_inj: bool, seed: u64) !void {
            try addConstBf16(al, list, try std.fmt.allocPrint(al, "{s}.hc_norm.weight", .{base}), &.{ 4, 2048 }, 1.0);
            try addHint8(al, list, try std.fmt.allocPrint(al, "{s}.input_mix_weight_down", .{base}), 256, 8192, seed + 1, 0.002);
            try addHint8(al, list, try std.fmt.allocPrint(al, "{s}.input_mix_weight_up", .{base}), 8192, 256, seed + 2, 0.002);
            if (with_inj) {
                try addBf16(al, list, try std.fmt.allocPrint(al, "{s}.block_inject_weight.weight", .{base}), &.{ 4, 8192 }, seed + 3, 0.04);
            }
        }
    }.go;

    const sb: u64 = if (is_hint4l) 0x5500_0000 else 0x4400_0000;
    try addBf16(a, &tensors, "model.embed_tokens.weight", &.{ @intCast(vocab), 2048 }, sb + 1, 0.25);
    try addHint8(a, &tensors, "lm_head", vocab, 2048, sb + 2, 0.005);
    try addHc(a, &tensors, "model.hyper_connection_mixer", false, sb + 10);

    for (0..2) |li| {
        const base = try std.fmt.allocPrint(a, "model.layers.{d}", .{li});
        const ls = sb + @as(u64, @intCast(li + 1)) * 0x1000;
        try addHc(a, &tensors, try std.fmt.allocPrint(a, "{s}.attn_hyper_connection", .{base}), true, ls + 0x10);
        try addHc(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp_hyper_connection", .{base}), true, ls + 0x20);
        if (li == 0) {
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_qkv", .{base}), 8192, 2048, ls + 0x101, 0.002);
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_z", .{base}), 4096, 2048, ls + 0x102, 0.002);
            try addBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_a.weight", .{base}), &.{ 32, 2048 }, ls + 0x103, 0.04);
            try addBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_b.weight", .{base}), &.{ 32, 2048 }, ls + 0x104, 0.04);
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.linear_attn.out_proj", .{base}), 2048, 4096, ls + 0x105, 0.002);
            try addBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.linear_attn.conv1d.weight", .{base}), &.{ 8192, 4 }, ls + 0x106, 0.12);
            try addConstF32(a, &tensors, try std.fmt.allocPrint(a, "{s}.linear_attn.A_log", .{base}), &.{32}, -0.25);
            try addConstBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.linear_attn.dt_bias", .{base}), &.{32}, 0.1);
            try addConstBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.linear_attn.norm.weight", .{base}), &.{128}, 1.0);
            // Resident/cached PLE on L0 (`ple_layer_ids: [1]`).
            try addBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.ple.ple_embedding.weight", .{base}), &.{ @intCast(ple_nh.total_rows), 128 }, ls + 0x401, 0.08);
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.ple.key_proj", .{base}), 8192, ple_emb_dim, ls + 0x402, 0.0025);
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.ple.value_proj", .{base}), 2048, ple_emb_dim, ls + 0x403, 0.0025);
            try addConstBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.ple.norm_key.weight", .{base}), &.{ 4, 2048 }, 1.0);
            try addConstBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.ple.norm_query.weight", .{base}), &.{ 4, 2048 }, 1.0);
            try addConstBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.ple.norm_conv.weight", .{base}), &.{ 4, 2048 }, 1.0);
            try addBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.ple.conv1d.weight", .{base}), &.{ 8192, 4 }, ls + 0x404, 0.12);
        } else {
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.self_attn.q_proj", .{base}), 8192, 2048, ls + 0x201, 0.002);
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.self_attn.k_proj", .{base}), 512, 2048, ls + 0x202, 0.002);
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.self_attn.v_proj", .{base}), 512, 2048, ls + 0x203, 0.002);
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.self_attn.indexer.index_qk_proj", .{base}), 640, 2048, ls + 0x204, 0.002);
            try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.self_attn.o_proj", .{base}), 2048, 4096, ls + 0x205, 0.002);
            try addConstBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.self_attn.q_norm.weight", .{base}), &.{256}, 1.0);
            try addConstBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.self_attn.k_norm.weight", .{base}), &.{256}, 1.0);
            try addConstBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.self_attn.indexer.q_layernorm.weight", .{base}), &.{128}, 1.0);
            try addConstBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.self_attn.indexer.k_layernorm.weight", .{base}), &.{128}, 1.0);
        }
        try addBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp.gate.weight", .{base}), &.{ @intCast(experts), 2048 }, ls + 0x301, 0.04);
        try addBf16(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert_gate.weight", .{base}), &.{2048}, ls + 0x302, 0.04);
        try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.gate_proj", .{base}), 512, 2048, ls + 0x303, 0.0025);
        try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.up_proj", .{base}), 512, 2048, ls + 0x304, 0.0025);
        try addHint8(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.down_proj", .{base}), 2048, 512, ls + 0x305, 0.0025);
        if (is_hint4l) {
            const gu_w = try a.alloc(u8, experts * 1024 * 1024);
            var rng = std.Random.DefaultPrng.init(ls + 0x310);
            rng.random().bytes(gu_w);
            const gu_m = try a.alloc(u8, experts * 1024 * 8 * 8);
            rng.random().bytes(gu_m);
            const dn_w = try a.alloc(u8, experts * 2048 * 256);
            rng.random().bytes(dn_w);
            const dn_m = try a.alloc(u8, experts * 2048 * 2 * 8);
            rng.random().bytes(dn_m);
            try tensors.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.gate_up_proj.weight", .{base}), .dtype = "U8", .shape = try a.dupe(u64, &.{ @intCast(experts), 1024, 1024 }), .bytes = gu_w });
            try tensors.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.gate_up_proj.mscales", .{base}), .dtype = "U64", .shape = try a.dupe(u64, &.{ @intCast(experts), 1024, 8 }), .bytes = gu_m });
            try addConstF32(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp.experts.gate_up_proj.scales", .{base}), &.{ @intCast(experts), 8, 1024 }, 0.0015);
            try tensors.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.down_proj.weight", .{base}), .dtype = "U8", .shape = try a.dupe(u64, &.{ @intCast(experts), 2048, 256 }), .bytes = dn_w });
            try tensors.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.down_proj.mscales", .{base}), .dtype = "U64", .shape = try a.dupe(u64, &.{ @intCast(experts), 2048, 2 }), .bytes = dn_m });
            try addConstF32(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp.experts.down_proj.scales", .{base}), &.{ @intCast(experts), 2, 2048 }, 0.0015);
        } else {
            const gu_w = try a.alloc(u8, experts * 1024 * 2048);
            var rng = std.Random.DefaultPrng.init(ls + 0x310);
            for (gu_w) |*b| b.* = @bitCast(@as(i8, @intCast(rng.random().intRangeAtMost(i32, -20, 20))));
            const dn_w = try a.alloc(u8, experts * 2048 * 512);
            for (dn_w) |*b| b.* = @bitCast(@as(i8, @intCast(rng.random().intRangeAtMost(i32, -20, 20))));
            try tensors.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.gate_up_proj.weight", .{base}), .dtype = "I8", .shape = try a.dupe(u64, &.{ @intCast(experts), 1024, 2048 }), .bytes = gu_w });
            try addConstF32(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp.experts.gate_up_proj.scales", .{base}), &.{ @intCast(experts), 8, 1024 }, 0.0015);
            try tensors.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.down_proj.weight", .{base}), .dtype = "I8", .shape = try a.dupe(u64, &.{ @intCast(experts), 2048, 512 }), .bytes = dn_w });
            try addConstF32(a, &tensors, try std.fmt.allocPrint(a, "{s}.mlp.experts.down_proj.scales", .{base}), &.{ @intCast(experts), 2, 2048 }, 0.0015);
        }
    }
    try writeSyntheticSafetensors(a, io, model_dir, "model.safetensors", tensors.items);

    // 1-layer BF16 DFlash2 selector pack (`num_target_layers = 1`, `target_layer_ids = [0]`
    // with default `dflash2_layer_shift = +1` -> taps trunk layer `0 + 1 = 1 < 2`).
    const df2_cfg_json =
        \\{"hidden_size":2048,"vocab_size":1024,"num_hidden_layers":1,"num_attention_heads":16,
        \\"num_key_value_heads":2,"head_dim":128,"intermediate_size":6144,"sliding_window":128,
        \\"block_size":8,"mask_token_id":1023,"conv_kernel_size":0,"selector_rank":256,
        \\"dflash_config":{"target_layer_ids":[0]}}
    ;
    try df2_dir.writeFile(io, .{ .sub_path = "config.json", .data = df2_cfg_json });

    var df2_t: std.ArrayList(SynthTensor) = .empty;
    try addBf16(a, &df2_t, "fc.weight", &.{ 2048, 2048 }, sb + 0x901, 0.04);
    try addConstBf16(a, &df2_t, "hidden_norm.weight", &.{2048}, 1.0);
    try addConstBf16(a, &df2_t, "norm.weight", &.{2048}, 1.0);
    try addConstBf16(a, &df2_t, "layers.0.input_layernorm.weight", &.{2048}, 1.0);
    try addConstBf16(a, &df2_t, "layers.0.post_attention_layernorm.weight", &.{2048}, 1.0);
    try addBf16(a, &df2_t, "layers.0.self_attn.q_proj.weight", &.{ 2048, 2048 }, sb + 0x902, 0.04);
    try addBf16(a, &df2_t, "layers.0.self_attn.k_proj.weight", &.{ 256, 2048 }, sb + 0x903, 0.04);
    try addBf16(a, &df2_t, "layers.0.self_attn.v_proj.weight", &.{ 256, 2048 }, sb + 0x904, 0.04);
    try addBf16(a, &df2_t, "layers.0.self_attn.o_proj.weight", &.{ 2048, 2048 }, sb + 0x905, 0.04);
    try addConstBf16(a, &df2_t, "layers.0.self_attn.q_norm.weight", &.{128}, 1.0);
    try addConstBf16(a, &df2_t, "layers.0.self_attn.k_norm.weight", &.{128}, 1.0);
    try addBf16(a, &df2_t, "layers.0.mlp.gate_proj.weight", &.{ 6144, 2048 }, sb + 0x906, 0.03);
    try addBf16(a, &df2_t, "layers.0.mlp.up_proj.weight", &.{ 6144, 2048 }, sb + 0x907, 0.03);
    try addBf16(a, &df2_t, "layers.0.mlp.down_proj.weight", &.{ 2048, 6144 }, sb + 0x908, 0.03);
    try addBf16(a, &df2_t, "candidate_selector.hidden_projection.weight", &.{ 256, 2048 }, sb + 0x909, 0.04);
    try addBf16(a, &df2_t, "candidate_selector.predecessor_codebook.weight", &.{ @intCast(vocab), 256 }, sb + 0x90A, 0.12);
    try addBf16(a, &df2_t, "candidate_selector.successor_codebook.weight", &.{ @intCast(vocab), 256 }, sb + 0x90B, 0.12);
    try writeSyntheticSafetensors(a, io, df2_dir, "model.safetensors", df2_t.items);

    return cfg_json;
}

test "GPU E2E: Qwen4EngineRuntime DFlash2 Prompt-Copy V1 on HINT4L & HINT8 (1-sync, 2-sync fallback, cached PLE, EOS, max_tokens, rt_jit==0, prewarm_late_fc==0)" {
    const alloc = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var probe_ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const has_nax = probe_ctx.dev.vt.kind == .metal and probe_ctx.dev.info.supportsNax();
    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) probe_ctx.dev.runtimeCompileCount() else 0;
    probe_ctx.deinit();
    if (!has_nax) return error.SkipZigTest;
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();

    defer _ = unsetenv("MLX_SERVE_QWEN4_ROUND_LADDER");
    _ = unsetenv("MLX_SERVE_QWEN4_ROUND_LADDER");

    const SyncCol = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        done: bool = false,
        reason: qwen4.engine_entry.Reason = .failed,
        verdict: qwen4.engine_entry.Verdict = qwen4.engine_entry.Verdict.ok,
        drafted: u64 = 0,
        toks: [64]u32 = @splat(0),
        len: usize = 0,

        fn onEvent(ctx_ptr: *anyopaque, _: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            const st: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const t_io = std.Io.Threaded.global_single_threaded.io();
            st.mu.lockUncancelable(t_io);
            defer st.mu.unlock(t_io);
            switch (ev.kind) {
                .tokens => {
                    for (ev.tokensSlice()) |tk| {
                        if (st.len < st.toks.len) {
                            st.toks[st.len] = tk;
                            st.len += 1;
                        }
                    }
                },
                .finished => {
                    st.done = true;
                    st.reason = ev.reason;
                    st.verdict = ev.verdict;
                    st.drafted = if (ev.has_stats != 0) ev.stats.drafted else 0;
                    st.cond.broadcast(t_io);
                },
                else => {},
            }
            return .go;
        }
    };

    var host_dummy: u8 = 0;
    const host: qwen4.vtable.Host = .{
        .ctx = @ptrCast(&host_dummy),
        .log = noopLog,
        .wake = noopWake,
    };
    const eng = qwen4.engine_entry.loadEngineV2();

    const opener_17 = [_]u32{
        100, 101, 102, 103, 104, 105, 106, 107, 108,
        109, 110, 111, 112, 113, 114, 115, 116,
    };
    const p_copy = [_]u32{
        100, 101, 102, 103, 104, 105, 106, 107, 108,
        109, 110, 111, 112, 113, 114, 115, 116, 117,
        118, 119, 120, 121, 122, 123, 124, 125, 126,
        127, 128, 129, 130, 1,   2,   3,   4,   5,
    };

    const runReq = struct {
        fn go(
            e: qwen4.engine_entry.Engine,
            eh: *anyopaque,
            id: u64,
            req: *const qwen4.engine_entry.Request,
            io_in: std.Io,
        ) !SyncCol {
            var col: SyncCol = .{};
            try testing.expect(e.submit.?(eh, id, req, .{ .ctx = @ptrCast(&col), .event = SyncCol.onEvent }).isOk());
            col.mu.lockUncancelable(io_in);
            while (!col.done) col.cond.waitUncancelable(io_in, &col.mu);
            col.mu.unlock(io_in);
            return col;
        }
    }.go;

    // Exercise BOTH HINT4L (`is_hint4l = true`, incl. cached PLE) and HINT8 (`is_hint4l = false`).
    inline for (.{ true, false }) |is_hint4l| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "model");
        try tmp.dir.createDirPath(io, "df2");
        var model_sub = try tmp.dir.openDir(io, "model", .{});
        defer model_sub.close(io);
        var df2_sub = try tmp.dir.openDir(io, "df2", .{});
        defer df2_sub.close(io);

        const cfg_json = try buildSynthHintDFlash2Packs(alloc, io, model_sub, df2_sub, is_hint4l);
        defer alloc.free(cfg_json);
        const model_dir = try model_sub.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(model_dir);

        // Resident PLE + live startup DFlash2 calibration (NO env pin!).
        {
            _ = unsetenv("MLX_SERVE_QWEN4_ROUND_LADDER");
            const open_req: qwen4.vtable.Open = .{
                .model_dir = qwen4.vtable.Str.of(model_dir),
                .model_type = qwen4.vtable.Str.of("qwen4_moe"),
                .config_json = qwen4.vtable.Str.of(cfg_json),
                .context = 512,
                .max_concurrent = 1,
                .memory_budget = 16 * 1024 * 1024 * 1024,
                .settings_json = .{},
                .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":256,\"draft_model\":\"../df2\"}"),
                .host = &host,
            };
            var e_info: qwen4.engine_entry.Info = .{};
            var e_v: qwen4.engine_entry.Verdict = .{};
            const eh = eng.open.?(&open_req, &e_info, &e_v) orelse {
                std.debug.print("[df2-copy] open failed ({s}): {s}\n", .{ if (is_hint4l) "HINT4L" else "HINT8", e_v.whySlice() });
                return error.TestUnexpectedResult;
            };
            defer eng.close.?(eh);
            try testing.expect(e_v.isOk());

            var tg_r0: qwen4.engine_entry.ToolGate = .{
                .opener = qwen4.vtable.Span(u32).of(&opener_17),
                .names = .{},
                .think_end = qwen4.engine_entry.no_token,
            };

            // Plain decode oracle for Round-0 `.copy(7) -> .draft` scenario (`max_tokens = 30`).
            const c_plain = try runReq(eng, eh, 1, &.{
                .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                .max_tokens = 30,
                .no_drafts = true,
                .tool_gate = &tg_r0,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, io);
            try testing.expectEqual(qwen4.engine_entry.Reason.length, c_plain.reason);
            try testing.expectEqual(@as(usize, 30), c_plain.len);

            // 1-sync Round-0 `.copy(7) -> .draft` with default `copy_trace=false` (0 trace lines!).
            const c_1sync = try runReq(eng, eh, 2, &.{
                .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                .max_tokens = 30,
                .no_drafts = false,
                .tool_gate = &tg_r0,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, io);
            try testing.expectEqual(qwen4.engine_entry.Reason.length, c_1sync.reason);
            try testing.expectEqual(@as(usize, 30), c_1sync.len);
            try testing.expect(qwen4.engine_entry.lastCopyRoundsForTest(eh) >= 1);
            try testing.expect(qwen4.engine_entry.lastDf21SyncRoundsForTest(eh) >= 2);
            try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastCopyTraceLinesForTest(eh));
            try testing.expectEqualSlices(u32, c_plain.toks[0..30], c_1sync.toks[0..30]);

            // Interleaved `.draft -> .copy(7) -> .draft`: `think_end` set to token 1 of plain decode
            // without opener so Round 0 runs DFlash2 `.draft`, hits `think_end`, forces `opener_17`,
            // fires `.copy(7)`, and re-enters `.draft`!
            const c_plain_bare = try runReq(eng, eh, 3, &.{
                .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                .max_tokens = 4,
                .no_drafts = true,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, io);
            var tg_mid: qwen4.engine_entry.ToolGate = .{
                .opener = qwen4.vtable.Span(u32).of(&opener_17),
                .names = .{},
                .think_end = c_plain_bare.toks[1],
            };
            const c_mid_plain = try runReq(eng, eh, 4, &.{
                .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                .max_tokens = 32,
                .no_drafts = true,
                .tool_gate = &tg_mid,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, io);
            const c_mid_1sync = try runReq(eng, eh, 5, &.{
                .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                .max_tokens = 32,
                .no_drafts = false,
                .tool_gate = &tg_mid,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, io);
            try testing.expectEqual(qwen4.engine_entry.Reason.length, c_mid_1sync.reason);
            try testing.expectEqual(@as(usize, 32), c_mid_1sync.len);
            try testing.expect(qwen4.engine_entry.lastCopyRoundsForTest(eh) >= 1);
            try testing.expect(qwen4.engine_entry.lastDf21SyncRoundsForTest(eh) >= 2);
            try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastCopyTraceLinesForTest(eh));
            try testing.expectEqualSlices(u32, c_mid_plain.toks[0..32], c_mid_1sync.toks[0..32]);

            // EOS stop inside/after `.copy(7)` + `max_tokens` parity.
            var eos_idx: usize = 17;
            while (eos_idx < 30) : (eos_idx += 1) {
                const cand = c_plain.toks[eos_idx];
                if (cand < 100 or cand > 116) break;
            }
            try testing.expect(eos_idx < 30);
            const eos_arr = [_]u32{c_plain.toks[eos_idx]};
            const c_eos = try runReq(eng, eh, 6, &.{
                .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                .max_tokens = 30,
                .no_drafts = false,
                .tool_gate = &tg_r0,
                .eos = qwen4.vtable.Span(u32).of(&eos_arr),
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, io);
            try testing.expectEqual(qwen4.engine_entry.Reason.stop, c_eos.reason);
            try testing.expectEqual(eos_idx, c_eos.len);
            try testing.expect(qwen4.engine_entry.lastCopyRoundsForTest(eh) >= 1);
            try testing.expectEqualSlices(u32, c_plain.toks[0..eos_idx], c_eos.toks[0..eos_idx]);

            // 2-sync fallback (`setDisableDf21SyncForTest(eh, true)`): `.copy -> .draft` must capture
            // DFlash2 taps via `verifySpeculativeTree` + `commitAndDraftNextTree` and stay 0-ULP bit-exact!
            qwen4.engine_entry.setDisableDf21SyncForTest(eh, true);
            defer qwen4.engine_entry.setDisableDf21SyncForTest(eh, false);
            const c_2sync = try runReq(eng, eh, 7, &.{
                .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                .max_tokens = 32,
                .no_drafts = false,
                .tool_gate = &tg_mid,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, io);
            try testing.expectEqual(qwen4.engine_entry.Reason.length, c_2sync.reason);
            try testing.expectEqual(@as(usize, 32), c_2sync.len);
            try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastDf21SyncRoundsForTest(eh));
            try testing.expect(qwen4.engine_entry.lastCopyRoundsForTest(eh) >= 1);
            try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastCopyTraceLinesForTest(eh));
            try testing.expectEqualSlices(u32, c_mid_plain.toks[0..32], c_2sync.toks[0..32]);

            // B3 fail-closed RoundSession invariant (both 2-sync early-commit and 1-sync late-commit):
            // a commit with no pending plan MUST fail the request with `"quickdraft InvalidState"`
            // (never drop the error or drift) and leave slot 0 clean for the next request.
            if (is_hint4l) {
                qwen4.engine_entry.setClearRsPendingBeforeCommitForTest(eh, true);
                const c_bad_2sync = try runReq(eng, eh, 8, &.{
                    .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                    .max_tokens = 32,
                    .no_drafts = false,
                    .tool_gate = &tg_mid,
                    .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
                }, io);
                try testing.expectEqual(qwen4.engine_entry.Reason.failed, c_bad_2sync.reason);
                try testing.expectEqual(qwen4.engine_entry.Verdict.Code.failed, c_bad_2sync.verdict.code);
                try testing.expectEqualStrings("quickdraft InvalidState", c_bad_2sync.verdict.whySlice());

                const c_rec_2sync = try runReq(eng, eh, 9, &.{
                    .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                    .max_tokens = 32,
                    .no_drafts = false,
                    .tool_gate = &tg_mid,
                    .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
                }, io);
                try testing.expectEqual(qwen4.engine_entry.Reason.length, c_rec_2sync.reason);
                try testing.expectEqual(@as(usize, 32), c_rec_2sync.len);
                try testing.expectEqualSlices(u32, c_mid_plain.toks[0..32], c_rec_2sync.toks[0..32]);

                qwen4.engine_entry.setDisableDf21SyncForTest(eh, false);
                qwen4.engine_entry.setClearRsPendingBeforeCommitForTest(eh, true);
                const c_bad_1sync = try runReq(eng, eh, 10, &.{
                    .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                    .max_tokens = 32,
                    .no_drafts = false,
                    .tool_gate = &tg_mid,
                    .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
                }, io);
                try testing.expectEqual(qwen4.engine_entry.Reason.failed, c_bad_1sync.reason);
                try testing.expectEqual(qwen4.engine_entry.Verdict.Code.failed, c_bad_1sync.verdict.code);
                try testing.expectEqualStrings("quickdraft InvalidState", c_bad_1sync.verdict.whySlice());

                const c_rec_1sync = try runReq(eng, eh, 11, &.{
                    .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                    .max_tokens = 32,
                    .no_drafts = false,
                    .tool_gate = &tg_mid,
                    .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
                }, io);
                try testing.expectEqual(qwen4.engine_entry.Reason.length, c_rec_1sync.reason);
                try testing.expectEqual(@as(usize, 32), c_rec_1sync.len);
                try testing.expectEqualSlices(u32, c_mid_plain.toks[0..32], c_rec_1sync.toks[0..32]);
            }
        }

        // Cached PLE (`ple_mode: "cached"`, `ple_cache_mb: 16`) on HINT4L: exercises automatic 2-sync
        // calibration AND 2-sync `.copy -> .draft` with `cached_ple_opt` + DFlash2 taps!
        if (is_hint4l) {
            _ = unsetenv("MLX_SERVE_QWEN4_ROUND_LADDER");
            const open_cached: qwen4.vtable.Open = .{
                .model_dir = qwen4.vtable.Str.of(model_dir),
                .model_type = qwen4.vtable.Str.of("qwen4_moe"),
                .config_json = qwen4.vtable.Str.of(cfg_json),
                .context = 512,
                .max_concurrent = 1,
                .memory_budget = 16 * 1024 * 1024 * 1024,
                .settings_json = .{},
                .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\",\"prefill_chunk\":256,\"ple_mode\":\"cached\",\"ple_cache_mb\":16,\"draft_model\":\"../df2\"}"),
                .host = &host,
            };
            var e_info: qwen4.engine_entry.Info = .{};
            var e_v: qwen4.engine_entry.Verdict = .{};
            const eh = eng.open.?(&open_cached, &e_info, &e_v) orelse {
                std.debug.print("[df2-copy] cached-PLE open failed: {s}\n", .{e_v.whySlice()});
                return error.TestUnexpectedResult;
            };
            defer eng.close.?(eh);
            try testing.expect(e_v.isOk());

            var tg_r0: qwen4.engine_entry.ToolGate = .{
                .opener = qwen4.vtable.Span(u32).of(&opener_17),
                .names = .{},
                .think_end = qwen4.engine_entry.no_token,
            };
            const c_pl = try runReq(eng, eh, 20, &.{
                .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                .max_tokens = 30,
                .no_drafts = true,
                .tool_gate = &tg_r0,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, io);
            const c_sp = try runReq(eng, eh, 21, &.{
                .prompt = qwen4.vtable.Span(u32).of(&p_copy),
                .max_tokens = 30,
                .no_drafts = false,
                .tool_gate = &tg_r0,
                .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
            }, io);
            try testing.expectEqual(qwen4.engine_entry.Reason.length, c_sp.reason);
            try testing.expectEqual(@as(usize, 30), c_sp.len);
            try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastDf21SyncRoundsForTest(eh));
            try testing.expect(qwen4.engine_entry.lastCopyRoundsForTest(eh) >= 1);
            try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastCopyTraceLinesForTest(eh));
            try testing.expectEqualSlices(u32, c_pl.toks[0..30], c_sp.toks[0..30]);
        }
    }

    try testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
    if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
        var after_ctx = try qs.Context.init(alloc);
        const rt_after = after_ctx.dev.runtimeCompileCount();
        after_ctx.deinit();
        try testing.expectEqual(rt_before, rt_after);
    }
}
