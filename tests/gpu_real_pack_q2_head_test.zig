// SPDX-License-Identifier: Apache-2.0
//! Issue #515 Point 3: measure Q2 Pass-1 Top-32 recall and BF16 Pass-2 rerank parity
//! against the served full BF16 LM head on a real pack (`QWEN4_REAL_PACK`).
//!
//! Environment variables (matching `gpu_real_pack_rounds_test.zig`; fails closed when unset):
//! - `QWEN4_REAL_PACK`: path to the model folder (e.g. `Qwen4-35B-A3B-HINT8-E4-P4`).
//! - `QWEN4_REAL_PROMPTS`: comma-separated token-id files (spaces, newlines, or commas).
//! - `QWEN4_REAL_TOKENS`: decode steps per slot (default `256`).
//! - `QWEN4_REAL_GROUP`: concurrent group size `B` in `16..32` (default `32`).
//! - `QWEN4_REAL_OPTIONS`: engine options JSON (default `{"route":"hint8","ple_mode":"resident"}`).
//!
//! Output holds positions, counts, rates, logit gaps, probability gaps, and ranks only —
//! never prompt text or token ids.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_quant = @import("turbonax_quant");

const metal_exec = qwen4.metal_executor;
const fc_dispatch = qwen4.fc_dispatch;
const forward_dataflow = qwen4.routes.forward_dataflow;
const linear_dispatch = qwen4.linear_dispatch;
const q2m = turbonax_nax_int8.q2_lm_head;
const alloc = std.testing.allocator;

const Setup = struct {
    arena: std.heap.ArenaAllocator,
    pack: []const u8,
    options: []const u8,
    prompts: [][]u32,
    n_tokens: u32,
    group_b: u32,

    fn env(name: [*:0]const u8) ?[]const u8 {
        const s = std.mem.trim(u8, std.mem.span(std.c.getenv(name) orelse return null), " \t\r\n");
        return if (s.len > 0) s else null;
    }

    fn read() !Setup {
        const pack = env("QWEN4_REAL_PACK") orelse {
            std.debug.print("[q2-head #515] QWEN4_REAL_PACK is not set\n", .{});
            return error.NoPack;
        };
        const files = env("QWEN4_REAL_PROMPTS") orelse {
            std.debug.print("[q2-head #515] QWEN4_REAL_PROMPTS is not set\n", .{});
            return error.NoPrompts;
        };
        var arena = std.heap.ArenaAllocator.init(alloc);
        errdefer arena.deinit();
        const a = arena.allocator();
        const n_tokens = try std.fmt.parseInt(u32, env("QWEN4_REAL_TOKENS") orelse "256", 10);
        if (n_tokens == 0) return error.TooFewTokens;
        const group_b = try std.fmt.parseInt(u32, env("QWEN4_REAL_GROUP") orelse "32", 10);
        if (group_b < 16 or group_b > 32) return error.InvalidGroupSize;

        var prompts: std.ArrayList([]u32) = .empty;
        var paths = std.mem.tokenizeScalar(u8, files, ',');
        while (paths.next()) |path| {
            const text = try qwen4.pack_fs.readOperatorFile(a, path, 16 * 1024 * 1024);
            var ids: std.ArrayList(u32) = .empty;
            var it = std.mem.tokenizeAny(u8, text, " \t\r\n,");
            while (it.next()) |tok_s| try ids.append(a, try std.fmt.parseInt(u32, tok_s, 10));
            if (ids.items.len == 0) return error.EmptyPrompt;
            try prompts.append(a, ids.items);
        }
        if (prompts.items.len == 0) return error.NoPrompts;
        return .{
            .arena = arena,
            .pack = pack,
            .options = env("QWEN4_REAL_OPTIONS") orelse "{\"route\":\"hint8\",\"ple_mode\":\"resident\"}",
            .prompts = prompts.items,
            .n_tokens = n_tokens,
            .group_b = group_b,
        };
    }

    fn deinit(self: *Setup) void {
        self.arena.deinit();
    }

    /// Assigns `group_b` distinct prompt slices. When fewer than `group_b` files are given,
    /// takes distinct prefixes/suffixes so each slot diverges onto its own continuation.
    fn assignSlotPrompts(self: *const Setup, a: std.mem.Allocator) ![][]const u32 {
        const out = try a.alloc([]const u32, self.group_b);
        for (0..self.group_b) |bi| {
            const src = self.prompts[bi % self.prompts.len];
            if (bi < self.prompts.len) {
                out[bi] = src;
            } else {
                const cycle = bi / self.prompts.len;
                const min_len: usize = @min(src.len, 64);
                const span = src.len - min_len;
                if (span == 0) {
                    out[bi] = src;
                } else {
                    const step = @max(span / self.group_b, 1);
                    const start = (cycle * 137 + bi * step) % span;
                    const want_len = @min(src.len - start, min_len + ((bi * 97 + cycle * 53) % (span + 1)));
                    out[bi] = src[start .. start + @max(want_len, min_len)];
                }
            }
        }
        return out;
    }

    fn maxPromptLen(slot_prompts: []const []const u32) usize {
        var longest: usize = 0;
        for (slot_prompts) |p| longest = @max(longest, p.len);
        return longest;
    }
};

fn runtimeCompileCount(dev: qs.Device) u64 {
    return if (@hasDecl(qs.Device, "runtimeCompileCount")) dev.runtimeCompileCount() else 0;
}

const FullRowStats = struct {
    best_tok: u32,
    best_val: f32,
    second_val: f32,
};

fn scanFullBf16Row(row: []const u16, suppress_mask: ?[]const bool) FullRowStats {
    var best_tok: usize = 0;
    var best_val: f32 = -std.math.inf(f32);
    var second_val: f32 = -std.math.inf(f32);
    for (row, 0..) |bits, i| {
        if (suppress_mask) |sm| {
            if (sm[i]) continue;
        }
        const v = qs.bf16ToF32(bits);
        if (v > best_val) {
            second_val = best_val;
            best_val = v;
            best_tok = i;
        } else if (v > second_val) {
            second_val = v;
        }
    }
    return .{
        .best_tok = @intCast(best_tok),
        .best_val = best_val,
        .second_val = second_val,
    };
}

const MissDetail = struct {
    logit_gap: f32,
    prob_gap: f32,
    full_rank: u32,
    full_margin: f32,
    in_pass1_pool: bool,
};

fn analyzeMiss(
    row: []const u16,
    suppress_mask: ?[]const bool,
    full: FullRowStats,
    q2_tok: u32,
    pass1_pool: []const i32,
) MissDetail {
    const q2_val = qs.bf16ToF32(row[q2_tok]);
    var z: f64 = 0.0;
    var better_count: u32 = 0;
    const q2_usize: usize = q2_tok;
    for (row, 0..) |bits, i| {
        if (suppress_mask) |sm| {
            if (sm[i]) continue;
        }
        const v = qs.bf16ToF32(bits);
        if (v > q2_val or (v == q2_val and i < q2_usize)) better_count += 1;
        z += @exp(@as(f64, v) - @as(f64, full.best_val));
    }
    const p_best: f64 = 1.0 / z;
    const p_q2: f64 = @exp(@as(f64, q2_val) - @as(f64, full.best_val)) / z;
    var in_pool = false;
    const want_i32: i32 = @intCast(full.best_tok);
    for (pass1_pool) |cid| {
        if (cid == want_i32) {
            in_pool = true;
            break;
        }
    }
    return .{
        .logit_gap = full.best_val - q2_val,
        .prob_gap = @floatCast(p_best - p_q2),
        .full_rank = better_count + 1,
        .full_margin = full.best_val - full.second_val,
        .in_pass1_pool = in_pool,
    };
}

const RecallStats = struct {
    label: []const u8,
    rows: u64 = 0,
    in_top32: u64 = 0,
    pass2_bf16_mismatch: u64 = 0,
    miss_total: u64 = 0,
    miss_block_top4: u64 = 0,
    miss_global_top32: u64 = 0,
    gap_eq0: u64 = 0,
    gap_lt_005: u64 = 0,
    gap_lt_025: u64 = 0,
    gap_lt_100: u64 = 0,
    gap_ge_100: u64 = 0,
    rank_2: u64 = 0,
    rank_3: u64 = 0,
    rank_le5: u64 = 0,
    rank_gt5: u64 = 0,
    prob_gap_sum: f64 = 0.0,
    prob_gap_max: f32 = 0.0,
    margin_sum: f64 = 0.0,
    gaps: std.ArrayList(f32) = .empty,

    fn deinit(self: *RecallStats, a: std.mem.Allocator) void {
        self.gaps.deinit(a);
    }

    fn recordHit(self: *RecallStats, top1_matches: bool) void {
        self.rows += 1;
        self.in_top32 += 1;
        if (!top1_matches) self.pass2_bf16_mismatch += 1;
    }

    fn recordMiss(self: *RecallStats, a: std.mem.Allocator, d: MissDetail) !void {
        self.rows += 1;
        self.miss_total += 1;
        if (d.in_pass1_pool) self.miss_global_top32 += 1 else self.miss_block_top4 += 1;
        if (d.logit_gap <= 0.0) {
            self.gap_eq0 += 1;
        } else if (d.logit_gap < 0.05) {
            self.gap_lt_005 += 1;
        } else if (d.logit_gap < 0.25) {
            self.gap_lt_025 += 1;
        } else if (d.logit_gap < 1.0) {
            self.gap_lt_100 += 1;
        } else {
            self.gap_ge_100 += 1;
        }
        if (d.full_rank == 2) {
            self.rank_2 += 1;
        } else if (d.full_rank == 3) {
            self.rank_3 += 1;
        } else if (d.full_rank <= 5) {
            self.rank_le5 += 1;
        } else {
            self.rank_gt5 += 1;
        }
        self.prob_gap_sum += d.prob_gap;
        self.prob_gap_max = @max(self.prob_gap_max, d.prob_gap);
        self.margin_sum += d.full_margin;
        try self.gaps.append(a, d.logit_gap);
    }

    fn printReport(self: *RecallStats) void {
        const rows_f: f64 = @floatFromInt(@max(self.rows, 1));
        const recall_pct = 100.0 * @as(f64, @floatFromInt(self.in_top32)) / rows_f;
        const miss_pct = 100.0 * @as(f64, @floatFromInt(self.miss_total)) / rows_f;
        std.debug.print(
            "[q2-head #515] {s}: rows={d} in_top32={d} ({d:.4}%) miss_top32={d} ({d:.4}%) [block_top4_miss={d}, global_top32_miss={d}] bf16_pass2_mismatch_in_top32={d}\n",
            .{ self.label, self.rows, self.in_top32, recall_pct, self.miss_total, miss_pct, self.miss_block_top4, self.miss_global_top32, self.pass2_bf16_mismatch },
        );
        if (self.gaps.items.len > 0) {
            std.mem.sort(f32, self.gaps.items, {}, comptime std.sort.asc(f32));
            const n = self.gaps.items.len;
            const g_min = self.gaps.items[0];
            const g_p50 = self.gaps.items[n / 2];
            const g_p90 = self.gaps.items[(n * 9) / 10];
            const g_max = self.gaps.items[n - 1];
            const mf: f64 = @floatFromInt(n);
            std.debug.print(
                "[q2-head #515] {s} misses: logit_gap min={d:.4} p50={d:.4} p90={d:.4} max={d:.4} (eq0={d} <0.05={d} <0.25={d} <1.0={d} >=1.0={d}) | prob_gap mean={d:.4} max={d:.4} | full_rank #2={d} #3={d} #4-5={d} >#5={d} | mean_full_margin={d:.4}\n",
                .{
                    self.label,             g_min,                g_p50,           g_p90,           g_max,
                    self.gap_eq0,           self.gap_lt_005,      self.gap_lt_025, self.gap_lt_100, self.gap_ge_100,
                    self.prob_gap_sum / mf, self.prob_gap_max,    self.rank_2,     self.rank_3,     self.rank_le5,
                    self.rank_gt5,          self.margin_sum / mf,
                },
            );
        }
    }
};

fn encodeRerankForLmHead(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    lm_head: qwen4.model_weights.LinearTensor,
    m_rows: u32,
    k_dim: u32,
    vocab: u32,
    num_tgs: u32,
    topk: u32,
    need_lse: bool,
    x_rot: qs.Tensor,
    out_v: qs.Tensor,
    out_i: qs.Tensor,
    out_max: ?qs.Tensor,
    out_sum: ?qs.Tensor,
    top_ids: qs.Tensor,
    top_lps: ?qs.Tensor,
) !void {
    switch (lm_head) {
        .hint8 => |h8| {
            const spec: q2m.Q2RerankBlkSpec = .{
                .m_rows = m_rows,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs,
                .topk = topk,
                .need_lse = need_lse,
            };
            if (need_lse) {
                try fc_dispatch.encodeQ2RerankBlkLse(dev, pcache, enc, spec, x_rot, h8.w_q, h8.w_s, out_v, out_i, out_max.?, out_sum.?, top_ids, top_lps.?);
            } else {
                const bundle = try q2m.q2RerankBlkBundleFor(false, x_rot.dtype);
                const pso = try pcache.raw.getOrCompileBundle(dev, bundle);
                try q2m.encodeQ2RerankBlkWithPso(enc, pso, spec, x_rot, h8.w_q, h8.w_s, out_v, out_i, null, null, top_ids, null);
            }
        },
        .hint_v2 => |hv2| {
            const pfmt = linear_dispatch.hintTrunkFormat(hv2.format) orelse return error.UnsupportedLinearLayout;
            const spec: q2m.Q2RerankBlkHintV2Spec = .{
                .format = pfmt,
                .m_rows = m_rows,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs,
                .topk = topk,
                .need_lse = need_lse,
            };
            if (need_lse) {
                try fc_dispatch.encodeQ2RerankBlkHintV2Lse(dev, pcache, enc, spec, x_rot, hv2.w_q, hv2.w_m, hv2.w_s, out_v, out_i, out_max.?, out_sum.?, top_ids, top_lps.?);
            } else {
                const bundle = try q2m.q2RerankBlkHintV2BundleFor(pfmt, false, x_rot.dtype);
                const pso = try pcache.raw.getOrCompileBundle(dev, bundle);
                try q2m.encodeQ2RerankBlkHintV2WithPso(enc, pso, spec, x_rot, hv2.w_q, hv2.w_m, hv2.w_s, out_v, out_i, null, null, top_ids, null);
            }
        },
        else => return error.UnsupportedLinearLayout,
    }
}

fn prefillSlotToFirstToken(
    exec: *metal_exec.MetalExecutor,
    slot: u32,
    prompt: []const u32,
    ple_ngram: ?*const qwen4.ple_hash.NgramHash,
    suppress_mask: ?[]const bool,
    tel: *qwen4.call_telemetry.CallTelemetry,
) !u32 {
    const chunk: usize = @max(exec.prefill_chunk, 1);
    var pos: usize = 0;
    while (pos < prompt.len) {
        const end = @min(pos + chunk, prompt.len);
        const is_last = end == prompt.len;
        _ = try exec.runForwardStep(slot, prompt[pos..end], .prefill, is_last, ple_ngram, tel);
        pos = end;
    }
    const vocab: usize = @intCast(exec.cfg.vocab_size);
    const raw_ptr = exec.logitsRowPtr(slot, 0) orelse return error.MissingLogits;
    const row_f32: [*]const f32 = @ptrCast(@alignCast(raw_ptr));
    var best_tok: usize = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (0..vocab) |i| {
        if (suppress_mask) |sm| {
            if (sm[i]) continue;
        }
        const v = row_f32[i];
        if (v > best_val) {
            best_val = v;
            best_tok = i;
        }
    }
    return @intCast(best_tok);
}

fn openRealPackExecutor(
    a: std.mem.Allocator,
    setup: *const Setup,
    context_window: u32,
    group_q2_head: bool,
    eng_out: *qwen4.engine.Engine,
) !metal_exec.MetalExecutor {
    var diag: qwen4.pack_config.PackConfigDiag = .{};
    eng_out.* = try qwen4.engine.Engine.openFromDirWithDiag(a, .{
        .model_dir = setup.pack,
        .options_json = setup.options,
        .context_window = context_window,
        .max_concurrent = setup.group_b,
        .backend = .metal,
    }, &diag);
    errdefer eng_out.close();

    var grp_opts = eng_out.group_options;
    grp_opts.rows = 128;
    grp_opts.dense = .int8;
    grp_opts.hc = true;
    grp_opts.experts = .regdirect;
    grp_opts.q2_head = group_q2_head;

    const ple_mut: ?*qwen4.ple_hash.NgramHash = if (eng_out.ple_ngram) |*p| p else null;
    var refusal: qwen4.model_weights.Refusal = .{};
    var exec = try metal_exec.MetalExecutor.initWithGroupOptions(
        alloc,
        setup.pack,
        eng_out.cfg,
        eng_out.active_route,
        eng_out.ple_mode,
        eng_out.ple_cache_mb,
        eng_out.context_window,
        eng_out.prefill_chunk_requested,
        eng_out.prefill_router,
        false,
        setup.group_b,
        0,
        ple_mut,
        eng_out.suppress_mask,
        null,
        null,
        grp_opts,
        &refusal,
    );
    exec.step_log_count = 1000;
    try exec.materializeExtraBlocksSync();
    return exec;
}

test "real pack (#515): Q2 Pass-1 Top-32 recall and BF16 Pass-2 parity against full BF16 LM head" {
    var s = try Setup.read();
    defer s.deinit();
    const a = s.arena.allocator();
    const slot_prompts = try s.assignSlotPrompts(a);
    const context_window: u32 = @intCast(Setup.maxPromptLen(slot_prompts) + s.n_tokens + 64);

    var eng: qwen4.engine.Engine = undefined;
    var exec = try openRealPackExecutor(a, &s, context_window, false, &eng);
    defer {
        exec.deinit();
        eng.close();
    }
    const q2 = exec.weights.lm_head_q2 orelse return error.MissingLmHeadQ2;
    const vocab: u32 = q2.vocab;
    const k_dim: u32 = q2.k_dim;
    const vocab_us: usize = @intCast(vocab);
    const k_us: usize = @intCast(k_dim);
    const group_b: u32 = s.group_b;
    const b_us: usize = @intCast(group_b);
    const ple_ptr: ?*const qwen4.ple_hash.NgramHash = if (eng.ple_ngram) |*p| p else null;

    var slots: [32]u32 = undefined;
    var toks: [32]u32 = undefined;
    const rows_one: [32]u32 = @splat(1);
    var tel: qwen4.call_telemetry.CallTelemetry = .{};
    for (0..b_us) |bi| {
        slots[bi] = @intCast(bi);
        toks[bi] = try prefillSlotToFirstToken(&exec, slots[bi], slot_prompts[bi], ple_ptr, eng.suppress_mask, &tel);
    }

    // Separate test arena for running Q2 Pass-1 (`BN=128` wide_nax and `BN=64` wide_nax_m128_bn64)
    // and Pass-2 reranks (`BF16 k=32`, `FP16 k=32` control, `BF16 k=16` control) on the exact
    // same `sc.mixed` vectors that fed the served full BF16 LM head.
    const max_m_eval: u32 = 128;
    const nt_bn128: u32 = q2m.numTgsForPass1Kernel(.wide_nax, vocab);
    const nt_bn64: u32 = q2m.numTgsForPass1Kernel(.wide_nax_m128_bn64, vocab);
    const max_nt: u32 = @max(nt_bn128, nt_bn64);
    var probe_arena = try exec.ctx.createArena(64 * 1024 * 1024);
    defer probe_arena.deinit();

    const x_eval = try probe_arena.allocTensor(&.{ @intCast(max_m_eval), @intCast(k_dim) }, .bfloat16);
    const x_rot_f16 = try probe_arena.allocTensor(&.{ @intCast(max_m_eval), @intCast(k_dim) }, .float16);
    const x_rot_bf16 = try probe_arena.allocTensor(&.{ @intCast(max_m_eval), @intCast(k_dim) }, .bfloat16);
    const out_v = try probe_arena.allocTensor(&.{ @intCast(max_m_eval), @intCast(max_nt), 4 }, .float32);
    const out_i = try probe_arena.allocTensor(&.{ @intCast(max_m_eval), @intCast(max_nt), 4 }, .int32);
    const out_v_nolse = try probe_arena.allocTensor(&.{ @intCast(group_b), @intCast(nt_bn128), 4 }, .float32);
    const out_i_nolse = try probe_arena.allocTensor(&.{ @intCast(group_b), @intCast(nt_bn128), 4 }, .int32);
    const out_max = try probe_arena.allocTensor(&.{ @intCast(max_m_eval), @intCast(max_nt) }, .float32);
    const out_sum = try probe_arena.allocTensor(&.{ @intCast(max_m_eval), @intCast(max_nt) }, .float32);
    const cand32_ids = try probe_arena.allocTensor(&.{ @intCast(max_m_eval), 32 }, .int32);
    const cand32_lps = try probe_arena.allocTensor(&.{ @intCast(max_m_eval), 32 }, .float32);
    const fp16_ids = try probe_arena.allocTensor(&.{@intCast(max_m_eval)}, .int32);
    const fp16_lps = try probe_arena.allocTensor(&.{@intCast(max_m_eval)}, .float32);
    const k16_ids = try probe_arena.allocTensor(&.{@intCast(max_m_eval)}, .int32);

    const pso_bn128 = try exec.ctx.pipelines.getOrCompileBundle(exec.ctx.dev, q2m.q2Pass1BundleFor(.wide_nax, true));
    const pso_bn128_nolse = try exec.ctx.pipelines.getOrCompileBundle(exec.ctx.dev, q2m.q2Pass1BundleFor(.wide_nax, false));
    const pso_bn64 = try exec.ctx.pipelines.getOrCompileBundle(exec.ctx.dev, q2m.q2Pass1BundleFor(.wide_nax_m128_bn64, true));
    const pcache = fc_dispatch.FcCache.runtimeOnly(&exec.ctx.pipelines);

    var stats_bn128: RecallStats = .{ .label = "BN=128 wide_nax (M=16..64)" };
    defer stats_bn128.deinit(a);
    var stats_bn64: RecallStats = .{ .label = "BN=64 wide_nax_m128_bn64 (M=65..128)" };
    defer stats_bn64.deinit(a);
    var fp16_drift_flips: u64 = 0;
    var k16_extra_misses: u64 = 0;

    // Accumulate 128-row batches (`x_acc`, full logits, and full argmax) for `wide_nax_m128_bn64`.
    // Capacity `128 + 32` lets the per-step `for (0..b_us)` loop finish reading `c32_s`/`oi_s`
    // before `cb128` reuses `x_eval`/`out_i`/`cand32_ids` (even when `128 % group_b != 0`).
    const acc_cap: usize = @as(usize, max_m_eval) + 32;
    const acc_x = try a.alloc(u16, acc_cap * k_us);
    const acc_logits = try a.alloc(u16, acc_cap * vocab_us);
    var acc_full: [max_m_eval + 32]FullRowStats = undefined;
    var acc_len: usize = 0;

    for (0..s.n_tokens) |_| {
        try exec.submitGroupGreedy(slots[0..b_us], toks[0..b_us], rows_one[0..b_us], ple_ptr, &tel);
        const out = try exec.finishBatchedDecodeGreedy(&tel);
        try std.testing.expectEqual(b_us, out.count);
        try std.testing.expect(!exec.last_group_q2_head_used);

        const full_logits_all = exec.last_bf16_logits_for_test orelse return error.MissingBf16Logits;
        const mixed_all = exec.last_mixed_bf16_for_test orelse return error.MissingMixedHidden;

        // Copy step hidden states into `x_eval[0..B]` and run `wide_nax` (`BN=128`) + Pass-2 variants.
        @memcpy(x_eval.hostSlice(u16).?[0 .. b_us * k_us], mixed_all[0 .. b_us * k_us]);
        const b_i32: i32 = @intCast(group_b);
        const x_b = try forward_dataflow.viewAs(x_eval, &.{ b_i32, @intCast(k_dim) }, .bfloat16);
        const xr_f16_b = try forward_dataflow.viewAs(x_rot_f16, &.{ b_i32, @intCast(k_dim) }, .float16);
        const xr_bf16_b = try forward_dataflow.viewAs(x_rot_bf16, &.{ b_i32, @intCast(k_dim) }, .bfloat16);
        const ov_b = try forward_dataflow.viewAs(out_v, &.{ b_i32, @intCast(nt_bn128), 4 }, .float32);
        const oi_b = try forward_dataflow.viewAs(out_i, &.{ b_i32, @intCast(nt_bn128), 4 }, .int32);
        const om_b = try forward_dataflow.viewAs(out_max, &.{ b_i32, @intCast(nt_bn128) }, .float32);
        const os_b = try forward_dataflow.viewAs(out_sum, &.{ b_i32, @intCast(nt_bn128) }, .float32);
        const c32_i_b = try forward_dataflow.viewAs(cand32_ids, &.{ b_i32, 32 }, .int32);
        const c32_l_b = try forward_dataflow.viewAs(cand32_lps, &.{ b_i32, 32 }, .float32);
        const f16_i_b = try forward_dataflow.viewAs(fp16_ids, &.{b_i32}, .int32);
        const f16_l_b = try forward_dataflow.viewAs(fp16_lps, &.{b_i32}, .float32);
        const k16_i_b = try forward_dataflow.viewAs(k16_ids, &.{b_i32}, .int32);

        {
            var cb = try exec.ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            _ = try turbonax_quant.encodeHint8Rot(exec.ctx.dev, &exec.ctx.pipelines, &enc, .{ .x = x_b, .x_rot = xr_f16_b });
            _ = try turbonax_quant.encodeHint8Rot(exec.ctx.dev, &exec.ctx.pipelines, &enc, .{ .x = x_b, .x_rot = xr_bf16_b });
            enc.memoryBarrierBuffers();
            try q2m.encodeQ2Pass1WithPso(&enc, pso_bn128, .{
                .m_rows = group_b,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .has_mask = q2.has_suppress_mask,
                .need_lse = true,
            }, xr_f16_b, q2.wq_q2, q2.ws_q2, q2.wb_q2, q2.suppress_mask, ov_b, oi_b, om_b, os_b);
            enc.memoryBarrierBuffers();
            try encodeRerankForLmHead(exec.ctx.dev, pcache, &enc, exec.weights.lm_head, group_b, k_dim, vocab, nt_bn128, 32, true, xr_bf16_b, ov_b, oi_b, om_b, os_b, c32_i_b, c32_l_b);
            try encodeRerankForLmHead(exec.ctx.dev, pcache, &enc, exec.weights.lm_head, group_b, k_dim, vocab, nt_bn128, 1, true, xr_f16_b, ov_b, oi_b, om_b, os_b, f16_i_b, f16_l_b);
            enc.memoryBarrierBuffers();
            try q2m.encodeQ2Pass1WithPso(&enc, pso_bn128_nolse, .{
                .m_rows = group_b,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .has_mask = q2.has_suppress_mask,
                .need_lse = false,
            }, xr_f16_b, q2.wq_q2, q2.ws_q2, q2.wb_q2, q2.suppress_mask, out_v_nolse, out_i_nolse, null, null);
            enc.memoryBarrierBuffers();
            try encodeRerankForLmHead(exec.ctx.dev, pcache, &enc, exec.weights.lm_head, group_b, k_dim, vocab, nt_bn128, 1, false, xr_bf16_b, out_v_nolse, out_i_nolse, null, null, k16_i_b, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const c32_s = cand32_ids.hostSlice(i32).?;
        const f16_s = fp16_ids.hostSlice(i32).?;
        const k16_s = k16_ids.hostSlice(i32).?;
        const oi_s = out_i.hostSlice(i32).?;
        const pool_stride_bn128: usize = @as(usize, nt_bn128) * 4;

        for (0..b_us) |r| {
            try std.testing.expect(out.row_finite[r]);
            const row_logits = full_logits_all[r * vocab_us .. (r + 1) * vocab_us];
            const full = scanFullBf16Row(row_logits, eng.suppress_mask);
            try std.testing.expectEqual(full.best_tok, out.out_tokens[r]);
            toks[r] = out.out_tokens[r];

            const cands = c32_s[r * 32 .. (r + 1) * 32];
            const want_i32: i32 = @intCast(full.best_tok);
            var in_top32 = false;
            for (cands) |cid| {
                if (cid == want_i32) {
                    in_top32 = true;
                    break;
                }
            }
            if (in_top32) {
                stats_bn128.recordHit(cands[0] == want_i32);
                if (f16_s[r] != want_i32) fp16_drift_flips += 1;
                if (k16_s[r] != want_i32) k16_extra_misses += 1;
            } else {
                const q2_tok: u32 = @intCast(cands[0]);
                const detail = analyzeMiss(row_logits, eng.suppress_mask, full, q2_tok, oi_s[r * pool_stride_bn128 .. (r + 1) * pool_stride_bn128]);
                try stats_bn128.recordMiss(a, detail);
            }

            // Accumulate into 128-row buffer for `wide_nax_m128_bn64` (`BN=64`); flushed after
            // this loop so `cb128` never overwrites `cand32_ids`/`out_i` mid-step.
            @memcpy(acc_x[acc_len * k_us .. (acc_len + 1) * k_us], mixed_all[r * k_us .. (r + 1) * k_us]);
            @memcpy(acc_logits[acc_len * vocab_us .. (acc_len + 1) * vocab_us], row_logits);
            acc_full[acc_len] = full;
            acc_len += 1;
        }

        while (acc_len >= max_m_eval) {
            const eval_us: usize = @intCast(max_m_eval);
            @memcpy(x_eval.hostSlice(u16).?[0 .. eval_us * k_us], acc_x[0 .. eval_us * k_us]);
            const m128_i32: i32 = @intCast(max_m_eval);
            const ov_128 = try forward_dataflow.viewAs(out_v, &.{ m128_i32, @intCast(nt_bn64), 4 }, .float32);
            const oi_128 = try forward_dataflow.viewAs(out_i, &.{ m128_i32, @intCast(nt_bn64), 4 }, .int32);
            const om_128 = try forward_dataflow.viewAs(out_max, &.{ m128_i32, @intCast(nt_bn64) }, .float32);
            const os_128 = try forward_dataflow.viewAs(out_sum, &.{ m128_i32, @intCast(nt_bn64) }, .float32);
            var cb128 = try exec.ctx.beginCommandBuffer(false);
            var enc128 = try cb128.beginComputeConcurrent();
            _ = try turbonax_quant.encodeHint8Rot(exec.ctx.dev, &exec.ctx.pipelines, &enc128, .{ .x = x_eval, .x_rot = x_rot_f16 });
            _ = try turbonax_quant.encodeHint8Rot(exec.ctx.dev, &exec.ctx.pipelines, &enc128, .{ .x = x_eval, .x_rot = x_rot_bf16 });
            enc128.memoryBarrierBuffers();
            try q2m.encodeQ2Pass1WithPso(&enc128, pso_bn64, .{
                .m_rows = max_m_eval,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .has_mask = q2.has_suppress_mask,
                .need_lse = true,
            }, x_rot_f16, q2.wq_q2, q2.ws_q2, q2.wb_q2, q2.suppress_mask, ov_128, oi_128, om_128, os_128);
            enc128.memoryBarrierBuffers();
            try encodeRerankForLmHead(exec.ctx.dev, pcache, &enc128, exec.weights.lm_head, max_m_eval, k_dim, vocab, nt_bn64, 32, true, x_rot_bf16, ov_128, oi_128, om_128, os_128, cand32_ids, cand32_lps);
            enc128.end();
            _ = try cb128.commitAndWait();

            const c128_s = cand32_ids.hostSlice(i32).?;
            const oi128_s = out_i.hostSlice(i32).?;
            const pool_stride_bn64: usize = @as(usize, nt_bn64) * 4;
            for (0..max_m_eval) |rr| {
                const cands128 = c128_s[rr * 32 .. (rr + 1) * 32];
                const want128: i32 = @intCast(acc_full[rr].best_tok);
                var hit128 = false;
                for (cands128) |cid| {
                    if (cid == want128) {
                        hit128 = true;
                        break;
                    }
                }
                if (hit128) {
                    stats_bn64.recordHit(cands128[0] == want128);
                } else {
                    const q2_tok128: u32 = @intCast(cands128[0]);
                    const row_l = acc_logits[rr * vocab_us .. (rr + 1) * vocab_us];
                    const detail128 = analyzeMiss(row_l, eng.suppress_mask, acc_full[rr], q2_tok128, oi128_s[rr * pool_stride_bn64 .. (rr + 1) * pool_stride_bn64]);
                    try stats_bn64.recordMiss(a, detail128);
                }
            }
            const rem = acc_len - eval_us;
            if (rem > 0) {
                std.mem.copyForwards(u16, acc_x[0 .. rem * k_us], acc_x[eval_us * k_us .. acc_len * k_us]);
                std.mem.copyForwards(u16, acc_logits[0 .. rem * vocab_us], acc_logits[eval_us * vocab_us .. acc_len * vocab_us]);
                std.mem.copyForwards(FullRowStats, acc_full[0..rem], acc_full[eval_us..acc_len]);
            }
            acc_len = rem;
        }
    }

    stats_bn128.printReport();
    stats_bn64.printReport();
    const hit_f: f64 = @floatFromInt(@max(stats_bn128.in_top32, 1));
    std.debug.print(
        "[q2-head #515] controls (on {d} in_top32 rows): old_fp16_pass2_drift_flips={d} ({d:.4}%) | k16_extra_misses={d} ({d:.4}%)\n",
        .{
            stats_bn128.in_top32,
            fp16_drift_flips,
            100.0 * @as(f64, @floatFromInt(fp16_drift_flips)) / hit_f,
            k16_extra_misses,
            100.0 * @as(f64, @floatFromInt(k16_extra_misses)) / hit_f,
        },
    );

    // Hard invariant: whenever Pass-1 includes the full head's best token among the 32 candidates,
    // BF16 Pass-2 rerank MUST select it with 0 disagreements (0-ULP exact on real 248K weights).
    try std.testing.expectEqual(@as(u64, 0), stats_bn128.pass2_bf16_mismatch);
    try std.testing.expectEqual(@as(u64, 0), stats_bn64.pass2_bf16_mismatch);
}

test "real pack (#515): group greedy answers with GROUP_Q2_HEAD=1 vs full BF16 LM head" {
    var s = try Setup.read();
    defer s.deinit();
    const a = s.arena.allocator();
    const slot_prompts = try s.assignSlotPrompts(a);
    const context_window: u32 = @intCast(Setup.maxPromptLen(slot_prompts) + s.n_tokens + 64);
    const b_us: usize = @intCast(s.group_b);
    const n_toks: usize = @intCast(s.n_tokens);

    const ref_seq = try a.alloc(u32, b_us * n_toks);
    const q2_seq = try a.alloc(u32, b_us * n_toks);

    var slots: [32]u32 = undefined;
    var toks: [32]u32 = undefined;
    const rows_one: [32]u32 = @splat(1);
    for (0..b_us) |bi| slots[bi] = @intCast(bi);

    // Arm A: GROUP_Q2_HEAD=0 (full BF16 LM head, wide switches ON).
    {
        var eng: qwen4.engine.Engine = undefined;
        var exec = try openRealPackExecutor(a, &s, context_window, false, &eng);
        defer {
            exec.deinit();
            eng.close();
        }
        const ple_ptr: ?*const qwen4.ple_hash.NgramHash = if (eng.ple_ngram) |*p| p else null;
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        for (0..b_us) |bi| {
            toks[bi] = try prefillSlotToFirstToken(&exec, slots[bi], slot_prompts[bi], ple_ptr, eng.suppress_mask, &tel);
        }
        for (0..n_toks) |t| {
            try exec.submitGroupGreedy(slots[0..b_us], toks[0..b_us], rows_one[0..b_us], ple_ptr, &tel);
            const out = try exec.finishBatchedDecodeGreedy(&tel);
            try std.testing.expect(!exec.last_group_q2_head_used);
            for (0..b_us) |bi| {
                try std.testing.expect(out.row_finite[bi]);
                ref_seq[bi * n_toks + t] = out.out_tokens[bi];
                toks[bi] = out.out_tokens[bi];
            }
        }
    }

    // Arm B: GROUP_Q2_HEAD=1 (BF16 Q2 head, wide switches ON) + late_fc=0 / rt_jit=0 check.
    {
        var eng: qwen4.engine.Engine = undefined;
        var exec = try openRealPackExecutor(a, &s, context_window, true, &eng);
        defer {
            exec.deinit();
            eng.close();
        }
        const ple_ptr: ?*const qwen4.ple_hash.NgramHash = if (eng.ple_ngram) |*p| p else null;
        var tel: qwen4.call_telemetry.CallTelemetry = .{};
        for (0..b_us) |bi| {
            toks[bi] = try prefillSlotToFirstToken(&exec, slots[bi], slot_prompts[bi], ple_ptr, eng.suppress_mask, &tel);
        }
        const late0 = fc_dispatch.lateFcSpecializations();
        const rt0 = runtimeCompileCount(exec.ctx.dev);
        for (0..n_toks) |t| {
            try exec.submitGroupGreedy(slots[0..b_us], toks[0..b_us], rows_one[0..b_us], ple_ptr, &tel);
            const out = try exec.finishBatchedDecodeGreedy(&tel);
            try std.testing.expect(exec.last_group_q2_head_used);
            for (0..b_us) |bi| {
                try std.testing.expect(out.row_finite[bi]);
                q2_seq[bi * n_toks + t] = out.out_tokens[bi];
                toks[bi] = out.out_tokens[bi];
            }
        }
        const late1 = fc_dispatch.lateFcSpecializations();
        const rt1 = runtimeCompileCount(exec.ctx.dev);
        try std.testing.expectEqual(late0, late1);
        if (qwen4.metal_executor.served_aot.enabled) try std.testing.expectEqual(rt0, rt1);
    }

    var same: usize = 0;
    var diff: usize = 0;
    for (0..b_us) |bi| {
        const r_sl = ref_seq[bi * n_toks .. (bi + 1) * n_toks];
        const q_sl = q2_seq[bi * n_toks .. (bi + 1) * n_toks];
        if (std.mem.indexOfDiff(u32, r_sl, q_sl)) |at| {
            diff += 1;
            std.debug.print("[q2-head #515] group e2e: slot {d} (prompt_len={d}) DIFFERENT from step {d}/{d}\n", .{ bi, slot_prompts[bi].len, at, n_toks });
        } else {
            same += 1;
        }
    }
    std.debug.print("[q2-head #515] group e2e summary: B={d} tokens_per_slot={d} total_tokens={d} same={d}/{d} diff={d}/{d} (late_fc=0, rt_jit=0)\n", .{
        b_us, n_toks, b_us * n_toks, same, b_us, diff, b_us,
    });
}
