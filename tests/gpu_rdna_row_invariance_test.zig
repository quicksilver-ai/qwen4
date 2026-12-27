// SPDX-License-Identifier: Apache-2.0
//! Live AMD RDNA row-invariance & verify-vs-plain diagnostic GPU tests (`quicksilver-ai/qwen4#204`).
//!
//! Compares plain `M=1` `decodeStep` against `M=2..8` `verifyLinearChain` on real RDNA hardware
//! (`gfx1151` / `gfx1201`) with `rt_jit == 0`:
//!   1. Post-prefill bit-equality with `df_tap_enabled = false` vs `true`.
//!   2. Layer-by-layer bisection (`L = 1, 2, 3, 4, 8, 16, 40`) comparing row 0 of `scratch_hc_off`
//!      and `logitsRow(0)` between `decodeStep(B=1)` and `verifyLinearChain(B=8)` to pinpoint the
//!      first layer and magnitude of divergence.
//!   3. Full 40-layer step-by-step comparison (`decodeStep(B=1)` vs `verifyLinearChain(B=8)` +
//!      `commitSpeculativeRound`) reporting `top1 - top2` logit gap vs `max_abs` logit diff,
//!      `d_top1`, `d_top2`, `max_ulp`, and first differing token across both bitonic (`P=2560`) and
//!      radix (`P=5120`) QSA regimes.
//!
//! Build: `zig build gpu-rdna-row-invariance-compile -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast -Dprecompile-metal=false`
//! Run on AMD GPU:
//!   `QWEN4_RDNA_MODEL_DIR=/path/to/model QWEN4_RDNA_DRAFT_DIR=/path/to/dflash2 ./qwen4-gpu-rdna-row-invariance-test`

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");

const engine_mod = qwen4.engine;
const gpu_device = qwen4.gpu_device;
const pack_config = qwen4.pack_config;
const rdna_contracts = qwen4.rdna_contracts;
const rdna_exec = qwen4.rdna_executor;
const rdna_hsaco_abi = qwen4.rdna_hsaco_abi;

fn f32ToF16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const sign: u32 = (bits >> 16) & 0x8000;
    const exp: i32 = @as(i32, @intCast((bits >> 23) & 0xff)) - 127 + 15;
    const mant: u32 = (bits >> 13) & 0x3ff;
    if (exp <= 0) return @intCast(sign);
    if (exp >= 31) return @intCast(sign | 0x7c00);
    return @intCast(sign | (@as(u32, @intCast(exp)) << 10) | mant);
}

fn verifyQ8B8ExactKernelShapes(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    p_b1: qs.Pipeline,
    p_ex: qs.Pipeline,
) !void {
    const Shape = struct { label: []const u8, m: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .label = "hc_up_k256", .m = 256, .k = 256 },
        .{ .label = "shexp_dn", .m = 2048, .k = 512 },
        .{ .label = "gdn_ba", .m = 64, .k = 2048 },
        .{ .label = "shexp_gu", .m = 512, .k = 2048 },
        .{ .label = "gdn_in", .m = 12288, .k = 2048 },
        .{ .label = "qsa_in_q", .m = 8192, .k = 2048 },
        .{ .label = "out_proj", .m = 2048, .k = 4096 },
        .{ .label = "hc_dn", .m = 260, .k = 8192 },
        .{ .label = "lm_head", .m = 248320, .k = 2048 },
    };

    std.debug.print("\n[204-K] Kernel-level 0-ULP k_gemv_q8_b8_exact vs B=1 k_gemv_q8 across all 9 Qwen4 shapes:\n", .{});
    for (shapes) |sh| {
        const b: u32 = 8;
        const nb: u32 = sh.k / 32;
        const w_rb: usize = @as(usize, nb) * 34;
        const x_rb: usize = @as(usize, nb) * 40;
        const x_stride: u32 = @intCast(x_rb + 120);
        const y_stride_elems: u32 = sh.m + 17;
        const y_stride: u32 = y_stride_elems * 4;

        const w_bytes: usize = @as(usize, sh.m) * w_rb;
        const x_bytes: usize = @as(usize, b) * x_stride;
        const y_bytes: usize = @as(usize, b) * y_stride;

        const w_host = try alloc.alloc(u8, w_bytes);
        defer alloc.free(w_host);
        const x_host = try alloc.alloc(u8, x_bytes);
        defer alloc.free(x_host);
        const y_b1 = try alloc.alloc(f32, @as(usize, b) * y_stride_elems);
        defer alloc.free(y_b1);
        const y_ex = try alloc.alloc(f32, @as(usize, b) * y_stride_elems);
        defer alloc.free(y_ex);

        var prng = std.Random.DefaultPrng.init(0xdeadbeef12345678 ^ (@as(u64, sh.m) << 16) ^ sh.k);
        const rng = prng.random();
        for (0..sh.m) |r| {
            for (0..nb) |bi| {
                const blk = w_host[r * w_rb + bi * 34 ..][0..34];
                const sc: f32 = (rng.float(f32) - 0.5) * 0.16;
                std.mem.writeInt(u16, blk[0..2], f32ToF16(sc), .little);
                for (0..32) |i| blk[2 + i] = @bitCast(@as(i8, @intCast(rng.intRangeAtMost(i32, -127, 127))));
            }
        }
        @memset(x_host, 0xA5);
        for (0..b) |t| {
            for (0..nb) |bi| {
                const blk = x_host[t * x_stride + bi * 40 ..][0..40];
                const d: f32 = (rng.float(f32) - 0.5) * 0.24;
                std.mem.writeInt(u32, blk[0..4], @bitCast(d), .little);
                std.mem.writeInt(u32, blk[4..8], 0, .little);
                for (0..32) |i| blk[8 + i] = @bitCast(@as(i8, @intCast(rng.intRangeAtMost(i32, -127, 127))));
            }
        }
        @memset(y_b1, -12345.0);
        @memset(y_ex, -12345.0);

        const y_ex_off: usize = 0;
        const y_b1_off: usize = std.mem.alignForward(usize, y_bytes, 4096);
        const x_off: usize = std.mem.alignForward(usize, y_b1_off + y_bytes, 4096);
        const s_total: usize = std.mem.alignForward(usize, x_off + x_bytes, 4096);

        var w_arena = try ctx.createArena(std.mem.alignForward(usize, w_bytes, 4096));
        defer w_arena.deinit();
        var s_arena = try ctx.createArena(s_total);
        defer s_arena.deinit();

        try w_arena.buf.copyFromHost(ctx.queue, 0, w_host);
        try s_arena.buf.copyFromHost(ctx.queue, y_ex_off, std.mem.sliceAsBytes(y_ex));
        try s_arena.buf.copyFromHost(ctx.queue, y_b1_off, std.mem.sliceAsBytes(y_b1));
        try s_arena.buf.copyFromHost(ctx.queue, x_off, x_host);

        const arenas: rdna_contracts.ArenaBounds = .{
            .weights_id = @intFromPtr(w_arena.buf.raw),
            .weights_cap = w_arena.capacity(),
            .state_id = 1,
            .state_cap = 4096,
            .scratch_id = @intFromPtr(s_arena.buf.raw),
            .scratch_cap = s_arena.capacity(),
        };
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();

        // 1. B=1 reference (8 launches of k_gemv_q8)
        for (0..b) |t| {
            const yt_off = y_b1_off + t * y_stride;
            const xt_off = x_off + t * x_stride;
            var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
            slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, yt_off, y_stride);
            slots[1] = rdna_contracts.BoundSlot.buffer(.weights, 0, w_bytes);
            slots[2] = rdna_contracts.BoundSlot.buffer(.scratch, xt_off, x_rb);
            slots[3] = rdna_contracts.BoundSlot.value(u32, &sh.m);
            slots[4] = rdna_contracts.BoundSlot.value(u32, &sh.k);
            const val = try rdna_contracts.validateDispatchById(.k_gemv_q8, arenas, &slots, sh.m / 2, 32);
            var enc = try cb.beginCompute();
            try enc.setBuffer(s_arena.buf.raw, yt_off, 0);
            try enc.setBuffer(w_arena.buf.raw, 0, 1);
            try enc.setBuffer(s_arena.buf.raw, xt_off, 2);
            try enc.setValue(u32, &sh.m, 3);
            try enc.setValue(u32, &sh.k, 4);
            try enc.bindPipeline(val.ticket(), p_b1);
            try enc.launchThreadgroups(val.ticket(), .{ sh.m / 2, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
        }
        // 2. B=8 k_gemv_q8_b8_exact
        {
            var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
            slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, y_ex_off, y_bytes);
            slots[1] = rdna_contracts.BoundSlot.buffer(.weights, 0, w_bytes);
            slots[2] = rdna_contracts.BoundSlot.buffer(.scratch, x_off, x_bytes);
            slots[3] = rdna_contracts.BoundSlot.value(u32, &sh.m);
            slots[4] = rdna_contracts.BoundSlot.value(u32, &sh.k);
            slots[5] = rdna_contracts.BoundSlot.value(u32, &y_stride);
            slots[6] = rdna_contracts.BoundSlot.value(u32, &x_stride);
            const val = try rdna_contracts.validateDispatchById(.k_gemv_q8_b8_exact, arenas, &slots, sh.m, 32);
            var enc = try cb.beginCompute();
            try enc.setBuffer(s_arena.buf.raw, y_ex_off, 0);
            try enc.setBuffer(w_arena.buf.raw, 0, 1);
            try enc.setBuffer(s_arena.buf.raw, x_off, 2);
            try enc.setValue(u32, &sh.m, 3);
            try enc.setValue(u32, &sh.k, 4);
            try enc.setValue(u32, &y_stride, 5);
            try enc.setValue(u32, &x_stride, 6);
            try enc.bindPipeline(val.ticket(), p_ex);
            try enc.launchThreadgroups(val.ticket(), .{ sh.m, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();

        try s_arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(y_b1), y_b1_off);
        try s_arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(y_ex), y_ex_off);

        var diffs: usize = 0;
        var pad_diffs: usize = 0;
        var max_ulp: u32 = 0;
        for (0..b) |t| {
            for (0..sh.m) |r| {
                const ua: u32 = @bitCast(y_b1[t * y_stride_elems + r]);
                const ub: u32 = @bitCast(y_ex[t * y_stride_elems + r]);
                if (ua != ub) {
                    diffs += 1;
                    const ulp: u32 = if (ua > ub) ua - ub else ub - ua;
                    if (ulp > max_ulp) max_ulp = ulp;
                }
            }
            for (sh.m..y_stride_elems) |r| {
                if (y_ex[t * y_stride_elems + r] != -12345.0) pad_diffs += 1;
            }
        }
        std.debug.print("  {s:<12} M={d:6} K={d:4}: diffs={d}/{d} max_ulp={d} pad_diffs={d}\n", .{ sh.label, sh.m, sh.k, diffs, @as(usize, b) * sh.m, max_ulp, pad_diffs });
        try std.testing.expectEqual(@as(usize, 0), diffs);
        try std.testing.expectEqual(@as(u32, 0), max_ulp);
        try std.testing.expectEqual(@as(usize, 0), pad_diffs);
    }
}

const LogitCmp = struct {
    t1a: u32,
    t2a: u32,
    t1b: u32,
    v1a: f32,
    gap_a: f32,
    max_abs: f32,
    d_top1: f32,
    d_top2: f32,
    max_ulp: u32,
    diff_elems: usize,
};

fn compareF32(a: []const f32, b: []const f32) LogitCmp {
    std.debug.assert(a.len == b.len and a.len >= 2);
    var t1a: u32 = 0;
    var t2a: u32 = 1;
    var t1b: u32 = 0;
    var v1a: f32 = -std.math.inf(f32);
    var v2a: f32 = -std.math.inf(f32);
    var v1b: f32 = -std.math.inf(f32);
    var diff_elems: usize = 0;
    var max_ulp: u32 = 0;
    var max_abs: f32 = 0.0;

    for (a, b, 0..) |fa, fb, i| {
        const iu: u32 = @intCast(i);
        if (fa > v1a) {
            v2a = v1a;
            t2a = t1a;
            v1a = fa;
            t1a = iu;
        } else if (fa > v2a) {
            v2a = fa;
            t2a = iu;
        }
        if (fb > v1b) {
            v1b = fb;
            t1b = iu;
        }
        const ua: u32 = @bitCast(fa);
        const ub: u32 = @bitCast(fb);
        if (ua != ub) {
            diff_elems += 1;
            const ulp: u32 = if (((ua ^ ub) & 0x8000_0000) != 0)
                0xFFFF_FFFF
            else if (ua > ub)
                ua - ub
            else
                ub - ua;
            if (ulp > max_ulp) max_ulp = ulp;
            const ab = @abs(fa - fb);
            if (ab > max_abs) max_abs = ab;
        }
    }
    return .{
        .t1a = t1a,
        .t2a = t2a,
        .t1b = t1b,
        .v1a = v1a,
        .gap_a = v1a - v2a,
        .max_abs = max_abs,
        .d_top1 = @abs(a[t1a] - b[t1a]),
        .d_top2 = @abs(a[t2a] - b[t2a]),
        .max_ulp = max_ulp,
        .diff_elems = diff_elems,
    };
}

fn readScratchHcRow0(exec: *const rdna_exec.RdnaExecutor, dst: []f32) !void {
    try exec.scratch_arena.buf.copyToHost(
        exec.ctx.queue,
        std.mem.sliceAsBytes(dst),
        @intCast(exec.mem_plan.scratch_hc_off),
    );
}

fn greedyArgmax(row: []const f32) u32 {
    var best_i: u32 = 0;
    var best_v: f32 = row[0];
    for (1..row.len) |i| {
        if (row[i] > best_v or std.math.isNan(best_v)) {
            best_v = row[i];
            best_i = @intCast(i);
        }
    }
    return best_i;
}

test "gpu rdna row invariance (#204-K): standalone 0-ULP k_gemv_q8_b8_exact vs k_gemv_q8 across all 9 Qwen4 shapes" {
    const alloc = std.testing.allocator;
    var ctx = try gpu_device.openRdnaContext(alloc);
    defer ctx.deinit();

    var arch_buf: [64]u8 = @splat(0);
    const arch_str = ctx.dev.archName(&arch_buf);
    const arch = rdna_exec.RdnaArch.fromArchName(arch_str) orelse return error.UnsupportedTargetChip;

    const hsaco_path: []const u8 = if (std.c.getenv("QWEN4_RDNA_HSACO_PATH")) |p|
        std.mem.span(p)
    else
        arch.hsacoBundleFileName();

    var io_impl: std.Io.Threaded = .init(alloc, .{});
    defer io_impl.deinit();
    const io = io_impl.io();
    const hsaco_bytes = try std.Io.Dir.cwd().readFileAlloc(io, hsaco_path, alloc, .limited(64 * 1024 * 1024));
    defer alloc.free(hsaco_bytes);

    var mismatch: rdna_hsaco_abi.MismatchDetail = .{};
    rdna_hsaco_abi.verifyKernargSizes(
        alloc,
        hsaco_bytes,
        &rdna_hsaco_abi.REQUIRED_HSACO_KERNEL_ABI,
        &mismatch,
    ) catch |err| {
        std.debug.print("HSACO ABI mismatch: err={s} kernel={s} expected={d} actual={d}\n", .{
            @errorName(err),
            mismatch.name,
            mismatch.expected_bytes,
            mismatch.actual_bytes,
        });
        return err;
    };

    var p_b1 = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "k_gemv_q8", .fast);
    defer p_b1.deinit();
    var p_ex = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "k_gemv_q8_b8_exact", .fast);
    defer p_ex.deinit();

    try verifyQ8B8ExactKernelShapes(alloc, &ctx, p_b1, p_ex);
}

test "gpu rdna row invariance (#204): prefill, layer bisection, and full-step plain vs verify" {
    const model_dir_z = std.c.getenv("QWEN4_RDNA_MODEL_DIR") orelse return error.SkipZigTest;
    const draft_dir_z = std.c.getenv("QWEN4_RDNA_DRAFT_DIR") orelse return error.SkipZigTest;
    const model_dir = std.mem.span(model_dir_z);
    const draft_dir = std.mem.span(draft_dir_z);

    const alloc = std.testing.allocator;
    var opts_buf: [512]u8 = undefined;
    const opts_json = try std.fmt.bufPrint(
        &opts_buf,
        "{{\"route\":\"rdna_gguf\",\"prefill_chunk\":512,\"draft_model\":\"{s}\"}}",
        .{draft_dir},
    );

    var cfg_diag: pack_config.PackConfigDiag = .{};
    var eng = try engine_mod.Engine.openFromDirWithDiag(alloc, .{
        .model_dir = model_dir,
        .host_config_json = "",
        .options_json = opts_json,
        .context_window = 32768,
        .max_concurrent = 1,
        .memory_budget_bytes = @as(u64, 112080) * 1024 * 1024,
    }, &cfg_diag);
    defer eng.close();

    var exec = try rdna_exec.RdnaExecutor.init(
        alloc,
        model_dir,
        eng.cfg,
        eng.ple_ngram,
        eng.active_route,
        eng.context_window,
        eng.prefill_chunk,
        1,
        @as(u64, 112080) * 1024 * 1024,
        eng.draft_model,
    );
    defer exec.deinit();

    const vocab: usize = @intCast(exec.cfg.vocab_size);
    const hc_elems: usize = 4 * @as(usize, exec.cfg.hidden_size);

    // 0. Kernel-level 0-ULP proof across all 9 Qwen4 Q8_0 shapes (including M=248320 LM head).
    const p_b1 = exec.pipelines_by_id.get(.k_gemv_q8) orelse return error.KernelSymbolMissing;
    const p_ex = exec.pipelines_by_id.get(.k_gemv_q8_b8_exact) orelse return error.KernelSymbolMissing;
    try verifyQ8B8ExactKernelShapes(alloc, &exec.ctx, p_b1, p_ex);

    // Build deterministic 2560-token prompt (> 2048 so QSA sparse attention is active).
    const prompt_len: usize = 2560;
    const prompt = try alloc.alloc(u32, prompt_len);
    defer alloc.free(prompt);
    for (prompt, 0..) |*p, i| {
        p.* = 100 + @as(u32, @intCast((i * 7919 + 17) % 50000));
    }

    // 1. Check post-prefill logits: df_tap_enabled=false vs true
    const pf_plain = try alloc.alloc(f32, vocab);
    defer alloc.free(pf_plain);
    const pf_draft = try alloc.alloc(f32, vocab);
    defer alloc.free(pf_draft);

    try exec.resetSlot(0);
    exec.setSlotDFlash2TapEnabled(0, false);
    @memcpy(pf_plain, try exec.prefill(0, prompt, 0, true));

    try exec.resetSlot(0);
    exec.setSlotDFlash2TapEnabled(0, true);
    @memcpy(pf_draft, try exec.prefill(0, prompt, 0, true));

    const pf_cmp = compareF32(pf_plain, pf_draft);
    std.debug.print(
        "\n[204-A] post-prefill (P={d}) tap_off vs tap_on: diff={d}/{d} max_ulp={d} max_abs={e:.3} top1={d}/{d}\n",
        .{ prompt_len, pf_cmp.diff_elems, vocab, pf_cmp.max_ulp, pf_cmp.max_abs, pf_cmp.t1a, pf_cmp.t1b },
    );
    try std.testing.expectEqual(@as(usize, 0), pf_cmp.diff_elems);
    try std.testing.expectEqual(@as(u32, 0), pf_cmp.max_ulp);

    // 2. Layer-by-layer bisection on step 0: decodeStep(B=1) vs verifyLinearChain(B=8)
    const tok0 = pf_cmp.t1a;
    var dummy_drafts = [_]u32{ 220, 315, 420, 512, 623, 734, 845 };
    const hc_b1 = try alloc.alloc(f32, hc_elems);
    defer alloc.free(hc_b1);
    const hc_b8 = try alloc.alloc(f32, hc_elems);
    defer alloc.free(hc_b8);
    const lg_b1 = try alloc.alloc(f32, vocab);
    defer alloc.free(lg_b1);
    const lg_b8 = try alloc.alloc(f32, vocab);
    defer alloc.free(lg_b8);

    const orig_layers = exec.layer_bindings;
    defer exec.layer_bindings = orig_layers;

    std.debug.print("[204-C] Layer-by-layer bisection (row 0, B=1 decodeStep vs B=8 verifyLinearChain):\n", .{});
    const probe_layers = [_]usize{ 1, 2, 3, 4, 8, 16, 24, 32, 40 };
    for (probe_layers) |n_layers| {
        if (n_layers > orig_layers.len) continue;
        // Prefill full 40 layers first so KV/GDN/PLE states match steady-state!
        exec.layer_bindings = orig_layers;
        try exec.resetSlot(0);
        exec.setSlotDFlash2TapEnabled(0, false);
        _ = try exec.prefill(0, prompt, 0, true);

        exec.layer_bindings = orig_layers[0..n_layers];
        try exec.decodeStep(&.{0}, &.{tok0});
        try readScratchHcRow0(&exec, hc_b1);
        @memcpy(lg_b1, exec.logitsRow(0).?);

        exec.layer_bindings = orig_layers;
        try exec.resetSlot(0);
        exec.setSlotDFlash2TapEnabled(0, true);
        _ = try exec.prefill(0, prompt, 0, true);

        exec.layer_bindings = orig_layers[0..n_layers];
        try exec.verifyLinearChain(0, tok0, &dummy_drafts);
        try readScratchHcRow0(&exec, hc_b8);
        @memcpy(lg_b8, exec.logitsRow(0).?);

        const hcmp = compareF32(hc_b1, hc_b8);
        const lcmp = compareF32(lg_b1, lg_b8);
        std.debug.print(
            "  L={d:2}: hc_row0 diff={d:4}/{d} max_abs={e:.3} max_ulp={d:6} | logits diff={d:6}/{d} max_abs={e:.3} top1={d}/{d} gap={d:.5}\n",
            .{ n_layers, hcmp.diff_elems, hc_elems, hcmp.max_abs, hcmp.max_ulp, lcmp.diff_elems, vocab, lcmp.max_abs, lcmp.t1a, lcmp.t1b, lcmp.gap_a },
        );
        try std.testing.expectEqual(@as(usize, 0), hcmp.diff_elems);
        try std.testing.expectEqual(@as(usize, 0), lcmp.diff_elems);
        try std.testing.expectEqual(@as(u32, 0), lcmp.max_ulp);
    }
    exec.layer_bindings = orig_layers;

    // 3. Full 40-layer 32-step comparison across both bitonic (P=2560) and radix (P=5120) QSA regimes:
    //    plain decodeStep(B=1) vs DFlash-2 draft+verify+commit.
    const n_steps: usize = 32;
    const plain_toks = try alloc.alloc(u32, n_steps + 1);
    defer alloc.free(plain_toks);
    const plain_logits = try alloc.alloc(f32, n_steps * vocab);
    defer alloc.free(plain_logits);

    for ([_]usize{ 2560, 5120 }) |regime_p| {
        const regime_prompt = try alloc.alloc(u32, regime_p);
        defer alloc.free(regime_prompt);
        for (regime_prompt, 0..) |*p, i| {
            p.* = 100 + @as(u32, @intCast((i * 7919 + 17) % 50000));
        }

        try exec.resetSlot(0);
        exec.setSlotDFlash2TapEnabled(0, false);
        const pf0 = try exec.prefill(0, regime_prompt, 0, true);
        plain_toks[0] = greedyArgmax(pf0);
        for (0..n_steps) |s| {
            try exec.decodeStep(&.{0}, &.{plain_toks[s]});
            const row = exec.logitsRow(0).?;
            @memcpy(plain_logits[s * vocab ..][0..vocab], row);
            plain_toks[s + 1] = greedyArgmax(row);
        }

        // Now run DFlash-2 speculative rounds on identical prompt!
        try exec.resetSlot(0);
        exec.setSlotDFlash2TapEnabled(0, true);
        const pfd = try exec.prefill(0, regime_prompt, 0, true);
        var cur_root: u32 = greedyArgmax(pfd);
        var step_idx: usize = 0;
        var round_idx: usize = 0;
        var diverged = false;
        std.debug.print("[204-B] Step-by-step plain decodeStep(B=1) vs DFlash-2 verifyLinearChain(B=8) + commit (P={d}):\n", .{regime_p});
        while (step_idx < n_steps and !diverged) : (round_idx += 1) {
            var draft_buf: [7]u32 = undefined;
            const n_draft = try exec.draftStep(0, cur_root, 7, &draft_buf);
            try exec.verifyLinearChain(0, cur_root, draft_buf[0..n_draft]);

            var accepted: u32 = 0;
            var verified: [8]u32 = undefined;
            verified[0] = cur_root;
            var next_root: u32 = cur_root;
            for (0..1 + n_draft) |r| {
                const vrow = exec.logitsRow(r).?;
                const vtok = greedyArgmax(vrow);
                if (step_idx + r < n_steps) {
                    const prow = plain_logits[(step_idx + r) * vocab ..][0..vocab];
                    const cmp = compareF32(prow, vrow);
                    const same = (cmp.t1a == cmp.t1b);
                    if (!same or cmp.diff_elems != 0 or round_idx < 3 or r == 0) {
                        std.debug.print(
                            "  step={d:2} rnd={d:2} row={d}: same={s:5} plain={d:6} verify={d:6} gap={d:.5} max_abs={d:.5} d_top1={d:.5} d_top2={d:.5} diff={d}/{d} max_ulp={d}\n",
                            .{ step_idx + r, round_idx, r, if (same) "true" else "FALSE", cmp.t1a, cmp.t1b, cmp.gap_a, cmp.max_abs, cmp.d_top1, cmp.d_top2, cmp.diff_elems, vocab, cmp.max_ulp },
                        );
                    }
                    try std.testing.expectEqual(@as(usize, 0), cmp.diff_elems);
                    try std.testing.expectEqual(@as(u32, 0), cmp.max_ulp);
                    try std.testing.expectEqual(cmp.t1a, cmp.t1b);
                    if (!same) {
                        diverged = true;
                        break;
                    }
                }
                if (r < n_draft and vtok == draft_buf[r]) {
                    accepted += 1;
                    verified[r + 1] = draft_buf[r];
                } else {
                    next_root = vtok;
                    break;
                }
                if (r == n_draft) next_root = vtok;
            }
            if (!diverged) {
                try exec.commitSpeculativeRound(0, accepted, verified[0 .. 1 + accepted]);
                step_idx += 1 + accepted;
                cur_root = next_root;
            }
        }
        if (!diverged) {
            std.debug.print("  ALL {d} steps matched plain greedy on P={d}!\n", .{ n_steps, regime_p });
        }
    }
}
