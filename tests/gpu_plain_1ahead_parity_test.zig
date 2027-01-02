// SPDX-License-Identifier: Apache-2.0
//! Issue #3 GPU Parity, Drain & Contract Tests: Plain Greedy Decode 1-Token-Ahead Pipelining.
//!
//! Proves on live Metal GPU (`rt_jit == 0`, 0-ULP bit-exact):
//!   1. Executor-level parity & contracts (`MetalExecutor` submit/finish/discard on a 4-layer
//!      real-layout oQ4e pack with resident PLE `ngram_size = 3`, GDN, Full-Attn/QSA, MoE, Q6 LM-head):
//!      - Dense (`plen = 24`) & Sparse (`plen = 2060 > 2051`) 0-ULP bit-identical tokens and
//!        post-step slot cursors (`kv_pos`, `gdn_buf_idx`, QSA `nb`/`tail`/`q_len`, `ple_prev_toks`)
//!        vs synchronous `runDecodeStepTopK(k=1)`.
//!      - R6: load-time GPU `suppress_mask` applied identically when top unconstrained token is
//!        suppressed (lowest-index tie-break preserved).
//!      - R5 + R7: real GPU BF16 NaN injection on step `t` with `t+1` already in flight drains and
//!        discards `t+1` without GPU fault (device embed/PLE bounds guards handle sentinel
//!        `0x7FFFFFFFu`), returns `error.NonFiniteLogits` without advancing `kv_pos`, and poisons
//!        slot until reset. Separate kernel check pins R7: NaN on a suppressed logit sets
//!        `nonfinite_flag[0] == 1`, matching host `verifyFiniteLogits`.
//!      - R3 + R4: `canPipelinePlainGreedy` refuses DFlash2 taps, MTP observe, CPU-only mask, and
//!        discarded slots; discarding an in-flight `t+1` leaves prompt-boundary KV `[0..plen)` and
//!        QSA pool `[0..plen/4)` untouched while failing closed on live-end `rewindSlotState(kv_pos)`
//!        or further decode until `resetSlotState`.
//!   2. Full `Qwen4EngineRuntime` E2E tests (plain greedy `no_drafts = true`, resident PLE):
//!      - Dense & sparse parity vs synchronous fallback (`logprobs = 1`), asserting pipelined step
//!        counter > 0 and discarded step counter == 0 on `max_tokens` boundaries (`1, 2, 3, 12`).
//!      - Mid-stream EOS discard + same-chat repeat + new-chat follow-up on the same engine handle.
//!      - Mid-stream cancel & non-cancel sink `.stop` drain + clean follow-up.
//!      - R2 `ToolGateState`: both mid-stream `think_end` -> forced opener -> resume AND
//!        `think_end == no_token` (gate replaces initial tokens) match synchronous 12/12 bit-exact.
//!      - Non-greedy sampling (`T = 0.7, top_k = 20`) and `logprobs = 1` fall back (`pipelined == 0`).

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const qwen4_model = @import("qwen4_model");
const oq4e_pack_layout = @import("oq4e_pack_layout.zig");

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

fn buildOq4eMtpPack1024(alloc: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const VOCAB: usize = 1024;
    const PLE_BASE = 61;
    const hash = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const pack = try oq4e_pack_layout.build(a, .{
        .layers = 4,
        .vocab = VOCAB,
        .experts = 16,
        .ple_shards = 2,
        .ple_shard_rows = @divExact(hash.total_rows, 2),
        .ple_base = PLE_BASE,
    });
    var out: std.ArrayList(SynthTensor) = .empty;
    for (pack.tensors, 0..) |t, ti| {
        var elems: usize = 1;
        for (t.shape) |d| elems *= @intCast(d);
        const is_gate = std.mem.indexOf(u8, t.name, ".shared_expert_gate.") != null;
        var rng = std.Random.DefaultPrng.init(0x144E0000 + ti);
        const r = rng.random();
        if (std.mem.eql(u8, t.dtype, "U32")) {
            const bytes = try a.alloc(u8, elems * 4);
            r.bytes(bytes);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = bytes });
        } else if (std.mem.eql(u8, t.dtype, "I64")) {
            const v = try a.alloc(i64, elems);
            const from: []const i64 = if (std.mem.endsWith(u8, t.name, "vocab_sizes"))
                &hash.vocab
            else if (std.mem.endsWith(u8, t.name, "offsets"))
                &hash.offsets
            else
                &hash.multipliers;
            @memcpy(v, from[0..v.len]);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        } else {
            const v = try a.alloc(u16, elems);
            const af = t.affine;
            for (v) |*e| e.* = qs.f32ToBf16(if (af) |q| blk: {
                if (is_gate) break :blk if (q.field == .scales) 1.0 / 1024.0 else 0.0;
                const k: f32 = @floatFromInt(t.shape[t.shape.len - 1] * q.group);
                const top: f32 = @floatFromInt((@as(u32, 1) << @intCast(q.bits)) - 1);
                const step = @sqrt(12.0 / k) / top;
                break :blk if (q.field == .scales) step else -step * top / 2.0;
            } else if (std.mem.endsWith(u8, t.name, "linear_attn.norm.weight"))
                1.0
            else if (std.mem.endsWith(u8, t.name, ".weight_scale"))
                0.5
            else if (std.mem.endsWith(u8, t.name, ".self_attn.q_norm.weight") or std.mem.endsWith(u8, t.name, ".self_attn.k_norm.weight"))
                r.floatNorm(f32) * 0.1
            else if (std.mem.indexOf(u8, t.name, "norm") != null)
                0.0
            else if (std.mem.endsWith(u8, t.name, ".mlp.gate.weight"))
                r.floatNorm(f32) * 0.02
            else
                r.floatNorm(f32) * 0.2);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        }
    }
    const f = try dir.createFile(io, "config.json", .{ .truncate = true });
    try f.writeStreamingAll(io, pack.config_json);
    f.close(io);
    try writeSyntheticSafetensors(a, io, dir, "model.safetensors", out.items);
    return alloc.dupe(u8, pack.config_json);
}

const SyncCol = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    reason: qwen4.engine_entry.Reason = .failed,
    toks: [32]u32 = @splat(0),
    len: usize = 0,
    stop_after: ?usize = null,
    cancel_on_stop: bool = false,
    eng_vt: ?*const qwen4.engine_entry.Engine = null,
    eh: ?*anyopaque = null,

    fn onEvent(ctx_ptr: *anyopaque, req_id: u64, ev: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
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
                if (st.stop_after) |lim| {
                    if (st.len >= lim) {
                        if (st.cancel_on_stop) {
                            if (st.eng_vt) |vt| {
                                if (st.eh) |h| vt.cancel.?(h, req_id);
                            }
                        }
                        return .stop;
                    }
                }
            },
            .finished => {
                st.done = true;
                st.reason = ev.reason;
                st.cond.broadcast(t_io);
            },
            else => {},
        }
        return .go;
    }

    fn waitDone(self: *@This(), io: std.Io) void {
        self.mu.lockUncancelable(io);
        while (!self.done) self.cond.waitUncancelable(io, &self.mu);
        self.mu.unlock(io);
    }
};

fn runSyncGreedy(
    exec: *qwen4.metal_executor.MetalExecutor,
    slot: u32,
    first_tok: u32,
    n_steps: usize,
    ple_nh: *const qwen4.ple_hash.NgramHash,
    out_toks: []u32,
    tel: *qwen4.call_telemetry.CallTelemetry,
) !void {
    var cur = first_tok;
    for (0..n_steps) |si| {
        var tv: [1]f32 = undefined;
        var ti: [1]i32 = undefined;
        _ = try exec.runDecodeStepTopK(slot, cur, 1, &tv, &ti, ple_nh, tel);
        cur = @intCast(ti[0]);
        out_toks[si] = cur;
    }
}

fn runPipelinedGreedy(
    exec: *qwen4.metal_executor.MetalExecutor,
    slot: u32,
    first_tok: u32,
    n_steps: usize,
    host_has_mask: bool,
    ple_nh: *const qwen4.ple_hash.NgramHash,
    out_toks: []u32,
    tel: *qwen4.call_telemetry.CallTelemetry,
) !void {
    if (n_steps == 0) return;
    defer exec.discardPendingPlainGreedyForSlot(slot);
    try exec.submitPlainGreedyFirst(slot, first_tok, host_has_mask, ple_nh, tel);
    for (0..n_steps) |si| {
        if (si + 1 < n_steps) {
            try exec.submitPlainGreedyNext(slot, host_has_mask, ple_nh, tel);
        }
        const tok = try exec.finishPlainGreedyStep(slot, ple_nh, tel);
        out_toks[si] = tok;
    }
}

test "GPU parity: plain greedy 1-token-ahead executor dense+sparse 0-ULP, R3/R4/R5/R6/R7 contracts" {
    const alloc = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const VOCAB: u32 = 1024;
    const PLE_BASE = 61;
    const CTX_WIN: u32 = 2120;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var ple_nh = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const cfg_json = try buildOq4eMtpPack1024(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const cfg = try qwen4.config.parseConfigJson(alloc, cfg_json);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const model_dir = path_buf[0..dir_len];

    var exec = try qwen4.metal_executor.MetalExecutor.initWithOptions(
        alloc,
        model_dir,
        cfg,
        .oq4e,
        .resident,
        null,
        CTX_WIN,
        2048,
        qwen4.route.DEFAULT_PREFILL_ROUTER,
        true,
        2,
        0,
        &ple_nh,
        null,
        null,
        null,
    );
    defer exec.deinit();

    // Verify `planOpen == allocated` byte-for-byte including the two `M = 1` plain-decode scratch arenas.
    {
        var open_plan = try qwen4.metal_executor.MetalExecutor.planOpenWithOptions(
            alloc,
            model_dir,
            cfg,
            .oq4e,
            .resident,
            null,
            CTX_WIN,
            2048,
            qwen4.route.DEFAULT_PREFILL_ROUTER,
            true,
            2,
            0,
            0,
            &ple_nh,
            .fromDevice(&exec.ctx.dev),
            exec.ctx.dev.info.supportsNax(),
            null,
            null,
        );
        defer open_plan.deinit();
        const plain_bytes = open_plan.memory.bytes(.plain_scratch) / qwen4.metal_executor.PLAIN_SCRATCH_ARENAS;
        try testing.expect(plain_bytes > 0);
        for (exec.plain_scratch_arenas) |a| try testing.expectEqual(plain_bytes, a.?.capacity());
        try testing.expectEqual(open_plan.memory.loadBytes(), exec.allocatedLoadBytes());
    }

    var tel: qwen4.call_telemetry.CallTelemetry = .{};

    // ── 1a. Dense (`plen = 24`) 0-ULP parity: pipelined (slot 0) vs sync (slot 1) ──
    var prompt: [24]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % VOCAB);

    const sl1 = try exec.ensureTestSlotState(1);
    exec.resetSlotStateForce(0);
    exec.resetSlotStateForce(1);
    exec.setSlotDFlash2TapEnabled(0, false);
    exec.setSlotMtpObserveEnabled(0, false);
    exec.setSlotDFlash2TapEnabled(1, false);
    exec.setSlotMtpObserveEnabled(1, false);

    // Before prefill: `ple_conv_valid == false`, so `canPipelinePlainGreedy` must refuse!
    try testing.expect(!exec.canPipelinePlainGreedy(0, false));

    _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    _ = try exec.runForwardStep(1, &prompt, .prefill, true, &ple_nh, &tel);

    // ── R4 & R6 negative guards on `canPipelinePlainGreedy` after prefill ──────
    try testing.expect(exec.canPipelinePlainGreedy(0, false));
    exec.setSlotDFlash2TapEnabled(0, true);
    try testing.expect(!exec.canPipelinePlainGreedy(0, false));
    exec.setSlotDFlash2TapEnabled(0, false);
    exec.setSlotMtpObserveEnabled(0, true);
    try testing.expect(!exec.canPipelinePlainGreedy(0, false));
    exec.setSlotMtpObserveEnabled(0, false);
    // R6: host_has_model_mask == true with unfilled GPU mask must fall back!
    try testing.expect(!exec.canPipelinePlainGreedy(0, true));

    // Snapshot prompt-boundary KV [h, 0..24, 0..256] & QSA pool [0..6) on slot 0 for R3 check later.
    const kv_stride: usize = @as(usize, CTX_WIN) * 256;
    const kv_k_full0 = exec.slot_states[0].kv_k_caches[0].hostSlice(u16).?;
    const kv_k_h0_snap = try alloc.dupe(u16, kv_k_full0[0 .. 24 * 256]);
    defer alloc.free(kv_k_h0_snap);
    const kv_k_h1_snap = try alloc.dupe(u16, kv_k_full0[kv_stride .. kv_stride + 24 * 256]);
    defer alloc.free(kv_k_h1_snap);
    const qsa_pool_snap = try alloc.dupe(u16, exec.slot_states[0].qsa_k_pools[0].hostSlice(u16).?[0 .. 6 * 128]);
    defer alloc.free(qsa_pool_snap);

    const first_tok: u32 = 42;
    var pipe_toks: [10]u32 = @splat(0);
    var sync_toks: [10]u32 = @splat(0);
    const rt_before = if (@hasDecl(qs.Device, "runtimeCompileCount")) exec.ctx.dev.runtimeCompileCount() else 0;
    const late_before = qwen4.fc_dispatch.lateFcSpecializations();
    try runPipelinedGreedy(&exec, 0, first_tok, 10, false, &ple_nh, &pipe_toks, &tel);
    try testing.expectEqual(@as(u32, 1), exec.last_receipt.?.command_buffers);
    try runSyncGreedy(&exec, 1, first_tok, 10, &ple_nh, &sync_toks, &tel);
    try testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
    if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
        try testing.expectEqual(rt_before, exec.ctx.dev.runtimeCompileCount());
    }

    try testing.expectEqualSlices(u32, &sync_toks, &pipe_toks);
    try testing.expectEqual(sl1.kv_pos, exec.slot_states[0].kv_pos);
    try testing.expectEqualSlices(u1, &sl1.gdn_buf_idx, &exec.slot_states[0].gdn_buf_idx);
    try testing.expectEqual(sl1.ple_conv_buf_idx, exec.slot_states[0].ple_conv_buf_idx);
    try testing.expectEqualSlices(u32, sl1.qsa_nb_cached, exec.slot_states[0].qsa_nb_cached);
    try testing.expectEqualSlices(u32, sl1.qsa_k_tail_lens, exec.slot_states[0].qsa_k_tail_lens);
    try testing.expectEqualSlices(u32, sl1.qsa_k_pool_q_len, exec.slot_states[0].qsa_k_pool_q_len);
    try testing.expectEqualSlices(u32, &sl1.ple_prev_toks, &exec.slot_states[0].ple_prev_toks);
    try testing.expectEqual(@as(usize, 0), exec.pending_plain_len);
    try testing.expect(!exec.slot_states[0].plain_pipe_discarded);

    // ── 1b. R6 Suppress mask parity (suppressing the exact top unconstrained token!) ──
    var sup_mask = try alloc.alloc(bool, VOCAB);
    defer alloc.free(sup_mask);
    @memset(sup_mask, false);
    const suppressed_top = sync_toks[0];
    sup_mask[suppressed_top] = true;
    exec.weights.setSuppressMask(sup_mask, null);
    defer exec.weights.setSuppressMask(null, null);

    try testing.expect(exec.canPipelinePlainGreedy(0, true));
    exec.resetSlotStateForce(0);
    exec.resetSlotStateForce(1);
    exec.setSlotDFlash2TapEnabled(0, false);
    exec.setSlotMtpObserveEnabled(0, false);
    exec.setSlotDFlash2TapEnabled(1, false);
    exec.setSlotMtpObserveEnabled(1, false);
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    _ = try exec.runForwardStep(1, &prompt, .prefill, true, &ple_nh, &tel);

    var pipe_sup: [6]u32 = @splat(0);
    var sync_sup: [6]u32 = @splat(0);
    try runPipelinedGreedy(&exec, 0, first_tok, 6, true, &ple_nh, &pipe_sup, &tel);
    try runSyncGreedy(&exec, 1, first_tok, 6, &ple_nh, &sync_sup, &tel);
    try testing.expect(pipe_sup[0] != suppressed_top);
    try testing.expectEqualSlices(u32, &sync_sup, &pipe_sup);
    exec.weights.setSuppressMask(null, null);

    // ── 1c. Sparse (`plen = 2060 > 2051`) 0-ULP parity ─────────────────────────
    const sp_prompt = try alloc.alloc(u32, 2060);
    defer alloc.free(sp_prompt);
    for (sp_prompt, 0..) |*t, i| t.* = @intCast((i * 29 + 7) % VOCAB);

    exec.resetSlotStateForce(0);
    exec.resetSlotStateForce(1);
    exec.setSlotDFlash2TapEnabled(0, false);
    exec.setSlotMtpObserveEnabled(0, false);
    exec.setSlotDFlash2TapEnabled(1, false);
    exec.setSlotMtpObserveEnabled(1, false);
    _ = try exec.runForwardStep(0, sp_prompt, .prefill, true, &ple_nh, &tel);
    _ = try exec.runForwardStep(1, sp_prompt, .prefill, true, &ple_nh, &tel);

    var sp_pipe: [8]u32 = @splat(0);
    var sp_sync: [8]u32 = @splat(0);
    // Deterministic, timing-independent GPU overlap proof (#246):
    // Gate the shared Metal FIFO queue with a `SharedEvent` CB (`gate_cb`) before step 0 so step 0
    // CANNOT complete on the GPU until the test signals `gate_ev.signalCpu(1)` AFTER
    // `submitPlainGreedyNext` returns. A 10 s watchdog breaks any deadlock if `submitPlainGreedyNext`
    // blocks waiting on step 0's arena hold (e.g. under the old shared-`scratch_arena` design).
    try testing.expect(exec.plain_scratch_arenas[0] != null and exec.plain_scratch_arenas[1] != null);
    {
        const Watchdog = struct {
            extern "c" fn usleep(usec: c_uint) c_int;
            ev: qs.Event,
            returned: *std.atomic.Value(bool),
            fired: *std.atomic.Value(bool),

            fn run(self: @This()) void {
                var waited_ms: usize = 0;
                while (waited_ms < 10_000) : (waited_ms += 10) {
                    if (self.returned.load(.acquire)) return;
                    _ = usleep(10_000);
                }
                if (!self.returned.load(.acquire)) {
                    self.fired.store(true, .release);
                    self.ev.signalCpu(1);
                }
            }
        };

        var gate_ev = try exec.ctx.dev.createSharedEvent();
        defer gate_ev.deinit();

        var gate_cb = try exec.ctx.beginCommandBuffer(true);
        var gate_committed = false;
        var gate_waited = false;
        var gate_signaled = false;
        defer {
            if (!gate_signaled) {
                gate_ev.signalCpu(1);
                gate_signaled = true;
            }
            if (gate_committed and !gate_waited) {
                _ = gate_cb.wait() catch {};
            } else if (!gate_committed) {
                gate_cb.release();
            }
        }
        try gate_cb.waitSharedEvent(gate_ev, 1);
        try gate_cb.commitAsync();
        gate_committed = true;

        var returned: std.atomic.Value(bool) = .init(false);
        var watchdog_fired: std.atomic.Value(bool) = .init(false);
        const wd_thread = try std.Thread.spawn(.{}, Watchdog.run, .{Watchdog{
            .ev = gate_ev,
            .returned = &returned,
            .fired = &watchdog_fired,
        }});
        var wd_joined = false;
        defer if (!wd_joined) {
            returned.store(true, .release);
            wd_thread.join();
        };

        defer exec.discardPendingPlainGreedyForSlot(0);
        defer if (!gate_signaled) {
            gate_ev.signalCpu(1);
            gate_signaled = true;
        };

        try exec.submitPlainGreedyFirst(0, first_tok, false, &ple_nh, &tel);
        const buf_0 = exec.pending_plain[0].?.buf_idx;
        try exec.submitPlainGreedyNext(0, false, &ple_nh, &tel);
        returned.store(true, .release);

        const wd_fired = watchdog_fired.load(.acquire);
        const disjoint_scratch = exec.pending_plain[0].?.step.scratch != exec.pending_plain[1].?.step.scratch;
        const step0_still_running = if (exec.plain_scratch_arenas[buf_0].?.ownerHold()) |h0| !h0.isIdle() else false;
        const next_encode_ms = exec.pending_plain[1].?.encode_ms;

        gate_ev.signalCpu(1);
        gate_signaled = true;
        wd_thread.join();
        wd_joined = true;
        _ = try gate_cb.wait();
        gate_waited = true;

        std.debug.print(
            "[plain-1ahead-overlap] gated step0_still_running={} watchdog_fired={} disjoint_scratch={} next_encode_ms={d:.3}\n",
            .{ step0_still_running, wd_fired, disjoint_scratch, next_encode_ms },
        );
        try testing.expect(!wd_fired);
        try testing.expect(disjoint_scratch);
        try testing.expect(step0_still_running);

        for (0..sp_pipe.len) |si| {
            if (si >= 1 and si + 1 < sp_pipe.len) {
                try exec.submitPlainGreedyNext(0, false, &ple_nh, &tel);
            }
            sp_pipe[si] = try exec.finishPlainGreedyStep(0, &ple_nh, &tel);
        }
    }
    try runSyncGreedy(&exec, 1, first_tok, sp_sync.len, &ple_nh, &sp_sync, &tel);
    try testing.expectEqualSlices(u32, &sp_sync, &sp_pipe);
    try testing.expectEqual(sl1.kv_pos, exec.slot_states[0].kv_pos);
    try testing.expectEqualSlices(u32, &sl1.ple_prev_toks, &exec.slot_states[0].ple_prev_toks);
    try testing.expectEqual(late_before, qwen4.fc_dispatch.lateFcSpecializations());
    if (qwen4.metal_executor.served_aot.enabled and @hasDecl(qs.Device, "runtimeCompileCount")) {
        try testing.expectEqual(rt_before, exec.ctx.dev.runtimeCompileCount());
    }

    // ── 1d. R3 Discard contract: fail closed on live-end reuse, prompt prefix untouched ──
    exec.resetSlotStateForce(0);
    exec.setSlotDFlash2TapEnabled(0, false);
    exec.setSlotMtpObserveEnabled(0, false);
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    const qsa_before = try alloc.dupe(u16, exec.slot_states[0].qsa_k_pools[0].hostSlice(u16).?[0 .. 6 * 128]);
    defer alloc.free(qsa_before);

    try exec.submitPlainGreedyFirst(0, first_tok, false, &ple_nh, &tel);
    try exec.submitPlainGreedyNext(0, false, &ple_nh, &tel);
    const t0 = try exec.finishPlainGreedyStep(0, &ple_nh, &tel);
    try testing.expectEqual(sync_toks[0], t0);
    try testing.expectEqual(@as(usize, 1), exec.pending_plain_len);
    // Simulate EOS on `t0`: discard in-flight `t+1`.
    exec.discardPendingPlainGreedyForSlot(0);
    try testing.expectEqual(@as(usize, 0), exec.pending_plain_len);
    try testing.expect(exec.slot_states[0].plain_pipe_discarded);
    try testing.expectEqual(@as(u32, 25), exec.slot_states[0].kv_pos);
    // Live-end noop rewind and any further decode MUST fail closed until reset!
    try testing.expectError(error.SlotDiscardedPlainPipe, exec.rewindSlotState(0, 25));
    var dummy_v: [1]f32 = undefined;
    var dummy_i: [1]i32 = undefined;
    try testing.expectError(error.SlotDiscardedPlainPipe, exec.runDecodeStepTopK(0, t0, 1, &dummy_v, &dummy_i, &ple_nh, &tel));
    try testing.expect(!exec.canPipelinePlainGreedy(0, false));
    // Prompt-boundary KV [0..24) and QSA pool [0..6) are 0-ULP untouched by discarded `t+1`!
    const kv_k_now = exec.slot_states[0].kv_k_caches[0].hostSlice(u16).?;
    try testing.expectEqualSlices(u16, kv_k_h0_snap, kv_k_now[0 .. 24 * 256]);
    try testing.expectEqualSlices(u16, kv_k_h1_snap, kv_k_now[kv_stride .. kv_stride + 24 * 256]);
    try testing.expectEqualSlices(u16, qsa_pool_snap, exec.slot_states[0].qsa_k_pools[0].hostSlice(u16).?[0 .. 6 * 128]);
    try testing.expectEqualSlices(u16, qsa_before, exec.slot_states[0].qsa_k_pools[0].hostSlice(u16).?[0 .. 6 * 128]);

    // After full reset, slot 0 recovers cleanly and matches sync bit-for-bit.
    try exec.rewindSlotState(0, 0);
    try testing.expect(!exec.slot_states[0].plain_pipe_discarded);
    exec.setSlotDFlash2TapEnabled(0, false);
    exec.setSlotMtpObserveEnabled(0, false);
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    var rec_pipe: [4]u32 = @splat(0);
    try runPipelinedGreedy(&exec, 0, first_tok, 4, false, &ple_nh, &rec_pipe, &tel);
    try testing.expectEqualSlices(u32, sync_toks[0..4], &rec_pipe);

    // ── 1e. R5 + R7: Real GPU NaN on step `t` with `t+1` in flight ─────────────
    exec.resetSlotStateForce(0);
    exec.setSlotDFlash2TapEnabled(0, false);
    exec.setSlotMtpObserveEnabled(0, false);
    _ = try exec.runForwardStep(0, &prompt, .prefill, true, &ple_nh, &tel);
    const kv_before_nan = exec.slot_states[0].kv_pos;

    const fm_norm = exec.weights.final_mixer.hc_norm;
    const fm_s = fm_norm.hostSlice(u16).?;
    const saved_fm0 = fm_s[0];
    fm_s[0] = 0x7FC0; // BF16 quiet NaN -> poisons all emitted logits on step `t`, writing sentinel id 0x7FFFFFFF!
    defer fm_s[0] = saved_fm0;

    try exec.submitPlainGreedyFirst(0, first_tok, false, &ple_nh, &tel);
    // Submit `t+1` BEFORE waiting on `t` so GPU executes `t+1` embedding `0x7FFFFFFF` without fault (R5)!
    try exec.submitPlainGreedyNext(0, false, &ple_nh, &tel);
    try testing.expectError(error.NonFiniteLogits, exec.finishPlainGreedyStep(0, &ple_nh, &tel));
    try testing.expectEqual(@as(usize, 0), exec.pending_plain_len);
    try testing.expectEqual(kv_before_nan, exec.slot_states[0].kv_pos);
    try testing.expect(exec.slot_states[0].plain_pipe_discarded);
    fm_s[0] = saved_fm0;

    // ── 1f. R7 pin: NaN on a SUPPRESSED logit MUST set `nonfinite_flag[0] == 1` ─
    {
        try exec.scratch_arena.reset();
        const logits_t = try exec.scratch_arena.allocTensor(&.{ 1, @intCast(VOCAB) }, .float32);
        const mask_t = try exec.scratch_arena.allocTensor(&.{@intCast(VOCAB)}, .uint8);
        const pv = try exec.scratch_arena.allocTensor(&.{ 1, 64 }, .float32);
        const pi = try exec.scratch_arena.allocTensor(&.{ 1, 64 }, .int32);
        const ov = try exec.scratch_arena.allocTensor(&.{ 1, 1 }, .float32);
        const oi = try exec.scratch_arena.allocTensor(&.{ 1, 1 }, .int32);
        const nf = try exec.scratch_arena.allocTensor(&.{1}, .uint32);

        const ls = logits_t.hostSlice(f32).?;
        const ms = mask_t.hostSlice(u8).?;
        for (0..VOCAB) |vi| {
            ls[vi] = @as(f32, @floatFromInt(vi)) * 0.001;
            ms[vi] = 0;
        }
        // Place NaN ONLY on a suppressed token index (`ms[77] == 1`)!
        ms[77] = 1;
        ls[77] = std.math.nan(f32);
        nf.hostSlice(u32).?[0] = 0;

        var cb = try exec.ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        errdefer enc.end();
        _ = try qwen4_model.dispatch.encodeTopKFiniteF32(exec.ctx.dev, &exec.ctx.pipelines, &enc, .{
            .logits = logits_t,
            .part_val = pv,
            .part_idx = pi,
            .out_val = ov,
            .out_idx = oi,
            .nonfinite_flag = nf,
            .k_req = 1,
            .suppress_mask = mask_t,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try testing.expectEqual(@as(u32, 1), nf.hostSlice(u32).?[0]);
    }
}

fn noopHostLog(_: ?*anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
fn noopHostWake(_: ?*anyopaque) callconv(.c) void {}

test "GPU E2E: plain greedy 1-token-ahead parity, EOS/cancel/max_tokens/ToolGate/fallback" {
    const alloc = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const VOCAB: u32 = 1024;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json = try buildOq4eMtpPack1024(alloc, io, tmp.dir);
    defer alloc.free(cfg_json);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(model_dir);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = noopHostLog, .wake = noopHostWake };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(model_dir),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(cfg_json),
        .context = 2560,
        .max_concurrent = 1,
        .memory_budget = 4 * 1024 * 1024 * 1024,
        .settings_json = .{},
        // A reused prompt runs in other steps, which round differently. Both sides must read the prompt in the same steps.
        .options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\",\"prefill_chunk\":512,\"prompt_reuse\":false}"),
        .host = &host,
    };

    const eng = qwen4.engine_entry.loadEngineV2();
    var e_info: qwen4.engine_entry.Info = .{};
    var e_v: qwen4.engine_entry.Verdict = .{};
    const eh = eng.open.?(&open_req, &e_info, &e_v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(eh);
    try testing.expect(e_v.isOk());

    var prompt: [24]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % VOCAB);

    // 1. Synchronous baseline via `logprobs = 1` (forces fallback; pipelined == 0).
    var c_sync: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 1, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .logprobs = 1,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_sync), .event = SyncCol.onEvent }).isOk());
    c_sync.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_sync.reason);
    try testing.expectEqual(@as(usize, 12), c_sync.len);
    try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastPlainPipelinedStepsForTest(eh));

    // 2. Pipelined 1-token-ahead (`logprobs = 0`, greedy): 12/12 bit-exact, 0 discarded!
    var c_pipe: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 2, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_pipe), .event = SyncCol.onEvent }).isOk());
    c_pipe.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_pipe.reason);
    try testing.expectEqual(@as(usize, 12), c_pipe.len);
    try testing.expectEqual(@as(u64, 11), qwen4.engine_entry.lastPlainPipelinedStepsForTest(eh));
    try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastPlainDiscardedStepsForTest(eh));
    try testing.expectEqualSlices(u32, c_sync.toks[0..12], c_pipe.toks[0..12]);

    // 3. `max_tokens` boundaries (1, 2, 3): 0 discarded steps (no wasted submit when rem == 1)!
    for ([_]u32{ 1, 2, 3 }, 0..) |mt, mi| {
        var c_mt: SyncCol = .{};
        try testing.expect(eng.submit.?(eh, 10 + mi, &.{
            .prompt = qwen4.vtable.Span(u32).of(&prompt),
            .max_tokens = mt,
            .no_drafts = true,
            .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
        }, .{ .ctx = @ptrCast(&c_mt), .event = SyncCol.onEvent }).isOk());
        c_mt.waitDone(io);
        try testing.expectEqual(qwen4.engine_entry.Reason.length, c_mt.reason);
        try testing.expectEqual(@as(usize, mt), c_mt.len);
        try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastPlainDiscardedStepsForTest(eh));
        try testing.expectEqualSlices(u32, c_sync.toks[0..mt], c_mt.toks[0..mt]);
    }

    // 4. Sparse prompt (`plen = 2060 > 2051`): bit-exact vs synchronous `logprobs = 1`!
    const sp_prompt = try alloc.alloc(u32, 2060);
    defer alloc.free(sp_prompt);
    for (sp_prompt, 0..) |*t, i| t.* = @intCast((i * 29 + 7) % VOCAB);

    var c_sp_sync: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 20, &.{
        .prompt = qwen4.vtable.Span(u32).of(sp_prompt),
        .max_tokens = 8,
        .logprobs = 1,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_sp_sync), .event = SyncCol.onEvent }).isOk());
    c_sp_sync.waitDone(io);
    try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastPlainPipelinedStepsForTest(eh));

    var c_sp_pipe: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 21, &.{
        .prompt = qwen4.vtable.Span(u32).of(sp_prompt),
        .max_tokens = 8,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_sp_pipe), .event = SyncCol.onEvent }).isOk());
    c_sp_pipe.waitDone(io);
    try testing.expectEqual(@as(u64, 7), qwen4.engine_entry.lastPlainPipelinedStepsForTest(eh));
    try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastPlainDiscardedStepsForTest(eh));
    try testing.expectEqualSlices(u32, c_sp_sync.toks[0..8], c_sp_pipe.toks[0..8]);

    // 5. EOS mid-stream discard -> follow-up same chat + new chat on the same engine handle!
    const eos_tok = c_sync.toks[5];
    const eos_arr = [_]u32{eos_tok};
    var exp_eos_len: usize = 0;
    while (exp_eos_len < 12 and c_sync.toks[exp_eos_len] != eos_tok) : (exp_eos_len += 1) {}
    var c_eos: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 30, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .eos = qwen4.vtable.Span(u32).of(&eos_arr),
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_eos), .event = SyncCol.onEvent }).isOk());
    c_eos.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.stop, c_eos.reason);
    try testing.expectEqual(exp_eos_len, c_eos.len);
    try testing.expectEqualSlices(u32, c_sync.toks[0..exp_eos_len], c_eos.toks[0..c_eos.len]);
    if (exp_eos_len > 0) {
        try testing.expectEqual(@as(u64, 1), qwen4.engine_entry.lastPlainDiscardedStepsForTest(eh));
    }

    // Reused same chat right after EOS discard -> bit-exact!
    var c_same: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 31, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_same), .event = SyncCol.onEvent }).isOk());
    c_same.waitDone(io);
    try testing.expectEqualSlices(u32, c_sync.toks[0..12], c_same.toks[0..12]);

    // Brand-new chat with a different prompt right after EOS discard -> bit-exact vs sync!
    var prompt2: [20]u32 = undefined;
    for (&prompt2, 0..) |*t, i| t.* = @intCast((i * 53 + 19) % VOCAB);
    var c_p2_sync: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 32, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt2),
        .max_tokens = 8,
        .logprobs = 1,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_p2_sync), .event = SyncCol.onEvent }).isOk());
    c_p2_sync.waitDone(io);

    var c_p2_pipe: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 33, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt2),
        .max_tokens = 8,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_p2_pipe), .event = SyncCol.onEvent }).isOk());
    c_p2_pipe.waitDone(io);
    try testing.expectEqualSlices(u32, c_p2_sync.toks[0..8], c_p2_pipe.toks[0..8]);

    // 6. Mid-stream cancel & non-cancel sink `.stop` -> drain & clean follow-up!
    var c_cancel: SyncCol = .{
        .stop_after = 4,
        .cancel_on_stop = true,
        .eng_vt = &eng,
        .eh = eh,
    };
    try testing.expect(eng.submit.?(eh, 40, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_cancel), .event = SyncCol.onEvent }).isOk());
    c_cancel.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.cancelled, c_cancel.reason);
    try testing.expectEqual(@as(usize, 4), c_cancel.len);
    try testing.expectEqual(@as(u64, 1), qwen4.engine_entry.lastPlainDiscardedStepsForTest(eh));

    var c_sink_stop: SyncCol = .{ .stop_after = 4, .cancel_on_stop = false };
    try testing.expect(eng.submit.?(eh, 41, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_sink_stop), .event = SyncCol.onEvent }).isOk());
    c_sink_stop.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.stop, c_sink_stop.reason);
    try testing.expectEqual(@as(usize, 4), c_sink_stop.len);
    try testing.expectEqual(@as(u64, 1), qwen4.engine_entry.lastPlainDiscardedStepsForTest(eh));

    // Clean follow-up matches baseline 12/12!
    var c_post_cancel: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 42, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_post_cancel), .event = SyncCol.onEvent }).isOk());
    c_post_cancel.waitDone(io);
    try testing.expectEqualSlices(u32, c_sync.toks[0..12], c_post_cancel.toks[0..12]);

    // 7. R2 `ToolGateState` parity:
    //    7a. Mid-stream `think_end` -> forced opener -> resume 1-token-ahead.
    const opener_mid = [_]u32{ 111, 222 };
    const think_end_tok = c_sync.toks[4];
    const tg_mid: qwen4.engine_entry.ToolGate = .{ .opener = qwen4.vtable.Span(u32).of(&opener_mid), .names = .{}, .think_end = think_end_tok };
    var c_tg_mid_sync: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 50, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .logprobs = 1,
        .no_drafts = true,
        .tool_gate = &tg_mid,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_tg_mid_sync), .event = SyncCol.onEvent }).isOk());
    c_tg_mid_sync.waitDone(io);

    var c_tg_mid_pipe: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 51, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .tool_gate = &tg_mid,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_tg_mid_pipe), .event = SyncCol.onEvent }).isOk());
    c_tg_mid_pipe.waitDone(io);
    try testing.expectEqual(@as(usize, 12), c_tg_mid_pipe.len);
    try testing.expect(qwen4.engine_entry.lastPlainPipelinedStepsForTest(eh) > 0);
    try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastPlainDiscardedStepsForTest(eh));
    try testing.expectEqualSlices(u32, c_tg_mid_sync.toks[0..12], c_tg_mid_pipe.toks[0..12]);

    //    7b. `think_end == no_token` (gate replaces initial tokens directly, then resumes pipelining).
    const opener_start = [_]u32{ 333, 444 };
    const tg_start: qwen4.engine_entry.ToolGate = .{ .opener = qwen4.vtable.Span(u32).of(&opener_start), .names = .{}, .think_end = qwen4.engine_entry.no_token };
    var c_tg_start_sync: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 52, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .logprobs = 1,
        .no_drafts = true,
        .tool_gate = &tg_start,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_tg_start_sync), .event = SyncCol.onEvent }).isOk());
    c_tg_start_sync.waitDone(io);

    var c_tg_start_pipe: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 53, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .tool_gate = &tg_start,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_tg_start_pipe), .event = SyncCol.onEvent }).isOk());
    c_tg_start_pipe.waitDone(io);
    try testing.expectEqual(@as(usize, 12), c_tg_start_pipe.len);
    try testing.expect(qwen4.engine_entry.lastPlainPipelinedStepsForTest(eh) > 0);
    try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastPlainDiscardedStepsForTest(eh));
    try testing.expectEqualSlices(u32, c_tg_start_sync.toks[0..12], c_tg_start_pipe.toks[0..12]);

    //    7c. `think_end == c_sync.toks[0]` (prefill token triggers forcing immediately) + 1-token opener.
    const opener_one = [_]u32{555};
    const tg_t0: qwen4.engine_entry.ToolGate = .{ .opener = qwen4.vtable.Span(u32).of(&opener_one), .names = .{}, .think_end = c_sync.toks[0] };
    var c_tg_t0_sync: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 54, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .logprobs = 1,
        .no_drafts = true,
        .tool_gate = &tg_t0,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_tg_t0_sync), .event = SyncCol.onEvent }).isOk());
    c_tg_t0_sync.waitDone(io);

    var c_tg_t0_pipe: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 55, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 12,
        .no_drafts = true,
        .tool_gate = &tg_t0,
        .sampling = .{ .temperature = 0.0, .seed = 1, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_tg_t0_pipe), .event = SyncCol.onEvent }).isOk());
    c_tg_t0_pipe.waitDone(io);
    try testing.expectEqual(@as(usize, 12), c_tg_t0_pipe.len);
    try testing.expect(qwen4.engine_entry.lastPlainPipelinedStepsForTest(eh) > 0);
    try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastPlainDiscardedStepsForTest(eh));
    try testing.expectEqualSlices(u32, c_tg_t0_sync.toks[0..12], c_tg_t0_pipe.toks[0..12]);

    // 8. Non-greedy sampling falls back to today's synchronous path (`pipelined == 0`).
    var c_samp: SyncCol = .{};
    try testing.expect(eng.submit.?(eh, 60, &.{
        .prompt = qwen4.vtable.Span(u32).of(&prompt),
        .max_tokens = 8,
        .no_drafts = true,
        .sampling = .{ .temperature = 0.7, .top_k = 20, .top_p = 0.95, .seed = 1234, .seeded = true },
    }, .{ .ctx = @ptrCast(&c_samp), .event = SyncCol.onEvent }).isOk());
    c_samp.waitDone(io);
    try testing.expectEqual(qwen4.engine_entry.Reason.length, c_samp.reason);
    try testing.expectEqual(@as(usize, 8), c_samp.len);
    try testing.expectEqual(@as(u64, 0), qwen4.engine_entry.lastPlainPipelinedStepsForTest(eh));
}
