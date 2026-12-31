// SPDX-License-Identifier: Apache-2.0
//! End-to-end engine lifecycle tests for `quicksilver-ai/qwen4`:
//! real temp model dirs for `hint8` & `oq4e`, route selection, fail-closed cross-route/budget/JSON
//! refusals, slot pool lifecycle (`alloc`/`advance`/`rewind`/`free`), and telemetry gates.

const std = @import("std");
const qwen4 = @import("qwen4");
const quickengine_abi = @import("quickengine_abi");

const testing = std.testing;

const HINT8_CONFIG_JSON =
    \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
    \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
    \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],
    \\"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":1000,"make_ngram_vocab_size_divisible_by":512,
    \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512},
    \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
;

const OQ4E_CONFIG_JSON =
    \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
    \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
    \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,
    \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
    \\"num_nextn_predict_layers":1},
    \\"quantization":{"group_size":64,"bits":4}}
;

test "engine: opens hint8 and oq4e model dirs, enforces fail-closed pins/budgets, and manages slots cleanly" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp_hint8 = testing.tmpDir(.{});
    defer tmp_hint8.cleanup();
    try tmp_hint8.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });

    var tmp_oq4e = testing.tmpDir(.{});
    defer tmp_oq4e.cleanup();
    try tmp_oq4e.dir.writeFile(io, .{ .sub_path = "config.json", .data = OQ4E_CONFIG_JSON });

    const dir_hint8 = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{tmp_hint8.sub_path});
    defer testing.allocator.free(dir_hint8);
    const dir_oq4e = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{tmp_oq4e.sub_path});
    defer testing.allocator.free(dir_oq4e);

    // 1. Probe check
    const p_h8 = qwen4.engine.Engine.probeConfigJson(testing.allocator, HINT8_CONFIG_JSON);
    try testing.expect(p_h8.supported);
    try testing.expectEqual(qwen4.route.PackFormat.hint8, p_h8.pack_format);

    const p_oq = qwen4.engine.Engine.probeConfigJson(testing.allocator, OQ4E_CONFIG_JSON);
    try testing.expect(p_oq.supported);
    try testing.expectEqual(qwen4.route.PackFormat.oq4e, p_oq.pack_format);

    const p_bad = qwen4.engine.Engine.probeConfigJson(testing.allocator, "{\"model_type\":\"llama\"}");
    try testing.expect(!p_bad.supported);

    // 2. Open HINT8 pack (auto + pinned hint8), refuse pinned oq4e + unknown options key
    var eng_h8 = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_hint8,
        .options_json = "{\"route\":\"hint8\"}",
        .context_window = 16384,
        .max_concurrent = 2,
    });
    defer eng_h8.close();
    try testing.expectEqual(qwen4.route.ActiveRoute.hint8, eng_h8.active_route);
    try testing.expect(eng_h8.ple_ngram != null);
    try testing.expectEqualStrings("nax_int8_moe_hint4l_g16_decode_bf16", eng_h8.layerPlan(2, false).mlp_or_moe_graph);

    try testing.expectError(error.RoutePackMismatch, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_hint8,
        .options_json = "{\"route\":\"oq4e\"}",
    }));
    try testing.expectError(error.UnknownOptionKey, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_hint8,
        .options_json = "{\"route\":\"hint8\",\"bad\":1}",
    }));

    // 3. Open oQ4e pack (auto -> oq4e), refuse pinned hint8
    var eng_oq = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_oq4e,
        .options_json = "",
        .context_window = 16384,
        .max_concurrent = 2,
    });
    defer eng_oq.close();
    try testing.expectEqual(qwen4.route.ActiveRoute.oq4e, eng_oq.active_route);
    try testing.expect(eng_oq.ple_ngram == null);
    try testing.expectEqualStrings("nax_bf16_q4_g64_row_inv_bf16", eng_oq.layerPlan(2, false).qkv_graph);
    try testing.expectEqualStrings("nax_bf16_sigtab_swiglu_bf16", eng_oq.layerPlan(2, false).epilogue_graph);

    try testing.expectError(error.RoutePackMismatch, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_oq4e,
        .options_json = "{\"route\":\"hint8\"}",
    }));

    // 4. Slot lifecycle (alloc up to max_concurrent=2, reject 3rd, advance, refuse partial rewind, reset to 0, free & reuse)
    const s0 = try eng_h8.allocSlot(101);
    const s1 = try eng_h8.allocSlot(102);
    try testing.expect(s0 != s1);
    try testing.expectError(error.NoFreeSlots, eng_h8.allocSlot(103));
    try testing.expectEqual(@as(u32, 64), try eng_h8.advanceSlot(s0, 64));
    // Partial rewind (0 < new_len < seq_len) is refused fail-closed without moving seq_len (qwen4#14).
    try testing.expectError(error.InvalidRewindLength, eng_h8.rewindSlot(s0, 32));
    try testing.expectEqual(@as(u32, 64), eng_h8.slots[s0].seq_len);
    // Rewind to current position is a no-op; rewind past seq_len is refused; rewind to 0 resets.
    try eng_h8.rewindSlot(s0, 64);
    try testing.expectEqual(@as(u32, 64), eng_h8.slots[s0].seq_len);
    try testing.expectError(error.InvalidRewindLength, eng_h8.rewindSlot(s0, 80));
    try eng_h8.rewindSlot(s0, 0);
    try testing.expectEqual(@as(u32, 0), eng_h8.slots[s0].seq_len);
    try testing.expect(eng_h8.slots[s0].usable);
    try eng_h8.freeSlot(s0);
    const s2 = try eng_h8.allocSlot(104);
    try testing.expectEqual(s0, s2);
    try eng_h8.freeSlot(s1);
    try eng_h8.freeSlot(s2);
}

test "engine: fails closed on malformed generation_config.json while allowing missing file" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });
    try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = "{not-valid-json" });

    const dir_path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer testing.allocator.free(dir_path);

    try testing.expectError(error.ConfigRefused, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
    }));
}

test "engine: prefill_chunk defaults to 512 without weights, respects recipe option, clamps to context, and fails closed on bad values" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });

    const dir_path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer testing.allocator.free(dir_path);

    // Unset -> default 512
    var e_def = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .context_window = 32768,
    });
    defer e_def.close();
    try testing.expectEqual(@as(u32, 512), e_def.prefill_chunk);

    // Explicit prefill_chunk = 18432
    var e_18k = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .options_json = "{\"route\":\"hint8\",\"prefill_chunk\":18432}",
        .context_window = 32768,
    });
    defer e_18k.close();
    try testing.expectEqual(@as(u32, 18432), e_18k.prefill_chunk);

    // Chunk > context clamps to context (not an error)
    var e_clamp = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .options_json = "{\"prefill_chunk\":18432}",
        .context_window = 4096,
    });
    defer e_clamp.close();
    try testing.expectEqual(@as(u32, 4096), e_clamp.prefill_chunk);

    // Invalid prefill_chunk (negative / string / unknown key) fails closed
    try testing.expectError(error.InvalidPrefillChunkValue, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .options_json = "{\"prefill_chunk\":-1}",
    }));
    try testing.expectError(error.InvalidPrefillChunkValue, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .options_json = "{\"prefill_chunk\":\"8192\"}",
    }));
}

test "engine: #42 generational handle retirement, double-close idempotency, concurrent close/readers, and vtable snapshot coherence" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });

    const dir_path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer testing.allocator.free(dir_path);

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const DummySink = struct {
        fn event(_: *anyopaque, _: u64, _: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            return .go;
        }
    };
    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const sink: qwen4.engine_entry.Sink = .{ .ctx = @ptrCast(&dummy_ctx), .event = DummySink.event };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir_path),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(HINT8_CONFIG_JSON),
        .context = 1024,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };

    const eng = qwen4.engine_entry.loadEngineV2();
    const prompt = [_]u32{ 1, 2, 3, 4 };

    // 1. Open h1, verify live queries, close h1, open h2, verify stale h1 refuses & double-close never affects h2.
    var info1: qwen4.engine_entry.Info = .{};
    var v1: qwen4.engine_entry.Verdict = .{};
    const h1 = eng.open.?(&open_req, &info1, &v1) orelse return error.TestUnexpectedResult;
    try testing.expect(v1.isOk());

    // The folder has no weights, so the model holds no planned memory (#176).
    var mem1: qwen4.engine_entry.Memory = .{ .active = 9, .cache = 9, .peak = 9 };
    eng.memory.?(h1, &mem1);
    try testing.expectEqual(@as(u64, 0), mem1.active + mem1.cache + mem1.peak);

    var rbuf: [1024]u8 = undefined;
    const rlen1 = eng.report_json.?(h1, .metrics, &rbuf, rbuf.len);
    try testing.expect(rlen1 > 0);
    try testing.expect(std.mem.indexOf(u8, rbuf[0..rlen1], "\"active_slots\":0") != null);

    eng.close.?(h1);

    var info2: qwen4.engine_entry.Info = .{};
    var v2: qwen4.engine_entry.Verdict = .{};
    const h2 = eng.open.?(&open_req, &info2, &v2) orelse return error.TestUnexpectedResult;
    defer eng.close.?(h2);
    try testing.expect(v2.isOk());

    // Stale h1 must be retired across generation reuse: double-close is a no-op and all queries fail closed.
    eng.close.?(h1);
    const v_stale = eng.submit.?(h1, 1, &.{ .prompt = qwen4.vtable.Span(u32).of(&prompt), .max_tokens = 2 }, sink);
    try testing.expectEqual(qwen4.engine_entry.Verdict.Code.failed, v_stale.code);
    eng.cancel.?(h1, 1);

    var st_stale: qwen4.engine_entry.Status = .{ .running = 9, .waiting = 9 };
    eng.status.?(h1, &st_stale);
    try testing.expectEqual(@as(u32, 0), st_stale.running);
    try testing.expectEqual(@as(u32, 0), st_stale.waiting);

    var mem_stale: qwen4.engine_entry.Memory = .{ .active = 9, .cache = 9, .peak = 9 };
    eng.memory.?(h1, &mem_stale);
    try testing.expectEqual(@as(u64, 0), mem_stale.peak);
    try testing.expectEqual(@as(usize, 0), eng.report_json.?(h1, .props, &rbuf, rbuf.len));

    // h2 must remain live and intact.
    try testing.expect(eng.report_json.?(h2, .props, &rbuf, rbuf.len) > 0);
    eng.close.?(h2);

    // 2. Concurrent readers + competing closers stress across 12 open/close generations.
    const ReaderCtx = struct {
        eng: qwen4.engine_entry.Engine,
        handle: *anyopaque,
        sink: qwen4.engine_entry.Sink,
        prompt: []const u32,
        stop: *std.atomic.Value(bool),
        bad_snap: *std.atomic.Value(u32),
        tid: u64,
        fn run(ctx: @This()) void {
            var iter: u64 = 1;
            var jbuf: [1024]u8 = undefined;
            while (!ctx.stop.load(.acquire)) : (iter += 1) {
                var st: qwen4.engine_entry.Status = .{};
                ctx.eng.status.?(ctx.handle, &st);
                var mem: qwen4.engine_entry.Memory = .{};
                ctx.eng.memory.?(ctx.handle, &mem);
                if (mem.peak != 0 and mem.active + mem.cache != mem.peak) {
                    _ = ctx.bad_snap.fetchAdd(1, .acq_rel);
                }
                const n = ctx.eng.report_json.?(ctx.handle, .metrics, &jbuf, jbuf.len);
                if (n > 0 and n <= jbuf.len) {
                    if (std.mem.indexOf(u8, jbuf[0..n], "\"active_slots\":") == null) {
                        _ = ctx.bad_snap.fetchAdd(1, .acq_rel);
                    }
                }
                if ((iter & 7) == 0) {
                    const req_id = (ctx.tid << 32) | iter;
                    _ = ctx.eng.submit.?(ctx.handle, req_id, &.{
                        .prompt = qwen4.vtable.Span(u32).of(ctx.prompt),
                        .max_tokens = 1,
                    }, ctx.sink);
                    ctx.eng.cancel.?(ctx.handle, req_id);
                }
            }
        }
    };

    var bad_snap: std.atomic.Value(u32) = .init(0);
    for (0..12) |_| {
        var inf: qwen4.engine_entry.Info = .{};
        var ov: qwen4.engine_entry.Verdict = .{};
        const h = eng.open.?(&open_req, &inf, &ov) orelse return error.TestUnexpectedResult;
        try testing.expect(ov.isOk());

        var stop_flag: std.atomic.Value(bool) = .init(false);
        var readers: [4]std.Thread = undefined;
        for (&readers, 0..) |*th, idx| {
            th.* = try std.Thread.spawn(.{}, ReaderCtx.run, .{ReaderCtx{
                .eng = eng,
                .handle = h,
                .sink = sink,
                .prompt = &prompt,
                .stop = &stop_flag,
                .bad_snap = &bad_snap,
                .tid = @intCast(idx + 1),
            }});
        }

        // Competing concurrent close calls on the same handle while readers hammer it.
        const c2 = try std.Thread.spawn(.{}, struct {
            fn closeFn(e: qwen4.engine_entry.Engine, handle: *anyopaque) void {
                e.close.?(handle);
            }
        }.closeFn, .{ eng, h });
        eng.close.?(h);
        c2.join();

        stop_flag.store(true, .release);
        for (&readers) |th| th.join();
    }
    try testing.expectEqual(@as(u32, 0), bad_snap.load(.acquire));

    // 3. Direct QsModelVtable snapshot coherence under concurrent alloc_slot/free_slot churn.
    const vt = qwen4.vtable.loadVtableV3();
    var minfo: qwen4.vtable.QsModelInfo = .{};
    var mv: qwen4.vtable.Verdict = .{};
    const mh = vt.open.?(&open_req, &minfo, &mv) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh);
    try testing.expect(mv.isOk());

    var vt_stop: std.atomic.Value(bool) = .init(false);
    var vt_bad: std.atomic.Value(u32) = .init(0);
    const vt_reader = try std.Thread.spawn(.{}, struct {
        fn run(vtable: qwen4.vtable.QsModelVtable, handle: *anyopaque, stop: *std.atomic.Value(bool), bad: *std.atomic.Value(u32)) void {
            var jbuf: [1024]u8 = undefined;
            while (!stop.load(.acquire)) {
                var mem: qwen4.vtable.Memory = .{};
                vtable.memory_stats.?(handle, &mem);
                if (mem.active + mem.cache != mem.peak) {
                    _ = bad.fetchAdd(1, .acq_rel);
                }
                const n = vtable.report_json.?(handle, .metrics, &jbuf, jbuf.len);
                if (n == 0 or n > jbuf.len or
                    (std.mem.indexOf(u8, jbuf[0..n], "\"active_slots\":0") == null and
                        std.mem.indexOf(u8, jbuf[0..n], "\"active_slots\":1") == null))
                {
                    _ = bad.fetchAdd(1, .acq_rel);
                }
            }
        }
    }.run, .{ vt, mh, &vt_stop, &vt_bad });

    const cache_hint: qwen4.vtable.CacheHint = .{};
    for (0..2000) |i| {
        var seq: u64 = 0;
        var cached: u32 = 0;
        try testing.expect(vt.alloc_slot.?(mh, @intCast(i + 1), qwen4.vtable.Span(u32).of(&prompt), &cache_hint, &seq, &cached).isOk());
        vt.free_slot.?(mh, seq, 0, 0);
    }
    vt_stop.store(true, .release);
    vt_reader.join();
    try testing.expectEqual(@as(u32, 0), vt_bad.load(.acquire));
}

test "engine_entry quicksilver#1627: a second open is refused while a model is open, and a failed open or a close allows the next" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });

    const dir_path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer testing.allocator.free(dir_path);

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const good_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir_path),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(HINT8_CONFIG_JSON),
        .context = 1024,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };
    var bad_req = good_req;
    bad_req.options_json = qwen4.vtable.Str.of("{\"route\":\"oq4e\"}");
    var next_req = good_req;
    next_req.context = 2048;

    const eng = qwen4.engine_entry.loadEngineV2();
    var info: qwen4.engine_entry.Info = .{};
    var v: qwen4.engine_entry.Verdict = .{};

    // The open that fails inside the model gives its place back.
    try testing.expect(eng.open.?(&bad_req, &info, &v) == null);
    try testing.expect(std.mem.indexOf(u8, v.whySlice(), "already runs a model") == null);

    const first = eng.open.?(&good_req, &info, &v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(first);
    try testing.expectEqual(@as(u32, 1024), info.context_window);

    const expectRefused = struct {
        fn check(e: *const qwen4.engine_entry.Engine, req: *const qwen4.vtable.Open) !void {
            var i: qwen4.engine_entry.Info = .{};
            var why: qwen4.engine_entry.Verdict = .{};
            if (e.open.?(req, &i, &why)) |second| {
                e.close.?(second);
                return error.SecondModelOpened;
            }
            try testing.expectEqual(qwen4.engine_entry.Verdict.Code.failed, why.code);
            try testing.expectEqualStrings("this process already runs a model; start another process for the second one", why.whySlice());
        }
    }.check;

    // The refusal comes before the options are read, and the open model keeps running.
    for ([_]*const qwen4.vtable.Open{ &next_req, &bad_req }) |req| try expectRefused(&eng, req);
    // A closed model reports nothing.
    var report: [1024]u8 = undefined;
    try testing.expect(eng.report_json.?(first, .props, &report, report.len) > 0);

    eng.close.?(first);
    const next = eng.open.?(&next_req, &info, &v) orelse return error.TestUnexpectedResult;
    defer eng.close.?(next);
    try testing.expectEqual(@as(u32, 2048), info.context_window);

    // A late second close of the first model does not free the place of the next one.
    eng.close.?(first);
    try expectRefused(&eng, &good_req);
}

/// The close tests that every engine passes. The folder has no weights, so `finished` is the only event that every
/// request gets.
const CloseTest = quickengine_abi.CloseContract(quickengine_abi.engine_abi, struct {
    pub const engine = qwen4.engine_entry.makeQwen4EngineTable();
    pub const worker_event: qwen4.engine_entry.EventKind = .finished;
    var host_ctx: u8 = 0;

    fn log(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
    fn wake(_: *anyopaque) callconv(.c) void {}

    pub fn open() ?*anyopaque {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON }) catch return null;
        var path_buf: [64]u8 = undefined;
        const dir_path = std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path}) catch return null;
        const host: qwen4.vtable.Host = .{ .ctx = &host_ctx, .log = log, .wake = wake };
        const req: qwen4.vtable.Open = .{
            .model_dir = qwen4.vtable.Str.of(dir_path),
            .model_type = qwen4.vtable.Str.of("qwen4_moe"),
            .config_json = qwen4.vtable.Str.of(HINT8_CONFIG_JSON),
            .context = 1024,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\"}"),
            .host = &host,
        };
        var info: qwen4.engine_entry.Info = .{};
        var v: qwen4.engine_entry.Verdict = .{};
        return engine.open.?(&req, &info, &v);
    }
});

test "engine_entry #251 secondCloseWaits: a second close waits until the first one has finished" {
    try CloseTest.secondCloseWaits();
}

test "engine_entry #251 closeInCancelCallback: close from the callback of a cancelled waiting request" {
    try CloseTest.closeInCancelCallback();
}

test "engine_entry #251 closeOnWorker: close from a callback on the worker thread" {
    try CloseTest.closeOnWorker();
}

test "engine_entry #251 closeOnWorkerWithWaiting: close from a callback on the worker thread while other requests wait" {
    try CloseTest.closeOnWorkerWithWaiting();
}

test "engine_entry #51: submit refuses prompt of exact context_window tokens even when max_tokens == 0" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const dir_path = path_buf[0..dir_len];

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const DummySink = struct {
        fn event(_: *anyopaque, _: u64, _: *const qwen4.engine_entry.Event) callconv(.c) qwen4.engine_entry.Action {
            return .go;
        }
    };
    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const sink: qwen4.engine_entry.Sink = .{ .ctx = @ptrCast(&dummy_ctx), .event = DummySink.event };
    const ctx_win: u32 = 1024;
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir_path),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(HINT8_CONFIG_JSON),
        .context = ctx_win,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };

    const eng = qwen4.engine_entry.loadEngineV2();
    var info: qwen4.engine_entry.Info = .{};
    var v_open: qwen4.engine_entry.Verdict = .{};
    const h = eng.open.?(&open_req, &info, &v_open) orelse return error.TestUnexpectedResult;
    defer eng.close.?(h);
    try testing.expect(v_open.isOk());
    try testing.expectEqual(ctx_win, info.context_window);

    const exact_prompt = try testing.allocator.alloc(u32, ctx_win);
    defer testing.allocator.free(exact_prompt);
    for (exact_prompt, 0..) |*t, i| t.* = @intCast((i % 100) + 1);

    // Kills the `p_slice.len >= context_window` -> `>` mutant: with `max_tokens == 0`,
    // `p_slice.len + max_tokens <= context_window` would pass unless the strict `>=` guard fires.
    const v_exact_zero = eng.submit.?(h, 1, &.{
        .prompt = qwen4.vtable.Span(u32).of(exact_prompt),
        .max_tokens = 0,
    }, sink);
    try testing.expectEqual(qwen4.engine_entry.Verdict.Code.too_large, v_exact_zero.code);
}

test "vtable #14+#78: prefillAllLogitsSlice enforces slot-state, context overflow, mid-step poison, and rewind(0) recovery" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const dir_path = path_buf[0..dir_len];

    const DummyHost = struct {
        fn log(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    const DummySink = struct {
        fn onRows(_: *anyopaque, _: usize, _: usize, _: []const f32) anyerror!void {}
    };
    const MockExec = struct {
        fail_with: ?qwen4.metal_executor.ExecutorError = null,
        calls: u32 = 0,
        fn run(ctx: *anyopaque, _: u32, _: []const u32, _: qwen4.vtable.PromptLogitsSink) qwen4.metal_executor.ExecutorError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            if (self.fail_with) |err| return err;
        }
    };

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{ .ctx = @ptrCast(&dummy_ctx), .log = DummyHost.log, .wake = DummyHost.wake };
    const row_sink: qwen4.vtable.PromptLogitsSink = .{ .ctx = @ptrCast(&dummy_ctx), .on_rows = DummySink.onRows };
    const open_req: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(dir_path),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(HINT8_CONFIG_JSON),
        .context = 16,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = qwen4.vtable.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };

    const vt = qwen4.vtable.loadVtableV3();
    var info: qwen4.vtable.QsModelInfo = .{};
    var ov: qwen4.vtable.Verdict = .{};
    const mh = vt.open.?(&open_req, &info, &ov) orelse return error.TestUnexpectedResult;
    defer vt.close.?(mh);
    try testing.expect(ov.isOk());

    var sl: u64 = 99;
    var cached: u32 = 99;
    const prompt4 = [_]u32{ 1, 2, 3, 4 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(vt.alloc_slot.?(mh, 1, qwen4.vtable.Span(u32).of(&prompt4), &hint, &sl, &cached).isOk());
    defer vt.free_slot.?(mh, sl, 0, 0);
    const slot_u32: u32 = @intCast(sl);

    // 1. Invalid slot and empty token span refuse fail-closed without mutating live slot.
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, qwen4.vtable.prefillAllLogitsSlice(mh, slot_u32 + 1, &prompt4, row_sink).code);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, qwen4.vtable.prefillAllLogitsSlice(mh, slot_u32, &.{}, row_sink).code);

    // 2. Successful beginStep -> exec -> commitStep advances seq_len and keeps slot usable.
    var mock_exec: MockExec = .{};
    try testing.expect(qwen4.vtable.prefillAllLogitsWithExecForTest(mh, slot_u32, &prompt4, @ptrCast(&mock_exec), MockExec.run, row_sink).isOk());
    try testing.expectEqual(@as(u32, 1), mock_exec.calls);
    const snap_ok = qwen4.vtable.slotPositionSnapshotForTest(mh, slot_u32);
    try testing.expectEqual(@as(u32, 4), snap_ok.seq_len);
    try testing.expect(snap_ok.usable);

    // 3. Upfront context overflow refuses BEFORE executing or poisoning the slot (seq_len=4, ctx=16, delta=13).
    const prompt13: [13]u32 = @splat(9);
    const v_ovf_direct = qwen4.vtable.prefillAllLogitsSlice(mh, slot_u32, &prompt13, row_sink);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_ovf_direct.code);
    try testing.expect(std.mem.indexOf(u8, v_ovf_direct.whySlice(), "overflow") != null);
    const v_ovf_exec = qwen4.vtable.prefillAllLogitsWithExecForTest(mh, slot_u32, &prompt13, @ptrCast(&mock_exec), MockExec.run, row_sink);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_ovf_exec.code);
    try testing.expectEqual(@as(u32, 1), mock_exec.calls);
    const snap_post_ovf = qwen4.vtable.slotPositionSnapshotForTest(mh, slot_u32);
    try testing.expectEqual(@as(u32, 4), snap_post_ovf.seq_len);
    try testing.expect(snap_post_ovf.usable);

    // 4. Config-only `.unsupported` refusal on a healthy in-bounds slot does NOT poison it.
    const v_unsup = qwen4.vtable.prefillAllLogitsSlice(mh, slot_u32, &prompt4, row_sink);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, v_unsup.code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(mh, slot_u32).usable);

    // 5. Partial rewind (0 < 2 < 4) is refused without moving seq_len or poisoning.
    const v_partial = vt.rewind_slot.?(mh, sl, 2);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, v_partial.code);
    try testing.expectEqual(@as(u32, 4), qwen4.vtable.slotPositionSnapshotForTest(mh, slot_u32).seq_len);

    // 6. Mid-step execution failure (e.g. PromptLogitsSinkFailed) MUST leave the slot poisoned
    //    (usable == false, seq_len unchanged at 4), refusing subsequent prefillAllLogitsSlice,
    //    prefill, and non-zero rewinds until rewind_slot(0)!
    mock_exec.fail_with = error.PromptLogitsSinkFailed;
    const v_fail = qwen4.vtable.prefillAllLogitsWithExecForTest(mh, slot_u32, &prompt4, @ptrCast(&mock_exec), MockExec.run, row_sink);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_fail.code);
    try testing.expectEqual(@as(u32, 2), mock_exec.calls);
    const snap_poisoned = qwen4.vtable.slotPositionSnapshotForTest(mh, slot_u32);
    try testing.expect(!snap_poisoned.usable);
    try testing.expectEqual(@as(u32, 4), snap_poisoned.seq_len);

    // While poisoned, prefillAllLogitsSlice MUST fail with "unusable" (NOT config-only `.unsupported`)!
    const v_poisoned = qwen4.vtable.prefillAllLogitsSlice(mh, slot_u32, &prompt4, row_sink);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_poisoned.code);
    try testing.expect(std.mem.indexOf(u8, v_poisoned.whySlice(), "unusable") != null);

    // No-op rewind to current pos (4) is also refused while poisoned.
    const v_rw4 = vt.rewind_slot.?(mh, sl, 4);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_rw4.code);
    try testing.expect(std.mem.indexOf(u8, v_rw4.whySlice(), "unusable") != null);

    // Only rewind_slot(0) recovers usability at seq_len == 0, unblocking subsequent steps!
    try testing.expect(vt.rewind_slot.?(mh, sl, 0).isOk());
    const snap_reset = qwen4.vtable.slotPositionSnapshotForTest(mh, slot_u32);
    try testing.expect(snap_reset.usable);
    try testing.expectEqual(@as(u32, 0), snap_reset.seq_len);

    mock_exec.fail_with = null;
    try testing.expect(qwen4.vtable.prefillAllLogitsWithExecForTest(mh, slot_u32, &prompt4, @ptrCast(&mock_exec), MockExec.run, row_sink).isOk());
    try testing.expectEqual(@as(u32, 4), qwen4.vtable.slotPositionSnapshotForTest(mh, slot_u32).seq_len);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(mh, slot_u32).usable);
}

