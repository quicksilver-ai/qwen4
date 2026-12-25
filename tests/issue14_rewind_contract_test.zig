// SPDX-License-Identifier: Apache-2.0
//! Single-owner slot position, usability, rewind refusal, and per-layer GDN ping-pong contract
//! tests for `quicksilver-ai/qwen4#14` (all 9 failing paths covered without requiring a GPU).

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const qs = @import("quicksilver");

const HINT8_CONFIG_JSON =
    \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
    \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"eos_token_id":248044,
    \\"ple_layer_ids":[2],"ngram_size":5,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
    \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
;

const DummyHost = struct {
    fn log(_: *anyopaque, _: *const qwen4.vtable.LogMsg) callconv(.c) void {}
    fn wake(_: *anyopaque) callconv(.c) void {}
};

fn openMockVtable(
    tmp: *std.testing.TmpDir,
    context: u32,
    max_concurrent: u32,
) !struct {
    vt: qwen4.vtable.QsModelVtable,
    handle: *anyopaque,
    info: qwen4.vtable.QsModelInfo,
} {
    const io = std.Io.Threaded.global_single_threaded.io();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{
        .ctx = @ptrCast(&dummy_ctx),
        .log = DummyHost.log,
        .wake = DummyHost.wake,
    };
    const open_args: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(path_buf[0..dir_len]),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(HINT8_CONFIG_JSON),
        .context = context,
        .max_concurrent = max_concurrent,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    const vt = qwen4.vtable.loadVtableV3();
    var info: qwen4.vtable.QsModelInfo = .{};
    var verdict: qwen4.vtable.Verdict = .{};
    const handle = vt.open.?(&open_args, &info, &verdict) orelse return error.TestUnexpectedResult;
    try testing.expect(verdict.isOk());
    return .{ .vt = vt, .handle = handle, .info = info };
}

test "issue14 P1: engine.rewindSlot refuses 0 < new_len < seq_len without moving seq_len" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);

    var eng = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = path_buf[0..dir_len],
        .context_window = 512,
        .max_concurrent = 2,
    });
    defer eng.close();

    const s0 = try eng.allocSlot(1);
    try testing.expect(eng.slots[s0].usable);
    try testing.expectEqual(@as(u32, 64), try eng.advanceSlot(s0, 64));

    // Partial rewinds strictly between 0 and seq_len are refused fail-closed.
    for ([_]u32{ 1, 16, 32, 63 }) |mid| {
        try testing.expectError(error.InvalidRewindLength, eng.rewindSlot(s0, mid));
        try testing.expectEqual(@as(u32, 64), eng.slots[s0].seq_len);
        try testing.expect(eng.slots[s0].usable);
    }
    // Past seq_len is refused.
    try testing.expectError(error.InvalidRewindLength, eng.rewindSlot(s0, 65));
    try testing.expectEqual(@as(u32, 64), eng.slots[s0].seq_len);
    // Current position is a no-op; 0 performs a full reset.
    try eng.rewindSlot(s0, 64);
    try testing.expectEqual(@as(u32, 64), eng.slots[s0].seq_len);
    try eng.rewindSlot(s0, 0);
    try testing.expectEqual(@as(u32, 0), eng.slots[s0].seq_len);
    try testing.expect(eng.slots[s0].usable);
}

test "issue14 P2: vtable.rewind_slot refuses partial rewind and leaves slot intact" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const opened = try openMockVtable(&tmp, 512, 2);
    defer opened.vt.close.?(opened.handle);

    var slot: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 1, 2, 3 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &slot, &cached).isOk());
    defer opened.vt.free_slot.?(opened.handle, slot, 0, 0);

    // Simulate a slot at position 0: rewind(0) OK, rewind(1) refused.
    try testing.expect(opened.vt.rewind_slot.?(opened.handle, slot, 0).isOk());
    const rw_past = opened.vt.rewind_slot.?(opened.handle, slot, 1);
    try testing.expect(!rw_past.isOk());
    const snap0 = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(slot));
    try testing.expectEqual(@as(u32, 0), snap0.seq_len);
    try testing.expect(snap0.usable);
}

test "issue14 P3: MetalExecutor.rewindSlotState refuses partial rewind without mutating kv_pos or QSA" {
    var logits_storage = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const logits_t = try qs.Tensor.initContiguous(@ptrCast(&logits_storage), 0, @ptrCast(&logits_storage), &.{4}, .float32);
    var gdn_rec_storage = [_]f32{ 1.25, -2.5, 3.75, -4.0 };
    const gdn_rec_raw = try qs.Tensor.initContiguous(@ptrCast(&gdn_rec_storage), 0, @ptrCast(&gdn_rec_storage), &.{ 1, 1, 2, 2 }, .float32);
    var gdn_states = [_]@import("qwen4").quickweights.GdnStateDvDk{.{ .raw = gdn_rec_raw }};
    var gdn_conv_storage = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080 };
    var gdn_conv_states = [_]qs.Tensor{try qs.Tensor.initContiguous(@ptrCast(&gdn_conv_storage), 0, @ptrCast(&gdn_conv_storage), &.{ 1, 2, 2 }, .bfloat16)};
    var qsa_nb = [_]u32{512};
    var qsa_tl = [_]u32{3};
    var slots = [_]qwen4.routes.forward_dataflow.SlotDataflowState{.{
        .gdn_states = &gdn_states,
        .gdn_conv_states = &gdn_conv_states,
        .gdn_buf_idx = @splat(1),
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .qsa_k_raw_tails = &.{},
        .qsa_k_tail_lens = &qsa_tl,
        .qsa_nb_cached = &qsa_nb,
        .ple_conv_state = null,
        .ple_conv_valid = true,
        .ple_prev_toks = .{ 11, 22, 33, 44, 0, 0, 0, 0 },
        .ple_prev_valid = true,
        .kv_pos = 2051,
        .dirty = true,
        .logits_f32 = logits_t,
    }};
    var df2_slots = [_]qwen4.drafter_dflash2.DFlash2SlotState{.{
        .ring_cap = 2048,
        .sliding_window = 2048,
        .head = 7,
        .ctx_len = 512,
        .base_pos = 1539,
        .pending_append_rows = 12,
        .pending_append_first_pos = 2051,
    }};
    var exec: qwen4.metal_executor.MetalExecutor = undefined;
    exec.cfg = std.mem.zeroes(qwen4.config.Config);
    exec.cfg.qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 };
    exec.slot_states = &slots;
    exec.dflash2_slots = &df2_slots;

    // Partial rewind MUST fail closed and leave kv_pos, QSA, GDN, PLE, and DFlash2 untouched!
    try testing.expectError(error.UnsupportedPartialRewind, exec.rewindSlotState(0, 1024));
    try testing.expectEqual(@as(u32, 2051), slots[0].kv_pos);
    try testing.expectEqual(@as(u32, 512), qsa_nb[0]);
    try testing.expectEqual(@as(u32, 3), qsa_tl[0]);
    try testing.expectEqual(@as(u1, 1), slots[0].gdn_buf_idx[0]);
    try testing.expectEqual(@as(f32, 1.25), gdn_rec_storage[0]);
    try testing.expect(slots[0].ple_conv_valid);
    try testing.expectEqual(@as(u32, 512), df2_slots[0].ctx_len);

    // Rewind past kv_pos is refused; rewind to kv_pos is a no-op.
    try testing.expectError(error.InvalidRewindLength, exec.rewindSlotState(0, 2052));
    try exec.rewindSlotState(0, 2051);
    try testing.expectEqual(@as(u32, 2051), slots[0].kv_pos);
}

test "issue14 P4: vtable.prefill refuses pos_offset != slot position without poisoning slot" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const opened = try openMockVtable(&tmp, 512, 1);
    defer opened.vt.close.?(opened.handle);

    var slot: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 10, 20, 30 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &slot, &cached).isOk());
    defer opened.vt.free_slot.?(opened.handle, slot, 0, 0);

    // Slot is at position 0; calling prefill with pos_offset=5 MUST refuse with position mismatch,
    // NOT "config-only unsupported", and MUST keep the slot usable and at seq_len=0!
    var out_len: usize = 999;
    const v_bad = opened.vt.prefill.?(opened.handle, slot, qwen4.vtable.Span(u32).of(&prompt), 5, false, null, 0, &out_len);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_bad.code);
    try testing.expect(std.mem.indexOf(u8, v_bad.whySlice(), "pos_offset") != null);
    try testing.expectEqual(@as(usize, 0), out_len);

    const snap = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(slot));
    try testing.expectEqual(@as(u32, 0), snap.seq_len);
    try testing.expect(snap.usable);
}

test "issue14 P5: failed step marks slot unusable and refuses all non-reset calls until rewind(0)" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const opened = try openMockVtable(&tmp, 512, 1);
    defer opened.vt.close.?(opened.handle);

    var slot: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 10, 20, 30 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &slot, &cached).isOk());
    defer opened.vt.free_slot.?(opened.handle, slot, 0, 0);

    // Simulate a step that began and failed before commit (usable -> false).
    try qwen4.vtable.poisonSlotForTest(opened.handle, @intCast(slot));
    try testing.expect(!qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(slot)).usable);

    // Prefill, decode_step, draft_step, and verify_step MUST ALL refuse while unusable!
    var out_len: usize = 0;
    const v_pf = opened.vt.prefill.?(opened.handle, slot, qwen4.vtable.Span(u32).of(&prompt), 0, false, null, 0, &out_len);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_pf.code);
    try testing.expect(std.mem.indexOf(u8, v_pf.whySlice(), "unusable") != null);

    const seqs = [_]u64{slot};
    const toks = [_]u32{42};
    const logits_buf = try testing.allocator.alloc(f32, opened.info.vocab_size);
    defer testing.allocator.free(logits_buf);
    const v_dec = opened.vt.decode_step.?(opened.handle, qwen4.vtable.Span(u64).of(&seqs), qwen4.vtable.Span(u32).of(&toks), logits_buf.ptr, logits_buf.len, &out_len);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_dec.code);
    try testing.expect(std.mem.indexOf(u8, v_dec.whySlice(), "unusable") != null);

    var draft_out: [4]u32 = @splat(0);
    var n_draft: u32 = 99;
    const v_dr = opened.vt.draft_step.?(opened.handle, slot, 42, 4, &draft_out, null, &n_draft);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_dr.code);
    try testing.expect(std.mem.indexOf(u8, v_dr.whySlice(), "unusable") != null);

    const v_ver = opened.vt.verify_step.?(opened.handle, slot, 42, qwen4.vtable.Span(u32).of(draft_out[0..1]), logits_buf.ptr, logits_buf.len, &out_len);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_ver.code);
    try testing.expect(std.mem.indexOf(u8, v_ver.whySlice(), "unusable") != null);

    // Full reset via rewind_slot(0) MUST succeed and restore usability!
    try testing.expect(opened.vt.rewind_slot.?(opened.handle, slot, 0).isOk());
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(slot)).usable);
}

test "issue14 P6: rewindSlotState(0) forces full GPU reset even when kv_pos == 0 and dirty == false" {
    var logits_storage = [_]f32{ 9.0, -3.0, 2.0, 1.0 };
    const logits_t = try qs.Tensor.initContiguous(@ptrCast(&logits_storage), 0, @ptrCast(&logits_storage), &.{4}, .float32);
    var gdn_pri = [_]f32{ 5.0, -6.0, 7.0, -8.0 };
    var gdn_alt = [_]f32{ -1.5, 2.5, -3.5, 4.5 };
    var gdn_states = [_]@import("qwen4").quickweights.GdnStateDvDk{.{
        .raw = try qs.Tensor.initContiguous(@ptrCast(&gdn_pri), 0, @ptrCast(&gdn_pri), &.{ 1, 1, 2, 2 }, .float32),
    }};
    var gdn_states_alt = [_]@import("qwen4").quickweights.GdnStateDvDk{.{
        .raw = try qs.Tensor.initContiguous(@ptrCast(&gdn_alt), 0, @ptrCast(&gdn_alt), &.{ 1, 1, 2, 2 }, .float32),
    }};
    var conv_pri = [_]u16{ 0x3f80, 0x4000 };
    var conv_alt = [_]u16{ 0x4040, 0x4080 };
    var gdn_conv_states = [_]qs.Tensor{try qs.Tensor.initContiguous(@ptrCast(&conv_pri), 0, @ptrCast(&conv_pri), &.{ 1, 2 }, .bfloat16)};
    var gdn_conv_alt = [_]qs.Tensor{try qs.Tensor.initContiguous(@ptrCast(&conv_alt), 0, @ptrCast(&conv_alt), &.{ 1, 2 }, .bfloat16)};
    var qsa_nb = [_]u32{3};
    var qsa_tl = [_]u32{2};

    var slots = [_]qwen4.routes.forward_dataflow.SlotDataflowState{.{
        .gdn_states = &gdn_states,
        .gdn_conv_states = &gdn_conv_states,
        .gdn_states_alt = &gdn_states_alt,
        .gdn_conv_states_alt = &gdn_conv_alt,
        .gdn_buf_idx = @splat(1),
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .qsa_k_raw_tails = &.{},
        .qsa_k_tail_lens = &qsa_tl,
        .qsa_nb_cached = &qsa_nb,
        .ple_conv_state = null,
        .ple_conv_valid = true,
        .ple_prev_valid = true,
        .kv_pos = 0,
        .dirty = false,
        .logits_f32 = logits_t,
    }};
    var exec: qwen4.metal_executor.MetalExecutor = undefined;
    exec.cfg = std.mem.zeroes(qwen4.config.Config);
    exec.slot_states = &slots;
    exec.dflash2_slots = &.{};

    // Even with kv_pos == 0 and dirty == false, rewindSlotState(0, 0) MUST zero primary AND alt buffers!
    try exec.rewindSlotState(0, 0);
    for (gdn_pri) |v| try testing.expectEqual(@as(f32, 0.0), v);
    for (gdn_alt) |v| try testing.expectEqual(@as(f32, 0.0), v);
    for (conv_pri) |v| try testing.expectEqual(@as(u16, 0), v);
    for (conv_alt) |v| try testing.expectEqual(@as(u16, 0), v);
    for (logits_storage) |v| try testing.expectEqual(@as(f32, 0.0), v);
    try testing.expectEqual(@as(u1, 0), slots[0].gdn_buf_idx[0]);
    try testing.expectEqual(@as(u32, 0), qsa_nb[0]);
    try testing.expectEqual(@as(u32, 0), qsa_tl[0]);
    try testing.expect(!slots[0].ple_conv_valid);
    try testing.expect(!slots[0].ple_prev_valid);
}

test "issue14 P7: upfront context overflow refusal leaves slot healthy; batch decode rejects poisoned slot upfront" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);

    var eng = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = path_buf[0..dir_len],
        .context_window = 64,
        .max_concurrent = 2,
    });
    defer eng.close();

    const s0 = try eng.allocSlot(1);
    _ = try eng.advanceSlot(s0, 60);

    // Overflowing delta MUST refuse BEFORE marking slot unusable!
    try testing.expectError(error.ContextOverflow, eng.beginStep(s0, 60, 5));
    try testing.expect(eng.slots[s0].usable);
    try testing.expectEqual(@as(u32, 60), eng.slots[s0].seq_len);

    // Exact fit (60 + 4 == 64) still succeeds.
    try eng.beginStep(s0, 60, 4);
    try testing.expect(!eng.slots[s0].usable);
    try testing.expectEqual(@as(u32, 64), try eng.commitStep(s0, 4));
    try testing.expect(eng.slots[s0].usable);

    // Multi-slot cDecodeStep batch: if slot 1 is poisoned, the batch refuses BEFORE touching slot 0!
    var tmp_vt = testing.tmpDir(.{});
    defer tmp_vt.cleanup();
    const opened = try openMockVtable(&tmp_vt, 64, 2);
    defer opened.vt.close.?(opened.handle);
    var sl0: u64 = 0;
    var sl1: u64 = 0;
    var cached: u32 = 0;
    const hint: qwen4.vtable.CacheHint = .{};
    const p = [_]u32{1};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&p), &hint, &sl0, &cached).isOk());
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 2, qwen4.vtable.Span(u32).of(&p), &hint, &sl1, &cached).isOk());
    defer opened.vt.free_slot.?(opened.handle, sl0, 0, 0);
    defer opened.vt.free_slot.?(opened.handle, sl1, 0, 0);
    try qwen4.vtable.poisonSlotForTest(opened.handle, @intCast(sl1));

    const batch_seqs = [_]u64{ sl0, sl1 };
    const batch_toks = [_]u32{ 7, 8 };
    const logits_buf = try testing.allocator.alloc(f32, 2 * opened.info.vocab_size);
    defer testing.allocator.free(logits_buf);
    var out_len: usize = 0;
    const v_batch = opened.vt.decode_step.?(opened.handle, qwen4.vtable.Span(u64).of(&batch_seqs), qwen4.vtable.Span(u32).of(&batch_toks), logits_buf.ptr, logits_buf.len, &out_len);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_batch.code);
    try testing.expect(std.mem.indexOf(u8, v_batch.whySlice(), "unusable") != null);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(sl0)).usable);
}

test "issue14 P8: per-layer gdn_buf_idx tracks heterogeneous ping-pong vs in-place GDN layers independently" {
    var dummy_f32 = [_]f32{0.0};
    const dummy_t = try qs.Tensor.initContiguous(@ptrCast(&dummy_f32), 0, @ptrCast(&dummy_f32), &.{1}, .float32);
    var slot_state: qwen4.routes.forward_dataflow.SlotDataflowState = .{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .logits_f32 = dummy_t,
    };

    // Simulate a mixed pack with 3 GDN layers: layers 0 and 2 write alt, layer 1 updates in-place.
    var wrote_alt: [128]bool = @splat(false);
    wrote_alt[0] = true;
    wrote_alt[1] = false;
    wrote_alt[2] = true;
    for (0..3) |gi| {
        if (wrote_alt[gi]) slot_state.gdn_buf_idx[gi] ^= 1;
    }

    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(0));
    try testing.expectEqual(@as(u1, 0), slot_state.gdnBufIdx(1));
    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(2));

    // Second step: only layer 1 now writes alt; layers 0 and 2 stay at 1 while layer 1 flips to 1.
    wrote_alt = @splat(false);
    wrote_alt[1] = true;
    for (0..3) |gi| {
        if (wrote_alt[gi]) slot_state.gdn_buf_idx[gi] ^= 1;
    }
    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(0));
    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(1));
    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(2));
}

test "issue14 P9: single-owner state machine refuses rewind(pos) when slot is unusable after failed step" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CONFIG_JSON });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);

    var eng = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = path_buf[0..dir_len],
        .context_window = 512,
        .max_concurrent = 1,
    });
    defer eng.close();

    const s0 = try eng.allocSlot(1);
    _ = try eng.advanceSlot(s0, 40);

    // Start a step of 10 tokens and abort (never commit).
    try eng.beginStep(s0, 40, 10);
    try testing.expect(!eng.slots[s0].usable);
    try testing.expectEqual(@as(u32, 40), eng.slots[s0].seq_len);

    // Even a no-op rewind to current pos (40) or a new step MUST be refused while unusable!
    try testing.expectError(error.SlotUnusable, eng.planRewind(s0, 40));
    try testing.expectError(error.SlotUnusable, eng.rewindSlot(s0, 40));
    try testing.expectError(error.SlotUnusable, eng.beginStep(s0, 40, 1));

    // Only rewind(0) (or freeSlot) is accepted and restores usability at position 0.
    try testing.expectEqual(qwen4.engine.RewindAction.full_reset, try eng.planRewind(s0, 0));
    try eng.rewindSlot(s0, 0);
    try testing.expect(eng.slots[s0].usable);
    try testing.expectEqual(@as(u32, 0), eng.slots[s0].seq_len);

    // After full reset, normal steps work again.
    try eng.beginStep(s0, 0, 12);
    try testing.expectEqual(@as(u32, 12), try eng.commitStep(s0, 12));
    try testing.expect(eng.slots[s0].usable);
}
