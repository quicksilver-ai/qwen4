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
    \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
    \\"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":4,"ngram_vocab_size_base":65536},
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

test "issue14 P1: vtable.rewind_slot via Ledger refuses 0 < new_len < seq_len without moving seq_len" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const opened = try openMockVtable(&tmp, 512, 2);
    defer opened.vt.close.?(opened.handle);

    var sl: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 1, 2, 3 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &sl, &cached).isOk());
    defer opened.vt.free_slot.?(opened.handle, sl, 0, 0);
    const s0: u32 = @intCast(sl);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0).usable);
    try testing.expectEqual(@as(u32, 64), try qwen4.vtable.advanceSlotForTest(opened.handle, s0, 64));

    // Partial rewinds strictly between 0 and seq_len are refused fail-closed.
    for ([_]u32{ 1, 16, 32, 63 }) |mid| {
        try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, opened.vt.rewind_slot.?(opened.handle, sl, mid).code);
        const snap = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0);
        try testing.expectEqual(@as(u32, 64), snap.seq_len);
        try testing.expect(snap.usable);
    }
    // Past seq_len is refused.
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, opened.vt.rewind_slot.?(opened.handle, sl, 65).code);
    try testing.expectEqual(@as(u32, 64), qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0).seq_len);
    // Current position is a no-op; 0 performs a full reset.
    try testing.expect(opened.vt.rewind_slot.?(opened.handle, sl, 64).isOk());
    try testing.expectEqual(@as(u32, 64), qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0).seq_len);
    try testing.expect(opened.vt.rewind_slot.?(opened.handle, sl, 0).isOk());
    const snap0 = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0);
    try testing.expectEqual(@as(u32, 0), snap0.seq_len);
    try testing.expect(snap0.usable);
}

test "issue14 P2: vtable.rewind_slot refuses partial rewind at non-zero seq_len and leaves slot intact" {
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

    // Advance slot to seq_len = 8 through the single-owner engine transition so partial rewind
    // exercises the real `0 < new_len < seq_len` refusal path (trunk returned `.ok` and mutated
    // seq_len to 4!).
    try testing.expectEqual(@as(u32, 8), try qwen4.vtable.advanceSlotForTest(opened.handle, @intCast(slot), 8));

    const rw_mid = opened.vt.rewind_slot.?(opened.handle, slot, 4);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, rw_mid.code);
    try testing.expect(std.mem.indexOf(u8, rw_mid.whySlice(), "partial rewind") != null);
    const snap_mid = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(slot));
    try testing.expectEqual(@as(u32, 8), snap_mid.seq_len);
    try testing.expect(snap_mid.usable);

    // Rewind past seq_len is refused with `.failed` and leaves seq_len unchanged.
    const rw_past = opened.vt.rewind_slot.?(opened.handle, slot, 9);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, rw_past.code);
    const snap_past = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(slot));
    try testing.expectEqual(@as(u32, 8), snap_past.seq_len);
    try testing.expect(snap_past.usable);

    // Rewind to current position (8) is a no-op; rewind to 0 resets cleanly to 0.
    try testing.expect(opened.vt.rewind_slot.?(opened.handle, slot, 8).isOk());
    try testing.expectEqual(@as(u32, 8), qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(slot)).seq_len);

    try testing.expect(opened.vt.rewind_slot.?(opened.handle, slot, 0).isOk());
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
    exec.pending_plain = .{ null, null };
    exec.pending_plain_len = 0;
    exec.pending_batched = null;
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
    exec.pending_plain = .{ null, null };
    exec.pending_plain_len = 0;
    exec.pending_batched = null;
    exec.group_captures = null;
    exec.slot_states = &slots;
    exec.dflash2_slots = &.{};

    // Even with kv_pos == 0 and dirty == false, rewindSlotState(0, 0) MUST zero primary GDN buffers
    // and reset gdn_buf_idx to 0 (write-only alt GDN and logits_f32 memsets are skipped per qwen4#70).
    try exec.rewindSlotState(0, 0);
    for (gdn_pri) |v| try testing.expectEqual(@as(f32, 0.0), v);
    for (conv_pri) |v| try testing.expectEqual(@as(u16, 0), v);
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

    const s0 = try eng.ledger.open();
    defer _ = eng.ledger.end(s0, 0, null) catch {};
    var toks60: [60]i32 = @splat(1);
    const l60 = try eng.ledger.bind(1, &.{.{ .seq = s0, .append = 60, .tokens = &toks60 }}, .{});
    try eng.ledger.complete(l60, .ok);

    // Overflowing delta MUST refuse BEFORE mutating or poisoning the Ledger sequence!
    var toks5: [5]i32 = @splat(1);
    try testing.expectError(error.SequenceTooLong, eng.ledger.bind(1, &.{.{ .seq = s0, .append = 5, .tokens = &toks5 }}, .{}));
    try testing.expectEqual(@as(u32, 60), try eng.ledger.seqLen(s0));
    try testing.expect((try eng.ledger.seqState(s0)) == .live);

    // Exact fit (60 + 4 == 64) still succeeds.
    var toks4: [4]i32 = @splat(1);
    const l4 = try eng.ledger.bind(1, &.{.{ .seq = s0, .append = 4, .tokens = &toks4 }}, .{});
    try eng.ledger.complete(l4, .ok);
    try testing.expectEqual(@as(u32, 64), try eng.ledger.seqLen(s0));
    try testing.expect((try eng.ledger.seqState(s0)) == .live);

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

test "issue14 P8: SlotDataflowState.applyGdnPingPongFlip tracks heterogeneous ping-pong vs in-place GDN layers independently" {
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

    // Step 1: mixed pack with 3 GDN layers — layers 0 and 2 wrote alt, layer 1 updated in place.
    // Exercise the real production `EncodedForwardMeta.markGdnWroteAlt` + `gdnWroteAltSlice` +
    // `SlotDataflowState.applyGdnPingPongFlip` + `SlotDataflowState.gdnBufIdx` helpers.
    var meta1: qwen4.routes.forward_dataflow.EncodedForwardMeta = .{ .gdn_idx = 3 };
    meta1.markGdnWroteAlt(0);
    meta1.markGdnWroteAlt(2);
    slot_state.applyGdnPingPongFlip(meta1.gdnWroteAltSlice());

    // A global scalar `u1` flip (trunk) would have flipped layer 1 to `1`, corrupting its next read!
    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(0));
    try testing.expectEqual(@as(u1, 0), slot_state.gdnBufIdx(1));
    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(2));
    try testing.expectEqual(@as(u1, 0), slot_state.gdnBufIdx(3));

    // Step 2: only layer 1 writes alt; layers 0 and 2 update in place and stay at `1`, while
    // layer 1 flips `0 -> 1`.
    var meta2: qwen4.routes.forward_dataflow.EncodedForwardMeta = .{ .gdn_idx = 3 };
    meta2.markGdnWroteAlt(1);
    slot_state.applyGdnPingPongFlip(meta2.gdnWroteAltSlice());

    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(0));
    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(1));
    try testing.expectEqual(@as(u1, 1), slot_state.gdnBufIdx(2));

    // Step 3: all 3 layers write alt -> all 3 wrap cleanly back to `0`.
    var meta3: qwen4.routes.forward_dataflow.EncodedForwardMeta = .{ .gdn_idx = 3 };
    meta3.markGdnWroteAlt(0);
    meta3.markGdnWroteAlt(1);
    meta3.markGdnWroteAlt(2);
    slot_state.applyGdnPingPongFlip(meta3.gdnWroteAltSlice());

    try testing.expectEqual(@as(u1, 0), slot_state.gdnBufIdx(0));
    try testing.expectEqual(@as(u1, 0), slot_state.gdnBufIdx(1));
    try testing.expectEqual(@as(u1, 0), slot_state.gdnBufIdx(2));
}

test "issue14 P9: single-owner Ledger + vtable refuses rewind(pos) when slot is unusable after failed step" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const opened = try openMockVtable(&tmp, 512, 1);
    defer opened.vt.close.?(opened.handle);

    var sl: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 1, 2, 3 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &sl, &cached).isOk());
    defer opened.vt.free_slot.?(opened.handle, sl, 0, 0);
    const s0: u32 = @intCast(sl);

    try testing.expectEqual(@as(u32, 40), try qwen4.vtable.advanceSlotForTest(opened.handle, s0, 40));

    // Poison slot via failed step -> unusable at seq_len == 40.
    try qwen4.vtable.poisonSlotForTest(opened.handle, s0);
    const snap_bad = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0);
    try testing.expect(!snap_bad.usable);
    try testing.expectEqual(@as(u32, 40), snap_bad.seq_len);

    // Even a no-op rewind to current pos (40) or a new step MUST be refused while unusable!
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, opened.vt.rewind_slot.?(opened.handle, sl, 40).code);
    var out_row: ?[]const f32 = null;
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, qwen4.vtable.decodeStepSlice(opened.handle, s0, 1, &out_row).code);

    // Only rewind(0) (or free_slot) is accepted and restores usability at position 0.
    try testing.expect(opened.vt.rewind_slot.?(opened.handle, sl, 0).isOk());
    const snap_ok = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0);
    try testing.expect(snap_ok.usable);
    try testing.expectEqual(@as(u32, 0), snap_ok.seq_len);

    // After full reset, normal steps work again.
    try testing.expectEqual(@as(u32, 12), try qwen4.vtable.advanceSlotForTest(opened.handle, s0, 12));
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0).usable);
}

test "issue14 N3: >128 GDN layers refused fail-closed at engine open, vtable open, and MetalExecutor state planning" {
    const io = std.Io.Threaded.global_single_threaded.io();
    // 172 layers with full_attention_interval=4 => 43 full-attention + 129 GDN layers (> 128).
    const OVER_GDN_CONFIG_JSON =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":172,
        \\"full_attention_interval":4,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"eos_token_id":248044},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    // Exact boundary: 170 layers with full_attention_interval=4 => 42 full-attention + 128 GDN layers (== 128).
    const EXACT_128_GDN_CONFIG_JSON =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":170,
        \\"full_attention_interval":4,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"eos_token_id":248044},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;

    var tmp_over = testing.tmpDir(.{});
    defer tmp_over.cleanup();
    try tmp_over.dir.writeFile(io, .{ .sub_path = "config.json", .data = OVER_GDN_CONFIG_JSON });
    var over_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const over_dir_len = try tmp_over.dir.realPathFile(io, ".", &over_path_buf);

    try testing.expectError(error.TooManyGdnLayers, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = over_path_buf[0..over_dir_len],
        .context_window = 512,
        .max_concurrent = 1,
    }));

    var dummy_ctx: u8 = 0;
    const host: qwen4.vtable.Host = .{
        .ctx = @ptrCast(&dummy_ctx),
        .log = DummyHost.log,
        .wake = DummyHost.wake,
    };
    const open_args: qwen4.vtable.Open = .{
        .model_dir = qwen4.vtable.Str.of(over_path_buf[0..over_dir_len]),
        .model_type = qwen4.vtable.Str.of("qwen4_moe"),
        .config_json = qwen4.vtable.Str.of(OVER_GDN_CONFIG_JSON),
        .context = 512,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    const vt = qwen4.vtable.loadVtableV3();
    var info: qwen4.vtable.QsModelInfo = .{};
    var verdict: qwen4.vtable.Verdict = .{};
    try testing.expect(vt.open.?(&open_args, &info, &verdict) == null);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, verdict.code);
    try testing.expect(std.mem.indexOf(u8, verdict.whySlice(), "GDN layers") != null);

    // MetalExecutor state planning also refuses >128 GDN layers directly.
    const bad_spec: qwen4.metal_executor.SlotStateSpec = .{
        .max_concurrent = 1,
        .gdn_layers = qwen4.routes.forward_dataflow.SlotDataflowState.MAX_GDN_LAYERS + 1,
        .full_attn_layers = 1,
        .use_gdn_pingpong = true,
        .gdn_hv = 32,
        .gdn_dk = 128,
        .conv_hist = 3,
        .gdn_qkv_dim = 8192,
        .num_key_value_heads = 2,
        .kv_cap = 512,
        .head_dim = 256,
        .qsa_pool_blocks = 128,
        .qsa_hd = 128,
        .qsa_blk_sz = 4,
        .has_ple_layer = false,
        .ple_state_len = 1,
        .ple_c_tot = 2048,
        .vocab_size = 248320,
    };
    try testing.expectError(error.TooManyGdnLayers, qwen4.metal_executor.planStateArenaBytes(testing.allocator, bad_spec));

    // Exact 128 GDN layers succeeds.
    var tmp_ok = testing.tmpDir(.{});
    defer tmp_ok.cleanup();
    try tmp_ok.dir.writeFile(io, .{ .sub_path = "config.json", .data = EXACT_128_GDN_CONFIG_JSON });
    var ok_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const ok_dir_len = try tmp_ok.dir.realPathFile(io, ".", &ok_path_buf);
    var eng_ok = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = ok_path_buf[0..ok_dir_len],
        .context_window = 512,
        .max_concurrent = 1,
    });
    defer eng_ok.close();
    try testing.expectEqual(@as(u32, 128), eng_ok.summary.gdn_layers);
}

test "issue14 N4: vtable.decode_step refuses duplicate slots in same batch upfront without poisoning slot" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const opened = try openMockVtable(&tmp, 512, 2);
    defer opened.vt.close.?(opened.handle);

    var sl0: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 1, 2, 3 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &sl0, &cached).isOk());
    defer opened.vt.free_slot.?(opened.handle, sl0, 0, 0);

    try testing.expectEqual(@as(u32, 5), try qwen4.vtable.advanceSlotForTest(opened.handle, @intCast(sl0), 5));

    const dup_seqs = [_]u64{ sl0, sl0 };
    const dup_toks = [_]u32{ 7, 8 };
    const logits_buf = try testing.allocator.alloc(f32, 2 * opened.info.vocab_size);
    defer testing.allocator.free(logits_buf);
    var out_len: usize = 999;

    const v_dup = opened.vt.decode_step.?(opened.handle, qwen4.vtable.Span(u64).of(&dup_seqs), qwen4.vtable.Span(u32).of(&dup_toks), logits_buf.ptr, logits_buf.len, &out_len);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, v_dup.code);
    try testing.expect(std.mem.indexOf(u8, v_dup.whySlice(), "duplicate slot") != null);
    try testing.expectEqual(@as(usize, 0), out_len);

    // Slot MUST remain usable at its original seq_len (no poisoning or mutation!).
    const snap = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(sl0));
    try testing.expectEqual(@as(u32, 5), snap.seq_len);
    try testing.expect(snap.usable);
}

test "issue14 N5: poisoned slot recovered via free_slot -> alloc_slot is usable at seq_len == 0" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const opened = try openMockVtable(&tmp, 512, 1);
    defer opened.vt.close.?(opened.handle);

    var sl0: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 10, 20, 30 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &sl0, &cached).isOk());

    // Advance slot and poison it via an aborted mid-step failure.
    try testing.expectEqual(@as(u32, 12), try qwen4.vtable.advanceSlotForTest(opened.handle, @intCast(sl0), 12));
    try qwen4.vtable.poisonSlotForTest(opened.handle, @intCast(sl0));
    const snap_poisoned = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(sl0));
    try testing.expect(!snap_poisoned.usable);
    try testing.expectEqual(@as(u32, 12), snap_poisoned.seq_len);

    // Free poisoned slot and re-allocate: MUST return a clean, usable slot at seq_len == 0!
    opened.vt.free_slot.?(opened.handle, sl0, 0, 0);

    var sl_re: u64 = 99;
    var cached_re: u32 = 99;
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 2, qwen4.vtable.Span(u32).of(&prompt), &hint, &sl_re, &cached_re).isOk());
    defer opened.vt.free_slot.?(opened.handle, sl_re, 0, 0);
    try testing.expectEqual(sl0, sl_re);
    try testing.expectEqual(@as(u32, 0), cached_re);

    const snap_re = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, @intCast(sl_re));
    try testing.expect(snap_re.usable);
    try testing.expectEqual(@as(u32, 0), snap_re.seq_len);
}

test "issue14 P10: Ledger + vtable validates every refusal reason without mutating usable or seq_len" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const opened = try openMockVtable(&tmp, 32, 1);
    defer opened.vt.close.?(opened.handle);

    const p1 = [_]u32{1};
    var out_row: ?[]const f32 = null;
    // Unallocated slot -> failed.
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, qwen4.vtable.prefillSliceAt(opened.handle, 0, &p1, null, false, null, &out_row).code);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, qwen4.vtable.prefillSliceAt(opened.handle, 9, &p1, null, false, null, &out_row).code);

    var sl: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 1, 2, 3 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &sl, &cached).isOk());
    defer opened.vt.free_slot.?(opened.handle, sl, 0, 0);
    const s0: u32 = @intCast(sl);
    _ = try qwen4.vtable.advanceSlotForTest(opened.handle, s0, 20);

    // PositionMismatch -> leaves usable == true, seq_len == 20.
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, qwen4.vtable.prefillSliceAt(opened.handle, s0, &p1, 19, false, null, &out_row).code);
    var snap = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0);
    try testing.expect(snap.usable);
    try testing.expectEqual(@as(u32, 20), snap.seq_len);

    // ContextOverflow (20 + 13 > 32) -> leaves usable == true, seq_len == 20.
    const p13: [13]u32 = @splat(1);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, qwen4.vtable.prefillSliceAt(opened.handle, s0, &p13, 20, false, null, &out_row).code);
    snap = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0);
    try testing.expect(snap.usable);
    try testing.expectEqual(@as(u32, 20), snap.seq_len);

    // Valid pre-GPU config-only refusal (.unsupported) -> STILL leaves usable == true, seq_len == 20!
    const p12: [12]u32 = @splat(1);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.prefillSliceAt(opened.handle, s0, &p12, 20, false, null, &out_row).code);
    snap = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0);
    try testing.expect(snap.usable);
    try testing.expectEqual(@as(u32, 20), snap.seq_len);

    // Poisoning the slot flips usable -> false; subsequent prefill fails closed.
    try qwen4.vtable.poisonSlotForTest(opened.handle, s0);
    snap = qwen4.vtable.slotPositionSnapshotForTest(opened.handle, s0);
    try testing.expect(!snap.usable);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.failed, qwen4.vtable.prefillSliceAt(opened.handle, s0, &p1, 20, false, null, &out_row).code);
}

test "issue14 P11: pre-GPU refusals across vtable and MetalExecutor validators never poison a healthy slot" {
    // Part A: vtable pre-GPU refusals (unsupported, overflow, invalid args) keep slot usable == true.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const opened = try openMockVtable(&tmp, 64, 1);
    defer opened.vt.close.?(opened.handle);

    var sl: u64 = 99;
    var cached: u32 = 99;
    const prompt = [_]u32{ 10, 20, 30 };
    const hint: qwen4.vtable.CacheHint = .{};
    try testing.expect(opened.vt.alloc_slot.?(opened.handle, 1, qwen4.vtable.Span(u32).of(&prompt), &hint, &sl, &cached).isOk());
    defer opened.vt.free_slot.?(opened.handle, sl, 0, 0);
    const slot_u32: u32 = @intCast(sl);
    _ = try qwen4.vtable.advanceSlotForTest(opened.handle, slot_u32, 10);

    const drafts = [_]u32{ 41, 42 };
    var v_rows: [3]?[]const f32 = @splat(null);
    const tree = try qwen4.spec_tree.SpecTree.fromLinearChain(40, &drafts);
    var argmax_buf: [3]u32 = @splat(0);
    var vals_buf: [6]f32 = @splat(0);
    var ids_buf: [6]i32 = @splat(0);
    var out_tree: qwen4.spec_tree.SpecTree = undefined;
    var dec_row: ?[]const f32 = null;
    const verified = [_]u32{ 40, 41 };
    const path = [_]u32{ 0, 1 };

    // Every single pre-GPU refusal below must return `.unsupported` or `.failed` AND keep `usable == true`!
    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.verifyLinearSlice(opened.handle, slot_u32, 40, qwen4.vtable.Span(u32).of(&drafts), &v_rows).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.verifySpeculativeTree(opened.handle, slot_u32, &tree, &argmax_buf).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.verifySpeculativeTreeLogits(opened.handle, slot_u32, &tree, &v_rows).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.verifySpeculativeTreeTopK(opened.handle, slot_u32, &tree, 2, &vals_buf, &ids_buf).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.draftSpeculativeTree(opened.handle, slot_u32, 40, 2, &.{}, &out_tree).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.decodeStepSlice(opened.handle, slot_u32, 40, &dec_row).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.decodeStepTopK(opened.handle, slot_u32, 40, 2, vals_buf[0..2], ids_buf[0..2]).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.commitSpeculative(opened.handle, slot_u32, 1, &verified).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.commitSpeculativeTree(opened.handle, slot_u32, 1, &verified, &path).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.commitAndDraftNextTree(opened.handle, slot_u32, 1, &verified, &path, 41, 2, &.{}, &out_tree).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    var mtp_dbuf: [4]u32 = @splat(0);
    var mtp_vbuf: [5]u32 = @splat(0);
    var mtp_nd: u32 = 99;
    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.commitAndDraftNextMtp(opened.handle, slot_u32, 1, &verified, &path, 41, 2, &mtp_dbuf, &mtp_nd).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);
    try testing.expectEqual(qwen4.vtable.Verdict.Code.unsupported, qwen4.vtable.commitAndDraftVerifyNextMtp(opened.handle, slot_u32, 1, &verified, &path, 41, 2, &mtp_dbuf, &mtp_vbuf, &mtp_nd).code);
    try testing.expect(qwen4.vtable.slotPositionSnapshotForTest(opened.handle, slot_u32).usable);

    // Follow-up `runGreedySpeculativeRound` (0 drafts in config-only) and `rewind_slot(10)` MUST succeed!
    var dbuf: [4]u32 = @splat(0);
    var nd: u32 = 99;
    try testing.expect(qwen4.vtable.runGreedySpeculativeRound(opened.handle, slot_u32, 40, 4, &dbuf, &argmax_buf, &nd).isOk());
    try testing.expectEqual(@as(u32, 0), nd);
    try testing.expect(opened.vt.rewind_slot.?(opened.handle, sl, 10).isOk());

    // Part B: MetalExecutor pre-GPU validators refuse every reason cleanly without mutating kv_pos or dirty.
    var logits_storage = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const logits_t = try qs.Tensor.initContiguous(@ptrCast(&logits_storage), 0, @ptrCast(&logits_storage), &.{4}, .float32);
    var slots = [_]qwen4.routes.forward_dataflow.SlotDataflowState{.{
        .gdn_states = &.{},
        .gdn_conv_states = &.{},
        .kv_k_caches = &.{},
        .kv_v_caches = &.{},
        .qsa_k_pools = &.{},
        .kv_pos = 2046,
        .dirty = false,
        .logits_f32 = logits_t,
        .verify_capture = .{
            .gdn_pk = &.{},
            .gdn_pv = &.{},
            .gdn_pg = &.{},
            .gdn_conv_in = &.{},
            .attn_cand_k = &.{},
            .attn_cand_v = &.{},
            .attn_cand_kraw = &.{},
            .active_kv_pos = 2046,
            .active_len = 3,
            .gdn_replay_valid = true,
        },
    }};
    var exec: qwen4.metal_executor.MetalExecutor = undefined;
    exec.active_route = .oq4e;
    exec.verify_ready = true;
    exec.context_window = 16384;
    exec.slot_states = &slots;
    exec.pending_batched = null;
    exec.dflash2 = null;
    exec.dflash2_slots = &.{};
    exec.weights.mtp = null;
    exec.weights.lm_head = .{ .bf16 = undefined };
    var layers = [_]qwen4.model_weights.LayerTensors{undefined};
    layers[0].moe.experts = .{ .hint8 = undefined };
    exec.weights.layers = &layers;
    exec.cfg = .{};
    exec.cfg.qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 };
    const chain = struct {
        fn of(rows: usize) qwen4.spec_tree.SpecTree {
            const toks: [8]u32 = @splat(41);
            return qwen4.spec_tree.SpecTree.fromLinearChain(40, toks[0 .. rows - 1]) catch unreachable;
        }
    }.of;

    // Both HINT8 and oQ4e share one rule (`step_kernels.maxDraft`): dense up to 2051 tokens,
    // so at kv_pos=2046 a draft of 4 ends at 2051 and a draft of 5 crosses -> VerifyUnsupported pre-GPU!
    for ([_]qwen4.route.ActiveRoute{ .hint8, .oq4e }) |rt| {
        exec.active_route = rt;
        try exec.validateVerifyLinear(0, 4);
        try exec.validateVerifyTree(0, &chain(5), 5, null, null, null);
        try testing.expectError(error.VerifyUnsupported, exec.validateVerifyLinear(0, 5));
        try testing.expectError(error.VerifyUnsupported, exec.validateVerifyTree(0, &chain(6), 6, null, null, null));
    }
    // Only oQ4e has no kernels for a branching tree.
    const branching = try qwen4.spec_tree.SpecTree.fromNodes(&.{ 40, 41, 42 }, &.{ -1, 0, 0 });
    exec.active_route = .hint8;
    try exec.validateVerifyTree(0, &branching, 3, null, null, null);
    exec.active_route = .oq4e;
    try testing.expectError(error.VerifyUnsupported, exec.validateVerifyTree(0, &branching, 3, null, null, null));
    // Past the 2051 boundary (`kv_pos = 2051`, sparse), oQ4e allows full 7-draft linear verify with zero artificial cap.
    slots[0].kv_pos = 2051;
    try exec.validateVerifyLinear(0, 7);
    slots[0].kv_pos = 2046;
    // verify_ready=false -> VerifyUnsupported.
    exec.verify_ready = false;
    try testing.expectError(error.VerifyUnsupported, exec.validateVerifyLinear(0, 1));
    try testing.expectError(error.VerifyUnsupported, exec.validateVerifyTree(0, &chain(2), 2, null, null, null));
    try testing.expectError(error.VerifyUnsupported, exec.validateGreedySpeculativeRound(0, 2, 2, 3));
    exec.verify_ready = true;
    // Tree verify crossing boundary -> VerifyUnsupported; bad shape -> InvalidShape.
    try testing.expectError(error.VerifyUnsupported, exec.validateVerifyTree(0, &chain(6), 6, null, null, null));
    try testing.expectError(error.InvalidShape, exec.validateVerifyTree(0, &chain(1), 1, null, null, null));
    try testing.expectError(error.InvalidShape, exec.validateVerifyTree(0, &chain(2), 1, null, null, null));
    // Draft speculative tree without DFlash2 -> UnsupportedDFlash2Geometry.
    try testing.expectError(error.UnsupportedDFlash2Geometry, exec.validateDraftSpeculativeTree(0));
    // Commit non-sequential path on oQ4e -> VerifyUnsupported; bad count -> InvalidAcceptedCount.
    const bad_path = [_]u32{ 0, 2 };
    try testing.expectError(error.VerifyUnsupported, exec.validateCommitSpeculative(0, 1, &verified, &bad_path));
    try testing.expectError(error.InvalidAcceptedCount, exec.validateCommitSpeculative(0, 5, &verified, null));
    // Missing verify_capture -> VerifyUnsupported / NoActiveVerifyCapture.
    slots[0].verify_capture = null;
    try testing.expectError(error.VerifyUnsupported, exec.validateVerifyLinear(0, 1));
    try testing.expectError(error.NoActiveVerifyCapture, exec.validateVerifyTree(0, &chain(2), 2, null, null, null));
    try testing.expectError(error.NoActiveVerifyCapture, exec.validateCommitSpeculative(0, 1, &verified, null));

    // Zero mutation across all pre-GPU refusals!
    try testing.expectEqual(@as(u32, 2046), slots[0].kv_pos);
    try testing.expect(!slots[0].dirty);
}
