// SPDX-License-Identifier: Apache-2.0
//! Tests of the executor's arenas on a real device. They were in `src/metal_executor.zig`, but
//! `zig build test` opens no device (#107). The checks of planned sizes stay there as host tests.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const host_memory = @import("host_memory.zig");
const oq4e_pack_layout = @import("oq4e_pack_layout.zig");
const config = qwen4.config;
const kv_cache = qwen4.kv_cache;
const forward_dataflow = qwen4.routes.forward_dataflow;
const metal_executor = qwen4.metal_executor;
const MAX_STEP_TOKENS = metal_executor.MAX_STEP_TOKENS;
const MAX_PREFILL_CHUNK = metal_executor.MAX_PREFILL_CHUNK;

/// The value at place `i` of the data of a written pack.
fn storedValue(i: usize) u16 {
    return @truncate(i *% 40503);
}

test "vision encoder: each weight is on the GPU with the values of its tensor, from both kinds of pack" {
    const testing = std.testing;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const vision = qwen4.vision_weights;
    const cfg: vision.VisionConfig = .{
        .depth = 2,
        .hidden_size = 8,
        .num_heads = 2,
        .intermediate_size = 12,
        .out_hidden_size = 4,
        .in_channels = 3,
        .temporal_patch_size = 2,
        .patch_size = 8,
        .spatial_merge_size = 2,
        .num_position_embeddings = 9,
    };
    var ctx = try qs.Context.init(a);
    defer ctx.deinit();

    for ([_][]const u8{ "model.visual", "vision_tower" }, [_][]const u8{ "[8,3,2,8,8]", "[8,2,8,8,3]" }, [_]vision.PatchOrder{ .colour_first, .colour_last }) |prefix, patch_shape, order| {
        var header: std.Io.Writer.Allocating = .init(a);
        defer header.deinit();
        var values: usize = 0;
        const Row = struct { []const u8, []const u8, usize };
        try header.writer.writeByte('{');
        for (0..2) |block| for ([_]Row{
            .{ "norm1.weight", "[8]", 8 },
            .{ "norm1.bias", "[8]", 8 },
            .{ "attn.qkv.weight", "[24,8]", 192 },
            .{ "attn.qkv.bias", "[24]", 24 },
            .{ "attn.proj.weight", "[8,8]", 64 },
            .{ "attn.proj.bias", "[8]", 8 },
            .{ "norm2.weight", "[8]", 8 },
            .{ "norm2.bias", "[8]", 8 },
            .{ "mlp.linear_fc1.weight", "[12,8]", 96 },
            .{ "mlp.linear_fc1.bias", "[12]", 12 },
            .{ "mlp.linear_fc2.weight", "[8,12]", 96 },
            .{ "mlp.linear_fc2.bias", "[8]", 8 },
        }) |row| {
            try header.writer.print("\"{s}.blocks.{d}.{s}\":{{\"dtype\":\"BF16\",\"shape\":{s},\"data_offsets\":[{d},{d}]}},", .{ prefix, block, row[0], row[1], 2 * values, 2 * (values + row[2]) });
            values += row[2];
        };
        for ([_]Row{
            .{ "pos_embed.weight", "[9,8]", 72 },
            .{ "patch_embed.proj.weight", patch_shape, 8 * 384 },
            .{ "patch_embed.proj.bias", "[8]", 8 },
            .{ "merger.norm.weight", "[8]", 8 },
            .{ "merger.norm.bias", "[8]", 8 },
            .{ "merger.linear_fc1.weight", "[32,32]", 1024 },
            .{ "merger.linear_fc1.bias", "[32]", 32 },
            .{ "merger.linear_fc2.weight", "[4,32]", 128 },
            .{ "merger.linear_fc2.bias", "[4]", 4 },
        }, 0..) |row, i| {
            try header.writer.print("{s}\"{s}.{s}\":{{\"dtype\":\"BF16\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}", .{ if (i == 0) "" else ",", prefix, row[0], row[1], 2 * values, 2 * (values + row[2]) });
            values += row[2];
        }
        try header.writer.writeByte('}');

        const data = try a.alloc(u16, values);
        defer a.free(data);
        for (data, 0..) |*v, i| v.* = storedValue(i);
        const json = header.written();
        const file = try std.mem.concat(a, u8, &.{ &std.mem.toBytes(std.mem.nativeToLittle(u64, json.len)), json, std.mem.sliceAsBytes(data) });
        defer a.free(file);
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);

        var idx = try qwen4.checkpoint_loader.indexCheckpointDir(a, dir);
        defer idx.deinit();
        var refusal: qwen4.metal_weights.Refusal = .{};
        var plan = try vision.VisionPlan.init(a, &idx, cfg, &refusal);
        defer plan.deinit(a);
        try testing.expectEqual(order, plan.patch_order);

        var arena = try ctx.createArena(@intCast(qwen4.vision_encoder.Weights.arenaBytes(&plan)));
        defer arena.deinit();
        var weights = try qwen4.vision_encoder.Weights.load(a, &arena, &idx, cfg, &plan);
        defer weights.deinit(a);

        const start = 8 + json.len;
        const expectStored = struct {
            fn check(at: usize, rec: qwen4.checkpoint_loader.IndexedTensor, got: []const u16) !void {
                try testing.expectEqual(rec.entry.byteLen(), 2 * got.len);
                for (got, (rec.file_offset - at) / 2..) |v, i| try testing.expectEqual(storedValue(i), v);
            }
            fn affine(at: usize, want: vision.Affine, got: qwen4.vision_encoder.Affine) !void {
                try check(at, want.weight, got.weight.hostSlice(u16).?);
                try check(at, want.bias, got.bias.hostSlice(u16).?);
            }
        };
        for (plan.blocks, weights.blocks) |want, got| {
            inline for (.{ "norm1", "qkv", "proj", "norm2", "fc1", "fc2" }) |part| try expectStored.affine(start, @field(want, part), @field(got, part));
        }
        inline for (.{ "merger_norm", "merger_fc1", "merger_fc2" }) |part| try expectStored.affine(start, @field(plan, part), @field(weights, part));
        try expectStored.check(start, plan.position_table, weights.position_table);
        try expectStored.check(start, plan.patch_embed.bias, weights.patch_embed.bias.hostSlice(u16).?);

        const first = (plan.patch_embed.weight.file_offset - start) / 2;
        const patch = weights.patch_embed.weight.hostSlice(u16).?;
        try testing.expectEqualSlices(i32, &.{ 8, 384 }, weights.patch_embed.weight.shape[0..2]);
        for (0..8) |out| for (0..3) |colour| for (0..128) |pixel| {
            const at = out * 384 + if (order == .colour_first) colour * 128 + pixel else pixel * 3 + colour;
            try testing.expectEqual(storedValue(first + at), patch[out * 384 + colour * 128 + pixel]);
        };
    }
}

test "metal_executor: state and scratch arenas of the 40-layer Qwen4-35B-A3B-HINT4L plan hold their tensors exactly (ctx=32768 chunk=18432)" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const cfg = qwen4.served_model.withServedSizes(.{
        .vocab_size = 248320,
        .num_hidden_layers = 40,
        .max_position_embeddings = 32768,
        .full_attention_interval = 4,
        .has_ple = true,
        .ple_layer_idx = 1,
        .ple_conv_kernel = 4,
        .ple = .{ .ngram_size = 3, .heads_per_ngram = 8, .ngram_vocab_size_base = 1024, .divisible_by = 512, .split_parts = 1, .seed = 10007 },
        .hint8 = .{ .is_hint4l_experts = true, .block_size = 256, .hadamard = 256 },
    });
    const counts = kv_cache.countLayers(cfg);
    const state_spec: metal_executor.SlotStateSpec = .{
        .max_concurrent = 1,
        .gdn_layers = counts.gdn_layers,
        .full_attn_layers = counts.full_attn_layers,
        .use_gdn_pingpong = true,
        .gdn_state_f32 = cfg.gdn_state_f32,
        .gdn_hv = 32,
        .gdn_dk = 128,
        .conv_hist = 3,
        .gdn_qkv_dim = 8192,
        .num_key_value_heads = cfg.num_key_value_heads,
        .kv_cap = 32768,
        .head_dim = cfg.head_dim,
        .qsa_pool_blocks = 8192,
        .qsa_hd = 128,
        .qsa_blk_sz = 4,
        .has_ple_layer = true,
        .ple_state_len = 9,
        .ple_c_tot = 8192,
        .vocab_size = cfg.vocab_size,
    };
    const planned_st = try metal_executor.planStateArenaBytes(alloc, state_spec);
    var arm_b_caps = forward_dataflow.FastWeightCaps.all_fast;
    arm_b_caps.transient_hint4l_unpack = true;
    const planned_sc_b = forward_dataflow.computeExecutorScratchBytesWithCaps(cfg, .hint8, 32768, 18432, MAX_STEP_TOKENS, 32, 16, 128, 512, 2048, 4, true, 16, arm_b_caps);

    var ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    defer ctx.deinit();

    // The state arena has exactly the planned bytes, with no slack.
    var st_arena = try ctx.createArena(@intCast(std.mem.alignForward(u64, planned_st, 4096)));
    defer st_arena.deinit();
    var sink: metal_executor.StateArenaSink = .{ .load = &st_arena };
    const slots = try metal_executor.buildSlotStatesWithSink(alloc, &sink, state_spec);
    defer {
        for (slots) |*sl| metal_executor.freeSlotStateSlices(alloc, sl);
        alloc.free(slots);
    }
    try testing.expectEqual(planned_st, @as(u64, st_arena.offset));

    // Below HINT4L_UNPACK_MIN_M no experts are unpacked. From there on, they lie behind the HC phase.
    var sc_arena = try ctx.createArena(@intCast(planned_sc_b));
    defer sc_arena.deinit();
    for ([_]u32{ 67, 511, 512, 18432 }) |test_m| {
        try sc_arena.reset();
        const sp = forward_dataflow.buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .hint8,
            .regime = .prefill,
            .tokens_in_step = test_m,
            .qsa_nb = 8192,
            .gdn_hv = 32,
            .gdn_hk = 16,
            .gdn_dk = 128,
            .sh_inter = 512,
            .ple_emb_dim = 2048,
            .ple_k_size = 4,
            .has_ple = true,
            .ple_n_heads = 16,
            .ple_ngram_size = 3,
            .emit_logits = true,
            .fast_caps = arm_b_caps,
        });
        const sc = try sp.allocTensors(&sc_arena);
        if (test_m < forward_dataflow.HINT4L_UNPACK_MIN_M) {
            try testing.expect(sc.moe_h4l_gu_i8 == null);
            try testing.expect(sc.moe_h4l_dn_i8 == null);
            try testing.expect(sc.coop_tiles == null);
            try testing.expect(sc.moe_y1 != null);
        } else {
            try testing.expect(sc.moe_h4l_gu_i8 != null);
            try testing.expect(sc.moe_h4l_dn_i8 != null);
            try testing.expect(sc.moe_h4l_gu_i8.?.byteOffset() >= sc.hc_phase_end);
        }
    }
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
    // Phase-overlaid scratch for 35B M=512 + ctx=32768 (fallback caps): strictly > 50 MiB and < 200 MiB.
    try testing.expect(arena_bytes > 50 * 1024 * 1024);
    try testing.expect(arena_bytes < 200 * 1024 * 1024);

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

    // 4) Real served fast-weight caps at chunk=18432 + ctx=32768 MUST stay under 2.15 GiB and dry-run cleanly.
    const fast_18k_bytes = forward_dataflow.computeExecutorScratchBytesWithCaps(
        cfg,
        .hint8,
        context_window,
        chunk_18k,
        MAX_STEP_TOKENS,
        gdn_hv,
        gdn_hk,
        gdn_dk,
        cfg.shared_expert_intermediate_size,
        cfg.hidden_size,
        cfg.ple_conv_kernel,
        cfg.has_ple,
        16,
        forward_dataflow.FastWeightCaps.all_fast,
    );
    try testing.expect(fast_18k_bytes < 2200 * 1024 * 1024);
    var ok_fast_18k = try ctx.createArena(@intCast(fast_18k_bytes));
    defer ok_fast_18k.deinit();
    var fast_sp = worst_spec;
    fast_sp.tokens_in_step = chunk_18k;
    fast_sp.fast_caps = forward_dataflow.FastWeightCaps.all_fast;
    const fast_used = try forward_dataflow.dryRunVerifyScratch(&ok_fast_18k, fast_sp);
    try testing.expect(fast_used <= fast_18k_bytes);
}

test "metal_executor: arena residency audit proves empty pre-wire, full wire, and graceful limit refusal" {
    const testing = std.testing;
    var ctx = qs.Context.init(testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (!ctx.holdContext().hasOwnerResidency()) return error.SkipZigTest;

    var a1 = try ctx.createArena(64 * 1024);
    defer a1.deinit();
    var a2 = try ctx.createArena(64 * 1024);
    defer a2.deinit();

    const arenas = [_]*const qs.Arena{ &a1, &a2 };
    const before = metal_executor.inspectArenaResidency(&ctx, &arenas);
    try testing.expectEqual(@as(usize, 0), before.wired_count);
    try testing.expectEqual(@as(usize, 2), before.total_count);
    try testing.expectEqual(@as(usize, 0), before.rset_slots);
    try testing.expectEqual(@as(u64, 0), before.wired_bytes);
    try testing.expectEqualStrings("unwired", before.statusTag());

    try testing.expect(a1.buf.wire());
    const partial = metal_executor.inspectArenaResidency(&ctx, &arenas);
    try testing.expectEqual(@as(usize, 1), partial.wired_count);
    try testing.expectEqual(@as(usize, 1), partial.rset_slots);
    try testing.expectEqual(@as(u64, a1.capacity()), partial.wired_bytes);
    try testing.expectEqualStrings("partial_limit_refused", partial.statusTag());

    try testing.expect(a2.buf.wire());
    const after = metal_executor.inspectArenaResidency(&ctx, &arenas);
    try testing.expectEqual(@as(usize, 2), after.wired_count);
    try testing.expectEqual(@as(usize, 2), after.rset_slots);
    try testing.expectEqual(@as(u64, a1.capacity() + a2.capacity()), after.wired_bytes);
    try testing.expectEqualStrings("all_wired", after.statusTag());
}

/// A small copy of the real oQ4e pack with the real vocabulary, so that a buffer of one logits row counts with its real size.
/// All weights are zero (a hole in the file), except the tables of the PLE hash, which open checks.
fn writeZeroOq4ePack(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, bf16: bool) !void {
    const VOCAB = 248320;
    const PLE_BASE = 20000;
    const hash = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const pack = try oq4e_pack_layout.build(a, .{
        .layers = 4,
        .vocab = VOCAB,
        .experts = 16,
        .ple_shards = 2,
        .ple_shard_rows = @divExact(hash.total_rows, 2),
        .ple_base = PLE_BASE,
        .bf16 = bf16,
    });
    // Zero weights do not show the norm convention, so the config names it. The padded vocabulary gives the engine a suppress mask.
    const model_type = "{\"model_type\":\"qwen4_moe\",";
    try std.testing.expect(std.mem.startsWith(u8, pack.config_json, model_type));
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.mem.concat(a, u8, &.{
        model_type, "\"norm_convention\":\"delta\",\"unpadded_vocab_size\":248000,", pack.config_json[model_type.len..],
    }) });

    const Table = struct { offset: u64, values: []const i64 };
    var tables: std.ArrayList(Table) = .empty;
    var header: std.ArrayList(u8) = .empty;
    var end: u64 = 0;
    for (pack.tensors, 0..) |t, i| {
        const begin = end;
        const item_bytes: u64 = if (std.mem.eql(u8, t.dtype, "BF16")) 2 else if (std.mem.eql(u8, t.dtype, "U32")) 4 else 8;
        var elems: u64 = 1;
        for (t.shape) |d| elems *= d;
        end += elems * item_bytes;
        try header.print(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{f},\"data_offsets\":[{d},{d}]}}", .{
            if (i == 0) "{" else ",", t.name, t.dtype, std.json.fmt(t.shape, .{}), begin, end,
        });
        if (std.mem.eql(u8, t.dtype, "I64")) {
            const values: []const i64 = if (std.mem.endsWith(u8, t.name, "vocab_sizes"))
                &hash.vocab
            else if (std.mem.endsWith(u8, t.name, "offsets"))
                &hash.offsets
            else
                &hash.multipliers;
            try tables.append(a, .{ .offset = begin, .values = try a.dupe(i64, values[0..@intCast(elems)]) });
        }
    }
    try header.append(a, '}');

    const file = try dir.createFile(io, "model.safetensors", .{});
    defer file.close(io);
    const data_start: u64 = 8 + header.items.len;
    try file.setLength(io, data_start + end);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, header.items.len, .little);
    try file.writePositionalAll(io, &len_le, 0);
    try file.writePositionalAll(io, header.items, 8);
    for (tables.items) |t| try file.writePositionalAll(io, std.mem.sliceAsBytes(t.values), data_start + t.offset);
}

test "metal_executor: an arena that cannot be allocated refuses the load with its name and its size (#411)" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    const memory_plan = qwen4.memory_plan;
    {
        var ctx = qs.Context.init(testing.allocator) catch return error.SkipZigTest;
        defer ctx.deinit();
        if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;
    }
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeZeroOq4ePack(arena.allocator(), io, tmp.dir, false);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", arena.allocator());

    var eng = try qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = model_dir,
        .options_json = "{\"prefill_chunk\":2048,\"ple_mode\":\"resident\"}",
        .context_window = 8192,
    });
    defer eng.close();
    const init = struct {
        fn run(dir: []const u8, e: *qwen4.engine.Engine, refusal: *qwen4.model_weights.Refusal) !metal_executor.MetalExecutor {
            return metal_executor.MetalExecutor.initWithOptions(testing.allocator, dir, e.cfg, e.active_route, e.ple_mode, e.ple_cache_mb, e.context_window, e.prefill_chunk, e.prefill_router, e.prompt_reuse, 1, 0, &e.ple_ngram.?, e.suppress_mask, e.draft_model, refusal);
        }
    }.run;

    // The load opens if the memory is there, and says how large each arena is.
    var refusal: qwen4.model_weights.Refusal = .{};
    const planned = blk: {
        var exec = try init(model_dir, &eng, &refusal);
        defer exec.deinit();
        break :blk exec.memory;
    };
    defer memory_plan.fail_part_for_test = null;
    for ([_]struct { part: memory_plan.Part, arenas: u64 = 1 }{
        .{ .part = .weights },
        .{ .part = .slot_state },
        .{ .part = .scratch },
        .{ .part = .plain_scratch, .arenas = metal_executor.PLAIN_SCRATCH_ARENAS },
        .{ .part = .mtp_draft, .arenas = metal_executor.MTP_DRAFT_ARENAS },
        .{ .part = .kept_turn },
    }) |c| {
        errdefer std.debug.print("part {t}: {s}\n", .{ c.part, refusal.slice() });
        memory_plan.fail_part_for_test = c.part;
        refusal = .{};
        try testing.expectError(error.ArenaOutOfMemory, init(model_dir, &eng, &refusal));
        var want: [96]u8 = undefined;
        const text = try std.fmt.bufPrint(&want, "its part {t} needs {d} bytes (", .{ c.part, planned.bytes(c.part) / c.arenas });
        try testing.expect(std.mem.indexOf(u8, refusal.slice(), text) != null);
    }
}

test "vtable: a BF16 pack with an MTP head opens with the default settings, and the startup line says why it has no drafts" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    const abi = qwen4.vtable;
    {
        var ctx = qs.Context.init(testing.allocator) catch return error.SkipZigTest;
        defer ctx.deinit();
        if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;
    }
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeZeroOq4ePack(arena.allocator(), io, tmp.dir, true);
    const Host = struct {
        fn log(_: *anyopaque, _: *const abi.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    const host: abi.Host = .{ .ctx = @ptrCast(&dummy), .log = Host.log, .wake = Host.wake };
    const args: abi.Open = .{
        .model_dir = abi.Str.of(try tmp.dir.realPathFileAlloc(io, ".", arena.allocator())),
        .model_type = abi.Str.of("qwen4_moe"),
        .config_json = .{},
        .context = 8192,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    const vt = abi.loadVtableV3();
    var info: abi.QsModelInfo = .{};
    var verdict: abi.Verdict = .{};
    const model = vt.open.?(&args, &info, &verdict) orelse {
        std.debug.print("refused: {s}\n", .{verdict.whySlice()});
        return error.TestUnexpectedResult;
    };
    defer vt.close.?(model);
    errdefer std.debug.print("startup: {s}\n", .{info.startupSlice()});
    try testing.expect(std.mem.indexOf(u8, info.startupSlice(), "drafter=none (mtp: ") != null);
    try testing.expect(abi.activeDrafterKind(model) == null);
    try testing.expectEqual(@as(u32, 0), abi.internalMaxDraftTokens(model));
}

test "metal_executor: the host memory that stays after open is in the memory plan (#176)" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    {
        var ctx = qs.Context.init(testing.allocator) catch return error.SkipZigTest;
        defer ctx.deinit();
        if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;
    }
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeZeroOq4ePack(arena.allocator(), io, tmp.dir, false);
    const model_dir = try tmp.dir.realPathFileAlloc(io, ".", arena.allocator());

    for ([_][]const u8{
        "{\"prefill_chunk\":2048,\"ple_mode\":\"resident\"}",
        "{\"prefill_chunk\":2048,\"ple_mode\":\"cached\",\"ple_cache_mb\":4}",
    }) |options| {
        var counting: host_memory.CountingAllocator = .{ .parent = testing.allocator };
        {
            const alloc = counting.allocator();
            var eng = try qwen4.engine.Engine.openFromDir(alloc, .{ .model_dir = model_dir, .options_json = options, .context_window = 8192 });
            defer eng.close();
            try testing.expect(eng.suppress_mask != null);
            var exec = try metal_executor.MetalExecutor.initWithOptions(
                alloc,
                model_dir,
                eng.cfg,
                eng.active_route,
                eng.ple_mode,
                eng.ple_cache_mb,
                eng.context_window,
                eng.prefill_chunk,
                eng.prefill_router,
                eng.prompt_reuse,
                1,
                0,
                &eng.ple_ngram.?,
                eng.suppress_mask,
                eng.draft_model,
                null,
            );
            defer exec.deinit();

            const planned = try host_memory.expectPlanned(&counting, &exec.memory, exec.ple_mode.name());
            try testing.expectEqual(exec.ple_mode == .cached, planned > 0);
        }
        try testing.expectEqual(@as(usize, 0), counting.live.load(.monotonic));
    }
}
