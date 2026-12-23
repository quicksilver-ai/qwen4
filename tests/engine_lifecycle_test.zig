// SPDX-License-Identifier: Apache-2.0
//! End-to-end engine lifecycle tests for `quicksilver-ai/qwen4`:
//! real temp model dirs for `hint8` & `oq4e`, route selection, fail-closed cross-route/budget/JSON
//! refusals, slot pool lifecycle (`alloc`/`advance`/`rewind`/`free`), and telemetry gates.

const std = @import("std");
const qwen4 = @import("qwen4");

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
    \\"num_experts":256,"num_experts_per_tok":8,"num_nextn_predict_layers":1},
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

    // 2. Open HINT8 pack (auto + pinned hint8), refuse pinned oq4e + unknown options key + tiny memory budget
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
    try testing.expectError(error.MemoryBudgetExceeded, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_hint8,
        .context_window = 16384,
        .max_concurrent = 2,
        .memory_budget_bytes = 1024 * 1024,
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

    // 4. Slot lifecycle (alloc up to max_concurrent=2, reject 3rd, advance, rewind, free & reuse)
    const s0 = try eng_h8.allocSlot(101);
    const s1 = try eng_h8.allocSlot(102);
    try testing.expect(s0 != s1);
    try testing.expectError(error.NoFreeSlots, eng_h8.allocSlot(103));
    try testing.expectEqual(@as(u32, 64), try eng_h8.advanceSlot(s0, 64));
    try eng_h8.rewindSlot(s0, 32);
    try testing.expectError(error.InvalidRewindLength, eng_h8.rewindSlot(s0, 48));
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

    try testing.expectError(error.InvalidJson, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
    }));
}

test "engine: prefill_chunk defaults to 512, respects recipe option, clamps to context, and fails closed on bad values" {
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

    // Invalid prefill_chunk (0 / string / unknown key) fails closed
    try testing.expectError(error.InvalidPrefillChunkValue, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .options_json = "{\"prefill_chunk\":0}",
    }));
    try testing.expectError(error.InvalidPrefillChunkValue, qwen4.engine.Engine.openFromDir(testing.allocator, .{
        .model_dir = dir_path,
        .options_json = "{\"prefill_chunk\":\"8192\"}",
    }));
}
