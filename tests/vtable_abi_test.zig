// SPDX-License-Identifier: Apache-2.0
//! Tests for C-ABI `QsModelVtable` contract (`vtable.zig`) and fail-closed
//! weight/scale/bias/router/PLE layout validators (`routes/weights.zig`).

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const vt = qwen4.vtable;
const weights = qwen4.routes.weights;

const HINT8_CFG =
    \\{
    \\  "model_type": "qwen4_moe",
    \\  "hidden_size": 2048,
    \\  "num_hidden_layers": 40,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 256,
    \\  "vocab_size": 248320,
    \\  "max_position_embeddings": 262144,
    \\  "full_attention_interval": 4,
    \\  "num_experts": 256,
    \\  "num_experts_per_tok": 8,
    \\  "moe_intermediate_size": 512,
    \\  "shared_expert_intermediate_size": 512,
    \\  "linear_num_key_heads": 16,
    \\  "linear_num_value_heads": 32,
    \\  "linear_key_head_dim": 128,
    \\  "linear_value_head_dim": 128,
    \\  "linear_conv_kernel_dim": 4,
    \\  "num_nextn_predict_layers": 1,
    \\  "hint4l_quant": { "expert_format": "hint4l-g16", "trunk_format": "hint8", "block_size": 256, "hadamard": 256 }
    \\}
;

const OQ4E_CFG =
    \\{
    \\  "model_type": "qwen4_moe",
    \\  "hidden_size": 2048,
    \\  "num_hidden_layers": 40,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 256,
    \\  "vocab_size": 248320,
    \\  "max_position_embeddings": 262144,
    \\  "full_attention_interval": 4,
    \\  "num_experts": 256,
    \\  "num_experts_per_tok": 8,
    \\  "moe_intermediate_size": 512,
    \\  "shared_expert_intermediate_size": 512,
    \\  "linear_num_key_heads": 16,
    \\  "linear_num_value_heads": 32,
    \\  "linear_key_head_dim": 128,
    \\  "linear_value_head_dim": 128,
    \\  "linear_conv_kernel_dim": 4,
    \\  "num_nextn_predict_layers": 1,
    \\  "quantization": { "bits": 4, "group_size": 64 }
    \\}
;

fn dummyLog(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
fn dummyWake(_: *anyopaque) callconv(.c) void {}

test "vtable: exported C-ABI validates and probes both hint8 and oq4e fail-closed" {
    const tbl = vt.loadVtableV3();
    try testing.expect(tbl.validate());
    try testing.expectEqualStrings("qwen4", tbl.nameSlice());

    var verdict: vt.Verdict = .{};
    try testing.expect(tbl.probe.?(vt.Str.of("/tmp/m"), vt.Str.of(HINT8_CFG), &verdict));
    try testing.expect(verdict.isOk());

    try testing.expect(tbl.probe.?(vt.Str.of("/tmp/m"), vt.Str.of(OQ4E_CFG), &verdict));
    try testing.expect(verdict.isOk());

    try testing.expect(!tbl.probe.?(vt.Str.of("/tmp/m"), vt.Str.of("{\"model_type\":\"llama\"}"), &verdict));
    try testing.expectEqual(vt.Verdict.Code.unsupported, verdict.code);
}

test "vtable: open, load_bytes, cross-route refusal, slot lifecycle, memory_stats, and report_json" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = HINT8_CFG });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir_path);

    var dummy_ctx: u8 = 0;
    const host: vt.Host = .{
        .ctx = @ptrCast(&dummy_ctx),
        .log = dummyLog,
        .wake = dummyWake,
    };

    const ptr = vt.loadVtableV3();

    // load_bytes + context_for
    const open_args: vt.Open = .{
        .model_dir = vt.Str.of(dir_path),
        .model_type = vt.Str.of("qwen4_moe"),
        .config_json = vt.Str.of(HINT8_CFG),
        .context = 32768,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = vt.Str.of("{\"route\":\"hint8\"}"),
        .host = &host,
    };
    // The folder has no weights, so there is no size to report. A guess would pass a check that the real load fails (#176).
    var bytes: u64 = 0;
    const no_size = ptr.load_bytes.?(&open_args, &bytes);
    try testing.expectEqual(vt.Verdict.Code.failed, no_size.code);
    try testing.expect(std.mem.indexOf(u8, no_size.whySlice(), "no weights") != null);

    var ctx_out: u32 = 0;
    try testing.expect(ptr.context_for.?(&open_args, &ctx_out).isOk());
    try testing.expectEqual(@as(u32, 32768), ctx_out);

    // Cross-route fail-closed refusal: oq4e on hint8 pack
    var bad_args = open_args;
    bad_args.options_json = vt.Str.of("{\"route\":\"oq4e\"}");
    var info: vt.QsModelInfo = .{};
    var verdict: vt.Verdict = .{};
    try testing.expect(ptr.open.?(&bad_args, &info, &verdict) == null);
    try testing.expectEqual(vt.Verdict.Code.unsupported, verdict.code);
    // Both ways into the model say which route and pack do not match, and which variant to use.
    const wrong_route = "qwen4: route=oq4e refused HINT8/HINT4L/HINT4v2 pack (use --variant hint8, hint4l, or hint8-e4-p4, or route=auto)";
    try testing.expectEqualStrings(wrong_route, verdict.whySlice());
    const no_bytes = ptr.load_bytes.?(&bad_args, &bytes);
    try testing.expectEqual(vt.Verdict.Code.unsupported, no_bytes.code);
    try testing.expectEqualStrings(wrong_route, no_bytes.whySlice());

    // Valid open -> alloc_slot -> memory_stats -> report_json -> rewind_slot -> free_slot -> close
    const model = ptr.open.?(&open_args, &info, &verdict) orelse return error.TestUnexpectedResult;
    defer ptr.close.?(model);
    try testing.expect(verdict.isOk());
    try testing.expectEqual(@as(u32, 248320), info.vocab_size);
    try testing.expectEqual(@as(u32, 512), info.prefill_chunk_size);
    try testing.expectEqual(@as(u32, 2), info.max_concurrent);
    try testing.expect(std.mem.indexOf(u8, info.startupSlice(), "route=hint8") != null);

    var slot0: u64 = 99;
    var cached: u32 = 99;
    const hint: vt.CacheHint = .{};
    try testing.expect(ptr.alloc_slot.?(model, 1, .{}, &hint, &slot0, &cached).isOk());
    try testing.expectEqual(@as(u64, 0), slot0);
    try testing.expectEqual(@as(u32, 0), cached);

    var mem: vt.Memory = .{ .active = 9, .cache = 9, .peak = 9 };
    ptr.memory_stats.?(model, &mem);
    try testing.expectEqual(@as(u64, 0), mem.active + mem.cache + mem.peak);

    var rep_buf: [1024]u8 = undefined;
    const n_props = ptr.report_json.?(model, .props, &rep_buf, rep_buf.len);
    try testing.expect(std.mem.indexOf(u8, rep_buf[0..@min(n_props, rep_buf.len)], "\"route\":\"hint8\"") != null);
    const n_metrics = ptr.report_json.?(model, .metrics, &rep_buf, rep_buf.len);
    try testing.expect(std.mem.indexOf(u8, rep_buf[0..@min(n_metrics, rep_buf.len)], "\"active_slots\":1") != null);

    try testing.expectEqual(vt.Verdict.Code.ok, ptr.rewind_slot.?(model, slot0, 0).code);
    ptr.free_slot.?(model, slot0, 0, 0);
}

test "routes/weights: native NT/col-major detection, full Q4/HINT8/HINT4L shape checks, F32 router, PLE wrap" {
    // Native row-major & col-major views detected without copying
    try testing.expectEqual(
        weights.MatrixLayout.row_major,
        try weights.classifyMatrixLayout(.{ .rows = 256, .cols = 2048, .stride_row = 2048, .stride_col = 1, .dtype = .bf16 }),
    );
    try testing.expectEqual(
        weights.MatrixLayout.col_major_transposed,
        try weights.classifyMatrixLayout(.{ .rows = 2048, .cols = 256, .stride_row = 1, .stride_col = 2048, .dtype = .bf16 }),
    );
    try testing.expectError(
        error.NonContiguousLayout,
        weights.classifyMatrixLayout(.{ .rows = 256, .cols = 2048, .stride_row = 4096, .stride_col = 2, .dtype = .bf16 }),
    );

    // Q4-G64 full weight/scales/biases validation (cold-review item 10)
    try weights.validateAffineQ4G64(4096, 2048, .{ 4096, 256 }, .u32, .{ 4096, 32 }, .bf16, .{ 4096, 32 }, .bf16);
    try testing.expectError(
        error.ScaleShapeMismatch,
        weights.validateAffineQ4G64(4096, 2048, .{ 4096, 256 }, .u32, .{ 4096, 16 }, .bf16, .{ 4096, 32 }, .bf16),
    );
    try testing.expectError(
        error.BiasDtypeMismatch,
        weights.validateAffineQ4G64(4096, 2048, .{ 4096, 256 }, .u32, .{ 4096, 32 }, .bf16, .{ 4096, 32 }, .f16),
    );

    // 3D Q4-G64 MoE gate-up + down validation
    try weights.validateAffineQ4G64Moe(
        256,
        2048,
        512,
        .{ 256, 1024, 256 },
        .{ 256, 1024, 32 },
        .{ 256, 1024, 32 },
        .{ 256, 2048, 64 },
        .{ 256, 2048, 8 },
        .{ 256, 2048, 8 },
    );
    try testing.expectError(
        error.InvalidDimensions,
        weights.validateAffineQ4G64Moe(
            256,
            2048,
            512,
            .{ 256, 1024, 128 }, // wrong K/8
            .{ 256, 1024, 32 },
            .{ 256, 1024, 32 },
            .{ 256, 2048, 64 },
            .{ 256, 2048, 8 },
            .{ 256, 2048, 8 },
        ),
    );

    // HINT8-B256F & HINT4L-G16 MoE validation
    try weights.validateHint8B256f(4096, 2048, .{ 4096, 2048 }, .i8, .{ 8, 4096 }, .f32);
    try testing.expectError(
        error.ScaleShapeMismatch,
        weights.validateHint8B256f(4096, 2048, .{ 4096, 2048 }, .i8, .{ 4, 4096 }, .f32),
    );
    try weights.validateHint4lMoe(256, 1024, 2048, .{ 256, 1024, 1024 }, .u8, .{ 256, 8, 1024 }, .f32);
    // Real-checkpoint [E, N, K/256] HINT4L scale layout is also accepted and transposed on load.
    try weights.validateHint4lMoe(256, 1024, 2048, .{ 256, 1024, 1024 }, .u8, .{ 256, 1024, 8 }, .f32);

    // Strict F32 router logits (cold-review item 7 + coordinator rule)
    try testing.expectEqual(
        weights.MatrixLayout.col_major_transposed,
        try weights.validateRouterF32(
            256,
            2048,
            .{ .rows = 2048, .cols = 256, .stride_row = 1, .stride_col = 2048, .dtype = .bf16 },
            .f32,
        ),
    );
    try testing.expectError(
        error.RouterLogitsMustBeF32,
        weights.validateRouterF32(
            256,
            2048,
            .{ .rows = 256, .cols = 2048, .stride_row = 2048, .stride_col = 1, .dtype = .bf16 },
            .bf16,
        ),
    );

    // Resident PLE uint64 [pages, 512] zero-copy wrap (single-owner qs.Tensor.shape[0]: i32 page limit, #127)
    try testing.expectEqual(weights.MAX_PLE_WRAP_PAGES, qwen4.metal_weights.MAX_PLE_WRAP_PAGES);
    try testing.expectEqual(@as(u64, 2800000), try weights.validatePleTableWrap(2800000 * 4096));
    // Real HINT8 BF16 table (160,003,584 rows x 256 B = 38.15 GiB = 10,000,224 pages) accepted.
    try testing.expectEqual(@as(u64, 10_000_224), try weights.validatePleTableWrap(160_003_584 * 256));
    try testing.expectEqual(weights.MAX_PLE_WRAP_PAGES, try weights.validatePleTableWrap(weights.MAX_PLE_WRAP_BYTES));
    try testing.expectError(error.PleTablePageAlignment, weights.validatePleTableWrap(4097));
    try testing.expectError(error.PleTableExceedsPageIndexLimit, weights.validatePleTableWrap(weights.MAX_PLE_WRAP_BYTES + weights.PLE_WRAP_PAGE_BYTES));
}
