// SPDX-License-Identifier: Apache-2.0
//! Tests for unified SpecTree (MTP linear chain + DFlash2 branching tree + greedy verify),
//! single-owner PLE storage policy (`PleMode`), OS-page-cache `PleDiskTable` 0-ULP decode
//! across all 4 formats (`.bf16`, `.hint4l_g16`, `.hint4xl_g16_m8`, `.q4_g32`), fail-closed
//! read errors, async prefill lookahead overlap, and speculative history rewind.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const spec_tree = qwen4.spec_tree;
const ple_storage = qwen4.ple_storage;
const ple_hash = qwen4.ple_hash;
const ckpt = qwen4.checkpoint_loader;

test "spec_tree: linear MTP chain is branching-factor-1 special case of tree + greedy verify" {
    const chain = try spec_tree.SpecTree.fromLinearChain(100, &.{ 200, 300, 400 });
    try testing.expectEqual(@as(u16, 4), chain.len);
    try testing.expect(chain.isAncestor(3, 0));
    try testing.expect(chain.isAncestor(3, 2));
    try testing.expect(!chain.isAncestor(1, 2));

    // Partial accept: matches 200 and 300, diverges at 300 -> bonus 999
    const v = try chain.verifyGreedy(&.{ 200, 300, 999, 500 });
    try testing.expectEqual(@as(u16, 2), v.leaf_node);
    try testing.expectEqual(@as(u32, 999), v.bonus_token);
    try testing.expectEqual(@as(u16, 2), v.accepted_drafts);

    var path: [8]u16 = undefined;
    const plen = try chain.acceptedPath(v.leaf_node, &path);
    try testing.expectEqualSlices(u16, &.{ 0, 1, 2 }, path[0..plen]);
}

test "spec_tree: branching DFlash2 tree causal mask, verifyGreedy, and fail-closed validation" {
    // Tree: 0(root=10) -> 1(20) -> 3(40)
    //                  -> 2(30) -> 4(50)
    const tree = try spec_tree.SpecTree.fromNodes(
        &.{ 10, 20, 30, 40, 50 },
        &.{ -1, 0, 0, 1, 2 },
    );
    try testing.expect(tree.isAncestor(4, 2));
    try testing.expect(tree.isAncestor(4, 0));
    try testing.expect(!tree.isAncestor(4, 1));
    try testing.expect(!tree.isAncestor(3, 2));

    // Target chooses branch 0 -> 2(30) -> 4(50) -> bonus 77
    const v = try tree.verifyGreedy(&.{ 30, 40, 50, 11, 77 });
    try testing.expectEqual(@as(u16, 4), v.leaf_node);
    try testing.expectEqual(@as(u32, 77), v.bonus_token);
    try testing.expectEqual(@as(u16, 2), v.accepted_drafts);

    var path: [8]u16 = undefined;
    const plen = try tree.acceptedPath(v.leaf_node, &path);
    try testing.expectEqualSlices(u16, &.{ 0, 2, 4 }, path[0..plen]);

    // Reject non-topological parent
    try testing.expectError(error.InvalidParentIndex, spec_tree.SpecTree.fromNodes(&.{ 1, 2 }, &.{ -1, 1 }));
    try testing.expectError(error.InvalidRoot, spec_tree.SpecTree.fromNodes(&.{1}, &.{0}));
}

test "ple_storage: single-owner PleMode policy and exact speculative snapshot/restore" {
    const Option = ple_storage.PleModeOption;
    try testing.expectEqual(@as(?Option, .cached), Option.parse("cached"));
    try testing.expectEqual(@as(?Option, .resident), Option.parse("resident"));
    try testing.expectEqual(@as(?Option, .auto), Option.parse("auto"));
    try testing.expectEqual(@as(?Option, null), Option.parse("mmap"));
    try testing.expectEqual(@as(?Option, null), Option.parse("CACHED"));

    // rdna_gguf always loads the table; the other routes keep the option.
    for ([_]Option{ .auto, .resident, .cached }) |option| {
        try testing.expectEqual(option, try ple_storage.pleModeForRoute(option, .hint8));
        try testing.expectEqual(option, try ple_storage.pleModeForRoute(option, .oq4e));
        try testing.expectEqual(option, try ple_storage.pleModeForRoute(option, .rdna_hint));
        try testing.expectEqual(option, try ple_storage.pleModeForRoute(option, .cuda));
    }
    try testing.expectEqual(Option.resident, try ple_storage.pleModeForRoute(.auto, .rdna_gguf));
    try testing.expectEqual(Option.resident, try ple_storage.pleModeForRoute(.resident, .rdna_gguf));
    try testing.expectError(error.UnsupportedPleModeForRoute, ple_storage.pleModeForRoute(.cached, .rdna_gguf));

    // Exact speculative history snapshot & restore
    var tracker = ple_storage.PleHistoryTracker.init(4, 151645);
    var w0: [4]u32 = undefined;
    var w1: [4]u32 = undefined;
    tracker.pushAndWindow(11, &w0);
    try testing.expectEqualSlices(u32, &.{ 11, 151645, 151645, 151645 }, &w0);
    tracker.pushAndWindow(22, &w1);
    try testing.expectEqualSlices(u32, &.{ 22, 11, 151645, 151645 }, &w1);

    const snap = tracker.snapshot();
    var w_spec: [4]u32 = undefined;
    tracker.pushAndWindow(33, &w_spec);
    tracker.pushAndWindow(44, &w_spec);
    try testing.expectEqual(@as(u32, 4), tracker.seq_len);

    // Partial-accept rewind restores exact pre-speculative state
    tracker.restore(snap);
    try testing.expectEqual(@as(u32, 2), tracker.seq_len);
    var w_after: [4]u32 = undefined;
    tracker.pushAndWindow(99, &w_after);
    try testing.expectEqualSlices(u32, &.{ 99, 22, 11, 151645 }, &w_after);
}

const TestTensorSpec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    payload: []const u8,
};

fn writeRealSafetensorsFile(
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    filename: []const u8,
    tensors: []const TestTensorSpec,
) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);
    try hdr.append(allocator, '{');
    var data_off: u64 = 0;
    for (tensors, 0..) |t, ti| {
        if (ti > 0) try hdr.append(allocator, ',');
        const end = data_off + t.payload.len;
        const s = try std.fmt.allocPrint(allocator, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        defer allocator.free(s);
        try hdr.appendSlice(allocator, s);
        for (t.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(allocator, ',');
            const ds = try std.fmt.allocPrint(allocator, "{d}", .{d});
            defer allocator.free(ds);
            try hdr.appendSlice(allocator, ds);
        }
        const tail = try std.fmt.allocPrint(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, end });
        defer allocator.free(tail);
        try hdr.appendSlice(allocator, tail);
        data_off = end;
    }
    try hdr.append(allocator, '}');
    while ((hdr.items.len % 8) != 0) try hdr.append(allocator, ' ');

    var file_bytes: std.ArrayList(u8) = .empty;
    defer file_bytes.deinit(allocator);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.items.len, .little);
    try file_bytes.appendSlice(allocator, &len_le);
    try file_bytes.appendSlice(allocator, hdr.items);
    for (tensors) |t| try file_bytes.appendSlice(allocator, t.payload);
    try dir.writeFile(io, .{ .sub_path = filename, .data = file_bytes.items });
}

test "ple_storage: PleDiskTable 0-ULP multi-shard gather & async lookahead across all 4 formats" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const eos: u32 = 151645;
    const nh = try ple_hash.NgramHash.init(248320, 3, 2, 16, 16, 1234, 0, eos);
    const total_rows: usize = @intCast(nh.total_rows);
    const dim: usize = 128;
    const n_heads: usize = nh.n_heads;

    // Linear sequence + EOS cut + branching tree windows
    const prev_ctx_arr = [ple_hash.MAX_NGRAM_SIZE]u32{ 42, 99, 0, 0, 0, 0, 0, 0 };
    const tokens = [_]u32{ 101, 202, eos, 303, 404, 505, 606, 707 };
    const m = tokens.len;
    var expected_row_ids: [m * 4]i64 = undefined;
    nh.rowIds(prev_ctx_arr[0..2], &tokens, expected_row_ids[0 .. m * n_heads]);

    var windows: [m * 3]u32 = undefined;
    for (0..m) |ti| {
        windows[ti * 3 + 0] = tokens[ti];
        windows[ti * 3 + 1] = if (ti >= 1) tokens[ti - 1] else prev_ctx_arr[1];
        windows[ti * 3 + 2] = if (ti >= 2) tokens[ti - 2] else if (ti == 1) prev_ctx_arr[1] else prev_ctx_arr[0];
    }

    const formats = [_]struct {
        fmt: qwen4.metal_weights.WrappedPleFormat,
        decl: qwen4.config.PleNgramQuantFormat,
    }{
        .{ .fmt = .bf16, .decl = .unspecified },
        .{ .fmt = .hint4l_g16, .decl = .hint4l_g16 },
        .{ .fmt = .hint4xl_g16_m8, .decl = .hint4xl_g16_m8 },
        .{ .fmt = .q4_g32, .decl = .unspecified },
        .{ .fmt = .hint4v2_s16d16, .decl = .hint4v2_s16d16 },
    };
    for (formats) |fspec| {
        const fmt = fspec.fmt;
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();

        const r0: usize = total_rows / 2;
        const r1: usize = total_rows - r0;
        var expected_bf16 = try a.alloc(u16, m * n_heads * dim);
        defer a.free(expected_bf16);

        if (fmt == .q4_g32) {
            const w0 = try a.alloc(u8, r0 * 64);
            defer a.free(w0);
            const s0 = try a.alloc(u8, r0 * 8);
            defer a.free(s0);
            const b0 = try a.alloc(u8, r0 * 8);
            defer a.free(b0);
            const w1 = try a.alloc(u8, r1 * 64);
            defer a.free(w1);
            const s1 = try a.alloc(u8, r1 * 4);
            defer a.free(s1);
            const b1 = try a.alloc(u8, r1 * 4);
            defer a.free(b1);

            for (0..r0) |ri| {
                for (0..64) |bi| w0[ri * 64 + bi] = @truncate((ri * 13 + bi * 7) ^ 0x5A);
                for (0..4) |g| {
                    const sc = ple_hash.bf16Rne(0.125 * @as(f32, @floatFromInt(1 + ((ri + g) % 7))));
                    const bi_v = ple_hash.bf16Rne(-0.5 + 0.25 * @as(f32, @floatFromInt((ri + g) % 5)));
                    std.mem.writeInt(u16, s0[ri * 8 + g * 2 ..][0..2], sc, .little);
                    std.mem.writeInt(u16, b0[ri * 8 + g * 2 ..][0..2], bi_v, .little);
                }
            }
            for (0..r1) |ri| {
                for (0..64) |bi| w1[ri * 64 + bi] = @truncate(((ri + r0) * 17 + bi * 3) ^ 0xA5);
                // Shard 1 is G64, shard 0 is G32.
                for (0..2) |g2| {
                    const sc = ple_hash.bf16Rne(0.25 * @as(f32, @floatFromInt(1 + ((ri + g2) % 5))));
                    const bi_v = ple_hash.bf16Rne(-0.25 + 0.125 * @as(f32, @floatFromInt((ri + g2) % 4)));
                    std.mem.writeInt(u16, s1[ri * 4 + g2 * 2 ..][0..2], sc, .little);
                    std.mem.writeInt(u16, b1[ri * 4 + g2 * 2 ..][0..2], bi_v, .little);
                }
            }

            try writeRealSafetensorsFile(a, tmp.dir, io, "model.safetensors", &.{
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight", .dtype = "U32", .shape = &.{ r0, 16 }, .payload = w0 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales", .dtype = "BF16", .shape = &.{ r0, 4 }, .payload = s0 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases", .dtype = "BF16", .shape = &.{ r0, 4 }, .payload = b0 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.weight", .dtype = "U32", .shape = &.{ r1, 16 }, .payload = w1 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.scales", .dtype = "BF16", .shape = &.{ r1, 2 }, .payload = s1 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.biases", .dtype = "BF16", .shape = &.{ r1, 2 }, .payload = b1 },
            });

            for (0..m * n_heads) |item| {
                const rid: usize = @intCast(expected_row_ids[item]);
                if (rid < r0) {
                    try ple_storage.decodePleRowBf16(.q4_g32, w0[rid * 64 ..][0..64], s0[rid * 8 ..][0..8], b0[rid * 8 ..][0..8], 4, expected_bf16[item * dim ..][0..dim]);
                } else {
                    const lr = rid - r0;
                    try ple_storage.decodePleRowBf16(.q4_g32, w1[lr * 64 ..][0..64], s1[lr * 4 ..][0..4], b1[lr * 4 ..][0..4], 2, expected_bf16[item * dim ..][0..dim]);
                }
            }
        } else {
            const rb: usize = switch (fmt) {
                .bf16 => dim * 2,
                .hint4l_g16 => 72,
                .hint4xl_g16_m8, .hint4v2_s16d16 => 76,
                .q4_g32 => unreachable,
            };
            const dtype_s: []const u8 = if (fmt == .bf16) "BF16" else "U8";
            const shape1: u64 = if (fmt == .bf16) dim else rb;
            const raw_all = try a.alloc(u8, total_rows * rb);
            defer a.free(raw_all);
            for (0..total_rows) |ri| {
                const row = raw_all[ri * rb ..][0..rb];
                switch (fmt) {
                    .bf16 => {
                        for (0..dim) |ci| {
                            const v = ple_hash.bf16Rne(@as(f32, @floatFromInt(@as(i32, @intCast((ri * 31 + ci * 7) % 101)) - 50)) * 0.0625);
                            std.mem.writeInt(u16, row[ci * 2 ..][0..2], v, .little);
                        }
                    },
                    .hint4l_g16 => {
                        for (0..64) |bi| row[bi] = @truncate((ri * 19 + bi * 5) ^ 0x3C);
                        const sel: u32 = @truncate(0x01234567 +% @as(u32, @intCast(ri)) *% 0x11111111);
                        std.mem.writeInt(u32, row[64..68], sel, .little);
                        const sc: f32 = 0.03125 * @as(f32, @floatFromInt(1 + (ri % 9)));
                        std.mem.writeInt(u32, row[68..72], @bitCast(sc), .little);
                    },
                    .hint4xl_g16_m8, .hint4v2_s16d16 => {
                        for (0..64) |bi| row[bi] = @truncate((ri * 23 + bi * 11) ^ 0xC3);
                        for (0..8) |gi| row[64 + gi] = @truncate((ri * 7 + gi * 29) % 256);
                        const sc: f32 = 0.015625 * @as(f32, @floatFromInt(1 + (ri % 11)));
                        std.mem.writeInt(u32, row[72..76], @bitCast(sc), .little);
                    },
                    .q4_g32 => unreachable,
                }
            }

            try writeRealSafetensorsFile(a, tmp.dir, io, "model.safetensors", &.{
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", .dtype = dtype_s, .shape = &.{ r0, shape1 }, .payload = raw_all[0 .. r0 * rb] },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", .dtype = dtype_s, .shape = &.{ r1, shape1 }, .payload = raw_all[r0 * rb ..] },
            });

            for (0..m * n_heads) |item| {
                const rid: usize = @intCast(expected_row_ids[item]);
                try ple_storage.decodePleRowBf16(fmt, raw_all[rid * rb ..][0..rb], &.{}, &.{}, 0, expected_bf16[item * dim ..][0..dim]);
            }
        }

        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir_path);
        var idx = try ckpt.indexCheckpointDir(a, dir_path);
        defer idx.deinit();

        const pd = try ple_storage.PleDiskTable.createForFormat(a, &idx, "model.layers.1", 4, fspec.decl);
        defer pd.destroy();
        try testing.expectEqual(fmt, pd.format);
        try testing.expectEqual(@as(u64, total_rows), pd.total_rows);
        // Verify row-width mismatch refusal when declared V2 format contradicts a 72 B/row table.
        if (fmt == .hint4l_g16) {
            try testing.expectError(error.InvalidPleNgramQuant, qwen4.metal_weights.planWrappedPleTableAnyWithFormat(&idx, "model.layers.1", .hint4v2_s16d16, null));
        }

        const out_sync_lin = try a.alloc(u16, m * n_heads * dim);
        defer a.free(out_sync_lin);
        try pd.gatherLinear(&nh, prev_ctx_arr, &tokens, dim, out_sync_lin);
        try testing.expectEqualSlices(u16, expected_bf16, out_sync_lin);

        const out_sync_win = try a.alloc(u16, m * n_heads * dim);
        defer a.free(out_sync_win);
        try pd.gatherWindows(&nh, &windows, m, dim, out_sync_win);
        try testing.expectEqualSlices(u16, expected_bf16, out_sync_win);

        const out_async = try a.alloc(u16, m * n_heads * dim);
        defer a.free(out_async);
        pd.submitGatherLinearAsync(&nh, prev_ctx_arr, &tokens, dim, out_async);
        try pd.waitGatherAsync();
        try testing.expectEqualSlices(u16, expected_bf16, out_async);
    }
}

test "ple_storage: PleDiskTable reads rows on both sides of 32 GiB (#127)" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const eos: u32 = 151645;
    const dim: usize = 128;
    const row_bytes: u64 = dim * 2;
    // HINT8's table: 16 heads of about 10M BF16 rows each, 38.1 GiB.
    const nh = try ple_hash.NgramHash.init(248320, 3, 8, 10_000_000, 512, 1234, 0, eos);
    const table_bytes = nh.total_rows * row_bytes;
    const boundary_row: u64 = (32 << 30) / row_bytes;
    try testing.expect(nh.total_rows > boundary_row);

    const prev = [ple_hash.MAX_NGRAM_SIZE]u32{ 42, 99, 0, 0, 0, 0, 0, 0 };
    const tokens = [_]u32{ 101, 202, 303, 404 };
    var row_ids: [tokens.len * 16]i64 = undefined;
    nh.rowIds(prev[0..2], &tokens, &row_ids);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var expected: [row_ids.len * dim]u16 = undefined;
    var below: usize = 0;
    var above: usize = 0;
    {
        var hdr_buf: [256]u8 = undefined;
        const hdr = try std.fmt.bufPrint(
            &hdr_buf,
            "{{\"model.layers.1.ple.ple_embedding.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
            .{ nh.total_rows, dim, table_bytes },
        );
        var len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_le, hdr.len, .little);
        const data_start: u64 = 8 + hdr.len;

        // Sparse file: only the rows below take disk space. Every other row reads as zeros, so an
        // offset that wraps at 32 bits gives wrong values here.
        const file = try tmp.dir.createFile(io, "model.safetensors", .{});
        defer file.close(io);
        try file.setLength(io, data_start + table_bytes);
        try file.writePositionalAll(io, &len_le, 0);
        try file.writePositionalAll(io, hdr, 8);
        for (row_ids, 0..) |rid, item| {
            const row: u64 = @intCast(rid);
            if (row < boundary_row) below += 1 else above += 1;
            const want = expected[item * dim ..][0..dim];
            var raw: [dim * 2]u8 = undefined;
            for (want, 0..) |*w, ci| {
                w.* = ple_hash.bf16Rne(@floatFromInt(1 + (row * 31 + ci * 7) % 101));
                std.mem.writeInt(u16, raw[ci * 2 ..][0..2], w.*, .little);
            }
            try file.writePositionalAll(io, &raw, data_start + row * row_bytes);
        }
    }
    try testing.expect(below > 0 and above > 0);

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);
    var idx = try ckpt.indexCheckpointDir(a, dir_path);
    defer idx.deinit();
    const pd = try ple_storage.PleDiskTable.createWithCacheBytes(a, &idx, "model.layers.1", 4, 1024 * 1024);
    defer pd.destroy();
    try testing.expectEqual(nh.total_rows, pd.total_rows);

    // The second pass is served by the row cache.
    for (0..2) |_| {
        var out: [row_ids.len * dim]u16 = @splat(0);
        try pd.gatherLinear(&nh, prev, &tokens, dim, &out);
        try testing.expectEqualSlices(u16, &expected, &out);
    }
    try testing.expect(pd.cacheStats().hits > 0);
}

test "ple_storage: PleDiskTable fails closed on truncated shard, closed fd, and out-of-bounds row" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const eos: u32 = 151645;
    const nh = try ple_hash.NgramHash.init(248320, 3, 2, 16, 16, 1234, 0, eos);
    const total_rows: usize = @intCast(nh.total_rows);
    const dim: usize = 128;

    // 1. The shard shrinks to 16 payload bytes after it was opened -> MUST return PleDiskReadFailed!
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var hdr_buf: [512]u8 = undefined;
        const raw_bytes = total_rows * dim * 2;
        const hdr = try std.fmt.bufPrint(
            &hdr_buf,
            "{{\"model.layers.1.ple.ple_embedding.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
            .{ total_rows, dim, raw_bytes },
        );
        var file_bytes: std.ArrayList(u8) = .empty;
        defer file_bytes.deinit(a);
        var len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_le, hdr.len, .little);
        try file_bytes.appendSlice(a, &len_le);
        try file_bytes.appendSlice(a, hdr);
        const payload_start = file_bytes.items.len;
        try file_bytes.appendNTimes(a, 0xAB, raw_bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes.items });

        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir_path);
        var idx = try ckpt.indexCheckpointDir(a, dir_path);
        defer idx.deinit();

        const pd = try ple_storage.PleDiskTable.create(a, &idx, "model.layers.1", 4);
        defer pd.destroy();
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes.items[0 .. payload_start + 16] });

        const out = try a.alloc(u16, 4 * nh.n_heads * dim);
        defer a.free(out);
        const prev = [ple_hash.MAX_NGRAM_SIZE]u32{ eos, eos, 0, 0, 0, 0, 0, 0 };
        const toks = [_]u32{ 10, 20, 30, 40 };
        try testing.expectError(error.PleDiskReadFailed, pd.gatherLinear(&nh, prev, &toks, dim, out));

        // Async prefetch path MUST ALSO propagate PleDiskReadFailed!
        pd.submitGatherLinearAsync(&nh, prev, &toks, dim, out);
        try testing.expectError(error.PleDiskReadFailed, pd.waitGatherAsync());
    }

    // 2. Table smaller than NgramHash row range -> MUST return PleRowOutOfBounds (never silent zeros)!
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const tiny_rows: usize = 4;
        const payload = try a.alloc(u8, tiny_rows * dim * 2);
        defer a.free(payload);
        @memset(payload, 0x3F);
        try writeRealSafetensorsFile(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "model.layers.1.ple.ple_embedding.weight", .dtype = "BF16", .shape = &.{ tiny_rows, dim }, .payload = payload },
        });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir_path);
        var idx = try ckpt.indexCheckpointDir(a, dir_path);
        defer idx.deinit();

        const pd = try ple_storage.PleDiskTable.create(a, &idx, "model.layers.1", 2);
        defer pd.destroy();

        const out = try a.alloc(u16, nh.n_heads * dim);
        defer a.free(out);
        const prev = [ple_hash.MAX_NGRAM_SIZE]u32{ eos, eos, 0, 0, 0, 0, 0, 0 };
        const toks = [_]u32{12345};
        try testing.expectError(error.PleRowOutOfBounds, pd.gatherLinear(&nh, prev, &toks, dim, out));
    }

    // 3. B1 recovery: a failed gather (bad fd) must NOT poison subsequent gathers once fd is valid again.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const payload = try a.alloc(u8, total_rows * dim * 2);
        defer a.free(payload);
        for (0..total_rows * dim) |i| {
            std.mem.writeInt(u16, payload[i * 2 ..][0..2], ple_hash.bf16Rne(@as(f32, @floatFromInt(i % 97)) * 0.125), .little);
        }
        try writeRealSafetensorsFile(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "model.layers.1.ple.ple_embedding.weight", .dtype = "BF16", .shape = &.{ total_rows, dim }, .payload = payload },
        });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir_path);
        var idx = try ckpt.indexCheckpointDir(a, dir_path);
        defer idx.deinit();

        const pd = try ple_storage.PleDiskTable.create(a, &idx, "model.layers.1", 4);
        defer pd.destroy();

        const out_ref = try a.alloc(u16, 4 * nh.n_heads * dim);
        defer a.free(out_ref);
        const out_after = try a.alloc(u16, 4 * nh.n_heads * dim);
        defer a.free(out_after);
        const prev = [ple_hash.MAX_NGRAM_SIZE]u32{ eos, eos, 0, 0, 0, 0, 0, 0 };
        const toks = [_]u32{ 10, 20, 30, 40 };

        try pd.gatherLinear(&nh, prev, &toks, dim, out_ref);

        // Fail sync gather with invalid fd, restore fd, then sync gather again -> MUST succeed!
        const saved_fd = pd.store.shards[0].file.fd;
        pd.store.shards[0].file.fd = -1;
        try testing.expectError(error.PleDiskReadFailed, pd.gatherLinear(&nh, prev, &toks, dim, out_after));
        pd.store.shards[0].file.fd = saved_fd;
        @memset(out_after, 0);
        try pd.gatherLinear(&nh, prev, &toks, dim, out_after);
        try testing.expectEqualSlices(u16, out_ref, out_after);

        // Fail async gather (swallowed like errdefer), restore fd, then sync gather -> MUST succeed!
        pd.store.shards[0].file.fd = -1;
        pd.submitGatherLinearAsync(&nh, prev, &toks, dim, out_after);
        pd.waitGatherAsync() catch {};
        pd.store.shards[0].file.fd = saved_fd;
        @memset(out_after, 0);
        try pd.gatherLinear(&nh, prev, &toks, dim, out_after);
        try testing.expectEqualSlices(u16, out_ref, out_after);
    }
}

test "ple_storage: PleRowCache ceiling, hit/miss, eviction, duplicate batch, read error, and zero-alloc" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    // 1. Byte ceiling & sizing proofs (0 -> 0 bytes, oversized -> capped to table size, 256 MiB -> strictly <= 256 MiB).
    {
        const p_zero = ple_storage.PleRowCache.planForMb(0, 1024 * 1024, 4096, 128);
        try testing.expectEqual(@as(u64, 0), p_zero.allocated_bytes);
        try testing.expectEqual(@as(usize, 0), p_zero.total_capacity);

        const small_table_bytes: u64 = 65536;
        const small_rows: u64 = 256;
        const p_capped = ple_storage.PleRowCache.planForMb(999_999, small_table_bytes, small_rows, 128);
        try testing.expect(p_capped.allocated_bytes > 0);
        try testing.expect(p_capped.allocated_bytes <= small_table_bytes);
        try testing.expect(p_capped.total_capacity <= small_rows);

        const budget_256m: u64 = 256 * 1024 * 1024;
        const p_256 = ple_storage.PleRowCache.planForMb(256, 16 * 1024 * 1024 * 1024, 200_000_000, 128);
        try testing.expectEqual(@as(usize, ple_storage.PleRowCache.MAX_SHARDS), p_256.num_shards);
        try testing.expect(p_256.allocated_bytes <= budget_256m);
        try testing.expect(p_256.total_capacity > 900_000);

        // Verify exact allocation tracking with a counting allocator: init bytes == plan, and 0 allocs during get/put/evict.
        const CountingAlloc = struct {
            parent: std.mem.Allocator,
            live_bytes: usize = 0,
            alloc_calls: usize = 0,

            fn allocator(self: *@This()) std.mem.Allocator {
                return .{
                    .ptr = self,
                    .vtable = &.{
                        .alloc = allocFn,
                        .resize = resizeFn,
                        .remap = remapFn,
                        .free = freeFn,
                    },
                };
            }
            fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                const p = self.parent.rawAlloc(len, alignment, ret_addr) orelse return null;
                self.live_bytes += len;
                self.alloc_calls += 1;
                return p;
            }
            fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (!self.parent.rawResize(memory, alignment, new_len, ret_addr)) return false;
                self.live_bytes = self.live_bytes - memory.len + new_len;
                return true;
            }
            fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                const p = self.parent.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
                self.live_bytes = self.live_bytes - memory.len + new_len;
                return p;
            }
            fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.live_bytes -= memory.len;
                self.parent.rawFree(memory, alignment, ret_addr);
            }
        };
        var ca: CountingAlloc = .{ .parent = a };
        const budget: u64 = 16384; // one page, the smallest cache
        try testing.expectEqual(@as(u64, 0), ple_storage.PleRowCache.planForBytes(budget - 1, 512, 128).allocated_bytes);
        const plan = ple_storage.PleRowCache.planForBytes(budget, 512, 128);
        try testing.expect(plan.allocated_bytes > 0 and plan.allocated_bytes <= budget);
        var cache = (try ple_storage.PleRowCache.init(ca.allocator(), plan, 128)).?;
        defer cache.deinit(ca.allocator());
        // One allocation of whole pages, so the plan is the memory that the cache really takes.
        try testing.expectEqual(plan.allocated_bytes, @as(u64, ca.live_bytes));
        try testing.expectEqual(@as(usize, 1), ca.alloc_calls);
        try testing.expectEqual(@as(u64, 0), plan.allocated_bytes % 16384);
        try testing.expectEqual(plan.allocated_bytes, cache.stats().allocated_bytes);

        var row: [128]u16 = undefined;
        var out_row: [128]u16 = undefined;
        for (0..128) |r| {
            @memset(&row, @intCast(r + 1));
            cache.put(r, &row);
            try testing.expect(cache.get(r, &out_row));
            try testing.expectEqualSlices(u16, &row, &out_row);
        }
        try testing.expectEqual(@as(usize, 1), ca.alloc_calls); // zero allocations after init!
        try testing.expect(cache.stats().evictions > 0);
    }

    // 2. End-to-end PleDiskTable with cache: hit, miss, eviction, duplicate batch, and read error recovery.
    const eos: u32 = 151645;
    const nh = try ple_hash.NgramHash.init(248320, 3, 2, 128, 16, 4242, 0, eos);
    const total_rows: usize = @intCast(nh.total_rows);
    const dim: usize = 128;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const payload = try a.alloc(u8, total_rows * dim * 2);
    defer a.free(payload);
    for (0..total_rows) |ri| {
        for (0..dim) |ci| {
            const bits: u16 = ple_hash.bf16Rne(@as(f32, @floatFromInt(@as(i32, @intCast((ri * 29 + ci * 13) % 211)) - 105)) * 0.03125);
            std.mem.writeInt(u16, payload[(ri * dim + ci) * 2 ..][0..2], bits, .little);
        }
    }
    try writeRealSafetensorsFile(a, tmp.dir, io, "model.safetensors", &.{
        .{ .name = "model.layers.1.ple.ple_embedding.weight", .dtype = "BF16", .shape = &.{ total_rows, dim }, .payload = payload },
    });
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);
    var idx = try ckpt.indexCheckpointDir(a, dir_path);
    defer idx.deinit();

    const pd_nocache = try ple_storage.PleDiskTable.createWithCacheBytes(a, &idx, "model.layers.1", 4, 0);
    defer pd_nocache.destroy();
    try testing.expectEqual(@as(u64, 0), pd_nocache.cacheBytes());

    // Generous cache (fits entire table up to table_raw_bytes).
    const pd_big = try ple_storage.PleDiskTable.createWithCacheBytes(a, &idx, "model.layers.1", 4, 16 * 1024 * 1024);
    defer pd_big.destroy();
    try testing.expect(pd_big.cacheBytes() > 0);
    try testing.expect(pd_big.cacheBytes() <= @as(u64, total_rows) * dim * 2);

    // Tiny cache (one page) to force CLOCK evictions and hash-table backward-shift deletions.
    const pd_evict = try ple_storage.PleDiskTable.createWithCacheBytes(a, &idx, "model.layers.1", 4, 16384);
    defer pd_evict.destroy();
    try testing.expect(pd_evict.cacheBytes() > 0 and pd_evict.cacheBytes() <= 16384);

    const prev = [ple_hash.MAX_NGRAM_SIZE]u32{ eos, eos, 0, 0, 0, 0, 0, 0 };
    const batch_toks = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const n_u16 = batch_toks.len * nh.n_heads * dim;
    const ref_out = try a.alloc(u16, n_u16);
    defer a.free(ref_out);
    const big_out = try a.alloc(u16, n_u16);
    defer a.free(big_out);
    try pd_nocache.gatherLinear(&nh, prev, &batch_toks, dim, ref_out);

    // Cold gather -> all misses; repeat gather -> 100% hits, 0 new misses, bit-exact!
    try pd_big.gatherLinear(&nh, prev, &batch_toks, dim, big_out);
    try testing.expectEqualSlices(u16, ref_out, big_out);
    const st1 = pd_big.cacheStats();
    try testing.expect(st1.misses > 0);

    @memset(big_out, 0);
    try pd_big.gatherLinear(&nh, prev, &batch_toks, dim, big_out);
    try testing.expectEqualSlices(u16, ref_out, big_out);
    const st2 = pd_big.cacheStats();
    try testing.expectEqual(st1.misses, st2.misses);
    try testing.expectEqual(st1.hits + batch_toks.len * nh.n_heads, st2.hits);

    // Same row twice (and 4x) in a single batch via gatherWindows -> bit-exact, zero duplicate corruption!
    const dup_wins = [_]u32{
        501, 502, 503,
        501, 502, 503,
        601, 602, 603,
        501, 502, 503,
        601, 602, 603,
        501, 502, 503,
    };
    const dup_m: usize = 6;
    const dup_ref = try a.alloc(u16, dup_m * nh.n_heads * dim);
    defer a.free(dup_ref);
    const dup_got = try a.alloc(u16, dup_m * nh.n_heads * dim);
    defer a.free(dup_got);
    try pd_nocache.gatherWindows(&nh, &dup_wins, dup_m, dim, dup_ref);
    try pd_big.gatherWindows(&nh, &dup_wins, dup_m, dim, dup_got);
    try testing.expectEqualSlices(u16, dup_ref, dup_got);
    @memset(dup_got, 0);
    try pd_big.gatherWindows(&nh, &dup_wins, dup_m, dim, dup_got);
    try testing.expectEqualSlices(u16, dup_ref, dup_got);

    // Eviction stress on `pd_evict`: gather 64 distinct tokens (> capacity), then re-gather -> evictions > 0 & bit-exact!
    var many_toks: [64]u32 = undefined;
    for (&many_toks, 0..) |*t, i| t.* = @intCast(1000 + i * 37);
    const many_ref = try a.alloc(u16, many_toks.len * nh.n_heads * dim);
    defer a.free(many_ref);
    const many_got = try a.alloc(u16, many_toks.len * nh.n_heads * dim);
    defer a.free(many_got);
    try pd_nocache.gatherLinear(&nh, prev, &many_toks, dim, many_ref);
    try pd_evict.gatherLinear(&nh, prev, &many_toks, dim, many_got);
    try testing.expectEqualSlices(u16, many_ref, many_got);
    try testing.expect(pd_evict.cacheStats().evictions > 0);
    @memset(many_got, 0);
    try pd_evict.gatherLinear(&nh, prev, &many_toks, dim, many_got);
    try testing.expectEqualSlices(u16, many_ref, many_got);

    // Failed read MUST NEVER enter the cache, and recovery MUST succeed bit-exact.
    const cold_win = [_]u32{ 99991, 99992, 99993 };
    const cold_ref = try a.alloc(u16, nh.n_heads * dim);
    defer a.free(cold_ref);
    const cold_got = try a.alloc(u16, nh.n_heads * dim);
    defer a.free(cold_got);
    try pd_nocache.gatherWindows(&nh, &cold_win, 1, dim, cold_ref);

    // Fresh cache so `cold_win` is guaranteed uncached.
    const pd_err = try ple_storage.PleDiskTable.createWithCacheBytes(a, &idx, "model.layers.1", 4, 16384);
    defer pd_err.destroy();
    const saved_fd = pd_err.store.shards[0].file.fd;
    pd_err.store.shards[0].file.fd = -1;
    try testing.expectError(error.PleDiskReadFailed, pd_err.gatherWindows(&nh, &cold_win, 1, dim, cold_got));
    pd_err.store.shards[0].file.fd = saved_fd;

    const hits_after_err = pd_err.cacheStats().hits;
    try testing.expectEqual(@as(u64, 0), hits_after_err);
    try pd_err.gatherWindows(&nh, &cold_win, 1, dim, cold_got);
    try testing.expectEqualSlices(u16, cold_ref, cold_got);
    // Still 0 hits on the first good read (proving failed read did NOT enter cache).
    try testing.expectEqual(@as(u64, 0), pd_err.cacheStats().hits);
    // Second good read hits every head!
    @memset(cold_got, 0);
    try pd_err.gatherWindows(&nh, &cold_win, 1, dim, cold_got);
    try testing.expectEqualSlices(u16, cold_ref, cold_got);
    try testing.expectEqual(@as(u64, nh.n_heads), pd_err.cacheStats().hits);
}

test "ple_storage: PleDiskTable serves two concurrent requests safely with PleRowCache" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const eos: u32 = 151645;
    const nh = try ple_hash.NgramHash.init(248320, 3, 2, 128, 16, 7777, 0, eos);
    const total_rows: usize = @intCast(nh.total_rows);
    const dim: usize = 128;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const payload = try a.alloc(u8, total_rows * dim * 2);
    defer a.free(payload);
    for (0..total_rows) |ri| {
        for (0..dim) |ci| {
            const bits: u16 = ple_hash.bf16Rne(@as(f32, @floatFromInt(@as(i32, @intCast((ri * 41 + ci * 17) % 199)) - 99)) * 0.03125);
            std.mem.writeInt(u16, payload[(ri * dim + ci) * 2 ..][0..2], bits, .little);
        }
    }
    try writeRealSafetensorsFile(a, tmp.dir, io, "model.safetensors", &.{
        .{ .name = "model.layers.1.ple.ple_embedding.weight", .dtype = "BF16", .shape = &.{ total_rows, dim }, .payload = payload },
    });
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);
    var idx = try ckpt.indexCheckpointDir(a, dir_path);
    defer idx.deinit();

    // Reference uncached outputs for two distinct request streams (32 tokens each -> 128 rows >= PARALLEL_MIN_ROWS).
    const pd_ref = try ple_storage.PleDiskTable.createWithCacheBytes(a, &idx, "model.layers.1", 2, 0);
    defer pd_ref.destroy();

    const m: usize = 32;
    const prev = [ple_hash.MAX_NGRAM_SIZE]u32{ eos, eos, 0, 0, 0, 0, 0, 0 };
    var toks_a: [m]u32 = undefined;
    var toks_b: [m]u32 = undefined;
    for (0..m) |i| {
        toks_a[i] = @intCast(200 + i * 13);
        toks_b[i] = @intCast(200 + ((i + 7) % m) * 19);
    }
    const ref_a = try a.alloc(u16, m * nh.n_heads * dim);
    defer a.free(ref_a);
    const ref_b = try a.alloc(u16, m * nh.n_heads * dim);
    defer a.free(ref_b);
    try pd_ref.gatherLinear(&nh, prev, &toks_a, dim, ref_a);
    try pd_ref.gatherLinear(&nh, prev, &toks_b, dim, ref_b);

    // Shared `PleDiskTable` with an eviction-forcing 16 KiB cache + 4 worker threads.
    const pd_shared = try ple_storage.PleDiskTable.createWithCacheBytes(a, &idx, "model.layers.1", 4, 16384);
    defer pd_shared.destroy();

    const WorkerCtx = struct {
        pd: *ple_storage.PleDiskTable,
        nh: *const ple_hash.NgramHash,
        prev: [ple_hash.MAX_NGRAM_SIZE]u32,
        toks: []const u32,
        ref: []const u16,
        out: []u16,
        failed: std.atomic.Value(bool) = .init(false),

        fn run(ctx: *@This()) void {
            for (0..64) |_| {
                @memset(ctx.out, 0);
                ctx.pd.gatherLinear(ctx.nh, ctx.prev, ctx.toks, 128, ctx.out) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                if (!std.mem.eql(u16, ctx.ref, ctx.out)) {
                    ctx.failed.store(true, .release);
                    return;
                }
            }
        }
    };

    const out_a = try a.alloc(u16, ref_a.len);
    defer a.free(out_a);
    const out_b = try a.alloc(u16, ref_b.len);
    defer a.free(out_b);

    var ctx_a: WorkerCtx = .{ .pd = pd_shared, .nh = &nh, .prev = prev, .toks = &toks_a, .ref = ref_a, .out = out_a };
    var ctx_b: WorkerCtx = .{ .pd = pd_shared, .nh = &nh, .prev = prev, .toks = &toks_b, .ref = ref_b, .out = out_b };

    const t_a = try std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx_a});
    const t_b = try std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx_b});
    t_a.join();
    t_b.join();

    try testing.expect(!ctx_a.failed.load(.acquire));
    try testing.expect(!ctx_b.failed.load(.acquire));
    const st = pd_shared.cacheStats();
    try testing.expect(st.hits > 0);
    try testing.expect(st.misses > 0);
    try testing.expect(st.evictions > 0);
    try testing.expect(st.allocated_bytes <= 16384);

    // R1: createWithPlan fails closed at runtime on mismatched cache plan (wrong head_dim or oversized capacity),
    // and gatherLinear/gatherWindows fail closed with PleRowWidthMismatch if caller width != table width.
    const bad_plan_width = try ple_storage.PleRowCache.planForTable(.bf16, 128, total_rows, @as(u64, total_rows) * 128, 1);
    try testing.expectError(
        error.PleCachePlanMismatch,
        ple_storage.PleDiskTable.createWithPlan(a, &idx, "model.layers.1", 2, bad_plan_width),
    );
    var bad_plan_rows = try ple_storage.PleRowCache.planForTable(.bf16, dim * 2, total_rows, @as(u64, total_rows) * dim * 2, 1);
    bad_plan_rows.total_capacity = total_rows + 1;
    try testing.expectError(
        error.PleCachePlanMismatch,
        ple_storage.PleDiskTable.createWithPlan(a, &idx, "model.layers.1", 2, bad_plan_rows),
    );
    var bad_out: [64 * 4]u16 = undefined;
    const one_tok = [_]u32{42};
    try testing.expectError(error.PleRowWidthMismatch, pd_shared.gatherLinear(&nh, prev, &one_tok, 64, &bad_out));
    const one_win = [_]u32{ 42, eos, eos };
    try testing.expectError(error.PleRowWidthMismatch, pd_shared.gatherWindows(&nh, &one_win, 1, 64, &bad_out));
}

test "ple_storage: HINT4v2 s16d16 (4096) level formula matches exact SHA-256 table digest" {
    const Sha256 = std.crypto.hash.sha2.Sha256;

    // s16d16: 256 selectors x 16 codes = 4096 int8 entries
    var s16d16_tbl: [4096]u8 = undefined;
    for (0..256) |sel| {
        for (0..16) |code| {
            const lv = ple_storage.decodeHint4v2S16D16Level(@intCast(sel), @intCast(code));
            try testing.expect(lv >= -127 and lv <= 127);
            s16d16_tbl[sel * 16 + code] = @bitCast(lv);
        }
    }
    var s16d16_dig: [32]u8 = undefined;
    Sha256.hash(&s16d16_tbl, &s16d16_dig, .{});
    const s16d16_hex = std.fmt.bytesToHex(s16d16_dig, .lower);
    try testing.expectEqualStrings("0e7a84528fea7ce9a4a66a2f9001367d61b5b54fcf74aed8bb216321232f629e", &s16d16_hex);
}
