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
    try testing.expectError(error.InvalidRoot, spec_tree.SpecTree.fromNodes(&.{ 1 }, &.{0}));
}

test "ple_storage: single-owner PleMode policy and exact speculative snapshot/restore" {
    try testing.expectEqual(@as(?ple_storage.PleMode, .cached), ple_storage.PleMode.parse("cached"));
    try testing.expectEqual(@as(?ple_storage.PleMode, .resident), ple_storage.PleMode.parse("resident"));
    try testing.expectEqual(@as(?ple_storage.PleMode, null), ple_storage.PleMode.parse("auto"));
    try testing.expectEqual(@as(?ple_storage.PleMode, null), ple_storage.PleMode.parse("mmap"));
    try testing.expectEqual(@as(?ple_storage.PleMode, null), ple_storage.PleMode.parse("ssd_mmap"));
    try testing.expectEqual(@as(?ple_storage.PleMode, null), ple_storage.PleMode.parse("CACHED"));

    // Defaults: .cached on hint8, .resident on oq4e & rdna_gguf; explicit cached refused on rdna_gguf.
    try testing.expectEqual(ple_storage.PleMode.cached, try ple_storage.resolvePleMode(null, .hint8));
    try testing.expectEqual(ple_storage.PleMode.resident, try ple_storage.resolvePleMode(null, .oq4e));
    try testing.expectEqual(ple_storage.PleMode.resident, try ple_storage.resolvePleMode(null, .rdna_gguf));
    try testing.expectEqual(ple_storage.PleMode.resident, try ple_storage.resolvePleMode(.resident, .hint8));
    try testing.expectEqual(ple_storage.PleMode.cached, try ple_storage.resolvePleMode(.cached, .oq4e));
    try testing.expectEqual(ple_storage.PleMode.resident, try ple_storage.resolvePleMode(.resident, .rdna_gguf));
    try testing.expectError(error.UnsupportedPleModeForRoute, ple_storage.resolvePleMode(.cached, .rdna_gguf));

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

    const formats = [_]qwen4.metal_weights.WrappedPleFormat{ .bf16, .hint4l_g16, .hint4xl_g16_m8, .q4_g32 };
    for (formats) |fmt| {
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
                // Shard 1 uses G64 + F16 scales/biases to verify both G32/BF16 and G64/F16 paths!
                for (0..2) |g2| {
                    const sc_f16: f16 = @floatCast(0.25 * @as(f32, @floatFromInt(1 + ((ri + g2) % 5))));
                    const bi_f16: f16 = @floatCast(-0.25 + 0.125 * @as(f32, @floatFromInt((ri + g2) % 4)));
                    std.mem.writeInt(u16, s1[ri * 4 + g2 * 2 ..][0..2], @bitCast(sc_f16), .little);
                    std.mem.writeInt(u16, b1[ri * 4 + g2 * 2 ..][0..2], @bitCast(bi_f16), .little);
                }
            }

            try writeRealSafetensorsFile(a, tmp.dir, io, "model.safetensors", &.{
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight", .dtype = "U32", .shape = &.{ r0, 16 }, .payload = w0 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales", .dtype = "BF16", .shape = &.{ r0, 4 }, .payload = s0 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases", .dtype = "BF16", .shape = &.{ r0, 4 }, .payload = b0 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.weight", .dtype = "U32", .shape = &.{ r1, 16 }, .payload = w1 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.scales", .dtype = "F16", .shape = &.{ r1, 2 }, .payload = s1 },
                .{ .name = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.biases", .dtype = "F16", .shape = &.{ r1, 2 }, .payload = b1 },
            });

            for (0..m * n_heads) |item| {
                const rid: usize = @intCast(expected_row_ids[item]);
                if (rid < r0) {
                    try ple_storage.decodePleRowBf16(.q4_g32, w0[rid * 64 ..][0..64], s0[rid * 8 ..][0..8], b0[rid * 8 ..][0..8], 4, false, expected_bf16[item * dim ..][0..dim]);
                } else {
                    const lr = rid - r0;
                    try ple_storage.decodePleRowBf16(.q4_g32, w1[lr * 64 ..][0..64], s1[lr * 4 ..][0..4], b1[lr * 4 ..][0..4], 2, true, expected_bf16[item * dim ..][0..dim]);
                }
            }
        } else {
            const rb: usize = switch (fmt) {
                .bf16 => dim * 2,
                .hint4l_g16 => 72,
                .hint4xl_g16_m8 => 76,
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
                    .hint4xl_g16_m8 => {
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
                try ple_storage.decodePleRowBf16(fmt, raw_all[rid * rb ..][0..rb], &.{}, &.{}, 0, false, expected_bf16[item * dim ..][0..dim]);
            }
        }

        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir_path);
        var idx = try ckpt.indexCheckpointDir(a, dir_path);
        defer idx.deinit();

        const pd = try ple_storage.PleDiskTable.create(a, &idx, "model.layers.1", 4);
        defer pd.destroy();
        try testing.expectEqual(fmt, pd.format);
        try testing.expectEqual(@as(u64, total_rows), pd.total_rows);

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

test "ple_storage: PleDiskTable fails closed on truncated shard, closed fd, and out-of-bounds row" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const eos: u32 = 151645;
    const nh = try ple_hash.NgramHash.init(248320, 3, 2, 16, 16, 1234, 0, eos);
    const total_rows: usize = @intCast(nh.total_rows);
    const dim: usize = 128;

    // 1. Header declares `total_rows` BF16 rows, but payload is truncated to 16 bytes -> MUST return PleDiskReadFailed!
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
        try file_bytes.appendNTimes(a, 0xAB, 16); // deliberately truncated!
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes.items });

        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir_path);
        var idx = try ckpt.indexCheckpointDir(a, dir_path);
        defer idx.deinit();

        const pd = try ple_storage.PleDiskTable.create(a, &idx, "model.layers.1", 4);
        defer pd.destroy();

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
        const saved_fd = pd.store.fds[0];
        pd.store.fds[0] = -1;
        try testing.expectError(error.PleDiskReadFailed, pd.gatherLinear(&nh, prev, &toks, dim, out_after));
        pd.store.fds[0] = saved_fd;
        @memset(out_after, 0);
        try pd.gatherLinear(&nh, prev, &toks, dim, out_after);
        try testing.expectEqualSlices(u16, out_ref, out_after);

        // Fail async gather (swallowed like errdefer), restore fd, then sync gather -> MUST succeed!
        pd.store.fds[0] = -1;
        pd.submitGatherLinearAsync(&nh, prev, &toks, dim, out_after);
        pd.waitGatherAsync() catch {};
        pd.store.fds[0] = saved_fd;
        @memset(out_after, 0);
        try pd.gatherLinear(&nh, prev, &toks, dim, out_after);
        try testing.expectEqualSlices(u16, out_ref, out_after);
    }
}
