// SPDX-License-Identifier: Apache-2.0
//! The whole real oQ4e pack, all 40 layers at full size, through the loader without weights: every
//! matrix has a kernel at every row count, and a matrix without one is refused by name at load.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const layout = @import("oq4e_pack_layout.zig");

const mw = qwen4.model_weights;
const M5_ULTRA: mw.ServeLimits = .{ .profile = .{ .arch_size = 'd', .gpu_cores = 80 }, .max_rows = 18432 };
const M5_MAX: mw.ServeLimits = .{ .profile = .{ .arch_size = 's', .gpu_cores = 40 }, .max_rows = 18432 };

const Change = struct { base: []const u8, bits: u64, group: u64 };

/// Runs the loader's plan pass on the pack, with one matrix stored in another format if asked.
fn planPack(limits: mw.ServeLimits, change: ?Change, refusal_out: ?*mw.Refusal) !u64 {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pack = try layout.build(a, .{});
    var config_json = pack.config_json;
    var idx: qwen4.checkpoint_loader.CheckpointIndex = .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .skipped_vision_count = 0,
        .has_mtp_tensors = true,
        .has_dflash2_tensors = false,
    };
    for (pack.tensors) |t| {
        var shape: [8]u64 = @splat(0);
        @memcpy(shape[0..t.shape.len], t.shape);
        var dtype = t.dtype;
        if (change) |c| {
            const base = if (t.affine) |af| af.base else if (std.mem.endsWith(u8, t.name, ".weight")) t.name[0 .. t.name.len - 7] else t.name;
            if (std.mem.eql(u8, base, c.base)) {
                const k = if (t.affine) |af| @divExact(t.shape[t.shape.len - 1] * (if (af.field == .weight) 32 else af.group), if (af.field == .weight) af.bits else 1) else t.shape[t.shape.len - 1];
                const field = if (t.affine) |af| af.field else .weight;
                shape[t.shape.len - 1] = if (field == .weight) k * c.bits / 32 else k / c.group;
                if (t.affine == null) {
                    // A plain matrix becomes quantized: add its scales and biases.
                    dtype = "U32";
                    var g_shape = shape;
                    g_shape[t.shape.len - 1] = k / c.group;
                    for ([_][]const u8{ "scales", "biases" }) |s| {
                        try put(&idx, a, try std.fmt.allocPrint(a, "{s}.{s}", .{ base, s }), "BF16", g_shape, t.shape.len);
                    }
                }
            }
        }
        try put(&idx, a, t.name, dtype, shape, t.shape.len);
    }
    if (change) |c| {
        const entry = try std.fmt.allocPrint(a, "\"mode\":\"affine\",\"{s}\":{{\"bits\":{d},\"group_size\":{d},\"mode\":\"affine\"}},\"unused\"", .{ c.base, c.bits, c.group });
        const old = try std.fmt.allocPrint(a, "\"{s}\":{{\"bits\":8,\"group_size\":64", .{c.base});
        const new = try std.fmt.allocPrint(a, "\"{s}\":{{\"bits\":{d},\"group_size\":{d}", .{ c.base, c.bits, c.group });
        config_json = if (std.mem.indexOf(u8, config_json, old) != null)
            try std.mem.replaceOwned(u8, a, config_json, old, new)
        else
            try std.mem.replaceOwned(u8, a, config_json, "\"mode\":\"affine\",\"language_model.lm_head\"", try std.fmt.allocPrint(a, "{s}:false,\"language_model.lm_head\"", .{entry}));
    }
    const cfg = try qwen4.config.parseConfigJson(a, config_json);
    var qm = try qwen4.config.parseQuantConfig(testing.allocator, config_json);
    defer qm.deinit();
    return mw.planServableWeights(testing.allocator, &idx, cfg, .oq4e, &qm, limits, refusal_out);
}

fn put(idx: *qwen4.checkpoint_loader.CheckpointIndex, a: std.mem.Allocator, name: []const u8, dtype: []const u8, shape: [8]u64, ndim: usize) !void {
    var bytes: u64 = if (std.mem.eql(u8, dtype, "BF16")) 2 else if (std.mem.eql(u8, dtype, "I64")) 8 else 4;
    for (shape[0..ndim]) |d| bytes *= d;
    try idx.tensors.put(a, name, .{ .shard_index = 0, .file_offset = 0, .entry = .{
        .name = name,
        .dtype = dtype,
        .shape = shape,
        .ndim = @intCast(ndim),
        .data_start = 0,
        .data_end = bytes,
    } });
}

test "oq4e pack layout: 2927 tensors, and every matrix is served at 1..18432 rows" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    // 3260 in the pack; the other 333 are the vision tower.
    try testing.expectEqual(@as(usize, 2927), (try layout.build(arena.allocator(), .{})).tensors.len);
    _ = try planPack(M5_ULTRA, null, null);
    _ = try planPack(M5_MAX, null, null);
}

test "oq4e pack layout: a matrix without a kernel is refused at load with name, format and shape" {
    const gate = "language_model.model.layers.7.mlp.shared_expert_gate";
    var r_gate: mw.Refusal = .{};
    try testing.expectError(error.UnsupportedLinearLayout, planPack(M5_ULTRA, .{ .base = gate, .bits = 4, .group = 32 }, &r_gate));
    // Pinned turbonax still serves M=1 via unaligned Q4-G32 qmv_fast[1] (fails at 2 rows);
    // once turbonax trims that odd-N bundle, M=1 is refused too (fails at 1 rows).
    try testing.expect(
        std.mem.eql(u8, r_gate.slice(), gate ++ ": affine bits=4 group_size=32 shape=[1,2048]: no kernel for 1 rows") or
            std.mem.eql(u8, r_gate.slice(), gate ++ ": affine bits=4 group_size=32 shape=[1,2048]: no kernel for 2 rows"),
    );

    const router = "language_model.model.layers.0.mlp.gate";
    var r_router: mw.Refusal = .{};
    try testing.expectError(error.UnsupportedLinearLayout, planPack(M5_ULTRA, .{ .base = router, .bits = 8, .group = 64 }, &r_router));
    try testing.expectEqualStrings(router ++ ": affine bits=8 group_size=64 shape=[256,2048]: the router kernels read bf16 only", r_router.slice());

    const mtp = "mtp.fc_hidden";
    var r_mtp: mw.Refusal = .{};
    try testing.expectError(error.UnsupportedLinearLayout, planPack(M5_MAX, .{ .base = mtp, .bits = 4, .group = 32 }, &r_mtp));
    try testing.expect(std.mem.startsWith(u8, r_mtp.slice(), mtp ++ ": affine bits=4 group_size=32"));
}

test "oq4e pack layout (#3): plan-mode loader joins GDN in_proj_qkvzab and BufferPlan accounts gdn_qkvzab for M=1 only" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pack = try layout.build(a, .{});
    var idx: qwen4.checkpoint_loader.CheckpointIndex = .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .skipped_vision_count = 0,
        .has_mtp_tensors = true,
        .has_dflash2_tensors = false,
    };
    for (pack.tensors) |t| {
        var shape: [8]u64 = @splat(0);
        @memcpy(shape[0..t.shape.len], t.shape);
        try put(&idx, a, t.name, t.dtype, shape, t.shape.len);
    }
    const cfg = try qwen4.config.parseConfigJson(a, pack.config_json);
    var qm = try qwen4.config.parseQuantConfig(testing.allocator, pack.config_json);
    defer qm.deinit();

    var sink = mw.WeightSink.forPlan(null);
    var loaded = try mw.loadModelWeightsWithSink(testing.allocator, &sink, &idx, cfg, .oq4e, &qm, .{});
    defer loaded.deinit();

    const fd = qwen4.routes.forward_dataflow;
    var gdn_cnt: usize = 0;
    for (loaded.layers) |lw| {
        switch (lw.attn) {
            .linear => |g| {
                gdn_cnt += 1;
                try testing.expect(fd.canUseOq4eJoinedGdnQkvzab(g));
                try testing.expect(g.in_proj_qkvzab != null);
                try testing.expect(mw.isAffineQ8G64(g.in_proj_qkvzab.?));
                try testing.expectEqual(@as(i32, @intCast(fd.OQ4E_GDN_JOINED_QKVZAB_N)), g.in_proj_qkvzab.?.affine.w_q.shape[0]);
                try testing.expect(g.in_proj_qkvz != null);
                try testing.expect(g.in_proj_ab != null);
            },
            .full => {},
        }
    }
    try testing.expectEqual(@as(usize, 30), gdn_cnt);

    // Decode M=1 enables gdn_qkvzab (`[1, 12352] bf16`); M=4 verify and M=512 prefill keep it disabled.
    const caps = fd.FastWeightCaps.fromWeights(&loaded, true);
    const dec_plan = fd.buildScratchBufferPlan(.{
        .cfg = cfg,
        .active_route = .oq4e,
        .regime = .decode_batch,
        .tokens_in_step = 1,
        .qsa_nb = 4096,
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
        .fast_caps = caps,
        .has_persistent_qsa_pool_q = true,
    });
    try testing.expect(dec_plan.plan.slots[dec_plan.gdn_qkvzab].enabled);
    try testing.expectEqual(@as(i32, @intCast(fd.OQ4E_GDN_JOINED_QKVZAB_N)), dec_plan.plan.slots[dec_plan.gdn_qkvzab].shape[1]);

    for ([_]struct { regime: qwen4.routes.forward_plan.ExecRegime, m: u32 }{
        .{ .regime = .decode_batch, .m = 4 },
        .{ .regime = .prefill, .m = 512 },
    }) |case| {
        const plan = fd.buildScratchBufferPlan(.{
            .cfg = cfg,
            .active_route = .oq4e,
            .regime = case.regime,
            .tokens_in_step = case.m,
            .qsa_nb = 4096,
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
            .fast_caps = caps,
            .has_persistent_qsa_pool_q = false,
        });
        try testing.expect(!plan.plan.slots[plan.gdn_qkvzab].enabled);
    }
}
