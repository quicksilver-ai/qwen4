// SPDX-License-Identifier: Apache-2.0
//! The published packs, as `tests/data/pack_manifests/` lists them, through the loader without weights. Each must give
//! the kernels the same dtypes and shapes as the small pack that the GPU tests write, whatever form its files have.

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const turbonax_hc = @import("turbonax_hc");
const hint = @import("hint_pack_layout.zig");
const oq4e = @import("oq4e_pack_layout.zig");
const vision_weights_test = @import("vision_weights_test.zig");

const Allocator = std.mem.Allocator;
const mw = qwen4.model_weights;
const ckpt = qwen4.checkpoint_loader;
const M5_ULTRA: mw.ServeLimits = .{ .profile = .{ .arch_size = 'd', .gpu_cores = 80 }, .max_rows = 18432 };

const VOCAB = 248320;
const EXPERTS = 256;

fn readFile(a: Allocator, path: []const u8) ![]const u8 {
    errdefer std.debug.print("{s}: not readable; a pinned pack needs a manifest, see scripts/update-pack-manifests.sh\n", .{path});
    return std.Io.Dir.cwd().readFileAlloc(std.Io.Threaded.global_single_threaded.io(), path, a, .limited(1024 * 1024));
}

fn readManifest(a: Allocator, pack: []const u8) ![]const u8 {
    return readFile(a, try std.fmt.allocPrint(a, "tests/data/pack_manifests/{s}.tsv", .{pack}));
}

fn emptyIndex(a: Allocator) ckpt.CheckpointIndex {
    return .{
        .allocator = a,
        .shard_names = &.{},
        .manifests = &.{},
        .tensors = .empty,
        .ple_shard_count = 0,
        .has_mtp_tensors = true,
        .has_dflash2_tensors = false,
    };
}

fn put(idx: *ckpt.CheckpointIndex, a: Allocator, name: []const u8, dtype: []const u8, dims: []const u64) !void {
    var shape: [8]u64 = @splat(0);
    @memcpy(shape[0..dims.len], dims);
    const vision_name = qwen4.safetensors_manifest.visionTensorName(name);
    const map = if (vision_name != null) &idx.vision else &idx.tensors;
    try map.put(a, vision_name orelse name, .{ .shard_index = 0, .file_offset = 0, .entry = .{
        .name = name,
        .dtype = dtype,
        .shape = shape,
        .ndim = @intCast(dims.len),
        .data_start = 0,
        .data_end = hint.byteLen(.{ .name = name, .dtype = dtype, .shape = dims }),
    } });
}

/// The numbers of "0-2,4"; one 0 for "-", a name without a number.
fn numbers(a: Allocator, text: []const u8) ![]const u64 {
    if (std.mem.eql(u8, text, "-")) return &.{0};
    var out: std.ArrayList(u64) = .empty;
    var parts = std.mem.splitScalar(u8, text, ',');
    while (parts.next()) |part| {
        const dash = std.mem.indexOfScalar(u8, part, '-') orelse part.len;
        const first = try std.fmt.parseInt(u64, part[0..dash], 10);
        const last = if (dash == part.len) first else try std.fmt.parseInt(u64, part[dash + 1 ..], 10);
        for (first..last + 1) |n| try out.append(a, n);
    }
    return out.items;
}

fn manifestIndex(a: Allocator, manifest: []const u8) !ckpt.CheckpointIndex {
    var idx = emptyIndex(a);
    var lines = std.mem.tokenizeScalar(u8, manifest, '\n');
    while (lines.next()) |line| {
        if (line[0] == '#') continue;
        var f = std.mem.splitScalar(u8, line, '\t');
        const template = f.next().?;
        const layers = try numbers(a, f.next().?);
        const shards = try numbers(a, f.next().?);
        const dtype = f.next().?;
        var dims: std.ArrayList(u64) = .empty;
        var ds = std.mem.splitScalar(u8, f.next().?, 'x');
        while (ds.next()) |d| try dims.append(a, try std.fmt.parseInt(u64, d, 10));
        for (layers) |layer| for (shards) |shard| {
            var name = template;
            for ([_][]const u8{ "layers.", "blocks." }) |s| {
                name = try std.mem.replaceOwned(u8, a, name, try std.fmt.allocPrint(a, "{s}L.", .{s}), try std.fmt.allocPrint(a, "{s}{d}.", .{ s, layer }));
            }
            for ([_][]const u8{ "shard_", "shards." }) |s| {
                name = try std.mem.replaceOwned(u8, a, name, try std.fmt.allocPrint(a, "{s}S", .{s}), try std.fmt.allocPrint(a, "{s}{d}", .{ s, shard }));
            }
            try put(&idx, a, name, dtype, dims.items);
        };
    }
    return idx;
}

fn plan(a: Allocator, idx: *const ckpt.CheckpointIndex, config_json: []const u8, route: qwen4.route.ActiveRoute) !mw.PlannedWeights {
    const cfg = try qwen4.config.parseConfigJson(a, config_json);
    var quant: ?qwen4.config.QuantMap = if (route == .oq4e) try qwen4.config.parseQuantConfig(a, config_json) else null;
    var refusal: mw.Refusal = .{};
    errdefer std.debug.print("refusal: {s}\n", .{refusal.slice()});
    return mw.planServableWeightsDetailed(a, idx, cfg, route, if (quant) |*q| q else null, M5_ULTRA, .{ .refusal = &refusal });
}

/// One line for each tensor in `v`: where it is, its dtype and its shape.
fn describe(out: *std.ArrayList(u8), a: Allocator, path: []const u8, v: anytype) Allocator.Error!void {
    const T = @TypeOf(v);
    if (T == qs.Tensor) return out.print(a, "{s}: {s} {any}\n", .{ path, @tagName(v.dtype), v.shape[0..v.ndim] });
    switch (@typeInfo(T)) {
        .optional => if (v) |x| try describe(out, a, path, x),
        .@"struct" => |s| inline for (s.field_names) |name| {
            try describe(out, a, try std.fmt.allocPrint(a, "{s}.{s}", .{ path, name }), @field(v, name));
        },
        .@"union" => switch (v) {
            inline else => |x, tag| try describe(out, a, try std.fmt.allocPrint(a, "{s}.{s}", .{ path, @tagName(tag) }), x),
        },
        else => {},
    }
}

/// The first four layers hold every kind of layer: full attention on 3, the PLE on 1.
fn describeModel(a: Allocator, w: *const mw.LoadedQwen4Weights) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try describe(&out, a, "embed_tokens", w.embed_tokens);
    try describe(&out, a, "lm_head", w.lm_head);
    try describe(&out, a, "final_mixer", w.final_mixer);
    for (w.layers[0..4], 0..) |layer, li| try describe(&out, a, try std.fmt.allocPrint(a, "layers.{d}", .{li}), layer);
    return out.items;
}

fn expectShape(want: []const i32, t: qs.Tensor) !void {
    try testing.expectEqualSlices(i32, want, t.shape[0..t.ndim]);
}

/// Without weights there are no buffers, and a contract refuses an output in the buffer of an input. So each argument
/// gets a buffer number.
fn inBuffer(id: usize, t: qs.Tensor) qs.op_contract.ArgFacts {
    var facts = t.facts();
    facts.buffer_id = @intCast(id);
    return facts;
}

fn arg(id: usize, dtype: qs.DType, shape: []const i32) !qs.op_contract.ArgFacts {
    return inBuffer(id, try qs.Tensor.initContiguous(null, 0, null, shape, dtype));
}

const EPS: f32 = @bitCast(turbonax_hc.graphs.SUPPORTED_EPS_BITS);

/// The contracts of the kernels that read `hc_norm` of a HINT pack: decode, prompt, and the one for 9 to 1024 rows,
/// which takes two axes only.
fn expectHintHcKernelsTake(norm: qs.Tensor) !void {
    const l1 = turbonax_hc.hc_unified;
    const decode: qs.op_contract.Facts(l1.HcL1UnifiedArg) = .init(.{
        .h_in = try arg(1, .bfloat16, &.{ 8, 4, 2048 }),
        .norm_w = inBuffer(2, norm),
        .down_w = try arg(3, .int8, &.{ 256, 8192 }),
        .down_ms = null,
        .down_s = try arg(4, .float32, &.{ 32, 256 }),
        .down_b = null,
        .inj_w = null,
        .inj_s = null,
        .inj_b = null,
        .prev_out = null,
        .prev_inj = null,
        .h_next = null,
        .n4_out = try arg(5, .bfloat16, &.{ 8, 4, 2048 }),
        .down_part = try arg(6, .float32, &.{ 8, 4, 256 }),
        .inj_part = try arg(7, .float32, &.{ 8, 4, 4 }),
    });
    _ = try qs.op_contract.validate(&l1.HC_L1_UNIFIED_CONTRACT, .metal, &decode, .{ .quant = .hint8 });

    const down = turbonax_hc.prefill_down;
    const prompt_down: qs.op_contract.Facts(down.HcPrefillDownArg) = .init(.{
        .h_in = try arg(1, .bfloat16, &.{ 64, 4, 2048 }),
        .norm_w = inBuffer(2, norm),
        .down_q = try arg(3, .int8, &.{ 256, 8192 }),
        .down_s = try arg(4, .float32, &.{ 32, 256 }),
        .inj_w = null,
        .prev_out = null,
        .prev_inj = null,
        .h_next = null,
        .inv_rms = try arg(5, .float32, &.{ 64, 4 }),
        .down_part = try arg(6, .float16, &.{ 4, 64, 256 }),
        .inj_part = null,
    });
    _ = try qs.op_contract.validate(&down.HC_PREFILL_DOWN_CONTRACT, .metal, &prompt_down, EPS);

    const up = turbonax_hc.up_mix_prefill;
    const prompt_up: qs.op_contract.Facts(up.HcUpMixArg) = .init(.{
        .act_q = try arg(1, .int8, &.{ 64, 256 }),
        .act_s = try arg(2, .float32, &.{64}),
        .up_q = try arg(3, .int8, &.{ 8192, 256 }),
        .up_s = try arg(4, .float32, &.{ 1, 8192 }),
        .h_cur = try arg(5, .bfloat16, &.{ 64, 4, 2048 }),
        .norm_w = inBuffer(6, norm),
        .inv_rms = try arg(7, .float32, &.{ 64, 4 }),
        .mixed = try arg(8, .bfloat16, &.{ 64, 2048 }),
    });
    _ = try qs.op_contract.validate(&up.HC_UP_MIX_PREFILL_CONTRACT, .metal, &prompt_up, .bn128_swz1);

    const small = turbonax_hc.legacy_hc;
    const group: qs.op_contract.Facts(small.SmallMNormQuantArg) = .init(.{
        .h_in = try arg(1, .bfloat16, &.{ 17, 4, 2048 }),
        .norm_w = inBuffer(2, norm),
        .inj_w = null,
        .prev_out = null,
        .prev_inj = null,
        .h_next = null,
        .inv_rms = try arg(3, .float32, &.{ 17, 4 }),
        .xq = try arg(4, .int8, &.{ 17, 8192 }),
        .xs = try arg(5, .float32, &.{ 32, 17 }),
        .inj_part = null,
    });
    _ = try qs.op_contract.validate(&small.SMALLM_NORM_QUANT_CONTRACT, .metal, &group, {});
}

/// The contracts of the kernels that read the norms of an oQ4e pack: decode takes `hc_norm_raw`, the prompt `hc_norm`.
fn expectOq4eHcKernelsTake(hc: *const mw.HcTensorBlock) !void {
    const l1 = turbonax_hc.hc_unified;
    const decode: qs.op_contract.Facts(l1.HcL1UnifiedArg) = .init(.{
        .h_in = try arg(1, .bfloat16, &.{ 8, 4, 2048 }),
        .norm_w = inBuffer(2, hc.hc_norm_raw.?),
        .down_w = inBuffer(3, hc.down.affine.w_q),
        .down_ms = null,
        .down_s = inBuffer(4, hc.down.affine.scales),
        .down_b = inBuffer(5, hc.down.affine.biases),
        .inj_w = null,
        .inj_s = null,
        .inj_b = null,
        .prev_out = null,
        .prev_inj = null,
        .h_next = null,
        .n4_out = try arg(6, .bfloat16, &.{ 8, 4, 2048 }),
        .down_part = try arg(7, .float32, &.{ 8, 4, turbonax_hc.graphs.AFFINE_Q8G64_PARTS_COLS }),
        .inj_part = null,
    });
    _ = try qs.op_contract.validate(&l1.HC_L1_UNIFIED_CONTRACT, .metal, &decode, .{ .quant = .q8g64 });

    const norm = turbonax_hc.affine_q8g64_prefill_norm;
    const prompt: qs.op_contract.Facts(norm.HcAffineQ8G64PrefillNormArg) = .init(.{
        .h_in = try arg(1, .bfloat16, &.{ 64, 4, 2048 }),
        .norm_w = inBuffer(2, hc.hc_norm),
        .inject_w = null,
        .inject_s = null,
        .inject_b = null,
        .sigtab = null,
        .prev_out = null,
        .prev_inj = null,
        .xn = try arg(3, .bfloat16, &.{ 64, 4, 2048 }),
        .h_next = null,
        .inj = null,
    });
    _ = try qs.op_contract.validate(&norm.HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &prompt, .{});
}

fn expectPleKernelsTake(p: *const mw.PleLayerTensors) !void {
    const ple = turbonax_hc.ple;
    const joined: qs.op_contract.Facts(ple.PleGateNormJoinedArg) = .init(.{
        .j_out = try arg(1, .bfloat16, &.{ 64, 10240 }),
        .stream_in = try arg(2, .bfloat16, &.{ 64, 4, 2048 }),
        .norm_key = inBuffer(3, p.norm_key),
        .norm_query = inBuffer(4, p.norm_query),
        .norm_conv = inBuffer(5, p.norm_conv),
        .gv = try arg(6, .bfloat16, &.{ 64, 4, 2048 }),
        .gvn = try arg(7, .bfloat16, &.{ 64, 4, 2048 }),
    });
    _ = try qs.op_contract.validate(&ple.PLE_GATE_NORM_JOINED_CONTRACT, .metal, &joined, .{});

    const with_conv: qs.op_contract.Facts(ple.PleGateNormConvAddV2Arg) = .init(.{
        .j_out = try arg(1, .bfloat16, &.{ 64, 10240 }),
        .stream_in = try arg(2, .bfloat16, &.{ 64, 4, 2048 }),
        .norm_key = inBuffer(3, p.norm_key),
        .norm_query = inBuffer(4, p.norm_query),
        .norm_conv = inBuffer(5, p.norm_conv),
        .conv_w = inBuffer(6, p.conv_w),
        .prev_state = null,
        .prev_out = null,
        .prev_inj = null,
        .out = try arg(7, .bfloat16, &.{ 64, 4, 2048 }),
        .new_state = try arg(8, .bfloat16, &.{ @intCast(ple.STATE_LEN), 8192 }),
    });
    _ = try qs.op_contract.validate(&ple.PLE_GATE_NORM_CONV_ADD_V2_CONTRACT, .metal, &with_conv, .{});
}

const HintPack = struct { name: []const u8, kind: hint.ExpertKind, trunk: hint.TrunkKind = .hint8, section: []const u8 };
const HINT_PACKS = [_]HintPack{
    .{ .name = "Qwen4-35B-A3B-HINT8-E6-P4", .kind = .hint6v2_s16d16, .section = hint.HINT6V2_S16D16_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT8-E5-P4", .kind = .hint5v2_s16d16, .section = hint.HINT5V2_S16D16_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT8-E4-P4", .kind = .hint4v2_s16d16, .section = hint.HINT4V2_S16D16_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT6-E4-P4", .kind = .hint4v2_s16d16, .trunk = .hint6v2_s16d16, .section = hint.HINT6_E4_P4_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT5-E3-P4", .kind = .hint3v2_s16d16, .trunk = .hint5v2_s16d16, .section = hint.HINT5_E3_P4_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT4-E2-P4", .kind = .hint2v2_s4d8, .trunk = .hint4v2_s16d16, .section = hint.HINT4_E2_P4_SECTION },
    .{ .name = "Qwen4-35B-A3B-HINT8", .kind = .hint8, .section = hint.HINT8_SECTION },
};
const OQ4E_PACK = "Qwen4-35B-A3B-oQ4e-mtp";

test "pack manifests: every pinned pack has the manifest of its revision, and a row in this test" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pins: usize = 0;
    var parts = std.mem.splitSequence(u8, try readFile(a, "quickpack.yaml"), "source: hf://");
    _ = parts.next();
    while (parts.next()) |part| : (pins += 1) {
        const pin = part[0..std.mem.indexOfScalar(u8, part, '\n').?];
        errdefer std.debug.print("pin {s}\n", .{pin});
        const name = pin[std.mem.indexOfScalar(u8, pin, '/').? + 1 .. std.mem.indexOfScalar(u8, pin, '@').?];
        try testing.expect(std.mem.startsWith(u8, try readManifest(a, name), try std.fmt.allocPrint(a, "# {s}\n", .{pin})));
        for (HINT_PACKS) |p| {
            if (std.mem.eql(u8, p.name, name)) break;
        } else try testing.expectEqualStrings(OQ4E_PACK, name);
    }
    try testing.expectEqual(HINT_PACKS.len + 1, pins);
}

test "pack manifests: a published HINT pack loads with the shapes of the test pack" {
    for (HINT_PACKS) |p| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        errdefer std.debug.print("pack {s}\n", .{p.name});
        var small: hint.Model = .{ .vocab = VOCAB, .experts = EXPERTS, .kind = p.kind, .trunk_kind = p.trunk, .quant_section = p.section, .ple_rows = hint.PLE_ROWS };
        const test_pack = try hint.model(a, small);
        var test_idx = emptyIndex(a);
        for (test_pack.entries) |e| try put(&test_idx, a, e.name, e.dtype, e.shape);
        const ours = try plan(a, &test_idx, test_pack.config_json, .hint8);

        // Raw SafeTensors header parity: every tensor name, dtype, and shape of the 40-layer + MTP
        // `hint_pack_layout` model must match the published manifest 1-for-1 (no drift possible).
        const full_pack = try hint.model(a, .{
            .vocab = VOCAB,
            .layers = 40,
            .experts = EXPERTS,
            .kind = p.kind,
            .trunk_kind = p.trunk,
            .quant_section = p.section,
            .ple_layer = true,
            .mtp = true,
        });
        const published_idx = try manifestIndex(a, try readManifest(a, p.name));
        for (full_pack.entries) |e| {
            errdefer std.debug.print("tensor {s}\n", .{e.name});
            const pub_e = (published_idx.get(e.name) orelse return error.TestUnexpectedResult).entry;
            try testing.expectEqualStrings(e.dtype, pub_e.dtype);
            try testing.expectEqualSlices(u64, e.shape, pub_e.shape[0..pub_e.ndim]);
        }
        try testing.expectEqual(full_pack.entries.len, published_idx.tensors.count());

        small.layers = 40;
        const published = try plan(a, &published_idx, (try hint.model(a, small)).config_json, .hint8);
        try testing.expectEqualStrings(try describeModel(a, &ours.weights), try describeModel(a, &published.weights));

        const w = &published.weights;
        for (w.layers) |*l| for ([_]*const mw.HcTensorBlock{ &l.hc_attn, &l.hc_mlp }) |hc| {
            try expectShape(&.{ 4, 2048 }, hc.hc_norm);
            try expectHintHcKernelsTake(hc.hc_norm);
        };
        const mtp = &w.mtp.?;
        for ([_]*const mw.HcTensorBlock{ &w.final_mixer, &mtp.hc_attn, &mtp.hc_mlp, &mtp.mixer }) |hc| try expectShape(&.{ 4, 2048 }, hc.hc_norm);
        const ple = &w.layers[1].ple.?;
        for ([_]qs.Tensor{ ple.norm_key, ple.norm_query, ple.norm_conv }) |norm| try expectShape(&.{ 4, 2048 }, norm);
        try expectPleKernelsTake(ple);
        try expectShape(&.{8192}, mtp.pre_norm_hid);
    }
}

fn expectVisionEncoder(pack: []const u8, order: qwen4.vision_weights.PatchOrder) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var refusal: mw.Refusal = .{};
    errdefer std.debug.print("pack {s}, refusal: {s}\n", .{ pack, refusal.slice() });
    const idx = try manifestIndex(a, try readManifest(a, pack));
    const encoder = try qwen4.vision_weights.VisionPlan.init(a, &idx, try vision_weights_test.published(), &refusal);
    try testing.expectEqual(order, encoder.patch_order);
    try testing.expectEqual(@as(u64, 893_142_496), encoder.tensor_bytes);
}

test "pack manifests: every pinned pack has the whole vision encoder" {
    for (HINT_PACKS) |p| try expectVisionEncoder(p.name, .colour_first);
    try expectVisionEncoder(OQ4E_PACK, .colour_last);
}

test "pack manifests: companion NGRAM-HINT4 and DFlash2 manifests match hint_pack_layout and plan cleanly" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Companion PLE table pack (Qwen4-35B-A3B-NGRAM-HINT4.tsv): 128 shards, U8 [rows, 76].
    const ngram_manifest = try readManifest(a, "Qwen4-35B-A3B-NGRAM-HINT4");
    try testing.expect(std.mem.startsWith(u8, ngram_manifest, "# "));
    const ngram_idx = try manifestIndex(a, ngram_manifest);
    try testing.expectEqual(@as(usize, 128), ngram_idx.tensors.count());
    const shard0 = (ngram_idx.get("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") orelse return error.TestUnexpectedResult).entry;
    try testing.expectEqualStrings("U8", shard0.dtype);
    try testing.expectEqual(@as(u8, 2), shard0.ndim);
    try testing.expectEqual(@as(u64, 76), shard0.shape[1]);

    // 2. Companion DFlash2 drafter (Qwen4-35B-A3B-Dflash2.tsv): exact 81-tensor parity with hint.drafter.
    const df2_manifest = try readManifest(a, "Qwen4-35B-A3B-Dflash2");
    try testing.expect(std.mem.startsWith(u8, df2_manifest, "# "));
    const df2_idx = try manifestIndex(a, df2_manifest);
    const df2_pack = try hint.drafter(a, .{
        .vocab = VOCAB,
        .layers = 5,
        .target_layers = &.{ 19, 23, 27, 31, 35 },
        .conv = true,
    });
    for (df2_pack.entries) |e| {
        errdefer std.debug.print("dflash2 tensor {s}\n", .{e.name});
        const pub_e = (df2_idx.get(e.name) orelse return error.TestUnexpectedResult).entry;
        try testing.expectEqualStrings(e.dtype, pub_e.dtype);
        try testing.expectEqualSlices(u64, e.shape, pub_e.shape[0..pub_e.ndim]);
    }
    try testing.expectEqual(df2_pack.entries.len, df2_idx.tensors.count());

    // Plan the manifest DFlash2 drafter directly through drafter_dflash2.planWeightsMeta.
    var refusal: mw.Refusal = .{};
    errdefer std.debug.print("dflash2 refusal: {s}\n", .{refusal.slice()});
    const df2_cfg = try qwen4.drafter_dflash2.DFlash2Config.parseFromJson(a, df2_pack.config_json, &refusal);
    const meta = try qwen4.drafter_dflash2.planWeightsMeta(testing.allocator, &df2_idx, df2_cfg, .hint8, true, &refusal);
    try testing.expect(meta.all_q4);

    // Row 3 guard: served_capture's DFlash2 DynConv kernel_projection shape must equal the published manifest.
    const kp = (df2_idx.get("layers.0.attention_conv.kernel_projection.weight") orelse return error.TestUnexpectedResult).entry;
    try testing.expectEqual(@as(u8, 2), kp.ndim);
    try testing.expectEqual(@as(i32, @intCast(kp.shape[0])), qwen4.served_capture.CAPTURED_DFLASH2_CONV_PROJ_SHAPE[0]);
    try testing.expectEqual(@as(i32, @intCast(kp.shape[1])), qwen4.served_capture.CAPTURED_DFLASH2_CONV_PROJ_SHAPE[1]);
}

test "pack manifests: served_capture synthetic weights match loaded published manifests" {
    const Case = struct {
        pack: []const u8,
        route: qwen4.route.ActiveRoute,
        hint_spec: ?HintPack = null,
        variant: qwen4.served_capture.SyntheticVariant,
    };
    const cases = [_]Case{
        .{
            .pack = "Qwen4-35B-A3B-HINT8-E4-P4",
            .route = .hint8,
            .hint_spec = HINT_PACKS[2],
            .variant = .{
                .active_route = .hint8,
                .expert_kind = .hint4v2_s16d16,
                .trunk_format = .hint8,
                .joined = true,
                .ple_format = .hint4v2_s16d16,
                .ple_emb_dim = 2048,
                .ms = &.{1},
                .kv_positions = &.{0},
            },
        },
        .{
            .pack = "Qwen4-35B-A3B-HINT6-E4-P4",
            .route = .hint8,
            .hint_spec = HINT_PACKS[3],
            .variant = .{
                .active_route = .hint8,
                .expert_kind = .hint4v2_s16d16,
                .trunk_format = .hint6v2_s16d16,
                .joined = true,
                .ple_format = .hint4v2_s16d16,
                .ple_emb_dim = 2048,
                .ms = &.{1},
                .kv_positions = &.{0},
            },
        },
        .{
            .pack = "Qwen4-35B-A3B-HINT4-E2-P4",
            .route = .hint8,
            .hint_spec = HINT_PACKS[5],
            .variant = .{
                .active_route = .hint8,
                .expert_kind = .hint2v2_s4d8,
                .trunk_format = .hint4v2_s16d16,
                .joined = true,
                .ple_format = .hint4v2_s16d16,
                .ple_emb_dim = 2048,
                .ms = &.{1},
                .kv_positions = &.{0},
            },
        },
        .{
            .pack = OQ4E_PACK,
            .route = .oq4e,
            .variant = .{
                .active_route = .oq4e,
                .expert_kind = .q4_g64,
                .joined = true,
                .quant_gate = true,
                .ple_format = .q4_g32,
                .ple_emb_dim = 2048,
                .ms = &.{1},
                .kv_positions = &.{0},
            },
        },
    };
    for (cases) |c| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        errdefer std.debug.print("served_capture parity pack {s}\n", .{c.pack});

        const pub_idx = try manifestIndex(a, try readManifest(a, c.pack));
        const cfg_json = if (c.hint_spec) |hp|
            (try hint.model(a, .{
                .vocab = VOCAB,
                .layers = 40,
                .experts = EXPERTS,
                .kind = hp.kind,
                .trunk_kind = hp.trunk,
                .quant_section = hp.section,
                .ple_layer = true,
            })).config_json
        else
            (try oq4e.build(a, .{})).config_json;
        const published = try plan(a, &pub_idx, cfg_json, c.route);

        var synth = try qwen4.served_capture.buildSyntheticWeightsOnMock(testing.allocator, c.variant);
        defer synth.deinit(testing.allocator);
        try testing.expectEqualStrings(try describeModel(a, &published.weights), try describeModel(a, &synth.weights));
    }
}

test "pack manifests: the published oQ4e pack is the one of the test table, with both hyper-connection norms as a matrix" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const table = try oq4e.build(a, .{});
    const idx = try manifestIndex(a, try readManifest(a, OQ4E_PACK));
    for (table.tensors) |t| {
        errdefer std.debug.print("tensor {s}\n", .{t.name});
        const published = (idx.get(t.name) orelse return error.TestUnexpectedResult).entry;
        try testing.expectEqualStrings(t.dtype, published.dtype);
        try testing.expectEqualSlices(u64, t.shape, published.shape[0..published.ndim]);
    }
    try testing.expectEqual(table.tensors.len, idx.tensors.count());

    const planned = try plan(a, &idx, table.config_json, .oq4e);
    for (planned.weights.layers) |*l| for ([_]*const mw.HcTensorBlock{ &l.hc_attn, &l.hc_mlp }) |hc| {
        try expectShape(&.{ 4, 2048 }, hc.hc_norm);
        try expectShape(&.{ 4, 2048 }, hc.hc_norm_raw.?);
        try expectOq4eHcKernelsTake(hc);
    };
    try expectPleKernelsTake(&planned.weights.layers[1].ple.?);
}
