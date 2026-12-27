// SPDX-License-Identifier: Apache-2.0
//! Writes small SafeTensors packs with made-up weights, for GPU tests that open a model folder:
//! HINT8 and HINT4L packs in the size of the real model, and the parts to build other ones.

const std = @import("std");
const qs = @import("quicksilver");

pub const SynthTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    bytes: []u8,
};

pub fn fillBf16(dst: []align(1) u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| {
        const x: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
        v.* = qs.f32ToBf16(x);
    }
}

pub fn writeSyntheticSafetensors(alloc: std.mem.Allocator, io: std.Io, path: []const u8, tensors: []const SynthTensor) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(alloc);
    try hdr.append(alloc, '{');
    var offset: u64 = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr.append(alloc, ',');
        const end = offset + t.bytes.len;
        var sb: [128]u8 = undefined;
        var s_len: usize = 0;
        for (t.shape, 0..) |d, di| {
            const part = try std.fmt.bufPrint(sb[s_len..], "{s}{d}", .{ if (di > 0) "," else "", d });
            s_len += part.len;
        }
        const entry = try std.fmt.allocPrint(alloc, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{
            t.name, t.dtype, sb[0..s_len], offset, end,
        });
        defer alloc.free(entry);
        try hdr.appendSlice(alloc, entry);
        offset = end;
    }
    try hdr.append(alloc, '}');

    const total = 8 + hdr.items.len + @as(usize, @intCast(offset));
    const buf = try alloc.alloc(u8, total);
    defer alloc.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.items.len, .little);
    @memcpy(buf[8 .. 8 + hdr.items.len], hdr.items);
    var pos = 8 + hdr.items.len;
    for (tensors) |t| {
        @memcpy(buf[pos .. pos + t.bytes.len], t.bytes);
        pos += t.bytes.len;
    }
    const cwd = std.Io.Dir.cwd();
    const f = try cwd.createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, buf);
}

pub fn addSynthTensor(
    alloc: std.mem.Allocator,
    list: *std.ArrayList(SynthTensor),
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    fill_byte: u8,
    elem_bytes: usize,
) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const data = try alloc.alloc(u8, elems * elem_bytes);
    @memset(data, fill_byte);
    try list.append(alloc, .{
        .name = try alloc.dupe(u8, name),
        .dtype = dtype,
        .shape = try alloc.dupe(u64, shape),
        .bytes = data,
    });
}

pub fn addSynthF32Tensor(
    alloc: std.mem.Allocator,
    list: *std.ArrayList(SynthTensor),
    name: []const u8,
    shape: []const u64,
    val: f32,
) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const data = try alloc.alloc(u8, elems * 4);
    for (std.mem.bytesAsSlice(f32, data)) |*v| v.* = val;
    try list.append(alloc, .{
        .name = try alloc.dupe(u8, name),
        .dtype = "F32",
        .shape = try alloc.dupe(u64, shape),
        .bytes = data,
    });
}

pub fn addSynthBf16Tensor(
    alloc: std.mem.Allocator,
    list: *std.ArrayList(SynthTensor),
    name: []const u8,
    shape: []const u64,
    val: f32,
) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const data = try alloc.alloc(u8, elems * 2);
    const bits = qs.f32ToBf16(val);
    for (std.mem.bytesAsSlice(u16, data)) |*v| v.* = bits;
    try list.append(alloc, .{
        .name = try alloc.dupe(u8, name),
        .dtype = "BF16",
        .shape = try alloc.dupe(u64, shape),
        .bytes = data,
    });
}

pub fn addSynthF16Tensor(
    alloc: std.mem.Allocator,
    list: *std.ArrayList(SynthTensor),
    name: []const u8,
    shape: []const u64,
    val: f16,
) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const data = try alloc.alloc(u8, elems * 2);
    const bits: u16 = @bitCast(val);
    for (std.mem.bytesAsSlice(u16, data)) |*v| v.* = bits;
    try list.append(alloc, .{
        .name = try alloc.dupe(u8, name),
        .dtype = "F16",
        .shape = try alloc.dupe(u64, shape),
        .bytes = data,
    });
}

pub fn addSynthHcBlock(alloc: std.mem.Allocator, list: *std.ArrayList(SynthTensor), base: []const u8, with_inject: bool) !void {
    var kb: [256]u8 = undefined;
    try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.hc_norm.weight", .{base}), &.{ 4, 256 }, 1.0);
    try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_down.weight", .{base}), &.{ 64, 1024 }, 0.05);
    try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_up.weight", .{base}), &.{ 1024, 64 }, 0.05);
    if (with_inject) {
        try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.block_inject_weight.weight", .{base}), &.{ 4, 1024 }, 0.5);
    }
}

pub fn addSynthHcBlock2048(alloc: std.mem.Allocator, list: *std.ArrayList(SynthTensor), base: []const u8, with_inject: bool, hint8: bool) !void {
    var kb: [256]u8 = undefined;
    try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.hc_norm.weight", .{base}), &.{ 4, 2048 }, 1.0);
    if (hint8) {
        try addSynthTensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_down.weight", .{base}), "I8", &.{ 256, 8192 }, 3, 1);
        try addSynthF32Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_down.scales", .{base}), &.{ 32, 256 }, 0.005);
        try addSynthTensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_up.weight", .{base}), "I8", &.{ 8192, 256 }, 3, 1);
        try addSynthF32Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_up.scales", .{base}), &.{ 1, 8192 }, 0.005);
    } else {
        try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_down.weight", .{base}), &.{ 256, 8192 }, 0.02);
        try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.input_mix_weight_up.weight", .{base}), &.{ 8192, 256 }, 0.02);
    }
    if (with_inject) {
        try addSynthBf16Tensor(alloc, list, try std.fmt.bufPrint(&kb, "{s}.block_inject_weight.weight", .{base}), &.{ 4, 8192 }, 0.5);
    }
}

fn addRandBf16(a: std.mem.Allocator, list: *std.ArrayList(SynthTensor), name: []const u8, shape: []const u64, seed: u64, scale: f32) !void {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const raw = try a.alloc(u8, elems * 2);
    fillBf16(std.mem.bytesAsSlice(u16, raw), seed, scale);
    try list.append(a, .{
        .name = try a.dupe(u8, name),
        .dtype = "BF16",
        .shape = try a.dupe(u64, shape),
        .bytes = raw,
    });
}

fn addHint8(a: std.mem.Allocator, list: *std.ArrayList(SynthTensor), base: []const u8, n: usize, k: usize, seed: u64, scale: f32) !void {
    var kb: [256]u8 = undefined;
    const w_bytes = try a.alloc(u8, n * k);
    var s: u64 = seed;
    for (w_bytes) |*b| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const v: i8 = @intCast(@as(i32, @intCast((s >> 59) & 31)) - 16);
        b.* = @bitCast(v);
    }
    try list.append(a, .{
        .name = try a.dupe(u8, try std.fmt.bufPrint(&kb, "{s}.weight", .{base})),
        .dtype = "I8",
        .shape = try a.dupe(u64, &.{ @intCast(n), @intCast(k) }),
        .bytes = w_bytes,
    });
    try addSynthF32Tensor(a, list, try std.fmt.bufPrint(&kb, "{s}.scales", .{base}), &.{ @intCast(k / 256), @intCast(n) }, scale);
}

/// Random bytes. Every byte is a valid value for the I8, U8 and U64 weights of an expert.
fn addRandBytes(a: std.mem.Allocator, list: *std.ArrayList(SynthTensor), name: []const u8, dtype: []const u8, shape: []const u64, elem_bytes: usize, seed: u64) !void {
    try addSynthTensor(a, list, name, dtype, shape, 0, elem_bytes);
    var rng = std.Random.DefaultPrng.init(seed);
    rng.random().bytes(list.items[list.items.len - 1].bytes);
}

/// Writes a DFlash2 drafter with 2 layers and random weights to `dir`. It fits a trunk of
/// `writeMtpPack` with at least 4 layers.
pub fn writeDFlash2Pack(alloc: std.mem.Allocator, io: std.Io, dir: []const u8, vocab: usize, seed_base: u64) !void {
    const layers = 2;
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, dir);
    const cfg_json = try std.fmt.allocPrint(alloc, "{{\"hidden_size\":2048,\"vocab_size\":{d},\"num_hidden_layers\":{d}," ++
        "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":128,\"intermediate_size\":6144,\"sliding_window\":2048," ++
        "\"dflash_config\":{{\"block_size\":8,\"mask_token_id\":1,\"target_layer_ids\":[0,1,2],\"conv_kernel_size\":2," ++
        "\"conv_group_size\":16,\"selector_rank\":256,\"selector_top_k\":16}}}}", .{ vocab, layers });
    defer alloc.free(cfg_json);
    const cfg_path = try std.fs.path.join(alloc, &.{ dir, "config.json" });
    defer alloc.free(cfg_path);
    try cwd.writeFile(io, .{ .sub_path = cfg_path, .data = cfg_json });

    var tensors: std.ArrayList(SynthTensor) = .empty;
    defer {
        for (tensors.items) |t| {
            alloc.free(t.name);
            alloc.free(t.shape);
            alloc.free(t.bytes);
        }
        tensors.deinit(alloc);
    }
    const v: u64 = @intCast(vocab);
    try addRandBf16(alloc, &tensors, "fc.weight", &.{ 2048, 3 * 2048 }, seed_base, 0.05);
    try addSynthBf16Tensor(alloc, &tensors, "hidden_norm.weight", &.{2048}, 1.0);
    try addSynthBf16Tensor(alloc, &tensors, "norm.weight", &.{2048}, 1.0);
    try addRandBf16(alloc, &tensors, "candidate_selector.hidden_projection.weight", &.{ 256, 2048 }, seed_base + 1, 0.05);
    try addRandBf16(alloc, &tensors, "candidate_selector.predecessor_codebook", &.{ v, 256 }, seed_base + 2, 0.1);
    try addRandBf16(alloc, &tensors, "candidate_selector.successor_codebook", &.{ v, 256 }, seed_base + 3, 0.1);
    for (0..layers) |li| {
        const parts = [_]struct { name: []const u8, shape: []const u64, scale: f32 }{
            .{ .name = "self_attn.q_proj.weight", .shape = &.{ 2048, 2048 }, .scale = 0.05 },
            .{ .name = "self_attn.k_proj.weight", .shape = &.{ 256, 2048 }, .scale = 0.05 },
            .{ .name = "self_attn.v_proj.weight", .shape = &.{ 256, 2048 }, .scale = 0.05 },
            .{ .name = "self_attn.o_proj.weight", .shape = &.{ 2048, 2048 }, .scale = 0.05 },
            .{ .name = "mlp.gate_proj.weight", .shape = &.{ 6144, 2048 }, .scale = 0.05 },
            .{ .name = "mlp.up_proj.weight", .shape = &.{ 6144, 2048 }, .scale = 0.05 },
            .{ .name = "mlp.down_proj.weight", .shape = &.{ 2048, 6144 }, .scale = 0.05 },
            .{ .name = "attention_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .scale = 0.1 },
            .{ .name = "attention_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .scale = 0.02 },
            .{ .name = "mlp_conv.base_kernel", .shape = &.{ 2, 2, 2048 }, .scale = 0.1 },
            .{ .name = "mlp_conv.kernel_projection.weight", .shape = &.{ 512, 2048 }, .scale = 0.02 },
        };
        var kb: [128]u8 = undefined;
        for (parts, 0..) |p, pi| {
            const name = try std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ li, p.name });
            try addRandBf16(alloc, &tensors, name, p.shape, seed_base + 0x100 * (li + 1) + pi, p.scale);
        }
        for ([_][]const u8{ "input_layernorm", "post_attention_layernorm" }) |n| {
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "layers.{d}.{s}.weight", .{ li, n }), &.{2048}, 1.0);
        }
        for ([_][]const u8{ "q_norm", "k_norm" }) |n| {
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.{s}.weight", .{ li, n }), &.{128}, 1.0);
        }
    }
    const st_path = try std.fs.path.join(alloc, &.{ dir, "model.safetensors" });
    defer alloc.free(st_path);
    try writeSyntheticSafetensors(alloc, io, st_path, tensors.items);
}

/// A PLE on layer 1 (16 heads of width 128, BF16 table), and no MTP block.
pub const SynthPle = struct {
    ngram_vocab_size_base: u32,
    table_rows: usize,
};

pub const PackOptions = struct {
    vocab: usize,
    layers: usize,
    structured_lm_head: bool,
    seed_base: u64,
    experts: Experts = .hint8_constant,
    ple: ?SynthPle = null,

    pub const Experts = enum {
        /// All weights of all experts are the same. Enough for tests of the wiring.
        hint8_constant,
        hint8,
        hint4l,
    };
};

/// Builds a compact 2-layer (L0=GDN, L1=Full-Attn) + MTP full-35B-geometry (`H=2048, hq=16,
/// hkv=2, hd=256, hv=32, hk=16, dk=128, hint4l_quant` -> BF16 GDN state, joined QKVZ/QKVI,
/// HINT8 out_proj/o_proj) synthetic SafeTensors checkpoint that passes `verifyReady`.
pub fn writeVerifyReady2LayerMtpPack(
    alloc: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    vocab: usize,
    structured_lm_head: bool,
    seed_base: u64,
) ![]u8 {
    return writeVerifyReadyNLayerMtpPack(alloc, io, dir, vocab, 2, structured_lm_head, seed_base, null);
}

pub fn writeVerifyReadyNLayerMtpPack(
    alloc: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    vocab: usize,
    num_layers: usize,
    structured_lm_head: bool,
    seed_base: u64,
    ple: ?SynthPle,
) ![]u8 {
    return writeMtpPack(alloc, io, dir, .{ .vocab = vocab, .layers = num_layers, .structured_lm_head = structured_lm_head, .seed_base = seed_base, .ple = ple });
}

/// Writes `config.json` and `model.safetensors` to `dir`. Returns the config; the caller frees it.
pub fn writeMtpPack(alloc: std.mem.Allocator, io: std.Io, dir: []const u8, options: PackOptions) ![]u8 {
    const vocab = options.vocab;
    const num_layers = options.layers;
    const seed_base = options.seed_base;
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, dir);
    const full_interval: usize = if (num_layers >= 4) 4 else 2;
    var ple_buf: [160]u8 = undefined;
    const ple_json: []const u8 = if (options.ple) |p|
        try std.fmt.bufPrint(&ple_buf, "\"ple_layer_ids\":[2],\"ngram_size\":3,\"heads_per_ngram\":8,\"ngram_vocab_size_base\":{d}", .{p.ngram_vocab_size_base})
    else
        "\"has_ple\":false";
    const cfg_json = try std.fmt.allocPrint(
        alloc,
        "{{\"model_type\":\"qwen4_moe\",\"vocab_size\":{d},\"hidden_size\":2048,\"num_hidden_layers\":{d}," ++
            "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"max_position_embeddings\":4096," ++
            "\"full_attention_interval\":{d},\"hc_count\":4,\"hc_lowrank\":256,{s}," ++
            "\"num_experts\":8,\"num_experts_per_tok\":2,\"moe_intermediate_size\":512,\"shared_expert_intermediate_size\":512," ++
            "\"indexer_n_heads\":4,\"indexer_head_dim\":128,\"indexer_budget\":2048,\"indexer_compress_ratio\":4," ++
            "\"hint4l_quant\":{{\"expert_format\":\"{s}\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256}}}}",
        .{ vocab, num_layers, full_interval, ple_json, if (options.experts == .hint4l) "hint4l-g16" else "hint8" },
    );
    errdefer alloc.free(cfg_json);
    const cfg_path = try std.fs.path.join(alloc, &.{ dir, "config.json" });
    defer alloc.free(cfg_path);
    try cwd.writeFile(io, .{ .sub_path = cfg_path, .data = cfg_json });

    var tensors: std.ArrayList(SynthTensor) = .empty;
    defer {
        for (tensors.items) |t| {
            alloc.free(t.name);
            alloc.free(t.shape);
            alloc.free(t.bytes);
        }
        tensors.deinit(alloc);
    }

    try addRandBf16(alloc, &tensors, "model.embed_tokens.weight", &.{ @intCast(vocab), 2048 }, seed_base + 1, 0.35);
    if (options.structured_lm_head) {
        const w_bytes = try alloc.alloc(u8, vocab * 2048);
        var s: u64 = seed_base + 2;
        for (w_bytes, 0..) |*b, idx| {
            s = s *% 6364136223846793005 +% 1442695040888963407;
            const row = idx / 2048;
            const col = idx % 2048;
            const base_v: i32 = @as(i32, @intCast((s >> 59) & 31)) - 16;
            var val: i32 = base_v;
            if (row % 32 == 5) {
                const cluster = row / 32;
                const band = (cluster / 2) * 32;
                const sign: i32 = if ((cluster & 1) == 0) 112 else -112;
                if (col >= band and col < band + 32) val = sign;
            }
            b.* = @bitCast(@as(i8, @intCast(std.math.clamp(val, -120, 120))));
        }
        try tensors.append(alloc, .{
            .name = try alloc.dupe(u8, "lm_head.weight"),
            .dtype = "I8",
            .shape = try alloc.dupe(u64, &.{ @intCast(vocab), 2048 }),
            .bytes = w_bytes,
        });
        const s_bytes = try alloc.alloc(u8, 8 * vocab * 4);
        const sf = std.mem.bytesAsSlice(f32, s_bytes);
        for (0..8) |bi| {
            for (0..vocab) |row| {
                sf[bi * vocab + row] = if (row % 32 == 5) (0.025 + 0.0007 * @as(f32, @floatFromInt(row / 32))) else 0.004;
            }
        }
        try tensors.append(alloc, .{
            .name = try alloc.dupe(u8, "lm_head.scales"),
            .dtype = "F32",
            .shape = try alloc.dupe(u64, &.{ 8, @intCast(vocab) }),
            .bytes = s_bytes,
        });
    } else {
        try addHint8(alloc, &tensors, "lm_head", vocab, 2048, seed_base + 2, 0.015);
    }
    try addSynthHcBlock2048(alloc, &tensors, "model.hyper_connection_mixer", false, true);

    for (0..num_layers) |li| {
        var lb: [128]u8 = undefined;
        const base = try std.fmt.bufPrint(&lb, "model.layers.{d}", .{li});
        var kb: [256]u8 = undefined;
        const lseed = seed_base + @as(u64, @intCast(li)) * 0x1000;
        try addSynthHcBlock2048(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.attn_hyper_connection", .{base}), true, true);
        try addSynthHcBlock2048(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp_hyper_connection", .{base}), true, true);
        const is_full = ((li + 1) % full_interval) == 0;
        if (!is_full) {
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_qkv", .{base}), 8192, 2048, lseed + 0x101, 0.008);
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_z", .{base}), 4096, 2048, lseed + 0x102, 0.008);
            try addRandBf16(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_a.weight", .{base}), &.{ 32, 2048 }, lseed + 0x103, 0.05);
            try addRandBf16(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_b.weight", .{base}), &.{ 32, 2048 }, lseed + 0x104, 0.05);
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj", .{base}), 2048, 4096, lseed + 0x105, 0.008);
            try addRandBf16(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.conv1d.weight", .{base}), &.{ 8192, 4 }, lseed + 0x106, 0.15);
            try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.A_log", .{base}), &.{32}, -0.15);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.dt_bias", .{base}), &.{32}, 0.2);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.linear_attn.norm.weight", .{base}), &.{128}, 1.0);
        } else {
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.q_proj", .{base}), 8192, 2048, lseed + 0x201, 0.008);
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.k_proj", .{base}), 512, 2048, lseed + 0x202, 0.008);
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.v_proj", .{base}), 512, 2048, lseed + 0x203, 0.008);
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.indexer.index_qk_proj", .{base}), 640, 2048, lseed + 0x204, 0.008);
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.o_proj", .{base}), 2048, 4096, lseed + 0x205, 0.008);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.q_norm.weight", .{base}), &.{256}, 1.0);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.k_norm.weight", .{base}), &.{256}, 1.0);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.indexer.q_layernorm.weight", .{base}), &.{128}, 1.0);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.self_attn.indexer.k_layernorm.weight", .{base}), &.{128}, 1.0);
        }
        if (options.ple) |ple| if (li == 1) {
            try addRandBf16(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.ple.ple_embedding.weight", .{base}), &.{ @intCast(ple.table_rows), 128 }, lseed + 0x401, 0.5);
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.ple.key_proj", .{base}), 8192, 2048, lseed + 0x402, 0.008);
            try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.ple.value_proj", .{base}), 2048, 2048, lseed + 0x403, 0.008);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.ple.norm_key.weight", .{base}), &.{8192}, 1.0);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.ple.norm_query.weight", .{base}), &.{8192}, 1.0);
            try addSynthBf16Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.ple.norm_conv.weight", .{base}), &.{8192}, 1.0);
            try addRandBf16(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.ple.conv1d.weight", .{base}), &.{ 8192, 2 }, lseed + 0x404, 0.15);
        };
        try addRandBf16(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.gate.weight", .{base}), &.{ 8, 2048 }, lseed + 0x301, 0.08);
        try addRandBf16(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert_gate.weight", .{base}), &.{2048}, lseed + 0x311, 0.12);
        try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.gate_proj", .{base}), 512, 2048, lseed + 0x321, 0.008);
        try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.up_proj", .{base}), 512, 2048, lseed + 0x331, 0.008);
        try addHint8(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.down_proj", .{base}), 2048, 512, lseed + 0x341, 0.008);
        switch (options.experts) {
            .hint8_constant => {
                try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.weight", .{base}), "I8", &.{ 8, 1024, 2048 }, 3, 1);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.scales", .{base}), &.{ 8, 8, 1024 }, 0.008);
                try addSynthTensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.weight", .{base}), "I8", &.{ 8, 2048, 512 }, 3, 1);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.scales", .{base}), &.{ 8, 2, 2048 }, 0.008);
            },
            // The bytes cover the full I8 range, so the scale is smaller than for the constant 3.
            .hint8 => {
                try addRandBytes(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.weight", .{base}), "I8", &.{ 8, 1024, 2048 }, 1, lseed + 0x351);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.scales", .{base}), &.{ 8, 8, 1024 }, 0.001);
                try addRandBytes(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.weight", .{base}), "I8", &.{ 8, 2048, 512 }, 1, lseed + 0x352);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.scales", .{base}), &.{ 8, 2, 2048 }, 0.001);
            },
            .hint4l => {
                try addRandBytes(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj", .{base}), "U8", &.{ 8, 1024, 1024 }, 1, lseed + 0x361);
                try addRandBytes(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.mscales", .{base}), "U64", &.{ 8, 1024, 8 }, 8, lseed + 0x362);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.gate_up_proj.scales", .{base}), &.{ 8, 1024, 8 }, 0.008);
                try addRandBytes(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj", .{base}), "U8", &.{ 8, 2048, 256 }, 1, lseed + 0x363);
                try addRandBytes(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.mscales", .{base}), "U64", &.{ 8, 2048, 2 }, 8, lseed + 0x364);
                try addSynthF32Tensor(alloc, &tensors, try std.fmt.bufPrint(&kb, "{s}.mlp.experts.down_proj.scales", .{base}), &.{ 8, 2048, 2 }, 0.008);
            },
        }
    }

    const st_path = try std.fs.path.join(alloc, &.{ dir, "model.safetensors" });
    defer alloc.free(st_path);
    if (options.ple != null) {
        try writeSyntheticSafetensors(alloc, io, st_path, tensors.items);
        return cfg_json;
    }

    // BF16 `mtp.*` block (all K % 64 == 0) — quantized at load to Q4-G64 when `MLX_SERVE_QWEN4_MTP_Q4=1`.
    try addSynthBf16Tensor(alloc, &tensors, "mtp.pre_fc_norm_embedding.weight", &.{2048}, 1.0);
    try addSynthBf16Tensor(alloc, &tensors, "mtp.pre_fc_norm_hidden.weight", &.{8192}, 1.0);
    try addRandBf16(alloc, &tensors, "mtp.fc_embedding.weight", &.{ 2048, 2048 }, seed_base + 0x501, 0.05);
    try addRandBf16(alloc, &tensors, "mtp.fc_hidden.weight", &.{ 2048, 2048 }, seed_base + 0x502, 0.05);
    try addSynthHcBlock2048(alloc, &tensors, "mtp.layers.0.attn_hyper_connection", true, false);
    try addSynthHcBlock2048(alloc, &tensors, "mtp.layers.0.mlp_hyper_connection", true, false);
    try addSynthHcBlock2048(alloc, &tensors, "mtp.hyper_connection_mixer", false, false);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.self_attn.q_proj.weight", &.{ 8192, 2048 }, seed_base + 0x503, 0.05);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.self_attn.k_proj.weight", &.{ 512, 2048 }, seed_base + 0x504, 0.05);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.self_attn.v_proj.weight", &.{ 512, 2048 }, seed_base + 0x505, 0.05);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", &.{ 640, 2048 }, seed_base + 0x506, 0.05);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.self_attn.o_proj.weight", &.{ 2048, 4096 }, seed_base + 0x507, 0.05);
    try addSynthBf16Tensor(alloc, &tensors, "mtp.layers.0.self_attn.q_norm.weight", &.{256}, 1.0);
    try addSynthBf16Tensor(alloc, &tensors, "mtp.layers.0.self_attn.k_norm.weight", &.{256}, 1.0);
    try addSynthBf16Tensor(alloc, &tensors, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", &.{128}, 1.0);
    try addSynthBf16Tensor(alloc, &tensors, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", &.{128}, 1.0);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.mlp.gate.weight", &.{ 8, 2048 }, seed_base + 0x508, 0.08);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.mlp.shared_expert_gate.weight", &.{2048}, seed_base + 0x509, 0.12);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", &.{ 512, 2048 }, seed_base + 0x50A, 0.05);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.mlp.shared_expert.up_proj.weight", &.{ 512, 2048 }, seed_base + 0x50B, 0.05);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.mlp.shared_expert.down_proj.weight", &.{ 2048, 512 }, seed_base + 0x50C, 0.05);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.mlp.experts.gate_up_proj.weight", &.{ 8, 1024, 2048 }, seed_base + 0x50D, 0.05);
    try addRandBf16(alloc, &tensors, "mtp.layers.0.mlp.experts.down_proj.weight", &.{ 8, 2048, 512 }, seed_base + 0x50E, 0.05);

    try writeSyntheticSafetensors(alloc, io, st_path, tensors.items);
    return cfg_json;
}
