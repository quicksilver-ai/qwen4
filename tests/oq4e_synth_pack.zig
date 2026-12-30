// SPDX-License-Identifier: Apache-2.0
//! Writes a small oQ4e pack with the tensor layout of the real one (`oq4e_pack_layout.zig`) and made-up
//! weights: 4 layers, 16 experts, a PLE table and the MTP head. For GPU tests that open a model folder.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const oq4e_pack_layout = @import("oq4e_pack_layout.zig");

pub const VOCAB: usize = 1024;

const SynthTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    bytes: []const u8,
};

fn writeSyntheticSafetensors(alloc: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, tensors: []const SynthTensor) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(alloc);
    try hdr.append(alloc, '{');
    var offset: u64 = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr.append(alloc, ',');
        const end = offset + t.bytes.len;
        try hdr.print(alloc, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        for (t.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(alloc, ',');
            try hdr.print(alloc, "{d}", .{d});
        }
        try hdr.print(alloc, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
        offset = end;
    }
    try hdr.append(alloc, '}');

    const f = try dir.createFile(io, sub_path, .{ .truncate = true });
    defer f.close(io);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.items.len, .little);
    try f.writeStreamingAll(io, &len_le);
    try f.writeStreamingAll(io, hdr.items);
    for (tensors) |t| try f.writeStreamingAll(io, t.bytes);
}

/// Writes `config.json` and `model.safetensors` to `dir`. Returns the config; the caller frees it.
pub fn write(alloc: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const PLE_BASE = 61;
    const hash = try qwen4.ple_hash.NgramHash.init(VOCAB, 3, 8, PLE_BASE, 512, (qwen4.ple_hash.PleConfig{}).seed, 0, 248044);
    const pack = try oq4e_pack_layout.build(a, .{
        .layers = 4,
        .vocab = VOCAB,
        .experts = 256, // diagnosis: the served number, so that the served MoE kernels run
        .ple_shards = 2,
        .ple_shard_rows = @divExact(hash.total_rows, 2),
        .ple_base = PLE_BASE,
    });
    var out: std.ArrayList(SynthTensor) = .empty;
    for (pack.tensors, 0..) |t, ti| {
        var elems: usize = 1;
        for (t.shape) |d| elems *= @intCast(d);
        const is_gate = std.mem.indexOf(u8, t.name, ".shared_expert_gate.") != null;
        var rng = std.Random.DefaultPrng.init(0x378A0000 + ti);
        const r = rng.random();
        if (std.mem.eql(u8, t.dtype, "U32")) {
            const bytes = try a.alloc(u8, elems * 4);
            r.bytes(bytes);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = bytes });
        } else if (std.mem.eql(u8, t.dtype, "I64")) {
            const v = try a.alloc(i64, elems);
            const from: []const i64 = if (std.mem.endsWith(u8, t.name, "vocab_sizes"))
                &hash.vocab
            else if (std.mem.endsWith(u8, t.name, "offsets"))
                &hash.offsets
            else
                &hash.multipliers;
            @memcpy(v, from[0..v.len]);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        } else {
            const v = try a.alloc(u16, elems);
            const af = t.affine;
            for (v) |*e| e.* = qs.f32ToBf16(if (af) |q| blk: {
                if (is_gate) break :blk if (q.field == .scales) 1.0 / 1024.0 else 0.0;
                const k: f32 = @floatFromInt(t.shape[t.shape.len - 1] * q.group);
                const top: f32 = @floatFromInt((@as(u32, 1) << @intCast(q.bits)) - 1);
                const step = @sqrt(12.0 / k) / top;
                break :blk if (q.field == .scales) step else -step * top / 2.0;
            } else if (std.mem.endsWith(u8, t.name, "linear_attn.norm.weight"))
                1.0
            else if (std.mem.endsWith(u8, t.name, ".weight_scale"))
                0.5
            else if (std.mem.endsWith(u8, t.name, ".self_attn.q_norm.weight") or std.mem.endsWith(u8, t.name, ".self_attn.k_norm.weight"))
                r.floatNorm(f32) * 0.1
            else if (std.mem.indexOf(u8, t.name, "norm") != null)
                0.0
            else if (std.mem.endsWith(u8, t.name, ".mlp.gate.weight"))
                r.floatNorm(f32) * 0.02
            else
                r.floatNorm(f32) * 0.2);
            try out.append(a, .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .bytes = std.mem.sliceAsBytes(v) });
        }
    }
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
    try writeSyntheticSafetensors(a, io, dir, "model.safetensors", out.items);
    return alloc.dupe(u8, pack.config_json);
}
