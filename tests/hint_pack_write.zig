// SPDX-License-Identifier: Apache-2.0
//! Writes a pack of `hint_pack_layout.zig` with random weights. Only eight tokens can come out, so that random
//! drafts hit.

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");
const layout = @import("hint_pack_layout.zig");

const LIVE = 8;

/// The tokens that can come out: with 1024 tokens 7, 135, 263, ...
fn isLive(token: usize, vocab: usize) bool {
    return token % (vocab / LIVE) == 7;
}

/// The check step picks its best token from a short list that a 2-bit copy of the head makes. With these rows the copy
/// is exact. They come in pairs of opposite sign, so that one live logit is always above zero; all others are almost zero.
fn fillHead(bytes: []u8, vocab: usize) void {
    const levels = [4]i8{ -96, -32, 32, 96 };
    for (bytes) |*x| x.* = @bitCast(levels[x.* & 3]);
    const row = bytes.len / vocab;
    for (0..vocab / 2) |t| {
        if (!isLive(t, vocab)) continue;
        for (bytes[t * row ..][0..row], bytes[(t + vocab / 2) * row ..][0..row]) |x, *y| y.* = @bitCast(-@as(i8, @bitCast(x)));
    }
}

/// Packed-trunk HINTv2 equivalent of `fillHead`: each 256-block repeats plane 0 across all `bits`
/// planes so every entry is two-level (`0` or `(1<<bits)-1`, exact under Q2), and live rows come in
/// bitwise-inverted opposite-sign pairs `(t, t + vocab/2)` with identical `mscales`.
fn fillHeadHintV2Weight(bytes: []u8, vocab: usize) void {
    const row_bytes = bytes.len / vocab;
    const block_bytes = row_bytes / (2048 / 256);
    for (0..bytes.len / block_bytes) |b| {
        const block = bytes[b * block_bytes ..][0..block_bytes];
        for (1..block_bytes / 32) |p| @memcpy(block[p * 32 ..][0..32], block[0..32]);
    }
    for (0..vocab / 2) |t| {
        if (!isLive(t, vocab)) continue;
        for (bytes[t * row_bytes ..][0..row_bytes], bytes[(t + vocab / 2) * row_bytes ..][0..row_bytes]) |x, *y| y.* = ~x;
    }
}

fn fillHeadHintV2Mscales(bytes: []u8, vocab: usize) void {
    const row_bytes = bytes.len / vocab;
    for (0..vocab / 2) |t| {
        if (!isLive(t, vocab)) continue;
        @memcpy(bytes[(t + vocab / 2) * row_bytes ..][0..row_bytes], bytes[t * row_bytes ..][0..row_bytes]);
    }
}

/// Fills one tensor. The sizes keep the outputs of every layer near 1.
fn fill(e: layout.Entry, bytes: []u8, r: std.Random, nh: ?*const qwen4.ple_hash.NgramHash, packed_expert: bool) void {
    const has = struct {
        fn f(name: []const u8, part: []const u8) bool {
            return std.mem.indexOf(u8, name, part) != null;
        }
    }.f;
    if (std.mem.eql(u8, e.dtype, "I64")) {
        if (nh) |h| {
            if (has(e.name, "layer_multipliers")) {
                @memcpy(bytes, std.mem.sliceAsBytes(h.multipliers[0..h.ngram_size]));
                return;
            }
            if (has(e.name, "ngram_heads_offsets")) {
                @memcpy(bytes, std.mem.sliceAsBytes(h.offsets[0..h.n_heads]));
                return;
            }
            if (has(e.name, "ngram_heads_vocab_sizes")) {
                @memcpy(bytes, std.mem.sliceAsBytes(h.vocab[0..h.n_heads]));
                return;
            }
        }
        @memset(bytes, 0);
        return;
    }
    if (std.mem.eql(u8, e.dtype, "F32")) {
        const v: []align(1) f32 = std.mem.bytesAsSlice(f32, bytes);
        if (has(e.name, "A_log")) {
            for (v) |*x| x.* = -2.0 + (r.float(f32) - 0.5) * 2.0;
        } else if (has(e.name, "lm_head")) {
            const vocab: usize = @intCast(e.shape[1]);
            for (v, 0..) |*x, i| x.* = if (isLive(i % vocab, vocab)) 0.008 else 1e-6;
        } else {
            const scale: f32 = if (has(e.name, "input_mix_weight_down")) 0.0005 else if (has(e.name, "input_mix_weight_up")) 0.002 else if (has(e.name, "experts") and packed_expert) 0.0015 else 0.0006;
            for (v) |*x| x.* = scale;
        }
        return;
    }
    if (!std.mem.eql(u8, e.dtype, "BF16")) {
        r.bytes(bytes);
        if (has(e.name, "lm_head")) {
            const vocab: usize = @intCast(e.shape[0]);
            if (std.mem.eql(u8, e.dtype, "I8")) {
                fillHead(bytes, vocab);
            } else if (std.mem.endsWith(u8, e.name, ".weight")) {
                fillHeadHintV2Weight(bytes, vocab);
            } else {
                fillHeadHintV2Mscales(bytes, vocab);
            }
        } else if (has(e.name, "ple_embedding")) {
            // A HINT4v2 row ends with its F32 scale.
            const row: usize = @intCast(e.shape[1]);
            for (0..@intCast(e.shape[0])) |i| {
                const scale: f32 = 0.01 + r.float(f32) * 0.05;
                std.mem.writeInt(u32, bytes[(i + 1) * row - 4 ..][0..4], @bitCast(scale), .little);
            }
        }
        return;
    }
    const v: []align(1) u16 = std.mem.bytesAsSlice(u16, bytes);
    if (has(e.name, "A_log")) {
        for (v) |*x| x.* = qs.f32ToBf16(-2.0 + (r.float(f32) - 0.5) * 2.0);
        return;
    }
    const center: f32 = if (has(e.name, "norm")) 1.0 else 0.0;
    const amp: f32 = if (has(e.name, "norm")) 0.2 //
        else if (has(e.name, "embed_tokens") or has(e.name, "dt_bias")) 0.25 //
        else if (has(e.name, "block_inject_weight")) 0.02 //
        else if (has(e.name, "conv1d")) 0.15 //
        else if (has(e.name, "ple_embedding")) 0.3 //
        else if (has(e.name, "mlp.gate.weight") or has(e.name, "codebook")) 0.15 //
        else if (has(e.name, "base_kernel")) 0.1 //
        else if (has(e.name, "hidden_projection")) 0.08 //
        else 0.04;
    for (v) |*x| x.* = qs.f32ToBf16(center + (r.float(f32) - 0.5) * 2.0 * amp);
}

/// Writes `config.json` and `model.safetensors`.
pub fn writePack(io: std.Io, dir: std.Io.Dir, a: std.mem.Allocator, pack: layout.Pack, seed: u64) !void {
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = pack.config_json });
    var nh_opt: ?qwen4.ple_hash.NgramHash = null;
    if (qwen4.config.parseConfigJson(a, pack.config_json)) |cfg| {
        if (cfg.has_ple) {
            nh_opt = try qwen4.ple_hash.NgramHash.init(
                cfg.vocab_size,
                cfg.ple.ngram_size,
                cfg.ple.heads_per_ngram,
                cfg.ple.ngram_vocab_size_base,
                cfg.ple.divisible_by,
                cfg.ple.seed,
                0,
                cfg.ngram_eos,
            );
        }
    } else |_| {}
    var prng = std.Random.DefaultPrng.init(seed);
    var f = try dir.createFile(io, "model.safetensors", .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, try layout.header(a, pack.entries));
    var largest: u64 = 0;
    for (pack.entries) |e| largest = @max(largest, layout.byteLen(e));
    const buf = try a.alloc(u8, @intCast(largest));
    defer a.free(buf);
    for (pack.entries) |e| {
        const bytes = buf[0..@intCast(layout.byteLen(e))];
        fill(e, bytes, prng.random(), if (nh_opt) |*h| h else null, layout.hasSiblingMscales(pack.entries, e.name));
        try f.writeStreamingAll(io, bytes);
    }
}
