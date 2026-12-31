// SPDX-License-Identifier: Apache-2.0
//! Reads the committed layout of the real Qwen4-35B-A3B-oQ4e-mtp pack
//! (`tests/data/qwen4_oq4e_pack_layout.tsv`). Tests build their model from it, so a format or shape
//! the real pack uses cannot be missing from a test.

const std = @import("std");

const TABLE = @embedFile("data/qwen4_oq4e_pack_layout.tsv");

pub const Tensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    /// Matrix behind this tensor; null for plain tensors.
    affine: ?Affine = null,
};

pub const Affine = struct { base: []const u8, field: enum { weight, scales, biases }, bits: u64, group: u64 };

/// What a small copy of the pack leaves out. Every matrix keeps its real rows and columns, except the
/// three counts here, which no trunk kernel choice depends on.
pub const Size = struct {
    layers: u64 = 40,
    vocab: u64 = 248320,
    experts: u64 = 256,
    ple_shards: u64 = 128,
    ple_shard_rows: u64 = 1250028,
    /// `ngram_vocab_size_base`: each PLE head hashes into about this many rows.
    ple_base: u64 = 10000000,
    /// Every matrix as BF16, as in the pack before its quantization. It has the MTP head too.
    bf16: bool = false,
};

pub const Pack = struct {
    tensors: []const Tensor,
    config_json: []const u8,
};

fn inLayer(set: []const u8, layer: u64) bool {
    if (std.mem.eql(u8, set, "all")) return true;
    if (std.mem.eql(u8, set, "full")) return layer % 4 == 3;
    if (std.mem.eql(u8, set, "gdn")) return layer % 4 != 3;
    var it = std.mem.splitScalar(u8, set, ',');
    while (it.next()) |s| if ((std.fmt.parseInt(u64, s, 10) catch continue) == layer) return true;
    return false;
}

/// Tensors and config.json of the pack at `size`. Everything is allocated from `a` (an arena).
pub fn build(a: std.mem.Allocator, size: Size) !Pack {
    var tensors: std.ArrayList(Tensor) = .empty;
    var quant: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, TABLE, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        var f = std.mem.splitScalar(u8, line, '\t');
        const kind = f.next().?;
        const template = f.next().?;
        const layer_set = f.next().?;
        const shards = @min(try std.fmt.parseInt(u64, f.next().?, 10), size.ple_shards);
        const format = f.next().?;
        const group = f.next().?;
        const source = f.next().?;
        var dims: std.ArrayList(u64) = .empty;
        var ds = std.mem.splitScalar(u8, f.next().?, 'x');
        while (ds.next()) |d| try dims.append(a, try std.fmt.parseInt(u64, d, 10));
        const is_ple_table = std.mem.indexOf(u8, template, ".shards.S") != null;
        if (is_ple_table) dims.items[0] = size.ple_shard_rows;
        for (dims.items) |*d| if (d.* == 248320) {
            d.* = size.vocab;
        };
        if (std.mem.indexOf(u8, template, ".switch_mlp.") != null or std.mem.endsWith(u8, template, ".mlp.gate.weight")) {
            dims.items[0] = size.experts;
        }

        const in_trunk = !std.mem.eql(u8, layer_set, "-");
        for (0..if (in_trunk) size.layers else 1) |li| {
            if (in_trunk and !inLayer(layer_set, li)) continue;
            for (0..shards) |si| {
                const n1 = try std.mem.replaceOwned(u8, a, template, ".layers.L.", try std.fmt.allocPrint(a, ".layers.{d}.", .{li}));
                const name = try std.mem.replaceOwned(u8, a, n1, ".shards.S", try std.fmt.allocPrint(a, ".shards.{d}", .{si}));
                if (kind[0] == 't') {
                    try tensors.append(a, .{ .name = name, .dtype = format, .shape = dims.items });
                    continue;
                }
                if (size.bf16) {
                    // The parts of the PLE table have other names there.
                    const plain = try std.mem.replaceOwned(u8, a, name, ".shards.", ".shard_");
                    try tensors.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.weight", .{plain}), .dtype = "BF16", .shape = dims.items });
                    continue;
                }
                const bits = try std.fmt.parseInt(u64, format, 10);
                const gs = try std.fmt.parseInt(u64, group, 10);
                if (std.mem.eql(u8, source, "override")) {
                    try quant.print(a, ",\"{s}\":{{\"bits\":{d},\"group_size\":{d},\"mode\":\"affine\"}}", .{ name, bits, gs });
                }
                const k = dims.items[dims.items.len - 1];
                const w_shape = try a.dupe(u64, dims.items);
                w_shape[w_shape.len - 1] = @divExact(k * bits, 32);
                const g_shape = try a.dupe(u64, dims.items);
                g_shape[g_shape.len - 1] = @divExact(k, gs);
                inline for (.{ .weight, .scales, .biases }) |field| {
                    try tensors.append(a, .{
                        .name = try std.fmt.allocPrint(a, "{s}.{s}", .{ name, @tagName(field) }),
                        .dtype = if (field == .weight) "U32" else "BF16",
                        .shape = if (field == .weight) w_shape else g_shape,
                        .affine = .{ .base = name, .field = field, .bits = bits, .group = gs },
                    });
                }
            }
        }
    }
    const quantization = if (size.bf16) "" else try std.fmt.allocPrint(a, ",\n\"quantization\":{{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"{s}}}", .{quant.items});
    // Fields of the pack's config.json that the engine reads.
    const config_json = try std.fmt.allocPrint(a,
        \\{{"model_type":"qwen4_moe","text_config":{{"model_type":"qwen4_moe_text","vocab_size":{d},"eos_token_id":248044,
        \\"hidden_size":2048,"num_hidden_layers":{d},"num_attention_heads":16,"num_key_value_heads":2,
        \\"head_dim":256,"max_position_embeddings":1048576,"full_attention_interval":4,"hc_count":4,
        \\"hc_lowrank":256,"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,
        \\"linear_num_value_heads":32,"linear_value_head_dim":128,"mamba_ssm_dtype":"float32",
        \\"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        \\"indexer_kv_heads":1,"ple_layer_ids":[2],"ple_embed_dim":2048,"ple_conv_kernel_size":4,
        \\"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":{d},"split_ngram_parts":{d},
        \\"make_ngram_vocab_size_divisible_by":512,"num_experts":{d},"num_experts_per_tok":8,
        \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"mtp_num_hidden_layers":1,
        \\"rms_norm_eps":1e-06,"output_gate_type":"sigmoid","hidden_act":"silu","rope_parameters":{{
        \\"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_theta":10000000,
        \\"partial_rotary_factor":0.25,"type":"default"}}}}{s}}}
    , .{ size.vocab, size.layers, size.ple_base, size.ple_shards, size.experts, quantization });
    return .{ .tensors = tensors.items, .config_json = config_json };
}
