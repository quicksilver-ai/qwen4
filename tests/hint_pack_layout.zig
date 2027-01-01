// SPDX-License-Identifier: Apache-2.0
//! Names, formats and shapes of a small HINT8 or HINT4L pack and of a DFlash2 drafter for it, as the loader reads them.
//! `plan_open_test.zig` writes only the headers; `hint_pack_write.zig` fills the tensors, for the GPU tests.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Entry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
};

fn elementBytes(dtype: []const u8) u64 {
    if (std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "F16")) return 2;
    if (std.mem.eql(u8, dtype, "I64") or std.mem.eql(u8, dtype, "U64")) return 8;
    if (std.mem.eql(u8, dtype, "I8") or std.mem.eql(u8, dtype, "U8")) return 1;
    return 4;
}

pub fn byteLen(e: Entry) u64 {
    var n = elementBytes(e.dtype);
    for (e.shape) |d| n *= d;
    return n;
}

/// The start of a SafeTensors file: length and JSON. The tensors follow in the order of `entries`, without gaps.
pub fn header(a: Allocator, entries: []const Entry) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendNTimes(a, 0, 8);
    try out.append(a, '{');
    var off: u64 = 0;
    for (entries, 0..) |e, ei| {
        if (ei > 0) try out.append(a, ',');
        const end = off + byteLen(e);
        try out.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        for (e.shape, 0..) |d, di| {
            if (di > 0) try out.append(a, ',');
            try out.print(a, "{d}", .{d});
        }
        try out.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, end });
        off = end;
    }
    try out.append(a, '}');
    std.mem.writeInt(u64, out.items[0..8], out.items.len - 8, .little);
    return out.toOwnedSlice(a);
}

pub const Pack = struct {
    config_json: []const u8,
    entries: []const Entry,
};

pub const ExpertKind = enum { hint8, hint4l, hint2v2_s4d8, hint3v2_s16d16, hint4v2_s16d16, hint5v2_s16d16, hint6v2_s16d16 };
pub const TrunkKind = enum {
    hint8,
    hint4v2_s16d16,
    hint5v2_s16d16,
    hint6v2_s16d16,

    pub fn bits(self: TrunkKind) ?u64 {
        return switch (self) {
            .hint8 => null,
            .hint4v2_s16d16 => 4,
            .hint5v2_s16d16 => 5,
            .hint6v2_s16d16 => 6,
        };
    }
};

pub const HINT8_SECTION = "\"hint4l_quant\":{\"expert_format\":\"hint8\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256}";
pub const HINT4L_SECTION = "\"hint4l_quant\":{\"expert_format\":\"hint4l-g16\",\"trunk_format\":\"hint8\",\"trunk_layout\":\"I8-H256-B256F\",\"expert_layout\":\"L4G16-H256-B256F\",\"block_size\":256,\"hadamard\":256}";
pub const HINT4V2_S16D16_SECTION = "\"hint4l_quant\":{\"expert_format\":\"hint4v2-g16-m8\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256},\"hint4_v2\":{\"table\":\"halfbits-s384-o192-ns16-nd16-b13-d18-abs\"}";
pub const HINT5V2_S16D16_SECTION = "\"hint4l_quant\":{\"expert_format\":\"hint5v2-g16-m8\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256},\"hint_v2\":{\"experts\":{\"bits\":5,\"format\":\"hint5v2-g16-m8\",\"layout\":\"L5G16M8-H256-B256F-V2\",\"packing\":\"b256-plane\",\"emit_as_hint8\":false,\"table\":\"halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs\"}}";
pub const HINT6V2_S16D16_SECTION = "\"hint4l_quant\":{\"expert_format\":\"hint6v2-g16-m8\",\"trunk_format\":\"hint8\",\"block_size\":256,\"hadamard\":256},\"hint_v2\":{\"experts\":{\"bits\":6,\"format\":\"hint6v2-g16-m8\",\"layout\":\"L6G16M8-H256-B256F-V2\",\"packing\":\"b256-plane\",\"emit_as_hint8\":false,\"table\":\"halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs\"}}";
pub const HINT6_E4_P4_SECTION = "\"hint4l_quant\":{\"expert_format\":\"hint4v2-g16-m8\",\"trunk_format\":\"hint6v2-g16-m8\",\"trunk_layout\":\"L6G16M8-H256-B256F-RM-V2\",\"expert_layout\":\"L4G16M8-H256-B256F-V2\",\"block_size\":256,\"hadamard\":256},\"hint4_v2\":{\"table\":\"halfbits-s384-o192-ns16-nd16-b13-d18-abs\"},\"hint_v2\":{\"trunk\":{\"bits\":6,\"format\":\"hint6v2-g16-m8\",\"layout\":\"L6G16M8-H256-B256F-RM-V2\",\"packing\":\"b256-plane\",\"emit_as_hint8\":false,\"table\":\"halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs\"}}";
pub const HINT5_E3_P4_SECTION = "\"hint4l_quant\":{\"expert_format\":\"hint3v2-g16-m8\",\"trunk_format\":\"hint5v2-g16-m8\",\"trunk_layout\":\"L5G16M8-H256-B256F-RM-V2\",\"expert_layout\":\"L3G16M8-H256-B256F-V2\",\"block_size\":256,\"hadamard\":256},\"hint_v2\":{\"experts\":{\"bits\":3,\"format\":\"hint3v2-g16-m8\",\"layout\":\"L3G16M8-H256-B256F-V2\",\"packing\":\"b256-plane\",\"emit_as_hint8\":false,\"table\":\"halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs\"},\"trunk\":{\"bits\":5,\"format\":\"hint5v2-g16-m8\",\"layout\":\"L5G16M8-H256-B256F-RM-V2\",\"packing\":\"b256-plane\",\"emit_as_hint8\":false,\"table\":\"halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs\"}}";
pub const HINT4_E2_P4_SECTION = "\"hint4l_quant\":{\"expert_format\":\"hint2v2-g8-m5\",\"trunk_format\":\"hint4v2-g16-m8\",\"trunk_layout\":\"L4G16M8-H256-B256F-RM-V2\",\"expert_layout\":\"L2G8M5-H256-B256F-V2\",\"block_size\":256,\"hadamard\":256},\"hint_v2\":{\"experts\":{\"bits\":2,\"format\":\"hint2v2-g8-m5\",\"layout\":\"L2G8M5-H256-B256F-V2\",\"packing\":\"b256-plane\",\"emit_as_hint8\":false,\"table\":\"halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs\"},\"trunk\":{\"bits\":4,\"format\":\"hint4v2-g16-m8\",\"layout\":\"L4G16M8-H256-B256F-RM-V2\",\"packing\":\"b256-plane\",\"emit_as_hint8\":false,\"table\":\"halfbits-s384-o192-ns16-nd16-b13-d18-abs\"}}";
pub const HINT4V2_PLE_SECTION = "\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F-V2\",\"lut\":\"halfbits-s384-o192-ns16-nd16-b13-d18-abs\",\"row_bytes\":76}";

/// The GDN row counts of layer 1 and the format of its output projection. The other layers have the defaults.
/// With `default_vectors`, only the projections have these counts, not the convolution, `A_log`, `dt_bias` and the norm.
pub const GdnRows = struct { a: u64 = 32, z: u64 = 4096, qkv: u64 = 8192, out_bf16: bool = false, default_vectors: bool = false };

/// The rows that the hash in the config of `model` can reach. With fewer, a start refuses the pack.
pub const PLE_ROWS: u64 = 17_408;

pub const Model = struct {
    vocab: u64 = 512,
    /// Every `attention_every`-th layer has full attention, the others are linear.
    layers: usize = 4,
    attention_every: usize = 4,
    experts: u64,
    kind: ExpertKind,
    trunk_kind: TrunkKind = .hint8,
    quant_section: []const u8,
    /// `delta`: the file holds `w`, the model uses `1 + w`. `folded`: the file holds the sum.
    norms: enum { delta, folded } = .delta,
    layer1: GdnRows = .{},
    /// The rows of a PLE table on layer 1.
    ple_rows: ?u64 = null,
    /// Emit layer-1 PLE projections, norms, conv1d, and hash metadata without an inline table
    /// (matching published HINT packs whose table lives in the companion NGRAM-HINT4 pack).
    ple_layer: bool = false,
    /// Storage format of the layer-1 PLE table when `ple_rows != null`.
    ple_format: enum { bf16, hint4v2_s16d16 } = .bf16,
    /// The width of its convolution; 4 in every published pack and in a config that does not name it.
    ple_conv: u64 = 4,
    /// Emit the in-checkpoint HINT8 MTP block (`mtp.*`), matching published HINT packs.
    mtp: bool = false,
};

pub const List = struct {
    a: Allocator,
    items: std.ArrayList(Entry) = .empty,

    pub fn add(self: *List, comptime name: []const u8, args: anytype, dtype: []const u8, shape: []const u64) !void {
        try self.items.append(self.a, .{
            .name = try std.fmt.allocPrint(self.a, name, args),
            .dtype = dtype,
            .shape = try self.a.dupe(u64, shape),
        });
    }

    pub fn hint8(self: *List, base: []const u8, n: u64, k: u64) !void {
        try self.add("{s}.weight", .{base}, "I8", &.{ n, k });
        try self.add("{s}.scales", .{base}, "F32", &.{ k / 256, n });
    }

    pub fn trunkLinear(self: *List, trunk: TrunkKind, base: []const u8, n: u64, k: u64) !void {
        const bits = trunk.bits() orelse return self.hint8(base, n, k);
        try self.add("{s}.weight", .{base}, "U8", &.{ n, (k * bits) / 8 });
        try self.add("{s}.mscales", .{base}, "U8", &.{ n, (k / 256) * 16 });
        try self.add("{s}.scales", .{base}, "F32", &.{ k / 256, n });
    }

    fn trunkIn(self: *List, trunk: TrunkKind, layer: []const u8, name: []const u8, n: u64, k: u64) !void {
        try self.trunkLinear(trunk, try std.fmt.allocPrint(self.a, "{s}.{s}", .{ layer, name }), n, k);
    }

    pub fn hyperConnectionWithTrunk(self: *List, trunk: TrunkKind, base: []const u8, with_inject: bool) !void {
        try self.add("{s}.hc_norm.weight", .{base}, "BF16", &.{8192});
        try self.trunkIn(trunk, base, "input_mix_weight_down", 256, 8192);
        if (trunk == .hint8) {
            try self.add("{s}.input_mix_weight_up.weight", .{base}, "I8", &.{ 8192, 256 });
            try self.add("{s}.input_mix_weight_up.scales", .{base}, "F32", &.{8192});
        } else {
            try self.trunkIn(trunk, base, "input_mix_weight_up", 8192, 256);
        }
        if (with_inject) try self.add("{s}.block_inject_weight.weight", .{base}, "BF16", &.{ 4, 8192 });
    }

    pub fn hyperConnection(self: *List, base: []const u8, with_inject: bool) !void {
        return self.hyperConnectionWithTrunk(.hint8, base, with_inject);
    }
};

pub fn model(a: Allocator, o: Model) !Pack {
    const has_ple = o.ple_rows != null or o.ple_layer;
    const ple_keys = if (has_ple)
        \\,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":1024
    else
        "";
    const mtp_keys = if (o.mtp)
        \\,"mtp_num_hidden_layers":1
    else
        "";
    const head = try std.fmt.allocPrint(a,
        \\{{"model_type":"qwen4_moe","norm_convention":"{s}","text_config":{{"model_type":"qwen4_moe_text","vocab_size":{d},
        \\"hidden_size":2048,"num_hidden_layers":{d},"num_attention_heads":16,"num_key_value_heads":2,
        \\"head_dim":256,"max_position_embeddings":32768,"full_attention_interval":{d},"hc_count":4,
        \\"hc_lowrank":256,"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,
        \\"linear_num_value_heads":32,"linear_value_head_dim":128,"indexer_n_heads":4,"indexer_head_dim":128,
        \\"indexer_budget":2048,"indexer_compress_ratio":4,"indexer_kv_heads":1,"num_experts":{d},
        \\"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"mamba_ssm_dtype":"float32","rms_norm_eps":1e-06,"rope_parameters":{{"rope_theta":10000000,"partial_rotary_factor":0.25}}{s}{s}}}
    , .{ @tagName(o.norms), o.vocab, o.layers, o.attention_every, o.experts, ple_keys, mtp_keys });
    const config_json = if (o.quant_section.len > 0)
        try std.fmt.allocPrint(a, "{s},{s}}}", .{ head, o.quant_section })
    else
        try std.fmt.allocPrint(a, "{s}}}", .{head});

    var l: List = .{ .a = a };
    const pfx = "model.language_model";
    try l.add(pfx ++ ".embed_tokens.weight", .{}, "BF16", &.{ o.vocab, 2048 });
    try l.trunkLinear(o.trunk_kind, "lm_head", o.vocab, 2048);
    try l.hyperConnectionWithTrunk(o.trunk_kind, pfx ++ ".hyper_connection_mixer", false);
    for (0..o.layers) |li| {
        const lb = try std.fmt.allocPrint(a, "{s}.layers.{d}", .{ pfx, li });
        try l.hyperConnectionWithTrunk(o.trunk_kind, try std.fmt.allocPrint(a, "{s}.attn_hyper_connection", .{lb}), true);
        try l.hyperConnectionWithTrunk(o.trunk_kind, try std.fmt.allocPrint(a, "{s}.mlp_hyper_connection", .{lb}), true);
        if ((li + 1) % o.attention_every == 0) {
            try l.trunkIn(o.trunk_kind, lb, "self_attn.q_proj", 8192, 2048);
            try l.trunkIn(o.trunk_kind, lb, "self_attn.k_proj", 512, 2048);
            try l.trunkIn(o.trunk_kind, lb, "self_attn.v_proj", 512, 2048);
            try l.trunkIn(o.trunk_kind, lb, "self_attn.o_proj", 2048, 4096);
            try l.trunkIn(o.trunk_kind, lb, "self_attn.indexer.index_qk_proj", 640, 2048);
            try l.add("{s}.self_attn.q_norm.weight", .{lb}, "BF16", &.{256});
            try l.add("{s}.self_attn.k_norm.weight", .{lb}, "BF16", &.{256});
            try l.add("{s}.self_attn.indexer.q_layernorm.weight", .{lb}, "BF16", &.{128});
            try l.add("{s}.self_attn.indexer.k_layernorm.weight", .{lb}, "BF16", &.{128});
        } else {
            const g: GdnRows = if (li == 1) o.layer1 else .{};
            try l.trunkIn(o.trunk_kind, lb, "linear_attn.in_proj_qkv", g.qkv, 2048);
            try l.trunkIn(o.trunk_kind, lb, "linear_attn.in_proj_z", g.z, 2048);
            try l.add("{s}.linear_attn.in_proj_a.weight", .{lb}, "BF16", &.{ g.a, 2048 });
            try l.add("{s}.linear_attn.in_proj_b.weight", .{lb}, "BF16", &.{ g.a, 2048 });
            if (g.out_bf16) {
                try l.add("{s}.linear_attn.out_proj.weight", .{lb}, "BF16", &.{ 2048, g.z });
            } else {
                try l.trunkIn(o.trunk_kind, lb, "linear_attn.out_proj", 2048, g.z);
            }
            const v: GdnRows = if (g.default_vectors) .{} else g;
            try l.add("{s}.linear_attn.conv1d.weight", .{lb}, "BF16", &.{ v.qkv, 1, 4 });
            try l.add("{s}.linear_attn.A_log", .{lb}, "BF16", &.{v.a});
            try l.add("{s}.linear_attn.dt_bias", .{lb}, "BF16", &.{v.a});
            try l.add("{s}.linear_attn.norm.weight", .{lb}, "BF16", &.{v.z / @max(v.a, 1)});
        }
        try l.add("{s}.mlp.gate.weight", .{lb}, "BF16", &.{ o.experts, 2048 });
        switch (o.kind) {
            .hint8 => {
                try l.add("{s}.mlp.experts.gate_up_proj.weight", .{lb}, "I8", &.{ o.experts, 1024, 2048 });
                try l.add("{s}.mlp.experts.gate_up_proj.scales", .{lb}, "F32", &.{ o.experts, 1024, 8 });
                try l.add("{s}.mlp.experts.down_proj.weight", .{lb}, "I8", &.{ o.experts, 2048, 512 });
                try l.add("{s}.mlp.experts.down_proj.scales", .{lb}, "F32", &.{ o.experts, 2048, 2 });
            },
            .hint4l => {
                try l.add("{s}.mlp.experts.gate_up_proj.weight", .{lb}, "U8", &.{ o.experts, 1024, 1024 });
                try l.add("{s}.mlp.experts.gate_up_proj.mscales", .{lb}, "U64", &.{ o.experts, 1024, 8 });
                try l.add("{s}.mlp.experts.gate_up_proj.scales", .{lb}, "F32", &.{ o.experts, 1024, 8 });
                try l.add("{s}.mlp.experts.down_proj.weight", .{lb}, "U8", &.{ o.experts, 2048, 256 });
                try l.add("{s}.mlp.experts.down_proj.mscales", .{lb}, "U64", &.{ o.experts, 2048, 2 });
                try l.add("{s}.mlp.experts.down_proj.scales", .{lb}, "F32", &.{ o.experts, 2048, 2 });
            },
            .hint2v2_s4d8, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => {
                const bits: u64 = switch (o.kind) {
                    .hint2v2_s4d8 => 2,
                    .hint3v2_s16d16 => 3,
                    .hint4v2_s16d16 => 4,
                    .hint5v2_s16d16 => 5,
                    .hint6v2_s16d16 => 6,
                    else => unreachable,
                };
                const sel_b: u64 = if (o.kind == .hint2v2_s4d8) 20 else 16;
                try l.add("{s}.mlp.experts.gate_up_proj.weight", .{lb}, "U8", &.{ o.experts, 1024, (2048 * bits) / 8 });
                try l.add("{s}.mlp.experts.gate_up_proj.mscales", .{lb}, "U8", &.{ o.experts, 1024, 8 * sel_b });
                try l.add("{s}.mlp.experts.gate_up_proj.scales", .{lb}, "F32", &.{ o.experts, 1024, 8 });
                try l.add("{s}.mlp.experts.down_proj.weight", .{lb}, "U8", &.{ o.experts, 2048, (512 * bits) / 8 });
                try l.add("{s}.mlp.experts.down_proj.mscales", .{lb}, "U8", &.{ o.experts, 2048, 2 * sel_b });
                try l.add("{s}.mlp.experts.down_proj.scales", .{lb}, "F32", &.{ o.experts, 2048, 2 });
            },
        }
        try l.trunkIn(o.trunk_kind, lb, "mlp.shared_expert.gate_proj", 512, 2048);
        try l.trunkIn(o.trunk_kind, lb, "mlp.shared_expert.up_proj", 512, 2048);
        try l.trunkIn(o.trunk_kind, lb, "mlp.shared_expert.down_proj", 2048, 512);
        try l.add("{s}.mlp.shared_expert_gate.weight", .{lb}, "BF16", &.{ 1, 2048 });
        if (li == 1 and has_ple) {
            if (o.ple_rows) |rows| switch (o.ple_format) {
                .bf16 => try l.add("{s}.ple.ple_embedding.weight", .{lb}, "BF16", &.{ rows, 128 }),
                .hint4v2_s16d16 => {
                    const r0 = rows / 2;
                    const r1 = rows - r0;
                    if (r0 > 0) {
                        try l.add("{s}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{lb}, "U8", &.{ r0, 76 });
                        try l.add("{s}.ple.ple_embedding.ngram_embedding.shard_1.weight", .{lb}, "U8", &.{ r1, 76 });
                    } else {
                        try l.add("{s}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{lb}, "U8", &.{ rows, 76 });
                    }
                },
            };
            try l.add("{s}.ple.ple_embedding.layer_multipliers", .{lb}, "I64", &.{3});
            try l.add("{s}.ple.ple_embedding.ngram_heads_offsets", .{lb}, "I64", &.{16});
            try l.add("{s}.ple.ple_embedding.ngram_heads_vocab_sizes", .{lb}, "I64", &.{16});
            try l.trunkIn(o.trunk_kind, lb, "ple.key_proj", 8192, 2048);
            try l.trunkIn(o.trunk_kind, lb, "ple.value_proj", 2048, 2048);
            try l.add("{s}.ple.norm_key.weight", .{lb}, "BF16", &.{8192});
            try l.add("{s}.ple.norm_query.weight", .{lb}, "BF16", &.{8192});
            try l.add("{s}.ple.norm_conv.weight", .{lb}, "BF16", &.{8192});
            try l.add("{s}.ple.conv1d.weight", .{lb}, "BF16", &.{ 8192, 1, o.ple_conv });
        }
    }
    if (o.mtp) {
        // Published HINT packs (including packed HINT6/5/4 trunks) always store the MTP block as HINT8.
        try l.hint8("mtp.fc_embedding", 2048, 2048);
        try l.hint8("mtp.fc_hidden", 2048, 2048);
        try l.add("mtp.pre_fc_norm_embedding.weight", .{}, "BF16", &.{2048});
        try l.add("mtp.pre_fc_norm_hidden.weight", .{}, "BF16", &.{8192});
        try l.hyperConnection("mtp.hyper_connection_mixer", false);
        const mlb = "mtp.layers.0";
        try l.hyperConnection(mlb ++ ".attn_hyper_connection", true);
        try l.hyperConnection(mlb ++ ".mlp_hyper_connection", true);
        try l.hint8(mlb ++ ".self_attn.q_proj", 8192, 2048);
        try l.hint8(mlb ++ ".self_attn.k_proj", 512, 2048);
        try l.hint8(mlb ++ ".self_attn.v_proj", 512, 2048);
        try l.hint8(mlb ++ ".self_attn.o_proj", 2048, 4096);
        try l.hint8(mlb ++ ".self_attn.indexer.index_qk_proj", 640, 2048);
        try l.add(mlb ++ ".self_attn.q_norm.weight", .{}, "BF16", &.{256});
        try l.add(mlb ++ ".self_attn.k_norm.weight", .{}, "BF16", &.{256});
        try l.add(mlb ++ ".self_attn.indexer.q_layernorm.weight", .{}, "BF16", &.{128});
        try l.add(mlb ++ ".self_attn.indexer.k_layernorm.weight", .{}, "BF16", &.{128});
        try l.add(mlb ++ ".mlp.gate.weight", .{}, "BF16", &.{ o.experts, 2048 });
        try l.add(mlb ++ ".mlp.experts.gate_up_proj.weight", .{}, "I8", &.{ o.experts, 1024, 2048 });
        try l.add(mlb ++ ".mlp.experts.gate_up_proj.scales", .{}, "F32", &.{ o.experts, 1024, 8 });
        try l.add(mlb ++ ".mlp.experts.down_proj.weight", .{}, "I8", &.{ o.experts, 2048, 512 });
        try l.add(mlb ++ ".mlp.experts.down_proj.scales", .{}, "F32", &.{ o.experts, 2048, 2 });
        try l.hint8(mlb ++ ".mlp.shared_expert.gate_proj", 512, 2048);
        try l.hint8(mlb ++ ".mlp.shared_expert.up_proj", 512, 2048);
        try l.hint8(mlb ++ ".mlp.shared_expert.down_proj", 2048, 512);
        try l.add(mlb ++ ".mlp.shared_expert_gate.weight", .{}, "BF16", &.{ 1, 2048 });
    }
    return .{ .config_json = config_json, .entries = l.items.items };
}

pub const Drafter = struct {
    hidden_size: u32 = 2048,
    vocab: u64 = 512,
    layers: u32,
    /// Outputs of these layers of the model go into the drafter.
    target_layers: []const u32 = &.{ 0, 1, 2 },
    window: u32 = 2048,
    /// With the dynamic convolution of the published drafter (kernel 2, groups of 16).
    conv: bool = false,
};

pub fn drafter(a: Allocator, o: Drafter) !Pack {
    var ids: std.ArrayList(u8) = .empty;
    for (o.target_layers, 0..) |t, i| try ids.print(a, "{s}{d}", .{ if (i > 0) "," else "", t });
    const config_json = try std.fmt.allocPrint(a,
        \\{{"hidden_size":{d},"vocab_size":{d},"num_hidden_layers":{d},"num_attention_heads":16,
        \\"num_key_value_heads":2,"head_dim":128,"intermediate_size":6144,"sliding_window":{d},
        \\"block_size":8,"dflash_config":{{"block_size":8,"mask_token_id":1,"conv_kernel_size":{d},
        \\"conv_group_size":16,"selector_rank":256,"target_layer_ids":[{s}]}}}}
    , .{ o.hidden_size, o.vocab, o.layers, o.window, @as(u32, if (o.conv) 2 else 0), ids.items });
    var l: List = .{ .a = a };
    try l.add("fc.weight", .{}, "BF16", &.{ 2048, 2048 * o.target_layers.len });
    try l.add("hidden_norm.weight", .{}, "BF16", &.{2048});
    try l.add("norm.weight", .{}, "BF16", &.{2048});
    for (0..o.layers) |li| {
        try l.add("layers.{d}.input_layernorm.weight", .{li}, "BF16", &.{2048});
        try l.add("layers.{d}.post_attention_layernorm.weight", .{li}, "BF16", &.{2048});
        try l.add("layers.{d}.self_attn.q_proj.weight", .{li}, "BF16", &.{ 2048, 2048 });
        try l.add("layers.{d}.self_attn.k_proj.weight", .{li}, "BF16", &.{ 256, 2048 });
        try l.add("layers.{d}.self_attn.v_proj.weight", .{li}, "BF16", &.{ 256, 2048 });
        try l.add("layers.{d}.self_attn.o_proj.weight", .{li}, "BF16", &.{ 2048, 2048 });
        try l.add("layers.{d}.self_attn.q_norm.weight", .{li}, "BF16", &.{128});
        try l.add("layers.{d}.self_attn.k_norm.weight", .{li}, "BF16", &.{128});
        try l.add("layers.{d}.mlp.gate_proj.weight", .{li}, "BF16", &.{ 6144, 2048 });
        try l.add("layers.{d}.mlp.up_proj.weight", .{li}, "BF16", &.{ 6144, 2048 });
        try l.add("layers.{d}.mlp.down_proj.weight", .{li}, "BF16", &.{ 2048, 6144 });
        if (o.conv) for ([_][]const u8{ "attention_conv", "mlp_conv" }) |conv| {
            try l.add("layers.{d}.{s}.base_kernel", .{ li, conv }, "BF16", &.{ 2, 2, 2048 });
            try l.add("layers.{d}.{s}.kernel_projection.weight", .{ li, conv }, "BF16", &.{ 512, 2048 });
        };
    }
    try l.add("candidate_selector.hidden_projection.weight", .{}, "BF16", &.{ 256, 2048 });
    try l.add("candidate_selector.predecessor_codebook", .{}, "BF16", &.{ o.vocab, 256 });
    try l.add("candidate_selector.successor_codebook", .{}, "BF16", &.{ o.vocab, 256 });
    return .{ .config_json = config_json, .entries = l.items.items };
}

/// True when the `.scales` tensor `name` has a sibling `.mscales` entry in `entries`
/// (i.e. a packed non-I8 expert bank rather than an I8 HINT8 expert bank, including in MTP blocks).
pub fn hasSiblingMscales(entries: []const Entry, name: []const u8) bool {
    const stem = if (std.mem.endsWith(u8, name, ".scales")) name[0 .. name.len - ".scales".len] else return false;
    for (entries) |e| {
        if (std.mem.endsWith(u8, e.name, ".mscales") and
            e.name.len == stem.len + ".mscales".len and
            std.mem.startsWith(u8, e.name, stem))
            return true;
    }
    return false;
}
