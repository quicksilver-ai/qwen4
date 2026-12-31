// SPDX-License-Identifier: Apache-2.0
//! The model values that the kernels of this engine serve (#312). The check at open, the check for drafters and the
//! steps all read them from here. Another value is refused, by name.
//!
//! Free, and not in the table: the vocabulary, the number of layers, `rope_theta` and the sizes of the PLE table.

const std = @import("std");
const config = @import("../config.zig");
const model_kernels = @import("qwen4_model").dispatch;
const turbonax_gdn = @import("turbonax_gdn");
const turbonax_hc = @import("turbonax_hc");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_qsa = @import("turbonax_qsa");

const qsa = turbonax_qsa.graphs;
const qsa_step = turbonax_qsa.qsa_unified;
const oq4e_attn = turbonax_qsa.oq4e_attn_decode;
const attn_prompt = turbonax_qsa.attn_prefill_qkv_prep;
const router = turbonax_nax_int8.moe_route_gate;
const router_i8 = turbonax_nax_int8.prefill_router_i8;
const coop = turbonax_nax_int8.moe_coop_b256;
const hybrid = turbonax_nax_int8.hint4l_moe_hybrid;
const shared_expert = turbonax_nax_int8.moe_dense_stage1;
const hc = turbonax_hc.graphs;
const hc_step = turbonax_hc.hc_unified;
const ple = turbonax_hc.ple;
const gdn = turbonax_gdn.graphs;
const gdn_step = turbonax_gdn.gdn_unified;
const gdn_prompt = turbonax_gdn.wy_prep;

/// The value that all kernels in `values` were built for. Does not compile if they differ. The steps do not check these
/// sizes again, so every kernel that a step launches without a check of its own belongs in these lists.
fn same(comptime values: []const u32) u32 {
    for (values) |v| if (v != values[0]) @compileError("the kernels were built for different model values");
    return values[0];
}

pub const HIDDEN = same(&.{
    router.ROUTER_K_DIM,
    router_i8.K_DIM,
    coop.K_DIM,
    shared_expert.K_DIM,
    hybrid.S1_K,
    model_kernels.HINT8_DEC_K,
    hc.SUPPORTED_HIDDEN,
    hc_step.SUPPORTED_HIDDEN,
    ple.SUPPORTED_HIDDEN,
    gdn.SUPPORTED_ROT_K,
});
pub const HEADS = same(&.{ qsa_step.HQ, oq4e_attn.HQ, attn_prompt.HQ_SERVED });
pub const KV_HEADS = same(&.{ qsa_step.HKV, oq4e_attn.KH, attn_prompt.HK_SERVED });
pub const HEAD_DIM = same(&.{ qsa_step.HEAD_DIM, oq4e_attn.HEAD_DIM, qsa.HEAD_DIM, attn_prompt.HEAD_DIM, turbonax_qsa.attn_prefill_epilogue.HEAD_DIM });
pub const ROTARY_DIMS = same(&.{ qsa_step.ROPE_DIM, oq4e_attn.ROTARY_DIM, attn_prompt.ROPE_DIMS });
pub const INDEX_HEADS = same(&.{ qsa.IDX_HEADS, qsa_step.IDX_HEADS });
pub const INDEX_HEAD_DIM = same(&.{ qsa.IDX_DIM, qsa_step.IDX_DIM, turbonax_qsa.bf16.QSA_IDX_DIM });
pub const INDEX_RATIO: u32 = qsa.RATIO_SERVED;
pub const INDEX_BUDGET: u32 = same(&.{ qsa.PREFILL_TOPK_CAP, turbonax_qsa.bf16.QSA_SELECT_K }) * INDEX_RATIO;
pub const HC_COUNT = same(&.{ hc.SUPPORTED_HC, hc_step.SUPPORTED_HC, ple.SUPPORTED_HC });
pub const HC_LOWRANK = same(&.{ hc.SUPPORTED_N_DOWN, hc_step.SUPPORTED_N_DOWN });
pub const NORM_EPS: f32 = @bitCast(same(&.{ gdn.SUPPORTED_EPS_BITS, hc.SUPPORTED_EPS_BITS }));
pub const PLE_CONV_WIDTH: u32 = ple.K_SIZE;
pub const PLE_NGRAM_SIZE: u32 = ple.DILATION;
pub const MAX_EXPERTS: u32 = router.ROUTER_E_DIM;
pub const EXPERTS_PER_TOKEN = same(&.{
    router.SUPPORTED_TOPK,
    router_i8.TOPK,
    coop.TOPK,
    hybrid.S1_TOPK,
    turbonax_nax_int8.moe_unified.TOPK,
    turbonax_nax_bf16.moe_decode.SUPPORTED_TOPK,
    model_kernels.HINT8_DEC_TOPK,
});
pub const EXPERT_INNER = same(&.{ coop.INTER_DIM, shared_expert.INTER_DIM, hybrid.S2_K, model_kernels.HINT8_DEC_INTER });
/// Only the first one is read.
pub const MAX_MTP_LAYERS: u32 = 1;
/// The inputs that one scale covers in a HINT pack, and the size of its rotation.
pub const HINT_BLOCK: u32 = 256;

// Recurrent layers. `config.json` does not give these sizes to the engine; the tensors do.
pub const GDN_KEY_HEADS = same(&.{ gdn.SUPPORTED_HK, gdn_step.SUPPORTED_HK, gdn_prompt.SUPPORTED_HK });
pub const GDN_VALUE_HEADS = same(&.{ gdn.SUPPORTED_HV, gdn_step.SUPPORTED_HV, gdn_prompt.SUPPORTED_HV });
pub const GDN_HEAD_DIM = same(&.{ gdn.SUPPORTED_DK, gdn.SUPPORTED_DV, gdn_step.SUPPORTED_DK, gdn_prompt.SUPPORTED_DK });
pub const GDN_CONV_TAPS: u32 = gdn.SUPPORTED_CONV_TAPS;
pub const GDN_GATE_DIM: u32 = GDN_VALUE_HEADS * GDN_HEAD_DIM;
pub const GDN_QKV_DIM: u32 = (2 * GDN_KEY_HEADS + GDN_VALUE_HEADS) * GDN_HEAD_DIM;

/// Every value is an integer below 2^32 or an f32, so f64 holds it exactly.
pub const Row = struct {
    /// The key in `config.json`.
    name: []const u8,
    /// The path of the object with the key, if that is not the model config itself.
    section: ?*const fn (cfg: *const config.Config) []const u8 = null,
    served: f64,
    /// `served` is the largest value, and `least` the smallest. Null: `served` is the only one.
    least: ?f64 = null,
    /// Other single values that are served, in front of `served` in the message.
    others: []const f64 = &.{},
    /// Null if the model does not use the value.
    get: *const fn (cfg: *const config.Config) ?f64,

    fn serves(self: Row, value: f64) bool {
        if (std.mem.indexOfScalar(f64, self.others, value) != null) return true;
        return if (self.least) |least| value >= least and value <= self.served else value == self.served;
    }
};

fn field(comptime name: []const u8) *const fn (*const config.Config) ?f64 {
    return struct {
        fn get(cfg: *const config.Config) ?f64 {
            return number(@field(cfg, name));
        }
    }.get;
}

fn indexField(comptime name: []const u8) *const fn (*const config.Config) ?f64 {
    return struct {
        fn get(cfg: *const config.Config) ?f64 {
            return number(@field(cfg.qsa, name));
        }
    }.get;
}

fn number(value: anytype) f64 {
    return if (@TypeOf(value) == u32) @floatFromInt(value) else value;
}

fn rotaryDims(cfg: *const config.Config) ?f64 {
    return number(cfg.rotaryDims());
}

fn pleConvWidth(cfg: *const config.Config) ?f64 {
    return if (cfg.has_ple) number(cfg.ple_conv_kernel) else null;
}

fn pleNgramSize(cfg: *const config.Config) ?f64 {
    return if (cfg.has_ple) number(cfg.ple.ngram_size) else null;
}

fn hintField(comptime name: []const u8) *const fn (*const config.Config) ?f64 {
    return struct {
        fn get(cfg: *const config.Config) ?f64 {
            return if (cfg.hint8.enabled) number(@field(cfg.hint8, name)) else null;
        }
    }.get;
}

/// The default of the pack. The formats of single tensors are checked with the tensors.
fn affineField(comptime name: []const u8) *const fn (*const config.Config) ?f64 {
    return struct {
        fn get(cfg: *const config.Config) ?f64 {
            return if (cfg.affine.enabled) number(@field(cfg.affine, name)) else null;
        }
    }.get;
}

fn hintSection(cfg: *const config.Config) []const u8 {
    return cfg.hint8.section;
}

fn affineSection(cfg: *const config.Config) []const u8 {
    return cfg.affine.section;
}

pub const CONFIG_ROWS = [_]Row{
    .{ .name = "hidden_size", .served = HIDDEN, .get = field("hidden_size") },
    .{ .name = "num_attention_heads", .served = HEADS, .get = field("num_attention_heads") },
    .{ .name = "num_key_value_heads", .served = KV_HEADS, .get = field("num_key_value_heads") },
    .{ .name = "head_dim", .served = HEAD_DIM, .get = field("head_dim") },
    .{ .name = "partial_rotary_factor x head_dim", .served = ROTARY_DIMS, .get = rotaryDims },
    .{ .name = "indexer_n_heads", .served = INDEX_HEADS, .get = indexField("n_heads") },
    .{ .name = "indexer_head_dim", .served = INDEX_HEAD_DIM, .get = indexField("head_dim") },
    .{ .name = "indexer_compress_ratio", .served = INDEX_RATIO, .get = indexField("compress_ratio") },
    .{ .name = "indexer_budget", .served = INDEX_BUDGET, .get = indexField("budget") },
    .{ .name = "rms_norm_eps", .served = NORM_EPS, .get = field("rms_norm_eps") },
    .{ .name = "hc_count", .served = HC_COUNT, .get = field("hc_count") },
    .{ .name = "hc_lowrank", .served = HC_LOWRANK, .get = field("hc_lowrank") },
    .{ .name = "ple_conv_kernel_size", .served = PLE_CONV_WIDTH, .get = pleConvWidth },
    .{ .name = "ngram_size", .served = PLE_NGRAM_SIZE, .get = pleNgramSize },
    .{ .name = "num_experts", .served = MAX_EXPERTS, .least = 1, .get = field("num_experts") },
    .{ .name = "num_experts_per_tok", .served = EXPERTS_PER_TOKEN, .get = field("num_experts_per_tok") },
    .{ .name = "moe_intermediate_size", .served = EXPERT_INNER, .get = field("moe_intermediate_size") },
    .{ .name = "shared_expert_intermediate_size", .served = EXPERT_INNER, .get = field("shared_expert_intermediate_size") },
    .{ .name = "mtp_num_hidden_layers", .served = MAX_MTP_LAYERS, .least = 0, .get = field("num_nextn_predict_layers") },
    .{ .name = "block_size", .section = hintSection, .served = HINT_BLOCK, .get = hintField("block_size") },
    .{ .name = "hadamard", .section = hintSection, .served = HINT_BLOCK, .get = hintField("hadamard") },
    .{ .name = "bits", .section = affineSection, .served = 8, .others = &.{ 2, 4, 6 }, .get = affineField("bits") },
    .{ .name = "group_size", .section = affineSection, .served = 128, .others = &.{ 32, 64 }, .get = affineField("group_size") },
};

/// A value of `config.json` that no kernel serves.
pub const Unserved = union(enum) {
    /// `name` is the key in the file that the config comes from.
    value: struct { row: *const Row, section: []const u8, name: []const u8, got: f64 },
    /// Every kernel has plain RoPE.
    rope_type,

    pub fn format(self: Unserved, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self) {
            .value => |v| {
                if (v.section.len > 0) try w.print("{s}.", .{v.section});
                try w.print("{s} is ", .{v.name});
                try printNumber(w, v.got);
                try w.writeAll(", this engine serves ");
                if (v.row.least) |least| {
                    try printNumber(w, least);
                    try w.writeAll(" to ");
                }
                for (v.row.others, 1..) |other, i| {
                    try printNumber(w, other);
                    try w.writeAll(if (i < v.row.others.len) ", " else " or ");
                }
                try printNumber(w, v.row.served);
            },
            .rope_type => try w.writeAll("the RoPE type is not plain RoPE (\"default\"), this engine serves no other"),
        }
    }

    fn printNumber(w: *std.Io.Writer, v: f64) std.Io.Writer.Error!void {
        if (v == @trunc(v)) return w.print("{d:.0}", .{v});
        return w.print("{e}", .{@as(f32, @floatCast(v))});
    }
};

/// The first value of `cfg` that no kernel serves, or null.
pub fn firstUnserved(cfg: *const config.Config) ?Unserved {
    for (&CONFIG_ROWS) |*row| {
        const got = row.get(cfg) orelse continue;
        if (row.serves(got)) continue;
        return .{ .value = .{ .row = row, .section = if (row.section) |section| section(cfg) else "", .name = cfg.keyName(row.name), .got = got } };
    }
    return if (cfg.rope_type_served) null else .rope_type;
}

/// For tests: `cfg` with the served value in every size that it leaves at 0. The other defaults of `Config` are served.
/// Stops if a value is one that open refuses: a step may refuse it too, or launch a kernel that was built for another size.
/// A test that needs such a config on purpose writes it by hand and says why.
pub fn withServedSizes(cfg: config.Config) config.Config {
    var full = cfg;
    inline for (.{
        .{ "hidden_size", HIDDEN },
        .{ "num_attention_heads", HEADS },
        .{ "num_key_value_heads", KV_HEADS },
        .{ "num_experts", MAX_EXPERTS },
        .{ "num_experts_per_tok", EXPERTS_PER_TOKEN },
        .{ "moe_intermediate_size", EXPERT_INNER },
        .{ "shared_expert_intermediate_size", EXPERT_INNER },
    }) |size| {
        const value = &@field(full, size[0]);
        if (value.* == 0) value.* = size[1];
    }
    if (firstUnserved(&full)) |unserved| std.debug.panic("a test config that open refuses: {f}", .{unserved});
    return full;
}

test "the message names the key, the value and what is served" {
    var cfg = testConfig();
    try std.testing.expect(firstUnserved(&cfg) == null);
    var buf: [160]u8 = undefined;
    const message = struct {
        fn of(b: []u8, c: *const config.Config) ![]const u8 {
            return std.fmt.bufPrint(b, "{f}", .{firstUnserved(c).?});
        }
    }.of;
    cfg.head_dim = 128;
    try std.testing.expectEqualStrings("head_dim is 128, this engine serves 256", try message(&buf, &cfg));
    cfg = testConfig();
    cfg.rms_norm_eps = 1e-5;
    try std.testing.expectEqualStrings("rms_norm_eps is 1e-5, this engine serves 1e-6", try message(&buf, &cfg));
    cfg = testConfig();
    cfg.num_experts = 512;
    try std.testing.expectEqualStrings("num_experts is 512, this engine serves 1 to 256", try message(&buf, &cfg));
    cfg = testConfig();
    cfg.affine = .{ .enabled = true, .bits = 3 };
    try std.testing.expectEqualStrings("quantization.bits is 3, this engine serves 2, 4, 6 or 8", try message(&buf, &cfg));
    cfg = testConfig();
    cfg.rope_type_served = false;
    try std.testing.expect(std.mem.startsWith(u8, try message(&buf, &cfg), "the RoPE type"));
}

test "a config from a GGUF is refused with the key of the GGUF (#411)" {
    var cfg = testConfig();
    cfg.from_gguf = true;
    for (CONFIG_ROWS) |row| {
        errdefer std.debug.print("{s} has no GGUF key\n", .{row.name});
        // A GGUF has no HINT and no affine section.
        if (row.section == null) try std.testing.expect(std.mem.startsWith(u8, cfg.keyName(row.name), "qwen4exp."));
    }
    cfg.num_key_value_heads = 4;
    var buf: [160]u8 = undefined;
    try std.testing.expectEqualStrings("qwen4exp.attention.head_count_kv is 4, this engine serves 2", try std.fmt.bufPrint(&buf, "{f}", .{firstUnserved(&cfg).?}));
}

test "values of a PLE count only if the model has one" {
    var cfg = testConfig();
    cfg.ple.ngram_size = 5;
    cfg.ple_conv_kernel = 3;
    try std.testing.expect(firstUnserved(&cfg) == null);
    cfg.has_ple = true;
    try std.testing.expectEqualStrings("ple_conv_kernel_size", firstUnserved(&cfg).?.value.row.name);
    cfg.ple_conv_kernel = PLE_CONV_WIDTH;
    try std.testing.expectEqualStrings("ngram_size", firstUnserved(&cfg).?.value.row.name);
}

fn testConfig() config.Config {
    return withServedSizes(.{ .vocab_size = 512, .num_hidden_layers = 4 });
}
