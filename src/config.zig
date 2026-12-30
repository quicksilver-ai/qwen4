// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX configuration parser and pack layout detector for `quicksilver-ai/qwen4`.
//!
//! Recognizes both Qwen4 execution routes from `config.json`:
//! - `hint8`: packs declaring `hint8_quant` or `hint4l_quant` (Hadamard-rotated INT8 NAX + HINT4L MoE).
//! - `oq4e` : packs declaring standard MLX affine `quantization` (`bits`/`group_size`, e.g. oQ4e/oQ8e)
//!            or unquantized BF16 Qwen4 checkpoints (`mlx-serve` `qwen4_exp` convention).
//!
//! Zero hardcoded token IDs, zero MLX dependencies, fail-closed on unsupported `model_type`
//! or invalid geometry.

const std = @import("std");
const route = @import("route.zig");
const ple_hash = @import("shared/ple_hash.zig");
const qsa_geom = @import("shared/qsa_geom.zig");
const wval = @import("routes/weights.zig");
const pack_fs = @import("shared/pack_fs.zig");

const Allocator = std.mem.Allocator;

pub const AffineQuantMode = wval.AffineQuantMode;
pub const AffineQuantSpec = wval.AffineQuantSpec;

pub const supported_model_types = [_][]const u8{
    "qwen4",
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen4_dense",
};

pub const NormConvention = enum {
    unknown,
    delta, // weights store (w - 1); effective scale is (1 + w)
    folded, // weights already store final scale w
};

pub const AffineQuant = struct {
    enabled: bool = false,
    bits: u32 = 4,
    group_size: u32 = 64,
    mode: AffineQuantMode = .affine,

    pub fn defaultSpec(self: AffineQuant) AffineQuantSpec {
        return .{
            .bits = self.bits,
            .group_size = self.group_size,
            .mode = self.mode,
        };
    }
};

/// Pack-driven per-tensor quantization map parsed from `config.json`'s `"quantization"`
/// and/or `"quantization_config"` sections. Kept separate from value-copied `Config` so
/// `Config` remains 100% copy-safe with zero heap ownership.
pub const QuantMap = struct {
    allocator: Allocator,
    enabled: bool = false,
    default_spec: AffineQuantSpec = .{},
    overrides: std.StringHashMapUnmanaged(AffineQuantSpec) = .empty,

    pub fn initDefault(allocator: Allocator, spec: AffineQuantSpec, enabled: bool) QuantMap {
        return .{
            .allocator = allocator,
            .enabled = enabled,
            .default_spec = spec,
            .overrides = .empty,
        };
    }

    pub fn deinit(self: *QuantMap) void {
        var it = self.overrides.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.overrides.deinit(self.allocator);
        self.overrides = .empty;
    }

    pub fn putOverride(self: *QuantMap, key: []const u8, spec: AffineQuantSpec) Allocator.Error!void {
        if (self.overrides.getPtr(key)) |existing| {
            existing.* = spec;
            return;
        }
        const duped = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(duped);
        try self.overrides.put(self.allocator, duped, spec);
    }

    pub fn overrideCount(self: *const QuantMap) usize {
        return self.overrides.count();
    }

    /// Resolves `(bits, group_size, mode)` for tensor `base` (without `.weight`/`.scales`/`.biases`),
    /// checking exact match first, then `language_model.` / `model.language_model.` prefix variants,
    /// and finally falling back to the pack default spec.
    pub fn resolveTensorQuant(self: *const QuantMap, base: []const u8) AffineQuantSpec {
        if (self.overrides.get(base)) |spec| return spec;
        if (self.overrides.count() == 0) return self.default_spec;

        var buf: [384]u8 = undefined;
        if (std.mem.startsWith(u8, base, "language_model.model.")) {
            const rest = base["language_model.model.".len..];
            if (std.fmt.bufPrint(&buf, "model.{s}", .{rest})) |cand| {
                if (self.overrides.get(cand)) |spec| return spec;
            } else |_| {}
            if (std.fmt.bufPrint(&buf, "model.language_model.{s}", .{rest})) |cand| {
                if (self.overrides.get(cand)) |spec| return spec;
            } else |_| {}
            if (std.fmt.bufPrint(&buf, "language_model.{s}", .{rest})) |cand| {
                if (self.overrides.get(cand)) |spec| return spec;
            } else |_| {}
        } else if (std.mem.startsWith(u8, base, "model.language_model.")) {
            const rest = base["model.language_model.".len..];
            if (std.fmt.bufPrint(&buf, "language_model.model.{s}", .{rest})) |cand| {
                if (self.overrides.get(cand)) |spec| return spec;
            } else |_| {}
            if (std.fmt.bufPrint(&buf, "model.{s}", .{rest})) |cand| {
                if (self.overrides.get(cand)) |spec| return spec;
            } else |_| {}
            if (std.fmt.bufPrint(&buf, "language_model.{s}", .{rest})) |cand| {
                if (self.overrides.get(cand)) |spec| return spec;
            } else |_| {}
        } else if (std.mem.startsWith(u8, base, "language_model.")) {
            const rest = base["language_model.".len..];
            if (self.overrides.get(rest)) |spec| return spec;
        } else {
            if (std.fmt.bufPrint(&buf, "language_model.{s}", .{base})) |cand| {
                if (self.overrides.get(cand)) |spec| return spec;
            } else |_| {}
            if (std.mem.startsWith(u8, base, "model.")) {
                const rest = base["model.".len..];
                if (std.fmt.bufPrint(&buf, "model.language_model.{s}", .{rest})) |cand| {
                    if (self.overrides.get(cand)) |spec| return spec;
                } else |_| {}
            }
        }
        return self.default_spec;
    }
};

pub const QuantConfig = QuantMap;

pub const TrunkFormat = enum {
    hint8,
    oq4e,
    bf16,
    rdna_gguf,
};

/// How a HINT pack stores its routed experts, or its trunk. `docs/formats/hint-v2.md` in turbonax has the formats.
pub const Hint8ExpertFormat = enum {
    unspecified,
    hint8,
    hint4l_g16,
    hint2v2_s4d8,
    hint3v2_s16d16,
    hint4v2_s16d16,
    hint5v2_s16d16,
    hint6v2_s16d16,

    pub fn jsonName(self: Hint8ExpertFormat) []const u8 {
        return switch (self) {
            .unspecified => "unspecified",
            .hint8 => "hint8",
            .hint4l_g16 => "hint4l-g16",
            .hint2v2_s4d8 => "hint2v2-g8-m5",
            .hint3v2_s16d16 => "hint3v2-g16-m8",
            .hint4v2_s16d16 => "hint4v2-g16-m8",
            .hint5v2_s16d16 => "hint5v2-g16-m8",
            .hint6v2_s16d16 => "hint6v2-g16-m8",
        };
    }

    /// Width in bits for a HINT format (8 for HINT8/unspecified, 4 for HINT4L/HINT4v2, 2/3/5/6 for HINT2/3/5/6v2).
    pub fn bitWidth(self: Hint8ExpertFormat) u8 {
        return switch (self) {
            .unspecified, .hint8 => 8,
            .hint2v2_s4d8 => 2,
            .hint3v2_s16d16 => 3,
            .hint4l_g16, .hint4v2_s16d16 => 4,
            .hint5v2_s16d16 => 5,
            .hint6v2_s16d16 => 6,
        };
    }

    /// Codes of fewer than 8 bits.
    pub fn isPacked(self: Hint8ExpertFormat) bool {
        return self == .hint4l_g16 or self.isHintV2();
    }

    pub fn isHintV2(self: Hint8ExpertFormat) bool {
        return switch (self) {
            .hint2v2_s4d8, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => true,
            .unspecified, .hint8, .hint4l_g16 => false,
        };
    }

    /// The facts of a HINT v2 format in config.json and in the weights.
    pub const HintV2 = struct {
        bits: u32,
        /// For 256 weights of one row.
        selector_bytes: u32,
        table: []const u8,
        expert_layout: []const u8,
        /// Null: this width is not made for a trunk.
        trunk_layout: ?[]const u8,
    };

    pub fn hintV2(self: Hint8ExpertFormat) ?HintV2 {
        return switch (self) {
            .unspecified, .hint8, .hint4l_g16 => null,
            .hint2v2_s4d8 => .{ .bits = 2, .selector_bytes = 20, .table = "halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs", .expert_layout = "L2G8M5-H256-B256F-V2", .trunk_layout = null },
            .hint3v2_s16d16 => .{ .bits = 3, .selector_bytes = 16, .table = "halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs", .expert_layout = "L3G16M8-H256-B256F-V2", .trunk_layout = null },
            .hint4v2_s16d16 => .{ .bits = 4, .selector_bytes = 16, .table = HINT4V2_S16D16_TABLE, .expert_layout = "L4G16M8-H256-B256F-V2", .trunk_layout = "L4G16M8-H256-B256F-RM-V2" },
            .hint5v2_s16d16 => .{ .bits = 5, .selector_bytes = 16, .table = "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs", .expert_layout = "L5G16M8-H256-B256F-V2", .trunk_layout = "L5G16M8-H256-B256F-RM-V2" },
            .hint6v2_s16d16 => .{ .bits = 6, .selector_bytes = 16, .table = "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs", .expert_layout = "L6G16M8-H256-B256F-V2", .trunk_layout = "L6G16M8-H256-B256F-RM-V2" },
        };
    }

    /// The HINT v2 format with codes of `bits` bits.
    pub fn hintV2OfBits(bits: u64) ?Hint8ExpertFormat {
        for (std.enums.values(Hint8ExpertFormat)) |f| {
            if (f.hintV2()) |facts| if (facts.bits == bits) return f;
        }
        return null;
    }
};

pub const HINT4V2_S16D16_TABLE = "halfbits-s384-o192-ns16-nd16-b13-d18-abs";

pub const PleNgramQuantFormat = enum(u8) {
    unspecified = 0,
    hint4l_g16 = 1,
    hint4xl_g16_m8 = 2,
    hint4v2_s16d16 = 3,

    pub fn jsonName(self: PleNgramQuantFormat) []const u8 {
        return switch (self) {
            .unspecified => "unspecified",
            .hint4l_g16 => "L4G16-B128F",
            .hint4xl_g16_m8 => "L4G16M8-B128F",
            .hint4v2_s16d16 => "L4G16M8-B128F-V2",
        };
    }

    pub fn expectedRowBytes(self: PleNgramQuantFormat) ?u64 {
        return switch (self) {
            .unspecified => null,
            .hint4l_g16 => 72,
            .hint4xl_g16_m8, .hint4v2_s16d16 => 76,
        };
    }
};

pub const ParseRefusal = struct {
    buf: [512]u8 = @splat(0),
    len: usize = 0,

    pub fn slice(self: *const ParseRefusal) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn setFmt(self: *ParseRefusal, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..0];
        self.len = s.len;
    }

    pub fn setOpt(opt: ?*ParseRefusal, comptime fmt: []const u8, args: anytype) void {
        if (opt) |r| r.setFmt(fmt, args);
    }
};

/// Single owner of GDN SSM recurrent-state precision, delegating directly to
/// `route.ActiveRoute.settings().gdn_state_f32`.
/// `text_config.mamba_ssm_dtype` is intentionally NOT used because both published
/// HINT8/HINT4L packs carry `"float32"` from the source model while serving BF16 state.
pub fn gdnStateF32ForTrunk(trunk: TrunkFormat) bool {
    return switch (trunk) {
        .hint8 => route.ActiveRoute.hint8.settings().gdn_state_f32,
        .oq4e, .bf16 => route.ActiveRoute.oq4e.settings().gdn_state_f32,
        .rdna_gguf => route.ActiveRoute.rdna_gguf.settings().gdn_state_f32,
    };
}

pub const Hint8Quant = struct {
    enabled: bool = false,
    trunk_bits: u8 = 8,
    trunk_is_rm_v2: bool = false,
    expert_format: Hint8ExpertFormat = .unspecified,
    trunk_format: Hint8ExpertFormat = .hint8,
    expert_bits: u8 = 8,
    is_hint4l_experts: bool = false,
    block_size: u32 = 256,
    hadamard: u32 = 256,
};

/// Published models have at most 8192.
const MAX_ROW_WIDTH: u64 = 1 << 24;
/// Published models have 10 million.
const MAX_NGRAM_VOCAB: u64 = std.math.maxInt(u32);

/// The most end tokens a model may have; the interface to the server has room for the same number.
pub const MAX_END_TOKENS: usize = 32;

pub const Config = struct {
    model_type: []const u8 = "",
    pack_format: route.PackFormat = .unknown,
    norm_convention: NormConvention = .unknown,

    vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    num_attention_heads: u32 = 0,
    num_key_value_heads: u32 = 0,
    head_dim: u32 = 256,
    max_position_embeddings: u32 = 0,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    partial_rotary_factor: f32 = 0.25,
    /// False if `config.json` names another RoPE type than `default`.
    rope_type_served: bool = true,

    // Hybrid GDN / Full Attention geometry
    full_attention_interval: u32 = 4,
    has_explicit_layer_types: bool = false,
    layer_is_global: [128]bool = @splat(false),
    gdn_state_f32: bool = false,

    // Token IDs (Qwen4 default EOS/BOS = 248044)
    bos_token_id: ?u32 = null,
    eos_token_ids: [MAX_END_TOKENS]u32 = @splat(0),
    num_eos_tokens: u32 = 0,
    ngram_eos: u32 = 248044,

    // Hyper-Connections (HC)
    hc_count: u32 = 4,
    hc_lowrank: u32 = 256,

    // Per-Layer Embeddings (PLE)
    ple: ple_hash.PleConfig = .{},
    has_ple: bool = false,
    ple_layer_idx: ?u32 = null,
    ple_conv_kernel: u32 = 4,
    ple_table_dir_buf: [128]u8 = @splat(0),
    ple_table_dir_len: usize = 0,
    ple_table_repo_buf: [192]u8 = @splat(0),
    ple_table_repo_len: usize = 0,
    ple_table_sha256_buf: [64]u8 = @splat(0),
    has_ple_table_sha256: bool = false,
    ple_ngram_quant: PleNgramQuantFormat = .unspecified,

    // Query-Sparse Attention (QSA)
    qsa: qsa_geom.QsaGeometry = .{},

    // Mixture-of-Experts (MoE)
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    moe_intermediate_size: u32 = 0,
    shared_expert_intermediate_size: u32 = 0,

    // Speculative decoding
    num_nextn_predict_layers: u32 = 0,

    // Quantization metadata
    hint8: Hint8Quant = .{},
    affine: AffineQuant = .{},

    pub fn isFullAttnLayer(self: Config, layer: u32) bool {
        if (self.has_explicit_layer_types and layer < self.layer_is_global.len) {
            return self.layer_is_global[layer];
        }
        if (self.full_attention_interval == 0) return true;
        return ((layer + 1) % self.full_attention_interval) == 0;
    }

    /// Adds an end token if the list does not have it yet. Refuses one that has no room: without it the
    /// model's answers would run past their end.
    pub fn addEos(self: *Config, id: u32) error{TooManyEndTokens}!void {
        if (std.mem.indexOfScalar(u32, self.eos_token_ids[0..self.num_eos_tokens], id) != null) return;
        if (self.num_eos_tokens == self.eos_token_ids.len) return error.TooManyEndTokens;
        self.eos_token_ids[self.num_eos_tokens] = id;
        self.num_eos_tokens += 1;
    }

    /// The model's end tokens.
    pub fn endTokens(self: *const Config) []const u32 {
        if (self.num_eos_tokens == 0) return (&self.ngram_eos)[0..1];
        return self.eos_token_ids[0..self.num_eos_tokens];
    }

    pub fn isEos(self: *const Config, id: u32) bool {
        return std.mem.indexOfScalar(u32, self.endTokens(), id) != null;
    }

    pub fn isMoe(self: Config) bool {
        return self.num_experts > 0 and self.num_experts_per_tok > 0;
    }

    pub fn isPleLayer(self: Config, layer: u32) bool {
        if (!self.has_ple) return false;
        const target = self.ple_layer_idx orelse 1;
        return layer == target;
    }

    pub fn pleTableDir(self: *const Config) ?[]const u8 {
        return if (self.ple_table_dir_len > 0) self.ple_table_dir_buf[0..self.ple_table_dir_len] else null;
    }

    pub fn pleTableRepo(self: *const Config) ?[]const u8 {
        return if (self.ple_table_repo_len > 0) self.ple_table_repo_buf[0..self.ple_table_repo_len] else null;
    }

    pub fn pleTableSha256(self: *const Config) ?[]const u8 {
        return if (self.has_ple_table_sha256) self.ple_table_sha256_buf[0..64] else null;
    }

    /// Refuses values that later code would divide by, convert or multiply without a check.
    pub fn validate(self: *const Config) error{InvalidGeometry}!void {
        // The executors have tables of this fixed length: one kind for the full-attention layers, counted
        // here, and one for the GDN layers, which `routes/types.zig` counts (`MAX_GDN_LAYERS`).
        const table_len = self.layer_is_global.len;
        if (self.num_hidden_layers > 2 * table_len) return error.InvalidGeometry;
        if (self.has_explicit_layer_types and self.num_hidden_layers > table_len) return error.InvalidGeometry;
        var full_layers: usize = 0;
        for (0..self.num_hidden_layers) |layer| {
            if (self.isFullAttnLayer(@intCast(layer))) full_layers += 1;
        }
        if (full_layers > table_len) return error.InvalidGeometry;
        const rotary = self.partial_rotary_factor;
        if (!(rotary >= 0.0 and rotary <= 1.0)) return error.InvalidGeometry;
        for ([_]f32{ self.rms_norm_eps, self.rope_theta }) |v| {
            if (!std.math.isFinite(v) or v <= 0.0) return error.InvalidGeometry;
        }
        // Row widths of tensors, which have `i32` dimensions. The limit leaves room for small factors in
        // later code, for example for the gate that is stored with the queries.
        const widths = [_][2]u32{
            .{ @max(self.hc_count, 1), self.hidden_size },
            .{ self.num_attention_heads, self.head_dim },
            .{ @max(self.qsa.n_heads, 1), self.qsa.head_dim },
        };
        for (widths) |w| {
            if (@as(u64, w[0]) * w[1] > MAX_ROW_WIDTH) return error.InvalidGeometry;
        }
        if (self.num_experts > 0 and self.num_experts_per_tok > self.num_experts) return error.InvalidGeometry;
        if (self.has_ple) {
            const p = self.ple;
            if (p.ngram_size < 2 or p.ngram_size > ple_hash.MAX_NGRAM_SIZE) return error.InvalidGeometry;
            if (p.heads_per_ngram == 0 or p.heads_per_ngram > ple_hash.MAX_HEADS / (p.ngram_size - 1)) return error.InvalidGeometry;
            // The hash searches primes from the base upward, which takes far too long for a huge base.
            if (p.ngram_vocab_size_base < 2 or p.ngram_vocab_size_base > MAX_NGRAM_VOCAB) return error.InvalidGeometry;
            if (p.divisible_by == 0 or p.divisible_by > MAX_NGRAM_VOCAB) return error.InvalidGeometry;
        }
    }

    pub fn rotaryDims(self: Config) u32 {
        const rd_f = @round(@as(f32, @floatFromInt(self.head_dim)) * self.partial_rotary_factor);
        var rd: u32 = @intFromFloat(@max(0.0, rd_f));
        if (rd == 0) rd = self.head_dim;
        if (rd > self.head_dim) rd = self.head_dim;
        rd &= ~@as(u32, 1);
        return if (rd == 0) (self.head_dim & ~@as(u32, 1)) else rd;
    }
};

pub const ParseError = error{
    InvalidJson,
    UnsupportedModelType,
    MissingRequiredField,
    /// A value of `config.json` has the wrong type, or does not fit the type.
    InvalidConfigValue,
    InvalidGeometry,
    /// The model has more than `MAX_END_TOKENS` end tokens.
    TooManyEndTokens,
    UnsupportedQuantMode,
    /// `hint4l_quant.expert_format` is missing, non-string, unsupported, or contradictory.
    InvalidExpertFormat,
    /// `hint4_v2.table` is missing, non-string, unknown, or contradicts `hint4l_quant.expert_format`.
    InvalidHint4v2Table,
    /// `hint4l_quant.trunk_format` is unsupported.
    InvalidTrunkFormat,
    /// `hint_v2` is missing for a format that needs it, or does not say what `hint4l_quant` says.
    InvalidHintV2Record,
    /// `ple_ngram_quant` (`format`, `lut`, or `row_bytes`) is unsupported or contradictory.
    InvalidPleNgramQuant,
    /// `ple_ngram_table.dir` is not one plain folder name, or `ple_ngram_table.repo` is not a safe `owner/repo` id.
    InvalidPleTableDir,
    /// `ple_ngram_table.sha256` is not a 64-character hex SHA-256 digest.
    InvalidPleTableSha256,
    /// `config.json` exists but cannot be read.
    ConfigReadFailed,
    OutOfMemory,
};

pub fn isSupportedModelType(mt: []const u8) bool {
    for (supported_model_types) |cand| {
        if (std.mem.eql(u8, mt, cand)) return true;
    }
    return false;
}

/// Auto-detects `delta` (mean near 0) vs `folded` (mean near 1) RMSNorm convention from
/// indexer layernorm weight means when unmarked in `config.json`. Returns `.unknown` (fail-closed)
/// in the ambiguous middle band `[0.35, 0.65]`.
pub fn detectNormConventionFromMean(mean_weight: f64) NormConvention {
    if (!std.math.isFinite(mean_weight)) return .unknown;
    if (mean_weight <= 0.35) return .delta;
    if (mean_weight >= 0.65) return .folded;
    return .unknown;
}

fn getU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return null;
    return std.math.cast(u32, v.integer);
}

const File = enum { @"config.json", @"generation_config.json" };

fn refuseValue(file: File, key: []const u8, v: std.json.Value, comptime wanted: []const u8, refusal_out: ?*ParseRefusal) ParseError {
    const got = switch (v) {
        .null => "null",
        .bool => "true or false",
        .integer, .float, .number_string => "another number",
        .string => "text",
        .array => "a list",
        .object => "an object",
    };
    ParseRefusal.setOpt(refusal_out, "{t}: {s} must be " ++ wanted ++ ", but it is {s}", .{ file, key, got });
    return error.InvalidConfigValue;
}

/// The number at `key`, null if the key is absent or `null`. A value that is no `T` is refused by name: the default of
/// the engine in its place would run another model than the file describes.
fn number(comptime T: type, obj: std.json.ObjectMap, key: []const u8, refusal_out: ?*ParseRefusal) ParseError!?T {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    if (T == f32) return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => refuseValue(.@"config.json", key, v, "a number", refusal_out),
    };
    if (v == .integer) if (std.math.cast(T, v.integer)) |n| return n;
    return refuseValue(.@"config.json", key, v, std.fmt.comptimePrint("a whole number from 0 to {d}", .{std.math.maxInt(T)}), refusal_out);
}

/// The list or the object at `key`, null if the key is absent or `null`.
fn container(comptime tag: enum { array, object }, obj: std.json.ObjectMap, key: []const u8, refusal_out: ?*ParseRefusal) ParseError!?@FieldType(std.json.Value, @tagName(tag)) {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    if (v != @field(std.meta.Tag(std.json.Value), @tagName(tag))) return refuseValue(.@"config.json", key, v, if (tag == .array) "a list" else "an object", refusal_out);
    return @field(v, @tagName(tag));
}

/// The values of the model. `text_config` counts before the root of the file.
const Values = struct {
    text: std.json.ObjectMap,
    root: std.json.ObjectMap,
    refusal_out: ?*ParseRefusal,

    fn get(self: Values, comptime T: type, key: []const u8) ParseError!?T {
        return try number(T, self.text, key, self.refusal_out) orelse try number(T, self.root, key, self.refusal_out);
    }

    fn required(self: Values, key: []const u8) ParseError!u32 {
        return try self.get(u32, key) orelse {
            ParseRefusal.setOpt(self.refusal_out, "config.json: {s} is missing", .{key});
            return error.MissingRequiredField;
        };
    }

    fn list(self: Values, key: []const u8) ParseError!?std.json.Array {
        return try container(.array, self.text, key, self.refusal_out) orelse try container(.array, self.root, key, self.refusal_out);
    }
};

/// Adds `eos_token_id`, one number or a list. A negative number stands for no token.
fn addEndTokens(cfg: *Config, v: std.json.Value, file: File, refusal_out: ?*ParseRefusal) ParseError!void {
    const one = [_]std.json.Value{v};
    for (if (v == .array) v.array.items else &one) |item| {
        if (item == .null) continue;
        if (item != .integer) return refuseValue(file, "eos_token_id", item, "a whole number or a list of them", refusal_out);
        if (item.integer < 0) continue;
        const id: u32 = std.math.cast(u32, item.integer) orelse return error.InvalidGeometry;
        // The n-gram hash uses the first end token of `config.json`.
        if (file == .@"config.json" and cfg.num_eos_tokens == 0) cfg.ngram_eos = id;
        try cfg.addEos(id);
    }
}

fn parseExpertFormatValue(
    section_key: []const u8,
    v: std.json.Value,
    refusal_out: ?*ParseRefusal,
) ParseError!Hint8ExpertFormat {
    if (v != .string) {
        ParseRefusal.setOpt(refusal_out, "config.json: {s}.expert_format must be a string", .{section_key});
        return error.InvalidExpertFormat;
    }
    for (std.enums.values(Hint8ExpertFormat)) |f| {
        if (f != .unspecified and std.mem.eql(u8, v.string, f.jsonName())) return f;
    }
    ParseRefusal.setOpt(
        refusal_out,
        "config.json: unsupported {s}.expert_format=\"{s}\" (expected " ++ EXPERT_FORMATS ++ ")",
        .{ section_key, v.string },
    );
    return error.InvalidExpertFormat;
}

pub const EXPERT_FORMATS = "\"hint8\", \"hint4l-g16\", \"hint2v2-g8-m5\", or \"hint3v2-g16-m8\" to \"hint6v2-g16-m8\"";
pub const TRUNK_FORMATS = "\"hint8\", or \"hint4v2-g16-m8\" to \"hint6v2-g16-m8\"";

/// Packs from before the packed trunks need not have the field.
fn parseTrunkFormat(hint4l_quant: std.json.ObjectMap, refusal_out: ?*ParseRefusal) ParseError!Hint8ExpertFormat {
    const v = hint4l_quant.get("trunk_format") orelse return .hint8;
    if (v != .string) {
        ParseRefusal.setOpt(refusal_out, "config.json: hint4l_quant.trunk_format must be a string", .{});
        return error.InvalidTrunkFormat;
    }
    if (std.mem.eql(u8, v.string, "hint8")) return .hint8;
    for (std.enums.values(Hint8ExpertFormat)) |f| {
        const facts = f.hintV2() orelse continue;
        if (facts.trunk_layout != null and std.mem.eql(u8, v.string, f.jsonName())) return f;
    }
    ParseRefusal.setOpt(refusal_out, "config.json: unsupported hint4l_quant.trunk_format=\"{s}\" (expected " ++ TRUNK_FORMATS ++ ")", .{v.string});
    return error.InvalidTrunkFormat;
}

const HintV2Scope = enum { experts, trunk };

/// `hint_v2.<scope>` says in which format of HINT v2 the weights of `scope` are stored, and with which table. A format
/// needs its record, and a record needs its format. For HINT4 experts `hint4_v2` is enough: older packs have only that.
fn parseHintV2Record(
    hint_v2: ?std.json.Value,
    scope: HintV2Scope,
    stored: Hint8ExpertFormat,
    has_hint4_v2: bool,
    refusal_out: ?*ParseRefusal,
) ParseError!void {
    const name = @tagName(scope);
    const record: ?std.json.Value = if (hint_v2) |h| blk: {
        if (h != .object) {
            ParseRefusal.setOpt(refusal_out, "config.json: hint_v2 must be a JSON object", .{});
            return error.InvalidHintV2Record;
        }
        break :blk h.object.get(name);
    } else null;
    const facts = stored.hintV2();
    const r = record orelse {
        if (facts == null or (scope == .experts and stored == .hint4v2_s16d16 and has_hint4_v2)) return;
        ParseRefusal.setOpt(refusal_out, "config.json: {s} stored as \"{s}\" need hint_v2.{s}", .{ name, stored.jsonName(), name });
        return error.InvalidHintV2Record;
    };
    if (r != .object) {
        ParseRefusal.setOpt(refusal_out, "config.json: hint_v2.{s} must be a JSON object", .{name});
        return error.InvalidHintV2Record;
    }
    const want = facts orelse {
        ParseRefusal.setOpt(refusal_out, "config.json: hint_v2.{s} is set, but the {s} are stored as \"{s}\"", .{ name, name, stored.jsonName() });
        return error.InvalidHintV2Record;
    };
    const layout = if (scope == .trunk) want.trunk_layout.? else want.expert_layout;
    for ([_][]const u8{ "format", "layout", "table" }, [_][]const u8{ stored.jsonName(), layout, want.table }) |field, text| {
        const have = r.object.get(field) orelse {
            ParseRefusal.setOpt(refusal_out, "config.json: hint_v2.{s}.{s} is missing (expected \"{s}\")", .{ name, field, text });
            return error.InvalidHintV2Record;
        };
        if (have == .string and std.mem.eql(u8, have.string, text)) continue;
        ParseRefusal.setOpt(refusal_out, "config.json: hint_v2.{s}.{s}=\"{s}\" does not fit \"{s}\" (expected \"{s}\")", .{
            name, field, if (have == .string) have.string else "not a string", stored.jsonName(), text,
        });
        return error.InvalidHintV2Record;
    }
    if (r.object.get("bits")) |b| if (b != .integer or b.integer != want.bits) {
        ParseRefusal.setOpt(refusal_out, "config.json: hint_v2.{s}.bits does not fit \"{s}\" (expected {d})", .{ name, stored.jsonName(), want.bits });
        return error.InvalidHintV2Record;
    };
}

/// A scope that this loader does not know must not be ignored: its weights are stored in another way.
fn refuseOtherHintV2Scopes(hint_v2: ?std.json.Value, refusal_out: ?*ParseRefusal) ParseError!void {
    const h = hint_v2 orelse return;
    if (h != .object) return;
    for (h.object.keys()) |key| {
        if (std.meta.stringToEnum(HintV2Scope, key) != null) continue;
        ParseRefusal.setOpt(refusal_out, "config.json: unsupported hint_v2.{s} (expected experts or trunk)", .{key});
        return error.InvalidHintV2Record;
    }
}

fn parseHint4v2Table(
    h4v2_val: ?std.json.Value,
    ef: Hint8ExpertFormat,
    section_key: ?[]const u8,
    /// `hint_v2.experts` is there and says the same.
    has_record: bool,
    refusal_out: ?*ParseRefusal,
) ParseError!void {
    const expects_v2 = ef == .hint4v2_s16d16;
    const hv = h4v2_val orelse {
        if (expects_v2 and !has_record) {
            ParseRefusal.setOpt(
                refusal_out,
                "config.json: {s}.expert_format=\"{s}\" requires hint4_v2.table",
                .{ section_key orelse "hint4l_quant", ef.jsonName() },
            );
            return error.InvalidHint4v2Table;
        }
        return;
    };
    if (hv != .object) {
        ParseRefusal.setOpt(refusal_out, "config.json: hint4_v2 must be a JSON object", .{});
        return error.InvalidHint4v2Table;
    }
    const tv = hv.object.get("table") orelse {
        ParseRefusal.setOpt(refusal_out, "config.json: hint4_v2.table is missing", .{});
        return error.InvalidHint4v2Table;
    };
    if (tv != .string or tv.string.len == 0) {
        ParseRefusal.setOpt(refusal_out, "config.json: hint4_v2.table must be a non-empty string", .{});
        return error.InvalidHint4v2Table;
    }
    const table_ef: Hint8ExpertFormat = if (std.mem.eql(u8, tv.string, HINT4V2_S16D16_TABLE))
        .hint4v2_s16d16
    else {
        ParseRefusal.setOpt(
            refusal_out,
            "config.json: unsupported hint4_v2.table=\"{s}\" (supported: \"{s}\")",
            .{ tv.string, HINT4V2_S16D16_TABLE },
        );
        return error.InvalidHint4v2Table;
    };
    if (!expects_v2 or table_ef != ef) {
        if (section_key) |sk| {
            ParseRefusal.setOpt(
                refusal_out,
                "config.json: hint4_v2.table=\"{s}\" contradicts {s}.expert_format=\"{s}\"",
                .{ tv.string, sk, ef.jsonName() },
            );
        } else {
            ParseRefusal.setOpt(
                refusal_out,
                "config.json: hint4_v2.table=\"{s}\" is set but no expert_format is set",
                .{tv.string},
            );
        }
        return error.InvalidHint4v2Table;
    }
}

fn parsePleNgramQuant(
    pq_val: ?std.json.Value,
    refusal_out: ?*ParseRefusal,
) ParseError!PleNgramQuantFormat {
    const pv = pq_val orelse return .unspecified;
    if (pv != .object) {
        ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_quant must be a JSON object", .{});
        return error.InvalidPleNgramQuant;
    }
    const obj = pv.object;
    const fv = obj.get("format") orelse {
        ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_quant.format is missing", .{});
        return error.InvalidPleNgramQuant;
    };
    if (fv != .string or fv.string.len == 0) {
        ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_quant.format must be a non-empty string", .{});
        return error.InvalidPleNgramQuant;
    }
    const fmt_str = fv.string;
    const lut_opt: ?[]const u8 = if (obj.get("lut")) |lv| blk: {
        if (lv == .null) break :blk null;
        if (lv != .string or lv.string.len == 0) {
            ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_quant.lut must be a non-empty string", .{});
            return error.InvalidPleNgramQuant;
        }
        break :blk lv.string;
    } else null;

    const resolved: PleNgramQuantFormat = if (std.mem.eql(u8, fmt_str, "L4G16M8-B128F-V2")) blk: {
        const lut = lut_opt orelse {
            ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_quant.format=\"L4G16M8-B128F-V2\" requires lut=\"{s}\"", .{HINT4V2_S16D16_TABLE});
            return error.InvalidPleNgramQuant;
        };
        if (!std.mem.eql(u8, lut, HINT4V2_S16D16_TABLE)) {
            ParseRefusal.setOpt(refusal_out, "config.json: unsupported ple_ngram_quant.lut=\"{s}\" for format=\"{s}\" (expected \"{s}\")", .{ lut, fmt_str, HINT4V2_S16D16_TABLE });
            return error.InvalidPleNgramQuant;
        }
        break :blk .hint4v2_s16d16;
    } else if (std.mem.eql(u8, fmt_str, "L4G16-B128F")) blk: {
        if (lut_opt) |lut| {
            if (!std.mem.eql(u8, lut, "HINT4_LUT_G16")) {
                ParseRefusal.setOpt(refusal_out, "config.json: unsupported ple_ngram_quant.lut=\"{s}\" for format=\"{s}\" (expected \"HINT4_LUT_G16\")", .{ lut, fmt_str });
                return error.InvalidPleNgramQuant;
            }
        }
        break :blk .hint4l_g16;
    } else if (std.mem.eql(u8, fmt_str, "L4G16M8-B128F")) blk: {
        if (lut_opt) |lut| {
            if (!std.mem.eql(u8, lut, "HINT4_LUT_G16_M8")) {
                ParseRefusal.setOpt(refusal_out, "config.json: unsupported ple_ngram_quant.lut=\"{s}\" for format=\"{s}\" (expected \"HINT4_LUT_G16_M8\")", .{ lut, fmt_str });
                return error.InvalidPleNgramQuant;
            }
        }
        break :blk .hint4xl_g16_m8;
    } else {
        ParseRefusal.setOpt(refusal_out, "config.json: unsupported ple_ngram_quant.format=\"{s}\"", .{fmt_str});
        return error.InvalidPleNgramQuant;
    };

    if (obj.get("row_bytes")) |rbv| {
        const rb = getU32(obj, "row_bytes") orelse {
            _ = rbv;
            ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_quant.row_bytes must be a positive integer", .{});
            return error.InvalidPleNgramQuant;
        };
        const want = resolved.expectedRowBytes().?;
        if (rb != want) {
            ParseRefusal.setOpt(
                refusal_out,
                "config.json: ple_ngram_quant.row_bytes={d} contradicts format=\"{s}\" (expected {d})",
                .{ rb, fmt_str, want },
            );
            return error.InvalidPleNgramQuant;
        }
    }
    return resolved;
}

fn parseQuantMode(obj: std.json.ObjectMap, fallback: AffineQuantMode) ParseError!AffineQuantMode {
    const mv = obj.get("mode") orelse return fallback;
    if (mv != .string) return error.UnsupportedQuantMode;
    if (std.mem.eql(u8, mv.string, "affine")) return .affine;
    return error.UnsupportedQuantMode;
}

fn ingestQuantObject(qm: *QuantMap, qobj: std.json.ObjectMap, is_primary: bool) ParseError!void {
    if (is_primary or !qm.enabled) {
        qm.enabled = true;
        if (qobj.get("bits") != null) {
            qm.default_spec.bits = getU32(qobj, "bits") orelse return error.InvalidGeometry;
        }
        if (qobj.get("group_size") != null) {
            qm.default_spec.group_size = getU32(qobj, "group_size") orelse return error.InvalidGeometry;
        }
        qm.default_spec.mode = try parseQuantMode(qobj, qm.default_spec.mode);
    }

    var it = qobj.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        const v = kv.value_ptr.*;
        if (std.mem.eql(u8, k, "bits") or std.mem.eql(u8, k, "group_size") or std.mem.eql(u8, k, "mode")) {
            continue;
        }
        if (v != .object) continue;
        const has_b = v.object.get("bits") != null;
        const has_gs = v.object.get("group_size") != null;
        const has_mode = v.object.get("mode") != null;
        if (!has_b and !has_gs and !has_mode) continue;

        if (!is_primary and qm.overrides.contains(k)) continue;
        const bits: u32 = if (has_b)
            (getU32(v.object, "bits") orelse return error.InvalidGeometry)
        else
            qm.default_spec.bits;
        const group_size: u32 = if (has_gs)
            (getU32(v.object, "group_size") orelse return error.InvalidGeometry)
        else
            qm.default_spec.group_size;
        const mode = try parseQuantMode(v.object, qm.default_spec.mode);
        try qm.putOverride(k, .{ .bits = bits, .group_size = group_size, .mode = mode });
    }
}

/// Parses pack default and per-tensor affine quantization overrides from `config.json`.
/// Supports BOTH `"quantization"` and `"quantization_config"` (at root or under `"text_config"`).
/// Caller owns the returned `QuantMap` and must call `deinit()`.
pub fn parseQuantConfig(allocator: Allocator, raw: []const u8) ParseError!QuantMap {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const root = parsed.value.object;
    const text_obj: ?std.json.ObjectMap = if (root.get("text_config")) |tc|
        (if (tc == .object) tc.object else null)
    else
        null;

    var qm = QuantMap.initDefault(allocator, .{}, false);
    errdefer qm.deinit();

    var has_primary = false;
    if (root.get("quantization")) |qv| {
        if (qv == .object) {
            try ingestQuantObject(&qm, qv.object, true);
            has_primary = true;
        }
    }
    if (text_obj) |to| {
        if (to.get("quantization")) |qv| {
            if (qv == .object) {
                try ingestQuantObject(&qm, qv.object, !has_primary);
                has_primary = true;
            }
        }
    }
    if (root.get("quantization_config")) |qv| {
        if (qv == .object) {
            try ingestQuantObject(&qm, qv.object, !has_primary);
            has_primary = true;
        }
    }
    if (text_obj) |to| {
        if (to.get("quantization_config")) |qv| {
            if (qv == .object) {
                try ingestQuantObject(&qm, qv.object, !has_primary);
            }
        }
    }
    return qm;
}

pub const parseQuantMap = parseQuantConfig;

/// Loads `<model_dir>/config.json` and parses its `QuantMap` if present.
/// Returns `null` only if `config.json` or `model_dir` does not exist.
pub fn loadQuantConfigFromDir(allocator: Allocator, model_dir: []const u8) ParseError!?QuantMap {
    var pack = pack_fs.ModelPack.open(allocator, model_dir) catch |err| return switch (err) {
        error.NotFound => null,
        error.OutOfMemory => error.OutOfMemory,
        else => error.ConfigReadFailed,
    };
    defer pack.deinit();
    return loadQuantConfigFromPack(allocator, &pack);
}

pub fn loadQuantConfigFromPack(allocator: Allocator, pack: *const pack_fs.ModelPack) ParseError!?QuantMap {
    const raw_opt = pack.readOptional(allocator, "config.json", 32 * 1024 * 1024) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.ConfigReadFailed,
    };
    const raw = raw_opt orelse return null;
    defer allocator.free(raw);
    return try parseQuantConfig(allocator, raw);
}

/// Parses Qwen4 `config.json` and determines pack format (`hint8` vs `oq4e`).
/// Note: `Config.model_type` is assigned a static canonical string slice (no lifetime coupling to `raw`).
pub fn parseConfigJson(allocator: Allocator, raw: []const u8) ParseError!Config {
    return parseConfigJsonWithRefusal(allocator, raw, null);
}

pub fn parseConfigJsonWithRefusal(allocator: Allocator, raw: []const u8, refusal_out: ?*ParseRefusal) ParseError!Config {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const root = parsed.value.object;

    const mt_val = root.get("model_type") orelse return error.UnsupportedModelType;
    if (mt_val != .string) return error.UnsupportedModelType;
    const canonical_mt: []const u8 = blk: {
        for (supported_model_types) |cand| {
            if (std.mem.eql(u8, mt_val.string, cand)) break :blk cand;
        }
        return error.UnsupportedModelType;
    };

    const text_obj = try container(.object, root, "text_config", refusal_out) orelse root;
    const values: Values = .{ .text = text_obj, .root = root, .refusal_out = refusal_out };

    var cfg: Config = .{
        .model_type = canonical_mt,
    };

    cfg.vocab_size = try values.required("vocab_size");
    cfg.hidden_size = try values.required("hidden_size");
    cfg.num_hidden_layers = try values.required("num_hidden_layers");
    cfg.num_attention_heads = try values.required("num_attention_heads");
    cfg.num_key_value_heads = try values.get(u32, "num_key_value_heads") orelse cfg.num_attention_heads;
    cfg.head_dim = try values.get(u32, "head_dim") orelse (if (cfg.num_attention_heads > 0) cfg.hidden_size / cfg.num_attention_heads else 0);
    cfg.max_position_embeddings = try values.get(u32, "max_position_embeddings") orelse 32768;

    if (cfg.vocab_size == 0 or cfg.hidden_size == 0 or cfg.num_hidden_layers == 0 or
        cfg.num_attention_heads == 0 or cfg.num_key_value_heads == 0 or cfg.head_dim == 0 or
        (cfg.num_attention_heads % cfg.num_key_value_heads) != 0)
    {
        return error.InvalidGeometry;
    }

    if (try values.get(f32, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
    if (try values.get(f32, "rope_theta")) |v| cfg.rope_theta = v;
    if (try values.get(f32, "partial_rotary_factor")) |v| cfg.partial_rotary_factor = v;
    for ([_]std.json.ObjectMap{ root, text_obj }) |obj| {
        if (try container(.object, obj, "rope_parameters", refusal_out)) |rope| {
            if (try number(f32, rope, "rope_theta", refusal_out)) |v| cfg.rope_theta = v;
            if (try number(f32, rope, "partial_rotary_factor", refusal_out)) |v| cfg.partial_rotary_factor = v;
        }
        for ([_][]const u8{ "rope_parameters", "rope_scaling" }) |section| {
            const s = try container(.object, obj, section, refusal_out) orelse continue;
            for ([_][]const u8{ "rope_type", "type" }) |key| {
                const v = s.get(key) orelse continue;
                if (v == .null) continue;
                if (v != .string or !std.mem.eql(u8, v.string, "default")) cfg.rope_type_served = false;
            }
        }
    }
    if (try values.get(u32, "full_attention_interval")) |v| cfg.full_attention_interval = v;
    if (try values.list("layer_types")) |types| {
        cfg.has_explicit_layer_types = true;
        for (types.items, 0..) |item, i| {
            if (i >= cfg.layer_is_global.len or item != .string) return error.InvalidGeometry;
            cfg.layer_is_global[i] = std.mem.eql(u8, item.string, "full_attention");
        }
    }
    if (try values.get(u32, "bos_token_id")) |v| cfg.bos_token_id = v;
    for ([_]std.json.ObjectMap{ text_obj, root }) |obj| {
        if (obj.get("eos_token_id")) |v| try addEndTokens(&cfg, v, .@"config.json", refusal_out);
    }
    if (try values.get(u32, "hc_count")) |v| cfg.hc_count = v;
    if (try values.get(u32, "hc_lowrank")) |v| cfg.hc_lowrank = v;

    if (try values.list("ple_layer_ids")) |ids| {
        if (ids.items.len > 0) {
            cfg.has_ple = true;
            const id = ids.items[0];
            if (id != .integer or id.integer < 1 or id.integer > cfg.num_hidden_layers) return error.InvalidGeometry;
            cfg.ple_layer_idx = @intCast(id.integer - 1);
        }
    }
    if (try values.get(u32, "ple_conv_kernel_size")) |v| {
        if (v == 0) return error.InvalidGeometry;
        cfg.ple_conv_kernel = v;
    }
    if (try values.get(u32, "ngram_size")) |v| cfg.ple.ngram_size = v;
    if (try values.get(u32, "heads_per_ngram")) |v| cfg.ple.heads_per_ngram = v;
    if (try values.get(u64, "ngram_vocab_size_base")) |v| cfg.ple.ngram_vocab_size_base = v;
    if (try values.get(u64, "make_ngram_vocab_size_divisible_by")) |v| cfg.ple.divisible_by = v;
    if (try values.get(u64, "seed")) |v| cfg.ple.seed = v;
    if (try values.get(u32, "split_ngram_parts")) |v| cfg.ple.split_parts = v;
    if (root.get("ple_ngram_table") orelse text_obj.get("ple_ngram_table")) |pt| {
        if (pt == .object) {
            if (pt.object.get("dir")) |dv| switch (dv) {
                .null => {},
                .string => |dir| if (dir.len > 0) {
                    if (dir.len > cfg.ple_table_dir_buf.len or !pack_fs.isSafeName(dir)) {
                        ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_table.dir must be one plain folder name", .{});
                        return error.InvalidPleTableDir;
                    }
                    @memcpy(cfg.ple_table_dir_buf[0..dir.len], dir);
                    cfg.ple_table_dir_len = dir.len;
                },
                else => {
                    ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_table.dir must be a string", .{});
                    return error.InvalidPleTableDir;
                },
            };
            if (pt.object.get("repo")) |rv| switch (rv) {
                .null => {},
                .string => |repo| if (repo.len > 0) {
                    if (repo.len > cfg.ple_table_repo_buf.len or !pack_fs.isSafeRepoId(repo)) {
                        ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_table.repo must be a safe owner/repo id", .{});
                        return error.InvalidPleTableDir;
                    }
                    @memcpy(cfg.ple_table_repo_buf[0..repo.len], repo);
                    cfg.ple_table_repo_len = repo.len;
                },
                else => {
                    ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_table.repo must be a string", .{});
                    return error.InvalidPleTableDir;
                },
            };
            if (pt.object.get("sha256")) |sv| switch (sv) {
                .null => {},
                .string => |hex| if (hex.len > 0) {
                    if (hex.len != cfg.ple_table_sha256_buf.len) {
                        ParseRefusal.setOpt(
                            refusal_out,
                            "config.json: ple_ngram_table.sha256 must be 64 hex characters (got {d})",
                            .{hex.len},
                        );
                        return error.InvalidPleTableSha256;
                    }
                    for (hex, 0..) |c, i| {
                        if (!std.ascii.isHex(c)) {
                            ParseRefusal.setOpt(
                                refusal_out,
                                "config.json: ple_ngram_table.sha256 contains non-hex character",
                                .{},
                            );
                            return error.InvalidPleTableSha256;
                        }
                        cfg.ple_table_sha256_buf[i] = std.ascii.toLower(c);
                    }
                    cfg.has_ple_table_sha256 = true;
                },
                else => {
                    ParseRefusal.setOpt(refusal_out, "config.json: ple_ngram_table.sha256 must be a 64-char hex string", .{});
                    return error.InvalidPleTableSha256;
                },
            };
        } else if (pt != .null) return refuseValue(.@"config.json", "ple_ngram_table", pt, "an object", refusal_out);
    }

    if (try values.get(u32, "indexer_n_heads")) |v| cfg.qsa.n_heads = v;
    if (try values.get(u32, "indexer_head_dim")) |v| cfg.qsa.head_dim = v;
    if (try values.get(u32, "indexer_budget")) |v| cfg.qsa.budget = v;
    if (try values.get(u32, "indexer_compress_ratio")) |v| cfg.qsa.compress_ratio = v;

    if (try values.get(u32, "num_experts")) |v| cfg.num_experts = v;
    if (try values.get(u32, "num_experts_per_tok")) |v| cfg.num_experts_per_tok = v;
    if (try values.get(u32, "moe_intermediate_size")) |v| cfg.moe_intermediate_size = v;
    if (try values.get(u32, "shared_expert_intermediate_size")) |v| cfg.shared_expert_intermediate_size = v;
    // Two names for one value; the published packs use the second.
    const mtp_layers = try values.get(u32, "num_nextn_predict_layers");
    const mtp_layers_published = try values.get(u32, "mtp_num_hidden_layers");
    if (mtp_layers) |a| if (mtp_layers_published) |b| if (a != b) {
        ParseRefusal.setOpt(refusal_out, "config.json: num_nextn_predict_layers is {d}, but mtp_num_hidden_layers is {d}", .{ a, b });
        return error.InvalidConfigValue;
    };
    cfg.num_nextn_predict_layers = mtp_layers orelse mtp_layers_published orelse 0;

    // Explicit norm convention marker if present (`qwen4_norm_convention` or `norm_convention`).
    if (text_obj.get("qwen4_norm_convention") orelse root.get("qwen4_norm_convention") orelse text_obj.get("norm_convention") orelse root.get("norm_convention")) |nv| {
        if (nv == .string) {
            if (std.mem.eql(u8, nv.string, "delta")) cfg.norm_convention = .delta;
            if (std.mem.eql(u8, nv.string, "folded")) cfg.norm_convention = .folded;
        }
    }

    // GDN state precision follows the trunk format via `gdnStateF32ForTrunk`.
    // `text_config.mamba_ssm_dtype` is intentionally ignored (published HINT8/HINT4L packs
    // retain `"float32"` from the base model while serving BF16 GDN state).
    cfg.gdn_state_f32 = gdnStateF32ForTrunk(.bf16);

    // Detect pack format (`hint8`, `rdna_gguf`, or `oq4e`).
    const h4_val = root.get("hint4l_quant") orelse text_obj.get("hint4l_quant");
    const h8_val = root.get("hint8_quant") orelse text_obj.get("hint8_quant");
    const h4v2_val = root.get("hint4_v2") orelse text_obj.get("hint4_v2");
    const hint_v2_val = root.get("hint_v2") orelse text_obj.get("hint_v2");
    cfg.ple_ngram_quant = try parsePleNgramQuant(root.get("ple_ngram_quant") orelse text_obj.get("ple_ngram_quant"), refusal_out);
    const has_gguf = root.get("gguf_quant") != null or text_obj.get("gguf_quant") != null or
        root.get("rdna_gguf") != null or text_obj.get("rdna_gguf") != null;
    if (h4_val != null or h8_val != null) {
        cfg.pack_format = .hint8;
        cfg.hint8.enabled = true;
        cfg.gdn_state_f32 = gdnStateF32ForTrunk(.hint8);

        var parsed_ef: Hint8ExpertFormat = .unspecified;
        var ef_section: []const u8 = if (h4_val != null) "hint4l_quant" else "hint8_quant";
        if (h4_val) |hv| {
            if (hv != .object) {
                ParseRefusal.setOpt(refusal_out, "config.json: hint4l_quant must be a JSON object", .{});
                return error.InvalidExpertFormat;
            }
            const ef_v = hv.object.get("expert_format") orelse {
                ParseRefusal.setOpt(refusal_out, "config.json: hint4l_quant.expert_format is missing", .{});
                return error.InvalidExpertFormat;
            };
            parsed_ef = try parseExpertFormatValue("hint4l_quant", ef_v, refusal_out);
            ef_section = "hint4l_quant";
            if (try number(u32, hv.object, "block_size", refusal_out)) |bs| cfg.hint8.block_size = bs;
            if (try number(u32, hv.object, "hadamard", refusal_out)) |h| cfg.hint8.hadamard = h;
        }
        if (h8_val) |hv| {
            if (hv != .object) {
                ParseRefusal.setOpt(refusal_out, "config.json: hint8_quant must be a JSON object", .{});
                return error.InvalidExpertFormat;
            }
            if (hv.object.get("expert_format")) |ef_v| {
                const h8_ef = try parseExpertFormatValue("hint8_quant", ef_v, refusal_out);
                if (parsed_ef != .unspecified and parsed_ef != h8_ef) {
                    ParseRefusal.setOpt(
                        refusal_out,
                        "config.json: hint4l_quant.expert_format=\"{s}\" contradicts hint8_quant.expert_format=\"{s}\"",
                        .{ parsed_ef.jsonName(), h8_ef.jsonName() },
                    );
                    return error.InvalidExpertFormat;
                }
                parsed_ef = h8_ef;
                if (h4_val == null) ef_section = "hint8_quant";
            } else if (parsed_ef == .unspecified) {
                parsed_ef = .hint8;
                ef_section = "hint8_quant";
            }
            if (h4_val == null) {
                if (try number(u32, hv.object, "block_size", refusal_out)) |bs| cfg.hint8.block_size = bs;
                if (try number(u32, hv.object, "hadamard", refusal_out)) |h| cfg.hint8.hadamard = h;
            }
        }
        const trunk_format: Hint8ExpertFormat = if (h4_val) |hv| try parseTrunkFormat(hv.object, refusal_out) else .hint8;
        const has_expert_record = if (hint_v2_val) |hv| hv == .object and hv.object.get("experts") != null else false;
        try parseHint4v2Table(h4v2_val, parsed_ef, ef_section, has_expert_record, refusal_out);
        try parseHintV2Record(hint_v2_val, .experts, parsed_ef, h4v2_val != null, refusal_out);
        try parseHintV2Record(hint_v2_val, .trunk, trunk_format, false, refusal_out);
        try refuseOtherHintV2Scopes(hint_v2_val, refusal_out);
        cfg.hint8.trunk_format = trunk_format;
        cfg.hint8.trunk_bits = trunk_format.bitWidth();
        cfg.hint8.trunk_is_rm_v2 = trunk_format.isHintV2();
        if (parsed_ef.isHintV2() and cfg.ple_ngram_quant != .unspecified) {
            if (cfg.ple_ngram_quant != .hint4v2_s16d16) {
                ParseRefusal.setOpt(
                    refusal_out,
                    "config.json: ple_ngram_quant=\"{s}\" contradicts {s}.expert_format=\"{s}\"",
                    .{ cfg.ple_ngram_quant.jsonName(), ef_section, parsed_ef.jsonName() },
                );
                return error.InvalidPleNgramQuant;
            }
        }
        cfg.hint8.expert_format = parsed_ef;
        cfg.hint8.expert_bits = parsed_ef.bitWidth();
        cfg.hint8.is_hint4l_experts = parsed_ef.isPacked();
    } else if (h4v2_val != null) {
        try parseHint4v2Table(h4v2_val, .unspecified, null, false, refusal_out);
    } else if (has_gguf) {
        cfg.pack_format = .rdna_gguf;
        cfg.gdn_state_f32 = gdnStateF32ForTrunk(.rdna_gguf);
    } else if (root.get("quantization") orelse text_obj.get("quantization") orelse root.get("quantization_config") orelse text_obj.get("quantization_config")) |qv| {
        if (qv == .object) {
            cfg.pack_format = .oq4e;
            cfg.affine.enabled = true;
            cfg.gdn_state_f32 = gdnStateF32ForTrunk(.oq4e);
            if (try number(u32, qv.object, "bits", refusal_out)) |b| cfg.affine.bits = b;
            if (try number(u32, qv.object, "group_size", refusal_out)) |gs| cfg.affine.group_size = gs;
            cfg.affine.mode = try parseQuantMode(qv.object, cfg.affine.mode);
        } else {
            cfg.pack_format = .unknown;
        }
    } else {
        // Unquantized BF16 Qwen4 checkpoint uses the BF16 (`oq4e`) route.
        cfg.pack_format = .oq4e;
        cfg.affine.enabled = false;
        cfg.gdn_state_f32 = gdnStateF32ForTrunk(.bf16);
    }

    try cfg.validate();
    return cfg;
}

/// Merges optional `generation_config.json` `eos_token_id` (int or array of ints) into
/// `cfg.eos_token_ids` (the generation stop set). NEVER modifies `cfg.ngram_eos`, which must
/// stay pinned to `config.json`'s `text_config.eos_token_id` for PLE n-gram hashing.
pub fn mergeGenerationConfigJson(allocator: Allocator, cfg: *Config, raw: []const u8, refusal_out: ?*ParseRefusal) ParseError!void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const root = parsed.value.object;
    if (root.get("eos_token_id")) |v| try addEndTokens(cfg, v, .@"generation_config.json", refusal_out);
}

test "config: a value of the wrong type is refused by name, not replaced by the default" {
    const testing = std.testing;
    const base = "\"vocab_size\":512,\"hidden_size\":2048,\"num_hidden_layers\":4," ++
        "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256";
    const cases = [_]struct { extra: []const u8, why: ?[]const u8 }{
        .{ .extra = "\"rms_norm_eps\":\"1e-5\"", .why = "config.json: rms_norm_eps must be a number, but it is text" },
        .{ .extra = "\"rms_norm_eps\":{\"value\":1e-5}", .why = "config.json: rms_norm_eps must be a number, but it is an object" },
        .{ .extra = "\"hc_count\":\"2\"", .why = "config.json: hc_count must be a whole number from 0 to 4294967295, but it is text" },
        .{ .extra = "\"hc_count\":2.5", .why = "config.json: hc_count must be a whole number from 0 to 4294967295, but it is another number" },
        .{ .extra = "\"num_experts\":-1", .why = "config.json: num_experts must be a whole number from 0 to 4294967295, but it is another number" },
        .{ .extra = "\"num_experts\":4294967296", .why = "config.json: num_experts must be a whole number from 0 to 4294967295, but it is another number" },
        .{ .extra = "\"ngram_vocab_size_base\":true", .why = "config.json: ngram_vocab_size_base must be a whole number from 0 to 18446744073709551615, but it is true or false" },
        .{ .extra = "\"rope_parameters\":{\"rope_theta\":\"10000\"}", .why = "config.json: rope_theta must be a number, but it is text" },
        .{ .extra = "\"rope_scaling\":\"yarn\"", .why = "config.json: rope_scaling must be an object, but it is text" },
        .{ .extra = "\"layer_types\":\"full_attention\"", .why = "config.json: layer_types must be a list, but it is text" },
        .{ .extra = "\"ple_layer_ids\":2", .why = "config.json: ple_layer_ids must be a list, but it is another number" },
        .{ .extra = "\"eos_token_id\":\"7\"", .why = "config.json: eos_token_id must be a whole number or a list of them, but it is text" },
        .{ .extra = "\"eos_token_id\":[7,\"8\"]", .why = "config.json: eos_token_id must be a whole number or a list of them, but it is text" },
        .{ .extra = "\"num_nextn_predict_layers\":0,\"mtp_num_hidden_layers\":2", .why = "config.json: num_nextn_predict_layers is 0, but mtp_num_hidden_layers is 2" },
        // Published configs write `null` for a value that they do not set.
        .{ .extra = "\"bos_token_id\":null,\"hc_count\":null,\"rope_scaling\":null,\"eos_token_id\":null", .why = null },
        .{ .extra = "\"rms_norm_eps\":1e-6,\"rope_theta\":10000000,\"eos_token_id\":[7,-1,8]", .why = null },
    };
    for (cases) |c| {
        const at_root = try std.mem.concat(testing.allocator, u8, &.{ "{\"model_type\":\"qwen4_moe\",", base, ",", c.extra, "}" });
        defer testing.allocator.free(at_root);
        const in_text = try std.mem.concat(testing.allocator, u8, &.{ "{\"model_type\":\"qwen4_moe\",\"text_config\":{", base, ",", c.extra, "}}" });
        defer testing.allocator.free(in_text);
        for ([_][]const u8{ at_root, in_text }) |json| {
            errdefer std.debug.print("{s}\n", .{json});
            var refusal: ParseRefusal = .{};
            const result = parseConfigJsonWithRefusal(testing.allocator, json, &refusal);
            if (c.why) |why| {
                try testing.expectError(error.InvalidConfigValue, result);
                try testing.expectEqualStrings(why, refusal.slice());
            } else _ = try result;
        }
    }
    // A wrong value in `text_config` does not fall through to the root.
    var refusal: ParseRefusal = .{};
    try testing.expectError(error.InvalidConfigValue, parseConfigJsonWithRefusal(
        testing.allocator,
        "{\"model_type\":\"qwen4_moe\",\"hidden_size\":2048,\"text_config\":{\"vocab_size\":512,\"hidden_size\":\"4096\"}}",
        &refusal,
    ));
    try testing.expectError(error.MissingRequiredField, parseConfigJsonWithRefusal(testing.allocator, "{\"model_type\":\"qwen4_moe\"}", &refusal));
    try testing.expectEqualStrings("config.json: vocab_size is missing", refusal.slice());
    // The same key twice would open with one of the two values.
    try testing.expectError(error.InvalidJson, parseConfigJson(testing.allocator, "{\"model_type\":\"qwen4_moe\"," ++ base ++ ",\"hidden_size\":4096}"));
}

test "config (#44): values that would overflow, trap or run forever are refused" {
    const testing = std.testing;
    const base = "{\"model_type\":\"qwen4_moe\",\"vocab_size\":512,\"hidden_size\":2048,\"num_hidden_layers\":4," ++
        "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256";
    const cases = [_]struct { extra: []const u8, ok: bool }{
        .{ .extra = "", .ok = true },
        .{ .extra = ",\"partial_rotary_factor\":0", .ok = true },
        .{ .extra = ",\"partial_rotary_factor\":1.0", .ok = true },
        .{ .extra = ",\"partial_rotary_factor\":1e30", .ok = false },
        .{ .extra = ",\"partial_rotary_factor\":-0.5", .ok = false },
        .{ .extra = ",\"rope_parameters\":{\"partial_rotary_factor\":1e300}", .ok = false },
        .{ .extra = ",\"rms_norm_eps\":0", .ok = false },
        .{ .extra = ",\"rms_norm_eps\":1e300", .ok = false },
        .{ .extra = ",\"rope_theta\":-1", .ok = false },
        .{ .extra = ",\"num_experts\":8,\"num_experts_per_tok\":8", .ok = true },
        .{ .extra = ",\"num_experts\":8,\"num_experts_per_tok\":9", .ok = false },
        .{ .extra = ",\"ple_layer_ids\":[1]", .ok = true },
        .{ .extra = ",\"ple_layer_ids\":[4]", .ok = true },
        .{ .extra = ",\"ple_layer_ids\":[5]", .ok = false },
        // Before, 0 meant "layer 1".
        .{ .extra = ",\"ple_layer_ids\":[0]", .ok = false },
        .{ .extra = ",\"ple_layer_ids\":[\"1\"]", .ok = false },
        .{ .extra = ",\"ple_layer_ids\":[1],\"ngram_vocab_size_base\":10000000", .ok = true },
        .{ .extra = ",\"ple_layer_ids\":[1],\"ngram_vocab_size_base\":9223372036854775807", .ok = false },
        .{ .extra = ",\"ple_layer_ids\":[1],\"make_ngram_vocab_size_divisible_by\":0", .ok = false },
        .{ .extra = ",\"ple_layer_ids\":[1],\"heads_per_ngram\":4294967295", .ok = false },
        .{ .extra = ",\"ple_layer_ids\":[1],\"ngram_size\":9", .ok = false },
        .{ .extra = ",\"layer_types\":[\"linear_attention\",\"full_attention\"]", .ok = true },
        .{ .extra = ",\"layer_types\":[1,2]", .ok = false },
        .{ .extra = ",\"hc_count\":4294967295", .ok = false },
    };
    for (cases) |c| {
        const json = try std.mem.concat(testing.allocator, u8, &.{ base, c.extra, "}" });
        defer testing.allocator.free(json);
        errdefer std.debug.print("{s}\n", .{json});
        if (c.ok) {
            _ = (try parseConfigJson(testing.allocator, json)).rotaryDims();
        } else {
            try testing.expectError(error.InvalidGeometry, parseConfigJson(testing.allocator, json));
        }
    }
    const layer_cases = [_]struct { layers: u32, extra: []const u8, ok: bool }{
        .{ .layers = 128, .extra = "\"full_attention_interval\":1", .ok = true },
        .{ .layers = 129, .extra = "\"full_attention_interval\":1", .ok = false },
        // 42 full-attention and 128 GDN layers.
        .{ .layers = 170, .extra = "\"full_attention_interval\":4", .ok = true },
        .{ .layers = 257, .extra = "\"full_attention_interval\":4", .ok = false },
        // The kind of layer 129 would be a guess.
        .{ .layers = 129, .extra = "\"layer_types\":[\"linear_attention\"]", .ok = false },
    };
    for (layer_cases) |c| {
        const json = try std.fmt.allocPrint(testing.allocator, "{{\"model_type\":\"qwen4_moe\",\"vocab_size\":512,\"hidden_size\":2048," ++
            "\"num_attention_heads\":16,\"num_hidden_layers\":{d},{s}}}", .{ c.layers, c.extra });
        defer testing.allocator.free(json);
        errdefer std.debug.print("{s}\n", .{json});
        if (c.ok) {
            _ = try parseConfigJson(testing.allocator, json);
        } else {
            try testing.expectError(error.InvalidGeometry, parseConfigJson(testing.allocator, json));
        }
    }
}

test "config: parses HINT4L/HINT8 pack and detects PackFormat.hint8" {
    const testing = std.testing;
    const json_hint4l =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":1048576,
        \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"num_experts":256,
        \\"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    const cfg = try parseConfigJson(testing.allocator, json_hint4l);
    try testing.expectEqual(route.PackFormat.hint8, cfg.pack_format);
    try testing.expect(cfg.hint8.enabled);
    try testing.expect(cfg.hint8.is_hint4l_experts);
    try testing.expect(cfg.has_ple);
    try testing.expect(cfg.isMoe());
    try testing.expect(!cfg.isFullAttnLayer(0));
    try testing.expect(cfg.isFullAttnLayer(3));
    try testing.expectEqual(route.ActiveRoute.hint8, try route.resolveRoute(.auto, cfg.pack_format, .metal));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(.oq4e, cfg.pack_format, .metal));
}

test "config: parses oQ4e MLX affine pack and detects PackFormat.oq4e" {
    const testing = std.testing;
    const json_oq4e =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
        \\"num_experts":256,"num_experts_per_tok":8,"num_nextn_predict_layers":1},
        \\"quantization":{"group_size":64,"bits":4}}
    ;
    const cfg = try parseConfigJson(testing.allocator, json_oq4e);
    try testing.expectEqual(route.PackFormat.oq4e, cfg.pack_format);
    try testing.expect(cfg.affine.enabled);
    try testing.expectEqual(@as(u32, 4), cfg.affine.bits);
    try testing.expectEqual(@as(u32, 64), cfg.affine.group_size);
    try testing.expectEqual(@as(u32, 1), cfg.num_nextn_predict_layers);
    try testing.expectEqual(route.ActiveRoute.oq4e, try route.resolveRoute(.auto, cfg.pack_format, .metal));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(.hint8, cfg.pack_format, .metal));
}

test "config: rejects non-qwen4, invalid geometry, and ambiguous norm means" {
    const testing = std.testing;
    try testing.expectError(error.UnsupportedModelType, parseConfigJson(testing.allocator, "{\"model_type\":\"llama\"}"));
    try testing.expectError(error.InvalidJson, parseConfigJson(testing.allocator, "{bad"));
    try testing.expectError(
        error.InvalidGeometry,
        parseConfigJson(testing.allocator, "{\"model_type\":\"qwen4_moe\",\"vocab_size\":100,\"hidden_size\":128,\"num_hidden_layers\":1,\"num_attention_heads\":3,\"num_key_value_heads\":2,\"head_dim\":64}"),
    );
    try testing.expectEqual(NormConvention.delta, detectNormConventionFromMean(0.02));
    try testing.expectEqual(NormConvention.folded, detectNormConventionFromMean(0.98));
    try testing.expectEqual(NormConvention.unknown, detectNormConventionFromMean(0.50));
}

test "config: parses rope_parameters, rotaryDims, ple_layer_ids, ple_conv_kernel_size, and qwen4_norm_convention" {
    const testing = std.testing;
    const json_text_rp =
        \\{"model_type":"qwen4_moe","qwen4_norm_convention":"delta","text_config":{
        \\"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"ple_layer_ids":[2],"ple_conv_kernel_size":6,
        \\"rope_parameters":{"rope_theta":5000000.0,"partial_rotary_factor":0.25}}}
    ;
    const cfg = try parseConfigJson(testing.allocator, json_text_rp);
    try testing.expectApproxEqAbs(@as(f32, 5_000_000.0), cfg.rope_theta, 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 0.25), cfg.partial_rotary_factor, 1e-6);
    try testing.expectEqual(@as(u32, 64), cfg.rotaryDims());
    try testing.expectEqual(@as(?u32, 1), cfg.ple_layer_idx);
    try testing.expectEqual(@as(u32, 6), cfg.ple_conv_kernel);
    try testing.expectEqual(NormConvention.delta, cfg.norm_convention);

    const json_root_rp =
        \\{"model_type":"qwen4_moe","qwen4_norm_convention":"folded",
        \\"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"rope_parameters":{"rope_theta":1000000.0,"partial_rotary_factor":0.5}}
    ;
    const cfg2 = try parseConfigJson(testing.allocator, json_root_rp);
    try testing.expectApproxEqAbs(@as(f32, 1_000_000.0), cfg2.rope_theta, 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 0.5), cfg2.partial_rotary_factor, 1e-6);
    try testing.expectEqual(@as(u32, 128), cfg2.rotaryDims());
    try testing.expectEqual(@as(?u32, null), cfg2.ple_layer_idx);
    try testing.expectEqual(@as(u32, 4), cfg2.ple_conv_kernel);
    try testing.expectEqual(NormConvention.folded, cfg2.norm_convention);
}

test "config: mergeGenerationConfigJson adds <|im_end|> stop id without changing ngram_eos" {
    const testing = std.testing;
    const cfg_json =
        \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"eos_token_id":248044},
        \\"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
    ;
    var cfg = try parseConfigJson(testing.allocator, cfg_json);
    try testing.expectEqual(@as(u32, 248044), cfg.ngram_eos);
    try testing.expect(cfg.isEos(248044));
    try testing.expect(!cfg.isEos(248046));

    const gen_json = "{\"eos_token_id\":[248046,248044]}";
    try mergeGenerationConfigJson(testing.allocator, &cfg, gen_json, null);

    // Must stop on <|im_end|> (248046) AND 248044, while ngram_eos MUST stay 248044 for PLE hash!
    try testing.expect(cfg.isEos(248046));
    try testing.expect(cfg.isEos(248044));
    try testing.expectEqual(@as(u32, 248044), cfg.ngram_eos);
    try testing.expectEqual(@as(u8, 2), cfg.num_eos_tokens);
}

test "config: a model has up to 32 end tokens, and one with more is refused" {
    const testing = std.testing;
    var cfg: Config = .{};
    try testing.expectEqualSlices(u32, &.{cfg.ngram_eos}, cfg.endTokens());

    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.writeAll("{\"eos_token_id\":[100");
    for (101..100 + MAX_END_TOKENS) |id| try w.print(",{d}", .{id});
    const len = w.end;
    try w.writeAll(",100]}"); // the first one again takes no room
    try mergeGenerationConfigJson(testing.allocator, &cfg, w.buffered(), null);
    try testing.expectEqual(MAX_END_TOKENS, cfg.endTokens().len);
    for (cfg.endTokens(), 100..) |t, id| try testing.expectEqual(@as(u32, @intCast(id)), t);

    w.end = len;
    try w.writeAll(",99]}");
    var more: Config = .{};
    try testing.expectError(error.TooManyEndTokens, mergeGenerationConfigJson(testing.allocator, &more, w.buffered(), null));
}

test "config (#98): expert_format and GDN state precision come from stated fields, never section presence" {
    const testing = std.testing;
    const base_text =
        \\"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"mamba_ssm_dtype":"float32",
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}
    ;

    // 1. Published HINT4L pack: hint4l_quant with expert_format="hint4l-g16" -> HINT4L experts + BF16 GDN state.
    const cfg_h4l = try parseConfigJson(
        testing.allocator,
        "{" ++ base_text ++ ",\"hint4l_quant\":{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4l-g16\",\"block_size\":256,\"hadamard\":256}}",
    );
    try testing.expectEqual(route.PackFormat.hint8, cfg_h4l.pack_format);
    try testing.expectEqual(Hint8ExpertFormat.hint4l_g16, cfg_h4l.hint8.expert_format);
    try testing.expect(cfg_h4l.hint8.is_hint4l_experts);
    try testing.expect(!cfg_h4l.gdn_state_f32);

    // 2. Published HINT8 pack WITH hint4l_quant section (expert_format="hint8"):
    //    is_hint4l_experts MUST be false and GDN state MUST be BF16 (ignoring mamba_ssm_dtype="float32").
    const cfg_h8_with_sec = try parseConfigJson(
        testing.allocator,
        "{" ++ base_text ++ ",\"hint4l_quant\":{\"trunk_format\":\"hint8\",\"expert_format\":\"hint8\",\"block_size\":256,\"hadamard\":256}}",
    );
    try testing.expectEqual(route.PackFormat.hint8, cfg_h8_with_sec.pack_format);
    try testing.expectEqual(Hint8ExpertFormat.hint8, cfg_h8_with_sec.hint8.expert_format);
    try testing.expect(!cfg_h8_with_sec.hint8.is_hint4l_experts);
    try testing.expect(!cfg_h8_with_sec.gdn_state_f32);

    // 3. HINT8 pack WITHOUT hint4l_quant section (hint8_quant only):
    //    is_hint4l_experts=false AND GDN state MUST still be BF16 (follows HINT8 trunk, not section presence).
    const cfg_h8_no_h4l = try parseConfigJson(
        testing.allocator,
        "{" ++ base_text ++ ",\"hint8_quant\":{\"format\":\"hint8\",\"block_size\":256,\"hadamard\":256}}",
    );
    try testing.expectEqual(route.PackFormat.hint8, cfg_h8_no_h4l.pack_format);
    try testing.expectEqual(Hint8ExpertFormat.hint8, cfg_h8_no_h4l.hint8.expert_format);
    try testing.expect(!cfg_h8_no_h4l.hint8.is_hint4l_experts);
    try testing.expect(!cfg_h8_no_h4l.gdn_state_f32);

    // 4. oQ4e and plain BF16 keep F32 GDN state via the same single-owner function.
    const cfg_oq4e = try parseConfigJson(testing.allocator, "{" ++ base_text ++ ",\"quantization\":{\"bits\":4,\"group_size\":64}}");
    try testing.expect(cfg_oq4e.gdn_state_f32);
    const cfg_bf16 = try parseConfigJson(testing.allocator, "{" ++ base_text ++ "}");
    try testing.expect(cfg_bf16.gdn_state_f32);
    try testing.expect(!gdnStateF32ForTrunk(.hint8));
    try testing.expect(gdnStateF32ForTrunk(.oq4e));
    try testing.expect(gdnStateF32ForTrunk(.bf16));

    // 5. Missing, unsupported, non-string, or contradictory expert_format refused fail-closed.
    try testing.expectError(
        error.InvalidExpertFormat,
        parseConfigJson(testing.allocator, "{" ++ base_text ++ ",\"hint4l_quant\":{\"trunk_format\":\"hint8\"}}"),
    );
    try testing.expectError(
        error.InvalidExpertFormat,
        parseConfigJson(testing.allocator, "{" ++ base_text ++ ",\"hint4l_quant\":{\"expert_format\":\"hint4l-g32\"}}"),
    );
    try testing.expectError(
        error.InvalidExpertFormat,
        parseConfigJson(testing.allocator, "{" ++ base_text ++ ",\"hint4l_quant\":{\"expert_format\":4}}"),
    );
    try testing.expectError(
        error.InvalidExpertFormat,
        parseConfigJson(testing.allocator, "{" ++ base_text ++ ",\"hint4l_quant\":{\"expert_format\":\"hint4l-g16\"},\"hint8_quant\":{\"expert_format\":\"hint8\"}}"),
    );
}

test "config: HINT4v2 s16d16 hint4_v2.table and ple_ngram_quant parsing + fail-closed named refusals" {
    const testing = std.testing;
    const base_text =
        \\"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"mamba_ssm_dtype":"float32",
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}
    ;

    // 1. Valid locked HINT4v2 s16d16 pack + s16d16 PLE.
    {
        const json = "{" ++ base_text ++
            ",\"hint4l_quant\":{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4v2-g16-m8\",\"block_size\":256,\"hadamard\":256}" ++
            ",\"hint4_v2\":{\"table\":\"" ++ HINT4V2_S16D16_TABLE ++ "\"}" ++
            ",\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F-V2\",\"lut\":\"" ++ HINT4V2_S16D16_TABLE ++ "\",\"row_bytes\":76}}";
        const cfg = try parseConfigJson(testing.allocator, json);
        try testing.expectEqual(route.PackFormat.hint8, cfg.pack_format);
        try testing.expectEqual(Hint8ExpertFormat.hint4v2_s16d16, cfg.hint8.expert_format);
        try testing.expect(cfg.hint8.is_hint4l_experts);
        try testing.expectEqual(PleNgramQuantFormat.hint4v2_s16d16, cfg.ple_ngram_quant);
        try testing.expect(!cfg.gdn_state_f32);
    }

    // 2. Retired s4d4 expert_format (`hint4v2-g16`) and PLE format (`L4G16-B128F-V2`) MUST be refused by name.
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++
            ",\"hint4l_quant\":{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4v2-g16\"}" ++
            ",\"hint4_v2\":{\"table\":\"halfbits-s384-o192-ns4-nd4-b3-d08-rel\"}}";
        try testing.expectError(error.InvalidExpertFormat, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "hint4v2-g16") != null);
    }
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++
            ",\"ple_ngram_quant\":{\"format\":\"L4G16-B128F-V2\",\"lut\":\"halfbits-s384-o192-ns4-nd4-b3-d08-rel\",\"row_bytes\":72}}";
        try testing.expectError(error.InvalidPleNgramQuant, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "L4G16-B128F-V2") != null);
    }

    // 3. Unknown hint4_v2.table (including retired b11 and s4d4 tables) MUST be refused naming the unknown table.
    for ([_][]const u8{ "halfbits-s384-o192-b11", "halfbits-s384-o192-ns4-nd4-b3-d08-rel" }) |bad_tbl| {
        var r: ParseRefusal = .{};
        const json = try std.fmt.allocPrint(testing.allocator, "{{{s},\"hint4l_quant\":{{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4v2-g16-m8\"}},\"hint4_v2\":{{\"table\":\"{s}\"}}}}", .{ base_text, bad_tbl });
        defer testing.allocator.free(json);
        try testing.expectError(error.InvalidHint4v2Table, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), bad_tbl) != null);
    }

    // 4. Missing hint4_v2.table when expert_format is hint4v2-g16-m8 MUST be refused.
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++ ",\"hint4l_quant\":{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4v2-g16-m8\"}}";
        try testing.expectError(error.InvalidHint4v2Table, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "hint4_v2.table") != null);
    }

    // 5. Unknown or mismatched ple_ngram_quant.lut / row_bytes MUST be refused naming the offending value.
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++
            ",\"hint4l_quant\":{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4v2-g16-m8\"}" ++
            ",\"hint4_v2\":{\"table\":\"" ++ HINT4V2_S16D16_TABLE ++ "\"}" ++
            ",\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F-V2\",\"lut\":\"bogus-ple-lut\",\"row_bytes\":76}}";
        try testing.expectError(error.InvalidPleNgramQuant, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "bogus-ple-lut") != null);
    }
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++
            ",\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F-V2\",\"lut\":\"" ++ HINT4V2_S16D16_TABLE ++ "\",\"row_bytes\":72}}";
        try testing.expectError(error.InvalidPleNgramQuant, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "row_bytes=72") != null);
    }

    // 6. HINT4v2 expert_format MUST refuse a mismatched legacy ple_ngram_quant.
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++
            ",\"hint4l_quant\":{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4v2-g16-m8\"}" ++
            ",\"hint4_v2\":{\"table\":\"" ++ HINT4V2_S16D16_TABLE ++ "\"}" ++
            ",\"ple_ngram_quant\":{\"format\":\"L4G16M8-B128F\",\"row_bytes\":76}}";
        try testing.expectError(error.InvalidPleNgramQuant, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "L4G16M8-B128F") != null);
        try testing.expect(std.mem.indexOf(u8, r.slice(), "hint4v2-g16-m8") != null);
    }

    // 7. Non-object hint4_v2, hint4_v2 with non-v2 expert_format, and hint4_v2 without hint4l_quant MUST be refused.
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++
            ",\"hint4l_quant\":{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4v2-g16-m8\"}" ++
            ",\"hint4_v2\":42}";
        try testing.expectError(error.InvalidHint4v2Table, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "JSON object") != null);
    }
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++
            ",\"hint4l_quant\":{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4l-g16\"}" ++
            ",\"hint4_v2\":{\"table\":\"" ++ HINT4V2_S16D16_TABLE ++ "\"}}";
        try testing.expectError(error.InvalidHint4v2Table, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "hint4l-g16") != null);
    }
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++
            ",\"hint4_v2\":{\"table\":\"" ++ HINT4V2_S16D16_TABLE ++ "\"}}";
        try testing.expectError(error.InvalidHint4v2Table, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), HINT4V2_S16D16_TABLE) != null);
    }
}

test "config (#349): trunk and experts of HINT v2 need the records that say the same" {
    const testing = std.testing;
    const base = "{\"model_type\":\"qwen4_moe\",\"vocab_size\":512,\"hidden_size\":2048,\"num_hidden_layers\":4," ++
        "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"hint4l_quant\":";
    const E5 = "{\"trunk_format\":\"hint8\",\"expert_format\":\"hint5v2-g16-m8\"}";
    const E4 = "{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4v2-g16-m8\"}";
    const H6E4 = "{\"trunk_format\":\"hint6v2-g16-m8\",\"expert_format\":\"hint4v2-g16-m8\"}";
    const T4 = "\"hint4_v2\":{\"table\":\"" ++ HINT4V2_S16D16_TABLE ++ "\"}";
    const R4 = "\"experts\":{\"bits\":4,\"format\":\"hint4v2-g16-m8\",\"layout\":\"L4G16M8-H256-B256F-V2\",\"table\":\"" ++ HINT4V2_S16D16_TABLE ++ "\"}";
    const T5 = "\"table\":\"halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs\"";
    const R5 = "\"experts\":{\"bits\":5,\"format\":\"hint5v2-g16-m8\",\"layout\":\"L5G16M8-H256-B256F-V2\"," ++ T5 ++ "}";
    const T6 = "\"table\":\"halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs\"";
    const TR6 = "\"trunk\":{\"bits\":6,\"format\":\"hint6v2-g16-m8\",\"layout\":\"L6G16M8-H256-B256F-RM-V2\"," ++ T6 ++ "}";

    for ([_]struct { json: []const u8, trunk: Hint8ExpertFormat, expert: Hint8ExpertFormat }{
        .{ .json = base ++ E5 ++ ",\"hint_v2\":{" ++ R5 ++ "}}", .trunk = .hint8, .expert = .hint5v2_s16d16 },
        .{ .json = base ++ E4 ++ "," ++ T4 ++ "}", .trunk = .hint8, .expert = .hint4v2_s16d16 },
        .{ .json = base ++ E4 ++ ",\"hint_v2\":{" ++ R4 ++ "}}", .trunk = .hint8, .expert = .hint4v2_s16d16 },
        .{ .json = base ++ E4 ++ "," ++ T4 ++ ",\"hint_v2\":{" ++ R4 ++ "}}", .trunk = .hint8, .expert = .hint4v2_s16d16 },
        .{ .json = base ++ H6E4 ++ "," ++ T4 ++ ",\"hint_v2\":{" ++ TR6 ++ "}}", .trunk = .hint6v2_s16d16, .expert = .hint4v2_s16d16 },
    }) |c| {
        const cfg = try parseConfigJson(testing.allocator, c.json);
        try testing.expectEqual(c.trunk, cfg.hint8.trunk_format);
        try testing.expectEqual(c.expert, cfg.hint8.expert_format);
    }

    for ([_]struct { json: []const u8, err: ParseError, names: []const u8 }{
        // No record, and one that says something else.
        .{ .json = base ++ E5 ++ "}", .err = error.InvalidHintV2Record, .names = "hint5v2-g16-m8" },
        .{ .json = base ++ H6E4 ++ "," ++ T4 ++ "}", .err = error.InvalidHintV2Record, .names = "hint6v2-g16-m8" },
        .{ .json = base ++ E5 ++ ",\"hint_v2\":{" ++ R4 ++ "}}", .err = error.InvalidHintV2Record, .names = "hint_v2.experts.format" },
        .{ .json = base ++ E5 ++ ",\"hint_v2\":{\"experts\":{\"format\":\"hint5v2-g16-m8\",\"layout\":\"L5G16M8-H256-B256F-V2\"," ++ T6 ++ "}}}", .err = error.InvalidHintV2Record, .names = "hint_v2.experts.table" },
        .{ .json = base ++ E5 ++ ",\"hint_v2\":{\"experts\":{\"format\":\"hint5v2-g16-m8\"," ++ T5 ++ "}}}", .err = error.InvalidHintV2Record, .names = "hint_v2.experts.layout" },
        // The selectors of an older trunk are stored by block.
        .{ .json = base ++ H6E4 ++ "," ++ T4 ++ ",\"hint_v2\":{\"trunk\":{\"format\":\"hint6v2-g16-m8\",\"layout\":\"L6G16M8-H256-B256F-V2\"," ++ T6 ++ "}}}", .err = error.InvalidHintV2Record, .names = "hint_v2.trunk.layout" },
        // A record without its format.
        .{ .json = base ++ E4 ++ "," ++ T4 ++ ",\"hint_v2\":{" ++ TR6 ++ "}}", .err = error.InvalidHintV2Record, .names = "hint_v2.trunk" },
        .{ .json = base ++ E5 ++ ",\"hint_v2\":{" ++ R5 ++ ",\"down_proj\":{}}}", .err = error.InvalidHintV2Record, .names = "hint_v2.down_proj" },
        .{ .json = base ++ E5 ++ "," ++ T4 ++ ",\"hint_v2\":{" ++ R5 ++ "}}", .err = error.InvalidHint4v2Table, .names = "hint5v2-g16-m8" },
        // No trunk is made of these.
        .{ .json = base ++ "{\"trunk_format\":\"hint3v2-g16-m8\",\"expert_format\":\"hint8\"}}", .err = error.InvalidTrunkFormat, .names = "hint3v2-g16-m8" },
        .{ .json = base ++ "{\"trunk_format\":\"hint4l-g16\",\"expert_format\":\"hint8\"}}", .err = error.InvalidTrunkFormat, .names = "hint4l-g16" },
    }) |c| {
        var r: ParseRefusal = .{};
        errdefer std.debug.print("{s}\nsaid: {s}\n", .{ c.json, r.slice() });
        try testing.expectError(c.err, parseConfigJsonWithRefusal(testing.allocator, c.json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), c.names) != null);
    }
}

test "config (#327-polish): hint8_quant error names hint8_quant.expert_format and missing section does not say unspecified" {
    const testing = std.testing;
    const base_text = "\"model_type\":\"qwen4_moe\",\"vocab_size\":512,\"hidden_size\":2048,\"num_hidden_layers\":4," ++
        "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256";
    // 1. hint8_quant only with bad expert_format MUST name hint8_quant.expert_format (not hint4l_quant).
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++ ",\"hint8_quant\":{\"expert_format\":\"bogus-fmt\"}}";
        try testing.expectError(error.InvalidExpertFormat, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "hint8_quant.expert_format") != null);
        try testing.expect(std.mem.indexOf(u8, r.slice(), "hint4l_quant.expert_format") == null);
    }
    // 2. hint8_quant only with hint4_v2 contradiction MUST name hint8_quant.expert_format.
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++
            ",\"hint8_quant\":{\"expert_format\":\"hint8\"}" ++
            ",\"hint4_v2\":{\"table\":\"" ++ HINT4V2_S16D16_TABLE ++ "\"}}";
        try testing.expectError(error.InvalidHint4v2Table, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "hint8_quant.expert_format") != null);
    }
    // 3. hint4_v2 without hint4l_quant or hint8_quant MUST say no expert_format is set (never "unspecified").
    {
        var r: ParseRefusal = .{};
        const json = "{" ++ base_text ++ ",\"hint4_v2\":{\"table\":\"" ++ HINT4V2_S16D16_TABLE ++ "\"}}";
        try testing.expectError(error.InvalidHint4v2Table, parseConfigJsonWithRefusal(testing.allocator, json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "unspecified") == null);
        try testing.expect(std.mem.indexOf(u8, r.slice(), "no expert_format") != null);
    }
    // 4. ple_ngram_table.sha256: normalizes uppercase hex; rejects wrong length, non-hex, non-string.
    {
        const upper = "8AC0347DF7BC2799A5AC4AA79EF3F4CC20FE7ED65CE4494FF01812D74CA82656";
        const lower = "8ac0347df7bc2799a5ac4aa79ef3f4cc20fe7ed65ce4494ff01812d74ca82656";
        const ok_json = "{" ++ base_text ++ ",\"ple_ngram_table\":{\"dir\":\"NGRAM-HINT4\",\"sha256\":\"" ++ upper ++ "\"}}";
        const cfg = try parseConfigJson(testing.allocator, ok_json);
        try testing.expectEqualStrings(lower, cfg.pleTableSha256().?);
    }
    for ([_][]const u8{
        "{" ++ base_text ++ ",\"ple_ngram_table\":{\"dir\":\"NGRAM-HINT4\",\"sha256\":\"deadbeef\"}}",
        "{" ++ base_text ++ ",\"ple_ngram_table\":{\"dir\":\"NGRAM-HINT4\",\"sha256\":\"zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz\"}}",
        "{" ++ base_text ++ ",\"ple_ngram_table\":{\"dir\":\"NGRAM-HINT4\",\"sha256\":12345}}",
    }) |bad_json| {
        var r: ParseRefusal = .{};
        try testing.expectError(error.InvalidPleTableSha256, parseConfigJsonWithRefusal(testing.allocator, bad_json, &r));
        try testing.expect(std.mem.indexOf(u8, r.slice(), "ple_ngram_table.sha256") != null);
    }
}
