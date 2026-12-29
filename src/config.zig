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
    rdna,
    cuda,
};

pub const Hint8ExpertFormat = enum {
    unspecified,
    hint8,
    hint4l_g16,
    hint2_v2,
    hint3_v2,
    hint4_v2,
    hint5_v2,
    hint6_v2,
    hint_v2_mixed,

    pub fn jsonName(self: Hint8ExpertFormat) []const u8 {
        return switch (self) {
            .unspecified => "unspecified",
            .hint8 => "hint8",
            .hint4l_g16 => "hint4l-g16",
            .hint2_v2 => "hint2v2-g8-m5",
            .hint3_v2 => "hint3v2-g16-m8",
            .hint4_v2 => "hint4v2-g16-m8",
            .hint5_v2 => "hint5v2-g16-m8",
            .hint6_v2 => "hint6v2-g16-m8",
            .hint_v2_mixed => "hint-v2-mixed",
        };
    }

    pub fn isHintV2(self: Hint8ExpertFormat) bool {
        return switch (self) {
            .hint2_v2, .hint3_v2, .hint4_v2, .hint5_v2, .hint6_v2, .hint_v2_mixed => true,
            .unspecified, .hint8, .hint4l_g16 => false,
        };
    }
};

pub const HINT4V2_S16D16_TABLE = "halfbits-s384-o192-ns16-nd16-b13-d18-abs";

/// Canonical HINT2–HINT8 v2 bit-width descriptor (`turbonax/docs/formats/hint-v2.md`).
pub const HintV2Width = enum(u8) {
    hint2 = 2,
    hint3 = 3,
    hint4 = 4,
    hint5 = 5,
    hint6 = 6,
    hint8 = 8,

    pub fn bits(self: HintV2Width) u8 {
        return @intFromEnum(self);
    }

    pub fn fromBits(b: u32) ?HintV2Width {
        return switch (b) {
            2 => .hint2,
            3 => .hint3,
            4 => .hint4,
            5 => .hint5,
            6 => .hint6,
            8 => .hint8,
            else => null,
        };
    }

    pub fn groupSize(self: HintV2Width) u32 {
        return switch (self) {
            .hint2 => 8,
            .hint3, .hint4, .hint5, .hint6 => 16,
            .hint8 => 256,
        };
    }

    pub fn codeBytesPerBlock(self: HintV2Width) u32 {
        return @as(u32, self.bits()) * 32;
    }

    pub fn mscalesBytesPerBlock(self: HintV2Width) u32 {
        return switch (self) {
            .hint2 => 20,
            .hint3, .hint4, .hint5, .hint6 => 16,
            .hint8 => 0,
        };
    }

    pub fn bytesPerBlock(self: HintV2Width) u32 {
        return self.codeBytesPerBlock() + self.mscalesBytesPerBlock() + 4;
    }

    pub fn formatId(self: HintV2Width) []const u8 {
        return switch (self) {
            .hint2 => "hint2v2-g8-m5",
            .hint3 => "hint3v2-g16-m8",
            .hint4 => "hint4v2-g16-m8",
            .hint5 => "hint5v2-g16-m8",
            .hint6 => "hint6v2-g16-m8",
            .hint8 => "hint8",
        };
    }

    pub fn expertLayoutId(self: HintV2Width) []const u8 {
        return switch (self) {
            .hint2 => "L2G8M5-H256-B256F-V2",
            .hint3 => "L3G16M8-H256-B256F-V2",
            .hint4 => "L4G16M8-H256-B256F-V2",
            .hint5 => "L5G16M8-H256-B256F-V2",
            .hint6 => "L6G16M8-H256-B256F-V2",
            .hint8 => "I8-H256-B256F",
        };
    }

    pub fn trunkLayoutId(self: HintV2Width) []const u8 {
        return switch (self) {
            .hint2 => "L2G8M5-H256-B256F-RM-V2",
            .hint3 => "L3G16M8-H256-B256F-RM-V2",
            .hint4 => "L4G16M8-H256-B256F-RM-V2",
            .hint5 => "L5G16M8-H256-B256F-RM-V2",
            .hint6 => "L6G16M8-H256-B256F-RM-V2",
            .hint8 => "I8-H256-B256F",
        };
    }

    pub fn canonicalTableName(self: HintV2Width) ?[]const u8 {
        return switch (self) {
            .hint2 => "halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs",
            .hint3 => "halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs",
            .hint4 => HINT4V2_S16D16_TABLE,
            .hint5 => "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs",
            .hint6 => "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs",
            .hint8 => null,
        };
    }

    pub fn kScaleHex(self: HintV2Width) ?[]const u8 {
        return switch (self) {
            .hint2 => "0x1.77b426p+15",
            .hint3 => "0x1.9225a0p+14",
            .hint4 => "0x1.0f06b0p+14",
            .hint5 => "0x1.7e9caap+13",
            .hint6 => "0x1.7f7e50p+13",
            .hint8 => null,
        };
    }

    pub fn kShiftHex(self: HintV2Width) ?[]const u8 {
        return switch (self) {
            .hint2 => "0x1.623c24p+2",
            .hint3 => "0x1.be8cfap+0",
            .hint4 => "0x1.4a1c1ep+0",
            .hint5 => "0x1.cfb9c8p-1",
            .hint6 => "0x1.4099bap-1",
            .hint8 => null,
        };
    }

    pub fn toExpertFormat(self: HintV2Width) Hint8ExpertFormat {
        return switch (self) {
            .hint2 => .hint2_v2,
            .hint3 => .hint3_v2,
            .hint4 => .hint4_v2,
            .hint5 => .hint5_v2,
            .hint6 => .hint6_v2,
            .hint8 => .hint8,
        };
    }

    pub fn parseFormatId(s: []const u8) ?HintV2Width {
        inline for ([_]HintV2Width{ .hint2, .hint3, .hint4, .hint5, .hint6, .hint8 }) |w| {
            if (std.mem.eql(u8, s, w.formatId())) return w;
        }
        return null;
    }

    pub fn parseTableName(s: []const u8) ?HintV2Width {
        inline for ([_]HintV2Width{ .hint2, .hint3, .hint4, .hint5, .hint6 }) |w| {
            if (std.mem.eql(u8, s, w.canonicalTableName().?)) return w;
        }
        return null;
    }

    pub fn parseTrunkLayoutId(s: []const u8) ?HintV2Width {
        inline for ([_]HintV2Width{ .hint2, .hint3, .hint4, .hint5, .hint6, .hint8 }) |w| {
            if (std.mem.eql(u8, s, w.trunkLayoutId())) return w;
        }
        return null;
    }

    pub fn parseExpertLayoutId(s: []const u8) ?HintV2Width {
        inline for ([_]HintV2Width{ .hint2, .hint3, .hint4, .hint5, .hint6, .hint8 }) |w| {
            if (std.mem.eql(u8, s, w.expertLayoutId())) return w;
        }
        return null;
    }
};

pub const MixedExpertWidths = struct {
    primary: HintV2Width,
    down: HintV2Width,
};

pub fn isRetiredS4D4Id(s: []const u8) bool {
    if (s.len < 4) return false;
    var i: usize = 0;
    while (i + 4 <= s.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(s[i .. i + 4], "s4d4")) return true;
    }
    return false;
}

/// Returns true iff `s` is a retired legacy block-major 2-D trunk layout ID (`L{B}...-H256-B256F-V2`
/// without `-RM-V2`). Readers MUST refuse these by name instead of reading selectors transposed.
pub fn isLegacyBlockMajorTrunkLayout(s: []const u8) bool {
    inline for ([_]HintV2Width{ .hint2, .hint3, .hint4, .hint5, .hint6 }) |w| {
        if (std.mem.eql(u8, s, w.expertLayoutId())) return true;
    }
    return false;
}

/// Parses mixed expert format `"hint{B}+down{D}v2-g16-m8"` (`B, D in 3..6`, `B != D`).
/// Refuses mixing 2-bit (`G8M5`) with 3..6-bit (`G16M8`) or `B == D`.
pub fn parseMixedExpertFormatId(s: []const u8) ?MixedExpertWidths {
    if (s.len != 20) return null;
    if (!std.mem.startsWith(u8, s, "hint")) return null;
    if (!std.mem.eql(u8, s[5..10], "+down")) return null;
    if (!std.mem.eql(u8, s[11..], "v2-g16-m8")) return null;
    if (s[4] < '3' or s[4] > '6' or s[10] < '3' or s[10] > '6') return null;
    const b: u32 = s[4] - '0';
    const d: u32 = s[10] - '0';
    if (b == d) return null;
    return .{
        .primary = HintV2Width.fromBits(b) orelse return null,
        .down = HintV2Width.fromBits(d) orelse return null,
    };
}

/// Parses mixed expert layout `"L{B}+D{D}G16M8-H256-B256F-V2"` (`B, D in 3..6`, `B != D`).
pub fn parseMixedExpertLayoutId(s: []const u8) ?MixedExpertWidths {
    if (s.len != 24) return null;
    if (s[0] != 'L') return null;
    if (!std.mem.eql(u8, s[2..4], "+D")) return null;
    if (!std.mem.eql(u8, s[5..], "G16M8-H256-B256F-V2")) return null;
    if (s[1] < '3' or s[1] > '6' or s[4] < '3' or s[4] > '6') return null;
    const b: u32 = s[1] - '0';
    const d: u32 = s[4] - '0';
    if (b == d) return null;
    return .{
        .primary = HintV2Width.fromBits(b) orelse return null,
        .down = HintV2Width.fromBits(d) orelse return null,
    };
}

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

/// Value-copied HINT2–HINT8 v2 pack configuration parsed from `hint_v2` / `hint4l_quant`.
pub const HintV2Config = struct {
    enabled: bool = false,
    trunk_width: ?HintV2Width = null,
    expert_width: ?HintV2Width = null,
    expert_down_width: ?HintV2Width = null,
    trunk_emit_as_hint8: bool = false,
    experts_emit_as_hint8: bool = false,

    pub fn effectiveExpertDownWidth(self: HintV2Config) ?HintV2Width {
        return self.expert_down_width orelse self.expert_width;
    }

    pub fn isMixedExperts(self: HintV2Config) bool {
        if (self.expert_width == null or self.expert_down_width == null) return false;
        return self.expert_width.? != self.expert_down_width.?;
    }
};

/// Single owner of GDN SSM recurrent-state precision.
/// HINT8 trunks serve BF16 state; oQ4e and plain BF16 keep F32 (matching stock MLX).
/// `text_config.mamba_ssm_dtype` is intentionally NOT used because both published
/// HINT8/HINT4L packs carry `"float32"` from the source model while serving BF16 state.
pub fn gdnStateF32ForTrunk(trunk: TrunkFormat) bool {
    return switch (trunk) {
        .hint8 => false,
        .oq4e, .bf16, .rdna, .cuda => true,
    };
}

pub const Hint8Quant = struct {
    enabled: bool = false,
    expert_format: Hint8ExpertFormat = .unspecified,
    is_hint4l_experts: bool = false,
    block_size: u32 = 256,
    hadamard: u32 = 256,
};

/// Published models have at most 8192.
const MAX_ROW_WIDTH: u64 = 1 << 24;
/// Published models have 10 million.
const MAX_NGRAM_VOCAB: u64 = std.math.maxInt(u32);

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

    // Hybrid GDN / Full Attention geometry
    full_attention_interval: u32 = 4,
    has_explicit_layer_types: bool = false,
    layer_is_global: [128]bool = @splat(false),
    gdn_state_f32: bool = false,

    // Token IDs (Qwen4 default EOS/BOS = 248044)
    bos_token_id: ?u32 = null,
    eos_token_ids: [8]u32 = @splat(0),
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
    hint_v2: HintV2Config = .{},
    affine: AffineQuant = .{},

    pub fn isFullAttnLayer(self: Config, layer: u32) bool {
        if (self.has_explicit_layer_types and layer < self.layer_is_global.len) {
            return self.layer_is_global[layer];
        }
        if (self.full_attention_interval == 0) return true;
        return ((layer + 1) % self.full_attention_interval) == 0;
    }

    /// Adds an EOG/stop token ID if not already present. Returns `true` if present or added,
    /// or `false` if the fixed 8-entry table is full and `id` had to be dropped (#111 review c).
    pub fn addEosChecked(self: *Config, id: u32) bool {
        if (std.mem.indexOfScalar(u32, self.eos_token_ids[0..self.num_eos_tokens], id) != null) {
            return true;
        }
        if (self.num_eos_tokens < self.eos_token_ids.len) {
            self.eos_token_ids[self.num_eos_tokens] = id;
            self.num_eos_tokens += 1;
            return true;
        }
        return false;
    }

    pub fn addEos(self: *Config, id: u32) void {
        if (!self.addEosChecked(id)) {
            std.log.warn("qwen4: eos_token_ids capacity ({d}) exceeded; dropping stop token id {d}", .{
                self.eos_token_ids.len, id,
            });
        }
    }

    pub fn isEos(self: *const Config, id: u32) bool {
        if (self.num_eos_tokens == 0) return id == self.ngram_eos;
        return std.mem.indexOfScalar(u32, self.eos_token_ids[0..self.num_eos_tokens], id) != null;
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
    InvalidGeometry,
    UnsupportedQuantMode,
    /// `hint4l_quant.expert_format` is missing, non-string, unsupported, or contradictory.
    InvalidExpertFormat,
    /// `hint_v2` / `hint4_v2` metadata is malformed, inconsistent, or names a retired `s4d4` ID.
    InvalidHintV2Config,
    /// 2-D trunk layout uses a legacy block-major ID (`L{B}...-H256-B256F-V2`) instead of `-RM-V2`.
    InvalidTrunkLayout,
    /// `ple_ngram_quant` is invalid, retired, or carries a mismatched `lut`.
    InvalidPleNgramQuant,
    /// `ple_ngram_table.dir` is not one plain folder name.
    InvalidPleTableDir,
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

fn getU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return null;
    return std.math.cast(u64, v.integer);
}

fn getF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

const ParsedExpertFormat = struct {
    fmt: Hint8ExpertFormat,
    primary_width: ?HintV2Width = null,
    down_width: ?HintV2Width = null,
};

fn parseExpertFormatValue(v: std.json.Value) ParseError!ParsedExpertFormat {
    if (v != .string) return error.InvalidExpertFormat;
    if (isRetiredS4D4Id(v.string)) return error.InvalidHintV2Config;
    if (std.mem.eql(u8, v.string, "hint4l-g16")) return .{ .fmt = .hint4l_g16 };
    if (std.mem.eql(u8, v.string, "hint8")) return .{ .fmt = .hint8, .primary_width = .hint8, .down_width = .hint8 };
    if (HintV2Width.parseFormatId(v.string)) |w| {
        return .{ .fmt = w.toExpertFormat(), .primary_width = w, .down_width = w };
    }
    if (parseMixedExpertFormatId(v.string)) |mix| {
        return .{ .fmt = .hint_v2_mixed, .primary_width = mix.primary, .down_width = mix.down };
    }
    return error.InvalidExpertFormat;
}

const ValidatedHintV2Rec = struct {
    width: HintV2Width,
    emit_as_hint8: bool,
};

fn validateHintV2Record(
    rec_val: std.json.Value,
    is_trunk: bool,
) ParseError!ValidatedHintV2Rec {
    if (rec_val != .object) return error.InvalidHintV2Config;
    const rec = rec_val.object;

    const tbl_v = rec.get("table") orelse return error.InvalidHintV2Config;
    if (tbl_v != .string) return error.InvalidHintV2Config;
    if (isRetiredS4D4Id(tbl_v.string)) return error.InvalidHintV2Config;
    const w = HintV2Width.parseTableName(tbl_v.string) orelse return error.InvalidHintV2Config;

    if (rec.get("bits")) |bv| {
        const b = if (bv == .integer and bv.integer >= 0) std.math.cast(u32, bv.integer) else null;
        if (b == null or b.? != w.bits()) return error.InvalidHintV2Config;
    }
    if (rec.get("format")) |fv| {
        if (fv != .string) return error.InvalidHintV2Config;
        if (isRetiredS4D4Id(fv.string)) return error.InvalidHintV2Config;
        if (!std.mem.eql(u8, fv.string, w.formatId())) return error.InvalidHintV2Config;
    }
    if (rec.get("layout")) |lv| {
        if (lv != .string) return if (is_trunk) error.InvalidTrunkLayout else error.InvalidHintV2Config;
        if (isRetiredS4D4Id(lv.string)) return error.InvalidHintV2Config;
        if (is_trunk) {
            if (isLegacyBlockMajorTrunkLayout(lv.string)) return error.InvalidTrunkLayout;
            if (!std.mem.eql(u8, lv.string, w.trunkLayoutId())) return error.InvalidTrunkLayout;
        } else {
            if (!std.mem.eql(u8, lv.string, w.expertLayoutId())) return error.InvalidHintV2Config;
        }
    }
    if (rec.get("packing")) |pv| {
        if (pv != .string or !std.mem.eql(u8, pv.string, "b256-plane")) return error.InvalidHintV2Config;
    }
    if (rec.get("k_scale_hex")) |sv| {
        if (sv != .string or !std.mem.eql(u8, sv.string, w.kScaleHex().?)) return error.InvalidHintV2Config;
    }
    if (rec.get("k_shift_hex")) |dv| {
        if (dv != .string or !std.mem.eql(u8, dv.string, w.kShiftHex().?)) return error.InvalidHintV2Config;
    }

    var emit_i8 = false;
    if (rec.get("emit_as_hint8")) |ev| {
        if (ev != .bool) return error.InvalidHintV2Config;
        emit_i8 = ev.bool;
    }
    return .{ .width = w, .emit_as_hint8 = emit_i8 };
}

fn parsePleNgramQuantValue(pq_val: ?std.json.Value) ParseError!PleNgramQuantFormat {
    const pv = pq_val orelse return .unspecified;
    if (pv != .object) return error.InvalidPleNgramQuant;
    const obj = pv.object;
    const fv = obj.get("format") orelse return error.InvalidPleNgramQuant;
    if (fv != .string or fv.string.len == 0) return error.InvalidPleNgramQuant;
    if (isRetiredS4D4Id(fv.string)) return error.InvalidPleNgramQuant;

    const lut_opt: ?[]const u8 = if (obj.get("lut")) |lv| blk: {
        if (lv == .null) break :blk null;
        if (lv != .string or lv.string.len == 0) return error.InvalidPleNgramQuant;
        if (isRetiredS4D4Id(lv.string)) return error.InvalidPleNgramQuant;
        break :blk lv.string;
    } else null;

    if (std.mem.eql(u8, fv.string, "L4G16-B128F")) return .hint4l_g16;
    if (std.mem.eql(u8, fv.string, "L4G16M8-B128F")) return .hint4xl_g16_m8;
    if (std.mem.eql(u8, fv.string, "L4G16M8-B128F-V2")) {
        const lut = lut_opt orelse return error.InvalidPleNgramQuant;
        if (!std.mem.eql(u8, lut, HINT4V2_S16D16_TABLE)) return error.InvalidPleNgramQuant;
        return .hint4v2_s16d16;
    }
    return error.InvalidPleNgramQuant;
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

    const text_obj: std.json.ObjectMap = if (root.get("text_config")) |tc|
        (if (tc == .object) tc.object else root)
    else
        root;

    var cfg: Config = .{
        .model_type = canonical_mt,
    };

    cfg.vocab_size = getU32(text_obj, "vocab_size") orelse getU32(root, "vocab_size") orelse return error.MissingRequiredField;
    cfg.hidden_size = getU32(text_obj, "hidden_size") orelse getU32(root, "hidden_size") orelse return error.MissingRequiredField;
    cfg.num_hidden_layers = getU32(text_obj, "num_hidden_layers") orelse getU32(root, "num_hidden_layers") orelse return error.MissingRequiredField;
    cfg.num_attention_heads = getU32(text_obj, "num_attention_heads") orelse getU32(root, "num_attention_heads") orelse return error.MissingRequiredField;
    cfg.num_key_value_heads = getU32(text_obj, "num_key_value_heads") orelse getU32(root, "num_key_value_heads") orelse cfg.num_attention_heads;
    cfg.head_dim = getU32(text_obj, "head_dim") orelse getU32(root, "head_dim") orelse (if (cfg.num_attention_heads > 0) cfg.hidden_size / cfg.num_attention_heads else 0);
    cfg.max_position_embeddings = getU32(text_obj, "max_position_embeddings") orelse getU32(root, "max_position_embeddings") orelse 32768;

    if (cfg.vocab_size == 0 or cfg.hidden_size == 0 or cfg.num_hidden_layers == 0 or
        cfg.num_attention_heads == 0 or cfg.num_key_value_heads == 0 or cfg.head_dim == 0 or
        (cfg.num_attention_heads % cfg.num_key_value_heads) != 0)
    {
        return error.InvalidGeometry;
    }

    if (getF32(text_obj, "rms_norm_eps") orelse getF32(root, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
    if (getF32(text_obj, "rope_theta") orelse getF32(root, "rope_theta")) |v| cfg.rope_theta = v;
    if (getF32(text_obj, "partial_rotary_factor") orelse getF32(root, "partial_rotary_factor")) |v| cfg.partial_rotary_factor = v;
    if (root.get("rope_parameters")) |rp| {
        if (rp == .object) {
            if (getF32(rp.object, "rope_theta")) |v| cfg.rope_theta = v;
            if (getF32(rp.object, "partial_rotary_factor")) |v| cfg.partial_rotary_factor = v;
        }
    }
    if (text_obj.get("rope_parameters")) |rp| {
        if (rp == .object) {
            if (getF32(rp.object, "rope_theta")) |v| cfg.rope_theta = v;
            if (getF32(rp.object, "partial_rotary_factor")) |v| cfg.partial_rotary_factor = v;
        }
    }
    if (getU32(text_obj, "full_attention_interval") orelse getU32(root, "full_attention_interval")) |v| cfg.full_attention_interval = v;
    if (text_obj.get("layer_types") orelse root.get("layer_types")) |lt| {
        if (lt == .array) {
            cfg.has_explicit_layer_types = true;
            for (lt.array.items, 0..) |item, i| {
                if (i >= cfg.layer_is_global.len or item != .string) return error.InvalidGeometry;
                cfg.layer_is_global[i] = std.mem.eql(u8, item.string, "full_attention");
            }
        }
    }
    if (getU32(text_obj, "bos_token_id") orelse getU32(root, "bos_token_id")) |v| cfg.bos_token_id = v;
    if (text_obj.get("eos_token_id")) |ev| switch (ev) {
        .integer => |i| if (i >= 0) {
            const id: u32 = std.math.cast(u32, i) orelse return error.InvalidGeometry;
            cfg.ngram_eos = id;
            cfg.addEos(id);
        },
        .array => |arr| for (arr.items, 0..) |item, idx| {
            if (item == .integer and item.integer >= 0) {
                const id: u32 = std.math.cast(u32, item.integer) orelse return error.InvalidGeometry;
                if (idx == 0) cfg.ngram_eos = id;
                cfg.addEos(id);
            }
        },
        else => {},
    };
    if (root.get("eos_token_id")) |ev| switch (ev) {
        .integer => |i| if (i >= 0) {
            const id: u32 = std.math.cast(u32, i) orelse return error.InvalidGeometry;
            if (cfg.num_eos_tokens == 0) cfg.ngram_eos = id;
            cfg.addEos(id);
        },
        .array => |arr| for (arr.items) |item| {
            if (item == .integer and item.integer >= 0) {
                const id: u32 = std.math.cast(u32, item.integer) orelse return error.InvalidGeometry;
                if (cfg.num_eos_tokens == 0) cfg.ngram_eos = id;
                cfg.addEos(id);
            }
        },
        else => {},
    };
    if (getU32(text_obj, "hc_count") orelse getU32(root, "hc_count")) |v| cfg.hc_count = v;
    if (getU32(text_obj, "hc_lowrank") orelse getU32(root, "hc_lowrank")) |v| cfg.hc_lowrank = v;

    if (text_obj.get("ple_layer_ids") orelse root.get("ple_layer_ids")) |pv| {
        if (pv == .array and pv.array.items.len > 0) {
            cfg.has_ple = true;
            const id = pv.array.items[0];
            if (id != .integer or id.integer < 1 or id.integer > cfg.num_hidden_layers) return error.InvalidGeometry;
            cfg.ple_layer_idx = @intCast(id.integer - 1);
        }
    }
    if (getU32(text_obj, "ple_conv_kernel_size") orelse getU32(root, "ple_conv_kernel_size")) |v| {
        if (v == 0) return error.InvalidGeometry;
        cfg.ple_conv_kernel = v;
    }
    if (getU32(text_obj, "ngram_size") orelse getU32(root, "ngram_size")) |v| cfg.ple.ngram_size = v;
    if (getU32(text_obj, "heads_per_ngram") orelse getU32(root, "heads_per_ngram")) |v| cfg.ple.heads_per_ngram = v;
    if (getU64(text_obj, "ngram_vocab_size_base") orelse getU64(root, "ngram_vocab_size_base")) |v| cfg.ple.ngram_vocab_size_base = v;
    if (getU64(text_obj, "make_ngram_vocab_size_divisible_by") orelse getU64(root, "make_ngram_vocab_size_divisible_by")) |v| cfg.ple.divisible_by = v;
    if (getU64(text_obj, "seed") orelse getU64(root, "seed")) |v| cfg.ple.seed = v;
    if (getU32(text_obj, "split_ngram_parts") orelse getU32(root, "split_ngram_parts")) |v| cfg.ple.split_parts = v;
    if (root.get("ple_ngram_table") orelse text_obj.get("ple_ngram_table")) |pt| {
        if (pt == .object) {
            if (pt.object.get("dir")) |dv| switch (dv) {
                .null => {},
                .string => |dir| if (dir.len > 0) {
                    if (dir.len > cfg.ple_table_dir_buf.len or !pack_fs.isSafeName(dir)) return error.InvalidPleTableDir;
                    @memcpy(cfg.ple_table_dir_buf[0..dir.len], dir);
                    cfg.ple_table_dir_len = dir.len;
                },
                else => return error.InvalidPleTableDir,
            };
        }
    }

    cfg.ple_ngram_quant = try parsePleNgramQuantValue(root.get("ple_ngram_quant") orelse text_obj.get("ple_ngram_quant"));

    if (getU32(text_obj, "indexer_n_heads") orelse getU32(root, "indexer_n_heads")) |v| cfg.qsa.n_heads = v;
    if (getU32(text_obj, "indexer_head_dim") orelse getU32(root, "indexer_head_dim")) |v| cfg.qsa.head_dim = v;
    if (getU32(text_obj, "indexer_budget") orelse getU32(root, "indexer_budget")) |v| cfg.qsa.budget = v;
    if (getU32(text_obj, "indexer_compress_ratio") orelse getU32(root, "indexer_compress_ratio")) |v| cfg.qsa.compress_ratio = v;

    if (getU32(text_obj, "num_experts") orelse getU32(root, "num_experts")) |v| cfg.num_experts = v;
    if (getU32(text_obj, "num_experts_per_tok") orelse getU32(root, "num_experts_per_tok")) |v| cfg.num_experts_per_tok = v;
    if (getU32(text_obj, "moe_intermediate_size") orelse getU32(root, "moe_intermediate_size")) |v| cfg.moe_intermediate_size = v;
    if (getU32(text_obj, "shared_expert_intermediate_size") orelse getU32(root, "shared_expert_intermediate_size")) |v| cfg.shared_expert_intermediate_size = v;
    // The published packs use the second name.
    for ([_][]const u8{ "num_nextn_predict_layers", "mtp_num_hidden_layers" }) |key| {
        if (getU32(text_obj, key) orelse getU32(root, key)) |v| {
            cfg.num_nextn_predict_layers = v;
            break;
        }
    }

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

    // Detect pack format (`hint8`, `rdna`, `cuda`, or `oq4e`).
    const h4_val = root.get("hint4l_quant") orelse text_obj.get("hint4l_quant");
    const h8_val = root.get("hint8_quant") orelse text_obj.get("hint8_quant");
    const hv2_val = root.get("hint_v2") orelse text_obj.get("hint_v2");
    const h4v2_val = root.get("hint4_v2") orelse text_obj.get("hint4_v2");
    const has_gguf = root.get("gguf_quant") != null or text_obj.get("gguf_quant") != null or
        root.get("rdna") != null or text_obj.get("rdna") != null;
    const has_cuda = root.get("cuda") != null or text_obj.get("cuda") != null or
        root.get("basalt_nvfp4") != null or text_obj.get("basalt_nvfp4") != null;
    if (h4_val != null or h8_val != null or hv2_val != null) {
        cfg.pack_format = if (has_cuda) .cuda else .hint8;
        cfg.hint8.enabled = true;
        cfg.gdn_state_f32 = gdnStateF32ForTrunk(if (has_cuda) .cuda else .hint8);

        var parsed_ef: ParsedExpertFormat = .{ .fmt = .unspecified };
        var parsed_trunk_fmt_w: ?HintV2Width = null;
        var h4_trunk_layout_str: ?[]const u8 = null;
        var h4_expert_layout_str: ?[]const u8 = null;

        if (h4_val) |hv| {
            if (hv != .object) return error.InvalidExpertFormat;
            const ef_v = hv.object.get("expert_format") orelse return error.InvalidExpertFormat;
            parsed_ef = try parseExpertFormatValue(ef_v);
            if (getU32(hv.object, "block_size")) |bs| cfg.hint8.block_size = bs;
            if (getU32(hv.object, "hadamard")) |h| cfg.hint8.hadamard = h;

            if (hv.object.get("trunk_format")) |tf_v| {
                if (tf_v != .string) return error.InvalidHintV2Config;
                if (isRetiredS4D4Id(tf_v.string)) return error.InvalidHintV2Config;
                parsed_trunk_fmt_w = HintV2Width.parseFormatId(tf_v.string) orelse return error.InvalidHintV2Config;
            }
            if (hv.object.get("trunk_layout")) |tl_v| {
                if (tl_v != .string) return error.InvalidTrunkLayout;
                if (isRetiredS4D4Id(tl_v.string)) return error.InvalidHintV2Config;
                if (isLegacyBlockMajorTrunkLayout(tl_v.string)) return error.InvalidTrunkLayout;
                h4_trunk_layout_str = tl_v.string;
                const lay_w = HintV2Width.parseTrunkLayoutId(tl_v.string) orelse return error.InvalidTrunkLayout;
                if (parsed_trunk_fmt_w) |tfw| {
                    if (tfw != lay_w) return error.InvalidTrunkLayout;
                } else {
                    parsed_trunk_fmt_w = lay_w;
                }
            }
            if (hv.object.get("expert_layout")) |el_v| {
                if (el_v != .string) return error.InvalidHintV2Config;
                if (isRetiredS4D4Id(el_v.string)) return error.InvalidHintV2Config;
                h4_expert_layout_str = el_v.string;
                if (!std.mem.eql(u8, el_v.string, "L4G16-H256-B256F")) {
                    if (parsed_ef.fmt == .hint4l_g16) return error.InvalidHintV2Config;
                    if (HintV2Width.parseExpertLayoutId(el_v.string)) |ew| {
                        if (parsed_ef.primary_width != null and
                            (parsed_ef.primary_width.? != ew or parsed_ef.down_width.? != ew))
                        {
                            return error.InvalidHintV2Config;
                        }
                    } else if (parseMixedExpertLayoutId(el_v.string)) |mix| {
                        if (parsed_ef.fmt != .hint_v2_mixed or
                            parsed_ef.primary_width.? != mix.primary or
                            parsed_ef.down_width.? != mix.down)
                        {
                            return error.InvalidHintV2Config;
                        }
                    } else {
                        return error.InvalidHintV2Config;
                    }
                }
            }
        }
        if (h8_val) |hv| {
            if (hv != .object) return error.InvalidExpertFormat;
            if (hv.object.get("expert_format")) |ef_v| {
                const h8_ef = try parseExpertFormatValue(ef_v);
                if (parsed_ef.fmt != .unspecified and parsed_ef.fmt != h8_ef.fmt) return error.InvalidExpertFormat;
                parsed_ef = h8_ef;
            } else if (parsed_ef.fmt == .unspecified) {
                parsed_ef = .{ .fmt = .hint8, .primary_width = .hint8, .down_width = .hint8 };
            }
            if (h4_val == null) {
                if (getU32(hv.object, "block_size")) |bs| cfg.hint8.block_size = bs;
                if (getU32(hv.object, "hadamard")) |h| cfg.hint8.hadamard = h;
            }
        }

        if (h4v2_val) |hv| {
            const v4 = try validateHintV2Record(hv, false);
            if (v4.width != .hint4) return error.InvalidHintV2Config;
        }

        if (hv2_val) |hv| {
            if (hv != .object) return error.InvalidHintV2Config;
            cfg.hint_v2.enabled = true;

            if (hv.object.get("trunk")) |t_rec| {
                if (t_rec != .object) return error.InvalidHintV2Config;
                if (t_rec.object.get("down_proj") != null) return error.InvalidHintV2Config;
                const tr = try validateHintV2Record(t_rec, true);
                cfg.hint_v2.trunk_width = tr.width;
                cfg.hint_v2.trunk_emit_as_hint8 = tr.emit_as_hint8;
                const want_tf: HintV2Width = if (tr.emit_as_hint8) .hint8 else tr.width;
                if (parsed_trunk_fmt_w) |tfw| {
                    if (tfw != want_tf) return error.InvalidHintV2Config;
                }
                if (h4_trunk_layout_str) |tls| {
                    if (!std.mem.eql(u8, tls, want_tf.trunkLayoutId())) return error.InvalidTrunkLayout;
                }
            }

            if (hv.object.get("experts")) |e_rec| {
                if (e_rec != .object) return error.InvalidHintV2Config;
                const er = try validateHintV2Record(e_rec, false);
                var down_w: HintV2Width = er.width;
                if (e_rec.object.get("down_proj")) |d_rec| {
                    const dr = try validateHintV2Record(d_rec, false);
                    if (dr.width == er.width) return error.InvalidHintV2Config;
                    // Cannot mix 2-bit (G8M5) with 3..6-bit (G16M8) in --down-bits.
                    if ((er.width == .hint2) != (dr.width == .hint2)) return error.InvalidHintV2Config;
                    down_w = dr.width;
                }
                cfg.hint_v2.expert_width = er.width;
                cfg.hint_v2.expert_down_width = down_w;
                cfg.hint_v2.experts_emit_as_hint8 = er.emit_as_hint8;

                if (h4_val != null) {
                    if (er.emit_as_hint8) {
                        if (parsed_ef.fmt != .hint8) return error.InvalidHintV2Config;
                    } else if (down_w != er.width) {
                        if (parsed_ef.fmt != .hint_v2_mixed or
                            parsed_ef.primary_width != er.width or
                            parsed_ef.down_width != down_w)
                        {
                            return error.InvalidHintV2Config;
                        }
                    } else {
                        if (parsed_ef.fmt != er.width.toExpertFormat()) return error.InvalidHintV2Config;
                    }
                    if (h4_expert_layout_str) |els| {
                        if (er.emit_as_hint8) {
                            if (!std.mem.eql(u8, els, "I8-H256-B256F")) return error.InvalidHintV2Config;
                        } else if (down_w != er.width) {
                            const mix = parseMixedExpertLayoutId(els) orelse return error.InvalidHintV2Config;
                            if (mix.primary != er.width or mix.down != down_w) return error.InvalidHintV2Config;
                        } else {
                            if (!std.mem.eql(u8, els, er.width.expertLayoutId())) return error.InvalidHintV2Config;
                        }
                    }
                } else {
                    parsed_ef = if (er.emit_as_hint8)
                        .{ .fmt = .hint8, .primary_width = .hint8, .down_width = .hint8 }
                    else if (down_w != er.width)
                        .{ .fmt = .hint_v2_mixed, .primary_width = er.width, .down_width = down_w }
                    else
                        .{ .fmt = er.width.toExpertFormat(), .primary_width = er.width, .down_width = er.width };
                }
            }
        } else {
            if (parsed_ef.fmt.isHintV2()) {
                cfg.hint_v2.enabled = true;
                cfg.hint_v2.expert_width = parsed_ef.primary_width;
                cfg.hint_v2.expert_down_width = parsed_ef.down_width;
            }
            if (parsed_trunk_fmt_w) |tfw| {
                if (tfw != .hint8) {
                    cfg.hint_v2.enabled = true;
                }
                cfg.hint_v2.trunk_width = tfw;
            }
        }

        cfg.hint8.expert_format = parsed_ef.fmt;
        cfg.hint8.is_hint4l_experts = (parsed_ef.fmt == .hint4l_g16);
    } else if (has_gguf) {
        cfg.pack_format = .rdna;
        cfg.gdn_state_f32 = gdnStateF32ForTrunk(.rdna);
    } else if (has_cuda) {
        cfg.pack_format = .cuda;
        cfg.gdn_state_f32 = gdnStateF32ForTrunk(.cuda);
    } else if (root.get("quantization") orelse text_obj.get("quantization") orelse root.get("quantization_config") orelse text_obj.get("quantization_config")) |qv| {
        if (qv == .object) {
            cfg.pack_format = .oq4e;
            cfg.affine.enabled = true;
            cfg.gdn_state_f32 = gdnStateF32ForTrunk(.oq4e);
            if (getU32(qv.object, "bits")) |b| cfg.affine.bits = b;
            if (getU32(qv.object, "group_size")) |gs| cfg.affine.group_size = gs;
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
pub fn mergeGenerationConfigJson(allocator: Allocator, cfg: *Config, raw: []const u8) ParseError!void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const root = parsed.value.object;
    if (root.get("eos_token_id")) |ev| switch (ev) {
        .integer => |i| if (i >= 0) {
            const id: u32 = std.math.cast(u32, i) orelse return error.InvalidGeometry;
            cfg.addEos(id);
        },
        .array => |arr| for (arr.items) |item| {
            if (item == .integer and item.integer >= 0) {
                const id: u32 = std.math.cast(u32, item.integer) orelse return error.InvalidGeometry;
                cfg.addEos(id);
            }
        },
        else => {},
    };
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
    try testing.expectEqual(route.ActiveRoute.hint8, try route.resolveRoute(.auto, cfg.pack_format));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(.oq4e, cfg.pack_format));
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
    try testing.expectEqual(route.ActiveRoute.oq4e, try route.resolveRoute(.auto, cfg.pack_format));
    try testing.expectError(error.RoutePackMismatch, route.resolveRoute(.hint8, cfg.pack_format));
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
    try mergeGenerationConfigJson(testing.allocator, &cfg, gen_json);

    // Must stop on <|im_end|> (248046) AND 248044, while ngram_eos MUST stay 248044 for PLE hash!
    try testing.expect(cfg.isEos(248046));
    try testing.expect(cfg.isEos(248044));
    try testing.expectEqual(@as(u32, 248044), cfg.ngram_eos);
    try testing.expectEqual(@as(u8, 2), cfg.num_eos_tokens);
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

test "config (#357): parses HINT2-HINT8 v2 canonical -RM-V2 trunk, mixed down_proj, PLE V2, and refuses legacy/s4d4" {
    const testing = std.testing;
    const base_text =
        \\"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}
    ;

    // 1. Canonical HINT4-E2-P4 pack (HINT4 -RM-V2 trunk + HINT2 G8M5 experts + L4G16M8-B128F-V2 PLE).
    const json_h4_e2 = "{" ++ base_text ++
        \\,"hint4l_quant":{"trunk_format":"hint4v2-g16-m8","trunk_layout":"L4G16M8-H256-B256F-RM-V2",
        \\"expert_format":"hint2v2-g8-m5","expert_layout":"L2G8M5-H256-B256F-V2","block_size":256,"hadamard":256}
        \\,"hint_v2":{"trunk":{"bits":4,"format":"hint4v2-g16-m8","layout":"L4G16M8-H256-B256F-RM-V2",
        \\"packing":"b256-plane","table":"halfbits-s384-o192-ns16-nd16-b13-d18-abs",
        \\"k_scale_hex":"0x1.0f06b0p+14","k_shift_hex":"0x1.4a1c1ep+0"},
        \\"experts":{"bits":2,"format":"hint2v2-g8-m5","layout":"L2G8M5-H256-B256F-V2",
        \\"packing":"b256-plane","table":"halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs",
        \\"k_scale_hex":"0x1.77b426p+15","k_shift_hex":"0x1.623c24p+2"}}
        \\,"ple_ngram_quant":{"format":"L4G16M8-B128F-V2","lut":"halfbits-s384-o192-ns16-nd16-b13-d18-abs"}}
    ;
    const cfg_h4_e2 = try parseConfigJson(testing.allocator, json_h4_e2);
    try testing.expect(cfg_h4_e2.hint_v2.enabled);
    try testing.expectEqual(@as(?HintV2Width, .hint4), cfg_h4_e2.hint_v2.trunk_width);
    try testing.expectEqual(@as(?HintV2Width, .hint2), cfg_h4_e2.hint_v2.expert_width);
    try testing.expectEqual(@as(?HintV2Width, .hint2), cfg_h4_e2.hint_v2.effectiveExpertDownWidth());
    try testing.expect(!cfg_h4_e2.hint_v2.isMixedExperts());
    try testing.expectEqual(Hint8ExpertFormat.hint2_v2, cfg_h4_e2.hint8.expert_format);
    try testing.expectEqual(PleNgramQuantFormat.hint4v2_s16d16, cfg_h4_e2.ple_ngram_quant);
    try testing.expectEqual(@as(?u64, 76), cfg_h4_e2.ple_ngram_quant.expectedRowBytes());

    // 2. Mixed --down-bits pack: HINT5 trunk + HINT3 gate_up + HINT5 down_proj.
    const json_mixed = "{" ++ base_text ++
        \\,"hint4l_quant":{"trunk_format":"hint5v2-g16-m8","trunk_layout":"L5G16M8-H256-B256F-RM-V2",
        \\"expert_format":"hint3+down5v2-g16-m8","expert_layout":"L3+D5G16M8-H256-B256F-V2"}
        \\,"hint_v2":{"trunk":{"bits":5,"format":"hint5v2-g16-m8","layout":"L5G16M8-H256-B256F-RM-V2",
        \\"packing":"b256-plane","table":"halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs"},
        \\"experts":{"bits":3,"format":"hint3v2-g16-m8","layout":"L3G16M8-H256-B256F-V2",
        \\"packing":"b256-plane","table":"halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs",
        \\"down_proj":{"bits":5,"format":"hint5v2-g16-m8","layout":"L5G16M8-H256-B256F-V2",
        \\"packing":"b256-plane","table":"halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs"}}}}
    ;
    const cfg_mix = try parseConfigJson(testing.allocator, json_mixed);
    try testing.expect(cfg_mix.hint_v2.isMixedExperts());
    try testing.expectEqual(@as(?HintV2Width, .hint5), cfg_mix.hint_v2.trunk_width);
    try testing.expectEqual(@as(?HintV2Width, .hint3), cfg_mix.hint_v2.expert_width);
    try testing.expectEqual(@as(?HintV2Width, .hint5), cfg_mix.hint_v2.effectiveExpertDownWidth());
    try testing.expectEqual(Hint8ExpertFormat.hint_v2_mixed, cfg_mix.hint8.expert_format);

    // 3. Fail-closed: legacy block-major trunk layout IDs refused with error.InvalidTrunkLayout!
    try testing.expectError(
        error.InvalidTrunkLayout,
        parseConfigJson(testing.allocator, "{" ++ base_text ++
            \\,"hint4l_quant":{"trunk_format":"hint4v2-g16-m8","trunk_layout":"L4G16M8-H256-B256F-V2","expert_format":"hint4v2-g16-m8"}}
        ),
    );
    try testing.expectError(
        error.InvalidTrunkLayout,
        parseConfigJson(testing.allocator, "{" ++ base_text ++
            \\,"hint4l_quant":{"trunk_format":"hint2v2-g8-m5","trunk_layout":"L2G8M5-H256-B256F-V2","expert_format":"hint2v2-g8-m5"}}
        ),
    );
    try testing.expectError(
        error.InvalidTrunkLayout,
        parseConfigJson(testing.allocator, "{" ++ base_text ++
            \\,"hint4l_quant":{"trunk_format":"hint6v2-g16-m8","expert_format":"hint4v2-g16-m8"}
            \\,"hint_v2":{"trunk":{"bits":6,"format":"hint6v2-g16-m8","layout":"L6G16M8-H256-B256F-V2",
            \\"packing":"b256-plane","table":"halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs"}}}
        ),
    );

    // 4. Fail-closed: retired `s4d4` IDs refused everywhere!
    try testing.expectError(
        error.InvalidHintV2Config,
        parseConfigJson(testing.allocator, "{" ++ base_text ++
            \\,"hint4l_quant":{"expert_format":"hint4v2-s4d4","trunk_format":"hint8"}}
        ),
    );
    try testing.expectError(
        error.InvalidHintV2Config,
        parseConfigJson(testing.allocator, "{" ++ base_text ++
            \\,"hint4l_quant":{"expert_format":"hint4v2-g16-m8","trunk_format":"hint8"}
            \\,"hint_v2":{"experts":{"bits":4,"table":"halfbits-s4d4-abs"}}}
        ),
    );
    try testing.expectError(
        error.InvalidPleNgramQuant,
        parseConfigJson(testing.allocator, "{" ++ base_text ++
            \\,"ple_ngram_quant":{"format":"L4G16M8-B128F-S4D4","lut":"halfbits-s4d4-abs"}}
        ),
    );

    // 5. Fail-closed: non-canonical `-w4` table name, mixing 2-bit with 3..6-bit in --down-bits, duplicate down_bits.
    try testing.expectError(
        error.InvalidHintV2Config,
        parseConfigJson(testing.allocator, "{" ++ base_text ++
            \\,"hint4l_quant":{"expert_format":"hint4v2-g16-m8"}
            \\,"hint_v2":{"experts":{"bits":4,"table":"halfbits-w4-s384-o192-ns16-nd16-b13-d18-abs"}}}
        ),
    );
    try testing.expectError(
        error.InvalidExpertFormat,
        parseConfigJson(testing.allocator, "{" ++ base_text ++
            \\,"hint4l_quant":{"expert_format":"hint2+down4v2-g16-m8"}}
        ),
    );
    try testing.expectError(
        error.InvalidHintV2Config,
        parseConfigJson(testing.allocator, "{" ++ base_text ++
            \\,"hint4l_quant":{"expert_format":"hint4v2-g16-m8"}
            \\,"hint_v2":{"experts":{"bits":4,"table":"halfbits-s384-o192-ns16-nd16-b13-d18-abs",
            \\"down_proj":{"bits":4,"table":"halfbits-s384-o192-ns16-nd16-b13-d18-abs"}}}}
        ),
    );

    // 6. Width byte-accounting invariants (`hint-v2.md` table).
    try testing.expectEqual(@as(u32, 88), HintV2Width.hint2.bytesPerBlock());
    try testing.expectEqual(@as(u32, 116), HintV2Width.hint3.bytesPerBlock());
    try testing.expectEqual(@as(u32, 148), HintV2Width.hint4.bytesPerBlock());
    try testing.expectEqual(@as(u32, 180), HintV2Width.hint5.bytesPerBlock());
    try testing.expectEqual(@as(u32, 212), HintV2Width.hint6.bytesPerBlock());
    try testing.expectEqual(@as(u32, 260), HintV2Width.hint8.bytesPerBlock());
}
