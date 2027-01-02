// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX Native DFlash2 Block-Parallel Speculative Drafter for `quicksilver-ai/qwen4`.
//!
//! Step 1 exact port matching `plugins/plugins/qwen4_hint8/src/dflash2.zig`:
//!   - 5 sliding-window GQA layers (`H=2048, Hq=16, Hkv=2, D=128, inter=6144, window=2048`,
//!     `block_size=8`, `mask_token_id=248077`, `rms_norm_eps=1e-6`, `rope_theta=1e7`)
//!   - Optional load-time Q4-G64 quantization of the heavy projection weights (`fc`, `qkv_proj`,
//!     `kv_proj`, `o_proj`, `gate_up_proj`, `mlp_down`) while keeping `dyn_conv.kernel_projection`
//!     and `candidate_selector.hidden_projection` in BF16 (matching `MLX_SERVE_QWEN4_DFLASH2_BITS=4`)
//!   - All GPU math runs through `turbonax_dflash2` (`DynConv` fixed-L bundles, `KvNormRope`,
//!     `QkvNormRope`, `AttnPart` + `AttnMerge`, `Swiglu`), `linear_dispatch.encodeLinear`,
//!     and `forward_dataflow.encodeQ2LmHeadGreedyArgmax` directly into `draft_ids_gpu[1..W]` inside
//!     an open `qs.Encoder` — ZERO host readbacks between draft and verify (single Metal CB!)
//!   - Strictly READ-ONLY during `draftStep` / `verifyStep`; only the single-owner
//!     `commitSpeculativeRound` appends accepted context rows into `DFlash2SlotState`'s KV ring.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const turbonax_dflash2 = @import("turbonax_dflash2");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const qwen4_model = @import("qwen4_model");

const config = @import("../config.zig");
const config_refusal = @import("config_refusal.zig");
const route = @import("../route.zig");
const memory_plan = @import("../memory_plan.zig");
const ckpt = @import("checkpoint_loader.zig");
const mw = @import("metal_weights.zig");
const pack_fs = @import("pack_fs.zig");
const model_weights = @import("model_weights.zig");
const fc_dispatch = @import("fc_dispatch.zig");
const linear_dispatch = @import("linear_dispatch.zig");
const spec_tree = @import("spec_tree.zig");
const spec_decode = @import("spec_decode.zig");
const step_kernels = @import("step_kernels.zig");
const step_forms = @import("step_forms.zig");
const drafter_mtp = @import("drafter_mtp.zig");
const forward_dataflow = @import("../routes/forward_dataflow.zig");

pub const MAX_TARGET_LAYERS: usize = spec_decode.MAX_DFLASH2_TAPS;
pub const MAX_BLOCK_SIZE: u32 = spec_decode.MAX_VERIFY_TOKENS;
pub const DEFAULT_TARGET_LAYERS = [_]u32{ 19, 23, 27, 31, 35 };

pub const ScratchCursor = drafter_mtp.ScratchCursor;

pub const DFlash2Error = model_weights.LoadModelError || ckpt.LoadIndexError || forward_dataflow.DataflowError || turbonax_dflash2.Error || config_refusal.Error || error{
    InvalidDFlash2Codebook,
    DFlash2DirNotFound,
    DFlash2ConfigNotFound,
    DFlash2WeightsNotFound,
    /// The drafter folder or its `config.json` exists but cannot be read.
    DFlash2ReadFailed,
    InvalidDFlash2RingState,
    UnsupportedDFlash2Geometry,
};

/// Configured load-time Q4-G64 quantization for DFlash2 heavy projections (`MLX_SERVE_QWEN4_DFLASH2_BITS=4|16`).
/// Defaults to `true` (`4`-bit Q4-G64, matching `qwen4_hint4l.env` `MLX_SERVE_QWEN4_DFLASH2_BITS=4`).
pub fn configuredQ4() bool {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_BITS") orelse return true;
    const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.mem.eql(u8, val, "16") or std.mem.eql(u8, val, "0")) return false;
    return true;
}

/// Configured max draft tokens per DFlash2 round (`MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT`, clamped `1..MAX_DRAFT_TOKENS`).
pub fn configuredMaxDraft(default_drafts: u32) u32 {
    const def_clamped = @max(@as(u32, 1), @min(default_drafts, spec_decode.MAX_DRAFT_TOKENS));
    const raw = std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT") orelse return def_clamped;
    const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const parsed = std.fmt.parseInt(u32, val, 10) catch return def_clamped;
    if (parsed == 0) return def_clamped;
    return @max(@as(u32, 1), @min(parsed, spec_decode.MAX_DRAFT_TOKENS));
}

pub const SelectorConfig = struct {
    budget: spec_tree.TreeBudget = .{},
    calib: spec_tree.EdgeCalibration = .{},
};

fn parseEnvBool(name: [*:0]const u8, default_val: bool) bool {
    const raw = std.c.getenv(name) orelse return default_val;
    const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (val.len == 0) return default_val;
    if (std.mem.eql(u8, val, "1") or std.ascii.eqlIgnoreCase(val, "true")) return true;
    if (std.mem.eql(u8, val, "0") or std.ascii.eqlIgnoreCase(val, "false")) return false;
    return default_val;
}

fn parseEnvU32Clamped(name: [*:0]const u8, default_val: u32, min_val: u32, max_val: u32) u32 {
    const def = std.math.clamp(default_val, min_val, max_val);
    const raw = std.c.getenv(name) orelse return def;
    const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const parsed = std.fmt.parseInt(u32, val, 10) catch return def;
    return std.math.clamp(parsed, min_val, max_val);
}

fn parseEnvF32Clamped(name: [*:0]const u8, default_val: f32, min_val: f32, max_val: f32) f32 {
    const def = std.math.clamp(default_val, min_val, max_val);
    const raw = std.c.getenv(name) orelse return def;
    const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const parsed = std.fmt.parseFloat(f32, val) catch return def;
    if (!std.math.isFinite(parsed)) return def;
    return std.math.clamp(parsed, min_val, max_val);
}

/// How many requests may draft while they decode together: `GROUP_DRAFT_MAX_REQUESTS`, or another number from the
/// environment, up to the most requests of a step of `group_rows` rows. With 1, groups do not draft.
pub fn configuredGroupDrafts(group_rows: u32) u32 {
    const Policy = step_kernels.BatchGroupPolicy;
    return parseEnvU32Clamped("MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS", Policy.GROUP_DRAFT_MAX_REQUESTS, 1, @min(group_rows, Policy.MAX_STEP_REQUESTS));
}

/// Parses DFlash2 candidate-selector & best-first EV tree configuration from `MLX_SERVE_QWEN4_DFLASH2_*`
/// environment variables (100% compatible with `qwen4_hint4l.env`).
pub fn configuredSelector() SelectorConfig {
    return .{
        .budget = .{
            .max_nodes = @intCast(parseEnvU32Clamped("MLX_SERVE_QWEN4_DFLASH2_TREE_W", 8, 2, MAX_BLOCK_SIZE)),
            .max_children = @intCast(parseEnvU32Clamped("MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH", 3, 1, MAX_BLOCK_SIZE)),
            .min_nodes = @intCast(parseEnvU32Clamped("MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W", 3, 2, MAX_BLOCK_SIZE)),
            .step_cost_ms = parseEnvF32Clamped("MLX_SERVE_QWEN4_DFLASH2_EV_STEP_MS", 1.40, 0.0, 40.0),
            .base_cost_ms = parseEnvF32Clamped("MLX_SERVE_QWEN4_DFLASH2_EV_BASE_MS", 7.5, 1.0, 40.0),
        },
        .calib = .{
            .slope = parseEnvF32Clamped("MLX_SERVE_QWEN4_DFLASH2_CALIB_SLOPE", 1.0, 0.1, 2.0),
            .decay = parseEnvF32Clamped("MLX_SERVE_QWEN4_DFLASH2_CALIB_DECAY", 1.0, 0.1, 1.2),
            .true_mass = parseEnvBool("MLX_SERVE_QWEN4_DFLASH2_TRUE_MASS", false),
        },
    };
}

/// Returns true iff `w` carries `candidate_selector` weights.
pub fn useSelectorTree(w: *const DFlash2Weights) bool {
    return w.selector != null;
}

pub const DFlash2Config = struct {
    hidden_size: u32 = 2048,
    vocab_size: u32 = 248320,
    num_hidden_layers: u32 = 5,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 2,
    head_dim: u32 = 128,
    intermediate_size: u32 = 6144,
    sliding_window: u32 = 2048,
    block_size: u32 = 8,
    mask_token_id: u32 = 248077,
    target_layer_ids: [MAX_TARGET_LAYERS]u32 = blk: {
        var arr: [MAX_TARGET_LAYERS]u32 = @splat(0);
        for (DEFAULT_TARGET_LAYERS, 0..) |lid, idx| arr[idx] = lid;
        break :blk arr;
    },
    num_target_layers: usize = DEFAULT_TARGET_LAYERS.len,
    /// The keys that are in `dflash_config` and not at the root of `config.json`, for a refusal.
    in_dflash_config: std.EnumSet(ContractKey) = .empty,
    conv_kernel_size: u32 = 2,
    conv_group_size: u32 = 16,
    selector_rank: u32 = 256,
    selector_top_k: u32 = 16,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    rope_traditional: bool = false,
    has_no_rope_layers: bool = false,
    is_causal: bool = true,
    output_multiplier: f32 = 1.0,
    logit_softcap: f32 = 0.0,

    pub fn targetLayers(self: *const DFlash2Config) []const u32 {
        return self.target_layer_ids[0..self.num_target_layers];
    }

    /// The most context rows that wait for one append: the prompt rows up to the first draft, whatever the chunk.
    pub fn maxWaitingRows(self: *const DFlash2Config) u32 {
        return self.sliding_window;
    }

    pub fn draftCount(self: *const DFlash2Config) u32 {
        return @min(self.block_size -| 1, spec_decode.MAX_DRAFT_TOKENS);
    }

    /// Where `key` is in the file.
    pub fn placeOf(self: *const DFlash2Config, key: []const u8) config_refusal.Place {
        const nested = if (std.meta.stringToEnum(ContractKey, key)) |k| self.in_dflash_config.contains(k) else false;
        return .{ .file = "config.json", .sections = .{ if (nested) "dflash_config" else "", "", "" }, .key = key };
    }

    pub fn validateTrunkLayers(self: *const DFlash2Config, trunk_layers: u32, layer_shift: i32, refusal: *model_weights.Refusal) error{ConfigRefused}!void {
        const least = @max(0, -@as(i64, layer_shift));
        const end = @as(i64, trunk_layers) - layer_shift;
        for (self.targetLayers(), 0..) |tid, i| {
            if (tid >= least and tid < end) continue;
            var place = self.placeOf("target_layer_ids");
            place.index = i;
            return config_refusal.refuse(refusal, place, .{ .int = tid }, "from {d} to {d} for a model of {d} layers", .{ least, end - 1, trunk_layers });
        }
    }

    /// The drafter works on tokens of the trunk, so it must know all of them. The mask token is a row of the
    /// trunk's embedding table, and the kernels take it as an i32.
    pub fn validateVocab(self: *const DFlash2Config, trunk_vocab: u32, refusal: *model_weights.Refusal) error{ConfigRefused}!void {
        if (self.vocab_size < trunk_vocab)
            return config_refusal.refuse(refusal, self.placeOf("vocab_size"), .{ .int = self.vocab_size }, "at least {d}, the vocabulary of the model", .{trunk_vocab});
        const last = @min(trunk_vocab -| 1, std.math.maxInt(i32));
        if (self.mask_token_id > last)
            return config_refusal.refuse(refusal, self.placeOf("mask_token_id"), .{ .int = self.mask_token_id }, "from 0 to {d}, a token of the model", .{last});
    }

    pub fn toTapSpec(
        self: *const DFlash2Config,
        mode: spec_decode.DFlash2TapMode,
        layer_shift: i32,
        max_rows: u32,
        out_taps: []const qs.Tensor,
    ) spec_decode.DFlash2TapSpec {
        var spec: spec_decode.DFlash2TapSpec = .{
            .num_taps = self.num_target_layers,
            .layer_shift = layer_shift,
            .mode = mode,
            .max_rows = max_rows,
            .out_taps = out_taps,
        };
        for (self.targetLayers(), 0..) |tid, i| spec.target_layer_ids[i] = tid;
        return spec;
    }

    /// Converts this model-level config into `quickdraft.DFlash2Config` for `QuickDraftSession`.
    pub fn toQuickDraftConfig(self: *const DFlash2Config, max_tree_nodes: u16) spec_decode.quickdraft.DFlash2Config {
        return .{
            .block_size = @intCast(@min(self.block_size, MAX_BLOCK_SIZE)),
            .mask_token_id = @intCast(self.mask_token_id),
            .sliding_window = self.sliding_window,
            .is_causal = self.is_causal,
            .anchor_row_drafts = false,
            .selector_top_k = @intCast(@max(@as(u32, 1), @min(self.selector_top_k, 64))),
            .max_tree_nodes = @max(@as(u16, 2), @min(max_tree_nodes, @as(u16, @intCast(MAX_BLOCK_SIZE)))),
        };
    }

    pub fn parseFromJson(allocator: Allocator, json_bytes: []const u8, refusal: *model_weights.Refusal) config_refusal.Error!DFlash2Config {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const root = try config_refusal.parseFile(arena.allocator(), "config.json", json_bytes, refusal);
        const contract: Contract = .{
            .root = root,
            .draft = if (root.obj.get("dflash_config")) |v| try root.within("dflash_config", v) else null,
        };

        var cfg: DFlash2Config = .{};
        for (std.enums.values(ContractKey)) |key| cfg.in_dflash_config.setPresent(key, contract.at(@tagName(key)).sections[0].len > 0);
        inline for (.{ "hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size", "sliding_window" }) |key| {
            if (try root.number(u32, key)) |v| @field(cfg, key) = v;
        }
        if (try root.number(f32, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
        var theta_in = root;
        if (try root.number(f32, "rope_theta")) |v| cfg.rope_theta = v;
        if (root.obj.get("rope_parameters")) |rope| if (rope == .object) {
            const r = try root.within("rope_parameters", rope);
            if (try r.number(f32, "rope_theta")) |v| {
                cfg.rope_theta = v;
                theta_in = r;
            }
        };
        if (try root.boolean("rope_is_neox_style")) |v| cfg.rope_traditional = !v;
        if (try root.boolean("is_causal")) |v| cfg.is_causal = v;
        const no_rope_in = contract.at("no_rope_layers");
        if (no_rope_in.get("no_rope_layers")) |v| {
            if (v != .null) {
                if (v != .array)
                    return no_rope_in.refuseKey("no_rope_layers", .{ .json = v }, "a list of layers", .{});
                for (v.array.items, 0..) |item, i| {
                    if (item != .integer or item.integer < 0)
                        return no_rope_in.refuseEntry("no_rope_layers", i, .{ .json = item }, "the number of a layer, from 0", .{});
                }
                cfg.has_no_rope_layers = v.array.items.len > 0;
            }
        }

        inline for (.{ "block_size", "mask_token_id", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k" }) |key| {
            if (try contract.at(key).number(u32, key)) |v| @field(cfg, key) = v;
        }
        if (try contract.at("output_multiplier").number(f32, "output_multiplier")) |v| cfg.output_multiplier = v;
        if (try contract.at("final_logit_softcapping").number(f32, "final_logit_softcapping")) |v| cfg.logit_softcap = v;
        const layers_in = contract.at("target_layer_ids");
        if (layers_in.get("target_layer_ids")) |ids| {
            if (ids != .array or ids.array.items.len == 0 or ids.array.items.len > MAX_TARGET_LAYERS)
                return layers_in.refuseKey("target_layer_ids", .{ .json = ids }, "a list of 1 to {d} layers", .{MAX_TARGET_LAYERS});
            cfg.num_target_layers = ids.array.items.len;
            for (ids.array.items, 0..) |item, i| {
                cfg.target_layer_ids[i] = (if (item == .integer) std.math.cast(u32, item.integer) else null) orelse
                    return layers_in.refuseEntry("target_layer_ids", i, .{ .json = item }, "the number of a layer, from 0", .{});
            }
        }

        // The upper limits are far above every published drafter, and low enough that products of two sizes stay in range.
        const max = std.math.maxInt(u32);
        for ([_]struct { Reader, []const u8, u32, u32, u32 }{
            .{ root, "hidden_size", cfg.hidden_size, 1, max },
            .{ root, "num_hidden_layers", cfg.num_hidden_layers, 1, 128 },
            .{ root, "num_attention_heads", cfg.num_attention_heads, 1, max },
            .{ root, "num_key_value_heads", cfg.num_key_value_heads, 1, max },
            .{ root, "head_dim", cfg.head_dim, 1, max },
            .{ root, "sliding_window", cfg.sliding_window, 1, 1 << 20 },
            .{ contract.at("block_size"), "block_size", cfg.block_size, 2, 1024 },
            .{ contract.at("selector_rank"), "selector_rank", cfg.selector_rank, 0, 1 << 16 },
            .{ contract.at("conv_kernel_size"), "conv_kernel_size", cfg.conv_kernel_size, 0, 64 },
        }) |c| {
            const in, const key, const value, const least, const most = c;
            if (value < least or value > most) return in.refuseKey(key, .{ .int = value }, "from {d} to {d}", .{ least, most });
        }
        for ([_]struct { Reader, []const u8, f32 }{
            .{ root, "rms_norm_eps", cfg.rms_norm_eps },
            .{ theta_in, "rope_theta", cfg.rope_theta },
            .{ contract.at("output_multiplier"), "output_multiplier", cfg.output_multiplier },
        }) |c| {
            const in, const key, const value = c;
            if (value <= 0.0) return in.refuseKey(key, .{ .float32 = value }, "above 0", .{});
        }
        if (cfg.logit_softcap < 0.0) return contract.at("final_logit_softcapping").refuseKey("final_logit_softcapping", .{ .float32 = cfg.logit_softcap }, "0 or more", .{});
        return cfg;
    }
};

const Reader = config_refusal.Reader(*model_weights.Refusal);

/// The keys that `dflash_config` may have in place of the root.
const ContractKey = enum { block_size, mask_token_id, conv_kernel_size, conv_group_size, selector_rank, selector_top_k, output_multiplier, final_logit_softcapping, target_layer_ids, no_rope_layers };

/// The values of the draft method. `dflash_config` counts before the root of the file.
const Contract = struct {
    draft: ?Reader,
    root: Reader,

    /// The object that has `key`.
    fn at(self: Contract, key: []const u8) Reader {
        if (self.draft) |d| if (d.get(key) != null) return d;
        return self.root;
    }
};

pub const DynConvWeights = struct {
    base_kernel: qs.Tensor, // [2, ksize, hidden] bf16
    kernel_projection: model_weights.LinearTensor, // [2 * ksize * groups, hidden] bf16
};

pub const CandidateSelectorWeights = struct {
    hidden_projection: model_weights.LinearTensor, // [rank, hidden] bf16
    predecessor_codebook: qs.Tensor, // [vocab, rank] bf16
    successor_codebook: qs.Tensor, // [vocab, rank] bf16
};

pub const DFlash2LayerWeights = struct {
    input_layernorm: qs.Tensor,
    post_attention_layernorm: qs.Tensor,
    qkv_proj: model_weights.LinearTensor,
    kv_proj: model_weights.LinearTensor,
    o_proj: model_weights.LinearTensor,
    q_norm: qs.Tensor,
    k_norm: qs.Tensor,
    attention_conv: ?DynConvWeights = null,
    gate_up_proj: model_weights.LinearTensor,
    mlp_down: model_weights.LinearTensor,
    mlp_conv: ?DynConvWeights = null,
};

pub const DFlash2Weights = struct {
    allocator: Allocator,
    config: DFlash2Config,
    arena: ?qs.Arena = null,
    quantized_q4: bool = false,
    fc: model_weights.LinearTensor,
    hidden_norm: qs.Tensor,
    norm: qs.Tensor,
    layers: []DFlash2LayerWeights,
    selector: ?CandidateSelectorWeights = null,
    loaded_tensors: u32 = 0,
    resident_bytes: u64 = 0,

    pub fn deinit(self: *DFlash2Weights) void {
        if (self.layers.len > 0) self.allocator.free(self.layers);
        self.layers = &.{};
        if (self.arena) |*a| {
            a.deinit();
            self.arena = null;
        }
    }
};

fn loadBf16Tensor(
    sink: *model_weights.WeightSink,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
    count_out: *u32,
    bytes_out: *u64,
) DFlash2Error!qs.Tensor {
    var t = try sink.loadTensor(idx, name);
    if (t.dtype != .bfloat16 and t.dtype != .float16) return sink.refuseStored(idx, &.{name}, error.UnsupportedSafetensorsDType);
    if (!sink.isPlan()) model_weights.coerceF16ToBf16InPlace(&t) else t.dtype = .bfloat16;
    count_out.* += 1;
    bytes_out.* += t.nbytes();
    return t;
}

fn loadBf16TensorEither(
    sink: *model_weights.WeightSink,
    idx: *const ckpt.CheckpointIndex,
    primary: []const u8,
    fallback: []const u8,
    count_out: *u32,
    bytes_out: *u64,
) DFlash2Error!qs.Tensor {
    const key = if (idx.get(primary) != null) primary else fallback;
    return loadBf16Tensor(sink, idx, key, count_out, bytes_out);
}

/// `joinLinearPair` of the matrices `bases`, which must have one format.
fn joinStored(
    sink: *model_weights.WeightSink,
    idx: *const ckpt.CheckpointIndex,
    bases: []const []const u8,
    first: model_weights.LinearTensor,
    second: model_weights.LinearTensor,
    bytes_out: *u64,
) DFlash2Error!model_weights.LinearTensor {
    return try model_weights.joinLinearPair(sink, first, second, bytes_out) orelse
        sink.refuseStored(idx, bases, error.InvalidDimensions);
}

/// Finds the names under which `idx` holds a dynamic convolution of a layer. Packs use one of two
/// spellings for each tensor. The names point into `bufs`.
fn dynConvNames(idx: *const ckpt.CheckpointIndex, bufs: *[2][256]u8, layer_idx: usize, conv_name: []const u8) DFlash2Error!struct {
    base_kernel: []const u8,
    /// Ends in `.weight`.
    kernel_projection: []const u8,
} {
    const pick = struct {
        fn run(ix: *const ckpt.CheckpointIndex, buf: *[256]u8, li: usize, conv: []const u8, names: [2][]const u8) DFlash2Error![]const u8 {
            const first = std.fmt.bufPrint(buf, "layers.{d}.{s}.{s}", .{ li, conv, names[0] }) catch return error.MissingRequiredWeight;
            if (ix.get(first) != null) return first;
            return std.fmt.bufPrint(buf, "layers.{d}.{s}.{s}", .{ li, conv, names[1] }) catch return error.MissingRequiredWeight;
        }
    }.run;
    return .{
        .base_kernel = try pick(idx, &bufs[0], layer_idx, conv_name, .{ "base_kernel", "weight" }),
        .kernel_projection = try pick(idx, &bufs[1], layer_idx, conv_name, .{ "kernel_projection.weight", "gate_proj.weight" }),
    };
}

fn loadDynConv(
    sink: *model_weights.WeightSink,
    idx: *const ckpt.CheckpointIndex,
    layer_idx: usize,
    conv_name: []const u8,
    active_route: route.ActiveRoute,
    count_out: *u32,
    bytes_out: *u64,
) DFlash2Error!DynConvWeights {
    var bufs: [2][256]u8 = undefined;
    const names = try dynConvNames(idx, &bufs, layer_idx, conv_name);
    const base = try loadBf16Tensor(sink, idx, names.base_kernel, count_out, bytes_out);
    const proj_base = names.kernel_projection[0 .. names.kernel_projection.len - ".weight".len];
    const proj = try model_weights.loadLinearTensor(sink, idx, proj_base, active_route, count_out, bytes_out);
    return .{ .base_kernel = base, .kernel_projection = proj };
}

/// Single-owner sizing + loading path for DFlash2 weights (`.plan` computes exact arena bytes
/// with zero disk I/O; `.load` streams weights into `qs.Arena` with zero drift).
/// When `quantize_to_q4` is true, heavy BF16 projections (`fc`, `qkv_proj`, `kv_proj`, `o_proj`,
/// `gate_up_proj`, `mlp_down`) are quantized on the fly into `q4_g64` via `loadLinearTensorOptQ4`
/// (matching `plugins/qwen4_hint8/src/dflash2.zig` `MLX_SERVE_QWEN4_DFLASH2_BITS=4`).
pub fn loadWeightsWithSink(
    allocator: Allocator,
    sink: *model_weights.WeightSink,
    idx: *const ckpt.CheckpointIndex,
    cfg: DFlash2Config,
    active_route: route.ActiveRoute,
    pending_q4: ?model_weights.PendingMtpQ4Sink,
) DFlash2Error!DFlash2Weights {
    var loaded_tensors: u32 = 0;
    var resident_bytes: u64 = 0;

    const fc = try model_weights.loadLinearTensorOptQ4(sink, idx, "fc", active_route, pending_q4, &loaded_tensors, &resident_bytes);
    const hidden_norm = try loadBf16Tensor(sink, idx, "hidden_norm.weight", &loaded_tensors, &resident_bytes);
    const final_norm = try loadBf16Tensor(sink, idx, "norm.weight", &loaded_tensors, &resident_bytes);

    const layers = try allocator.alloc(DFlash2LayerWeights, cfg.num_hidden_layers);
    errdefer allocator.free(layers);

    var kb1: [256]u8 = undefined;
    var kb2: [256]u8 = undefined;
    var kb3: [256]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const in_ln = try loadBf16Tensor(
            sink,
            idx,
            std.fmt.bufPrint(&kb1, "layers.{d}.input_layernorm.weight", .{li}) catch return error.MissingRequiredWeight,
            &loaded_tensors,
            &resident_bytes,
        );
        const post_ln = try loadBf16Tensor(
            sink,
            idx,
            std.fmt.bufPrint(&kb1, "layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.MissingRequiredWeight,
            &loaded_tensors,
            &resident_bytes,
        );

        const q_base = std.fmt.bufPrint(&kb1, "layers.{d}.self_attn.q_proj", .{li}) catch return error.MissingRequiredWeight;
        const k_base = std.fmt.bufPrint(&kb2, "layers.{d}.self_attn.k_proj", .{li}) catch return error.MissingRequiredWeight;
        const v_base = std.fmt.bufPrint(&kb3, "layers.{d}.self_attn.v_proj", .{li}) catch return error.MissingRequiredWeight;

        const kv_proj: model_weights.LinearTensor = if (pending_q4) |pq|
            if (try model_weights.tryLoadJoinedBf16OptQ4Group(2, sink, idx, .{ k_base, v_base }, null, null, pq, &loaded_tensors, &resident_bytes)) |grp|
                grp.joined
            else blk_kv: {
                const k_lin = try model_weights.loadLinearTensor(sink, idx, k_base, active_route, &loaded_tensors, &resident_bytes);
                const v_lin = try model_weights.loadLinearTensor(sink, idx, v_base, active_route, &loaded_tensors, &resident_bytes);
                break :blk_kv try joinStored(sink, idx, &.{ k_base, v_base }, k_lin, v_lin, &resident_bytes);
            }
        else if (try model_weights.tryLoadJoinedLinearGroup(2, sink, idx, .{ k_base, v_base }, null, .{}, &loaded_tensors, &resident_bytes)) |grp|
            grp.joined
        else blk_kv2: {
            const k_lin = try model_weights.loadLinearTensor(sink, idx, k_base, active_route, &loaded_tensors, &resident_bytes);
            const v_lin = try model_weights.loadLinearTensor(sink, idx, v_base, active_route, &loaded_tensors, &resident_bytes);
            break :blk_kv2 try joinStored(sink, idx, &.{ k_base, v_base }, k_lin, v_lin, &resident_bytes);
        };

        const qkv_proj: model_weights.LinearTensor = if (pending_q4) |pq|
            if (try model_weights.tryLoadJoinedBf16OptQ4Group(3, sink, idx, .{ q_base, k_base, v_base }, null, null, pq, &loaded_tensors, &resident_bytes)) |grp|
                grp.joined
            else blk_qkv: {
                const q_lin = try model_weights.loadLinearTensor(sink, idx, q_base, active_route, &loaded_tensors, &resident_bytes);
                break :blk_qkv try joinStored(sink, idx, &.{ q_base, k_base, v_base }, q_lin, kv_proj, &resident_bytes);
            }
        else if (try model_weights.tryLoadJoinedLinearGroup(3, sink, idx, .{ q_base, k_base, v_base }, null, .{}, &loaded_tensors, &resident_bytes)) |grp|
            grp.joined
        else blk_qkv2: {
            const q_lin = try model_weights.loadLinearTensor(sink, idx, q_base, active_route, &loaded_tensors, &resident_bytes);
            break :blk_qkv2 try joinStored(sink, idx, &.{ q_base, k_base, v_base }, q_lin, kv_proj, &resident_bytes);
        };

        const o_proj = try model_weights.loadLinearTensorOptQ4(
            sink,
            idx,
            std.fmt.bufPrint(&kb1, "layers.{d}.self_attn.o_proj", .{li}) catch return error.MissingRequiredWeight,
            active_route,
            pending_q4,
            &loaded_tensors,
            &resident_bytes,
        );
        const q_norm = try loadBf16Tensor(
            sink,
            idx,
            std.fmt.bufPrint(&kb1, "layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.MissingRequiredWeight,
            &loaded_tensors,
            &resident_bytes,
        );
        const k_norm = try loadBf16Tensor(
            sink,
            idx,
            std.fmt.bufPrint(&kb1, "layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.MissingRequiredWeight,
            &loaded_tensors,
            &resident_bytes,
        );

        const gate_base = std.fmt.bufPrint(&kb1, "layers.{d}.mlp.gate_proj", .{li}) catch return error.MissingRequiredWeight;
        const up_base = std.fmt.bufPrint(&kb2, "layers.{d}.mlp.up_proj", .{li}) catch return error.MissingRequiredWeight;
        const gate_up_proj: model_weights.LinearTensor = if (pending_q4) |pq|
            if (try model_weights.tryLoadJoinedBf16OptQ4Group(2, sink, idx, .{ gate_base, up_base }, null, null, pq, &loaded_tensors, &resident_bytes)) |grp|
                grp.joined
            else blk_gu: {
                const gate_lin = try model_weights.loadLinearTensor(sink, idx, gate_base, active_route, &loaded_tensors, &resident_bytes);
                const up_lin = try model_weights.loadLinearTensor(sink, idx, up_base, active_route, &loaded_tensors, &resident_bytes);
                break :blk_gu try joinStored(sink, idx, &.{ gate_base, up_base }, gate_lin, up_lin, &resident_bytes);
            }
        else if (try model_weights.tryLoadJoinedLinearGroup(2, sink, idx, .{ gate_base, up_base }, null, .{}, &loaded_tensors, &resident_bytes)) |grp|
            grp.joined
        else blk_gu2: {
            const gate_lin = try model_weights.loadLinearTensor(sink, idx, gate_base, active_route, &loaded_tensors, &resident_bytes);
            const up_lin = try model_weights.loadLinearTensor(sink, idx, up_base, active_route, &loaded_tensors, &resident_bytes);
            break :blk_gu2 try joinStored(sink, idx, &.{ gate_base, up_base }, gate_lin, up_lin, &resident_bytes);
        };

        const mlp_down = try model_weights.loadLinearTensorOptQ4(
            sink,
            idx,
            std.fmt.bufPrint(&kb1, "layers.{d}.mlp.down_proj", .{li}) catch return error.MissingRequiredWeight,
            active_route,
            pending_q4,
            &loaded_tensors,
            &resident_bytes,
        );

        const attn_conv: ?DynConvWeights = if (cfg.conv_kernel_size > 0)
            try loadDynConv(sink, idx, li, "attention_conv", active_route, &loaded_tensors, &resident_bytes)
        else
            null;
        const mlp_conv: ?DynConvWeights = if (cfg.conv_kernel_size > 0)
            try loadDynConv(sink, idx, li, "mlp_conv", active_route, &loaded_tensors, &resident_bytes)
        else
            null;

        layers[li] = .{
            .input_layernorm = in_ln,
            .post_attention_layernorm = post_ln,
            .qkv_proj = qkv_proj,
            .kv_proj = kv_proj,
            .o_proj = o_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .attention_conv = attn_conv,
            .gate_up_proj = gate_up_proj,
            .mlp_down = mlp_down,
            .mlp_conv = mlp_conv,
        };
    }

    const hp = try model_weights.loadLinearTensor(sink, idx, "candidate_selector.hidden_projection", active_route, &loaded_tensors, &resident_bytes);
    const pred = try loadBf16TensorEither(
        sink,
        idx,
        "candidate_selector.predecessor_codebook",
        "candidate_selector.predecessor_codebook.weight",
        &loaded_tensors,
        &resident_bytes,
    );
    const succ = try loadBf16TensorEither(
        sink,
        idx,
        "candidate_selector.successor_codebook",
        "candidate_selector.successor_codebook.weight",
        &loaded_tensors,
        &resident_bytes,
    );
    if (pred.ndim != 2 or succ.ndim != 2 or
        pred.shape[1] != @as(i32, @intCast(cfg.selector_rank)) or
        succ.shape[1] != @as(i32, @intCast(cfg.selector_rank)))
    {
        return sink.refuseStored(idx, &.{ "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook" }, error.InvalidDFlash2Codebook);
    }
    for ([_]struct { []const u8, qs.Tensor }{ .{ "predecessor", pred }, .{ "successor", succ } }) |codebook| {
        if (codebook[1].shape[0] >= cfg.vocab_size) continue;
        sink.setRefusalFmt("dflash2 candidate_selector.{s}_codebook has {d} rows, but vocab_size is {d}", .{ codebook[0], codebook[1].shape[0], cfg.vocab_size });
        return error.InvalidDFlash2Codebook;
    }
    const selector: ?CandidateSelectorWeights = .{
        .hidden_projection = hp,
        .predecessor_codebook = pred,
        .successor_codebook = succ,
    };

    return .{
        .allocator = allocator,
        .config = cfg,
        .quantized_q4 = fc == .q4_g64,
        .fc = fc,
        .hidden_norm = hidden_norm,
        .norm = final_norm,
        .layers = layers,
        .selector = selector,
        .loaded_tensors = loaded_tensors,
        .resident_bytes = resident_bytes,
    };
}

/// Required Q4 job queue capacity for `cfg` (`1` for `fc` + `9` per layer: `qkv_proj`, `kv_proj`,
/// `o_proj`, `gate_up_proj`, `mlp_down`, plus headroom for any future layer projections).
pub fn q4JobCapacity(cfg: DFlash2Config) usize {
    return 1 + 9 * @as(usize, @max(cfg.num_hidden_layers, 1));
}

pub const DFlash2OpenPlan = struct {
    config: DFlash2Config,
    exact_bytes: u64,
    arena_bytes: u64,
    q4_job_count: u32,
    has_selector: bool,
    all_q4: bool,
    scratch_forms: ScratchForms,
};

fn hasServedSizes(cfg: *const DFlash2Config) bool {
    const g = turbonax_dflash2.graphs;
    return cfg.hidden_size == g.SUPPORTED_HIDDEN and cfg.num_attention_heads == g.SUPPORTED_HQ and
        cfg.num_key_value_heads == g.SUPPORTED_HKV and cfg.head_dim == g.SUPPORTED_HEAD_DIM and
        cfg.intermediate_size == g.SUPPORTED_INTER and cfg.is_causal;
}

/// Validates DFlash2 geometry against the served `turbonax_dflash2` kernels before any target
/// weight bytes are read (P12).
pub fn validateGeometry(cfg: DFlash2Config, refusal_out: ?*model_weights.Refusal) DFlash2Error!void {
    if (!hasServedSizes(&cfg)) {
        const g = turbonax_dflash2.graphs;
        model_weights.Refusal.setOpt(
            refusal_out,
            "dflash2 unsupported geometry: hidden={d} hq={d} hkv={d} hd={d} inter={d} causal={} (expected {d}/{d}/{d}/{d}/{d}/true)",
            .{ cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.intermediate_size, cfg.is_causal, g.SUPPORTED_HIDDEN, g.SUPPORTED_HQ, g.SUPPORTED_HKV, g.SUPPORTED_HEAD_DIM, g.SUPPORTED_INTER },
        );
        return error.UnsupportedDFlash2Geometry;
    }
    if (cfg.selector_rank != turbonax_dflash2.graphs.SUPPORTED_SELECTOR_RANK) {
        model_weights.Refusal.setOpt(
            refusal_out,
            "dflash2 drafter requires candidate_selector with selector_rank={d} (got selector_rank={d})",
            .{ turbonax_dflash2.graphs.SUPPORTED_SELECTOR_RANK, cfg.selector_rank },
        );
        return error.UnsupportedDFlash2Geometry;
    }
    // Kernel size 0 means that the drafter has no convolutions.
    if (cfg.conv_kernel_size != 0 and
        (cfg.conv_kernel_size != turbonax_dflash2.graphs.SUPPORTED_CONV_KS or cfg.conv_group_size != turbonax_dflash2.graphs.SUPPORTED_CONV_GS))
    {
        model_weights.Refusal.setOpt(
            refusal_out,
            "dflash2 unsupported convolution: conv_kernel_size={d} conv_group_size={d} (expected {d}/{d})",
            .{ cfg.conv_kernel_size, cfg.conv_group_size, turbonax_dflash2.graphs.SUPPORTED_CONV_KS, turbonax_dflash2.graphs.SUPPORTED_CONV_GS },
        );
        return error.UnsupportedDFlash2Geometry;
    }
    // Settings that change the drafts and that no kernel applies.
    const unserved: ?[]const u8 = if (cfg.rope_traditional)
        "rope_is_neox_style=false (expected true)"
    else if (cfg.has_no_rope_layers)
        "no_rope_layers (expected empty)"
    else if (cfg.output_multiplier != 1.0)
        "output_multiplier (expected 1)"
    else if (cfg.logit_softcap != 0.0)
        "final_logit_softcapping (expected none)"
    else if (cfg.selector_top_k < 1 or cfg.selector_top_k > MAX_SELECTOR_TOP_K)
        std.fmt.comptimePrint("selector_top_k (expected 1 to {d})", .{MAX_SELECTOR_TOP_K})
    else
        null;
    if (unserved) |what| {
        model_weights.Refusal.setOpt(refusal_out, "dflash2 unsupported setting: {s}", .{what});
        return error.UnsupportedDFlash2Geometry;
    }
}

/// For tests: `cfg` itself, whose defaults are the served sizes. Stops if open would refuse it.
pub fn withServedSizes(cfg: DFlash2Config) DFlash2Config {
    var refusal: model_weights.Refusal = .{};
    validateGeometry(cfg, &refusal) catch std.debug.panic("a drafter config that open refuses: {s}", .{refusal.slice()});
    return cfg;
}

/// The candidates per draft position that the draft and verify buffers have room for.
const MAX_SELECTOR_TOP_K: u32 = 16;

/// Refuses `name` if its header shape is not `dims`. An absent tensor is left to the loader, which
/// knows the alternative names. The columns of an affine weight are packed, so only its rows count.
fn requireShape(idx: *const ckpt.CheckpointIndex, name: []const u8, dims: []const u64, refusal_out: ?*model_weights.Refusal) DFlash2Error!void {
    const entry = (idx.get(name) orelse return).entry;
    const got = entry.shape[0..entry.ndim];
    if (std.mem.eql(u64, got, dims)) return;
    if (dims.len == 2 and got.len == 2 and got[0] == dims[0] and std.mem.endsWith(u8, name, ".weight")) {
        var buf: [256]u8 = undefined;
        const biases = std.fmt.bufPrint(&buf, "{s}.biases", .{name[0 .. name.len - ".weight".len]}) catch return error.MissingRequiredWeight;
        if (idx.get(biases) != null) return;
    }
    model_weights.Refusal.setOpt(refusal_out, "dflash2 tensor '{s}' has shape {any}, but config.json needs {any}", .{ name, got, dims });
    return error.UnsupportedDFlash2Geometry;
}

/// Compares the tensor headers with `cfg`, because the kernels take their sizes from `cfg`.
fn validateTensorShapes(idx: *const ckpt.CheckpointIndex, cfg: DFlash2Config, refusal_out: ?*model_weights.Refusal) DFlash2Error!void {
    const h: u64 = cfg.hidden_size;
    const hd: u64 = cfg.head_dim;
    const q = cfg.num_attention_heads * hd;
    const kv = cfg.num_key_value_heads * hd;
    const inter: u64 = cfg.intermediate_size;

    try requireShape(idx, "fc.weight", &.{ h, h * cfg.num_target_layers }, refusal_out);
    try requireShape(idx, "hidden_norm.weight", &.{h}, refusal_out);
    try requireShape(idx, "norm.weight", &.{h}, refusal_out);
    for (0..cfg.num_hidden_layers) |li| {
        const tensors = [_]struct { []const u8, []const u64 }{
            .{ "input_layernorm.weight", &.{h} },
            .{ "post_attention_layernorm.weight", &.{h} },
            .{ "self_attn.q_proj.weight", &.{ q, h } },
            .{ "self_attn.k_proj.weight", &.{ kv, h } },
            .{ "self_attn.v_proj.weight", &.{ kv, h } },
            .{ "self_attn.o_proj.weight", &.{ h, q } },
            .{ "self_attn.q_norm.weight", &.{hd} },
            .{ "self_attn.k_norm.weight", &.{hd} },
            .{ "mlp.gate_proj.weight", &.{ inter, h } },
            .{ "mlp.up_proj.weight", &.{ inter, h } },
            .{ "mlp.down_proj.weight", &.{ h, inter } },
        };
        var buf: [128]u8 = undefined;
        for (tensors) |t| {
            const name = std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ li, t[0] }) catch return error.MissingRequiredWeight;
            try requireShape(idx, name, t[1], refusal_out);
        }
        if (cfg.conv_kernel_size == 0) continue;
        const groups: u64 = if (cfg.conv_group_size > 0) h / cfg.conv_group_size else 0;
        for ([_][]const u8{ "attention_conv", "mlp_conv" }) |conv| {
            var bufs: [2][256]u8 = undefined;
            const names = try dynConvNames(idx, &bufs, li, conv);
            try requireShape(idx, names.base_kernel, &.{ 2, cfg.conv_kernel_size, h }, refusal_out);
            try requireShape(idx, names.kernel_projection, &.{ 2 * @as(u64, cfg.conv_kernel_size) * groups, h }, refusal_out);
        }
    }
    try requireShape(idx, "candidate_selector.hidden_projection.weight", &.{ cfg.selector_rank, h }, refusal_out);

    // The loader reads only what `cfg` names. Without a layer or its convolutions, the drafts are bad.
    var it = idx.tensors.keyIterator();
    while (it.next()) |kp| {
        const layers = "layers.";
        if (!std.mem.startsWith(u8, kp.*, layers)) continue;
        const rest = kp.*[layers.len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
        const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch continue;
        const conv = std.mem.startsWith(u8, rest[dot..], ".attention_conv.") or std.mem.startsWith(u8, rest[dot..], ".mlp_conv.");
        if (layer < cfg.num_hidden_layers and !(conv and cfg.conv_kernel_size == 0)) continue;
        model_weights.Refusal.setOpt(refusal_out, "dflash2 tensor '{s}' does not fit config.json (num_hidden_layers={d}, conv_kernel_size={d})", .{ kp.*, cfg.num_hidden_layers, cfg.conv_kernel_size });
        return error.UnsupportedDFlash2Geometry;
    }
}

pub fn openDrafterPack(allocator: Allocator, dir_path: []const u8, refusal_out: ?*model_weights.Refusal) DFlash2Error!pack_fs.ModelPack {
    return pack_fs.ModelPack.open(allocator, dir_path) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        model_weights.Refusal.setOpt(refusal_out, "drafter folder '{s}': {s}", .{ dir_path, @errorName(err) });
        return if (err == error.NotFound) error.DFlash2DirNotFound else error.DFlash2ReadFailed;
    };
}

pub fn readDrafterConfig(allocator: Allocator, pack: *const pack_fs.ModelPack, refusal_out: ?*model_weights.Refusal) DFlash2Error!DFlash2Config {
    const bytes_opt = pack.readOptional(allocator, "config.json", 1 << 20) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        model_weights.Refusal.setOpt(refusal_out, "drafter config '{s}/config.json': {s}", .{ pack.path, @errorName(err) });
        return error.DFlash2ReadFailed;
    };
    const bytes = bytes_opt orelse {
        model_weights.Refusal.setOpt(refusal_out, "drafter folder '{s}' has no config.json", .{pack.path});
        return error.DFlash2ConfigNotFound;
    };
    defer allocator.free(bytes);
    var unused: model_weights.Refusal = .{};
    return DFlash2Config.parseFromJson(allocator, bytes, refusal_out orelse &unused);
}

/// Takes `pack`, also if it fails.
pub fn indexDrafterPack(allocator: Allocator, pack: pack_fs.ModelPack, refusal_out: ?*model_weights.Refusal) DFlash2Error!ckpt.CheckpointIndex {
    return ckpt.indexCheckpointPack(allocator, pack, refusal_out) catch |err| switch (err) {
        error.NoSafetensorsFound => error.DFlash2WeightsNotFound,
        else => |e| e,
    };
}

/// A plan and the index it was made from. The load reads the weights through the same index.
pub const PlannedDrafter = struct {
    index: ckpt.CheckpointIndex,
    plan: DFlash2OpenPlan,
};

/// Validates config, geometry, trunk layer ids, and every required DFlash2 SafeTensors header,
/// returning the exact GPU arena size with zero weight reads (P02, P09, P12). The caller owns the index.
pub fn planFromDir(
    allocator: Allocator,
    dir_path: []const u8,
    active_route: route.ActiveRoute,
    quantize_to_q4: bool,
    trunk_layers: u32,
    trunk_vocab: u32,
    layer_shift: i32,
    refusal_out: ?*model_weights.Refusal,
) DFlash2Error!PlannedDrafter {
    var pack = try openDrafterPack(allocator, dir_path, refusal_out);
    const cfg = blk: {
        errdefer pack.deinit();
        const parsed = try readDrafterConfig(allocator, &pack, refusal_out);
        var unused: model_weights.Refusal = .{};
        try parsed.validateTrunkLayers(trunk_layers, layer_shift, refusal_out orelse &unused);
        try parsed.validateVocab(trunk_vocab, refusal_out orelse &unused);
        try validateGeometry(parsed, refusal_out);
        break :blk parsed;
    };

    var idx = try indexDrafterPack(allocator, pack, refusal_out);
    errdefer idx.deinit();
    const plan = try planWeightsMeta(allocator, &idx, cfg, active_route, quantize_to_q4, refusal_out);
    return .{ .index = idx, .plan = plan };
}

pub fn planWeightsMeta(
    allocator: Allocator,
    idx: *const ckpt.CheckpointIndex,
    cfg: DFlash2Config,
    active_route: route.ActiveRoute,
    quantize_to_q4: bool,
    refusal_out: ?*model_weights.Refusal,
) DFlash2Error!DFlash2OpenPlan {
    try validateGeometry(cfg, refusal_out);
    try validateTensorShapes(idx, cfg, refusal_out);
    const q4_buf = try allocator.alloc(model_weights.PendingMtpQ4Job, q4JobCapacity(cfg));
    defer allocator.free(q4_buf);
    var q4_len: u32 = 0;
    const pq: ?model_weights.PendingMtpQ4Sink = if (quantize_to_q4) .{ .jobs = q4_buf, .len = &q4_len } else null;
    var sink = model_weights.WeightSink.forPlan(refusal_out);
    var planned = try loadWeightsWithSink(allocator, &sink, idx, cfg, active_route, pq);
    defer planned.deinit();
    var all_q4 = planned.fc == .q4_g64;
    for (planned.layers) |lw| {
        if (lw.qkv_proj != .q4_g64 or lw.kv_proj != .q4_g64 or lw.o_proj != .q4_g64 or
            lw.gate_up_proj != .q4_g64 or lw.mlp_down != .q4_g64)
        {
            all_q4 = false;
        }
    }
    const exact_bytes = sink.planOffset();
    // Not in whole pages: the arena and the memory plan both round it.
    const arena_bytes: u64 = @max(exact_bytes, 64 * 1024);
    return .{
        .config = cfg,
        .exact_bytes = exact_bytes,
        .arena_bytes = arena_bytes,
        .q4_job_count = q4_len,
        .has_selector = planned.selector != null,
        .all_q4 = all_q4,
        .scratch_forms = .of(&planned),
    };
}

/// Exact `qs.Arena` byte requirement for DFlash2 weights (computed via `.plan`, zero disk I/O).
pub fn planWeightsArenaBytes(
    allocator: Allocator,
    idx: *const ckpt.CheckpointIndex,
    cfg: DFlash2Config,
    active_route: route.ActiveRoute,
    quantize_to_q4: bool,
) DFlash2Error!u64 {
    const meta = try planWeightsMeta(allocator, idx, cfg, active_route, quantize_to_q4, null);
    return meta.exact_bytes;
}

/// Which weights need the HINT8 rotation and quantization buffers. All else about the scratch follows from the config.
pub const ScratchForms = struct {
    fc_hint8: bool,
    kv_hint8: bool,
    qkv_hint8: bool,
    down_hint8: bool,
    selector_hint8: bool,

    pub const all_hint8: ScratchForms = .{ .fc_hint8 = true, .kv_hint8 = true, .qkv_hint8 = true, .down_hint8 = true, .selector_hint8 = true };

    pub fn of(w: *const DFlash2Weights) ScratchForms {
        return .{
            .fc_hint8 = forward_dataflow.isHintTrunkLinear(w.fc),
            .kv_hint8 = w.layers.len > 0 and forward_dataflow.isHintTrunkLinear(w.layers[0].kv_proj),
            .qkv_hint8 = w.layers.len > 0 and forward_dataflow.isHintTrunkLinear(w.layers[0].qkv_proj),
            .down_hint8 = w.layers.len > 0 and forward_dataflow.isHintTrunkLinear(w.layers[0].mlp_down),
            .selector_hint8 = if (w.selector) |s| forward_dataflow.isHintTrunkLinear(s.hidden_projection) else false,
        };
    }
};

fn allocLinearScratch(sc: *ScratchCursor, is_hint8: bool, m: i32, k: i32) qs.Error!linear_dispatch.LinearScratch {
    if (!is_hint8) return .{};
    return .{
        .rot_bf16 = try sc.allocTensor(&.{ m, k }, .bfloat16),
        .quant_i8 = try sc.allocTensor(&.{ m, k }, .int8),
        .quant_s = try sc.allocTensor(&.{ @divExact(k, 256), m }, .float32),
    };
}

/// The most layers whose K and V rows `encodeAppendContext` makes at the same time.
const MAX_PARALLEL_LAYERS = 16;

const AppendScratch = struct {
    cat: qs.Tensor,
    fc_out: qs.Tensor,
    ctx_hid: qs.Tensor,
    fc_lin: linear_dispatch.LinearScratch,
    kv_lin: linear_dispatch.LinearScratch,
    /// One for each layer if they fit, else one for all.
    kv_raw: [MAX_PARALLEL_LAYERS]qs.Tensor,
    parallel: bool,
};

/// The buffers of `encodeAppendContext` for `m` rows, for the encoder and for the plan.
fn allocAppendScratch(sc: *ScratchCursor, cfg: *const DFlash2Config, forms: ScratchForms, m: i32) qs.Error!AppendScratch {
    const h: i32 = @intCast(cfg.hidden_size);
    const cat_cols: i32 = @as(i32, @intCast(cfg.num_target_layers)) * h;
    const kv_dim: i32 = @intCast(2 * cfg.num_key_value_heads * cfg.head_dim);
    var s: AppendScratch = undefined;
    s.cat = try sc.allocTensor(&.{ m, cat_cols }, .bfloat16);
    s.fc_out = try sc.allocTensor(&.{ m, h }, .bfloat16);
    s.ctx_hid = try sc.allocTensor(&.{ m, h }, .bfloat16);
    s.fc_lin = try allocLinearScratch(sc, forms.fc_hint8, m, cat_cols);
    s.kv_lin = try allocLinearScratch(sc, forms.kv_hint8, m, h);
    const n_layers: usize = cfg.num_hidden_layers;
    const per_layer_bytes: usize =
        std.mem.alignForward(usize, @as(usize, @intCast(m)) * @as(usize, @intCast(kv_dim)) * 2, 256) + 1024;
    s.parallel = n_layers > 1 and n_layers <= MAX_PARALLEL_LAYERS and
        (if (sc.arena) |ar| ar.capacity() -| sc.offset else std.math.maxInt(usize)) >= per_layer_bytes * n_layers;
    for (0..if (s.parallel) n_layers else 1) |li| s.kv_raw[li] = try sc.allocTensor(&.{ m, kv_dim }, .bfloat16);
    return s;
}

/// Scratch bytes of `encodeAppendContext` for `max_rows` (solo `N = 1`, unchanged).
pub fn maxAppendScratchBytes(cfg: DFlash2Config, forms: ScratchForms, max_rows: u32) u64 {
    const rows = @min(max_rows, cfg.maxWaitingRows());
    if (rows == 0) return 0;
    var sc = ScratchCursor.initPlan();
    _ = allocAppendScratch(&sc, &cfg, forms, @intCast(rows)) catch unreachable;
    return std.mem.alignForward(u64, sc.high_water, 4096);
}

/// Maximum total kept rows per pooled `encodeKvNormRopeRingPoolWithPso` call (`4 KiB` stack table).
pub const MAX_RING_POOL_META_ROWS: u32 = 256;

/// Scratch bytes of `encodeAppendContextBatch` for `max_rows` (adds `<= 4 KiB` `row_meta` for `turbonax #400`).
pub fn maxAppendBatchScratchBytes(cfg: DFlash2Config, forms: ScratchForms, max_rows: u32) u64 {
    const rows = @min(max_rows, cfg.maxWaitingRows());
    if (rows == 0) return 0;
    var sc = ScratchCursor.initPlan();
    _ = allocAppendScratch(&sc, &cfg, forms, @intCast(rows)) catch unreachable;
    _ = sc.allocTensor(&.{ @intCast(@min(rows, MAX_RING_POOL_META_ROWS)), 4 }, .uint32) catch unreachable;
    return std.mem.alignForward(u64, sc.high_water, 4096);
}

const HiddenScratch = struct {
    x_cur: qs.Tensor,
    x_nxt: qs.Tensor,
    conv_y0: qs.Tensor,
    dyn_flat: ?qs.Tensor,
    qkv_buf: qs.Tensor,
    q_heads: qs.Tensor,
    kb: qs.Tensor,
    vb: qs.Tensor,
    attn_out: qs.Tensor,
    attn_part: qs.Tensor,
    attn_ml: qs.Tensor,
    o_out: qs.Tensor,
    gu_buf: qs.Tensor,
    act_buf: qs.Tensor,
    lin_h: linear_dispatch.LinearScratch,
    lin_i: linear_dispatch.LinearScratch,
};

/// The buffers of `encodeDraftHidden`, for the encoder and for the plan.
fn allocHiddenScratch(sc: *ScratchCursor, cfg: *const DFlash2Config, forms: ScratchForms, q_len: u32, splits: u32) qs.Error!HiddenScratch {
    const h: i32 = @intCast(cfg.hidden_size);
    const hq: i32 = @intCast(cfg.num_attention_heads);
    const hkv: i32 = @intCast(cfg.num_key_value_heads);
    const d: i32 = @intCast(cfg.head_dim);
    const inter: i32 = @intCast(cfg.intermediate_size);
    const m: i32 = @intCast(q_len);
    const conv_groups: u32 = if (cfg.conv_group_size > 0) cfg.hidden_size / cfg.conv_group_size else 0;
    const dyn_cols: i32 = @intCast(2 * cfg.conv_kernel_size * conv_groups); // 64
    const n_splits: i32 = @intCast(splits);
    var s: HiddenScratch = undefined;
    s.x_cur = try sc.allocTensor(&.{ m, h }, .bfloat16);
    s.x_nxt = try sc.allocTensor(&.{ m, h }, .bfloat16);
    s.conv_y0 = try sc.allocTensor(&.{ m, h }, .bfloat16);
    s.dyn_flat = if (dyn_cols > 0) try sc.allocTensor(&.{ m, dyn_cols }, .bfloat16) else null;
    s.qkv_buf = try sc.allocTensor(&.{ m, (hq + 2 * hkv) * d }, .bfloat16);
    s.q_heads = try sc.allocTensor(&.{ hq, m, d }, .bfloat16);
    s.kb = try sc.allocTensor(&.{ hkv, m, d }, .bfloat16);
    s.vb = try sc.allocTensor(&.{ hkv, m, d }, .bfloat16);
    s.attn_out = try sc.allocTensor(&.{ m, h }, .bfloat16);
    s.attn_part = try sc.allocTensor(&.{ n_splits, m * hq, d }, .float32);
    s.attn_ml = try sc.allocTensor(&.{ n_splits, m * hq, 2 }, .float32);
    s.o_out = try sc.allocTensor(&.{ m, h }, .bfloat16);
    s.gu_buf = try sc.allocTensor(&.{ m, 2 * inter }, .bfloat16);
    s.act_buf = try sc.allocTensor(&.{ m, inter }, .bfloat16);
    s.lin_h = try allocLinearScratch(sc, forms.qkv_hint8, m, h);
    s.lin_i = try allocLinearScratch(sc, forms.down_hint8, m, inter);
    return s;
}

fn q2ThreadgroupCount(vocab: u32) i32 {
    return @intCast(step_kernels.Q2LmHeadPolicy.maxPass1Tgs(vocab));
}

/// The buffers of the Q2 LM head for `n` rows. oQ4e needs no maxima and sums; the selector takes no `top_lps`.
fn allocQ2Scratch(sc: *ScratchCursor, n: i32, h: i32, vocab: u32, with_sums: bool, with_top_lps: bool) qs.Error!forward_dataflow.Q2LmHeadScratch {
    const tgs = q2ThreadgroupCount(vocab);
    return .{
        .x_rot_f16 = try sc.allocTensor(&.{ n, h }, .float16),
        .out_v = try sc.allocTensor(&.{ n, tgs, 4 }, .float32),
        .out_i = try sc.allocTensor(&.{ n, tgs, 4 }, .int32),
        .out_max = if (with_sums) try sc.allocTensor(&.{ n, tgs }, .float32) else null,
        .out_sum = if (with_sums) try sc.allocTensor(&.{ n, tgs }, .float32) else null,
        .top_lps = if (with_top_lps) try sc.allocTensor(&.{n}, .float32) else null,
        .part_val = try sc.allocTensor(&.{ n, 64 }, .float32),
        .part_idx = try sc.allocTensor(&.{ n, 64 }, .int32),
    };
}

const FullHeadScratch = struct {
    lm_bf16: qs.Tensor,
    lm_f32: qs.Tensor,
    lin: linear_dispatch.LinearScratch,
    part_val: qs.Tensor,
    part_idx: qs.Tensor,
};

/// The buffers of the full LM head, for a trunk without a Q2 head.
fn allocFullHeadScratch(sc: *ScratchCursor, n: i32, h: i32, vocab: u32, is_hint8: bool) qs.Error!FullHeadScratch {
    return .{
        .lm_bf16 = try sc.allocTensor(&.{ n, @intCast(vocab) }, .bfloat16),
        .lm_f32 = try sc.allocTensor(&.{ n, @intCast(vocab) }, .float32),
        .lin = try allocLinearScratch(sc, is_hint8, n, h),
        .part_val = try sc.allocTensor(&.{ n, 64 }, .float32),
        .part_idx = try sc.allocTensor(&.{ n, 64 }, .int32),
    };
}

const SelectorScratch = struct {
    hp: qs.Tensor,
    unary: qs.Tensor,
    hp_lin: linear_dispatch.LinearScratch,
    q2: forward_dataflow.Q2LmHeadScratch,
};

/// The buffers of `encodeDraftSelectorHead`.
fn allocSelectorScratch(sc: *ScratchCursor, cfg: *const DFlash2Config, forms: ScratchForms, n: i32, vocab: u32) qs.Error!SelectorScratch {
    const h: i32 = @intCast(cfg.hidden_size);
    return .{
        .hp = try sc.allocTensor(&.{ n, @intCast(cfg.selector_rank) }, .bfloat16),
        .unary = try sc.allocTensor(&.{ n, @intCast(selectorTopK(cfg)) }, .float32),
        .hp_lin = try allocLinearScratch(sc, forms.selector_hint8, n, h),
        .q2 = try allocQ2Scratch(sc, n, h, vocab, true, false),
    };
}

fn selectorTopK(cfg: *const DFlash2Config) u32 {
    return @min(@max(cfg.selector_top_k, 1), MAX_SELECTOR_TOP_K);
}

/// Scratch bytes of one draft of up to `MAX_BLOCK_SIZE` rows, with any context length and any head of the trunk.
pub fn maxDraftScratchBytes(cfg: DFlash2Config, forms: ScratchForms, vocab: u32) u64 {
    const h: i32 = @intCast(cfg.hidden_size);
    var splits: u32 = @max(2, defaultAttnSplitWant());
    for (2..cfg.sliding_window + MAX_BLOCK_SIZE + 1) |keys| {
        const sp = turbonax_dflash2.planAttnSplits(@intCast(keys), 0) catch continue;
        splits = @max(splits, sp.splits);
    }
    var peak: usize = 0;
    for (2..MAX_BLOCK_SIZE + 1) |q_len| {
        const n: i32 = @intCast(q_len - 1);
        var sc = ScratchCursor.initPlan();
        _ = sc.allocTensor(&.{ @intCast(q_len), h }, .bfloat16) catch unreachable; // `normed_out`
        const base = sc.save();
        _ = allocHiddenScratch(&sc, &cfg, forms, @intCast(q_len), splits) catch unreachable;
        sc.rewind(base);
        _ = allocQ2Scratch(&sc, n, h, vocab, true, true) catch unreachable;
        sc.rewind(base);
        _ = allocFullHeadScratch(&sc, n, h, vocab, true) catch unreachable;
        sc.rewind(base);
        _ = allocSelectorScratch(&sc, &cfg, forms, n, vocab) catch unreachable;
        peak = @max(peak, sc.high_water);
    }
    // The flag that a caller may leave to the encoder.
    return std.mem.alignForward(u64, peak + 512, 4096);
}

/// Executes queued load-time BF16 -> Q4-G64 quantization jobs for DFlash2 weights on GPU.
fn executePendingQ4Jobs(
    ctx: *qs.Context,
    scratch: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    jobs: []const model_weights.PendingMtpQ4Job,
) DFlash2Error!void {
    if (jobs.len == 0) return;
    var shard_cache = try mw.ShardFileCache.init(idx.allocator, idx);
    defer shard_cache.deinit();

    for (jobs) |job| {
        const total_rows: usize = @intCast(job.rows);
        const k_u: usize = @intCast(job.k_dim);
        const row_bytes: usize = k_u * 2;
        if (job.byte_len != @as(u64, total_rows) * @as(u64, row_bytes)) {
            return error.ByteLengthMismatch;
        }
        const kp: i32 = @divExact(job.k_dim, 8);
        const kg: i32 = @divExact(job.k_dim, 64);
        const wq_row_b: usize = @as(usize, @intCast(kp)) * 4;
        const sb_row_b: usize = @as(usize, @intCast(kg)) * 2;

        const max_stage_bytes: usize = @max(scratch.capacity() / 2, row_bytes);
        const chunk_rows: usize = @min(total_rows, @max(max_stage_bytes / row_bytes, 1));

        var row_off: usize = 0;
        while (row_off < total_rows) {
            const this_rows = @min(chunk_rows, total_rows - row_off);
            const this_i32: i32 = @intCast(this_rows);
            try scratch.reset();
            const stage_bf16 = try scratch.allocTensor(&.{ this_i32, job.k_dim }, .bfloat16);
            const dst_bytes = stage_bf16.hostSlice(u8) orelse return error.HostSliceUnavailable;
            const read_len = this_rows * row_bytes;
            try shard_cache.readExactAt(job.shard_index, job.file_offset + @as(u64, row_off) * @as(u64, row_bytes), dst_bytes[0..read_len]);

            const wq_adv = try job.dst_w_q.advanceBytes(row_off * wq_row_b);
            var dst_wq_sl = try qs.Tensor.initContiguous(wq_adv.mtlBuf(), wq_adv.byteOffset(), wq_adv.hostPtr(), &.{ this_i32, kp }, .uint32);
            dst_wq_sl.owner = job.dst_w_q.owner;

            const sc_adv = try job.dst_scales.advanceBytes(row_off * sb_row_b);
            var dst_sc_sl = try qs.Tensor.initContiguous(sc_adv.mtlBuf(), sc_adv.byteOffset(), sc_adv.hostPtr(), &.{ this_i32, kg }, .bfloat16);
            dst_sc_sl.owner = job.dst_scales.owner;

            const bi_adv = try job.dst_biases.advanceBytes(row_off * sb_row_b);
            var dst_bi_sl = try qs.Tensor.initContiguous(bi_adv.mtlBuf(), bi_adv.byteOffset(), bi_adv.hostPtr(), &.{ this_i32, kg }, .bfloat16);
            dst_bi_sl.owner = job.dst_biases.owner;

            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginCompute();
            errdefer enc.end();
            _ = try qwen4_model.dispatch.encodeQuantBf16ToQ4G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = stage_bf16,
                .w_q = dst_wq_sl,
                .scales = dst_sc_sl,
                .biases = dst_bi_sl,
            });
            enc.end();
            _ = try cb.commitAndWait();
            try scratch.reset();
            row_off += this_rows;
        }
    }
    try shard_cache.finish();
}

/// Loads a DFlash2 drafter from the index and the pre-validated `DFlash2OpenPlan` of `planFromDir`
/// (single decider: does not re-parse `config.json` or re-plan the arena, and allocates `q4_jobs`
/// before creating the GPU arena so `arena` can never leak on OOM).
pub fn loadWithPlan(
    allocator: Allocator,
    ctx: *qs.Context,
    scratch: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    active_route: route.ActiveRoute,
    quantize_to_q4: bool,
    plan: DFlash2OpenPlan,
    refusal_out: ?*model_weights.Refusal,
) DFlash2Error!DFlash2Weights {
    const cfg = plan.config;

    // Allocate host job slice BEFORE creating the GPU arena so an allocator OOM cannot leak `arena` (B2).
    const q4_jobs = try allocator.alloc(model_weights.PendingMtpQ4Job, q4JobCapacity(cfg));
    defer allocator.free(q4_jobs);
    var q4_len: u32 = 0;
    const pq: ?model_weights.PendingMtpQ4Sink = if (quantize_to_q4) .{ .jobs = q4_jobs, .len = &q4_len } else null;

    const arena = try memory_plan.createArena(ctx, .drafter, plan.arena_bytes, refusal_out);

    const LoadCtx = struct {
        allocator: Allocator,
        idx: *const ckpt.CheckpointIndex,
        cfg: DFlash2Config,
        active_route: route.ActiveRoute,
        pq: ?model_weights.PendingMtpQ4Sink,

        fn run(self: @This(), a: *qs.Arena) !DFlash2Weights {
            var shard_cache = try mw.ShardFileCache.init(self.allocator, self.idx);
            defer shard_cache.deinit();
            var sink = model_weights.WeightSink.forLoadWithShards(a, &shard_cache, null);
            var loaded = try loadWeightsWithSink(self.allocator, &sink, self.idx, self.cfg, self.active_route, self.pq);
            errdefer loaded.deinit();
            try shard_cache.finish();
            return loaded;
        }
    };
    const PostCtx = struct {
        ctx: *qs.Context,
        scratch: *qs.Arena,
        idx: *const ckpt.CheckpointIndex,
        jobs: []const model_weights.PendingMtpQ4Job,
        len: *const u32,

        fn run(self: @This()) !void {
            if (self.len.* > 0) {
                try executePendingQ4Jobs(self.ctx, self.scratch, self.idx, self.jobs[0..self.len.*]);
            }
        }
    };
    return finalizeArenaLoad(
        qs.Arena,
        DFlash2Weights,
        arena,
        LoadCtx{
            .allocator = allocator,
            .idx = idx,
            .cfg = cfg,
            .active_route = active_route,
            .pq = pq,
        },
        PostCtx{
            .ctx = ctx,
            .scratch = scratch,
            .idx = idx,
            .jobs = q4_jobs,
            .len = &q4_len,
        },
    );
}

fn finalizeArenaLoad(
    comptime ArenaT: type,
    comptime OutT: type,
    arena_in: ArenaT,
    load_ctx: anytype,
    post_ctx: anytype,
) !OutT {
    var arena_opt: ?ArenaT = arena_in;
    errdefer if (arena_opt) |*a| a.deinit();

    var out: OutT = try load_ctx.run(&arena_opt.?);
    out.arena = arena_opt;
    arena_opt = null;
    errdefer out.deinit();

    try post_ctx.run();
    return out;
}

/// Per-slot sliding-window conditioning KV ring state owned by DFlash2.
/// Strictly READ-ONLY during `draftStep` / `verifyStep`; mutated ONLY by `commitSpeculativeRound`.
pub const DFlash2SlotState = struct {
    /// Per-layer context K ring (`[Hkv, ring_cap, D] bf16`) and V ring (`[Hkv, ring_cap, D] bf16`).
    k_rings: []qs.Tensor = &.{},
    v_rings: []qs.Tensor = &.{},
    /// Prefill trailing-window tap scratch (`[num_target_layers][sliding_window, hidden_size] bf16`).
    prefill_taps: []qs.Tensor = &.{},
    ring_cap: u32 = 0,
    sliding_window: u32 = 0,
    /// Circular ring head index (`0..ring_cap-1`), active live context length (`<= sliding_window`),
    /// and absolute sequence position of the oldest live token in the ring.
    head: u32 = 0,
    ctx_len: u32 = 0,
    base_pos: u32 = 0,
    /// Deferred prefill target-layer rows staged in `prefill_taps[0..pending_append_rows]`,
    /// flushed inside Round 0's first draft CB instead of blocking TTFT during prefill.
    pending_append_rows: u32 = 0,
    pending_append_first_pos: u32 = 0,

    pub fn deinitSlices(self: *DFlash2SlotState, allocator: Allocator) void {
        if (self.k_rings.len > 0) allocator.free(self.k_rings);
        if (self.v_rings.len > 0) allocator.free(self.v_rings);
        if (self.prefill_taps.len > 0) allocator.free(self.prefill_taps);
        self.k_rings = &.{};
        self.v_rings = &.{};
        self.prefill_taps = &.{};
    }

    pub fn reset(self: *DFlash2SlotState) void {
        self.head = 0;
        self.ctx_len = 0;
        self.base_pos = 0;
        self.pending_append_rows = 0;
        self.pending_append_first_pos = 0;
    }

    /// The rows that `prefill_taps` can hold: the window, and with prompt reuse some more.
    pub fn tapRows(self: *const DFlash2SlotState) u32 {
        return if (self.prefill_taps.len > 0) @intCast(self.prefill_taps[0].shape[0]) else 0;
    }

    /// Absolute sequence position of the next token to be appended (`base_pos + ctx_len`).
    pub fn absLen(self: *const DFlash2SlotState) u32 {
        return self.base_pos + self.ctx_len;
    }

    /// Absolute sequence position including any deferred prefill rows not yet flushed into rings.
    pub fn effectiveAbsLen(self: *const DFlash2SlotState) u32 {
        if (self.pending_append_rows > 0) {
            return self.pending_append_first_pos + self.pending_append_rows;
        }
        return self.absLen();
    }

    /// Whether the rings and the waiting rows hold every token that a draft at `kv_pos` can look at: the whole window,
    /// or the whole text if it is shorter. The end alone does not say it: rings that start again after a gap end at the
    /// right token too.
    pub fn completeAt(self: *const DFlash2SlotState, kv_pos: u32) bool {
        if (self.effectiveAbsLen() != kv_pos) return false;
        const waiting = self.pending_append_rows;
        const joins = waiting == 0 or self.pending_append_first_pos == self.absLen();
        const held = waiting + (if (joins) self.ctx_len else 0);
        return held >= @min(kv_pos, self.sliding_window);
    }

    pub const RingWritePlan = struct {
        write_start: u32,
        first_len: u32,
        wrap_len: u32,
        evicted: u32,
        next_head: u32,
        next_ctx_len: u32,
        next_base_pos: u32,
    };

    /// Computes exact circular write offsets and sliding-window eviction for appending `n_rows`
    /// committed context rows without mutating state until GPU encode succeeds.
    pub fn planAppend(self: *const DFlash2SlotState, n_rows: u32) DFlash2Error!RingWritePlan {
        if (self.ring_cap == 0 or self.sliding_window == 0 or self.ring_cap < self.sliding_window) {
            return error.InvalidDFlash2RingState;
        }
        if (n_rows == 0) {
            return .{
                .write_start = (self.head + self.ctx_len) % self.ring_cap,
                .first_len = 0,
                .wrap_len = 0,
                .evicted = 0,
                .next_head = self.head,
                .next_ctx_len = self.ctx_len,
                .next_base_pos = self.base_pos,
            };
        }
        const keep_in = @min(n_rows, self.sliding_window);
        const drop_in = n_rows - keep_in;
        const write_start = (self.head + self.ctx_len) % self.ring_cap;
        const space_to_end = self.ring_cap - write_start;
        const first_len = @min(keep_in, space_to_end);
        const wrap_len = keep_in - first_len;

        const total_after = self.ctx_len + keep_in;
        const evict_old: u32 = if (total_after > self.sliding_window) total_after - self.sliding_window else 0;
        const total_evicted = evict_old + drop_in;

        return .{
            .write_start = write_start,
            .first_len = first_len,
            .wrap_len = wrap_len,
            .evicted = total_evicted,
            .next_head = (self.head + evict_old) % self.ring_cap,
            .next_ctx_len = @min(total_after, self.sliding_window),
            .next_base_pos = self.base_pos + total_evicted,
        };
    }

    pub fn commitAppendPlan(self: *DFlash2SlotState, plan: RingWritePlan) void {
        self.head = plan.next_head;
        self.ctx_len = plan.next_ctx_len;
        self.base_pos = plan.next_base_pos;
    }
};

const viewAs = forward_dataflow.viewAs;

/// Host-staged tiny int32 buffers populated BEFORE opening a Metal CommandBuffer for
/// `encodeAppendContext` (`pos_arr[2]`) and `encodeDraftBlock` (`pos_arr[1]`, `meta[5]`).
pub const DFlash2HostStage = struct {
    /// `[2] i32 = { first_pos, b_len }` for `turbonax_dflash2.kv_norm_rope`.
    ctx_pos_arr: ?qs.Tensor = null,
    /// `[1] i32 = { anchor_pos }` for `turbonax_dflash2.qkv_norm_rope`.
    q_pos_arr: ?qs.Tensor = null,
    /// `[5] i32 = { ctx_start, eff_ctx_len, cap, kps, window }` for `turbonax_dflash2.attn_part*`.
    attn_meta: ?qs.Tensor = null,
};

/// How often rows went into rings, so that a test can see that a request without drafts does no work for them.
pub var appends_for_test: std.atomic.Value(u64) = .init(0);

/// Projects committed target-layer taps `taps[0..num_taps]` (each `[>= n_rows, H] bf16`) through
/// `w.fc` + `w.hidden_norm` + per-layer `kv_proj` + `turbonax_dflash2.kv_norm_rope_ring`, writing
/// the resulting K/V rows directly into `slot.k_rings` / `slot.v_rings` according to `DFlash2SlotState.planAppend`.
///
/// Caller MUST stage `host_pos_arr[0..2] = { first_pos + drop_in, keep_in }` BEFORE opening `enc`,
/// and call `slot.commitAppendPlan(plan)` only after the enclosing CommandBuffer succeeds.
///
/// **Barrier contract:** Whenever `plan.first_len + plan.wrap_len > 0`, `encodeAppendContext`
/// ends with `enc.memoryBarrierBuffers()` (in both parallel and serial branches), so callers
/// that immediately chain `encodeDraftSelector*` on the same encoder do not need a duplicate
/// barrier. When `plan.first_len + plan.wrap_len == 0`, no dispatches or barriers are emitted.
pub fn encodeAppendContext(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    host_pos_arr: qs.Tensor,
    w: *const DFlash2Weights,
    slot: *const DFlash2SlotState,
    taps: []const qs.Tensor,
    n_rows: u32,
) DFlash2Error!DFlash2SlotState.RingWritePlan {
    const cfg = &w.config;
    if (!hasServedSizes(cfg)) return error.UnsupportedDFlash2Geometry;
    if (taps.len != cfg.num_target_layers) return error.InvalidShape;
    const plan = try slot.planAppend(n_rows);
    const keep_in: u32 = plan.first_len + plan.wrap_len;
    if (keep_in == 0) return plan;
    if (comptime @import("builtin").is_test) _ = appends_for_test.fetchAdd(1, .monotonic);

    const drop_in: u32 = n_rows - keep_in;
    const h: i32 = @intCast(cfg.hidden_size);
    const h_u32: u32 = cfg.hidden_size;
    const n_taps: u32 = @intCast(cfg.num_target_layers);
    const m: i32 = @intCast(keep_in);

    const base_off = sc.offset;
    defer sc.rewind(base_off);
    const s = try allocAppendScratch(sc, cfg, .of(w), m);

    // 1. Concatenate trailing `keep_in` rows across all `num_target_layers` taps -> `[keep_in, n_taps * H] bf16`.
    const cat_buf = s.cat;
    const src_row_off_b: usize = @as(usize, drop_in) * @as(usize, h_u32) * 2;
    var src_taps: [MAX_TARGET_LAYERS]qs.Tensor = undefined;
    for (0..n_taps) |ti| {
        src_taps[ti] = try viewAs(try taps[ti].advanceBytes(src_row_off_b), &.{ m, h }, .bfloat16);
    }
    try qs_ops.ops.concatAxis(dev, pcache.raw, enc, src_taps[0..n_taps], cat_buf, 1);
    enc.memoryBarrierBuffers();

    // 2. fc ([keep_in, 10240] -> [keep_in, 2048]) + hidden_norm -> ctx_hid [keep_in, 2048]
    const fc_out = s.fc_out;
    const ctx_hid = s.ctx_hid;
    var fc_cache: linear_dispatch.ActCache = .{};
    try linear_dispatch.encodeLinear(dev, pcache, enc, cat_buf, w.fc, fc_out, &fc_cache, s.fc_lin);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, fc_out, w.hidden_norm, ctx_hid, cfg.rms_norm_eps, .mlx);
    enc.memoryBarrierBuffers();

    // 3. Per-layer kv_proj -> fused turbonax_dflash2.kv_norm_rope_ring (direct circular ring write).
    //    All `L` layers read the exact same `ctx_hid` and write disjoint rings `k_rings[li]` /
    //    `v_rings[li]`, so when scratch headroom allows (`L <= 16`) we execute all `L` layers
    //    horizontally in 2 concurrent waves (2 barriers total instead of `2 * L`, 0-ULP exact).
    const kv_lin_sc = s.kv_lin;
    const kv_rope_ring_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.kv_norm_rope_ring_bundle);

    var ctx_cache: linear_dispatch.ActCache = .{};

    const ring_spec: turbonax_dflash2.KvNormRopeRingSpec = .{
        .b_len = keep_in,
        .write_start = plan.write_start,
        .ring_cap = slot.ring_cap,
        .eps = cfg.rms_norm_eps,
        .rope_theta = cfg.rope_theta,
    };

    if (s.parallel) {
        const kv_raws = &s.kv_raw;
        // Wave 3a: all `L` `kv_proj` GEMMs concurrently (layer 0 populates `ctx_cache` for `.hint8`, reused by layers `1..L-1`).
        for (w.layers, 0..) |lw, li| {
            try linear_dispatch.encodeLinear(dev, pcache, enc, ctx_hid, lw.kv_proj, kv_raws[li], &ctx_cache, kv_lin_sc);
        }
        enc.memoryBarrierBuffers();

        // Wave 3b: all `L` fused `kv_norm_rope_ring` dispatches concurrently (direct circular ring write).
        for (w.layers, 0..) |lw, li| {
            try turbonax_dflash2.encodeKvNormRopeRingWithPso(
                enc,
                kv_rope_ring_pso,
                ring_spec,
                kv_raws[li],
                lw.k_norm,
                host_pos_arr,
                slot.k_rings[li],
                slot.v_rings[li],
            );
        }
        enc.memoryBarrierBuffers();
    } else {
        const kv_raw = s.kv_raw[0];

        for (w.layers, 0..) |lw, li| {
            try linear_dispatch.encodeLinear(dev, pcache, enc, ctx_hid, lw.kv_proj, kv_raw, &ctx_cache, kv_lin_sc);
            enc.memoryBarrierBuffers();

            try turbonax_dflash2.encodeKvNormRopeRingWithPso(
                enc,
                kv_rope_ring_pso,
                ring_spec,
                kv_raw,
                lw.k_norm,
                host_pos_arr,
                slot.k_rings[li],
                slot.v_rings[li],
            );
            enc.memoryBarrierBuffers();
        }
    }

    return plan;
}

/// Single-owner default split-K target (`want`) matching `turbonax_dflash2.planAttnSplits` (`splits_cfg = 0`).
pub fn defaultAttnSplitWant() u32 {
    return turbonax_dflash2.DEFAULT_ATTN_SPLIT_WANT;
}

/// Exact host mirror of `SpecVerifyGreedyCore`'s post-append `out_df2_q_pos` + `out_df2_attn_meta[5]`
/// calculation, used by unit tests to pin the GPU kernel formula to `planAppend` + `planDraftAttn`.
const DeviceDraftAttnMeta = struct {
    q_pos: i32,
    meta: [5]i32,
};

fn computeDeviceDraftAttnMeta(
    head: u32,
    ctx_len: u32,
    base_pos: u32,
    ring_cap: u32,
    sliding_window: u32,
    q_len: u32,
    k_commit: u32,
    attn_want: u32,
) DeviceDraftAttnMeta {
    const keep_in = @min(k_commit, sliding_window);
    const drop_in = k_commit - keep_in;
    const total_after = ctx_len + keep_in;
    const evict_old: u32 = if (total_after > sliding_window) total_after - sliding_window else 0;
    const next_head: u32 = (head + evict_old) % ring_cap;
    const next_ctx_len: u32 = @min(total_after, sliding_window);
    const next_base_pos: u32 = base_pos + evict_old + drop_in;
    const next_anchor: u32 = next_base_pos + next_ctx_len;

    const win_start: u32 = if (next_anchor >= sliding_window - 1) next_anchor - (sliding_window - 1) else 0;
    const skip: u32 = if (next_ctx_len > 0 and win_start > next_base_pos)
        @min(next_ctx_len, win_start - next_base_pos)
    else
        0;
    const eff_len: u32 = next_ctx_len - skip;
    const ctx_start: u32 = if (eff_len > 0) (next_head + skip) % ring_cap else 0;
    const total_keys: u32 = eff_len + q_len;
    const per_want: u32 = (total_keys + attn_want - 1) / attn_want;
    const kps: u32 = @max(@as(u32, 32), ((per_want + 15) / 16) * 16);
    return .{
        .q_pos = @intCast(next_anchor),
        .meta = .{
            @intCast(ctx_start),
            @intCast(eff_len),
            @intCast(ring_cap),
            @intCast(kps),
            @intCast(sliding_window),
        },
    };
}

/// Computes `meta[5]` and split-K count for `encodeDraftBlock` BEFORE opening the CommandBuffer.
pub const DraftAttnPlan = struct {
    meta: [5]i32,
    splits: u32,
    eff_ctx_len: u32,
};

pub fn planDraftAttn(
    slot: *const DFlash2SlotState,
    anchor_pos: u32,
    q_len: u32,
    sliding_window: u32,
) DFlash2Error!DraftAttnPlan {
    const win_start: u32 = anchor_pos -| (sliding_window - 1);
    const skip: u32 = if (slot.ctx_len > 0) @min(slot.ctx_len, win_start -| slot.base_pos) else 0;
    const eff_ctx: u32 = slot.ctx_len - skip;
    const has_ctx = eff_ctx > 0 and slot.k_rings.len > 0;
    const ctx_start: u32 = if (has_ctx) (slot.head + skip) % slot.ring_cap else 0;
    const eff_len: u32 = if (has_ctx) eff_ctx else 0;
    const total_keys: u32 = eff_len + q_len;
    const sp = try turbonax_dflash2.planAttnSplits(total_keys, 0);
    // Single-pass `dflash2_attn_part_sp` is retired; always route through general split-K
    // `dflash2_attn_part` + `dflash2_attn_merge` (`splits >= 2`).
    const splits: u32 = @max(@as(u32, 2), sp.splits);
    return .{
        .meta = .{
            @intCast(ctx_start),
            @intCast(eff_len),
            @intCast(@max(slot.ring_cap, 1)),
            @intCast(sp.kps),
            @intCast(sliding_window),
        },
        .splits = splits,
        .eff_ctx_len = eff_len,
    };
}

/// Shared 5-layer DFlash2 sliding-window GQA + DynConv + SwiGLU transformer + final RMSNorm.
/// Writes `[q_len, 2048] bf16` into caller-owned `normed_out`, emits a buffer barrier, rewinds all
/// internal layer scratch, and returns the `[q_len - 1, 2048] bf16` draft-row slice (`rows 1..q_len`).
pub fn encodeDraftHidden(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    host_q_pos: qs.Tensor,
    host_attn_meta: qs.Tensor,
    attn_plan: DraftAttnPlan,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    slot: *const DFlash2SlotState,
    draft_ids_gpu: qs.Tensor,
    q_len: u32,
    normed_out: qs.Tensor,
) DFlash2Error!qs.Tensor {
    return encodeDraftHiddenWithQ4Mode(
        dev,
        pcache,
        enc,
        sc,
        host_q_pos,
        host_attn_meta,
        attn_plan,
        weights,
        w,
        slot,
        draft_ids_gpu,
        q_len,
        normed_out,
        false,
    );
}

/// Same as `encodeDraftHidden`, with a test-only `force_q4_row_inv` flag: the parity test compares
/// `q4_row_inv` with `qs.ops.q4G64Gemm(..., .mlx)` for `q_len = 2..8`.
pub fn encodeDraftHiddenWithQ4Mode(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    host_q_pos: qs.Tensor,
    host_attn_meta: qs.Tensor,
    attn_plan: DraftAttnPlan,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    slot: *const DFlash2SlotState,
    draft_ids_gpu: qs.Tensor,
    q_len: u32,
    normed_out: qs.Tensor,
    force_q4_row_inv: bool,
) DFlash2Error!qs.Tensor {
    const cfg = &w.config;
    if (!hasServedSizes(cfg)) return error.UnsupportedDFlash2Geometry;
    if (q_len < 2 or q_len > MAX_BLOCK_SIZE) return error.InvalidShape;

    const h: i32 = @intCast(cfg.hidden_size);
    const m: i32 = @intCast(q_len);
    const n_draft_i32: i32 = @intCast(q_len - 1);

    const base_off = sc.offset;
    defer sc.rewind(base_off);
    const s = try allocHiddenScratch(sc, cfg, .of(w), q_len, attn_plan.splits);

    // 1. Embed `[anchor, mask x (q_len-1)]` via trunk `embed_tokens` -> `x_cur [q_len, 2048] bf16`.
    var x_cur = s.x_cur;
    var x_nxt = s.x_nxt;
    const normed = try viewAs(normed_out, &.{ m, h }, .bfloat16);
    const conv_y0 = s.conv_y0;
    const dyn_flat = s.dyn_flat;
    const qkv_buf = s.qkv_buf;
    const q_heads = s.q_heads;
    const kb = s.kb;
    const vb = s.vb;
    const attn_out = s.attn_out;
    const attn_part = s.attn_part;
    const attn_ml = s.attn_ml;
    const o_out = s.o_out;
    const gu_buf = s.gu_buf;
    const act_buf = s.act_buf;
    var lin_sc_h = s.lin_h;
    lin_sc_h.q4_force_row_inv = force_q4_row_inv;
    var lin_sc_i = s.lin_i;
    lin_sc_i.q4_force_row_inv = force_q4_row_inv;

    // Resolve all AOT-compiled `turbonax_dflash2` PSOs once before the 5-layer loop.
    const qkv_rope_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.qkv_norm_rope_bundle);
    const swiglu_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.swiglu_bundle);
    const attn_part_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.attn_part_bundle);
    const attn_merge_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.attn_merge_bundle);
    const conv_s0_pso = if (cfg.conv_kernel_size > 0)
        try pcache.raw.getOrCompileBundle(dev, try turbonax_dflash2.dynConvBundleFor(0, q_len))
    else
        null;
    const can_fuse_dynconv_rmsnorm = cfg.hidden_size <= 4096 and
        cfg.conv_kernel_size > 0 and
        cfg.conv_group_size > 0 and
        (cfg.hidden_size % cfg.conv_group_size) == 0;
    const conv_s1_pso = if (cfg.conv_kernel_size > 0 and !can_fuse_dynconv_rmsnorm)
        try pcache.raw.getOrCompileBundle(dev, try turbonax_dflash2.dynConvBundleFor(1, q_len))
    else
        null;

    try linear_dispatch.encodeEmbedTakeTile(dev, pcache.raw, enc, weights, try viewAs(draft_ids_gpu, &.{m}, .int32), try viewAs(x_cur, &.{ m, 1, h }, .bfloat16), 1, null);
    enc.memoryBarrierBuffers();

    // 2. Run 5 DFlash2 sliding-window GQA + DynConv + SwiGLU layers.
    // Prime `normed` with layer 0 `input_layernorm`; subsequent stage-1 DynConvs fuse
    // residual add + the next RMSNorm (`Dflash2DynConvRmsNormCore`, -10 dispatches / -10 barriers).
    if (w.layers.len > 0) {
        try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, w.layers[0].input_layernorm, normed, cfg.rms_norm_eps, .mlx);
        enc.memoryBarrierBuffers();
    } else {
        try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, w.norm, normed, cfg.rms_norm_eps, .mlx);
        enc.memoryBarrierBuffers();
    }
    for (w.layers, 0..) |lw, li| {
        // 2a. `normed` already holds `rmsNorm(x_cur, lw.input_layernorm)` + optional DynConv stage 0
        var attn_in = normed;
        if (lw.attention_conv) |ac| {
            var ac_cache: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(dev, pcache, enc, normed, ac.kernel_projection, dyn_flat.?, &ac_cache, lin_sc_h);
            enc.memoryBarrierBuffers();
            try turbonax_dflash2.encodeDynConvWithPso(
                enc,
                conv_s0_pso.?,
                .{ .l_len = q_len, .lb_len = q_len, .stage = 0 },
                normed,
                dyn_flat.?,
                ac.base_kernel,
                null,
                conv_y0,
            );
            enc.memoryBarrierBuffers();
            attn_in = conv_y0;
        }

        // 2b. QKV proj + QkvNormRope + Split-K / Single-Pass causal sliding-window GQA
        var qkv_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, attn_in, lw.qkv_proj, qkv_buf, &qkv_cache, lin_sc_h);
        enc.memoryBarrierBuffers();

        try turbonax_dflash2.encodeQkvNormRopeWithPso(
            enc,
            qkv_rope_pso,
            .{ .q_len = q_len, .eps = cfg.rms_norm_eps, .rope_theta = cfg.rope_theta },
            qkv_buf,
            lw.q_norm,
            lw.k_norm,
            host_q_pos,
            q_heads,
            kb,
            vb,
        );
        enc.memoryBarrierBuffers();

        const k_ctx = if (attn_plan.eff_ctx_len > 0) slot.k_rings[li] else kb;
        const v_ctx = if (attn_plan.eff_ctx_len > 0) slot.v_rings[li] else vb;
        const ctx_cap: u32 = if (attn_plan.eff_ctx_len > 0) slot.ring_cap else q_len;
        try turbonax_dflash2.encodeAttnPartWithPso(
            enc,
            attn_part_pso,
            .{ .q_len = q_len, .cap = ctx_cap, .splits = attn_plan.splits, .is_causal = true },
            q_heads,
            kb,
            vb,
            k_ctx,
            v_ctx,
            host_attn_meta,
            attn_part,
            attn_ml,
        );
        enc.memoryBarrierBuffers();
        try turbonax_dflash2.encodeAttnMergeWithPso(
            enc,
            attn_merge_pso,
            .{ .splits = attn_plan.splits, .rows = q_len * cfg.num_attention_heads },
            attn_part,
            attn_ml,
            attn_out,
        );
        enc.memoryBarrierBuffers();

        // 2c. o_proj + optional DynConv stage 1 (fused residual add) else plain residual add
        var o_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, attn_out, lw.o_proj, o_out, &o_cache, lin_sc_h);
        enc.memoryBarrierBuffers();
        if (lw.attention_conv) |ac| {
            if (can_fuse_dynconv_rmsnorm) {
                _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNorm(dev, pcache.raw, enc, .{
                    .x_in = o_out,
                    .base_w = ac.base_kernel,
                    .dyn_flat = dyn_flat.?,
                    .res = x_cur,
                    .norm_w = lw.post_attention_layernorm,
                    .res_out = x_nxt,
                    .norm_out = normed,
                }, .{
                    .b_dim = 1,
                    .lb_dim = q_len,
                    .h_dim = cfg.hidden_size,
                    .ks_dim = cfg.conv_kernel_size,
                    .gs_dim = cfg.conv_group_size,
                    .eps = cfg.rms_norm_eps,
                });
                enc.memoryBarrierBuffers();
                std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
            } else {
                try turbonax_dflash2.encodeDynConvWithPso(
                    enc,
                    conv_s1_pso.?,
                    .{ .l_len = q_len, .lb_len = q_len, .stage = 1 },
                    o_out,
                    dyn_flat.?,
                    ac.base_kernel,
                    x_cur,
                    x_nxt,
                );
                enc.memoryBarrierBuffers();
                std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
                try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, lw.post_attention_layernorm, normed, cfg.rms_norm_eps, .mlx);
                enc.memoryBarrierBuffers();
            }
        } else {
            try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, x_cur, o_out, x_nxt, .add);
            enc.memoryBarrierBuffers();
            std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
            try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, lw.post_attention_layernorm, normed, cfg.rms_norm_eps, .mlx);
            enc.memoryBarrierBuffers();
        }

        // 2d. `normed` already holds `rmsNorm(x_cur, lw.post_attention_layernorm)` + optional MLP DynConv stage 0

        var mlp_in = normed;
        if (lw.mlp_conv) |mc| {
            var mc_cache: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(dev, pcache, enc, normed, mc.kernel_projection, dyn_flat.?, &mc_cache, lin_sc_h);
            enc.memoryBarrierBuffers();
            try turbonax_dflash2.encodeDynConvWithPso(
                enc,
                conv_s0_pso.?,
                .{ .l_len = q_len, .lb_len = q_len, .stage = 0 },
                normed,
                dyn_flat.?,
                mc.base_kernel,
                null,
                conv_y0,
            );
            enc.memoryBarrierBuffers();
            mlp_in = conv_y0;
        }

        // 2e. gate_up_proj -> fused SwiGLU -> mlp_down -> optional DynConv stage 1 (fused residual add)
        var gu_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, mlp_in, lw.gate_up_proj, gu_buf, &gu_cache, lin_sc_h);
        enc.memoryBarrierBuffers();
        try turbonax_dflash2.encodeSwigluWithPso(enc, swiglu_pso, q_len, gu_buf, act_buf);
        enc.memoryBarrierBuffers();
        var dn_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, act_buf, lw.mlp_down, o_out, &dn_cache, lin_sc_i);
        enc.memoryBarrierBuffers();
        const next_norm_w = if (li + 1 < w.layers.len) w.layers[li + 1].input_layernorm else w.norm;
        if (lw.mlp_conv) |mc| {
            if (can_fuse_dynconv_rmsnorm) {
                _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNorm(dev, pcache.raw, enc, .{
                    .x_in = o_out,
                    .base_w = mc.base_kernel,
                    .dyn_flat = dyn_flat.?,
                    .res = x_cur,
                    .norm_w = next_norm_w,
                    .res_out = x_nxt,
                    .norm_out = normed,
                }, .{
                    .b_dim = 1,
                    .lb_dim = q_len,
                    .h_dim = cfg.hidden_size,
                    .ks_dim = cfg.conv_kernel_size,
                    .gs_dim = cfg.conv_group_size,
                    .eps = cfg.rms_norm_eps,
                });
                enc.memoryBarrierBuffers();
                std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
            } else {
                try turbonax_dflash2.encodeDynConvWithPso(
                    enc,
                    conv_s1_pso.?,
                    .{ .l_len = q_len, .lb_len = q_len, .stage = 1 },
                    o_out,
                    dyn_flat.?,
                    mc.base_kernel,
                    x_cur,
                    x_nxt,
                );
                enc.memoryBarrierBuffers();
                std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
                try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, next_norm_w, normed, cfg.rms_norm_eps, .mlx);
                enc.memoryBarrierBuffers();
            }
        } else {
            try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, x_cur, o_out, x_nxt, .add);
            enc.memoryBarrierBuffers();
            std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
            try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, next_norm_w, normed, cfg.rms_norm_eps, .mlx);
            enc.memoryBarrierBuffers();
        }
    }

    // 3. `normed` already holds final `rmsNorm(x_cur, w.norm)` -> slice rows `1..q_len`.
    return viewAs(try normed.advanceBytes(@as(usize, cfg.hidden_size) * 2), &.{ n_draft_i32, h }, .bfloat16);
}

/// Encodes one complete DFlash2 block-parallel draft forward (`[anchor, mask x (q_len-1)]` ->
/// `draft_ids_gpu[1..q_len]`) directly into an open `qs.Encoder` (zero host readback, zero CB split).
///
/// Strictly READ-ONLY on `slot` (`k_rings`, `v_rings`) and trunk state!
pub fn encodeDraftBlock(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    host_q_pos: qs.Tensor,
    host_attn_meta: qs.Tensor,
    attn_plan: DraftAttnPlan,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    trunk_cfg: config.Config,
    slot: *const DFlash2SlotState,
    draft_ids_gpu: qs.Tensor, // [q_len] i32: row 0 = anchor, rows 1..q_len-1 = mask on input -> draft tokens on output
    q_len: u32,
    nonfinite_flag: ?qs.Tensor,
) DFlash2Error!void {
    if (q_len < 2 or q_len > MAX_BLOCK_SIZE) return error.InvalidShape;
    const cfg = &w.config;
    const h: i32 = @intCast(cfg.hidden_size);
    const m: i32 = @intCast(q_len);
    const n_draft_i32: i32 = @intCast(q_len - 1);

    const base_off = sc.offset;
    defer sc.rewind(base_off);

    const normed_out = try sc.allocTensor(&.{ m, h }, .bfloat16);
    const h_draft = try encodeDraftHidden(
        dev,
        pcache,
        enc,
        sc,
        host_q_pos,
        host_attn_meta,
        attn_plan,
        weights,
        w,
        slot,
        draft_ids_gpu,
        q_len,
        normed_out,
    );
    const dst_ids = try viewAs(try draft_ids_gpu.advanceBytes(4), &.{n_draft_i32}, .int32);

    if ((weights.lm_head == .hint8 or weights.lm_head == .hint_v2) and weights.lm_head_q2 != null) {
        const q2 = &weights.lm_head_q2.?;
        const k32 = forward_dataflow.q2RerankK32Enabled();
        if (df2LmFormFromPass1(.hint, @intCast(n_draft_i32), q2.k_dim, k32)) |actual_df2| {
            try shadowCheckDf2LmFromTable(sc.form_table, @intCast(n_draft_i32), actual_df2);
        }
        const q2_sc = try allocQ2Scratch(sc, n_draft_i32, h, q2.vocab, k32, k32);
        try forward_dataflow.encodeQ2LmHeadGreedyArgmax(
            dev,
            pcache,
            enc,
            h_draft,
            weights.lm_head,
            q2.*,
            dst_ids,
            nonfinite_flag,
            q2_sc,
        );
    } else if (model_weights.isAffineQ6G64(weights.lm_head) and weights.lm_head_q2 != null and (q_len - 1) <= forward_dataflow.OQ4E_Q2_LM_HEAD_MAX_M) {
        // Wire fast Q2-G64 + exact Q6-G64 Top-32 rerank greedy argmax on oQ4e (matching `drafter_mtp.zig`),
        // eliminating full 248K BF16 -> F32 cast + argmax on every DFlash2 draft block (`#208`, `#207`).
        const q2 = &weights.lm_head_q2.?;
        if (df2LmFormFromPass1(.oq4e, @intCast(n_draft_i32), q2.k_dim, false)) |actual_df2| {
            try shadowCheckDf2LmFromTable(sc.form_table, @intCast(n_draft_i32), actual_df2);
        }
        const nf = nonfinite_flag orelse try sc.allocTensor(&.{1}, .uint32);
        const q2_sc = try allocQ2Scratch(sc, n_draft_i32, h, q2.vocab, false, false);
        try forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
            dev,
            pcache,
            enc,
            h_draft,
            weights.lm_head.affine,
            q2.*,
            dst_ids,
            nf,
            q2_sc,
        );
    } else {
        const is_hint_lm = weights.lm_head == .hint8 or weights.lm_head == .hint_v2;
        if (is_hint_lm) {
            try forward_dataflow.guardSlowFallbackRaw(.dflash2_lm_head_no_q2, h >= 2048, null, @intCast(n_draft_i32), "hint8", "dflash2_full_248k_lm_head");
        }
        const s = try allocFullHeadScratch(sc, n_draft_i32, h, trunk_cfg.vocab_size, is_hint_lm);
        var lm_cache: linear_dispatch.ActCache = .{};
        // Packed-trunk `.hint_v2` LM-head has no 485 MiB trunk unpack slot; route row counts
        // unserved in BF16 (e.g. `n_draft in {2, 3}` on 248K) to served F32 `s.lm_f32` via the
        // single-owner `linear_dispatch.hintV2UsesMainGemv` policy.
        const use_direct_f32 = weights.lm_head == .hint_v2 and
            !linear_dispatch.hintV2UsesMainGemv(@intCast(n_draft_i32), @intCast(trunk_cfg.vocab_size), @intCast(h), .bfloat16) and
            linear_dispatch.hintV2UsesMainGemv(@intCast(n_draft_i32), @intCast(trunk_cfg.vocab_size), @intCast(h), .float32);
        if (use_direct_f32) {
            try linear_dispatch.encodeLinear(dev, pcache, enc, h_draft, weights.lm_head, s.lm_f32, &lm_cache, s.lin);
            enc.memoryBarrierBuffers();
        } else {
            try linear_dispatch.encodeLinear(dev, pcache, enc, h_draft, weights.lm_head, s.lm_bf16, &lm_cache, s.lin);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.cast(dev, pcache.raw, enc, s.lm_bf16, s.lm_f32);
            enc.memoryBarrierBuffers();
        }
        const nf = nonfinite_flag orelse try sc.allocTensor(&.{1}, .uint32);
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(dev, pcache.raw, enc, .{
            .logits = s.lm_f32,
            .part_val = s.part_val,
            .part_idx = s.part_idx,
            .out_ids = dst_ids,
            .nonfinite_flag = nf,
            .dst_offset = 0,
            .suppress_mask = weights.suppressMaskGpuOpt(),
        });
    }
    enc.memoryBarrierBuffers();
}

// ============================================================================
// Batched Multi-Request DFlash2 Context Append & Draft Block (`turbonax #380`)
// Ported from `CommunityServe/plugins` `e5746bb3` (`dflash2.zig`: `appendContextBatch`,
// `forwardDraftHiddenBatch`, `draftBlockBatchPooledLazy`, MIT License).
// ============================================================================

/// Shared packed-request descriptor matching `turbonax_dflash2.pool_dispatch`.
pub const PoolRequest = std.meta.Elem(@FieldType(turbonax_dflash2.QkvNormRopeRaggedSpec, "requests"));
pub const MAX_BATCH_REQUESTS: usize = turbonax_dflash2.pool_dispatch.MAX_REQUESTS;

pub const RingPoolBlock = struct {
    block_id: usize,
    places: u32,
    place: u32,
    k_rings_pool: []const qs.Tensor,
    v_rings_pool: []const qs.Tensor,
};

pub const AppendBatchItem = struct {
    slot: *const DFlash2SlotState,
    taps: []const qs.Tensor,
    n_rows: u32,
    /// `[2] i32` host-staged `{ rope_first_pos, keep_in }` for `encodeKvNormRopeRingWithPso`.
    pos_arr: qs.Tensor,
    /// Optional shared extra `PoolBlock` ring backing (`turbonax #400`). When `>= 2` items share
    /// the same `block_id`, their ring writes collapse into 1 pooled launch per DFlash2 layer.
    pool_block: ?RingPoolBlock = null,
};

const RingPoolGroup = struct {
    block: RingPoolBlock,
    ring_cap: u32,
    meta_start: u32,
    meta_len: u32,
};

pub const AppendBatchStats = struct {
    pool_launches: u32 = 0,
    solo_launches: u32 = 0,
};

/// Batched context append across `B >= 1` requests (`e5746bb3:dflash2.zig:appendContextBatch`):
/// fuses `fc`, `hidden_norm`, and all 5 `kv_proj` GEMMs across `M_acc = sum(keep_in_k)` rows
/// (1x drafter weight read instead of `Bx`), then writes pooled blocks in 1 launch/layer via
/// `encodeKvNormRopeRingPoolWithPso` (`turbonax #400`) and solo items via `encodeKvNormRopeRingWithPso`.
/// Caller commits `plans_out[bi]` only after the CB succeeds.
pub fn encodeAppendContextBatch(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    w: *const DFlash2Weights,
    items: []const AppendBatchItem,
    plans_out: []DFlash2SlotState.RingWritePlan,
) DFlash2Error!AppendBatchStats {
    const cfg = &w.config;
    if (!hasServedSizes(cfg)) return error.UnsupportedDFlash2Geometry;
    if (items.len == 0 or items.len > MAX_BATCH_REQUESTS or plans_out.len < items.len) return error.InvalidShape;

    const plans = plans_out[0..items.len];
    const keptRows = struct {
        fn of(plan: DFlash2SlotState.RingWritePlan) u32 {
            return plan.first_len + plan.wrap_len;
        }
    }.of;
    var kv_row_offsets: [MAX_BATCH_REQUESTS]u32 = undefined;
    var item_keep: [MAX_BATCH_REQUESTS]u32 = undefined;
    var m_acc: u32 = 0;
    for (items, plans, 0..) |it, *plan, idx| {
        if (it.taps.len != cfg.num_target_layers) return error.InvalidShape;
        plan.* = try it.slot.planAppend(it.n_rows);
        const keep = keptRows(plan.*);
        kv_row_offsets[idx] = m_acc;
        item_keep[idx] = keep;
        m_acc = std.math.add(u32, m_acc, keep) catch return error.InvalidShape;
    }
    if (m_acc == 0) return .{};

    const h: i32 = @intCast(cfg.hidden_size);
    const h_u32: u32 = cfg.hidden_size;
    const n_taps: u32 = @intCast(cfg.num_target_layers);
    const cat_cols: i32 = @as(i32, @intCast(n_taps)) * h;
    const kv_dim: i32 = @intCast(2 * cfg.num_key_value_heads * cfg.head_dim);
    const m_acc_i32: i32 = @intCast(m_acc);

    const base_off = sc.offset;
    defer sc.rewind(base_off);
    const s = try allocAppendScratch(sc, cfg, .of(w), m_acc_i32);

    // Group active items sharing an extra `PoolBlock` (`>= 2` items/block -> 1 `#400` launch/layer).
    var in_pooled_group: [MAX_BATCH_REQUESTS]bool = @splat(false);
    var pooled_groups: [MAX_BATCH_REQUESTS / 2]RingPoolGroup = undefined;
    var n_pooled_groups: usize = 0;
    var pool_rows_buf: [MAX_RING_POOL_META_ROWS]turbonax_dflash2.KvNormRopeRingPoolRow = undefined;
    var total_meta_rows: u32 = 0;
    var any_solo_item = false;

    for (items, 0..) |it, i| {
        if (item_keep[i] == 0 or in_pooled_group[i]) continue;
        const own = it.pool_block orelse {
            any_solo_item = true;
            continue;
        };
        if (own.places == 0 or own.k_rings_pool.len < w.layers.len or own.v_rings_pool.len < w.layers.len) {
            any_solo_item = true;
            continue;
        }
        var grp_items: usize = 0;
        var grp_rows: u32 = 0;
        var compatible = true;
        for (items[i..], i..) |other, j| {
            if (item_keep[j] == 0 or in_pooled_group[j]) continue;
            const pb = other.pool_block orelse continue;
            if (pb.block_id != own.block_id) continue;
            if (pb.places != own.places or other.slot.ring_cap != it.slot.ring_cap or
                pb.k_rings_pool.len < w.layers.len or pb.v_rings_pool.len < w.layers.len)
            {
                compatible = false;
                break;
            }
            grp_items += 1;
            grp_rows +|= item_keep[j];
        }
        if (!compatible or grp_items < 2 or total_meta_rows +| grp_rows > MAX_RING_POOL_META_ROWS or n_pooled_groups >= pooled_groups.len) {
            any_solo_item = true;
            continue;
        }
        const meta_start = total_meta_rows;
        for (items[i..], i..) |other, j| {
            if (item_keep[j] == 0 or in_pooled_group[j]) continue;
            const pb = other.pool_block orelse continue;
            if (pb.block_id != own.block_id) continue;
            const ps = other.pos_arr.hostSlice(i32) orelse return error.InvalidShape;
            if (ps.len < 2 or ps[0] < 0) return error.InvalidShape;
            const rope0: u32 = @intCast(ps[0]);
            const ring_cap = other.slot.ring_cap;
            const plan = plans[j];
            for (0..item_keep[j]) |k_u| {
                const k: u32 = @intCast(k_u);
                pool_rows_buf[total_meta_rows] = .{
                    .src_row = kv_row_offsets[j] + k,
                    .place = pb.place,
                    .dst_row = (plan.write_start + k) % ring_cap,
                    .pos = rope0 + k + 1,
                };
                total_meta_rows += 1;
            }
            in_pooled_group[j] = true;
        }
        pooled_groups[n_pooled_groups] = .{
            .block = own,
            .ring_cap = it.slot.ring_cap,
            .meta_start = meta_start,
            .meta_len = total_meta_rows - meta_start,
        };
        n_pooled_groups += 1;
    }

    const meta_buf_opt: ?qs.Tensor = if (n_pooled_groups > 0)
        try sc.allocTensor(&.{ @intCast(total_meta_rows), 4 }, .uint32)
    else
        null;

    // 1. Pack each request's `[keep_in_k, n_taps * H]` tap slice concurrently into `s.cat`.
    for (items, 0..) |it, idx| {
        const keep_in = item_keep[idx];
        if (keep_in == 0) continue;
        const m_k: i32 = @intCast(keep_in);
        const src_row_off_b: usize = @as(usize, it.n_rows - keep_in) * @as(usize, h_u32) * 2;
        var src_taps: [MAX_TARGET_LAYERS]qs.Tensor = undefined;
        for (0..n_taps) |ti| {
            src_taps[ti] = try viewAs(try it.taps[ti].advanceBytes(src_row_off_b), &.{ m_k, h }, .bfloat16);
        }
        const dst_off_b: usize = @as(usize, kv_row_offsets[idx]) * @as(usize, @intCast(cat_cols)) * 2;
        const cat_k = try viewAs(try s.cat.advanceBytes(dst_off_b), &.{ m_k, cat_cols }, .bfloat16);
        try qs_ops.ops.concatAxis(dev, pcache.raw, enc, src_taps[0..n_taps], cat_k, 1);
    }
    enc.memoryBarrierBuffers();

    // 2. Shared `fc` + `hidden_norm` ONCE across all `m_acc` rows.
    var fc_cache: linear_dispatch.ActCache = .{};
    try linear_dispatch.encodeLinear(dev, pcache, enc, s.cat, w.fc, s.fc_out, &fc_cache, s.fc_lin);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, s.fc_out, w.hidden_norm, s.ctx_hid, cfg.rms_norm_eps, .mlx);
    enc.memoryBarrierBuffers();

    // 3. Per-layer shared `kv_proj` ONCE across all `m_acc` rows, then pooled (`#400`) + solo ring writes.
    const kv_rope_ring_pso: ?qs.Pipeline = if (any_solo_item)
        try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.kv_norm_rope_ring_bundle)
    else
        null;
    const kv_rope_ring_pool_pso: ?qs.Pipeline = if (n_pooled_groups > 0)
        try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.kv_norm_rope_ring_pool_bundle)
    else
        null;
    const writeLayerRings = struct {
        fn run(
            enc_in: *qs.Encoder,
            cfg_in: *const DFlash2Config,
            li_in: usize,
            k_norm_in: qs.Tensor,
            kv_raw_in: qs.Tensor,
            kv_dim_in: i32,
            m_acc_in: u32,
            items_in: []const AppendBatchItem,
            plans_in: []const DFlash2SlotState.RingWritePlan,
            kv_offs_in: []const u32,
            keeps_in: []const u32,
            in_pool_in: []const bool,
            groups_in: []const RingPoolGroup,
            pool_rows_in: []const turbonax_dflash2.KvNormRopeRingPoolRow,
            meta_opt_in: ?qs.Tensor,
            solo_pso_in: ?qs.Pipeline,
            pool_pso_in: ?qs.Pipeline,
            stats_in: *AppendBatchStats,
        ) DFlash2Error!void {
            if (pool_pso_in) |ppso| {
                const meta_buf = meta_opt_in.?;
                for (groups_in) |g| {
                    const row_meta = try viewAs(
                        try meta_buf.advanceBytes(@as(usize, g.meta_start) * 16),
                        &.{ @intCast(g.meta_len), 4 },
                        .uint32,
                    );
                    try turbonax_dflash2.encodeKvNormRopeRingPoolWithPso(
                        enc_in,
                        ppso,
                        .{
                            .rows = pool_rows_in[g.meta_start .. g.meta_start + g.meta_len],
                            .total_kv_rows = m_acc_in,
                            .places = g.block.places,
                            .ring_cap = g.ring_cap,
                            .eps = cfg_in.rms_norm_eps,
                            .rope_theta = cfg_in.rope_theta,
                        },
                        kv_raw_in,
                        k_norm_in,
                        row_meta,
                        g.block.k_rings_pool[li_in],
                        g.block.v_rings_pool[li_in],
                    );
                    stats_in.pool_launches += 1;
                }
            }
            if (solo_pso_in) |spso| {
                for (items_in, plans_in, 0..) |it, plan, idx| {
                    const keep_in = keeps_in[idx];
                    if (keep_in == 0 or in_pool_in[idx]) continue;
                    const kv_off_b: usize = @as(usize, kv_offs_in[idx]) * @as(usize, @intCast(kv_dim_in)) * 2;
                    const kv_slice = try viewAs(try kv_raw_in.advanceBytes(kv_off_b), &.{ @intCast(keep_in), kv_dim_in }, .bfloat16);
                    try turbonax_dflash2.encodeKvNormRopeRingWithPso(
                        enc_in,
                        spso,
                        .{
                            .b_len = keep_in,
                            .write_start = plan.write_start,
                            .ring_cap = it.slot.ring_cap,
                            .eps = cfg_in.rms_norm_eps,
                            .rope_theta = cfg_in.rope_theta,
                        },
                        kv_slice,
                        k_norm_in,
                        it.pos_arr,
                        it.slot.k_rings[li_in],
                        it.slot.v_rings[li_in],
                    );
                    stats_in.solo_launches += 1;
                }
            }
        }
    }.run;
    var ctx_cache: linear_dispatch.ActCache = .{};
    var stats: AppendBatchStats = .{};

    if (s.parallel) {
        for (w.layers, 0..) |lw, li| {
            try linear_dispatch.encodeLinear(dev, pcache, enc, s.ctx_hid, lw.kv_proj, s.kv_raw[li], &ctx_cache, s.kv_lin);
        }
        enc.memoryBarrierBuffers();
        for (w.layers, 0..) |lw, li| {
            try writeLayerRings(
                enc,
                cfg,
                li,
                lw.k_norm,
                s.kv_raw[li],
                kv_dim,
                m_acc,
                items,
                plans,
                kv_row_offsets[0..items.len],
                item_keep[0..items.len],
                in_pooled_group[0..items.len],
                pooled_groups[0..n_pooled_groups],
                pool_rows_buf[0..total_meta_rows],
                meta_buf_opt,
                kv_rope_ring_pso,
                kv_rope_ring_pool_pso,
                &stats,
            );
        }
        enc.memoryBarrierBuffers();
    } else {
        for (w.layers, 0..) |lw, li| {
            try linear_dispatch.encodeLinear(dev, pcache, enc, s.ctx_hid, lw.kv_proj, s.kv_raw[0], &ctx_cache, s.kv_lin);
            enc.memoryBarrierBuffers();
            try writeLayerRings(
                enc,
                cfg,
                li,
                lw.k_norm,
                s.kv_raw[0],
                kv_dim,
                m_acc,
                items,
                plans,
                kv_row_offsets[0..items.len],
                item_keep[0..items.len],
                in_pooled_group[0..items.len],
                pooled_groups[0..n_pooled_groups],
                pool_rows_buf[0..total_meta_rows],
                meta_buf_opt,
                kv_rope_ring_pso,
                kv_rope_ring_pool_pso,
                &stats,
            );
            enc.memoryBarrierBuffers();
        }
    }
    return stats;
}

/// One pool-block slice of active requests for `encodeDraftHiddenBatch` (`turbonax #380`).
/// Requests in `block_groups[g]` share pooled ring buffers `k_rings[li]` / `v_rings[li]`
/// shaped `[places, hkv, ring_cap, head_dim]` (`places = 1` for Block 0, `places = P_k` for extra blocks).
pub const AttnPoolBlockGroup = struct {
    places: u32,
    ring_cap: u32,
    k_rings: []const qs.Tensor,
    v_rings: []const qs.Tensor,
    /// Block-local `place` (`0..places-1`), global `row0` (`0..total_rows-1`), `rows = uniform_w`.
    requests: []const PoolRequest,
    attn_reqs: []const turbonax_dflash2.AttnPoolReqMeta,
    /// Host-visible scratch tensors pre-allocated before `beginCommandBuffer`.
    req_table_gpu: qs.Tensor,
    attn_meta_gpu: qs.Tensor,
};

pub const DraftBatchPlan = struct {
    total_rows: u32,
    uniform_w: u32,
    max_splits: u32,
    mixed_block_splits: bool,
};

/// Computes `AttnPoolReqMeta` for one `DFlash2SlotState` at `anchor_pos` (exact mirror of `planDraftAttn`).
pub fn planAttnPoolReqMeta(
    slot: *const DFlash2SlotState,
    anchor_pos: u32,
    sliding_window: u32,
) turbonax_dflash2.AttnPoolReqMeta {
    const win_start: u32 = anchor_pos -| (sliding_window - 1);
    const skip: u32 = if (slot.ctx_len > 0) @min(slot.ctx_len, win_start -| slot.base_pos) else 0;
    const eff_ctx: u32 = slot.ctx_len - skip;
    const has_ctx = eff_ctx > 0 and slot.k_rings.len > 0;
    const ctx_start: u32 = if (has_ctx) (slot.head + skip) % slot.ring_cap else 0;
    const eff_len: u32 = if (has_ctx) eff_ctx else 0;
    return .{
        .ctx_start = ctx_start,
        .eff_ctx_len = eff_len,
    };
}

/// Plans split-K bounds across all `block_groups` before allocating `attn_part` / `attn_ml`.
pub fn planDraftBatch(
    block_groups: []const AttnPoolBlockGroup,
    total_rows: u32,
    uniform_w: u32,
) DFlash2Error!DraftBatchPlan {
    if (block_groups.len == 0 or total_rows == 0 or uniform_w < 2 or uniform_w > MAX_BLOCK_SIZE) {
        return error.InvalidShape;
    }
    var max_splits: u32 = 2;
    var min_splits: u32 = std.math.maxInt(u32);
    for (block_groups) |g| {
        const p = try turbonax_dflash2.planAttnPoolSplits(g.requests, g.attn_reqs, g.ring_cap, 0);
        if (p.max_splits > max_splits) max_splits = p.max_splits;
        if (p.max_splits < min_splits) min_splits = p.max_splits;
    }
    return .{
        .total_rows = total_rows,
        .uniform_w = uniform_w,
        .max_splits = max_splits,
        .mixed_block_splits = block_groups.len > 1 and min_splits < max_splits,
    };
}

/// Pre-initializes `attn_ml` (`[max_splits, total_rows * hq, 2] f32`) to `{ -1e30, 0 }` on host
/// before `beginCommandBuffer` so when requests span multiple pool blocks with different `max_splits`,
/// inactive high splits stay zero-weight across all 5 DFlash2 layers with zero GPU fills.
pub fn initMixedBlockAttnMlHost(attn_ml: qs.Tensor) DFlash2Error!void {
    const s = attn_ml.hostSlice(f32) orelse return error.InvalidShape;
    if ((s.len & 1) != 0) return error.InvalidShape;
    var i: usize = 0;
    while (i < s.len) : (i += 2) {
        s[i] = -1e30;
        s[i + 1] = 0.0;
    }
}

/// True when every request has the same row count and contiguous `bi * rows` offsets, so the
/// served uniform `encodeDflash2DynConvRmsNorm` kernel matches 1:1 with zero `req_table` overhead.
fn isUniformConvBatch(all_requests: []const PoolRequest) bool {
    if (all_requests.len == 0) return false;
    const w = all_requests[0].rows;
    for (all_requests, 0..) |req, bi| {
        if (req.rows != w or req.row0 != @as(u32, @intCast(bi)) * w) return false;
    }
    return true;
}

/// Single chooser between the served uniform `encodeDflash2DynConvRmsNorm` (zero `req_table` read
/// on uniform batches, incl. default 2..8 reqs) and `#495` `encodeDflash2DynConvRmsNormRagged`
/// (packed ragged batches).
fn encodeDynConvRmsNormBatch(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    cfg: *const DFlash2Config,
    x_in: qs.Tensor,
    base_w: qs.Tensor,
    dyn_flat: qs.Tensor,
    res: qs.Tensor,
    norm_w: qs.Tensor,
    res_out: qs.Tensor,
    norm_out: qs.Tensor,
    conv_req_table: ?qs.Tensor,
    ragged_reqs: []const qwen4_model.dispatch.Dflash2DynConvRmsNormRaggedReq,
    total_rows: u32,
    uniform_rows: u32,
    b_cnt: u32,
) DFlash2Error!void {
    const conv_form = step_forms.df2ConvForm(conv_req_table == null);
    switch (conv_form) {
        .ragged => {
            const req_table = conv_req_table orelse return error.InvalidShape;
            _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNormRagged(dev, pcache, enc, .{
                .x_in = x_in,
                .base_w = base_w,
                .dyn_flat = dyn_flat,
                .res = res,
                .req_table = req_table,
                .norm_w = norm_w,
                .res_out = res_out,
                .norm_out = norm_out,
            }, .{
                .requests = ragged_reqs,
                .total_rows = total_rows,
                .h_dim = cfg.hidden_size,
                .ks_dim = cfg.conv_kernel_size,
                .gs_dim = cfg.conv_group_size,
                .eps = cfg.rms_norm_eps,
            });
        },
        .uniform => {
            _ = try qwen4_model.dispatch.encodeDflash2DynConvRmsNorm(dev, pcache, enc, .{
                .x_in = x_in,
                .base_w = base_w,
                .dyn_flat = dyn_flat,
                .res = res,
                .norm_w = norm_w,
                .res_out = res_out,
                .norm_out = norm_out,
            }, .{
                .b_dim = b_cnt,
                .lb_dim = uniform_rows,
                .h_dim = cfg.hidden_size,
                .ks_dim = cfg.conv_kernel_size,
                .gs_dim = cfg.conv_group_size,
                .eps = cfg.rms_norm_eps,
            });
        },
    }
}

/// Batched 5-layer DFlash2 transformer across `B` requests (uniform or packed-ragged),
/// using `turbonax #380` ragged QKV/DynConv + pooled Attention.
/// Reads every DFlash2 weight matrix ONCE for all `B` requests.
/// Writes `[total_rows, H] bf16` into `normed_out` and emits a buffer barrier.
pub fn encodeDraftHiddenBatch(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    all_requests: []const PoolRequest,
    block_groups: []const AttnPoolBlockGroup,
    plan: DraftBatchPlan,
    pos_arr_gpu: qs.Tensor,
    row_pos_gpu: qs.Tensor,
    attn_ml_preinit_opt: ?qs.Tensor,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    draft_ids_gpu: qs.Tensor,
    normed_out: qs.Tensor,
) DFlash2Error!void {
    const cfg = &w.config;
    if (!hasServedSizes(cfg)) return error.UnsupportedDFlash2Geometry;
    const b_cnt: u32 = @intCast(all_requests.len);
    if (b_cnt == 0 or b_cnt > MAX_BATCH_REQUESTS) return error.InvalidShape;
    var req_rows_sum: u32 = 0;
    for (all_requests) |req| {
        if (req.rows == 0 or req.rows > MAX_BLOCK_SIZE) return error.InvalidShape;
        req_rows_sum += req.rows;
    }
    if (plan.total_rows == 0 or req_rows_sum != plan.total_rows) return error.InvalidShape;
    if (plan.mixed_block_splits and attn_ml_preinit_opt == null) return error.InvalidShape;

    const h: i32 = @intCast(cfg.hidden_size);
    const m_tot: i32 = @intCast(plan.total_rows);
    const base_off = sc.offset;
    defer sc.rewind(base_off);
    const s = try allocHiddenScratch(sc, cfg, .of(w), plan.total_rows, plan.max_splits);
    const uniform_conv = isUniformConvBatch(all_requests);
    const uniform_rows = all_requests[0].rows;
    const conv_req_table: ?qs.Tensor = if (cfg.conv_kernel_size > 0 and !uniform_conv)
        try sc.allocTensor(&.{ @intCast(b_cnt), 4 }, .uint32)
    else
        null;
    var ragged_reqs: [MAX_BATCH_REQUESTS]qwen4_model.dispatch.Dflash2DynConvRmsNormRaggedReq = undefined;
    if (conv_req_table != null) {
        for (all_requests, 0..) |req, bi| {
            ragged_reqs[bi] = .{
                .place = req.place,
                .row0 = req.row0,
                .rows = req.rows,
                .pos = req.pos,
            };
        }
    }

    var x_cur = s.x_cur;
    var x_nxt = s.x_nxt;
    const normed = try viewAs(normed_out, &.{ m_tot, h }, .bfloat16);
    const attn_ml = attn_ml_preinit_opt orelse s.attn_ml;

    const qkv_rope_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.qkv_norm_rope_ragged_bundle);
    const conv_s0_pso = if (cfg.conv_kernel_size > 0)
        try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.dyn_conv_s0_ragged_bundle)
    else
        null;
    const attn_part_pool_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.attn_part_pool_bundle);
    const attn_merge_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.attn_merge_bundle);
    const swiglu_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.swiglu_bundle);

    const can_fuse_dynconv_rmsnorm = cfg.hidden_size <= 4096 and
        cfg.conv_kernel_size > 0 and
        cfg.conv_group_size > 0 and
        (cfg.hidden_size % cfg.conv_group_size) == 0;
    if (cfg.conv_kernel_size > 0 and !can_fuse_dynconv_rmsnorm) return error.UnsupportedDFlash2Geometry;

    // 1. Embed all `B * uniform_w` tokens in one launch.
    try linear_dispatch.encodeEmbedTakeTile(
        dev,
        pcache.raw,
        enc,
        weights,
        try viewAs(draft_ids_gpu, &.{m_tot}, .int32),
        try viewAs(x_cur, &.{ m_tot, 1, h }, .bfloat16),
        1,
        null,
    );
    enc.memoryBarrierBuffers();

    // 2. Prime layer-0 `input_layernorm`, then run 5 batched DFlash2 layers.
    if (w.layers.len > 0) {
        try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, w.layers[0].input_layernorm, normed, cfg.rms_norm_eps, .mlx);
    } else {
        try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, w.norm, normed, cfg.rms_norm_eps, .mlx);
    }
    enc.memoryBarrierBuffers();

    for (w.layers, 0..) |lw, li| {
        var attn_in = normed;
        if (lw.attention_conv) |ac| {
            var ac_cache: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(dev, pcache, enc, normed, ac.kernel_projection, s.dyn_flat.?, &ac_cache, s.lin_h);
            enc.memoryBarrierBuffers();
            try turbonax_dflash2.encodeDynConvRaggedWithPso(
                enc,
                conv_s0_pso.?,
                .{ .requests = all_requests, .places = b_cnt, .total_rows = plan.total_rows },
                normed,
                s.dyn_flat.?,
                ac.base_kernel,
                row_pos_gpu,
                s.conv_y0,
            );
            enc.memoryBarrierBuffers();
            attn_in = s.conv_y0;
        }

        var qkv_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, attn_in, lw.qkv_proj, s.qkv_buf, &qkv_cache, s.lin_h);
        enc.memoryBarrierBuffers();
        try turbonax_dflash2.encodeQkvNormRopeRaggedWithPso(
            enc,
            qkv_rope_pso,
            .{
                .requests = all_requests,
                .places = b_cnt,
                .total_rows = plan.total_rows,
                .eps = cfg.rms_norm_eps,
                .rope_theta = cfg.rope_theta,
            },
            s.qkv_buf,
            lw.q_norm,
            lw.k_norm,
            pos_arr_gpu,
            s.q_heads,
            s.kb,
            s.vb,
        );
        enc.memoryBarrierBuffers();

        // One pooled split-K launch per pool block (concurrent across blocks), then 1 merge.
        for (block_groups) |grp| {
            if (li >= grp.k_rings.len or li >= grp.v_rings.len) return error.InvalidShape;
            _ = try turbonax_dflash2.encodeAttnPartPoolWithPso(
                enc,
                attn_part_pool_pso,
                .{
                    .requests = grp.requests,
                    .attn_reqs = grp.attn_reqs,
                    .places = grp.places,
                    .total_rows = plan.total_rows,
                    .ring_cap = grp.ring_cap,
                    .window = cfg.sliding_window,
                    .splits_cfg = 0,
                    .is_causal = true,
                },
                s.q_heads,
                s.kb,
                s.vb,
                grp.k_rings[li],
                grp.v_rings[li],
                grp.req_table_gpu,
                grp.attn_meta_gpu,
                s.attn_part,
                attn_ml,
            );
        }
        enc.memoryBarrierBuffers();
        try turbonax_dflash2.encodeAttnMergeWithPso(
            enc,
            attn_merge_pso,
            .{ .splits = plan.max_splits, .rows = plan.total_rows * cfg.num_attention_heads },
            s.attn_part,
            attn_ml,
            s.attn_out,
        );
        enc.memoryBarrierBuffers();

        var o_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, s.attn_out, lw.o_proj, s.o_out, &o_cache, s.lin_h);
        enc.memoryBarrierBuffers();
        if (lw.attention_conv) |ac| {
            try encodeDynConvRmsNormBatch(
                dev,
                pcache.raw,
                enc,
                cfg,
                s.o_out,
                ac.base_kernel,
                s.dyn_flat.?,
                x_cur,
                lw.post_attention_layernorm,
                x_nxt,
                normed,
                conv_req_table,
                ragged_reqs[0..b_cnt],
                plan.total_rows,
                uniform_rows,
                b_cnt,
            );
            enc.memoryBarrierBuffers();
            std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
        } else {
            try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, x_cur, s.o_out, x_nxt, .add);
            enc.memoryBarrierBuffers();
            std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
            try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, lw.post_attention_layernorm, normed, cfg.rms_norm_eps, .mlx);
            enc.memoryBarrierBuffers();
        }

        var mlp_in = normed;
        if (lw.mlp_conv) |mc| {
            var mc_cache: linear_dispatch.ActCache = .{};
            try linear_dispatch.encodeLinear(dev, pcache, enc, normed, mc.kernel_projection, s.dyn_flat.?, &mc_cache, s.lin_h);
            enc.memoryBarrierBuffers();
            try turbonax_dflash2.encodeDynConvRaggedWithPso(
                enc,
                conv_s0_pso.?,
                .{ .requests = all_requests, .places = b_cnt, .total_rows = plan.total_rows },
                normed,
                s.dyn_flat.?,
                mc.base_kernel,
                row_pos_gpu,
                s.conv_y0,
            );
            enc.memoryBarrierBuffers();
            mlp_in = s.conv_y0;
        }

        var gu_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, mlp_in, lw.gate_up_proj, s.gu_buf, &gu_cache, s.lin_h);
        enc.memoryBarrierBuffers();
        try turbonax_dflash2.encodeSwigluWithPso(enc, swiglu_pso, plan.total_rows, s.gu_buf, s.act_buf);
        enc.memoryBarrierBuffers();
        var dn_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, s.act_buf, lw.mlp_down, s.o_out, &dn_cache, s.lin_i);
        enc.memoryBarrierBuffers();

        const next_norm_w = if (li + 1 < w.layers.len) w.layers[li + 1].input_layernorm else w.norm;
        if (lw.mlp_conv) |mc| {
            try encodeDynConvRmsNormBatch(
                dev,
                pcache.raw,
                enc,
                cfg,
                s.o_out,
                mc.base_kernel,
                s.dyn_flat.?,
                x_cur,
                next_norm_w,
                x_nxt,
                normed,
                conv_req_table,
                ragged_reqs[0..b_cnt],
                plan.total_rows,
                uniform_rows,
                b_cnt,
            );
            enc.memoryBarrierBuffers();
            std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
        } else {
            try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, x_cur, s.o_out, x_nxt, .add);
            enc.memoryBarrierBuffers();
            std.mem.swap(qs.Tensor, &x_cur, &x_nxt);
            try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, x_cur, next_norm_w, normed, cfg.rms_norm_eps, .mlx);
            enc.memoryBarrierBuffers();
        }
    }
}

/// How a request picks its drafts in a group. With a temperature they are drawn with `seed`, else each is the best token.
pub const DraftDraw = struct {
    temperature: f32 = 0,
    seed: u64 = 0,

    pub fn isSampled(self: DraftDraw) bool {
        return self.temperature > 0;
    }
};

/// What the drafts of one request were drawn from: for each draft its candidates and their probabilities.
pub const DraftProbs = struct {
    /// Candidates of each draft.
    k: u32 = 0,
    ids: [spec_decode.MAX_DRAFT_TOKENS * MAX_SELECTOR_TOP_K]i32 = @splat(0),
    probs: [spec_decode.MAX_DRAFT_TOKENS * MAX_SELECTOR_TOP_K]f32 = @splat(0),

    pub const MAX_K = MAX_SELECTOR_TOP_K;

    pub fn candidates(self: *const DraftProbs, at: usize) []const i32 {
        return self.ids[at * self.k ..][0..self.k];
    }

    /// The probability that draft `at` came out as `token`.
    pub fn of(self: *const DraftProbs, at: usize, token: u32) f64 {
        for (self.candidates(at),self.probs[at * self.k ..][0..self.k]) |id, p| {
            if (id == @as(i32, @intCast(token))) return p;
        }
        return 0;
    }
};

/// Whether requests with a temperature can draft in a group: `dflash2_sampled_select` needs the selector, and its
/// candidates come from the Q2 head.
pub fn supportsSampledDrafts(weights: *const model_weights.LoadedQwen4Weights, w: *const DFlash2Weights) bool {
    return w.selector != null and w.config.selector_rank == turbonax_dflash2.graphs.SUPPORTED_SELECTOR_RANK and
        weights.lm_head_q2 != null and (weights.lm_head == .hint8 or weights.lm_head == .hint_v2);
}

/// The one set of function constants of `dflash2_sampled_select`. Only the temperature shapes the drafts
/// (`e5746bb3:dflash2.zig:draftBlockBatchSampledSeeds`): the check applies all settings of the request.
pub fn sampledSelectSpec(cfg: *const DFlash2Config, batch: u32, eff: u32) turbonax_dflash2.SampledSelectSpec {
    return .{ .batch = batch, .eff = eff, .k_sel = selectorTopK(cfg), .top_k = 0, .vocab_size = cfg.vocab_size, .true_mass = false };
}

/// What the host reads after the step about the requests with a temperature.
pub const SampledResults = struct {
    const NONE: u8 = 255;

    comptime {
        // `places` stores `0..NONE-1`; `encodeSampledDraftHead` chunks `dflash2_sampled_select` by `SUPPORTED_SAMPLED_MAX_BATCH`.
        std.debug.assert(step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS / 2 < NONE);
    }

    count: u32,
    /// For each request its place among those with a temperature, or `NONE`.
    places: [MAX_BATCH_REQUESTS]u8 = @splat(NONE),
    /// `[count * (W - 1), K]`
    cands: qs.Tensor,
    probs: qs.Tensor,
    k: u32,

    pub fn placeOf(self: *const SampledResults, bi: usize) ?u32 {
        return if (self.places[bi] == NONE) null else self.places[bi];
    }

    /// The probabilities of request `bi` after the step. A draft that its own candidates do not contain is refused.
    pub fn read(self: *const SampledResults, bi: usize, drafts: []const u32, out: *DraftProbs) error{NonFiniteLogits}!void {
        const at = self.placeOf(bi) orelse {
            out.k = 0;
            return;
        };
        const each = @as(usize, @intCast(self.cands.shape[0])) / self.count;
        const k: usize = self.k;
        std.debug.assert(drafts.len <= each and each <= spec_decode.MAX_DRAFT_TOKENS);
        out.k = self.k;
        const n = drafts.len * k;
        @memcpy(out.ids[0..n], self.cands.hostSlice(i32).?[at * each * k ..][0..n]);
        @memcpy(out.probs[0..n], self.probs.hostSlice(f32).?[at * each * k ..][0..n]);
        for (drafts, 0..) |token, di| {
            for (out.candidates(di), out.probs[di * k ..][0..k]) |id, p| if (id < 0 or !std.math.isFinite(p) or p < 0) return error.NonFiniteLogits;
            if (!(out.of(di, token) > 0)) return error.NonFiniteLogits;
        }
    }
};

/// The inputs and results of the requests with a temperature, made before the command buffer.
pub const SampledDrafts = struct {
    results: SampledResults,
    anchor: qs.Tensor,
    inv_temps: qs.Tensor,
    fmeta: qs.Tensor,
    seeds: qs.Tensor,

    /// Null if no request has a temperature.
    pub fn stage(scratch: *qs.Arena, w: *const DFlash2Weights, anchors: []const u32, draws: []const DraftDraw, uniform_w: u32) DFlash2Error!?SampledDrafts {
        if (draws.len == 0) return null;
        if (draws.len != anchors.len or draws.len > MAX_BATCH_REQUESTS or uniform_w < 2) return error.InvalidShape;
        var n: u32 = 0;
        for (draws) |d| n += @intFromBool(d.isSampled());
        if (n == 0) return null;
        const k = selectorTopK(&w.config);
        const n_i: i32 = @intCast(n);
        const rows: i32 = @intCast(n * (uniform_w - 1));
        var out: SampledDrafts = .{
            .results = .{
                .count = n,
                .cands = try scratch.allocTensor(&.{ rows, @intCast(k) }, .int32),
                .probs = try scratch.allocTensor(&.{ rows, @intCast(k) }, .float32),
                .k = k,
            },
            .anchor = try scratch.allocTensor(&.{n_i}, .int32),
            .inv_temps = try scratch.allocTensor(&.{n_i}, .float32),
            .fmeta = try scratch.allocTensor(&.{4}, .float32),
            .seeds = try scratch.allocTensor(&.{ n_i, 2 }, .uint32),
        };
        // No softcap, top_p 1, min_p 0.
        out.fmeta.hostSlice(f32).?[0..4].* = .{ 0, 1, 0, 1 };
        var at: u32 = 0;
        for (draws, anchors, 0..) |d, anchor, bi| {
            if (!d.isSampled()) continue;
            if (!std.math.isFinite(d.temperature) or !std.math.isFinite(1.0 / d.temperature)) return error.InvalidShape;
            out.results.places[bi] = @intCast(at);
            out.anchor.hostSlice(i32).?[at] = @intCast(anchor);
            out.inv_temps.hostSlice(f32).?[at] = 1.0 / d.temperature;
            out.seeds.hostSlice(u32).?[2 * at ..][0..2].* = .{ @truncate(d.seed), @truncate(d.seed >> 32) };
            at += 1;
        }
        return out;
    }
};

/// Derives the live `Df2LmForm` directly from `Q2LmHeadPolicy.selectPass1Kernel` (the real Pass-1
/// kernel selector used by `encodeQ2LmHeadGreedyArgmax` / `encodeQ2LmHeadTopK` / `encodeOq4eQ2LmHeadGreedyArgmax`),
/// never from a copied row-count literal.
fn df2LmFormFromPass1(
    kind: step_kernels.Q2LmHeadKind,
    m_rows: u32,
    k_dim: u32,
    need_lse: bool,
) ?step_forms.Df2LmForm {
    const kern = step_kernels.Q2LmHeadPolicy.selectPass1Kernel(kind, m_rows, k_dim, need_lse) orelse return null;
    return switch (kind) {
        .oq4e => .q2_chunked,
        .hint => switch (kern) {
            .wide_nax_m128_bn64 => .q2_m128,
            .gemv_bm1, .nax_smallm, .wide_nax => .q2_m64,
        },
    };
}

fn shadowCheckDf2LmFromTable(
    form_table: ?*const step_forms.FormTable,
    rows: u32,
    actual: step_forms.Df2LmForm,
) DFlash2Error!void {
    const ft = form_table orelse return;
    const expected = ft.lookupDrafterDf2Lm(rows) catch return error.StepFormMismatch;
    try step_forms.shadowCheck(step_forms.Df2LmForm, .drafter_df2_lm, .decode_batch, rows, expected, actual);
}

/// The drafts of the requests with a temperature (`e5746bb3:dflash2.zig:sampleDraftCompactOrFullSeeds`, MIT): candidates
/// from the Q2 head, then one draw after the other in `dflash2_sampled_select`, each from the draft before it.
/// `h_draft` holds only the rows of these requests.
fn encodeSampledDraftHead(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    h_draft: qs.Tensor,
    sampled: *const SampledDrafts,
    picks: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
) DFlash2Error!void {
    if (!supportsSampledDrafts(weights, w)) return error.UnsupportedDFlash2Geometry;
    const cfg = &w.config;
    const sel = &w.selector.?;
    const q2 = &weights.lm_head_q2.?;
    const rows: u32 = @intCast(h_draft.shape[0]);
    const h_u: usize = cfg.hidden_size;
    const res = &sampled.results;
    const k: usize = res.k;

    const base_off = sc.offset;
    defer sc.rewind(base_off);
    const s = try allocSelectorScratch(sc, cfg, .of(w), @intCast(rows), q2.vocab);
    const chosen_q = try sc.allocTensor(&.{@intCast(rows)}, .float32);

    var hp_cache: linear_dispatch.ActCache = .{};
    try linear_dispatch.encodeLinear(dev, pcache, enc, h_draft, sel.hidden_projection, s.hp, &hp_cache, s.hp_lin);
    // The head with sums takes at most so many rows at once.
    const max_chunk: u32 = step_kernels.Q2LmHeadPolicy.maxPass1Rows(.hint, true);
    if (rows <= max_chunk) {
        const actual_df2 = df2LmFormFromPass1(.hint, rows, q2.k_dim, true) orelse return error.StepFormMismatch;
        try shadowCheckDf2LmFromTable(sc.form_table, rows, actual_df2);
    }
    var row0: u32 = 0;
    while (row0 < rows) {
        const n: u32 = @min(max_chunk, rows - row0);
        const n_i: i32 = @intCast(n);
        enc.memoryBarrierBuffers();
        try forward_dataflow.encodeQ2LmHeadTopK(
            dev,
            pcache,
            enc,
            try viewAs(try h_draft.advanceBytes(row0 * h_u * 2), &.{ n_i, @intCast(h_u) }, .bfloat16),
            weights.lm_head,
            q2.*,
            res.k,
            try viewAs(try res.cands.advanceBytes(row0 * k * 4), &.{ n_i, @intCast(k) }, .int32),
            try viewAs(try s.unary.advanceBytes(row0 * k * 4), &.{ n_i, @intCast(k) }, .float32),
            nonfinite_flag,
            s.q2,
        );
        row0 += n;
    }
    enc.memoryBarrierBuffers();
    const eff: u32 = rows / res.count;
    const rank: usize = turbonax_dflash2.graphs.SUPPORTED_SELECTOR_RANK;
    const max_sel_batch: u32 = turbonax_dflash2.graphs.SUPPORTED_SAMPLED_MAX_BATCH;
    var b0: u32 = 0;
    while (b0 < res.count) {
        const chunk_b: u32 = @min(max_sel_batch, res.count - b0);
        const cb_i: i32 = @intCast(chunk_b);
        const row0_b: usize = @as(usize, b0) * @as(usize, eff);
        const chunk_rows_i: i32 = @intCast(chunk_b * eff);
        try fc_dispatch.encodeDflash2SampledSelect(
            dev,
            pcache,
            enc,
            sampledSelectSpec(cfg, chunk_b, eff),
            try viewAs(try res.cands.advanceBytes(row0_b * k * 4), &.{ chunk_rows_i, @intCast(k) }, .int32),
            try viewAs(try s.unary.advanceBytes(row0_b * k * 4), &.{ chunk_rows_i, @intCast(k) }, .float32),
            try viewAs(try s.hp.advanceBytes(row0_b * rank * 2), &.{ chunk_rows_i, @intCast(rank) }, .bfloat16),
            sel.predecessor_codebook,
            sel.successor_codebook,
            try viewAs(try sampled.anchor.advanceBytes(@as(usize, b0) * 4), &.{cb_i}, .int32),
            try viewAs(try sampled.inv_temps.advanceBytes(@as(usize, b0) * 4), &.{cb_i}, .float32),
            sampled.fmeta,
            try viewAs(try sampled.seeds.advanceBytes(@as(usize, b0) * 2 * 4), &.{ cb_i, 2 }, .uint32),
            try viewAs(try picks.advanceBytes(row0_b * 4), &.{chunk_rows_i}, .int32),
            try viewAs(try res.probs.advanceBytes(row0_b * k * 4), &.{ chunk_rows_i, @intCast(k) }, .float32),
            try viewAs(try chosen_q.advanceBytes(row0_b * 4), &.{chunk_rows_i}, .float32),
        );
        b0 += chunk_b;
    }
}

/// Complete batched DFlash2 block-parallel draft across `B` requests in ONE encoder:
///   - `draft_ids_gpu [B * uniform_w] i32` enters as `[anchor_k, mask x (W-1)]` per request
///   - runs 5-layer `encodeDraftHiddenBatch` (1x DFlash2 weight read for all `B` requests)
///   - packs the `B * (W - 1)` draft rows, those of the requests with a temperature last (`sampled_opt`), and runs
///     `encodeQ2LmHeadGreedyArgmax` for the others and `encodeSampledDraftHead` for them
///   - scatters drafted token IDs back into `draft_ids_gpu[k * W + 1 .. k * W + W]` on GPU
///   - ZERO host readbacks between draft and verify when fused into the same CommandBuffer!
pub fn encodeDraftBlockBatch(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    all_requests: []const PoolRequest,
    block_groups: []const AttnPoolBlockGroup,
    plan: DraftBatchPlan,
    pos_arr_gpu: qs.Tensor,
    row_pos_gpu: qs.Tensor,
    attn_ml_preinit_opt: ?qs.Tensor,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    trunk_cfg: config.Config,
    draft_ids_gpu: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
    sampled_opt: ?*const SampledDrafts,
) DFlash2Error!void {
    const b_cnt: u32 = @intCast(all_requests.len);
    if (b_cnt == 0 or plan.uniform_w < 2 or plan.total_rows != b_cnt * plan.uniform_w) return error.InvalidShape;
    const cfg = &w.config;
    const h: i32 = @intCast(cfg.hidden_size);
    const h_u: usize = cfg.hidden_size;
    const w_u: u32 = plan.uniform_w;
    const n_draft_each: u32 = w_u - 1;
    const n_sampled: u32 = if (sampled_opt) |s| s.results.count else 0;
    if (n_sampled > b_cnt) return error.InvalidShape;
    // The rows of the requests without a temperature. Those of the others come after them.
    const m_draft: u32 = (b_cnt - n_sampled) * n_draft_each;
    const m_draft_i32: i32 = @intCast(m_draft);
    const m_all_i32: i32 = @intCast(b_cnt * n_draft_each);
    const m_tot_i32: i32 = @intCast(plan.total_rows);
    var packed_at: [MAX_BATCH_REQUESTS]usize = @splat(0);
    {
        var at: usize = 0;
        for (0..b_cnt) |bi| {
            if (if (sampled_opt) |s| s.results.placeOf(bi) else null) |place| {
                packed_at[bi] = b_cnt - n_sampled + place;
            } else {
                packed_at[bi] = at;
                at += 1;
            }
        }
        if (at != b_cnt - n_sampled) return error.InvalidShape;
    }

    const base_off = sc.offset;
    defer sc.rewind(base_off);

    const normed_out = try sc.allocTensor(&.{ m_tot_i32, h }, .bfloat16);
    try encodeDraftHiddenBatch(
        dev,
        pcache,
        enc,
        sc,
        all_requests,
        block_groups,
        plan,
        pos_arr_gpu,
        row_pos_gpu,
        attn_ml_preinit_opt,
        weights,
        w,
        draft_ids_gpu,
        normed_out,
    );

    // Pack the `B * (W - 1)` draft rows (skipping anchor row 0 of each request). Requests that stay neighbours go in one 2D
    // strided `vec16_2d` launch (`normed_out[bi, 1..W, 0..H]` -> `h_all[packed_at[bi], 0..W-1, 0..H]`): ONE launch if all
    // or none of them draw their drafts.
    const h_all = try sc.allocTensor(&.{ m_all_i32, h }, .bfloat16);
    const each_i32: i32 = @intCast(n_draft_each * cfg.hidden_size);
    var from: usize = 0;
    while (from < b_cnt) {
        var end = from + 1;
        while (end < b_cnt and packed_at[end] == packed_at[end - 1] + 1) end += 1;
        const run: i32 = @intCast(end - from);
        var h_src = try normed_out.advanceBytes((from * @as(usize, w_u) + 1) * h_u * 2);
        h_src.ndim = 2;
        h_src.shape = .{ run, each_i32, 0, 0, 0, 0, 0, 0 };
        h_src.strides = .{ @as(i64, w_u) * @as(i64, h), 1, 0, 0, 0, 0, 0, 0 };
        const h_dst = try viewAs(try h_all.advanceBytes(packed_at[from] * @as(usize, n_draft_each) * h_u * 2), &.{ run, each_i32 }, .bfloat16);
        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, h_src, h_dst);
        from = end;
    }
    enc.memoryBarrierBuffers();

    const picks_all = try sc.allocTensor(&.{m_all_i32}, .int32);
    if (sampled_opt) |sampled| {
        const m_sampled: i32 = @intCast(n_sampled * n_draft_each);
        try encodeSampledDraftHead(
            dev,
            pcache,
            enc,
            sc,
            weights,
            w,
            try viewAs(try h_all.advanceBytes(@as(usize, m_draft) * h_u * 2), &.{ m_sampled, h }, .bfloat16),
            sampled,
            try viewAs(try picks_all.advanceBytes(@as(usize, m_draft) * 4), &.{m_sampled}, .int32),
            nonfinite_flag,
        );
        // Both heads use the same scratch.
        if (m_draft > 0) enc.memoryBarrierBuffers();
    }

    // Batched LM head greedy argmax over the rows of the requests without a temperature.
    const h_draft = if (m_draft == 0) h_all else try viewAs(h_all, &.{ m_draft_i32, h }, .bfloat16);
    const picks_flat = if (m_draft == 0) picks_all else try viewAs(picks_all, &.{m_draft_i32}, .int32);
    if (m_draft == 0) {
        // Every request draws its drafts.
    } else if ((weights.lm_head == .hint8 or weights.lm_head == .hint_v2) and weights.lm_head_q2 != null) {
        const q2 = &weights.lm_head_q2.?;
        const k32 = forward_dataflow.q2RerankK32Enabled();
        const max_chunk: u32 = step_kernels.Q2LmHeadPolicy.maxPass1Rows(.hint, true);
        if (m_draft <= max_chunk) {
            const actual_df2 = df2LmFormFromPass1(.hint, m_draft, q2.k_dim, k32) orelse return error.StepFormMismatch;
            try shadowCheckDf2LmFromTable(sc.form_table, m_draft, actual_df2);
        }
        const sc_rows: i32 = @intCast(@min(m_draft, max_chunk));
        const q2_sc = try allocQ2Scratch(sc, sc_rows, h, q2.vocab, k32, k32);
        try forward_dataflow.encodeQ2LmHeadGreedyArgmax(
            dev,
            pcache,
            enc,
            h_draft,
            weights.lm_head,
            q2.*,
            picks_flat,
            nonfinite_flag,
            q2_sc,
        );
    } else if (model_weights.isAffineQ6G64(weights.lm_head) and weights.lm_head_q2 != null and m_draft <= forward_dataflow.OQ4E_Q2_LM_HEAD_BATCH_MAX_M) {
        const q2 = &weights.lm_head_q2.?;
        if (m_draft <= forward_dataflow.OQ4E_Q2_LM_HEAD_MAX_M) {
            const actual_df2 = df2LmFormFromPass1(.oq4e, m_draft, q2.k_dim, false) orelse return error.StepFormMismatch;
            try shadowCheckDf2LmFromTable(sc.form_table, m_draft, actual_df2);
        }
        const nf = nonfinite_flag orelse try sc.allocTensor(&.{1}, .uint32);
        const sc_rows: i32 = @intCast(@min(m_draft, forward_dataflow.OQ4E_Q2_LM_HEAD_MAX_M));
        const q2_sc = try allocQ2Scratch(sc, sc_rows, h, q2.vocab, false, false);
        try forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
            dev,
            pcache,
            enc,
            h_draft,
            weights.lm_head.affine,
            q2.*,
            picks_flat,
            nf,
            q2_sc,
        );
    } else {
        const is_hint_lm = weights.lm_head == .hint8 or weights.lm_head == .hint_v2;
        const s = try allocFullHeadScratch(sc, m_draft_i32, h, trunk_cfg.vocab_size, is_hint_lm);
        var lm_cache: linear_dispatch.ActCache = .{};
        const use_direct_f32 = weights.lm_head == .hint_v2 and
            !linear_dispatch.hintV2UsesMainGemv(m_draft, @intCast(trunk_cfg.vocab_size), @intCast(h), .bfloat16) and
            linear_dispatch.hintV2UsesMainGemv(m_draft, @intCast(trunk_cfg.vocab_size), @intCast(h), .float32);
        if (use_direct_f32) {
            try linear_dispatch.encodeLinear(dev, pcache, enc, h_draft, weights.lm_head, s.lm_f32, &lm_cache, s.lin);
            enc.memoryBarrierBuffers();
        } else {
            try linear_dispatch.encodeLinear(dev, pcache, enc, h_draft, weights.lm_head, s.lm_bf16, &lm_cache, s.lin);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.cast(dev, pcache.raw, enc, s.lm_bf16, s.lm_f32);
            enc.memoryBarrierBuffers();
        }
        const nf = nonfinite_flag orelse try sc.allocTensor(&.{1}, .uint32);
        _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(dev, pcache.raw, enc, .{
            .logits = s.lm_f32,
            .part_val = s.part_val,
            .part_idx = s.part_idx,
            .out_ids = picks_flat,
            .nonfinite_flag = nf,
            .dst_offset = 0,
            .suppress_mask = weights.suppressMaskGpuOpt(),
        });
    }
    enc.memoryBarrierBuffers();

    // Scatter drafted token IDs into `draft_ids_gpu[bi * W + 1 .. bi * W + W]` concurrently,
    // leaving `draft_ids_gpu[bi * W + 0] == anchor_bi` intact for direct verify consumption.
    for (0..b_cnt) |bi| {
        const src_off: usize = packed_at[bi] * @as(usize, n_draft_each) * 4;
        const dst_off: usize = (bi * @as(usize, w_u) + 1) * 4;
        const src_v = try viewAs(try picks_all.advanceBytes(src_off), &.{@intCast(n_draft_each)}, .int32);
        const dst_v = try viewAs(try draft_ids_gpu.advanceBytes(dst_off), &.{@intCast(n_draft_each)}, .int32);
        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, src_v, dst_v);
    }
    enc.memoryBarrierBuffers();
}

/// Scratch bytes for batched `encodeDraftBlockBatch` up to `max_total_rows` rows (`B * W`).
pub fn maxDraftBatchScratchBytes(cfg: DFlash2Config, forms: ScratchForms, vocab: u32, max_total_rows: u32, has_q2: bool) u64 {
    if (max_total_rows < 2) return 0;
    const h: i32 = @intCast(cfg.hidden_size);
    var splits: u32 = @max(2, defaultAttnSplitWant());
    for (2..cfg.sliding_window + MAX_BLOCK_SIZE + 1) |keys| {
        const sp = turbonax_dflash2.planAttnSplits(@intCast(keys), 0) catch continue;
        splits = @max(splits, sp.splits);
    }
    var sc = ScratchCursor.initPlan();
    const m: i32 = @intCast(max_total_rows);
    _ = sc.allocTensor(&.{ m, h }, .bfloat16) catch unreachable; // normed_out
    const base = sc.save();
    _ = allocHiddenScratch(&sc, &cfg, forms, max_total_rows, splits) catch unreachable;
    if (cfg.conv_kernel_size > 0) _ = sc.allocTensor(&.{ m, 4 }, .uint32) catch unreachable; // conv_req_table
    sc.rewind(base);
    _ = sc.allocTensor(&.{ m, h }, .bfloat16) catch unreachable; // h_draft
    _ = sc.allocTensor(&.{m}, .int32) catch unreachable; // picks_flat
    const head_base = sc.save();
    if (has_q2 and max_total_rows <= step_kernels.Q2LmHeadPolicy.MAX_CHUNKED_BATCH_ROWS) {
        const max_p1 = step_kernels.Q2LmHeadPolicy.maxPass1Rows(.hint, true);
        const q2_rows: i32 = @intCast(@min(max_total_rows, max_p1));
        const k32 = forward_dataflow.q2RerankK32Enabled();
        _ = allocQ2Scratch(&sc, q2_rows, h, vocab, k32, k32) catch unreachable;
    } else {
        _ = allocFullHeadScratch(&sc, m, h, vocab, true) catch unreachable;
    }
    sc.rewind(head_base);
    _ = allocSelectorScratch(&sc, &cfg, forms, m, vocab) catch unreachable;
    _ = sc.allocTensor(&.{m}, .float32) catch unreachable; // chosen_q
    // Host-staged tables (`pos_arr`, `row_pos`, `req_table`, `attn_meta`, optional `attn_ml_preinit`), and the
    // candidates and probabilities of drawn drafts (`SampledDrafts`).
    const extra_tables: u64 = @as(u64, max_total_rows) * (64 + 32 + 8 * MAX_SELECTOR_TOP_K) + @as(u64, splits) * @as(u64, max_total_rows) * @as(u64, cfg.num_attention_heads) * 8 + 4096;
    return std.mem.alignForward(u64, sc.high_water + extra_tables, 4096);
}

/// Encodes one DFlash2 candidate-selector forward (`[anchor, mask x (q_len-1)]` ->
/// `out_cands_i32 [(q_len - 1) * k_sel]` and `out_probs_f32 [(q_len - 1) * k_sel * k_sel]`)
/// directly into an open `qs.Encoder` (zero mid-step drain).
///
/// Overlaps `hp = h_draft @ sel.hidden_projection` concurrently behind the 248K Q2-G64 + HINT8
/// Top-K LM-Head wave before running `turbonax_dflash2.encodeEdgesProbsWithPso`.
/// Strictly READ-ONLY on `slot` (`k_rings`, `v_rings`) and trunk state!
/// Encodes the selector head (`hidden_projection` + concurrent 248K `encodeQ2LmHeadTopK` +
/// `edges_probs`) given `[q_len - 1, H] bf16` `h_draft` from `encodeDraftHidden`.
pub fn encodeDraftSelectorHead(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    trunk_cfg: config.Config,
    draft_ids_gpu: qs.Tensor,
    h_draft: qs.Tensor,
    q_len: u32,
    out_cands_i32: qs.Tensor,
    out_probs_f32: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
) DFlash2Error!void {
    return encodeDraftSelectorHeadWithConfig(
        dev,
        pcache,
        enc,
        sc,
        weights,
        w,
        trunk_cfg,
        draft_ids_gpu,
        h_draft,
        q_len,
        out_cands_i32,
        out_probs_f32,
        nonfinite_flag,
        configuredSelector(),
    );
}

/// Optional barrier-free overlap callbacks invoked across the 3 selector-head waves
/// (Pass-1 Q2 LM-head, Pass-2 7-TG rerank, and `edges_probs`) so independent commit work
/// (`10x QSA pool+tail`, `30x GDN replay`) runs concurrently without stalling `DFlash2` start.
pub const SelectorOverlapHooks = struct {
    ctx: ?*anyopaque = null,
    /// Runs after `quant_hint8_rot_f16` barrier, BEFORE `q2_g64_nax_smallm_lse1` (zero barrier).
    during_pass1: ?*const fn (ctx: *anyopaque, enc: *qs.Encoder) forward_dataflow.DataflowError!void = null,
    /// Runs concurrently with `q2_top32_rerank_blk_lse` + `argmax_finite_f32_stage1` (zero barrier).
    during_pass2: ?*const fn (ctx: *anyopaque, enc: *qs.Encoder) forward_dataflow.DataflowError!void = null,
    /// Runs concurrently with `edges_probs` (zero barrier).
    during_edges: ?*const fn (ctx: *anyopaque, enc: *qs.Encoder) forward_dataflow.DataflowError!void = null,
};

pub fn encodeDraftSelectorHeadWithConfig(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    trunk_cfg: config.Config,
    draft_ids_gpu: qs.Tensor,
    h_draft: qs.Tensor,
    q_len: u32,
    out_cands_i32: qs.Tensor,
    out_probs_f32: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
    selector_cfg: SelectorConfig,
) DFlash2Error!void {
    return encodeDraftSelectorHeadWithOverlap(
        dev,
        pcache,
        enc,
        sc,
        weights,
        w,
        trunk_cfg,
        draft_ids_gpu,
        h_draft,
        q_len,
        out_cands_i32,
        out_probs_f32,
        nonfinite_flag,
        selector_cfg,
        .{},
    );
}

pub fn encodeDraftSelectorHeadWithOverlap(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    trunk_cfg: config.Config,
    draft_ids_gpu: qs.Tensor,
    h_draft: qs.Tensor,
    q_len: u32,
    out_cands_i32: qs.Tensor,
    out_probs_f32: qs.Tensor,
    nonfinite_flag: ?qs.Tensor,
    selector_cfg: SelectorConfig,
    hooks: SelectorOverlapHooks,
) DFlash2Error!void {
    const sel = w.selector orelse return error.UnsupportedDFlash2Geometry;
    if ((weights.lm_head != .hint8 and weights.lm_head != .hint_v2) or weights.lm_head_q2 == null) return error.UnsupportedDFlash2Geometry;
    const cfg = &w.config;
    const k_sel = selectorTopK(cfg);
    const k_sel_i32: i32 = @intCast(k_sel);
    const n_draft: u32 = q_len - 1;
    const n_draft_i32: i32 = @intCast(n_draft);
    const rk_i32: i32 = @intCast(n_draft * k_sel);
    const rkk_i32: i32 = @intCast(n_draft * k_sel * k_sel);

    const base_off = sc.offset;
    defer sc.rewind(base_off);

    const q2 = &weights.lm_head_q2.?;
    const s = try allocSelectorScratch(sc, cfg, .of(w), n_draft_i32, q2.vocab);
    const hp = s.hp;
    const unary_2d = s.unary;
    const cands_2d = try viewAs(out_cands_i32, &.{ n_draft_i32, k_sel_i32 }, .int32);
    const cands_1d = try viewAs(out_cands_i32, &.{rk_i32}, .int32);
    const unary_1d = try viewAs(unary_2d, &.{rk_i32}, .float32);
    const anchor_1d = try viewAs(draft_ids_gpu, &.{1}, .int32);
    const probs_1d = try viewAs(out_probs_f32, &.{rkk_i32}, .float32);

    // Real RadixArk DFlash2 checkpoints keep `hidden_projection` in BF16 (1 barrier-free launch,
    // `s.hp_lin.affine_splitk_scratch == null`). Deferring it into `before_pass1` (AFTER
    // `quant_hint8_rot_f16`'s barrier, BEFORE `q2_g64_nax_smallm_lse1`) lets `hidden_projection`
    // truly overlap the ~210 us Q2 LM-head instead of blocking `BAR D_H1`.
    const hp_is_single_launch = sel.hidden_projection == .bf16 and s.hp_lin.affine_splitk_scratch == null;
    if (!hp_is_single_launch) {
        var hp_cache: linear_dispatch.ActCache = .{};
        try linear_dispatch.encodeLinear(dev, pcache, enc, h_draft, sel.hidden_projection, hp, &hp_cache, s.hp_lin);
    }

    const Pass1Ctx = struct {
        dev: qs.Device,
        pcache: fc_dispatch.FcCache,
        h_draft: qs.Tensor,
        hp_weight: model_weights.LinearTensor,
        hp_out: qs.Tensor,
        hp_lin: linear_dispatch.LinearScratch,
        run_hp: bool,
        hooks: SelectorOverlapHooks,

        fn onBeforePass1(raw_ctx: *anyopaque, e: *qs.Encoder) forward_dataflow.DataflowError!void {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx));
            if (self.hooks.during_pass1) |f| try f(self.hooks.ctx.?, e);
            if (self.run_hp) {
                var hp_cache: linear_dispatch.ActCache = .{};
                try linear_dispatch.encodeLinear(self.dev, self.pcache, e, self.h_draft, self.hp_weight, self.hp_out, &hp_cache, self.hp_lin);
            }
        }
    };
    var p1_ctx: Pass1Ctx = .{
        .dev = dev,
        .pcache = pcache,
        .h_draft = h_draft,
        .hp_weight = sel.hidden_projection,
        .hp_out = hp,
        .hp_lin = s.hp_lin,
        .run_hp = hp_is_single_launch,
        .hooks = hooks,
    };
    const need_p1_hook = hp_is_single_launch or hooks.during_pass1 != null;

    try forward_dataflow.encodeQ2LmHeadTopKWithOverlap(
        dev,
        pcache,
        enc,
        h_draft,
        weights.lm_head,
        q2.*,
        k_sel,
        cands_2d,
        unary_2d,
        nonfinite_flag,
        s.q2,
        .{
            .ctx = @ptrCast(&p1_ctx),
            .before_pass1 = if (need_p1_hook) Pass1Ctx.onBeforePass1 else null,
            .during_pass2 = if (hooks.during_pass2 != null) struct {
                fn call(raw_ctx: *anyopaque, e: *qs.Encoder) forward_dataflow.DataflowError!void {
                    const self: *Pass1Ctx = @ptrCast(@alignCast(raw_ctx));
                    try self.hooks.during_pass2.?(self.hooks.ctx.?, e);
                }
            }.call else null,
        },
    );
    enc.memoryBarrierBuffers();

    const ep_pso = try pcache.raw.getOrCompileBundle(dev, turbonax_dflash2.edges_probs_bundle);
    try turbonax_dflash2.encodeEdgesProbsWithPso(
        enc,
        ep_pso,
        .{
            .r = n_draft,
            .k_sel = k_sel,
            .vocab_size = trunk_cfg.vocab_size,
            .true_mass = selector_cfg.calib.true_mass,
        },
        cands_1d,
        unary_1d,
        hp,
        sel.predecessor_codebook,
        sel.successor_codebook,
        anchor_1d,
        probs_1d,
    );
    if (hooks.during_edges) |f| try f(hooks.ctx.?, enc);
}

pub fn encodeDraftSelector(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    host_q_pos: qs.Tensor,
    host_attn_meta: qs.Tensor,
    attn_plan: DraftAttnPlan,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    trunk_cfg: config.Config,
    slot: *const DFlash2SlotState,
    draft_ids_gpu: qs.Tensor, // [q_len] i32: row 0 = anchor, rows 1..q_len-1 = mask_token_id
    q_len: u32,
    out_cands_i32: qs.Tensor, // [(q_len - 1) * k_sel] i32
    out_probs_f32: qs.Tensor, // [(q_len - 1) * k_sel * k_sel] f32
    nonfinite_flag: ?qs.Tensor,
) DFlash2Error!void {
    return encodeDraftSelectorWithConfig(
        dev,
        pcache,
        enc,
        sc,
        host_q_pos,
        host_attn_meta,
        attn_plan,
        weights,
        w,
        trunk_cfg,
        slot,
        draft_ids_gpu,
        q_len,
        out_cands_i32,
        out_probs_f32,
        nonfinite_flag,
        configuredSelector(),
    );
}

pub fn encodeDraftSelectorWithConfig(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    host_q_pos: qs.Tensor,
    host_attn_meta: qs.Tensor,
    attn_plan: DraftAttnPlan,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    trunk_cfg: config.Config,
    slot: *const DFlash2SlotState,
    draft_ids_gpu: qs.Tensor, // [q_len] i32: row 0 = anchor, rows 1..q_len-1 = mask_token_id
    q_len: u32,
    out_cands_i32: qs.Tensor, // [(q_len - 1) * k_sel] i32
    out_probs_f32: qs.Tensor, // [(q_len - 1) * k_sel * k_sel] f32
    nonfinite_flag: ?qs.Tensor,
    selector_cfg: SelectorConfig,
) DFlash2Error!void {
    return encodeDraftSelectorWithOverlap(
        dev,
        pcache,
        enc,
        sc,
        host_q_pos,
        host_attn_meta,
        attn_plan,
        weights,
        w,
        trunk_cfg,
        slot,
        draft_ids_gpu,
        q_len,
        out_cands_i32,
        out_probs_f32,
        nonfinite_flag,
        selector_cfg,
        .{},
    );
}

pub fn encodeDraftSelectorWithOverlap(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: *ScratchCursor,
    host_q_pos: qs.Tensor,
    host_attn_meta: qs.Tensor,
    attn_plan: DraftAttnPlan,
    weights: *const model_weights.LoadedQwen4Weights,
    w: *const DFlash2Weights,
    trunk_cfg: config.Config,
    slot: *const DFlash2SlotState,
    draft_ids_gpu: qs.Tensor, // [q_len] i32: row 0 = anchor, rows 1..q_len-1 = mask_token_id
    q_len: u32,
    out_cands_i32: qs.Tensor, // [(q_len - 1) * k_sel] i32
    out_probs_f32: qs.Tensor, // [(q_len - 1) * k_sel * k_sel] f32
    nonfinite_flag: ?qs.Tensor,
    selector_cfg: SelectorConfig,
    hooks: SelectorOverlapHooks,
) DFlash2Error!void {
    if (w.selector == null) return error.UnsupportedDFlash2Geometry;
    if ((weights.lm_head != .hint8 and weights.lm_head != .hint_v2) or weights.lm_head_q2 == null) return error.UnsupportedDFlash2Geometry;
    if (q_len < 2 or q_len > MAX_BLOCK_SIZE) return error.InvalidShape;

    const cfg = &w.config;
    if (cfg.selector_rank != turbonax_dflash2.graphs.SUPPORTED_SELECTOR_RANK) {
        return error.UnsupportedDFlash2Geometry;
    }

    const h: i32 = @intCast(cfg.hidden_size);
    const m: i32 = @intCast(q_len);

    const base_off = sc.offset;
    defer sc.rewind(base_off);

    const normed_out = try sc.allocTensor(&.{ m, h }, .bfloat16);
    const h_draft = try encodeDraftHidden(
        dev,
        pcache,
        enc,
        sc,
        host_q_pos,
        host_attn_meta,
        attn_plan,
        weights,
        w,
        slot,
        draft_ids_gpu,
        q_len,
        normed_out,
    );

    try encodeDraftSelectorHeadWithOverlap(
        dev,
        pcache,
        enc,
        sc,
        weights,
        w,
        trunk_cfg,
        draft_ids_gpu,
        h_draft,
        q_len,
        out_cands_i32,
        out_probs_f32,
        nonfinite_flag,
        selector_cfg,
        hooks,
    );
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "drafter_dflash2: DFlash2Config.parseFromJson parses Qwen4-35B-A3B-Dflash2 schema and tap shift" {
    const testing = std.testing;
    const json =
        \\{
        \\  "hidden_size": 2048,
        \\  "vocab_size": 248320,
        \\  "num_hidden_layers": 5,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "intermediate_size": 6144,
        \\  "sliding_window": 2048,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_parameters": { "rope_theta": 10000000.0 },
        \\  "rope_is_neox_style": true,
        \\  "is_causal": true,
        \\  "dflash_config": {
        \\    "block_size": 8,
        \\    "mask_token_id": 248077,
        \\    "target_layer_ids": [19, 23, 27, 31, 35],
        \\    "conv_kernel_size": 2,
        \\    "conv_group_size": 16,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 16
        \\  }
        \\}
    ;
    var refusal: model_weights.Refusal = .{};
    const cfg = try DFlash2Config.parseFromJson(testing.allocator, json, &refusal);
    try testing.expectEqual(@as(u32, 2048), cfg.hidden_size);
    try testing.expectEqual(@as(u32, 5), cfg.num_hidden_layers);
    try testing.expectEqual(@as(u32, 7), cfg.draftCount());
    try testing.expectEqual(@as(u32, 248077), cfg.mask_token_id);
    try testing.expect(cfg.is_causal);
    try cfg.validateTrunkLayers(40, 1, &refusal);

    const tap = cfg.toTapSpec(.attn_mix, 1, 2048, &.{});
    try testing.expectEqual(@as(?usize, 0), tap.capturesLayer(20));
    try testing.expectEqual(@as(?usize, 4), tap.capturesLayer(36));
    try testing.expectEqual(@as(?usize, null), tap.capturesLayer(19));

    const qd_cfg = cfg.toQuickDraftConfig(8);
    try testing.expectEqual(@as(u16, 8), qd_cfg.block_size);
    try testing.expectEqual(@as(i32, 248077), qd_cfg.mask_token_id);
    try testing.expect(qd_cfg.is_causal);
}

test "drafter_dflash2: rings with a gap are not complete, also if they end at the right token" {
    const testing = std.testing;
    var st: DFlash2SlotState = .{ .ring_cap = 16, .sliding_window = 16 };
    const fill = struct {
        fn rows(s: *DFlash2SlotState, n: u32) !void {
            s.commitAppendPlan(try s.planAppend(n));
        }
    }.rows;

    try testing.expect(st.completeAt(0));
    try fill(&st, 10);
    try testing.expect(st.completeAt(10));
    try testing.expect(!st.completeAt(11));
    // The rows of a prompt that still wait count, if they join the rings.
    st.pending_append_first_pos = 10;
    st.pending_append_rows = 5;
    try testing.expect(st.completeAt(15));
    st.pending_append_first_pos = 12;
    try testing.expect(!st.completeAt(17));
    // Alone they are enough if they fill the window.
    st.pending_append_rows = 16;
    try testing.expect(st.completeAt(28));
    st.pending_append_rows = 0;
    st.pending_append_first_pos = 0;

    // The token at 10 is missing, and the rings start again after it.
    st.reset();
    st.base_pos = 11;
    for (12..27) |kv_pos| {
        try fill(&st, 1);
        try testing.expectEqual(@as(u32, @intCast(kv_pos)), st.absLen());
        try testing.expect(!st.completeAt(@intCast(kv_pos)));
    }
    // Now the window does not reach back to the gap.
    try fill(&st, 1);
    try testing.expect(st.completeAt(27));
}

test "drafter_dflash2: DFlash2SlotState circular ring write + sliding-window eviction + planDraftAttn" {
    const testing = std.testing;
    var st: DFlash2SlotState = .{
        .ring_cap = 16,
        .sliding_window = 16,
    };

    const p1 = try st.planAppend(10);
    try testing.expectEqual(@as(u32, 0), p1.write_start);
    try testing.expectEqual(@as(u32, 10), p1.first_len);
    try testing.expectEqual(@as(u32, 0), p1.wrap_len);
    try testing.expectEqual(@as(u32, 0), p1.evicted);
    st.commitAppendPlan(p1);
    try testing.expectEqual(@as(u32, 10), st.absLen());

    const p2 = try st.planAppend(8);
    try testing.expectEqual(@as(u32, 10), p2.write_start);
    try testing.expectEqual(@as(u32, 6), p2.first_len);
    try testing.expectEqual(@as(u32, 2), p2.wrap_len);
    try testing.expectEqual(@as(u32, 2), p2.evicted);
    try testing.expectEqual(@as(u32, 2), p2.next_head);
    try testing.expectEqual(@as(u32, 16), p2.next_ctx_len);
    try testing.expectEqual(@as(u32, 2), p2.next_base_pos);
    st.commitAppendPlan(p2);
    try testing.expectEqual(@as(u32, 18), st.absLen());

    const p3 = try st.planAppend(40);
    try testing.expectEqual(@as(u32, 16), p3.first_len + p3.wrap_len);
    try testing.expectEqual(@as(u32, 40), p3.evicted);
    st.commitAppendPlan(p3);
    try testing.expectEqual(@as(u32, 58), st.absLen());
    try testing.expectEqual(@as(u32, 16), st.ctx_len);

    // Empty ring -> planDraftAttn yields eff_ctx_len=0, splits=2 (single-pass attn_part_sp retired)
    const ap = try planDraftAttn(&st, 58, 8, 16);
    try testing.expectEqual(@as(u32, 0), ap.eff_ctx_len);
    try testing.expectEqual(@as(u32, 2), ap.splits);
}

test "drafter_dflash2: SelectorConfig defaults, useSelectorTree, and encodeDraftSelector type contract" {
    const testing = std.testing;
    const def: SelectorConfig = .{};
    try testing.expectEqual(@as(u16, 8), def.budget.max_nodes);
    try testing.expectEqual(@as(u16, 3), def.budget.max_children);
    try testing.expectEqual(@as(u16, 3), def.budget.min_nodes);
    try testing.expectApproxEqAbs(@as(f32, 1.40), def.budget.step_cost_ms, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 7.5), def.budget.base_cost_ms, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), def.calib.slope, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), def.calib.decay, 1e-6);
    try testing.expect(!def.calib.true_mass);

    var dummy_w: DFlash2Weights = .{
        .allocator = testing.allocator,
        .config = .{},
        .fc = undefined,
        .hidden_norm = undefined,
        .norm = undefined,
        .layers = &.{},
        .selector = null,
    };
    try testing.expect(!useSelectorTree(&dummy_w));

    _ = &configuredSelector;
    _ = &encodeDraftBlock;
    _ = &encodeDraftSelector;
}

test "drafter_dflash2: [review-fix] failed Q4 job frees arena exactly once (B1)" {
    const testing = std.testing;
    const State = struct {
        holds: isize = 1,
        deinit_calls: usize = 0,
        out_deinit_calls: usize = 0,
    };
    const MockArena = struct {
        st: *State,
        pub fn deinit(self: *@This()) void {
            self.st.holds -= 1;
            self.st.deinit_calls += 1;
        }
    };
    const MockOut = struct {
        st: *State,
        arena: ?MockArena = null,
        pub fn deinit(self: *@This()) void {
            self.st.out_deinit_calls += 1;
            if (self.arena) |*a| {
                a.deinit();
                self.arena = null;
            }
        }
    };
    const LoadOk = struct {
        st: *State,
        fn run(self: @This(), _: *MockArena) !MockOut {
            return .{ .st = self.st };
        }
    };
    const LoadFail = struct {
        fn run(_: @This(), _: *MockArena) anyerror!MockOut {
            return error.OutOfMemory;
        }
    };
    const PostFail = struct {
        fn run(_: @This()) anyerror!void {
            return error.DFlash2WeightsNotFound;
        }
    };
    const PostOk = struct {
        fn run(_: @This()) anyerror!void {}
    };

    // Case 1: failure during Q4 jobs AFTER arena moved into `out` -> freed exactly once via `out.deinit()`.
    var st1: State = .{};
    try testing.expectError(
        error.DFlash2WeightsNotFound,
        finalizeArenaLoad(MockArena, MockOut, .{ .st = &st1 }, LoadOk{ .st = &st1 }, PostFail{}),
    );
    try testing.expectEqual(@as(isize, 0), st1.holds);
    try testing.expectEqual(@as(usize, 1), st1.deinit_calls);
    try testing.expectEqual(@as(usize, 1), st1.out_deinit_calls);

    // Case 2: failure during loadWeightsWithSink BEFORE ownership move -> freed exactly once via local `arena.deinit()`.
    var st2: State = .{};
    try testing.expectError(
        error.OutOfMemory,
        finalizeArenaLoad(MockArena, MockOut, .{ .st = &st2 }, LoadFail{}, PostOk{}),
    );
    try testing.expectEqual(@as(isize, 0), st2.holds);
    try testing.expectEqual(@as(usize, 1), st2.deinit_calls);
    try testing.expectEqual(@as(usize, 0), st2.out_deinit_calls);

    // Case 3: success path -> hold stays 1 until caller calls `out.deinit()`.
    var st3: State = .{};
    var ok = try finalizeArenaLoad(MockArena, MockOut, .{ .st = &st3 }, LoadOk{ .st = &st3 }, PostOk{});
    try testing.expectEqual(@as(isize, 1), st3.holds);
    ok.deinit();
    try testing.expectEqual(@as(isize, 0), st3.holds);
    try testing.expectEqual(@as(usize, 1), st3.deinit_calls);
}

test "drafter_dflash2: planFromDir accepts trunk_layers and layer_shift instead of hardcoding 0 (#68 item 7d)" {
    const testing = std.testing;
    const cfg = withServedSizes(.{});
    var refusal: model_weights.Refusal = .{};
    try testing.expectError(error.ConfigRefused, cfg.validateTrunkLayers(0, 0, &refusal));
    try testing.expectError(error.ConfigRefused, cfg.validateTrunkLayers(35, 0, &refusal));
    try testing.expectEqualStrings("config.json: target_layer_ids[4] is 35, it must be from 0 to 34 for a model of 35 layers", refusal.slice());
    try testing.expectError(error.ConfigRefused, cfg.validateTrunkLayers(40, -20, &refusal));
    try testing.expectEqualStrings("config.json: target_layer_ids[0] is 19, it must be from 20 to 59 for a model of 40 layers", refusal.slice());
    try cfg.validateTrunkLayers(40, 0, &refusal);

    try testing.expectError(
        error.DFlash2DirNotFound,
        planFromDir(testing.allocator, "/nonexistent-dflash2-dir", .hint8, false, 40, 248320, 0, null),
    );
}

test "drafter_dflash2 (#411): a vocabulary or a mask token that does not fit the model is refused with its key" {
    const max_i32 = std.math.maxInt(i32);
    for ([_]struct { json: []const u8, trunk_vocab: u32, why: ?[]const u8 }{
        .{ .json = "{\"dflash_config\":{\"mask_token_id\":512}}", .trunk_vocab = 513, .why = null },
        .{ .json = "{\"dflash_config\":{\"mask_token_id\":512}}", .trunk_vocab = 512, .why = "dflash_config.mask_token_id is 512, it must be from 0 to 511, a token of the model" },
        .{ .json = "{\"vocab_size\":513,\"mask_token_id\":0}", .trunk_vocab = 513, .why = null },
        .{ .json = "{\"vocab_size\":512,\"mask_token_id\":0}", .trunk_vocab = 513, .why = "vocab_size is 512, it must be at least 513, the vocabulary of the model" },
        .{ .json = "{\"vocab_size\":4000000000,\"mask_token_id\":2147483647}", .trunk_vocab = 4_000_000_000, .why = null },
        .{ .json = "{\"vocab_size\":4000000000,\"mask_token_id\":2147483648}", .trunk_vocab = 4_000_000_000, .why = std.fmt.comptimePrint("mask_token_id is 2147483648, it must be from 0 to {d}, a token of the model", .{max_i32}) },
    }) |c| {
        var refusal: model_weights.Refusal = .{};
        const cfg = try DFlash2Config.parseFromJson(std.testing.allocator, c.json, &refusal);
        const result = cfg.validateVocab(c.trunk_vocab, &refusal);
        const why = c.why orelse {
            try result;
            continue;
        };
        try std.testing.expectError(error.ConfigRefused, result);
        try std.testing.expectEqualStrings(why, refusal.slice()["config.json: ".len..]);
    }
}

test "drafter_dflash2: device attn_meta formula matches planAppend + planDraftAttn across k_commit and ring states (#274 B2)" {
    const testing = std.testing;
    const want = defaultAttnSplitWant();
    var dummy_ring: [1]qs.Tensor = .{undefined};

    const RingCfg = struct { ring_cap: u32, sw: u32 };
    const cfgs = [_]RingCfg{
        .{ .ring_cap = 32, .sw = 32 },
        .{ .ring_cap = 64, .sw = 64 },
        .{ .ring_cap = 512, .sw = 512 },
        .{ .ring_cap = 1024, .sw = 512 },
        .{ .ring_cap = 2048, .sw = 2048 },
        .{ .ring_cap = 4096, .sw = 4096 },
    };

    for (cfgs) |rc| {
        const states = [_]struct { head: u32, ctx_len: u32, base_pos: u32 }{
            .{ .head = 0, .ctx_len = 0, .base_pos = 0 }, // empty ring
            .{ .head = 0, .ctx_len = 17, .base_pos = 0 }, // mid-fill, no skip
            .{ .head = 0, .ctx_len = rc.sw - 3, .base_pos = 0 }, // crosses sliding_window wrap & skip
            .{ .head = 0, .ctx_len = rc.sw, .base_pos = 0 }, // exact full, skip = 1
            .{ .head = rc.ring_cap - 5, .ctx_len = rc.sw, .base_pos = 1000 }, // wrapped head + eviction + skip > 0
            .{ .head = rc.ring_cap - 2, .ctx_len = rc.sw - 1, .base_pos = 4096 }, // wrapped head + boundary
        };
        for (states) |st| {
            for ([_]u32{ 2, 5, 8 }) |q_len| {
                for (1..9) |kc_us| {
                    const kc: u32 = @intCast(kc_us);
                    var ds: DFlash2SlotState = .{
                        .k_rings = &dummy_ring,
                        .v_rings = &dummy_ring,
                        .ring_cap = rc.ring_cap,
                        .sliding_window = rc.sw,
                        .head = st.head,
                        .ctx_len = st.ctx_len,
                        .base_pos = st.base_pos,
                    };
                    const pl = try ds.planAppend(kc);
                    ds.commitAppendPlan(pl);
                    const expected = try planDraftAttn(&ds, ds.absLen(), q_len, rc.sw);
                    const got = computeDeviceDraftAttnMeta(
                        st.head,
                        st.ctx_len,
                        st.base_pos,
                        rc.ring_cap,
                        rc.sw,
                        q_len,
                        kc,
                        want,
                    );
                    try testing.expectEqual(@as(i32, @intCast(ds.absLen())), got.q_pos);
                    try testing.expectEqualSlices(i32, &expected.meta, &got.meta);
                }
            }
        }
    }
}

test "drafter_dflash2: planAttnPoolReqMeta & planDraftBatch match solo planDraftAttn and detect mixed block splits" {
    const testing = std.testing;
    var dummy_ring: [1]qs.Tensor = .{undefined};
    const ds_short: DFlash2SlotState = .{
        .k_rings = &dummy_ring,
        .v_rings = &dummy_ring,
        .ring_cap = 2048,
        .sliding_window = 2048,
        .head = 0,
        .ctx_len = 16,
        .base_pos = 0,
    };
    const ds_long: DFlash2SlotState = .{
        .k_rings = &dummy_ring,
        .v_rings = &dummy_ring,
        .ring_cap = 2048,
        .sliding_window = 2048,
        .head = 512,
        .ctx_len = 2048,
        .base_pos = 14336,
    };

    const m_short = planAttnPoolReqMeta(&ds_short, ds_short.absLen(), 2048);
    const solo_short = try planDraftAttn(&ds_short, ds_short.absLen(), 3, 2048);
    try testing.expectEqual(@as(u32, @intCast(solo_short.meta[0])), m_short.ctx_start);
    try testing.expectEqual(@as(u32, @intCast(solo_short.meta[1])), m_short.eff_ctx_len);

    const m_long = planAttnPoolReqMeta(&ds_long, ds_long.absLen(), 2048);
    const solo_long = try planDraftAttn(&ds_long, ds_long.absLen(), 3, 2048);
    try testing.expectEqual(@as(u32, @intCast(solo_long.meta[0])), m_long.ctx_start);
    try testing.expectEqual(@as(u32, @intCast(solo_long.meta[1])), m_long.eff_ctx_len);

    const req0 = [_]PoolRequest{.{ .place = 0, .row0 = 0, .rows = 3, .pos = 16 }};
    const req1 = [_]PoolRequest{.{ .place = 0, .row0 = 3, .rows = 3, .pos = 16384 }};
    const metas0 = [_]turbonax_dflash2.AttnPoolReqMeta{m_short};
    const metas1 = [_]turbonax_dflash2.AttnPoolReqMeta{m_long};
    const groups = [_]AttnPoolBlockGroup{
        .{
            .places = 1,
            .ring_cap = 2048,
            .k_rings = &dummy_ring,
            .v_rings = &dummy_ring,
            .requests = &req0,
            .attn_reqs = &metas0,
            .req_table_gpu = undefined,
            .attn_meta_gpu = undefined,
        },
        .{
            .places = 4,
            .ring_cap = 2048,
            .k_rings = &dummy_ring,
            .v_rings = &dummy_ring,
            .requests = &req1,
            .attn_reqs = &metas1,
            .req_table_gpu = undefined,
            .attn_meta_gpu = undefined,
        },
    };
    const plan = try planDraftBatch(&groups, 6, 3);
    try testing.expectEqual(solo_long.splits, plan.max_splits);
    try testing.expect(plan.mixed_block_splits);

    // Same-splits across blocks has mixed_block_splits == false.
    const same_groups = [_]AttnPoolBlockGroup{ groups[1], groups[1] };
    const same_plan = try planDraftBatch(&same_groups, 6, 3);
    try testing.expect(!same_plan.mixed_block_splits);

    const cfg: DFlash2Config = .{};
    const sb_q2 = maxDraftBatchScratchBytes(cfg, ScratchForms.all_hint8, 248320, 64, true);
    const sb_full = maxDraftBatchScratchBytes(cfg, ScratchForms.all_hint8, 248320, 64, false);
    try testing.expect(sb_q2 > 0);
    try testing.expect(sb_q2 < sb_full);
    try testing.expectEqual(@as(u64, 0), maxAppendBatchScratchBytes(cfg, ScratchForms.all_hint8, 0));
    const app_solo = maxAppendScratchBytes(cfg, ScratchForms.all_hint8, 32);
    const app_batch = maxAppendBatchScratchBytes(cfg, ScratchForms.all_hint8, 32);
    try testing.expect(app_batch >= app_solo);
    try testing.expect(app_batch <= app_solo + 4096);
}

test "dflash2: isUniformConvBatch selects uniform kernel for equal contiguous rows and ragged otherwise" {
    const testing = std.testing;
    const uniform = [_]PoolRequest{
        .{ .place = 0, .row0 = 0, .rows = 4, .pos = 10 },
        .{ .place = 1, .row0 = 4, .rows = 4, .pos = 20 },
    };
    const ragged = [_]PoolRequest{
        .{ .place = 0, .row0 = 0, .rows = 2, .pos = 10 },
        .{ .place = 1, .row0 = 2, .rows = 4, .pos = 20 },
    };
    const gapped = [_]PoolRequest{
        .{ .place = 0, .row0 = 0, .rows = 4, .pos = 10 },
        .{ .place = 1, .row0 = 8, .rows = 4, .pos = 20 },
    };
    try testing.expect(!isUniformConvBatch(&.{}));
    try testing.expect(isUniformConvBatch(&uniform));
    try testing.expect(!isUniformConvBatch(&ragged));
    try testing.expect(!isUniformConvBatch(&gapped));
}
