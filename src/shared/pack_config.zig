// SPDX-License-Identifier: Apache-2.0
//! Single configuration owner (`loadPackConfig`) for `quicksilver-ai/qwen4` (#111).
//!
//! Every entrypoint (`open`, `load_bytes`, `context_for`, `probe`) calls `loadPackConfig`
//! once per pack before any route or executor runs:
//!   - Non-empty `model_dir` containing `*.gguf`: reads **GGUF KV metadata only**; `config.json`,
//!     `generation_config.json`, and host `Open.config_json` are never read (one log line names
//!     any present ignored sources).
//!   - Non-empty `model_dir` without `*.gguf`: reads **disk `config.json` only** (+ optional
//!     `generation_config.json`), ignoring non-empty host `Open.config_json` with one log line.
//!   - Empty `model_dir`: parses host `Open.config_json`.
//!
//! Missing or non-exact GGUF keys follow the warn-and-continue policy:
//!   - One explicit replacement table (`GGUF_REPLACEMENTS`) holds every fallback value and its
//!     true source (`llama_cpp_qwen4exp` architectural default, `tensor_shape` derivation,
//!     `rdna_fixed_geometry` from `rdna_plan.SUPPORTED_*`, or `published_qwen4_pack` default).
//!   - Each missing key emits one warning naming `(file, key, replacement, source)` and continues.
//!   - A numeric key stored with another GGUF numeric type is converted if exact (with a warning),
//!     otherwise treated as missing.
//!   - Refusals occur ONLY when going on is impossible or would compute nonsense. All of them go through
//!     `config_refusal.refuse`, with the shard, the key, the value and what is allowed:
//!       1. `general.architecture` missing or != `"qwen4exp"`
//!       2. `block_count` missing or out of range
//!       3. `embedding_length` or `vocab_size` missing AND not derivable from tensors
//!       4. PLE Engram hash arrays (`layer_multipliers`, `head_offsets`, `head_vocab_sizes`)
//!          missing when `per_layer_token_embd.weight` is an Engram table
//!       5. Two GGUF shards disagree on any non-`split.no` key
//!       6. A metadata value contradicts the tensor shapes
//!       7. An index or bound would leave a table
//!       8. The RoPE type is not plain RoPE

const std = @import("std");
const qf = @import("quickformats");
const config = @import("../config.zig");
const config_refusal = @import("config_refusal.zig");
const rdna_plan = @import("../routes/rdna/plan.zig");
const cuda_plan = @import("../routes/cuda/plan.zig");
const basalt_pack = @import("basalt_pack.zig");
const ple_hash = @import("ple_hash.zig");
const gguf_weights = @import("gguf_weights.zig");
const pack_fs = @import("pack_fs.zig");

const Allocator = std.mem.Allocator;

pub const SourceKind = enum {
    gguf,
    cuda,
    safetensors_disk_config,
    host_config_json,
};

pub const ReplacementSource = enum {
    llama_cpp_qwen4exp,
    tensor_shape,
    rdna_fixed_geometry,
    published_qwen4_pack,

    pub fn label(self: ReplacementSource) []const u8 {
        return switch (self) {
            .llama_cpp_qwen4exp => "llama.cpp qwen4exp default",
            .tensor_shape => "derived from tensor shape",
            .rdna_fixed_geometry => "fixed RDNA route geometry",
            .published_qwen4_pack => "published Qwen4-35B-A3B pack default",
        };
    }
};

pub const ReplacementEntry = struct {
    key_suffix: []const u8,
    source: ReplacementSource,
    default_desc: []const u8,
};

/// Single-owner replacement table for every optional/derivable GGUF metadata key (#111).
/// Every fixed-geometry value comes directly from `rdna_plan.SUPPORTED_*` (no second copy of literals).
pub const GGUF_REPLACEMENTS = struct {
    // Concrete replacement values sourced directly from `rdna_plan.SUPPORTED_*` (single owner).
    pub const DEFAULT_HEAD_COUNT: u32 = rdna_plan.SUPPORTED_Q_HEADS;
    pub const DEFAULT_HEAD_COUNT_KV: u32 = rdna_plan.SUPPORTED_KV_HEADS;
    pub const DEFAULT_KEY_LENGTH: u32 = rdna_plan.SUPPORTED_HEAD_DIM;
    pub const DEFAULT_CONTEXT_LENGTH: u32 = 1_048_576;
    pub const DEFAULT_RMS_EPS: f32 = rdna_plan.SUPPORTED_RMS_EPS;
    pub const DEFAULT_ROPE_FREQ_BASE: f32 = 10_000_000.0;
    pub const DEFAULT_ROPE_DIM_COUNT: u32 = rdna_plan.SUPPORTED_ROTARY_DIMS;
    pub const DEFAULT_FULL_ATTN_INTERVAL: u32 = 4;
    pub const DEFAULT_HC_COUNT: u32 = rdna_plan.SUPPORTED_HC_COUNT;
    pub const DEFAULT_HC_LOW_RANK: u32 = rdna_plan.SUPPORTED_HC_LOWRANK;
    pub const DEFAULT_EXPERT_COUNT: u32 = rdna_plan.SUPPORTED_MOE_EXPERTS;
    pub const DEFAULT_EXPERT_USED_COUNT: u32 = rdna_plan.SUPPORTED_MOE_TOPK;
    pub const DEFAULT_EXPERT_FFN_LEN: u32 = rdna_plan.SUPPORTED_MOE_INTER;
    pub const DEFAULT_SHARED_FFN_LEN: u32 = rdna_plan.SUPPORTED_SHARED_INTER;
    pub const DEFAULT_INDEXER_HEAD_COUNT: u32 = rdna_plan.SUPPORTED_QSA_HEADS;
    pub const DEFAULT_INDEXER_KEY_LEN: u32 = rdna_plan.SUPPORTED_QSA_HEAD_DIM;
    pub const DEFAULT_INDEXER_TOP_K: u32 = rdna_plan.SUPPORTED_QSA_BUDGET;
    pub const DEFAULT_COMPRESS_RATIO: u32 = rdna_plan.SUPPORTED_QSA_COMPRESS_RATIO;
    pub const DEFAULT_PLE_LAYER: u32 = 1;
    pub const DEFAULT_PLE_CONV_KERNEL: u32 = rdna_plan.SUPPORTED_PLE_CONV_KERNEL;
    pub const DEFAULT_PLE_NGRAM_SIZE: u32 = rdna_plan.SUPPORTED_PLE_NGRAM_SIZE;
    pub const DEFAULT_PLE_HEADS_PER_NGRAM: u32 = rdna_plan.SUPPORTED_PLE_HEADS_PER_NGRAM;
    pub const DEFAULT_PLE_HEAD_DIM: u32 = rdna_plan.SUPPORTED_PLE_HEAD_DIM;
    pub const DEFAULT_PLE_EOS_TOKEN_ID: u32 = 248_044;
    pub const DEFAULT_TOK_EOS_TOKEN_ID: u32 = 248_046;

    pub const embedding_length: ReplacementEntry = .{ .key_suffix = "embedding_length", .source = .tensor_shape, .default_desc = "token_embd.weight dims[0]" };
    pub const vocab_size: ReplacementEntry = .{ .key_suffix = "tokenizer.ggml.tokens", .source = .tensor_shape, .default_desc = "token_embd.weight dims[1]" };
    pub const head_count: ReplacementEntry = .{ .key_suffix = "attention.head_count", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_HEAD_COUNT}) };
    pub const head_count_kv: ReplacementEntry = .{ .key_suffix = "attention.head_count_kv", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_HEAD_COUNT_KV}) };
    pub const key_length: ReplacementEntry = .{ .key_suffix = "attention.key_length", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_KEY_LENGTH}) };
    pub const context_length: ReplacementEntry = .{ .key_suffix = "context_length", .source = .published_qwen4_pack, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_CONTEXT_LENGTH}) };
    pub const rms_eps: ReplacementEntry = .{ .key_suffix = "attention.layer_norm_rms_epsilon", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{e}", .{DEFAULT_RMS_EPS}) };
    pub const rope_freq_base: ReplacementEntry = .{ .key_suffix = "rope.freq_base", .source = .published_qwen4_pack, .default_desc = std.fmt.comptimePrint("{d}", .{@as(u32, @intFromFloat(DEFAULT_ROPE_FREQ_BASE))}) };
    pub const rope_dim_count: ReplacementEntry = .{ .key_suffix = "rope.dimension_count", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_ROPE_DIM_COUNT}) };
    pub const full_attention_interval: ReplacementEntry = .{ .key_suffix = "full_attention_interval", .source = .llama_cpp_qwen4exp, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_FULL_ATTN_INTERVAL}) };
    pub const recurrent_layers: ReplacementEntry = .{ .key_suffix = "attention.recurrent_layers", .source = .tensor_shape, .default_desc = "per-layer attn_q vs attn_qkv_gate or full_attention_interval" };
    pub const nextn_predict_layers: ReplacementEntry = .{ .key_suffix = "nextn_predict_layers", .source = .tensor_shape, .default_desc = "0 (no MTP tensors)" };
    pub const hc_count: ReplacementEntry = .{ .key_suffix = "hyper_connection.count", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_HC_COUNT}) };
    pub const hc_low_rank: ReplacementEntry = .{ .key_suffix = "hyper_connection.low_rank", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_HC_LOW_RANK}) };
    pub const expert_count: ReplacementEntry = .{ .key_suffix = "expert_count", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_EXPERT_COUNT}) };
    pub const expert_used_count: ReplacementEntry = .{ .key_suffix = "expert_used_count", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_EXPERT_USED_COUNT}) };
    pub const expert_ffn_len: ReplacementEntry = .{ .key_suffix = "expert_feed_forward_length", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_EXPERT_FFN_LEN}) };
    pub const shared_ffn_len: ReplacementEntry = .{ .key_suffix = "expert_shared_feed_forward_length", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_SHARED_FFN_LEN}) };
    pub const indexer_head_count: ReplacementEntry = .{ .key_suffix = "attention.indexer.head_count", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_INDEXER_HEAD_COUNT}) };
    pub const indexer_key_len: ReplacementEntry = .{ .key_suffix = "attention.indexer.key_length", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_INDEXER_KEY_LEN}) };
    pub const indexer_top_k: ReplacementEntry = .{ .key_suffix = "attention.indexer.top_k", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_INDEXER_TOP_K}) };
    pub const compress_ratios: ReplacementEntry = .{ .key_suffix = "attention.compress_ratios", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_COMPRESS_RATIO}) };
    pub const ple_layers: ReplacementEntry = .{ .key_suffix = "ple.layers", .source = .tensor_shape, .default_desc = std.fmt.comptimePrint("[{d}]", .{DEFAULT_PLE_LAYER}) };
    pub const ple_conv_kernel: ReplacementEntry = .{ .key_suffix = "ple.conv_kernel", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_PLE_CONV_KERNEL}) };
    pub const ple_ngram_size: ReplacementEntry = .{ .key_suffix = "ple.ngram_size", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_PLE_NGRAM_SIZE}) };
    pub const ple_heads_per_ngram: ReplacementEntry = .{ .key_suffix = "ple.heads_per_ngram", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_PLE_HEADS_PER_NGRAM}) };
    pub const ple_head_dim: ReplacementEntry = .{ .key_suffix = "embedding_length_per_layer_input", .source = .rdna_fixed_geometry, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_PLE_HEAD_DIM}) };
    pub const ple_eos_token_id: ReplacementEntry = .{ .key_suffix = "ple.eos_token_id", .source = .published_qwen4_pack, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_PLE_EOS_TOKEN_ID}) };
    pub const tok_eos_token_id: ReplacementEntry = .{ .key_suffix = "tokenizer.ggml.eos_token_id", .source = .published_qwen4_pack, .default_desc = std.fmt.comptimePrint("{d}", .{DEFAULT_TOK_EOS_TOKEN_ID}) };
};

/// `llama.cpp@3a4d30417d94` `src/llama-vocab.cpp:3280-3306` `special_eog_ids` literal set.
/// Used for tokenizer-derived stop IDs on GGUF packs (never reads `ple.eos_token_id`).
pub const SPECIAL_EOG_LITERALS = [_][]const u8{
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|ifm|im_end|>",
};

pub fn isSpecialEogLiteral(tok: []const u8) bool {
    for (SPECIAL_EOG_LITERALS) |lit| {
        if (std.mem.eql(u8, tok, lit)) return true;
    }
    return false;
}

pub const LoadError = config.ParseError || error{
    ConfigFileNotFound,
    ConfigReadFailed,
    WeightsUnreadable,
    NoGgufFound,
    ShardReadFailed,
    BadMagic,
    InvalidPack,
    UnsupportedVersion,
    TruncatedHeader,
    TooManyEntries,
    InvalidGgufValueType,
    UnsupportedGgmlType,
    InvalidTensorDims,
    UnalignedBlockShape,
    IntegerOverflow,
    InvalidAlignment,
    DuplicateTensorName,
};

/// Diagnostic record filled by `loadPackConfig`: exact refusal message (if refused),
/// ignored-source log line (if competing sources were ignored), and every per-key warning
/// emitted under the warn-and-continue policy.
pub const PackConfigDiag = struct {
    refusal_text: config.ParseRefusal = .{},
    ignored_buf: [256]u8 = @splat(0),
    ignored_len: usize = 0,
    warn_count: usize = 0,
    warn_bufs: [48][256]u8 = undefined,
    warn_lens: [48]usize = @splat(0),
    emit_logs: bool = true,

    pub fn refusal(self: *const PackConfigDiag) []const u8 {
        return self.refusal_text.slice();
    }

    pub fn ignoredLine(self: *const PackConfigDiag) []const u8 {
        return self.ignored_buf[0..self.ignored_len];
    }

    pub fn warningAt(self: *const PackConfigDiag, idx: usize) []const u8 {
        if (idx >= self.warn_count or idx >= self.warn_bufs.len) return "";
        return self.warn_bufs[idx][0..self.warn_lens[idx]];
    }

    pub fn setRefusalFmt(self: *PackConfigDiag, comptime fmt: []const u8, args: anytype) void {
        self.refusal_text.setFmt(fmt, args);
    }

    pub fn setIgnoredFmt(self: *PackConfigDiag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.ignored_buf, fmt, args) catch self.ignored_buf[0..0];
        self.ignored_len = s.len;
        if (self.emit_logs and s.len > 0) std.log.info("{s}", .{s});
    }

    pub fn addWarningFmt(self: *PackConfigDiag, comptime fmt: []const u8, args: anytype) void {
        const idx = self.warn_count;
        self.warn_count += 1;
        if (idx < self.warn_bufs.len) {
            const s = std.fmt.bufPrint(&self.warn_bufs[idx], fmt, args) catch self.warn_bufs[idx][0..0];
            self.warn_lens[idx] = s.len;
            if (self.emit_logs and s.len > 0) std.log.warn("qwen4[pack_config]: {s}", .{s});
        } else if (self.emit_logs) {
            var tmp: [256]u8 = undefined;
            const s = std.fmt.bufPrint(&tmp, fmt, args) catch return;
            std.log.warn("qwen4[pack_config]: {s}", .{s});
        }
    }
};

pub const LoadedPackConfig = struct {
    cfg: config.Config,
    ple_ngram: ?ple_hash.NgramHash = null,
    source: SourceKind,
    /// Raw `config.json` bytes ONLY when `source == .safetensors_disk_config` or `.host_config_json`
    /// (for `suppress.buildSuppressMaskFromModelDir`). Empty (`""`) for GGUF packs.
    raw_config_json: []u8 = &.{},
    owns_raw_config_json: bool = false,
    /// Exact `.basalt` section byte sizes when `source == .cuda` (single owner for CUDA memory plan).
    basalt_sections: ?basalt_pack.SectionBytes = null,

    pub fn deinit(self: *LoadedPackConfig, allocator: Allocator) void {
        if (self.owns_raw_config_json and self.raw_config_json.len > 0) {
            allocator.free(self.raw_config_json);
            self.raw_config_json = &.{};
            self.owns_raw_config_json = false;
        }
    }
};

fn readOptionalPackFile(allocator: Allocator, pack: *const pack_fs.ModelPack, name: []const u8, max_bytes: usize) LoadError!?[]u8 {
    return pack.readOptional(allocator, name, max_bytes) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.ConfigReadFailed,
    };
}

fn hasOptionalPackFile(pack: *const pack_fs.ModelPack, name: []const u8) bool {
    var sh = pack.openShard(name) catch return false;
    sh.close();
    return true;
}

/// Single configuration owner called by `open`, `load_bytes`, `context_for`, and `probe` (#111).
pub fn loadPackConfig(
    allocator: Allocator,
    model_dir: []const u8,
    host_config_json: []const u8,
    diag: *PackConfigDiag,
) LoadError!LoadedPackConfig {
    // Path 1: Empty `model_dir` -> synthetic host `Open.config_json` only.
    if (model_dir.len == 0) {
        const cfg = try config.parseConfigJsonWithRefusal(allocator, host_config_json, &diag.refusal_text);
        const ple_ng = try buildSafetensorsPleNgram(cfg, &diag.refusal_text);
        return .{
            .cfg = cfg,
            .ple_ngram = ple_ng,
            .source = .host_config_json,
            .raw_config_json = @constCast(host_config_json),
            .owns_raw_config_json = false,
        };
    }

    var pack = pack_fs.ModelPack.open(allocator, model_dir) catch |err| switch (err) {
        error.NotFound => {
            // Synthetic host-JSON probe/plan calls (e.g. `cProbe("/tmp/m", cfg_json)`) pass a
            // non-existent `model_dir` alongside `Open.config_json`; there can be no GGUF shards.
            if (std.mem.trim(u8, host_config_json, " \t\r\n").len > 0) {
                const cfg = try config.parseConfigJsonWithRefusal(allocator, host_config_json, &diag.refusal_text);
                const ple_ng = try buildSafetensorsPleNgram(cfg, &diag.refusal_text);
                return .{
                    .cfg = cfg,
                    .ple_ngram = ple_ng,
                    .source = .host_config_json,
                    .raw_config_json = @constCast(host_config_json),
                    .owns_raw_config_json = false,
                };
            }
            diag.setRefusalFmt("model_dir not found: '{s}'", .{model_dir});
            return error.ConfigFileNotFound;
        },
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            diag.setRefusalFmt("model_dir unreadable: '{s}' ({s})", .{ model_dir, @errorName(err) });
            return error.ConfigReadFailed;
        },
    };
    defer pack.deinit();

    const gguf_names = pack.listBySuffix(allocator, ".gguf") catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => {
            diag.setRefusalFmt("failed to list GGUF shards in '{s}'", .{model_dir});
            return error.WeightsUnreadable;
        },
    };
    defer pack_fs.freeNames(allocator, gguf_names);

    // Path 2: Non-empty `model_dir` containing `*.gguf` -> GGUF KV metadata ONLY.
    if (gguf_names.len > 0) {
        const has_cfg_json = hasOptionalPackFile(&pack, "config.json");
        const has_gen_json = hasOptionalPackFile(&pack, "generation_config.json");
        const has_host_json = std.mem.trim(u8, host_config_json, " \t\r\n").len > 0;
        if (has_cfg_json or has_gen_json or has_host_json) {
            var parts_buf: [128]u8 = undefined;
            var pos: usize = 0;
            const appendPart = struct {
                fn put(b: *[128]u8, p: *usize, s: []const u8) void {
                    if (p.* > 0 and p.* + 2 <= b.len) {
                        @memcpy(b[p.* .. p.* + 2], ", ");
                        p.* += 2;
                    }
                    const n = @min(s.len, b.len - p.*);
                    @memcpy(b[p.* .. p.* + n], s[0..n]);
                    p.* += n;
                }
            }.put;
            if (has_cfg_json) appendPart(&parts_buf, &pos, "config.json");
            if (has_gen_json) appendPart(&parts_buf, &pos, "generation_config.json");
            if (has_host_json) appendPart(&parts_buf, &pos, "host Open.config_json");
            diag.setIgnoredFmt("qwen4[pack_config]: GGUF pack; ignored {s}", .{parts_buf[0..pos]});
        }
        return loadFromGgufPack(allocator, &pack, model_dir, gguf_names, diag);
    }

    // Check for Safetensors shards BEFORE `.basalt` so a Metal/safetensors pack folder that
    // also contains an extra `.basalt` file stays Metal (`safetensors_disk_config`) instead of
    // switching to CUDA and being refused on Metal.
    const st_names = pack.listBySuffix(allocator, ".safetensors") catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => {
            diag.setRefusalFmt("failed to list safetensors shards in '{s}'", .{model_dir});
            return error.WeightsUnreadable;
        },
    };
    defer pack_fs.freeNames(allocator, st_names);

    const basalt_names = pack.listBySuffix(allocator, ".basalt") catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => {
            diag.setRefusalFmt("failed to list .basalt packs in '{s}'", .{model_dir});
            return error.WeightsUnreadable;
        },
    };
    defer pack_fs.freeNames(allocator, basalt_names);

    // Path 2b: Non-empty `model_dir` containing `*.basalt` (and no `*.gguf` or `*.safetensors`) -> Basalt NVFP4 pack metadata.
    if (st_names.len == 0 and basalt_names.len > 0) {
        return loadFromBasaltPack(allocator, &pack, model_dir, basalt_names[0], diag);
    }

    // Path 3: Non-empty `model_dir` without `*.gguf` (Safetensors) -> disk `config.json` ONLY.
    if (basalt_names.len > 0 and std.mem.trim(u8, host_config_json, " \t\r\n").len > 0) {
        diag.setIgnoredFmt("qwen4[pack_config]: Safetensors pack; ignored *.basalt and host Open.config_json", .{});
    } else if (basalt_names.len > 0) {
        diag.setIgnoredFmt("qwen4[pack_config]: Safetensors pack; ignored *.basalt", .{});
    } else if (std.mem.trim(u8, host_config_json, " \t\r\n").len > 0) {
        diag.setIgnoredFmt("qwen4[pack_config]: Safetensors pack; ignored host Open.config_json", .{});
    }
    const cfg_bytes = (try readOptionalPackFile(allocator, &pack, "config.json", 2 * 1024 * 1024)) orelse {
        diag.setRefusalFmt("config.json not found in '{s}'", .{model_dir});
        return error.ConfigFileNotFound;
    };
    errdefer allocator.free(cfg_bytes);

    var cfg = try config.parseConfigJsonWithRefusal(allocator, cfg_bytes, &diag.refusal_text);
    if (try readOptionalPackFile(allocator, &pack, "generation_config.json", 256 * 1024)) |gen_bytes| {
        defer allocator.free(gen_bytes);
        try config.mergeGenerationConfigJson(allocator, &cfg, gen_bytes, &diag.refusal_text);
    }
    const ple_ng = try buildSafetensorsPleNgram(cfg, &diag.refusal_text);
    return .{
        .cfg = cfg,
        .ple_ngram = ple_ng,
        .source = .safetensors_disk_config,
        .raw_config_json = cfg_bytes,
        .owns_raw_config_json = true,
    };
}

fn loadFromBasaltPack(
    allocator: Allocator,
    pack: *const pack_fs.ModelPack,
    model_dir: []const u8,
    basalt_name: []const u8,
    diag: *PackConfigDiag,
) LoadError!LoadedPackConfig {
    var shard = pack.openShard(basalt_name) catch {
        diag.setRefusalFmt("failed to open .basalt pack '{s}' in '{s}'", .{ basalt_name, model_dir });
        return error.WeightsUnreadable;
    };
    defer shard.close();

    var why: basalt_pack.Why = .{};
    var bp = basalt_pack.Pack.open(allocator, shard, &why) catch |err| {
        diag.setRefusalFmt("invalid .basalt pack '{s}': {s}", .{ basalt_name, why.message() });
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.ReadFailed => error.WeightsUnreadable,
            error.InvalidPack => error.InvalidPack,
            error.UnsupportedPack => error.UnsupportedVersion,
        };
    };
    defer bp.deinit();

    _ = bp.validateQwen4Pack(&why) catch |err| {
        diag.setRefusalFmt("invalid .basalt pack '{s}': {s}", .{ basalt_name, why.message() });
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.ReadFailed => error.WeightsUnreadable,
            error.InvalidPack => error.InvalidPack,
            error.UnsupportedPack => error.UnsupportedVersion,
        };
    };
    const sec_bytes = bp.sectionBytes() catch return error.InvalidPack;

    var cfg = config.Config{
        .model_type = "qwen4_moe",
        .pack_format = .cuda,
        .vocab_size = cuda_plan.SUPPORTED_VOCAB_SIZE,
        .hidden_size = cuda_plan.SUPPORTED_HIDDEN_SIZE,
        .num_hidden_layers = @intCast(bp.experts.len),
        .num_attention_heads = cuda_plan.SUPPORTED_Q_HEADS,
        .num_key_value_heads = cuda_plan.SUPPORTED_KV_HEADS,
        .head_dim = cuda_plan.SUPPORTED_HEAD_DIM,
        .full_attention_interval = 4,
        .max_position_embeddings = GGUF_REPLACEMENTS.DEFAULT_CONTEXT_LENGTH,
        .rms_norm_eps = cuda_plan.SUPPORTED_RMS_EPS,
        .rope_theta = GGUF_REPLACEMENTS.DEFAULT_ROPE_FREQ_BASE,
        .has_ple = bp.ple.present,
        .ple_conv_kernel = cuda_plan.SUPPORTED_PLE_CONV_KERNEL,
        .num_experts = bp.experts_per_layer,
        .num_experts_per_tok = cuda_plan.SUPPORTED_MOE_TOPK,
        .moe_intermediate_size = cuda_plan.SUPPORTED_MOE_INTER,
        .shared_expert_intermediate_size = cuda_plan.SUPPORTED_SHARED_INTER,
        .num_nextn_predict_layers = if (bp.mtp != null) 1 else 0,
        .gdn_state_f32 = true,
    };
    cfg.eos_token_ids[0] = GGUF_REPLACEMENTS.DEFAULT_TOK_EOS_TOKEN_ID;
    cfg.eos_token_ids[1] = GGUF_REPLACEMENTS.DEFAULT_PLE_EOS_TOKEN_ID;
    cfg.num_eos_tokens = 2;

    return .{
        .cfg = cfg,
        .ple_ngram = null,
        .source = .cuda,
        .raw_config_json = "",
        .owns_raw_config_json = false,
        .basalt_sections = sec_bytes,
    };
}

fn buildSafetensorsPleNgram(cfg: config.Config, refusal: *config.ParseRefusal) error{ConfigRefused}!?ple_hash.NgramHash {
    if (!cfg.has_ple) return null;
    return ple_hash.NgramHash.init(
        cfg.vocab_size,
        cfg.ple.ngram_size,
        cfg.ple.heads_per_ngram,
        cfg.ple.ngram_vocab_size_base,
        cfg.ple.divisible_by,
        cfg.ple.seed,
        0,
        cfg.ngram_eos,
    ) catch |err| return config_refusal.refuse(
        refusal,
        .{ .file = "config.json", .key = "ngram_vocab_size_base" },
        .{ .int = cfg.ple.ngram_vocab_size_base },
        "a value that the n-gram hash can use ({s})",
        .{@errorName(err)},
    );
}

// ── Exact Numeric Type Conversion & Multi-Shard KV Merge ────────────────────

const ShardKv = struct {
    shard_name: []const u8,
    kv_buf: []u8,
    gf: qf.gguf.GgufFile,

    fn deinit(self: *ShardKv, allocator: Allocator) void {
        self.gf.deinit();
        allocator.free(self.kv_buf);
    }
};

fn metadataValuesEqual(a: qf.gguf.MetadataValue, b: qf.gguf.MetadataValue) bool {
    if (@intFromEnum(a) != @intFromEnum(b)) return false;
    return switch (a) {
        .uint8 => |v| v == b.uint8,
        .int8 => |v| v == b.int8,
        .uint16 => |v| v == b.uint16,
        .int16 => |v| v == b.int16,
        .uint32 => |v| v == b.uint32,
        .int32 => |v| v == b.int32,
        .uint64 => |v| v == b.uint64,
        .int64 => |v| v == b.int64,
        .float32 => |v| @as(u32, @bitCast(v)) == @as(u32, @bitCast(b.float32)),
        .float64 => |v| @as(u64, @bitCast(v)) == @as(u64, @bitCast(b.float64)),
        .bool_ => |v| v == b.bool_,
        .string => |v| std.mem.eql(u8, v, b.string),
        .array => |v| v.elem_type == b.array.elem_type and v.len == b.array.len and std.mem.eql(u8, v.raw_bytes, b.array.raw_bytes),
    };
}

fn readShardKv(allocator: Allocator, pack: *const pack_fs.ModelPack, name: []const u8, diag: *PackConfigDiag) LoadError!ShardKv {
    var shard = pack.openShard(name) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => {
            diag.setRefusalFmt("{s}: failed to open GGUF shard", .{name});
            return error.ShardReadFailed;
        },
    };
    defer shard.close();

    var cap: usize = 256 * 1024;
    const max_hdr: usize = 64 * 1024 * 1024;
    while (cap <= max_hdr) : (cap *= 2) {
        const read_len: usize = @intCast(@min(shard.size(), @as(u64, cap)));
        const buf = try allocator.alloc(u8, read_len);
        errdefer allocator.free(buf);
        shard.readAt(0, buf) catch {
            diag.setRefusalFmt("{s}: failed reading GGUF header", .{name});
            return error.ShardReadFailed;
        };
        if (buf.len < qf.gguf.HEADER_BYTES) {
            diag.setRefusalFmt("{s}: truncated GGUF header ({d} bytes)", .{ name, buf.len });
            return error.TruncatedHeader;
        }
        // Zero tensor_count (bytes 8..16) so quickformats parses strictly the KV metadata section.
        @memset(buf[8..16], 0);
        const gf_res = qf.gguf.GgufFile.parseBufferWithOptions(allocator, buf, .{
            .duplicate_keys = .error_on_dup,
            .strict_bool = false,
        });
        if (gf_res) |gf| {
            return .{ .shard_name = name, .kv_buf = buf, .gf = gf };
        } else |err| switch (err) {
            error.DuplicateKey => {
                var once = qf.gguf.GgufFile.parseBufferWithOptions(allocator, buf, .{ .duplicate_keys = .last_wins, .strict_bool = false }) catch |again| {
                    if (again == error.OutOfMemory) return error.OutOfMemory;
                    diag.setRefusalFmt("{s}: malformed GGUF KV header ({s})", .{ name, @errorName(again) });
                    return error.TruncatedHeader;
                };
                defer once.deinit();
                return config_refusal.refuse(&diag.refusal_text, .{ .file = name, .key = duplicateKey(&once, buf) }, .{ .words = "there twice" }, "there once", .{});
            },
            error.TruncatedFile => {
                if (read_len >= shard.size()) {
                    diag.setRefusalFmt("{s}: truncated GGUF KV section", .{name});
                    return error.TruncatedHeader;
                }
                allocator.free(buf);
                continue;
            },
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidMagic => {
                diag.setRefusalFmt("{s}: invalid GGUF magic", .{name});
                return error.BadMagic;
            },
            error.UnsupportedVersion => {
                diag.setRefusalFmt("{s}: unsupported GGUF version", .{name});
                return error.UnsupportedVersion;
            },
            else => {
                diag.setRefusalFmt("{s}: malformed GGUF KV header ({s})", .{ name, @errorName(err) });
                return error.TruncatedHeader;
            },
        }
    }
    diag.setRefusalFmt("{s}: GGUF KV header exceeds 64 MiB limit", .{name});
    return error.TruncatedHeader;
}

const MergedKvEntry = struct {
    shard_name: []const u8,
    val: qf.gguf.MetadataValue,
};

/// The metadata of all shards. A refusal names the shard that has the key, else the first one.
const Metadata = struct {
    merged: *const std.StringHashMapUnmanaged(MergedKvEntry),
    primary_shard: []const u8,
    refusal: *config.ParseRefusal,

    /// Refuses the value that the pack has for `key`, also if the loader took another one because of its type.
    fn refuse(self: Metadata, key: []const u8, comptime allowed: []const u8, args: anytype) error{ConfigRefused} {
        const ent = self.merged.get(key);
        return config_refusal.refuse(self.refusal, .{ .file = self.shardOf(key), .key = key }, if (ent) |e| refusedValue(e.val) else .missing, allowed, args);
    }

    fn refuseEntry(self: Metadata, key: []const u8, index: usize, value: config_refusal.Value, comptime allowed: []const u8, args: anytype) error{ConfigRefused} {
        return config_refusal.refuse(self.refusal, .{ .file = self.shardOf(key), .key = key, .index = index }, value, allowed, args);
    }

    fn shardOf(self: Metadata, key: []const u8) []const u8 {
        return if (self.merged.get(key)) |ent| ent.shard_name else self.primary_shard;
    }
};

fn refusedValue(mv: qf.gguf.MetadataValue) config_refusal.Value {
    return switch (mv) {
        inline .uint8, .uint16, .uint32, .uint64 => |v| .{ .int = v },
        inline .int8, .int16, .int32, .int64 => |v| .{ .json = .{ .integer = v } },
        .float32 => |v| .{ .float32 = v },
        .float64 => |v| .{ .float = v },
        .bool_ => |v| .{ .json = .{ .bool = v } },
        .string => |v| .{ .json = .{ .string = v } },
        .array => |v| .{ .list = v.len },
    };
}

/// The key that is in `kv_buf` twice. `gf` was read from the same bytes and has each key once.
fn duplicateKey(gf: *const qf.gguf.GgufFile, kv_buf: []const u8) []const u8 {
    var keys = gf.metadata.keyIterator();
    while (keys.next()) |k| {
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, k.len, .little);
        var found: u32 = 0;
        var at: usize = 0;
        while (std.mem.indexOfPos(u8, kv_buf, at, k.*)) |i| : (at = i + 1) {
            if (i >= len.len and std.mem.eql(u8, kv_buf[i - len.len .. i], &len)) found += 1;
        }
        if (found > 1) return k.*;
    }
    return "";
}

fn exactCastInt(comptime T: type, mv: qf.gguf.MetadataValue) ?T {
    return switch (mv) {
        .uint8 => |v| std.math.cast(T, v),
        .int8 => |v| std.math.cast(T, v),
        .uint16 => |v| std.math.cast(T, v),
        .int16 => |v| std.math.cast(T, v),
        .uint32 => |v| std.math.cast(T, v),
        .int32 => |v| std.math.cast(T, v),
        .uint64 => |v| std.math.cast(T, v),
        .int64 => |v| std.math.cast(T, v),
        .float32 => |v| blk: {
            if (!std.math.isFinite(v) or @trunc(v) != v or v < 0.0) break :blk null;
            // Exclusive bound: maxInt(u32) rounds up to 0x1p32 in f32, so >= 0x1p32 overflows u32 (#111 review B3).
            if (v >= 0x1p32) break :blk null;
            const iv: u32 = @intFromFloat(v);
            if (@as(f32, @floatFromInt(iv)) != v) break :blk null;
            break :blk std.math.cast(T, iv);
        },
        .float64 => |v| blk: {
            if (!std.math.isFinite(v) or @trunc(v) != v or v < 0.0) break :blk null;
            // Exclusive bound: maxInt(u64) rounds up to 0x1p64 in f64, so >= 0x1p64 overflows u64 (#111 review B3).
            if (v >= 0x1p64) break :blk null;
            const iv: u64 = @intFromFloat(v);
            if (@as(f64, @floatFromInt(iv)) != v) break :blk null;
            break :blk std.math.cast(T, iv);
        },
        else => null,
    };
}

fn exactCastF32(mv: qf.gguf.MetadataValue) ?f32 {
    return switch (mv) {
        .float32 => |v| v,
        .float64 => |v| blk: {
            if (!std.math.isFinite(v)) break :blk null;
            const f: f32 = @floatCast(v);
            if (!std.math.isFinite(f) or @as(f64, f) != v) break :blk null;
            break :blk f;
        },
        .uint8 => |v| @floatFromInt(v),
        .int8 => |v| @floatFromInt(v),
        .uint16 => |v| @floatFromInt(v),
        .int16 => |v| @floatFromInt(v),
        .uint32 => |v| blk: {
            const f: f32 = @floatFromInt(v);
            if (!std.math.isFinite(f) or f >= 0x1p32) break :blk null;
            if (@as(u32, @intFromFloat(f)) != v) break :blk null;
            break :blk f;
        },
        .int32 => |v| blk: {
            const f: f32 = @floatFromInt(v);
            if (!std.math.isFinite(f) or f >= 0x1p31 or f < -0x1p31) break :blk null;
            if (@as(i32, @intFromFloat(f)) != v) break :blk null;
            break :blk f;
        },
        .uint64 => |v| blk: {
            const f: f32 = @floatFromInt(v);
            if (!std.math.isFinite(f) or f >= 0x1p64) break :blk null;
            if (@as(u64, @intFromFloat(f)) != v) break :blk null;
            break :blk f;
        },
        .int64 => |v| blk: {
            const f: f32 = @floatFromInt(v);
            if (!std.math.isFinite(f) or f >= 0x1p63 or f < -0x1p63) break :blk null;
            const rt: i64 = @intFromFloat(f);
            if (rt != v) break :blk null;
            break :blk f;
        },
        else => null,
    };
}

fn readU32Key(
    merged: *const std.StringHashMapUnmanaged(MergedKvEntry),
    key: []const u8,
    diag: *PackConfigDiag,
) ?u32 {
    const ent = merged.get(key) orelse return null;
    if (ent.val == .uint32) return ent.val.uint32;
    if (exactCastInt(u32, ent.val)) |converted| {
        diag.addWarningFmt("{s}: key '{s}' has type {s}, expected uint32; converted exact value {d}", .{
            ent.shard_name, key, @tagName(ent.val), converted,
        });
        return converted;
    }
    diag.addWarningFmt("{s}: key '{s}' has incompatible type {s} (expected uint32); treating as missing", .{
        ent.shard_name, key, @tagName(ent.val),
    });
    return null;
}

fn readF32Key(
    merged: *const std.StringHashMapUnmanaged(MergedKvEntry),
    key: []const u8,
    diag: *PackConfigDiag,
) ?f32 {
    const ent = merged.get(key) orelse return null;
    if (ent.val == .float32) return ent.val.float32;
    if (exactCastF32(ent.val)) |converted| {
        diag.addWarningFmt("{s}: key '{s}' has type {s}, expected float32; converted exact value {d}", .{
            ent.shard_name, key, @tagName(ent.val), converted,
        });
        return converted;
    }
    diag.addWarningFmt("{s}: key '{s}' has non-exact/incompatible type {s} (expected float32); treating as missing", .{
        ent.shard_name, key, @tagName(ent.val),
    });
    return null;
}

fn readArrayElemExactU64(arr: qf.gguf.ArrayInfo, idx: usize) ?u64 {
    return switch (arr.elem_type) {
        .uint64 => std.mem.readInt(u64, arr.raw_bytes[idx * 8 ..][0..8], .little),
        .int64 => std.math.cast(u64, std.mem.readInt(i64, arr.raw_bytes[idx * 8 ..][0..8], .little)),
        .uint32 => std.mem.readInt(u32, arr.raw_bytes[idx * 4 ..][0..4], .little),
        .int32 => std.math.cast(u64, std.mem.readInt(i32, arr.raw_bytes[idx * 4 ..][0..4], .little)),
        .uint16 => std.mem.readInt(u16, arr.raw_bytes[idx * 2 ..][0..2], .little),
        .int16 => std.math.cast(u64, std.mem.readInt(i16, arr.raw_bytes[idx * 2 ..][0..2], .little)),
        .uint8 => arr.raw_bytes[idx],
        .int8 => std.math.cast(u64, @as(i8, @bitCast(arr.raw_bytes[idx]))),
        else => null,
    };
}

fn readArrayU64Fixed(
    merged: *const std.StringHashMapUnmanaged(MergedKvEntry),
    key: []const u8,
    expected_elem: qf.gguf.GgufType,
    out: []u64,
    diag: *PackConfigDiag,
) bool {
    const ent = merged.get(key) orelse return false;
    if (ent.val != .array) {
        diag.addWarningFmt("{s}: key '{s}' has type {s} (expected array); treating as missing", .{
            ent.shard_name, key, @tagName(ent.val),
        });
        return false;
    }
    const arr = ent.val.array;
    if (arr.len != out.len) {
        diag.addWarningFmt("{s}: key '{s}' array length {d} != expected {d}; treating as missing", .{
            ent.shard_name, key, arr.len, out.len,
        });
        return false;
    }
    for (0..out.len) |i| {
        out[i] = readArrayElemExactU64(arr, i) orelse {
            diag.addWarningFmt("{s}: key '{s}' element[{d}] ({s}) is not an exact unsigned integer; treating as missing", .{
                ent.shard_name, key, i, @tagName(arr.elem_type),
            });
            return false;
        };
    }
    if (arr.elem_type != expected_elem) {
        diag.addWarningFmt("{s}: key '{s}' has array<{s}>, expected array<{s}>; converted exact values", .{
            ent.shard_name, key, @tagName(arr.elem_type), @tagName(expected_elem),
        });
    }
    return true;
}

fn resolveU32WithWarn(
    merged: *const std.StringHashMapUnmanaged(MergedKvEntry),
    primary_shard: []const u8,
    key: []const u8,
    derived_val: ?u32,
    fallback_val: u32,
    entry: ReplacementEntry,
    diag: *PackConfigDiag,
) u32 {
    if (readU32Key(merged, key, diag)) |v| return v;
    if (derived_val) |dv| {
        diag.addWarningFmt("{s}: missing GGUF key '{s}'; using {d} ({s})", .{
            primary_shard, key, dv, ReplacementSource.tensor_shape.label(),
        });
        return dv;
    }
    diag.addWarningFmt("{s}: missing GGUF key '{s}'; using {d} ({s})", .{
        primary_shard, key, fallback_val, entry.source.label(),
    });
    return fallback_val;
}

fn resolveF32WithWarn(
    merged: *const std.StringHashMapUnmanaged(MergedKvEntry),
    primary_shard: []const u8,
    key: []const u8,
    fallback_val: f32,
    entry: ReplacementEntry,
    diag: *PackConfigDiag,
) f32 {
    if (readF32Key(merged, key, diag)) |v| return v;
    diag.addWarningFmt("{s}: missing GGUF key '{s}'; using {d} ({s})", .{
        primary_shard, key, fallback_val, entry.source.label(),
    });
    return fallback_val;
}

fn loadFromGgufPack(
    allocator: Allocator,
    pack: *const pack_fs.ModelPack,
    model_dir: []const u8,
    gguf_names: []const []u8,
    diag: *PackConfigDiag,
) LoadError!LoadedPackConfig {
    // 1. Parse KV headers across ALL shards and refuse any cross-shard conflict (F1).
    var shards = try allocator.alloc(ShardKv, gguf_names.len);
    var parsed_count: usize = 0;
    defer {
        for (0..parsed_count) |i| shards[i].deinit(allocator);
        allocator.free(shards);
    }
    for (gguf_names, 0..) |name, i| {
        shards[i] = try readShardKv(allocator, pack, name, diag);
        parsed_count += 1;
    }

    var merged: std.StringHashMapUnmanaged(MergedKvEntry) = .empty;
    defer merged.deinit(allocator);
    for (shards) |*sh| {
        var it = sh.gf.metadata.iterator();
        while (it.next()) |kv| {
            const k = kv.key_ptr.*;
            const v = kv.value_ptr.*;
            if (std.mem.eql(u8, k, "split.no")) continue;
            if (merged.get(k)) |prev| {
                if (!metadataValuesEqual(prev.val, v)) {
                    return config_refusal.refuse(&diag.refusal_text, .{ .file = sh.shard_name, .key = k }, refusedValue(v), "{f}, as in {s}", .{ refusedValue(prev.val), prev.shard_name });
                }
            } else {
                try merged.put(allocator, k, .{ .shard_name = sh.shard_name, .val = v });
            }
        }
    }

    const primary_shard = gguf_names[0];
    const meta: Metadata = .{ .merged = &merged, .primary_shard = primary_shard, .refusal = &diag.refusal_text };

    // 1b. Validate GGUF split set (#182 item 1): when `split.count` or `split.no` is present,
    // parts must be exact `0..split.count-1` with no gaps, no duplicates, and no out-of-range
    // `split.no`. Total tensor count vs `split.tensors.count` is verified right after indexing.
    const MAX_SPLIT_COUNT: u32 = 4096;
    var any_split_no = false;
    var first_split_no_shard: []const u8 = primary_shard;
    for (shards) |*sh| {
        if (sh.gf.metadata.get("split.no") != null) {
            if (!any_split_no) first_split_no_shard = sh.shard_name;
            any_split_no = true;
        }
    }
    const split_count_ent = merged.get("split.count");
    if (any_split_no or split_count_ent != null) {
        const sc_ent = split_count_ent orelse
            return config_refusal.refuse(&diag.refusal_text, .{ .file = first_split_no_shard, .key = "split.count" }, .missing, "a whole number from 1 to {d}, because the shard has split.no", .{MAX_SPLIT_COUNT});
        const split_count = exactCastInt(u32, sc_ent.val) orelse 0;
        if (split_count == 0 or split_count > MAX_SPLIT_COUNT) return meta.refuse("split.count", "a whole number from 1 to {d}", .{MAX_SPLIT_COUNT});

        const seen_by = try allocator.alloc(?[]const u8, split_count);
        defer allocator.free(seen_by);
        @memset(seen_by, null);

        for (shards) |*sh| {
            const place: config_refusal.Place = .{ .file = sh.shard_name, .key = "split.no" };
            const no_val = sh.gf.metadata.get("split.no");
            if (no_val == null and split_count == 1 and shards.len == 1) {
                seen_by[0] = sh.shard_name;
                continue;
            }
            const value: config_refusal.Value = if (no_val) |v| refusedValue(v) else .missing;
            const part_no = (if (no_val) |v| exactCastInt(u32, v) else null) orelse split_count;
            if (part_no >= split_count) return config_refusal.refuse(&diag.refusal_text, place, value, "a whole number below split.count ({d})", .{split_count});
            if (seen_by[part_no]) |prev_shard| return config_refusal.refuse(&diag.refusal_text, place, value, "another number than in {s}", .{prev_shard});
            seen_by[part_no] = sh.shard_name;
        }
        for (seen_by, 0..) |present, part_idx| {
            if (present == null) return meta.refuse("split.count", "the number of shards in the folder ({d}): the shard with split.no {d} is not there", .{ shards.len, part_idx });
        }
    }

    // 2. Architecture check (refusal 1: cannot identify model).
    const arch: ?MergedKvEntry = merged.get("general.architecture");
    if (arch == null or arch.?.val != .string or !std.mem.eql(u8, arch.?.val.string, "qwen4exp")) return meta.refuse("general.architecture", "\"qwen4exp\"", .{});

    // Index tensor shapes across all shards (reads headers only, zero weight payload I/O)
    // preserving distinct errors and exact shard + tensor names (#182 item 2).
    var idx_diag: gguf_weights.IndexDiag = .{};
    var idx = gguf_weights.indexGgufDirWithDiag(allocator, model_dir, &idx_diag) catch |err| {
        if (idx_diag.message().len > 0) {
            diag.setRefusalFmt("{s}", .{idx_diag.message()});
        } else {
            diag.setRefusalFmt("{s}: failed to index GGUF shards ({s})", .{ primary_shard, @errorName(err) });
        }
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.BadMagic => error.BadMagic,
            error.UnsupportedVersion => error.UnsupportedVersion,
            error.TruncatedHeader => error.TruncatedHeader,
            error.TooManyEntries => error.TooManyEntries,
            error.InvalidGgufValueType => error.InvalidGgufValueType,
            error.UnsupportedGgmlType => error.UnsupportedGgmlType,
            error.InvalidTensorDims => error.InvalidTensorDims,
            error.UnalignedBlockShape => error.UnalignedBlockShape,
            error.IntegerOverflow => error.IntegerOverflow,
            error.InvalidAlignment => error.InvalidAlignment,
            error.DuplicateTensorName => error.DuplicateTensorName,
            error.NoGgufFound => error.NoGgufFound,
            else => error.ShardReadFailed,
        };
    };
    defer idx.deinit();

    // Verify total indexed tensor count against `split.tensors.count` when declared (#182 item 1).
    if (merged.get("split.tensors.count")) |stc_ent| {
        var indexed_tensors: u64 = 0;
        for (idx.manifests) |m| indexed_tensors += m.tensors.len;
        if (exactCastInt(u64, stc_ent.val) != indexed_tensors) return meta.refuse("split.tensors.count", "{d}, the number of tensors in the shards of the folder ({d})", .{ indexed_tensors, idx.manifests.len });
    }

    // 3. Layer count (`block_count`, refusal 2: non-derivable).
    const block_count = readU32Key(&merged, "qwen4exp.block_count", diag) orelse 0;
    if (block_count == 0 or block_count > 128) return meta.refuse("qwen4exp.block_count", "a whole number from 1 to 128", .{});

    // 4. `nextn_predict_layers`: derive from MTP tensors if absent; refuse if >= block_count.
    const derived_nextn: u32 = if (idx.has_mtp_tensors) 1 else 0;
    const nextn = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.nextn_predict_layers",
        if (idx.tensors.count() > 0) derived_nextn else null,
        0,
        GGUF_REPLACEMENTS.nextn_predict_layers,
        diag,
    );
    if (nextn >= block_count) return meta.refuse("qwen4exp.nextn_predict_layers", "below qwen4exp.block_count ({d})", .{block_count});
    const trunk_layers: u32 = block_count - nextn;
    // Match llama.cpp (`llama-model.cpp` nextn_flags):
    // - `nextn == 0` with `.nextn.` tensors present -> refuse (would run MTP block as a trunk layer).
    // - `nextn > 0` without `.nextn.` tensors -> valid trunk-only pack (MTP stripped out) UNLESS
    //   any tensor named `blk.{i}.*` exists with `i >= trunk_layers` (which would silently drop a real layer).
    if (idx.tensors.count() > 0) {
        if (nextn == 0 and idx.has_mtp_tensors) return meta.refuse("qwen4exp.nextn_predict_layers", "at least 1, because the pack has MTP tensors", .{});
        if (nextn > 0 and !idx.has_mtp_tensors) {
            var it = idx.tensors.keyIterator();
            while (it.next()) |name_ptr| {
                const name = name_ptr.*;
                if (std.mem.startsWith(u8, name, "blk.")) {
                    const rest = name["blk.".len..];
                    if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
                        if (std.fmt.parseInt(u32, rest[0..dot], 10)) |layer_idx| {
                            if (layer_idx >= trunk_layers) return meta.refuse("qwen4exp.nextn_predict_layers", "0, because the pack has no MTP tensors, and {s} is in one of its last layers", .{name});
                        } else |_| {}
                    }
                }
            }
        }
    }

    // 5. `embedding_length` & `vocab_size`: derive from `token_embd.weight` / `output.weight`; refuse if neither exists or contradicts.
    const emb_t = idx.get("token_embd.weight");
    const out_t = idx.get("output.weight");
    const derived_hidden: ?u32 = if (emb_t) |t| std.math.cast(u32, t.dims[0]) else if (out_t) |t| std.math.cast(u32, t.dims[0]) else null;
    const hidden_size: u32 = if (readU32Key(&merged, "qwen4exp.embedding_length", diag)) |v| v else if (derived_hidden) |dh| blk: {
        diag.addWarningFmt("{s}: missing GGUF key 'qwen4exp.embedding_length'; using {d} ({s})", .{
            primary_shard, dh, GGUF_REPLACEMENTS.embedding_length.source.label(),
        });
        break :blk dh;
    } else return meta.refuse("qwen4exp.embedding_length", "a whole number above 0, because there is no token_embd.weight to take it from", .{});
    if (hidden_size == 0) return meta.refuse("qwen4exp.embedding_length", "above 0", .{});
    if (emb_t) |t| {
        if (t.n_dims == 2 and t.dims[0] != hidden_size) return meta.refuse("qwen4exp.embedding_length", "{d}, as in token_embd.weight", .{t.dims[0]});
    }

    const tok_arr_opt: ?qf.gguf.ArrayInfo = if (merged.get("tokenizer.ggml.tokens")) |te|
        (if (te.val == .array and te.val.array.elem_type == .string and te.val.array.len > 0) te.val.array else null)
    else
        null;
    const derived_vocab: ?u32 = if (emb_t) |t| std.math.cast(u32, t.dims[1]) else if (out_t) |t| std.math.cast(u32, t.dims[1]) else null;
    const vocab_size: u32 = if (tok_arr_opt) |ta|
        (std.math.cast(u32, ta.len) orelse return meta.refuse("tokenizer.ggml.tokens", "a list of at most {d} texts", .{std.math.maxInt(u32)}))
    else if (derived_vocab) |dv| blk: {
        diag.addWarningFmt("{s}: missing GGUF key 'tokenizer.ggml.tokens'; using vocab_size={d} ({s})", .{
            primary_shard, dv, GGUF_REPLACEMENTS.vocab_size.source.label(),
        });
        break :blk dv;
    } else return meta.refuse("tokenizer.ggml.tokens", "a list of texts, because there is no token_embd.weight to take their number from", .{});
    if (emb_t) |t| {
        if (t.n_dims == 2 and t.dims[1] != vocab_size) return meta.refuse("tokenizer.ggml.tokens", "a list of {d} texts, as in token_embd.weight", .{t.dims[1]});
    }

    // 6. Attention, RoPE, HC, MoE, and QSA parameters (all via single replacement table).
    // Inspect first full-attention layer tensors for shape derivation & cross-checks.
    var first_full_layer: ?u32 = null;
    var tnb: [96]u8 = undefined;
    for (0..trunk_layers) |l| {
        const qn = std.fmt.bufPrint(&tnb, "blk.{d}.attn_q.weight", .{l}) catch continue;
        if (idx.get(qn) != null) {
            first_full_layer = @intCast(l);
            break;
        }
    }
    const sample_qnorm = if (first_full_layer) |fl| idx.get(std.fmt.bufPrint(&tnb, "blk.{d}.attn_q_norm.weight", .{fl}) catch "") else null;
    const sample_k = if (first_full_layer) |fl| idx.get(std.fmt.bufPrint(&tnb, "blk.{d}.attn_k.weight", .{fl}) catch "") else null;
    const sample_iqnorm = if (first_full_layer) |fl| idx.get(std.fmt.bufPrint(&tnb, "blk.{d}.indexer.q_norm.weight", .{fl}) catch "") else null;
    const sample_iq = if (first_full_layer) |fl| idx.get(std.fmt.bufPrint(&tnb, "blk.{d}.indexer.q_proj.weight", .{fl}) catch "") else null;

    const head_dim = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.attention.key_length",
        if (sample_qnorm) |t| std.math.cast(u32, t.dims[0]) else null,
        GGUF_REPLACEMENTS.DEFAULT_KEY_LENGTH,
        GGUF_REPLACEMENTS.key_length,
        diag,
    );
    if (sample_qnorm) |t| {
        if (t.dims[0] != head_dim) return meta.refuse("qwen4exp.attention.key_length", "{d}, as in blk.{d}.attn_q_norm.weight", .{ t.dims[0], first_full_layer.? });
    }
    if (head_dim == 0) return meta.refuse("qwen4exp.attention.key_length", "above 0", .{});

    const head_count = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.attention.head_count",
        null,
        GGUF_REPLACEMENTS.DEFAULT_HEAD_COUNT,
        GGUF_REPLACEMENTS.head_count,
        diag,
    );
    const derived_kv_heads: ?u32 = if (sample_k) |t| (if (t.dims[1] % head_dim == 0) std.math.cast(u32, t.dims[1] / head_dim) else null) else null;
    const head_count_kv = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.attention.head_count_kv",
        derived_kv_heads,
        GGUF_REPLACEMENTS.DEFAULT_HEAD_COUNT_KV,
        GGUF_REPLACEMENTS.head_count_kv,
        diag,
    );
    const context_length = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.context_length",
        null,
        GGUF_REPLACEMENTS.DEFAULT_CONTEXT_LENGTH,
        GGUF_REPLACEMENTS.context_length,
        diag,
    );
    if (context_length == 0) return meta.refuse("qwen4exp.context_length", "above 0", .{});

    const rms_eps = resolveF32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.attention.layer_norm_rms_epsilon",
        GGUF_REPLACEMENTS.DEFAULT_RMS_EPS,
        GGUF_REPLACEMENTS.rms_eps,
        diag,
    );
    if (!std.math.isFinite(rms_eps) or rms_eps <= 0.0) return meta.refuse("qwen4exp.attention.layer_norm_rms_epsilon", "a finite number above 0", .{});

    const rope_theta = resolveF32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.rope.freq_base",
        GGUF_REPLACEMENTS.DEFAULT_ROPE_FREQ_BASE,
        GGUF_REPLACEMENTS.rope_freq_base,
        diag,
    );
    if (!std.math.isFinite(rope_theta) or rope_theta <= 0.0) return meta.refuse("qwen4exp.rope.freq_base", "a finite number above 0", .{});

    const rope_dim = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.rope.dimension_count",
        null,
        GGUF_REPLACEMENTS.DEFAULT_ROPE_DIM_COUNT,
        GGUF_REPLACEMENTS.rope_dim_count,
        diag,
    );
    if (rope_dim == 0 or rope_dim > head_dim) return meta.refuse("qwen4exp.rope.dimension_count", "from 1 to qwen4exp.attention.key_length ({d})", .{head_dim});

    // Every kernel has plain RoPE. As in llama.cpp, a factor without a type means linear scaling.
    if (merged.get("qwen4exp.rope.scaling.type")) |ent| {
        if (ent.val != .string or !std.mem.eql(u8, ent.val.string, "none")) return meta.refuse("qwen4exp.rope.scaling.type", "\"none\", because this engine serves only plain RoPE", .{});
    } else if (merged.contains("qwen4exp.rope.scaling.factor")) {
        if (readF32Key(&merged, "qwen4exp.rope.scaling.factor", diag) != 1.0) return meta.refuse("qwen4exp.rope.scaling.factor", "1, because this engine serves only plain RoPE", .{});
    }

    const full_attn_interval = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.full_attention_interval",
        null,
        GGUF_REPLACEMENTS.DEFAULT_FULL_ATTN_INTERVAL,
        GGUF_REPLACEMENTS.full_attention_interval,
        diag,
    );
    if (full_attn_interval == 0) return meta.refuse("qwen4exp.full_attention_interval", "above 0", .{});

    // `attention.recurrent_layers`: bool array of length `block_count`, cross-checked vs tensors.
    var layer_is_global: [128]bool = @splat(false);
    var has_explicit_layer_types = false;
    if (merged.get("qwen4exp.attention.recurrent_layers")) |rl_ent| {
        if (rl_ent.val == .array and rl_ent.val.array.elem_type == .bool_ and rl_ent.val.array.len == block_count) {
            has_explicit_layer_types = true;
            for (0..trunk_layers) |l| {
                layer_is_global[l] = rl_ent.val.array.raw_bytes[l] == 0;
            }
        } else {
            diag.addWarningFmt("{s}: key 'qwen4exp.attention.recurrent_layers' has unexpected type/len; deriving from tensors/interval", .{rl_ent.shard_name});
        }
    } else {
        diag.addWarningFmt("{s}: missing GGUF key 'qwen4exp.attention.recurrent_layers'; using {s}", .{
            primary_shard, GGUF_REPLACEMENTS.recurrent_layers.default_desc,
        });
    }
    // A second buffer: both names are in use at the same time.
    var gate_nb: [96]u8 = undefined;
    if (!has_explicit_layer_types) {
        for (0..trunk_layers) |l| {
            const qn = std.fmt.bufPrint(&tnb, "blk.{d}.attn_q.weight", .{l}) catch "";
            const gn = std.fmt.bufPrint(&gate_nb, "blk.{d}.attn_qkv_gate.weight", .{l}) catch "";
            if (idx.get(qn) != null) {
                layer_is_global[l] = true;
            } else if (idx.get(gn) != null) {
                layer_is_global[l] = false;
            } else {
                layer_is_global[l] = ((l + 1) % full_attn_interval) == 0;
            }
        }
        has_explicit_layer_types = true;
    } else {
        // Cross-check explicit recurrent_layers against actual per-layer tensors.
        for (0..trunk_layers) |l| {
            const qn = std.fmt.bufPrint(&tnb, "blk.{d}.attn_q.weight", .{l}) catch "";
            const gn = std.fmt.bufPrint(&gate_nb, "blk.{d}.attn_qkv_gate.weight", .{l}) catch "";
            const has_gate = idx.get(gn) != null;
            const has_query = idx.get(qn) != null;
            if (has_gate == has_query or layer_is_global[l] == has_query) continue;
            return meta.refuseEntry("qwen4exp.attention.recurrent_layers", l, .{ .json = .{ .bool = !layer_is_global[l] } }, "{}, because the pack has blk.{d}.{s}.weight", .{
                has_gate, l, if (has_gate) "attn_qkv_gate" else "attn_q",
            });
        }
    }

    const hc_norm_t = idx.get("output_hc_norm.weight");
    const hc_dn_t = idx.get("output_hc_down.weight");
    const derived_hc_count: ?u32 = if (hc_norm_t) |t| (if (t.dims[0] % hidden_size == 0) std.math.cast(u32, t.dims[0] / hidden_size) else null) else null;
    const hc_count = resolveU32WithWarn(&merged, primary_shard, "qwen4exp.hyper_connection.count", derived_hc_count, GGUF_REPLACEMENTS.DEFAULT_HC_COUNT, GGUF_REPLACEMENTS.hc_count, diag);
    const derived_hc_lr: ?u32 = if (hc_dn_t) |t| std.math.cast(u32, t.dims[1]) else null;
    const hc_lowrank = resolveU32WithWarn(&merged, primary_shard, "qwen4exp.hyper_connection.low_rank", derived_hc_lr, GGUF_REPLACEMENTS.DEFAULT_HC_LOW_RANK, GGUF_REPLACEMENTS.hc_low_rank, diag);

    const moe_gate_t = idx.get("blk.0.ffn_gate_exps.weight");
    const shexp_t = idx.get("blk.0.ffn_gate_shexp.weight");
    const expert_count = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.expert_count",
        if (moe_gate_t) |t| (if (t.n_dims == 3) std.math.cast(u32, t.dims[2]) else null) else null,
        GGUF_REPLACEMENTS.DEFAULT_EXPERT_COUNT,
        GGUF_REPLACEMENTS.expert_count,
        diag,
    );
    if (moe_gate_t) |t| {
        if (t.n_dims == 3 and t.dims[2] != expert_count) return meta.refuse("qwen4exp.expert_count", "{d}, as in blk.0.ffn_gate_exps.weight", .{t.dims[2]});
    }
    const expert_used_count = resolveU32WithWarn(&merged, primary_shard, "qwen4exp.expert_used_count", null, GGUF_REPLACEMENTS.DEFAULT_EXPERT_USED_COUNT, GGUF_REPLACEMENTS.expert_used_count, diag);
    if (expert_used_count > expert_count) return meta.refuse("qwen4exp.expert_used_count", "at most qwen4exp.expert_count ({d})", .{expert_count});
    const moe_inter = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.expert_feed_forward_length",
        if (moe_gate_t) |t| (if (t.n_dims == 3) std.math.cast(u32, t.dims[1]) else null) else null,
        GGUF_REPLACEMENTS.DEFAULT_EXPERT_FFN_LEN,
        GGUF_REPLACEMENTS.expert_ffn_len,
        diag,
    );
    if (moe_gate_t) |t| {
        if (t.n_dims == 3 and t.dims[1] != moe_inter) return meta.refuse("qwen4exp.expert_feed_forward_length", "{d}, as in blk.0.ffn_gate_exps.weight", .{t.dims[1]});
    }
    const shared_inter = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.expert_shared_feed_forward_length",
        if (shexp_t) |t| (if (t.n_dims == 2) std.math.cast(u32, t.dims[1]) else null) else null,
        GGUF_REPLACEMENTS.DEFAULT_SHARED_FFN_LEN,
        GGUF_REPLACEMENTS.shared_ffn_len,
        diag,
    );

    // 7. QSA indexer fields.
    const idx_key_len = resolveU32WithWarn(
        &merged,
        primary_shard,
        "qwen4exp.attention.indexer.key_length",
        if (sample_iqnorm) |t| std.math.cast(u32, t.dims[0]) else null,
        GGUF_REPLACEMENTS.DEFAULT_INDEXER_KEY_LEN,
        GGUF_REPLACEMENTS.indexer_key_len,
        diag,
    );
    const derived_idx_heads: ?u32 = if (sample_iq) |t| (if (idx_key_len > 0 and t.dims[1] % idx_key_len == 0) std.math.cast(u32, t.dims[1] / idx_key_len) else null) else null;
    const idx_heads = resolveU32WithWarn(&merged, primary_shard, "qwen4exp.attention.indexer.head_count", derived_idx_heads, GGUF_REPLACEMENTS.DEFAULT_INDEXER_HEAD_COUNT, GGUF_REPLACEMENTS.indexer_head_count, diag);
    const idx_top_k = resolveU32WithWarn(&merged, primary_shard, "qwen4exp.attention.indexer.top_k", null, GGUF_REPLACEMENTS.DEFAULT_INDEXER_TOP_K, GGUF_REPLACEMENTS.indexer_top_k, diag);

    var compress_ratio: u32 = GGUF_REPLACEMENTS.DEFAULT_COMPRESS_RATIO;
    if (merged.get("qwen4exp.attention.compress_ratios")) |cr_ent| {
        if (cr_ent.val == .array and cr_ent.val.array.len == block_count) {
            var found_ratio: ?u32 = null;
            for (0..trunk_layers) |l| {
                if (!layer_is_global[l]) continue;
                const rv = readArrayElemExactU64(cr_ent.val.array, l) orelse continue;
                const r32 = std.math.cast(u32, rv) orelse continue;
                if (r32 == 0) continue;
                if (found_ratio) |prev| {
                    if (prev != r32) return meta.refuseEntry("qwen4exp.attention.compress_ratios", l, .{ .int = r32 }, "{d}, as for the full-attention layers before it", .{prev});
                } else {
                    found_ratio = r32;
                }
            }
            if (found_ratio) |r| {
                compress_ratio = r;
            } else {
                diag.addWarningFmt("{s}: qwen4exp.attention.compress_ratios has no positive full-attn entry; using {d} ({s})", .{
                    cr_ent.shard_name, GGUF_REPLACEMENTS.DEFAULT_COMPRESS_RATIO, GGUF_REPLACEMENTS.compress_ratios.source.label(),
                });
            }
        } else {
            diag.addWarningFmt("{s}: key 'qwen4exp.attention.compress_ratios' has unexpected type/len; using {d} ({s})", .{
                cr_ent.shard_name, GGUF_REPLACEMENTS.DEFAULT_COMPRESS_RATIO, GGUF_REPLACEMENTS.compress_ratios.source.label(),
            });
        }
    } else {
        diag.addWarningFmt("{s}: missing GGUF key 'qwen4exp.attention.compress_ratios'; using {d} ({s})", .{
            primary_shard, GGUF_REPLACEMENTS.DEFAULT_COMPRESS_RATIO, GGUF_REPLACEMENTS.compress_ratios.source.label(),
        });
    }

    // 8. PLE Engram metadata & single `ple_ngram` build.
    const ple_table_t = idx.get("per_layer_token_embd.weight");
    const has_ple_key = merged.get("qwen4exp.ple.layers") != null;
    const has_ple = ple_table_t != null or has_ple_key;

    var ple_layer_idx: ?u32 = null;
    var ple_conv_kernel: u32 = GGUF_REPLACEMENTS.DEFAULT_PLE_CONV_KERNEL;
    var ple_eos: u32 = GGUF_REPLACEMENTS.DEFAULT_PLE_EOS_TOKEN_ID;
    var ple_ngram_size: u32 = GGUF_REPLACEMENTS.DEFAULT_PLE_NGRAM_SIZE;
    var ple_heads_per_ngram: u32 = GGUF_REPLACEMENTS.DEFAULT_PLE_HEADS_PER_NGRAM;
    var ple_ng: ?ple_hash.NgramHash = null;

    if (has_ple) {
        // Detect which layer actually holds `blk.{l}.ple_key.weight` (shape cross-check + derivation).
        var tensor_ple_layer: ?u32 = null;
        for (0..trunk_layers) |l| {
            const pk = std.fmt.bufPrint(&tnb, "blk.{d}.ple_key.weight", .{l}) catch continue;
            if (idx.get(pk) != null) {
                tensor_ple_layer = @intCast(l);
                break;
            }
        }

        // Refuse `qwen4exp.ple.layers` when present with length != 1 (#182 item 3; matches
        // `llama.cpp@3a4d30417d94` `qwen4exp.cpp:94-97`), keeping fallback when genuinely absent.
        if (merged.get("qwen4exp.ple.layers")) |ple_ent| {
            if (ple_ent.val == .array and ple_ent.val.array.len != 1) return meta.refuse("qwen4exp.ple.layers", "a list of 1 layer", .{});
        }

        var tmp_ple_layer: [1]u64 = .{0};
        if (readArrayU64Fixed(&merged, "qwen4exp.ple.layers", .int32, &tmp_ple_layer, diag)) {
            const value: config_refusal.Value = .{ .int = tmp_ple_layer[0] };
            if (tmp_ple_layer[0] >= trunk_layers) return meta.refuseEntry("qwen4exp.ple.layers", 0, value, "a layer from 0 to {d}", .{trunk_layers - 1});
            const pl: u32 = @intCast(tmp_ple_layer[0]);
            if (tensor_ple_layer) |tpl| {
                if (tpl != pl) return meta.refuseEntry("qwen4exp.ple.layers", 0, value, "{d}, because the pack has blk.{d}.ple_key.weight", .{ tpl, tpl });
            }
            ple_layer_idx = pl;
        } else {
            const chosen = tensor_ple_layer orelse GGUF_REPLACEMENTS.DEFAULT_PLE_LAYER;
            if (chosen >= trunk_layers) return meta.refuse("qwen4exp.ple.layers", "a list of 1 layer from 0 to {d}", .{trunk_layers - 1});
            diag.addWarningFmt("{s}: missing GGUF key 'qwen4exp.ple.layers'; using [{d}] ({s})", .{
                primary_shard,
                chosen,
                if (tensor_ple_layer != null) ReplacementSource.tensor_shape.label() else ReplacementSource.llama_cpp_qwen4exp.label(),
            });
            ple_layer_idx = chosen;
        }

        const sample_ple_conv = idx.get(std.fmt.bufPrint(&tnb, "blk.{d}.ple_conv1d.weight", .{ple_layer_idx.?}) catch "");
        ple_conv_kernel = resolveU32WithWarn(
            &merged,
            primary_shard,
            "qwen4exp.ple.conv_kernel",
            if (sample_ple_conv) |t| std.math.cast(u32, t.dims[0]) else null,
            GGUF_REPLACEMENTS.DEFAULT_PLE_CONV_KERNEL,
            GGUF_REPLACEMENTS.ple_conv_kernel,
            diag,
        );
        ple_ngram_size = resolveU32WithWarn(&merged, primary_shard, "qwen4exp.ple.ngram_size", null, GGUF_REPLACEMENTS.DEFAULT_PLE_NGRAM_SIZE, GGUF_REPLACEMENTS.ple_ngram_size, diag);
        ple_heads_per_ngram = resolveU32WithWarn(&merged, primary_shard, "qwen4exp.ple.heads_per_ngram", null, GGUF_REPLACEMENTS.DEFAULT_PLE_HEADS_PER_NGRAM, GGUF_REPLACEMENTS.ple_heads_per_ngram, diag);
        ple_eos = resolveU32WithWarn(&merged, primary_shard, "qwen4exp.ple.eos_token_id", null, GGUF_REPLACEMENTS.DEFAULT_PLE_EOS_TOKEN_ID, GGUF_REPLACEMENTS.ple_eos_token_id, diag);
        const ple_head_dim = resolveU32WithWarn(
            &merged,
            primary_shard,
            "qwen4exp.embedding_length_per_layer_input",
            if (ple_table_t) |t| std.math.cast(u32, t.dims[0]) else null,
            GGUF_REPLACEMENTS.DEFAULT_PLE_HEAD_DIM,
            GGUF_REPLACEMENTS.ple_head_dim,
            diag,
        );
        if (ple_table_t) |t| {
            const key = "qwen4exp.embedding_length_per_layer_input";
            if (t.n_dims != 2) {
                diag.setRefusalFmt("{s}: per_layer_token_embd.weight has {d} dimensions, it must have 2", .{ primary_shard, t.n_dims });
                return error.InvalidTensorDims;
            }
            if (t.dims[0] != ple_head_dim) return meta.refuse(key, "{d}, as in per_layer_token_embd.weight", .{t.dims[0]});
            if (@as(u64, ple_head_dim) * 16 != hidden_size) return meta.refuse(key, "a 16th of qwen4exp.embedding_length ({d})", .{hidden_size});
        }

        // Engram hash tables cannot be guessed — refuse naming the missing key and why.
        var mults: [3]u64 = undefined;
        var offsets: [16]u64 = undefined;
        var vocabs: [16]u64 = undefined;
        for ([_][]const u8{ "qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets", "qwen4exp.ple.head_vocab_sizes" }, [_][]u64{ &mults, &offsets, &vocabs }) |key, out| {
            if (!readArrayU64Fixed(&merged, key, .uint64, out, diag)) return meta.refuse(key, "a list of {d} whole numbers, because the n-gram hash cannot be made without it", .{out.len});
        }

        if (ple_ngram_size != rdna_plan.SUPPORTED_PLE_NGRAM_SIZE) return meta.refuse("qwen4exp.ple.ngram_size", "{d}", .{rdna_plan.SUPPORTED_PLE_NGRAM_SIZE});
        if (ple_heads_per_ngram != rdna_plan.SUPPORTED_PLE_HEADS_PER_NGRAM) return meta.refuse("qwen4exp.ple.heads_per_ngram", "{d}", .{rdna_plan.SUPPORTED_PLE_HEADS_PER_NGRAM});
        // Match `llama.cpp@3a4d30417d94` `qwen4exp.cpp:139-146`: PLE head vocab, offset, and
        // offset + vocab must fit within INT32_MAX (#182 item 4).
        const max_ple_i32: u64 = std.math.maxInt(i32);
        var max_end: u64 = 0;
        for (0..16) |i| {
            if (vocabs[i] == 0 or vocabs[i] > max_ple_i32) return meta.refuseEntry("qwen4exp.ple.head_vocab_sizes", i, .{ .int = vocabs[i] }, "from 1 to {d}", .{max_ple_i32});
            const offset: config_refusal.Value = .{ .int = offsets[i] };
            if (offsets[i] > max_ple_i32) return meta.refuseEntry("qwen4exp.ple.head_offsets", i, offset, "from 0 to {d}", .{max_ple_i32});
            const end = offsets[i] + vocabs[i];
            const limit = if (ple_table_t) |t| @min(t.dims[1], max_ple_i32) else max_ple_i32;
            if (end > limit) return meta.refuseEntry("qwen4exp.ple.head_offsets", i, offset, "low enough that the head ends at row {d} or before; with qwen4exp.ple.head_vocab_sizes[{d}] ({d}) it ends at {d}", .{ limit, i, vocabs[i], end });
            if (end > max_end) max_end = end;
        }
        var nh: ple_hash.NgramHash = .{
            .ngram_size = ple_ngram_size,
            .heads_per_ngram = ple_heads_per_ngram,
            .n_heads = 16,
            .eos = ple_eos,
            .total_rows = max_end,
        };
        for (0..3) |i| nh.multipliers[i] = @bitCast(mults[i]);
        for (0..16) |i| {
            nh.vocab[i] = @intCast(vocabs[i]);
            nh.offsets[i] = @intCast(offsets[i]);
        }
        ple_ng = nh;
    }

    // 9. Assemble immutable Config.
    var cfg: config.Config = .{
        .model_type = "qwen4_moe",
        .pack_format = .rdna_gguf,
        .from_gguf = true,
        .norm_convention = .folded,
        .gdn_state_f32 = true,
        .hidden_size = hidden_size,
        .num_hidden_layers = trunk_layers,
        .num_nextn_predict_layers = nextn,
        .num_attention_heads = head_count,
        .num_key_value_heads = head_count_kv,
        .head_dim = head_dim,
        .vocab_size = vocab_size,
        .max_position_embeddings = context_length,
        .rms_norm_eps = rms_eps,
        .rope_theta = rope_theta,
        .partial_rotary_factor = @as(f32, @floatFromInt(rope_dim)) / @as(f32, @floatFromInt(head_dim)),
        .full_attention_interval = full_attn_interval,
        .has_explicit_layer_types = has_explicit_layer_types,
        .layer_is_global = layer_is_global,
        .hc_count = hc_count,
        .hc_lowrank = hc_lowrank,
        .has_ple = has_ple,
        .ple_layer_idx = ple_layer_idx,
        .ple_conv_kernel = ple_conv_kernel,
        .ngram_eos = ple_eos,
        .ple = .{
            .ngram_size = ple_ngram_size,
            .heads_per_ngram = ple_heads_per_ngram,
        },
        .qsa = .{
            .n_heads = idx_heads,
            .head_dim = idx_key_len,
            .budget = idx_top_k,
            .compress_ratio = compress_ratio,
        },
        .num_experts = expert_count,
        .num_experts_per_tok = expert_used_count,
        .moe_intermediate_size = moe_inter,
        .shared_expert_intermediate_size = shared_inter,
    };

    // 10. Tokenizer-derived stop IDs (`llama.cpp` `special_eog_ids` rule; NEVER reads `ple.eos_token_id`).
    const tok_eos = resolveU32WithWarn(&merged, primary_shard, "tokenizer.ggml.eos_token_id", null, GGUF_REPLACEMENTS.DEFAULT_TOK_EOS_TOKEN_ID, GGUF_REPLACEMENTS.tok_eos_token_id, diag);
    // The first three always have room.
    cfg.addEos(tok_eos) catch unreachable;
    if (readU32Key(&merged, "tokenizer.ggml.eot_token_id", diag)) |eot| cfg.addEos(eot) catch unreachable;
    if (readU32Key(&merged, "tokenizer.ggml.eom_token_id", diag)) |eom| cfg.addEos(eom) catch unreachable;
    comptime std.debug.assert(config.MAX_END_TOKENS >= 3);
    if (tok_arr_opt) |ta| {
        if (ta.stringIterator()) |it_init| {
            var it = it_init;
            var tid: u32 = 0;
            while (it.next() catch null) |tok_str| : (tid += 1) {
                if (isSpecialEogLiteral(tok_str)) {
                    cfg.addEos(tid) catch return meta.refuseEntry("tokenizer.ggml.tokens", tid, .{ .json = .{ .string = tok_str } }, "one of at most {d} different end tokens", .{config.MAX_END_TOKENS});
                }
            }
        } else |_| {}
    }

    try cfg.validate(primary_shard, &diag.refusal_text);

    return .{
        .cfg = cfg,
        .ple_ngram = ple_ng,
        .source = .gguf,
        .raw_config_json = &.{},
        .owns_raw_config_json = false,
    };
}

// ── Unit Tests (#111: single owner, warn-and-continue, exact conversion, minimal refusals) ──

const TestGgufBuilder = struct {
    allocator: Allocator,
    kvs: std.ArrayList(u8) = .empty,
    kv_count: u64 = 0,
    tensors: std.ArrayList(u8) = .empty,
    tensor_count: u64 = 0,
    /// The keys that `putBaseline` leaves out.
    replaced: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *TestGgufBuilder) void {
        self.replaced.deinit(self.allocator);
        self.kvs.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
    }

    fn putStr(self: *TestGgufBuilder, k: []const u8, v: []const u8) !void {
        try self.putKey(k, 8);
        try self.appendU64(v.len);
        try self.kvs.appendSlice(self.allocator, v);
    }

    fn putU32(self: *TestGgufBuilder, k: []const u8, v: u32) !void {
        try self.putKey(k, 4);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, v, .little);
        try self.kvs.appendSlice(self.allocator, &b);
    }

    fn putI64(self: *TestGgufBuilder, k: []const u8, v: i64) !void {
        try self.putKey(k, 11);
        var b: [8]u8 = undefined;
        std.mem.writeInt(i64, &b, v, .little);
        try self.kvs.appendSlice(self.allocator, &b);
    }

    fn putF32(self: *TestGgufBuilder, k: []const u8, v: f32) !void {
        try self.putKey(k, 6);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @bitCast(v), .little);
        try self.kvs.appendSlice(self.allocator, &b);
    }

    fn putF64(self: *TestGgufBuilder, k: []const u8, v: f64) !void {
        try self.putKey(k, 12);
        var b: [8]u8 = undefined;
        std.mem.writeInt(u64, &b, @bitCast(v), .little);
        try self.kvs.appendSlice(self.allocator, &b);
    }

    fn putBoolArr(self: *TestGgufBuilder, k: []const u8, vals: []const bool) !void {
        try self.putKey(k, 9);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, 7, .little); // bool
        try self.kvs.appendSlice(self.allocator, &b);
        try self.appendU64(vals.len);
        for (vals) |v| try self.kvs.append(self.allocator, if (v) 1 else 0);
    }

    fn putI32Arr(self: *TestGgufBuilder, k: []const u8, vals: []const i32) !void {
        try self.putKey(k, 9);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, 5, .little); // int32
        try self.kvs.appendSlice(self.allocator, &b);
        try self.appendU64(vals.len);
        for (vals) |v| {
            std.mem.writeInt(i32, &b, v, .little);
            try self.kvs.appendSlice(self.allocator, &b);
        }
    }

    fn putU64Arr(self: *TestGgufBuilder, k: []const u8, vals: []const u64) !void {
        try self.putKey(k, 9);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, 10, .little); // uint64
        try self.kvs.appendSlice(self.allocator, &b);
        try self.appendU64(vals.len);
        var b8: [8]u8 = undefined;
        for (vals) |v| {
            std.mem.writeInt(u64, &b8, v, .little);
            try self.kvs.appendSlice(self.allocator, &b8);
        }
    }

    fn putStrArr(self: *TestGgufBuilder, k: []const u8, vals: []const []const u8) !void {
        try self.putKey(k, 9);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, 8, .little); // string
        try self.kvs.appendSlice(self.allocator, &b);
        try self.appendU64(vals.len);
        for (vals) |s| {
            try self.appendU64(s.len);
            try self.kvs.appendSlice(self.allocator, s);
        }
    }

    fn putU16(self: *TestGgufBuilder, k: []const u8, v: u16) !void {
        try self.putKey(k, 2);
        var b: [2]u8 = undefined;
        std.mem.writeInt(u16, &b, v, .little);
        try self.kvs.appendSlice(self.allocator, &b);
    }

    fn putI32(self: *TestGgufBuilder, k: []const u8, v: i32) !void {
        try self.putKey(k, 5);
        var b: [4]u8 = undefined;
        std.mem.writeInt(i32, &b, v, .little);
        try self.kvs.appendSlice(self.allocator, &b);
    }

    fn addTensor(self: *TestGgufBuilder, name: []const u8, dims: []const u64, ggml_type: u32) !void {
        return self.addTensorAt(name, dims, ggml_type, 0);
    }

    fn addTensorAt(self: *TestGgufBuilder, name: []const u8, dims: []const u64, ggml_type: u32, rel_offset: u64) !void {
        var b8: [8]u8 = undefined;
        var b4: [4]u8 = undefined;
        std.mem.writeInt(u64, &b8, name.len, .little);
        try self.tensors.appendSlice(self.allocator, &b8);
        try self.tensors.appendSlice(self.allocator, name);
        std.mem.writeInt(u32, &b4, @intCast(dims.len), .little);
        try self.tensors.appendSlice(self.allocator, &b4);
        for (dims) |d| {
            std.mem.writeInt(u64, &b8, d, .little);
            try self.tensors.appendSlice(self.allocator, &b8);
        }
        std.mem.writeInt(u32, &b4, ggml_type, .little);
        try self.tensors.appendSlice(self.allocator, &b4);
        std.mem.writeInt(u64, &b8, rel_offset, .little);
        try self.tensors.appendSlice(self.allocator, &b8);
        self.tensor_count += 1;
    }

    fn putKey(self: *TestGgufBuilder, k: []const u8, vtype: u32) !void {
        try self.appendU64(k.len);
        try self.kvs.appendSlice(self.allocator, k);
        var b4: [4]u8 = undefined;
        std.mem.writeInt(u32, &b4, vtype, .little);
        try self.kvs.appendSlice(self.allocator, &b4);
        self.kv_count += 1;
    }

    fn appendU64(self: *TestGgufBuilder, v: u64) !void {
        var b8: [8]u8 = undefined;
        std.mem.writeInt(u64, &b8, v, .little);
        try self.kvs.appendSlice(self.allocator, &b8);
    }

    fn finish(self: *const TestGgufBuilder, allocator: Allocator) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.appendSlice(allocator, "GGUF");
        var b4: [4]u8 = undefined;
        var b8: [8]u8 = undefined;
        std.mem.writeInt(u32, &b4, 3, .little);
        try out.appendSlice(allocator, &b4);
        std.mem.writeInt(u64, &b8, self.tensor_count, .little);
        try out.appendSlice(allocator, &b8);
        std.mem.writeInt(u64, &b8, self.kv_count, .little);
        try out.appendSlice(allocator, &b8);
        try out.appendSlice(allocator, self.kvs.items);
        try out.appendSlice(allocator, self.tensors.items);
        // Pad to 32-byte boundary + small payload.
        while (out.items.len % 32 != 0) try out.append(allocator, 0);
        try out.appendNTimes(allocator, 0, 64);
        return out.toOwnedSlice(allocator);
    }
};

/// For tests: a GGUF whose metadata opens. It has only the tensors that the config needs.
pub fn buildBaselineQwen4Gguf(allocator: Allocator, skip_key: ?[]const u8) ![]u8 {
    var b: TestGgufBuilder = .{ .allocator = allocator };
    defer b.deinit();
    if (skip_key) |k| try b.replaced.append(allocator, k);
    try putBaseline(&b);
    try addBaselineTensors(&b);
    return b.finish(allocator);
}

/// The metadata of a small pack that opens, without the keys in `b.replaced`.
fn putBaseline(b: *TestGgufBuilder) !void {
    const skip_key = b.replaced.items;
    const want = struct {
        fn ok(skip: []const []const u8, k: []const u8) bool {
            for (skip) |s| if (std.mem.eql(u8, s, k)) return false;
            return true;
        }
    }.ok;

    if (want(skip_key, "general.architecture")) try b.putStr("general.architecture", "qwen4exp");
    if (want(skip_key, "qwen4exp.block_count")) try b.putU32("qwen4exp.block_count", 4);
    if (want(skip_key, "qwen4exp.nextn_predict_layers")) try b.putU32("qwen4exp.nextn_predict_layers", 0);
    if (want(skip_key, "qwen4exp.embedding_length")) try b.putU32("qwen4exp.embedding_length", 2048);
    if (want(skip_key, "qwen4exp.attention.head_count")) try b.putU32("qwen4exp.attention.head_count", 16);
    if (want(skip_key, "qwen4exp.attention.head_count_kv")) try b.putU32("qwen4exp.attention.head_count_kv", 2);
    if (want(skip_key, "qwen4exp.attention.key_length")) try b.putU32("qwen4exp.attention.key_length", 256);
    if (want(skip_key, "qwen4exp.context_length")) try b.putU32("qwen4exp.context_length", 1_048_576);
    if (want(skip_key, "qwen4exp.attention.layer_norm_rms_epsilon")) try b.putF32("qwen4exp.attention.layer_norm_rms_epsilon", 1.0e-6);
    if (want(skip_key, "qwen4exp.rope.freq_base")) try b.putF32("qwen4exp.rope.freq_base", 10_000_000.0);
    if (want(skip_key, "qwen4exp.rope.dimension_count")) try b.putU32("qwen4exp.rope.dimension_count", 64);
    if (want(skip_key, "qwen4exp.full_attention_interval")) try b.putU32("qwen4exp.full_attention_interval", 4);
    if (want(skip_key, "qwen4exp.attention.recurrent_layers")) try b.putBoolArr("qwen4exp.attention.recurrent_layers", &.{ true, true, true, false });
    if (want(skip_key, "qwen4exp.hyper_connection.count")) try b.putU32("qwen4exp.hyper_connection.count", 4);
    if (want(skip_key, "qwen4exp.hyper_connection.low_rank")) try b.putU32("qwen4exp.hyper_connection.low_rank", 256);
    if (want(skip_key, "qwen4exp.expert_count")) try b.putU32("qwen4exp.expert_count", 256);
    if (want(skip_key, "qwen4exp.expert_used_count")) try b.putU32("qwen4exp.expert_used_count", 8);
    if (want(skip_key, "qwen4exp.expert_feed_forward_length")) try b.putU32("qwen4exp.expert_feed_forward_length", 512);
    if (want(skip_key, "qwen4exp.expert_shared_feed_forward_length")) try b.putU32("qwen4exp.expert_shared_feed_forward_length", 512);
    if (want(skip_key, "qwen4exp.attention.indexer.head_count")) try b.putU32("qwen4exp.attention.indexer.head_count", 4);
    if (want(skip_key, "qwen4exp.attention.indexer.key_length")) try b.putU32("qwen4exp.attention.indexer.key_length", 128);
    if (want(skip_key, "qwen4exp.attention.indexer.top_k")) try b.putU32("qwen4exp.attention.indexer.top_k", 2048);
    if (want(skip_key, "qwen4exp.attention.compress_ratios")) try b.putI32Arr("qwen4exp.attention.compress_ratios", &.{ 0, 0, 0, 4 });
    if (want(skip_key, "qwen4exp.ple.layers")) try b.putI32Arr("qwen4exp.ple.layers", &.{1});
    if (want(skip_key, "qwen4exp.ple.conv_kernel")) try b.putU32("qwen4exp.ple.conv_kernel", 4);
    if (want(skip_key, "qwen4exp.ple.ngram_size")) try b.putU32("qwen4exp.ple.ngram_size", 3);
    if (want(skip_key, "qwen4exp.ple.heads_per_ngram")) try b.putU32("qwen4exp.ple.heads_per_ngram", 8);
    if (want(skip_key, "qwen4exp.embedding_length_per_layer_input")) try b.putU32("qwen4exp.embedding_length_per_layer_input", 128);
    if (want(skip_key, "qwen4exp.ple.eos_token_id")) try b.putU32("qwen4exp.ple.eos_token_id", 248_044);
    if (want(skip_key, "qwen4exp.ple.layer_multipliers")) try b.putU64Arr("qwen4exp.ple.layer_multipliers", &.{ 3, 5, 7 });
    var offs: [16]u64 = undefined;
    var vocs: [16]u64 = undefined;
    for (0..16) |i| {
        offs[i] = i * 64;
        vocs[i] = 64;
    }
    if (want(skip_key, "qwen4exp.ple.head_offsets")) try b.putU64Arr("qwen4exp.ple.head_offsets", &offs);
    if (want(skip_key, "qwen4exp.ple.head_vocab_sizes")) try b.putU64Arr("qwen4exp.ple.head_vocab_sizes", &vocs);
    if (want(skip_key, "tokenizer.ggml.eos_token_id")) try b.putU32("tokenizer.ggml.eos_token_id", GGUF_REPLACEMENTS.DEFAULT_TOK_EOS_TOKEN_ID);
    if (want(skip_key, "tokenizer.ggml.tokens")) try b.putStrArr("tokenizer.ggml.tokens", &.{ "a", "<|endoftext|>", "<|im_end|>", "b" });
}

fn addBaselineTensors(b: *TestGgufBuilder) !void {
    try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
    try b.addTensor("per_layer_token_embd.weight", &.{ 128, 1024 }, 20); // iq4_nl
    try b.addTensor("blk.0.attn_qkv_gate.weight", &.{ 2048, 12288 }, 2);
    try b.addTensor("blk.1.ple_key.weight", &.{ 2048, 8192 }, 30);
    try b.addTensor("blk.3.attn_q.weight", &.{ 2048, 8192 }, 2);
    try b.addTensor("blk.3.attn_q_norm.weight", &.{256}, 0);
    try b.addTensor("blk.0.ffn_gate_exps.weight", &.{ 2048, 512, 256 }, 12);
}

fn writeSparseGguf(dir: std.Io.Dir, sub_path: []const u8, bytes: []const u8) !void {
    var file = try dir.createFile(std.testing.io, sub_path, .{});
    defer file.close(std.testing.io);
    try file.writeStreamingAll(std.testing.io, bytes);
    try file.setLength(std.testing.io, @max(@as(u64, bytes.len), 512 * 1024 * 1024));
}

test "pack_config (#111): GGUF ignores broken config.json/host text, warns on every removed optional key with identical Config, and separates stop IDs from ple.eos" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir_path);

    // 1. Complete GGUF + deliberately broken config.json + conflicting host Open.config_json -> reads GGUF only.
    const full_bytes = try buildBaselineQwen4Gguf(a, null);
    defer a.free(full_bytes);
    try writeSparseGguf(tmp.dir, "model.gguf", full_bytes);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{ BROKEN JSON" });

    var base_diag: PackConfigDiag = .{ .emit_logs = false };
    var base = try loadPackConfig(a, dir_path, "{\"model_type\":\"llama\"}", &base_diag);
    defer base.deinit(a);
    try std.testing.expectEqual(SourceKind.gguf, base.source);
    try std.testing.expectEqual(@as(usize, 0), base_diag.warn_count);
    try std.testing.expect(std.mem.indexOf(u8, base_diag.ignoredLine(), "config.json") != null);
    try std.testing.expect(std.mem.indexOf(u8, base_diag.ignoredLine(), "host Open.config_json") != null);
    // Stop IDs come strictly from tokenizer (id 248046 = eos_token_id, id 1 = "<|endoftext|>", id 2 = "<|im_end|>"), NOT ple.eos_token_id (248044).
    try std.testing.expect(base.cfg.isEos(248_046));
    try std.testing.expect(base.cfg.isEos(2));
    try std.testing.expect(base.cfg.isEos(1));
    try std.testing.expect(!base.cfg.isEos(248_044));
    try std.testing.expectEqual(@as(u32, 248_044), base.ple_ngram.?.eos);

    // 2. Remove each optional key one by one: opens cleanly, emits warning naming file + key, yields identical Config!
    const optional_keys = [_][]const u8{
        "qwen4exp.nextn_predict_layers",
        "qwen4exp.embedding_length",
        "qwen4exp.attention.head_count",
        "qwen4exp.attention.head_count_kv",
        "qwen4exp.attention.key_length",
        "qwen4exp.context_length",
        "qwen4exp.attention.layer_norm_rms_epsilon",
        "qwen4exp.rope.freq_base",
        "qwen4exp.rope.dimension_count",
        "qwen4exp.full_attention_interval",
        "qwen4exp.attention.recurrent_layers",
        "qwen4exp.hyper_connection.count",
        "qwen4exp.hyper_connection.low_rank",
        "qwen4exp.expert_count",
        "qwen4exp.expert_used_count",
        "qwen4exp.expert_feed_forward_length",
        "qwen4exp.expert_shared_feed_forward_length",
        "qwen4exp.attention.indexer.head_count",
        "qwen4exp.attention.indexer.key_length",
        "qwen4exp.attention.indexer.top_k",
        "qwen4exp.attention.compress_ratios",
        "qwen4exp.ple.layers",
        "qwen4exp.ple.conv_kernel",
        "qwen4exp.ple.ngram_size",
        "qwen4exp.ple.heads_per_ngram",
        "qwen4exp.embedding_length_per_layer_input",
        "qwen4exp.ple.eos_token_id",
        "tokenizer.ggml.eos_token_id",
    };
    for (optional_keys) |k| {
        const bytes = try buildBaselineQwen4Gguf(a, k);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        var loaded = try loadPackConfig(a, dir_path, "", &d);
        defer loaded.deinit(a);
        try std.testing.expect(d.warn_count >= 1);
        try std.testing.expect(std.mem.indexOf(u8, d.warningAt(0), "model.gguf") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.warningAt(0), k) != null);
        // Full deep equality across every Config and NgramHash field (#111 review B2).
        try std.testing.expectEqualDeep(base.cfg, loaded.cfg);
        try std.testing.expectEqualDeep(base.ple_ngram, loaded.ple_ngram);
    }
}

test "pack_config (#111): float-to-int boundary overflow guards (B3), nextn vs MTP tensor contradiction (B4), and duplicate key refusal" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir_path);

    // B3: all six boundary values that previously overflowed `@intFromFloat` MUST return null cleanly.
    try std.testing.expectEqual(@as(?u32, null), exactCastInt(u32, .{ .float32 = 4_294_967_296.0 })); // 0x1p32
    try std.testing.expectEqual(@as(?u64, null), exactCastInt(u64, .{ .float64 = @as(f64, 0x1p64) })); // 2^64
    try std.testing.expectEqual(@as(?f32, null), exactCastF32(.{ .uint32 = std.math.maxInt(u32) })); // 0xFFFFFFFF -> 0x1p32
    try std.testing.expectEqual(@as(?f32, null), exactCastF32(.{ .int32 = std.math.maxInt(i32) })); // 0x7FFFFFFF -> 0x1p31
    try std.testing.expectEqual(@as(?f32, null), exactCastF32(.{ .uint64 = std.math.maxInt(u64) })); // 2^64-1 -> 0x1p64
    try std.testing.expectEqual(@as(?f32, null), exactCastF32(.{ .int64 = std.math.maxInt(i64) })); // 2^63-1 -> 0x1p63
    // Verify negative exact powers (-2^31, -2^63) still convert cleanly while non-exact neighbors reject.
    try std.testing.expectEqual(@as(?f32, -0x1p31), exactCastF32(.{ .int32 = std.math.minInt(i32) }));
    try std.testing.expectEqual(@as(?f32, -0x1p63), exactCastF32(.{ .int64 = std.math.minInt(i64) }));

    // R1 direction 1: block_count=4, nextn=1, NO .nextn. tensors, WITH real blk.3.* tensor -> refused.
    {
        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.putU32("qwen4exp.nextn_predict_layers", 1);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        try b.addTensor("blk.3.attn_q.weight", &.{ 2048, 8192 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "blk.3.attn_q.weight") != null);
    }

    // R1 trunk-only pack (red on 5b5b6c03): block_count=4, nextn=1, NO blk.3.* and NO .nextn. -> loads 3 trunk layers cleanly.
    {
        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.putU32("qwen4exp.nextn_predict_layers", 1);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        try b.addTensor("blk.0.attn_qkv_gate.weight", &.{ 2048, 12288 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        var loaded = try loadPackConfig(a, dir_path, "", &d);
        defer loaded.deinit(a);
        try std.testing.expectEqual(@as(u32, 3), loaded.cfg.num_hidden_layers);
    }

    // R1 direction 2: nextn_predict_layers = 0 WITH a .nextn. tensor -> refused.
    {
        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.putU32("qwen4exp.nextn_predict_layers", 0);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        try b.addTensor("blk.3.nextn.eh_proj.weight", &.{ 2048, 2048 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "nextn_predict_layers") != null);
    }

    // Non-blocking (b): duplicate key within a single shard is refused (not silently last-wins).
    {
        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.putU32("qwen4exp.block_count", 8);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expectEqualStrings("model.gguf: qwen4exp.block_count is there twice, it must be there once", d.refusal());
    }
}

test "pack_config (#111): wrong numeric type exact conversion vs non-exact fallback, and minimal refusal list" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir_path);

    // 1. Exact numeric conversion: i64(4) for block_count and f64(5e6) for rope.freq_base convert with warnings.
    //    Non-exact f64(1e-6) for rms_eps warns and falls back to replacement table 1e-6f!
    {
        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putI64("qwen4exp.block_count", 4); // exact -> u32(4) with warning
        try b.putF64("qwen4exp.rope.freq_base", 5_000_000.0); // exact in f32 -> 5e6 with warning
        try b.putF64("qwen4exp.attention.layer_norm_rms_epsilon", 1.0e-6); // non-exact in f32 -> missing -> 1e-6f default
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);

        var d: PackConfigDiag = .{ .emit_logs = false };
        var loaded = try loadPackConfig(a, dir_path, "", &d);
        defer loaded.deinit(a);
        try std.testing.expectEqual(@as(u32, 4), loaded.cfg.num_hidden_layers);
        try std.testing.expectEqual(@as(f32, 5_000_000.0), loaded.cfg.rope_theta);
        try std.testing.expectEqual(@as(f32, 1.0e-6), loaded.cfg.rms_norm_eps);
        try std.testing.expect(d.warn_count >= 3);
    }

    // 2. Refusal: missing block_count -> error.MissingRequiredMetadata.
    {
        const bytes = try buildBaselineQwen4Gguf(a, "qwen4exp.block_count");
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "block_count") != null);
    }

    // 3. Refusal: missing Engram ple.layer_multipliers -> error.MissingRequiredMetadata.
    {
        const bytes = try buildBaselineQwen4Gguf(a, "qwen4exp.ple.layer_multipliers");
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "layer_multipliers") != null);
    }

    // 4. Refusal: metadata contradicts tensor shape (embedding_length=4096 vs token_embd dims[0]=2048).
    {
        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.putU32("qwen4exp.embedding_length", 4096);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
    }

    // 5. Refusal: two shards disagree on rope.freq_base -> error.ConflictingShardMetadata naming both shards.
    {
        const sh1 = try buildBaselineQwen4Gguf(a, null);
        defer a.free(sh1);
        var b2: TestGgufBuilder = .{ .allocator = a };
        defer b2.deinit();
        try b2.putU32("split.no", 1);
        try b2.putF32("qwen4exp.rope.freq_base", 5_000_000.0);
        const sh2 = try b2.finish(a);
        defer a.free(sh2);
        try writeSparseGguf(tmp.dir, "model.gguf", sh1);
        try writeSparseGguf(tmp.dir, "model-2.gguf", sh2);
        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "rope.freq_base") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "model.gguf") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "model-2.gguf") != null);
    }
}

test "pack_config (#312): only plain RoPE in a GGUF counts as served" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir_path);
    for ([_]struct { kind: ?[]const u8, factor: ?f32, served: bool }{
        .{ .kind = null, .factor = null, .served = true },
        .{ .kind = "none", .factor = 4, .served = true },
        .{ .kind = null, .factor = 1, .served = true },
        .{ .kind = null, .factor = 4, .served = false },
        .{ .kind = "linear", .factor = 4, .served = false },
        .{ .kind = "yarn", .factor = null, .served = false },
    }) |c| {
        errdefer std.debug.print("type {s}, factor {?d}\n", .{ c.kind orelse "absent", c.factor });
        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        if (c.kind) |k| try b.putStr("qwen4exp.rope.scaling.type", k);
        if (c.factor) |f| try b.putF32("qwen4exp.rope.scaling.factor", f);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        if (!c.served) {
            try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
            try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "qwen4exp.rope.scaling.") != null);
            continue;
        }
        var loaded = try loadPackConfig(a, dir_path, "", &d);
        defer loaded.deinit(a);
        try std.testing.expect(rdna_plan.isSupportedGeometry(loaded.cfg));
    }
}

test "pack_config (#182 item 1): validates GGUF split set (missing part, duplicate split.no, out-of-range, split.tensors.count, valid 2-shard)" {
    const a = std.testing.allocator;

    // 1a. Missing part: only split.no=0 with split.count=2 -> refused, naming missing part 1 and declared count 2.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.putU16("split.no", 0);
        try b.putU16("split.count", 2);
        try b.putI32("split.tensors.count", 2);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "qwen4-00001-of-00002.gguf", bytes);

        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "the shard with split.no 1 is not there") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "2") != null);
    }

    // 1b. Duplicate split.no across two shards -> refused, naming duplicate part and both shard filenames.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b1: TestGgufBuilder = .{ .allocator = a };
        defer b1.deinit();
        try b1.putStr("general.architecture", "qwen4exp");
        try b1.putU32("qwen4exp.block_count", 4);
        try b1.putU16("split.no", 0);
        try b1.putU16("split.count", 2);
        try b1.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const s1 = try b1.finish(a);
        defer a.free(s1);

        var b2: TestGgufBuilder = .{ .allocator = a };
        defer b2.deinit();
        try b2.putU16("split.no", 0);
        try b2.putU16("split.count", 2);
        try b2.addTensor("blk.0.attn_qkv_gate.weight", &.{ 2048, 12288 }, 2);
        const s2 = try b2.finish(a);
        defer a.free(s2);

        try writeSparseGguf(tmp.dir, "part-a.gguf", s1);
        try writeSparseGguf(tmp.dir, "part-b.gguf", s2);
        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expectEqualStrings("part-b.gguf: split.no is 0, it must be another number than in part-a.gguf", d.refusal());
    }

    // 1c. split.no >= split.count -> refused, naming shard and split.no.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.putU16("split.no", 2);
        try b.putU16("split.count", 2);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "bad-part.gguf", bytes);

        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "bad-part.gguf") != null);
    }

    // 1d. split.tensors.count mismatch across complete 2-shard split -> refused, naming declared vs indexed count.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b1: TestGgufBuilder = .{ .allocator = a };
        defer b1.deinit();
        try b1.putStr("general.architecture", "qwen4exp");
        try b1.putU32("qwen4exp.block_count", 4);
        try b1.putU16("split.no", 0);
        try b1.putU16("split.count", 2);
        try b1.putI32("split.tensors.count", 99);
        try b1.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const s1 = try b1.finish(a);
        defer a.free(s1);

        var b2: TestGgufBuilder = .{ .allocator = a };
        defer b2.deinit();
        try b2.putU16("split.no", 1);
        try b2.putU16("split.count", 2);
        try b2.putI32("split.tensors.count", 99);
        try b2.addTensor("blk.0.attn_qkv_gate.weight", &.{ 2048, 12288 }, 2);
        const s2 = try b2.finish(a);
        defer a.free(s2);

        try writeSparseGguf(tmp.dir, "split-0.gguf", s1);
        try writeSparseGguf(tmp.dir, "split-1.gguf", s2);
        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "99") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "2") != null);
    }

    // 1e. Valid complete 2-shard split matching published layout (split.no 0 & 1, split.count=2, split.tensors.count=2) -> opens cleanly.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b1: TestGgufBuilder = .{ .allocator = a };
        defer b1.deinit();
        try b1.putStr("general.architecture", "qwen4exp");
        try b1.putU32("qwen4exp.block_count", 4);
        try b1.putU16("split.no", 0);
        try b1.putU16("split.count", 2);
        try b1.putI32("split.tensors.count", 2);
        try b1.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const s1 = try b1.finish(a);
        defer a.free(s1);

        var b2: TestGgufBuilder = .{ .allocator = a };
        defer b2.deinit();
        try b2.putU16("split.no", 1);
        try b2.putU16("split.count", 2);
        try b2.putI32("split.tensors.count", 2);
        try b2.addTensor("blk.0.attn_qkv_gate.weight", &.{ 2048, 12288 }, 2);
        const s2 = try b2.finish(a);
        defer a.free(s2);

        try writeSparseGguf(tmp.dir, "split-0.gguf", s1);
        try writeSparseGguf(tmp.dir, "split-1.gguf", s2);
        var d: PackConfigDiag = .{ .emit_logs = false };
        var loaded = try loadPackConfig(a, dir_path, "", &d);
        defer loaded.deinit(a);
        try std.testing.expectEqual(@as(u32, 4), loaded.cfg.num_hidden_layers);
    }
}

test "pack_config (#182 item 2): preserves distinct indexGgufDir errors with exact shard and tensor names" {
    const a = std.testing.allocator;

    // 2a. Truncated tensor payload past EOF -> TruncatedHeader naming shard + tensor.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.addTensor("blk.0.trunc_tensor.weight", &.{ 2048, 64 }, 0); // f32 = 524 KiB, file is only ~200 B
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "trunc-shard.gguf", .data = bytes });

        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.TruncatedHeader, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "trunc-shard.gguf") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "blk.0.trunc_tensor.weight") != null);
    }

    // 2b. UnsupportedGgmlType -> distinct error naming shard + tensor.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.addTensor("blk.2.weird_quant.weight", &.{ 2048, 4 }, 999);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "badtype-shard.gguf", bytes);

        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.UnsupportedGgmlType, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "badtype-shard.gguf") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "blk.2.weird_quant.weight") != null);
    }

    // 2c. DuplicateTensorName across two shards -> distinct error naming shard + tensor.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b1: TestGgufBuilder = .{ .allocator = a };
        defer b1.deinit();
        try b1.putStr("general.architecture", "qwen4exp");
        try b1.putU32("qwen4exp.block_count", 4);
        try b1.addTensor("blk.1.dup_tensor.weight", &.{ 2048, 4 }, 2);
        const s1 = try b1.finish(a);
        defer a.free(s1);

        var b2: TestGgufBuilder = .{ .allocator = a };
        defer b2.deinit();
        try b2.addTensor("blk.1.dup_tensor.weight", &.{ 2048, 4 }, 2);
        const s2 = try b2.finish(a);
        defer a.free(s2);

        try writeSparseGguf(tmp.dir, "dup-0.gguf", s1);
        try writeSparseGguf(tmp.dir, "dup-1.gguf", s2);

        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.DuplicateTensorName, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "dup-1.gguf") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "blk.1.dup_tensor.weight") != null);
    }

    // 2d. IntegerOverflow on tensor data_offset -> distinct error naming shard + tensor.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.addTensorAt("blk.3.ovf_tensor.weight", &.{ 2048, 4 }, 2, std.math.maxInt(u64) - 8);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "ovf-shard.gguf", bytes);

        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.IntegerOverflow, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "ovf-shard.gguf") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "blk.3.ovf_tensor.weight") != null);
    }
}

test "pack_config (#182 item 3): refuses qwen4exp.ple.layers when present with len != 1 (0 or 2)" {
    const a = std.testing.allocator;

    for ([_][]const i32{ &.{}, &.{ 1, 3 } }) |bad_layers| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.putI32Arr("qwen4exp.ple.layers", bad_layers);
        try b.putU64Arr("qwen4exp.ple.layer_multipliers", &.{ 3, 5, 7 });
        var offs: [16]u64 = undefined;
        var vocs: [16]u64 = undefined;
        for (0..16) |i| {
            offs[i] = i * 64;
            vocs[i] = 64;
        }
        try b.putU64Arr("qwen4exp.ple.head_offsets", &offs);
        try b.putU64Arr("qwen4exp.ple.head_vocab_sizes", &vocs);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        try b.addTensor("per_layer_token_embd.weight", &.{ 128, 1024 }, 20);
        try b.addTensor("blk.1.ple_key.weight", &.{ 2048, 8192 }, 30);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "ple-bad.gguf", bytes);

        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "qwen4exp.ple.layers") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "ple-bad.gguf") != null);
    }
}

test "pack_config (#182 item 4): refuses PLE head offset, vocab, and offset+vocab exceeding INT32_MAX" {
    const a = std.testing.allocator;
    const i32_max: u64 = std.math.maxInt(i32);

    const Case = struct {
        off: u64,
        voc: u64,
    };
    const cases = [_]Case{
        .{ .off = i32_max + 1, .voc = 16 },
        .{ .off = 0, .voc = i32_max + 1 },
        .{ .off = i32_max - 8, .voc = 16 },
    };

    for (cases) |tc| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
        defer a.free(dir_path);

        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        try b.putStr("general.architecture", "qwen4exp");
        try b.putU32("qwen4exp.block_count", 4);
        try b.putI32Arr("qwen4exp.ple.layers", &.{1});
        try b.putU64Arr("qwen4exp.ple.layer_multipliers", &.{ 3, 5, 7 });
        var offs: [16]u64 = @splat(0);
        var vocs: [16]u64 = @splat(64);
        offs[0] = tc.off;
        vocs[0] = tc.voc;
        try b.putU64Arr("qwen4exp.ple.head_offsets", &offs);
        try b.putU64Arr("qwen4exp.ple.head_vocab_sizes", &vocs);
        try b.addTensor("token_embd.weight", &.{ 2048, 4 }, 2);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "ple-i32.gguf", bytes);

        var d: PackConfigDiag = .{ .emit_logs = false };
        try std.testing.expectError(error.ConfigRefused, loadPackConfig(a, dir_path, "", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "2147483647") != null);
    }
}

test "pack_config: safetensors Metal folder with extra .basalt file stays Metal" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir_path);

    const cfg_json =
        \\{"model_type":"qwen4_moe","vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":32768,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"quantization":{"bits":4,"group_size":64,"mode":"affine"}}
    ;
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = cfg_json });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = "stub" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sidecar.basalt", .data = "not-even-valid-basalt" });

    var d: PackConfigDiag = .{ .emit_logs = false };
    var loaded = try loadPackConfig(a, dir_path, "", &d);
    defer loaded.deinit(a);
    try std.testing.expectEqual(SourceKind.safetensors_disk_config, loaded.source);
    try std.testing.expect(loaded.basalt_sections == null);
    try std.testing.expect(std.mem.indexOf(u8, d.ignoredLine(), "*.basalt") != null);
}

test "pack_config: .basalt folder with stock config.json (no basalt_nvfp4/cuda) stays Basalt pack" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir_path);

    // Stock HF config.json without `cuda` / `basalt_nvfp4` beside a `.basalt` pack (and no safetensors shards).
    const stock_cfg =
        \\{"model_type":"qwen4_moe","vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":32768,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512}
    ;
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = stock_cfg });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.basalt", .data = "not-a-valid-basalt-file" });

    var d: PackConfigDiag = .{ .emit_logs = false };
    // Must route to Basalt loader (`error.InvalidPack` referencing `model.basalt`), never Safetensors!
    try std.testing.expectError(error.InvalidPack, loadPackConfig(a, dir_path, "", &d));
    try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "model.basalt") != null);
}

test "pack_config: malformed .basalt pack returns distinct InvalidPack (not BadMagic)" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir_path);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "broken.basalt", .data = "short" });
    var d: PackConfigDiag = .{ .emit_logs = false };
    try std.testing.expectError(error.InvalidPack, loadPackConfig(a, dir_path, "", &d));
    try std.testing.expect(std.mem.indexOf(u8, d.refusal(), "broken.basalt") != null);
}

test "pack_config: without recurrent_layers, the tensors say which layers have full attention, not the interval" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir_path);
    var b: TestGgufBuilder = .{ .allocator = a };
    defer b.deinit();
    try b.replaced.appendSlice(a, &.{ "qwen4exp.attention.recurrent_layers", "qwen4exp.full_attention_interval" });
    // Layer 3 has the tensors of full attention. By the interval, none of the 4 layers has it.
    try b.putU32("qwen4exp.full_attention_interval", 5);
    try putBaseline(&b);
    try addBaselineTensors(&b);
    const bytes = try b.finish(a);
    defer a.free(bytes);
    try writeSparseGguf(tmp.dir, "model.gguf", bytes);
    var d: PackConfigDiag = .{ .emit_logs = false };
    var loaded = try loadPackConfig(a, dir_path, "", &d);
    defer loaded.deinit(a);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, true }, loaded.cfg.layer_is_global[0..4]);
}

test "pack_config (#411): every refused GGUF value has its shard, its key, its value and what is allowed" {
    const Put = struct {
        key: []const u8,
        value: union(enum) { int: u32, float: f32, text: []const u8, flags: []const bool, ints: []const i32, longs: []const u64, texts: []const []const u8 },
    };
    const Tensor = struct { []const u8, []const u64, u32 };
    const Row = struct {
        /// In place of the values of the baseline.
        put: []const Put = &.{},
        drop: []const u8 = "",
        tensor: ?Tensor = null,
        /// Without the tensors of the baseline.
        bare: bool = false,
        why: []const u8,
        /// The text goes on after `why`.
        more: bool = false,
    };
    const eos: [40][]const u8 = @splat("<eos>");
    const zero_vocab: [16]u64 = @splat(0);
    const high_offsets: [16]u64 = @splat(1 << 31);
    const late_offsets: [16]u64 = @splat(1000);
    const x: Tensor = .{ "x.weight", &.{ 32, 32 }, 0 };
    const rows = [_]Row{
        .{ .drop = "general.architecture", .why = "general.architecture is missing, it must be \"qwen4exp\"" },
        .{ .put = &.{.{ .key = "general.architecture", .value = .{ .text = "llama" } }}, .why = "general.architecture is \"llama\", it must be \"qwen4exp\"" },
        // The set of shards.
        .{ .put = &.{.{ .key = "split.no", .value = .{ .int = 0 } }}, .why = "split.count is missing, it must be a whole number from 1 to 4096, because the shard has split.no" },
        .{ .put = &.{.{ .key = "split.count", .value = .{ .text = "x" } }}, .why = "split.count is \"x\", it must be a whole number from 1 to 4096" },
        .{ .put = &.{.{ .key = "split.count", .value = .{ .int = 5000 } }}, .why = "split.count is 5000, it must be a whole number from 1 to 4096" },
        .{ .put = &.{.{ .key = "split.count", .value = .{ .int = 2 } }}, .why = "split.no is missing, it must be a whole number below split.count (2)" },
        .{ .put = &.{ .{ .key = "split.count", .value = .{ .int = 2 } }, .{ .key = "split.no", .value = .{ .text = "x" } } }, .why = "split.no is \"x\", it must be a whole number below split.count (2)" },
        .{ .put = &.{ .{ .key = "split.count", .value = .{ .int = 3 } }, .{ .key = "split.no", .value = .{ .int = 0 } } }, .why = "split.count is 3, it must be the number of shards in the folder (1): the shard with split.no 1 is not there" },
        .{ .put = &.{.{ .key = "split.tensors.count", .value = .{ .int = 99 } }}, .why = "split.tensors.count is 99, it must be 7, the number of tensors in the shards of the folder (1)" },
        // The layers.
        .{ .drop = "qwen4exp.block_count", .why = "qwen4exp.block_count is missing, it must be a whole number from 1 to 128" },
        .{ .put = &.{.{ .key = "qwen4exp.block_count", .value = .{ .text = "4" } }}, .why = "qwen4exp.block_count is \"4\", it must be a whole number from 1 to 128" },
        .{ .put = &.{.{ .key = "qwen4exp.block_count", .value = .{ .int = 129 } }}, .why = "qwen4exp.block_count is 129, it must be a whole number from 1 to 128" },
        .{ .put = &.{.{ .key = "qwen4exp.nextn_predict_layers", .value = .{ .int = 4 } }}, .why = "qwen4exp.nextn_predict_layers is 4, it must be below qwen4exp.block_count (4)" },
        .{ .tensor = .{ "blk.3.nextn.eh_proj.weight", &.{ 32, 32 }, 0 }, .why = "qwen4exp.nextn_predict_layers is 0, it must be at least 1, because the pack has MTP tensors" },
        .{ .put = &.{.{ .key = "qwen4exp.nextn_predict_layers", .value = .{ .int = 1 } }}, .more = true, .why = "qwen4exp.nextn_predict_layers is 1, it must be 0, because the pack has no MTP tensors, and blk.3.attn_q" },
        .{ .put = &.{.{ .key = "qwen4exp.full_attention_interval", .value = .{ .int = 0 } }}, .why = "qwen4exp.full_attention_interval is 0, it must be above 0" },
        .{ .put = &.{.{ .key = "qwen4exp.attention.recurrent_layers", .value = .{ .flags = &.{ false, true, true, false } } }}, .why = "qwen4exp.attention.recurrent_layers[0] is false, it must be true, because the pack has blk.0.attn_qkv_gate.weight" },
        .{ .put = &.{.{ .key = "qwen4exp.attention.recurrent_layers", .value = .{ .flags = &.{ true, true, true, true } } }}, .why = "qwen4exp.attention.recurrent_layers[3] is true, it must be false, because the pack has blk.3.attn_q.weight" },
        // Sizes.
        .{ .drop = "qwen4exp.embedding_length", .bare = true, .tensor = x, .why = "qwen4exp.embedding_length is missing, it must be a whole number above 0, because there is no token_embd.weight to take it from" },
        .{ .put = &.{.{ .key = "qwen4exp.embedding_length", .value = .{ .int = 0 } }}, .why = "qwen4exp.embedding_length is 0, it must be above 0" },
        .{ .put = &.{.{ .key = "qwen4exp.embedding_length", .value = .{ .int = 1024 } }}, .why = "qwen4exp.embedding_length is 1024, it must be 2048, as in token_embd.weight" },
        .{ .drop = "tokenizer.ggml.tokens", .bare = true, .tensor = x, .why = "tokenizer.ggml.tokens is missing, it must be a list of texts, because there is no token_embd.weight to take their number from" },
        .{ .put = &.{.{ .key = "tokenizer.ggml.tokens", .value = .{ .texts = &.{"a"} } }}, .why = "tokenizer.ggml.tokens is a list of 1 entries, it must be a list of 4 texts, as in token_embd.weight" },
        .{ .put = &.{.{ .key = "tokenizer.ggml.tokens", .value = .{ .texts = &eos } }}, .bare = true, .tensor = x, .why = "tokenizer.ggml.tokens[31] is \"<eos>\", it must be one of at most 32 different end tokens" },
        .{ .put = &.{.{ .key = "qwen4exp.attention.key_length", .value = .{ .int = 0 } }}, .bare = true, .tensor = x, .why = "qwen4exp.attention.key_length is 0, it must be above 0" },
        .{ .put = &.{.{ .key = "qwen4exp.attention.key_length", .value = .{ .int = 128 } }}, .why = "qwen4exp.attention.key_length is 128, it must be 256, as in blk.3.attn_q_norm.weight" },
        .{ .put = &.{.{ .key = "qwen4exp.context_length", .value = .{ .int = 0 } }}, .why = "qwen4exp.context_length is 0, it must be above 0" },
        .{ .put = &.{.{ .key = "qwen4exp.attention.layer_norm_rms_epsilon", .value = .{ .float = -1e-6 } }}, .why = "qwen4exp.attention.layer_norm_rms_epsilon is -1e-6, it must be a finite number above 0" },
        .{ .put = &.{.{ .key = "qwen4exp.rope.freq_base", .value = .{ .float = 0 } }}, .why = "qwen4exp.rope.freq_base is 0, it must be a finite number above 0" },
        .{ .put = &.{.{ .key = "qwen4exp.rope.dimension_count", .value = .{ .int = 300 } }}, .why = "qwen4exp.rope.dimension_count is 300, it must be from 1 to qwen4exp.attention.key_length (256)" },
        .{ .put = &.{.{ .key = "qwen4exp.rope.scaling.type", .value = .{ .text = "yarn" } }}, .why = "qwen4exp.rope.scaling.type is \"yarn\", it must be \"none\", because this engine serves only plain RoPE" },
        .{ .put = &.{.{ .key = "qwen4exp.rope.scaling.factor", .value = .{ .float = 4 } }}, .why = "qwen4exp.rope.scaling.factor is 4, it must be 1, because this engine serves only plain RoPE" },
        .{ .put = &.{.{ .key = "qwen4exp.hyper_connection.count", .value = .{ .int = 4294967295 } }}, .why = "qwen4exp.hyper_connection.count is 4294967295, it must be at most 8192 for qwen4exp.embedding_length 2048" },
        .{ .put = &.{.{ .key = "qwen4exp.expert_count", .value = .{ .int = 128 } }}, .why = "qwen4exp.expert_count is 128, it must be 256, as in blk.0.ffn_gate_exps.weight" },
        .{ .put = &.{.{ .key = "qwen4exp.expert_used_count", .value = .{ .int = 300 } }}, .why = "qwen4exp.expert_used_count is 300, it must be at most qwen4exp.expert_count (256)" },
        .{ .put = &.{.{ .key = "qwen4exp.expert_feed_forward_length", .value = .{ .int = 256 } }}, .why = "qwen4exp.expert_feed_forward_length is 256, it must be 512, as in blk.0.ffn_gate_exps.weight" },
        .{ .put = &.{
            .{ .key = "qwen4exp.attention.recurrent_layers", .value = .{ .flags = &.{ true, true, false, false } } },
            .{ .key = "qwen4exp.attention.compress_ratios", .value = .{ .ints = &.{ 0, 0, 4, 8 } } },
        }, .why = "qwen4exp.attention.compress_ratios[3] is 8, it must be 4, as for the full-attention layers before it" },
        // The PLE.
        .{ .put = &.{.{ .key = "qwen4exp.ple.layers", .value = .{ .ints = &.{ 1, 3 } } }}, .why = "qwen4exp.ple.layers is a list of 2 entries, it must be a list of 1 layer" },
        .{ .put = &.{.{ .key = "qwen4exp.ple.layers", .value = .{ .ints = &.{4} } }}, .why = "qwen4exp.ple.layers[0] is 4, it must be a layer from 0 to 3" },
        .{ .put = &.{.{ .key = "qwen4exp.ple.layers", .value = .{ .ints = &.{2} } }}, .why = "qwen4exp.ple.layers[0] is 2, it must be 1, because the pack has blk.1.ple_key.weight" },
        .{ .put = &.{ .{ .key = "qwen4exp.block_count", .value = .{ .int = 1 } }, .{ .key = "qwen4exp.ple.layers", .value = .{ .text = "x" } } }, .bare = true, .tensor = x, .why = "qwen4exp.ple.layers is \"x\", it must be a list of 1 layer from 0 to 0" },
        .{ .put = &.{.{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .int = 64 } }}, .why = "qwen4exp.embedding_length_per_layer_input is 64, it must be 128, as in per_layer_token_embd.weight" },
        .{ .put = &.{.{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .int = 64 } }}, .bare = true, .tensor = .{ "per_layer_token_embd.weight", &.{ 64, 1024 }, 20 }, .why = "qwen4exp.embedding_length_per_layer_input is 64, it must be a 16th of qwen4exp.embedding_length (2048)" },
        .{ .put = &.{.{ .key = "qwen4exp.ple.layer_multipliers", .value = .{ .longs = &.{ 3, 5 } } }}, .why = "qwen4exp.ple.layer_multipliers is a list of 2 entries, it must be a list of 3 whole numbers, because the n-gram hash cannot be made without it" },
        .{ .drop = "qwen4exp.ple.head_offsets", .why = "qwen4exp.ple.head_offsets is missing, it must be a list of 16 whole numbers, because the n-gram hash cannot be made without it" },
        .{ .drop = "qwen4exp.ple.head_vocab_sizes", .why = "qwen4exp.ple.head_vocab_sizes is missing, it must be a list of 16 whole numbers, because the n-gram hash cannot be made without it" },
        .{ .put = &.{.{ .key = "qwen4exp.ple.ngram_size", .value = .{ .int = 4 } }}, .why = "qwen4exp.ple.ngram_size is 4, it must be 3" },
        .{ .put = &.{.{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .int = 4 } }}, .why = "qwen4exp.ple.heads_per_ngram is 4, it must be 8" },
        .{ .put = &.{.{ .key = "qwen4exp.ple.head_vocab_sizes", .value = .{ .longs = &zero_vocab } }}, .why = "qwen4exp.ple.head_vocab_sizes[0] is 0, it must be from 1 to 2147483647" },
        .{ .put = &.{.{ .key = "qwen4exp.ple.head_offsets", .value = .{ .longs = &high_offsets } }}, .why = "qwen4exp.ple.head_offsets[0] is 2147483648, it must be from 0 to 2147483647" },
        .{ .put = &.{.{ .key = "qwen4exp.ple.head_offsets", .value = .{ .longs = &late_offsets } }}, .why = "qwen4exp.ple.head_offsets[0] is 1000, it must be low enough that the head ends at row 1024 or before; with qwen4exp.ple.head_vocab_sizes[0] (64) it ends at 1064" },
    };

    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir_path);
    var wrong: u32 = 0;
    for (rows) |row| {
        errdefer std.debug.print("row: {s}\n", .{row.why});
        var b: TestGgufBuilder = .{ .allocator = a };
        defer b.deinit();
        for (row.put) |p| {
            try b.replaced.append(a, p.key);
            switch (p.value) {
                .int => |v| try b.putU32(p.key, v),
                .float => |v| try b.putF32(p.key, v),
                .text => |v| try b.putStr(p.key, v),
                .flags => |v| try b.putBoolArr(p.key, v),
                .ints => |v| try b.putI32Arr(p.key, v),
                .longs => |v| try b.putU64Arr(p.key, v),
                .texts => |v| try b.putStrArr(p.key, v),
            }
        }
        if (row.drop.len > 0) try b.replaced.append(a, row.drop);
        try putBaseline(&b);
        if (!row.bare) try addBaselineTensors(&b);
        if (row.tensor) |t| try b.addTensor(t[0], t[1], t[2]);
        const bytes = try b.finish(a);
        defer a.free(bytes);
        try writeSparseGguf(tmp.dir, "model.gguf", bytes);
        var d: PackConfigDiag = .{ .emit_logs = false };
        const file = "model.gguf: ";
        if (loadPackConfig(a, dir_path, "", &d)) |opened| {
            var loaded = opened;
            loaded.deinit(a);
            std.debug.print("loads, but must say: {s}\n", .{row.why});
            wrong += 1;
        } else |err| {
            const got = d.refusal();
            const text = if (std.mem.startsWith(u8, got, file)) got[file.len..] else got;
            const same = if (row.more) std.mem.startsWith(u8, text, row.why) else std.mem.eql(u8, text, row.why);
            if (err == error.ConfigRefused and text.len < got.len and same) continue;
            std.debug.print("want: {s}\ngot:  {t}: {s}\n", .{ row.why, err, got });
            wrong += 1;
        }
    }
    try std.testing.expectEqual(@as(u32, 0), wrong);
}
