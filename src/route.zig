// SPDX-License-Identifier: Apache-2.0
//! Execution route selection and fail-closed `Open.options_json` validation for `qwen4`.
//!
//! Supported routes:
//! - `auto`  (default when `options_json` is empty or omits `"route"`): selects `hint8`
//!           for HINT8-RF / HINT4L packs and `oq4e` for MLX affine / BF16 non-INT8 packs.
//! - `hint8`: pins the Hadamard-rotated INT8 NAX + HINT4L MoE route; refuses non-HINT8 packs.
//! - `oq4e` : pins the BF16 non-INT8 affine (`q4_g64`/`q8_g64`/BF16) route; refuses HINT8 packs.
//!
//! Strict fail-closed policy:
//! - Any unknown key in `Open.options_json` is refused with `error.UnknownOptionKey`.
//! - Non-object JSON, malformed JSON, non-string `"route"`, or unknown route values are refused.
//! - Cross-route mismatches (`hint8` pin on `oq4e` pack or `oq4e` pin on `hint8` pack) are refused.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ple_storage = @import("shared/ple_storage.zig");

pub const RequestedRoute = enum {
    auto,
    hint8,
    oq4e,
    rdna_gguf,

    pub fn parse(s: []const u8) ?RequestedRoute {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "hint8")) return .hint8;
        if (std.mem.eql(u8, s, "oq4e")) return .oq4e;
        if (std.mem.eql(u8, s, "rdna_gguf")) return .rdna_gguf;
        return null;
    }

    pub fn name(self: RequestedRoute) []const u8 {
        return switch (self) {
            .auto => "auto",
            .hint8 => "hint8",
            .oq4e => "oq4e",
            .rdna_gguf => "rdna_gguf",
        };
    }
};

pub const ActiveRoute = enum {
    hint8,
    oq4e,
    rdna_gguf,

    pub fn name(self: ActiveRoute) []const u8 {
        return switch (self) {
            .hint8 => "hint8",
            .oq4e => "oq4e",
            .rdna_gguf => "rdna_gguf",
        };
    }
};

pub const PackFormat = enum {
    hint8,
    oq4e,
    rdna_gguf,
    unknown,
};

pub const DEFAULT_PREFILL_CHUNK: u32 = 512;

pub const PrefillRouter = enum {
    int8,
    bf16,

    pub fn parse(s: []const u8) ?PrefillRouter {
        if (std.mem.eql(u8, s, "int8")) return .int8;
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        return null;
    }

    pub fn name(self: PrefillRouter) []const u8 {
        return switch (self) {
            .int8 => "int8",
            .bf16 => "bf16",
        };
    }
};

pub const DEFAULT_PREFILL_ROUTER: PrefillRouter = .bf16;

pub const EngineOptions = struct {
    route: RequestedRoute = .auto,
    /// Optional prefill chunk size from `serve.engine_options.prefill_chunk` / `--engine-options`.
    /// When `null`, the engine uses `DEFAULT_PREFILL_CHUNK` (`512`).
    prefill_chunk: ?u32 = null,
    /// Optional PLE storage mode (`"cached"` or `"resident"`).
    /// When `null`, resolves via `ple_storage.resolvePleMode` (`.cached` on `hint8`, `.resident` on `oq4e` and `rdna_gguf`).
    ple_mode: ?ple_storage.PleMode = null,
    /// Optional in-process PLE hot-row cache ceiling in MiB (`0` disables the cache; default `256` MiB in `.cached` mode).
    ple_cache_mb: ?u32 = null,
    /// Optional prefill router precision from `serve.engine_options.prefill_router` / `--engine-options`.
    /// Applies to `routes/hint8` (HINT8 and HINT4L packs); defaults to `bf16` (`int8` is the override).
    prefill_router: ?PrefillRouter = null,
    /// Optional DFlash2 draft model directory from `serve.engine_options.draft_model` / `--engine-options`.
    /// Relative paths resolve against the model folder (`model_dir`). Empty string `""` or `null`
    /// disables DFlash2. Owned by `allocator` when non-null; release with `deinit`.
    draft_model: ?[]u8 = null,
    /// Diagnostic: optional output path for `MSLGT001` prompt-logits dump (`qsrv --prompt-logits-dump`).
    /// Owned by `allocator` when non-null; release with `deinit`.
    prompt_logits_dump: ?[]u8 = null,

    pub fn deinit(self: *EngineOptions, allocator: Allocator) void {
        if (self.draft_model) |dm| allocator.free(dm);
        self.draft_model = null;
        if (self.prompt_logits_dump) |dp| allocator.free(dp);
        self.prompt_logits_dump = null;
    }

    pub fn effectivePrefillRouter(self: EngineOptions) PrefillRouter {
        return self.prefill_router orelse DEFAULT_PREFILL_ROUTER;
    }
};

pub const ParseError = error{
    InvalidOptionsJson,
    UnknownOptionKey,
    InvalidRouteValue,
    InvalidPrefillChunkValue,
    InvalidPleModeValue,
    InvalidPleCacheMbValue,
    InvalidDraftModelValue,
    InvalidPromptLogitsDumpValue,
    InvalidPrefillRouterValue,
    OutOfMemory,
};

/// Formats the `router=...` field for the engine startup line so operators always see the
/// actual router precision used, including when `prefill_router=int8` is passed on a route
/// that always uses BF16 router scores.
pub fn formatRouterStartup(active: ActiveRoute, requested: ?PrefillRouter, buf: []u8) []const u8 {
    return switch (active) {
        .hint8 => (requested orelse DEFAULT_PREFILL_ROUTER).name(),
        .oq4e, .rdna_gguf => if (requested == .int8)
            std.fmt.bufPrint(buf, "bf16 (prefill_router=int8 does not apply to {s})", .{active.name()}) catch "bf16"
        else
            "bf16",
    };
}

pub const ResolveError = error{
    RoutePackMismatch,
    UnsupportedPackFormat,
};

/// Resolves the effective prefill chunk size from an optional requested chunk and `context_window`.
/// Unset uses `DEFAULT_PREFILL_CHUNK` (`512`). A chunk larger than `context_window` is clamped
/// to `context_window` (never refused as an error).
pub fn resolvePrefillChunk(requested: ?u32, context_window: u32) u32 {
    const raw = requested orelse DEFAULT_PREFILL_CHUNK;
    const ctx = @max(context_window, 1);
    return @min(raw, ctx);
}

/// Resolves an optional `draft_model` option string against `model_dir`.
/// Empty/whitespace-only strings return `null` (no DFlash2). Absolute paths are normalized as-is;
/// relative paths resolve against `model_dir` (never the recipe directory or CWD).
pub fn resolveDraftModelPath(
    allocator: Allocator,
    model_dir: []const u8,
    raw_draft_model: ?[]const u8,
) Allocator.Error!?[]u8 {
    const raw = raw_draft_model orelse return null;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    if (std.fs.path.isAbsolute(trimmed)) {
        return try std.fs.path.resolve(allocator, &.{trimmed});
    }
    return try std.fs.path.resolve(allocator, &.{ model_dir, trimmed });
}

/// Parses `Open.options_json` strictly (fail-closed on malformed JSON, non-object JSON,
/// unknown keys, invalid `"route"` values, non-positive/non-integer `"prefill_chunk"`, or
/// non-string `"draft_model"`).
/// When `bad_key_out` is provided, writes the offending key name into it on key/value errors.
pub fn parseOptionsJsonDetailed(
    allocator: Allocator,
    raw: []const u8,
    bad_key_out: ?*[64]u8,
    bad_key_len_out: ?*usize,
) ParseError!EngineOptions {
    if (bad_key_len_out) |lp| lp.* = 0;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return .{};

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidOptionsJson,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidOptionsJson;
    const obj = parsed.value.object;

    var opts: EngineOptions = .{};
    errdefer opts.deinit(allocator);
    var it = obj.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        const v = entry.value_ptr.*;
        if (std.mem.eql(u8, k, "route")) {
            if (v != .string) {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidRouteValue;
            }
            opts.route = RequestedRoute.parse(v.string) orelse {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidRouteValue;
            };
        } else if (std.mem.eql(u8, k, "prefill_chunk")) {
            if (v != .integer or v.integer <= 0) {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidPrefillChunkValue;
            }
            opts.prefill_chunk = std.math.cast(u32, v.integer) orelse {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidPrefillChunkValue;
            };
        } else if (std.mem.eql(u8, k, "ple_mode")) {
            if (v != .string) {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidPleModeValue;
            }
            opts.ple_mode = ple_storage.PleMode.parse(v.string) orelse {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidPleModeValue;
            };
        } else if (std.mem.eql(u8, k, "ple_cache_mb")) {
            if (v != .integer or v.integer < 0) {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidPleCacheMbValue;
            }
            opts.ple_cache_mb = std.math.cast(u32, v.integer) orelse {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidPleCacheMbValue;
            };
        } else if (std.mem.eql(u8, k, "draft_model")) {
            if (v != .string) {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidDraftModelValue;
            }
            if (opts.draft_model) |old| {
                allocator.free(old);
                opts.draft_model = null;
            }
            const dm_trim = std.mem.trim(u8, v.string, " \t\r\n");
            if (dm_trim.len > 0) {
                opts.draft_model = try allocator.dupe(u8, dm_trim);
            }
        } else if (std.mem.eql(u8, k, "prompt_logits_dump")) {
            if (v != .string or v.string.len == 0) {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidPromptLogitsDumpValue;
            }
            if (opts.prompt_logits_dump) |old| {
                allocator.free(old);
                opts.prompt_logits_dump = null;
            }
            opts.prompt_logits_dump = try allocator.dupe(u8, v.string);
        } else if (std.mem.eql(u8, k, "prefill_router")) {
            if (v != .string) {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidPrefillRouterValue;
            }
            opts.prefill_router = PrefillRouter.parse(v.string) orelse {
                recordBadKey(k, bad_key_out, bad_key_len_out);
                return error.InvalidPrefillRouterValue;
            };
        } else {
            recordBadKey(k, bad_key_out, bad_key_len_out);
            return error.UnknownOptionKey;
        }
    }
    return opts;
}

fn recordBadKey(k: []const u8, buf_opt: ?*[64]u8, len_opt: ?*usize) void {
    if (buf_opt) |buf| {
        const n = @min(k.len, buf.len);
        @memcpy(buf[0..n], k[0..n]);
        if (len_opt) |lp| lp.* = n;
    }
}

/// Parses `Open.options_json` strictly (fail-closed on malformed JSON, non-object JSON,
/// unknown keys, invalid `"route"` values, or invalid `"prefill_chunk"` values).
pub fn parseOptionsJson(allocator: Allocator, raw: []const u8) ParseError!EngineOptions {
    return parseOptionsJsonDetailed(allocator, raw, null, null);
}

/// Resolves the active execution route given the requested route and detected pack format.
/// Never silently falls back when an explicit route pin disagrees with the pack.
pub fn resolveRoute(requested: RequestedRoute, pack: PackFormat) ResolveError!ActiveRoute {
    return switch (pack) {
        .hint8 => switch (requested) {
            .auto, .hint8 => .hint8,
            .oq4e, .rdna_gguf => error.RoutePackMismatch,
        },
        .oq4e => switch (requested) {
            .auto, .oq4e => .oq4e,
            .hint8, .rdna_gguf => error.RoutePackMismatch,
        },
        .rdna_gguf => switch (requested) {
            .auto, .rdna_gguf => .rdna_gguf,
            .hint8, .oq4e => error.RoutePackMismatch,
        },
        .unknown => error.UnsupportedPackFormat,
    };
}

/// Formats a human-readable diagnostic explaining why `resolveRoute` failed.
pub fn mismatchReason(requested: RequestedRoute, pack: PackFormat) []const u8 {
    return switch (pack) {
        .hint8 => switch (requested) {
            .oq4e => "qwen4: route=oq4e refused HINT8/HINT4L pack (use route=hint8 or route=auto)",
            .rdna_gguf => "qwen4: route=rdna_gguf refused HINT8/HINT4L pack (requires GGUF pack)",
            else => "qwen4: unexpected route resolution error",
        },
        .oq4e => switch (requested) {
            .hint8 => "qwen4: route=hint8 refused non-HINT8 affine/BF16 pack (use route=oq4e or route=auto)",
            .rdna_gguf => "qwen4: route=rdna_gguf refused MLX affine/BF16 pack (requires GGUF pack)",
            else => "qwen4: unexpected route resolution error",
        },
        .rdna_gguf => switch (requested) {
            .hint8 => "qwen4: route=hint8 refused RDNA GGUF pack (use route=rdna_gguf or route=auto)",
            .oq4e => "qwen4: route=oq4e refused RDNA GGUF pack (use route=rdna_gguf or route=auto)",
            else => "qwen4: unexpected route resolution error",
        },
        .unknown => "qwen4: pack has neither HINT8/HINT4L nor supported affine/BF16 Qwen4 markers",
    };
}

test "route: parseOptionsJson accepts empty, empty object, auto, hint8, oq4e, and valid prefill_chunk" {
    const testing = std.testing;
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "")).route);
    try testing.expectEqual(@as(?u32, null), (try parseOptionsJson(testing.allocator, "")).prefill_chunk);
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "   \n\t ")).route);
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "{}")).route);
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "{\"route\":\"auto\"}")).route);
    try testing.expectEqual(RequestedRoute.hint8, (try parseOptionsJson(testing.allocator, "{\"route\":\"hint8\"}")).route);
    try testing.expectEqual(RequestedRoute.oq4e, (try parseOptionsJson(testing.allocator, "{\"route\":\"oq4e\"}")).route);

    const both = try parseOptionsJson(testing.allocator, "{\"route\":\"hint8\",\"prefill_chunk\":18432,\"ple_mode\":\"cached\",\"ple_cache_mb\":64}");
    try testing.expectEqual(RequestedRoute.hint8, both.route);
    try testing.expectEqual(@as(?u32, 18432), both.prefill_chunk);
    try testing.expectEqual(@as(?ple_storage.PleMode, .cached), both.ple_mode);
    try testing.expectEqual(@as(?u32, 64), both.ple_cache_mb);
    try testing.expectEqual(@as(?u32, 0), (try parseOptionsJson(testing.allocator, "{\"ple_cache_mb\":0}")).ple_cache_mb);
    try testing.expectEqual(@as(?u32, null), (try parseOptionsJson(testing.allocator, "{}")).ple_cache_mb);
    try testing.expectEqual(@as(?ple_storage.PleMode, .resident), (try parseOptionsJson(testing.allocator, "{\"ple_mode\":\"resident\"}")).ple_mode);
    try testing.expectEqual(@as(?ple_storage.PleMode, null), (try parseOptionsJson(testing.allocator, "{}")).ple_mode);
    try testing.expectEqual(@as(u32, DEFAULT_PREFILL_CHUNK), resolvePrefillChunk(null, 32768));
    try testing.expectEqual(@as(u32, 18432), resolvePrefillChunk(18432, 32768));
    try testing.expectEqual(@as(u32, 4096), resolvePrefillChunk(18432, 4096));
}

test "route: parseOptionsJson fails closed on unknown keys, bad types, bad values, malformed JSON" {
    const testing = std.testing;
    var bad_key: [64]u8 = undefined;
    var bad_len: usize = 0;
    try testing.expectError(error.UnknownOptionKey, parseOptionsJsonDetailed(testing.allocator, "{\"unknown\":true}", &bad_key, &bad_len));
    try testing.expectEqualStrings("unknown", bad_key[0..bad_len]);
    try testing.expectError(error.UnknownOptionKey, parseOptionsJson(testing.allocator, "{\"route\":\"hint8\",\"extra\":1}"));
    try testing.expectError(error.InvalidRouteValue, parseOptionsJson(testing.allocator, "{\"route\":\"bf16\"}"));
    try testing.expectError(error.InvalidRouteValue, parseOptionsJson(testing.allocator, "{\"route\":123}"));
    try testing.expectError(error.InvalidPleModeValue, parseOptionsJsonDetailed(testing.allocator, "{\"ple_mode\":\"mmap\"}", &bad_key, &bad_len));
    try testing.expectEqualStrings("ple_mode", bad_key[0..bad_len]);
    try testing.expectError(error.InvalidPleModeValue, parseOptionsJson(testing.allocator, "{\"ple_mode\":\"auto\"}"));
    try testing.expectError(error.InvalidPleModeValue, parseOptionsJson(testing.allocator, "{\"ple_mode\":true}"));
    try testing.expectError(error.InvalidPleCacheMbValue, parseOptionsJsonDetailed(testing.allocator, "{\"ple_cache_mb\":-1}", &bad_key, &bad_len));
    try testing.expectEqualStrings("ple_cache_mb", bad_key[0..bad_len]);
    try testing.expectError(error.InvalidPleCacheMbValue, parseOptionsJson(testing.allocator, "{\"ple_cache_mb\":\"256\"}"));
    try testing.expectError(error.InvalidPleCacheMbValue, parseOptionsJson(testing.allocator, "{\"ple_cache_mb\":12.5}"));
    try testing.expectError(error.InvalidPleCacheMbValue, parseOptionsJson(testing.allocator, "{\"ple_cache_mb\":true}"));
    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJsonDetailed(testing.allocator, "{\"prefill_chunk\":0}", &bad_key, &bad_len));
    try testing.expectEqualStrings("prefill_chunk", bad_key[0..bad_len]);
    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJson(testing.allocator, "{\"prefill_chunk\":-16}"));
    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJson(testing.allocator, "{\"prefill_chunk\":\"8192\"}"));
    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJson(testing.allocator, "{\"prefill_chunk\":8192.5}"));
    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJson(testing.allocator, "{\"prefill_chunk\":true}"));
    try testing.expectError(error.InvalidDraftModelValue, parseOptionsJsonDetailed(testing.allocator, "{\"draft_model\":123}", &bad_key, &bad_len));
    try testing.expectEqualStrings("draft_model", bad_key[0..bad_len]);
    try testing.expectError(error.InvalidDraftModelValue, parseOptionsJsonDetailed(testing.allocator, "{\"draft_model\":true}", &bad_key, &bad_len));
    try testing.expectEqualStrings("draft_model", bad_key[0..bad_len]);
    try testing.expectError(error.InvalidDraftModelValue, parseOptionsJsonDetailed(testing.allocator, "{\"draft_model\":null}", &bad_key, &bad_len));
    try testing.expectEqualStrings("draft_model", bad_key[0..bad_len]);
    try testing.expectError(error.InvalidDraftModelValue, parseOptionsJson(testing.allocator, "{\"draft_model\":[]}"));
    try testing.expectError(error.InvalidPromptLogitsDumpValue, parseOptionsJsonDetailed(testing.allocator, "{\"prompt_logits_dump\":\"\"}", &bad_key, &bad_len));
    try testing.expectEqualStrings("prompt_logits_dump", bad_key[0..bad_len]);
    try testing.expectError(error.InvalidPromptLogitsDumpValue, parseOptionsJson(testing.allocator, "{\"prompt_logits_dump\":123}"));
    try testing.expectError(error.InvalidPromptLogitsDumpValue, parseOptionsJson(testing.allocator, "{\"prompt_logits_dump\":null}"));
    var dump_opt = try parseOptionsJson(testing.allocator, "{\"route\":\"oq4e\",\"prompt_logits_dump\":\"/tmp/kld.bin\"}");
    defer dump_opt.deinit(testing.allocator);
    try testing.expectEqualStrings("/tmp/kld.bin", dump_opt.prompt_logits_dump.?);
    try testing.expectError(error.InvalidOptionsJson, parseOptionsJson(testing.allocator, "[]"));
    try testing.expectError(error.InvalidOptionsJson, parseOptionsJson(testing.allocator, "{broken"));
}

test "route: draft_model parses string and empty string and resolves relative to model_dir" {
    const testing = std.testing;

    var empty_opt = try parseOptionsJson(testing.allocator, "{\"draft_model\":\"\"}");
    defer empty_opt.deinit(testing.allocator);
    try testing.expectEqual(@as(?[]u8, null), empty_opt.draft_model);

    var ws_opt = try parseOptionsJson(testing.allocator, "{\"draft_model\":\"   \"}");
    defer ws_opt.deinit(testing.allocator);
    try testing.expectEqual(@as(?[]u8, null), ws_opt.draft_model);

    var rel_opt = try parseOptionsJson(testing.allocator, "{\"route\":\"hint8\",\"prefill_chunk\":18432,\"draft_model\":\"../Qwen4-35B-A3B-Dflash2\"}");
    defer rel_opt.deinit(testing.allocator);
    try testing.expectEqualStrings("../Qwen4-35B-A3B-Dflash2", rel_opt.draft_model.?);

    const resolved_rel = (try resolveDraftModelPath(testing.allocator, "/srv/models/Qwen4-35B-A3B-HINT4L", rel_opt.draft_model)).?;
    defer testing.allocator.free(resolved_rel);
    try testing.expectEqualStrings("/srv/models/Qwen4-35B-A3B-Dflash2", resolved_rel);

    const resolved_abs = (try resolveDraftModelPath(testing.allocator, "/srv/models/Qwen4-35B-A3B-HINT4L", "/opt/drafters/df2")).?;
    defer testing.allocator.free(resolved_abs);
    try testing.expectEqualStrings("/opt/drafters/df2", resolved_abs);

    try testing.expectEqual(@as(?[]u8, null), try resolveDraftModelPath(testing.allocator, "/srv/models/Qwen4-35B-A3B-HINT4L", ""));
    try testing.expectEqual(@as(?[]u8, null), try resolveDraftModelPath(testing.allocator, "/srv/models/Qwen4-35B-A3B-HINT4L", null));
}

test "route: resolveRoute enforces auto selection and fail-closed cross-route mismatch refusal" {
    const testing = std.testing;
    try testing.expectEqual(ActiveRoute.hint8, try resolveRoute(.auto, .hint8));
    try testing.expectEqual(ActiveRoute.hint8, try resolveRoute(.hint8, .hint8));
    try testing.expectEqual(ActiveRoute.oq4e, try resolveRoute(.auto, .oq4e));
    try testing.expectEqual(ActiveRoute.oq4e, try resolveRoute(.oq4e, .oq4e));

    try testing.expectError(error.RoutePackMismatch, resolveRoute(.hint8, .oq4e));
    try testing.expectError(error.RoutePackMismatch, resolveRoute(.oq4e, .hint8));
    try testing.expectError(error.UnsupportedPackFormat, resolveRoute(.auto, .unknown));
    try testing.expectError(error.UnsupportedPackFormat, resolveRoute(.hint8, .unknown));
    try testing.expectError(error.UnsupportedPackFormat, resolveRoute(.oq4e, .unknown));
}

test "route: prefill_router parsing, validation, and startup formatting" {
    const testing = std.testing;
    const def = try parseOptionsJson(testing.allocator, "{}");
    try testing.expectEqual(@as(?PrefillRouter, null), def.prefill_router);
    try testing.expectEqual(PrefillRouter.bf16, def.effectivePrefillRouter());

    const opt_i8 = try parseOptionsJson(testing.allocator, "{\"prefill_router\":\"int8\"}");
    try testing.expectEqual(@as(?PrefillRouter, .int8), opt_i8.prefill_router);
    try testing.expectEqual(PrefillRouter.int8, opt_i8.effectivePrefillRouter());

    const opt_bf = try parseOptionsJson(testing.allocator, "{\"route\":\"hint8\",\"prefill_chunk\":512,\"prefill_router\":\"bf16\"}");
    try testing.expectEqual(RequestedRoute.hint8, opt_bf.route);
    try testing.expectEqual(@as(?u32, 512), opt_bf.prefill_chunk);
    try testing.expectEqual(@as(?PrefillRouter, .bf16), opt_bf.prefill_router);
    try testing.expectEqual(PrefillRouter.bf16, opt_bf.effectivePrefillRouter());

    var bad_key: [64]u8 = undefined;
    var bad_len: usize = 0;
    try testing.expectError(error.InvalidPrefillRouterValue, parseOptionsJsonDetailed(testing.allocator, "{\"prefill_router\":\"fp16\"}", &bad_key, &bad_len));
    try testing.expectEqualStrings("prefill_router", bad_key[0..bad_len]);
    try testing.expectError(error.InvalidPrefillRouterValue, parseOptionsJsonDetailed(testing.allocator, "{\"prefill_router\":8}", &bad_key, &bad_len));
    try testing.expectEqualStrings("prefill_router", bad_key[0..bad_len]);
    try testing.expectError(error.InvalidPrefillRouterValue, parseOptionsJson(testing.allocator, "{\"prefill_router\":true}"));
    try testing.expectError(error.InvalidPrefillRouterValue, parseOptionsJson(testing.allocator, "{\"prefill_router\":null}"));

    var buf: [96]u8 = undefined;
    try testing.expectEqualStrings("bf16", formatRouterStartup(.hint8, null, &buf));
    try testing.expectEqualStrings("bf16", formatRouterStartup(.hint8, .bf16, &buf));
    try testing.expectEqualStrings("int8", formatRouterStartup(.hint8, .int8, &buf));
    try testing.expectEqualStrings("bf16", formatRouterStartup(.oq4e, null, &buf));
    try testing.expectEqualStrings("bf16", formatRouterStartup(.oq4e, .bf16, &buf));
    try testing.expectEqualStrings("bf16 (prefill_router=int8 does not apply to oq4e)", formatRouterStartup(.oq4e, .int8, &buf));
    try testing.expectEqualStrings("bf16", formatRouterStartup(.rdna_gguf, null, &buf));
    try testing.expectEqualStrings("bf16", formatRouterStartup(.rdna_gguf, .bf16, &buf));
    try testing.expectEqualStrings("bf16 (prefill_router=int8 does not apply to rdna_gguf)", formatRouterStartup(.rdna_gguf, .int8, &buf));
}
