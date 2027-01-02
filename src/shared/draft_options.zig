// SPDX-License-Identifier: Apache-2.0
//! Single-owner open-time model/load and MTP/DFlash2 drafting option definitions, defaults,
//! bounds, fail-closed resolver, and env-override logging (`docs/RECIPE-CHOICES.md`).
//!
//! Precedence:
//!   schema/route default < recipe `serve.engine_options` < CLI `--engine-options`
//!   < non-empty `MLX_SERVE_QWEN4_*` environment test override (read ONCE at open).
//!
//! Every `ENGINE_OPTIONS` entry in `route.zig` builds its `default_json`, `min_int`, `max_int`,
//! and `choices` from constants in this file (never typed twice). Refusals name
//! `engine_options.<key>` when the offending value came from recipe/CLI, or the exact
//! `MLX_SERVE_QWEN4_*` variable when it came from the environment.

const std = @import("std");
const Allocator = std.mem.Allocator;
const route = @import("../route.zig");
const spec_decode = @import("spec_decode.zig");
const spec_tree = @import("spec_tree.zig");

pub const DraftOptionError = error{InvalidDraftOption};

pub const MtpQuant = enum {
    q4,
    bf16,

    pub const DEFAULT: MtpQuant = .q4;

    pub fn parseName(text: []const u8) ?MtpQuant {
        return std.meta.stringToEnum(MtpQuant, text);
    }
};

pub const NGRAM_TABLE_DEFAULT: []const u8 = "";

/// Sentinel for `mtp_depth`: `-1` selects the route default (`OQ4E_MAX_DRAFTS` on `oq4e`, `0` on `hint8`);
/// `0` disables MTP drafts explicitly; `1..MAX_MTP_DEPTH` pins the requested draft depth.
pub const MTP_DEPTH_AUTO: i32 = -1;
pub const MIN_MTP_DEPTH: i32 = MTP_DEPTH_AUTO;
pub const MAX_MTP_DEPTH: i32 = @intCast(spec_decode.MAX_DRAFT_TOKENS);
pub const OQ4E_MAX_DRAFTS: u32 = 4;

pub const DFLASH2_BITS_Q4: u32 = 4;
pub const DFLASH2_BITS_BF16: u32 = 16;
pub const DFLASH2_BITS_DEFAULT: u32 = DFLASH2_BITS_Q4;

/// `0` uses the drafter's `config.json` `draftCount()`; `1..MAX_DRAFT_TOKENS` pins the cap.
pub const DFLASH2_MAX_DRAFT_DEFAULT: u32 = 0;
pub const DFLASH2_MAX_DRAFT_MAX: u32 = spec_decode.MAX_DRAFT_TOKENS;

pub const DFLASH2_TAP_DEFAULT: spec_decode.DFlash2TapMode = .attn_mix;
pub const DFLASH2_LAYER_SHIFT_DEFAULT: i32 = 1;
pub const DFLASH2_LAYER_SHIFT_MIN: i32 = -4;
pub const DFLASH2_LAYER_SHIFT_MAX: i32 = 4;

pub const DFLASH2_TREE_W_DEFAULT: u32 = 8;
pub const DFLASH2_TREE_W_MIN: u32 = 2;
pub const DFLASH2_TREE_W_MAX: u32 = spec_decode.MAX_VERIFY_TOKENS;

pub const DFLASH2_TREE_MAX_CH_DEFAULT: u32 = 3;
pub const DFLASH2_TREE_MAX_CH_MIN: u32 = 1;
pub const DFLASH2_TREE_MAX_CH_MAX: u32 = spec_decode.MAX_VERIFY_TOKENS;

/// Raw parsed recipe / CLI option values (owned by `route.EngineOptions`).
pub const DraftEngineOptions = struct {
    ngram_table: ?[]u8 = null,
    mtp_quant: ?MtpQuant = null,
    mtp_depth: ?i32 = null,
    dflash2_bits: ?u32 = null,
    dflash2_max_draft: ?u32 = null,
    dflash2_tap: ?spec_decode.DFlash2TapMode = null,
    dflash2_layer_shift: ?i32 = null,
    dflash2_tree_w: ?u32 = null,
    dflash2_tree_max_ch: ?u32 = null,

    pub fn deinit(self: *DraftEngineOptions, allocator: Allocator) void {
        if (self.ngram_table) |p| {
            allocator.free(p);
            self.ngram_table = null;
        }
    }

    pub fn borrow(self: *const DraftEngineOptions) DraftEngineOptionsView {
        return .{
            .ngram_table = self.ngram_table,
            .mtp_quant = self.mtp_quant,
            .mtp_depth = self.mtp_depth,
            .dflash2_bits = self.dflash2_bits,
            .dflash2_max_draft = self.dflash2_max_draft,
            .dflash2_tap = self.dflash2_tap,
            .dflash2_layer_shift = self.dflash2_layer_shift,
            .dflash2_tree_w = self.dflash2_tree_w,
            .dflash2_tree_max_ch = self.dflash2_tree_max_ch,
        };
    }
};

/// Non-owning view passed into open / plan helpers (keeps default-zero initialization easy for tests).
pub const DraftEngineOptionsView = struct {
    ngram_table: ?[]const u8 = null,
    mtp_quant: ?MtpQuant = null,
    mtp_depth: ?i32 = null,
    dflash2_bits: ?u32 = null,
    dflash2_max_draft: ?u32 = null,
    dflash2_tap: ?spec_decode.DFlash2TapMode = null,
    dflash2_layer_shift: ?i32 = null,
    dflash2_tree_w: ?u32 = null,
    dflash2_tree_max_ch: ?u32 = null,

    /// Formats explicitly set `engine_options.*` draft/load keys that do not apply to
    /// `active_route` (empty when none are ignored on this route).
    pub fn formatIgnoredKeysForRoute(self: DraftEngineOptionsView, active_route: route.ActiveRoute, buf: []u8) []const u8 {
        var pos: usize = 0;
        const append = struct {
            fn add(out: []u8, p: *usize, key: []const u8) void {
                const sep: []const u8 = if (p.* == 0) "engine_options." else ", engine_options.";
                const piece = std.fmt.bufPrint(out[p.*..], "{s}{s}", .{ sep, key }) catch return;
                p.* += piece.len;
            }
        }.add;
        const supports_ngram = active_route == .hint8 or active_route == .oq4e or active_route == .rdna_hint;
        const supports_mtp = active_route == .hint8 or active_route == .oq4e;
        const supports_df2_shared = active_route == .hint8 or active_route == .rdna_gguf;
        const supports_df2_metal = active_route == .hint8;

        if (!supports_ngram and self.ngram_table != null) append(buf, &pos, "ngram_table");
        if (!supports_mtp and self.mtp_quant != null) append(buf, &pos, "mtp_quant");
        if (!supports_mtp and self.mtp_depth != null) append(buf, &pos, "mtp_depth");
        if (!supports_df2_metal and self.dflash2_bits != null) append(buf, &pos, "dflash2_bits");
        if (!supports_df2_shared and self.dflash2_max_draft != null) append(buf, &pos, "dflash2_max_draft");
        if (!supports_df2_metal and self.dflash2_tap != null) append(buf, &pos, "dflash2_tap");
        if (!supports_df2_shared and self.dflash2_layer_shift != null) append(buf, &pos, "dflash2_layer_shift");
        if (!supports_df2_metal and self.dflash2_tree_w != null) append(buf, &pos, "dflash2_tree_w");
        if (!supports_df2_metal and self.dflash2_tree_max_ch != null) append(buf, &pos, "dflash2_tree_max_ch");
        return buf[0..pos];
    }

    /// Formats explicitly set `engine_options.*` keys that apply to `active_route` in principle
    /// but have no effect on the loaded pack/configuration (e.g. `dflash2_*` with no DFlash2
    /// drafter loaded, `mtp_*` without an active MTP head, or `ngram_table` when no external
    /// PLE table is used because the pack has no PLE layers or embeds its own PLE table).
    pub fn formatInactiveKeysForPack(
        self: DraftEngineOptionsView,
        active_route: route.ActiveRoute,
        uses_external_ple: bool,
        has_mtp: bool,
        has_dflash2: bool,
        buf: []u8,
    ) []const u8 {
        var pos: usize = 0;
        const append = struct {
            fn add(out: []u8, p: *usize, key: []const u8) void {
                const sep: []const u8 = if (p.* == 0) "engine_options." else ", engine_options.";
                const piece = std.fmt.bufPrint(out[p.*..], "{s}{s}", .{ sep, key }) catch return;
                p.* += piece.len;
            }
        }.add;
        const supports_ngram = active_route == .hint8 or active_route == .oq4e or active_route == .rdna_hint;
        const supports_mtp = active_route == .hint8 or active_route == .oq4e;
        const supports_df2_shared = active_route == .hint8 or active_route == .rdna_gguf;
        const supports_df2_metal = active_route == .hint8;

        if (supports_ngram and !uses_external_ple and self.ngram_table != null) append(buf, &pos, "ngram_table");
        if (supports_mtp and !has_mtp and self.mtp_quant != null) append(buf, &pos, "mtp_quant");
        if (supports_mtp and !has_mtp and self.mtp_depth != null) append(buf, &pos, "mtp_depth");
        if (supports_df2_metal and !has_dflash2 and self.dflash2_bits != null) append(buf, &pos, "dflash2_bits");
        if (supports_df2_shared and !has_dflash2 and self.dflash2_max_draft != null) append(buf, &pos, "dflash2_max_draft");
        if (supports_df2_metal and !has_dflash2 and self.dflash2_tap != null) append(buf, &pos, "dflash2_tap");
        if (supports_df2_shared and !has_dflash2 and self.dflash2_layer_shift != null) append(buf, &pos, "dflash2_layer_shift");
        if (supports_df2_metal and !has_dflash2 and self.dflash2_tree_w != null) append(buf, &pos, "dflash2_tree_w");
        if (supports_df2_metal and !has_dflash2 and self.dflash2_tree_max_ch != null) append(buf, &pos, "dflash2_tree_max_ch");
        return buf[0..pos];
    }
};

/// Immutable resolved model/load + MTP/DFlash2 options snapshot built ONCE at model open.
pub const ResolvedDraftOptions = struct {
    /// Non-empty explicit external PLE n-gram table path (borrowed from env or `DraftEngineOptionsView`).
    ngram_table: ?[]const u8 = null,
    ngram_table_from_env: bool = false,
    mtp_quant: MtpQuant = MtpQuant.DEFAULT,
    /// Explicit MTP depth requested (`null` = auto: `OQ4E_MAX_DRAFTS` on `.oq4e`, `0` on `.hint8`).
    mtp_depth_requested: ?u32 = null,
    mtp_depth_from_env: bool = false,
    /// Effective MTP depth for the active route (`0..MAX_DRAFT_TOKENS`).
    mtp_depth: u32 = 0,
    dflash2_q4: bool = true,
    /// Explicit DFlash2 max draft cap (`null` / `0` = drafter `config.json` `draftCount()`).
    dflash2_max_draft: ?u32 = null,
    dflash2_tap: spec_decode.DFlash2TapMode = DFLASH2_TAP_DEFAULT,
    dflash2_layer_shift: i32 = DFLASH2_LAYER_SHIFT_DEFAULT,
    dflash2_tree_w: u32 = DFLASH2_TREE_W_DEFAULT,
    dflash2_tree_max_ch: u32 = DFLASH2_TREE_MAX_CH_DEFAULT,

    pub fn effectiveDFlash2MaxDraft(self: ResolvedDraftOptions, config_drafts: u32) u32 {
        const def_clamped = @max(@as(u32, 1), @min(config_drafts, spec_decode.MAX_DRAFT_TOKENS));
        const req = self.dflash2_max_draft orelse return def_clamped;
        if (req == 0) return def_clamped;
        return @max(@as(u32, 1), @min(req, spec_decode.MAX_DRAFT_TOKENS));
    }

    pub fn mtpQ4Enabled(self: ResolvedDraftOptions) bool {
        return self.mtp_quant == .q4;
    }

    pub fn applyToTreeBudget(self: ResolvedDraftOptions, base: spec_tree.TreeBudget) spec_tree.TreeBudget {
        var out = base;
        out.max_nodes = @intCast(self.dflash2_tree_w);
        out.max_children = @intCast(self.dflash2_tree_max_ch);
        return out;
    }
};

fn envNonEmpty(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return if (trimmed.len == 0) null else trimmed;
}

pub const MTP_Q4_ENV_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_MTP_Q4 must be 0, 1, true, false, on, or off";
pub const MTP_DEPTH_OPTION_REFUSAL: []const u8 = "engine_options.mtp_depth must be an integer from -1 to 7";
pub const MTP_DEPTH_ENV_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_MTP_DEPTH must be -1 or a non-negative integer (values > 7 clamp to 7)";
pub const DFLASH2_BITS_OPTION_REFUSAL: []const u8 = "engine_options.dflash2_bits must be 4 or 16";
pub const DFLASH2_BITS_ENV_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_DFLASH2_BITS must be 4, 16, or 0";
pub const DFLASH2_MAX_DRAFT_OPTION_REFUSAL: []const u8 = "engine_options.dflash2_max_draft must be an integer from 0 to 7";
pub const DFLASH2_MAX_DRAFT_ENV_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT must be an integer from 0 to 7";
pub const DFLASH2_TAP_ENV_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_DFLASH2_TAP must be attn_mix, mlp_mix, mean, sum, or stream0";
pub const DFLASH2_LAYER_SHIFT_OPTION_REFUSAL: []const u8 = "engine_options.dflash2_layer_shift must be an integer from -4 to 4";
pub const DFLASH2_LAYER_SHIFT_ENV_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT must be an integer from -4 to 4";
pub const DFLASH2_TREE_W_OPTION_REFUSAL: []const u8 = "engine_options.dflash2_tree_w must be an integer from 2 to 8";
pub const DFLASH2_TREE_W_ENV_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_DFLASH2_TREE_W must be an integer from 2 to 8";
pub const DFLASH2_TREE_MAX_CH_OPTION_REFUSAL: []const u8 = "engine_options.dflash2_tree_max_ch must be an integer from 1 to 8";
pub const DFLASH2_TREE_MAX_CH_ENV_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH must be an integer from 1 to 8";

fn parseMtpQ4Env(val: []const u8) DraftOptionError!MtpQuant {
    if (std.mem.eql(u8, val, "0") or std.ascii.eqlIgnoreCase(val, "false") or std.ascii.eqlIgnoreCase(val, "off")) return .bf16;
    if (std.mem.eql(u8, val, "1") or std.ascii.eqlIgnoreCase(val, "true") or std.ascii.eqlIgnoreCase(val, "on")) return .q4;
    return error.InvalidDraftOption;
}

fn parseDFlash2BitsEnv(val: []const u8) DraftOptionError!bool {
    if (std.mem.eql(u8, val, "4")) return true;
    if (std.mem.eql(u8, val, "16") or std.mem.eql(u8, val, "0")) return false;
    return error.InvalidDraftOption;
}

fn parseDFlash2TapEnv(val: []const u8) DraftOptionError!spec_decode.DFlash2TapMode {
    if (std.ascii.eqlIgnoreCase(val, "attn_mix") or std.ascii.eqlIgnoreCase(val, "attnmix")) return .attn_mix;
    if (std.ascii.eqlIgnoreCase(val, "mlp_mix") or std.ascii.eqlIgnoreCase(val, "mlpmix")) return .mlp_mix;
    if (std.ascii.eqlIgnoreCase(val, "mean")) return .mean;
    if (std.ascii.eqlIgnoreCase(val, "sum")) return .sum;
    if (std.ascii.eqlIgnoreCase(val, "stream0") or std.ascii.eqlIgnoreCase(val, "s0")) return .stream0;
    return error.InvalidDraftOption;
}

/// Formats any non-empty model/load & drafting `MLX_SERVE_QWEN4_*` env test overrides into `buf`
/// so the startup line and host log always report active env overrides (empty when none are set).
pub fn formatDraftEnvOverrides(buf: []u8) []const u8 {
    const vars = [_][*:0]const u8{
        "MLX_SERVE_QWEN4_NGRAM_TABLE",
        "MLX_SERVE_QWEN4_MTP_Q4",
        "MLX_SERVE_QWEN4_MTP_DEPTH",
        "MLX_SERVE_QWEN4_DFLASH2_BITS",
        "MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT",
        "MLX_SERVE_QWEN4_DFLASH2_TAP",
        "MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT",
        "MLX_SERVE_QWEN4_DFLASH2_TREE_W",
        "MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH",
        "MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W",
        "MLX_SERVE_QWEN4_DFLASH2_EV_STEP_MS",
        "MLX_SERVE_QWEN4_DFLASH2_EV_BASE_MS",
        "MLX_SERVE_QWEN4_DFLASH2_CALIB_SLOPE",
        "MLX_SERVE_QWEN4_DFLASH2_CALIB_DECAY",
        "MLX_SERVE_QWEN4_DFLASH2_TRUE_MASS",
    };
    var pos: usize = 0;
    var any = false;
    for (vars) |name_z| {
        const val = envNonEmpty(name_z) orelse continue;
        const name = std.mem.span(name_z);
        const sep: []const u8 = if (!any) " draft_env=" else ",";
        const piece = std.fmt.bufPrint(buf[pos..], "{s}{s}={s}", .{ sep, name, val }) catch break;
        pos += piece.len;
        any = true;
    }
    return buf[0..pos];
}

/// Single-owner fail-closed resolver for all model/load and MTP/DFlash2 options at model open.
/// Precedence: schema/route default < recipe `serve.engine_options` < CLI `--engine-options`
/// < non-empty `MLX_SERVE_QWEN4_*` env test overrides (read once at open).
pub fn resolveDraftLoadOptions(
    active_route: route.ActiveRoute,
    opts: DraftEngineOptionsView,
    why_out: ?*[]const u8,
) DraftOptionError!ResolvedDraftOptions {
    // 1. ngram_table (`hint8`, `oq4e`, `rdna_hint` — ignored on `rdna_gguf`).
    const ngram_env = envNonEmpty("MLX_SERVE_QWEN4_NGRAM_TABLE");
    const ngram_from_env = ngram_env != null;
    const ngram_raw: ?[]const u8 = if (ngram_env) |e|
        e
    else if (opts.ngram_table) |p| blk_ng: {
        const t = std.mem.trim(u8, p, " \t\r\n");
        break :blk_ng if (t.len > 0) t else null;
    } else null;
    const ngram_eff: ?[]const u8 = if (active_route == .rdna_gguf) null else ngram_raw;

    // 2. mtp_quant (`hint8`, `oq4e`).
    const mtp_quant_raw: MtpQuant = if (envNonEmpty("MLX_SERVE_QWEN4_MTP_Q4")) |ev|
        parseMtpQ4Env(ev) catch |err| {
            if (why_out) |w| w.* = MTP_Q4_ENV_REFUSAL;
            return err;
        }
    else
        opts.mtp_quant orelse MtpQuant.DEFAULT;

    // 3. mtp_depth (`hint8`, `oq4e`).
    //    Env `MLX_SERVE_QWEN4_MTP_DEPTH` accepts `-1` (route default) or any non-negative integer
    //    (clamping values > 7 to 7 while preserving `mtp_depth_requested` so a non-verifiable pack
    //    refusal reports the exact value the operator set).
    const mtp_depth_env = envNonEmpty("MLX_SERVE_QWEN4_MTP_DEPTH");
    const mtp_depth_from_env = mtp_depth_env != null;
    const mtp_depth_req: ?u32 = if (mtp_depth_env) |ev| blk_mde: {
        const parsed = std.fmt.parseInt(i32, ev, 10) catch {
            if (why_out) |w| w.* = MTP_DEPTH_ENV_REFUSAL;
            return error.InvalidDraftOption;
        };
        if (parsed < MIN_MTP_DEPTH) {
            if (why_out) |w| w.* = MTP_DEPTH_ENV_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_mde if (parsed == MTP_DEPTH_AUTO) null else @as(u32, @intCast(parsed));
    } else if (opts.mtp_depth) |d| blk_mdo: {
        if (d < MIN_MTP_DEPTH or d > MAX_MTP_DEPTH) {
            if (why_out) |w| w.* = MTP_DEPTH_OPTION_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_mdo if (d == MTP_DEPTH_AUTO) null else @as(u32, @intCast(d));
    } else null;
    const mtp_depth_eff: u32 = if (active_route == .hint8 or active_route == .oq4e)
        (if (mtp_depth_req) |req| @min(req, spec_decode.MAX_DRAFT_TOKENS) else if (active_route == .oq4e) OQ4E_MAX_DRAFTS else 0)
    else
        0;

    // 4. dflash2_bits (`hint8`).
    const df2_q4_raw: bool = if (envNonEmpty("MLX_SERVE_QWEN4_DFLASH2_BITS")) |ev|
        parseDFlash2BitsEnv(ev) catch |err| {
            if (why_out) |w| w.* = DFLASH2_BITS_ENV_REFUSAL;
            return err;
        }
    else if (opts.dflash2_bits) |b| blk_b: {
        if (b != DFLASH2_BITS_Q4 and b != DFLASH2_BITS_BF16) {
            if (why_out) |w| w.* = DFLASH2_BITS_OPTION_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_b b == DFLASH2_BITS_Q4;
    } else DFLASH2_BITS_DEFAULT == DFLASH2_BITS_Q4;

    // 5. dflash2_max_draft (`hint8`, `rdna_gguf`).
    const df2_max_draft_raw: ?u32 = if (envNonEmpty("MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT")) |ev| blk_mde: {
        const parsed = std.fmt.parseInt(u32, ev, 10) catch {
            if (why_out) |w| w.* = DFLASH2_MAX_DRAFT_ENV_REFUSAL;
            return error.InvalidDraftOption;
        };
        if (parsed > DFLASH2_MAX_DRAFT_MAX) {
            if (why_out) |w| w.* = DFLASH2_MAX_DRAFT_ENV_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_mde if (parsed == 0) null else parsed;
    } else if (opts.dflash2_max_draft) |md| blk_mdo: {
        if (md > DFLASH2_MAX_DRAFT_MAX) {
            if (why_out) |w| w.* = DFLASH2_MAX_DRAFT_OPTION_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_mdo if (md == 0) null else md;
    } else null;

    // 6. dflash2_tap (`hint8`).
    const df2_tap_raw: spec_decode.DFlash2TapMode = if (envNonEmpty("MLX_SERVE_QWEN4_DFLASH2_TAP")) |ev|
        parseDFlash2TapEnv(ev) catch |err| {
            if (why_out) |w| w.* = DFLASH2_TAP_ENV_REFUSAL;
            return err;
        }
    else
        opts.dflash2_tap orelse DFLASH2_TAP_DEFAULT;

    // 7. dflash2_layer_shift (`hint8`, `rdna_gguf`).
    const df2_shift_raw: i32 = if (envNonEmpty("MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT")) |ev| blk_se: {
        const parsed = std.fmt.parseInt(i32, ev, 10) catch {
            if (why_out) |w| w.* = DFLASH2_LAYER_SHIFT_ENV_REFUSAL;
            return error.InvalidDraftOption;
        };
        if (parsed < DFLASH2_LAYER_SHIFT_MIN or parsed > DFLASH2_LAYER_SHIFT_MAX) {
            if (why_out) |w| w.* = DFLASH2_LAYER_SHIFT_ENV_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_se parsed;
    } else if (opts.dflash2_layer_shift) |ls| blk_so: {
        if (ls < DFLASH2_LAYER_SHIFT_MIN or ls > DFLASH2_LAYER_SHIFT_MAX) {
            if (why_out) |w| w.* = DFLASH2_LAYER_SHIFT_OPTION_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_so ls;
    } else DFLASH2_LAYER_SHIFT_DEFAULT;

    // 8. dflash2_tree_w (`hint8`).
    const df2_tree_w_raw: u32 = if (envNonEmpty("MLX_SERVE_QWEN4_DFLASH2_TREE_W")) |ev| blk_twe: {
        const parsed = std.fmt.parseInt(u32, ev, 10) catch {
            if (why_out) |w| w.* = DFLASH2_TREE_W_ENV_REFUSAL;
            return error.InvalidDraftOption;
        };
        if (parsed < DFLASH2_TREE_W_MIN or parsed > DFLASH2_TREE_W_MAX) {
            if (why_out) |w| w.* = DFLASH2_TREE_W_ENV_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_twe parsed;
    } else if (opts.dflash2_tree_w) |tw| blk_two: {
        if (tw < DFLASH2_TREE_W_MIN or tw > DFLASH2_TREE_W_MAX) {
            if (why_out) |w| w.* = DFLASH2_TREE_W_OPTION_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_two tw;
    } else DFLASH2_TREE_W_DEFAULT;

    // 9. dflash2_tree_max_ch (`hint8`).
    const df2_tree_ch_raw: u32 = if (envNonEmpty("MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH")) |ev| blk_tce: {
        const parsed = std.fmt.parseInt(u32, ev, 10) catch {
            if (why_out) |w| w.* = DFLASH2_TREE_MAX_CH_ENV_REFUSAL;
            return error.InvalidDraftOption;
        };
        if (parsed < DFLASH2_TREE_MAX_CH_MIN or parsed > DFLASH2_TREE_MAX_CH_MAX) {
            if (why_out) |w| w.* = DFLASH2_TREE_MAX_CH_ENV_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_tce parsed;
    } else if (opts.dflash2_tree_max_ch) |tc| blk_tco: {
        if (tc < DFLASH2_TREE_MAX_CH_MIN or tc > DFLASH2_TREE_MAX_CH_MAX) {
            if (why_out) |w| w.* = DFLASH2_TREE_MAX_CH_OPTION_REFUSAL;
            return error.InvalidDraftOption;
        }
        break :blk_tco tc;
    } else DFLASH2_TREE_MAX_CH_DEFAULT;

    const on_metal_hint = active_route == .hint8;
    const on_df2_route = active_route == .hint8 or active_route == .rdna_gguf;

    return .{
        .ngram_table = ngram_eff,
        .ngram_table_from_env = ngram_eff != null and ngram_from_env,
        .mtp_quant = if (active_route == .hint8 or active_route == .oq4e) mtp_quant_raw else MtpQuant.DEFAULT,
        .mtp_depth_requested = if (active_route == .hint8 or active_route == .oq4e) mtp_depth_req else null,
        .mtp_depth_from_env = (active_route == .hint8 or active_route == .oq4e) and mtp_depth_from_env,
        .mtp_depth = mtp_depth_eff,
        .dflash2_q4 = if (on_metal_hint) df2_q4_raw else true,
        .dflash2_max_draft = if (on_df2_route) df2_max_draft_raw else null,
        .dflash2_tap = if (on_metal_hint) df2_tap_raw else DFLASH2_TAP_DEFAULT,
        .dflash2_layer_shift = if (on_df2_route) df2_shift_raw else DFLASH2_LAYER_SHIFT_DEFAULT,
        .dflash2_tree_w = if (on_metal_hint) df2_tree_w_raw else DFLASH2_TREE_W_DEFAULT,
        .dflash2_tree_max_ch = if (on_metal_hint) df2_tree_ch_raw else DFLASH2_TREE_MAX_CH_DEFAULT,
    };
}

// ── Unit Tests ───────────────────────────────────────────────────────────────────────────────────

test "draft_options: defaults match legacy behavior across every route" {
    const h8 = try resolveDraftLoadOptions(.hint8, .{}, null);
    try std.testing.expectEqual(@as(?[]const u8, null), h8.ngram_table);
    try std.testing.expectEqual(MtpQuant.q4, h8.mtp_quant);
    try std.testing.expectEqual(@as(u32, 0), h8.mtp_depth);
    try std.testing.expect(h8.dflash2_q4);
    try std.testing.expectEqual(@as(?u32, null), h8.dflash2_max_draft);
    try std.testing.expectEqual(@as(u32, 7), h8.effectiveDFlash2MaxDraft(7));
    try std.testing.expectEqual(spec_decode.DFlash2TapMode.attn_mix, h8.dflash2_tap);
    try std.testing.expectEqual(@as(i32, 1), h8.dflash2_layer_shift);
    try std.testing.expectEqual(@as(u32, 8), h8.dflash2_tree_w);
    try std.testing.expectEqual(@as(u32, 3), h8.dflash2_tree_max_ch);

    const oq = try resolveDraftLoadOptions(.oq4e, .{}, null);
    try std.testing.expectEqual(OQ4E_MAX_DRAFTS, oq.mtp_depth);
    try std.testing.expectEqual(@as(?u32, null), oq.mtp_depth_requested);

    // Off-route values are forced to route defaults (e.g. dflash2_bits=16 on oq4e, ngram_table on rdna_gguf).
    const oq_ignored = try resolveDraftLoadOptions(.oq4e, .{ .dflash2_bits = 16, .dflash2_tap = .mean, .dflash2_tree_w = 4 }, null);
    try std.testing.expect(oq_ignored.dflash2_q4);
    try std.testing.expectEqual(spec_decode.DFlash2TapMode.attn_mix, oq_ignored.dflash2_tap);
    try std.testing.expectEqual(@as(u32, 8), oq_ignored.dflash2_tree_w);

    const rdna_g = try resolveDraftLoadOptions(.rdna_gguf, .{ .ngram_table = "/tmp/ple", .dflash2_max_draft = 3, .dflash2_layer_shift = 0 }, null);
    try std.testing.expectEqual(@as(?[]const u8, null), rdna_g.ngram_table);
    try std.testing.expectEqual(@as(?u32, 3), rdna_g.dflash2_max_draft);
    try std.testing.expectEqual(@as(i32, 0), rdna_g.dflash2_layer_shift);
}

test "draft_options: recipe options, env override precedence, and fail-closed refusals name exact keys" {
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };

    // Recipe values apply when env is unset.
    const rec = try resolveDraftLoadOptions(.hint8, .{
        .ngram_table = "/srv/ngram",
        .mtp_quant = .bf16,
        .mtp_depth = 3,
        .dflash2_bits = 16,
        .dflash2_max_draft = 4,
        .dflash2_tap = .mlp_mix,
        .dflash2_layer_shift = -2,
        .dflash2_tree_w = 6,
        .dflash2_tree_max_ch = 2,
    }, null);
    try std.testing.expectEqualStrings("/srv/ngram", rec.ngram_table.?);
    try std.testing.expect(!rec.ngram_table_from_env);
    try std.testing.expectEqual(MtpQuant.bf16, rec.mtp_quant);
    try std.testing.expectEqual(@as(u32, 3), rec.mtp_depth);
    try std.testing.expect(!rec.dflash2_q4);
    try std.testing.expectEqual(@as(u32, 4), rec.effectiveDFlash2MaxDraft(7));
    try std.testing.expectEqual(spec_decode.DFlash2TapMode.mlp_mix, rec.dflash2_tap);
    try std.testing.expectEqual(@as(i32, -2), rec.dflash2_layer_shift);
    try std.testing.expectEqual(@as(u32, 6), rec.dflash2_tree_w);
    try std.testing.expectEqual(@as(u32, 2), rec.dflash2_tree_max_ch);

    // Env override beats recipe and formats into startup tag.
    _ = c_env.setenv("MLX_SERVE_QWEN4_DFLASH2_BITS", "4", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_DFLASH2_BITS");
    _ = c_env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "2", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
    const over = try resolveDraftLoadOptions(.hint8, .{ .dflash2_bits = 16, .mtp_depth = 5 }, null);
    try std.testing.expect(over.dflash2_q4);
    try std.testing.expectEqual(@as(u32, 2), over.mtp_depth);
    try std.testing.expect(over.mtp_depth_from_env);
    var env_buf: [256]u8 = undefined;
    const tag = formatDraftEnvOverrides(&env_buf);
    try std.testing.expect(std.mem.indexOf(u8, tag, "MLX_SERVE_QWEN4_DFLASH2_BITS=4") != null);
    try std.testing.expect(std.mem.indexOf(u8, tag, "MLX_SERVE_QWEN4_MTP_DEPTH=2") != null);

    // Out-of-range recipe option fails closed naming engine_options.<key>.
    var why: []const u8 = "";
    try std.testing.expectError(error.InvalidDraftOption, resolveDraftLoadOptions(.hint8, .{ .dflash2_layer_shift = 9 }, &why));
    try std.testing.expect(std.mem.indexOf(u8, why, "engine_options.dflash2_layer_shift") != null);

    // Invalid env overrides fail closed uniformly across all 9 options naming the exact env var.
    for ([_]struct { name: [*:0]const u8, bad: [*:0]const u8, needle: []const u8 }{
        .{ .name = "MLX_SERVE_QWEN4_MTP_Q4", .bad = "bogus", .needle = "MLX_SERVE_QWEN4_MTP_Q4" },
        .{ .name = "MLX_SERVE_QWEN4_MTP_DEPTH", .bad = "-2", .needle = "MLX_SERVE_QWEN4_MTP_DEPTH" },
        .{ .name = "MLX_SERVE_QWEN4_DFLASH2_BITS", .bad = "8", .needle = "MLX_SERVE_QWEN4_DFLASH2_BITS" },
        .{ .name = "MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT", .bad = "9", .needle = "MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT" },
        .{ .name = "MLX_SERVE_QWEN4_DFLASH2_TAP", .bad = "bogus", .needle = "MLX_SERVE_QWEN4_DFLASH2_TAP" },
        .{ .name = "MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT", .bad = "5", .needle = "MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT" },
        .{ .name = "MLX_SERVE_QWEN4_DFLASH2_TREE_W", .bad = "1", .needle = "MLX_SERVE_QWEN4_DFLASH2_TREE_W" },
        .{ .name = "MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH", .bad = "9", .needle = "MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH" },
    }) |tc| {
        _ = c_env.setenv(tc.name, tc.bad, 1);
        defer _ = c_env.unsetenv(tc.name);
        try std.testing.expectError(error.InvalidDraftOption, resolveDraftLoadOptions(.hint8, .{}, &why));
        try std.testing.expect(std.mem.indexOf(u8, why, tc.needle) != null);
    }

    // MLX_SERVE_QWEN4_MTP_DEPTH=-1 selects route default (4 on oq4e, 0 on hint8).
    {
        _ = c_env.setenv("MLX_SERVE_QWEN4_MTP_DEPTH", "-1", 1);
        defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_MTP_DEPTH");
        const auto_oq = try resolveDraftLoadOptions(.oq4e, .{ .mtp_depth = 2 }, null);
        try std.testing.expectEqual(OQ4E_MAX_DRAFTS, auto_oq.mtp_depth);
        try std.testing.expectEqual(@as(?u32, null), auto_oq.mtp_depth_requested);
        const auto_h8 = try resolveDraftLoadOptions(.hint8, .{ .mtp_depth = 2 }, null);
        try std.testing.expectEqual(@as(u32, 0), auto_h8.mtp_depth);
    }

    // Route-ignored and pack-inactive key formatters name exact engine_options.* keys.
    var ign_buf: [256]u8 = undefined;
    const view: DraftEngineOptionsView = .{
        .ngram_table = "/tmp/ple",
        .mtp_depth = 2,
        .dflash2_bits = 16,
        .dflash2_max_draft = 4,
    };
    const ign_oq = view.formatIgnoredKeysForRoute(.oq4e, &ign_buf);
    try std.testing.expect(std.mem.indexOf(u8, ign_oq, "engine_options.dflash2_bits") != null);
    try std.testing.expect(std.mem.indexOf(u8, ign_oq, "engine_options.dflash2_max_draft") != null);
    try std.testing.expect(std.mem.indexOf(u8, ign_oq, "ngram_table") == null);
    // Pack with own PLE table (uses_external_ple = false), inactive MTP, and no DFlash2 logs all 3.
    const inact_h8 = view.formatInactiveKeysForPack(.hint8, false, false, false, &ign_buf);
    try std.testing.expect(std.mem.indexOf(u8, inact_h8, "engine_options.ngram_table") != null);
    try std.testing.expect(std.mem.indexOf(u8, inact_h8, "engine_options.mtp_depth") != null);
    try std.testing.expect(std.mem.indexOf(u8, inact_h8, "engine_options.dflash2_bits") != null);
    // Pack using an external PLE table does NOT log ngram_table as inactive.
    const inact_ext = view.formatInactiveKeysForPack(.hint8, true, false, false, &ign_buf);
    try std.testing.expect(std.mem.indexOf(u8, inact_ext, "ngram_table") == null);
}
