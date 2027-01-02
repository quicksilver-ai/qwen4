//! Chooses the kernels of plain decode and of a check step (2 to 8 rows of drafted tokens), for all blocks (#84).
//!
//! The rule: a row of a check step has the bits that plain decode gives for the same token. Every kernel here says
//! whether it keeps the rule (`equalsDecode`), and `tests/gpu_step_row_invariance_test.zig` runs every choice and
//! compares the bits. A kernel that does not keep it is a known defect of #84.
//!
//! The scratch plan and the forward pass both ask here. Neither compares the row count itself.

const std = @import("std");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const route = @import("../route.zig");
const group_drafts = @import("group_drafts.zig");
const spec_decode = @import("spec_decode.zig");

pub const Pack = enum { hint8, hint4l, hint2v2_s4d8, hint3v2_s16d16, hint4v2_s16d16, hint5v2_s16d16, hint6v2_s16d16, oq4e };

pub const GroupOptionError = error{InvalidGroupOption};

/// Single-owner defaults and bounds for multi-request group width planning, HINT4L prefill MoE
/// thresholds, and Q2 LM-head rerank K. `route.ENGINE_OPTIONS` derives every default and bound
/// from these constants via comptime formatting so schema and runtime never diverge.
pub const GROUP_WIDTH_BUCKETS: usize = group_drafts.PluginGroupDepths.NUM_BUCKETS;
pub const GROUP_WIDTH_ENV_NAMES = [GROUP_WIDTH_BUCKETS][*:0]const u8{
    "MLX_SERVE_QWEN4_GROUP_W2",
    "MLX_SERVE_QWEN4_GROUP_W4",
    "MLX_SERVE_QWEN4_GROUP_W8",
    "MLX_SERVE_QWEN4_GROUP_W16",
    "MLX_SERVE_QWEN4_GROUP_W32",
    "MLX_SERVE_QWEN4_GROUP_W64",
    "MLX_SERVE_QWEN4_GROUP_W128",
    "MLX_SERVE_QWEN4_GROUP_W256",
};
pub const GROUP_WIDTH_MIN: u32 = 0;
pub const GROUP_WIDTH_DEFAULT: u32 = 0;
pub const GROUP_AUTO_W_DEFAULT: bool = false;
pub const GROUP_RAGGED_PAD_DEFAULT: bool = true;
pub const GROUP_MAX_COPY_W_MIN: i32 = -1;
pub const GROUP_MAX_COPY_W_DEFAULT: i32 = -1;
pub const GROUP_MAX_COPY_W_MAX: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);
pub const HINT4L_UNPACK_MIN_M: u32 = 512;
pub const HINT4L_INLINE_S1_MAX_M: u32 = turbonax_nax_int8.STAGE1_HINT4L_DOMAIN.max_m;
pub const HINT4L_INLINE_S2_MAX_M: u32 = turbonax_nax_int8.STAGE2_HINT4L_BM64_DOMAIN.max_m;
pub const Q2_RERANK_K_MIN: u32 = 16;
pub const Q2_RERANK_K_MAX: u32 = 32;
pub const Q2_RERANK_K_DEFAULT: u32 = Q2_RERANK_K_MAX;

/// Single-owner env readers for HINT4L thresholds and Q2 rerank K (shared by `resolveGroupOptions`
/// and standalone test helpers so each variable has exactly one parser).
pub fn configuredH4lUnpackMinM() u32 {
    const s = envNonEmpty("MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M") orelse return HINT4L_UNPACK_MIN_M;
    return std.fmt.parseInt(u32, s, 10) catch HINT4L_UNPACK_MIN_M;
}

pub fn configuredH4lInlineS1MaxM() u32 {
    const s = envNonEmpty("MLX_SERVE_QWEN4_H4L_INLINE_S1_MAX_M") orelse return HINT4L_INLINE_S1_MAX_M;
    return @min(std.fmt.parseInt(u32, s, 10) catch HINT4L_INLINE_S1_MAX_M, HINT4L_INLINE_S1_MAX_M);
}

pub fn configuredH4lInlineS2MaxM() u32 {
    const s = envNonEmpty("MLX_SERVE_QWEN4_H4L_INLINE_S2_MAX_M") orelse return HINT4L_INLINE_S2_MAX_M;
    return @min(std.fmt.parseInt(u32, s, 10) catch HINT4L_INLINE_S2_MAX_M, HINT4L_INLINE_S2_MAX_M);
}

pub fn parseQ2RerankKEnv(text: []const u8) GroupOptionError!bool {
    if (std.mem.eql(u8, text, "16")) return false;
    if (std.mem.eql(u8, text, "32")) return true;
    return error.InvalidGroupOption;
}

pub fn configuredQ2RerankK32() bool {
    const s = envNonEmpty("MLX_SERVE_QWEN4_Q2_RERANK_K") orelse return Q2_RERANK_K_DEFAULT == Q2_RERANK_K_MAX;
    return parseQ2RerankKEnv(s) catch (Q2_RERANK_K_DEFAULT == Q2_RERANK_K_MAX);
}

pub fn minLanesForBucketIndex(idx: usize) u32 {
    const Pgd = group_drafts.PluginGroupDepths;
    return Pgd.minLanesForBucket(Pgd.BUCKETS[idx]);
}

pub const GroupExperts = enum {
    unified,
    regdirect,

    pub const DEFAULT_SERVED: GroupExperts = if (MoeServingPolicy.HINT4V2_REGDIRECT_SERVED) .regdirect else .unified;

    pub fn parseName(text: []const u8) ?GroupExperts {
        return std.meta.stringToEnum(GroupExperts, text);
    }
};

pub const GroupOptions = struct {
    rows: u32,
    draft_rows: u32,
    draft_requests: u32,
    hc: bool,
    dense: GroupDense,
    gdn_quant: bool,
    experts: GroupExperts,
    q2_head: bool,
    auto_w: bool = GROUP_AUTO_W_DEFAULT,
    ragged_pad: bool = GROUP_RAGGED_PAD_DEFAULT,
    max_copy_w: i32 = GROUP_MAX_COPY_W_DEFAULT,
    /// Per-bucket explicit overrides (`0` = pack-family default via `PluginGroupDepths.rawDefaultWidth`).
    bucket_widths: [group_drafts.PluginGroupDepths.NUM_BUCKETS]u32 = @splat(GROUP_WIDTH_DEFAULT),
    h4l_unpack_min_m: u32 = HINT4L_UNPACK_MIN_M,
    h4l_inline_s1_max_m: u32 = HINT4L_INLINE_S1_MAX_M,
    h4l_inline_s2_max_m: u32 = HINT4L_INLINE_S2_MAX_M,
    q2_rerank_k32: bool = Q2_RERANK_K_DEFAULT == Q2_RERANK_K_MAX,
};

fn envNonEmpty(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return if (trimmed.len == 0) null else trimmed;
}

/// Formats any non-empty `MLX_SERVE_QWEN4_*` group/tuning env test overrides into `buf` so the
/// host log and startup line always report active env overrides (returns empty slice when none are set).
pub fn formatGroupEnvOverrides(buf: []u8) []const u8 {
    const vars = [_][*:0]const u8{
        "MLX_SERVE_QWEN4_GROUP_ROWS",
        "MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS",
        "MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS",
        "MLX_SERVE_QWEN4_GROUP_DENSE",
        "MLX_SERVE_QWEN4_GROUP_HC",
        "MLX_SERVE_QWEN4_GROUP_EXPERTS",
        "MLX_SERVE_QWEN4_GROUP_Q2_HEAD",
        "MLX_SERVE_QWEN4_GROUP_GDN_QUANT",
        "MLX_SERVE_QWEN4_GROUP_W2",
        "MLX_SERVE_QWEN4_GROUP_W4",
        "MLX_SERVE_QWEN4_GROUP_W8",
        "MLX_SERVE_QWEN4_GROUP_W16",
        "MLX_SERVE_QWEN4_GROUP_W32",
        "MLX_SERVE_QWEN4_GROUP_W64",
        "MLX_SERVE_QWEN4_GROUP_W128",
        "MLX_SERVE_QWEN4_GROUP_W256",
        "MLX_SERVE_QWEN4_GROUP_AUTO_W",
        "MLX_SERVE_QWEN4_GROUP_RAGGED_PAD",
        "MLX_SERVE_QWEN4_GROUP_MAX_COPY_W",
        "MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M",
        "MLX_SERVE_QWEN4_H4L_INLINE_S1_MAX_M",
        "MLX_SERVE_QWEN4_H4L_INLINE_S2_MAX_M",
        "MLX_SERVE_QWEN4_Q2_RERANK_K",
    };
    var pos: usize = 0;
    var any = false;
    for (vars) |name_z| {
        const val = envNonEmpty(name_z) orelse continue;
        const name = std.mem.span(name_z);
        const sep: []const u8 = if (!any) " group_env=" else ",";
        const piece = std.fmt.bufPrint(buf[pos..], "{s}{s}={s}", .{ sep, name, val }) catch break;
        pos += piece.len;
        any = true;
    }
    return buf[0..pos];
}

pub const DRAFT_ROWS_GT_ROWS_OPTION_REFUSAL: []const u8 =
    "engine_options.group_draft_rows must be <= engine_options.group_rows";
pub const DRAFT_ROWS_GT_ENV_ROWS_REFUSAL: []const u8 =
    "engine_options.group_draft_rows must be <= MLX_SERVE_QWEN4_GROUP_ROWS";
pub const DRAFT_REQUESTS_GT_ROWS_OPTION_REFUSAL: []const u8 =
    "engine_options.group_draft_requests must be <= engine_options.group_rows";
pub const DRAFT_REQUESTS_GT_ENV_ROWS_REFUSAL: []const u8 =
    "engine_options.group_draft_requests must be <= MLX_SERVE_QWEN4_GROUP_ROWS";
pub const DRAFT_REQUESTS_GT_DRAFT_ROWS_OPTION_REFUSAL: []const u8 =
    "engine_options.group_draft_requests must be <= engine_options.group_draft_rows";
pub const DRAFT_REQUESTS_GT_ENV_DRAFT_ROWS_REFUSAL: []const u8 =
    "engine_options.group_draft_requests must be <= MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS";
pub const GDN_QUANT_REQUIRES_DENSE_OPTION_REFUSAL: []const u8 =
    "engine_options.group_gdn_quant=true requires engine_options.group_dense=int8";
pub const GDN_QUANT_OPTION_REQUIRES_ENV_DENSE_REFUSAL: []const u8 =
    "engine_options.group_gdn_quant=true requires MLX_SERVE_QWEN4_GROUP_DENSE=2";
pub const GROUP_AUTO_W_ENV_REFUSAL: []const u8 =
    "MLX_SERVE_QWEN4_GROUP_AUTO_W must be 0, 1, false, or true";
pub const GROUP_RAGGED_PAD_ENV_REFUSAL: []const u8 =
    "MLX_SERVE_QWEN4_GROUP_RAGGED_PAD must be 0, 1, false, or true";
pub const Q2_RERANK_K_OPTION_REFUSAL: []const u8 =
    "engine_options.q2_rerank_k must be 16 or 32";
pub const Q2_RERANK_K_ENV_REFUSAL: []const u8 =
    "MLX_SERVE_QWEN4_Q2_RERANK_K must be 16 or 32";
pub const H4L_UNPACK_MIN_M_OPTION_REFUSAL: []const u8 =
    "engine_options.h4l_unpack_min_m must be an integer >= 1";
pub const H4L_INLINE_S1_MAX_M_OPTION_REFUSAL: []const u8 =
    std.fmt.comptimePrint("engine_options.h4l_inline_s1_max_m must be an integer from 0 to {d}", .{HINT4L_INLINE_S1_MAX_M});
pub const H4L_INLINE_S2_MAX_M_OPTION_REFUSAL: []const u8 =
    std.fmt.comptimePrint("engine_options.h4l_inline_s2_max_m must be an integer from 0 to {d}", .{HINT4L_INLINE_S2_MAX_M});
pub const GROUP_MAX_COPY_W_OPTION_REFUSAL: []const u8 =
    std.fmt.comptimePrint("engine_options.group_max_copy_w must be an integer from {d} to {d}", .{ GROUP_MAX_COPY_W_DEFAULT, GROUP_MAX_COPY_W_MAX });

fn bucketRefusalTable(comptime suffix: []const u8) [group_drafts.PluginGroupDepths.NUM_BUCKETS][]const u8 {
    comptime var out: [group_drafts.PluginGroupDepths.NUM_BUCKETS][]const u8 = undefined;
    inline for (group_drafts.PluginGroupDepths.BUCKETS, 0..) |b, i| {
        out[i] = std.fmt.comptimePrint("engine_options.group_w{d}{s}", .{ b, suffix });
    }
    return out;
}

pub const GROUP_W_RANGE_REFUSALS = bucketRefusalTable(
    std.fmt.comptimePrint(" must be an integer from 0 to {d}", .{BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS}),
);
pub const GROUP_W_WITH_AUTO_W_OPTION_REFUSALS = bucketRefusalTable(" cannot be set with engine_options.group_auto_w=true");
pub const GROUP_W_WITH_AUTO_W_ENV_REFUSALS = bucketRefusalTable(" cannot be set with MLX_SERVE_QWEN4_GROUP_AUTO_W=1");
pub const GROUP_W_UNUSED_OPTION_REFUSALS = bucketRefusalTable(" is unused for engine_options.group_draft_requests");
pub const GROUP_W_UNUSED_ENV_REFUSALS = bucketRefusalTable(" is unused for MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS");
pub const GROUP_W_CAP_OPTION_REFUSALS = bucketRefusalTable(" exceeds per-request row cap for engine_options.group_draft_rows");
pub const GROUP_W_CAP_ENV_REFUSALS = bucketRefusalTable(" exceeds per-request row cap for MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS");

fn parseEnvBoolChecked(text: []const u8) GroupOptionError!bool {
    if (std.mem.eql(u8, text, "1") or std.ascii.eqlIgnoreCase(text, "true")) return true;
    if (std.mem.eql(u8, text, "0") or std.ascii.eqlIgnoreCase(text, "false")) return false;
    return error.InvalidGroupOption;
}

/// Single-owner fail-closed resolver for all group concurrency, width-planning, HINT4L MoE, and
/// Q2 rerank options at model open.
/// Precedence: schema/route default < recipe `serve.engine_options` < CLI `--engine-options`
/// < non-empty `MLX_SERVE_QWEN4_*` env test overrides (read once at open).
/// Refusals name the exact `engine_options.<key>` when the offending value came from recipe/CLI,
/// or the exact `MLX_SERVE_QWEN4_*` variable when it came from the environment.
pub fn resolveGroupOptions(
    active_route: route.ActiveRoute,
    engine_opts: route.GroupEngineOptions,
    why_out: ?*[]const u8,
) GroupOptionError!GroupOptions {
    const rows_from_env = envNonEmpty("MLX_SERVE_QWEN4_GROUP_ROWS") != null;
    const rows = if (rows_from_env)
        BatchGroupPolicy.configuredGroupRowsChecked(active_route) catch |err| {
            if (why_out) |w| w.* = BatchGroupPolicy.GROUP_ROWS_REFUSAL;
            return err;
        }
    else if (engine_opts.rows) |r| blk_r: {
        if (r < BatchGroupPolicy.A1_MAX_GROUP_ROWS or r > BatchGroupPolicy.SERVED_STEP_ROWS) {
            if (why_out) |w| w.* = "engine_options.group_rows must be an integer from 16 to 128";
            return error.InvalidGroupOption;
        }
        break :blk_r if (active_route == .hint8) r else BatchGroupPolicy.A1_MAX_GROUP_ROWS;
    } else BatchGroupPolicy.defaultGroupRows(active_route);

    const draft_rows_from_env = envNonEmpty("MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS") != null;
    const draft_rows = if (draft_rows_from_env)
        BatchGroupPolicy.configuredDraftGroupRows(rows)
    else if (engine_opts.draft_rows) |dr| blk_dr: {
        if (dr < BatchGroupPolicy.A1_MAX_GROUP_ROWS or dr > BatchGroupPolicy.SERVED_STEP_ROWS) {
            if (why_out) |w| w.* = "engine_options.group_draft_rows must be an integer from 16 to 128";
            return error.InvalidGroupOption;
        }
        if (active_route == .hint8 and dr > rows) {
            if (why_out) |w| w.* = if (rows_from_env) DRAFT_ROWS_GT_ENV_ROWS_REFUSAL else DRAFT_ROWS_GT_ROWS_OPTION_REFUSAL;
            return error.InvalidGroupOption;
        }
        break :blk_dr if (active_route == .hint8) dr else BatchGroupPolicy.A1_MAX_GROUP_ROWS;
    } else @min(BatchGroupPolicy.DRAFT_GROUP_MAX_ROWS, rows);

    const draft_reqs_from_env = envNonEmpty("MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS") != null;
    const draft_requests = if (draft_reqs_from_env) blk_req_env: {
        const cap = @min(draft_rows, BatchGroupPolicy.MAX_STEP_REQUESTS);
        const raw = envNonEmpty("MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS").?;
        const parsed = std.fmt.parseInt(u32, raw, 10) catch BatchGroupPolicy.GROUP_DRAFT_MAX_REQUESTS;
        break :blk_req_env std.math.clamp(parsed, 1, cap);
    } else if (engine_opts.draft_requests) |req| blk_req_opt: {
        if (req < 1 or req > BatchGroupPolicy.MAX_STEP_REQUESTS) {
            if (why_out) |w| w.* = "engine_options.group_draft_requests must be an integer from 1 to 256";
            return error.InvalidGroupOption;
        }
        if (active_route == .hint8 and req > rows) {
            if (why_out) |w| w.* = if (rows_from_env) DRAFT_REQUESTS_GT_ENV_ROWS_REFUSAL else DRAFT_REQUESTS_GT_ROWS_OPTION_REFUSAL;
            return error.InvalidGroupOption;
        }
        if (active_route == .hint8 and req > draft_rows) {
            if (why_out) |w| w.* = if (draft_rows_from_env) DRAFT_REQUESTS_GT_ENV_DRAFT_ROWS_REFUSAL else DRAFT_REQUESTS_GT_DRAFT_ROWS_OPTION_REFUSAL;
            return error.InvalidGroupOption;
        }
        break :blk_req_opt if (active_route == .hint8) req else 1;
    } else if (active_route == .hint8)
        @min(BatchGroupPolicy.GROUP_DRAFT_MAX_REQUESTS, draft_rows)
    else
        1;

    const hc = if (envNonEmpty("MLX_SERVE_QWEN4_GROUP_HC") != null)
        GroupHcPolicy.configuredChecked(active_route) catch |err| {
            if (why_out) |w| w.* = GroupHcPolicy.REFUSAL;
            return err;
        }
    else if (engine_opts.hc) |h|
        active_route == .hint8 and h
    else
        active_route == .hint8 and GroupHcPolicy.DEFAULT_SERVED;

    const dense_from_env = envNonEmpty("MLX_SERVE_QWEN4_GROUP_DENSE") != null;
    const dense_raw = if (dense_from_env)
        GroupDense.configuredChecked() catch |err| {
            if (why_out) |w| w.* = GroupDense.REFUSAL;
            return err;
        }
    else
        engine_opts.dense orelse GroupDense.DEFAULT_SERVED;

    const gdn_quant_from_env = envNonEmpty("MLX_SERVE_QWEN4_GROUP_GDN_QUANT") != null;
    const gdn_quant_raw = if (gdn_quant_from_env)
        GroupGdnQuantPolicy.configuredChecked() catch |err| {
            if (why_out) |w| w.* = GroupGdnQuantPolicy.REFUSAL;
            return err;
        }
    else
        engine_opts.gdn_quant orelse GroupGdnQuantPolicy.DEFAULT_SERVED;

    if (active_route == .hint8 and gdn_quant_raw and dense_raw != .int8) {
        if (why_out) |w| w.* = if (gdn_quant_from_env)
            GroupGdnQuantPolicy.REQUIRES_DENSE_I8_REFUSAL
        else if (dense_from_env)
            GDN_QUANT_OPTION_REQUIRES_ENV_DENSE_REFUSAL
        else
            GDN_QUANT_REQUIRES_DENSE_OPTION_REFUSAL;
        return error.InvalidGroupOption;
    }

    const experts_raw: GroupExperts = if (envNonEmpty("MLX_SERVE_QWEN4_GROUP_EXPERTS") != null) blk_exp: {
        const reg = MoeServingPolicy.configuredGroupExpertsChecked() catch |err| {
            if (why_out) |w| w.* = MoeServingPolicy.GROUP_EXPERTS_REFUSAL;
            return err;
        };
        break :blk_exp if (reg) .regdirect else .unified;
    } else engine_opts.experts orelse GroupExperts.DEFAULT_SERVED;

    const q2_raw = if (envNonEmpty("MLX_SERVE_QWEN4_GROUP_Q2_HEAD") != null)
        Q2LmHeadPolicy.configuredGroupQ2HeadChecked() catch |err| {
            if (why_out) |w| w.* = Q2LmHeadPolicy.GROUP_Q2_HEAD_REFUSAL;
            return err;
        }
    else
        engine_opts.q2_head orelse Q2LmHeadPolicy.GROUP_Q2_HEAD_SERVED;

    const auto_w_env = envNonEmpty("MLX_SERVE_QWEN4_GROUP_AUTO_W");
    const auto_w_raw = if (auto_w_env) |s|
        parseEnvBoolChecked(s) catch |err| {
            if (why_out) |w| w.* = GROUP_AUTO_W_ENV_REFUSAL;
            return err;
        }
    else
        engine_opts.auto_w orelse GROUP_AUTO_W_DEFAULT;
    const auto_w = active_route == .hint8 and auto_w_raw;

    const ragged_pad_env = envNonEmpty("MLX_SERVE_QWEN4_GROUP_RAGGED_PAD");
    const ragged_pad_raw = if (ragged_pad_env) |s|
        parseEnvBoolChecked(s) catch |err| {
            if (why_out) |w| w.* = GROUP_RAGGED_PAD_ENV_REFUSAL;
            return err;
        }
    else
        engine_opts.ragged_pad orelse GROUP_RAGGED_PAD_DEFAULT;
    const ragged_pad = if (active_route == .hint8) ragged_pad_raw else GROUP_RAGGED_PAD_DEFAULT;

    const max_copy_w_raw: i32 = if (envNonEmpty("MLX_SERVE_QWEN4_GROUP_MAX_COPY_W")) |s| blk_mcw: {
        const parsed = std.fmt.parseInt(i32, s, 10) catch GROUP_MAX_COPY_W_DEFAULT;
        break :blk_mcw if (parsed == 0)
            0
        else if (parsed > 0)
            @min(parsed, GROUP_MAX_COPY_W_MAX)
        else
            GROUP_MAX_COPY_W_DEFAULT;
    } else if (engine_opts.max_copy_w) |mcw| blk_mcw_opt: {
        if (mcw < GROUP_MAX_COPY_W_MIN or mcw > GROUP_MAX_COPY_W_MAX) {
            if (why_out) |w| w.* = GROUP_MAX_COPY_W_OPTION_REFUSAL;
            return error.InvalidGroupOption;
        }
        break :blk_mcw_opt mcw;
    } else GROUP_MAX_COPY_W_DEFAULT;
    const max_copy_w = if (active_route == .hint8) max_copy_w_raw else GROUP_MAX_COPY_W_DEFAULT;

    const Pgd = group_drafts.PluginGroupDepths;
    var bucket_widths: [Pgd.NUM_BUCKETS]u32 = @splat(GROUP_WIDTH_DEFAULT);
    for (Pgd.BUCKETS, GROUP_WIDTH_ENV_NAMES, 0..) |bucket, env_name, i| {
        if (envNonEmpty(env_name)) |raw| {
            // Env test overrides keep clamping to `1..GROUP_DRAFT_MAX_ROWS`.
            if (std.fmt.parseInt(u32, raw, 10)) |parsed| {
                bucket_widths[i] = if (active_route == .hint8)
                    std.math.clamp(parsed, 1, BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS)
                else
                    GROUP_WIDTH_DEFAULT;
            } else |_| {
                bucket_widths[i] = GROUP_WIDTH_DEFAULT;
            }
        } else if (engine_opts.bucket_widths[i]) |w| {
            if (w > BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS) {
                if (why_out) |why| why.* = GROUP_W_RANGE_REFUSALS[i];
                return error.InvalidGroupOption;
            }
            if (active_route == .hint8 and w > 0) {
                if (auto_w) {
                    if (why_out) |why| why.* = if (auto_w_env != null)
                        GROUP_W_WITH_AUTO_W_ENV_REFUSALS[i]
                    else
                        GROUP_W_WITH_AUTO_W_OPTION_REFUSALS[i];
                    return error.InvalidGroupOption;
                }
                if (Pgd.minLanesForBucket(bucket) > draft_requests) {
                    if (why_out) |why| why.* = if (draft_reqs_from_env)
                        GROUP_W_UNUSED_ENV_REFUSALS[i]
                    else
                        GROUP_W_UNUSED_OPTION_REFUSALS[i];
                    return error.InvalidGroupOption;
                }
                const eff_lanes = @min(bucket, draft_requests);
                if (Pgd.clampToGroupRows(eff_lanes, w, draft_rows) < w) {
                    if (why_out) |why| why.* = if (draft_rows_from_env)
                        GROUP_W_CAP_ENV_REFUSALS[i]
                    else
                        GROUP_W_CAP_OPTION_REFUSALS[i];
                    return error.InvalidGroupOption;
                }
                bucket_widths[i] = w;
            }
        }
    }

    const h4l_unpack_min_m_raw: u32 = if (envNonEmpty("MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M") != null)
        configuredH4lUnpackMinM()
    else if (engine_opts.h4l_unpack_min_m) |v| blk_u: {
        if (v < 1) {
            if (why_out) |w| w.* = H4L_UNPACK_MIN_M_OPTION_REFUSAL;
            return error.InvalidGroupOption;
        }
        break :blk_u v;
    } else HINT4L_UNPACK_MIN_M;

    const h4l_inline_s1_max_m_raw: u32 = if (envNonEmpty("MLX_SERVE_QWEN4_H4L_INLINE_S1_MAX_M") != null)
        configuredH4lInlineS1MaxM()
    else if (engine_opts.h4l_inline_s1_max_m) |v| blk_s1: {
        if (v > HINT4L_INLINE_S1_MAX_M) {
            if (why_out) |w| w.* = H4L_INLINE_S1_MAX_M_OPTION_REFUSAL;
            return error.InvalidGroupOption;
        }
        break :blk_s1 v;
    } else HINT4L_INLINE_S1_MAX_M;

    const h4l_inline_s2_max_m_raw: u32 = if (envNonEmpty("MLX_SERVE_QWEN4_H4L_INLINE_S2_MAX_M") != null)
        configuredH4lInlineS2MaxM()
    else if (engine_opts.h4l_inline_s2_max_m) |v| blk_s2: {
        if (v > HINT4L_INLINE_S2_MAX_M) {
            if (why_out) |w| w.* = H4L_INLINE_S2_MAX_M_OPTION_REFUSAL;
            return error.InvalidGroupOption;
        }
        break :blk_s2 v;
    } else HINT4L_INLINE_S2_MAX_M;

    const q2_rerank_k32_raw: bool = if (envNonEmpty("MLX_SERVE_QWEN4_Q2_RERANK_K")) |s| blk_q2k_env: {
        break :blk_q2k_env parseQ2RerankKEnv(s) catch {
            if (why_out) |w| w.* = Q2_RERANK_K_ENV_REFUSAL;
            return error.InvalidGroupOption;
        };
    } else if (engine_opts.q2_rerank_k) |k_val| blk_q2k_opt: {
        if (k_val == Q2_RERANK_K_MIN) break :blk_q2k_opt false;
        if (k_val == Q2_RERANK_K_MAX) break :blk_q2k_opt true;
        if (why_out) |w| w.* = Q2_RERANK_K_OPTION_REFUSAL;
        return error.InvalidGroupOption;
    } else Q2_RERANK_K_DEFAULT == Q2_RERANK_K_MAX;

    return .{
        .rows = rows,
        .draft_rows = draft_rows,
        .draft_requests = draft_requests,
        .hc = hc,
        .dense = if (active_route == .hint8) dense_raw else .pieces,
        .gdn_quant = active_route == .hint8 and gdn_quant_raw,
        .experts = if (active_route == .hint8) experts_raw else .unified,
        .q2_head = active_route == .hint8 and q2_raw,
        .auto_w = auto_w,
        .ragged_pad = ragged_pad,
        .max_copy_w = max_copy_w,
        .bucket_widths = bucket_widths,
        .h4l_unpack_min_m = if (active_route == .hint8) h4l_unpack_min_m_raw else HINT4L_UNPACK_MIN_M,
        .h4l_inline_s1_max_m = if (active_route == .hint8) h4l_inline_s1_max_m_raw else HINT4L_INLINE_S1_MAX_M,
        .h4l_inline_s2_max_m = if (active_route == .hint8) h4l_inline_s2_max_m_raw else HINT4L_INLINE_S2_MAX_M,
        .q2_rerank_k32 = if (active_route == .hint8) q2_rerank_k32_raw else (Q2_RERANK_K_DEFAULT == Q2_RERANK_K_MAX),
    };
}

/// Single-owner maximum active step rows in one GPU batched dispatch group (`conc-full`).
/// Counted in total step rows (`sum_i (1 + d_i)`), shared by Track A (plain batched decode)
/// and Track B (batched speculative verify). Drives micro-batch splitting, `O(G)` scratch
/// arena sizing, and load-time FC prewarm (`rt_jit == 0`, `late_fc == 0`).
pub const BatchGroupPolicy = struct {
    /// Most rows of one launch of the kernels that a step shares between its rows, and the default for a step. `1..16`
    /// rows stay 0-ULP bit-identical to solo `M = 1` across every served pack (HINT8, HINT4L, HINT2..6v2, oQ4e).
    pub const A1_MAX_GROUP_ROWS: u32 = 16;
    /// Default plain-step row ceiling on `.hint8` (`32` rows, unlocking single-launch wide HC >= 17 and RegDirect >= 24).
    /// `oQ4e` stays at `A1_MAX_GROUP_ROWS` (`16`), and `max_concurrent <= 16` still plans `<= 16` rows via `stepRows`.
    pub const DEFAULT_HINT8_GROUP_ROWS: u32 = 2 * A1_MAX_GROUP_ROWS;
    /// The most rows that the kernels of a step take today: up to eight balanced launches in the same wave (`launchRows`),
    /// or single-launch wide kernels (`GroupHcPolicy`, `GROUP_DENSE`, RegDirect MoE, `GROUP_Q2_HEAD`, all capped at `<= 128`).
    pub const SERVED_STEP_ROWS: u32 = 8 * A1_MAX_GROUP_ROWS;
    /// Default row ceiling for steps WITH drafts: keeps 5..8 requests at `<= 16` rows (1 MoE pass, `c1184b30`
    /// widths) and disables drafts at 9+ requests even when plain steps run up to `SERVED_STEP_ROWS = 128`.
    pub const DRAFT_GROUP_MAX_ROWS: u32 = A1_MAX_GROUP_ROWS;
    /// The most rows that the host memory of a step is made for: the next token and the drafts of each request.
    pub const MAX_STEP_ROWS: u32 = 512;
    /// The most requests of a step. The request tables of turbonax have no more places (`request_table.MAX_REQUESTS`).
    pub const MAX_STEP_REQUESTS: u32 = 256;

    pub const GROUP_ROWS_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_GROUP_ROWS must be an integer from 16 to 128";

    pub fn defaultGroupRows(active_route: route.ActiveRoute) u32 {
        return if (active_route == .hint8) DEFAULT_HINT8_GROUP_ROWS else A1_MAX_GROUP_ROWS;
    }

    /// Fail-closed parser for `MLX_SERVE_QWEN4_GROUP_ROWS`: unset or empty uses `defaultGroupRows(active_route)`;
    /// valid integers `16..128` select the ceiling on `.hint8` (`.oq4e` stays `16`); any other value fails closed.
    pub fn configuredGroupRowsChecked(active_route: route.ActiveRoute) GroupOptionError!u32 {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_GROUP_ROWS") orelse return defaultGroupRows(active_route);
        return parseGroupRows(active_route, std.mem.span(raw));
    }

    pub fn parseGroupRows(active_route: route.ActiveRoute, text: []const u8) GroupOptionError!u32 {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0) return defaultGroupRows(active_route);
        const n = std.fmt.parseInt(u32, trimmed, 10) catch return error.InvalidGroupOption;
        if (n < A1_MAX_GROUP_ROWS or n > SERVED_STEP_ROWS) return error.InvalidGroupOption;
        return if (active_route == .hint8) n else A1_MAX_GROUP_ROWS;
    }

    /// The most rows of a step WITH drafts, owned here alongside `configuredGroupRowsChecked`. Defaults to
    /// `DRAFT_GROUP_MAX_ROWS = 16` (5..8 requests stay at `<= 16` rows, 9+ decode plain).
    /// `MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS` is a test-only override up to `plain_group_rows` for
    /// wide-kernel cells (`served_capture` only captures plain 17..32 steps by default).
    pub fn configuredDraftGroupRows(plain_group_rows: u32) u32 {
        const cap = @max(A1_MAX_GROUP_ROWS, plain_group_rows);
        const raw = std.c.getenv("MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS") orelse return @min(DRAFT_GROUP_MAX_ROWS, cap);
        return draftGroupRowsFrom(cap, std.mem.span(raw));
    }

    fn draftGroupRowsFrom(plain_group_rows: u32, text: []const u8) u32 {
        const cap = @max(A1_MAX_GROUP_ROWS, plain_group_rows);
        const n = std.fmt.parseInt(u32, std.mem.trim(u8, text, " \t\r\n"), 10) catch return @min(DRAFT_GROUP_MAX_ROWS, cap);
        return std.math.clamp(n, A1_MAX_GROUP_ROWS, cap);
    }

    /// The most requests of a step in which each has one row.
    pub fn maxGroupRows(group_rows: u32, max_concurrent: u32) u32 {
        return @min(@max(max_concurrent, 1), group_rows, MAX_STEP_REQUESTS);
    }

    /// Rows of each balanced launch of a step of `rows` rows (the last takes the remainder). For `rows > 16`,
    /// every launch takes `8..16` rows so BF16 LM-head (`{1, 4..16}`), unified HC, and unified MoE stay in range.
    pub fn launchRows(rows: u32) u32 {
        if (rows <= A1_MAX_GROUP_ROWS) return rows;
        const launches = (rows + A1_MAX_GROUP_ROWS - 1) / A1_MAX_GROUP_ROWS;
        return (rows + launches - 1) / launches;
    }

    /// The largest number of requests that may draft while they decode together. With more, a step has one row for
    /// each request, and nothing keeps draft state for them. Only a server test may change it. The limit comes before
    /// the measured choice of the draft length, because each try of drafts that lose costs time.
    pub const GROUP_DRAFT_MAX_REQUESTS: u32 = 2;

    /// The most rows of a request in a group that drafts. More did not pay by the numbers of one request, and each try
    /// of a longer draft costs more when few drafts are accepted.
    pub const GROUP_DRAFT_MAX_ROWS: u32 = 4;

    /// The rows that a request may have in a step for `requests` requests: the next token and its drafts. 1 = no drafts.
    /// `max_requests` is `GROUP_DRAFT_MAX_REQUESTS`, or more in a test. More than `group_rows / 2` requests need several
    /// steps.
    pub fn draftRows(group_rows: u32, requests: u32, max_requests: u32) u32 {
        if (requests == 0 or requests > max_requests) return 1;
        return std.math.clamp(group_rows / requests, 2, GROUP_DRAFT_MAX_ROWS);
    }

    /// Single-owner maximum rows of a step WITH drafts (check or draft). Bounded by `draft_group_rows`,
    /// never by the wider plain `group_rows`. Returns 0 when fewer than 2 requests may draft.
    pub fn draftStepRows(draft_group_rows: u32, max_concurrent: u32, draft_requests: u32) u32 {
        const drafting = @min(max_concurrent, draft_requests);
        if (drafting < 2) return 0;
        const with_drafts = @min(drafting *| GROUP_DRAFT_MAX_ROWS, draft_group_rows);
        return @max(maxGroupRows(draft_group_rows, max_concurrent), with_drafts);
    }

    /// The most rows of a step for several requests: plain steps up to `group_rows`, or drafting steps
    /// up to `draft_group_rows`. Dispatch, scratch and load-time prewarm all ask here.
    pub fn stepRows(group_rows: u32, draft_group_rows: u32, max_concurrent: u32, draft_requests: u32) u32 {
        return @max(maxGroupRows(group_rows, max_concurrent), draftStepRows(draft_group_rows, max_concurrent, draft_requests));
    }

    pub fn groupCount(total_rows: u32, group_cap: u32) u32 {
        if (total_rows == 0) return 0;
        const cap = @max(group_cap, 1);
        return (total_rows + cap - 1) / cap;
    }

    pub const Range = struct { start: u32, end: u32 };

    /// Balanced slice `[start, end)` for group `group_idx` of `groupCount(total_rows, group_cap)`.
    /// Keeps group widths within 1 row (e.g. 17 @ cap 16 -> 9 + 8, avoiding a 16 + 1 straggler).
    pub fn groupRange(total_rows: u32, group_cap: u32, group_idx: u32) Range {
        const g_cnt = groupCount(total_rows, group_cap);
        std.debug.assert(group_idx < g_cnt);
        const base = total_rows / g_cnt;
        const rem = total_rows % g_cnt;
        const start = group_idx * base + @min(group_idx, rem);
        const len = base + @as(u32, if (group_idx < rem) 1 else 0);
        return .{ .start = start, .end = start + len };
    }
};

/// Hyper connections of a step for several requests: all rows in one launch of each of four kernels (norm and
/// quantize, down, SiLU and quantize, up and mix), instead of launches of 8 rows. The values differ from those of one
/// request alone, so only a step for several requests may take them. Dispatch, scratch and the kernels made at load
/// all ask here.
pub const GroupHcPolicy = struct {
    /// Up to 16 rows today's kernels take two launches each.
    pub const MIN_ROWS: u32 = BatchGroupPolicy.A1_MAX_GROUP_ROWS + 1;
    pub const MAX_ROWS: u32 = BatchGroupPolicy.SERVED_STEP_ROWS;
    /// Default on for `.hint8` groups of `17..64` rows (`N = 1..16` untouched, `oQ4e` always off).
    pub const DEFAULT_SERVED: bool = true;
    pub const REFUSAL: []const u8 = "MLX_SERVE_QWEN4_GROUP_HC must be 0 or 1";

    /// Fail-closed parser for `MLX_SERVE_QWEN4_GROUP_HC`: unset or empty uses `DEFAULT_SERVED` on `.hint8`
    /// (`false` on `.oq4e`), `"0"` disables, `"1"` enables on `.hint8`; any other value fails closed.
    pub fn configuredChecked(active_route: route.ActiveRoute) GroupOptionError!bool {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_GROUP_HC") orelse return active_route == .hint8 and DEFAULT_SERVED;
        return parse(active_route, std.mem.span(raw));
    }

    pub fn parse(active_route: route.ActiveRoute, text: []const u8) GroupOptionError!bool {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0) return active_route == .hint8 and DEFAULT_SERVED;
        if (std.mem.eql(u8, trimmed, "0")) return false;
        if (std.mem.eql(u8, trimmed, "1")) return active_route == .hint8;
        return error.InvalidGroupOption;
    }

    pub fn takes(on: bool, rows: u32) bool {
        return on and rows >= MIN_ROWS and rows <= MAX_ROWS;
    }
};

test "step_kernels: one launch for all rows of the hyper connections only from 17 to 128 rows, default on for hint8 and fail-closed on invalid env" {
    try std.testing.expect(GroupHcPolicy.DEFAULT_SERVED);
    try std.testing.expect(!(try GroupHcPolicy.parse(.hint8, "0")));
    try std.testing.expect(!(try GroupHcPolicy.parse(.hint8, " 0\n")));
    try std.testing.expect(try GroupHcPolicy.parse(.hint8, "1"));
    try std.testing.expect(try GroupHcPolicy.parse(.hint8, ""));
    try std.testing.expect(try GroupHcPolicy.parse(.hint8, "  \n"));
    try std.testing.expect(!(try GroupHcPolicy.parse(.oq4e, "")));
    try std.testing.expect(!(try GroupHcPolicy.parse(.oq4e, "1")));
    for ([_][]const u8{ "no", "off", "false", "true", "yes", "2", "-1" }) |bad| {
        try std.testing.expectError(error.InvalidGroupOption, GroupHcPolicy.parse(.hint8, bad));
        try std.testing.expectError(error.InvalidGroupOption, GroupHcPolicy.parse(.oq4e, bad));
    }
    // Solo decode (B=1) and <= 16 rows never take group HC even when enabled by default.
    try std.testing.expect(!GroupHcPolicy.takes(GroupHcPolicy.DEFAULT_SERVED, 1));
    try std.testing.expect(!GroupHcPolicy.takes(GroupHcPolicy.DEFAULT_SERVED, 16));
    try std.testing.expect(GroupHcPolicy.takes(GroupHcPolicy.DEFAULT_SERVED, 17));
    for (0..130) |n| {
        const rows: u32 = @intCast(n);
        try std.testing.expect(!GroupHcPolicy.takes(false, rows));
        try std.testing.expectEqual(rows >= 17 and rows <= 128, GroupHcPolicy.takes(true, rows));
    }
}


/// Single-owner MoE serving policy for Apple Silicon Metal routes (HINT4L, HINT8, oQ4e).
///
/// Measured on an 80-core GPU (another chip may want different limits):
///   - `.hint4l`: Form 2 unified MoE across all `1..16` rows (-5.1% real-weighted and fixes #84
///     0-ULP row invariance across all widths).
///   - `.hint8`: Form 2 unified MoE at `1..4` rows (`HINT8_UNIFIED_MAX_M = 4`, -1.8..-4.0%);
///     `5..16` rows route to `main`'s served HINT8 MoE path (`encodeHint8MoeDecodeS1` +
///     `encodeSwigluRot` + `encodeHint8MoeDecodeS2WsumShared` + `encodeGemv` shared).
///   - `.oq4e`: Form 1 unified MoE across all `1..16` rows (`M = 1` unified `DecodeS1/S2` -8.2%,
///     `M = 2..16` verbatim `nax_bf16.moe_decode` inside `encodeMoeUnifiedVerify`).
pub const MoeServingPolicy = struct {
    pub const HINT8_UNIFIED_MAX_M: u32 = 4;

    pub fn useUnifiedMoe(pack: turbonax_nax_int8.MoeUnifiedPack, rows: u32) bool {
        if (rows < 1 or rows > turbonax_nax_int8.moe_unified.VERIFY_DISPATCH_MAX_M) return false;
        return switch (pack) {
            .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .oq4e => true,
            .hint8 => rows <= HINT8_UNIFIED_MAX_M,
        };
    }

    /// Single-owner gate for folding exact 0-ULP Router Softmax + Top-8 directly into
    /// `MoeUnifiedDecodeS1Core` (`turbonax#250`: `encodeMoeUnifiedDecodeS1FusedRouter` at `M = 1`,
    /// `encodeMoeUnifiedVerify` with `.r_logits` at `M >= 2`). Untimed row counts keep the
    /// standalone router until measured:
    ///   - `.hint8`: `M in {1, 2, 4}` (`M = 3` keeps standalone router)
    ///   - `.hint4l` / `.hint4v2_s16d16`: `M = 1..8` (`M = 9..16` keep standalone router)
    ///   - `.oq4e`: `M = 1` ONLY (`M = 2..16` runs verbatim `nax_bf16.moe_decode` Form 1, which
    ///     has no inline router prologue and fails closed if `.r_logits != null`).
    pub fn useFusedRouterInS1(pack: turbonax_nax_int8.MoeUnifiedPack, rows: u32) bool {
        if (!useUnifiedMoe(pack, rows)) return false;
        return switch (pack) {
            .hint8 => rows == 1 or rows == 2 or rows == 4,
            .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => rows >= 1 and rows <= 8,
            .oq4e => rows == 1,
        };
    }

    /// Derives the maximum unified `M` width to prewarm for `pack` directly from `useUnifiedMoe`:
    ///   - `.hint8` -> `4` (drops 24 unused `M = 5..16` S1+S2 pipelines)
    ///   - `.hint4l` -> `16`
    ///   - `.oq4e` -> `1` (`M = 1` unified + 4 verbatim `nax_bf16.moe_decode` pipelines covering `M = 2..16`)
    pub fn maxUnifiedM(pack: turbonax_nax_int8.MoeUnifiedPack) u32 {
        var max_m: u32 = 0;
        var m: u32 = 1;
        while (m <= turbonax_nax_int8.moe_unified.VERIFY_DISPATCH_MAX_M) : (m += 1) {
            if (useUnifiedMoe(pack, m)) {
                max_m = if (pack == .oq4e) 1 else m;
            }
        }
        return max_m;
    }

    /// HINT4v2 RegDirect (turbonax#397) against `encodeMoeUnifiedVerify` in calls of up to 16 rows, on an M5 Ultra:
    /// 16 rows +38 %, 18 rows +10 %, 24 rows -1.6 %, 32 rows -18.4 % time. So it is no candidate below 24 rows.
    pub const HINT4V2_REGDIRECT_CANDIDATE_MIN_M: u32 = 24;
    /// Group HINT4v2 RegDirect row cap (`<= 64` uses 1-pass `ParFastInv`; `65..128` uses 2-pass `ParPass1` + `ParPass2Inv`).
    pub const HINT4V2_REGDIRECT_MAX_M: u32 = BatchGroupPolicy.SERVED_STEP_ROWS;
    /// Default on for `.hint8` batched decode groups of `24..128` rows on `.hint4v2_s16d16` (`N = 1..23` untouched).
    pub const HINT4V2_REGDIRECT_SERVED: bool = true;
    pub const GROUP_EXPERTS_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_GROUP_EXPERTS must be 0 or 1";

    pub fn isHint4v2RegdirectCandidate(pack: turbonax_nax_int8.MoeUnifiedPack, rows: u32) bool {
        return pack == .hint4v2_s16d16 and rows >= HINT4V2_REGDIRECT_CANDIDATE_MIN_M;
    }

    pub fn useServedHint4v2Regdirect(pack: turbonax_nax_int8.MoeUnifiedPack, rows: u32) bool {
        return HINT4V2_REGDIRECT_SERVED and isHint4v2RegdirectCandidate(pack, rows);
    }

    /// Fail-closed parser for `MLX_SERVE_QWEN4_GROUP_EXPERTS`: unset or empty uses `HINT4V2_REGDIRECT_SERVED`,
    /// `"0"` disables, `"1"` enables; any other value fails closed.
    pub fn configuredGroupExpertsChecked() GroupOptionError!bool {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_GROUP_EXPERTS") orelse return HINT4V2_REGDIRECT_SERVED;
        return parseGroupExperts(std.mem.span(raw));
    }

    pub fn parseGroupExperts(text: []const u8) GroupOptionError!bool {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0) return HINT4V2_REGDIRECT_SERVED;
        if (std.mem.eql(u8, trimmed, "0")) return false;
        if (std.mem.eql(u8, trimmed, "1")) return true;
        return error.InvalidGroupOption;
    }

    /// Single-owner gate for wide batched-decode HINT4v2 RegDirect experts (`is_decode_batch`,
    /// `MLX_SERVE_QWEN4_GROUP_EXPERTS`, `.hint4v2_s16d16`, and `24 <= rows <= 128`). Solo decode (`N = 1`),
    /// verify, prefill, non-HINT4v2 packs, and `< 24`-row groups keep their existing paths unchanged.
    pub fn useGroupHint4v2Regdirect(
        is_decode_batch: bool,
        pack: turbonax_nax_int8.MoeUnifiedPack,
        rows: u32,
        enabled: bool,
    ) bool {
        return enabled and is_decode_batch and isHint4v2RegdirectCandidate(pack, rows) and rows <= HINT4V2_REGDIRECT_MAX_M;
    }
};

test "step_kernels: RegDirect for HINT4v2 defaults on from 24..128 rows, stays off for B=1, and fails closed on invalid env" {
    const P = MoeServingPolicy;
    try std.testing.expect(P.HINT4V2_REGDIRECT_SERVED);
    for (std.enums.values(turbonax_nax_int8.MoeUnifiedPack)) |pack| {
        // Solo decode (B=1) never takes RegDirect even with default enabled.
        try std.testing.expect(!P.useGroupHint4v2Regdirect(true, pack, 1, P.HINT4V2_REGDIRECT_SERVED));
        try std.testing.expect(!P.useGroupHint4v2Regdirect(false, pack, 1, P.HINT4V2_REGDIRECT_SERVED));
        for ([_]u32{ 0, 1, 16, 18, 23, 24, 32, 64, 65, 96, 128, 129, 512 }) |rows| {
            try std.testing.expectEqual(pack == .hint4v2_s16d16 and rows >= 24, P.isHint4v2RegdirectCandidate(pack, rows));
            try std.testing.expectEqual(pack == .hint4v2_s16d16 and rows >= 24, P.useServedHint4v2Regdirect(pack, rows));
            try std.testing.expect(!P.useGroupHint4v2Regdirect(true, pack, rows, false));
            try std.testing.expect(!P.useGroupHint4v2Regdirect(false, pack, rows, true));
            const want_served = pack == .hint4v2_s16d16 and rows >= 24 and rows <= 128;
            try std.testing.expectEqual(want_served, P.useGroupHint4v2Regdirect(true, pack, rows, P.HINT4V2_REGDIRECT_SERVED));
        }
    }
    try std.testing.expect(!(try P.parseGroupExperts("0")));
    try std.testing.expect(!(try P.parseGroupExperts(" 0\n")));
    try std.testing.expect(try P.parseGroupExperts("1"));
    try std.testing.expect(try P.parseGroupExperts(" 1\n"));
    try std.testing.expect(try P.parseGroupExperts(""));
    try std.testing.expect(try P.parseGroupExperts(" \t\n"));
    for ([_][]const u8{ "false", "off", "no", "true", "yes", "2", "-1" }) |bad| {
        try std.testing.expectError(error.InvalidGroupOption, P.parseGroupExperts(bad));
    }
}

/// `line`: every drafted token follows the one before it. `tree`: the draft branches.
pub const Shape = enum { decode, line, tree };

pub const Experts = enum {
    hint8_unified,
    hint8_small_m,
    hint4l_unified,
    oq4e_unified,

    /// All served expert kernels (including HINT4L Form 2 unified across M=1..16) now keep
    /// 0-ULP bit equality with plain M=1 decode (closes #84).
    pub fn equalsDecode(_: Experts) bool {
        return true;
    }
};

pub const Ple = enum {
    dilated_conv,
    /// The same sum and rounding, with the rows of a node's own path.
    tree_conv,

    pub fn equalsDecode(_: Ple) bool {
        return true;
    }
};

/// Up to 2051 tokens.
pub const DenseAttention = enum {
    /// History and new tokens in one KV buffer. oQ4e runs its check steps in a line on it too.
    sdpa,
    /// The same sums per row, new tokens in their own KV buffer; a row sees only its own path.
    sdpa_tree,

    pub fn equalsDecode(_: DenseAttention) bool {
        return true;
    }
};

/// From 2052 tokens on.
pub const SparseAttention = enum {
    /// One row, history and new token in one KV buffer.
    decode_parts,
    /// Multiple rows in a line, history and new tokens in one KV buffer.
    decode_parts_batched,
    /// The same splits per row, new tokens in their own KV buffer.
    decode_parts_tree,

    /// Every sparse decode/verify variant targets 0-ULP equality with 1-row plain decode;
    /// bit equality is enforced by the GPU parity suites (`gpu-issue37-parity`, `gpu-step-row-invariance`).
    pub fn equalsDecode(_: SparseAttention) bool {
        return true;
    }
};

pub const Kernels = struct {
    experts: Experts,
    ple: Ple,
    dense: DenseAttention,
    /// Null: no kernel keeps the rule, so the step is refused and plain decode runs.
    sparse: ?SparseAttention,
};

/// The experts of a step of up to 16 rows, short prompts included. Null: the prefill kernels run.
/// Single-owner delegation to `MoeServingPolicy` so scratch sizing and dispatch never diverge.
pub fn experts(pack: Pack, rows: u32) ?Experts {
    if (rows == 0) return null;
    return switch (pack) {
        .hint8 => if (MoeServingPolicy.useUnifiedMoe(.hint8, rows))
            .hint8_unified
        else if (rows <= turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M)
            .hint8_small_m
        else
            null,
        .hint4l => if (MoeServingPolicy.useUnifiedMoe(.hint4l, rows))
            .hint4l_unified
        else
            null,
        .hint2v2_s4d8 => if (MoeServingPolicy.useUnifiedMoe(.hint2v2_g8m5, rows))
            .hint4l_unified
        else
            null,
        .hint3v2_s16d16 => if (MoeServingPolicy.useUnifiedMoe(.hint3v2_s16d16, rows))
            .hint4l_unified
        else
            null,
        .hint4v2_s16d16 => if (MoeServingPolicy.useUnifiedMoe(.hint4v2_s16d16, rows))
            .hint4l_unified
        else
            null,
        .hint5v2_s16d16 => if (MoeServingPolicy.useUnifiedMoe(.hint5v2_s16d16, rows))
            .hint4l_unified
        else
            null,
        .hint6v2_s16d16 => if (MoeServingPolicy.useUnifiedMoe(.hint6v2_s16d16, rows))
            .hint4l_unified
        else
            null,
        .oq4e => if (MoeServingPolicy.useUnifiedMoe(.oq4e, rows))
            .oq4e_unified
        else
            null,
    };
}

/// Null: no such step exists, and the caller refuses it.
pub fn choose(pack: Pack, shape: Shape, rows: u32) ?Kernels {
    if (rows == 0 or rows > spec_decode.MAX_VERIFY_TOKENS) return null;
    if ((shape == .decode) != (rows == 1)) return null;
    if (pack == .oq4e and shape == .tree) return null;
    return .{
        .experts = experts(pack, rows) orelse return null,
        .ple = if (shape == .tree) .tree_conv else .dilated_conv,
        .dense = if (shape == .decode or pack == .oq4e) .sdpa else .sdpa_tree,
        .sparse = if (shape == .decode)
            .decode_parts
        else if (pack == .oq4e)
            .decode_parts_batched
        else
            .decode_parts_tree,
    };
}

/// Single-owner Pass-1 policy for Q2-G64 draft LM-head kernels (`turbonax_nax_int8.q2_lm_head`):
///   - Delegates kernel selection directly to `q2_lm_head.selectQ2Pass1Kernel(m, k_dim, eff_lse)`
///     so `qwen4` keeps zero duplicate SmallM threshold copies (`12 lse0 / 8 lse1`).
///   - Caps served wide-M Pass-1 at `SERVED_WIDE_MAX_ROWS = 128` (`wide_nax_m128_bn64` for
///     `65..128` rows; default `<= 64`-row loads prewarm only the `m64` bundles).
///   - Independent of `BatchGroupPolicy.A1_MAX_GROUP_ROWS`: batched drafting hits `m_draft = B*(W-1)`
///     (e.g. `24` rows at `B=8, W=4`) even when trunk verify stays at 16 rows.
pub const Q2LmHeadKind = enum { hint, oq4e };

pub const Q2LmHeadPolicy = struct {
    const q2m = turbonax_nax_int8.q2_lm_head;

    pub const SERVED_WIDE_MAX_ROWS: u32 = BatchGroupPolicy.SERVED_STEP_ROWS;
    pub const MAX_CHUNKED_BATCH_ROWS: u32 = 512;
    /// Minimum batched greedy row count for opt-in Q2-G64 + HINT8 rerank group LM head
    /// (`MLX_SERVE_QWEN4_GROUP_Q2_HEAD=1`). Measured on M5 Ultra (6 processes vs full HINT8 BF16 LM head):
    /// 16 rows -59.6 % (k32) / -60.4 % (k16), 32 rows -68.1 % (k32) / -68.9 % (k16).
    pub const GROUP_Q2_HEAD_MIN_M: u32 = 16;
    /// Off by default until server concurrency cells and quality runs clear turning it on.
    pub const GROUP_Q2_HEAD_SERVED: bool = false;
    pub const GROUP_Q2_HEAD_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_GROUP_Q2_HEAD must be 0 or 1";

    pub fn configuredGroupQ2HeadChecked() GroupOptionError!bool {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD") orelse return GROUP_Q2_HEAD_SERVED;
        return parseGroupQ2Head(std.mem.span(raw));
    }

    pub fn parseGroupQ2Head(text: []const u8) GroupOptionError!bool {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0) return GROUP_Q2_HEAD_SERVED;
        if (std.mem.eql(u8, trimmed, "0")) return false;
        if (std.mem.eql(u8, trimmed, "1")) return true;
        return error.InvalidGroupOption;
    }

    /// Single-owner gate for wide batched greedy Q2-G64 + HINT8 rerank LM head (`k_req == 1`,
    /// `.decode_batch`, `.hint8`, `16 <= rows <= 128`, `MLX_SERVE_QWEN4_GROUP_Q2_HEAD=1`).
    /// Solo decode (`N = 1`), sampled Top-K (`k_req > 1`), `.f32_host`, `oQ4e`, and `< 16`-row groups
    /// keep their existing full LM-head paths unchanged.
    pub fn useGroupQ2Head(
        is_decode_batch: bool,
        active_route: route.ActiveRoute,
        m_rows: u32,
        k_req: u32,
        enabled: bool,
    ) bool {
        return enabled and is_decode_batch and active_route == .hint8 and k_req == 1 and
            m_rows >= GROUP_Q2_HEAD_MIN_M and m_rows <= SERVED_WIDE_MAX_ROWS;
    }

    pub fn selectPass1Kernel(kind: Q2LmHeadKind, m_rows: u32, k_dim: u32, need_lse: bool) ?q2m.Q2Pass1Kernel {
        if (m_rows == 0 or m_rows > maxPass1Rows(kind, need_lse)) return null;
        const eff_lse = (kind == .hint) and need_lse;
        return q2m.selectQ2Pass1Kernel(m_rows, k_dim, eff_lse) catch return null;
    }

    /// Maximum single-chunk Pass-1 rows: `.hint` serves up to `SERVED_WIDE_MAX_ROWS` (`128`), while
    /// `.oq4e` stays capped at `64` (`Q2_TOP32_RERANK_Q6_G64_CONTRACT` Pass-2 enforces `m_rows <= 64`).
    pub fn maxPass1Rows(kind: Q2LmHeadKind, _: bool) u32 {
        return switch (kind) {
            .hint => SERVED_WIDE_MAX_ROWS,
            .oq4e => 64,
        };
    }

    pub fn bnForKernel(kernel: q2m.Q2Pass1Kernel) u32 {
        return switch (kernel) {
            .gemv_bm1, .wide_nax => 128,
            .nax_smallm, .wide_nax_m128_bn64 => 64,
        };
    }

    pub fn maxPass1Tgs(vocab: u32) u32 {
        return @max(
            @max(
                q2m.numTgsForPass1Kernel(.nax_smallm, vocab),
                q2m.numTgsForPass1Kernel(.wide_nax_m128_bn64, vocab),
            ),
            @max(
                q2m.numTgsForPass1Kernel(.gemv_bm1, vocab),
                q2m.numTgsForPass1Kernel(.wide_nax, vocab),
            ),
        );
    }

    /// Served wide-M Pass-1 bundles (`wide_nax` `lse0/1` for `<= 64` + `wide_nax_m128_bn64` `lse0/1` for `65..128`).
    pub fn servedWidePass1Bundles() [4]@TypeOf(q2m.q2_wide_nax_lse0_bundle) {
        const all = q2m.allWideNaxPass1Bundles();
        // Order in `allWideNaxPass1Bundles()` is `[wide_nax lse0, wide_nax lse1, m128_bn64 lse0, m128_bn64 lse1]`.
        const k64_0 = selectPass1Kernel(.hint, 64, 2048, false).?;
        const k64_1 = selectPass1Kernel(.hint, 64, 2048, true).?;
        const k128_0 = selectPass1Kernel(.hint, SERVED_WIDE_MAX_ROWS, 2048, false).?;
        const k128_1 = selectPass1Kernel(.hint, SERVED_WIDE_MAX_ROWS, 2048, true).?;
        std.debug.assert(k64_0 == .wide_nax and k64_1 == .wide_nax);
        std.debug.assert(k128_0 == .wide_nax_m128_bn64 and k128_1 == .wide_nax_m128_bn64);
        return .{ all[0], all[1], all[2], all[3] };
    }

    /// Served wide-M Pass-1 bundles needed up to `max_group_rows`: `<= 64` returns only the two `m64` bundles
    /// so default opens compile zero `m128` PSOs; `> 64` returns all four (`m64` + `m128`).
    pub fn servedWidePass1BundlesForRows(max_group_rows: u32) []const @TypeOf(q2m.q2_wide_nax_lse0_bundle) {
        const all = comptime servedWidePass1Bundles();
        return if (max_group_rows > 64) all[0..4] else all[0..2];
    }
};

test "step_kernels: MLX_SERVE_QWEN4_GROUP_Q2_HEAD gates wide greedy decode_batch >= 16 rows only" {
    const P = Q2LmHeadPolicy;
    try std.testing.expect(!P.GROUP_Q2_HEAD_SERVED);
    for ([_]u32{ 0, 1, 8, 12, 15, 16, 24, 32, 64, 65, 96, 128, 129 }) |rows| {
        const in_range = rows >= 16 and rows <= 128;
        try std.testing.expectEqual(in_range, P.useGroupQ2Head(true, .hint8, rows, 1, true));
        try std.testing.expect(!P.useGroupQ2Head(true, .hint8, rows, 1, false));
        try std.testing.expect(!P.useGroupQ2Head(false, .hint8, rows, 1, true));
        try std.testing.expect(!P.useGroupQ2Head(true, .oq4e, rows, 1, true));
        try std.testing.expect(!P.useGroupQ2Head(true, .hint8, rows, 20, true));
    }
    try std.testing.expect(!(try P.parseGroupQ2Head("")));
    try std.testing.expect(!(try P.parseGroupQ2Head("0")));
    try std.testing.expect(try P.parseGroupQ2Head("1"));
    try std.testing.expect(try P.parseGroupQ2Head(" 1\n"));
    for ([_][]const u8{ "false", "off", "no", "true", "2" }) |bad| {
        try std.testing.expectError(error.InvalidGroupOption, P.parseGroupQ2Head(bad));
    }
}

/// Most rows of a prompt piece or check step whose dense layers keep BF16 activations (the GEMV of plain decode).
/// Longer pieces run the INT8 prompt kernels, which give other bits. So this is not the number of rows that one GEMV
/// launch of turbonax takes: if that grows, prompt ends must keep their kernels. A batch of more rows cuts its dense
/// layers here too: wider launches of these layers are not measured.
pub const DENSE_GEMV_MAX_ROWS: u32 = 12;

/// Single-owner step classification for dense-trunk and full-LM-head chunked GEMV dispatch.
/// Only `.batched_decode` runs the BF16-act GEMV above `DENSE_GEMV_MAX_ROWS` rows (`B = 13..16`);
/// `.prompt_or_verify` leaves all existing `13..16`-row prompt-piece INT8 borders untouched.
pub const StepDispatchKind = enum { prompt_or_verify, batched_decode };

pub fn forceChunkedDenseGemv(kind: StepDispatchKind) bool {
    return kind == .batched_decode;
}

/// How a step for several requests runs its HINT8 dense layers above `DENSE_GEMV_MAX_ROWS` rows. `pieces` gives each
/// request the bits that it has alone; the others do not. Packed trunks always run `pieces`.
pub const GroupDense = enum {
    /// Launches of up to `DENSE_GEMV_MAX_ROWS` rows.
    pieces,
    /// One launch with the same BF16 inputs.
    bf16,
    /// The same, but the input layers of GDN and attention read INT8 inputs, as in a prompt.
    int8,

    /// Default on for `.hint8` groups of `13..128` rows (`N = 1..12` untouched).
    pub const DEFAULT_SERVED: GroupDense = .int8;
    pub const REFUSAL: []const u8 = "MLX_SERVE_QWEN4_GROUP_DENSE must be 0, 1, or 2";

    pub fn parseName(text: []const u8) ?GroupDense {
        return std.meta.stringToEnum(GroupDense, text);
    }

    /// Fail-closed parser for `MLX_SERVE_QWEN4_GROUP_DENSE` (`0` = pieces, `1` = bf16, `2` = int8).
    /// Unset or empty uses `DEFAULT_SERVED` (`.int8`) on `.hint8`; `oQ4e` always uses `.pieces`.
    pub fn configuredChecked() GroupOptionError!GroupDense {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_GROUP_DENSE") orelse return DEFAULT_SERVED;
        return parse(std.mem.span(raw));
    }

    pub fn parse(text: []const u8) GroupOptionError!GroupDense {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0) return DEFAULT_SERVED;
        if (std.mem.eql(u8, trimmed, "0")) return .pieces;
        if (std.mem.eql(u8, trimmed, "1")) return .bf16;
        if (std.mem.eql(u8, trimmed, "2")) return .int8;
        return error.InvalidGroupOption;
    }

    pub fn inOneLaunch(self: GroupDense, rows: u32) bool {
        return self != .pieces and rows > DENSE_GEMV_MAX_ROWS and rows <= BatchGroupPolicy.SERVED_STEP_ROWS;
    }
};

/// Single-owner gate for fused GDN pooled decode / lazy-verify INT8 quant output (`xq`, `xs`)
/// feeding single-launch W8A8 NAX `out_proj` (`M > 12` when `GROUP_DENSE=2` on `.hint8`).
/// Independent switch (`MLX_SERVE_QWEN4_GROUP_GDN_QUANT=0|1`, default `0`): switches GDN
/// `out_proj` from decode W8A16 to W8A8 using the prompt-form fused F32->INT8 norm-gate quantizer
/// (`kUseFastRsqrtExp` + unrounded F32 absmax, matching prefill `encodeGdnNormGateUnifiedQuant`
/// numerics). Setting `1` with `GROUP_DENSE != 2` on `.hint8` refuses fail-closed at model open.
pub const GroupGdnQuantPolicy = struct {
    pub const DEFAULT_SERVED: bool = false;
    pub const REFUSAL: []const u8 = "MLX_SERVE_QWEN4_GROUP_GDN_QUANT must be 0 or 1";
    pub const REQUIRES_DENSE_I8_REFUSAL: []const u8 = "MLX_SERVE_QWEN4_GROUP_GDN_QUANT=1 requires MLX_SERVE_QWEN4_GROUP_DENSE=2";

    pub fn configuredChecked() GroupOptionError!bool {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_GROUP_GDN_QUANT") orelse return DEFAULT_SERVED;
        return parse(std.mem.span(raw));
    }

    pub fn parse(text: []const u8) GroupOptionError!bool {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0) return DEFAULT_SERVED;
        if (std.mem.eql(u8, trimmed, "0")) return false;
        if (std.mem.eql(u8, trimmed, "1")) return true;
        return error.InvalidGroupOption;
    }
};

test "step_kernels: MLX_SERVE_QWEN4_GROUP_GDN_QUANT defaults off and fails closed on invalid env or non-i8 GROUP_DENSE" {
    try std.testing.expect(!GroupGdnQuantPolicy.DEFAULT_SERVED);
    try std.testing.expect(!(try GroupGdnQuantPolicy.parse("0")));
    try std.testing.expect(!(try GroupGdnQuantPolicy.parse(" 0\n")));
    try std.testing.expect(try GroupGdnQuantPolicy.parse("1"));
    try std.testing.expect(!(try GroupGdnQuantPolicy.parse("")));
    try std.testing.expect(!(try GroupGdnQuantPolicy.parse(" \t\n")));
    for ([_][]const u8{ "2", "true", "false", "on", "off", "-1" }) |bad| {
        try std.testing.expectError(error.InvalidGroupOption, GroupGdnQuantPolicy.parse(bad));
    }
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    _ = c_env.setenv("MLX_SERVE_QWEN4_GROUP_GDN_QUANT", "1", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_GDN_QUANT");
    _ = c_env.setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "1", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
    var why: []const u8 = "";
    try std.testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{}, &why));
    try std.testing.expectEqualStrings(GroupGdnQuantPolicy.REQUIRES_DENSE_I8_REFUSAL, why);
    _ = c_env.setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "2", 1);
    const ok = try resolveGroupOptions(.hint8, .{}, &why);
    try std.testing.expect(ok.gdn_quant);
    try std.testing.expectEqual(GroupDense.int8, ok.dense);
}

test "step_kernels: MLX_SERVE_QWEN4_GROUP_DENSE defaults to int8 above 12 rows, stays off for B=1..12, and fails closed on invalid env" {
    try std.testing.expectEqual(GroupDense.int8, GroupDense.DEFAULT_SERVED);
    try std.testing.expectEqual(GroupDense.pieces, try GroupDense.parse("0"));
    try std.testing.expectEqual(GroupDense.pieces, try GroupDense.parse(" 0\n"));
    try std.testing.expectEqual(GroupDense.bf16, try GroupDense.parse(" 1\n"));
    try std.testing.expectEqual(GroupDense.int8, try GroupDense.parse("2"));
    try std.testing.expectEqual(GroupDense.DEFAULT_SERVED, try GroupDense.parse(""));
    try std.testing.expectEqual(GroupDense.DEFAULT_SERVED, try GroupDense.parse(" \t\n"));
    for ([_][]const u8{ "3", "yes", "off", "false", "-1", "2x" }) |bad| {
        try std.testing.expectError(error.InvalidGroupOption, GroupDense.parse(bad));
    }
    for ([_]GroupDense{ .bf16, .int8 }) |dense| {
        try std.testing.expect(!dense.inOneLaunch(0));
        try std.testing.expect(!dense.inOneLaunch(1));
        try std.testing.expect(!dense.inOneLaunch(DENSE_GEMV_MAX_ROWS));
        try std.testing.expect(dense.inOneLaunch(DENSE_GEMV_MAX_ROWS + 1));
        try std.testing.expect(dense.inOneLaunch(BatchGroupPolicy.SERVED_STEP_ROWS));
        try std.testing.expect(!dense.inOneLaunch(BatchGroupPolicy.SERVED_STEP_ROWS + 1));
    }
    try std.testing.expect(!GroupDense.pieces.inOneLaunch(16));
}

/// Most rows of one launch of the BF16 LM head. A batch of more rows takes two launches (`launchRows`), any other step
/// runs the FP32 head in launches of up to 8.
pub fn bf16HeadMaxRows(kind: StepDispatchKind) u32 {
    return switch (kind) {
        .batched_decode => turbonax_nax_int8.dispatch.MAX_COMPILED_BM,
        .prompt_or_verify => turbonax_nax_int8.dispatch.MAX_COMPILED_F32_BM,
    };
}

test "step_kernels: only a batch runs a BF16 head of more than 8 rows" {
    try std.testing.expectEqual(@as(u32, 8), bf16HeadMaxRows(.prompt_or_verify));
    try std.testing.expectEqual(@as(u32, 16), bf16HeadMaxRows(.batched_decode));
}

/// The drafted tokens that a check step at `kv_pos` may hold. A step has one kind of attention, but plain decode
/// changes from dense to sparse after `dense_tokens` tokens, so a draft ends there. 0: plain decode runs this token.
pub fn maxDraft(dense_tokens: u32, kv_pos: u32) u32 {
    if (kv_pos >= dense_tokens) return std.math.maxInt(u32);
    return dense_tokens - kv_pos - 1;
}

test "step_kernels: a draft ends where plain decode changes to sparse attention" {
    const no_limit = std.math.maxInt(u32);
    try std.testing.expectEqual(@as(u32, 7), maxDraft(2051, 2043));
    try std.testing.expectEqual(@as(u32, 1), maxDraft(2051, 2049));
    try std.testing.expectEqual(@as(u32, 0), maxDraft(2051, 2050));
    try std.testing.expectEqual(@as(u32, no_limit), maxDraft(2051, 2051));
    // Always dense.
    try std.testing.expect(maxDraft(no_limit, 1 << 20) > spec_decode.MAX_DRAFT_TOKENS);
}

test "step_kernels: plain decode and every check width keep the 0-ULP decode rule (#84 closed)" {
    for (std.enums.values(Pack)) |pack| {
        const one = choose(pack, .decode, 1).?;
        try std.testing.expect(one.experts.equalsDecode() and one.ple.equalsDecode() and one.dense.equalsDecode() and one.sparse.?.equalsDecode());
        for (2..spec_decode.MAX_VERIFY_TOKENS + 1) |n| {
            const rows: u32 = @intCast(n);
            const line = choose(pack, .line, rows).?;
            try std.testing.expect(line.ple.equalsDecode() and line.dense.equalsDecode());
            try std.testing.expect(line.experts.equalsDecode());
            try std.testing.expect(line.sparse.?.equalsDecode());
            try std.testing.expectEqual(if (pack == .oq4e) SparseAttention.decode_parts_batched else SparseAttention.decode_parts_tree, line.sparse.?);
            const tree = choose(pack, .tree, rows);
            try std.testing.expectEqual(pack == .oq4e, tree == null);
            if (tree) |t| try std.testing.expect(t.experts.equalsDecode() and t.ple.equalsDecode() and t.dense.equalsDecode());
        }
    }
}

test "step_kernels: steps that do not exist are refused" {
    try std.testing.expect(choose(.hint8, .decode, 2) == null);
    try std.testing.expect(choose(.hint8, .line, 1) == null);
    try std.testing.expect(choose(.hint8, .line, 0) == null);
    try std.testing.expect(choose(.hint8, .line, spec_decode.MAX_VERIFY_TOKENS + 1) == null);
}

test "step_kernels: Q2LmHeadPolicy and StepDispatchKind single-owner caps" {
    const q2m = turbonax_nax_int8.q2_lm_head;
    try std.testing.expectEqual(@as(u32, 128), Q2LmHeadPolicy.maxPass1Rows(.hint, true));
    try std.testing.expectEqual(@as(u32, 128), Q2LmHeadPolicy.maxPass1Rows(.hint, false));
    try std.testing.expectEqual(@as(u32, 64), Q2LmHeadPolicy.maxPass1Rows(.oq4e, false));
    try std.testing.expectEqual(@as(u32, 64), Q2LmHeadPolicy.maxPass1Rows(.oq4e, true));

    // Single-owner selector boundaries match `turbonax_nax_int8.q2_lm_head.selectQ2Pass1Kernel`
    // (`wide_nax` for <= 64, `wide_nax_m128_bn64` for 65..128 on `.hint`, fail closed above cap).
    try std.testing.expect(Q2LmHeadPolicy.selectPass1Kernel(.hint, 0, 2048, false) == null);
    try std.testing.expect(Q2LmHeadPolicy.selectPass1Kernel(.hint, 129, 2048, false) == null);
    try std.testing.expect(Q2LmHeadPolicy.selectPass1Kernel(.hint, 129, 2048, true) == null);
    try std.testing.expect(Q2LmHeadPolicy.selectPass1Kernel(.oq4e, 65, 2048, false) == null);
    try std.testing.expectEqual(@as(usize, 2), Q2LmHeadPolicy.servedWidePass1BundlesForRows(64).len);
    try std.testing.expectEqual(@as(usize, 4), Q2LmHeadPolicy.servedWidePass1BundlesForRows(128).len);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.gemv_bm1, Q2LmHeadPolicy.selectPass1Kernel(.hint, 1, 2048, false).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.nax_smallm, Q2LmHeadPolicy.selectPass1Kernel(.hint, 8, 2048, true).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.wide_nax, Q2LmHeadPolicy.selectPass1Kernel(.hint, 9, 2048, true).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.nax_smallm, Q2LmHeadPolicy.selectPass1Kernel(.hint, 12, 2048, false).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.wide_nax, Q2LmHeadPolicy.selectPass1Kernel(.hint, 13, 2048, false).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.wide_nax, Q2LmHeadPolicy.selectPass1Kernel(.hint, 24, 2048, true).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.wide_nax, Q2LmHeadPolicy.selectPass1Kernel(.hint, 64, 2048, false).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.wide_nax_m128_bn64, Q2LmHeadPolicy.selectPass1Kernel(.hint, 65, 2048, false).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.wide_nax_m128_bn64, Q2LmHeadPolicy.selectPass1Kernel(.hint, 96, 2048, true).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.wide_nax_m128_bn64, Q2LmHeadPolicy.selectPass1Kernel(.hint, 128, 2048, true).?);
    try std.testing.expectEqual(q2m.Q2Pass1Kernel.wide_nax, Q2LmHeadPolicy.selectPass1Kernel(.oq4e, 24, 2048, false).?);
    try std.testing.expectEqual(@as(u32, 128), Q2LmHeadPolicy.bnForKernel(.gemv_bm1));
    try std.testing.expectEqual(@as(u32, 64), Q2LmHeadPolicy.bnForKernel(.nax_smallm));
    try std.testing.expectEqual(@as(u32, 128), Q2LmHeadPolicy.bnForKernel(.wide_nax));
    try std.testing.expectEqual(@as(u32, 64), Q2LmHeadPolicy.bnForKernel(.wide_nax_m128_bn64));
    const wide_bundles = Q2LmHeadPolicy.servedWidePass1Bundles();
    try std.testing.expectEqualStrings(q2m.q2Pass1BundleFor(.wide_nax, false).fn_name_z, wide_bundles[0].fn_name_z);
    try std.testing.expectEqualStrings(q2m.q2Pass1BundleFor(.wide_nax, true).fn_name_z, wide_bundles[1].fn_name_z);
    try std.testing.expectEqualStrings(q2m.q2Pass1BundleFor(.wide_nax_m128_bn64, false).fn_name_z, wide_bundles[2].fn_name_z);
    try std.testing.expectEqualStrings(q2m.q2Pass1BundleFor(.wide_nax_m128_bn64, true).fn_name_z, wide_bundles[3].fn_name_z);

    try std.testing.expect(!forceChunkedDenseGemv(.prompt_or_verify));
    try std.testing.expect(forceChunkedDenseGemv(.batched_decode));
}

test "step_kernels: only a few requests draft while they decode together" {
    const P = BatchGroupPolicy;
    const limit = P.GROUP_DRAFT_MAX_REQUESTS;
    const default = P.A1_MAX_GROUP_ROWS;
    try std.testing.expectEqual(@as(u32, 1), P.draftRows(default, 0, limit));
    try std.testing.expectEqual(P.GROUP_DRAFT_MAX_ROWS, P.draftRows(default, limit, limit));
    for ([_]u32{ limit + 1, 4, 9, 16, 1024 }) |n| try std.testing.expectEqual(@as(u32, 1), P.draftRows(default, n, limit));

    // A test can raise the limit. Up to 8 requests fit in one step, more need several.
    for ([_][2]u32{ .{ 1, 4 }, .{ 2, 4 }, .{ 3, 4 }, .{ 4, 4 }, .{ 5, 3 }, .{ 8, 2 }, .{ 9, 2 }, .{ 16, 2 }, .{ 17, 1 } }) |c| {
        const rows = P.draftRows(default, c[0], 16);
        try std.testing.expectEqual(c[1], rows);
        if (c[0] <= 8) try std.testing.expect(c[0] * rows <= default);
    }

    // { max_concurrent, requests that may draft, rows }
    for ([_][3]u32{
        .{ 1, limit, 1 }, .{ 2, limit, 8 }, .{ 4, limit, 8 }, .{ 9, limit, 9 }, .{ 16, limit, 16 }, .{ 64, limit, 16 },
        .{ 2, 0, 2 },     .{ 4, 0, 4 },     .{ 2, 4, 8 },     .{ 3, 4, 12 },    .{ 4, 4, 16 },      .{ 64, 16, 16 },
    }) |c| {
        try std.testing.expectEqual(c[2], P.stepRows(default, default, c[0], c[1]));
    }
    // Plain option raises plain steps; draft limit keeps drafting steps bounded unless raised too.
    for ([_][4]u32{
        .{ 32, 24, limit, 24 }, .{ 32, 4, 4, 16 },      .{ 32, 64, 8, 32 },     .{ 32, 64, 16, 32 },
        .{ 64, 64, 2, 64 },     .{ 512, 8, 0, 8 },      .{ 512, 128, 128, 512 }, .{ 512, 1024, 0, 256 },
        .{ 512, 1024, 256, 512 },
    }) |c| {
        try std.testing.expectEqual(c[3], P.stepRows(c[0], c[0], c[1], c[2]));
    }
    // Two-limit check: plain=32, draft=16 -> drafting steps stay capped at 16 while plain steps take 32.
    try std.testing.expectEqual(@as(u32, 16), P.draftStepRows(16, 32, 8));
    try std.testing.expectEqual(@as(u32, 32), P.stepRows(32, 16, 32, 8));
    try std.testing.expectEqual(@as(u32, 8), P.draftStepRows(16, 2, 2));
    try std.testing.expectEqual(@as(u32, 10), P.draftStepRows(16, 10, 2));
    try std.testing.expectEqual(@as(u32, 0), P.draftStepRows(16, 10, 0));
    // No group that may form has more rows than the step was planned for.
    for ([_]u32{ default, 24, 32, 64, 512 }) |group_rows| {
        for ([_]u32{ 2, 3, 4, 9, 16, 64, 256, 1024 }) |max_concurrent| {
            for ([_]u32{ 0, 2, 4, 8, 16, 256 }) |draft_requests| {
                const most = P.stepRows(group_rows, group_rows, max_concurrent, draft_requests);
                try std.testing.expect(most <= group_rows);
                for (2..@min(max_concurrent, group_rows / 2, P.MAX_STEP_REQUESTS) + 1) |n| {
                    const requests: u32 = @intCast(n);
                    try std.testing.expect(requests * P.draftRows(group_rows, requests, draft_requests) <= most);
                }
            }
        }
    }
}

test "step_kernels: MLX_SERVE_QWEN4_GROUP_ROWS defaults to 32 on hint8, stays 16 on oQ4e, and fails closed on invalid env" {
    const P = BatchGroupPolicy;
    try std.testing.expectEqual(@as(u32, 32), P.defaultGroupRows(.hint8));
    try std.testing.expectEqual(@as(u32, 16), P.defaultGroupRows(.oq4e));
    for ([_]struct { []const u8, u32 }{
        .{ "", 32 },     .{ " \t\n", 32 }, .{ "16", 16 }, .{ " 24\n", 24 }, .{ "32", 32 },
        .{ "48", 48 },   .{ "64", 64 },    .{ "96", 96 }, .{ "128", 128 },
    }) |c| {
        try std.testing.expectEqual(c[1], try P.parseGroupRows(.hint8, c[0]));
        try std.testing.expectEqual(@as(u32, 16), try P.parseGroupRows(.oq4e, c[0]));
    }
    for ([_][]const u8{ "x", "32x", "-1", "99999999999", "0", "8", "15", "129", "512", "many" }) |bad| {
        try std.testing.expectError(error.InvalidGroupOption, P.parseGroupRows(.hint8, bad));
        try std.testing.expectError(error.InvalidGroupOption, P.parseGroupRows(.oq4e, bad));
    }
    // Draft-step row cap defaults to 16 even when plain steps use 32..128 rows, and never exceeds plain_group_rows.
    try std.testing.expectEqual(@as(u32, 16), P.draftGroupRowsFrom(32, ""));
    try std.testing.expectEqual(@as(u32, 16), P.draftGroupRowsFrom(32, "8"));
    try std.testing.expectEqual(@as(u32, 24), P.draftGroupRowsFrom(32, "24"));
    try std.testing.expectEqual(@as(u32, 32), P.draftGroupRowsFrom(32, "64"));
    try std.testing.expectEqual(@as(u32, 48), P.draftGroupRowsFrom(64, "48"));
    try std.testing.expectEqual(@as(u32, 64), P.draftGroupRowsFrom(64, "64"));
    try std.testing.expectEqual(@as(u32, 96), P.draftGroupRowsFrom(128, "96"));
    try std.testing.expectEqual(@as(u32, 128), P.draftGroupRowsFrom(128, "128"));
    try std.testing.expectEqual(@as(u32, 128), P.draftGroupRowsFrom(128, "256"));
    try std.testing.expectEqual(@as(u32, 16), P.draftGroupRowsFrom(16, "32"));
}

test "step_kernels: BatchGroupPolicy borders and balanced micro-batch splitting" {
    for (1..BatchGroupPolicy.SERVED_STEP_ROWS + 1) |n| {
        const rows: u32 = @intCast(n);
        const first = BatchGroupPolicy.launchRows(rows);
        try std.testing.expect(first <= 16);
        if (rows <= 16) {
            try std.testing.expectEqual(rows, first);
        } else {
            var rem = rows;
            while (rem > 0) {
                const chunk = @min(first, rem);
                try std.testing.expect(chunk >= 8 and chunk <= 16);
                rem -= chunk;
            }
        }
    }
    // { group_rows, max_concurrent, requests }
    for ([_][3]u32{ .{ 16, 0, 1 }, .{ 16, 1, 1 }, .{ 16, 16, 16 }, .{ 16, 17, 16 }, .{ 16, 1024, 16 }, .{ 32, 17, 17 }, .{ 32, 33, 32 }, .{ 512, 1024, 256 } }) |c| {
        try std.testing.expectEqual(c[2], BatchGroupPolicy.maxGroupRows(c[0], c[1]));
    }

    try std.testing.expectEqual(@as(u32, 0), BatchGroupPolicy.groupCount(0, 16));
    try std.testing.expectEqual(@as(u32, 1), BatchGroupPolicy.groupCount(16, 16));
    try std.testing.expectEqual(@as(u32, 2), BatchGroupPolicy.groupCount(17, 16));
    try std.testing.expectEqual(@as(u32, 3), BatchGroupPolicy.groupCount(33, 16));

    // 17 rows @ cap 16 -> [0, 9) and [9, 17), never a 16 + 1 straggler.
    const r0 = BatchGroupPolicy.groupRange(17, 16, 0);
    const r1 = BatchGroupPolicy.groupRange(17, 16, 1);
    try std.testing.expectEqual(@as(u32, 0), r0.start);
    try std.testing.expectEqual(@as(u32, 9), r0.end);
    try std.testing.expectEqual(@as(u32, 9), r1.start);
    try std.testing.expectEqual(@as(u32, 17), r1.end);

    // 48 rows @ cap 16 -> 3 groups of 16.
    try std.testing.expectEqual(@as(u32, 3), BatchGroupPolicy.groupCount(48, 16));
    for (0..3) |gi| {
        const rg = BatchGroupPolicy.groupRange(48, 16, @intCast(gi));
        try std.testing.expectEqual(@as(u32, 16), rg.end - rg.start);
    }
}

test "step_kernels: resolveGroupOptions precedence (default < engine_options < env), cross-checks, and oq4e isolation" {
    const testing = std.testing;
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    var why: []const u8 = "";

    // 1. Defaults match today's served defaults.
    const def_h8 = try resolveGroupOptions(.hint8, .{}, &why);
    try testing.expectEqual(@as(u32, 32), def_h8.rows);
    try testing.expectEqual(@as(u32, 16), def_h8.draft_rows);
    try testing.expectEqual(@as(u32, 2), def_h8.draft_requests);
    try testing.expect(def_h8.hc);
    try testing.expectEqual(GroupDense.int8, def_h8.dense);
    try testing.expect(!def_h8.gdn_quant);
    try testing.expectEqual(GroupExperts.regdirect, def_h8.experts);
    try testing.expect(!def_h8.q2_head);

    // 2. Recipe/CLI options override defaults without touching env.
    const from_recipe = try resolveGroupOptions(.hint8, .{
        .rows = 128,
        .draft_rows = 96,
        .draft_requests = 32,
        .hc = false,
        .dense = .bf16,
        .experts = .unified,
        .q2_head = true,
        .gdn_quant = false,
    }, &why);
    try testing.expectEqual(@as(u32, 128), from_recipe.rows);
    try testing.expectEqual(@as(u32, 96), from_recipe.draft_rows);
    try testing.expectEqual(@as(u32, 32), from_recipe.draft_requests);
    try testing.expect(!from_recipe.hc);
    try testing.expectEqual(GroupDense.bf16, from_recipe.dense);
    try testing.expectEqual(GroupExperts.unified, from_recipe.experts);
    try testing.expect(from_recipe.q2_head);
    try testing.expect(!from_recipe.gdn_quant);

    // 3. oQ4e ignores hint8-only recipe options (applies_to: hint8).
    const oq = try resolveGroupOptions(.oq4e, .{
        .rows = 128,
        .draft_rows = 128,
        .draft_requests = 32,
        .hc = true,
        .dense = .int8,
        .experts = .regdirect,
        .q2_head = true,
        .gdn_quant = true,
    }, &why);
    try testing.expectEqual(@as(u32, 16), oq.rows);
    try testing.expectEqual(@as(u32, 16), oq.draft_rows);
    try testing.expectEqual(@as(u32, 1), oq.draft_requests);
    try testing.expect(!oq.hc);
    try testing.expectEqual(GroupDense.pieces, oq.dense);
    try testing.expectEqual(GroupExperts.unified, oq.experts);
    try testing.expect(!oq.q2_head);
    try testing.expect(!oq.gdn_quant);

    // 4. Cross-option refusals from recipe/CLI name engine_options.<key>.
    try testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{ .rows = 32, .draft_rows = 64 }, &why));
    try testing.expectEqualStrings(DRAFT_ROWS_GT_ROWS_OPTION_REFUSAL, why);
    try testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{ .rows = 32, .draft_requests = 64 }, &why));
    try testing.expectEqualStrings(DRAFT_REQUESTS_GT_ROWS_OPTION_REFUSAL, why);
    try testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{ .rows = 128, .draft_rows = 16, .draft_requests = 32 }, &why));
    try testing.expectEqualStrings(DRAFT_REQUESTS_GT_DRAFT_ROWS_OPTION_REFUSAL, why);
    try testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{ .dense = .bf16, .gdn_quant = true }, &why));
    try testing.expectEqualStrings(GDN_QUANT_REQUIRES_DENSE_OPTION_REFUSAL, why);

    // Mixed source: recipe group_gdn_quant=true with env MLX_SERVE_QWEN4_GROUP_DENSE=1 names both sources.
    _ = c_env.setenv("MLX_SERVE_QWEN4_GROUP_DENSE", "1", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");
    try testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{ .gdn_quant = true }, &why));
    try testing.expectEqualStrings(GDN_QUANT_OPTION_REQUIRES_ENV_DENSE_REFUSAL, why);
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_DENSE");

    // 5. Env test overrides beat recipe/CLI and format into startup tag.
    _ = c_env.setenv("MLX_SERVE_QWEN4_GROUP_ROWS", "64", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_ROWS");
    _ = c_env.setenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD", "1", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD");
    const env_won = try resolveGroupOptions(.hint8, .{ .rows = 128, .q2_head = false }, &why);
    try testing.expectEqual(@as(u32, 64), env_won.rows);
    try testing.expect(env_won.q2_head);
    var env_buf: [512]u8 = undefined;
    const tag = formatGroupEnvOverrides(&env_buf);
    try testing.expect(std.mem.indexOf(u8, tag, "MLX_SERVE_QWEN4_GROUP_ROWS=64") != null);
    try testing.expect(std.mem.indexOf(u8, tag, "MLX_SERVE_QWEN4_GROUP_Q2_HEAD=1") != null);
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_ROWS");
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_Q2_HEAD");

    // 6. Part B cross-checks on group_w2..group_w256 (auto_w conflict, unused bucket, clampToGroupRows cap).
    var bw_w2: [8]?u32 = @splat(null);
    bw_w2[0] = 3;
    try testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{ .auto_w = true, .bucket_widths = bw_w2 }, &why));
    try testing.expectEqualStrings(GROUP_W_WITH_AUTO_W_OPTION_REFUSALS[0], why);

    // Unused bucket: W64 (min_lanes = 33) with draft_requests = 32 -> refused.
    var bw_w64: [8]?u32 = @splat(null);
    bw_w64[5] = 2;
    try testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{
        .rows = 128,
        .draft_rows = 128,
        .draft_requests = 32,
        .bucket_widths = bw_w64,
    }, &why));
    try testing.expectEqualStrings(GROUP_W_UNUSED_OPTION_REFUSALS[5], why);

    // Cap check via PluginGroupDepths.clampToGroupRows: W32=4 with draft_requests=32, draft_rows=96 -> 96/32=3 < 4 -> refused; W32=3 -> OK.
    var bw_w32_4: [8]?u32 = @splat(null);
    bw_w32_4[4] = 4;
    try testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{
        .rows = 128,
        .draft_rows = 96,
        .draft_requests = 32,
        .bucket_widths = bw_w32_4,
    }, &why));
    try testing.expectEqualStrings(GROUP_W_CAP_OPTION_REFUSALS[4], why);

    var bw_w32_3: [8]?u32 = @splat(null);
    bw_w32_3[4] = 3;
    const ok_w32 = try resolveGroupOptions(.hint8, .{
        .rows = 128,
        .draft_rows = 96,
        .draft_requests = 32,
        .bucket_widths = bw_w32_3,
        .ragged_pad = false,
        .max_copy_w = 0,
        .h4l_unpack_min_m = 1024,
        .h4l_inline_s1_max_m = 2048,
        .h4l_inline_s2_max_m = 4096,
        .q2_rerank_k = 16,
    }, &why);
    try testing.expectEqual(@as(u32, 3), ok_w32.bucket_widths[4]);
    try testing.expect(!ok_w32.ragged_pad);
    try testing.expectEqual(@as(i32, 0), ok_w32.max_copy_w);
    try testing.expectEqual(@as(u32, 1024), ok_w32.h4l_unpack_min_m);
    try testing.expectEqual(@as(u32, 2048), ok_w32.h4l_inline_s1_max_m);
    try testing.expectEqual(@as(u32, 4096), ok_w32.h4l_inline_s2_max_m);
    try testing.expect(!ok_w32.q2_rerank_k32);

    // Env MLX_SERVE_QWEN4_GROUP_W32 clamps (does not refuse) and overrides recipe; MLX_SERVE_QWEN4_Q2_RERANK_K fails closed on invalid.
    _ = c_env.setenv("MLX_SERVE_QWEN4_GROUP_W32", "9", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_W32");
    const env_w32 = try resolveGroupOptions(.hint8, .{ .rows = 32, .draft_rows = 16, .draft_requests = 2 }, &why);
    try testing.expectEqual(@as(u32, 4), env_w32.bucket_widths[4]);
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_GROUP_W32");

    _ = c_env.setenv("MLX_SERVE_QWEN4_Q2_RERANK_K", "24", 1);
    defer _ = c_env.unsetenv("MLX_SERVE_QWEN4_Q2_RERANK_K");
    try testing.expectError(error.InvalidGroupOption, resolveGroupOptions(.hint8, .{}, &why));
    try testing.expectEqualStrings(Q2_RERANK_K_ENV_REFUSAL, why);
    _ = c_env.setenv("MLX_SERVE_QWEN4_Q2_RERANK_K", "16", 1);
    const env_q2k = try resolveGroupOptions(.hint8, .{ .q2_rerank_k = 32 }, &why);
    try testing.expect(!env_q2k.q2_rerank_k32);
    _ = c_env.unsetenv("MLX_SERVE_QWEN4_Q2_RERANK_K");

    // oQ4e ignores all 15 hint8-only Part B options cleanly.
    const oq_b = try resolveGroupOptions(.oq4e, .{
        .auto_w = true,
        .bucket_widths = bw_w2,
        .ragged_pad = false,
        .max_copy_w = 0,
        .h4l_unpack_min_m = 2048,
        .h4l_inline_s1_max_m = 0,
        .h4l_inline_s2_max_m = 0,
        .q2_rerank_k = 16,
    }, &why);
    try testing.expect(!oq_b.auto_w);
    try testing.expect(oq_b.ragged_pad);
    try testing.expectEqual(GROUP_MAX_COPY_W_DEFAULT, oq_b.max_copy_w);
    try testing.expectEqual(@as(u32, 0), oq_b.bucket_widths[0]);
    try testing.expectEqual(HINT4L_UNPACK_MIN_M, oq_b.h4l_unpack_min_m);
    try testing.expectEqual(HINT4L_INLINE_S1_MAX_M, oq_b.h4l_inline_s1_max_m);
    try testing.expectEqual(HINT4L_INLINE_S2_MAX_M, oq_b.h4l_inline_s2_max_m);
    try testing.expect(oq_b.q2_rerank_k32);
}
