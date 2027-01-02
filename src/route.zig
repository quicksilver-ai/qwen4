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
const pack_fs = @import("shared/pack_fs.zig");
const ple_storage = @import("shared/ple_storage.zig");
const step_kernels = @import("shared/step_kernels.zig");
const draft_options = @import("shared/draft_options.zig");
const spec_decode = @import("shared/spec_decode.zig");
pub const options_schema = @import("quickengine_abi").options_schema;

/// Maximum concurrent request ceiling matching `quickbatch.MAX_BATCH_SIZE` without pulling the
/// scheduler module into `served_capture` / `qwen4-aot-metallib`. Checked at comptime in `engine_entry.zig`.
pub const MAX_CONCURRENT_LIMIT: u32 = 65_534;

fn enumChoiceNames(comptime E: type) []const []const u8 {
    const field_names = @typeInfo(E).@"enum".field_names;
    comptime var names: [field_names.len][]const u8 = undefined;
    inline for (field_names, 0..) |name, i| {
        names[i] = name;
    }
    const final = names;
    return &final;
}

/// Single source of truth for every open-time engine option accepted by `qwen4`
/// (`serve.engine_options` / `--engine-options`, #58 / quicksilver#1656).
/// Exported via `qs_engine_options_schema_v1` and enforced by `parseOptionsJsonWithDiag`.
pub const ENGINE_OPTIONS = [_]options_schema.OptionSpec{
    .{
        .name = "route",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(RequestedRoute.auto)}),
        .choices = enumChoiceNames(RequestedRoute),
        .help = "Execution route (auto detects from the model pack).",
    },
    .{
        .name = "prefill_chunk",
        .kind = .integer,
        .default_json = "0",
        .min_int = 0,
        .max_int = std.math.maxInt(u32),
        .help = std.fmt.comptimePrint("Most prompt tokens read in one step (never more than the context). 0 (default) takes the largest of {d} to {d} supported by the active backend that leaves 1 GiB of the memory budget free (or the device's limit without a budget; {d} if no limit is known); AMD: up to 8192 on gfx1151, {d} on gfx1201.", .{ PREFILL_CHUNKS[0], PREFILL_CHUNKS[PREFILL_CHUNKS.len - 1], PREFILL_CHUNK_WITHOUT_LIMIT, DEFAULT_PREFILL_CHUNK }),
    },
    .{
        .name = "prefill_router",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(DEFAULT_PREFILL_ROUTER)}),
        .choices = enumChoiceNames(PrefillRouter),
        .applies_to = &.{"hint8"},
        .help = "Expert selection scores while reading the prompt. int8 is faster with several requests; bf16 is closer to the unquantized model.",
    },
    .{
        .name = "prefill_interleave",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(DEFAULT_PREFILL_INTERLEAVE)}),
        .choices = enumChoiceNames(PrefillInterleave),
        .help = "What running answers get while new prompts are read. balanced gives them about a quarter of the time; burst reads waiting prompts faster, and running answers are slower meanwhile.",
    },
    .{
        .name = "ple_mode",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(ple_storage.PleModeOption.auto)}),
        .choices = enumChoiceNames(ple_storage.PleModeOption),
        .applies_to = &.{ "hint8", "oq4e" },
        .help = "Where the per-layer embedding table lives: resident loads all of it into GPU memory, cached reads rows from disk. auto is cached if the model with the table does not fit the memory budget (or the device's limit without a budget), or if beside the table there is room only for a prefill chunk below 2048 and without it for a larger one; otherwise resident.",
    },
    .{
        .name = "ple_cache_mb",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{ple_storage.DEFAULT_PLE_CACHE_MB}),
        .min_int = 0,
        .max_int = std.math.maxInt(u32),
        .applies_to = &.{ "hint8", "oq4e" },
        .help = "Most memory in MiB for per-layer embedding rows kept with ple_mode cached (0 keeps none).",
    },
    .{
        .name = "draft_model",
        .kind = .path,
        .default_json = "\"\"",
        .applies_to = &.{ "hint8", "rdna_gguf" },
        .help = "Optional DFlash2 draft model directory (relative to model_dir; empty disables).",
    },
    .{
        .name = "drafter_window",
        .kind = .integer,
        .default_json = "0",
        .min_int = 0,
        .max_int = std.math.maxInt(u32),
        .help = "Cap on the drafter's KV/attention window in tokens (0 uses the drafter's configured window; larger values cap at that window).",
    },
    .{
        .name = "prompt_reuse",
        .kind = .boolean,
        .default_json = "true",
        .applies_to = &.{ "hint8", "oq4e" },
        .help = "Keep the last conversation, so that its next turn reads only the new text. The first answer is the same as with false; a later one can differ slightly, by rounding.",
    },
    .{
        .name = "prefill_precision",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(PrefillPrecision.auto)}),
        .choices = enumChoiceNames(PrefillPrecision),
        .applies_to = &.{ "hint8", "oq4e" },
        .help = "Asserts the pack's wired prefill compute precision (checked fail-closed alias of auto; never switches a pack to unsupported kernels).",
    },
    .{
        .name = "kv_cache",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(KvCachePrecision.auto)}),
        .choices = &.{ "auto", "bf16" },
        .applies_to = &.{ "hint8", "oq4e" },
        .help = "Asserts the pack's wired full-attention KV cache storage format (checked fail-closed alias of auto; only bf16 is wired, never switches to unsupported kernels).",
    },
    .{
        .name = "decode_precision",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(DecodePrecision.auto)}),
        .choices = enumChoiceNames(DecodePrecision),
        .applies_to = &.{ "hint8", "oq4e", "rdna_gguf" },
        .help = "Decode/attention precision path (auto/bf16/int8 on Metal; auto or q4_0 dense repack on rdna_gguf).",
    },
    .{
        .name = "prompt_logits_dump",
        .kind = .path,
        .default_json = "\"\"",
        .help = "Diagnostic output path for MSLGT001 prompt-logits dump (empty disables).",
    },
    .{
        .name = "prompt_logits_group",
        .kind = .integer,
        .default_json = "0",
        .min_int = 0,
        .max_int = step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Test only, with prompt_logits_dump: take the rows from decode steps for this many requests (0 disables).",
    },
    .{
        .name = "copy_trace",
        .kind = .boolean,
        .default_json = "false",
        .help = "Diagnostic: print one numeric trace line per prompt-copy round (false disables).",
    },
    .{
        .name = "group_rows",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.BatchGroupPolicy.DEFAULT_HINT8_GROUP_ROWS}),
        .min_int = step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS,
        .max_int = step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Most total rows per multi-request decode step on hint8 (single-request N=1 and oq4e stay unaffected; MLX_SERVE_QWEN4_GROUP_ROWS overrides for tests).",
    },
    .{
        .name = "group_draft_rows",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.BatchGroupPolicy.DRAFT_GROUP_MAX_ROWS}),
        .min_int = step_kernels.BatchGroupPolicy.A1_MAX_GROUP_ROWS,
        .max_int = step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Most total rows per multi-request step with drafts on hint8 (must be <= group_rows; MLX_SERVE_QWEN4_GROUP_DRAFT_ROWS overrides for tests).",
    },
    .{
        .name = "group_draft_requests",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_REQUESTS}),
        .min_int = 1,
        .max_int = step_kernels.BatchGroupPolicy.MAX_STEP_REQUESTS,
        .applies_to = &.{"hint8"},
        .help = "Most concurrent requests that may draft together on hint8 (1 disables group drafts; must be <= group_rows and <= group_draft_rows; MLX_SERVE_QWEN4_GROUP_DRAFT_REQUESTS overrides for tests).",
    },
    .{
        .name = "group_dense",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(step_kernels.GroupDense.DEFAULT_SERVED)}),
        .choices = enumChoiceNames(step_kernels.GroupDense),
        .applies_to = &.{"hint8"},
        .help = "Multi-request dense projection kernel family above 12 rows on hint8: pieces (chunked GEMV), bf16 (one-launch W8A16), or int8 (one-launch W8A8; MLX_SERVE_QWEN4_GROUP_DENSE overrides for tests).",
    },
    .{
        .name = "group_hc",
        .kind = .boolean,
        .default_json = std.fmt.comptimePrint("{}", .{step_kernels.GroupHcPolicy.DEFAULT_SERVED}),
        .applies_to = &.{"hint8"},
        .help = "Enable single-launch wide hyper-connections from 17 rows on hint8 (MLX_SERVE_QWEN4_GROUP_HC overrides for tests).",
    },
    .{
        .name = "group_experts",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(step_kernels.GroupExperts.DEFAULT_SERVED)}),
        .choices = enumChoiceNames(step_kernels.GroupExperts),
        .applies_to = &.{"hint8"},
        .help = "Multi-request MoE expert kernel family from 24 rows on HINT4v2 packs: unified or regdirect (MLX_SERVE_QWEN4_GROUP_EXPERTS overrides for tests).",
    },
    .{
        .name = "group_q2_head",
        .kind = .boolean,
        .default_json = std.fmt.comptimePrint("{}", .{step_kernels.Q2LmHeadPolicy.GROUP_Q2_HEAD_SERVED}),
        .applies_to = &.{"hint8"},
        .help = "Enable wide Q2-G64 + rerank LM head from 16 greedy rows on hint8 (MLX_SERVE_QWEN4_GROUP_Q2_HEAD overrides for tests).",
    },
    .{
        .name = "group_gdn_quant",
        .kind = .boolean,
        .default_json = std.fmt.comptimePrint("{}", .{step_kernels.GroupGdnQuantPolicy.DEFAULT_SERVED}),
        .applies_to = &.{"hint8"},
        .help = "Fuse GDN F32->INT8 norm-gate quant into W8A8 out_proj above 12 rows on hint8 (requires group_dense=int8; MLX_SERVE_QWEN4_GROUP_GDN_QUANT overrides for tests).",
    },
    .{
        .name = "group_w2",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.GROUP_WIDTH_DEFAULT}),
        .min_int = step_kernels.GROUP_WIDTH_MIN,
        .max_int = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Per-request verify width for bucket 2 (2 requests) on hint8: 0 uses pack-family default (W2=4, W4=4 hint8 / 3 hint4l+HINTv2, W8..W128=4, W256=2), 1..4 pins width (MLX_SERVE_QWEN4_GROUP_W2 overrides for tests).",
    },
    .{
        .name = "group_w4",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.GROUP_WIDTH_DEFAULT}),
        .min_int = step_kernels.GROUP_WIDTH_MIN,
        .max_int = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Per-request verify width for bucket 4 (3..4 requests) on hint8: 0 uses pack-family default (4 on hint8, 3 on hint4l+HINTv2), 1..4 pins width (MLX_SERVE_QWEN4_GROUP_W4 overrides for tests).",
    },
    .{
        .name = "group_w8",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.GROUP_WIDTH_DEFAULT}),
        .min_int = step_kernels.GROUP_WIDTH_MIN,
        .max_int = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Per-request verify width for bucket 8 (5..8 requests) on hint8: 0 uses pack-family default (4), 1..4 pins width (MLX_SERVE_QWEN4_GROUP_W8 overrides for tests).",
    },
    .{
        .name = "group_w16",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.GROUP_WIDTH_DEFAULT}),
        .min_int = step_kernels.GROUP_WIDTH_MIN,
        .max_int = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Per-request verify width for bucket 16 (9..16 requests) on hint8: 0 uses pack-family default (4), 1..4 pins width (MLX_SERVE_QWEN4_GROUP_W16 overrides for tests).",
    },
    .{
        .name = "group_w32",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.GROUP_WIDTH_DEFAULT}),
        .min_int = step_kernels.GROUP_WIDTH_MIN,
        .max_int = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Per-request verify width for bucket 32 (17..32 requests) on hint8: 0 uses pack-family default (4), 1..4 pins width (MLX_SERVE_QWEN4_GROUP_W32 overrides for tests).",
    },
    .{
        .name = "group_w64",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.GROUP_WIDTH_DEFAULT}),
        .min_int = step_kernels.GROUP_WIDTH_MIN,
        .max_int = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Per-request verify width for bucket 64 (33..64 requests) on hint8: 0 uses pack-family default (4), 1..4 pins width (MLX_SERVE_QWEN4_GROUP_W64 overrides for tests).",
    },
    .{
        .name = "group_w128",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.GROUP_WIDTH_DEFAULT}),
        .min_int = step_kernels.GROUP_WIDTH_MIN,
        .max_int = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Per-request verify width for bucket 128 (65..128 requests) on hint8: 0 uses pack-family default (4), 1..4 pins width (MLX_SERVE_QWEN4_GROUP_W128 overrides for tests).",
    },
    .{
        .name = "group_w256",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.GROUP_WIDTH_DEFAULT}),
        .min_int = step_kernels.GROUP_WIDTH_MIN,
        .max_int = step_kernels.BatchGroupPolicy.GROUP_DRAFT_MAX_ROWS,
        .applies_to = &.{"hint8"},
        .help = "Per-request verify width for bucket 256 (129..256 requests) on hint8: 0 uses pack-family default (2), 1..4 pins width (MLX_SERVE_QWEN4_GROUP_W256 overrides for tests).",
    },
    .{
        .name = "group_auto_w",
        .kind = .boolean,
        .default_json = std.fmt.comptimePrint("{}", .{step_kernels.GROUP_AUTO_W_DEFAULT}),
        .applies_to = &.{"hint8"},
        .help = "Use online SplashGroupPlanner width selection instead of the static bucket table on hint8 (cannot combine with non-zero group_w2..group_w256; MLX_SERVE_QWEN4_GROUP_AUTO_W overrides for tests).",
    },
    .{
        .name = "group_ragged_pad",
        .kind = .boolean,
        .default_json = std.fmt.comptimePrint("{}", .{step_kernels.GROUP_RAGGED_PAD_DEFAULT}),
        .applies_to = &.{"hint8"},
        .help = "Right-pad ragged linear draft chains to uniform width with dummy token 0 on hint8 (acceptance stays clamped to true length; MLX_SERVE_QWEN4_GROUP_RAGGED_PAD overrides for tests).",
    },
    .{
        .name = "group_max_copy_w",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.GROUP_MAX_COPY_W_DEFAULT}),
        .min_int = step_kernels.GROUP_MAX_COPY_W_MIN,
        .max_int = step_kernels.GROUP_MAX_COPY_W_MAX,
        .applies_to = &.{"hint8"},
        .help = "Per-lane row budget for prompt/history copy drafts in a group round on hint8 (-1 = target width, 0 = uncap up to 8, 1..8 = explicit cap; MLX_SERVE_QWEN4_GROUP_MAX_COPY_W overrides for tests).",
    },
    .{
        .name = "h4l_unpack_min_m",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.HINT4L_UNPACK_MIN_M}),
        .min_int = 1,
        .max_int = std.math.maxInt(u32),
        .applies_to = &.{"hint8"},
        .help = "Minimum prompt tokens for HINT4L-G16 Coop/unpack prefill MoE on hint8 (HINT4v2 packs ignore this; MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M overrides for tests).",
    },
    .{
        .name = "h4l_inline_s1_max_m",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.HINT4L_INLINE_S1_MAX_M}),
        .min_int = 0,
        .max_int = step_kernels.HINT4L_INLINE_S1_MAX_M,
        .applies_to = &.{"hint8"},
        .help = "Maximum prompt tokens for inline 4-bit HINT4L-G16 Coop Stage-1 on hint8 (0 disables inline Stage-1; MLX_SERVE_QWEN4_H4L_INLINE_S1_MAX_M overrides for tests).",
    },
    .{
        .name = "h4l_inline_s2_max_m",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.HINT4L_INLINE_S2_MAX_M}),
        .min_int = 0,
        .max_int = step_kernels.HINT4L_INLINE_S2_MAX_M,
        .applies_to = &.{"hint8"},
        .help = "Maximum prompt tokens for inline 4-bit HINT4L-G16 Coop Stage-2 DET5 on hint8 (0 disables inline Stage-2; MLX_SERVE_QWEN4_H4L_INLINE_S2_MAX_M overrides for tests).",
    },
    .{
        .name = "q2_rerank_k",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{step_kernels.Q2_RERANK_K_DEFAULT}),
        .min_int = step_kernels.Q2_RERANK_K_MIN,
        .max_int = step_kernels.Q2_RERANK_K_MAX,
        .applies_to = &.{"hint8"},
        .help = "Candidate count for Q2-G64 + HINT8 Pass-2 rerank on hint8: 16 or 32 only (MLX_SERVE_QWEN4_Q2_RERANK_K overrides for tests).",
    },
    .{
        .name = "ngram_table",
        .kind = .path,
        .default_json = "\"\"",
        .applies_to = &.{ "hint8", "oq4e", "rdna_hint" },
        .help = "Optional external PLE n-gram table directory; relative paths resolve against model_dir (empty uses config.json or beside model_dir; MLX_SERVE_QWEN4_NGRAM_TABLE overrides for tests).",
    },
    .{
        .name = "mtp_quant",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(draft_options.MtpQuant.DEFAULT)}),
        .choices = enumChoiceNames(draft_options.MtpQuant),
        .applies_to = &.{ "hint8", "oq4e" },
        .help = "MTP drafter weight format at load: q4 (load-time BF16->Q4-G64) or bf16 (MLX_SERVE_QWEN4_MTP_Q4 overrides for tests).",
    },
    .{
        .name = "mtp_depth",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{draft_options.MTP_DEPTH_AUTO}),
        .min_int = draft_options.MIN_MTP_DEPTH,
        .max_int = draft_options.MAX_MTP_DEPTH,
        .applies_to = &.{ "hint8", "oq4e" },
        .help = std.fmt.comptimePrint("MTP speculative draft depth: {d} (route default: {d} on oq4e, 0 on hint8), 0 (off), or 1..{d} (MLX_SERVE_QWEN4_MTP_DEPTH overrides for tests).", .{ draft_options.MTP_DEPTH_AUTO, draft_options.OQ4E_MAX_DRAFTS, draft_options.MAX_MTP_DEPTH }),
    },
    .{
        .name = "dflash2_bits",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{draft_options.DFLASH2_BITS_DEFAULT}),
        .min_int = draft_options.DFLASH2_BITS_Q4,
        .max_int = draft_options.DFLASH2_BITS_BF16,
        .applies_to = &.{"hint8"},
        .help = "DFlash2 load-time weight bit width: 4 (Q4-G64) or 16 (BF16; MLX_SERVE_QWEN4_DFLASH2_BITS overrides for tests).",
    },
    .{
        .name = "dflash2_max_draft",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{draft_options.DFLASH2_MAX_DRAFT_DEFAULT}),
        .min_int = 0,
        .max_int = draft_options.DFLASH2_MAX_DRAFT_MAX,
        .applies_to = &.{ "hint8", "rdna_gguf" },
        .help = std.fmt.comptimePrint("Cap on draft tokens per DFlash2 round: 0 (drafter config.json default) or 1..{d} (MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT overrides for tests).", .{draft_options.DFLASH2_MAX_DRAFT_MAX}),
    },
    .{
        .name = "dflash2_tap",
        .kind = .choice,
        .default_json = std.fmt.comptimePrint("\"{s}\"", .{@tagName(draft_options.DFLASH2_TAP_DEFAULT)}),
        .choices = enumChoiceNames(spec_decode.DFlash2TapMode),
        .applies_to = &.{"hint8"},
        .help = "Trunk feature tap mode for DFlash2 conditioning (MLX_SERVE_QWEN4_DFLASH2_TAP overrides for tests).",
    },
    .{
        .name = "dflash2_layer_shift",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{draft_options.DFLASH2_LAYER_SHIFT_DEFAULT}),
        .min_int = draft_options.DFLASH2_LAYER_SHIFT_MIN,
        .max_int = draft_options.DFLASH2_LAYER_SHIFT_MAX,
        .applies_to = &.{ "hint8", "rdna_gguf" },
        .help = std.fmt.comptimePrint("Layer index shift applied to DFlash2 target_layer_ids ({d}..{d}; MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT overrides for tests).", .{ draft_options.DFLASH2_LAYER_SHIFT_MIN, draft_options.DFLASH2_LAYER_SHIFT_MAX }),
    },
    .{
        .name = "dflash2_tree_w",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{draft_options.DFLASH2_TREE_W_DEFAULT}),
        .min_int = draft_options.DFLASH2_TREE_W_MIN,
        .max_int = draft_options.DFLASH2_TREE_W_MAX,
        .applies_to = &.{"hint8"},
        .help = std.fmt.comptimePrint("Maximum candidate-selector tree nodes per DFlash2 round ({d}..{d}; MLX_SERVE_QWEN4_DFLASH2_TREE_W overrides for tests).", .{ draft_options.DFLASH2_TREE_W_MIN, draft_options.DFLASH2_TREE_W_MAX }),
    },
    .{
        .name = "dflash2_tree_max_ch",
        .kind = .integer,
        .default_json = std.fmt.comptimePrint("{d}", .{draft_options.DFLASH2_TREE_MAX_CH_DEFAULT}),
        .min_int = draft_options.DFLASH2_TREE_MAX_CH_MIN,
        .max_int = draft_options.DFLASH2_TREE_MAX_CH_MAX,
        .applies_to = &.{"hint8"},
        .help = std.fmt.comptimePrint("Maximum branching children per node in DFlash2 candidate-selector trees ({d}..{d}; MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH overrides for tests).", .{ draft_options.DFLASH2_TREE_MAX_CH_MIN, draft_options.DFLASH2_TREE_MAX_CH_MAX }),
    },
};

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

/// Normalized hardware backend kind owned by `gpu_device.probeBackendKind()`.
/// The device that is opened decides this value, never a compile flag or OS tag.
pub const BackendKind = enum {
    metal,
    cuda,
    rdna,
    cpu,

    pub fn name(self: BackendKind) []const u8 {
        return switch (self) {
            .metal => "metal",
            .cuda => "cuda",
            .rdna => "rdna",
            .cpu => "cpu",
        };
    }
};

/// Single-owner per-route serving settings derived from `ActiveRoute` (not from pack variants).
pub const RouteSettings = struct {
    /// Maximum concurrent requests served by this route through `engine_entry`.
    max_concurrent: u32,
    /// Full-attention KV cache storage format used by this route.
    kv_cache: KvCachePrecision,
    /// GDN recurrent state precision (`true` = F32, `false` = BF16).
    gdn_state_f32: bool,
};

pub const ActiveRoute = enum {
    hint8,
    oq4e,
    rdna_gguf,
    rdna_hint,

    pub fn name(self: ActiveRoute) []const u8 {
        return switch (self) {
            .hint8 => "hint8",
            .oq4e => "oq4e",
            .rdna_gguf => "rdna_gguf",
            .rdna_hint => "rdna_hint",
        };
    }

    /// Single owner of per-route serving settings (concurrency ceiling, KV format, GDN state dtype).
    pub fn settings(self: ActiveRoute) RouteSettings {
        return switch (self) {
            .hint8 => .{ .max_concurrent = MAX_CONCURRENT_LIMIT, .kv_cache = .bf16, .gdn_state_f32 = false },
            .oq4e => .{ .max_concurrent = MAX_CONCURRENT_LIMIT, .kv_cache = .bf16, .gdn_state_f32 = true },
            .rdna_gguf => .{ .max_concurrent = 1, .kv_cache = .bf16, .gdn_state_f32 = true },
            .rdna_hint => .{ .max_concurrent = 1, .kv_cache = .bf16, .gdn_state_f32 = true },
        };
    }

    pub fn maxConcurrent(self: ActiveRoute) u32 {
        return self.settings().max_concurrent;
    }

    /// Single owner for resolving requested concurrency against this route's ceiling.
    /// `requested == 0` resolves to `1`; when `clamp_to_route_max` is true, clamps to `maxConcurrent()`.
    pub fn effectiveMaxConcurrent(self: ActiveRoute, requested: u32, clamp_to_route_max: bool) u32 {
        const req: u32 = if (requested > 0) requested else 1;
        return if (clamp_to_route_max) @min(req, self.maxConcurrent()) else req;
    }
};

pub const PackFormat = enum {
    hint8,
    oq4e,
    rdna_gguf,
    unknown,
};

/// The smallest prefill chunk size and safe floor when no auto-chunk planner overrides `0`.
pub const DEFAULT_PREFILL_CHUNK: u32 = 512;

/// The sizes that auto-chunking (`prefill_chunk = 0`, default) tries, smallest first. A large chunk
/// reads a long prompt faster, but needs more scratch memory (`load_policy.choose`).
pub const PREFILL_CHUNKS = [_]u32{ DEFAULT_PREFILL_CHUNK, 2048, 4096, 8192, 18432 };

/// A chunk above the smallest one must leave this much of the memory limit free, because a running
/// server takes more memory than its load plan says. A first value (#314), not measured.
pub const PREFILL_CHUNK_RESERVE_BYTES: u64 = 1 << 30;

/// The largest chunk that a load plan picks if no memory limit is known.
pub const PREFILL_CHUNK_WITHOUT_LIMIT: u32 = 2048;

pub const PrefillRouter = enum {
    bf16,
    int8,

    pub fn parse(s: []const u8) ?PrefillRouter {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "int8")) return .int8;
        return null;
    }

    pub fn name(self: PrefillRouter) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .int8 => "int8",
        };
    }
};

pub const DEFAULT_PREFILL_ROUTER: PrefillRouter = .bf16;

/// What running answers get while new prompts are read (`serve.engine_options.prefill_interleave`).
pub const PrefillInterleave = enum {
    balanced,
    /// The order of the plugin `qwen4_hint8` on mlx-serve with `--prefill-decode-share 0`.
    burst,
};

pub const DEFAULT_PREFILL_INTERLEAVE: PrefillInterleave = .burst;

/// Orthogonal prefill compute/activation precision switch (`serve.engine_options.prefill_precision`).
pub const PrefillPrecision = enum {
    auto,
    bf16,
    int8,

    pub fn parse(s: []const u8) ?PrefillPrecision {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "int8")) return .int8;
        return null;
    }

    pub fn name(self: PrefillPrecision) []const u8 {
        return switch (self) {
            .auto => "auto",
            .bf16 => "bf16",
            .int8 => "int8",
        };
    }
};

/// Orthogonal full-attention KV cache storage format switch (`serve.engine_options.kv_cache`).
pub const KvCachePrecision = enum {
    auto,
    bf16,
    q8_5,

    pub fn parse(s: []const u8) ?KvCachePrecision {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "q8_5")) return .q8_5;
        return null;
    }

    pub fn name(self: KvCachePrecision) []const u8 {
        return switch (self) {
            .auto => "auto",
            .bf16 => "bf16",
            .q8_5 => "q8_5",
        };
    }
};

/// Orthogonal decode/attention precision path switch (`serve.engine_options.decode_precision`).
pub const DecodePrecision = enum {
    auto,
    bf16,
    int8,
    q4_0,

    pub fn parse(s: []const u8) ?DecodePrecision {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "int8")) return .int8;
        if (std.mem.eql(u8, s, "q4_0")) return .q4_0;
        return null;
    }

    pub fn name(self: DecodePrecision) []const u8 {
        return switch (self) {
            .auto => "auto",
            .bf16 => "bf16",
            .int8 => "int8",
            .q4_0 => "q4_0",
        };
    }
};

/// Usable Apple Silicon SLC ceiling for DET5 atomic scatter (`coop_y2_acc = M * H * 4B`).
/// Diagnostic helpers only — NEVER silently clamp a recipe's `prefill_chunk` (e.g. M5 Ultra
/// `prefill_chunk: 18432` runs 16K prompts in a single chunk with 1x weight reads).
pub const DET5_SLC_BUDGET_BYTES: u64 = 80 * 1024 * 1024;

pub fn det5CoopY2AccBytes(tokens: u32, hidden_size: u32) u64 {
    return @as(u64, tokens) * @as(u64, hidden_size) * @sizeOf(i32);
}

pub fn det5CoopY2AccOverflowsSlc(tokens: u32, hidden_size: u32) bool {
    return det5CoopY2AccBytes(tokens, hidden_size) > DET5_SLC_BUDGET_BYTES;
}

/// Recipe/CLI multi-request group, width-planning, HINT4L MoE, and Q2 rerank engine options.
/// Each `null` field falls back to the single-owner default in `step_kernels.resolveGroupOptions`.
pub const GroupEngineOptions = struct {
    rows: ?u32 = null,
    draft_rows: ?u32 = null,
    draft_requests: ?u32 = null,
    dense: ?step_kernels.GroupDense = null,
    hc: ?bool = null,
    experts: ?step_kernels.GroupExperts = null,
    q2_head: ?bool = null,
    gdn_quant: ?bool = null,
    bucket_widths: [step_kernels.GROUP_WIDTH_BUCKETS]?u32 = @splat(null),
    auto_w: ?bool = null,
    ragged_pad: ?bool = null,
    max_copy_w: ?i32 = null,
    h4l_unpack_min_m: ?u32 = null,
    h4l_inline_s1_max_m: ?u32 = null,
    h4l_inline_s2_max_m: ?u32 = null,
    q2_rerank_k: ?u32 = null,

    const BUCKET_KEY_NAMES = [step_kernels.GROUP_WIDTH_BUCKETS][]const u8{
        "group_w2", "group_w4", "group_w8", "group_w16", "group_w32", "group_w64", "group_w128", "group_w256",
    };

    fn appendKey(buf: []u8, pos: *usize, any: *bool, key: []const u8) void {
        const sep: []const u8 = if (any.*) ", " else "";
        const piece = std.fmt.bufPrint(buf[pos.*..], "{s}engine_options.{s}", .{ sep, key }) catch return;
        pos.* += piece.len;
        any.* = true;
    }

    /// Formats the names of any explicitly set `engine_options.<key>` fields in `self` (for open-time
    /// off-route ignore logging, e.g. `oQ4e`). Returns empty slice when none are set.
    pub fn formatSetKeys(self: GroupEngineOptions, buf: []u8) []const u8 {
        var pos: usize = 0;
        var any = false;
        if (self.rows != null) appendKey(buf, &pos, &any, "group_rows");
        if (self.draft_rows != null) appendKey(buf, &pos, &any, "group_draft_rows");
        if (self.draft_requests != null) appendKey(buf, &pos, &any, "group_draft_requests");
        if (self.dense != null) appendKey(buf, &pos, &any, "group_dense");
        if (self.hc != null) appendKey(buf, &pos, &any, "group_hc");
        if (self.experts != null) appendKey(buf, &pos, &any, "group_experts");
        if (self.q2_head != null) appendKey(buf, &pos, &any, "group_q2_head");
        if (self.gdn_quant != null) appendKey(buf, &pos, &any, "group_gdn_quant");
        for (self.bucket_widths, BUCKET_KEY_NAMES) |w, name| {
            if (w != null) appendKey(buf, &pos, &any, name);
        }
        if (self.auto_w != null) appendKey(buf, &pos, &any, "group_auto_w");
        if (self.ragged_pad != null) appendKey(buf, &pos, &any, "group_ragged_pad");
        if (self.max_copy_w != null) appendKey(buf, &pos, &any, "group_max_copy_w");
        if (self.h4l_unpack_min_m != null) appendKey(buf, &pos, &any, "h4l_unpack_min_m");
        if (self.h4l_inline_s1_max_m != null) appendKey(buf, &pos, &any, "h4l_inline_s1_max_m");
        if (self.h4l_inline_s2_max_m != null) appendKey(buf, &pos, &any, "h4l_inline_s2_max_m");
        if (self.q2_rerank_k != null) appendKey(buf, &pos, &any, "q2_rerank_k");
        return buf[0..pos];
    }

    /// Formats any explicitly set `engine_options.h4l_*` keys (for open-time ignore logging on non-HINT4L packs).
    pub fn formatH4lSetKeys(self: GroupEngineOptions, buf: []u8) []const u8 {
        var pos: usize = 0;
        var any = false;
        if (self.h4l_unpack_min_m != null) appendKey(buf, &pos, &any, "h4l_unpack_min_m");
        if (self.h4l_inline_s1_max_m != null) appendKey(buf, &pos, &any, "h4l_inline_s1_max_m");
        if (self.h4l_inline_s2_max_m != null) appendKey(buf, &pos, &any, "h4l_inline_s2_max_m");
        return buf[0..pos];
    }

    /// Formats any explicitly set group-draft planning keys (`group_auto_w`, `group_ragged_pad`,
    /// `group_max_copy_w`, `group_w2..group_w256`) for open-time ignore logging when group drafting is inactive.
    pub fn formatGroupDraftPlanningSetKeys(self: GroupEngineOptions, buf: []u8) []const u8 {
        var pos: usize = 0;
        var any = false;
        if (self.auto_w != null) appendKey(buf, &pos, &any, "group_auto_w");
        if (self.ragged_pad != null) appendKey(buf, &pos, &any, "group_ragged_pad");
        if (self.max_copy_w != null) appendKey(buf, &pos, &any, "group_max_copy_w");
        for (self.bucket_widths, BUCKET_KEY_NAMES) |w, name| {
            if (w != null) appendKey(buf, &pos, &any, name);
        }
        return buf[0..pos];
    }

    /// Formats any explicitly set non-zero `engine_options.group_wN` whose bucket cannot be reached
    /// at the opened `max_concurrent` (i.e. `minLanesForBucket(bucket) > max_concurrent`).
    pub fn formatGroupWidthsAboveMaxConcurrent(self: GroupEngineOptions, buf: []u8, max_concurrent: u32) []const u8 {
        var pos: usize = 0;
        var any = false;
        for (self.bucket_widths, BUCKET_KEY_NAMES, 0..) |w_opt, name, i| {
            if (w_opt) |w| {
                if (w > 0 and step_kernels.minLanesForBucketIndex(i) > max_concurrent) {
                    appendKey(buf, &pos, &any, name);
                }
            }
        }
        return buf[0..pos];
    }
};

pub const EngineOptions = struct {
    route: RequestedRoute = .auto,
    /// Optional prefill chunk size from `serve.engine_options.prefill_chunk` / `--engine-options`.
    /// `null` (default, or explicit `0`) enables auto-chunking across the active backend's load plan.
    prefill_chunk: ?u32 = null,
    /// Where the PLE table lives; `planOpen` resolves `auto`.
    ple_mode: ple_storage.PleModeOption = .auto,
    /// Optional in-process PLE hot-row cache ceiling in MiB (`0` disables the cache; default `256` MiB in `cached` mode).
    ple_cache_mb: ?u32 = null,
    /// Optional prefill router precision from `serve.engine_options.prefill_router` / `--engine-options`.
    /// Applies to `routes/hint8` (HINT8 and HINT4L packs); defaults to `bf16` (`int8` is the override).
    prefill_router: ?PrefillRouter = null,
    prefill_interleave: PrefillInterleave = DEFAULT_PREFILL_INTERLEAVE,
    /// Orthogonal precision switches (`auto` preserves each pack's canonical default; explicit
    /// non-`auto` values are validated fail-closed by `DecoderProfile.validatePrecisionOptions`).
    prefill_precision: PrefillPrecision = .auto,
    kv_cache: KvCachePrecision = .auto,
    decode_precision: DecodePrecision = .auto,
    /// Optional DFlash2 draft model directory from `serve.engine_options.draft_model` / `--engine-options`.
    /// Relative paths resolve against the model folder (`model_dir`). Empty string `""` or `null`
    /// disables DFlash2. Owned by `allocator` when non-null; release with `deinit`.
    draft_model: ?[]u8 = null,
    /// Optional cap on the drafter's KV/attention window in tokens (`0` or `null` uses the
    /// drafter's configured window; larger values cap at that window via `resolveDrafterWindow`).
    drafter_window: ?u32 = null,
    /// Keep the last conversation for its next turn (#80). False also gives its memory back.
    prompt_reuse: bool = true,
    /// Diagnostic: optional output path for `MSLGT001` prompt-logits dump (`qsrv --prompt-logits-dump`).
    /// Owned by `allocator` when non-null; release with `deinit`.
    prompt_logits_dump: ?[]u8 = null,
    /// Test only: the rows of the dump come from decode steps for this many requests. 0: off.
    prompt_logits_group: u32 = 0,
    /// Diagnostic: print one numeric-only trace line per prompt-copy round (off by default).
    copy_trace: bool = false,
    /// Multi-request group options from recipe `serve.engine_options` / CLI `--engine-options`.
    group: GroupEngineOptions = .{},
    /// Model/load and MTP/DFlash2 drafting options from recipe `serve.engine_options` / CLI `--engine-options`.
    draft: draft_options.DraftEngineOptions = .{},

    pub fn deinit(self: *EngineOptions, allocator: Allocator) void {
        if (self.draft_model) |dm| allocator.free(dm);
        self.draft_model = null;
        if (self.prompt_logits_dump) |dp| allocator.free(dp);
        self.prompt_logits_dump = null;
        self.draft.deinit(allocator);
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
    InvalidDrafterWindowValue,
    InvalidPromptLogitsDumpValue,
    InvalidPromptLogitsGroupValue,
    InvalidCopyTraceValue,
    InvalidPrefillRouterValue,
    InvalidPrefillInterleaveValue,
    InvalidPromptReuseValue,
    InvalidPrefillPrecisionValue,
    InvalidKvCacheValue,
    InvalidDecodePrecisionValue,
    InvalidGroupRowsValue,
    InvalidGroupDraftRowsValue,
    InvalidGroupDraftRequestsValue,
    InvalidGroupDenseValue,
    InvalidGroupHcValue,
    InvalidGroupExpertsValue,
    InvalidGroupQ2HeadValue,
    InvalidGroupGdnQuantValue,
    InvalidGroupWidthValue,
    InvalidGroupAutoWValue,
    InvalidGroupRaggedPadValue,
    InvalidGroupMaxCopyWValue,
    InvalidH4lUnpackMinMValue,
    InvalidH4lInlineS1MaxMValue,
    InvalidH4lInlineS2MaxMValue,
    InvalidQ2RerankKValue,
    InvalidNgramTableValue,
    InvalidMtpQuantValue,
    InvalidMtpDepthValue,
    InvalidDFlash2BitsValue,
    InvalidDFlash2MaxDraftValue,
    InvalidDFlash2TapValue,
    InvalidDFlash2LayerShiftValue,
    InvalidDFlash2TreeWValue,
    InvalidDFlash2TreeMaxChValue,
    OutOfMemory,
};

/// Formats the `router=...` field for the engine startup line so operators always see the
/// actual router precision used, including when `prefill_router=int8` is passed on a route
/// that always uses BF16 router scores.
pub fn formatRouterStartup(active: ActiveRoute, requested: ?PrefillRouter, buf: []u8) []const u8 {
    return switch (active) {
        .hint8 => (requested orelse DEFAULT_PREFILL_ROUTER).name(),
        .oq4e, .rdna_gguf, .rdna_hint => if (requested == .int8)
            std.fmt.bufPrint(buf, "bf16 (prefill_router=int8 does not apply to {s})", .{active.name()}) catch "bf16"
        else
            "bf16",
    };
}

pub const ResolveError = error{
    RoutePackMismatch,
    UnsupportedPackFormat,
    UnsupportedBackend,
};

/// Resolves the effective prefill chunk size from an optional requested chunk and `context_window`.
/// `null` (auto) starts at `DEFAULT_PREFILL_CHUNK` (`512`), and `load_policy.choose` may take a larger one. A chunk
/// larger than `context_window` is clamped to `context_window` (never refused as an error).
pub fn resolvePrefillChunk(requested: ?u32, context_window: u32) u32 {
    const raw = requested orelse DEFAULT_PREFILL_CHUNK;
    const ctx = @max(context_window, 1);
    return @min(raw, ctx);
}

/// Resolves the effective drafter KV/attention window from an optional user cap
/// (`serve.engine_options.drafter_window`), refusing any positive value strictly below
/// `min_window` (the drafter's block length) fail-closed.
/// `null` (omitted or `0`) keeps `config_window` unchanged; any value `>= min_window` caps at
/// `@min(requested, config_window)`.
pub fn resolveDrafterWindowChecked(
    requested: ?u32,
    config_window: u32,
    min_window: u32,
) error{InvalidDrafterWindowValue}!u32 {
    const req = requested orelse return config_window;
    if (req == 0) return config_window;
    if (req < min_window) return error.InvalidDrafterWindowValue;
    return @min(req, config_window);
}

/// Formats the refusal message when `drafter_window` is non-zero and smaller than the drafter's
/// block length (`min_window`), naming the option, the supplied value, and the smallest allowed value.
pub fn formatDrafterWindowTooSmall(buf: []u8, requested: u32, min_window: u32) []const u8 {
    return std.fmt.bufPrint(
        buf,
        "qwen4: drafter_window={d} is smaller than the drafter's block length (minimum allowed: {d}, or 0 for the drafter's default)",
        .{ requested, min_window },
    ) catch "qwen4: drafter_window is smaller than the drafter's block length";
}

/// Unchecked convenience cap for callers without a block-length floor (`min_window = 1`).
pub fn resolveDrafterWindow(requested: ?u32, config_window: u32) u32 {
    return resolveDrafterWindowChecked(requested, config_window, 1) catch unreachable;
}

/// Prompt rows from `pos` to the end of its chunk. Chunks end at multiples of `chunk`, also for a prompt that
/// is not read from its start, so that it has the steps of one that is.
pub fn rowsInChunk(pos: u32, chunk: u32) u32 {
    return chunk - pos % chunk;
}

/// Resolves an optional `draft_model` option string against `model_dir` (#482).
/// Delegates to `pack_fs.resolveDraftModelDir`: empty/whitespace returns `null`; paths with `/` or
/// `.`/`..` resolve lexically against `model_dir`; a plain folder name checks inside `model_dir`
/// first and then directly beside `model_dir` (matching `pack_fs.openPleTable`).
pub fn resolveDraftModelPath(
    allocator: Allocator,
    model_dir: []const u8,
    raw_draft_model: ?[]const u8,
) Allocator.Error!?[]u8 {
    return pack_fs.resolveDraftModelDir(allocator, model_dir, raw_draft_model);
}

fn setDiagForKey(diag: *options_schema.OptionsDiagnostic, name: []const u8, comptime fmt: []const u8, args: anytype) void {
    diag.set(fmt, args);
    diag.key_len = @min(name.len, diag.key_buf.len);
    @memcpy(diag.key_buf[0..diag.key_len], name[0..diag.key_len]);
}

/// Parses `Open.options_json` strictly through `options_schema.validateOptionsJsonSpecs`
/// against `ENGINE_OPTIONS` (single source of truth for schema export and runtime validation).
/// Fails closed on malformed JSON, non-object JSON, unknown keys, wrong types, invalid choices,
/// or out-of-range integers. When `diag_out` is provided, populates it with the key name and
/// allowed values/bounds on refusal.
pub fn parseOptionsJsonWithDiag(
    allocator: Allocator,
    raw: []const u8,
    diag_out: ?*options_schema.OptionsDiagnostic,
) ParseError!EngineOptions {
    if (diag_out) |d| {
        d.len = 0;
        d.key_len = 0;
    }
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return .{};

    var local_diag: options_schema.OptionsDiagnostic = .{};
    const diag = diag_out orelse &local_diag;
    options_schema.validateOptionsJsonSpecs(allocator, &ENGINE_OPTIONS, trimmed, diag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidOptions => {
            const bad_key = diag.key();
            if (bad_key.len == 0) return error.InvalidOptionsJson;
            if (std.mem.eql(u8, bad_key, "route")) return error.InvalidRouteValue;
            if (std.mem.eql(u8, bad_key, "prefill_chunk")) return error.InvalidPrefillChunkValue;
            if (std.mem.eql(u8, bad_key, "prefill_router")) return error.InvalidPrefillRouterValue;
            if (std.mem.eql(u8, bad_key, "prefill_interleave")) return error.InvalidPrefillInterleaveValue;
            if (std.mem.eql(u8, bad_key, "prefill_precision")) return error.InvalidPrefillPrecisionValue;
            if (std.mem.eql(u8, bad_key, "kv_cache")) return error.InvalidKvCacheValue;
            if (std.mem.eql(u8, bad_key, "decode_precision")) return error.InvalidDecodePrecisionValue;
            if (std.mem.eql(u8, bad_key, "ple_mode")) return error.InvalidPleModeValue;
            if (std.mem.eql(u8, bad_key, "ple_cache_mb")) return error.InvalidPleCacheMbValue;
            if (std.mem.eql(u8, bad_key, "draft_model")) return error.InvalidDraftModelValue;
            if (std.mem.eql(u8, bad_key, "drafter_window")) return error.InvalidDrafterWindowValue;
            if (std.mem.eql(u8, bad_key, "prompt_logits_dump")) return error.InvalidPromptLogitsDumpValue;
            if (std.mem.eql(u8, bad_key, "prompt_logits_group")) return error.InvalidPromptLogitsGroupValue;
            if (std.mem.eql(u8, bad_key, "prompt_reuse")) return error.InvalidPromptReuseValue;
            if (std.mem.eql(u8, bad_key, "copy_trace")) return error.InvalidCopyTraceValue;
            if (std.mem.eql(u8, bad_key, "group_rows")) return error.InvalidGroupRowsValue;
            if (std.mem.eql(u8, bad_key, "group_draft_rows")) return error.InvalidGroupDraftRowsValue;
            if (std.mem.eql(u8, bad_key, "group_draft_requests")) return error.InvalidGroupDraftRequestsValue;
            if (std.mem.eql(u8, bad_key, "group_dense")) return error.InvalidGroupDenseValue;
            if (std.mem.eql(u8, bad_key, "group_hc")) return error.InvalidGroupHcValue;
            if (std.mem.eql(u8, bad_key, "group_experts")) return error.InvalidGroupExpertsValue;
            if (std.mem.eql(u8, bad_key, "group_q2_head")) return error.InvalidGroupQ2HeadValue;
            if (std.mem.eql(u8, bad_key, "group_gdn_quant")) return error.InvalidGroupGdnQuantValue;
            if (std.mem.eql(u8, bad_key, "group_w2") or
                std.mem.eql(u8, bad_key, "group_w4") or
                std.mem.eql(u8, bad_key, "group_w8") or
                std.mem.eql(u8, bad_key, "group_w16") or
                std.mem.eql(u8, bad_key, "group_w32") or
                std.mem.eql(u8, bad_key, "group_w64") or
                std.mem.eql(u8, bad_key, "group_w128") or
                std.mem.eql(u8, bad_key, "group_w256")) return error.InvalidGroupWidthValue;
            if (std.mem.eql(u8, bad_key, "group_auto_w")) return error.InvalidGroupAutoWValue;
            if (std.mem.eql(u8, bad_key, "group_ragged_pad")) return error.InvalidGroupRaggedPadValue;
            if (std.mem.eql(u8, bad_key, "group_max_copy_w")) return error.InvalidGroupMaxCopyWValue;
            if (std.mem.eql(u8, bad_key, "h4l_unpack_min_m")) return error.InvalidH4lUnpackMinMValue;
            if (std.mem.eql(u8, bad_key, "h4l_inline_s1_max_m")) return error.InvalidH4lInlineS1MaxMValue;
            if (std.mem.eql(u8, bad_key, "h4l_inline_s2_max_m")) return error.InvalidH4lInlineS2MaxMValue;
            if (std.mem.eql(u8, bad_key, "q2_rerank_k")) return error.InvalidQ2RerankKValue;
            if (std.mem.eql(u8, bad_key, "ngram_table")) return error.InvalidNgramTableValue;
            if (std.mem.eql(u8, bad_key, "mtp_quant")) return error.InvalidMtpQuantValue;
            if (std.mem.eql(u8, bad_key, "mtp_depth")) return error.InvalidMtpDepthValue;
            if (std.mem.eql(u8, bad_key, "dflash2_bits")) return error.InvalidDFlash2BitsValue;
            if (std.mem.eql(u8, bad_key, "dflash2_max_draft")) return error.InvalidDFlash2MaxDraftValue;
            if (std.mem.eql(u8, bad_key, "dflash2_tap")) return error.InvalidDFlash2TapValue;
            if (std.mem.eql(u8, bad_key, "dflash2_layer_shift")) return error.InvalidDFlash2LayerShiftValue;
            if (std.mem.eql(u8, bad_key, "dflash2_tree_w")) return error.InvalidDFlash2TreeWValue;
            if (std.mem.eql(u8, bad_key, "dflash2_tree_max_ch")) return error.InvalidDFlash2TreeMaxChValue;
            return error.UnknownOptionKey;
        },
    };

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidOptionsJson,
    };
    defer parsed.deinit();

    const obj = parsed.value.object;
    var opts: EngineOptions = .{};
    errdefer opts.deinit(allocator);
    var it = obj.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        const v = entry.value_ptr.*;
        if (std.mem.eql(u8, k, "route")) {
            opts.route = RequestedRoute.parse(v.string) orelse return error.InvalidRouteValue;
        } else if (std.mem.eql(u8, k, "prefill_chunk")) {
            const chunk = std.math.cast(u32, v.integer) orelse return error.InvalidPrefillChunkValue;
            opts.prefill_chunk = if (chunk == 0) null else chunk;
        } else if (std.mem.eql(u8, k, "ple_mode")) {
            opts.ple_mode = ple_storage.PleModeOption.parse(v.string) orelse return error.InvalidPleModeValue;
        } else if (std.mem.eql(u8, k, "ple_cache_mb")) {
            opts.ple_cache_mb = std.math.cast(u32, v.integer) orelse return error.InvalidPleCacheMbValue;
        } else if (std.mem.eql(u8, k, "prefill_router")) {
            opts.prefill_router = PrefillRouter.parse(v.string) orelse return error.InvalidPrefillRouterValue;
        } else if (std.mem.eql(u8, k, "prefill_interleave")) {
            opts.prefill_interleave = std.meta.stringToEnum(PrefillInterleave, v.string) orelse return error.InvalidPrefillInterleaveValue;
        } else if (std.mem.eql(u8, k, "prefill_precision")) {
            opts.prefill_precision = PrefillPrecision.parse(v.string) orelse return error.InvalidPrefillPrecisionValue;
        } else if (std.mem.eql(u8, k, "kv_cache")) {
            opts.kv_cache = KvCachePrecision.parse(v.string) orelse return error.InvalidKvCacheValue;
        } else if (std.mem.eql(u8, k, "decode_precision")) {
            opts.decode_precision = DecodePrecision.parse(v.string) orelse return error.InvalidDecodePrecisionValue;
        } else if (std.mem.eql(u8, k, "draft_model")) {
            if (opts.draft_model) |old| {
                allocator.free(old);
                opts.draft_model = null;
            }
            const dm_trim = std.mem.trim(u8, v.string, " \t\r\n");
            if (dm_trim.len > 0) {
                opts.draft_model = try allocator.dupe(u8, dm_trim);
            }
        } else if (std.mem.eql(u8, k, "drafter_window")) {
            const win = std.math.cast(u32, v.integer) orelse return error.InvalidDrafterWindowValue;
            opts.drafter_window = if (win == 0) null else win;
        } else if (std.mem.eql(u8, k, "prompt_reuse")) {
            opts.prompt_reuse = v.bool;
        } else if (std.mem.eql(u8, k, "prompt_logits_dump")) {
            if (v.string.len == 0) {
                setDiagForKey(diag, k, "engine option \"prompt_logits_dump\" must be a non-empty path string", .{});
                return error.InvalidPromptLogitsDumpValue;
            }
            if (opts.prompt_logits_dump) |old| {
                allocator.free(old);
                opts.prompt_logits_dump = null;
            }
            opts.prompt_logits_dump = try allocator.dupe(u8, v.string);
        } else if (std.mem.eql(u8, k, "prompt_logits_group")) {
            opts.prompt_logits_group = std.math.cast(u32, v.integer) orelse return error.InvalidPromptLogitsGroupValue;
        } else if (std.mem.eql(u8, k, "copy_trace")) {
            opts.copy_trace = v.bool;
        } else if (std.mem.eql(u8, k, "group_rows")) {
            opts.group.rows = std.math.cast(u32, v.integer) orelse return error.InvalidGroupRowsValue;
        } else if (std.mem.eql(u8, k, "group_draft_rows")) {
            opts.group.draft_rows = std.math.cast(u32, v.integer) orelse return error.InvalidGroupDraftRowsValue;
        } else if (std.mem.eql(u8, k, "group_draft_requests")) {
            opts.group.draft_requests = std.math.cast(u32, v.integer) orelse return error.InvalidGroupDraftRequestsValue;
        } else if (std.mem.eql(u8, k, "group_dense")) {
            opts.group.dense = step_kernels.GroupDense.parseName(v.string) orelse return error.InvalidGroupDenseValue;
        } else if (std.mem.eql(u8, k, "group_hc")) {
            opts.group.hc = v.bool;
        } else if (std.mem.eql(u8, k, "group_experts")) {
            opts.group.experts = step_kernels.GroupExperts.parseName(v.string) orelse return error.InvalidGroupExpertsValue;
        } else if (std.mem.eql(u8, k, "group_q2_head")) {
            opts.group.q2_head = v.bool;
        } else if (std.mem.eql(u8, k, "group_gdn_quant")) {
            opts.group.gdn_quant = v.bool;
        } else if (std.mem.eql(u8, k, "group_w2")) {
            opts.group.bucket_widths[0] = std.math.cast(u32, v.integer) orelse return error.InvalidGroupWidthValue;
        } else if (std.mem.eql(u8, k, "group_w4")) {
            opts.group.bucket_widths[1] = std.math.cast(u32, v.integer) orelse return error.InvalidGroupWidthValue;
        } else if (std.mem.eql(u8, k, "group_w8")) {
            opts.group.bucket_widths[2] = std.math.cast(u32, v.integer) orelse return error.InvalidGroupWidthValue;
        } else if (std.mem.eql(u8, k, "group_w16")) {
            opts.group.bucket_widths[3] = std.math.cast(u32, v.integer) orelse return error.InvalidGroupWidthValue;
        } else if (std.mem.eql(u8, k, "group_w32")) {
            opts.group.bucket_widths[4] = std.math.cast(u32, v.integer) orelse return error.InvalidGroupWidthValue;
        } else if (std.mem.eql(u8, k, "group_w64")) {
            opts.group.bucket_widths[5] = std.math.cast(u32, v.integer) orelse return error.InvalidGroupWidthValue;
        } else if (std.mem.eql(u8, k, "group_w128")) {
            opts.group.bucket_widths[6] = std.math.cast(u32, v.integer) orelse return error.InvalidGroupWidthValue;
        } else if (std.mem.eql(u8, k, "group_w256")) {
            opts.group.bucket_widths[7] = std.math.cast(u32, v.integer) orelse return error.InvalidGroupWidthValue;
        } else if (std.mem.eql(u8, k, "group_auto_w")) {
            opts.group.auto_w = v.bool;
        } else if (std.mem.eql(u8, k, "group_ragged_pad")) {
            opts.group.ragged_pad = v.bool;
        } else if (std.mem.eql(u8, k, "group_max_copy_w")) {
            opts.group.max_copy_w = std.math.cast(i32, v.integer) orelse return error.InvalidGroupMaxCopyWValue;
        } else if (std.mem.eql(u8, k, "h4l_unpack_min_m")) {
            opts.group.h4l_unpack_min_m = std.math.cast(u32, v.integer) orelse return error.InvalidH4lUnpackMinMValue;
        } else if (std.mem.eql(u8, k, "h4l_inline_s1_max_m")) {
            opts.group.h4l_inline_s1_max_m = std.math.cast(u32, v.integer) orelse return error.InvalidH4lInlineS1MaxMValue;
        } else if (std.mem.eql(u8, k, "h4l_inline_s2_max_m")) {
            opts.group.h4l_inline_s2_max_m = std.math.cast(u32, v.integer) orelse return error.InvalidH4lInlineS2MaxMValue;
        } else if (std.mem.eql(u8, k, "q2_rerank_k")) {
            const k_val = std.math.cast(u32, v.integer) orelse return error.InvalidQ2RerankKValue;
            if (k_val != step_kernels.Q2_RERANK_K_MIN and k_val != step_kernels.Q2_RERANK_K_MAX) {
                setDiagForKey(diag, k, "engine option \"q2_rerank_k\" must be 16 or 32", .{});
                return error.InvalidQ2RerankKValue;
            }
            opts.group.q2_rerank_k = k_val;
        } else if (std.mem.eql(u8, k, "ngram_table")) {
            if (opts.draft.ngram_table) |old| {
                allocator.free(old);
                opts.draft.ngram_table = null;
            }
            const nt_trim = std.mem.trim(u8, v.string, " \t\r\n");
            if (nt_trim.len > 0) {
                opts.draft.ngram_table = try allocator.dupe(u8, nt_trim);
            }
        } else if (std.mem.eql(u8, k, "mtp_quant")) {
            opts.draft.mtp_quant = draft_options.MtpQuant.parseName(v.string) orelse return error.InvalidMtpQuantValue;
        } else if (std.mem.eql(u8, k, "mtp_depth")) {
            opts.draft.mtp_depth = std.math.cast(i32, v.integer) orelse return error.InvalidMtpDepthValue;
        } else if (std.mem.eql(u8, k, "dflash2_bits")) {
            const bits = std.math.cast(u32, v.integer) orelse return error.InvalidDFlash2BitsValue;
            if (bits != draft_options.DFLASH2_BITS_Q4 and bits != draft_options.DFLASH2_BITS_BF16) {
                setDiagForKey(diag, k, "engine option \"dflash2_bits\" must be 4 or 16 (got {d})", .{bits});
                return error.InvalidDFlash2BitsValue;
            }
            opts.draft.dflash2_bits = bits;
        } else if (std.mem.eql(u8, k, "dflash2_max_draft")) {
            opts.draft.dflash2_max_draft = std.math.cast(u32, v.integer) orelse return error.InvalidDFlash2MaxDraftValue;
        } else if (std.mem.eql(u8, k, "dflash2_tap")) {
            opts.draft.dflash2_tap = std.meta.stringToEnum(spec_decode.DFlash2TapMode, v.string) orelse return error.InvalidDFlash2TapValue;
        } else if (std.mem.eql(u8, k, "dflash2_layer_shift")) {
            opts.draft.dflash2_layer_shift = std.math.cast(i32, v.integer) orelse return error.InvalidDFlash2LayerShiftValue;
        } else if (std.mem.eql(u8, k, "dflash2_tree_w")) {
            opts.draft.dflash2_tree_w = std.math.cast(u32, v.integer) orelse return error.InvalidDFlash2TreeWValue;
        } else if (std.mem.eql(u8, k, "dflash2_tree_max_ch")) {
            opts.draft.dflash2_tree_max_ch = std.math.cast(u32, v.integer) orelse return error.InvalidDFlash2TreeMaxChValue;
        } else {
            return error.UnknownOptionKey;
        }
    }
    return opts;
}

/// Parses `Open.options_json` strictly (fail-closed on malformed JSON, non-object JSON,
/// unknown keys, invalid values, or out-of-range integers).
pub fn parseOptionsJson(allocator: Allocator, raw: []const u8) ParseError!EngineOptions {
    return parseOptionsJsonWithDiag(allocator, raw, null);
}

pub const RouteRow = struct {
    pack: PackFormat,
    backend: BackendKind,
    requested: RequestedRoute,
    active: ActiveRoute,
};

/// Single-owner dispatch matrix mapping `(PackFormat, BackendKind, RequestedRoute)` to `ActiveRoute`.
/// Each backend lane adds its own rows here together with its executor rather than adding a second
/// decider in `vtable.zig` or `engine_entry.zig`.
/// `.cpu` rows serve host tests without a GPU (`gpu_device.isHostTestWithoutGpu()`).
pub const ROUTE_MATRIX = [_]RouteRow{
    .{ .pack = .hint8, .backend = .metal, .requested = .auto, .active = .hint8 },
    .{ .pack = .hint8, .backend = .metal, .requested = .hint8, .active = .hint8 },
    .{ .pack = .hint8, .backend = .rdna, .requested = .auto, .active = .rdna_hint },
    .{ .pack = .hint8, .backend = .rdna, .requested = .hint8, .active = .rdna_hint },
    .{ .pack = .hint8, .backend = .cpu, .requested = .auto, .active = .hint8 },
    .{ .pack = .hint8, .backend = .cpu, .requested = .hint8, .active = .hint8 },
    .{ .pack = .oq4e, .backend = .metal, .requested = .auto, .active = .oq4e },
    .{ .pack = .oq4e, .backend = .metal, .requested = .oq4e, .active = .oq4e },
    .{ .pack = .oq4e, .backend = .cpu, .requested = .auto, .active = .oq4e },
    .{ .pack = .oq4e, .backend = .cpu, .requested = .oq4e, .active = .oq4e },
    .{ .pack = .rdna_gguf, .backend = .rdna, .requested = .auto, .active = .rdna_gguf },
    .{ .pack = .rdna_gguf, .backend = .rdna, .requested = .rdna_gguf, .active = .rdna_gguf },
    .{ .pack = .rdna_gguf, .backend = .cpu, .requested = .auto, .active = .rdna_gguf },
    .{ .pack = .rdna_gguf, .backend = .cpu, .requested = .rdna_gguf, .active = .rdna_gguf },
};

fn isRequestedCompatibleWithPack(requested: RequestedRoute, pack: PackFormat) bool {
    return switch (pack) {
        .hint8 => requested == .auto or requested == .hint8,
        .oq4e => requested == .auto or requested == .oq4e,
        .rdna_gguf => requested == .auto or requested == .rdna_gguf,
        .unknown => false,
    };
}

/// Resolves the active execution route given the requested route, detected pack format, and
/// active hardware backend (`gpu_device.probeBackendKind()`).
/// Never silently falls back when an explicit route pin or backend disagrees with the pack.
pub fn resolveRoute(requested: RequestedRoute, pack: PackFormat, backend: BackendKind) ResolveError!ActiveRoute {
    if (pack == .unknown) return error.UnsupportedPackFormat;
    if (!isRequestedCompatibleWithPack(requested, pack)) return error.RoutePackMismatch;
    for (ROUTE_MATRIX) |row| {
        if (row.pack == pack and row.backend == backend and row.requested == requested) {
            return row.active;
        }
    }
    return error.UnsupportedBackend;
}

/// The refusal text for a pair that `resolveRoute` refuses: the route, the pack format and what to use instead.
pub fn mismatchReason(requested: RequestedRoute, pack: PackFormat) []const u8 {
    return switch (pack) {
        .hint8 => switch (requested) {
            .oq4e => "qwen4: route=oq4e refused HINT8/HINT4L/HINT4v2 pack (use --variant hint8, or route=auto)",
            .rdna_gguf => "qwen4: route=rdna_gguf refused HINT8/HINT4L/HINT4v2 pack (AMD GPUs need a GGUF pack; on a Mac use --variant hint8)",
            else => "qwen4: unexpected route resolution error",
        },
        .oq4e => switch (requested) {
            .hint8 => "qwen4: route=hint8 refused oQ4e/BF16 pack (use --variant oq4e, or route=auto)",
            .rdna_gguf => "qwen4: route=rdna_gguf refused oQ4e/BF16 pack (AMD GPUs need a GGUF pack; on a Mac use --variant oq4e)",
            else => "qwen4: unexpected route resolution error",
        },
        .rdna_gguf => switch (requested) {
            .hint8 => "qwen4: route=hint8 refused GGUF pack (on an AMD GPU use route=auto; a Mac needs a HINT8, HINT4L, or HINT4v2 pack)",
            .oq4e => "qwen4: route=oq4e refused GGUF pack (on an AMD GPU use route=auto; a Mac needs an oQ4e pack)",
            else => "qwen4: unexpected route resolution error",
        },
        .unknown => "qwen4: pack has neither HINT8/HINT4L/HINT4v2 nor supported affine/BF16 Qwen4 markers",
    };
}

/// Full refusal text for any `(requested, pack, backend)` triple refused by `resolveRoute`,
/// preserving `mismatchReason` verbatim for pack/route mismatches and naming the backend for
/// `error.UnsupportedBackend`.
pub fn refusalReason(requested: RequestedRoute, pack: PackFormat, backend: BackendKind) []const u8 {
    if (pack == .unknown or !isRequestedCompatibleWithPack(requested, pack)) {
        return mismatchReason(requested, pack);
    }
    return switch (pack) {
        .hint8 => switch (backend) {
            .cuda => "qwen4: HINT8/HINT4v2 pack is not supported on backend cuda",
            .metal, .rdna, .cpu => "qwen4: unexpected route resolution error",
        },
        .oq4e => switch (backend) {
            .cuda => "qwen4: oQ4e/BF16 pack requires Apple Metal (not supported on backend cuda)",
            .rdna => "qwen4: oQ4e/BF16 pack requires Apple Metal (not supported on backend rdna)",
            .metal, .cpu => "qwen4: unexpected route resolution error",
        },
        .rdna_gguf => switch (backend) {
            .metal => "qwen4: GGUF pack requires an AMD RDNA GPU (not supported on backend metal)",
            .cuda => "qwen4: GGUF pack requires an AMD RDNA GPU (not supported on backend cuda)",
            .rdna, .cpu => "qwen4: unexpected route resolution error",
        },
        .unknown => mismatchReason(requested, pack),
    };
}

test "route: parseOptionsJson accepts empty, empty object, auto, hint8, oq4e, and valid prefill_chunk" {
    const testing = std.testing;
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "")).route);
    try testing.expectEqual(@as(?u32, null), (try parseOptionsJson(testing.allocator, "")).prefill_chunk);
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "   \n\t ")).route);
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "{}")).route);
    try testing.expectEqual(@as(?u32, null), (try parseOptionsJson(testing.allocator, "{}")).prefill_chunk);
    try testing.expectEqual(RequestedRoute.auto, (try parseOptionsJson(testing.allocator, "{\"route\":\"auto\"}")).route);
    try testing.expectEqual(RequestedRoute.hint8, (try parseOptionsJson(testing.allocator, "{\"route\":\"hint8\"}")).route);
    try testing.expectEqual(RequestedRoute.oq4e, (try parseOptionsJson(testing.allocator, "{\"route\":\"oq4e\"}")).route);

    const both = try parseOptionsJson(testing.allocator, "{\"route\":\"hint8\",\"prefill_chunk\":18432,\"ple_mode\":\"cached\",\"ple_cache_mb\":64}");
    try testing.expectEqual(RequestedRoute.hint8, both.route);
    try testing.expectEqual(@as(?u32, 18432), both.prefill_chunk);
    try testing.expectEqual(ple_storage.PleModeOption.cached, both.ple_mode);
    try testing.expectEqual(@as(?u32, 64), both.ple_cache_mb);
    try testing.expectEqual(@as(?u32, 0), (try parseOptionsJson(testing.allocator, "{\"ple_cache_mb\":0}")).ple_cache_mb);
    try testing.expectEqual(@as(?u32, null), (try parseOptionsJson(testing.allocator, "{}")).ple_cache_mb);
    try testing.expectEqual(ple_storage.PleModeOption.resident, (try parseOptionsJson(testing.allocator, "{\"ple_mode\":\"resident\"}")).ple_mode);
    try testing.expectEqual(ple_storage.PleModeOption.auto, (try parseOptionsJson(testing.allocator, "{\"ple_mode\":\"auto\"}")).ple_mode);
    try testing.expectEqual(ple_storage.PleModeOption.auto, (try parseOptionsJson(testing.allocator, "{}")).ple_mode);
    try testing.expectEqual(@as(u32, DEFAULT_PREFILL_CHUNK), resolvePrefillChunk(null, 32768));
    try testing.expectEqual(@as(u32, 18432), resolvePrefillChunk(18432, 32768));
    try testing.expectEqual(@as(u32, 4096), resolvePrefillChunk(18432, 4096));
}

test "route: parseOptionsJson fails closed on unknown keys, bad types, bad values, malformed JSON" {
    const testing = std.testing;
    var diag: options_schema.OptionsDiagnostic = .{};
    try testing.expectError(error.UnknownOptionKey, parseOptionsJsonWithDiag(testing.allocator, "{\"unknown\":true}", &diag));
    try testing.expectEqualStrings("unknown", diag.key());
    try testing.expectError(error.UnknownOptionKey, parseOptionsJson(testing.allocator, "{\"route\":\"hint8\",\"extra\":1}"));
    try testing.expectError(error.InvalidRouteValue, parseOptionsJson(testing.allocator, "{\"route\":\"bf16\"}"));
    try testing.expectError(error.InvalidRouteValue, parseOptionsJson(testing.allocator, "{\"route\":123}"));
    try testing.expectError(error.InvalidPleModeValue, parseOptionsJsonWithDiag(testing.allocator, "{\"ple_mode\":\"mmap\"}", &diag));
    try testing.expectEqualStrings("ple_mode", diag.key());
    try testing.expectError(error.InvalidPleModeValue, parseOptionsJson(testing.allocator, "{\"ple_mode\":true}"));
    try testing.expectError(error.InvalidPleCacheMbValue, parseOptionsJsonWithDiag(testing.allocator, "{\"ple_cache_mb\":-1}", &diag));
    try testing.expectEqualStrings("ple_cache_mb", diag.key());
    try testing.expectError(error.InvalidPleCacheMbValue, parseOptionsJson(testing.allocator, "{\"ple_cache_mb\":\"256\"}"));
    try testing.expectError(error.InvalidPleCacheMbValue, parseOptionsJson(testing.allocator, "{\"ple_cache_mb\":12.5}"));
    try testing.expectError(error.InvalidPleCacheMbValue, parseOptionsJson(testing.allocator, "{\"ple_cache_mb\":true}"));
    try testing.expectEqual(@as(?u32, null), (try parseOptionsJson(testing.allocator, "{\"prefill_chunk\":0}")).prefill_chunk);
    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prefill_chunk\":-16}", &diag));
    try testing.expectEqualStrings("prefill_chunk", diag.key());
    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJson(testing.allocator, "{\"prefill_chunk\":\"8192\"}"));
    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJson(testing.allocator, "{\"prefill_chunk\":8192.5}"));
    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJson(testing.allocator, "{\"prefill_chunk\":true}"));
    try testing.expectError(error.InvalidDraftModelValue, parseOptionsJsonWithDiag(testing.allocator, "{\"draft_model\":123}", &diag));
    try testing.expectEqualStrings("draft_model", diag.key());
    try testing.expectError(error.InvalidDraftModelValue, parseOptionsJsonWithDiag(testing.allocator, "{\"draft_model\":true}", &diag));
    try testing.expectEqualStrings("draft_model", diag.key());
    try testing.expectError(error.InvalidDraftModelValue, parseOptionsJsonWithDiag(testing.allocator, "{\"draft_model\":null}", &diag));
    try testing.expectEqualStrings("draft_model", diag.key());
    try testing.expectError(error.InvalidDraftModelValue, parseOptionsJson(testing.allocator, "{\"draft_model\":[]}"));
    try testing.expectError(error.InvalidPromptLogitsDumpValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prompt_logits_dump\":\"\"}", &diag));
    try testing.expectEqualStrings("prompt_logits_dump", diag.key());
    try testing.expectError(error.InvalidPromptLogitsDumpValue, parseOptionsJson(testing.allocator, "{\"prompt_logits_dump\":123}"));
    try testing.expectError(error.InvalidPromptLogitsDumpValue, parseOptionsJson(testing.allocator, "{\"prompt_logits_dump\":null}"));
    var dump_opt = try parseOptionsJson(testing.allocator, "{\"route\":\"oq4e\",\"prompt_logits_dump\":\"/tmp/kld.bin\"}");
    defer dump_opt.deinit(testing.allocator);
    try testing.expectEqualStrings("/tmp/kld.bin", dump_opt.prompt_logits_dump.?);
    try testing.expect(!dump_opt.copy_trace);
    try testing.expectEqual(@as(u32, 0), dump_opt.prompt_logits_group);
    var group_opt = try parseOptionsJson(testing.allocator, "{\"prompt_logits_group\":128}");
    defer group_opt.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 128), group_opt.prompt_logits_group);
    try testing.expectError(error.InvalidPromptLogitsGroupValue, parseOptionsJson(testing.allocator, "{\"prompt_logits_group\":129}"));

    var ct_opt = try parseOptionsJson(testing.allocator, "{\"copy_trace\":true}");
    defer ct_opt.deinit(testing.allocator);
    try testing.expect(ct_opt.copy_trace);
    try testing.expectError(error.InvalidCopyTraceValue, parseOptionsJson(testing.allocator, "{\"copy_trace\":\"true\"}"));
    try testing.expectError(error.InvalidCopyTraceValue, parseOptionsJson(testing.allocator, "{\"copy_trace\":1}"));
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

test "route: resolveRoute enforces auto selection, backend matrix, per-route settings, and fail-closed refusals" {
    const testing = std.testing;
    // Exhaustive table check over every (pack, backend, requested) triple.
    for (std.enums.values(PackFormat)) |pack| {
        for (std.enums.values(BackendKind)) |backend| {
            for (std.enums.values(RequestedRoute)) |requested| {
                var expected: ?ActiveRoute = null;
                for (ROUTE_MATRIX) |row| {
                    if (row.pack == pack and row.backend == backend and row.requested == requested) {
                        expected = row.active;
                        break;
                    }
                }
                if (expected) |want| {
                    try testing.expectEqual(want, try resolveRoute(requested, pack, backend));
                } else if (pack == .unknown) {
                    try testing.expectError(error.UnsupportedPackFormat, resolveRoute(requested, pack, backend));
                    try testing.expect(refusalReason(requested, pack, backend).len > 0);
                } else if (!isRequestedCompatibleWithPack(requested, pack)) {
                    try testing.expectError(error.RoutePackMismatch, resolveRoute(requested, pack, backend));
                    try testing.expectEqualStrings(mismatchReason(requested, pack), refusalReason(requested, pack, backend));
                } else {
                    try testing.expectError(error.UnsupportedBackend, resolveRoute(requested, pack, backend));
                    const why = refusalReason(requested, pack, backend);
                    try testing.expect(std.mem.indexOf(u8, why, backend.name()) != null);
                }
            }
        }
    }

    // Per-route settings owned by ActiveRoute.
    try testing.expectEqual(MAX_CONCURRENT_LIMIT, ActiveRoute.hint8.maxConcurrent());
    try testing.expectEqual(KvCachePrecision.bf16, ActiveRoute.hint8.settings().kv_cache);
    try testing.expect(!ActiveRoute.hint8.settings().gdn_state_f32);
    try testing.expectEqual(MAX_CONCURRENT_LIMIT, ActiveRoute.oq4e.maxConcurrent());
    try testing.expectEqual(KvCachePrecision.bf16, ActiveRoute.oq4e.settings().kv_cache);
    try testing.expect(ActiveRoute.oq4e.settings().gdn_state_f32);
    try testing.expectEqual(@as(u32, 1), ActiveRoute.rdna_gguf.maxConcurrent());
    try testing.expectEqual(KvCachePrecision.bf16, ActiveRoute.rdna_gguf.settings().kv_cache);
    try testing.expect(ActiveRoute.rdna_gguf.settings().gdn_state_f32);
}

test "route: mismatchReason names the route, the pack and what to use for every refused pair" {
    const testing = std.testing;
    const Case = struct { requested: RequestedRoute, pack: PackFormat, reason: []const u8 };
    const cases = [_]Case{
        .{ .requested = .oq4e, .pack = .hint8, .reason = "qwen4: route=oq4e refused HINT8/HINT4L/HINT4v2 pack (use --variant hint8, or route=auto)" },
        .{ .requested = .rdna_gguf, .pack = .hint8, .reason = "qwen4: route=rdna_gguf refused HINT8/HINT4L/HINT4v2 pack (AMD GPUs need a GGUF pack; on a Mac use --variant hint8)" },
        .{ .requested = .hint8, .pack = .oq4e, .reason = "qwen4: route=hint8 refused oQ4e/BF16 pack (use --variant oq4e, or route=auto)" },
        .{ .requested = .rdna_gguf, .pack = .oq4e, .reason = "qwen4: route=rdna_gguf refused oQ4e/BF16 pack (AMD GPUs need a GGUF pack; on a Mac use --variant oq4e)" },
        .{ .requested = .hint8, .pack = .rdna_gguf, .reason = "qwen4: route=hint8 refused GGUF pack (on an AMD GPU use route=auto; a Mac needs a HINT8, HINT4L, or HINT4v2 pack)" },
        .{ .requested = .oq4e, .pack = .rdna_gguf, .reason = "qwen4: route=oq4e refused GGUF pack (on an AMD GPU use route=auto; a Mac needs an oQ4e pack)" },
    };
    for (cases) |c| {
        for (std.enums.values(BackendKind)) |backend| {
            try testing.expectError(error.RoutePackMismatch, resolveRoute(c.requested, c.pack, backend));
            try testing.expectEqualStrings(c.reason, refusalReason(c.requested, c.pack, backend));
        }
        try testing.expectEqualStrings(c.reason, mismatchReason(c.requested, c.pack));
    }
    for (std.enums.values(RequestedRoute)) |requested| {
        try testing.expectEqualStrings(
            "qwen4: pack has neither HINT8/HINT4L/HINT4v2 nor supported affine/BF16 Qwen4 markers",
            mismatchReason(requested, .unknown),
        );
    }
}

test "route: ENGINE_OPTIONS passes checkOptionSpecs and parseOptionsJsonWithDiag reports allowed values" {
    const testing = std.testing;
    var diag: options_schema.OptionsDiagnostic = .{};
    try options_schema.checkOptionSpecs(testing.allocator, &ENGINE_OPTIONS, &diag);

    try testing.expectError(error.UnknownOptionKey, parseOptionsJsonWithDiag(testing.allocator, "{\"typo_opt\":1}", &diag));
    try testing.expectEqualStrings("typo_opt", diag.key());
    try testing.expect(std.mem.indexOf(u8, diag.message(), "typo_opt") != null);
    try testing.expect(std.mem.indexOf(u8, diag.message(), "route") != null);
    try testing.expect(std.mem.indexOf(u8, diag.message(), "prefill_chunk") != null);
    try testing.expect(std.mem.indexOf(u8, diag.message(), "prefill_router") != null);
    try testing.expect(std.mem.indexOf(u8, diag.message(), "draft_model") != null);
    try testing.expect(std.mem.indexOf(u8, diag.message(), "prompt_logits_dump") != null);

    try testing.expectError(error.InvalidRouteValue, parseOptionsJsonWithDiag(testing.allocator, "{\"route\":\"bf16\"}", &diag));
    try testing.expectEqualStrings("route", diag.key());
    try testing.expect(std.mem.indexOf(u8, diag.message(), "hint8") != null);
    try testing.expect(std.mem.indexOf(u8, diag.message(), "oq4e") != null);
    try testing.expect(std.mem.indexOf(u8, diag.message(), "rdna_gguf") != null);

    try testing.expectError(error.InvalidPrefillChunkValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prefill_chunk\":-1}", &diag));
    try testing.expectEqualStrings("prefill_chunk", diag.key());
    try testing.expect(std.mem.indexOf(u8, diag.message(), "at least 0") != null);

    try testing.expectError(error.InvalidPrefillRouterValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prefill_router\":\"fp16\"}", &diag));
    try testing.expectEqualStrings("prefill_router", diag.key());
    try testing.expect(std.mem.indexOf(u8, diag.message(), "bf16") != null);
    try testing.expect(std.mem.indexOf(u8, diag.message(), "int8") != null);

    try testing.expectError(error.InvalidPromptLogitsDumpValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prompt_logits_dump\":\"\"}", &diag));
    try testing.expectEqualStrings("prompt_logits_dump", diag.key());
    try testing.expect(std.mem.indexOf(u8, diag.message(), "non-empty") != null);

    try testing.expect((try parseOptionsJson(testing.allocator, "{}")).prompt_reuse);
    try testing.expect(!(try parseOptionsJson(testing.allocator, "{\"prompt_reuse\":false}")).prompt_reuse);
    try testing.expectError(error.InvalidPromptReuseValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prompt_reuse\":\"no\"}", &diag));
    try testing.expectEqualStrings("prompt_reuse", diag.key());

    // Route-scoped option (`draft_model` applies_to=["hint8"]) with a valid path value is accepted
    // regardless of `route` pin (`oq4e`).
    var valid_oq4e = try parseOptionsJsonWithDiag(testing.allocator, "{\"route\":\"oq4e\",\"draft_model\":\"../drafter\"}", &diag);
    defer valid_oq4e.deinit(testing.allocator);
    try testing.expectEqual(RequestedRoute.oq4e, valid_oq4e.route);
    try testing.expectEqualStrings("../drafter", valid_oq4e.draft_model.?);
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

    var diag: options_schema.OptionsDiagnostic = .{};
    try testing.expectError(error.InvalidPrefillRouterValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prefill_router\":\"fp16\"}", &diag));
    try testing.expectEqualStrings("prefill_router", diag.key());
    try testing.expectError(error.InvalidPrefillRouterValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prefill_router\":8}", &diag));
    try testing.expectEqualStrings("prefill_router", diag.key());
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

test "route: self-registered precision options parse, default to auto, and fail closed on invalid values" {
    const testing = std.testing;
    const def = try parseOptionsJson(testing.allocator, "{}");
    try testing.expectEqual(PrefillPrecision.auto, def.prefill_precision);
    try testing.expectEqual(KvCachePrecision.auto, def.kv_cache);
    try testing.expectEqual(DecodePrecision.auto, def.decode_precision);

    const explicit = try parseOptionsJson(
        testing.allocator,
        "{\"prefill_precision\":\"int8\",\"kv_cache\":\"bf16\",\"decode_precision\":\"bf16\"}",
    );
    try testing.expectEqual(PrefillPrecision.int8, explicit.prefill_precision);
    try testing.expectEqual(KvCachePrecision.bf16, explicit.kv_cache);
    try testing.expectEqual(DecodePrecision.bf16, explicit.decode_precision);

    var diag: options_schema.OptionsDiagnostic = .{};
    try testing.expectError(error.InvalidPrefillPrecisionValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prefill_precision\":\"fp8\"}", &diag));
    try testing.expectEqualStrings("prefill_precision", diag.key());
    try testing.expectError(error.InvalidKvCacheValue, parseOptionsJsonWithDiag(testing.allocator, "{\"kv_cache\":\"q8_5\"}", &diag));
    try testing.expectEqualStrings("kv_cache", diag.key());
    try testing.expectError(error.InvalidKvCacheValue, parseOptionsJsonWithDiag(testing.allocator, "{\"kv_cache\":\"q4\"}", &diag));
    try testing.expectEqualStrings("kv_cache", diag.key());
    try testing.expectError(error.InvalidDecodePrecisionValue, parseOptionsJsonWithDiag(testing.allocator, "{\"decode_precision\":8}", &diag));
    try testing.expectEqualStrings("decode_precision", diag.key());
}

test "route: DET5 coop_y2_acc SLC diagnostic reports footprint without altering resolvePrefillChunk" {
    const testing = std.testing;
    try testing.expectEqual(@as(u64, 67_108_864), det5CoopY2AccBytes(8192, 2048));
    try testing.expect(!det5CoopY2AccOverflowsSlc(8192, 2048));
    try testing.expectEqual(@as(u64, 150_994_944), det5CoopY2AccBytes(18432, 2048));
    try testing.expect(det5CoopY2AccOverflowsSlc(18432, 2048));
    try testing.expectEqual(@as(u32, 18432), resolvePrefillChunk(18432, 32768));
}

test "route: drafter_window parses, defaults to 0 (null), caps at config_window, and refuses invalid values" {
    const testing = std.testing;
    const def = try parseOptionsJson(testing.allocator, "{}");
    try testing.expectEqual(@as(?u32, null), def.drafter_window);

    const zero = try parseOptionsJson(testing.allocator, "{\"drafter_window\":0}");
    try testing.expectEqual(@as(?u32, null), zero.drafter_window);

    const capped = try parseOptionsJson(testing.allocator, "{\"drafter_window\":512}");
    try testing.expectEqual(@as(?u32, 512), capped.drafter_window);

    try testing.expectEqual(@as(u32, 2048), resolveDrafterWindow(null, 2048));
    try testing.expectEqual(@as(u32, 2048), resolveDrafterWindow(0, 2048));
    try testing.expectEqual(@as(u32, 512), resolveDrafterWindow(512, 2048));
    try testing.expectEqual(@as(u32, 2048), resolveDrafterWindow(4096, 2048));

    // Checked lower-bound enforcement (block_size = 8): 0/null -> 2048, 1..7 -> refused, 8 -> 8.
    try testing.expectEqual(@as(u32, 2048), try resolveDrafterWindowChecked(null, 2048, 8));
    try testing.expectEqual(@as(u32, 2048), try resolveDrafterWindowChecked(0, 2048, 8));
    try testing.expectError(error.InvalidDrafterWindowValue, resolveDrafterWindowChecked(1, 2048, 8));
    try testing.expectError(error.InvalidDrafterWindowValue, resolveDrafterWindowChecked(7, 2048, 8));
    try testing.expectEqual(@as(u32, 8), try resolveDrafterWindowChecked(8, 2048, 8));
    try testing.expectEqual(@as(u32, 512), try resolveDrafterWindowChecked(512, 2048, 8));
    try testing.expectEqual(@as(u32, 2048), try resolveDrafterWindowChecked(4096, 2048, 8));

    var msg_buf: [192]u8 = undefined;
    const msg = formatDrafterWindowTooSmall(&msg_buf, 7, 8);
    try testing.expect(std.mem.indexOf(u8, msg, "drafter_window") != null);
    try testing.expect(std.mem.indexOf(u8, msg, "7") != null);
    try testing.expect(std.mem.indexOf(u8, msg, "8") != null);

    var diag: options_schema.OptionsDiagnostic = .{};
    try testing.expectError(error.InvalidDrafterWindowValue, parseOptionsJsonWithDiag(testing.allocator, "{\"drafter_window\":-1}", &diag));
    try testing.expectEqualStrings("drafter_window", diag.key());
    try testing.expectError(error.InvalidDrafterWindowValue, parseOptionsJsonWithDiag(testing.allocator, "{\"drafter_window\":\"512\"}", &diag));
    try testing.expectEqualStrings("drafter_window", diag.key());
    try testing.expectError(error.InvalidDrafterWindowValue, parseOptionsJsonWithDiag(testing.allocator, "{\"drafter_window\":4294967296}", &diag));
    try testing.expectEqualStrings("drafter_window", diag.key());
}

test "route: prefill_interleave defaults to burst, parses both, and refuses invalid values" {
    const testing = std.testing;
    const def = try parseOptionsJson(testing.allocator, "{}");
    try testing.expectEqual(PrefillInterleave.burst, def.prefill_interleave);

    for ([_]PrefillInterleave{ .balanced, .burst }) |mode| {
        var buf: [64]u8 = undefined;
        const opts = try parseOptionsJson(testing.allocator, try std.fmt.bufPrint(&buf, "{{\"prefill_interleave\":\"{s}\"}}", .{@tagName(mode)}));
        try testing.expectEqual(mode, opts.prefill_interleave);
    }

    var diag: options_schema.OptionsDiagnostic = .{};
    try testing.expectError(error.InvalidPrefillInterleaveValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prefill_interleave\":\"fast\"}", &diag));
    try testing.expectEqualStrings("prefill_interleave", diag.key());
    try testing.expectError(error.InvalidPrefillInterleaveValue, parseOptionsJsonWithDiag(testing.allocator, "{\"prefill_interleave\":1}", &diag));
    try testing.expectEqualStrings("prefill_interleave", diag.key());
}

test "route: group_* engine options parse, enforce schema bounds, and name key on invalid values" {
    const testing = std.testing;
    const def = try parseOptionsJson(testing.allocator, "{}");
    try testing.expectEqual(@as(?u32, null), def.group.rows);
    try testing.expectEqual(@as(?u32, null), def.group.draft_rows);
    try testing.expectEqual(@as(?u32, null), def.group.draft_requests);
    try testing.expectEqual(@as(?step_kernels.GroupDense, null), def.group.dense);
    try testing.expectEqual(@as(?bool, null), def.group.hc);
    try testing.expectEqual(@as(?step_kernels.GroupExperts, null), def.group.experts);
    try testing.expectEqual(@as(?bool, null), def.group.q2_head);
    try testing.expectEqual(@as(?bool, null), def.group.gdn_quant);

    const full = try parseOptionsJson(
        testing.allocator,
        "{\"group_rows\":128,\"group_draft_rows\":96,\"group_draft_requests\":32,\"group_dense\":\"bf16\",\"group_hc\":false,\"group_experts\":\"unified\",\"group_q2_head\":true,\"group_gdn_quant\":false}",
    );
    try testing.expectEqual(@as(?u32, 128), full.group.rows);
    try testing.expectEqual(@as(?u32, 96), full.group.draft_rows);
    try testing.expectEqual(@as(?u32, 32), full.group.draft_requests);
    try testing.expectEqual(@as(?step_kernels.GroupDense, .bf16), full.group.dense);
    try testing.expectEqual(@as(?bool, false), full.group.hc);
    try testing.expectEqual(@as(?step_kernels.GroupExperts, .unified), full.group.experts);
    try testing.expectEqual(@as(?bool, true), full.group.q2_head);
    try testing.expectEqual(@as(?bool, false), full.group.gdn_quant);

    var diag: options_schema.OptionsDiagnostic = .{};
    const bad_cases = [_]struct { json: []const u8, err: ParseError, key: []const u8 }{
        .{ .json = "{\"group_rows\":15}", .err = error.InvalidGroupRowsValue, .key = "group_rows" },
        .{ .json = "{\"group_rows\":129}", .err = error.InvalidGroupRowsValue, .key = "group_rows" },
        .{ .json = "{\"group_draft_rows\":8}", .err = error.InvalidGroupDraftRowsValue, .key = "group_draft_rows" },
        .{ .json = "{\"group_draft_rows\":129}", .err = error.InvalidGroupDraftRowsValue, .key = "group_draft_rows" },
        .{ .json = "{\"group_draft_requests\":0}", .err = error.InvalidGroupDraftRequestsValue, .key = "group_draft_requests" },
        .{ .json = "{\"group_draft_requests\":257}", .err = error.InvalidGroupDraftRequestsValue, .key = "group_draft_requests" },
        .{ .json = "{\"group_dense\":\"fp8\"}", .err = error.InvalidGroupDenseValue, .key = "group_dense" },
        .{ .json = "{\"group_hc\":\"yes\"}", .err = error.InvalidGroupHcValue, .key = "group_hc" },
        .{ .json = "{\"group_experts\":\"fast\"}", .err = error.InvalidGroupExpertsValue, .key = "group_experts" },
        .{ .json = "{\"group_q2_head\":1}", .err = error.InvalidGroupQ2HeadValue, .key = "group_q2_head" },
        .{ .json = "{\"group_gdn_quant\":\"1\"}", .err = error.InvalidGroupGdnQuantValue, .key = "group_gdn_quant" },
    };
    for (bad_cases) |tc| {
        try testing.expectError(tc.err, parseOptionsJsonWithDiag(testing.allocator, tc.json, &diag));
        try testing.expectEqualStrings(tc.key, diag.key());
    }
}

test "route: group_w2..group_w256, width planning, h4l_*, and q2_rerank_k parse and fail closed" {
    const testing = std.testing;
    const full = try parseOptionsJson(
        testing.allocator,
        "{\"group_w2\":4,\"group_w4\":3,\"group_w8\":4,\"group_w16\":4,\"group_w32\":3,\"group_w64\":2,\"group_w128\":2,\"group_w256\":2,\"group_auto_w\":false,\"group_ragged_pad\":false,\"group_max_copy_w\":6,\"h4l_unpack_min_m\":1024,\"h4l_inline_s1_max_m\":2048,\"h4l_inline_s2_max_m\":4096,\"q2_rerank_k\":16}",
    );
    try testing.expectEqual(@as(?u32, 4), full.group.bucket_widths[0]);
    try testing.expectEqual(@as(?u32, 3), full.group.bucket_widths[1]);
    try testing.expectEqual(@as(?u32, 4), full.group.bucket_widths[2]);
    try testing.expectEqual(@as(?u32, 4), full.group.bucket_widths[3]);
    try testing.expectEqual(@as(?u32, 3), full.group.bucket_widths[4]);
    try testing.expectEqual(@as(?u32, 2), full.group.bucket_widths[5]);
    try testing.expectEqual(@as(?u32, 2), full.group.bucket_widths[6]);
    try testing.expectEqual(@as(?u32, 2), full.group.bucket_widths[7]);
    try testing.expectEqual(@as(?bool, false), full.group.auto_w);
    try testing.expectEqual(@as(?bool, false), full.group.ragged_pad);
    try testing.expectEqual(@as(?i32, 6), full.group.max_copy_w);
    try testing.expectEqual(@as(?u32, 1024), full.group.h4l_unpack_min_m);
    try testing.expectEqual(@as(?u32, 2048), full.group.h4l_inline_s1_max_m);
    try testing.expectEqual(@as(?u32, 4096), full.group.h4l_inline_s2_max_m);
    try testing.expectEqual(@as(?u32, 16), full.group.q2_rerank_k);

    var diag: options_schema.OptionsDiagnostic = .{};
    const bad_cases = [_]struct { json: []const u8, err: ParseError, key: []const u8 }{
        .{ .json = "{\"group_w2\":-1}", .err = error.InvalidGroupWidthValue, .key = "group_w2" },
        .{ .json = "{\"group_w32\":5}", .err = error.InvalidGroupWidthValue, .key = "group_w32" },
        .{ .json = "{\"group_w256\":5}", .err = error.InvalidGroupWidthValue, .key = "group_w256" },
        .{ .json = "{\"group_auto_w\":1}", .err = error.InvalidGroupAutoWValue, .key = "group_auto_w" },
        .{ .json = "{\"group_ragged_pad\":\"true\"}", .err = error.InvalidGroupRaggedPadValue, .key = "group_ragged_pad" },
        .{ .json = "{\"group_max_copy_w\":-2}", .err = error.InvalidGroupMaxCopyWValue, .key = "group_max_copy_w" },
        .{ .json = "{\"group_max_copy_w\":9}", .err = error.InvalidGroupMaxCopyWValue, .key = "group_max_copy_w" },
        .{ .json = "{\"h4l_unpack_min_m\":0}", .err = error.InvalidH4lUnpackMinMValue, .key = "h4l_unpack_min_m" },
        .{ .json = "{\"h4l_inline_s1_max_m\":5121}", .err = error.InvalidH4lInlineS1MaxMValue, .key = "h4l_inline_s1_max_m" },
        .{ .json = "{\"h4l_inline_s2_max_m\":7169}", .err = error.InvalidH4lInlineS2MaxMValue, .key = "h4l_inline_s2_max_m" },
        .{ .json = "{\"q2_rerank_k\":15}", .err = error.InvalidQ2RerankKValue, .key = "q2_rerank_k" },
        .{ .json = "{\"q2_rerank_k\":17}", .err = error.InvalidQ2RerankKValue, .key = "q2_rerank_k" },
        .{ .json = "{\"q2_rerank_k\":31}", .err = error.InvalidQ2RerankKValue, .key = "q2_rerank_k" },
        .{ .json = "{\"q2_rerank_k\":33}", .err = error.InvalidQ2RerankKValue, .key = "q2_rerank_k" },
    };
    for (bad_cases) |tc| {
        try testing.expectError(tc.err, parseOptionsJsonWithDiag(testing.allocator, tc.json, &diag));
        try testing.expectEqualStrings(tc.key, diag.key());
    }
}

test "route: model/load and MTP/DFlash2 draft options parse and fail closed" {
    const testing = std.testing;
    var full = try parseOptionsJson(
        testing.allocator,
        "{\"ngram_table\":\"/srv/ple-ngram\",\"mtp_quant\":\"bf16\",\"mtp_depth\":3,\"dflash2_bits\":16,\"dflash2_max_draft\":5,\"dflash2_tap\":\"mlp_mix\",\"dflash2_layer_shift\":-2,\"dflash2_tree_w\":6,\"dflash2_tree_max_ch\":2}",
    );
    defer full.deinit(testing.allocator);
    try testing.expectEqualStrings("/srv/ple-ngram", full.draft.ngram_table.?);
    try testing.expectEqual(@as(?draft_options.MtpQuant, .bf16), full.draft.mtp_quant);
    try testing.expectEqual(@as(?i32, 3), full.draft.mtp_depth);
    try testing.expectEqual(@as(?u32, 16), full.draft.dflash2_bits);
    try testing.expectEqual(@as(?u32, 5), full.draft.dflash2_max_draft);
    try testing.expectEqual(@as(?spec_decode.DFlash2TapMode, .mlp_mix), full.draft.dflash2_tap);
    try testing.expectEqual(@as(?i32, -2), full.draft.dflash2_layer_shift);
    try testing.expectEqual(@as(?u32, 6), full.draft.dflash2_tree_w);
    try testing.expectEqual(@as(?u32, 2), full.draft.dflash2_tree_max_ch);

    // Empty/whitespace ngram_table clears to null (use config.json / sibling default).
    var empty_nt = try parseOptionsJson(testing.allocator, "{\"ngram_table\":\"  \"}");
    defer empty_nt.deinit(testing.allocator);
    try testing.expectEqual(@as(?[]u8, null), empty_nt.draft.ngram_table);

    var diag: options_schema.OptionsDiagnostic = .{};
    const bad_cases = [_]struct { json: []const u8, err: ParseError, key: []const u8 }{
        .{ .json = "{\"ngram_table\":123}", .err = error.InvalidNgramTableValue, .key = "ngram_table" },
        .{ .json = "{\"mtp_quant\":\"fp8\"}", .err = error.InvalidMtpQuantValue, .key = "mtp_quant" },
        .{ .json = "{\"mtp_depth\":-2}", .err = error.InvalidMtpDepthValue, .key = "mtp_depth" },
        .{ .json = "{\"mtp_depth\":8}", .err = error.InvalidMtpDepthValue, .key = "mtp_depth" },
        .{ .json = "{\"dflash2_bits\":3}", .err = error.InvalidDFlash2BitsValue, .key = "dflash2_bits" },
        .{ .json = "{\"dflash2_bits\":8}", .err = error.InvalidDFlash2BitsValue, .key = "dflash2_bits" },
        .{ .json = "{\"dflash2_bits\":17}", .err = error.InvalidDFlash2BitsValue, .key = "dflash2_bits" },
        .{ .json = "{\"dflash2_max_draft\":-1}", .err = error.InvalidDFlash2MaxDraftValue, .key = "dflash2_max_draft" },
        .{ .json = "{\"dflash2_max_draft\":8}", .err = error.InvalidDFlash2MaxDraftValue, .key = "dflash2_max_draft" },
        .{ .json = "{\"dflash2_tap\":\"bad_tap\"}", .err = error.InvalidDFlash2TapValue, .key = "dflash2_tap" },
        .{ .json = "{\"dflash2_layer_shift\":-5}", .err = error.InvalidDFlash2LayerShiftValue, .key = "dflash2_layer_shift" },
        .{ .json = "{\"dflash2_layer_shift\":5}", .err = error.InvalidDFlash2LayerShiftValue, .key = "dflash2_layer_shift" },
        .{ .json = "{\"dflash2_tree_w\":1}", .err = error.InvalidDFlash2TreeWValue, .key = "dflash2_tree_w" },
        .{ .json = "{\"dflash2_tree_w\":9}", .err = error.InvalidDFlash2TreeWValue, .key = "dflash2_tree_w" },
        .{ .json = "{\"dflash2_tree_max_ch\":0}", .err = error.InvalidDFlash2TreeMaxChValue, .key = "dflash2_tree_max_ch" },
        .{ .json = "{\"dflash2_tree_max_ch\":9}", .err = error.InvalidDFlash2TreeMaxChValue, .key = "dflash2_tree_max_ch" },
    };
    for (bad_cases) |tc| {
        try testing.expectError(tc.err, parseOptionsJsonWithDiag(testing.allocator, tc.json, &diag));
        try testing.expectEqualStrings(tc.key, diag.key());
    }
}
