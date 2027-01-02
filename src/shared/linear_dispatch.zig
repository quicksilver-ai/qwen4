// SPDX-License-Identifier: Apache-2.0
//! Unified Zero-MLX Single-Encoder Linear Projection Dispatcher for `quicksilver-ai/qwen4`.
//!
//! Dispatches any `model_weights.LinearTensor` (`.bf16`, `.hint8` B256F, `.q4_g64` affine)
//! onto an active `qs.Encoder` with zero mid-step drains, reusing caller-provided
//! pre-rotated (`x_rot`) or pre-quantized (`x_q`, `x_s`) activations across sibling projections
//! (`q/k/v/idx_qk`, `in_proj_qkv/z/a/b`, `shared_gate/up`).

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_dense_int8 = @import("turbonax_dense_int8");
const turbonax_quant = @import("turbonax_quant");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const qwen4_model = @import("qwen4_model");
const model_weights = @import("model_weights.zig");
const fc_dispatch = @import("fc_dispatch.zig");
const fallback_guard = @import("fallback_guard.zig");
const step_kernels = @import("step_kernels.zig");
const step_forms = @import("step_forms.zig");
const forward_plan = @import("../routes/forward_plan.zig");

pub const DispatchError = qs.Error ||
    turbonax_nax_bf16.dispatch.DispatchError ||
    turbonax_nax_bf16.q4_row_inv.DispatchError ||
    turbonax_nax_bf16.affine_matmul.Error ||
    turbonax_nax_bf16.embed_gather.Error ||
    turbonax_nax_int8.generic_dispatch.DispatchError ||
    turbonax_nax_int8.DispatchError ||
    turbonax_dense_int8.common.DispatchError ||
    turbonax_quant.common.DispatchError ||
    error{
        MissingActScratch,
        /// The matrix has a format without kernels.
        UnsupportedLinearLayout,
        StepFormMismatch,
    } || fallback_guard.GuardError;

/// Split-K accumulator scratch `encodeLinear` gets on `routes/oq4e`, in f32 elements.
pub const TRUNK_SPLITK_FLOATS: i32 = 8 * 1024 * 1024;
pub const MTP_SPLITK_FLOATS: i32 = 2 * 1024 * 1024;

/// Refuses an affine matrix `[n, k]` unless `encodeLinear` has a kernel, and enough split-K scratch,
/// for every row count `1..max_rows`. It asks the planner the encoder itself uses, so load and
/// request time cannot disagree. Returns the first row count without a kernel, or null.
pub fn firstUnservedRows(
    prof: turbonax_nax_bf16.affine_matmul.DeviceProfile,
    bits: u8,
    group_size: u16,
    n: u32,
    k: u32,
    max_rows: u32,
    splitk_floats: i32,
) ?u32 {
    const fmt: turbonax_nax_bf16.AffineFormat = .{ .bits = bits, .group_size = group_size };
    const scratch_bytes = @as(usize, @intCast(splitk_floats)) * @sizeOf(f32);
    var m: u32 = 1;
    while (m <= max_rows) : (m += 1) {
        // Weights and activations start 16-byte aligned: arena tensors, sliced by whole rows only.
        const plan = turbonax_nax_bf16.affine_matmul.planAffineMatmul(prof, fmt, m, n, k, 0, 0) catch return m;
        if (plan.scratch_bytes > scratch_bytes) return m;
    }
    return null;
}

/// Tile of turbonax's narrow INT8 dense core, read from the graph that generates the kernel.
const NARROW_TILE = blk: {
    @setEvalBranchQuota(200_000);
    for (turbonax_nax_int8.graphs.GRAPHS) |entry| {
        if (std.mem.eql(u8, entry.graph.single.id(), "nax_int8_narrow_m16_bn64_bf16")) break :blk entry.graph.single.matmul.tile_config;
    }
    @compileError("turbonax has no narrow INT8 dense graph");
};

/// The INT8 dense core for `m` rows and `n` output columns. The narrow core takes at most one tile
/// of rows and writes only whole tiles of columns; every other shape needs the 64-row core.
/// Their last bits can differ, so a check step must not get more rows than the narrow tile has.
pub fn denseCoreFor(m: u32, n: u32) turbonax_nax_int8.generic_dispatch.CoreKind {
    return if (m <= NARROW_TILE.bm and n % NARROW_TILE.bn == 0) .narrow_m16_bn64 else .dense_bm64;
}

test "linear_dispatch: denseCoreFor takes the narrow core only for few rows and whole column tiles" {
    try std.testing.expectEqual(.narrow_m16_bn64, denseCoreFor(1, 64));
    try std.testing.expectEqual(.narrow_m16_bn64, denseCoreFor(16, 2048));
    try std.testing.expectEqual(.dense_bm64, denseCoreFor(17, 2048));
    for ([_]u32{ 1, 32, 63, 65, 96 }) |n| try std.testing.expectEqual(.dense_bm64, denseCoreFor(16, n));
}

pub const ActCache = struct {
    /// Pre-rotated `[M, K]` bf16 activation (reused by `M <= 12` HINT8 GEMV).
    x_rot_bf16: ?qs.Tensor = null,
    /// Pre-quantized `[M, K]` int8 activation + `[K/256, M]` f32 scales (reused by `M >= 13` HINT8 NAX).
    x_q: ?qs.Tensor = null,
    x_s: ?qs.Tensor = null,
    /// Set after an unpacked `.hint_v2` dense matmul reads `scratch.trunk_i8` so a subsequent
    /// `.hint_v2` call on the same `ActCache` (back-to-back split linears sharing `trunk_i8`)
    /// emits a WAR barrier before overwriting `scratch.trunk_i8`, while single-linear callers
    /// emit no trailing barrier.
    trunk_i8_in_use: bool = false,
};

pub const LinearScratch = struct {
    /// Optional scratch `[M, K]` bf16 for on-demand H256 rotation (`M <= 12`).
    rot_bf16: ?qs.Tensor = null,
    /// Optional scratch `[M, K]` int8 + `[K/256, M]` f32 for on-demand H256 rotation+quant (`M >= 13`).
    quant_i8: ?qs.Tensor = null,
    quant_s: ?qs.Tensor = null,
    /// Optional per-phase `[N, K]` int8 scratch for transient rank-2 packed-trunk unpack (`M > 12`).
    trunk_i8: ?qs.Tensor = null,
    /// Test-only flag to force `q4_row_inv` on `M = 2..16`, as the reference of the parity test.
    q4_force_row_inv: bool = false,
    /// When true (batched Metal decode `B = 13..16`), keep `.hint8` and `.hint_v2` dense trunk
    /// linears on chunked BF16-act GEMV (`12 + (B - 12)`) instead of switching to INT8-act NAX
    /// GEMM or transient `trunk_i8` unpack. Never set on prefill.
    force_hint8_gemv_chunked: bool = false,
    /// Set only for a step for several requests.
    group_dense: step_kernels.GroupDense = .pieces,
    /// Optional split-K F32 accumulator scratch for `turbonax_nax_bf16.affine_matmul` (`routes/oq4e`).
    affine_splitk_scratch: ?qs.Tensor = null,
    /// PR 1 shadow-check expectation from `step_forms.FormTable` (null = unchecked / non-trunk).
    shadow_expected_dense: ?step_forms.DenseLinearForm = null,
    shadow_regime: forward_plan.ExecRegime = .decode_batch,

    pub fn stepKind(self: LinearScratch) step_kernels.StepDispatchKind {
        return if (self.force_hint8_gemv_chunked) .batched_decode else .prompt_or_verify;
    }
};

/// Single-owner border: whether a packed HINTv2 linear matrix of `rows` rows must unpack to INT8
/// before running served HINT8 dense kernels (`rows > step_kernels.DENSE_GEMV_MAX_ROWS`).
pub fn trunkLinearNeedsUnpack(rows: u32) bool {
    return rows > step_kernels.DENSE_GEMV_MAX_ROWS;
}

/// Rows of each GEMV launch but the last. A BF16 LM head is cut only as `launchRows` says: `isServedLmHeadPair` can
/// refuse the rows of another remainder (2 and 3).
fn gemvLaunchRows(is_lm_head: bool, out_dtype: qs.DType, rows: u32) u32 {
    if (out_dtype == .float32) return turbonax_nax_int8.dispatch.MAX_COMPILED_F32_BM;
    return if (is_lm_head) step_kernels.BatchGroupPolicy.launchRows(rows) else step_kernels.DENSE_GEMV_MAX_ROWS;
}

/// The rows by which `isServedLmHeadPair` decides on an LM head of `rows` rows: those of its first launch.
pub fn lmHeadCheckRows(out_dtype: qs.DType, kind: step_kernels.StepDispatchKind, rows: u32) u32 {
    if (out_dtype == .float32) return @min(rows, turbonax_nax_int8.dispatch.MAX_COMPILED_F32_BM);
    return switch (kind) {
        .batched_decode => step_kernels.BatchGroupPolicy.launchRows(rows),
        .prompt_or_verify => rows,
    };
}

/// Single-owner decision for `.hint_v2` `encodeLinear`: whether `(m, n, k, out_dtype)` dispatches
/// directly to `encodeHintGemv` (chunked when `m > max_chunk`) instead of unpacking into `trunk_i8`.
/// F32 LM-head bypasses the `DENSE_GEMV_MAX_ROWS` unpack border and chunks in `<= MAX_COMPILED_F32_BM`
/// (8)-row slices so `M = 13..64` `decode_batch` never requires a ~485 MiB trunk unpack scratch.
pub fn hintV2UsesMainGemv(m: u32, n: u32, k: u32, out_dtype: qs.DType) bool {
    const is_large_n_lm = n > turbonax_nax_int8.dispatch.MAX_SERVED_NSG4_N;
    const lm_head_check_m: u32 = if (out_dtype == .float32)
        @min(m, turbonax_nax_int8.dispatch.MAX_COMPILED_F32_BM)
    else
        m;
    const is_lm_head = turbonax_nax_int8.dispatch.isServedLmHeadPair(lm_head_check_m, n, k, out_dtype);
    return (!trunkLinearNeedsUnpack(m) or (is_lm_head and out_dtype == .float32)) and
        n > 0 and k > 0 and k <= turbonax_nax_int8.dispatch.MAX_GEMV_K and (k % 256) == 0 and
        (is_lm_head or (out_dtype == .bfloat16 and !is_large_n_lm));
}

test "linear_dispatch: hintV2UsesMainGemv keeps F32 248K LM-head on chunked GEMV through M=64" {
    const vocab: u32 = 248320;
    const k: u32 = 2048;
    // Trunk linear: GEMV for M=1..12 BF16, unpack for M>=13.
    try std.testing.expect(hintV2UsesMainGemv(1, 12288, k, .bfloat16));
    try std.testing.expect(hintV2UsesMainGemv(12, 12288, k, .bfloat16));
    try std.testing.expect(!hintV2UsesMainGemv(13, 12288, k, .bfloat16));
    // 248K BF16 LM-head: served at {1, 4..8}, unserved at {2, 3, 13..64}.
    try std.testing.expect(hintV2UsesMainGemv(1, vocab, k, .bfloat16));
    try std.testing.expect(!hintV2UsesMainGemv(2, vocab, k, .bfloat16));
    try std.testing.expect(!hintV2UsesMainGemv(3, vocab, k, .bfloat16));
    try std.testing.expect(hintV2UsesMainGemv(8, vocab, k, .bfloat16));
    // 248K F32 LM-head: chunked GEMV across all M=1..64 (never falls through to trunk_i8 unpack).
    for ([_]u32{ 1, 2, 3, 8, 12, 13, 16, 32, 64 }) |rows| {
        try std.testing.expect(hintV2UsesMainGemv(rows, vocab, k, .float32));
    }
}

/// Maps a packed trunk `Hint8ExpertFormat` to the single-owner `turbonax_nax_int8.HintPromptFormat`
/// when `served_trunk_decode` is enabled in turbonax, or `null` otherwise.
pub fn hintTrunkFormat(ef: anytype) ?turbonax_nax_int8.HintPromptFormat {
    const fmt: turbonax_nax_int8.HintPromptFormat = switch (ef) {
        .hint4v2_s16d16 => .hint4v2_s16d16,
        .hint5v2_s16d16 => .hint5v2_s16d16,
        .hint6v2_s16d16 => .hint6v2_s16d16,
        else => return null,
    };
    return if (fmt.facts().served_trunk_decode) fmt else null;
}

fn encodeQuantB256IfNeeded(
    dev: qs.Device,
    cache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    act_cache: *ActCache,
    scratch: LinearScratch,
    m_u32: u32,
    k_u32: u32,
) DispatchError!bool {
    if (act_cache.x_q != null and act_cache.x_s != null) return false;
    const dst_q = scratch.quant_i8 orelse return error.MissingActScratch;
    const dst_s = scratch.quant_s orelse return error.MissingActScratch;
    const q_spec: turbonax_quant.quant_b256.QuantB256Spec = if (turbonax_quant.quant_b256.R1_DOMAIN.accepts(m_u32, k_u32) or
        turbonax_quant.quant_b256.MOE_FAST2_DOMAIN.accepts(m_u32, k_u32))
        .{
            .x = x,
            .q = dst_q,
            .s = dst_s,
            .variant = if (k_u32 == 512) .moe_fast2 else .auto,
        }
    else
        .{
            .x = x,
            .q = dst_q,
            .s = dst_s,
            .variant = .auto,
            .floor_s = 1e-20,
        };
    _ = try fc_dispatch.encodeQuantB256(dev, cache, enc, q_spec);
    act_cache.x_q = dst_q;
    act_cache.x_s = dst_s;
    return true;
}

/// A HINT8 dense layer over all rows at once, from rotated BF16 inputs. `GroupDense.inOneLaunch` says for how many.
pub fn encodeHint8OneLaunch(
    dev: qs.Device,
    cache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    y_out: qs.Tensor,
) DispatchError!void {
    // The kernel reads them as tensors of Metal Performance Primitives, and its contract checks only whole elements.
    for ([_]qs.Tensor{ x_rot, w_q, w_s, y_out }) |t| if (t.byteOffset() % 16 != 0) return error.InvalidShape;
    // The tiles of the CommunityServe plugin (`w8a16CfgForShape`).
    const cfg: turbonax_nax_int8.w8a16.W8A16Cfg = if (w_q.shape[0] <= 4096) .bn32_ks4 else .bn64_ks2;
    const m_u32: u32 = @intCast(x_rot.shape[0]);
    const max_m = turbonax_nax_int8.w8a16.B256_MAX_M;
    if (m_u32 <= max_m) {
        _ = try fc_dispatch.encodeW8A16B256PreRotated(dev, cache, enc, .{
            .x_rot = x_rot,
            .wq = w_q,
            .ws = w_s,
            .y = y_out,
            .cfg = cfg,
        });
        return;
    }
    const k_u32: u32 = @intCast(x_rot.shape[1]);
    const n_u32: u32 = @intCast(w_q.shape[0]);
    const x_row_bytes: usize = @as(usize, k_u32) * x_rot.dtype.byteSize();
    const y_row_bytes: usize = @as(usize, n_u32) * y_out.dtype.byteSize();
    const launches: u32 = (m_u32 + max_m - 1) / max_m;
    const chunk_max: u32 = (m_u32 + launches - 1) / launches;
    var row: u32 = 0;
    while (row < m_u32) {
        const chunk: u32 = @min(chunk_max, m_u32 - row);
        var x_sub = try x_rot.advanceBytes(@as(usize, row) * x_row_bytes);
        x_sub.ndim = 2;
        x_sub.shape[0] = @intCast(chunk);
        x_sub.shape[1] = @intCast(k_u32);
        x_sub.strides[0] = @intCast(k_u32);
        x_sub.strides[1] = 1;
        var y_sub = try y_out.advanceBytes(@as(usize, row) * y_row_bytes);
        y_sub.ndim = 2;
        y_sub.shape[0] = @intCast(chunk);
        y_sub.shape[1] = @intCast(n_u32);
        y_sub.strides[0] = @intCast(n_u32);
        y_sub.strides[1] = 1;
        if (x_sub.byteOffset() % 16 != 0 or y_sub.byteOffset() % 16 != 0) return error.InvalidShape;
        _ = try fc_dispatch.encodeW8A16B256PreRotated(dev, cache, enc, .{
            .x_rot = x_sub,
            .wq = w_q,
            .ws = w_s,
            .y = y_sub,
            .cfg = cfg,
        });
        row += chunk;
    }
}

pub const Hint8DenseKind = enum { narrow, fold, fallback };

/// Single-owner regime selector for HINT8 W8A8 dense matmul (`encodeHint8DenseMatmul`
/// and pre-quantized callers such as fused GDN INT8 `out_proj`).
pub fn selectHint8DenseKind(supports_nax: bool, m_u32: u32, n_u32: u32, k_u32: u32) Hint8DenseKind {
    if (supports_nax and
        m_u32 >= turbonax_dense_int8.dense_narrow.MIN_M and
        m_u32 <= turbonax_dense_int8.dense_narrow.MAX_M and
        turbonax_dense_int8.dense_narrow.isSupportedShape(n_u32, k_u32))
        return .narrow;
    if (supports_nax and
        m_u32 >= turbonax_dense_int8.dense_fold.MIN_M and
        m_u32 <= turbonax_dense_int8.dense_fold.MAX_M and
        turbonax_dense_int8.dense_fold.isSupportedShape(n_u32, k_u32))
        return .fold;
    return .fallback;
}

/// Returns true iff `weight` can run through the fast NAX W8A8 dense path (`.narrow` or `.fold`)
/// directly from pre-quantized `(xq, xs)` without falling back to the generic staging path.
pub fn supportsHint8DensePreQuant(
    dev: qs.Device,
    m_u32: u32,
    weight: model_weights.LinearTensor,
) bool {
    if (weight != .hint8) return false;
    const h8 = weight.hint8;
    const n_u32: u32 = @intCast(h8.w_q.shape[0]);
    const k_u32: u32 = @intCast(h8.w_q.shape[1]);
    return selectHint8DenseKind(dev.info.supportsNax(), m_u32, n_u32, k_u32) != .fallback;
}

/// Single-owner HINT8 W8A8 dense matmul consuming pre-quantized `(xq, xs)` (for example emitted
/// directly by fused GDN pooled decode / lazy-verify INT8 quant). Delegates to
/// `encodeHint8DenseMatmul` with a populated `ActCache` so `encodeQuantB256IfNeeded` is skipped.
/// Fails closed with `error.InvalidShape` if `(dev, M, N, K)` is outside the served NAX dense border.
pub fn encodeHint8DensePreQuant(
    dev: qs.Device,
    cache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    xq: qs.Tensor,
    xs: qs.Tensor,
    weight: model_weights.LinearTensor,
    y_out: qs.Tensor,
    group_dense: step_kernels.GroupDense,
) DispatchError!void {
    if (weight != .hint8) return error.InvalidShape;
    const h8 = weight.hint8;
    const m_u32: u32 = @intCast(xq.shape[0]);
    const n_u32: u32 = @intCast(h8.w_q.shape[0]);
    const k_u32: u32 = @intCast(h8.w_q.shape[1]);
    if (selectHint8DenseKind(dev.info.supportsNax(), m_u32, n_u32, k_u32) == .fallback) return error.InvalidShape;
    var act_cache: ActCache = .{ .x_q = xq, .x_s = xs };
    return encodeHint8DenseMatmul(
        dev,
        cache,
        enc,
        xq,
        h8.w_q,
        h8.w_s,
        y_out,
        &act_cache,
        .{ .group_dense = group_dense },
        m_u32,
        n_u32,
        k_u32,
    );
}

fn encodeHint8DenseMatmul(
    dev: qs.Device,
    cache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    y_out: qs.Tensor,
    act_cache: *ActCache,
    scratch: LinearScratch,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
) DispatchError!void {
    if (try encodeQuantB256IfNeeded(dev, cache, enc, x, act_cache, scratch, m_u32, k_u32)) {
        enc.memoryBarrierBuffers();
    }
    const act: turbonax_nax_int8.generic_dispatch.Int8ActSpec = .{
        .x_q = act_cache.x_q.?,
        .x_scales = act_cache.x_s.?,
    };
    switch (selectHint8DenseKind(dev.info.supportsNax(), m_u32, n_u32, k_u32)) {
        .narrow => {
            const narrow_spec: turbonax_dense_int8.DenseNarrowSpec = .{
                .xq = act.x_q,
                .wq = w_q,
                .xs = act.x_scales,
                .ws = w_s,
                .y = y_out,
                .xs_blk_major = true,
            };
            if (scratch.group_dense == .one_launch_i8) {
                _ = try fc_dispatch.encodeDenseNarrow(dev, cache, enc, narrow_spec);
            } else {
                _ = try turbonax_dense_int8.encodeDenseNarrow(dev, cache.raw, enc, narrow_spec);
            }
        },
        .fold => {
            const fold_spec: turbonax_dense_int8.DenseFoldSpec = .{
                .x = act.x_q,
                .w = w_q,
                .xs = act.x_scales,
                .ws = w_s,
                .y = y_out,
                .schedule = .auto,
            };
            if (scratch.group_dense == .one_launch_i8) {
                _ = try fc_dispatch.encodeDenseFoldChecked(dev, cache, enc, fold_spec);
            } else {
                _ = try turbonax_dense_int8.encodeDenseFold(dev, cache.raw, enc, fold_spec);
            }
        },
        .fallback => {
            try fallback_guard.guardSlowFallbackRaw(.linear_staging_dense, @max(n_u32, k_u32) >= 2048, null, m_u32, "hint8", "tnx_staging_int8_dense");
            _ = try turbonax_nax_int8.generic_dispatch.encodeDense(
                dev,
                cache.raw,
                enc,
                denseCoreFor(m_u32, n_u32),
                act,
                .{ .i8_b256f = .{ .w_q = w_q, .w_s = w_s } },
                .none,
                y_out,
            );
        },
    }
}

/// Single-owner GPU token embedding gather (`[M] -> [M, H] BF16`), supporting both plain BF16
/// and natively quantized MLX affine `embed_tokens` (`Q8-G64`, `Q8-G128`, `Q6-G64`, `Q4-G32`)
/// via `turbonax_nax_bf16.embed_gather` with zero load-time dequantization.
pub fn encodeEmbedTake(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    weights: *const model_weights.LoadedQwen4Weights,
    tok_ids: qs.Tensor,
    out_2d: qs.Tensor,
) DispatchError!void {
    switch (weights.embed_tokens) {
        .affine => |af| {
            const fmt: turbonax_nax_bf16.AffineFormat = .{ .bits = af.bits, .group_size = af.group_size };
            _ = try turbonax_nax_bf16.embed_gather.encodeAffineEmbedGather(
                &dev,
                cache,
                enc,
                fmt,
                tok_ids,
                af.w_q,
                af.scales,
                af.biases,
                out_2d,
            );
        },
        .bf16 => |emb| {
            try qs_ops.ops.embedTake(dev, cache, enc, emb, tok_ids, out_2d);
        },
    }
}

/// Single-owner GPU token embedding gather + HC stream replication (`[M] -> [M, HC, H] BF16`).
/// When `weights.embed_tokens` is `.affine`, gathers into `tmp_2d [M, H]` and broadcasts
/// into `out_3d [M, HC, H]` via zero-copy strided copy (or gathers directly when `hc_cnt == 1`).
pub fn encodeEmbedTakeTile(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    weights: *const model_weights.LoadedQwen4Weights,
    tok_ids: qs.Tensor,
    out_3d: qs.Tensor,
    hc_cnt: u32,
    tmp_2d: ?qs.Tensor,
) DispatchError!void {
    switch (weights.embed_tokens) {
        .affine => |af| {
            const m: i32 = tok_ids.shape[0];
            const h: i32 = out_3d.shape[2];
            const fmt: turbonax_nax_bf16.AffineFormat = .{ .bits = af.bits, .group_size = af.group_size };
            if (hc_cnt == 1) {
                var out_2d = try qs.Tensor.initContiguous(out_3d.mtlBuf(), out_3d.byteOffset(), out_3d.hostPtr(), &.{ m, h }, .bfloat16);
                out_2d.owner = out_3d.owner;
                _ = try turbonax_nax_bf16.embed_gather.encodeAffineEmbedGather(
                    &dev,
                    cache,
                    enc,
                    fmt,
                    tok_ids,
                    af.w_q,
                    af.scales,
                    af.biases,
                    out_2d,
                );
                return;
            }
            const g_out = tmp_2d orelse return error.MissingActScratch;
            _ = try turbonax_nax_bf16.embed_gather.encodeAffineEmbedGather(
                &dev,
                cache,
                enc,
                fmt,
                tok_ids,
                af.w_q,
                af.scales,
                af.biases,
                g_out,
            );
            enc.memoryBarrierBuffers();
            var bcast = g_out;
            bcast.ndim = 3;
            bcast.shape = .{ m, @intCast(hc_cnt), h, 0, 0, 0, 0, 0 };
            bcast.strides = .{ @as(i64, h), 0, 1, 0, 0, 0, 0, 0 };
            try qs_ops.ops.copyStrided(dev, cache, enc, bcast, out_3d);
        },
        .bf16 => |emb| {
            try qs_ops.ops.embedTakeTile(dev, cache, enc, emb, tok_ids, out_3d, hc_cnt);
        },
    }
}

/// Encodes `y_out = x @ weight^T` (`[M, K] -> [M, N]`) into `enc` without committing or draining.
/// Populates `act_cache` on demand so sibling projections sharing `x` skip redundant H256/quant.
pub fn encodeLinear(
    dev: qs.Device,
    cache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    weight: model_weights.LinearTensor,
    y_out: qs.Tensor,
    act_cache: *ActCache,
    scratch: LinearScratch,
) DispatchError!void {
    const m: i32 = x.shape[0];
    if (m <= 0) return error.InvalidShape;

    switch (weight) {
        .bf16 => |w| {
            const split_floats = if (dev.info.supportsNax()) qs_ops.mlx_nax_gemm.splitKScratchElemsFor(@intCast(m), @intCast(w.shape[0]), @intCast(w.shape[1]), true) else 0;
            if (split_floats > 0) if (scratch.affine_splitk_scratch) |sk| {
                // Stock MLX splits K at these row counts, which rounds differently from one pass.
                try qs_ops.mlx_nax_gemm.bf16GemmMlxNax(dev, cache.raw, enc, x, w, y_out, sk, true, .mlx);
                enc.memoryBarrierBuffers();
                return;
            };
            try qs_ops.ops.bf16GemmNt(dev, cache.raw, enc, x, w, y_out, .mlx);
        },
        .affine => |af| {
            const m_u32: u32 = @intCast(m);
            if (scratch.shadow_expected_dense) |exp| {
                if (m_u32 > step_forms.OQ4E_FUSED_MAX_ROWS) {
                    try step_forms.shadowCheck(step_forms.DenseLinearForm, .dense_linear, scratch.shadow_regime, m_u32, exp, .affine_matmul);
                }
            }
            const fmt: turbonax_nax_bf16.AffineFormat = .{ .bits = af.bits, .group_size = af.group_size };
            const plan = try turbonax_nax_bf16.affine_matmul.encodeAffineMatmul(
                &dev,
                cache.raw,
                enc,
                fmt,
                x,
                af.w_q,
                af.scales,
                af.biases,
                y_out,
                scratch.affine_splitk_scratch,
            );
            // Serialize reuse of shared `affine_splitk_scratch` across concurrent sibling projections.
            if (plan.scratch_bytes > 0) enc.memoryBarrierBuffers();
        },
        .q4_g64 => |q4| {
            if (m == 1) {
                const q4_spec: turbonax_nax_bf16.q4_row_inv.Q4RowInvSpec = .{
                    .x_in = x,
                    .w_q = q4.w_q,
                    .scales = q4.scales,
                    .biases = q4.biases,
                    .y_out = y_out,
                };
                _ = try fc_dispatch.encodeQ4RowInv(dev, cache, enc, q4_spec);
            } else if (m <= 16) {
                const m_u32: u32 = @intCast(m);
                const n_u32: u32 = @intCast(q4.w_q.shape[0]);
                const k_u32: u32 = @intCast(@as(u64, @intCast(q4.w_q.shape[1])) * 8);
                const can_mlx_qmm = !scratch.q4_force_row_inv and
                    x.dtype == .bfloat16 and y_out.dtype == .bfloat16 and
                    q4.scales.dtype == .bfloat16 and q4.biases.dtype == .bfloat16 and
                    qs_ops.mlx_nax_qmm.scratchBytesNeeded(
                        dev,
                        m_u32,
                        n_u32,
                        k_u32,
                        4,
                        x.byteOffset(),
                        q4.w_q.byteOffset(),
                        q4.scales.byteOffset(),
                    ) == 0;
                if (can_mlx_qmm) {
                    // Row-reusing MLX Q4-G64 GEMM (`affine_qmv_nax` for M=4..16, N>=512, K>=1024;
                    // `qmv_wide` for M=2..3) — loads weights ONCE across all M rows instead of M times.
                    try qs_ops.ops.q4G64Gemm(dev, cache.raw, enc, x, q4.w_q, q4.scales, q4.biases, y_out, .mlx);
                } else {
                    if (!scratch.q4_force_row_inv) {
                        try fallback_guard.guardSlowFallbackRaw(.q4_g64_row_inv_fallback, @max(n_u32, k_u32) >= 2048, null, m_u32, "q4_g64", "q4_row_inv_unaligned");
                    }
                    const q4_spec: turbonax_nax_bf16.q4_row_inv.Q4RowInvSpec = .{
                        .x_in = x,
                        .w_q = q4.w_q,
                        .scales = q4.scales,
                        .biases = q4.biases,
                        .y_out = y_out,
                    };
                    _ = try fc_dispatch.encodeQ4RowInv(dev, cache, enc, q4_spec);
                }
            } else {
                _ = try turbonax_nax_bf16.dispatch.encode(
                    dev,
                    cache.raw,
                    enc,
                    x,
                    .{ .mlx_q4_g64 = .{ .qweight = q4.w_q, .scales = q4.scales, .biases = q4.biases } },
                    .none,
                    y_out,
                );
            }
        },
        .hint_v2 => |hv2| {
            const pfmt = hintTrunkFormat(hv2.format) orelse return error.UnsupportedLinearLayout;
            const n_out: i32 = hv2.w_q.shape[0];
            const k_in: i32 = hv2.w_s.shape[0] * 256;
            const m_u32: u32 = @intCast(m);
            const n_u32: u32 = @intCast(n_out);
            const k_u32: u32 = @intCast(k_in);
            const lm_head_check_m = lmHeadCheckRows(y_out.dtype, scratch.stepKind(), m_u32);
            const is_lm_head = turbonax_nax_int8.dispatch.isServedLmHeadPair(lm_head_check_m, n_u32, k_u32, y_out.dtype);
            const is_large_n_lm_v2 = n_u32 > turbonax_nax_int8.dispatch.MAX_SERVED_NSG4_N;
            const use_main_gemv = hintV2UsesMainGemv(m_u32, n_u32, k_u32, y_out.dtype) or
                (scratch.force_hint8_gemv_chunked and m_u32 <= step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS and
                    n_out > 0 and k_in > 0 and k_u32 <= turbonax_nax_int8.dispatch.MAX_GEMV_K and @mod(k_in, 256) == 0 and
                    (is_lm_head or (y_out.dtype == .bfloat16 and !is_large_n_lm_v2)));
            if (use_main_gemv) {
                const max_chunk = gemvLaunchRows(is_lm_head, y_out.dtype, m_u32);
                if (!is_lm_head) {
                    if (scratch.shadow_expected_dense) |exp| {
                        const actual: step_forms.DenseLinearForm = if (m_u32 <= max_chunk) .gemv_single else .gemv_chunked;
                        try step_forms.shadowCheck(step_forms.DenseLinearForm, .dense_linear, scratch.shadow_regime, m_u32, exp, actual);
                    }
                }
                const x_rot = if (act_cache.x_rot_bf16) |xr| xr else blk: {
                    const dst = scratch.rot_bf16 orelse return error.MissingActScratch;
                    if (!((k_in == 2048 or k_in == 1024) and dst.dtype == .bfloat16 and turbonax_quant.hint8_rot.Domain.accepts(@intCast(m), @intCast(k_in)))) {
                        try fallback_guard.guardSlowFallbackRaw(.linear_staging_h256_rot, k_u32 == 2048, null, m_u32, "hint8", "tnx_staging_h256_rot");
                    }
                    const rot_spec: turbonax_quant.hint8_rot.Hint8RotSpec = .{
                        .x = x,
                        .x_rot = dst,
                    };
                    _ = try fc_dispatch.encodeHint8Rot(dev, cache, enc, rot_spec);
                    enc.memoryBarrierBuffers();
                    act_cache.x_rot_bf16 = dst;
                    break :blk dst;
                };
                qwen4_model.kernel_hook.emit(.{ .kernel = "tnx_nax_int8_hint_gemv", .stage = "linear", .m_rows = m_u32 });
                if (m_u32 <= max_chunk) {
                    _ = try fc_dispatch.encodeHintGemv(dev, cache, enc, .{
                        .format = pfmt,
                        .x_in = x_rot,
                        .w_q = hv2.w_q,
                        .w_ms = hv2.w_m,
                        .w_s = hv2.w_s,
                        .y_out = y_out,
                    });
                } else {
                    const x_row_bytes: usize = @as(usize, k_u32) * x_rot.dtype.byteSize();
                    const y_row_bytes: usize = @as(usize, n_u32) * y_out.dtype.byteSize();
                    var row: u32 = 0;
                    while (row < m_u32) {
                        const chunk: u32 = @min(max_chunk, m_u32 - row);
                        var x_sub = try x_rot.advanceBytes(@as(usize, row) * x_row_bytes);
                        x_sub.ndim = 2;
                        x_sub.shape[0] = @intCast(chunk);
                        x_sub.shape[1] = k_in;
                        x_sub.strides[0] = k_in;
                        x_sub.strides[1] = 1;
                        var y_sub = try y_out.advanceBytes(@as(usize, row) * y_row_bytes);
                        y_sub.ndim = 2;
                        y_sub.shape[0] = @intCast(chunk);
                        y_sub.shape[1] = n_out;
                        y_sub.strides[0] = n_out;
                        y_sub.strides[1] = 1;
                        _ = try fc_dispatch.encodeHintGemv(dev, cache, enc, .{
                            .format = pfmt,
                            .x_in = x_sub,
                            .w_q = hv2.w_q,
                            .w_ms = hv2.w_m,
                            .w_s = hv2.w_s,
                            .y_out = y_sub,
                        });
                        row += chunk;
                    }
                }
            } else {
                if (!is_lm_head) {
                    if (scratch.shadow_expected_dense) |exp| {
                        try step_forms.shadowCheck(step_forms.DenseLinearForm, .dense_linear, scratch.shadow_regime, m_u32, exp, .prefill_i8);
                    }
                }
                const raw_i8 = scratch.trunk_i8 orelse return error.MissingActScratch;
                const need_bytes: usize = @as(usize, n_u32) * @as(usize, k_u32);
                if (raw_i8.nbytes() < need_bytes) return error.InvalidShape;
                var w_i8 = try qs.Tensor.initContiguous(raw_i8.mtlBuf(), raw_i8.byteOffset(), raw_i8.hostPtr(), &.{ n_out, k_in }, .int8);
                w_i8.owner = raw_i8.owner;
                // Drain a prior unpacked `.hint_v2` consumer sharing this `ActCache` (split linears)
                // before overwriting `scratch.trunk_i8`; single-linear callers avoid a trailing drain.
                if (act_cache.trunk_i8_in_use) {
                    enc.memoryBarrierBuffers();
                    act_cache.trunk_i8_in_use = false;
                }
                // Overlap disjoint activation `quant_b256` with `encodeHintTrunkUnpack` before one barrier.
                _ = try encodeQuantB256IfNeeded(dev, cache, enc, x, act_cache, scratch, m_u32, k_u32);
                _ = try turbonax_nax_int8.encodeHintTrunkUnpack(dev, cache.raw, enc, .{
                    .format = pfmt,
                    .total_rows = n_u32,
                    .k_dim = k_u32,
                    .w_pack = hv2.w_q,
                    .m_scales = hv2.w_m,
                    .q_out = w_i8,
                });
                enc.memoryBarrierBuffers();
                try encodeHint8DenseMatmul(dev, cache, enc, x, w_i8, hv2.w_s, y_out, act_cache, scratch, m_u32, n_u32, k_u32);
                act_cache.trunk_i8_in_use = true;
            }
        },
        .hint8 => |h8| {
            const n_out: i32 = h8.w_q.shape[0];
            const k_in: i32 = h8.w_q.shape[1];
            const m_u32: u32 = @intCast(m);
            const n_u32: u32 = @intCast(n_out);
            const k_u32: u32 = @intCast(k_in);
            const is_large_n_lm = n_u32 > turbonax_nax_int8.dispatch.MAX_SERVED_NSG4_N;
            // F32 LM-head accepts all `1..MAX_COMPILED_F32_BM` chunks; BF16 LM-head is non-contiguous
            // (`{1, 4..16}`, keeping `2, 3` on F32), so a batch cuts it into balanced halves only.
            const lm_head_check_m = lmHeadCheckRows(y_out.dtype, scratch.stepKind(), m_u32);
            const is_lm_head = turbonax_nax_int8.dispatch.isServedLmHeadPair(lm_head_check_m, n_u32, k_u32, y_out.dtype);
            const max_gemv_m: u32 = if (scratch.force_hint8_gemv_chunked)
                step_kernels.BatchGroupPolicy.SERVED_STEP_ROWS
            else
                step_kernels.DENSE_GEMV_MAX_ROWS;
            const use_main_gemv = m_u32 <= max_gemv_m and
                n_out > 0 and k_in > 0 and k_u32 <= turbonax_nax_int8.dispatch.MAX_GEMV_K and @mod(k_in, 256) == 0 and
                (is_lm_head or (y_out.dtype == .bfloat16 and !is_large_n_lm));
            const one_launch = use_main_gemv and !is_lm_head and dev.info.supportsNax() and scratch.group_dense.inOneLaunch(m_u32);
            const dense_narrow_supported = turbonax_dense_int8.dense_narrow.isSupportedShape(n_u32, k_u32);
            if (one_launch and scratch.group_dense == .one_launch_i8 and dense_narrow_supported) {
                if (scratch.shadow_expected_dense) |exp| {
                    const actual: step_forms.DenseLinearForm = if (selectHint8DenseKind(dev.info.supportsNax(), m_u32, n_u32, k_u32) == .narrow)
                        .one_launch_i8_narrow
                    else
                        .one_launch_i8_fold;
                    try step_forms.shadowCheck(step_forms.DenseLinearForm, .dense_linear, scratch.shadow_regime, m_u32, step_forms.denseLinearForShape(exp, dense_narrow_supported), actual);
                }
                for ([_]qs.Tensor{ h8.w_q, h8.w_s, y_out }) |t| if (t.byteOffset() % 16 != 0) return error.InvalidShape;
                try encodeHint8DenseMatmul(dev, cache, enc, x, h8.w_q, h8.w_s, y_out, act_cache, scratch, m_u32, n_u32, k_u32);
            } else if (use_main_gemv or m <= 4) {
                const x_rot = if (act_cache.x_rot_bf16) |xr| xr else blk: {
                    const dst = scratch.rot_bf16 orelse return error.MissingActScratch;
                    if (!((k_in == 2048 or k_in == 1024) and dst.dtype == .bfloat16 and turbonax_quant.hint8_rot.Domain.accepts(@intCast(m), @intCast(k_in)))) {
                        try fallback_guard.guardSlowFallbackRaw(.linear_staging_h256_rot, k_u32 == 2048, null, m_u32, "hint8", "tnx_staging_h256_rot");
                    }
                    const rot_spec: turbonax_quant.hint8_rot.Hint8RotSpec = .{
                        .x = x,
                        .x_rot = dst,
                    };
                    _ = try fc_dispatch.encodeHint8Rot(dev, cache, enc, rot_spec);
                    enc.memoryBarrierBuffers();
                    act_cache.x_rot_bf16 = dst;
                    break :blk dst;
                };
                if (use_main_gemv) {
                    qwen4_model.kernel_hook.emit(.{ .kernel = "tnx_nax_int8_gemv", .stage = "linear", .m_rows = m_u32 });
                    const max_chunk = gemvLaunchRows(is_lm_head, y_out.dtype, m_u32);
                    if (!is_lm_head) {
                        if (scratch.shadow_expected_dense) |exp| {
                            const actual: step_forms.DenseLinearForm = if (m_u32 <= max_chunk)
                                .gemv_single
                            else if (one_launch)
                                .one_launch_bf16
                            else
                                .gemv_chunked;
                            try step_forms.shadowCheck(step_forms.DenseLinearForm, .dense_linear, scratch.shadow_regime, m_u32, step_forms.denseLinearForShape(exp, dense_narrow_supported), actual);
                        }
                    }
                    if (m_u32 <= max_chunk) {
                        const gemv_spec: turbonax_nax_int8.dispatch.GemvSpec = .{
                            .x_in = x_rot,
                            .w_q = h8.w_q,
                            .w_s = h8.w_s,
                            .y_out = y_out,
                        };
                        _ = try fc_dispatch.encodeGemv(dev, cache, enc, gemv_spec);
                    } else if (one_launch) {
                        try encodeHint8OneLaunch(dev, cache, enc, x_rot, h8.w_q, h8.w_s, y_out);
                    } else {
                        const x_row_bytes: usize = @as(usize, k_u32) * x_rot.dtype.byteSize();
                        const y_row_bytes: usize = @as(usize, n_u32) * y_out.dtype.byteSize();
                        var row: u32 = 0;
                        while (row < m_u32) {
                            const chunk: u32 = @min(max_chunk, m_u32 - row);
                            var x_sub = try x_rot.advanceBytes(@as(usize, row) * x_row_bytes);
                            x_sub.ndim = 2;
                            x_sub.shape[0] = @intCast(chunk);
                            x_sub.shape[1] = k_in;
                            x_sub.strides[0] = k_in;
                            x_sub.strides[1] = 1;
                            var y_sub = try y_out.advanceBytes(@as(usize, row) * y_row_bytes);
                            y_sub.ndim = 2;
                            y_sub.shape[0] = @intCast(chunk);
                            y_sub.shape[1] = n_out;
                            y_sub.strides[0] = n_out;
                            y_sub.strides[1] = 1;
                            const sub_spec: turbonax_nax_int8.dispatch.GemvSpec = .{
                                .x_in = x_sub,
                                .w_q = h8.w_q,
                                .w_s = h8.w_s,
                                .y_out = y_sub,
                            };
                            _ = try fc_dispatch.encodeGemv(dev, cache, enc, sub_spec);
                            row += chunk;
                        }
                    }
                } else {
                    try fallback_guard.guardSlowFallbackRaw(.linear_staging_gemv, @max(n_u32, k_u32) >= 2048, null, m_u32, "hint8", "tnx_staging_int8_gemv");
                    _ = try turbonax_nax_int8.generic_dispatch.encodeGemv(
                        dev,
                        cache.raw,
                        enc,
                        x_rot,
                        .{ .i8_b256f = .{ .w_q = h8.w_q, .w_s = h8.w_s } },
                        .none,
                        y_out,
                    );
                }
            } else {
                if (!is_lm_head) {
                    if (scratch.shadow_expected_dense) |exp| {
                        try step_forms.shadowCheck(step_forms.DenseLinearForm, .dense_linear, scratch.shadow_regime, m_u32, exp, .prefill_i8);
                    }
                }
                try encodeHint8DenseMatmul(dev, cache, enc, x, h8.w_q, h8.w_s, y_out, act_cache, scratch, m_u32, n_u32, k_u32);
            }
        },
    }
}

test "linear_dispatch: compiles cleanly against turbonax nax_bf16, nax_int8, and qwen4" {
    _ = &encodeLinear;
    const ac: ActCache = .{};
    try std.testing.expect(ac.x_rot_bf16 == null);
}

test "linear_dispatch (#349): packed-trunk unpack border and served trunk formats stay single-owner" {
    const testing = std.testing;
    try testing.expect(!trunkLinearNeedsUnpack(1));
    try testing.expect(!trunkLinearNeedsUnpack(12));
    try testing.expect(trunkLinearNeedsUnpack(13));
    try testing.expect(trunkLinearNeedsUnpack(64));

    const EF = @import("../config.zig").Hint8ExpertFormat;
    try testing.expectEqual(@as(?turbonax_nax_int8.HintPromptFormat, null), hintTrunkFormat(EF.hint8));
    try testing.expectEqual(@as(?turbonax_nax_int8.HintPromptFormat, null), hintTrunkFormat(EF.hint4l_g16));
    try testing.expectEqual(@as(?turbonax_nax_int8.HintPromptFormat, null), hintTrunkFormat(EF.hint2v2_s4d8));
    try testing.expectEqual(@as(?turbonax_nax_int8.HintPromptFormat, null), hintTrunkFormat(EF.hint3v2_s16d16));
    try testing.expectEqual(
        if (turbonax_nax_int8.HintPromptFormat.hint4v2_s16d16.facts().served_trunk_decode)
            @as(?turbonax_nax_int8.HintPromptFormat, .hint4v2_s16d16)
        else
            null,
        hintTrunkFormat(EF.hint4v2_s16d16),
    );
    try testing.expectEqual(
        if (turbonax_nax_int8.HintPromptFormat.hint5v2_s16d16.facts().served_trunk_decode)
            @as(?turbonax_nax_int8.HintPromptFormat, .hint5v2_s16d16)
        else
            null,
        hintTrunkFormat(EF.hint5v2_s16d16),
    );
    try testing.expectEqual(
        if (turbonax_nax_int8.HintPromptFormat.hint6v2_s16d16.facts().served_trunk_decode)
            @as(?turbonax_nax_int8.HintPromptFormat, .hint6v2_s16d16)
        else
            null,
        hintTrunkFormat(EF.hint6v2_s16d16),
    );
}

test "linear_dispatch: selectHint8DenseKind pins single-owner narrow/fold/fallback borders" {
    const testing = std.testing;
    // Narrow+fold shape (N=12288, K=2048): M=1..32 -> narrow, M=33..128+ -> fold.
    for ([_]u32{ 1, 12, 13, 16, 32 }) |m| {
        try testing.expectEqual(Hint8DenseKind.narrow, selectHint8DenseKind(true, m, 12288, 2048));
    }
    for ([_]u32{ 33, 48, 64, 128 }) |m| {
        try testing.expectEqual(Hint8DenseKind.fold, selectHint8DenseKind(true, m, 12288, 2048));
    }
    // Served GDN out_proj shape (N=2048, K=4096, fold-only): M=1..128+ -> fold.
    for ([_]u32{ 1, 12, 13, 16, 32, 33, 48, 64, 128 }) |m| {
        try testing.expectEqual(Hint8DenseKind.fold, selectHint8DenseKind(true, m, 2048, 4096));
    }
    // Non-NAX, M=0, M>FOLD_MAX_M, or unsupported (N, K) -> fallback.
    try testing.expectEqual(Hint8DenseKind.fallback, selectHint8DenseKind(false, 16, 12288, 2048));
    try testing.expectEqual(Hint8DenseKind.fallback, selectHint8DenseKind(false, 16, 2048, 4096));
    try testing.expectEqual(Hint8DenseKind.fallback, selectHint8DenseKind(false, 64, 2048, 4096));
    try testing.expectEqual(Hint8DenseKind.fallback, selectHint8DenseKind(true, 0, 2048, 4096));
    try testing.expectEqual(Hint8DenseKind.fallback, selectHint8DenseKind(true, turbonax_dense_int8.dense_fold.MAX_M + 1, 2048, 4096));
    try testing.expectEqual(Hint8DenseKind.fallback, selectHint8DenseKind(true, 16, 2048, 4096 + 256));
    try testing.expectEqual(Hint8DenseKind.fallback, selectHint8DenseKind(true, 64, 2048, 4096 + 256));
}
