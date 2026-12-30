// SPDX-License-Identifier: Apache-2.0
//! In-checkpoint Multi-Token Prediction (MTP) drafter & shared QSA raw-key commit helpers
//! for `quicksilver-ai/qwen4`.
//!
//! Architecture:
//!   - `encodeQsaAppendRawKeys`: single-owner QSA pool/tail updater used by BOTH trunk
//!     `commitSpeculativeRound` (`pos_base == 0`) AND MTP head (`pos_base == 1`).
//!   - `encodeMtpObservePairs`: populates live MTP head KV/QSA caches (`project == .none`:
//!     skips SDPA, `o_proj`, `hc_mlp`, `MoE`, `mixer`, `lm_head` completely).
//!   - `runMtpDraftStep`: drafts `1..MAX_DRAFT_TOKENS` (`1..7`) tokens strictly READ-ONLY
//!     on live MTP KV/QSA caches, populating `mtp_st.draft_{k,v,kraw}[0]` so
//!     `encodeMtpCommit` reuses position 0 with zero extra MTP forward on `accepted == 0`.
//!   - `encodeMtpCommit`: called inside the ONE single-owner `commitSpeculativeRound` CB to
//!     advance live MTP head KV/QSA and `last_stream` atomically for ANY `accepted` (`0..7`).

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_hc = @import("turbonax_hc");
const turbonax_quant = @import("turbonax_quant");
const qwen4_model = @import("qwen4_model");

const config = @import("../config.zig");
const route = @import("../route.zig");
const model_weights = @import("model_weights.zig");
const fc_dispatch = @import("fc_dispatch.zig");
const linear_dispatch = @import("linear_dispatch.zig");
const spec_decode = @import("spec_decode.zig");
const gpu_token_ids = @import("gpu_token_ids.zig");
const forward_dataflow = @import("../routes/forward_dataflow.zig");

pub const MtpError = forward_dataflow.DataflowError || error{
    MtpWeightsMissing,
    MtpPositionGap,
    InvalidDraftDepth,
};

/// Intra-CommandBuffer scratch bump cursor over an existing `qs.Arena` (or a size-only planning
/// cursor with `arena == null` so `planOpen` and the drafter share ONE exact allocator).
/// Unlike `qs.Arena.restore()` (which enforces cross-CB `waitForReuse()` and returns `Error.Busy`
/// while an encoder is open), `ScratchCursor.rewind()` safely reuses scratch across sequential
/// chunks inside ONE CommandBuffer after `enc.memoryBarrierBuffers()`.
/// Rows that one MTP observe pass can cover, the largest first; the next pass takes the rest. A pass reuses the
/// scratch of the finished trunk step, so `MetalExecutor.OpenPlan` takes the largest size that needs no more
/// scratch than the last one. A pass needs about 0.23 MiB for each row, and oQ4e 8 MiB more.
pub const OBSERVE_ROWS = [_]u32{ 4096, 2048, 1024, 512, MIN_OBSERVE_ROWS };
pub const MIN_OBSERVE_ROWS = spec_decode.MIN_OBSERVE_ROWS;
pub const MAX_OBSERVE_ROWS: u32 = OBSERVE_ROWS[0];

pub const ScratchCursor = struct {
    arena: ?*const qs.Arena,
    offset: usize,
    high_water: usize,

    pub fn fromArenaAt(arena: *const qs.Arena, base_offset: usize) ScratchCursor {
        return .{ .arena = arena, .offset = base_offset, .high_water = base_offset };
    }

    pub fn fromArena(arena: *const qs.Arena) ScratchCursor {
        return .{ .arena = arena, .offset = arena.offset, .high_water = arena.offset };
    }

    /// Size-only planning cursor (`arena == null`): computes the exact 256-byte-aligned high-water
    /// mark of the live allocator without touching GPU memory.
    pub fn initPlan() ScratchCursor {
        return .{ .arena = null, .offset = 0, .high_water = 0 };
    }

    pub fn save(self: *const ScratchCursor) usize {
        return self.offset;
    }

    pub fn rewind(self: *ScratchCursor, saved: usize) void {
        std.debug.assert(saved <= self.offset);
        self.offset = saved;
    }

    pub fn allocTensor(self: *ScratchCursor, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
        const t = try qs.Tensor.initContiguous(null, 0, null, dims, dtype);
        const start = std.mem.alignForward(usize, self.offset, 256);
        const size = @max(t.nbytes(), 16);
        const end = std.math.add(usize, start, size) catch return qs.Error.ArenaOutOfMemory;
        if (self.arena) |ar| {
            if (end > ar.capacity()) return qs.Error.ArenaOutOfMemory;
            self.offset = end;
            if (end > self.high_water) self.high_water = end;
            return t.rebindBuffer(ar.buf.raw, ar.buf.ptr, start, ar.ownerHold());
        }
        self.offset = end;
        if (end > self.high_water) self.high_water = end;
        return t;
    }
};

const viewAs = forward_dataflow.viewAs;

fn viewBhsdFromMhd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var out = t;
    out.ndim = 4;
    out.shape = .{ 1, h, m, d, 0, 0, 0, 0 };
    out.strides = .{ @as(i64, m) * @as(i64, h) * @as(i64, d), @as(i64, d), @as(i64, h) * @as(i64, d), 1, 0, 0, 0, 0 };
    return out;
}

fn viewMhdFromBhsd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var out = t;
    out.ndim = 3;
    out.shape = .{ m, h, d, 0, 0, 0, 0, 0 };
    out.strides = .{ @as(i64, d), @as(i64, m) * @as(i64, d), 1, 0, 0, 0, 0, 0 };
    return out;
}

/// Wave-4 bit-exact F32 `mlx_fast_rope` `[cos(rope_dims/2), sin(rope_dims/2)]` row builder.
pub fn fillRopeAnglesRow(dst: []f32, pos: u32, rope_dims: u32, rope_theta: f32) void {
    const half = rope_dims / 2;
    const p_f: f32 = @floatFromInt(pos);
    const d_f: f32 = @floatFromInt(rope_dims);
    const log2_theta: f32 = @log2(rope_theta);
    for (0..half) |i| {
        const exp_arg: f32 = (-@as(f32, @floatFromInt(2 * i)) / d_f) * log2_theta;
        const ang: f32 = p_f * std.math.exp2(exp_arg);
        dst[i] = @cos(ang);
        dst[half + i] = @sin(ang);
    }
}

/// Fills linear-chain `gids [n_extra * n_q * ratio]` and `vflags [n_extra * n_q]` for
/// `turbonax_qsa.encodeScoreDecodeExtra`.
pub fn fillLinearScoreExtraTables(
    gids_dst: []i32,
    vflags_dst: []i32,
    n_q: u32,
    n_htail: u32,
    n_extra: u32,
    ratio: u32,
) void {
    for (0..n_extra) |b_idx| {
        const blk_end: u32 = @intCast((b_idx + 1) * ratio);
        for (0..n_q) |r| {
            const vis_idx = b_idx * n_q + r;
            const vis_len: u32 = n_htail + @as(u32, @intCast(r)) + 1;
            const g_base = vis_idx * ratio;
            if (blk_end <= vis_len) {
                vflags_dst[vis_idx] = 1;
                for (0..ratio) |j| {
                    gids_dst[g_base + j] = @intCast(b_idx * ratio + j);
                }
            } else {
                vflags_dst[vis_idx] = 0;
                for (0..ratio) |j| {
                    gids_dst[g_base + j] = 0;
                }
            }
        }
    }
}

/// Pre-allocated host-staged scratch tensors for MTP open-CommandBuffer work.
/// MUST live in `PHASE_PERSISTENT` (or monotonically allocated before any `ScratchCursor`
/// GPU overlay/rewind) so NO earlier GPU dispatch in the same CommandBuffer can ever
/// overwrite CPU-staged inputs before the MTP kernels execute.
pub const MtpHostScratch = struct {
    /// `[>= max_tokens] i32` — token IDs consumed by `qs.ops.embedTake`.
    tok_ids: qs.Tensor,
    /// `[>= max_new_qsa_blocks] i32` — absolute block RoPE offsets for `qs.ops.ropeDynamic`.
    qsa_offs: qs.Tensor,
    /// Optional `[>= min(max_tokens, MAX_OBSERVE_ROWS), hc_lowrank] bf16` filled with `1.0` (legacy HC only).
    ones_lr: ?qs.Tensor = null,
    /// Optional `[1] bf16` filled with `2.0` (legacy HC only).
    two_s: ?qs.Tensor = null,
};

const QsaAppendScratch = struct {
    cat_buf: ?qs.Tensor,
    fallback: ?struct {
        in_f32: qs.Tensor,
        mean_f32: qs.Tensor,
        mean_bf16: qs.Tensor,
        norm_bf16: qs.Tensor,
        rot_bf16: qs.Tensor,
    },
};

fn allocQsaAppendScratch(
    scratch: *ScratchCursor,
    cfg: config.Config,
    n_rows: u32,
    t_len: u32,
    n_new_clamped: u32,
) qs.Error!QsaAppendScratch {
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_rope_dim: u32 = @min(cfg.rotaryDims(), qsa_hd);
    const cat_len: u32 = t_len + n_rows;
    const cat_buf: ?qs.Tensor = if (t_len > 0)
        try scratch.allocTensor(&.{ @intCast(cat_len), @intCast(qsa_hd) }, .bfloat16)
    else
        null;
    const use_fast_pool = (qsa_hd == 128 and (qsa_rope_dim == 0 or qsa_rope_dim == 64 or qsa_rope_dim == 128));
    if (n_new_clamped > 0 and !use_fast_pool) {
        const nn: i32 = @intCast(n_new_clamped);
        return .{
            .cat_buf = cat_buf,
            .fallback = .{
                .in_f32 = try scratch.allocTensor(&.{ nn, @intCast(ratio), @intCast(qsa_hd) }, .float32),
                .mean_f32 = try scratch.allocTensor(&.{ nn, @intCast(qsa_hd) }, .float32),
                .mean_bf16 = try scratch.allocTensor(&.{ nn, @intCast(qsa_hd) }, .bfloat16),
                .norm_bf16 = try scratch.allocTensor(&.{ nn, @intCast(qsa_hd) }, .bfloat16),
                .rot_bf16 = try scratch.allocTensor(&.{ nn, @intCast(qsa_hd) }, .bfloat16),
            },
        };
    }
    return .{ .cat_buf = cat_buf, .fallback = null };
}

/// Appends `k_raw [n_rows, qsa_hd]` bf16 into persistent `(k_pool, raw_tail)` with exact
/// pooled-block RoPE (`pos = pos_base + (nb_cached + i) * ratio`), updating `nb_cached` & `tail_len`.
/// When `pos_base != 0` and `n_new_clamped > 1`, `offs_host` MUST point to a non-overlaid
/// host-staged `[>= n_new_clamped] i32` tensor (never inside a rewound/overlaid `ScratchCursor`).
pub fn encodeQsaAppendRawKeys(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *ScratchCursor,
    idx_k_norm: qs.Tensor,
    k_raw: qs.Tensor,
    k_pool: qs.Tensor,
    raw_tail: qs.Tensor,
    nb_cached: *u32,
    tail_len: *u32,
    n_rows: u32,
    pos_base: u32,
    cfg: config.Config,
    offs_host: ?qs.Tensor,
) MtpError!void {
    if (n_rows == 0) return;
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    const t_len = tail_len.*;
    const cat_len = t_len + n_rows;
    const n_new = cat_len / ratio;
    const pool_cap: u32 = @intCast(k_pool.shape[0]);
    const n_new_clamped: u32 = if (nb_cached.* < pool_cap) @min(n_new, pool_cap - nb_cached.*) else 0;
    const sc = try allocQsaAppendScratch(scratch, cfg, n_rows, t_len, n_new_clamped);
    try encodeQsaAppendRawKeysWithScratch(dev, pcache, enc, sc, idx_k_norm, k_raw, k_pool, raw_tail, nb_cached, tail_len, n_rows, pos_base, cfg, offs_host);
}

fn encodeQsaAppendRawKeysWithScratch(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: QsaAppendScratch,
    idx_k_norm: qs.Tensor,
    k_raw: qs.Tensor,
    k_pool: qs.Tensor,
    raw_tail: qs.Tensor,
    nb_cached: *u32,
    tail_len: *u32,
    n_rows: u32,
    pos_base: u32,
    cfg: config.Config,
    offs_host: ?qs.Tensor,
) MtpError!void {
    if (n_rows == 0) return;
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_rope_dim: u32 = @min(cfg.rotaryDims(), qsa_hd);

    const t_len = tail_len.*;
    const cat_len = t_len + n_rows;
    const n_new = cat_len / ratio;
    const rem = cat_len % ratio;
    const pool_cap: u32 = @intCast(k_pool.shape[0]);
    const n_new_clamped: u32 = if (nb_cached.* < pool_cap) @min(n_new, pool_cap - nb_cached.*) else 0;

    if (!forward_dataflow.QsaServingPolicy.usePoolKWithTail(n_new)) {
        // Tail-only append (`t_len + n_rows < ratio`): copy `k_raw` directly into
        // `raw_tail[t_len .. t_len + n_rows]` via `copyStrided` (exact `main` launch).
        if (rem > 0) {
            const k_raw_2d = try viewAs(k_raw, &.{ @intCast(n_rows), @intCast(qsa_hd) }, .bfloat16);
            const tail_off_b: usize = @as(usize, t_len) * @as(usize, qsa_hd) * 2;
            const tail_dst = try viewAs(try raw_tail.advanceBytes(tail_off_b), &.{ @intCast(n_rows), @intCast(qsa_hd) }, .bfloat16);
            try qs_ops.ops.copyStrided(dev, pcache.raw, enc, k_raw_2d, tail_dst);
            enc.memoryBarrierBuffers();
        }
        tail_len.* = rem;
        return;
    }

    if (qsa_hd == 128 and
        (qsa_rope_dim == 0 or qsa_rope_dim == 64 or qsa_rope_dim == 128) and
        ratio >= 1 and ratio <= 64 and
        t_len < ratio and
        n_new > 0 and
        n_new == n_new_clamped and
        raw_tail.shape[0] >= @as(i32, @intCast(ratio)))
    {
        const k_raw_2d = try viewAs(k_raw, &.{ @intCast(n_rows), 128 }, .bfloat16);
        _ = try fc_dispatch.encodeQsaPoolKPrepWithTail(dev, pcache, enc, .{
            .raw_tail = raw_tail,
            .k_raw = k_raw_2d,
            .norm_w = idx_k_norm,
            .k_pool = k_pool,
            .t_len = t_len,
            .k_commit = n_rows,
            .ratio = ratio,
            .nb_cached = nb_cached.*,
            .rope_dims = qsa_rope_dim,
            .pos_base = pos_base,
            .eps = cfg.rms_norm_eps,
            .rope_theta = cfg.rope_theta,
        });
        enc.memoryBarrierBuffers();
        nb_cached.* += n_new_clamped;
        tail_len.* = rem;
        return;
    }

    var cat_k_view = try viewAs(k_raw, &.{ @intCast(n_rows), @intCast(qsa_hd) }, .bfloat16);
    if (t_len > 0) {
        const tail_src = try viewAs(raw_tail, &.{ @intCast(t_len), @intCast(qsa_hd) }, .bfloat16);
        const cat_buf = sc.cat_buf.?;
        try qs_ops.ops.concatAxis2(dev, pcache.raw, enc, tail_src, cat_k_view, cat_buf, 1, t_len, n_rows, qsa_hd);
        enc.memoryBarrierBuffers();
        cat_k_view = cat_buf;
    }

    if (n_new_clamped > 0) {
        if (qsa_hd == 128 and (qsa_rope_dim == 0 or qsa_rope_dim == 64 or qsa_rope_dim == 128)) {
            _ = try qwen4_model.dispatch.encodeQsaPoolKPrep(dev, pcache.raw, enc, .{
                .k_cat = cat_k_view,
                .norm_w = idx_k_norm,
                .k_pool = k_pool,
                .n_blocks = n_new_clamped,
                .ratio = ratio,
                .nb_cached = nb_cached.*,
                .rope_dims = qsa_rope_dim,
                .pos_base = pos_base,
                .eps = cfg.rms_norm_eps,
                .rope_theta = cfg.rope_theta,
            });
            enc.memoryBarrierBuffers();
            nb_cached.* += n_new_clamped;
        } else {
            const nn: i32 = @intCast(n_new_clamped);
            const full_k_3d = try viewAs(cat_k_view, &.{ nn, @intCast(ratio), @intCast(qsa_hd) }, .bfloat16);
            const fb = sc.fallback.?;
            const in_f32 = fb.in_f32;
            const mean_f32 = fb.mean_f32;
            const mean_bf16 = fb.mean_bf16;
            const norm_bf16 = fb.norm_bf16;
            const rot_bf16 = fb.rot_bf16;

            try qs_ops.ops.cast(dev, pcache.raw, enc, full_k_3d, in_f32);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.reduceAxis(dev, pcache.raw, enc, in_f32, mean_f32, 1, .mean, .mlx);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.cast(dev, pcache.raw, enc, mean_f32, mean_bf16);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, mean_bf16, idx_k_norm, norm_bf16, cfg.rms_norm_eps, .fast_lossless);
            enc.memoryBarrierBuffers();

            if (pos_base == 0) {
                try qs_ops.ops.rope(
                    dev,
                    pcache.raw,
                    enc,
                    try viewAs(norm_bf16, &.{ 1, 1, nn, @intCast(qsa_hd) }, .bfloat16),
                    try viewAs(rot_bf16, &.{ 1, 1, nn, @intCast(qsa_hd) }, .bfloat16),
                    qsa_rope_dim,
                    false,
                    cfg.rope_theta,
                    @floatFromInt(ratio),
                    @intCast(nb_cached.*),
                    .mlx,
                );
            } else if (n_new_clamped == 1) {
                const abs_blk: i32 = @intCast(pos_base + nb_cached.* * ratio);
                try qs_ops.ops.rope(
                    dev,
                    pcache.raw,
                    enc,
                    try viewAs(norm_bf16, &.{ 1, 1, 1, @intCast(qsa_hd) }, .bfloat16),
                    try viewAs(rot_bf16, &.{ 1, 1, 1, @intCast(qsa_hd) }, .bfloat16),
                    qsa_rope_dim,
                    false,
                    cfg.rope_theta,
                    1.0,
                    abs_blk,
                    .mlx,
                );
            } else {
                const offs_base = offs_host orelse return error.InvalidShape;
                const offs = try viewAs(offs_base, &.{nn}, .int32);
                const os = offs.hostSlice(i32) orelse return error.InvalidShape;
                for (0..n_new_clamped) |bi| {
                    os[bi] = @intCast(pos_base + (nb_cached.* + @as(u32, @intCast(bi))) * ratio);
                }
                try qs_ops.ops.ropeDynamic(
                    dev,
                    pcache.raw,
                    enc,
                    try viewAs(norm_bf16, &.{ nn, 1, 1, @intCast(qsa_hd) }, .bfloat16),
                    offs,
                    try viewAs(rot_bf16, &.{ nn, 1, 1, @intCast(qsa_hd) }, .bfloat16),
                    qsa_rope_dim,
                    false,
                    cfg.rope_theta,
                    1.0,
                    .mlx,
                );
            }
            enc.memoryBarrierBuffers();

            const dst_off_b: usize = @as(usize, nb_cached.*) * @as(usize, qsa_hd) * 2;
            const dst_slice = try viewAs(try k_pool.advanceBytes(dst_off_b), &.{ nn, @intCast(qsa_hd) }, .bfloat16);
            try qs_ops.ops.copyStrided(dev, pcache.raw, enc, rot_bf16, dst_slice);
            enc.memoryBarrierBuffers();
            nb_cached.* += n_new_clamped;
        }
    }

    if (rem > 0) {
        const src_off_b: usize = @as(usize, n_new * ratio) * @as(usize, qsa_hd) * 2;
        const rem_src = try viewAs(try cat_k_view.advanceBytes(src_off_b), &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
        const tail_dst = try viewAs(raw_tail, &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, rem_src, tail_dst);
        enc.memoryBarrierBuffers();
    }
    tail_len.* = rem;
}

const InputMixScratch = struct {
    emb_raw: qs.Tensor,
    en: qs.Tensor,
    ep: qs.Tensor,
    hn: qs.Tensor,
    lin_sc_h: linear_dispatch.LinearScratch,
    flat: ?struct {
        hp_flat: qs.Tensor,
        sum_h: qs.Tensor,
        lin_sc_kh: linear_dispatch.LinearScratch,
    },
    per_stream: ?struct {
        hp: qs.Tensor,
        lin_sc_mhc: linear_dispatch.LinearScratch,
    },
};

fn allocInputMixScratch(
    scratch: *ScratchCursor,
    cfg: config.Config,
    m: i32,
    fc_hid_flat: bool,
    mtp_splitk: ?qs.Tensor,
) qs.Error!InputMixScratch {
    const hc: i32 = @intCast(@max(cfg.hc_count, 1));
    const h: i32 = @intCast(cfg.hidden_size);
    const kh: i32 = hc * h;
    const n_blks_h: i32 = @max(@divTrunc(h, 256), 1);
    const n_blks_kh: i32 = @max(@divTrunc(kh, 256), 1);

    const emb_raw = try scratch.allocTensor(&.{ m, h }, .bfloat16);
    const en = try scratch.allocTensor(&.{ m, h }, .bfloat16);
    const ep = try scratch.allocTensor(&.{ m, h }, .bfloat16);
    const hn = try scratch.allocTensor(&.{ m, kh }, .bfloat16);
    const lin_sc_h: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ m, h }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ m, h }, .int8),
        .quant_s = try scratch.allocTensor(&.{ n_blks_h, m }, .float32),
        .affine_splitk_scratch = mtp_splitk,
    };

    if (fc_hid_flat) {
        return .{
            .emb_raw = emb_raw,
            .en = en,
            .ep = ep,
            .hn = hn,
            .lin_sc_h = lin_sc_h,
            .flat = .{
                .hp_flat = try scratch.allocTensor(&.{ m, h }, .bfloat16),
                .sum_h = try scratch.allocTensor(&.{ m, h }, .bfloat16),
                .lin_sc_kh = .{
                    .rot_bf16 = try scratch.allocTensor(&.{ m, kh }, .bfloat16),
                    .quant_i8 = try scratch.allocTensor(&.{ m, kh }, .int8),
                    .quant_s = try scratch.allocTensor(&.{ n_blks_kh, m }, .float32),
                    .affine_splitk_scratch = mtp_splitk,
                },
            },
            .per_stream = null,
        };
    } else {
        const m_hc: i32 = m * hc;
        return .{
            .emb_raw = emb_raw,
            .en = en,
            .ep = ep,
            .hn = hn,
            .lin_sc_h = lin_sc_h,
            .flat = null,
            .per_stream = .{
                .hp = try scratch.allocTensor(&.{ m_hc, h }, .bfloat16),
                .lin_sc_mhc = .{
                    .rot_bf16 = try scratch.allocTensor(&.{ m_hc, h }, .bfloat16),
                    .quant_i8 = try scratch.allocTensor(&.{ m_hc, h }, .int8),
                    .quant_s = try scratch.allocTensor(&.{ n_blks_h, m_hc }, .float32),
                    .affine_splitk_scratch = mtp_splitk,
                },
            },
        };
    }
}

/// Row-exact small-M linear projection helper for MTP observe & draft (`M <= 32` Q8-G64 on oQ4e).
/// Dispatches `turbonax_nax_bf16.row_exact_qmv` (`fc_dispatch.encodeQ8G64`) so every row `0..M-1`
/// produces 0-ULP bit-identical bits regardless of batch width `M` (matching `M=1` `qmv_fast` and
/// `encodeGroup4Q8G64`), eliminating `qmv_fast` / `qmv_wide` / `qmv_nax` rounding drift between
/// lazy observe (`M = active_len - 1`) and non-lazy commit (`M = accepted`).
fn encodeMtpLinearRowExact(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    active_route: route.ActiveRoute,
    x: qs.Tensor,
    weight: model_weights.LinearTensor,
    y_out: qs.Tensor,
    act_cache: *linear_dispatch.ActCache,
    scratch: linear_dispatch.LinearScratch,
) MtpError!void {
    const m: i32 = x.shape[0];
    if (active_route == .oq4e and model_weights.isAffineQ8G64(weight) and m >= 1 and m <= 32) {
        const af = weight.affine;
        const k_u32: u32 = @intCast(@as(u64, @intCast(af.w_q.shape[1])) * 4);
        const n_u32: u32 = @intCast(af.w_q.shape[0]);
        if (k_u32 >= 256 and (k_u32 % 256) == 0 and
            x.dtype == .bfloat16 and y_out.dtype == .bfloat16 and
            (x.byteOffset() % 16) == 0 and (af.w_q.byteOffset() % 8) == 0 and (y_out.byteOffset() % 8) == 0)
        {
            const m_u32: u32 = @intCast(m);
            if (m_u32 <= 16) {
                _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
                    .x_in = x,
                    .w_q = af.w_q,
                    .scales = af.scales,
                    .biases = af.biases,
                    .y_out = y_out,
                });
                return;
            }
            // Split `17..32` rows (e.g. per-stream `fc_hid` at `s_len = 5..8` -> `20..32` rows)
            // into two row-exact `<= 16` dispatches; row 16 offset is `16 * K * 2` (>= 8 KiB aligned).
            const x0 = try viewAs(x, &.{ 16, @intCast(k_u32) }, .bfloat16);
            const y0 = try viewAs(y_out, &.{ 16, @intCast(n_u32) }, .bfloat16);
            _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
                .x_in = x0,
                .w_q = af.w_q,
                .scales = af.scales,
                .biases = af.biases,
                .y_out = y0,
            });
            const rem: u32 = m_u32 - 16;
            const x1 = try viewAs(try x.advanceBytes(16 * @as(usize, k_u32) * 2), &.{ @intCast(rem), @intCast(k_u32) }, .bfloat16);
            const y1 = try viewAs(try y_out.advanceBytes(16 * @as(usize, n_u32) * 2), &.{ @intCast(rem), @intCast(n_u32) }, .bfloat16);
            _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
                .x_in = x1,
                .w_q = af.w_q,
                .scales = af.scales,
                .biases = af.biases,
                .y_out = y1,
            });
            return;
        }
    }
    try linear_dispatch.encodeLinear(dev, pcache, enc, x, weight, y_out, act_cache, scratch);
}

/// Computes the fused MTP input `h_out [m, hc, h]`:
///   `en = rmsNorm(embedTake(embed_tokens, tok_ids_host), pre_norm_emb)`, `ep = fc_emb(en)`
///   `hn = rmsNorm(stream_prev, pre_norm_hid)`, `hp = fc_hid(hn)`
///   `h_out = hp + ep` (broadcast across `hc`).
/// Takes pre-allocated `sc: InputMixScratch` so planning and runtime share ONE allocator.
fn encodeMtpInputMix(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    sc: InputMixScratch,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    stream_prev: qs.Tensor, // [m, hc * h] bf16
    tok_ids_host: qs.Tensor, // [m] u32 (pre-filled in non-overlaid host scratch)
    h_out: qs.Tensor, // [m, hc, h] bf16
) MtpError!void {
    const m: i32 = tok_ids_host.shape[0];
    const hc: i32 = @intCast(@max(cfg.hc_count, 1));
    const h: i32 = @intCast(cfg.hidden_size);
    const kh: i32 = hc * h;

    try linear_dispatch.encodeEmbedTake(dev, pcache.raw, enc, weights, tok_ids_host, sc.emb_raw);
    enc.memoryBarrierBuffers();

    try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, sc.emb_raw, mtp_w.pre_norm_emb, sc.en, cfg.rms_norm_eps, .fast_lossless);
    try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, try viewAs(stream_prev, &.{ m, kh }, .bfloat16), mtp_w.pre_norm_hid, sc.hn, cfg.rms_norm_eps, .fast_lossless);
    enc.memoryBarrierBuffers();

    var emb_cache: linear_dispatch.ActCache = .{};
    var hid_cache: linear_dispatch.ActCache = .{};

    if (mtp_w.fc_hid_flat) {
        const fl = sc.flat.?;
        // Disjoint inputs (`en` vs `hn`), outputs (`ep` vs `hp_flat`), and scratch -> run concurrently!
        try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, sc.en, mtp_w.fc_emb, sc.ep, &emb_cache, sc.lin_sc_h);
        try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, sc.hn, mtp_w.fc_hid, fl.hp_flat, &hid_cache, fl.lin_sc_kh);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, fl.hp_flat, sc.ep, fl.sum_h, .add);
        enc.memoryBarrierBuffers();
        var sum_bcast = try viewAs(fl.sum_h, &.{ m, hc, h }, .bfloat16);
        sum_bcast.strides = .{ @as(i64, h), 0, 1, 0, 0, 0, 0, 0 };
        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, sum_bcast, h_out);
    } else {
        const ps = sc.per_stream.?;
        const m_hc: i32 = m * hc;
        // Disjoint inputs (`en` vs `hn`), outputs (`ep` vs `hp`), and scratch -> run concurrently!
        try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, sc.en, mtp_w.fc_emb, sc.ep, &emb_cache, sc.lin_sc_h);
        try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, try viewAs(sc.hn, &.{ m_hc, h }, .bfloat16), mtp_w.fc_hid, ps.hp, &hid_cache, ps.lin_sc_mhc);
        enc.memoryBarrierBuffers();
        try qs_ops.ops.elemwiseBroadcast(
            dev,
            pcache.raw,
            enc,
            try viewAs(ps.hp, &.{ m, hc, h }, .bfloat16),
            try viewAs(sc.ep, &.{ m, 1, h }, .bfloat16),
            h_out,
            .add,
        );
    }
    enc.memoryBarrierBuffers();
}

fn allocHcScratch(
    scratch: *ScratchCursor,
    m: i32,
    hc: i32,
    h: i32,
    lr: i32,
    ones_lr_host: ?qs.Tensor,
    two_s_host: ?qs.Tensor,
    mtp_splitk: ?qs.Tensor,
    is_oq4e: bool,
    sigtab_bf16: ?qs.Tensor,
) qs.Error!forward_dataflow.HcScratch {
    const kh = hc * h;
    const n_blks_kh = @max(@divTrunc(kh, 256), 1);
    const n_blks_lr = @max(@divTrunc(lr, 256), 1);
    const ones_lr: ?qs.Tensor = if (ones_lr_host) |ol| try viewAs(ol, &.{ m, lr }, .bfloat16) else null;
    const two_s: ?qs.Tensor = two_s_host;
    const is_served_hc = (hc == 4 and h == 2048 and lr == 256);
    const m_u32: u32 = @intCast(m);
    const use_dec_fused = is_served_hc and m_u32 <= forward_dataflow.HC_DEC_MAX_M;
    const use_pf_fused = is_served_hc and m_u32 > forward_dataflow.HC_DEC_MAX_M;
    const dec_m: i32 = @intCast(@min(m_u32, turbonax_hc.graphs.SUPPORTED_L2_MAX_BM));
    return .{
        .n4_unit = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .n4 = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .down = try scratch.allocTensor(&.{ m, lr }, .bfloat16),
        .act = try scratch.allocTensor(&.{ m, lr }, .bfloat16),
        .ones_lr = ones_lr,
        .up = try scratch.allocTensor(&.{ m, kh }, .bfloat16),
        .mix = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .prod = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .raw_inj = try scratch.allocTensor(&.{ m, hc }, .bfloat16),
        .sig_inj = try scratch.allocTensor(&.{ m, hc }, .bfloat16),
        .two_s = two_s,
        .add4 = try scratch.allocTensor(&.{ m, hc, h }, .bfloat16),
        .lin_scratch_kh = .{
            .rot_bf16 = try scratch.allocTensor(&.{ m, kh }, .bfloat16),
            .quant_i8 = try scratch.allocTensor(&.{ m, kh }, .int8),
            .quant_s = try scratch.allocTensor(&.{ n_blks_kh, m }, .float32),
            .affine_splitk_scratch = mtp_splitk,
        },
        .lin_scratch_lr = .{
            .rot_bf16 = try scratch.allocTensor(&.{ m, lr }, .bfloat16),
            .quant_i8 = try scratch.allocTensor(&.{ m, lr }, .int8),
            .quant_s = try scratch.allocTensor(&.{ n_blks_lr, m }, .float32),
            .affine_splitk_scratch = mtp_splitk,
        },
        .down_part_f32 = if (use_dec_fused) try scratch.allocTensor(&.{ dec_m, 4, 256 }, .float32) else null,
        .inj_part_f32 = if (use_dec_fused) try scratch.allocTensor(&.{ dec_m, 4, 4 }, .float32) else null,
        .affine_parts_f32 = if (is_oq4e and is_served_hc and m_u32 <= turbonax_hc.graphs.AFFINE_Q8G64_MAX_M)
            try scratch.allocTensor(&.{ m, 4, turbonax_hc.graphs.AFFINE_Q8G64_PARTS_COLS }, .float32)
        else
            null,
        .sigtab_bf16 = sigtab_bf16,
        .inv_rms_f32 = if (use_pf_fused) try scratch.allocTensor(&.{ m, 4 }, .float32) else null,
        .down_part_f16 = if (use_pf_fused) try scratch.allocTensor(&.{ 4, m, 256 }, .float16) else null,
        .inj_part_pf_f32 = if (use_pf_fused) try scratch.allocTensor(&.{ 4, m, 4 }, .float32) else null,
        .act_q_i8 = if (use_pf_fused) try scratch.allocTensor(&.{ m, 256 }, .int8) else null,
        .act_s_f32 = if (use_pf_fused) try scratch.allocTensor(&.{m}, .float32) else null,
    };
}

/// Observe-only MTP forward (`project == .none`): populates live `mtp_st.{k_cache,v_cache,qsa_k_pool,qsa_k_raw_tail}`
/// for `s_len` pairs `(stream_prev[0..s_len], tok_ids_host[0..s_len])` at absolute RoPE position `abs_pos_offset`.
/// Skips SDPA, `o_proj`, `hc_mlp`, `MoE`, `mixer`, and `lm_head` completely.
/// Takes `mtp_st` by `*const` and updates only caller-owned `cur` so live cursors are never mutated before commit (#67 item 3).
const ObservePairScratch = struct {
    h_cur: qs.Tensor,
    mtp_splitk: ?qs.Tensor,
    input_mix: InputMixScratch,
    mixed: qs.Tensor,
    hc_sc: forward_dataflow.HcScratch,
    k_raw: qs.Tensor,
    k_norm: qs.Tensor,
    k_rot: qs.Tensor,
    v_raw: qs.Tensor,
    v_bhsd: qs.Tensor,
    qsa_k: qs.Tensor,
    qsa_qk_opt: ?qs.Tensor,
    lin_sc_h: linear_dispatch.LinearScratch,
    qsa_append: QsaAppendScratch,
};

/// Single-owner scratch allocator for `encodeMtpObservePairs`, shared verbatim by
/// `requiredChainedScratchBytes` (`ScratchCursor.initPlan()`) and runtime execution (`#139`).
fn allocObservePairScratch(
    scratch: *ScratchCursor,
    cfg: config.Config,
    is_oq4e: bool,
    s_u32: u32,
    fc_hid_flat: bool,
    use_idx_k_direct: bool,
    ones_lr_host: ?qs.Tensor,
    two_s_host: ?qs.Tensor,
    sigtab_bf16: ?qs.Tensor,
    qsa_tail_len: u32,
    qsa_n_new_clamped: u32,
) qs.Error!ObservePairScratch {
    const s_i32: i32 = @intCast(s_u32);
    const hc: i32 = @intCast(@max(cfg.hc_count, 1));
    const h: i32 = @intCast(cfg.hidden_size);
    const lr: i32 = @intCast(@max(cfg.hc_lowrank, 1));
    const hkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_qk_dim: i32 = @intCast((qsa_nh + 1) * qsa_hd);
    const n_blks_h: i32 = @max(@divTrunc(h, 256), 1);

    const h_cur = try scratch.allocTensor(&.{ s_i32, hc, h }, .bfloat16);
    // Every matrix of this step can split K on oQ4e, so all of them get the scratch.
    const mtp_splitk: ?qs.Tensor = if (is_oq4e)
        try scratch.allocTensor(&.{linear_dispatch.MTP_SPLITK_FLOATS}, .float32)
    else
        null;
    const input_mix = try allocInputMixScratch(scratch, cfg, s_i32, fc_hid_flat, mtp_splitk);
    const mixed = try scratch.allocTensor(&.{ s_i32, h }, .bfloat16);
    const hc_sc = try allocHcScratch(scratch, s_i32, hc, h, lr, ones_lr_host, two_s_host, mtp_splitk, is_oq4e, sigtab_bf16);

    const k_raw = try scratch.allocTensor(&.{ s_i32, @intCast(hkv), @intCast(hd) }, .bfloat16);
    const k_norm = try scratch.allocTensor(&.{ s_i32, @intCast(hkv), @intCast(hd) }, .bfloat16);
    const k_rot = try scratch.allocTensor(&.{ 1, @intCast(hkv), s_i32, @intCast(hd) }, .bfloat16);
    const v_raw = try scratch.allocTensor(&.{ s_i32, @intCast(hkv), @intCast(hd) }, .bfloat16);
    const v_bhsd = try scratch.allocTensor(&.{ 1, @intCast(hkv), s_i32, @intCast(hd) }, .bfloat16);
    const qsa_k = try scratch.allocTensor(&.{ s_i32, @intCast(qsa_hd) }, .bfloat16);
    const qsa_qk_opt: ?qs.Tensor = if (use_idx_k_direct) null else try scratch.allocTensor(&.{ s_i32, qsa_qk_dim }, .bfloat16);
    const lin_sc_h: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ s_i32, h }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ s_i32, h }, .int8),
        .quant_s = try scratch.allocTensor(&.{ n_blks_h, s_i32 }, .float32),
        .affine_splitk_scratch = mtp_splitk,
    };
    const qsa_append = try allocQsaAppendScratch(scratch, cfg, s_u32, qsa_tail_len, qsa_n_new_clamped);
    return .{
        .h_cur = h_cur,
        .mtp_splitk = mtp_splitk,
        .input_mix = input_mix,
        .mixed = mixed,
        .hc_sc = hc_sc,
        .k_raw = k_raw,
        .k_norm = k_norm,
        .k_rot = k_rot,
        .v_raw = v_raw,
        .v_bhsd = v_bhsd,
        .qsa_k = qsa_k,
        .qsa_qk_opt = qsa_qk_opt,
        .lin_sc_h = lin_sc_h,
        .qsa_append = qsa_append,
    };
}

/// The index keys that are not pooled yet after a row in the middle of a prompt step. They can lie in two passes.
const RawKeyTap = struct {
    /// The positions `first..end`, one row of `dst` each.
    first: u32,
    end: u32,
    dst: qs.Tensor,

    /// Copies the rows of a pass whose keys `keys` start at `pos`.
    fn encode(self: RawKeyTap, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, keys: qs.Tensor, pos: u32, rows: u32) MtpError!void {
        const lo = @max(self.first, pos);
        const hi = @min(self.end, pos + rows);
        if (lo >= hi) return;
        const width = self.dst.shape[1];
        const row_bytes = @as(usize, @intCast(width)) * 2;
        const dims = [_]i32{ @intCast(hi - lo), width };
        try qs_ops.ops.copyStrided(dev, cache, enc, try viewAs(try keys.advanceBytes((lo - pos) * row_bytes), &dims, .bfloat16), try viewAs(try self.dst.advanceBytes((lo - self.first) * row_bytes), &dims, .bfloat16));
    }
};

/// The cursor that the drafter would have if the step ended after `tap.row` rows, and the keys that it needs then.
/// `cur` is the cursor before the first pair, which is at `first_pos`.
fn tapObserve(tap: *forward_dataflow.StateTap, cur: spec_decode.MtpCursorState, first_pos: u32, pos_offset: u32, ratio: u32) MtpError!RawKeyTap {
    const end = pos_offset + tap.row;
    const pairs = end - first_pos;
    const keys = cur.qsa_tail_len + pairs;
    const open = keys % ratio;
    if (open > pairs) return error.InvalidShape;
    var at = cur;
    if (at.head_seq_offset == 0 and at.head_pos_base < 0) at.head_pos_base = @intCast(first_pos);
    at.head_seq_offset += pairs;
    at.qsa_nb_cached += keys / ratio;
    at.qsa_tail_len = open;
    at.last_pos = end - 1;
    at.has_last_stream = true;
    at.draft_k0_valid = false;
    tap.mtp_cursor = at;
    return .{ .first = end - open, .end = end, .dst = tap.mtp_tail orelse return error.InvalidShape };
}

/// Makes ZERO CPU writes into `scratch` (all host-staged inputs come from `tok_ids_host`, `offs_host`,
/// `ones_lr_host`, `two_s_host` outside any overlaid/rewound `ScratchCursor`).
pub fn encodeMtpObservePairs(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *ScratchCursor,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    mtp_st: *const spec_decode.MtpSlotState,
    cur: *spec_decode.MtpCursorState,
    stream_prev: qs.Tensor, // [s_len, hc * h] bf16
    tok_ids_host: qs.Tensor, // [s_len] u32 (pre-filled in non-overlaid host scratch)
    abs_pos_offset: u32,
    offs_host: ?qs.Tensor,
    ones_lr_host: ?qs.Tensor,
    two_s_host: ?qs.Tensor,
    raw_keys: ?RawKeyTap,
) MtpError!void {
    if (tok_ids_host.shape[0] <= 0) return;
    const s_i32: i32 = tok_ids_host.shape[0];
    const s_u32: u32 = @intCast(s_i32);
    const hkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;
    const kv_tot: i32 = @intCast(hkv * hd);
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    const rotary_dim: u32 = cfg.rotaryDims();

    if (cur.head_seq_offset == 0 and cur.head_pos_base < 0) {
        cur.head_pos_base = @intCast(abs_pos_offset);
    }
    const expect_pos: i64 = @as(i64, cur.head_pos_base) + @as(i64, cur.head_seq_offset);
    if (@as(i64, abs_pos_offset) != expect_pos) return error.MtpPositionGap;

    const use_idx_k_direct = if (mtp_w.idx_k) |ik| blk_ik: {
        const rows: u32 = switch (ik) {
            .bf16 => |w| @intCast(w.shape[0]),
            inline .hint8, .hint_v2 => |hint| @intCast(hint.w_q.shape[0]),
            .q4_g64 => |q4| @intCast(q4.w_q.shape[0]),
            .affine => |af| @intCast(af.w_q.shape[0]),
        };
        break :blk_ik rows == qsa_hd;
    } else false;

    const pool_cap: u32 = @intCast(mtp_st.qsa_k_pool.shape[0]);
    const n_new: u32 = (cur.qsa_tail_len + s_u32) / ratio;
    const n_new_clamped: u32 = if (cur.qsa_nb_cached < pool_cap) @min(n_new, pool_cap - cur.qsa_nb_cached) else 0;
    const obs = try allocObservePairScratch(
        scratch,
        cfg,
        weights.active_route == .oq4e,
        s_u32,
        mtp_w.fc_hid_flat,
        use_idx_k_direct,
        ones_lr_host,
        two_s_host,
        weights.sigtab_bf16,
        cur.qsa_tail_len,
        n_new_clamped,
    );

    try encodeMtpInputMix(dev, pcache, enc, obs.input_mix, weights, mtp_w, cfg, stream_prev, tok_ids_host, obs.h_cur);
    try forward_dataflow.encodeHcReadFused(dev, pcache, enc, obs.h_cur, mtp_w.hc_attn, cfg.rms_norm_eps, obs.mixed, null, null, obs.hc_sc);

    // Project ONLY K, V, and idx_k (sharing one ActCache — skips Q and the 80% discarded idx_q rows!).
    var ac: linear_dispatch.ActCache = .{};
    try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, obs.mixed, mtp_w.self_attn.k_proj, try viewAs(obs.k_raw, &.{ s_i32, kv_tot }, .bfloat16), &ac, obs.lin_sc_h);
    try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, obs.mixed, mtp_w.self_attn.v_proj, try viewAs(obs.v_raw, &.{ s_i32, kv_tot }, .bfloat16), &ac, obs.lin_sc_h);
    if (use_idx_k_direct) {
        try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, obs.mixed, mtp_w.idx_k.?, obs.qsa_k, &ac, obs.lin_sc_h);
    } else {
        try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, obs.mixed, mtp_w.self_attn.idx_qk, obs.qsa_qk_opt.?, &ac, obs.lin_sc_h);
    }
    enc.memoryBarrierBuffers();

    try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, try viewAs(obs.k_raw, &.{ s_i32 * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), mtp_w.self_attn.k_norm, try viewAs(obs.k_norm, &.{ s_i32 * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
    if (!use_idx_k_direct) {
        try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, obs.qsa_qk_opt.?, obs.qsa_k, s_u32, qsa_nh + 1, qsa_nh, 1, qsa_hd);
    }
    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, viewBhsdFromMhd(obs.v_raw, s_i32, @intCast(hkv), @intCast(hd)), obs.v_bhsd);
    enc.memoryBarrierBuffers();

    try qs_ops.ops.rope(dev, pcache.raw, enc, viewBhsdFromMhd(obs.k_norm, s_i32, @intCast(hkv), @intCast(hd)), obs.k_rot, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(abs_pos_offset), .mlx);
    enc.memoryBarrierBuffers();

    // `kvAppendPairBf16` writes only `(k_cache, v_cache)` while `encodeQsaAppendRawKeysWithScratch`
    // reads already-synced `qsa_k` and writes `(qsa_k_pool, qsa_k_raw_tail)` — disjoint buffers, so
    // no barrier is needed between them (#67 item 4).
    try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, obs.k_rot, obs.v_bhsd, mtp_st.k_cache, mtp_st.v_cache, cur.head_seq_offset);
    if (raw_keys) |keys| try keys.encode(dev, pcache.raw, enc, obs.qsa_k, abs_pos_offset, s_u32);

    try encodeQsaAppendRawKeysWithScratch(
        dev,
        pcache,
        enc,
        obs.qsa_append,
        mtp_w.self_attn.idx_k_norm,
        obs.qsa_k,
        mtp_st.qsa_k_pool,
        mtp_st.qsa_k_raw_tail,
        &cur.qsa_nb_cached,
        &cur.qsa_tail_len,
        s_u32,
        @intCast(cur.head_pos_base),
        cfg,
        offs_host,
    );
    cur.head_seq_offset += s_u32;
}

/// Updates live MTP history from a committed trunk chunk (`h_stream [tokens.len, hc*h]`, `tokens`, `pos_offset`).
/// Automatically handles `pos_offset == 0` (1-token or multi-token prompt) and continuation chunks (`pos_offset > 0`).
/// Takes `mtp_st` by `*const` and returns the next `MtpCursorState`, which the caller MUST apply
/// via `mtp_st.applyCursorState(...)` ONLY after `commitAndWait()` succeeds (#67 item 3).
/// All host-staged inputs (`tok_ids`, `qsa_offs`, `ones_lr`, `two_s`) live in `host` (outside any GPU phase
/// overlay or `ScratchCursor` rewind), preventing any open-CB CPU-before-GPU clobbering across chunks.
pub fn encodeObserveTrunk(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *ScratchCursor,
    host: MtpHostScratch,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    mtp_st: *const spec_decode.MtpSlotState,
    h_stream: qs.Tensor, // [m, hc * h] bf16
    tokens: []const u32,
    pos_offset: u32,
    tap_opt: ?*forward_dataflow.StateTap,
) MtpError!spec_decode.MtpCursorState {
    var cur = mtp_st.cursorState();
    if (tokens.len == 0) return cur;
    const kh: i32 = @intCast(@max(cfg.hc_count, 1) * cfg.hidden_size);
    const m_u32: u32 = @intCast(tokens.len);
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);

    // Stage ALL token IDs and HC constants once into non-overlaid `host` buffers before any chunk runs.
    {
        const td = host.tok_ids.hostSlice(i32) orelse return error.InvalidShape;
        const v_u: u32 = cfg.vocab_size;
        for (tokens, 0..) |raw_tok, i| td[i] = @intCast(raw_tok % v_u);
    }
    if (host.ones_lr) |ol| @memset(ol.hostSlice(u16).?, qs.f32ToBf16(1.0));
    if (host.two_s) |ts| ts.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);

    if (pos_offset == 0) cur.reset();

    const obs_mark = scratch.save();
    _ = active_route;
    const max_obs_chunk: usize = mtp_st.observe_rows;
    var qsa_offs_cursor: usize = 0;
    const continues = pos_offset > 0 and cur.has_last_stream and cur.last_pos + 1 == pos_offset;
    const raw_keys: ?RawKeyTap = if (tap_opt) |tap|
        try tapObserve(tap, if (continues) cur else .{}, if (continues) pos_offset else pos_offset + 1, pos_offset, ratio)
    else
        null;
    if (continues) {
        if (m_u32 == 1) {
            const t_view = try viewAs(host.tok_ids, &.{1}, .int32);
            const nb_before = cur.qsa_nb_cached;
            const offs_sl = try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{1}, .int32);
            try encodeMtpObservePairs(dev, pcache, enc, scratch, weights, mtp_w, cfg, mtp_st, &cur, mtp_st.last_stream, t_view, pos_offset, offs_sl, host.ones_lr, host.two_s, null);
            qsa_offs_cursor += @intCast(cur.qsa_nb_cached - nb_before);
        } else {
            // Pair 0 uses `mtp_st.last_stream` + `tokens[0]`; pairs 1..m-1 use `h_stream[0..m-1]` + `tokens[1..m]`.
            {
                const t0_view = try viewAs(host.tok_ids, &.{1}, .int32);
                const nb_before = cur.qsa_nb_cached;
                const offs_sl = try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{1}, .int32);
                try encodeMtpObservePairs(dev, pcache, enc, scratch, weights, mtp_w, cfg, mtp_st, &cur, mtp_st.last_stream, t0_view, pos_offset, offs_sl, host.ones_lr, host.two_s, raw_keys);
                qsa_offs_cursor += @intCast(cur.qsa_nb_cached - nb_before);
                enc.memoryBarrierBuffers();
                scratch.rewind(obs_mark);
            }
            var ci: usize = 0;
            const rem_n: usize = tokens.len - 1;
            while (ci < rem_n) {
                const ce = @min(ci + max_obs_chunk, rem_n);
                const clen: usize = ce - ci;
                const h_sl = try viewAs(try h_stream.advanceBytes(ci * @as(usize, @intCast(kh)) * 2), &.{ @intCast(clen), kh }, .bfloat16);
                const t_sl = try viewAs(try host.tok_ids.advanceBytes((ci + 1) * 4), &.{@intCast(clen)}, .int32);
                const max_new_b: usize = (cur.qsa_tail_len + clen) / ratio;
                const offs_sl: ?qs.Tensor = if (max_new_b > 0)
                    try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{@intCast(max_new_b)}, .int32)
                else
                    null;
                const nb_before = cur.qsa_nb_cached;
                try encodeMtpObservePairs(dev, pcache, enc, scratch, weights, mtp_w, cfg, mtp_st, &cur, h_sl, t_sl, pos_offset + 1 + @as(u32, @intCast(ci)), offs_sl, host.ones_lr, host.two_s, raw_keys);
                qsa_offs_cursor += @intCast(cur.qsa_nb_cached - nb_before);
                enc.memoryBarrierBuffers();
                scratch.rewind(obs_mark);
                ci = ce;
            }
        }
    } else {
        if (pos_offset != 0) cur.reset();
        if (m_u32 > 1) {
            var ci: usize = 0;
            const rem_n: usize = tokens.len - 1;
            while (ci < rem_n) {
                const ce = @min(ci + max_obs_chunk, rem_n);
                const clen: usize = ce - ci;
                const h_sl = try viewAs(try h_stream.advanceBytes(ci * @as(usize, @intCast(kh)) * 2), &.{ @intCast(clen), kh }, .bfloat16);
                const t_sl = try viewAs(try host.tok_ids.advanceBytes((ci + 1) * 4), &.{@intCast(clen)}, .int32);
                const max_new_b: usize = (cur.qsa_tail_len + clen) / ratio;
                const offs_sl: ?qs.Tensor = if (max_new_b > 0)
                    try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{@intCast(max_new_b)}, .int32)
                else
                    null;
                const nb_before = cur.qsa_nb_cached;
                try encodeMtpObservePairs(dev, pcache, enc, scratch, weights, mtp_w, cfg, mtp_st, &cur, h_sl, t_sl, pos_offset + 1 + @as(u32, @intCast(ci)), offs_sl, host.ones_lr, host.two_s, raw_keys);
                qsa_offs_cursor += @intCast(cur.qsa_nb_cached - nb_before);
                enc.memoryBarrierBuffers();
                scratch.rewind(obs_mark);
                ci = ce;
            }
        } else {
            cur.head_pos_base = @intCast(pos_offset + 1);
        }
    }

    const row_b: usize = @as(usize, @intCast(kh)) * 2;
    const last_row = try viewAs(try h_stream.advanceBytes((m_u32 - 1) * row_b), &.{ 1, kh }, .bfloat16);
    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, last_row, mtp_st.last_stream);
    if (tap_opt) |tap| {
        const tap_row = try viewAs(try h_stream.advanceBytes((tap.row - 1) * row_b), &.{ 1, kh }, .bfloat16);
        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, tap_row, tap.mtp_last_stream orelse return error.InvalidShape);
    }
    enc.memoryBarrierBuffers();
    cur.last_pos = pos_offset + m_u32 - 1;
    cur.has_last_stream = true;
    cur.draft_k0_valid = false;
    return cur;
}

/// Non-overlaid host-staged GPU buffers for `encodeMtpDraftChain` (allocated and filled
/// BEFORE `beginCommandBuffer` so ZERO CPU writes occur while the CommandBuffer is open!).
pub const MtpDraftChainHost = struct {
    /// `[1 + n_draft] i32` — `[0]` pre-filled with `root_token % vocab_size`;
    /// GPU writes drafted tokens into `[1..1+n_draft]`.
    draft_ids_gpu: qs.Tensor,
    /// `[1] u32` — pre-zeroed; monotone non-finite flag (`1` on any NaN/Inf).
    nonfinite_flag: qs.Tensor,
    /// `[>= max_argmax_rows, 64] f32` — GPU scratch for `encodeArgmaxFiniteF32`.
    part_val: qs.Tensor,
    /// `[>= max_argmax_rows, 64] i32` — GPU scratch for `encodeArgmaxFiniteF32`.
    part_idx: qs.Tensor,
    /// `[n_draft, 64] f32` — pre-filled Wave-4 F32 RoPE `[cos(32), sin(32)]` per draft step.
    mtp_angles: qs.Tensor,
    /// `[>= max_extra * ratio] i32` — pre-filled `[0, 1, 2, ...]` for sparse QSA `encodeScoreDecodeExtra`.
    mtp_gids: qs.Tensor,
    /// `[>= max_extra] i32` — pre-filled `[1, 1, ...]` for sparse QSA `encodeScoreDecodeExtra`.
    mtp_vflags: qs.Tensor,
    /// `[8] u32` — pre-filled ancestor bitmasks `(1 << (di + 1)) - 1` for single-row sparse QSA `encodeDecodePartsTree`.
    mtp_ancb: qs.Tensor,
    /// `[1, lr] bf16` — pre-filled `1.0` (legacy HC fallback).
    ones_lr: qs.Tensor,
    /// `[1] bf16` — pre-filled `2.0` (legacy HC fallback).
    two_s: qs.Tensor,
    /// `[topk] u32` — pre-filled `0..topk-1` (generic MoE fallback).
    moe_id_toks: qs.Tensor,
};

fn allocDraftChainHostTensors(
    cursor: *ScratchCursor,
    cfg: config.Config,
    n_draft: u32,
    max_argmax_rows: u32,
) qs.Error!MtpDraftChainHost {
    const lr: i32 = @intCast(@max(cfg.hc_lowrank, 1));
    const topk: u32 = @max(cfg.num_experts_per_tok, 1);
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    const max_extra: u32 = @max((qsa_blk_sz + n_draft) / qsa_blk_sz, 1);
    const gids_cap: u32 = @max(max_extra * qsa_blk_sz, 1);
    const am_rows: i32 = @intCast(@max(max_argmax_rows, 1));

    return .{
        .draft_ids_gpu = try cursor.allocTensor(&.{@intCast(1 + n_draft)}, .int32),
        .nonfinite_flag = try cursor.allocTensor(&.{1}, .uint32),
        .part_val = try cursor.allocTensor(&.{ am_rows, 64 }, .float32),
        .part_idx = try cursor.allocTensor(&.{ am_rows, 64 }, .int32),
        .mtp_angles = try cursor.allocTensor(&.{ @intCast(n_draft), 64 }, .float32),
        .mtp_gids = try cursor.allocTensor(&.{@intCast(gids_cap)}, .int32),
        .mtp_vflags = try cursor.allocTensor(&.{@intCast(max_extra)}, .int32),
        .mtp_ancb = try cursor.allocTensor(&.{8}, .uint32),
        .ones_lr = try cursor.allocTensor(&.{ 1, lr }, .bfloat16),
        .two_s = try cursor.allocTensor(&.{1}, .bfloat16),
        .moe_id_toks = try cursor.allocTensor(&.{@intCast(topk)}, .uint32),
    };
}

/// Allocates and CPU-initializes all tiny (~2-4 KiB) host-staged buffers at the front of
/// `scratch` BEFORE opening a CommandBuffer. Shared by `runMtpDraftStep` and 1-CB chained
/// `MetalExecutor.runGreedySpeculativeRound` via `allocDraftChainHostTensors` (same owner as `planOpen`).
pub fn stageMtpDraftChainHost(
    scratch: *qs.Arena,
    cfg: config.Config,
    mtp_st: *const spec_decode.MtpSlotState,
    root_token: u32,
    n_draft: u32,
    max_argmax_rows: u32,
) qs.Error!MtpDraftChainHost {
    const topk: u32 = @max(cfg.num_experts_per_tok, 1);
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    const max_extra: u32 = @max((qsa_blk_sz + n_draft) / qsa_blk_sz, 1);
    const gids_cap: u32 = @max(max_extra * qsa_blk_sz, 1);

    var cur = ScratchCursor.fromArena(scratch);
    const host = try allocDraftChainHostTensors(&cur, cfg, n_draft, max_argmax_rows);
    scratch.offset = cur.offset;
    if (cur.high_water > scratch.high_water) scratch.high_water = cur.high_water;

    host.draft_ids_gpu.hostSlice(i32).?[0] = @intCast(root_token % cfg.vocab_size);
    host.nonfinite_flag.hostSlice(u32).?[0] = 0;

    const live_len: u32 = mtp_st.head_seq_offset;
    const pos_base: u32 = if (mtp_st.head_pos_base >= 0) @intCast(mtp_st.head_pos_base) else 1;
    const ang_s = host.mtp_angles.hostSlice(f32).?;
    for (0..n_draft) |di| {
        fillRopeAnglesRow(ang_s[di * 64 .. (di + 1) * 64], pos_base + live_len + @as(u32, @intCast(di)), 64, cfg.rope_theta);
    }

    const gs = host.mtp_gids.hostSlice(i32).?;
    for (0..gids_cap) |i| gs[i] = @intCast(i);
    @memset(host.mtp_vflags.hostSlice(i32).?, 1);

    const ancb_s = host.mtp_ancb.hostSlice(u32).?;
    for (0..8) |di| {
        ancb_s[di] = (@as(u32, 1) << @intCast(di + 1)) - 1;
    }

    @memset(host.ones_lr.hostSlice(u16).?, qs.f32ToBf16(1.0));
    host.two_s.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);

    const ms = host.moe_id_toks.hostSlice(u32).?;
    for (0..topk) |i| ms[i] = @intCast(i);

    return host;
}

const DraftStepScratch = struct {
    const Oq4eDenseSdpa = struct {
        maxs: qs.Tensor,
        sums: qs.Tensor,
        p1_outs: ?qs.Tensor,
        p2_partials: ?qs.Tensor,
    };
    const Oq4eFusedAttn = struct {
        q_full: qs.Tensor,
        k_raw_2d: qs.Tensor,
        v_raw_2d: qs.Tensor,
        qsa_qk: qs.Tensor,
        gate_sig: qs.Tensor,
        attn_gated: qs.Tensor,
        qsa_q_raw: ?qs.Tensor,
        qsa_q_norm: ?qs.Tensor,
        dense_sdpa: ?Oq4eDenseSdpa,
    };
    const Unjoined = struct {
        q_full: qs.Tensor,
        q_raw: qs.Tensor,
        q_norm: qs.Tensor,
        k_raw: qs.Tensor,
        k_norm: qs.Tensor,
        v_raw: qs.Tensor,
        qsa_qk: qs.Tensor,
        qsa_q_raw: qs.Tensor,
        qsa_q_norm: qs.Tensor,
    };
    const SparseAttn = struct {
        scores_f32: qs.Tensor,
        ids_1: qs.Tensor,
        split_local_m: ?qs.Tensor,
        pacc: qs.Tensor,
        pml: qs.Tensor,
    };
    const OutGateFallback = struct {
        attn_mhd: qs.Tensor,
        attn_gated: qs.Tensor,
        sig_g: ?qs.Tensor,
    };
    const LmQ2 = struct {
        x_rot_f16: qs.Tensor,
        out_v: qs.Tensor,
        out_i: qs.Tensor,
        out_max: ?qs.Tensor,
        out_sum: ?qs.Tensor,
        top_lps: ?qs.Tensor,
    };

    h_cur: qs.Tensor,
    h_nxt: qs.Tensor,
    input_mix: InputMixScratch,
    mixed: qs.Tensor,
    br_out: qs.Tensor,
    inj_a: qs.Tensor,
    inj_m: qs.Tensor,
    hc_sc: forward_dataflow.HcScratch,
    lin_sc_h: linear_dispatch.LinearScratch,
    q_rot: qs.Tensor,
    qsa_q_rot: qs.Tensor,
    oq4e_fused: ?Oq4eFusedAttn,
    k_rot: ?qs.Tensor,
    v_bhsd: ?qs.Tensor,
    q_gate: ?qs.Tensor,
    qsa_k_raw: ?qs.Tensor,
    qkvi_buf_opt: ?qs.Tensor,
    unjoined: ?Unjoined,
    attn_sdpa: ?qs.Tensor,
    sparse_attn: ?SparseAttn,
    lin_sc_attn: linear_dispatch.LinearScratch,
    out_gate_fallback: ?OutGateFallback,
    lm_q2: ?LmQ2,
    lm_logits_bf16: ?qs.Tensor,
};

const DraftStepScratchCfg = struct {
    cfg: config.Config,
    is_oq4e: bool,
    fc_hid_flat: bool,
    can_oq4e_fused_attn: bool = false,
    oq4e_dense_is_plan1: bool = true,
    can_joined_prep: bool,
    use_sparse: bool,
    nb_tot: u32,
    sparse_n_splits: u32,
    o_proj_hint8: bool,
    use_sigtab_gate: bool,
    use_q2_lm_head: bool,
    q2_need_lse: bool = true,
    q2_k_dim: u32,
    q2_vocab: u32,
    lm_direct_f32: bool,
};

/// Single-owner per-step scratch allocator for `encodeMtpDraftChain`, shared verbatim by
/// `requiredChainedScratchBytes` (`ScratchCursor.initPlan()`) and runtime execution (`#139`).
fn allocDraftStepScratch(
    scratch: *ScratchCursor,
    sc_cfg: DraftStepScratchCfg,
    ones_lr_host: ?qs.Tensor,
    two_s_host: ?qs.Tensor,
    sigtab_bf16: ?qs.Tensor,
) qs.Error!DraftStepScratch {
    const cfg = sc_cfg.cfg;
    const hc: i32 = @intCast(@max(cfg.hc_count, 1));
    const h: i32 = @intCast(cfg.hidden_size);
    const lr: i32 = @intCast(@max(cfg.hc_lowrank, 1));
    const hq: u32 = cfg.num_attention_heads;
    const hkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;
    const q_tot: i32 = @intCast(hq * hd);
    const kv_tot: i32 = @intCast(hkv * hd);
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    const qsa_qk_dim: i32 = @intCast((qsa_nh + 1) * qsa_hd);
    const qsa_q_dim: i32 = @intCast(qsa_nh * qsa_hd);
    const vocab: i32 = @intCast(cfg.vocab_size);
    const n_blks_h: i32 = @max(@divTrunc(h, 256), 1);
    const n_blks_q: i32 = @max(@divTrunc(q_tot, 256), 1);

    const h_cur = try scratch.allocTensor(&.{ 1, hc, h }, .bfloat16);
    const h_nxt = try scratch.allocTensor(&.{ 1, hc, h }, .bfloat16);
    const input_mix = try allocInputMixScratch(scratch, cfg, 1, sc_cfg.fc_hid_flat, null);
    const mixed = try scratch.allocTensor(&.{ 1, h }, .bfloat16);
    const br_out = try scratch.allocTensor(&.{ 1, h }, .bfloat16);
    const inj_a = try scratch.allocTensor(&.{ 1, hc }, .bfloat16);
    const inj_m = try scratch.allocTensor(&.{ 1, hc }, .bfloat16);
    const hc_sc = try allocHcScratch(scratch, 1, hc, h, lr, ones_lr_host, two_s_host, null, sc_cfg.is_oq4e, sigtab_bf16);
    const lin_sc_h: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ 1, h }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ 1, h }, .int8),
        .quant_s = try scratch.allocTensor(&.{ n_blks_h, 1 }, .float32),
    };

    const q_rot = try scratch.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(hd) }, .bfloat16);
    const qsa_q_rot = try scratch.allocTensor(&.{ 1, @intCast(qsa_nh), 1, @intCast(qsa_hd) }, .bfloat16);

    const block_topk: u32 = @max(cfg.qsa.budget / qsa_blk_sz, 1);
    const sparse_attn: ?DraftStepScratch.SparseAttn = if (sc_cfg.use_sparse) .{
        .scores_f32 = try scratch.allocTensor(&.{ 1, 1, @intCast(@max(sc_cfg.nb_tot, 1)) }, .float32),
        .ids_1 = try scratch.allocTensor(&.{ 1, 1, @intCast(block_topk) }, .int32),
        .split_local_m = if (turbonax_qsa.shouldUseSplitSelect(.float32, 1, sc_cfg.nb_tot, block_topk))
            try scratch.allocTensor(&.{ 1, 1, @intCast(turbonax_qsa.SELECT_SPLIT_G * turbonax_qsa.SELECT_SPLIT_TOPK) }, .int32)
        else
            null,
        .pacc = try scratch.allocTensor(&.{ 1, 16, @intCast(sc_cfg.sparse_n_splits), 256 }, .float32),
        .pml = try scratch.allocTensor(&.{ 1, 16, @intCast(sc_cfg.sparse_n_splits), 2 }, .float32),
    } else null;

    var oq4e_fused: ?DraftStepScratch.Oq4eFusedAttn = null;
    var k_rot: ?qs.Tensor = null;
    var v_bhsd: ?qs.Tensor = null;
    var q_gate: ?qs.Tensor = null;
    var qsa_k_raw: ?qs.Tensor = null;
    var qkvi_buf_opt: ?qs.Tensor = null;
    var unjoined: ?DraftStepScratch.Unjoined = null;
    var attn_sdpa: ?qs.Tensor = null;
    var lin_sc_attn: linear_dispatch.LinearScratch = .{};
    var out_gate_fallback: ?DraftStepScratch.OutGateFallback = null;

    if (sc_cfg.can_oq4e_fused_attn) {
        const dense_sdpa: ?DraftStepScratch.Oq4eDenseSdpa = if (!sc_cfg.use_sparse) blk_od: {
            const p_blocks: i32 = if (sc_cfg.oq4e_dense_is_plan1)
                @intCast(turbonax_qsa.qsa_unified.DENSE_SDPA_P1_BLOCKS)
            else
                @intCast(turbonax_qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS);
            break :blk_od .{
                .maxs = try scratch.allocTensor(&.{ @as(i32, @intCast(hq)) * p_blocks }, .float32),
                .sums = try scratch.allocTensor(&.{ @as(i32, @intCast(hq)) * p_blocks }, .float32),
                .p1_outs = if (sc_cfg.oq4e_dense_is_plan1)
                    try scratch.allocTensor(&.{ @as(i32, @intCast(hq * hd)) * p_blocks }, .float32)
                else
                    null,
                .p2_partials = if (!sc_cfg.oq4e_dense_is_plan1)
                    try scratch.allocTensor(&.{ @as(i32, @intCast(hq * hd)) * p_blocks }, .bfloat16)
                else
                    null,
            };
        } else null;
        oq4e_fused = .{
            .q_full = try scratch.allocTensor(&.{ 1, q_tot * 2 }, .bfloat16),
            .k_raw_2d = try scratch.allocTensor(&.{ 1, kv_tot }, .bfloat16),
            .v_raw_2d = try scratch.allocTensor(&.{ 1, kv_tot }, .bfloat16),
            .qsa_qk = try scratch.allocTensor(&.{ 1, qsa_qk_dim }, .bfloat16),
            .gate_sig = try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16),
            .attn_gated = try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16),
            .qsa_q_raw = if (sc_cfg.use_sparse) try scratch.allocTensor(&.{ 1, qsa_q_dim }, .bfloat16) else null,
            .qsa_q_norm = if (sc_cfg.use_sparse) try scratch.allocTensor(&.{ 1, qsa_q_dim }, .bfloat16) else null,
            .dense_sdpa = dense_sdpa,
        };
        if (sc_cfg.use_sparse) {
            attn_sdpa = try scratch.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(hd) }, .bfloat16);
        }
    } else {
        k_rot = try scratch.allocTensor(&.{ 1, @intCast(hkv), 1, @intCast(hd) }, .bfloat16);
        v_bhsd = try scratch.allocTensor(&.{ 1, @intCast(hkv), 1, @intCast(hd) }, .bfloat16);
        q_gate = try scratch.allocTensor(&.{ 1, @intCast(hq), @intCast(hd) }, .bfloat16);
        qsa_k_raw = try scratch.allocTensor(&.{ 1, @intCast(qsa_hd) }, .bfloat16);

        qkvi_buf_opt = if (sc_cfg.can_joined_prep)
            try scratch.allocTensor(&.{ 1, 9856 }, .bfloat16)
        else
            null;
        unjoined = if (sc_cfg.can_joined_prep) null else .{
            .q_full = try scratch.allocTensor(&.{ 1, q_tot * 2 }, .bfloat16),
            .q_raw = try scratch.allocTensor(&.{ 1, @intCast(hq), @intCast(hd) }, .bfloat16),
            .q_norm = try scratch.allocTensor(&.{ 1, @intCast(hq), @intCast(hd) }, .bfloat16),
            .k_raw = try scratch.allocTensor(&.{ 1, @intCast(hkv), @intCast(hd) }, .bfloat16),
            .k_norm = try scratch.allocTensor(&.{ 1, @intCast(hkv), @intCast(hd) }, .bfloat16),
            .v_raw = try scratch.allocTensor(&.{ 1, @intCast(hkv), @intCast(hd) }, .bfloat16),
            .qsa_qk = try scratch.allocTensor(&.{ 1, qsa_qk_dim }, .bfloat16),
            .qsa_q_raw = try scratch.allocTensor(&.{ 1, qsa_q_dim }, .bfloat16),
            .qsa_q_norm = try scratch.allocTensor(&.{ 1, qsa_q_dim }, .bfloat16),
        };

        attn_sdpa = try scratch.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(hd) }, .bfloat16);
        lin_sc_attn = if (sc_cfg.o_proj_hint8) .{
            .rot_bf16 = try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16),
            .quant_i8 = try scratch.allocTensor(&.{ 1, q_tot }, .int8),
            .quant_s = try scratch.allocTensor(&.{ n_blks_q, 1 }, .float32),
        } else .{};
        out_gate_fallback = if (sc_cfg.can_joined_prep and sc_cfg.o_proj_hint8) null else .{
            .attn_mhd = try scratch.allocTensor(&.{ 1, @intCast(hq), @intCast(hd) }, .bfloat16),
            .attn_gated = try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16),
            .sig_g = if (sc_cfg.use_sigtab_gate) null else try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16),
        };
    }

    const lm_q2: ?DraftStepScratch.LmQ2 = if (sc_cfg.use_q2_lm_head) blk_q2: {
        const num_tgs: i32 = @intCast(if (sc_cfg.q2_k_dim <= 2048)
            turbonax_nax_int8.q2_lm_head.numTgsForGemv(sc_cfg.q2_vocab)
        else
            turbonax_nax_int8.q2_lm_head.numTgsForNaxSmallM(sc_cfg.q2_vocab));
        break :blk_q2 .{
            .x_rot_f16 = try scratch.allocTensor(&.{ 1, @intCast(sc_cfg.q2_k_dim) }, .float16),
            .out_v = try scratch.allocTensor(&.{ 1, num_tgs, 4 }, .float32),
            .out_i = try scratch.allocTensor(&.{ 1, num_tgs, 4 }, .int32),
            .out_max = if (sc_cfg.q2_need_lse) try scratch.allocTensor(&.{ 1, num_tgs }, .float32) else null,
            .out_sum = if (sc_cfg.q2_need_lse) try scratch.allocTensor(&.{ 1, num_tgs }, .float32) else null,
            .top_lps = if (sc_cfg.q2_need_lse) try scratch.allocTensor(&.{1}, .float32) else null,
        };
    } else null;
    const lm_logits_bf16: ?qs.Tensor = if (!sc_cfg.use_q2_lm_head and !sc_cfg.lm_direct_f32)
        try scratch.allocTensor(&.{ 1, vocab }, .bfloat16)
    else
        null;

    return .{
        .h_cur = h_cur,
        .h_nxt = h_nxt,
        .input_mix = input_mix,
        .mixed = mixed,
        .br_out = br_out,
        .inj_a = inj_a,
        .inj_m = inj_m,
        .hc_sc = hc_sc,
        .lin_sc_h = lin_sc_h,
        .q_rot = q_rot,
        .qsa_q_rot = qsa_q_rot,
        .oq4e_fused = oq4e_fused,
        .k_rot = k_rot,
        .v_bhsd = v_bhsd,
        .q_gate = q_gate,
        .qsa_k_raw = qsa_k_raw,
        .qkvi_buf_opt = qkvi_buf_opt,
        .unjoined = unjoined,
        .attn_sdpa = attn_sdpa,
        .sparse_attn = sparse_attn,
        .lin_sc_attn = lin_sc_attn,
        .out_gate_fallback = out_gate_fallback,
        .lm_q2 = lm_q2,
        .lm_logits_bf16 = lm_logits_bf16,
    };
}

pub const MtpScratchSpec = struct {
    cfg: config.Config,
    active_route: route.ActiveRoute,
    max_prefill_chunk: u32,
    /// The size of `OBSERVE_ROWS` in use.
    observe_rows: u32 = spec_decode.MIN_OBSERVE_ROWS,
    context_window: u32,
    sh_inter: u32 = 0,
    /// When null, takes the conservative max over `{false, true}`.
    fc_hid_flat: ?bool = null,
};

fn alignUp4096(v: u64) u64 {
    return (v + 4095) & ~@as(u64, 4095);
}

/// Single-owner config eligibility for sparse QSA attention during MTP drafting, shared verbatim
/// by `requiredChainedScratchBytes` and `encodeMtpDraftChain` (`#139` B2).
pub fn canUseSparseMtpDraftConfig(cfg: config.Config, active_route: route.ActiveRoute) bool {
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    return (active_route == .hint8 or active_route == .oq4e) and
        cfg.num_attention_heads == 16 and
        cfg.num_key_value_heads == 2 and
        cfg.head_dim == 256 and
        qsa_blk_sz == 4 and
        cfg.qsa.budget == forward_dataflow.VERIFY_SERVED_QSA_BUDGET;
}

/// Largest `n_splits` that `QsaDecodeTreeSplitPlan.init` can return for `cfg`/`active_route`/`context_window`,
/// queried directly from `QsaDecodeTreeSplitPlan.init` so scratch sizing tracks turbonax automatically (`#139` B2).
fn maxMtpSparseNSplits(cfg: config.Config, active_route: route.ActiveRoute, context_window: u32) u32 {
    var best: u32 = @max(turbonax_qsa.graphs.DECODE_NS_64, turbonax_qsa.graphs.DECODE_NS_65);
    if (!canUseSparseMtpDraftConfig(cfg, active_route)) return best;
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    const kb: u32 = @max(cfg.qsa.budget / ratio, 1);
    const p0_min: u32 = @max(cfg.qsa.budget, ratio);
    const p0_max: u32 = @max(context_window, p0_min);
    for ([_]u32{ p0_min, p0_max }) |p0| {
        const nb_hist: u32 = p0 / ratio;
        const n_ovlp: u32 = spec_decode.MAX_DRAFT_TOKENS;
        const nb_tot: u32 = nb_hist + ((p0 % ratio) + n_ovlp) / ratio;
        if (turbonax_qsa.QsaDecodeTreeSplitPlan.init(p0, 1, n_ovlp, nb_tot, true, @min(kb, nb_tot), ratio)) |tp| {
            best = @max(best, tp.n_splits);
        } else |_| {}
    }
    return best;
}

/// The host-staged buffers in front of the check of an MTP round that also commits and drafts.
pub fn hostStageBytes(cfg: config.Config) u64 {
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    var host_cur = ScratchCursor.initPlan();
    const max_v: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);
    const lr_i: i32 = @intCast(@max(cfg.hc_lowrank, 1));
    const max_offs_i: i32 = @intCast(@max((spec_decode.MAX_VERIFY_TOKENS + ratio) / ratio + 1, 2));
    // Commit-phase host-staged buffers (present when fusing commit + draft + verify in 1 StepScope).
    _ = host_cur.allocTensor(&.{max_v}, .int32) catch unreachable; // path_t
    _ = host_cur.allocTensor(&.{1}, .int32) catch unreachable; // n_path_t
    _ = host_cur.allocTensor(&.{3}, .int32) catch unreachable; // conv_rows_t
    _ = host_cur.allocTensor(&.{@intCast(@max(cfg.ple_conv_kernel, 2) * @max(cfg.ple.ngram_size, 1))}, .int32) catch unreachable; // ple_rows_t
    _ = host_cur.allocTensor(&.{max_v}, .int32) catch unreachable; // mtp_host.tok_ids
    _ = host_cur.allocTensor(&.{max_offs_i}, .int32) catch unreachable; // mtp_host.qsa_offs
    _ = host_cur.allocTensor(&.{ max_v, lr_i }, .bfloat16) catch unreachable; // mtp_host.ones_lr
    _ = host_cur.allocTensor(&.{1}, .bfloat16) catch unreachable; // mtp_host.two_s
    _ = allocDraftChainHostTensors(&host_cur, cfg, spec_decode.MAX_DRAFT_TOKENS, spec_decode.MAX_VERIFY_TOKENS) catch unreachable;
    _ = host_cur.allocTensor(&.{max_v}, .int32) catch unreachable; // verify_argmax_gpu
    _ = host_cur.allocTensor(&.{1}, .uint32) catch unreachable; // verify_nonfinite_flag
    _ = host_cur.allocTensor(&.{ 1, @intCast(@max(cfg.ple.ngram_size, 2)) }, .uint32) catch unreachable; // ple_prev_hist
    return host_cur.high_water;
}

/// Single-owner MTP scratch requirement (`#139`): invokes the exact same `allocObservePairScratch`,
/// `allocDraftChainHostTensors`, `allocDraftStepScratch`, and `forward_dataflow.maxMoeM1ScratchBytes`
/// allocators used at runtime (via `ScratchCursor.initPlan()`) so `planOpen`, startup dry-run
/// verification, and live MTP observe/draft/commit execution can NEVER drift.
pub fn requiredChainedScratchBytes(spec: MtpScratchSpec) u64 {
    const cfg = spec.cfg;
    const is_oq4e = (spec.active_route == .oq4e);
    const hc: u64 = @max(cfg.hc_count, 1);
    const h: u64 = cfg.hidden_size;
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    const qsa_tail_worst: u32 = ratio -| 1;
    const sh_inter: u32 = if (spec.sh_inter > 0) spec.sh_inter else @max(cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size);
    const can_sparse_cfg = canUseSparseMtpDraftConfig(cfg, spec.active_route);

    var peak: u64 = 0;

    // 1. `forward_dataflow` deferred-write flush `add4 [m, hc, h]` BF16 before `encodeObserveTrunk`
    //    (rewound back to `sc.persistent_end` before `encodeObserveTrunk` begins).
    {
        var cur = ScratchCursor.initPlan();
        _ = cur.allocTensor(&.{ @intCast(@max(spec.max_prefill_chunk, 1)), @intCast(hc), @intCast(h) }, .bfloat16) catch unreachable;
        peak = @max(peak, cur.high_water);
    }

    // 2. `encodeObserveTrunk` pass (`<= observe_rows`, rewound between passes).
    //    Also check `min(obs_rows, 16)` so `use_dec_fused` (`<= 16`) vs `use_pf_fused` (`> 16`)
    //    allocations are strictly covered for every pass of `1..observe_rows`.
    const obs_rows: u32 = @min(@max(spec.max_prefill_chunk, 1), spec.observe_rows);
    const flat_opts: []const bool = if (spec.fc_hid_flat) |f| (if (f) &.{true} else &.{false}) else &.{ false, true };
    for (flat_opts) |fc_flat| {
        for ([_]u32{ obs_rows, @min(obs_rows, 16) }) |r_obs| {
            const obs_new_worst: u32 = (qsa_tail_worst + r_obs) / ratio;
            var cur = ScratchCursor.initPlan();
            _ = allocObservePairScratch(&cur, cfg, is_oq4e, r_obs, fc_flat, false, null, null, null, qsa_tail_worst, obs_new_worst) catch unreachable;
            peak = @max(peak, cur.high_water);
        }

        // 3. `encodeMtpCommit` worst case: 1 row (pos 0) + `MAX_DRAFT_TOKENS` rows without intermediate rewind.
        var cm = ScratchCursor.initPlan();
        const cm_d: u32 = spec_decode.MAX_DRAFT_TOKENS;
        _ = allocObservePairScratch(&cm, cfg, is_oq4e, 1, fc_flat, false, null, null, null, qsa_tail_worst, (qsa_tail_worst + 1) / ratio) catch unreachable;
        _ = allocObservePairScratch(&cm, cfg, is_oq4e, cm_d, fc_flat, false, null, null, null, qsa_tail_worst, (qsa_tail_worst + cm_d) / ratio) catch unreachable;
        peak = @max(peak, cm.high_water);
    }

    // 4. `stageMtpDraftChainHost` + `draftAndVerifySingleCb` / `commitAndDraftVerifyNextMtp` host
    //    prefix (`mtp_host` + commit replay/path staging + `verify_argmax_gpu` + `verify_nonfinite_flag`
    //    + `ple_prev_hist`) + commit Wave-1 transient OR `encodeMtpDraftChain` (dense & sparse, joined
    //    & unjoined, o_proj hint8 & non-hint8, Q2 & full LM head) + M=1 MoE.
    const host_bytes = hostStageBytes(cfg);
    const max_v: i32 = @intCast(spec_decode.MAX_VERIFY_TOKENS);

    // Fused commit Wave 1 (per-GDN-layer replay dummy_out on oQ4e + optional gather / QSA concat)
    // + `encodeMtpCommit` transient scratch running at `prep.sc.persistent_end` BEFORE rewinding
    // for `encodeMtpDraftChain`.
    {
        var n_gdn: usize = 0;
        var n_full: usize = 0;
        for (0..cfg.num_hidden_layers) |li| {
            if (cfg.isFullAttnLayer(@intCast(li))) {
                n_full += 1;
            } else {
                n_gdn += 1;
            }
        }
        const kh_i: i32 = @intCast(hc * h);
        const qsa_hd_i: i32 = @intCast(@max(cfg.qsa.head_dim, 128));
        const max_cat_i: i32 = @intCast(qsa_tail_worst + spec_decode.MAX_VERIFY_TOKENS);
        for (flat_opts) |fc_flat| {
            var w1 = ScratchCursor.initPlan();
            if (is_oq4e) {
                for (0..n_gdn) |_| {
                    _ = w1.allocTensor(&.{ max_v, 4096 }, .bfloat16) catch unreachable;
                }
            }
            for (0..n_full) |_| {
                _ = w1.allocTensor(&.{ max_v, qsa_hd_i }, .bfloat16) catch unreachable; // optional kraw_contig
                _ = w1.allocTensor(&.{ max_cat_i, qsa_hd_i }, .bfloat16) catch unreachable; // optional qsa cat_buf
            }
            _ = w1.allocTensor(&.{ max_v, kh_i }, .bfloat16) catch unreachable; // optional gathered verify_h_stream
            const cm_d: u32 = spec_decode.MAX_DRAFT_TOKENS;
            _ = allocObservePairScratch(&w1, cfg, is_oq4e, 1, fc_flat, false, null, null, null, qsa_tail_worst, (qsa_tail_worst + 1) / ratio) catch unreachable;
            _ = allocObservePairScratch(&w1, cfg, is_oq4e, cm_d, fc_flat, false, null, null, null, qsa_tail_worst, (qsa_tail_worst + cm_d) / ratio) catch unreachable;
            peak = @max(peak, host_bytes + w1.high_water);
        }
    }
    const moe_m1_bytes: u64 = forward_dataflow.maxMoeM1ScratchBytes(cfg, sh_inter);
    const nb_tot_worst: u32 = @max((spec.context_window + ratio - 1) / ratio + 2, 1);
    const sparse_n_splits: u32 = maxMtpSparseNSplits(cfg, spec.active_route, spec.context_window);
    const sparse_opts: []const bool = if (can_sparse_cfg) &.{ false, true } else &.{false};
    const oq4e_fused_opts: []const bool = if (is_oq4e) &.{ false, true } else &.{false};

    for (flat_opts) |fc_flat| {
        for (oq4e_fused_opts) |oq4e_fused| {
            for ([_]bool{ false, true }) |joined| {
                if (oq4e_fused and joined) continue;
                for (sparse_opts) |use_sparse| {
                    const p1_opts: []const bool = if (oq4e_fused and !use_sparse) &.{ false, true } else &.{true};
                    for (p1_opts) |oq4e_p1| {
                        for ([_]bool{ false, true }) |o_proj_h8| {
                            if (oq4e_fused and o_proj_h8) continue;
                            for ([_]bool{ false, true }) |use_q2| {
                                var dcur = ScratchCursor.initPlan();
                                _ = allocDraftStepScratch(&dcur, .{
                                    .cfg = cfg,
                                    .is_oq4e = is_oq4e,
                                    .fc_hid_flat = fc_flat,
                                    .can_oq4e_fused_attn = oq4e_fused,
                                    .oq4e_dense_is_plan1 = oq4e_p1,
                                    .can_joined_prep = joined,
                                    .use_sparse = use_sparse,
                                    .nb_tot = nb_tot_worst,
                                    .sparse_n_splits = sparse_n_splits,
                                    .o_proj_hint8 = o_proj_h8,
                                    .use_sigtab_gate = false,
                                    .use_q2_lm_head = use_q2,
                                    .q2_need_lse = !is_oq4e,
                                    .q2_k_dim = cfg.hidden_size,
                                    .q2_vocab = cfg.vocab_size,
                                    .lm_direct_f32 = false,
                                }, null, null, null) catch unreachable;
                                const step_total = host_bytes + dcur.high_water + moe_m1_bytes;
                                peak = @max(peak, step_total);
                            }
                        }
                    }
                }
            }
        }
    }

    return alignUp4096(peak);
}

/// Single-owner scratch requirement for the dedicated sparse oQ4e lazy pre-draft arenas
/// (`mtp_draft_arenas[2]`), covering `encodeMtpObserveToLazyBufs` (`<= MAX_DRAFT_TOKENS` rows)
/// rewound before `encodeMtpLazyPreDraftSparse` (`M=1` fused oQ4e sparse draft + M=1 MoE).
/// Much smaller than `requiredChainedScratchBytes` (~14 MiB vs ~66 MiB) because it never runs
/// 256-row prefill observe or 30-layer GDN replay.
pub fn requiredLazyDraftScratchBytes(spec: MtpScratchSpec) u64 {
    const cfg = spec.cfg;
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    const sh_inter: u32 = if (spec.sh_inter > 0) spec.sh_inter else @max(cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size);
    const flat_opts: []const bool = if (spec.fc_hid_flat) |f| (if (f) &.{true} else &.{false}) else &.{ false, true };
    const nb_tot_worst: u32 = @max((spec.context_window + ratio - 1) / ratio + 4, 1);
    const sparse_n_splits: u32 = maxMtpSparseNSplits(cfg, .oq4e, spec.context_window);
    const moe_m1_bytes: u64 = forward_dataflow.maxMoeM1ScratchBytes(cfg, sh_inter);

    var peak: u64 = 0;
    for (flat_opts) |fc_flat| {
        // 1. Observe peak (`d_cur <= MAX_DRAFT_TOKENS`, rewound before draft chain).
        var obs_cur = ScratchCursor.initPlan();
        _ = allocObservePairScratch(&obs_cur, cfg, true, spec_decode.MAX_DRAFT_TOKENS, fc_flat, false, null, null, null, 0, 0) catch unreachable;
        peak = @max(peak, obs_cur.high_water);

        // 2. Sparse oQ4e draft step peak (`M = 1`, Q2 or full LM head) + M=1 MoE.
        for ([_]bool{ false, true }) |use_q2| {
            var dcur = ScratchCursor.initPlan();
            _ = allocDraftStepScratch(&dcur, .{
                .cfg = cfg,
                .is_oq4e = true,
                .fc_hid_flat = fc_flat,
                .can_oq4e_fused_attn = true,
                .oq4e_dense_is_plan1 = true,
                .can_joined_prep = false,
                .use_sparse = true,
                .nb_tot = nb_tot_worst,
                .sparse_n_splits = sparse_n_splits,
                .o_proj_hint8 = false,
                .use_sigtab_gate = true,
                .use_q2_lm_head = use_q2,
                .q2_need_lse = false,
                .q2_k_dim = cfg.hidden_size,
                .q2_vocab = cfg.vocab_size,
                .lm_direct_f32 = false,
            }, null, null, null) catch unreachable;
            peak = @max(peak, dcur.high_water + moe_m1_bytes);
        }
    }
    return alignUp4096(peak);
}

/// Encodes ALL `n_draft` (`1..MAX_DRAFT_TOKENS`) MTP draft steps sequentially into ONE
/// caller-provided open `qs.Encoder` + `*ScratchCursor` with ZERO host readbacks and ZERO
/// CPU writes inside the open CommandBuffer!
/// Each step `d_idx` reads `host.draft_ids_gpu[d_idx]`, runs MTP layer + `lm_head` ->
/// `logits_f32_row0`, and writes the greedy argmax token directly into `host.draft_ids_gpu[d_idx + 1]`
/// via `encodeArgmaxFiniteF32` (accumulating NaN/Inf into `host.nonfinite_flag`).
pub fn encodeMtpDraftChain(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *ScratchCursor,
    host: MtpDraftChainHost,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    mtp_st: *const spec_decode.MtpSlotState,
    logits_f32_row0: qs.Tensor, // [1, vocab] f32
    n_draft: u32,
) MtpError!void {
    if (n_draft == 0 or n_draft > spec_decode.MAX_DRAFT_TOKENS) return error.InvalidDraftDepth;
    const hc: i32 = @intCast(@max(cfg.hc_count, 1));
    const h: i32 = @intCast(cfg.hidden_size);
    const h_u32: u32 = cfg.hidden_size;
    const kh: i32 = hc * h;
    const hq: u32 = cfg.num_attention_heads;
    const hkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;
    const q_tot: i32 = @intCast(hq * hd);
    const kv_tot: i32 = @intCast(hkv * hd);
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    const rotary_dim: u32 = cfg.rotaryDims();
    const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const vocab: i32 = @intCast(cfg.vocab_size);

    const live_len: u32 = mtp_st.head_seq_offset;
    const pos_base: u32 = if (mtp_st.head_pos_base >= 0) @intCast(mtp_st.head_pos_base) else 1;
    const kv_cap_k: u32 = @intCast(mtp_st.k_cache.shape[2]);
    const kv_cap_v: u32 = @intCast(mtp_st.v_cache.shape[2]);
    const kv_cap: u32 = @min(kv_cap_k, kv_cap_v);
    const f = mtp_w.self_attn;
    const can_joined_prep = f.joined_qkvi != null and
        hq == 16 and hkv == 2 and hd == 256 and rotary_dim == 64 and qsa_nh == 4 and qsa_hd == 128;
    const can_oq4e_fused_attn = active_route == .oq4e and
        !can_joined_prep and
        hq == turbonax_qsa.oq4e_attn_decode.HQ and
        hkv == turbonax_qsa.oq4e_attn_decode.KH and
        hd == turbonax_qsa.oq4e_attn_decode.HEAD_DIM and
        rotary_dim == turbonax_qsa.oq4e_attn_decode.ROTARY_DIM and
        h_u32 >= 256 and (h_u32 % 256) == 0 and
        f.q_norm_f32 != null and f.k_norm_f32 != null and
        weights.attn_rope_inv_freq_f32 != null and
        model_weights.isAffineQ8G64(f.q_proj) and
        model_weights.isAffineQ8G64(f.k_proj) and
        model_weights.isAffineQ8G64(f.v_proj) and
        model_weights.isAffineQ8G64(f.idx_qk) and
        model_weights.isAffineQ8G64(f.o_proj);
    const can_sparse_cfg = canUseSparseMtpDraftConfig(cfg, active_route);
    const dense_cap_sparse_cfg: u32 = cfg.qsa.budget + qsa_blk_sz - 1 + spec_decode.MAX_DRAFT_TOKENS;
    const max_total_kv: u32 = live_len + n_draft;
    const max_nb_after: u32 = mtp_st.qsa_nb_cached + (mtp_st.qsa_tail_len + n_draft) / qsa_blk_sz;
    const chain_uses_sparse = can_sparse_cfg and
        forward_dataflow.useSparseQsaForChunk(cfg.qsa.budget, qsa_blk_sz, max_total_kv, max_nb_after) and
        live_len >= qsa_blk_sz and mtp_st.qsa_nb_cached > 0;

    const step_mark = scratch.save();
    for (0..n_draft) |di| {
        const d_idx: u32 = @intCast(di);
        const abs_pos: u32 = pos_base + live_len + d_idx;
        const n_ovlp: u32 = d_idx + 1;
        const total_kv: u32 = live_len + n_ovlp;
        const cat_tail_len: u32 = mtp_st.qsa_tail_len + n_ovlp;
        const n_extra_blk: u32 = cat_tail_len / qsa_blk_sz;
        const nb_after: u32 = mtp_st.qsa_nb_cached + n_extra_blk;
        // Fail closed rather than falling back to an unplanned full-context dense buffer if a
        // sparse-capable served config somehow has past-budget history with zero cached QSA blocks.
        if (can_sparse_cfg and total_kv > dense_cap_sparse_cfg and mtp_st.qsa_nb_cached == 0) {
            return error.InvalidShape;
        }
        const use_sparse = can_sparse_cfg and
            forward_dataflow.useSparseQsaForChunk(cfg.qsa.budget, qsa_blk_sz, total_kv, nb_after) and
            live_len >= qsa_blk_sz and mtp_st.qsa_nb_cached > 0;
        if (!use_sparse and @as(u64, live_len) + @as(u64, n_draft) > @as(u64, kv_cap)) {
            return error.InvalidShape;
        }
        const need_draft_overlay: bool = (d_idx == 0) or use_sparse or chain_uses_sparse;
        const stream_in = if (d_idx == 0) mtp_st.last_stream else mtp_st.draft_stream;
        const tok_id_t = try viewAs(try host.draft_ids_gpu.advanceBytes(di * 4), &.{1}, .int32);

        const block_topk: u32 = @max(cfg.qsa.budget / qsa_blk_sz, 1);
        const nb_hist: u32 = mtp_st.qsa_nb_cached;
        const nb_tot: u32 = nb_hist + n_extra_blk;
        const tree_plan_opt: ?turbonax_qsa.QsaDecodeTreeSplitPlan = if (use_sparse)
            try turbonax_qsa.QsaDecodeTreeSplitPlan.init(
                live_len,
                1,
                n_ovlp,
                nb_tot,
                true,
                @min(block_topk, nb_tot),
                qsa_blk_sz,
            )
        else
            null;
        const oq4e_dense_is_plan1: bool = if (can_oq4e_fused_attn and !use_sparse)
            ((turbonax_qsa.selectDenseSdpaUnifiedPlan(total_kv, total_kv, .bf16) orelse return error.InvalidShape) == .plan1)
        else
            true;
        const use_hint8_q2_lm = ((weights.lm_head == .hint8 or weights.lm_head == .hint_v2) and weights.lm_head_q2 != null);
        const use_oq4e_q2_lm = (active_route == .oq4e and model_weights.isAffineQ6G64(weights.lm_head) and weights.lm_head_q2 != null);
        const use_q2_lm = use_hint8_q2_lm or use_oq4e_q2_lm;
        const oq4e_q6_direct_f32 = active_route == .oq4e and
            model_weights.isAffineQ6G64(weights.lm_head) and
            h_u32 >= 256 and @mod(h_u32, 256) == 0;
        const lm_direct_f32 = oq4e_q6_direct_f32 or ((weights.lm_head == .hint8 or weights.lm_head == .hint_v2) and
            turbonax_nax_int8.dispatch.isServedLmHeadShape(@intCast(vocab), h_u32));

        const ds = try allocDraftStepScratch(scratch, .{
            .cfg = cfg,
            .is_oq4e = (weights.active_route == .oq4e),
            .fc_hid_flat = mtp_w.fc_hid_flat,
            .can_oq4e_fused_attn = can_oq4e_fused_attn,
            .oq4e_dense_is_plan1 = oq4e_dense_is_plan1,
            .can_joined_prep = can_joined_prep,
            .use_sparse = use_sparse,
            .nb_tot = nb_tot,
            .sparse_n_splits = if (tree_plan_opt) |tp| tp.n_splits else turbonax_qsa.graphs.DECODE_NS_65,
            .o_proj_hint8 = (f.o_proj == .hint8),
            .use_sigtab_gate = (active_route == .oq4e and weights.sigtab_bf16 != null),
            .use_q2_lm_head = use_q2_lm,
            .q2_need_lse = use_hint8_q2_lm,
            .q2_k_dim = if (use_q2_lm) weights.lm_head_q2.?.k_dim else cfg.hidden_size,
            .q2_vocab = if (use_q2_lm) weights.lm_head_q2.?.vocab else cfg.vocab_size,
            .lm_direct_f32 = lm_direct_f32,
        }, host.ones_lr, host.two_s, weights.sigtab_bf16);

        var h_cur = ds.h_cur;
        var h_nxt = ds.h_nxt;
        const mixed = ds.mixed;
        const br_out = ds.br_out;
        const inj_a = ds.inj_a;
        const inj_m = ds.inj_m;
        const hc_sc = ds.hc_sc;
        const lin_sc_h = ds.lin_sc_h;

        // One token: at most `hc` rows, which never split K, so no split-K scratch.
        try encodeMtpInputMix(dev, pcache, enc, ds.input_mix, weights, mtp_w, cfg, stream_in, tok_id_t, h_cur);

        // 1. HC_attn
        try forward_dataflow.encodeHcReadFused(dev, pcache, enc, h_cur, mtp_w.hc_attn, cfg.rms_norm_eps, mixed, inj_a, null, hc_sc);

        // 2. Self-attention (strictly READ-ONLY on live `0..live_len-1` KV/QSA; dense writes
        //    dead suffix `live_len + d_idx` without copying `live_len` rows, sparse writes `draft_{k,v,kraw}`)
        const q_rot = ds.q_rot;
        const qsa_q_rot = ds.qsa_q_rot;
        const dk_off_b: usize = @as(usize, d_idx) * @as(usize, qsa_hd) * 2;
        const draft_kraw_dst = try viewAs(try mtp_st.draft_kraw.advanceBytes(dk_off_b), &.{ 1, @intCast(qsa_hd) }, .bfloat16);

        if (can_oq4e_fused_attn) {
            const of = ds.oq4e_fused.?;
            _ = try fc_dispatch.encodeGroup4Q8G64(dev, pcache, enc, .{
                .x_in = mixed,
                .m0 = .{ .w_q = f.q_proj.affine.w_q, .scales = f.q_proj.affine.scales, .biases = f.q_proj.affine.biases },
                .m1 = .{ .w_q = f.k_proj.affine.w_q, .scales = f.k_proj.affine.scales, .biases = f.k_proj.affine.biases },
                .m2 = .{ .w_q = f.v_proj.affine.w_q, .scales = f.v_proj.affine.scales, .biases = f.v_proj.affine.biases },
                .m3 = .{ .w_q = f.idx_qk.affine.w_q, .scales = f.idx_qk.affine.scales, .biases = f.idx_qk.affine.biases },
                .y0 = of.q_full,
                .y1 = of.k_raw_2d,
                .y2 = of.v_raw_2d,
                .y3 = of.qsa_qk,
            });
            enc.memoryBarrierBuffers();

            _ = try turbonax_qsa.encodeOq4ePrepQk(dev, pcache.raw, enc, .{
                .q_proj = of.q_full,
                .k_proj = of.k_raw_2d,
                .v_proj = of.v_raw_2d,
                .q_scale = f.q_norm_f32.?,
                .k_scale = f.k_norm_f32.?,
                .inv_freq = weights.attn_rope_inv_freq_f32.?,
                .queries = q_rot,
                .kv_k_cache = if (!use_sparse) mtp_st.k_cache else mtp_st.draft_k,
                .kv_v_cache = if (!use_sparse) mtp_st.v_cache else mtp_st.draft_v,
                .gate_sig = of.gate_sig,
                .kv_pos = abs_pos,
                .kv_write_pos = if (!use_sparse) live_len + d_idx else d_idx,
                .eps = cfg.rms_norm_eps,
            });
            if (need_draft_overlay) {
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, of.qsa_qk, draft_kraw_dst, 1, qsa_nh + 1, qsa_nh, 1, qsa_hd);
            }
            if (use_sparse) {
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, of.qsa_qk, of.qsa_q_raw.?, 1, qsa_nh + 1, 0, qsa_nh, qsa_hd);
            }
            enc.memoryBarrierBuffers();

            if (!use_sparse) {
                const od = of.dense_sdpa.?;
                if (need_draft_overlay) {
                    // Mirror single 1-token `(k, v)` row from dead suffix into `draft_{k,v}[d_idx]`
                    // concurrently with dense SDPA (disjoint dst; preserves `draft_{k,v}[0]` for
                    // `encodeMtpCommit` and straddling sparse steps).
                    var k_row = try mtp_st.k_cache.advanceBytes(@as(usize, live_len + d_idx) * @as(usize, hd) * 2);
                    k_row.shape[2] = 1;
                    var v_row = try mtp_st.v_cache.advanceBytes(@as(usize, live_len + d_idx) * @as(usize, hd) * 2);
                    v_row.shape[2] = 1;
                    try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, k_row, v_row, mtp_st.draft_k, mtp_st.draft_v, d_idx);
                }

                _ = try fc_dispatch.encodeQsaDenseSdpaUnified(dev, pcache, enc, .{
                    .queries = q_rot,
                    .kv_k_cache = mtp_st.k_cache,
                    .kv_v_cache = mtp_st.v_cache,
                    .gate_in = of.gate_sig,
                    .out = of.attn_gated,
                    .n_keys = total_kv,
                    .scale = sdpa_scale,
                    .epilogue = .bf16,
                    .gate_mode = .pre_sigmoid_bf16,
                    .scratch = .{
                        .maxs = od.maxs,
                        .sums = od.sums,
                        .p1_outs = od.p1_outs,
                        .p2_partials = od.p2_partials,
                    },
                });
                enc.memoryBarrierBuffers();
            } else {
                const qsa_q_norm = of.qsa_q_norm.?;
                try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, try viewAs(of.qsa_q_raw.?, &.{ @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16), f.idx_q_norm, try viewAs(qsa_q_norm, &.{ @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                enc.memoryBarrierBuffers();
                try qs_ops.ops.rope(dev, pcache.raw, enc, viewBhsdFromMhd(qsa_q_norm, 1, @intCast(qsa_nh), @intCast(qsa_hd)), qsa_q_rot, @min(rotary_dim, qsa_hd), false, cfg.rope_theta, 1.0, @intCast(abs_pos), .mlx);
                enc.memoryBarrierBuffers();

                const sp = ds.sparse_attn.?;
                if (n_extra_blk == 0) {
                    _ = try turbonax_qsa.encodeScoreDecode(dev, pcache.raw, enc, .{
                        .q = qsa_q_rot,
                        .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                        .out = sp.scores_f32,
                    });
                } else {
                    const gids = try viewAs(host.mtp_gids, &.{@intCast(n_extra_blk * qsa_blk_sz)}, .int32);
                    const vflags = try viewAs(host.mtp_vflags, &.{@intCast(n_extra_blk)}, .int32);
                    _ = try turbonax_qsa.encodeScoreDecodeExtra(dev, pcache.raw, enc, .{
                        .q = qsa_q_rot,
                        .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                        .tail = try viewAs(mtp_st.qsa_k_raw_tail, &.{ 1, @intCast(@max(mtp_st.qsa_tail_len, 1)), 128 }, .bfloat16),
                        .kraw = try viewAs(mtp_st.draft_kraw, &.{ 1, @intCast(n_ovlp), 128 }, .bfloat16),
                        .knorm = f.idx_k_norm,
                        .gids = gids,
                        .vflags = vflags,
                        .out = sp.scores_f32,
                        .nb_hist = nb_hist,
                        .n_extra = n_extra_blk,
                        .ratio = qsa_blk_sz,
                        .n_htail = mtp_st.qsa_tail_len,
                        .rope_dims = 64,
                        .abs_blk0 = @intCast(pos_base + nb_hist * qsa_blk_sz),
                        .rope_theta = cfg.rope_theta,
                        .eps = cfg.rms_norm_eps,
                    });
                }
                enc.memoryBarrierBuffers();

                _ = try fc_dispatch.encodeQsaSelectAuto(dev, pcache, enc, .{
                    .scores = sp.scores_f32,
                    .ids = sp.ids_1,
                    .local_ids = sp.split_local_m,
                    .q_offset = @intCast(total_kv - 1),
                    .ratio = qsa_blk_sz,
                    .policy = .f32_t512_k512_d11,
                });
                enc.memoryBarrierBuffers();

                const ancb_1 = try viewAs(try host.mtp_ancb.advanceBytes(di * 4), &.{1}, .uint32);
                const tree_plan = tree_plan_opt.?;

                _ = try turbonax_qsa.encodeDecodePartsTree(dev, pcache.raw, enc, .{
                    .q = q_rot,
                    .k = mtp_st.k_cache,
                    .v = mtp_st.v_cache,
                    .nk = mtp_st.draft_k,
                    .nv = mtp_st.draft_v,
                    .blocks = sp.ids_1,
                    .ancb = ancb_1,
                    .pacc = sp.pacc,
                    .pml = sp.pml,
                    .scale = sdpa_scale,
                    .plan = tree_plan,
                });
                enc.memoryBarrierBuffers();
                _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
                    .pacc = sp.pacc,
                    .pml = sp.pml,
                    .gate_in = of.gate_sig,
                    .out = of.attn_gated,
                    .epilogue = .bf16,
                    .gate_mode = .pre_sigmoid_bf16,
                });
                enc.memoryBarrierBuffers();
            }

            _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
                .x_in = of.attn_gated,
                .w_q = f.o_proj.affine.w_q,
                .scales = f.o_proj.affine.scales,
                .biases = f.o_proj.affine.biases,
                .y_out = br_out,
            });
            enc.memoryBarrierBuffers();
        } else {
            const k_rot = ds.k_rot.?;
            const v_bhsd = ds.v_bhsd.?;
            const q_gate = ds.q_gate.?;
            const qsa_k_raw = ds.qsa_k_raw.?;
            var attn_cache: linear_dispatch.ActCache = .{};
            const qkvi_buf_opt = ds.qkvi_buf_opt;

            if (can_joined_prep) {
                const qkvi_buf = qkvi_buf_opt.?;
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.joined_qkvi.?, qkvi_buf, &attn_cache, lin_sc_h);
                enc.memoryBarrierBuffers();

                const ang = try viewAs(try host.mtp_angles.advanceBytes(di * 64 * 4), &.{ 1, 64 }, .float32);
                _ = try fc_dispatch.encodeQsaAttnPrepJoinedDirectKv(dev, pcache, enc, .{
                    .j_all = qkvi_buf,
                    .qw = f.q_norm,
                    .kw = f.k_norm,
                    .iqw = f.idx_q_norm,
                    .angles = ang,
                    .oq = q_rot,
                    .kv_k_cache = if (!use_sparse) mtp_st.k_cache else mtp_st.draft_k,
                    .kv_v_cache = if (!use_sparse) mtp_st.v_cache else mtp_st.draft_v,
                    .ok_raw = if (use_sparse or need_draft_overlay) draft_kraw_dst else qsa_k_raw,
                    .oq_idx = qsa_q_rot,
                    .kv_write_off = if (!use_sparse) live_len + d_idx else d_idx,
                    .eps = cfg.rms_norm_eps,
                });
                enc.memoryBarrierBuffers();
                if (!use_sparse and need_draft_overlay) {
                    var k_row = try mtp_st.k_cache.advanceBytes(@as(usize, live_len + d_idx) * @as(usize, hd) * 2);
                    k_row.shape[2] = 1;
                    var v_row = try mtp_st.v_cache.advanceBytes(@as(usize, live_len + d_idx) * @as(usize, hd) * 2);
                    v_row.shape[2] = 1;
                    try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, k_row, v_row, mtp_st.draft_k, mtp_st.draft_v, d_idx);
                }
            } else {
                const uj = ds.unjoined.?;
                const q_full = uj.q_full;
                const q_raw = uj.q_raw;
                const q_norm = uj.q_norm;
                const k_raw = uj.k_raw;
                const k_norm = uj.k_norm;
                const v_raw = uj.v_raw;
                const qsa_qk = uj.qsa_qk;
                const qsa_q_raw = uj.qsa_q_raw;
                const qsa_q_norm = uj.qsa_q_norm;

                const use_oq4e_g4 = active_route == .oq4e and
                    h_u32 >= 256 and (h_u32 % 256) == 0 and
                    model_weights.isAffineQ8G64(f.q_proj) and
                    model_weights.isAffineQ8G64(f.k_proj) and
                    model_weights.isAffineQ8G64(f.v_proj) and
                    model_weights.isAffineQ8G64(f.idx_qk);
                if (use_oq4e_g4) {
                    _ = try fc_dispatch.encodeGroup4Q8G64(dev, pcache, enc, .{
                        .x_in = mixed,
                        .m0 = .{ .w_q = f.q_proj.affine.w_q, .scales = f.q_proj.affine.scales, .biases = f.q_proj.affine.biases },
                        .m1 = .{ .w_q = f.k_proj.affine.w_q, .scales = f.k_proj.affine.scales, .biases = f.k_proj.affine.biases },
                        .m2 = .{ .w_q = f.v_proj.affine.w_q, .scales = f.v_proj.affine.scales, .biases = f.v_proj.affine.biases },
                        .m3 = .{ .w_q = f.idx_qk.affine.w_q, .scales = f.idx_qk.affine.scales, .biases = f.idx_qk.affine.biases },
                        .y0 = q_full,
                        .y1 = try viewAs(k_raw, &.{ 1, kv_tot }, .bfloat16),
                        .y2 = try viewAs(v_raw, &.{ 1, kv_tot }, .bfloat16),
                        .y3 = qsa_qk,
                    });
                } else {
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.q_proj, q_full, &attn_cache, lin_sc_h);
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.k_proj, try viewAs(k_raw, &.{ 1, kv_tot }, .bfloat16), &attn_cache, lin_sc_h);
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.v_proj, try viewAs(v_raw, &.{ 1, kv_tot }, .bfloat16), &attn_cache, lin_sc_h);
                    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.idx_qk, qsa_qk, &attn_cache, lin_sc_h);
                }
                enc.memoryBarrierBuffers();

                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, q_full, q_raw, hq, 2, 0, 1, hd);
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, q_full, q_gate, hq, 2, 1, 1, hd);
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, qsa_qk, qsa_q_raw, 1, qsa_nh + 1, 0, qsa_nh, qsa_hd);
                try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, qsa_qk, qsa_k_raw, 1, qsa_nh + 1, qsa_nh, 1, qsa_hd);
                enc.memoryBarrierBuffers();

                try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, try viewAs(q_raw, &.{ @intCast(hq), @intCast(hd) }, .bfloat16), f.q_norm, try viewAs(q_norm, &.{ @intCast(hq), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, try viewAs(k_raw, &.{ @intCast(hkv), @intCast(hd) }, .bfloat16), f.k_norm, try viewAs(k_norm, &.{ @intCast(hkv), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, try viewAs(qsa_q_raw, &.{ @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16), f.idx_q_norm, try viewAs(qsa_q_norm, &.{ @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                enc.memoryBarrierBuffers();

                try qs_ops.ops.rope(dev, pcache.raw, enc, viewBhsdFromMhd(q_norm, 1, @intCast(hq), @intCast(hd)), q_rot, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(abs_pos), .mlx);
                try qs_ops.ops.rope(dev, pcache.raw, enc, viewBhsdFromMhd(k_norm, 1, @intCast(hkv), @intCast(hd)), k_rot, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(abs_pos), .mlx);
                try qs_ops.ops.rope(dev, pcache.raw, enc, viewBhsdFromMhd(qsa_q_norm, 1, @intCast(qsa_nh), @intCast(qsa_hd)), qsa_q_rot, @min(rotary_dim, qsa_hd), false, cfg.rope_theta, 1.0, @intCast(abs_pos), .mlx);
                try qs_ops.ops.copyStrided(dev, pcache.raw, enc, viewBhsdFromMhd(v_raw, 1, @intCast(hkv), @intCast(hd)), v_bhsd);
                enc.memoryBarrierBuffers();
            }

            if (!can_joined_prep) {
                if (!use_sparse) {
                    // Zero-copy dense KV: write into dead suffix `mtp_st.{k,v}_cache[live_len + d_idx]`
                    // (never mutates `0..live_len-1` or `head_seq_offset`) and mirror `d_idx` to `draft_{k,v,kraw}`
                    // only when needed by `encodeMtpCommit` (`d_idx == 0`) or a later sparse step.
                    try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, k_rot, v_bhsd, mtp_st.k_cache, mtp_st.v_cache, live_len + d_idx);
                    if (need_draft_overlay) {
                        try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, k_rot, v_bhsd, mtp_st.draft_k, mtp_st.draft_v, d_idx);
                        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, qsa_k_raw, draft_kraw_dst);
                    }
                } else {
                    try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, k_rot, v_bhsd, mtp_st.draft_k, mtp_st.draft_v, d_idx);
                    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, qsa_k_raw, draft_kraw_dst);
                }
                enc.memoryBarrierBuffers();
            }
            const attn_sdpa = ds.attn_sdpa.?;
            const lin_sc_attn = ds.lin_sc_attn;
            var did_fused_merge_gate = false;
            if (use_sparse) {
                const sp = ds.sparse_attn.?;
                if (n_extra_blk == 0) {
                    _ = try turbonax_qsa.encodeScoreDecode(dev, pcache.raw, enc, .{
                        .q = qsa_q_rot,
                        .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                        .out = sp.scores_f32,
                    });
                } else {
                    const gids = try viewAs(host.mtp_gids, &.{@intCast(n_extra_blk * qsa_blk_sz)}, .int32);
                    const vflags = try viewAs(host.mtp_vflags, &.{@intCast(n_extra_blk)}, .int32);
                    _ = try turbonax_qsa.encodeScoreDecodeExtra(dev, pcache.raw, enc, .{
                        .q = qsa_q_rot,
                        .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                        .tail = try viewAs(mtp_st.qsa_k_raw_tail, &.{ 1, @intCast(@max(mtp_st.qsa_tail_len, 1)), 128 }, .bfloat16),
                        .kraw = try viewAs(mtp_st.draft_kraw, &.{ 1, @intCast(n_ovlp), 128 }, .bfloat16),
                        .knorm = f.idx_k_norm,
                        .gids = gids,
                        .vflags = vflags,
                        .out = sp.scores_f32,
                        .nb_hist = nb_hist,
                        .n_extra = n_extra_blk,
                        .ratio = qsa_blk_sz,
                        .n_htail = mtp_st.qsa_tail_len,
                        .rope_dims = 64,
                        .abs_blk0 = @intCast(pos_base + nb_hist * qsa_blk_sz),
                        .rope_theta = cfg.rope_theta,
                        .eps = cfg.rms_norm_eps,
                    });
                }
                enc.memoryBarrierBuffers();

                _ = try fc_dispatch.encodeQsaSelectAuto(dev, pcache, enc, .{
                    .scores = sp.scores_f32,
                    .ids = sp.ids_1,
                    .local_ids = sp.split_local_m,
                    .q_offset = @intCast(total_kv - 1),
                    .ratio = qsa_blk_sz,
                    .policy = .f32_t512_k512_d11,
                });
                enc.memoryBarrierBuffers();

                const ancb_1 = try viewAs(try host.mtp_ancb.advanceBytes(di * 4), &.{1}, .uint32);
                const tree_plan = tree_plan_opt.?;

                _ = try turbonax_qsa.encodeDecodePartsTree(dev, pcache.raw, enc, .{
                    .q = q_rot,
                    .k = mtp_st.k_cache,
                    .v = mtp_st.v_cache,
                    .nk = mtp_st.draft_k,
                    .nv = mtp_st.draft_v,
                    .blocks = sp.ids_1,
                    .ancb = ancb_1,
                    .pacc = sp.pacc,
                    .pml = sp.pml,
                    .scale = sdpa_scale,
                    .plan = tree_plan,
                });
                enc.memoryBarrierBuffers();
                if (can_joined_prep and f.o_proj == .hint8 and !forward_dataflow.QsaServingPolicy.useLegacyHintMerge1Row(true, 1)) {
                    _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
                        .pacc = sp.pacc,
                        .pml = sp.pml,
                        .gate_in = qkvi_buf_opt.?,
                        .x_rot = lin_sc_attn.rot_bf16.?,
                        .epilogue = .fwht256_rot,
                        .gate_mode = .raw_exact_exp,
                    });
                    did_fused_merge_gate = true;
                } else {
                    const merge_plan = try turbonax_qsa.QsaDecodeSplitPlan.init(
                        tree_plan.kb * tree_plan.ratio + 1,
                        tree_plan.kb,
                        tree_plan.ratio,
                    );
                    _ = try turbonax_qsa.encodeDecodeMerge(dev, pcache.raw, enc, .{
                        .pacc = try viewAs(sp.pacc, &.{ 16, @intCast(tree_plan.n_splits), 256 }, .float32),
                        .pml = try viewAs(sp.pml, &.{ 16, @intCast(tree_plan.n_splits), 2 }, .float32),
                        .out = attn_sdpa,
                        .plan = merge_plan,
                    });
                }
            } else {
                var k_act = mtp_st.k_cache;
                k_act.shape[2] = @intCast(total_kv);
                var v_act = mtp_st.v_cache;
                v_act.shape[2] = @intCast(total_kv);
                try qs_ops.ops.sdpa(dev, pcache.raw, enc, q_rot, k_act, v_act, attn_sdpa, sdpa_scale, true, total_kv - 1, .mlx);
            }
            enc.memoryBarrierBuffers();

            // Output gate * attn_out -> o_proj
            if (can_joined_prep and f.o_proj == .hint8) {
                const x_rot = lin_sc_attn.rot_bf16.?;
                if (!did_fused_merge_gate) {
                    _ = try fc_dispatch.encodeQsaAttnGateEpilogue(dev, pcache, enc, .{
                        .attn_out = attn_sdpa,
                        .gate_in = qkvi_buf_opt.?,
                        .x_rot = x_rot,
                        .epilogue = .fwht256_rot,
                        .gate_mode = .raw_exact_exp,
                    });
                    enc.memoryBarrierBuffers();
                }
                var o_cache: linear_dispatch.ActCache = .{ .x_rot_bf16 = x_rot };
                try linear_dispatch.encodeLinear(dev, pcache, enc, x_rot, f.o_proj, br_out, &o_cache, lin_sc_attn);
            } else {
                const og = ds.out_gate_fallback.?;
                const attn_mhd = og.attn_mhd;
                const attn_gated = og.attn_gated;
                if (can_joined_prep) {
                    try qs_ops.ops.stridedSliceCopyBf16(
                        dev,
                        pcache.raw,
                        enc,
                        try viewAs(qkvi_buf_opt.?, &.{ 16 * 2, 256 }, .bfloat16),
                        try viewAs(q_gate, &.{ 16, 256 }, .bfloat16),
                        16,
                        2,
                        1,
                        1,
                        256,
                    );
                }
                try qs_ops.ops.copyStrided(dev, pcache.raw, enc, viewMhdFromBhsd(attn_sdpa, 1, @intCast(hq), @intCast(hd)), attn_mhd);
                enc.memoryBarrierBuffers();
                const attn_2d = try viewAs(attn_mhd, &.{ 1, q_tot }, .bfloat16);
                const gate_2d = try viewAs(q_gate, &.{ 1, q_tot }, .bfloat16);
                if (active_route == .oq4e and weights.sigtab_bf16 != null) {
                    _ = try turbonax_nax_bf16.sigtab_gates.encodeSigmoidGateMul(dev, pcache.raw, enc, .{
                        .x = attn_2d,
                        .gate = gate_2d,
                        .sigtab = weights.sigtab_bf16.?,
                        .y_out = attn_gated,
                        .group_size = 1,
                    });
                } else {
                    const sig_g = og.sig_g.?;
                    try qs_ops.ops.sigmoid(dev, pcache.raw, enc, gate_2d, sig_g, .mlx);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.elemwiseBf16(dev, pcache.raw, enc, attn_2d, sig_g, attn_gated, .mul);
                }
                enc.memoryBarrierBuffers();
                if (active_route == .oq4e and model_weights.isAffineQ8G64(f.o_proj) and q_tot >= 256 and @mod(q_tot, 256) == 0) {
                    _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
                        .x_in = attn_gated,
                        .w_q = f.o_proj.affine.w_q,
                        .scales = f.o_proj.affine.scales,
                        .biases = f.o_proj.affine.biases,
                        .y_out = br_out,
                    });
                } else {
                    var o_cache: linear_dispatch.ActCache = .{};
                    try linear_dispatch.encodeLinear(dev, pcache, enc, attn_gated, f.o_proj, br_out, &o_cache, lin_sc_attn);
                }
            }
            enc.memoryBarrierBuffers();
        }

        // 3. HC_mlp (fuses deferred attn write)
        try forward_dataflow.encodeHcReadFused(
            dev,
            pcache,
            enc,
            h_cur,
            mtp_w.hc_mlp,
            cfg.rms_norm_eps,
            mixed,
            inj_m,
            .{ .prev_out = br_out, .prev_inj = inj_a, .h_next = h_nxt },
            hc_sc,
        );
        std.mem.swap(qs.Tensor, &h_cur, &h_nxt);

        // 4. MTP MoE (`M=1`: fast `#54` HINT4L, fast 4-wave Q4-G64, or generic fallback)
        try forward_dataflow.encodeMoeM1Cursor(dev, pcache, enc, scratch, weights, &mtp_w.moe, cfg, active_route, mixed, br_out, lin_sc_h, host.moe_id_toks);
        enc.memoryBarrierBuffers();

        // 5. Final MTP Mixer (fuses deferred MLP write into `h_nxt` = next MTP head stream!)
        try forward_dataflow.encodeHcReadFused(
            dev,
            pcache,
            enc,
            h_cur,
            mtp_w.mixer,
            cfg.rms_norm_eps,
            mixed,
            null,
            .{ .prev_out = br_out, .prev_inj = inj_m, .h_next = h_nxt },
            hc_sc,
        );
        // Save next stream `[1, hc*h]` into `mtp_st.draft_stream` concurrently with the LM-head
        // (disjoint buffers, 0 added latency; preserves the #67 post-draft `draft_stream` contract
        // for both `n_draft == 1` commit callers and multi-step draft parity checks).
        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, try viewAs(h_nxt, &.{ 1, kh }, .bfloat16), mtp_st.draft_stream);

        // 6 & 7. Shared trunk LM head + greedy argmax -> writes drafted token directly to `draft_ids_gpu[d_idx + 1]`!
        if (use_hint8_q2_lm) {
            const q2 = weights.lm_head_q2.?;
            const lq2 = ds.lm_q2.?;
            const dst_id = try viewAs(try host.draft_ids_gpu.advanceBytes((di + 1) * 4), &.{1}, .int32);
            try forward_dataflow.encodeQ2LmHeadGreedyArgmax(
                dev,
                pcache,
                enc,
                mixed,
                weights.lm_head,
                q2,
                dst_id,
                host.nonfinite_flag,
                .{
                    .x_rot_f16 = lq2.x_rot_f16,
                    .out_v = lq2.out_v,
                    .out_i = lq2.out_i,
                    .out_max = lq2.out_max.?,
                    .out_sum = lq2.out_sum.?,
                    .top_lps = lq2.top_lps.?,
                    .part_val = host.part_val,
                    .part_idx = host.part_idx,
                },
            );
            enc.memoryBarrierBuffers();
        } else if (use_oq4e_q2_lm) {
            const q2 = weights.lm_head_q2.?;
            const lq2 = ds.lm_q2.?;
            const dst_id = try viewAs(try host.draft_ids_gpu.advanceBytes((di + 1) * 4), &.{1}, .int32);
            try forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
                dev,
                pcache,
                enc,
                mixed,
                weights.lm_head.affine,
                q2,
                dst_id,
                host.nonfinite_flag,
                .{
                    .x_rot_f16 = lq2.x_rot_f16,
                    .out_v = lq2.out_v,
                    .out_i = lq2.out_i,
                    .part_val = host.part_val,
                    .part_idx = host.part_idx,
                },
            );
            enc.memoryBarrierBuffers();
        } else {
            if (weights.lm_head == .hint8 or weights.lm_head == .hint_v2 or (active_route == .oq4e and model_weights.isAffineQ6G64(weights.lm_head))) {
                try forward_dataflow.guardSlowFallback(.lm_head_spec_no_q2, cfg, null, 1, active_route, "draft_full_lm_head");
            }
            var lm_cache: linear_dispatch.ActCache = .{};
            if (oq4e_q6_direct_f32) {
                try forward_dataflow.encodeOq4eLmHeadDecode(dev, pcache.raw, enc, mixed, weights.lm_head, logits_f32_row0);
            } else if (lm_direct_f32) {
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, weights.lm_head, logits_f32_row0, &lm_cache, lin_sc_h);
            } else {
                const logits_bf16 = ds.lm_logits_bf16.?;
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, weights.lm_head, logits_bf16, &lm_cache, lin_sc_h);
                enc.memoryBarrierBuffers();
                try qs_ops.ops.cast(dev, pcache.raw, enc, logits_bf16, logits_f32_row0);
            }
            enc.memoryBarrierBuffers();

            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(dev, pcache.raw, enc, .{
                .logits = logits_f32_row0,
                .part_val = host.part_val,
                .part_idx = host.part_idx,
                .out_ids = host.draft_ids_gpu,
                .nonfinite_flag = host.nonfinite_flag,
                .dst_offset = d_idx + 1,
                .suppress_mask = weights.suppressMaskGpuOpt(),
            });
            enc.memoryBarrierBuffers();
        }
        scratch.rewind(step_mark);
    }
}

/// Drafts `max_draft` (`1..MAX_DRAFT_TOKENS`) candidate tokens greedily in ONE CommandBuffer
/// using the MTP head + GPU argmax/finite check, strictly READ-ONLY on live slot state.
pub fn runMtpDraftStep(
    fc_ctx: fc_dispatch.FcContext,
    scratch: *qs.Arena,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    mtp_st: *spec_decode.MtpSlotState,
    logits_f32: qs.Tensor,
    last_token: u32,
    max_draft: u32,
    out_draft_tokens: []u32,
) MtpError!u32 {
    const ctx = fc_ctx.ctx;
    if (!mtp_st.has_last_stream) return 0;
    const n_draft: u32 = @min(max_draft, @min(spec_decode.MAX_DRAFT_TOKENS, @as(u32, @intCast(out_draft_tokens.len))));
    if (n_draft == 0) return 0;

    try scratch.reset();
    const host = try stageMtpDraftChainHost(scratch, cfg, mtp_st, last_token, n_draft, 1);

    const vocab: i32 = @intCast(cfg.vocab_size);
    const logits_row0 = try viewAs(logits_f32, &.{ 1, vocab }, .float32);

    var cb = try ctx.beginCommandBuffer(false);
    errdefer cb.release();
    var enc = try cb.beginComputeConcurrent();
    errdefer enc.end();
    var sc_cur = ScratchCursor.fromArena(scratch);
    try encodeMtpDraftChain(
        ctx.dev,
        fc_ctx.cache(),
        &enc,
        &sc_cur,
        host,
        weights,
        mtp_w,
        cfg,
        active_route,
        mtp_st,
        logits_row0,
        n_draft,
    );
    enc.end();
    _ = try cb.commitAndWait();

    if (host.nonfinite_flag.hostSlice(u32).?[0] != 0) return error.NonFiniteLogits;
    const ids_s = host.draft_ids_gpu.hostSlice(i32) orelse return error.InvalidShape;
    try gpu_token_ids.read(ids_s[1..][0..n_draft], cfg.vocab_size, out_draft_tokens);

    const live_len: u32 = mtp_st.head_seq_offset;
    const pos_base: u32 = if (mtp_st.head_pos_base >= 0) @intCast(mtp_st.head_pos_base) else 1;
    mtp_st.draft_pos0 = pos_base + live_len;
    mtp_st.draft_k0_valid = true;
    return n_draft;
}

/// Advances live MTP head state atomically inside the ONE single-owner `commitSpeculativeRound` CB.
/// Takes `mtp_st` by `*const` and returns the next `MtpCursorState`, which the caller MUST apply
/// via `mtp_st.applyCursorState(...)` ONLY after `commitAndWait()` succeeds (#67 item 3).
/// Works for ANY `accepted` (`0..MAX_DRAFT_TOKENS`):
///   - Position `base_pos`: reuses cached `(draft_k[0], draft_v[0], draft_kraw[0])` with 0 extra MTP forward!
///   - Positions `base_pos + 1 .. base_pos + accepted` (when `accepted >= 1`): runs `encodeMtpObservePairs`
///     (`project == .none`) on `(verify_h_stream[0..accepted], verified_tokens[1..accepted+1])`.
///   - Copies `verify_h_stream[accepted]` -> `mtp_st.last_stream` and records updated `last_pos`.
pub fn encodeMtpCommit(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *ScratchCursor,
    host: MtpHostScratch,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    mtp_st: *const spec_decode.MtpSlotState,
    accepted: u32,
    verified_tokens: []const u32, // length = accepted + 1
    verify_h_stream: qs.Tensor, // [>= accepted + 1, hc * h] bf16
    base_pos: u32,
) MtpError!spec_decode.MtpCursorState {
    var cur = mtp_st.cursorState();
    const kh: i32 = @intCast(@max(cfg.hc_count, 1) * cfg.hidden_size);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const pos_base: u32 = if (cur.head_pos_base >= 0) @intCast(cur.head_pos_base) else 1;

    // Stage verified_tokens and HC constants into non-overlaid `host` buffers up front.
    {
        const td = host.tok_ids.hostSlice(i32) orelse return error.InvalidShape;
        const v_u: u32 = cfg.vocab_size;
        for (verified_tokens, 0..) |raw_tok, i| td[i] = @intCast(raw_tok % v_u);
    }
    if (host.ones_lr) |ol| @memset(ol.hostSlice(u16).?, qs.f32ToBf16(1.0));
    if (host.two_s) |ts| ts.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);
    var qsa_offs_cursor: usize = 0;
    const commit_mark = scratch.save();

    // 1. Commit position `base_pos` (`verified_tokens[0]`): reuse draft step 0's cached K/V/kraw if valid!
    if (cur.draft_k0_valid and cur.draft_pos0 == base_pos) {
        var k0 = mtp_st.draft_k;
        k0.shape[2] = 1;
        var v0 = mtp_st.draft_v;
        v0.shape[2] = 1;
        const kr0 = try viewAs(mtp_st.draft_kraw, &.{ 1, @intCast(qsa_hd) }, .bfloat16);
        try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, k0, v0, mtp_st.k_cache, mtp_st.v_cache, cur.head_seq_offset);
        const nb_before = cur.qsa_nb_cached;
        try encodeQsaAppendRawKeys(
            dev,
            pcache,
            enc,
            scratch,
            mtp_w.self_attn.idx_k_norm,
            kr0,
            mtp_st.qsa_k_pool,
            mtp_st.qsa_k_raw_tail,
            &cur.qsa_nb_cached,
            &cur.qsa_tail_len,
            1,
            pos_base,
            cfg,
            try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{1}, .int32),
        );
        qsa_offs_cursor += @intCast(cur.qsa_nb_cached - nb_before);
        cur.head_seq_offset += 1;
    } else {
        const t0_view = try viewAs(host.tok_ids, &.{1}, .int32);
        const nb_before = cur.qsa_nb_cached;
        try encodeMtpObservePairs(
            dev,
            pcache,
            enc,
            scratch,
            weights,
            mtp_w,
            cfg,
            mtp_st,
            &cur,
            mtp_st.last_stream,
            t0_view,
            base_pos,
            try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{1}, .int32),
            host.ones_lr,
            host.two_s,
            null,
        );
        qsa_offs_cursor += @intCast(cur.qsa_nb_cached - nb_before);
    }
    // Synchronize Step 1's reads of `mtp_st.last_stream` and writes to `mtp_st.qsa_k_raw_tail` /
    // `mtp_st.qsa_k_pool` before Step 2 (`accepted >= 1`) or Step 3 (`last_stream` overwrite).
    enc.memoryBarrierBuffers();
    scratch.rewind(commit_mark);

    // 2. Commit positions `base_pos + 1 .. base_pos + accepted` (when `accepted >= 1`).
    if (accepted >= 1) {
        const h_acc = try viewAs(verify_h_stream, &.{ @intCast(accepted), kh }, .bfloat16);
        const t_acc = try viewAs(try host.tok_ids.advanceBytes(4), &.{@intCast(accepted)}, .int32);
        const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
        const max_new_b: u32 = (cur.qsa_tail_len + accepted) / ratio;
        try encodeMtpObservePairs(
            dev,
            pcache,
            enc,
            scratch,
            weights,
            mtp_w,
            cfg,
            mtp_st,
            &cur,
            h_acc,
            t_acc,
            base_pos + 1,
            try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{@intCast(@max(max_new_b, 1))}, .int32),
            host.ones_lr,
            host.two_s,
            null,
        );
        enc.memoryBarrierBuffers();
    }

    // 3. Save `verify_h_stream[accepted]` as the new `mtp_st.last_stream` at `base_pos + accepted`.
    const last_off_b: usize = @as(usize, accepted) * @as(usize, @intCast(kh)) * 2;
    const last_row = try viewAs(try verify_h_stream.advanceBytes(last_off_b), &.{ 1, kh }, .bfloat16);
    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, last_row, mtp_st.last_stream);
    enc.memoryBarrierBuffers();
    cur.last_pos = base_pos + accepted;
    cur.has_last_stream = true;
    cur.draft_k0_valid = false;
    return cur;
}

/// Single-owner eligibility check for sparse oQ4e lazy MTP pre-draft (`D_N`).
/// Refuses cleanly (returning `false`) whenever sparse QSA is not active or the tree loader
/// limit (`n_htail + active_len + d_next <= MAX_TREE_NK_LEN == 16`) would be exceeded.
pub fn canUseSparseLazyMtpPreDraft(
    cfg: config.Config,
    active_route: route.ActiveRoute,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_st: *const spec_decode.MtpSlotState,
    active_len: u32,
    d_next: u32,
) bool {
    if (active_route != .oq4e) return false;
    const mtp_w = weights.mtp orelse return false;
    if (!canUseSparseMtpDraftConfig(cfg, active_route)) return false;
    const hq = cfg.num_attention_heads;
    const hkv = cfg.num_key_value_heads;
    const hd = cfg.head_dim;
    const rotary_dim = cfg.rotaryDims();
    const h_u32 = cfg.hidden_size;
    const f = mtp_w.self_attn;
    const can_oq4e_fused_attn = f.joined_qkvi == null and
        hq == turbonax_qsa.oq4e_attn_decode.HQ and
        hkv == turbonax_qsa.oq4e_attn_decode.KH and
        hd == turbonax_qsa.oq4e_attn_decode.HEAD_DIM and
        rotary_dim == turbonax_qsa.oq4e_attn_decode.ROTARY_DIM and
        h_u32 >= 256 and (h_u32 % 256) == 0 and
        f.q_norm_f32 != null and f.k_norm_f32 != null and
        weights.attn_rope_inv_freq_f32 != null and
        model_weights.isAffineQ8G64(f.q_proj) and
        model_weights.isAffineQ8G64(f.k_proj) and
        model_weights.isAffineQ8G64(f.v_proj) and
        model_weights.isAffineQ8G64(f.idx_qk) and
        model_weights.isAffineQ8G64(f.o_proj);
    if (!can_oq4e_fused_attn) return false;
    if (active_len < 2 or active_len > spec_decode.MAX_VERIFY_TOKENS) return false;
    if (d_next < 1 or d_next > spec_decode.MAX_DRAFT_TOKENS) return false;
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    const p0: u32 = mtp_st.head_seq_offset;
    const block_topk: u32 = @max(cfg.qsa.budget / ratio, 1);
    if (p0 < cfg.qsa.budget + ratio or mtp_st.qsa_nb_cached < block_topk) return false;
    const n_htail: u32 = p0 % ratio;
    if (mtp_st.qsa_tail_len != n_htail) return false;
    if (n_htail + active_len + d_next > turbonax_qsa.decode.MAX_TREE_NK_LEN) return false;
    if (active_len + d_next > spec_decode.MAX_LAZY_NK_LEN) return false;
    return true;
}

/// Strictly read-only MTP observe pass into disjoint `lazy_bank.{nk,nv,kraw}[0..active_len)`.
/// Row `0` copies `row0_{k,v,kraw}` (already computed during the prior draft step 0, 0-ULP identical
/// to `encodeMtpCommit`); rows `1..active_len-1` run row-exact MTP observe (`encodeMtpLinearRowExact`)
/// on `(verify_h_stream[0..active_len-1], draft_ids_in[1..active_len])` at `abs_pos = pos_base + p0 + 1`.
/// Live `mtp_st` is NEVER written, so discarding the lazy draft requires zero rollback.
pub fn encodeMtpObserveToLazyBufs(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *ScratchCursor,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    row0_k: qs.Tensor, // [1, hkv, 1, hd] bf16
    row0_v: qs.Tensor, // [1, hkv, 1, hd] bf16
    row0_kraw: qs.Tensor, // [1, qsa_hd] bf16
    verify_h_stream: qs.Tensor, // [>= active_len, hc * h] bf16
    draft_ids_in: qs.Tensor, // [>= active_len] i32 (GPU-resident)
    abs_pos_row1: u32,
    active_len: u32,
    lazy_bank: *const spec_decode.MtpLazyBank,
) MtpError!void {
    if (active_len < 2 or active_len > spec_decode.MAX_VERIFY_TOKENS) return error.InvalidShape;
    const d_cur: u32 = active_len - 1;
    const s_i32: i32 = @intCast(d_cur);
    const hc: i32 = @intCast(@max(cfg.hc_count, 1));
    const h: i32 = @intCast(cfg.hidden_size);
    const kh: i32 = hc * h;
    const hkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;
    const kv_tot: i32 = @intCast(hkv * hd);
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const rotary_dim: u32 = cfg.rotaryDims();

    // 1. Copy row 0 (`base_pos`) from prior draft step 0 into `lazy_bank.{nk,nv,kraw}[0]`.
    try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, row0_k, row0_v, lazy_bank.nk, lazy_bank.nv, 0);
    try qs_ops.ops.copyStrided(
        dev,
        pcache.raw,
        enc,
        try viewAs(row0_kraw, &.{ 1, @intCast(qsa_hd) }, .bfloat16),
        try viewAs(lazy_bank.kraw, &.{ 1, @intCast(qsa_hd) }, .bfloat16),
    );

    // 2. Run row-exact observe for rows `1..active_len-1` (`d_cur` rows) into `lazy_bank.{nk,nv,kraw}[1..active_len)`.
    const use_idx_k_direct = if (mtp_w.idx_k) |ik| blk_ik: {
        const rows: u32 = switch (ik) {
            .bf16 => |w| @intCast(w.shape[0]),
            inline .hint8, .hint_v2 => |hint| @intCast(hint.w_q.shape[0]),
            .q4_g64 => |q4| @intCast(q4.w_q.shape[0]),
            .affine => |af| @intCast(af.w_q.shape[0]),
        };
        break :blk_ik rows == qsa_hd;
    } else false;

    const obs = try allocObservePairScratch(
        scratch,
        cfg,
        weights.active_route == .oq4e,
        d_cur,
        mtp_w.fc_hid_flat,
        use_idx_k_direct,
        null,
        null,
        weights.sigtab_bf16,
        0,
        0,
    );

    const h_rows = try viewAs(verify_h_stream, &.{ s_i32, kh }, .bfloat16);
    const t_rows = try viewAs(try draft_ids_in.advanceBytes(4), &.{s_i32}, .int32);
    try encodeMtpInputMix(dev, pcache, enc, obs.input_mix, weights, mtp_w, cfg, h_rows, t_rows, obs.h_cur);
    try forward_dataflow.encodeHcReadFused(dev, pcache, enc, obs.h_cur, mtp_w.hc_attn, cfg.rms_norm_eps, obs.mixed, null, null, obs.hc_sc);

    var ac: linear_dispatch.ActCache = .{};
    try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, obs.mixed, mtp_w.self_attn.k_proj, try viewAs(obs.k_raw, &.{ s_i32, kv_tot }, .bfloat16), &ac, obs.lin_sc_h);
    try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, obs.mixed, mtp_w.self_attn.v_proj, try viewAs(obs.v_raw, &.{ s_i32, kv_tot }, .bfloat16), &ac, obs.lin_sc_h);
    if (use_idx_k_direct) {
        try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, obs.mixed, mtp_w.idx_k.?, obs.qsa_k, &ac, obs.lin_sc_h);
    } else {
        try encodeMtpLinearRowExact(dev, pcache, enc, weights.active_route, obs.mixed, mtp_w.self_attn.idx_qk, obs.qsa_qk_opt.?, &ac, obs.lin_sc_h);
    }
    enc.memoryBarrierBuffers();

    try qs_ops.ops.rmsNorm(dev, pcache.raw, enc, try viewAs(obs.k_raw, &.{ s_i32 * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), mtp_w.self_attn.k_norm, try viewAs(obs.k_norm, &.{ s_i32 * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
    if (!use_idx_k_direct) {
        try qs_ops.ops.stridedSliceCopyBf16(dev, pcache.raw, enc, obs.qsa_qk_opt.?, obs.qsa_k, d_cur, qsa_nh + 1, qsa_nh, 1, qsa_hd);
    }
    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, viewBhsdFromMhd(obs.v_raw, s_i32, @intCast(hkv), @intCast(hd)), obs.v_bhsd);
    enc.memoryBarrierBuffers();

    try qs_ops.ops.rope(dev, pcache.raw, enc, viewBhsdFromMhd(obs.k_norm, s_i32, @intCast(hkv), @intCast(hd)), obs.k_rot, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(abs_pos_row1), .mlx);
    enc.memoryBarrierBuffers();

    try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, obs.k_rot, obs.v_bhsd, lazy_bank.nk, lazy_bank.nv, 1);
    const kraw_dst = try viewAs(try lazy_bank.kraw.advanceBytes(@as(usize, qsa_hd) * 2), &.{ s_i32, @intCast(qsa_hd) }, .bfloat16);
    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, obs.qsa_k, kraw_dst);
    enc.memoryBarrierBuffers();
}

/// Encodes the full sparse oQ4e lazy MTP pre-draft chain (`qwen4_mtp_lazy_verdict` +
/// `encodeMtpObserveToLazyBufs` + `bonus_row` stream gather + `d_next` sparse draft steps)
/// into ONE open `qs.Encoder` over immutable `mtp_st[0..p0)` + disjoint `lazy_bank`.
/// Zero host reads, zero live-state mutation, zero rollback needed on discard.
pub fn encodeMtpLazyPreDraftSparse(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *ScratchCursor,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    mtp_st: *const spec_decode.MtpSlotState,
    lazy_bank: *const spec_decode.MtpLazyBank,
    row0_k: qs.Tensor,
    row0_v: qs.Tensor,
    row0_kraw: qs.Tensor,
    verify_h_stream: qs.Tensor,
    draft_ids_in: qs.Tensor,
    verify_argmax: qs.Tensor,
    verify_nonfinite: qs.Tensor,
    n_eos: u32,
    active_len: u32,
    d_next: u32,
    logits_f32_row0: qs.Tensor, // [1, vocab] f32
) MtpError!void {
    if (!canUseSparseLazyMtpPreDraft(cfg, active_route, weights, mtp_st, active_len, d_next)) {
        return error.InvalidShape;
    }
    const hc: i32 = @intCast(@max(cfg.hc_count, 1));
    const h: i32 = @intCast(cfg.hidden_size);
    const h_u32: u32 = cfg.hidden_size;
    const kh: i32 = hc * h;
    const hd: u32 = cfg.head_dim;
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const ratio: u32 = @max(cfg.qsa.compress_ratio, 1);
    const rotary_dim: u32 = cfg.rotaryDims();
    const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const f = mtp_w.self_attn;
    const p0: u32 = mtp_st.head_seq_offset;
    const pos_base: u32 = if (mtp_st.head_pos_base >= 0) @intCast(mtp_st.head_pos_base) else 1;
    const nb_hist: u32 = mtp_st.qsa_nb_cached;
    const n_htail: u32 = mtp_st.qsa_tail_len;
    const nk_len: u32 = active_len + d_next;
    const n_extra_max: u32 = (n_htail + nk_len) / ratio;
    const nb_tot: u32 = nb_hist + n_extra_max;
    const block_topk: u32 = @max(cfg.qsa.budget / ratio, 1);

    // Explicit fail-closed check against turbonax tree loader's hard 16-token limit before encoding.
    const tree_plan = try turbonax_qsa.QsaDecodeTreeSplitPlan.init(
        p0,
        1,
        nk_len,
        nb_tot,
        true,
        @min(block_topk, nb_tot),
        ratio,
    );

    // 1. GPU greedy verdict + device-resident control tables (`ancb`, `gids`, `vflags`, `bonus_row`, `abs_pos0`).
    _ = try qwen4_model.dispatch.encodeMtpLazyVerdict(dev, pcache.raw, enc, .{
        .verify_argmax = verify_argmax,
        .draft_ids_in = draft_ids_in,
        .verify_nonfinite = verify_nonfinite,
        .eos_ids = lazy_bank.eos_ids,
        .out_next_draft_ids = lazy_bank.draft_ids,
        .out_ctrl = lazy_bank.ctrl,
        .out_ancb = lazy_bank.ancb,
        .out_gids = lazy_bank.gids,
        .out_vflags = lazy_bank.vflags,
        .active_len = active_len,
        .d_next = d_next,
        .p0 = p0,
        .pos_base = pos_base,
        .n_htail = n_htail,
        .n_extra_max = n_extra_max,
        .n_eos = n_eos,
        .vocab_size = cfg.vocab_size,
    });

    // 2. Concurrent with verdict: observe Round N rows `[0..active_len)` into `lazy_bank.{nk,nv,kraw}`!
    //    (Zero data dependency on verdict outputs; rewind scratch afterwards before draft chain.)
    const obs_mark = scratch.save();
    try encodeMtpObserveToLazyBufs(
        dev,
        pcache,
        enc,
        scratch,
        weights,
        mtp_w,
        cfg,
        row0_k,
        row0_v,
        row0_kraw,
        verify_h_stream,
        draft_ids_in,
        pos_base + p0 + 1,
        active_len,
        lazy_bank,
    );
    scratch.rewind(obs_mark);

    // 3. Gather `verify_h_stream[bonus_row]` -> `lazy_bank.last_stream` using device `ctrl[0]`.
    const bonus_row_t = try viewAs(lazy_bank.ctrl, &.{1}, .int32);
    const vh_rows = try viewAs(verify_h_stream, &.{ @intCast(active_len), kh }, .bfloat16);
    try qs_ops.ops.embedTake(dev, pcache.raw, enc, vh_rows, bonus_row_t, lazy_bank.last_stream);
    enc.memoryBarrierBuffers();

    const pos_dev = try viewAs(try lazy_bank.ctrl.advanceBytes(64 * 4), &.{1}, .int32);
    const use_oq4e_q2_lm = (model_weights.isAffineQ6G64(weights.lm_head) and weights.lm_head_q2 != null);
    const oq4e_q6_direct_f32 = model_weights.isAffineQ6G64(weights.lm_head) and
        h_u32 >= 256 and @mod(h_u32, 256) == 0;

    // 4. Draft `d_next` steps strictly read-only on `mtp_st[0..p0)` + `lazy_bank.{nk,nv,kraw}[0..nk_len)`.
    const step_mark = scratch.save();
    for (0..d_next) |di| {
        const d_idx: u32 = @intCast(di);
        const stream_in = if (d_idx == 0) lazy_bank.last_stream else lazy_bank.draft_stream;
        const tok_id_t = try viewAs(try lazy_bank.draft_ids.advanceBytes(di * 4), &.{1}, .int32);

        const ds = try allocDraftStepScratch(scratch, .{
            .cfg = cfg,
            .is_oq4e = true,
            .fc_hid_flat = mtp_w.fc_hid_flat,
            .can_oq4e_fused_attn = true,
            .oq4e_dense_is_plan1 = true,
            .can_joined_prep = false,
            .use_sparse = true,
            .nb_tot = nb_tot,
            .sparse_n_splits = tree_plan.n_splits,
            .o_proj_hint8 = false,
            .use_sigtab_gate = (weights.sigtab_bf16 != null),
            .use_q2_lm_head = use_oq4e_q2_lm,
            .q2_need_lse = false,
            .q2_k_dim = if (use_oq4e_q2_lm) weights.lm_head_q2.?.k_dim else cfg.hidden_size,
            .q2_vocab = if (use_oq4e_q2_lm) weights.lm_head_q2.?.vocab else cfg.vocab_size,
            .lm_direct_f32 = oq4e_q6_direct_f32,
        }, null, null, weights.sigtab_bf16);

        var h_cur = ds.h_cur;
        var h_nxt = ds.h_nxt;
        const mixed = ds.mixed;
        const br_out = ds.br_out;
        const inj_a = ds.inj_a;
        const inj_m = ds.inj_m;
        const hc_sc = ds.hc_sc;
        const lin_sc_h = ds.lin_sc_h;
        const of = ds.oq4e_fused.?;
        const sp = ds.sparse_attn.?;

        try encodeMtpInputMix(dev, pcache, enc, ds.input_mix, weights, mtp_w, cfg, stream_in, tok_id_t, h_cur);
        try forward_dataflow.encodeHcReadFused(dev, pcache, enc, h_cur, mtp_w.hc_attn, cfg.rms_norm_eps, mixed, inj_a, null, hc_sc);

        _ = try fc_dispatch.encodeGroup4Q8G64(dev, pcache, enc, .{
            .x_in = mixed,
            .m0 = .{ .w_q = f.q_proj.affine.w_q, .scales = f.q_proj.affine.scales, .biases = f.q_proj.affine.biases },
            .m1 = .{ .w_q = f.k_proj.affine.w_q, .scales = f.k_proj.affine.scales, .biases = f.k_proj.affine.biases },
            .m2 = .{ .w_q = f.v_proj.affine.w_q, .scales = f.v_proj.affine.scales, .biases = f.v_proj.affine.biases },
            .m3 = .{ .w_q = f.idx_qk.affine.w_q, .scales = f.idx_qk.affine.scales, .biases = f.idx_qk.affine.biases },
            .y0 = of.q_full,
            .y1 = of.k_raw_2d,
            .y2 = of.v_raw_2d,
            .y3 = of.qsa_qk,
        });
        enc.memoryBarrierBuffers();

        // Fused device-position Q/K prep + KV append into `lazy_bank.{nk,nv}[active_len + d_idx]`
        // concurrently with QSA raw-K copy and fused QSA Q RMSNorm+RoPE (disjoint outputs!).
        _ = try qwen4_model.dispatch.encodeMtpOq4ePrepQkDyn(dev, pcache.raw, enc, .{
            .q_proj = of.q_full,
            .k_proj = of.k_raw_2d,
            .v_proj = of.v_raw_2d,
            .q_scale = f.q_norm_f32.?,
            .k_scale = f.k_norm_f32.?,
            .inv_freq = weights.attn_rope_inv_freq_f32.?,
            .pos_dev = pos_dev,
            .queries = ds.q_rot,
            .kv_k_cache = lazy_bank.nk,
            .kv_v_cache = lazy_bank.nv,
            .gate_sig = of.gate_sig,
            .rope_pos_delta = d_idx,
            .kv_write_pos = active_len + d_idx,
            .eps = cfg.rms_norm_eps,
        });
        const kraw_src = try viewAs(try of.qsa_qk.advanceBytes(@as(usize, qsa_nh * qsa_hd) * 2), &.{ 1, @intCast(qsa_hd) }, .bfloat16);
        const kraw_dst = try viewAs(try lazy_bank.kraw.advanceBytes(@as(usize, active_len + d_idx) * @as(usize, qsa_hd) * 2), &.{ 1, @intCast(qsa_hd) }, .bfloat16);
        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, kraw_src, kraw_dst);
        _ = try qwen4_model.dispatch.encodeQsaQNormRopeDev(dev, pcache.raw, enc, .{
            .q_in = try viewAs(of.qsa_qk, &.{ @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16),
            .norm_w = f.idx_q_norm,
            .pos_dev = pos_dev,
            .q_out = ds.qsa_q_rot,
            .n_heads = qsa_nh,
            .pos_delta = d_idx,
            .rope_dims = @min(rotary_dim, qsa_hd),
            .eps = cfg.rms_norm_eps,
            .rope_theta = cfg.rope_theta,
        });
        enc.memoryBarrierBuffers();

        if (n_extra_max == 0) {
            _ = try turbonax_qsa.encodeScoreDecode(dev, pcache.raw, enc, .{
                .q = ds.qsa_q_rot,
                .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                .out = sp.scores_f32,
            });
        } else {
            const gids_step = try viewAs(try lazy_bank.gids.advanceBytes(di * 64 * 4), &.{@intCast(n_extra_max * ratio)}, .int32);
            const vflags_step = try viewAs(try lazy_bank.vflags.advanceBytes(di * 64 * 4), &.{@intCast(n_extra_max)}, .int32);
            _ = try turbonax_qsa.encodeScoreDecodeExtra(dev, pcache.raw, enc, .{
                .q = ds.qsa_q_rot,
                .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                .tail = try viewAs(mtp_st.qsa_k_raw_tail, &.{ 1, @intCast(@max(n_htail, 1)), 128 }, .bfloat16),
                .kraw = try viewAs(lazy_bank.kraw, &.{ 1, @intCast(nk_len), 128 }, .bfloat16),
                .knorm = f.idx_k_norm,
                .gids = gids_step,
                .vflags = vflags_step,
                .out = sp.scores_f32,
                .nb_hist = nb_hist,
                .n_extra = n_extra_max,
                .ratio = ratio,
                .n_htail = n_htail,
                .rope_dims = 64,
                .abs_blk0 = @intCast(pos_base + nb_hist * ratio),
                .rope_theta = cfg.rope_theta,
                .eps = cfg.rms_norm_eps,
            });
        }
        enc.memoryBarrierBuffers();

        // Upper-bound causal `q_offset`: any incomplete trailing extra block already has `-INFINITY`
        // from `vflags == 0`, so valid blocks in `[0..nb_hist + n_extra_actual)` are never masked and
        // invalid trailing blocks never enter the top-512 (since `nb_hist >= 512` and valid scores >= 0).
        _ = try fc_dispatch.encodeQsaSelectAuto(dev, pcache, enc, .{
            .scores = sp.scores_f32,
            .ids = sp.ids_1,
            .local_ids = sp.split_local_m,
            .q_offset = @intCast(p0 + active_len + d_idx),
            .ratio = ratio,
            .policy = .f32_t512_k512_d11,
        });
        enc.memoryBarrierBuffers();

        const ancb_step = try viewAs(try lazy_bank.ancb.advanceBytes(di * 4), &.{1}, .uint32);
        _ = try turbonax_qsa.encodeDecodePartsTree(dev, pcache.raw, enc, .{
            .q = ds.q_rot,
            .k = mtp_st.k_cache,
            .v = mtp_st.v_cache,
            .nk = lazy_bank.nk,
            .nv = lazy_bank.nv,
            .blocks = sp.ids_1,
            .ancb = ancb_step,
            .pacc = sp.pacc,
            .pml = sp.pml,
            .scale = sdpa_scale,
            .plan = tree_plan,
        });
        enc.memoryBarrierBuffers();
        _ = try fc_dispatch.encodeQsaDecodeMergeGate(dev, pcache, enc, .{
            .pacc = sp.pacc,
            .pml = sp.pml,
            .gate_in = of.gate_sig,
            .out = of.attn_gated,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        enc.memoryBarrierBuffers();

        _ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, .{
            .x_in = of.attn_gated,
            .w_q = f.o_proj.affine.w_q,
            .scales = f.o_proj.affine.scales,
            .biases = f.o_proj.affine.biases,
            .y_out = br_out,
        });
        enc.memoryBarrierBuffers();

        try forward_dataflow.encodeHcReadFused(
            dev,
            pcache,
            enc,
            h_cur,
            mtp_w.hc_mlp,
            cfg.rms_norm_eps,
            mixed,
            inj_m,
            .{ .prev_out = br_out, .prev_inj = inj_a, .h_next = h_nxt },
            hc_sc,
        );
        std.mem.swap(qs.Tensor, &h_cur, &h_nxt);

        try forward_dataflow.encodeMoeM1Cursor(dev, pcache, enc, scratch, weights, &mtp_w.moe, cfg, active_route, mixed, br_out, lin_sc_h, lazy_bank.moe_id_toks);
        enc.memoryBarrierBuffers();

        try forward_dataflow.encodeHcReadFused(
            dev,
            pcache,
            enc,
            h_cur,
            mtp_w.mixer,
            cfg.rms_norm_eps,
            mixed,
            null,
            .{ .prev_out = br_out, .prev_inj = inj_m, .h_next = h_nxt },
            hc_sc,
        );
        try qs_ops.ops.copyStrided(dev, pcache.raw, enc, try viewAs(h_nxt, &.{ 1, kh }, .bfloat16), lazy_bank.draft_stream);

        if (use_oq4e_q2_lm) {
            const q2 = weights.lm_head_q2.?;
            const lq2 = ds.lm_q2.?;
            const dst_id = try viewAs(try lazy_bank.draft_ids.advanceBytes((di + 1) * 4), &.{1}, .int32);
            try forward_dataflow.encodeOq4eQ2LmHeadGreedyArgmax(
                dev,
                pcache,
                enc,
                mixed,
                weights.lm_head.affine,
                q2,
                dst_id,
                lazy_bank.draft_nonfinite,
                .{
                    .x_rot_f16 = lq2.x_rot_f16,
                    .out_v = lq2.out_v,
                    .out_i = lq2.out_i,
                    .part_val = lazy_bank.part_val,
                    .part_idx = lazy_bank.part_idx,
                },
            );
            enc.memoryBarrierBuffers();
        } else {
            var lm_cache: linear_dispatch.ActCache = .{};
            if (oq4e_q6_direct_f32) {
                try forward_dataflow.encodeOq4eLmHeadDecode(dev, pcache.raw, enc, mixed, weights.lm_head, logits_f32_row0);
            } else {
                const logits_bf16 = ds.lm_logits_bf16.?;
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, weights.lm_head, logits_bf16, &lm_cache, lin_sc_h);
                enc.memoryBarrierBuffers();
                try qs_ops.ops.cast(dev, pcache.raw, enc, logits_bf16, logits_f32_row0);
            }
            enc.memoryBarrierBuffers();

            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(dev, pcache.raw, enc, .{
                .logits = logits_f32_row0,
                .part_val = lazy_bank.part_val,
                .part_idx = lazy_bank.part_idx,
                .out_ids = lazy_bank.draft_ids,
                .nonfinite_flag = lazy_bank.draft_nonfinite,
                .dst_offset = d_idx + 1,
                .suppress_mask = weights.suppressMaskGpuOpt(),
            });
            enc.memoryBarrierBuffers();
        }
        scratch.rewind(step_mark);
    }
}

/// Fast MTP head commit on lazy-predraft keep (`C_N`): copies the already-computed
/// `lazy_bank.{nk,nv,kraw}[0..k_commit)` into live `mtp_st.{k_cache,v_cache,qsa_k_pool,qsa_k_raw_tail}`
/// and `lazy_bank.last_stream` into `mtp_st.last_stream`, skipping `encodeMtpObservePairs` completely.
pub fn encodeMtpCommitFromLazy(
    dev: qs.Device,
    pcache: fc_dispatch.FcCache,
    enc: *qs.Encoder,
    scratch: *ScratchCursor,
    offs_host: ?qs.Tensor,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    mtp_st: *const spec_decode.MtpSlotState,
    lazy_bank: *const spec_decode.MtpLazyBank,
    accepted: u32,
    base_pos: u32,
) MtpError!spec_decode.MtpCursorState {
    var cur = mtp_st.cursorState();
    const k_commit: u32 = accepted + 1;
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const pos_base: u32 = if (cur.head_pos_base >= 0) @intCast(cur.head_pos_base) else 1;
    const expect_pos: i64 = @as(i64, pos_base) + @as(i64, cur.head_seq_offset);
    if (@as(i64, base_pos) != expect_pos) return error.MtpPositionGap;

    var k_src = lazy_bank.nk;
    k_src.shape[2] = @intCast(k_commit);
    var v_src = lazy_bank.nv;
    v_src.shape[2] = @intCast(k_commit);
    const kraw_src = try viewAs(lazy_bank.kraw, &.{ @intCast(k_commit), @intCast(qsa_hd) }, .bfloat16);

    // Disjoint destinations (`{k_cache,v_cache}`, `{qsa_k_pool,qsa_k_raw_tail}`, `last_stream`) -> run concurrently!
    try qs_ops.ops.kvAppendPairBf16(dev, pcache.raw, enc, k_src, v_src, mtp_st.k_cache, mtp_st.v_cache, cur.head_seq_offset);
    try qs_ops.ops.copyStrided(dev, pcache.raw, enc, lazy_bank.last_stream, mtp_st.last_stream);
    try encodeQsaAppendRawKeys(
        dev,
        pcache,
        enc,
        scratch,
        mtp_w.self_attn.idx_k_norm,
        kraw_src,
        mtp_st.qsa_k_pool,
        mtp_st.qsa_k_raw_tail,
        &cur.qsa_nb_cached,
        &cur.qsa_tail_len,
        k_commit,
        pos_base,
        cfg,
        offs_host,
    );
    enc.memoryBarrierBuffers();

    cur.head_seq_offset += k_commit;
    cur.last_pos = base_pos + accepted;
    cur.has_last_stream = true;
    cur.draft_k0_valid = false;
    return cur;
}

test "drafter_mtp: encodeObserveTrunk and encodeMtpCommit never mutate MtpSlotState before commit (#67 item 3)" {
    const testing = std.testing;
    const dummy_buf: ?*anyopaque = @ptrFromInt(0x10000);
    const dummy_t = try qs.Tensor.initContiguous(dummy_buf, 0, null, &.{ 1, 128 }, .bfloat16);
    var mtp_st: spec_decode.MtpSlotState = .{
        .k_cache = dummy_t,
        .v_cache = dummy_t,
        .qsa_k_pool = dummy_t,
        .qsa_k_raw_tail = dummy_t,
        .qsa_nb_cached = 17,
        .qsa_tail_len = 3,
        .head_pos_base = 1,
        .head_seq_offset = 71,
        .last_stream = dummy_t,
        .last_pos = 72,
        .has_last_stream = true,
        .draft_k = dummy_t,
        .draft_v = dummy_t,
        .draft_kraw = dummy_t,
        .draft_stream = dummy_t,
        .draft_pos0 = 73,
        .draft_k0_valid = true,
    };
    const before = mtp_st.cursorState();

    // Compile-time immutability proof: both encode entry points accept `*const MtpSlotState`
    // (calling them below with `const mtp_st: spec_decode.MtpSlotState` would fail to compile
    // if either signature accepted a mutable `*MtpSlotState`), and return `MtpError!MtpCursorState`.
    try testing.expectEqual(MtpError!spec_decode.MtpCursorState, @typeInfo(@TypeOf(encodeObserveTrunk)).@"fn".return_type.?);
    try testing.expectEqual(MtpError!spec_decode.MtpCursorState, @typeInfo(@TypeOf(encodeMtpCommit)).@"fn".return_type.?);

    // Runtime failure proof: failing mid-encode (pos_offset==0 with zero-capacity scratch) leaves `mtp_st` untouched.
    var tok_mem: [4]i32 = @splat(0);
    var off_mem: [4]i32 = @splat(0);
    const tok_t = try qs.Tensor.initContiguous(dummy_buf, 0, @ptrCast(&tok_mem), &.{4}, .int32);
    const off_t = try qs.Tensor.initContiguous(dummy_buf, 0, @ptrCast(&off_mem), &.{4}, .int32);
    const empty_arena: qs.Arena = .{
        .buf = .{
            .vt = undefined,
            .raw = dummy_buf.?,
            .ptr = null,
            .len = 0,
            .domain = .unified_shared,
        },
        .core = null,
        .offset = 0,
        .high_water = 0,
    };
    var sc_cur = ScratchCursor.fromArena(&empty_arena);
    const host: MtpHostScratch = .{ .tok_ids = tok_t, .qsa_offs = off_t };
    const cfg: config.Config = .{
        .vocab_size = 1024,
        .hidden_size = 256,
        .num_hidden_layers = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .hc_count = 4,
        .hc_lowrank = 64,
    };
    const weights: model_weights.LoadedQwen4Weights = undefined;
    const mtp_w: model_weights.MtpTensorBlock = undefined;
    var pcache: qs.PipelineCache = undefined;
    var enc: qs.Encoder = undefined;
    const dev: qs.Device = undefined;
    const h_stream = try qs.Tensor.initContiguous(dummy_buf, 0, null, &.{ 4, 1024 }, .bfloat16);
    const toks = [_]u32{ 1, 2, 3, 4 };
    const mtp_st_ro: *const spec_decode.MtpSlotState = &mtp_st;
    try testing.expectError(
        error.ArenaOutOfMemory,
        encodeObserveTrunk(dev, fc_dispatch.FcCache.runtimeOnly(&pcache), &enc, &sc_cur, host, &weights, &mtp_w, cfg, .hint8, mtp_st_ro, h_stream, &toks, 0, null),
    );
    try testing.expectEqual(before, mtp_st.cursorState());

    // Position gap error in `encodeMtpCommit` (when draft_k0_valid doesn't match base_pos) also leaves `mtp_st` untouched.
    try testing.expectError(
        error.MtpPositionGap,
        encodeMtpCommit(dev, fc_dispatch.FcCache.runtimeOnly(&pcache), &enc, &sc_cur, host, &weights, &mtp_w, cfg, mtp_st_ro, 0, toks[0..1], h_stream, 99),
    );
    try testing.expectEqual(before, mtp_st.cursorState());

    // Explicit post-commit application updates every cursor field atomically.
    const next: spec_decode.MtpCursorState = .{
        .qsa_nb_cached = 18,
        .qsa_tail_len = 0,
        .head_pos_base = 1,
        .head_seq_offset = 72,
        .last_pos = 73,
        .has_last_stream = true,
        .draft_pos0 = 73,
        .draft_k0_valid = false,
    };
    mtp_st.applyCursorState(next);
    try testing.expectEqual(next, mtp_st.cursorState());
}

test "drafter_mtp: fillLinearScoreExtraTables handles 1..8 verify rows and tail boundaries" {
    const testing = std.testing;
    // n_q=3, n_htail=2, ratio=4 -> cat_len=5 -> n_extra=1
    // Row 0 sees 2+1=3 (<4, invisible); Row 1 sees 2+2=4 (visible); Row 2 sees 2+3=5 (visible).
    var gids: [12]i32 = @splat(-1);
    var vflags: [3]i32 = @splat(-1);
    fillLinearScoreExtraTables(&gids, &vflags, 3, 2, 1, 4);
    try testing.expectEqualSlices(i32, &.{ 0, 1, 1 }, &vflags);
    try testing.expectEqualSlices(i32, &.{ 0, 0, 0, 0 }, gids[0..4]);
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3 }, gids[4..8]);
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3 }, gids[8..12]);
}

test "drafter_mtp: stageMtpDraftChainHost builds single-row sparse ancestor masks (#67 item 2)" {
    const testing = std.testing;
    var backing: [16 * 1024]u8 align(256) = @splat(0);
    const dummy_buf: ?*anyopaque = @ptrCast(&backing[0]);
    const dummy_t = try qs.Tensor.initContiguous(dummy_buf, 0, null, &.{1}, .bfloat16);
    var arena: qs.Arena = .{
        .buf = .{
            .vt = undefined,
            .raw = dummy_buf.?,
            .ptr = backing[0..].ptr,
            .len = backing.len,
            .domain = .unified_shared,
        },
        .core = null,
        .offset = 0,
        .high_water = 0,
    };
    const cfg: config.Config = .{
        .vocab_size = 1024,
        .hidden_size = 256,
        .num_hidden_layers = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hc_count = 4,
        .hc_lowrank = 64,
        .num_experts = 8,
        .num_experts_per_tok = 4,
    };
    const mtp_st: spec_decode.MtpSlotState = .{
        .k_cache = dummy_t,
        .v_cache = dummy_t,
        .qsa_k_pool = dummy_t,
        .qsa_k_raw_tail = dummy_t,
        .last_stream = dummy_t,
        .draft_k = dummy_t,
        .draft_v = dummy_t,
        .draft_kraw = dummy_t,
        .draft_stream = dummy_t,
        .head_pos_base = 1,
        .head_seq_offset = 2052,
    };
    const host = try stageMtpDraftChainHost(&arena, cfg, &mtp_st, 42, 7, 8);
    const ancb = host.mtp_ancb.hostSlice(u32).?;
    for (0..8) |di| {
        const expected: u32 = (@as(u32, 1) << @intCast(di + 1)) - 1;
        try testing.expectEqual(expected, ancb[di]);
    }
    try testing.expectEqual(@as(i32, 42), host.draft_ids_gpu.hostSlice(i32).?[0]);
}

test "drafter_mtp #144: encodeMtpDraftChain fails closed if dense zero-copy suffix exceeds kv_cap" {
    const testing = std.testing;
    var backing: [32 * 1024]u8 align(256) = @splat(0);
    const dummy_buf: ?*anyopaque = @ptrCast(&backing[0]);
    var arena: qs.Arena = .{
        .buf = .{
            .vt = undefined,
            .raw = dummy_buf.?,
            .ptr = backing[0..].ptr,
            .len = backing.len,
            .domain = .unified_shared,
        },
        .core = null,
        .offset = 0,
        .high_water = 0,
    };
    const kv_tight = try qs.Tensor.initContiguous(dummy_buf, 0, null, &.{ 1, 2, 16, 256 }, .bfloat16);
    const dummy_t = try qs.Tensor.initContiguous(dummy_buf, 0, null, &.{1}, .bfloat16);
    const logits_row0 = try qs.Tensor.initContiguous(dummy_buf, 0, null, &.{ 1, 1024 }, .float32);
    const cfg: config.Config = .{
        .vocab_size = 1024,
        .hidden_size = 256,
        .num_hidden_layers = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hc_count = 4,
        .hc_lowrank = 64,
        .num_experts = 8,
        .num_experts_per_tok = 4,
    };
    const mtp_st: spec_decode.MtpSlotState = .{
        .k_cache = kv_tight,
        .v_cache = kv_tight,
        .qsa_k_pool = dummy_t,
        .qsa_k_raw_tail = dummy_t,
        .last_stream = dummy_t,
        .draft_k = dummy_t,
        .draft_v = dummy_t,
        .draft_kraw = dummy_t,
        .draft_stream = dummy_t,
        .head_pos_base = 1,
        .head_seq_offset = 14, // 14 + n_draft(4) = 18 > kv_cap(16) -> must fail closed!
    };
    const host = try stageMtpDraftChainHost(&arena, cfg, &mtp_st, 7, 4, 4);
    var sc_cur = ScratchCursor.fromArena(&arena);
    var weights: model_weights.LoadedQwen4Weights = undefined;
    weights.active_route = .oq4e;
    weights.attn_rope_inv_freq_f32 = null;
    var mtp_w: model_weights.MtpTensorBlock = undefined;
    mtp_w.self_attn.joined_qkvi = null;
    var pcache: qs.PipelineCache = undefined;
    var enc: qs.Encoder = undefined;
    const dev: qs.Device = undefined;

    try testing.expectError(
        error.InvalidShape,
        encodeMtpDraftChain(dev, fc_dispatch.FcCache.runtimeOnly(&pcache), &enc, &sc_cur, host, &weights, &mtp_w, cfg, .oq4e, &mtp_st, logits_row0, 4),
    );
    try testing.expectEqual(@as(u32, 14), mtp_st.head_seq_offset);
}

test "drafter_mtp: requiredChainedScratchBytes is single-owner zero-drift upper bound across HINT8 and oQ4e (#139)" {
    const testing = std.testing;
    const cfg: config.Config = .{
        .vocab_size = 248320,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hc_count = 4,
        .hc_lowrank = 256,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .qsa = .{ .n_heads = 4, .head_dim = 128, .budget = 2048, .compress_ratio = 4 },
    };

    for ([_]route.ActiveRoute{ .hint8, .oq4e }) |rt| {
        for ([_]u32{ 512, 2048, 18432 }) |chunk| for (OBSERVE_ROWS) |observe_rows| {
            const spec: MtpScratchSpec = .{
                .cfg = cfg,
                .active_route = rt,
                .max_prefill_chunk = chunk,
                .observe_rows = observe_rows,
                .context_window = 32768,
                .sh_inter = 512,
            };
            const planned = requiredChainedScratchBytes(spec);

            // Verify every runtime observe pass of `1..min(chunk, observe_rows)` rows fits strictly inside `planned`.
            for ([_]bool{ false, true }) |fc_flat| {
                for ([_]u32{ 1, 64, 65, @min(chunk, observe_rows) }) |s_rows| {
                    var obs_cur = ScratchCursor.initPlan();
                    _ = try allocObservePairScratch(&obs_cur, cfg, rt == .oq4e, s_rows, fc_flat, false, null, null, null, 3, (3 + s_rows) / 4);
                    try testing.expect(obs_cur.high_water <= planned);
                }
            }
            // Verify deferred-write `add4 [chunk, hc, h]` fits strictly inside `planned`.
            var add4_cur = ScratchCursor.initPlan();
            _ = try add4_cur.allocTensor(&.{ @intCast(chunk), 4, 2048 }, .bfloat16);
            try testing.expect(add4_cur.high_water <= planned);
        };
    }

    // Sanity bounds at chunk=512/2048: HINT8 ~57-58 MiB (replaces broken 16 MiB), oQ4e ~66 MiB (saves 2 MiB via #144 strided broadcast).
    const h8_512 = requiredChainedScratchBytes(.{ .cfg = cfg, .active_route = .hint8, .max_prefill_chunk = 512, .context_window = 32768, .sh_inter = 512 });
    const oq_2048 = requiredChainedScratchBytes(.{ .cfg = cfg, .active_route = .oq4e, .max_prefill_chunk = 2048, .context_window = 32768, .sh_inter = 512 });
    try testing.expect(h8_512 >= 56 * 1024 * 1024 and h8_512 <= 60 * 1024 * 1024);
    try testing.expect(oq_2048 >= 65 * 1024 * 1024 and oq_2048 <= 70 * 1024 * 1024);

    // B2 + #144: when sparse drafting is disabled by config (e.g. non-served QSA budget), zero-copy
    // dense draft writes directly into `mtp_st.{k,v}_cache[live_len + d_idx]` (zero `k_cat`/`v_cat`
    // copy buffer!), and `requiredChainedScratchBytes` strictly covers both `o_proj_hint8` values
    // and fused oQ4e dense/sparse + Q2 LM-head branches.
    var dense_cfg = cfg;
    dense_cfg.qsa.budget = 1024; // != VERIFY_SERVED_QSA_BUDGET -> canUseSparseMtpDraftConfig == false
    try testing.expect(!canUseSparseMtpDraftConfig(dense_cfg, .hint8));
    const dense_32k = requiredChainedScratchBytes(.{
        .cfg = dense_cfg,
        .active_route = .hint8,
        .max_prefill_chunk = 512,
        .context_window = 32768,
        .sh_inter = 512,
    });
    for ([_]bool{ false, true }) |o_proj_h8| {
        var dcur = ScratchCursor.initPlan();
        _ = try allocDraftStepScratch(&dcur, .{
            .cfg = dense_cfg,
            .is_oq4e = false,
            .fc_hid_flat = false,
            .can_joined_prep = false,
            .use_sparse = false,
            .nb_tot = 8194,
            .sparse_n_splits = turbonax_qsa.graphs.DECODE_NS_65,
            .o_proj_hint8 = o_proj_h8,
            .use_sigtab_gate = false,
            .use_q2_lm_head = true,
            .q2_need_lse = true,
            .q2_k_dim = dense_cfg.hidden_size,
            .q2_vocab = dense_cfg.vocab_size,
            .lm_direct_f32 = false,
        }, null, null, null);
        try testing.expect(dcur.high_water + forward_dataflow.maxMoeM1ScratchBytes(dense_cfg, 512) <= dense_32k);
    }
    for ([_]bool{ false, true }) |use_sp| {
        for ([_]bool{ false, true }) |p1| {
            var oq_cur = ScratchCursor.initPlan();
            _ = try allocDraftStepScratch(&oq_cur, .{
                .cfg = cfg,
                .is_oq4e = true,
                .fc_hid_flat = false,
                .can_oq4e_fused_attn = true,
                .oq4e_dense_is_plan1 = p1,
                .can_joined_prep = false,
                .use_sparse = use_sp,
                .nb_tot = 8194,
                .sparse_n_splits = turbonax_qsa.graphs.DECODE_NS_65,
                .o_proj_hint8 = false,
                .use_sigtab_gate = true,
                .use_q2_lm_head = true,
                .q2_need_lse = false,
                .q2_k_dim = cfg.hidden_size,
                .q2_vocab = cfg.vocab_size,
                .lm_direct_f32 = false,
            }, null, null, null);
            try testing.expect(oq_cur.high_water + forward_dataflow.maxMoeM1ScratchBytes(cfg, 512) <= oq_2048);
        }
    }

    // #96 + #139: 64K+ context (`nb >= 16384 = SELECT_SPLIT_MIN_NB`) activates split-select
    // `split_local_m` inside `allocDraftStepScratch`, and `requiredChainedScratchBytes` strictly
    // bounds the runtime high-water (`observed <= planned`) for both `ctx=65536` and `ctx=131072`.
    const nb_split: u32 = turbonax_qsa.SELECT_SPLIT_MIN_NB;
    try testing.expect(!turbonax_qsa.shouldUseSplitSelect(.float32, 1, nb_split - 1, 512));
    try testing.expect(turbonax_qsa.shouldUseSplitSelect(.float32, 1, nb_split, 512));

    var below_cur = ScratchCursor.initPlan();
    const ds_below = try allocDraftStepScratch(&below_cur, .{
        .cfg = cfg,
        .is_oq4e = false,
        .fc_hid_flat = false,
        .can_joined_prep = true,
        .use_sparse = true,
        .nb_tot = nb_split - 1,
        .sparse_n_splits = turbonax_qsa.graphs.DECODE_NS_65,
        .o_proj_hint8 = true,
        .use_sigtab_gate = false,
        .use_q2_lm_head = false,
        .q2_k_dim = cfg.hidden_size,
        .q2_vocab = cfg.vocab_size,
        .lm_direct_f32 = false,
    }, null, null, null);
    try testing.expect(ds_below.sparse_attn.?.split_local_m == null);

    var at_cur = ScratchCursor.initPlan();
    const ds_at = try allocDraftStepScratch(&at_cur, .{
        .cfg = cfg,
        .is_oq4e = false,
        .fc_hid_flat = false,
        .can_joined_prep = true,
        .use_sparse = true,
        .nb_tot = nb_split,
        .sparse_n_splits = turbonax_qsa.graphs.DECODE_NS_65,
        .o_proj_hint8 = true,
        .use_sigtab_gate = false,
        .use_q2_lm_head = false,
        .q2_k_dim = cfg.hidden_size,
        .q2_vocab = cfg.vocab_size,
        .lm_direct_f32 = false,
    }, null, null, null);
    try testing.expect(ds_at.sparse_attn.?.split_local_m != null);
    const expected_split_bytes: u64 = @as(u64, turbonax_qsa.SELECT_SPLIT_G) * @as(u64, turbonax_qsa.SELECT_SPLIT_TOPK) * 4;
    try testing.expect(at_cur.high_water >= below_cur.high_water + expected_split_bytes);

    for ([_]u32{ 65536, 131072 }) |ctx_big| {
        const planned_c1 = requiredChainedScratchBytes(.{
            .cfg = cfg,
            .active_route = .hint8,
            .max_prefill_chunk = 1,
            .context_window = ctx_big,
            .sh_inter = 512,
        });
        var host_cur = ScratchCursor.initPlan();
        _ = try allocDraftChainHostTensors(&host_cur, cfg, spec_decode.MAX_DRAFT_TOKENS, spec_decode.MAX_VERIFY_TOKENS);
        _ = try host_cur.allocTensor(&.{@intCast(spec_decode.MAX_VERIFY_TOKENS)}, .int32);
        _ = try host_cur.allocTensor(&.{ 1, @intCast(@max(cfg.ple.ngram_size, 2)) }, .uint32);
        var step_cur = ScratchCursor.initPlan();
        const nb_big: u32 = ctx_big / 4 + 2;
        const ds_big = try allocDraftStepScratch(&step_cur, .{
            .cfg = cfg,
            .is_oq4e = false,
            .fc_hid_flat = false,
            .can_joined_prep = false,
            .use_sparse = true,
            .nb_tot = nb_big,
            .sparse_n_splits = turbonax_qsa.graphs.DECODE_NS_65,
            .o_proj_hint8 = false,
            .use_sigtab_gate = false,
            .use_q2_lm_head = true,
            .q2_need_lse = true,
            .q2_k_dim = cfg.hidden_size,
            .q2_vocab = cfg.vocab_size,
            .lm_direct_f32 = false,
        }, null, null, null);
        try testing.expect(ds_big.sparse_attn.?.split_local_m != null);
        const observed_big = host_cur.high_water + step_cur.high_water + forward_dataflow.maxMoeM1ScratchBytes(cfg, 512);
        try testing.expect(observed_big <= planned_c1);
    }

    // Lazy pre-draft scratch arena sizing strictly bounds both observe (M=7) and sparse draft step,
    // and stays well below `requiredChainedScratchBytes` (~14-18 MiB vs ~66 MiB).
    const lazy_32k = requiredLazyDraftScratchBytes(.{
        .cfg = cfg,
        .active_route = .oq4e,
        .max_prefill_chunk = 2048,
        .context_window = 32768,
        .sh_inter = 512,
    });
    try testing.expect(lazy_32k > 0 and lazy_32k <= oq_2048);
    try testing.expect(lazy_32k <= 24 * 1024 * 1024);
}
