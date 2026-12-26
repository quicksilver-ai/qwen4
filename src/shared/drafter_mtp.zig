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
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const turbonax_qsa = @import("turbonax_qsa");
const turbonax_hc = @import("turbonax_hc");
const turbonax_quant = @import("turbonax_quant");
const qwen4_model = @import("qwen4_model");

const config = @import("../config.zig");
const route = @import("../route.zig");
const model_weights = @import("model_weights.zig");
const linear_dispatch = @import("linear_dispatch.zig");
const spec_decode = @import("spec_decode.zig");
const forward_dataflow = @import("../routes/forward_dataflow.zig");

pub const MtpError = forward_dataflow.DataflowError || error{
    MtpWeightsMissing,
    MtpPositionGap,
    InvalidDraftDepth,
};

/// Intra-CommandBuffer scratch bump cursor over an existing `qs.Arena`.
/// Unlike `qs.Arena.restore()` (which enforces cross-CB `waitForReuse()` and returns `Error.Busy`
/// while an encoder is open), `ScratchCursor.rewind()` safely reuses scratch across sequential
/// chunks inside ONE CommandBuffer after `enc.memoryBarrierBuffers()`.
/// Rows one MTP observe step covers; the next step takes the rest.
/// HINT8 keeps 1024; oQ4e uses 256 to fit inside its 64 MiB chained scratch budget.
pub const MAX_OBSERVE_ROWS: u32 = 1024;
pub const MAX_OBSERVE_ROWS_OQ4E: u32 = 256;

pub const ScratchCursor = struct {
    arena: *const qs.Arena,
    offset: usize,
    high_water: usize,

    pub fn fromArenaAt(arena: *const qs.Arena, base_offset: usize) ScratchCursor {
        return .{ .arena = arena, .offset = base_offset, .high_water = base_offset };
    }

    pub fn fromArena(arena: *const qs.Arena) ScratchCursor {
        return .{ .arena = arena, .offset = arena.offset, .high_water = arena.offset };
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
        if (end > self.arena.capacity()) return qs.Error.ArenaOutOfMemory;
        self.offset = end;
        if (end > self.high_water) self.high_water = end;
        return t.rebindBuffer(self.arena.buf.raw, self.arena.buf.ptr, start, self.arena.ownerHold());
    }
};

fn viewAs(t: qs.Tensor, dims: []const i32, dt: qs.DType) qs.Error!qs.Tensor {
    var out = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), dims, dt);
    out.owner = t.owner;
    return out;
}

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
    /// Optional `[>= min(max_tokens, 1024), hc_lowrank] bf16` filled with `1.0` (legacy HC only).
    ones_lr: ?qs.Tensor = null,
    /// Optional `[1] bf16` filled with `2.0` (legacy HC only).
    two_s: ?qs.Tensor = null,
};

/// Appends `k_raw [n_rows, qsa_hd]` bf16 into persistent `(k_pool, raw_tail)` with exact
/// pooled-block RoPE (`pos = pos_base + (nb_cached + i) * ratio`), updating `nb_cached` & `tail_len`.
/// When `pos_base != 0` and `n_new_clamped > 1`, `offs_host` MUST point to a non-overlaid
/// host-staged `[>= n_new_clamped] i32` tensor (never inside a rewound/overlaid `ScratchCursor`).
pub fn encodeQsaAppendRawKeys(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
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
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_rope_dim: u32 = @min(cfg.rotaryDims(), qsa_hd);

    const t_len = tail_len.*;
    const cat_len = t_len + n_rows;
    const n_new = cat_len / ratio;
    const rem = cat_len % ratio;
    const pool_cap: u32 = @intCast(k_pool.shape[0]);
    const n_new_clamped: u32 = if (nb_cached.* < pool_cap) @min(n_new, pool_cap - nb_cached.*) else 0;

    var cat_k_view = try viewAs(k_raw, &.{ @intCast(n_rows), @intCast(qsa_hd) }, .bfloat16);
    if (t_len > 0) {
        const tail_src = try viewAs(raw_tail, &.{ @intCast(t_len), @intCast(qsa_hd) }, .bfloat16);
        const cat_buf = try scratch.allocTensor(&.{ @intCast(cat_len), @intCast(qsa_hd) }, .bfloat16);
        try qs.ops.concatAxis2(dev, pcache, enc, tail_src, cat_k_view, cat_buf, 1, t_len, n_rows, qsa_hd);
        enc.memoryBarrierBuffers();
        cat_k_view = cat_buf;
    }

    if (n_new_clamped > 0) {
        if (qsa_hd == 128 and (qsa_rope_dim == 0 or qsa_rope_dim == 64 or qsa_rope_dim == 128)) {
            _ = try qwen4_model.dispatch.encodeQsaPoolKPrep(dev, pcache, enc, .{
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
            const in_f32 = try scratch.allocTensor(&.{ nn, @intCast(ratio), @intCast(qsa_hd) }, .float32);
            const mean_f32 = try scratch.allocTensor(&.{ nn, @intCast(qsa_hd) }, .float32);
            const mean_bf16 = try scratch.allocTensor(&.{ nn, @intCast(qsa_hd) }, .bfloat16);
            const norm_bf16 = try scratch.allocTensor(&.{ nn, @intCast(qsa_hd) }, .bfloat16);
            const rot_bf16 = try scratch.allocTensor(&.{ nn, @intCast(qsa_hd) }, .bfloat16);

            try qs.ops.cast(dev, pcache, enc, full_k_3d, in_f32);
            enc.memoryBarrierBuffers();
            try qs.ops.reduceAxis(dev, pcache, enc, in_f32, mean_f32, 1, .mean, .mlx);
            enc.memoryBarrierBuffers();
            try qs.ops.cast(dev, pcache, enc, mean_f32, mean_bf16);
            enc.memoryBarrierBuffers();
            try qs.ops.rmsNorm(dev, pcache, enc, mean_bf16, idx_k_norm, norm_bf16, cfg.rms_norm_eps, .fast_lossless);
            enc.memoryBarrierBuffers();

            if (pos_base == 0) {
                try qs.ops.rope(
                    dev,
                    pcache,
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
                try qs.ops.rope(
                    dev,
                    pcache,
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
                try qs.ops.ropeDynamic(
                    dev,
                    pcache,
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
            try qs.ops.copyStrided(dev, pcache, enc, rot_bf16, dst_slice);
            enc.memoryBarrierBuffers();
            nb_cached.* += n_new_clamped;
        }
    }

    if (rem > 0) {
        const src_off_b: usize = @as(usize, n_new * ratio) * @as(usize, qsa_hd) * 2;
        const rem_src = try viewAs(try cat_k_view.advanceBytes(src_off_b), &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
        const tail_dst = try viewAs(raw_tail, &.{ @intCast(rem), @intCast(qsa_hd) }, .bfloat16);
        try qs.ops.copyStrided(dev, pcache, enc, rem_src, tail_dst);
        enc.memoryBarrierBuffers();
    }
    tail_len.* = rem;
}

/// Computes the fused MTP input `h_out [m, hc, h]`:
///   `en = rmsNorm(embedTake(embed_tokens, tok_ids_host), pre_norm_emb)`, `ep = fc_emb(en)`
///   `hn = rmsNorm(stream_prev, pre_norm_hid)`, `hp = fc_hid(hn)`
///   `h_out = hp + ep` (broadcast across `hc`).
/// Makes ZERO CPU writes into `scratch` (uses GPU `embedTake` on pre-staged `tok_ids_host`).
fn encodeMtpInputMix(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    scratch: *ScratchCursor,
    weights: *const model_weights.LoadedQwen4Weights,
    mtp_w: *const model_weights.MtpTensorBlock,
    cfg: config.Config,
    stream_prev: qs.Tensor, // [m, hc * h] bf16
    tok_ids_host: qs.Tensor, // [m] u32 (pre-filled in non-overlaid host scratch)
    h_out: qs.Tensor, // [m, hc, h] bf16
    mtp_splitk: ?qs.Tensor,
) MtpError!void {
    const m: i32 = tok_ids_host.shape[0];
    const hc: i32 = @intCast(@max(cfg.hc_count, 1));
    const h: i32 = @intCast(cfg.hidden_size);
    const kh: i32 = hc * h;
    const n_blks_h: i32 = @max(@divTrunc(h, 256), 1);
    const n_blks_kh: i32 = @max(@divTrunc(kh, 256), 1);

    const emb_raw = try scratch.allocTensor(&.{ m, h }, .bfloat16);
    const en = try scratch.allocTensor(&.{ m, h }, .bfloat16);
    const ep = try scratch.allocTensor(&.{ m, h }, .bfloat16);
    const hn = try scratch.allocTensor(&.{ m, kh }, .bfloat16);

    try linear_dispatch.encodeEmbedTake(dev, pcache, enc, weights, tok_ids_host, emb_raw);
    enc.memoryBarrierBuffers();

    try qs.ops.rmsNorm(dev, pcache, enc, emb_raw, mtp_w.pre_norm_emb, en, cfg.rms_norm_eps, .fast_lossless);
    try qs.ops.rmsNorm(dev, pcache, enc, try viewAs(stream_prev, &.{ m, kh }, .bfloat16), mtp_w.pre_norm_hid, hn, cfg.rms_norm_eps, .fast_lossless);
    enc.memoryBarrierBuffers();

    const lin_sc_h: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ m, h }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ m, h }, .int8),
        .quant_s = try scratch.allocTensor(&.{ n_blks_h, m }, .float32),
        .affine_splitk_scratch = mtp_splitk,
    };
    var emb_cache: linear_dispatch.ActCache = .{};
    var hid_cache: linear_dispatch.ActCache = .{};

    if (mtp_w.fc_hid_flat) {
        const hp_flat = try scratch.allocTensor(&.{ m, h }, .bfloat16);
        const sum_h = try scratch.allocTensor(&.{ m, h }, .bfloat16);
        const lin_sc_kh: linear_dispatch.LinearScratch = .{
            .rot_bf16 = try scratch.allocTensor(&.{ m, kh }, .bfloat16),
            .quant_i8 = try scratch.allocTensor(&.{ m, kh }, .int8),
            .quant_s = try scratch.allocTensor(&.{ n_blks_kh, m }, .float32),
            .affine_splitk_scratch = mtp_splitk,
        };
        // Disjoint inputs (`en` vs `hn`), outputs (`ep` vs `hp_flat`), and scratch -> run concurrently!
        try linear_dispatch.encodeLinear(dev, pcache, enc, en, mtp_w.fc_emb, ep, &emb_cache, lin_sc_h);
        try linear_dispatch.encodeLinear(dev, pcache, enc, hn, mtp_w.fc_hid, hp_flat, &hid_cache, lin_sc_kh);
        enc.memoryBarrierBuffers();
        try qs.ops.elemwiseBf16(dev, pcache, enc, hp_flat, ep, sum_h, .add);
        enc.memoryBarrierBuffers();
        var sum_bcast = try viewAs(sum_h, &.{ m, hc, h }, .bfloat16);
        sum_bcast.strides = .{ @as(i64, h), 0, 1, 0, 0, 0, 0, 0 };
        try qs.ops.copyStrided(dev, pcache, enc, sum_bcast, h_out);
    } else {
        const m_hc: i32 = m * hc;
        const hp = try scratch.allocTensor(&.{ m_hc, h }, .bfloat16);
        const lin_sc_mhc: linear_dispatch.LinearScratch = .{
            .rot_bf16 = try scratch.allocTensor(&.{ m_hc, h }, .bfloat16),
            .quant_i8 = try scratch.allocTensor(&.{ m_hc, h }, .int8),
            .quant_s = try scratch.allocTensor(&.{ n_blks_h, m_hc }, .float32),
            .affine_splitk_scratch = mtp_splitk,
        };
        // Disjoint inputs (`en` vs `hn`), outputs (`ep` vs `hp`), and scratch -> run concurrently!
        try linear_dispatch.encodeLinear(dev, pcache, enc, en, mtp_w.fc_emb, ep, &emb_cache, lin_sc_h);
        try linear_dispatch.encodeLinear(dev, pcache, enc, try viewAs(hn, &.{ m_hc, h }, .bfloat16), mtp_w.fc_hid, hp, &hid_cache, lin_sc_mhc);
        enc.memoryBarrierBuffers();
        try qs.ops.elemwiseBroadcast(
            dev,
            pcache,
            enc,
            try viewAs(hp, &.{ m, hc, h }, .bfloat16),
            try viewAs(ep, &.{ m, 1, h }, .bfloat16),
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
/// Makes ZERO CPU writes into `scratch` (all host-staged inputs come from `tok_ids_host`, `offs_host`,
/// `ones_lr_host`, `two_s_host` outside any overlaid/rewound `ScratchCursor`).
pub fn encodeMtpObservePairs(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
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
) MtpError!void {
    if (tok_ids_host.shape[0] <= 0) return;
    const s_i32: i32 = tok_ids_host.shape[0];
    const s_u32: u32 = @intCast(s_i32);
    const hc: i32 = @intCast(@max(cfg.hc_count, 1));
    const h: i32 = @intCast(cfg.hidden_size);
    const lr: i32 = @intCast(@max(cfg.hc_lowrank, 1));
    const hkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;
    const kv_tot: i32 = @intCast(hkv * hd);
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const qsa_qk_dim: i32 = @intCast((qsa_nh + 1) * qsa_hd);
    const rotary_dim: u32 = cfg.rotaryDims();
    const n_blks_h: i32 = @max(@divTrunc(h, 256), 1);

    if (cur.head_seq_offset == 0 and cur.head_pos_base < 0) {
        cur.head_pos_base = @intCast(abs_pos_offset);
    }
    const expect_pos: i64 = @as(i64, cur.head_pos_base) + @as(i64, cur.head_seq_offset);
    if (@as(i64, abs_pos_offset) != expect_pos) return error.MtpPositionGap;

    const h_cur = try scratch.allocTensor(&.{ s_i32, hc, h }, .bfloat16);
    // Every matrix of this step can split K, so all of them get the scratch.
    const mtp_splitk: ?qs.Tensor = if (weights.active_route == .oq4e)
        try scratch.allocTensor(&.{linear_dispatch.MTP_SPLITK_FLOATS}, .float32)
    else
        null;
    try encodeMtpInputMix(dev, pcache, enc, scratch, weights, mtp_w, cfg, stream_prev, tok_ids_host, h_cur, mtp_splitk);

    const mixed = try scratch.allocTensor(&.{ s_i32, h }, .bfloat16);
    const hc_sc = try allocHcScratch(scratch, s_i32, hc, h, lr, ones_lr_host, two_s_host, mtp_splitk, weights.active_route == .oq4e, weights.sigtab_bf16);
    try forward_dataflow.encodeHcReadFused(dev, pcache, enc, h_cur, mtp_w.hc_attn, cfg.rms_norm_eps, mixed, null, null, hc_sc);

    // Project ONLY K, V, and idx_k (sharing one ActCache — skips Q and the 80% discarded idx_q rows!).
    const k_raw = try scratch.allocTensor(&.{ s_i32, @intCast(hkv), @intCast(hd) }, .bfloat16);
    const k_norm = try scratch.allocTensor(&.{ s_i32, @intCast(hkv), @intCast(hd) }, .bfloat16);
    const k_rot = try scratch.allocTensor(&.{ 1, @intCast(hkv), s_i32, @intCast(hd) }, .bfloat16);
    const v_raw = try scratch.allocTensor(&.{ s_i32, @intCast(hkv), @intCast(hd) }, .bfloat16);
    const v_bhsd = try scratch.allocTensor(&.{ 1, @intCast(hkv), s_i32, @intCast(hd) }, .bfloat16);
    const qsa_k = try scratch.allocTensor(&.{ s_i32, @intCast(qsa_hd) }, .bfloat16);
    const use_idx_k_direct = if (mtp_w.idx_k) |ik| blk_ik: {
        const rows: u32 = switch (ik) {
            .bf16 => |w| @intCast(w.shape[0]),
            .hint8 => |h8| @intCast(h8.w_q.shape[0]),
            .q4_g64 => |q4| @intCast(q4.w_q.shape[0]),
            .affine => |af| @intCast(af.w_q.shape[0]),
        };
        break :blk_ik rows == qsa_hd;
    } else false;
    const qsa_qk_opt: ?qs.Tensor = if (use_idx_k_direct) null else try scratch.allocTensor(&.{ s_i32, qsa_qk_dim }, .bfloat16);
    const lin_sc_h: linear_dispatch.LinearScratch = .{
        .rot_bf16 = try scratch.allocTensor(&.{ s_i32, h }, .bfloat16),
        .quant_i8 = try scratch.allocTensor(&.{ s_i32, h }, .int8),
        .quant_s = try scratch.allocTensor(&.{ n_blks_h, s_i32 }, .float32),
        .affine_splitk_scratch = mtp_splitk,
    };
    var ac: linear_dispatch.ActCache = .{};
    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, mtp_w.self_attn.k_proj, try viewAs(k_raw, &.{ s_i32, kv_tot }, .bfloat16), &ac, lin_sc_h);
    try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, mtp_w.self_attn.v_proj, try viewAs(v_raw, &.{ s_i32, kv_tot }, .bfloat16), &ac, lin_sc_h);
    if (use_idx_k_direct) {
        try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, mtp_w.idx_k.?, qsa_k, &ac, lin_sc_h);
    } else {
        try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, mtp_w.self_attn.idx_qk, qsa_qk_opt.?, &ac, lin_sc_h);
    }
    enc.memoryBarrierBuffers();

    try qs.ops.rmsNorm(dev, pcache, enc, try viewAs(k_raw, &.{ s_i32 * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), mtp_w.self_attn.k_norm, try viewAs(k_norm, &.{ s_i32 * @as(i32, @intCast(hkv)), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
    if (!use_idx_k_direct) {
        try qs.ops.stridedSliceCopyBf16(dev, pcache, enc, qsa_qk_opt.?, qsa_k, s_u32, qsa_nh + 1, qsa_nh, 1, qsa_hd);
    }
    try qs.ops.copyStrided(dev, pcache, enc, viewBhsdFromMhd(v_raw, s_i32, @intCast(hkv), @intCast(hd)), v_bhsd);
    enc.memoryBarrierBuffers();

    try qs.ops.rope(dev, pcache, enc, viewBhsdFromMhd(k_norm, s_i32, @intCast(hkv), @intCast(hd)), k_rot, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(abs_pos_offset), .mlx);
    enc.memoryBarrierBuffers();

    // `kvAppendPairBf16` writes only `(k_cache, v_cache)` while `encodeQsaAppendRawKeys` reads
    // already-synced `qsa_k` and writes `(qsa_k_pool, qsa_k_raw_tail)` — disjoint buffers, so
    // no barrier is needed between them (#67 item 4).
    try qs.ops.kvAppendPairBf16(dev, pcache, enc, k_rot, v_bhsd, mtp_st.k_cache, mtp_st.v_cache, cur.head_seq_offset);

    try encodeQsaAppendRawKeys(
        dev,
        pcache,
        enc,
        scratch,
        mtp_w.self_attn.idx_k_norm,
        qsa_k,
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
    pcache: *qs.PipelineCache,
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
    const max_obs_chunk: usize = if (active_route == .oq4e) MAX_OBSERVE_ROWS_OQ4E else MAX_OBSERVE_ROWS;
    var qsa_offs_cursor: usize = 0;
    if (pos_offset > 0 and cur.has_last_stream and cur.last_pos + 1 == pos_offset) {
        if (m_u32 == 1) {
            const t_view = try viewAs(host.tok_ids, &.{1}, .int32);
            const nb_before = cur.qsa_nb_cached;
            const offs_sl = try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{1}, .int32);
            try encodeMtpObservePairs(dev, pcache, enc, scratch, weights, mtp_w, cfg, mtp_st, &cur, mtp_st.last_stream, t_view, pos_offset, offs_sl, host.ones_lr, host.two_s);
            qsa_offs_cursor += @intCast(cur.qsa_nb_cached - nb_before);
        } else {
            // Pair 0 uses `mtp_st.last_stream` + `tokens[0]`; pairs 1..m-1 use `h_stream[0..m-1]` + `tokens[1..m]`.
            {
                const t0_view = try viewAs(host.tok_ids, &.{1}, .int32);
                const nb_before = cur.qsa_nb_cached;
                const offs_sl = try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{1}, .int32);
                try encodeMtpObservePairs(dev, pcache, enc, scratch, weights, mtp_w, cfg, mtp_st, &cur, mtp_st.last_stream, t0_view, pos_offset, offs_sl, host.ones_lr, host.two_s);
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
                const offs_sl = try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{@intCast(@max(max_new_b, 1))}, .int32);
                const nb_before = cur.qsa_nb_cached;
                try encodeMtpObservePairs(dev, pcache, enc, scratch, weights, mtp_w, cfg, mtp_st, &cur, h_sl, t_sl, pos_offset + 1 + @as(u32, @intCast(ci)), offs_sl, host.ones_lr, host.two_s);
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
                const offs_sl = try viewAs(try host.qsa_offs.advanceBytes(qsa_offs_cursor * 4), &.{@intCast(@max(max_new_b, 1))}, .int32);
                const nb_before = cur.qsa_nb_cached;
                try encodeMtpObservePairs(dev, pcache, enc, scratch, weights, mtp_w, cfg, mtp_st, &cur, h_sl, t_sl, pos_offset + 1 + @as(u32, @intCast(ci)), offs_sl, host.ones_lr, host.two_s);
                qsa_offs_cursor += @intCast(cur.qsa_nb_cached - nb_before);
                enc.memoryBarrierBuffers();
                scratch.rewind(obs_mark);
                ci = ce;
            }
        } else {
            cur.head_pos_base = @intCast(pos_offset + 1);
        }
    }

    const last_off_b: usize = @as(usize, m_u32 - 1) * @as(usize, @intCast(kh)) * 2;
    const last_row = try viewAs(try h_stream.advanceBytes(last_off_b), &.{ 1, kh }, .bfloat16);
    try qs.ops.copyStrided(dev, pcache, enc, last_row, mtp_st.last_stream);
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

/// Allocates and CPU-initializes all tiny (~2-4 KiB) host-staged buffers at the front of
/// `scratch` BEFORE opening a CommandBuffer. Shared by `runMtpDraftStep` and 1-CB chained
/// `MetalExecutor.runGreedySpeculativeRound`.
pub fn stageMtpDraftChainHost(
    scratch: *qs.Arena,
    cfg: config.Config,
    mtp_st: *const spec_decode.MtpSlotState,
    root_token: u32,
    n_draft: u32,
    max_argmax_rows: u32,
) qs.Error!MtpDraftChainHost {
    const lr: i32 = @intCast(@max(cfg.hc_lowrank, 1));
    const topk: u32 = @max(cfg.num_experts_per_tok, 1);
    const qsa_blk_sz: u32 = @max(cfg.qsa.compress_ratio, 1);
    const max_extra: u32 = @max((qsa_blk_sz + n_draft) / qsa_blk_sz, 1);
    const gids_cap: u32 = @max(max_extra * qsa_blk_sz, 1);
    const am_rows: i32 = @intCast(@max(max_argmax_rows, 1));

    const draft_ids_gpu = try scratch.allocTensor(&.{@intCast(1 + n_draft)}, .int32);
    draft_ids_gpu.hostSlice(i32).?[0] = @intCast(root_token % cfg.vocab_size);

    const nonfinite_flag = try scratch.allocTensor(&.{1}, .uint32);
    nonfinite_flag.hostSlice(u32).?[0] = 0;

    const part_val = try scratch.allocTensor(&.{ am_rows, 64 }, .float32);
    const part_idx = try scratch.allocTensor(&.{ am_rows, 64 }, .int32);

    const mtp_angles = try scratch.allocTensor(&.{ @intCast(n_draft), 64 }, .float32);
    const live_len: u32 = mtp_st.head_seq_offset;
    const pos_base: u32 = if (mtp_st.head_pos_base >= 0) @intCast(mtp_st.head_pos_base) else 1;
    const ang_s = mtp_angles.hostSlice(f32).?;
    for (0..n_draft) |di| {
        fillRopeAnglesRow(ang_s[di * 64 .. (di + 1) * 64], pos_base + live_len + @as(u32, @intCast(di)), 64, cfg.rope_theta);
    }

    const mtp_gids = try scratch.allocTensor(&.{@intCast(gids_cap)}, .int32);
    const gs = mtp_gids.hostSlice(i32).?;
    for (0..gids_cap) |i| gs[i] = @intCast(i);

    const mtp_vflags = try scratch.allocTensor(&.{@intCast(max_extra)}, .int32);
    @memset(mtp_vflags.hostSlice(i32).?, 1);

    const mtp_ancb = try scratch.allocTensor(&.{8}, .uint32);
    const ancb_s = mtp_ancb.hostSlice(u32).?;
    for (0..8) |di| {
        ancb_s[di] = (@as(u32, 1) << @intCast(di + 1)) - 1;
    }

    const ones_lr = try scratch.allocTensor(&.{ 1, lr }, .bfloat16);
    @memset(ones_lr.hostSlice(u16).?, qs.f32ToBf16(1.0));

    const two_s = try scratch.allocTensor(&.{1}, .bfloat16);
    two_s.hostSlice(u16).?[0] = qs.f32ToBf16(2.0);

    const moe_id_toks = try scratch.allocTensor(&.{@intCast(topk)}, .uint32);
    const ms = moe_id_toks.hostSlice(u32).?;
    for (0..topk) |i| ms[i] = @intCast(i);

    return .{
        .draft_ids_gpu = draft_ids_gpu,
        .nonfinite_flag = nonfinite_flag,
        .part_val = part_val,
        .part_idx = part_idx,
        .mtp_angles = mtp_angles,
        .mtp_gids = mtp_gids,
        .mtp_vflags = mtp_vflags,
        .mtp_ancb = mtp_ancb,
        .ones_lr = ones_lr,
        .two_s = two_s,
        .moe_id_toks = moe_id_toks,
    };
}

/// Encodes ALL `n_draft` (`1..MAX_DRAFT_TOKENS`) MTP draft steps sequentially into ONE
/// caller-provided open `qs.Encoder` + `*ScratchCursor` with ZERO host readbacks and ZERO
/// CPU writes inside the open CommandBuffer!
/// Each step `d_idx` reads `host.draft_ids_gpu[d_idx]`, runs MTP layer + `lm_head` ->
/// `logits_f32_row0`, and writes the greedy argmax token directly into `host.draft_ids_gpu[d_idx + 1]`
/// via `encodeArgmaxFiniteF32` (accumulating NaN/Inf into `host.nonfinite_flag`).
pub fn encodeMtpDraftChain(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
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
    const lr: i32 = @intCast(@max(cfg.hc_lowrank, 1));
    const kh: i32 = hc * h;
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
    const rotary_dim: u32 = cfg.rotaryDims();
    const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const vocab: i32 = @intCast(cfg.vocab_size);
    const n_blks_h: i32 = @max(@divTrunc(h, 256), 1);
    const n_blks_q: i32 = @max(@divTrunc(q_tot, 256), 1);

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
    const max_total_kv: u32 = live_len + n_draft;
    const max_nb_after: u32 = mtp_st.qsa_nb_cached + (mtp_st.qsa_tail_len + n_draft) / qsa_blk_sz;
    const chain_uses_sparse = forward_dataflow.useSparseQsaForChunk(cfg.qsa.budget, qsa_blk_sz, max_total_kv, max_nb_after) and
        (active_route == .hint8 or active_route == .oq4e) and hq == 16 and hkv == 2 and hd == 256 and
        qsa_blk_sz == 4 and cfg.qsa.budget == forward_dataflow.VERIFY_SERVED_QSA_BUDGET and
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
        const use_sparse = forward_dataflow.useSparseQsaForChunk(cfg.qsa.budget, qsa_blk_sz, total_kv, nb_after) and
            (active_route == .hint8 or active_route == .oq4e) and hq == 16 and hkv == 2 and hd == 256 and
            qsa_blk_sz == 4 and cfg.qsa.budget == forward_dataflow.VERIFY_SERVED_QSA_BUDGET and
            live_len >= qsa_blk_sz and mtp_st.qsa_nb_cached > 0;
        if (!use_sparse and @as(u64, live_len) + @as(u64, n_draft) > @as(u64, kv_cap)) {
            return error.InvalidShape;
        }
        const need_draft_overlay: bool = (d_idx == 0) or use_sparse or chain_uses_sparse;
        const stream_in = if (d_idx == 0) mtp_st.last_stream else mtp_st.draft_stream;
        const tok_id_t = try viewAs(try host.draft_ids_gpu.advanceBytes(di * 4), &.{1}, .int32);

        var h_cur = try scratch.allocTensor(&.{ 1, hc, h }, .bfloat16);
        var h_nxt = try scratch.allocTensor(&.{ 1, hc, h }, .bfloat16);
        // One token: at most `hc` rows, which never split K, so no split-K scratch.
        try encodeMtpInputMix(dev, pcache, enc, scratch, weights, mtp_w, cfg, stream_in, tok_id_t, h_cur, null);

        const mixed = try scratch.allocTensor(&.{ 1, h }, .bfloat16);
        const br_out = try scratch.allocTensor(&.{ 1, h }, .bfloat16);
        const inj_a = try scratch.allocTensor(&.{ 1, hc }, .bfloat16);
        const inj_m = try scratch.allocTensor(&.{ 1, hc }, .bfloat16);
        const hc_sc = try allocHcScratch(scratch, 1, hc, h, lr, host.ones_lr, host.two_s, null, weights.active_route == .oq4e, weights.sigtab_bf16);
        const lin_sc_h: linear_dispatch.LinearScratch = .{
            .rot_bf16 = try scratch.allocTensor(&.{ 1, h }, .bfloat16),
            .quant_i8 = try scratch.allocTensor(&.{ 1, h }, .int8),
            .quant_s = try scratch.allocTensor(&.{ n_blks_h, 1 }, .float32),
        };

        // 1. HC_attn
        try forward_dataflow.encodeHcReadFused(dev, pcache, enc, h_cur, mtp_w.hc_attn, cfg.rms_norm_eps, mixed, inj_a, null, hc_sc);

        // 2. Self-attention (strictly READ-ONLY on live `0..live_len-1` KV/QSA; dense writes
        //    dead suffix `live_len + d_idx` without copying `live_len` rows, sparse writes `draft_{k,v,kraw}`)
        const q_rot = try scratch.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(hd) }, .bfloat16);
        const qsa_q_rot = try scratch.allocTensor(&.{ 1, @intCast(qsa_nh), 1, @intCast(qsa_hd) }, .bfloat16);
        const dk_off_b: usize = @as(usize, d_idx) * @as(usize, qsa_hd) * 2;
        const draft_kraw_dst = try viewAs(try mtp_st.draft_kraw.advanceBytes(dk_off_b), &.{ 1, @intCast(qsa_hd) }, .bfloat16);

        if (can_oq4e_fused_attn) {
            const q_full = try scratch.allocTensor(&.{ 1, q_tot * 2 }, .bfloat16);
            const k_raw_2d = try scratch.allocTensor(&.{ 1, kv_tot }, .bfloat16);
            const v_raw_2d = try scratch.allocTensor(&.{ 1, kv_tot }, .bfloat16);
            const qsa_qk = try scratch.allocTensor(&.{ 1, qsa_qk_dim }, .bfloat16);
            const gate_sig = try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16);
            const attn_gated = try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16);

            _ = try turbonax_nax_bf16.row_exact_qmv.encodeGroup4Q8G64(dev, pcache, enc, .{
                .x_in = mixed,
                .m0 = .{ .w_q = f.q_proj.affine.w_q, .scales = f.q_proj.affine.scales, .biases = f.q_proj.affine.biases },
                .m1 = .{ .w_q = f.k_proj.affine.w_q, .scales = f.k_proj.affine.scales, .biases = f.k_proj.affine.biases },
                .m2 = .{ .w_q = f.v_proj.affine.w_q, .scales = f.v_proj.affine.scales, .biases = f.v_proj.affine.biases },
                .m3 = .{ .w_q = f.idx_qk.affine.w_q, .scales = f.idx_qk.affine.scales, .biases = f.idx_qk.affine.biases },
                .y0 = q_full,
                .y1 = k_raw_2d,
                .y2 = v_raw_2d,
                .y3 = qsa_qk,
            });
            enc.memoryBarrierBuffers();

            _ = try qwen4_model.dispatch.encodeMtpOq4ePrepQk(dev, pcache, enc, .{
                .q_proj = q_full,
                .k_proj = k_raw_2d,
                .v_proj = v_raw_2d,
                .q_scale = f.q_norm_f32.?,
                .k_scale = f.k_norm_f32.?,
                .inv_freq = weights.attn_rope_inv_freq_f32.?,
                .queries = q_rot,
                .kv_k_cache = if (!use_sparse) mtp_st.k_cache else mtp_st.draft_k,
                .kv_v_cache = if (!use_sparse) mtp_st.v_cache else mtp_st.draft_v,
                .gate_sig = gate_sig,
                .rope_pos = abs_pos,
                .kv_write_pos = if (!use_sparse) live_len + d_idx else d_idx,
                .eps = cfg.rms_norm_eps,
            });
            if (need_draft_overlay) {
                try qs.ops.stridedSliceCopyBf16(dev, pcache, enc, qsa_qk, draft_kraw_dst, 1, qsa_nh + 1, qsa_nh, 1, qsa_hd);
            }
            const qsa_q_raw_opt: ?qs.Tensor = if (use_sparse) blk_qq: {
                const qqr = try scratch.allocTensor(&.{ 1, qsa_q_dim }, .bfloat16);
                try qs.ops.stridedSliceCopyBf16(dev, pcache, enc, qsa_qk, qqr, 1, qsa_nh + 1, 0, qsa_nh, qsa_hd);
                break :blk_qq qqr;
            } else null;
            enc.memoryBarrierBuffers();

            if (!use_sparse) {
                const oq4e_plan = turbonax_qsa.selectDenseSdpaPlan(total_kv, total_kv) orelse return error.InvalidShape;
                const p_blocks: i32 = if (oq4e_plan == .plan1) 32 else @intCast(turbonax_qsa.oq4e_attn_decode.TWO_PASS_BLOCKS);
                const sdpa_maxs = try scratch.allocTensor(&.{ @as(i32, @intCast(hq)) * p_blocks }, .float32);
                const sdpa_sums = try scratch.allocTensor(&.{ @as(i32, @intCast(hq)) * p_blocks }, .float32);
                const sdpa_p1_outs: ?qs.Tensor = if (oq4e_plan == .plan1)
                    try scratch.allocTensor(&.{ @as(i32, @intCast(hq * hd)) * p_blocks }, .float32)
                else
                    null;
                const sdpa_p2_partials: ?qs.Tensor = if (oq4e_plan != .plan1)
                    try scratch.allocTensor(&.{ @as(i32, @intCast(hq * hd)) * p_blocks }, .bfloat16)
                else
                    null;

                if (need_draft_overlay) {
                    // Mirror single 1-token `(k, v)` row from dead suffix into `draft_{k,v}[d_idx]`
                    // concurrently with dense SDPA (disjoint dst; preserves `draft_{k,v}[0]` for
                    // `encodeMtpCommit` and straddling sparse steps).
                    var k_row = try mtp_st.k_cache.advanceBytes(@as(usize, live_len + d_idx) * @as(usize, hd) * 2);
                    k_row.shape[2] = 1;
                    var v_row = try mtp_st.v_cache.advanceBytes(@as(usize, live_len + d_idx) * @as(usize, hd) * 2);
                    v_row.shape[2] = 1;
                    try qs.ops.kvAppendPairBf16(dev, pcache, enc, k_row, v_row, mtp_st.draft_k, mtp_st.draft_v, d_idx);
                }

                _ = try turbonax_qsa.encodeOq4eDenseSdpaGate(dev, pcache, enc, .{
                    .queries = q_rot,
                    .kv_k_cache = mtp_st.k_cache,
                    .kv_v_cache = mtp_st.v_cache,
                    .gate_sig = gate_sig,
                    .out = attn_gated,
                    .n_keys = total_kv,
                    .scale = sdpa_scale,
                    .scratch = .{
                        .maxs = sdpa_maxs,
                        .sums = sdpa_sums,
                        .p1_outs = sdpa_p1_outs,
                        .p2_partials = sdpa_p2_partials,
                    },
                });
                enc.memoryBarrierBuffers();
            } else {
                const qsa_q_norm = try scratch.allocTensor(&.{ 1, qsa_q_dim }, .bfloat16);
                try qs.ops.rmsNorm(dev, pcache, enc, try viewAs(qsa_q_raw_opt.?, &.{ @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16), f.idx_q_norm, try viewAs(qsa_q_norm, &.{ @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                enc.memoryBarrierBuffers();
                try qs.ops.rope(dev, pcache, enc, viewBhsdFromMhd(qsa_q_norm, 1, @intCast(qsa_nh), @intCast(qsa_hd)), qsa_q_rot, @min(rotary_dim, qsa_hd), false, cfg.rope_theta, 1.0, @intCast(abs_pos), .mlx);
                enc.memoryBarrierBuffers();

                const attn_sdpa = try scratch.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(hd) }, .bfloat16);
                const nb_hist: u32 = mtp_st.qsa_nb_cached;
                const nb_tot: u32 = nb_hist + n_extra_blk;
                const scores_f32 = try scratch.allocTensor(&.{ 1, 1, @intCast(nb_tot) }, .float32);
                if (n_extra_blk == 0) {
                    _ = try turbonax_qsa.encodeScoreDecode(dev, pcache, enc, .{
                        .q = qsa_q_rot,
                        .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                        .out = scores_f32,
                    });
                } else {
                    const gids = try viewAs(host.mtp_gids, &.{@intCast(n_extra_blk * qsa_blk_sz)}, .int32);
                    const vflags = try viewAs(host.mtp_vflags, &.{@intCast(n_extra_blk)}, .int32);
                    _ = try turbonax_qsa.encodeScoreDecodeExtra(dev, pcache, enc, .{
                        .q = qsa_q_rot,
                        .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                        .tail = try viewAs(mtp_st.qsa_k_raw_tail, &.{ 1, @intCast(@max(mtp_st.qsa_tail_len, 1)), 128 }, .bfloat16),
                        .kraw = try viewAs(mtp_st.draft_kraw, &.{ 1, @intCast(n_ovlp), 128 }, .bfloat16),
                        .knorm = f.idx_k_norm,
                        .gids = gids,
                        .vflags = vflags,
                        .out = scores_f32,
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

                const block_topk: u32 = @max(cfg.qsa.budget / qsa_blk_sz, 1);
                const ids_1 = try scratch.allocTensor(&.{ 1, 1, @intCast(block_topk) }, .int32);
                _ = try turbonax_qsa.encodeSelectPacked(dev, pcache, enc, .{
                    .scores = scores_f32,
                    .ids = ids_1,
                    .q_offset = @intCast(total_kv - 1),
                    .ratio = qsa_blk_sz,
                    .policy = .f32_t512_k512_d11,
                });
                enc.memoryBarrierBuffers();

                const kb_eff = @min(block_topk, nb_tot);
                const ancb_1 = try viewAs(try host.mtp_ancb.advanceBytes(di * 4), &.{1}, .uint32);
                const tree_plan = try turbonax_qsa.QsaDecodeTreeSplitPlan.init(
                    live_len,
                    1,
                    n_ovlp,
                    nb_tot,
                    true,
                    kb_eff,
                    qsa_blk_sz,
                );
                const pacc = try scratch.allocTensor(&.{ 1, 16, @intCast(tree_plan.n_splits), 256 }, .float32);
                const pml = try scratch.allocTensor(&.{ 1, 16, @intCast(tree_plan.n_splits), 2 }, .float32);

                _ = try turbonax_qsa.encodeDecodePartsTree(dev, pcache, enc, .{
                    .q = q_rot,
                    .k = mtp_st.k_cache,
                    .v = mtp_st.v_cache,
                    .nk = mtp_st.draft_k,
                    .nv = mtp_st.draft_v,
                    .blocks = ids_1,
                    .ancb = ancb_1,
                    .pacc = pacc,
                    .pml = pml,
                    .scale = sdpa_scale,
                    .plan = tree_plan,
                });
                enc.memoryBarrierBuffers();
                _ = try turbonax_qsa.encodeDecodeMergeTree(dev, pcache, enc, .{
                    .pacc = pacc,
                    .pml = pml,
                    .out = attn_sdpa,
                    .plan = tree_plan,
                });
                enc.memoryBarrierBuffers();

                _ = try turbonax_qsa.encodeOq4eAttnGateMul(dev, pcache, enc, .{
                    .attn_out = attn_sdpa,
                    .gate_sig = gate_sig,
                    .out = attn_gated,
                });
                enc.memoryBarrierBuffers();
            }

            _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(dev, pcache, enc, .{
                .x_in = attn_gated,
                .w_q = f.o_proj.affine.w_q,
                .scales = f.o_proj.affine.scales,
                .biases = f.o_proj.affine.biases,
                .y_out = br_out,
            });
            enc.memoryBarrierBuffers();
        } else {
            const k_rot = try scratch.allocTensor(&.{ 1, @intCast(hkv), 1, @intCast(hd) }, .bfloat16);
            const v_bhsd = try scratch.allocTensor(&.{ 1, @intCast(hkv), 1, @intCast(hd) }, .bfloat16);
            const q_gate = try scratch.allocTensor(&.{ 1, @intCast(hq), @intCast(hd) }, .bfloat16);
            const qsa_k_raw = try scratch.allocTensor(&.{ 1, @intCast(qsa_hd) }, .bfloat16);
            var attn_cache: linear_dispatch.ActCache = .{};
            var qkvi_buf_opt: ?qs.Tensor = null;

            if (can_joined_prep) {
                const qkvi_buf = try scratch.allocTensor(&.{ 1, 9856 }, .bfloat16);
                qkvi_buf_opt = qkvi_buf;
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, f.joined_qkvi.?, qkvi_buf, &attn_cache, lin_sc_h);
                enc.memoryBarrierBuffers();

                const ang = try viewAs(try host.mtp_angles.advanceBytes(di * 64 * 4), &.{ 1, 64 }, .float32);
                _ = try turbonax_qsa.encodeAttnPrepJoinedKrawIdxQ(dev, pcache, enc, .{
                    .j_all = qkvi_buf,
                    .qw = f.q_norm,
                    .kw = f.k_norm,
                    .iqw = f.idx_q_norm,
                    .angles = ang,
                    .oq = q_rot,
                    .ok = k_rot,
                    .ov = v_bhsd,
                    .ok_raw = qsa_k_raw,
                    .oq_idx = qsa_q_rot,
                    .eps = cfg.rms_norm_eps,
                });
                enc.memoryBarrierBuffers();
            } else {
                const q_full = try scratch.allocTensor(&.{ 1, q_tot * 2 }, .bfloat16);
                const q_raw = try scratch.allocTensor(&.{ 1, @intCast(hq), @intCast(hd) }, .bfloat16);
                const q_norm = try scratch.allocTensor(&.{ 1, @intCast(hq), @intCast(hd) }, .bfloat16);
                const k_raw = try scratch.allocTensor(&.{ 1, @intCast(hkv), @intCast(hd) }, .bfloat16);
                const k_norm = try scratch.allocTensor(&.{ 1, @intCast(hkv), @intCast(hd) }, .bfloat16);
                const v_raw = try scratch.allocTensor(&.{ 1, @intCast(hkv), @intCast(hd) }, .bfloat16);
                const qsa_qk = try scratch.allocTensor(&.{ 1, qsa_qk_dim }, .bfloat16);
                const qsa_q_raw = try scratch.allocTensor(&.{ 1, qsa_q_dim }, .bfloat16);
                const qsa_q_norm = try scratch.allocTensor(&.{ 1, qsa_q_dim }, .bfloat16);

                const use_oq4e_g4 = active_route == .oq4e and
                    h_u32 >= 256 and (h_u32 % 256) == 0 and
                    model_weights.isAffineQ8G64(f.q_proj) and
                    model_weights.isAffineQ8G64(f.k_proj) and
                    model_weights.isAffineQ8G64(f.v_proj) and
                    model_weights.isAffineQ8G64(f.idx_qk);
                if (use_oq4e_g4) {
                    _ = try turbonax_nax_bf16.row_exact_qmv.encodeGroup4Q8G64(dev, pcache, enc, .{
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

                try qs.ops.stridedSliceCopyBf16(dev, pcache, enc, q_full, q_raw, hq, 2, 0, 1, hd);
                try qs.ops.stridedSliceCopyBf16(dev, pcache, enc, q_full, q_gate, hq, 2, 1, 1, hd);
                try qs.ops.stridedSliceCopyBf16(dev, pcache, enc, qsa_qk, qsa_q_raw, 1, qsa_nh + 1, 0, qsa_nh, qsa_hd);
                try qs.ops.stridedSliceCopyBf16(dev, pcache, enc, qsa_qk, qsa_k_raw, 1, qsa_nh + 1, qsa_nh, 1, qsa_hd);
                enc.memoryBarrierBuffers();

                try qs.ops.rmsNorm(dev, pcache, enc, try viewAs(q_raw, &.{ @intCast(hq), @intCast(hd) }, .bfloat16), f.q_norm, try viewAs(q_norm, &.{ @intCast(hq), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                try qs.ops.rmsNorm(dev, pcache, enc, try viewAs(k_raw, &.{ @intCast(hkv), @intCast(hd) }, .bfloat16), f.k_norm, try viewAs(k_norm, &.{ @intCast(hkv), @intCast(hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                try qs.ops.rmsNorm(dev, pcache, enc, try viewAs(qsa_q_raw, &.{ @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16), f.idx_q_norm, try viewAs(qsa_q_norm, &.{ @intCast(qsa_nh), @intCast(qsa_hd) }, .bfloat16), cfg.rms_norm_eps, .fast_lossless);
                enc.memoryBarrierBuffers();

                try qs.ops.rope(dev, pcache, enc, viewBhsdFromMhd(q_norm, 1, @intCast(hq), @intCast(hd)), q_rot, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(abs_pos), .mlx);
                try qs.ops.rope(dev, pcache, enc, viewBhsdFromMhd(k_norm, 1, @intCast(hkv), @intCast(hd)), k_rot, rotary_dim, false, cfg.rope_theta, 1.0, @intCast(abs_pos), .mlx);
                try qs.ops.rope(dev, pcache, enc, viewBhsdFromMhd(qsa_q_norm, 1, @intCast(qsa_nh), @intCast(qsa_hd)), qsa_q_rot, @min(rotary_dim, qsa_hd), false, cfg.rope_theta, 1.0, @intCast(abs_pos), .mlx);
                try qs.ops.copyStrided(dev, pcache, enc, viewBhsdFromMhd(v_raw, 1, @intCast(hkv), @intCast(hd)), v_bhsd);
                enc.memoryBarrierBuffers();
            }

            if (!use_sparse) {
                // Zero-copy dense KV: write into dead suffix `mtp_st.{k,v}_cache[live_len + d_idx]`
                // (never mutates `0..live_len-1` or `head_seq_offset`) and mirror `d_idx` to `draft_{k,v,kraw}`
                // only when needed by `encodeMtpCommit` (`d_idx == 0`) or a later sparse step.
                try qs.ops.kvAppendPairBf16(dev, pcache, enc, k_rot, v_bhsd, mtp_st.k_cache, mtp_st.v_cache, live_len + d_idx);
                if (need_draft_overlay) {
                    try qs.ops.kvAppendPairBf16(dev, pcache, enc, k_rot, v_bhsd, mtp_st.draft_k, mtp_st.draft_v, d_idx);
                    try qs.ops.copyStrided(dev, pcache, enc, qsa_k_raw, draft_kraw_dst);
                }
            } else {
                try qs.ops.kvAppendPairBf16(dev, pcache, enc, k_rot, v_bhsd, mtp_st.draft_k, mtp_st.draft_v, d_idx);
                try qs.ops.copyStrided(dev, pcache, enc, qsa_k_raw, draft_kraw_dst);
            }
            enc.memoryBarrierBuffers();

            const attn_sdpa = try scratch.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(hd) }, .bfloat16);
            if (use_sparse) {
                const nb_hist: u32 = mtp_st.qsa_nb_cached;
                const nb_tot: u32 = nb_hist + n_extra_blk;
                const scores_f32 = try scratch.allocTensor(&.{ 1, 1, @intCast(nb_tot) }, .float32);
                if (n_extra_blk == 0) {
                    _ = try turbonax_qsa.encodeScoreDecode(dev, pcache, enc, .{
                        .q = qsa_q_rot,
                        .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                        .out = scores_f32,
                    });
                } else {
                    const gids = try viewAs(host.mtp_gids, &.{@intCast(n_extra_blk * qsa_blk_sz)}, .int32);
                    const vflags = try viewAs(host.mtp_vflags, &.{@intCast(n_extra_blk)}, .int32);
                    _ = try turbonax_qsa.encodeScoreDecodeExtra(dev, pcache, enc, .{
                        .q = qsa_q_rot,
                        .pool = try viewAs(mtp_st.qsa_k_pool, &.{ 1, @intCast(nb_hist), 128 }, .bfloat16),
                        .tail = try viewAs(mtp_st.qsa_k_raw_tail, &.{ 1, @intCast(@max(mtp_st.qsa_tail_len, 1)), 128 }, .bfloat16),
                        .kraw = try viewAs(mtp_st.draft_kraw, &.{ 1, @intCast(n_ovlp), 128 }, .bfloat16),
                        .knorm = f.idx_k_norm,
                        .gids = gids,
                        .vflags = vflags,
                        .out = scores_f32,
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

                const block_topk: u32 = @max(cfg.qsa.budget / qsa_blk_sz, 1);
                const ids_1 = try scratch.allocTensor(&.{ 1, 1, @intCast(block_topk) }, .int32);
                _ = try turbonax_qsa.encodeSelectPacked(dev, pcache, enc, .{
                    .scores = scores_f32,
                    .ids = ids_1,
                    .q_offset = @intCast(total_kv - 1),
                    .ratio = qsa_blk_sz,
                    .policy = .f32_t512_k512_d11,
                });
                enc.memoryBarrierBuffers();

                const kb_eff = @min(block_topk, nb_tot);
                const ancb_1 = try viewAs(try host.mtp_ancb.advanceBytes(di * 4), &.{1}, .uint32);
                const tree_plan = try turbonax_qsa.QsaDecodeTreeSplitPlan.init(
                    live_len,
                    1,
                    n_ovlp,
                    nb_tot,
                    true,
                    kb_eff,
                    qsa_blk_sz,
                );
                const pacc = try scratch.allocTensor(&.{ 1, 16, @intCast(tree_plan.n_splits), 256 }, .float32);
                const pml = try scratch.allocTensor(&.{ 1, 16, @intCast(tree_plan.n_splits), 2 }, .float32);

                _ = try turbonax_qsa.encodeDecodePartsTree(dev, pcache, enc, .{
                    .q = q_rot,
                    .k = mtp_st.k_cache,
                    .v = mtp_st.v_cache,
                    .nk = mtp_st.draft_k,
                    .nv = mtp_st.draft_v,
                    .blocks = ids_1,
                    .ancb = ancb_1,
                    .pacc = pacc,
                    .pml = pml,
                    .scale = sdpa_scale,
                    .plan = tree_plan,
                });
                enc.memoryBarrierBuffers();
                _ = try turbonax_qsa.encodeDecodeMergeTree(dev, pcache, enc, .{
                    .pacc = pacc,
                    .pml = pml,
                    .out = attn_sdpa,
                    .plan = tree_plan,
                });
            } else {
                var k_act = mtp_st.k_cache;
                k_act.shape[2] = @intCast(total_kv);
                var v_act = mtp_st.v_cache;
                v_act.shape[2] = @intCast(total_kv);
                try qs.ops.sdpa(dev, pcache, enc, q_rot, k_act, v_act, attn_sdpa, sdpa_scale, true, total_kv - 1, .mlx);
            }
            enc.memoryBarrierBuffers();

            // Output gate * attn_out -> o_proj
            const lin_sc_attn: linear_dispatch.LinearScratch = if (f.o_proj == .hint8) .{
                .rot_bf16 = try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16),
                .quant_i8 = try scratch.allocTensor(&.{ 1, q_tot }, .int8),
                .quant_s = try scratch.allocTensor(&.{ n_blks_q, 1 }, .float32),
            } else .{};
            if (can_joined_prep and f.o_proj == .hint8) {
                const x_rot = lin_sc_attn.rot_bf16.?;
                _ = try turbonax_qsa.encodeAttnGateMulRot(dev, pcache, enc, .{
                    .attn_out = attn_sdpa,
                    .q_proj = qkvi_buf_opt.?,
                    .x_rot = x_rot,
                });
                enc.memoryBarrierBuffers();
                var o_cache: linear_dispatch.ActCache = .{ .x_rot_bf16 = x_rot };
                try linear_dispatch.encodeLinear(dev, pcache, enc, x_rot, f.o_proj, br_out, &o_cache, lin_sc_attn);
            } else {
                const attn_mhd = try scratch.allocTensor(&.{ 1, @intCast(hq), @intCast(hd) }, .bfloat16);
                const attn_gated = try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16);
                if (can_joined_prep) {
                    try qs.ops.stridedSliceCopyBf16(
                        dev,
                        pcache,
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
                try qs.ops.copyStrided(dev, pcache, enc, viewMhdFromBhsd(attn_sdpa, 1, @intCast(hq), @intCast(hd)), attn_mhd);
                enc.memoryBarrierBuffers();
                const attn_2d = try viewAs(attn_mhd, &.{ 1, q_tot }, .bfloat16);
                const gate_2d = try viewAs(q_gate, &.{ 1, q_tot }, .bfloat16);
                if (active_route == .oq4e and weights.sigtab_bf16 != null) {
                    _ = try turbonax_nax_bf16.sigtab_gates.encodeSigmoidGateMul(dev, pcache, enc, .{
                        .x = attn_2d,
                        .gate = gate_2d,
                        .sigtab = weights.sigtab_bf16.?,
                        .y_out = attn_gated,
                        .group_size = 1,
                    });
                } else {
                    const sig_g = try scratch.allocTensor(&.{ 1, q_tot }, .bfloat16);
                    try qs.ops.sigmoid(dev, pcache, enc, gate_2d, sig_g, .mlx);
                    enc.memoryBarrierBuffers();
                    try qs.ops.elemwiseBf16(dev, pcache, enc, attn_2d, sig_g, attn_gated, .mul);
                }
                enc.memoryBarrierBuffers();
                if (active_route == .oq4e and model_weights.isAffineQ8G64(f.o_proj) and q_tot >= 256 and @mod(q_tot, 256) == 0) {
                    _ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(dev, pcache, enc, .{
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
        try qs.ops.copyStrided(dev, pcache, enc, try viewAs(h_nxt, &.{ 1, kh }, .bfloat16), mtp_st.draft_stream);

        // 6 & 7. Shared trunk LM head + greedy argmax -> writes drafted token directly to `draft_ids_gpu[d_idx + 1]`!
        if (weights.lm_head == .hint8 and weights.lm_head_q2 != null) {
            const q2 = weights.lm_head_q2.?;
            const num_tgs: i32 = @intCast(if (q2.k_dim <= 2048)
                turbonax_nax_int8.q2_lm_head.numTgsForGemv(q2.vocab)
            else
                turbonax_nax_int8.q2_lm_head.numTgsForNaxSmallM(q2.vocab));
            const dst_id = try viewAs(try host.draft_ids_gpu.advanceBytes((di + 1) * 4), &.{1}, .int32);
            try forward_dataflow.encodeQ2LmHeadGreedyArgmax(
                dev,
                pcache,
                enc,
                mixed,
                weights.lm_head.hint8,
                q2,
                dst_id,
                host.nonfinite_flag,
                .{
                    .x_rot_f16 = try scratch.allocTensor(&.{ 1, @intCast(q2.k_dim) }, .float16),
                    .out_v = try scratch.allocTensor(&.{ 1, num_tgs, 4 }, .float32),
                    .out_i = try scratch.allocTensor(&.{ 1, num_tgs, 4 }, .int32),
                    .out_max = try scratch.allocTensor(&.{ 1, num_tgs }, .float32),
                    .out_sum = try scratch.allocTensor(&.{ 1, num_tgs }, .float32),
                    .top_lps = try scratch.allocTensor(&.{1}, .float32),
                    .part_val = host.part_val,
                    .part_idx = host.part_idx,
                },
            );
            enc.memoryBarrierBuffers();
        } else if (active_route == .oq4e and model_weights.isAffineQ6G64(weights.lm_head) and weights.lm_head_q2 != null) {
            const q2 = weights.lm_head_q2.?;
            const num_tgs: i32 = @intCast(if (q2.k_dim <= 2048)
                turbonax_nax_int8.q2_lm_head.numTgsForGemv(q2.vocab)
            else
                turbonax_nax_int8.q2_lm_head.numTgsForNaxSmallM(q2.vocab));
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
                    .x_rot_f16 = try scratch.allocTensor(&.{ 1, @intCast(q2.k_dim) }, .float16),
                    .out_v = try scratch.allocTensor(&.{ 1, num_tgs, 4 }, .float32),
                    .out_i = try scratch.allocTensor(&.{ 1, num_tgs, 4 }, .int32),
                    .part_val = host.part_val,
                    .part_idx = host.part_idx,
                },
            );
            enc.memoryBarrierBuffers();
        } else {
            if (active_route == .hint8 and weights.lm_head == .hint8) {
                try forward_dataflow.guardSlowFallback(.lm_head_spec_no_q2, cfg, null, 1, active_route, "draft_full_hint8_lm_head");
            }
            var lm_cache: linear_dispatch.ActCache = .{};
            const oq4e_q6_direct_f32 = active_route == .oq4e and
                model_weights.isAffineQ6G64(weights.lm_head) and
                h_u32 >= 256 and @mod(h_u32, 256) == 0;
            const lm_direct_f32 = weights.lm_head == .hint8 and
                turbonax_nax_int8.dispatch.isServedLmHeadShape(@intCast(vocab), h_u32);
            if (oq4e_q6_direct_f32) {
                try forward_dataflow.encodeOq4eLmHeadDecode(dev, pcache, enc, mixed, weights.lm_head, logits_f32_row0);
            } else if (lm_direct_f32) {
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, weights.lm_head, logits_f32_row0, &lm_cache, lin_sc_h);
            } else {
                const logits_bf16 = try scratch.allocTensor(&.{ 1, vocab }, .bfloat16);
                try linear_dispatch.encodeLinear(dev, pcache, enc, mixed, weights.lm_head, logits_bf16, &lm_cache, lin_sc_h);
                enc.memoryBarrierBuffers();
                try qs.ops.cast(dev, pcache, enc, logits_bf16, logits_f32_row0);
            }
            enc.memoryBarrierBuffers();

            _ = try qwen4_model.dispatch.encodeArgmaxFiniteF32(dev, pcache, enc, .{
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
    ctx: *qs.Context,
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
        &ctx.pipelines,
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

    const live_len: u32 = mtp_st.head_seq_offset;
    const pos_base: u32 = if (mtp_st.head_pos_base >= 0) @intCast(mtp_st.head_pos_base) else 1;
    mtp_st.draft_pos0 = pos_base + live_len;
    mtp_st.draft_k0_valid = true;

    const ids_s = host.draft_ids_gpu.hostSlice(i32) orelse return error.InvalidShape;
    for (0..n_draft) |di| {
        out_draft_tokens[di] = @intCast(ids_s[1 + di]);
    }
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
    pcache: *qs.PipelineCache,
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

    // 1. Commit position `base_pos` (`verified_tokens[0]`): reuse draft step 0's cached K/V/kraw if valid!
    if (cur.draft_k0_valid and cur.draft_pos0 == base_pos) {
        var k0 = mtp_st.draft_k;
        k0.shape[2] = 1;
        var v0 = mtp_st.draft_v;
        v0.shape[2] = 1;
        const kr0 = try viewAs(mtp_st.draft_kraw, &.{ 1, @intCast(qsa_hd) }, .bfloat16);
        try qs.ops.kvAppendPairBf16(dev, pcache, enc, k0, v0, mtp_st.k_cache, mtp_st.v_cache, cur.head_seq_offset);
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
        );
        qsa_offs_cursor += @intCast(cur.qsa_nb_cached - nb_before);
    }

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
        );
    }

    // 3. Save `verify_h_stream[accepted]` as the new `mtp_st.last_stream` at `base_pos + accepted`.
    const last_off_b: usize = @as(usize, accepted) * @as(usize, @intCast(kh)) * 2;
    const last_row = try viewAs(try verify_h_stream.advanceBytes(last_off_b), &.{ 1, kh }, .bfloat16);
    try qs.ops.copyStrided(dev, pcache, enc, last_row, mtp_st.last_stream);
    enc.memoryBarrierBuffers();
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
        encodeObserveTrunk(dev, &pcache, &enc, &sc_cur, host, &weights, &mtp_w, cfg, .hint8, mtp_st_ro, h_stream, &toks, 0),
    );
    try testing.expectEqual(before, mtp_st.cursorState());

    // Position gap error in `encodeMtpCommit` (when draft_k0_valid doesn't match base_pos) also leaves `mtp_st` untouched.
    try testing.expectError(
        error.MtpPositionGap,
        encodeMtpCommit(dev, &pcache, &enc, &sc_cur, host, &weights, &mtp_w, cfg, mtp_st_ro, 0, toks[0..1], h_stream, 99),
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
        encodeMtpDraftChain(dev, &pcache, &enc, &sc_cur, host, &weights, &mtp_w, cfg, .oq4e, &mtp_st, logits_row0, 4),
    );
    try testing.expectEqual(@as(u32, 14), mtp_st.head_seq_offset);
}
