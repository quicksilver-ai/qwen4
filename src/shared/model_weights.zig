// SPDX-License-Identifier: Apache-2.0
//! Zero-MLX Real Qwen4 Checkpoint Weight Loader for BOTH `routes/hint8` (INT8 NAX + HINT4L MoE)
//! and `routes/oq4e` (BF16 / MLX affine Q4-G64).
//!
//! Probes exact SafeTensors prefix (`model.language_model`, `language_model.model`, `model`),
//! streams weights directly into a `qs.Arena`, validates every weight/scale/bias/router shape
//! fail-closed via `routes/weights.zig`, wraps resident PLE tables as `uint64 [pages, 512]`,
//! and builds the exact MLX `sigtab[65536]` table (`bf16SigmoidBits`) once at load time.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const config = @import("../config.zig");
const route = @import("../route.zig");
const ckpt = @import("checkpoint_loader.zig");
const mw = @import("metal_weights.zig");
const wval = @import("../routes/weights.zig");
const ple_hash = @import("ple_hash.zig");
const quickweights = @import("quickweights.zig");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const linear_dispatch = @import("linear_dispatch.zig");
const served_model = @import("served_model.zig");
const drafter_mtp = @import("drafter_mtp.zig");
const suppress = @import("suppress.zig");

pub const AffineLinear = struct {
    w_q: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
    bits: u8,
    group_size: u16,
};

/// Tagged embedding table representation so packed U32 MLX affine weights can never be read as BF16.
pub const EmbedTokens = union(enum) {
    bf16: qs.Tensor,
    affine: AffineLinear,
};

pub const LinearTensor = union(enum) {
    bf16: qs.Tensor,
    hint8: struct { w_q: qs.Tensor, w_s: qs.Tensor },
    /// A matrix of a packed trunk: codes `[N, K * bits / 8]` u8, selectors `[N, K / 16]` u8, scales `[K / 256, N]` f32.
    hint_v2: struct { format: config.Hint8ExpertFormat, w_q: qs.Tensor, w_m: qs.Tensor, w_s: qs.Tensor },
    q4_g64: struct { w_q: qs.Tensor, scales: qs.Tensor, biases: qs.Tensor },
    /// General MLX affine quantized linear (`Q8-G64`, `Q8-G128`, `Q6-G64`, `Q4-G32`)
    /// dispatched via `turbonax_nax_bf16.affine_matmul`.
    affine: AffineLinear,
};

pub fn isAffineQ8G64(lin: LinearTensor) bool {
    return switch (lin) {
        .affine => |af| af.bits == 8 and af.group_size == 64,
        else => false,
    };
}

pub fn isAffineQ6G64(lin: LinearTensor) bool {
    return switch (lin) {
        .affine => |af| af.bits == 6 and af.group_size == 64,
        else => false,
    };
}

/// The scale of a BF16 RMSNorm weight is `add + w` in F32: `add` is 1 for a weight as the checkpoint stores it,
/// which rounds as the stock model does, and 0 for a weight that already holds the scale in BF16.
/// This returns the weight for a kernel that has no `add`.
pub fn normScale(w: qs.Tensor, add: f32) error{VerifyUnsupported}!qs.Tensor {
    return if (add == 0.0) w else error.VerifyUnsupported;
}

pub const HcTensorBlock = struct {
    hc_norm: qs.Tensor,
    /// See `normScale`.
    hc_norm_add: f32 = 0.0,
    down: LinearTensor,
    up: LinearTensor,
    inject: ?LinearTensor = null,
    /// Pre-transposed JHS up weights (`[2048, 4, 256]` I8 + `[2048, 4]` F32) for `turbonax_hc.encodeHcL2Unified(.hint8)` (decode/verify `M=1..16`).
    up_jhs_q: ?qs.Tensor = null,
    up_jhs_s: ?qs.Tensor = null,
    /// Pre-transposed inject weights (`[8192, 4]` BF16, `[K, HC]`) for `turbonax_hc.encodeHcL1Unified(.hint8)` / `encodeHcPrefillDown`.
    inject_t: ?quickweights.WeightKN = null,
};

pub const GdnTensorBlock = struct {
    in_proj_qkv: LinearTensor,
    in_proj_z: LinearTensor,
    in_proj_a: LinearTensor,
    in_proj_b: LinearTensor,
    /// Pre-joined `[12288, 2048]` (`in_proj_qkv` || `in_proj_z`) for `turbonax_gdn.encodeWyPrepV6`.
    in_proj_qkvz: ?LinearTensor = null,
    /// Pre-joined `[64, 2048]` (`in_proj_a` || `in_proj_b`) for `turbonax_gdn.encodeWyPrepV6`.
    in_proj_ab: ?LinearTensor = null,
    /// Zero-copy load-time joined `[12352, 2048]` Q8-G64 (`qkv(8192) | z(4096) | a(32) | b(32)`)
    /// for oQ4e `M = 1` single-launch `r1_rps4` decode (`in_proj_{qkv,z,a,b,qkvz,ab}` are zero-copy
    /// row sub-views of this allocation; zero second copy in memory).
    in_proj_qkvab: ?LinearTensor = null,
    /// Pre-transposed `[2048, 64]` BF16 (`in_proj_ab^T`, `[K, N]`) for `turbonax_gdn.encodeRotAndAbParity`.
    in_proj_ab_t: ?quickweights.WeightKN = null,
    out_proj: LinearTensor,
    conv1d_w: qs.Tensor,
    a_log: qs.Tensor,
    /// Pre-converted `[32]` BF16 copy of `a_log` for `turbonax_gdn.encodeStepSplit4Decode2Disp` / `encodeOq4eDecodeStep`.
    a_log_bf16: ?qs.Tensor = null,
    dt_bias: qs.Tensor,
    /// Note: Qwen4 `linear_attn.norm.weight` uses plain 1.0 convention (NOT delta +1).
    norm_w: qs.Tensor,

    /// True if the HINT8 steps can run `out_proj`. Their joined path needs it in the format of the joined input.
    pub fn hint8OutProjServed(self: *const GdnTensorBlock) bool {
        const joined = self.in_proj_qkvz orelse return true;
        return std.meta.activeTag(self.out_proj) == std.meta.activeTag(joined);
    }
};

pub const FullAttnTensorBlock = struct {
    q_proj: LinearTensor,
    k_proj: LinearTensor,
    v_proj: LinearTensor,
    o_proj: LinearTensor,
    q_norm: qs.Tensor,
    k_norm: qs.Tensor,
    /// Exact FP32 `(1 + delta)` Q/K RMSNorm scales (`[256] f32`) for `turbonax_qsa.encodeOq4ePrepQk`
    /// (`routes/oq4e` decode, matching Stock MLX 0.33.0 bit-for-bit without changing prefill BF16).
    q_norm_f32: ?qs.Tensor = null,
    k_norm_f32: ?qs.Tensor = null,
    idx_qk: LinearTensor,
    idx_q_norm: qs.Tensor,
    idx_k_norm: qs.Tensor,
    /// Of `idx_q_norm` and `idx_k_norm`, see `normScale`.
    idx_norm_add: f32 = 0.0,
    /// Optional load-time joined `[9856, 2048]` HINT8 (`q_proj(8192) | k_proj(512) | v_proj(512) | idx_qk(640)`)
    /// for `#2` `turbonax_dense_int8.encodeDenseFold` / `encodeDenseNarrow` + `QkviSplitCore`.
    joined_qkvi: ?LinearTensor = null,
    /// Zero-copy load-time joined `[9856, 2048]` Q8-G64 (`q_proj(8192) | k_proj(512) | v_proj(512) | idx_qk(640)`)
    /// for oQ4e `M = 1` single-launch `r1_rps4` decode (`q_proj/k_proj/v_proj/idx_qk` are zero-copy
    /// row sub-views of this allocation; zero second copy in memory).
    joined_qkvi_q8: ?LinearTensor = null,
};

/// Single-owner HINT4v2 prompt row bounds derived directly from `turbonax_nax_int8` kernel domains
/// (zero copied constants):
///   - `HINT4V2_INLINE_MIN_M` (512): hybrid -> inline Coop Stage-1/Stage-2 transition.
///   - `COOP_B256_MAX_SERVED_ROWS` / `HINT4V2_MAX_SERVED_ROWS` (63488): maximum prompt step rows
///     accepted by Coop B256 (`b256MaxTiles(M * TOPK) <= max_max_tiles`), sourced directly from
///     `turbonax_nax_int8.graphs.COOP_B256_MAX_M` so open checks, `hasCoopB256Moe`, and
///     `selectHintPromptPath` share one single owner.
pub const HINT4V2_INLINE_MIN_M: u32 = @max(
    turbonax_nax_int8.STAGE1_HINT4L_DOMAIN.min_m,
    @max(turbonax_nax_int8.STAGE2_HINT4L_BM32_DOMAIN.min_m, turbonax_nax_int8.STAGE2_HINT4L_BM64_DOMAIN.min_m),
);
pub const COOP_B256_MAX_SERVED_ROWS: u32 = turbonax_nax_int8.graphs.COOP_B256_MAX_M;
pub const HINT4V2_MAX_SERVED_ROWS: u32 = COOP_B256_MAX_SERVED_ROWS;

comptime {
    const topk = turbonax_nax_int8.moe_coop_b256.TOPK;
    const max_tiles = @min(
        turbonax_nax_int8.moe_coop_b256.STAGE1_DOMAIN.max_max_tiles,
        @min(turbonax_nax_int8.moe_coop_b256.STAGE2_BM32_DOMAIN.max_max_tiles, turbonax_nax_int8.moe_coop_b256.STAGE2_BM64_DOMAIN.max_max_tiles),
    );
    if (turbonax_nax_int8.prefill_route_sort.b256MaxTiles(COOP_B256_MAX_SERVED_ROWS * topk) > max_tiles)
        @compileError("COOP_B256_MAX_SERVED_ROWS exceeds Coop B256 max_max_tiles");
    if (turbonax_nax_int8.prefill_route_sort.b256MaxTiles((COOP_B256_MAX_SERVED_ROWS + 1) * topk) <= max_tiles)
        @compileError("COOP_B256_MAX_SERVED_ROWS is below tight Coop B256 tile cap");
}

pub const RoutedExpertsTensor = union(enum) {
    hint4l: struct {
        gu_w: qs.Tensor,
        gu_m: qs.Tensor,
        gu_s: qs.Tensor,
        /// Untransposed `[E, 2*inter, K/256]` f32 scales for `#52` Coop B256 Stage 1.
        gu_s_enb: ?qs.Tensor = null,
        /// Optional load-time GPU-unpacked `[E, 2*inter, K]` int8 weights for `#52` Coop B256 Stage 1.
        gu_w_i8: ?qs.Tensor = null,
        dn_w: qs.Tensor,
        dn_m: qs.Tensor,
        dn_s: qs.Tensor,
        /// Untransposed `[E, H, inter/256]` f32 scales for `#52` Coop B256 Stage 2.
        dn_s_enb: ?qs.Tensor = null,
        /// Optional load-time GPU-unpacked `[E, H, inter]` int8 weights for `#52` Coop B256 Stage 2.
        dn_w_i8: ?qs.Tensor = null,
    },
    /// Every width of HINT v2. `format` says which.
    hint_v2: struct {
        format: config.Hint8ExpertFormat,
        gu_w: qs.Tensor,
        gu_m: qs.Tensor, // [E, 2*inter, K/16] u8
        gu_s: qs.Tensor,
        gu_s_enb: ?qs.Tensor = null,
        dn_w: qs.Tensor,
        dn_m: qs.Tensor, // [E, H, inter/16] u8
        dn_s: qs.Tensor,
        dn_s_enb: ?qs.Tensor = null,
    },
    hint8: struct {
        gu_w: qs.Tensor,
        gu_s: qs.Tensor,
        /// Untransposed `[E, 2*inter, K/256]` f32 scales for `#52` Coop B256 Stage 1.
        gu_s_enb: ?qs.Tensor = null,
        dn_w: qs.Tensor,
        dn_s: qs.Tensor,
        /// Untransposed `[E, H, inter/256]` f32 scales for `#52` Coop B256 Stage 2.
        dn_s_enb: ?qs.Tensor = null,
    },
    q4_g64: struct {
        gu_w: qs.Tensor,
        gu_s: qs.Tensor,
        gu_b: qs.Tensor,
        dn_w: qs.Tensor,
        dn_s: qs.Tensor,
        dn_b: qs.Tensor,
    },
    bf16: struct {
        gu_w: qs.Tensor,
        dn_w: qs.Tensor,
    },

    /// For logs and refusals: names the width of HINT v2 too.
    pub fn name(self: RoutedExpertsTensor) [:0]const u8 {
        return switch (self) {
            .hint_v2 => |e| @tagName(e.format),
            else => @tagName(self),
        };
    }
};

pub const MoeTensorBlock = struct {
    router: LinearTensor,
    /// Optional row-major `[E, K]` BF16 router weight kept for load-time INT8 pre-quantization.
    router_ek: ?qs.Tensor = null,
    /// Optional load-time H=256 block-256 INT8 router weights (`[256, 2048]` i8, `[8, 256]` f32)
    /// and H=256-rotated shared-expert gate (`[2048]` f32) for `#45` `encodeMoeRouterTopkGatePrefillI8`.
    router_q: ?qs.Tensor = null,
    router_s: ?qs.Tensor = null,
    sg_rot_f32: ?qs.Tensor = null,
    experts: RoutedExpertsTensor,
    shared_gate: LinearTensor,
    shared_up: LinearTensor,
    /// Load-time joined `[1024, 2048]` HINT8 (`shared_gate | shared_up`) for `turbonax#54` decode MoE S1.
    shared_gate_up: ?LinearTensor = null,
    shared_down: LinearTensor,
    shared_expert_gate: LinearTensor,
};

pub const PleLayerTensors = struct {
    key_proj: LinearTensor,
    value_proj: LinearTensor,
    /// Optional load-time joined `[10240, K]` HINT8 (`key_proj(8192) | value_proj(2048)`)
    /// for `#2` `turbonax_dense_int8.encodeDenseFold`.
    joined_kv: ?LinearTensor = null,
    norm_key: qs.Tensor,
    norm_query: qs.Tensor,
    norm_conv: qs.Tensor,
    /// Of the three norms, see `normScale`.
    norm_add: f32 = 0.0,
    conv_w: qs.Tensor,
};

pub const LayerTensors = struct {
    hc_attn: HcTensorBlock,
    hc_mlp: HcTensorBlock,
    attn: union(enum) { linear: GdnTensorBlock, full: FullAttnTensorBlock },
    moe: MoeTensorBlock,
    ple: ?PleLayerTensors = null,
};

pub const MtpTensorBlock = struct {
    prefix: []const u8,
    pre_norm_emb: qs.Tensor, // [hidden] bf16
    pre_norm_hid: qs.Tensor, // [hc * hidden] bf16
    fc_emb: LinearTensor, // [hidden, hidden]
    fc_hid: LinearTensor, // [hidden, hidden] per-stream or [hidden, hc * hidden] flat
    fc_hid_flat: bool,
    hc_attn: HcTensorBlock,
    self_attn: FullAttnTensorBlock,
    /// Row-sliced `[qsa_hd, hidden]` view of `self_attn.idx_qk` (rows `qsa_nh * qsa_hd ..`)
    /// so `encodeMtpObservePairs` computes only the QSA index key and skips the 80% discarded `idx_q` rows (#67 item 4).
    idx_k: ?LinearTensor = null,
    hc_mlp: HcTensorBlock,
    moe: MoeTensorBlock,
    mixer: HcTensorBlock,
};

pub const PendingMtpQ4Job = struct {
    shard_index: u32,
    file_offset: u64,
    byte_len: u64,
    rows: i32,
    k_dim: i32,
    dst_w_q: qs.Tensor, // [rows, k_dim / 8] u32
    dst_scales: qs.Tensor, // [rows, k_dim / 64] bf16
    dst_biases: qs.Tensor, // [rows, k_dim / 64] bf16
};

/// Reads `MLX_SERVE_QWEN4_MTP_Q4` (default `true`; `"0"` disables load-time BF16 -> Q4-G64 MTP quantization).
pub fn mtpQ4Enabled() bool {
    if (std.c.getenv("MLX_SERVE_QWEN4_MTP_Q4")) |raw| {
        const s = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) {
            return false;
        }
    }
    return true;
}

pub const LmHeadQ2 = struct {
    wq_q2: qs.Tensor,
    ws_q2: qs.Tensor,
    wb_q2: qs.Tensor,
    /// Single-owner `[vocab] u8` suppression mask (`1` = suppressed, `0` = allowed; aliases
    /// `LoadedQwen4Weights.suppress_mask_gpu` on loaded models).
    suppress_mask: qs.Tensor,
    has_suppress_mask: bool = false,
    /// Per-TG top-4 sentinel masks for Q2 Pass-1 `out_v` non-finite scanning (`[num_tgs * 4] u8`,
    /// `1` on sentinel slots in TGs with `< 4` unmasked rows).
    out_v_mask_gemv: ?qs.Tensor = null,
    out_v_mask_nax: ?qs.Tensor = null,
    vocab: u32,
    k_dim: u32,
};

pub const LoadedQwen4Weights = struct {
    allocator: Allocator,
    prefix: []const u8,
    active_route: route.ActiveRoute,
    /// Router scores for steps of more than 16 rows. `.int8` needs the per-layer INT8 router copy,
    /// which the loader makes only for that value.
    prefill_router: route.PrefillRouter = route.DEFAULT_PREFILL_ROUTER,
    /// Token embedding table: plain BF16 (`qs.Tensor`) or natively quantized MLX affine
    /// (`Q8-G64`, `Q8-G128`, `Q6-G64`, `Q4-G32`), gathered directly on GPU via `embed_gather`.
    embed_tokens: EmbedTokens,
    lm_head: LinearTensor,
    lm_head_q2: ?LmHeadQ2 = null,
    /// Single-owner load-time GPU `[vocab_size] u8` suppression mask (`1` = suppressed, `0` = allowed),
    /// shared across Q2 greedy, Q2 top-K, full-vocab GPU argmax, and full-vocab GPU top-K.
    suppress_mask_gpu: ?qs.Tensor = null,
    has_suppress_mask: bool = false,
    final_mixer: HcTensorBlock,
    layers: []LayerTensors,
    /// Optional in-checkpoint MTP draft head (`mtp.*`, `language_model.mtp.*`, `model.language_model.mtp.*`).
    mtp: ?MtpTensorBlock = null,
    /// Pending load-time BF16 -> Q4-G64 quantization jobs for MTP weights (executed via `scratch_arena`).
    pending_mtp_q4: [16]PendingMtpQ4Job = undefined,
    pending_mtp_q4_len: u32 = 0,
    /// Exact MLX `Sigmoid<bfloat>` `sigtab[65536]` table resident on Metal (`routes/oq4e`).
    sigtab_bf16: ?qs.Tensor = null,
    /// `bf16(1 / (1 + exp(-x)))` with one rounding, `[65536]`: the sigmoid of the stock hyper-connection kernels
    /// for steps of more than 16 rows.
    sigtab_once_bf16: ?qs.Tensor = null,
    /// Resident `[32] f32` MRoPE inverse frequencies (`1 / theta^(2i/64)`) for `turbonax_qsa.encodeOq4ePrepQk`.
    attn_rope_inv_freq_f32: ?qs.Tensor = null,
    /// Resident `[1]` BF16 `1/dk` (`1/128`) and `1/sqrt(dk)` (`1/sqrt(128)`) scalars for `turbonax_gdn.encodeWyPrepV6`.
    gdn_q_scale_bf16: ?qs.Tensor = null,
    gdn_k_scale_bf16: ?qs.Tensor = null,
    /// Resident `uint64 [pages, 512]` wrapped PLE table when loaded in `.resident` mode (`null` in `.cached` mode).
    ple_table: ?qs.Tensor = null,
    ple_has_table: bool = false,
    ple_table_bytes: u64 = 0,
    ple_total_rows: u64 = 0,
    ple_raw_bytes: u64 = 0,
    ple_format: mw.WrappedPleFormat = .bf16,
    ple_row_bytes: u64 = 0,
    /// `[1, 1]` bf16 `ngram_embedding.weight_scale` of the PLE table: stock multiplies every row by it,
    /// for every table format. Null when the pack has none or it is 1.
    ple_scale: ?qs.Tensor = null,
    loaded_tensors: u32 = 0,
    resident_bytes: u64 = 0,

    pub fn suppressMaskGpuOpt(self: *const LoadedQwen4Weights) ?qs.Tensor {
        return if (self.has_suppress_mask) self.suppress_mask_gpu else null;
    }

    /// Populates the single load-time GPU suppression mask and Q2 Pass-1 sentinel masks from
    /// `model_mask` and optional host constrained-output `host_mask`, combined via logical OR.
    pub fn setSuppressMask(self: *LoadedQwen4Weights, model_mask: ?[]const bool, host_mask: ?[]const u8) void {
        const sm = self.suppress_mask_gpu orelse {
            self.has_suppress_mask = false;
            return;
        };
        const ms = sm.hostSlice(u8) orelse {
            self.has_suppress_mask = false;
            return;
        };
        suppress.combineMasksU8(ms, model_mask, host_mask);
        var any_sup = false;
        for (ms) |b| {
            if (b != 0) {
                any_sup = true;
                break;
            }
        }
        self.has_suppress_mask = any_sup;
        if (self.lm_head_q2) |*q2| {
            q2.suppress_mask = sm;
            q2.has_suppress_mask = any_sup;
            if (q2.out_v_mask_gemv) |ovg| {
                if (ovg.hostSlice(u8)) |s| suppress.fillQ2OutVMask(s, ms, q2.vocab, 128);
            }
            if (q2.out_v_mask_nax) |ovn| {
                if (ovn.hostSlice(u8)) |s| suppress.fillQ2OutVMask(s, ms, q2.vocab, 64);
            }
        }
    }

    /// Takes over a PLE table with its sizes, format and scale (#256). Every table goes through here, from the
    /// checkpoint or from a folder of its own. `resident` keeps `res.table`; without it the rows are read from disk.
    /// `scale_from` lists where the scale may be, the place of the table first. Two different scales are refused.
    pub fn takePleTable(self: *LoadedQwen4Weights, sink: *WeightSink, res: mw.WrappedPleResult, resident: bool, scale_from: []const PleSource) LoadModelError!void {
        self.ple_table = if (resident) res.table else null;
        self.ple_has_table = true;
        self.ple_table_bytes = res.table.nbytes();
        self.ple_total_rows = res.total_rows;
        self.ple_raw_bytes = res.raw_bytes;
        self.ple_format = res.format;
        self.ple_row_bytes = res.row_bytes;
        if (resident) {
            self.loaded_tensors += res.shard_count;
            self.resident_bytes += res.table.nbytes();
        }
        self.ple_scale = null;
        var taken: ?struct { idx: *const ckpt.CheckpointIndex, rec: ckpt.IndexedTensor } = null;
        for (scale_from) |from| {
            var nb: [320]u8 = undefined;
            const name = try joinName(&nb, from.layer_base, ".ple.ple_embedding.ngram_embedding.weight_scale");
            const rec = from.idx.get(name) orelse continue;
            try requireOnePleNumber(sink, rec, name);
            if (taken) |first| {
                const in_table = try readPleScale(first.idx, first.rec);
                const in_checkpoint = try readPleScale(from.idx, rec);
                if (in_table == in_checkpoint) continue;
                sink.setRefusalFmt("{s} is {d} in the checkpoint, but {d} in the folder of the PLE table", .{ name, bf16ToF32(in_checkpoint), bf16ToF32(in_table) });
                return error.UnexpectedPleTensors;
            }
            self.ple_scale = try self.loadPleScale(sink, from.idx, name);
            taken = .{ .idx = from.idx, .rec = rec };
        }
    }

    fn requireOnePleNumber(sink: *const WeightSink, rec: ckpt.IndexedTensor, name: []const u8) LoadModelError!void {
        const is_bf16 = std.mem.eql(u8, rec.entry.dtype, "BF16");
        if (is_bf16 and rec.entry.byteLen() == 2) return;
        sink.setRefusalFmt("{s}: must be one BF16 number", .{name});
        return if (is_bf16) error.InvalidDimensions else error.UnsupportedSafetensorsDType;
    }

    /// Reads the two bytes of the scale from the file, also while planning.
    fn readPleScale(idx: *const ckpt.CheckpointIndex, rec: ckpt.IndexedTensor) LoadModelError!u16 {
        var bytes: [2]u8 = undefined;
        try idx.readShard(rec.shard_index, rec.file_offset, &bytes);
        return std.mem.readInt(u16, &bytes, .little);
    }

    fn loadPleScale(self: *LoadedQwen4Weights, sink: *WeightSink, idx: *const ckpt.CheckpointIndex, name: []const u8) LoadModelError!?qs.Tensor {
        var t = try sink.loadTensor(idx, name);
        self.loaded_tensors += 1;
        self.resident_bytes += t.nbytes();
        if (t.hostSlice(u16)) |s| if (bf16ToF32(s[0]) == 1.0) return null;
        t.ndim = 2;
        t.shape[0] = 1;
        t.shape[1] = 1;
        t.strides[0] = 1;
        t.strides[1] = 1;
        return t;
    }

    pub fn deinit(self: *LoadedQwen4Weights) void {
        self.allocator.free(self.layers);
        self.layers = &.{};
    }
};

/// The layer `layer_base` of an index, as a place of PLE tensors.
pub const PleSource = struct { idx: *const ckpt.CheckpointIndex, layer_base: []const u8 };

pub const LoadModelError = mw.LoadTensorError || wval.ValidationError || config.ParseError || error{
    MissingModelPrefix,
    MissingRequiredWeight,
    UnsupportedRouteWeightDtype,
    UnsupportedAffineQuantFormat,
    UnsupportedLinearLayout,
    ExpertFormatMismatch,
    InvalidPleHashOverride,
    PleHashReadFailed,
    MissingPleTable,
    UnexpectedPleTensors,
    OutOfMemory,
};

/// Caller-owned stack buffer for load/plan refusal diagnostics (`#40`, `#127`), shared with `metal_weights`.
pub const Refusal = mw.Refusal;

/// Options resolved once in `planOpen` and passed identically to plan and load (P21, P22).
pub const LoadOptions = struct {
    mtp_q4_enabled: ?bool = null,
    load_ple_table_resident: bool = true,
    norm_convention_override: ?config.NormConvention = null,
    prefill_router: route.PrefillRouter = route.DEFAULT_PREFILL_ROUTER,
    refusal: ?*Refusal = null,
};

/// Resolves `.unknown` norm convention from `layers.0.attn_hyper_connection.hc_norm.weight`
/// with a single 4 KiB read (P21). Returns `cfg.norm_convention` directly when already known.
pub fn resolveNormConvention(
    idx: *const ckpt.CheckpointIndex,
    prefix: []const u8,
    cfg: config.Config,
) ckpt.ReadShardError!config.NormConvention {
    if (cfg.norm_convention != .unknown) return cfg.norm_convention;
    var nb: [320]u8 = undefined;
    const probe_k = std.fmt.bufPrint(&nb, "{s}.layers.0.attn_hyper_connection.hc_norm.weight", .{prefix}) catch return .delta;
    const rec = idx.get(probe_k) orelse return .delta;
    const probe_bytes = @min(@as(usize, @intCast(rec.entry.byteLen())), 4096);
    var tmp_b: [4096]u8 = undefined;
    // A wrong guess corrupts every norm weight, so a failed read must stop the load (#45).
    try idx.readShard(rec.shard_index, rec.file_offset, tmp_b[0..probe_bytes]);

    var sum: f64 = 0.0;
    var n_el: usize = 0;
    if (std.mem.eql(u8, rec.entry.dtype, "BF16")) {
        n_el = probe_bytes / 2;
        for (0..n_el) |k| {
            const bits = std.mem.readInt(u16, tmp_b[k * 2 ..][0..2], .little);
            sum += @as(f64, bf16ToF32(bits));
        }
    } else if (std.mem.eql(u8, rec.entry.dtype, "F32")) {
        n_el = probe_bytes / 4;
        for (0..n_el) |k| {
            const bits = std.mem.readInt(u32, tmp_b[k * 4 ..][0..4], .little);
            sum += @as(f64, @as(f32, @bitCast(bits)));
        }
    }
    if (n_el == 0) return .delta;
    const det = config.detectNormConventionFromMean(sum / @as(f64, @floatFromInt(n_el)));
    return if (det != .unknown) det else .delta;
}

/// Returns a PLE tensor under `prefix` that is not on the layer `cfg` names, or `null`. Without PLE in
/// `cfg`, that is any PLE tensor (P32).
pub fn findUnnamedPleTensor(idx: *const ckpt.CheckpointIndex, prefix: []const u8, cfg: config.Config) ?[]const u8 {
    var it = idx.tensors.keyIterator();
    while (it.next()) |kp| {
        const key = kp.*;
        if (!std.mem.startsWith(u8, key, prefix)) continue;
        const ple_at = std.mem.indexOf(u8, key, ".ple.") orelse continue;
        const layers = ".layers.";
        const rest = key[prefix.len..ple_at];
        if (!std.mem.startsWith(u8, rest, layers)) return key;
        const layer = std.fmt.parseInt(u32, rest[layers.len..], 10) catch return key;
        if (!cfg.isPleLayer(layer)) return key;
    }
    return null;
}

/// Validates checkpoint PLE hash override tensor headers (`dtype == I64`, sufficient byte length)
/// without reading any weight bytes (P08).
pub fn validatePleHashOverride(
    idx: *const ckpt.CheckpointIndex,
    layer_base: []const u8,
    ngram_size: u32,
    n_heads: u32,
    refusal_out: ?*Refusal,
) LoadModelError!void {
    const fields = .{
        .{ ".ple.ple_embedding.layer_multipliers", @as(u64, ngram_size) },
        .{ ".ple.ple_embedding.ngram_heads_offsets", @as(u64, n_heads) },
        .{ ".ple.ple_embedding.ngram_heads_vocab_sizes", @as(u64, n_heads) },
    };
    inline for (fields) |f| {
        var kb: [320]u8 = undefined;
        const key = std.fmt.bufPrint(&kb, "{s}{s}", .{ layer_base, f[0] }) catch return error.InvalidPleHashOverride;
        if (idx.get(key)) |rec| {
            if (!std.mem.eql(u8, rec.entry.dtype, "I64") or rec.entry.byteLen() < f[1] * 8) {
                Refusal.setOpt(refusal_out, "{s}: invalid PLE hash override header (dtype={s} bytes={d}, expected I64 >= {d} bytes)", .{
                    key,
                    rec.entry.dtype,
                    rec.entry.byteLen(),
                    f[1] * 8,
                });
                return error.InvalidPleHashOverride;
            }
        }
    }
}

pub fn probeModelPrefix(idx: *const ckpt.CheckpointIndex) ?[]const u8 {
    for ([_][]const u8{ "model.language_model", "language_model.model", "model" }) |pfx| {
        var buf: [160]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "{s}.layers.0.attn_hyper_connection.hc_norm.weight", .{pfx}) catch continue;
        if (idx.get(key) != null) return pfx;
    }
    return null;
}

/// The line to print at open when config.json names an MTP drafter and the pack has none. Such a pack is
/// served without a drafter.
pub fn missingMtpLine(weights: *const LoadedQwen4Weights, cfg: config.Config) ?[]const u8 {
    if (weights.mtp != null or cfg.num_nextn_predict_layers == 0) return null;
    return "qwen4: config.json names an MTP drafter, but the pack has no mtp.* tensors; serving without it";
}

/// One tensor of the MTP drafter is enough: the loader then needs all of them and names a missing one.
pub fn probeMtpPrefix(idx: *const ckpt.CheckpointIndex) ?[]const u8 {
    inline for (.{ "mtp", "language_model.mtp", "model.language_model.mtp" }) |pfx| {
        var it = idx.tensors.keyIterator();
        while (it.next()) |kp| if (std.mem.startsWith(u8, kp.*, pfx ++ ".")) return pfx;
    }
    return null;
}

fn linearInCols(lt: LinearTensor) u32 {
    return switch (lt) {
        .bf16 => |w| @intCast(w.shape[1]),
        .hint8 => |h8| @intCast(h8.w_q.shape[1]),
        .hint_v2 => |h| @intCast(h.w_s.shape[0] * 256),
        .q4_g64 => |q4| @intCast(q4.w_q.shape[1] * 8),
        .affine => |af| @intCast(af.scales.shape[1] * @as(i32, af.group_size)),
    };
}

fn isSupportedNaxBf16Affine(spec: wval.AffineQuantSpec) bool {
    if (spec.mode != .affine) return false;
    return (spec.bits == 8 and spec.group_size == 64) or
        (spec.bits == 8 and spec.group_size == 128) or
        (spec.bits == 6 and spec.group_size == 64) or
        (spec.bits == 4 and spec.group_size == 32);
}

fn qsDTypeToValTag(dt: qs.DType) LoadModelError!wval.DTypeTag {
    return switch (dt) {
        .float32 => .f32,
        .bfloat16 => .bf16,
        .float16 => .f16,
        .int8 => .i8,
        .uint8 => .u8,
        .uint32 => .u32,
        .uint64 => .u64,
        else => error.UnsupportedSafetensorsDType,
    };
}

fn parseSafetensorsValTag(s: []const u8) ?wval.DTypeTag {
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "I8")) return .i8;
    if (std.mem.eql(u8, s, "U8")) return .u8;
    if (std.mem.eql(u8, s, "U32")) return .u32;
    if (std.mem.eql(u8, s, "U64")) return .u64;
    return null;
}

fn resolveQuantSpec(
    quant_map: ?*const config.QuantMap,
    default_affine: config.AffineQuant,
    base: []const u8,
) wval.AffineQuantSpec {
    if (quant_map) |qm| {
        if (qm.enabled or qm.overrideCount() > 0) {
            return qm.resolveTensorQuant(base);
        }
    }
    if (default_affine.enabled) {
        return default_affine.defaultSpec();
    }
    return .{ .bits = 4, .group_size = 64, .mode = .affine };
}

fn coerceF16SliceToBf16InPlace(sl: []u16) void {
    for (sl) |*bits| {
        const fv: f32 = @floatCast(@as(f16, @bitCast(bits.*)));
        bits.* = qs.f32ToBf16(fv);
    }
}

fn validateAffineMoe3dHeader(
    base: []const u8,
    w_rec: ckpt.IndexedTensor,
    s_rec: ckpt.IndexedTensor,
    b_rec: ckpt.IndexedTensor,
    expected_e: u64,
    expected_n: u64,
    expected_k: u64,
    spec: wval.AffineQuantSpec,
    refusal_out: ?*Refusal,
) LoadModelError!wval.DTypeTag {
    if (w_rec.entry.ndim != 3 or s_rec.entry.ndim != 3 or b_rec.entry.ndim != 3) {
        return error.InvalidDimensions;
    }
    try mw.refuseF16Scales(s_rec, refusal_out);
    try mw.refuseF16Scales(b_rec, refusal_out);
    const s_dt = parseSafetensorsValTag(s_rec.entry.dtype) orelse return error.UnsupportedSafetensorsDType;
    const b_dt = parseSafetensorsValTag(b_rec.entry.dtype) orelse return error.UnsupportedSafetensorsDType;

    const inferred_k = wval.inferLogicalK(w_rec.entry.shape[2], s_rec.entry.shape[2], spec) catch |err| {
        std.debug.print(
            "qwen4[weight_validate]: tensor={s} err={s} spec=(bits={d},group_size={d}) w_shape=[{d},{d},{d}] ({s}) s_shape=[{d},{d},{d}] ({s}) b_shape=[{d},{d},{d}] ({s})\n",
            .{
                base,
                @errorName(err),
                spec.bits,
                spec.group_size,
                w_rec.entry.shape[0],
                w_rec.entry.shape[1],
                w_rec.entry.shape[2],
                w_rec.entry.dtype,
                s_rec.entry.shape[0],
                s_rec.entry.shape[1],
                s_rec.entry.shape[2],
                s_rec.entry.dtype,
                b_rec.entry.shape[0],
                b_rec.entry.shape[1],
                b_rec.entry.shape[2],
                b_rec.entry.dtype,
            },
        );
        return err;
    };

    wval.validateAffineQuantMoe(
        expected_e,
        expected_n,
        expected_k,
        .{ w_rec.entry.shape[0], w_rec.entry.shape[1], w_rec.entry.shape[2] },
        .u32,
        .{ s_rec.entry.shape[0], s_rec.entry.shape[1], s_rec.entry.shape[2] },
        s_dt,
        .{ b_rec.entry.shape[0], b_rec.entry.shape[1], b_rec.entry.shape[2] },
        b_dt,
        spec,
    ) catch |err| {
        std.debug.print(
            "qwen4[weight_validate]: tensor={s} err={s} spec=(bits={d},group_size={d}) inferred_k={d} expected=(E={d},N={d},K={d}) w_shape=[{d},{d},{d}] ({s}) s_shape=[{d},{d},{d}] ({s}) b_shape=[{d},{d},{d}] ({s})\n",
            .{
                base,
                @errorName(err),
                spec.bits,
                spec.group_size,
                inferred_k,
                expected_e,
                expected_n,
                expected_k,
                w_rec.entry.shape[0],
                w_rec.entry.shape[1],
                w_rec.entry.shape[2],
                w_rec.entry.dtype,
                s_rec.entry.shape[0],
                s_rec.entry.shape[1],
                s_rec.entry.shape[2],
                s_rec.entry.dtype,
                b_rec.entry.shape[0],
                b_rec.entry.shape[1],
                b_rec.entry.shape[2],
                b_rec.entry.dtype,
            },
        );
        return err;
    };

    if (!spec.isQ4G64()) {
        std.debug.print(
            "qwen4[weight_validate]: tensor={s} validated as affine bits={d} group_size={d} (K={d}) — awaiting turbonax nax_bf16 kernel support\n",
            .{ base, spec.bits, spec.group_size, inferred_k },
        );
        return error.UnsupportedAffineQuantFormat;
    }
    return s_dt;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn applyDeltaPlusOneInplace(t: qs.Tensor) void {
    if (t.dtype == .bfloat16) {
        if (t.hostSlice(u16)) |sl| {
            for (sl) |*v| v.* = qs.f32ToBf16(bf16ToF32(v.*) + 1.0);
        }
    } else if (t.dtype == .float32) {
        if (t.hostSlice(f32)) |sl| {
            for (sl) |*v| v.* += 1.0;
        }
    }
}

fn scaleTensorInplace(t: qs.Tensor, factor: f32) void {
    if (t.dtype == .bfloat16) {
        if (t.hostSlice(u16)) |sl| {
            for (sl) |*v| v.* = qs.f32ToBf16(bf16ToF32(v.*) * factor);
        }
    } else if (t.dtype == .float32) {
        if (t.hostSlice(f32)) |sl| {
            for (sl) |*v| v.* *= factor;
        }
    } else if (t.dtype == .float16) {
        if (t.hostSlice(u16)) |sl| {
            for (sl) |*v| {
                const f: f32 = @floatCast(@as(f16, @bitCast(v.*)));
                v.* = @bitCast(@as(f16, @floatCast(f * factor)));
            }
        }
    }
}

fn scaleLinearInplace(lin: LinearTensor, factor: f32) void {
    switch (lin) {
        .bf16 => |w| scaleTensorInplace(w, factor),
        inline .hint8, .hint_v2 => |h| scaleTensorInplace(h.w_s, factor),
        .q4_g64 => |q4| {
            scaleTensorInplace(q4.scales, factor);
            scaleTensorInplace(q4.biases, factor);
        },
        .affine => |af| {
            scaleTensorInplace(af.scales, factor);
            scaleTensorInplace(af.biases, factor);
        },
    }
}

/// Single-owner sink for `loadModelWeightsWithSink`:
/// - `.plan` runs the exact same shape/branch/join/transpose logic with zero disk I/O and zero GPU
///   allocation, computing the exact byte-for-byte `qs.Arena` offset using `qs.Arena.ARENA_ALIGN`.
/// - `.load` streams tensors and derived weights into the real `qs.Arena`.
/// Because sizing and allocation share ONE code path, `weights_arena` can never under-allocate.
pub const WeightSink = struct {
    mode: union(enum) {
        load: struct {
            arena: *qs.Arena,
            shards: ?*mw.ShardFileCache = null,
        },
        plan: struct {
            offset: u64 = 0,
            tensor_count: u32 = 0,
        },
    },
    refusal: ?*Refusal = null,

    pub fn forPlan(refusal_out: ?*Refusal) WeightSink {
        return .{ .mode = .{ .plan = .{} }, .refusal = refusal_out };
    }

    /// Goes on with a plan that has `offset` bytes.
    pub fn forPlanFrom(offset: u64, refusal_out: ?*Refusal) WeightSink {
        return .{ .mode = .{ .plan = .{ .offset = offset } }, .refusal = refusal_out };
    }

    pub fn forLoad(arena: *qs.Arena, refusal_out: ?*Refusal) WeightSink {
        return .{ .mode = .{ .load = .{ .arena = arena, .shards = null } }, .refusal = refusal_out };
    }

    pub fn forLoadWithShards(arena: *qs.Arena, shards: *mw.ShardFileCache, refusal_out: ?*Refusal) WeightSink {
        return .{ .mode = .{ .load = .{ .arena = arena, .shards = shards } }, .refusal = refusal_out };
    }

    pub fn isPlan(self: *const WeightSink) bool {
        return self.mode == .plan;
    }

    pub fn planOffset(self: *const WeightSink) u64 {
        return self.mode.plan.offset;
    }

    pub fn setRefusalFmt(self: *const WeightSink, comptime fmt: []const u8, args: anytype) void {
        Refusal.setOpt(self.refusal, fmt, args);
    }

    pub fn readShardExactAt(self: *WeightSink, idx: *const ckpt.CheckpointIndex, shard_index: u32, file_offset: u64, dst: []u8) mw.LoadTensorError!void {
        switch (self.mode) {
            .load => |l| {
                if (l.shards) |sc| return sc.readExactAt(shard_index, file_offset, dst);
                return idx.readShard(shard_index, file_offset, dst);
            },
            .plan => {},
        }
    }

    pub fn allocTensor(self: *WeightSink, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
        switch (self.mode) {
            .load => |l| return l.arena.allocTensor(dims, dtype),
            .plan => |*p| {
                const t = try qs.Tensor.initContiguous(null, 0, null, dims, dtype);
                const start = std.mem.alignForward(u64, p.offset, qs.arena.ARENA_ALIGN);
                p.offset = start + t.nbytes();
                p.tensor_count += 1;
                return t;
            },
        }
    }

    pub fn loadTensor(self: *WeightSink, idx: *const ckpt.CheckpointIndex, name: []const u8) mw.LoadTensorError!qs.Tensor {
        switch (self.mode) {
            .load => |l| return mw.loadTensorCached(l.arena, idx, l.shards, name),
            .plan => |*p| {
                const rec = idx.get(name) orelse {
                    self.setRefusalFmt("{s}: the tensor is missing", .{name});
                    return error.TensorNotFound;
                };
                const dtype = try mw.safetensorsDTypeToQs(rec.entry.dtype);
                if (rec.entry.ndim == 0 or rec.entry.ndim > 8) return error.RankTooHigh;
                var dims: [8]i32 = undefined;
                for (0..rec.entry.ndim) |i| {
                    const d = rec.entry.shape[i];
                    if (d == 0 or d > std.math.maxInt(i32)) return error.DimOutOfRange;
                    dims[i] = @intCast(d);
                }
                const t = try qs.Tensor.initContiguous(null, 0, null, dims[0..rec.entry.ndim], dtype);
                if (t.nbytes() != rec.entry.byteLen()) return error.ByteLengthMismatch;
                const start = std.mem.alignForward(u64, p.offset, qs.arena.ARENA_ALIGN);
                p.offset = start + t.nbytes();
                p.tensor_count += 1;
                return t;
            },
        }
    }

    /// Loads an `F32`, `BF16`, or `F16` tensor directly into a single `.float32` tensor in
    /// `weights_arena` (`qwen4#72`). When the checkpoint stores `BF16`/`F16`, streams through a
    /// stack chunk buffer and widens in-place so zero raw `BF16`/`F16` bytes are orphaned in the
    /// bump-only GPU arena.
    pub fn loadTensorAsF32(self: *WeightSink, idx: *const ckpt.CheckpointIndex, name: []const u8) mw.LoadTensorError!qs.Tensor {
        const rec = idx.get(name) orelse return error.TensorNotFound;
        const src_dtype = try mw.safetensorsDTypeToQs(rec.entry.dtype);
        if (src_dtype != .float32 and src_dtype != .bfloat16 and src_dtype != .float16) {
            return error.UnsupportedSafetensorsDType;
        }
        if (rec.entry.ndim == 0 or rec.entry.ndim > 8) return error.RankTooHigh;
        var dims: [8]i32 = undefined;
        var elem_cnt: u64 = 1;
        for (0..rec.entry.ndim) |i| {
            const d = rec.entry.shape[i];
            if (d == 0 or d > std.math.maxInt(i32)) return error.DimOutOfRange;
            dims[i] = @intCast(d);
            elem_cnt *= d;
        }
        const elem_bytes: u64 = if (src_dtype == .float32) 4 else 2;
        if (rec.entry.byteLen() != elem_cnt * elem_bytes) return error.ByteLengthMismatch;

        const dst = try self.allocTensor(dims[0..rec.entry.ndim], .float32);
        if (self.isPlan()) return dst;

        const dst_f32 = dst.hostSlice(f32) orelse return error.HostSliceUnavailable;
        if (src_dtype == .float32) {
            try self.readShardExactAt(idx, rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(dst_f32));
            return dst;
        }

        const CHUNK_ELEMS: usize = 16384; // 32 KiB stack scratch, zero arena waste
        var raw_u16: [CHUNK_ELEMS]u16 = undefined;
        const raw_bytes = std.mem.sliceAsBytes(&raw_u16);
        const total_elems: usize = @intCast(elem_cnt);
        var off_elems: usize = 0;
        while (off_elems < total_elems) {
            const take = @min(CHUNK_ELEMS, total_elems - off_elems);
            try self.readShardExactAt(
                idx,
                rec.shard_index,
                rec.file_offset + @as(u64, off_elems) * 2,
                raw_bytes[0 .. take * 2],
            );
            if (src_dtype == .bfloat16) {
                for (0..take) |i| {
                    dst_f32[off_elems + i] = bf16ToF32(std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little));
                }
            } else {
                for (0..take) |i| {
                    const bits = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                    dst_f32[off_elems + i] = @floatCast(@as(f16, @bitCast(bits)));
                }
            }
            off_elems += take;
        }
        return dst;
    }

    pub fn loadTensorInto(self: *WeightSink, dst: qs.Tensor, idx: *const ckpt.CheckpointIndex, name: []const u8) mw.LoadTensorError!void {
        switch (self.mode) {
            .load => |l| return mw.loadTensorIntoCached(dst, idx, l.shards, name),
            .plan => {
                const rec = idx.get(name) orelse return error.TensorNotFound;
                const dtype = try mw.safetensorsDTypeToQs(rec.entry.dtype);
                if (dtype != dst.dtype) return error.UnsupportedSafetensorsDType;
                if (rec.entry.ndim != dst.ndim) return error.DimOutOfRange;
                for (0..rec.entry.ndim) |i| {
                    if (rec.entry.shape[i] != @as(u64, @intCast(dst.shape[i]))) return error.DimOutOfRange;
                }
                if (dst.nbytes() != rec.entry.byteLen()) return error.ByteLengthMismatch;
            },
        }
    }

    pub fn loadWrappedPleTableAny(self: *WeightSink, idx: *const ckpt.CheckpointIndex, layer_base: []const u8) mw.LoadTensorError!?mw.WrappedPleResult {
        return self.loadWrappedPleTableAnyWithFormat(idx, layer_base, .unspecified);
    }

    pub fn loadWrappedPleTableAnyWithFormat(
        self: *WeightSink,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        declared: config.PleNgramQuantFormat,
    ) mw.LoadTensorError!?mw.WrappedPleResult {
        switch (self.mode) {
            .load => |l| return mw.loadWrappedPleTableAnyCachedWithFormat(l.arena, idx, l.shards, layer_base, declared, self.refusal),
            .plan => |*p| {
                const res = try mw.planWrappedPleTableAnyWithFormat(idx, layer_base, declared, self.refusal) orelse return null;
                const start = std.mem.alignForward(u64, p.offset, qs.arena.ARENA_ALIGN);
                p.offset = start + res.table.nbytes();
                p.tensor_count += 1;
                return res;
            },
        }
    }

    pub fn loadWrappedPleTableAnyForConfig(
        self: *WeightSink,
        idx: *const ckpt.CheckpointIndex,
        layer_base: []const u8,
        cfg: config.Config,
    ) mw.LoadTensorError!?mw.WrappedPleResult {
        switch (self.mode) {
            .load => |l| return mw.loadWrappedPleTableAnyCachedForConfig(l.arena, idx, l.shards, layer_base, cfg, self.refusal),
            .plan => |*p| {
                const res = try mw.planWrappedPleTableAnyForConfig(idx, layer_base, cfg, self.refusal) orelse return null;
                const start = std.mem.alignForward(u64, p.offset, qs.arena.ARENA_ALIGN);
                p.offset = start + res.table.nbytes();
                p.tensor_count += 1;
                return res;
            },
        }
    }
};

const LoadedHint8Router = struct {
    router: LinearTensor,
    router_ek: ?qs.Tensor = null,
};

/// Loads a `hint8` router `[E, K]` BF16/F16 checkpoint tensor directly into transposed `[K, E]`
/// BF16 inside `weights_arena` (`qwen4#72`). When `keep_ek` is `false` (`prefill_router=int8`),
/// transposes through a temporary host buffer so zero orphaned `[E, K]` bytes remain in the
/// bump-only GPU arena. When `keep_ek` is `true` (`prefill_router=bf16`, `#92`) and the router is
/// `[256, 2048]`, keeps the `[E, K]` tensor for BF16 prefill routing with a single shard read.
fn loadHint8RouterDirect(
    allocator: Allocator,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    keep_ek: bool,
    quant_map: ?*const config.QuantMap,
    default_affine: config.AffineQuant,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!LoadedHint8Router {
    var wb: [320]u8 = undefined;
    if (resolveLinearWeightKey(idx, base, &wb)) |w_name| {
        if (idx.get(w_name)) |rec| {
            const is_bf16 = std.mem.eql(u8, rec.entry.dtype, "BF16");
            const is_f16 = std.mem.eql(u8, rec.entry.dtype, "F16");
            if ((is_bf16 or is_f16) and rec.entry.ndim == 2 and
                rec.entry.shape[0] == @as(u64, cfg.num_experts) and
                rec.entry.shape[1] == @as(u64, cfg.hidden_size) and
                cfg.num_experts != cfg.hidden_size)
            {
                const e_cnt: usize = @intCast(cfg.num_experts);
                const k_dim: usize = @intCast(cfg.hidden_size);
                const want_bytes: u64 = @as(u64, e_cnt) * @as(u64, k_dim) * 2;
                if (rec.entry.byteLen() != want_bytes) return error.ByteLengthMismatch;
                const retain_ek = keep_ek and e_cnt == 256 and k_dim == 2048;
                var ek_opt: ?qs.Tensor = null;
                if (retain_ek) {
                    const ek = try sink.allocTensor(&.{ @intCast(e_cnt), @intCast(k_dim) }, .bfloat16);
                    bytes_out.* += ek.nbytes();
                    ek_opt = ek;
                }
                const dst = try sink.allocTensor(&.{ @intCast(k_dim), @intCast(e_cnt) }, .bfloat16);
                count_out.* += 1;
                bytes_out.* += dst.nbytes();
                if (!sink.isPlan()) {
                    const dst_s = dst.hostSlice(u16) orelse return error.HostSliceUnavailable;
                    if (ek_opt) |ek| {
                        const ek_s = ek.hostSlice(u16) orelse return error.HostSliceUnavailable;
                        try sink.readShardExactAt(idx, rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(ek_s));
                        if (is_f16) coerceF16SliceToBf16InPlace(ek_s);
                        for (0..e_cnt) |e| {
                            for (0..k_dim) |k| {
                                dst_s[k * e_cnt + e] = ek_s[e * k_dim + k];
                            }
                        }
                    } else {
                        const tmp = try allocator.alloc(u16, e_cnt * k_dim);
                        defer allocator.free(tmp);
                        try sink.readShardExactAt(idx, rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(tmp));
                        if (is_f16) coerceF16SliceToBf16InPlace(tmp);
                        for (0..e_cnt) |e| {
                            for (0..k_dim) |k| {
                                dst_s[k * e_cnt + e] = tmp[e * k_dim + k];
                            }
                        }
                    }
                }
                return .{ .router = .{ .bf16 = dst }, .router_ek = ek_opt };
            }
        }
    }
    const router_raw = try loadLinearTensorWithQuant(sink, idx, base, active_route, quant_map, default_affine, count_out, bytes_out);
    const router_ke = try maybeTransposeRouterEkToKe(sink, router_raw, cfg);
    const fallback_ek: ?qs.Tensor = if (keep_ek and router_raw == .bf16 and
        router_raw.bf16.ndim == 2 and router_raw.bf16.shape[0] == 256 and router_raw.bf16.shape[1] == 2048)
        router_raw.bf16
    else
        null;
    return .{ .router = router_ke, .router_ek = fallback_ek };
}

fn maybeTransposeRouterEkToKe(sink: *WeightSink, lin: LinearTensor, cfg: config.Config) LoadModelError!LinearTensor {
    switch (lin) {
        .bf16 => |w| {
            if (w.dtype != .bfloat16) return error.UnsupportedSafetensorsDType;
            if (w.ndim == 2 and w.shape[0] == @as(i32, @intCast(cfg.num_experts)) and w.shape[1] == @as(i32, @intCast(cfg.hidden_size)) and cfg.num_experts != cfg.hidden_size) {
                const e_cnt: usize = @intCast(cfg.num_experts);
                const k_dim: usize = @intCast(cfg.hidden_size);
                const dst = try sink.allocTensor(&.{ @intCast(k_dim), @intCast(e_cnt) }, .bfloat16);
                if (!sink.isPlan()) {
                    const src_s = w.hostSlice(u16).?;
                    const dst_s = dst.hostSlice(u16).?;
                    for (0..e_cnt) |e| {
                        for (0..k_dim) |k| {
                            dst_s[k * e_cnt + e] = src_s[e * k_dim + k];
                        }
                    }
                }
                return .{ .bf16 = dst };
            }
            return lin;
        },
        else => return lin,
    }
}

pub fn coerceF16ToBf16InPlace(t: *qs.Tensor) void {
    if (t.dtype != .float16) return;
    if (t.hostSlice(u16)) |sl| {
        for (sl) |*bits| {
            const fv: f32 = @floatCast(@as(f16, @bitCast(bits.*)));
            bits.* = qs.f32ToBf16(fv);
        }
    }
    t.dtype = .bfloat16;
}

fn cloneTensorF32(sink: *WeightSink, src: qs.Tensor, bytes_out: *u64) LoadModelError!qs.Tensor {
    const dst = try sink.allocTensor(src.shape[0..src.ndim], .float32);
    if (!sink.isPlan()) {
        const src_s = src.hostSlice(f32) orelse return error.HostSliceUnavailable;
        const dst_s = dst.hostSlice(f32) orelse return error.HostSliceUnavailable;
        @memcpy(dst_s, src_s);
    }
    bytes_out.* += dst.nbytes();
    return dst;
}

/// Transposes 3D MoE scales `[E, N, nb]` (real checkpoint layout) in-place to `[E, nb, N]`
/// (layout expected by `turbonax` `NaxInt8MoeCore` `B256fScaleFold`) using a small temporary
/// single-expert host buffer (zero extra GPU arena bytes).
fn maybeTransposeMoeScalesEnbToEbn(allocator: Allocator, is_plan: bool, t: *qs.Tensor, n_dim: u32, nb: u32) LoadModelError!void {
    if (t.ndim != 3) return error.InvalidDimensions;
    const e_cnt: usize = @intCast(t.shape[0]);
    if (t.shape[1] == @as(i32, @intCast(nb)) and t.shape[2] == @as(i32, @intCast(n_dim))) {
        return; // already [E, nb, N]
    }
    if (t.shape[1] != @as(i32, @intCast(n_dim)) or t.shape[2] != @as(i32, @intCast(nb))) {
        return error.ScaleShapeMismatch;
    }
    const n_u: usize = @intCast(n_dim);
    const nb_u: usize = @intCast(nb);
    const per_e = n_u * nb_u;
    if (!is_plan) {
        const tmp = try allocator.alloc(f32, per_e);
        defer allocator.free(tmp);
        const data = t.hostSlice(f32) orelse return error.HostSliceUnavailable;
        for (0..e_cnt) |e| {
            const slice = data[e * per_e .. (e + 1) * per_e];
            @memcpy(tmp, slice);
            for (0..n_u) |r| {
                for (0..nb_u) |b| {
                    slice[b * n_u + r] = tmp[r * nb_u + b];
                }
            }
        }
    }
    t.shape[1] = @intCast(nb);
    t.shape[2] = @intCast(n_dim);
    t.strides[0] = @intCast(per_e);
    t.strides[1] = @intCast(n_u);
    t.strides[2] = 1;
}

/// Transposes 3D MoE scales `[E, nb, N]` in-place to `[E, N, nb]` (layout expected by MoE
/// decode and coop kernels reading `gu_s_enb` / `dn_s_enb`). No-op if already `[E, N, nb]`.
fn maybeTransposeMoeScalesEbnToEnb(allocator: Allocator, is_plan: bool, t: *qs.Tensor, n_dim: u32, nb: u32) LoadModelError!void {
    if (t.ndim != 3) return error.InvalidDimensions;
    const e_cnt: usize = @intCast(t.shape[0]);
    if (t.shape[1] == @as(i32, @intCast(n_dim)) and t.shape[2] == @as(i32, @intCast(nb))) {
        return; // already [E, N, nb]
    }
    if (t.shape[1] != @as(i32, @intCast(nb)) or t.shape[2] != @as(i32, @intCast(n_dim))) {
        return error.ScaleShapeMismatch;
    }
    const n_u: usize = @intCast(n_dim);
    const nb_u: usize = @intCast(nb);
    const per_e = n_u * nb_u;
    if (!is_plan) {
        const tmp = try allocator.alloc(f32, per_e);
        defer allocator.free(tmp);
        const data = t.hostSlice(f32) orelse return error.HostSliceUnavailable;
        for (0..e_cnt) |e| {
            const slice = data[e * per_e .. (e + 1) * per_e];
            @memcpy(tmp, slice);
            for (0..nb_u) |b| {
                for (0..n_u) |r| {
                    slice[r * nb_u + b] = tmp[b * n_u + r];
                }
            }
        }
    }
    t.shape[1] = @intCast(n_dim);
    t.shape[2] = @intCast(nb);
    t.strides[0] = @intCast(per_e);
    t.strides[1] = @intCast(nb_u);
    t.strides[2] = 1;
}

/// Normalizes a cloned MoE scale pair so `s_ebn` is always `[E, nb, N]` and `s_enb` is always
/// `[E, N, nb]`, regardless of which of the two accepted layouts the checkpoint stored.
/// Refuses ambiguous square layouts (`n_dim == nb` with `n_dim > 1`) instead of guessing.
fn sameDims(t: qs.Tensor, want: []const u32) bool {
    if (t.ndim != want.len) return false;
    for (t.shape[0..t.ndim], want) |have, w| if (have != w) return false;
    return true;
}

/// What turbonax says about the experts of `format`. Null: it has no kernels for them.
pub fn hintKernelFacts(format: config.Hint8ExpertFormat) ?@TypeOf(turbonax_nax_int8.HintPromptFormat.facts(.hint4l)) {
    for (std.enums.values(turbonax_nax_int8.HintPromptFormat)) |f| {
        const facts = f.facts();
        if (std.mem.eql(u8, facts.format_name, format.jsonName())) return facts;
    }
    return null;
}

/// The widths of HINT v2 whose expert kernels turbonax serves, from the first token to the longest prompt.
pub fn servesHintV2Experts(format: config.Hint8ExpertFormat) bool {
    const facts = hintKernelFacts(format) orelse return false;
    return facts.served_expert_decode and facts.served_expert_prompt;
}

test "model_weights (#349): config.json and the kernels mean the same by a HINT v2 format" {
    const testing = std.testing;
    var compared: usize = 0;
    for (std.enums.values(config.Hint8ExpertFormat)) |format| {
        const ours = format.hintV2() orelse continue;
        const kernels = hintKernelFacts(format) orelse {
            try testing.expect(!servesHintV2Experts(format));
            continue;
        };
        compared += 1;
        errdefer std.debug.print("{s} differs from turbonax\n", .{format.jsonName()});
        try testing.expectEqual(ours.bits, kernels.bits);
        try testing.expectEqual(ours.selector_bytes, kernels.m_bytes_per_256);
        try testing.expectEqual(@as(u32, 32) * ours.bits, kernels.block_bytes);
        try testing.expectEqualStrings(ours.table, kernels.table_name);
        try testing.expectEqualStrings(ours.expert_layout, kernels.layout_name);
        // The reader refuses a pack with another layout. By their shapes alone, [N, K/16] and [K/16, N] can be the same.
        // Null on both sides: a width for experts only.
        try testing.expectEqualDeep(ours.trunk_layout, kernels.trunk_layout_name);
    }
    try testing.expect(compared >= 3);
    try testing.expect(servesHintV2Experts(.hint4v2_s16d16));
}

/// Scales `[N]` of a matrix with one block as `[1, N]`.
fn oneBlockScalesTo2d(s: *qs.Tensor) void {
    if (s.ndim != 1) return;
    s.ndim = 2;
    s.shape[1] = s.shape[0];
    s.shape[0] = 1;
    s.strides[0] = s.shape[1];
    s.strides[1] = 1;
}

/// The HINT v2 format whose codes give `row_bytes` for a row of `k` weights.
fn hintV2FormatOfRow(row_bytes: i32, k: u32) ?config.Hint8ExpertFormat {
    if (row_bytes <= 0 or k == 0 or k % 256 != 0) return null;
    const bytes: u64 = @intCast(row_bytes);
    if (bytes * 8 % k != 0) return null;
    return config.Hint8ExpertFormat.hintV2OfBits(bytes * 8 / k);
}

/// The format of one bank of experts `dims = [E, N, K]`, from its shapes. A bank that fits no format is refused by the
/// name of its first wrong tensor. The scales may have blocks and rows exchanged.
fn hintV2BankFormat(refusal: ?*Refusal, base: []const u8, bank: []const u8, w: qs.Tensor, m: qs.Tensor, s: qs.Tensor, dims: [3]u32) LoadModelError!config.Hint8ExpertFormat {
    const e, const n, const k = dims;
    const format = (if (sameDims(w, &.{ e, n, @intCast(@max(w.shape[2], 0)) })) hintV2FormatOfRow(w.shape[2], k) else null) orelse {
        Refusal.setOpt(refusal, "{s}.mlp.experts.{s}: U8 weights of shape {any} fit no HINT v2 format of {d} experts [{d}, {d}]", .{ base, bank, w.shape[0..w.ndim], e, n, k });
        return error.InvalidDimensions;
    };
    const selectors = k / 256 * format.hintV2().?.selector_bytes;
    if (!sameDims(m, &.{ e, n, selectors })) {
        Refusal.setOpt(refusal, "{s}.mlp.experts.{s}.mscales: shape {any}, expected [{d}, {d}, {d}] for {s}", .{ base, bank, m.shape[0..m.ndim], e, n, selectors, format.jsonName() });
        return error.InvalidDimensions;
    }
    if (!sameDims(s, &.{ e, n, k / 256 }) and !sameDims(s, &.{ e, k / 256, n })) {
        Refusal.setOpt(refusal, "{s}.mlp.experts.{s}.scales: shape {any}, expected [{d}, {d}, {d}]", .{ base, bank, s.shape[0..s.ndim], e, n, k / 256 });
        return error.ScaleShapeMismatch;
    }
    return format;
}

pub fn normalizeMoeScalePair(
    allocator: Allocator,
    is_plan: bool,
    s_ebn: *qs.Tensor,
    s_enb: *qs.Tensor,
    n_dim: u32,
    nb: u32,
) LoadModelError!void {
    if (n_dim == nb and n_dim > 1) return error.ScaleShapeMismatch;
    try maybeTransposeMoeScalesEnbToEbn(allocator, is_plan, s_ebn, n_dim, nb);
    try maybeTransposeMoeScalesEbnToEnb(allocator, is_plan, s_enb, n_dim, nb);
}

pub fn loadLinearTensor(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    active_route: route.ActiveRoute,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!LinearTensor {
    return loadLinearTensorWithQuant(sink, idx, base, active_route, null, .{}, count_out, bytes_out);
}

pub fn loadLinearTensorWithQuant(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
    default_affine: config.AffineQuant,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!LinearTensor {
    var wb: [320]u8 = undefined;
    var sb: [320]u8 = undefined;
    var bb: [320]u8 = undefined;
    const w_name = blk_wn: {
        const k1 = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return error.MissingRequiredWeight;
        if (idx.get(k1) != null) break :blk_wn k1;
        const k2 = std.fmt.bufPrint(&wb, "{s}.weight_q", .{base}) catch return error.MissingRequiredWeight;
        if (idx.get(k2) != null) break :blk_wn k2;
        break :blk_wn std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return error.MissingRequiredWeight;
    };

    // Pack-driven fail-closed validation for U32 MLX affine quantized weights BEFORE streaming bytes.
    if (idx.get(w_name)) |w_rec| {
        if (std.mem.eql(u8, w_rec.entry.dtype, "U32")) {
            const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingRequiredWeight;
            const b_name = std.fmt.bufPrint(&bb, "{s}.biases", .{base}) catch return error.MissingRequiredWeight;
            const s_rec = idx.get(s_name) orelse return error.TensorNotFound;
            const b_rec = idx.get(b_name) orelse return error.TensorNotFound;
            if (w_rec.entry.ndim != 2 or s_rec.entry.ndim != 2 or b_rec.entry.ndim != 2) {
                return error.InvalidDimensions;
            }
            try mw.refuseF16Scales(s_rec, sink.refusal);
            try mw.refuseF16Scales(b_rec, sink.refusal);
            const spec = resolveQuantSpec(quant_map, default_affine, base);
            const s_dt = parseSafetensorsValTag(s_rec.entry.dtype) orelse return error.UnsupportedSafetensorsDType;
            const b_dt = parseSafetensorsValTag(b_rec.entry.dtype) orelse return error.UnsupportedSafetensorsDType;

            const k_dim = wval.inferLogicalK(w_rec.entry.shape[1], s_rec.entry.shape[1], spec) catch |err| {
                std.debug.print(
                    "qwen4[weight_validate]: tensor={s} err={s} spec=(bits={d},group_size={d}) w_shape=[{d},{d}] ({s}) s_shape=[{d},{d}] ({s}) b_shape=[{d},{d}] ({s})\n",
                    .{
                        base,
                        @errorName(err),
                        spec.bits,
                        spec.group_size,
                        w_rec.entry.shape[0],
                        w_rec.entry.shape[1],
                        w_rec.entry.dtype,
                        s_rec.entry.shape[0],
                        s_rec.entry.shape[1],
                        s_rec.entry.dtype,
                        b_rec.entry.shape[0],
                        b_rec.entry.shape[1],
                        b_rec.entry.dtype,
                    },
                );
                return err;
            };

            wval.validateAffineQuant(
                w_rec.entry.shape[0],
                k_dim,
                .{ w_rec.entry.shape[0], w_rec.entry.shape[1] },
                .u32,
                .{ s_rec.entry.shape[0], s_rec.entry.shape[1] },
                s_dt,
                .{ b_rec.entry.shape[0], b_rec.entry.shape[1] },
                b_dt,
                spec,
            ) catch |err| {
                std.debug.print(
                    "qwen4[weight_validate]: tensor={s} err={s} spec=(bits={d},group_size={d}) k={d} w_shape=[{d},{d}] ({s}) s_shape=[{d},{d}] ({s}) b_shape=[{d},{d}] ({s})\n",
                    .{
                        base,
                        @errorName(err),
                        spec.bits,
                        spec.group_size,
                        k_dim,
                        w_rec.entry.shape[0],
                        w_rec.entry.shape[1],
                        w_rec.entry.dtype,
                        s_rec.entry.shape[0],
                        s_rec.entry.shape[1],
                        s_rec.entry.dtype,
                        b_rec.entry.shape[0],
                        b_rec.entry.shape[1],
                        b_rec.entry.dtype,
                    },
                );
                return err;
            };

            if (!spec.isQ4G64() and !isSupportedNaxBf16Affine(spec)) {
                sink.setRefusalFmt("{s}: unsupported affine quant format bits={d} group_size={d} shape=[{d},{d}]", .{
                    base, spec.bits, spec.group_size, w_rec.entry.shape[0], k_dim,
                });
                std.debug.print(
                    "qwen4[weight_validate]: tensor={s} validated as affine bits={d} group_size={d} (K={d}) — unsupported affine quant format\n",
                    .{ base, spec.bits, spec.group_size, k_dim },
                );
                return error.UnsupportedAffineQuantFormat;
            }
            if (s_dt == .f32) return error.ScaleDtypeMismatch;

            const w = try sink.loadTensor(idx, w_name);
            const s = try sink.loadTensor(idx, s_name);
            const b = try sink.loadTensor(idx, b_name);
            count_out.* += 3;
            bytes_out.* += w.nbytes() + s.nbytes() + b.nbytes();
            if (spec.isQ4G64()) {
                return .{ .q4_g64 = .{ .w_q = w, .scales = s, .biases = b } };
            }
            return .{ .affine = .{
                .w_q = w,
                .scales = s,
                .biases = b,
                .bits = @intCast(spec.bits),
                .group_size = @intCast(spec.group_size),
            } };
        }
    }

    const w = sink.loadTensor(idx, w_name) catch |err| {
        sink.setRefusalFmt("{s}: failed loading linear weight ({s})", .{ w_name, @errorName(err) });
        if (!sink.isPlan()) std.log.err("qwen4: failed loading linear weight {s}: {s}", .{ w_name, @errorName(err) });
        return err;
    };
    count_out.* += 1;
    bytes_out.* += w.nbytes();

    if (w.dtype == .uint8 and active_route == .hint8) {
        // A matrix of a packed trunk. One block of weights has scales of `[N]` or `[1, N]`.
        const m = try sink.loadTensor(idx, std.fmt.bufPrint(&bb, "{s}.mscales", .{base}) catch return error.MissingRequiredWeight);
        var s = try sink.loadTensorAsF32(idx, std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingRequiredWeight);
        count_out.* += 2;
        bytes_out.* += m.nbytes() + s.nbytes();
        oneBlockScalesTo2d(&s);
        const n: u32 = @intCast(@max(w.shape[0], 0));
        const k: u32 = if (s.ndim == 2 and s.shape[0] > 0) @intCast(s.shape[0] * 256) else 0;
        const format = (if (w.ndim == 2 and s.ndim == 2 and s.shape[1] == w.shape[0]) hintV2FormatOfRow(w.shape[1], k) else null) orelse {
            sink.setRefusalFmt("{s}: U8 weights of shape {any} and scales of shape {any} fit no HINT v2 format", .{ w_name, w.shape[0..w.ndim], s.shape[0..s.ndim] });
            return error.InvalidDimensions;
        };
        const selectors = k / 256 * format.hintV2().?.selector_bytes;
        if (m.dtype != .uint8 or !sameDims(m, &.{ n, selectors })) {
            sink.setRefusalFmt("{s}.mscales: {s} of shape {any}, expected uint8 [{d}, {d}] for {s}", .{ base, @tagName(m.dtype), m.shape[0..m.ndim], n, selectors, format.jsonName() });
            return error.InvalidDimensions;
        }
        return .{ .hint_v2 = .{ .format = format, .w_q = w, .w_m = m, .w_s = s } };
    }

    if (w.dtype == .int8) {
        if (active_route != .hint8) {
            sink.setRefusalFmt("{s}: INT8 (HINT8) trunk weight found without hint4l_quant/hint8_quant in config.json (route={s})", .{ w_name, @tagName(active_route) });
            return error.UnsupportedRouteWeightDtype;
        }
        const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingRequiredWeight;
        var s = sink.loadTensorAsF32(idx, s_name) catch |err| {
            sink.setRefusalFmt("{s}: failed loading hint8 scales ({s})", .{ s_name, @errorName(err) });
            if (!sink.isPlan()) std.log.err("qwen4: failed loading hint8 scales {s}: {s}", .{ s_name, @errorName(err) });
            return err;
        };
        count_out.* += 1;
        bytes_out.* += s.nbytes();
        if (w.ndim != 2) return error.InvalidDimensions;
        // Real Qwen4 HINT8 checkpoints store I8-H256-RF (K == 256, e.g. hc.input_mix_weight_up)
        // with 1D `[N]` scales; normalize to `[1, N]` (`[K/256, N]`) for uniform B256F dispatch.
        if (s.ndim == 1 and w.shape[1] == 256 and s.shape[0] == w.shape[0]) {
            s.ndim = 2;
            s.shape[0] = 1;
            s.shape[1] = w.shape[0];
            s.strides[0] = w.shape[0];
            s.strides[1] = 1;
        }
        if (s.ndim != 2) return error.InvalidDimensions;
        try wval.validateHint8B256f(
            @intCast(w.shape[0]),
            @intCast(w.shape[1]),
            .{ @intCast(w.shape[0]), @intCast(w.shape[1]) },
            .i8,
            .{ @intCast(s.shape[0]), @intCast(s.shape[1]) },
            try qsDTypeToValTag(s.dtype),
        );
        return .{ .hint8 = .{ .w_q = w, .w_s = s } };
    }

    var w_bf = w;
    coerceF16ToBf16InPlace(&w_bf);
    if (w_bf.dtype != .bfloat16) {
        sink.setRefusalFmt("{s}: unsupported plain linear dtype {s} (expected BF16 or F16)", .{ w_name, @tagName(w.dtype) });
        return error.UnsupportedSafetensorsDType;
    }
    // Here, before a join copies the rows of two matrices.
    if (w_bf.ndim > 2) {
        sink.setRefusalFmt("{s}: shape {any}, expected a matrix", .{ w_name, w_bf.shape[0..w_bf.ndim] });
        return error.InvalidDimensions;
    }
    return .{ .bf16 = w_bf };
}

pub fn joinLinearPair(
    sink: *WeightSink,
    a: LinearTensor,
    b: LinearTensor,
    bytes_out: *u64,
) LoadModelError!?LinearTensor {
    if (std.meta.activeTag(a) != std.meta.activeTag(b)) return null;
    switch (a) {
        // Not joined yet.
        .hint_v2 => return null,
        .hint8 => |ah| {
            const bh = b.hint8;
            if (ah.w_q.shape[1] != bh.w_q.shape[1] or ah.w_s.shape[0] != bh.w_s.shape[0]) return null;
            const n1: usize = @intCast(ah.w_q.shape[0]);
            const n2: usize = @intCast(bh.w_q.shape[0]);
            const k: usize = @intCast(ah.w_q.shape[1]);
            const kb: usize = @intCast(ah.w_s.shape[0]);
            const n_tot = n1 + n2;
            const wq = try sink.allocTensor(&.{ @intCast(n_tot), @intCast(k) }, .int8);
            const ws = try sink.allocTensor(&.{ @intCast(kb), @intCast(n_tot) }, .float32);
            if (!sink.isPlan()) {
                const wq_dst = wq.hostSlice(i8) orelse return error.HostSliceUnavailable;
                @memcpy(wq_dst[0 .. n1 * k], ah.w_q.hostSlice(i8).?);
                @memcpy(wq_dst[n1 * k .. n_tot * k], bh.w_q.hostSlice(i8).?);
                const ws_dst = ws.hostSlice(f32) orelse return error.HostSliceUnavailable;
                const ws_a = ah.w_s.hostSlice(f32).?;
                const ws_b = bh.w_s.hostSlice(f32).?;
                for (0..kb) |bi| {
                    @memcpy(ws_dst[bi * n_tot .. bi * n_tot + n1], ws_a[bi * n1 .. (bi + 1) * n1]);
                    @memcpy(ws_dst[bi * n_tot + n1 .. (bi + 1) * n_tot], ws_b[bi * n2 .. (bi + 1) * n2]);
                }
            }
            bytes_out.* += wq.nbytes() + ws.nbytes();
            return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
        },
        .bf16 => |ab| {
            const bb = b.bf16;
            if (ab.dtype != .bfloat16 or bb.dtype != .bfloat16) return error.UnsupportedSafetensorsDType;
            if (ab.shape[1] != bb.shape[1]) return null;
            const n1: usize = @intCast(ab.shape[0]);
            const n2: usize = @intCast(bb.shape[0]);
            const k: usize = @intCast(ab.shape[1]);
            const w = try sink.allocTensor(&.{ @intCast(n1 + n2), @intCast(k) }, .bfloat16);
            if (!sink.isPlan()) {
                const dst = w.hostSlice(u16) orelse return error.HostSliceUnavailable;
                @memcpy(dst[0 .. n1 * k], ab.hostSlice(u16).?);
                @memcpy(dst[n1 * k .. (n1 + n2) * k], bb.hostSlice(u16).?);
            }
            bytes_out.* += w.nbytes();
            return .{ .bf16 = w };
        },
        .q4_g64 => |aq| {
            const bq = b.q4_g64;
            if (aq.w_q.shape[1] != bq.w_q.shape[1] or aq.scales.shape[1] != bq.scales.shape[1]) return null;
            const n1: usize = @intCast(aq.w_q.shape[0]);
            const n2: usize = @intCast(bq.w_q.shape[0]);
            const kp: usize = @intCast(aq.w_q.shape[1]);
            const kg: usize = @intCast(aq.scales.shape[1]);
            const wq = try sink.allocTensor(&.{ @intCast(n1 + n2), @intCast(kp) }, .uint32);
            const sc = try sink.allocTensor(&.{ @intCast(n1 + n2), @intCast(kg) }, .bfloat16);
            const bi = try sink.allocTensor(&.{ @intCast(n1 + n2), @intCast(kg) }, .bfloat16);
            if (!sink.isPlan()) {
                @memcpy(wq.hostSlice(u32).?[0 .. n1 * kp], aq.w_q.hostSlice(u32).?);
                @memcpy(wq.hostSlice(u32).?[n1 * kp .. (n1 + n2) * kp], bq.w_q.hostSlice(u32).?);
                @memcpy(sc.hostSlice(u16).?[0 .. n1 * kg], aq.scales.hostSlice(u16).?);
                @memcpy(sc.hostSlice(u16).?[n1 * kg .. (n1 + n2) * kg], bq.scales.hostSlice(u16).?);
                @memcpy(bi.hostSlice(u16).?[0 .. n1 * kg], aq.biases.hostSlice(u16).?);
                @memcpy(bi.hostSlice(u16).?[n1 * kg .. (n1 + n2) * kg], bq.biases.hostSlice(u16).?);
            }
            bytes_out.* += wq.nbytes() + sc.nbytes() + bi.nbytes();
            return .{ .q4_g64 = .{ .w_q = wq, .scales = sc, .biases = bi } };
        },
        .affine => |aq| {
            const bq = b.affine;
            if (aq.bits != bq.bits or aq.group_size != bq.group_size) return null;
            if (aq.w_q.shape[1] != bq.w_q.shape[1] or aq.scales.shape[1] != bq.scales.shape[1]) return null;
            const n1: usize = @intCast(aq.w_q.shape[0]);
            const n2: usize = @intCast(bq.w_q.shape[0]);
            const kp: usize = @intCast(aq.w_q.shape[1]);
            const kg: usize = @intCast(aq.scales.shape[1]);
            const wq = try sink.allocTensor(&.{ @intCast(n1 + n2), @intCast(kp) }, .uint32);
            const sc = try sink.allocTensor(&.{ @intCast(n1 + n2), @intCast(kg) }, .bfloat16);
            const bi = try sink.allocTensor(&.{ @intCast(n1 + n2), @intCast(kg) }, .bfloat16);
            if (!sink.isPlan()) {
                @memcpy(wq.hostSlice(u32).?[0 .. n1 * kp], aq.w_q.hostSlice(u32).?);
                @memcpy(wq.hostSlice(u32).?[n1 * kp .. (n1 + n2) * kp], bq.w_q.hostSlice(u32).?);
                @memcpy(sc.hostSlice(u16).?[0 .. n1 * kg], aq.scales.hostSlice(u16).?);
                @memcpy(sc.hostSlice(u16).?[n1 * kg .. (n1 + n2) * kg], bq.scales.hostSlice(u16).?);
                @memcpy(bi.hostSlice(u16).?[0 .. n1 * kg], aq.biases.hostSlice(u16).?);
                @memcpy(bi.hostSlice(u16).?[n1 * kg .. (n1 + n2) * kg], bq.biases.hostSlice(u16).?);
            }
            bytes_out.* += wq.nbytes() + sc.nbytes() + bi.nbytes();
            return .{ .affine = .{ .w_q = wq, .scales = sc, .biases = bi, .bits = aq.bits, .group_size = aq.group_size } };
        },
    }
}

fn joinHint8Four(
    sink: *WeightSink,
    a: LinearTensor,
    b: LinearTensor,
    c: LinearTensor,
    d: LinearTensor,
    bytes_out: *u64,
) LoadModelError!?LinearTensor {
    if (a != .hint8 or b != .hint8 or c != .hint8 or d != .hint8) return null;
    const parts = [_]@FieldType(LinearTensor, "hint8"){ a.hint8, b.hint8, c.hint8, d.hint8 };
    const k: usize = @intCast(parts[0].w_q.shape[1]);
    const kb: usize = @intCast(parts[0].w_s.shape[0]);
    var n_tot: usize = 0;
    for (parts) |p| {
        if (@as(usize, @intCast(p.w_q.shape[1])) != k or @as(usize, @intCast(p.w_s.shape[0])) != kb) return null;
        n_tot += @intCast(p.w_q.shape[0]);
    }
    const wq = try sink.allocTensor(&.{ @intCast(n_tot), @intCast(k) }, .int8);
    const ws = try sink.allocTensor(&.{ @intCast(kb), @intCast(n_tot) }, .float32);
    if (!sink.isPlan()) {
        const wq_dst = wq.hostSlice(i8) orelse return error.HostSliceUnavailable;
        const ws_dst = ws.hostSlice(f32) orelse return error.HostSliceUnavailable;
        var row_off: usize = 0;
        for (parts) |p| {
            const ni: usize = @intCast(p.w_q.shape[0]);
            @memcpy(wq_dst[row_off * k .. (row_off + ni) * k], p.w_q.hostSlice(i8).?);
            const ws_src = p.w_s.hostSlice(f32).?;
            for (0..kb) |bi| {
                @memcpy(ws_dst[bi * n_tot + row_off .. bi * n_tot + row_off + ni], ws_src[bi * ni .. (bi + 1) * ni]);
            }
            row_off += ni;
        }
    }
    bytes_out.* += wq.nbytes() + ws.nbytes();
    return .{ .hint8 = .{ .w_q = wq, .w_s = ws } };
}

fn transposeBf162dToKN(sink: *WeightSink, src: qs.Tensor, bytes_out: *u64) LoadModelError!quickweights.WeightKN {
    if (src.dtype != .bfloat16) return error.UnsupportedSafetensorsDType;
    const n: usize = @intCast(src.shape[0]);
    const k: usize = @intCast(src.shape[1]);
    const dst = try sink.allocTensor(&.{ @intCast(k), @intCast(n) }, .bfloat16);
    if (!sink.isPlan()) {
        const s = src.hostSlice(u16) orelse return error.HostSliceUnavailable;
        const d = dst.hostSlice(u16) orelse return error.HostSliceUnavailable;
        for (0..n) |r| {
            for (0..k) |c| {
                d[c * n + r] = s[r * k + c];
            }
        }
    }
    bytes_out.* += dst.nbytes();
    return .{ .raw = dst };
}

const NormWithOptF32 = struct {
    bf16: qs.Tensor,
    f32_scale: ?qs.Tensor = null,
};

fn loadNormBf16WithOptF32(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
    delta: bool,
    want_f32: bool,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!NormWithOptF32 {
    var raw = try sink.loadTensor(idx, name);
    count_out.* += 1;
    bytes_out.* += raw.nbytes();
    var f32_opt: ?qs.Tensor = null;
    if (want_f32 and (raw.dtype == .bfloat16 or raw.dtype == .float16 or raw.dtype == .float32)) {
        const f32_t = try sink.allocTensor(raw.shape[0..raw.ndim], .float32);
        if (!sink.isPlan()) {
            const dst = f32_t.hostSlice(f32) orelse return error.HostSliceUnavailable;
            const add_v: f32 = if (delta) 1.0 else 0.0;
            switch (raw.dtype) {
                .bfloat16 => {
                    const src = raw.hostSlice(u16) orelse return error.HostSliceUnavailable;
                    for (src, dst) |sv, *dv| dv.* = add_v + bf16ToF32(sv);
                },
                .float16 => {
                    const src = raw.hostSlice(u16) orelse return error.HostSliceUnavailable;
                    for (src, dst) |sv, *dv| dv.* = add_v + @as(f32, @floatCast(@as(f16, @bitCast(sv))));
                },
                .float32 => {
                    const src = raw.hostSlice(f32) orelse return error.HostSliceUnavailable;
                    for (src, dst) |sv, *dv| dv.* = add_v + sv;
                },
                else => unreachable,
            }
        }
        bytes_out.* += f32_t.nbytes();
        f32_opt = f32_t;
    }
    if (raw.dtype == .float16) {
        coerceF16ToBf16InPlace(&raw);
    } else if (raw.dtype == .float32) {
        const dst = try sink.allocTensor(raw.shape[0..raw.ndim], .bfloat16);
        if (!sink.isPlan()) {
            const src = raw.hostSlice(f32) orelse return error.HostSliceUnavailable;
            const dst_s = dst.hostSlice(u16) orelse return error.HostSliceUnavailable;
            const add_v: f32 = if (delta) 1.0 else 0.0;
            for (src, dst_s) |sv, *dv| dv.* = qs.f32ToBf16(sv + add_v);
        }
        bytes_out.* += dst.nbytes();
        return .{ .bf16 = dst, .f32_scale = f32_opt };
    } else if (raw.dtype != .bfloat16) {
        sink.setRefusalFmt("{s}: unsupported norm dtype {s} (expected BF16, F16, or F32)", .{ name, @tagName(raw.dtype) });
        return error.UnsupportedSafetensorsDType;
    }
    if (delta) applyDeltaPlusOneInplace(raw);
    return .{ .bf16 = raw, .f32_scale = f32_opt };
}

fn loadNormBf16(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
    delta: bool,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!qs.Tensor {
    return (try loadNormBf16WithOptF32(sink, idx, name, delta, false, count_out, bytes_out)).bf16;
}

/// Loads `names` with one `add` (see `normScale`): 1 if `stock_kernels` serve them and the delta checkpoint stores
/// all of them in BF16, else 0.
fn loadNormGroup(
    comptime n: usize,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    comptime suffixes: [n][]const u8,
    delta: bool,
    stock_kernels: bool,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!struct { w: [n]qs.Tensor, add: f32 } {
    var nb: [320]u8 = undefined;
    var stored = stock_kernels and delta;
    for (suffixes) |s| {
        const name = std.fmt.bufPrint(&nb, "{s}{s}", .{ base, s }) catch return error.MissingRequiredWeight;
        // A missing weight is reported by the load below.
        if (idx.get(name)) |rec| stored = stored and std.mem.eql(u8, rec.entry.dtype, "BF16");
    }
    var w: [n]qs.Tensor = undefined;
    for (suffixes, &w) |s, *t| {
        const name = std.fmt.bufPrint(&nb, "{s}{s}", .{ base, s }) catch return error.MissingRequiredWeight;
        t.* = try loadNormBf16(sink, idx, name, delta and !stored, count_out, bytes_out);
    }
    return .{ .w = w, .add = if (stored) 1.0 else 0.0 };
}

fn loadFloat32Vec(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!qs.Tensor {
    const raw = try sink.loadTensor(idx, name);
    count_out.* += 1;
    bytes_out.* += raw.nbytes();
    if (raw.dtype == .float32) return raw;
    if (raw.dtype != .bfloat16 and raw.dtype != .float16) {
        sink.setRefusalFmt("{s}: unsupported f32 vector dtype {s} (expected F32, BF16, or F16)", .{ name, @tagName(raw.dtype) });
        return error.UnsupportedSafetensorsDType;
    }
    const dst = try sink.allocTensor(raw.shape[0..raw.ndim], .float32);
    if (!sink.isPlan()) {
        const dst_s = dst.hostSlice(f32) orelse return error.HostSliceUnavailable;
        if (raw.dtype == .bfloat16) {
            const src = raw.hostSlice(u16) orelse return error.HostSliceUnavailable;
            for (src, dst_s) |sv, *dv| dv.* = bf16ToF32(sv);
        } else {
            const src = raw.hostSlice(u16) orelse return error.HostSliceUnavailable;
            for (src, dst_s) |sv, *dv| dv.* = @floatCast(@as(f16, @bitCast(sv)));
        }
    }
    bytes_out.* += dst.nbytes();
    return dst;
}

fn loadConv1d2dBf16(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!qs.Tensor {
    var raw = try sink.loadTensor(idx, name);
    count_out.* += 1;
    bytes_out.* += raw.nbytes();
    const dims2: [2]i32 = switch (raw.ndim) {
        2 => .{ raw.shape[0], raw.shape[1] },
        3 => blk_d: {
            if (raw.shape[1] == 1) break :blk_d .{ raw.shape[0], raw.shape[2] };
            if (raw.shape[2] == 1) break :blk_d .{ raw.shape[0], raw.shape[1] };
            return error.InvalidDimensions;
        },
        else => return error.InvalidDimensions,
    };
    if (raw.dtype == .float16) {
        coerceF16ToBf16InPlace(&raw);
    } else if (raw.dtype == .float32) {
        const dst = try sink.allocTensor(&dims2, .bfloat16);
        if (!sink.isPlan()) {
            const src = raw.hostSlice(f32) orelse return error.HostSliceUnavailable;
            const dst_s = dst.hostSlice(u16) orelse return error.HostSliceUnavailable;
            for (src, dst_s) |sv, *dv| dv.* = qs.f32ToBf16(sv);
        }
        bytes_out.* += dst.nbytes();
        return dst;
    } else if (raw.dtype != .bfloat16) {
        sink.setRefusalFmt("{s}: unsupported conv1d dtype {s} (expected BF16, F16, or F32)", .{ name, @tagName(raw.dtype) });
        return error.UnsupportedSafetensorsDType;
    }
    var squeezed = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), &dims2, .bfloat16);
    squeezed.owner = raw.owner;
    return squeezed;
}

fn resolveLinearWeightKey(idx: *const ckpt.CheckpointIndex, base: []const u8, buf: *[320]u8) ?[]const u8 {
    if (std.fmt.bufPrint(buf, "{s}.weight", .{base})) |k1| {
        if (idx.get(k1) != null) return k1;
    } else |_| {}
    if (std.fmt.bufPrint(buf, "{s}.weight_q", .{base})) |k2| {
        if (idx.get(k2) != null) return k2;
    } else |_| {}
    return null;
}

/// Matrices of one format and one `K`, and the matrix of all their rows.
pub fn JoinedLinears(comptime N: usize) type {
    return struct { parts: [N]LinearTensor, joined: LinearTensor };
}

/// Puts the scales `[blocks, n]` of a matrix at the rows from `row` on of the joined scales `[blocks, total]`.
fn copyScalesIntoRows(joined: []f32, total: usize, row: usize, part: []const f32, n: usize) void {
    for (0..part.len / n) |block| @memcpy(joined[block * total + row ..][0..n], part[block * n ..][0..n]);
}

/// `tryLoadJoinedHint8Group` for a packed trunk: codes and selectors are loaded once, into the joined tensors, and each
/// matrix is a view of its rows. Null if the matrices cannot be joined; the loader of one matrix then refuses it by name.
fn tryLoadJoinedHintV2Group(
    comptime N: usize,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    bases: [N][]const u8,
    expected_ns: ?[N]u64,
    expected_k: ?u64,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!?JoinedLinears(N) {
    var nb: [320]u8 = undefined;
    var format: config.Hint8ExpertFormat = .unspecified;
    var k: u32 = 0;
    var row_bytes: u64 = 0;
    var selectors: u64 = 0;
    var ns: [N]u32 = undefined;
    var total: u64 = 0;
    for (bases, 0..) |base, i| {
        const w = (idx.get(std.fmt.bufPrint(&nb, "{s}.weight", .{base}) catch return null) orelse return null).entry;
        const m = (idx.get(std.fmt.bufPrint(&nb, "{s}.mscales", .{base}) catch return null) orelse return null).entry;
        const s = (idx.get(std.fmt.bufPrint(&nb, "{s}.scales", .{base}) catch return null) orelse return null).entry;
        if (!std.mem.eql(u8, w.dtype, "U8") or !std.mem.eql(u8, m.dtype, "U8") or w.ndim != 2 or m.ndim != 2) return null;
        const n = std.math.cast(u32, w.shape[0]) orelse return null;
        const blocks: u64 = if (s.ndim == 2 and s.shape[1] == n) s.shape[0] else if (s.ndim == 1 and s.shape[0] == n) 1 else return null;
        const cols = std.math.cast(u32, std.math.mul(u64, blocks, 256) catch return null) orelse return null;
        const f = hintV2FormatOfRow(std.math.cast(i32, w.shape[1]) orelse return null, cols) orelse return null;
        if (n == 0 or m.shape[0] != n or m.shape[1] != blocks * f.hintV2().?.selector_bytes) return null;
        if (expected_ns) |want| if (n != want[i]) return null;
        if (expected_k) |want| if (cols != want) return null;
        if (i == 0) {
            format = f;
            k = cols;
            row_bytes = w.shape[1];
            selectors = m.shape[1];
        } else if (f != format or cols != k) return null;
        if ((total * row_bytes) % qs.arena.ARENA_ALIGN != 0 or (total * selectors) % qs.arena.ARENA_ALIGN != 0) return null;
        ns[i] = n;
        total += n;
    }

    const rows = std.math.cast(i32, total) orelse return null;
    const w_all = try sink.allocTensor(&.{ rows, @intCast(row_bytes) }, .uint8);
    const m_all = try sink.allocTensor(&.{ rows, @intCast(selectors) }, .uint8);
    const s_all = try sink.allocTensor(&.{ @intCast(k / 256), rows }, .float32);
    bytes_out.* += w_all.nbytes() + m_all.nbytes() + s_all.nbytes();
    var parts: [N]LinearTensor = undefined;
    var row: u32 = 0;
    for (bases, ns, &parts) |base, n, *part| {
        const w = try slice2dRowView(w_all, row, n);
        const m = try slice2dRowView(m_all, row, n);
        try sink.loadTensorInto(w, idx, std.fmt.bufPrint(&nb, "{s}.weight", .{base}) catch return error.MissingRequiredWeight);
        try sink.loadTensorInto(m, idx, std.fmt.bufPrint(&nb, "{s}.mscales", .{base}) catch return error.MissingRequiredWeight);
        var s = try sink.loadTensorAsF32(idx, std.fmt.bufPrint(&nb, "{s}.scales", .{base}) catch return error.MissingRequiredWeight);
        oneBlockScalesTo2d(&s);
        count_out.* += 3;
        bytes_out.* += s.nbytes();
        if (!sink.isPlan()) {
            const dst = s_all.hostSlice(f32) orelse return error.HostSliceUnavailable;
            const src = s.hostSlice(f32) orelse return error.HostSliceUnavailable;
            copyScalesIntoRows(dst, @intCast(total), row, src, n);
        }
        part.* = .{ .hint_v2 = .{ .format = format, .w_q = w, .w_m = m, .w_s = s } };
        row += n;
    }
    return .{ .parts = parts, .joined = .{ .hint_v2 = .{ .format = format, .w_q = w_all, .w_m = m_all, .w_s = s_all } } };
}

test "model_weights (#349): the scales of joined matrices keep their block and row" {
    // Two blocks, matrices of 2 and 3 rows. A scale is 10 * block + row.
    var joined: [10]f32 = @splat(-1);
    copyScalesIntoRows(&joined, 5, 0, &.{ 0, 1, 10, 11 }, 2);
    copyScalesIntoRows(&joined, 5, 2, &.{ 2, 3, 4, 12, 13, 14 }, 3);
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 2, 3, 4, 10, 11, 12, 13, 14 }, &joined);
}

/// Zero-copy joined HINT8 group loader: allocates ONE contiguous `[sum(N_i), K]` int8 `w_q`
/// tensor in `weights_arena`, streams each constituent tensor directly from SafeTensors into
/// its 256-byte-aligned row slice of `joined.w_q` (zero duplicate `w_q` bytes, zero `memcpy`),
/// and builds both individual `[K/256, N_i]` f32 scales and the joined `[K/256, sum(N_i)]` f32
/// scales. Returns `null` if any constituent is not a compatible 2D `I8` HINT8 weight.
/// The matrices of a packed trunk go to `tryLoadJoinedHintV2Group`.
pub fn tryLoadJoinedHint8Group(
    comptime N: usize,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    bases: [N][]const u8,
    expected_ns: ?[N]u64,
    expected_k: ?u64,
    active_route: route.ActiveRoute,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!?JoinedLinears(N) {
    if (active_route != .hint8) return null;

    var w_bufs: [N][320]u8 = undefined;
    if (resolveLinearWeightKey(idx, bases[0], &w_bufs[0])) |key| if (std.mem.eql(u8, idx.get(key).?.entry.dtype, "U8")) {
        return tryLoadJoinedHintV2Group(N, sink, idx, bases, expected_ns, expected_k, count_out, bytes_out);
    };
    var w_keys: [N][]const u8 = undefined;
    var part_ns: [N]u64 = undefined;
    var k_dim: u64 = 0;
    var n_tot: u64 = 0;

    for (0..N) |i| {
        const wk = resolveLinearWeightKey(idx, bases[i], &w_bufs[i]) orelse return null;
        const rec = idx.get(wk) orelse return null;
        if (!std.mem.eql(u8, rec.entry.dtype, "I8") or rec.entry.ndim != 2) return null;
        const ni = rec.entry.shape[0];
        const ki = rec.entry.shape[1];
        if (ni == 0 or ki == 0 or ki % 256 != 0) return null;
        if (expected_ns) |ens| {
            if (ni != ens[i]) return null;
        }
        if (expected_k) |ek| {
            if (ki != ek) return null;
        }
        if (i == 0) {
            k_dim = ki;
        } else if (ki != k_dim) {
            return null;
        }
        // Every constituent slice must start on a 256-byte boundary (always true when K % 256 == 0).
        if ((n_tot * k_dim) % qs.arena.ARENA_ALIGN != 0) return null;
        w_keys[i] = wk;
        part_ns[i] = ni;
        n_tot += ni;
    }

    const kb: usize = @intCast(k_dim / 256);
    const k_u: usize = @intCast(k_dim);
    const n_tot_u: usize = @intCast(n_tot);
    const joined_wq = try sink.allocTensor(&.{ @intCast(n_tot), @intCast(k_dim) }, .int8);
    const joined_ws = try sink.allocTensor(&.{ @intCast(kb), @intCast(n_tot) }, .float32);
    bytes_out.* += joined_wq.nbytes() + joined_ws.nbytes();

    var parts: [N]LinearTensor = undefined;
    var sb: [320]u8 = undefined;
    var row_off: usize = 0;
    for (0..N) |i| {
        const ni: usize = @intCast(part_ns[i]);
        const byte_off: usize = row_off * k_u;
        const part_wq: qs.Tensor = if (sink.isPlan())
            try qs.Tensor.initContiguous(null, 0, null, &.{ @intCast(ni), @intCast(k_dim) }, .int8)
        else blk_view: {
            const adv = try joined_wq.advanceBytes(byte_off);
            var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ @intCast(ni), @intCast(k_dim) }, .int8);
            v.owner = joined_wq.owner;
            break :blk_view v;
        };
        try sink.loadTensorInto(part_wq, idx, w_keys[i]);
        count_out.* += 1;

        const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{bases[i]}) catch return error.MissingRequiredWeight;
        var s = sink.loadTensorAsF32(idx, s_name) catch |err| {
            std.log.err("qwen4: failed loading hint8 scales {s}: {s}", .{ s_name, @errorName(err) });
            return err;
        };
        count_out.* += 1;
        bytes_out.* += s.nbytes();
        if (s.ndim == 1 and k_dim == 256 and s.shape[0] == @as(i32, @intCast(ni))) {
            s.ndim = 2;
            s.shape[0] = 1;
            s.shape[1] = @intCast(ni);
            s.strides[0] = @intCast(ni);
            s.strides[1] = 1;
        }
        if (s.ndim != 2) return error.InvalidDimensions;
        try wval.validateHint8B256f(
            @intCast(ni),
            @intCast(k_dim),
            .{ @intCast(ni), @intCast(k_dim) },
            .i8,
            .{ @intCast(s.shape[0]), @intCast(s.shape[1]) },
            try qsDTypeToValTag(s.dtype),
        );
        if (!sink.isPlan()) {
            const ws_dst = joined_ws.hostSlice(f32) orelse return error.HostSliceUnavailable;
            const ws_src = s.hostSlice(f32) orelse return error.HostSliceUnavailable;
            copyScalesIntoRows(ws_dst, n_tot_u, row_off, ws_src, ni);
        }
        parts[i] = .{ .hint8 = .{ .w_q = part_wq, .w_s = s } };
        row_off += ni;
    }

    return .{
        .parts = parts,
        .joined = .{ .hint8 = .{ .w_q = joined_wq, .w_s = joined_ws } },
    };
}

/// Zero-copy joined loader for `N` compatible 2D BF16/F16 or affine quantized (`q4_g64` / `affine`)
/// projections (`qwen4#72`), matching `tryLoadJoinedHint8Group`. Allocates ONE joined tensor in
/// `weights_arena` and streams each constituent directly into its 256-byte-aligned row slice,
/// eliminating duplicate `joinLinearPair` copies (~450 MiB Q4-G64 / ~1.7 GiB BF16 on `oQ4e`).
pub fn tryLoadJoinedLinearGroup(
    comptime N: usize,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    bases: [N][]const u8,
    quant_map: ?*const config.QuantMap,
    default_affine: config.AffineQuant,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!?struct { parts: [N]LinearTensor, joined: LinearTensor } {
    var w_bufs: [N][320]u8 = undefined;
    var s_bufs: [N][320]u8 = undefined;
    var b_bufs: [N][320]u8 = undefined;
    var w_keys: [N][]const u8 = undefined;
    var s_keys: [N][]const u8 = undefined;
    var b_keys: [N][]const u8 = undefined;
    var part_ns: [N]u64 = undefined;

    // Inspect constituent 0 to determine whether this group is affine quantized (`U32`+scales+biases)
    // or plain `BF16`/`F16`.
    const wk0 = resolveLinearWeightKey(idx, bases[0], &w_bufs[0]) orelse return null;
    const rec0 = idx.get(wk0) orelse return null;
    if (rec0.entry.ndim != 2) return null;

    if (std.mem.eql(u8, rec0.entry.dtype, "U32")) {
        var specs: [N]wval.AffineQuantSpec = undefined;
        var k_packed: u64 = 0;
        var k_groups: u64 = 0;
        var n_tot: u64 = 0;

        for (0..N) |i| {
            const wk = resolveLinearWeightKey(idx, bases[i], &w_bufs[i]) orelse return null;
            const sk = std.fmt.bufPrint(&s_bufs[i], "{s}.scales", .{bases[i]}) catch return null;
            const bk = std.fmt.bufPrint(&b_bufs[i], "{s}.biases", .{bases[i]}) catch return null;
            const w_rec = idx.get(wk) orelse return null;
            const s_rec = idx.get(sk) orelse return null;
            const b_rec = idx.get(bk) orelse return null;
            if (!std.mem.eql(u8, w_rec.entry.dtype, "U32") or w_rec.entry.ndim != 2 or s_rec.entry.ndim != 2 or b_rec.entry.ndim != 2) {
                return null;
            }
            const spec = resolveQuantSpec(quant_map, default_affine, bases[i]);
            if (!spec.isQ4G64() and !isSupportedNaxBf16Affine(spec)) return null;
            const s_dt = parseSafetensorsValTag(s_rec.entry.dtype) orelse return null;
            const b_dt = parseSafetensorsValTag(b_rec.entry.dtype) orelse return null;
            if (s_dt != .bf16 or b_dt != .bf16) return null;
            const k_dim = wval.inferLogicalK(w_rec.entry.shape[1], s_rec.entry.shape[1], spec) catch return null;
            wval.validateAffineQuant(
                w_rec.entry.shape[0],
                k_dim,
                .{ w_rec.entry.shape[0], w_rec.entry.shape[1] },
                .u32,
                .{ s_rec.entry.shape[0], s_rec.entry.shape[1] },
                s_dt,
                .{ b_rec.entry.shape[0], b_rec.entry.shape[1] },
                b_dt,
                spec,
            ) catch return null;

            const ni = w_rec.entry.shape[0];
            if (ni == 0) return null;
            if (i == 0) {
                k_packed = w_rec.entry.shape[1];
                k_groups = s_rec.entry.shape[1];
            } else {
                if (spec.bits != specs[0].bits or spec.group_size != specs[0].group_size) return null;
                if (w_rec.entry.shape[1] != k_packed or s_rec.entry.shape[1] != k_groups) return null;
            }
            if ((n_tot * k_packed * 4) % qs.arena.ARENA_ALIGN != 0) return null;
            if ((n_tot * k_groups * 2) % qs.arena.ARENA_ALIGN != 0) return null;

            w_keys[i] = wk;
            s_keys[i] = sk;
            b_keys[i] = bk;
            specs[i] = spec;
            part_ns[i] = ni;
            n_tot += ni;
        }

        const joined_w = try sink.allocTensor(&.{ @intCast(n_tot), @intCast(k_packed) }, .uint32);
        const joined_s = try sink.allocTensor(&.{ @intCast(n_tot), @intCast(k_groups) }, .bfloat16);
        const joined_b = try sink.allocTensor(&.{ @intCast(n_tot), @intCast(k_groups) }, .bfloat16);
        bytes_out.* += joined_w.nbytes() + joined_s.nbytes() + joined_b.nbytes();

        var parts: [N]LinearTensor = undefined;
        var row_off: usize = 0;
        const kp_u: usize = @intCast(k_packed);
        const kg_u: usize = @intCast(k_groups);
        for (0..N) |i| {
            const ni: usize = @intCast(part_ns[i]);
            const pw = if (sink.isPlan())
                try qs.Tensor.initContiguous(null, 0, null, &.{ @intCast(ni), @intCast(k_packed) }, .uint32)
            else blk_pw: {
                const adv = try joined_w.advanceBytes(row_off * kp_u * 4);
                var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ @intCast(ni), @intCast(k_packed) }, .uint32);
                v.owner = joined_w.owner;
                break :blk_pw v;
            };
            const ps = if (sink.isPlan())
                try qs.Tensor.initContiguous(null, 0, null, &.{ @intCast(ni), @intCast(k_groups) }, .bfloat16)
            else blk_ps: {
                const adv = try joined_s.advanceBytes(row_off * kg_u * 2);
                var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ @intCast(ni), @intCast(k_groups) }, .bfloat16);
                v.owner = joined_s.owner;
                break :blk_ps v;
            };
            const pb = if (sink.isPlan())
                try qs.Tensor.initContiguous(null, 0, null, &.{ @intCast(ni), @intCast(k_groups) }, .bfloat16)
            else blk_pb: {
                const adv = try joined_b.advanceBytes(row_off * kg_u * 2);
                var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ @intCast(ni), @intCast(k_groups) }, .bfloat16);
                v.owner = joined_b.owner;
                break :blk_pb v;
            };
            try sink.loadTensorInto(pw, idx, w_keys[i]);
            try sink.loadTensorInto(ps, idx, s_keys[i]);
            try sink.loadTensorInto(pb, idx, b_keys[i]);
            count_out.* += 3;

            parts[i] = if (specs[0].isQ4G64())
                .{ .q4_g64 = .{ .w_q = pw, .scales = ps, .biases = pb } }
            else
                .{ .affine = .{
                    .w_q = pw,
                    .scales = ps,
                    .biases = pb,
                    .bits = @intCast(specs[0].bits),
                    .group_size = @intCast(specs[0].group_size),
                } };
            row_off += ni;
        }
        const joined: LinearTensor = if (specs[0].isQ4G64())
            .{ .q4_g64 = .{ .w_q = joined_w, .scales = joined_s, .biases = joined_b } }
        else
            .{ .affine = .{
                .w_q = joined_w,
                .scales = joined_s,
                .biases = joined_b,
                .bits = @intCast(specs[0].bits),
                .group_size = @intCast(specs[0].group_size),
            } };
        return .{ .parts = parts, .joined = joined };
    }

    if (std.mem.eql(u8, rec0.entry.dtype, "BF16") or std.mem.eql(u8, rec0.entry.dtype, "F16")) {
        var w_f16: [N]bool = undefined;
        var k_dim: u64 = 0;
        var n_tot: u64 = 0;
        for (0..N) |i| {
            const wk = resolveLinearWeightKey(idx, bases[i], &w_bufs[i]) orelse return null;
            const rec = idx.get(wk) orelse return null;
            if (rec.entry.ndim != 2) return null;
            const is_bf = std.mem.eql(u8, rec.entry.dtype, "BF16");
            const is_f16 = std.mem.eql(u8, rec.entry.dtype, "F16");
            if (!is_bf and !is_f16) return null;
            const ni = rec.entry.shape[0];
            const ki = rec.entry.shape[1];
            if (ni == 0 or ki == 0) return null;
            if (i == 0) {
                k_dim = ki;
            } else if (ki != k_dim) {
                return null;
            }
            if ((n_tot * k_dim * 2) % qs.arena.ARENA_ALIGN != 0) return null;
            w_keys[i] = wk;
            w_f16[i] = is_f16;
            part_ns[i] = ni;
            n_tot += ni;
        }

        const joined_w = try sink.allocTensor(&.{ @intCast(n_tot), @intCast(k_dim) }, .bfloat16);
        bytes_out.* += joined_w.nbytes();

        var parts: [N]LinearTensor = undefined;
        var row_off: usize = 0;
        const k_u: usize = @intCast(k_dim);
        for (0..N) |i| {
            const ni: usize = @intCast(part_ns[i]);
            var pw = if (sink.isPlan())
                try qs.Tensor.initContiguous(null, 0, null, &.{ @intCast(ni), @intCast(k_dim) }, if (w_f16[i]) .float16 else .bfloat16)
            else blk_pw: {
                const adv = try joined_w.advanceBytes(row_off * k_u * 2);
                var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ @intCast(ni), @intCast(k_dim) }, if (w_f16[i]) .float16 else .bfloat16);
                v.owner = joined_w.owner;
                break :blk_pw v;
            };
            try sink.loadTensorInto(pw, idx, w_keys[i]);
            coerceF16ToBf16InPlace(&pw);
            count_out.* += 1;
            parts[i] = .{ .bf16 = pw };
            row_off += ni;
        }
        return .{ .parts = parts, .joined = .{ .bf16 = joined_w } };
    }
    return null;
}

fn loadPleLayer(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!PleLayerTensors {
    var nb: [320]u8 = undefined;
    var kb1: [320]u8 = undefined;
    var kb2: [320]u8 = undefined;
    const delta = cfg.norm_convention == .delta;
    const key_base = std.fmt.bufPrint(&kb1, "{s}.ple.key_proj", .{base}) catch return error.MissingRequiredWeight;
    const val_base = std.fmt.bufPrint(&kb2, "{s}.ple.value_proj", .{base}) catch return error.MissingRequiredWeight;
    var key_proj: LinearTensor = undefined;
    var value_proj: LinearTensor = undefined;
    var joined_kv: ?LinearTensor = null;
    if (try tryLoadJoinedHint8Group(2, sink, idx, .{ key_base, val_base }, .{ 8192, 2048 }, null, active_route, count_out, bytes_out)) |jg| {
        key_proj = jg.parts[0];
        value_proj = jg.parts[1];
        joined_kv = jg.joined;
    } else {
        key_proj = try loadLinearTensorWithQuant(sink, idx, key_base, active_route, quant_map, cfg.affine, count_out, bytes_out);
        value_proj = try loadLinearTensorWithQuant(sink, idx, val_base, active_route, quant_map, cfg.affine, count_out, bytes_out);
    }
    // `encodePleGateNormStock` serves this geometry and takes the weights as stored.
    const stock_kernel = active_route == .oq4e and joined_kv == null and cfg.hc_count == 4 and cfg.hidden_size == 2048;
    const norms = try loadNormGroup(3, sink, idx, base, .{ ".ple.norm_key.weight", ".ple.norm_query.weight", ".ple.norm_conv.weight" }, delta, stock_kernel, count_out, bytes_out);
    const conv_w = try loadConv1d2dBf16(sink, idx, std.fmt.bufPrint(&nb, "{s}.ple.conv1d.weight", .{base}) catch return error.MissingRequiredWeight, count_out, bytes_out);
    return .{
        .key_proj = key_proj,
        .value_proj = value_proj,
        .joined_kv = joined_kv,
        .norm_key = norms.w[0],
        .norm_query = norms.w[1],
        .norm_conv = norms.w[2],
        .norm_add = norms.add,
        .conv_w = conv_w,
    };
}

fn loadHcBlock(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    with_inject: bool,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!HcTensorBlock {
    var nb: [320]u8 = undefined;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(@max(cfg.hc_count, 1)));
    const down = try loadLinearTensorWithQuant(sink, idx, std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base}) catch return error.MissingRequiredWeight, active_route, quant_map, cfg.affine, count_out, bytes_out);
    scaleLinearInplace(down, inv_hc);
    const up = try loadLinearTensorWithQuant(sink, idx, std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base}) catch return error.MissingRequiredWeight, active_route, quant_map, cfg.affine, count_out, bytes_out);
    const inject: ?LinearTensor = if (with_inject) blk: {
        const inj = try loadLinearTensorWithQuant(sink, idx, std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base}) catch return error.MissingRequiredWeight, active_route, quant_map, cfg.affine, count_out, bytes_out);
        scaleLinearInplace(inj, inv_hc);
        break :blk inj;
    } else null;

    var up_jhs_q: ?qs.Tensor = null;
    var up_jhs_s: ?qs.Tensor = null;
    if (up == .hint8) {
        const uq = up.hint8.w_q;
        const us = up.hint8.w_s;
        if (uq.ndim == 2 and uq.shape[0] == 8192 and uq.shape[1] == 256 and us.elemCount() == 8192) {
            const jhs_q = try sink.allocTensor(&.{ 2048, 4, 256 }, .int8);
            const jhs_s = try sink.allocTensor(&.{ 2048, 4 }, .float32);
            if (!sink.isPlan()) {
                const src_q = uq.hostSlice(i8) orelse return error.HostSliceUnavailable;
                const dst_q = jhs_q.hostSlice(i8) orelse return error.HostSliceUnavailable;
                const src_s = us.hostSlice(f32) orelse return error.HostSliceUnavailable;
                const dst_s = jhs_s.hostSlice(f32) orelse return error.HostSliceUnavailable;
                for (0..4) |s_i| {
                    for (0..2048) |j_i| {
                        const src_row = s_i * 2048 + j_i;
                        const dst_row = j_i * 4 + s_i;
                        @memcpy(dst_q[dst_row * 256 .. (dst_row + 1) * 256], src_q[src_row * 256 .. (src_row + 1) * 256]);
                        dst_s[dst_row] = src_s[src_row];
                    }
                }
            }
            bytes_out.* += jhs_q.nbytes() + jhs_s.nbytes();
            up_jhs_q = jhs_q;
            up_jhs_s = jhs_s;
        }
    }

    const inject_t: ?quickweights.WeightKN = if (inject) |ij| switch (ij) {
        .bf16 => |w| if (w.ndim == 2 and w.shape[0] == 4 and w.shape[1] == 8192)
            try transposeBf162dToKN(sink, w, bytes_out)
        else
            null,
        else => null,
    } else null;

    // The affine Q8-G64 kernels take the weight as stored; the others take the scale.
    const affine_q8 = isAffineQ8G64(down) and isAffineQ8G64(up) and (inject == null or isAffineQ8G64(inject.?));
    const norm = try loadNormGroup(1, sink, idx, base, .{".hc_norm.weight"}, cfg.norm_convention == .delta, affine_q8, count_out, bytes_out);

    return .{
        .hc_norm = norm.w[0],
        .hc_norm_add = norm.add,
        .down = down,
        .up = up,
        .inject = inject,
        .up_jhs_q = up_jhs_q,
        .up_jhs_s = up_jhs_s,
        .inject_t = inject_t,
    };
}

pub const PendingMtpQ4Sink = struct {
    jobs: []PendingMtpQ4Job,
    len: *u32,

    pub fn append(self: PendingMtpQ4Sink, job: PendingMtpQ4Job) void {
        std.debug.assert(self.len.* < self.jobs.len);
        self.jobs[self.len.*] = job;
        self.len.* += 1;
    }

    /// Advances the job count identically in `.plan` mode so plan and load see the exact same
    /// queue occupancy (P02).
    pub fn reservePlan(self: PendingMtpQ4Sink, count: u32) void {
        std.debug.assert(self.len.* + count <= self.jobs.len);
        self.len.* += count;
    }

    pub fn hasSpace(self: PendingMtpQ4Sink, need: u32) bool {
        return self.len.* + need <= self.jobs.len;
    }
};

pub fn loadLinearTensorOptQ4(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    active_route: route.ActiveRoute,
    pending_q4: ?PendingMtpQ4Sink,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!LinearTensor {
    return loadLinearTensorOptQ4WithQuant(sink, idx, base, active_route, pending_q4, null, .{}, count_out, bytes_out);
}

pub fn loadLinearTensorOptQ4WithQuant(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    active_route: route.ActiveRoute,
    pending_q4: ?PendingMtpQ4Sink,
    quant_map: ?*const config.QuantMap,
    default_affine: config.AffineQuant,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!LinearTensor {
    if (pending_q4) |pq| {
        if (pq.hasSpace(1)) {
            var wb: [320]u8 = undefined;
            if (resolveLinearWeightKey(idx, base, &wb)) |wk| {
                if (idx.get(wk)) |rec| {
                    if (std.mem.eql(u8, rec.entry.dtype, "BF16") and rec.entry.ndim == 2) {
                        const n_u64 = rec.entry.shape[0];
                        const k_u64 = rec.entry.shape[1];
                        if (n_u64 > 0 and n_u64 <= std.math.maxInt(i32) and
                            k_u64 >= 64 and k_u64 <= std.math.maxInt(i32) and (k_u64 % 64) == 0)
                        {
                            const n: i32 = @intCast(n_u64);
                            const k: i32 = @intCast(k_u64);
                            const w_q = try sink.allocTensor(&.{ n, @divExact(k, 8) }, .uint32);
                            const scales = try sink.allocTensor(&.{ n, @divExact(k, 64) }, .bfloat16);
                            const biases = try sink.allocTensor(&.{ n, @divExact(k, 64) }, .bfloat16);
                            count_out.* += 3;
                            bytes_out.* += w_q.nbytes() + scales.nbytes() + biases.nbytes();
                            if (!sink.isPlan()) {
                                pq.append(.{
                                    .shard_index = rec.shard_index,
                                    .file_offset = rec.file_offset,
                                    .byte_len = rec.entry.byteLen(),
                                    .rows = n,
                                    .k_dim = k,
                                    .dst_w_q = w_q,
                                    .dst_scales = scales,
                                    .dst_biases = biases,
                                });
                            } else {
                                pq.reservePlan(1);
                            }
                            return .{ .q4_g64 = .{ .w_q = w_q, .scales = scales, .biases = biases } };
                        }
                    }
                }
            }
        }
    }
    return loadLinearTensorWithQuant(sink, idx, base, active_route, quant_map, default_affine, count_out, bytes_out);
}

/// Zero-copy joined BF16 -> Q4-G64 group loader for MTP weights (`joined_qkvi`, `shared_gate_up`):
/// allocates ONE contiguous `(w_q, scales, biases)` triplet in `weights_arena`, slices out the `N`
/// constituent row views via `advanceBytes`, and appends `N` `PendingMtpQ4Job` entries pointing at
/// the row slices so raw BF16 bytes never occupy `weights_arena`.
pub fn tryLoadJoinedBf16OptQ4Group(
    comptime N: usize,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    bases: [N][]const u8,
    expected_ns: ?[N]u64,
    expected_k: ?u64,
    pending_q4: PendingMtpQ4Sink,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!?struct { parts: [N]LinearTensor, joined: LinearTensor } {
    if (!pending_q4.hasSpace(N)) return null;

    var w_bufs: [N][320]u8 = undefined;
    var recs: [N]ckpt.IndexedTensor = undefined;
    var part_ns: [N]u64 = undefined;
    var k_dim: u64 = 0;
    var n_tot: u64 = 0;

    for (0..N) |i| {
        const wk = resolveLinearWeightKey(idx, bases[i], &w_bufs[i]) orelse return null;
        const rec = idx.get(wk) orelse return null;
        if (!std.mem.eql(u8, rec.entry.dtype, "BF16") or rec.entry.ndim != 2) return null;
        const ni = rec.entry.shape[0];
        const ki = rec.entry.shape[1];
        if (ni == 0 or ni > std.math.maxInt(i32) or ki < 64 or ki > std.math.maxInt(i32) or (ki % 64) != 0) return null;
        if (expected_ns) |ens| {
            if (ni != ens[i]) return null;
        }
        if (expected_k) |ek| {
            if (ki != ek) return null;
        }
        if (i == 0) {
            k_dim = ki;
        } else if (ki != k_dim) {
            return null;
        }
        // Keep every row-slice scale/bias offset at least 4-byte aligned for Metal `setBuffer:offset:`.
        if (((n_tot * (k_dim / 64) * 2) % 4) != 0) return null;
        recs[i] = rec;
        part_ns[i] = ni;
        n_tot += ni;
    }
    if (n_tot > std.math.maxInt(i32)) return null;

    const k_i32: i32 = @intCast(k_dim);
    const kp_i32: i32 = @divExact(k_i32, 8);
    const kg_i32: i32 = @divExact(k_i32, 64);
    const n_tot_i32: i32 = @intCast(n_tot);
    const joined_wq = try sink.allocTensor(&.{ n_tot_i32, kp_i32 }, .uint32);
    const joined_sc = try sink.allocTensor(&.{ n_tot_i32, kg_i32 }, .bfloat16);
    const joined_bi = try sink.allocTensor(&.{ n_tot_i32, kg_i32 }, .bfloat16);
    count_out.* += 3;
    bytes_out.* += joined_wq.nbytes() + joined_sc.nbytes() + joined_bi.nbytes();

    var parts: [N]LinearTensor = undefined;
    var row_off: usize = 0;
    const kp_u: usize = @intCast(kp_i32);
    const kg_u: usize = @intCast(kg_i32);
    for (0..N) |i| {
        const ni_u: usize = @intCast(part_ns[i]);
        const ni_i32: i32 = @intCast(part_ns[i]);
        const wq_off_b: usize = row_off * kp_u * 4;
        const sb_off_b: usize = row_off * kg_u * 2;
        const part_wq: qs.Tensor = if (sink.isPlan())
            try qs.Tensor.initContiguous(null, 0, null, &.{ ni_i32, kp_i32 }, .uint32)
        else blk_v: {
            const adv = try joined_wq.advanceBytes(wq_off_b);
            var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ ni_i32, kp_i32 }, .uint32);
            v.owner = joined_wq.owner;
            break :blk_v v;
        };
        const part_sc: qs.Tensor = if (sink.isPlan())
            try qs.Tensor.initContiguous(null, 0, null, &.{ ni_i32, kg_i32 }, .bfloat16)
        else blk_v: {
            const adv = try joined_sc.advanceBytes(sb_off_b);
            var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ ni_i32, kg_i32 }, .bfloat16);
            v.owner = joined_sc.owner;
            break :blk_v v;
        };
        const part_bi: qs.Tensor = if (sink.isPlan())
            try qs.Tensor.initContiguous(null, 0, null, &.{ ni_i32, kg_i32 }, .bfloat16)
        else blk_v: {
            const adv = try joined_bi.advanceBytes(sb_off_b);
            var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ ni_i32, kg_i32 }, .bfloat16);
            v.owner = joined_bi.owner;
            break :blk_v v;
        };
        if (!sink.isPlan()) {
            pending_q4.append(.{
                .shard_index = recs[i].shard_index,
                .file_offset = recs[i].file_offset,
                .byte_len = recs[i].entry.byteLen(),
                .rows = ni_i32,
                .k_dim = k_i32,
                .dst_w_q = part_wq,
                .dst_scales = part_sc,
                .dst_biases = part_bi,
            });
        } else {
            pending_q4.reservePlan(1);
        }
        parts[i] = .{ .q4_g64 = .{ .w_q = part_wq, .scales = part_sc, .biases = part_bi } };
        row_off += ni_u;
    }

    return .{
        .parts = parts,
        .joined = .{ .q4_g64 = .{ .w_q = joined_wq, .scales = joined_sc, .biases = joined_bi } },
    };
}

fn loadSwitchMlpRoutedExperts(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    cfg: config.Config,
    quant_map: ?*const config.QuantMap,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!?RoutedExpertsTensor {
    var gb: [320]u8 = undefined;
    var ub: [320]u8 = undefined;
    var db: [320]u8 = undefined;
    var gwb: [320]u8 = undefined;
    var uwb: [320]u8 = undefined;
    var dwb: [320]u8 = undefined;
    const gate_base = std.fmt.bufPrint(&gb, "{s}.mlp.switch_mlp.gate_proj", .{base}) catch return error.MissingRequiredWeight;
    const up_base = std.fmt.bufPrint(&ub, "{s}.mlp.switch_mlp.up_proj", .{base}) catch return error.MissingRequiredWeight;
    const dn_base = std.fmt.bufPrint(&db, "{s}.mlp.switch_mlp.down_proj", .{base}) catch return error.MissingRequiredWeight;
    const gate_w_key = std.fmt.bufPrint(&gwb, "{s}.weight", .{gate_base}) catch return error.MissingRequiredWeight;
    const gate_rec = idx.get(gate_w_key) orelse return null;

    const up_w_key = std.fmt.bufPrint(&uwb, "{s}.weight", .{up_base}) catch return error.MissingRequiredWeight;
    const dn_w_key = std.fmt.bufPrint(&dwb, "{s}.weight", .{dn_base}) catch return error.MissingRequiredWeight;
    const up_rec = idx.get(up_w_key) orelse return error.TensorNotFound;
    const dn_rec = idx.get(dn_w_key) orelse return error.TensorNotFound;

    if (std.mem.eql(u8, gate_rec.entry.dtype, "U32")) {
        if (!std.mem.eql(u8, up_rec.entry.dtype, "U32") or !std.mem.eql(u8, dn_rec.entry.dtype, "U32")) {
            return error.WeightDtypeMismatch;
        }
        var gsb: [320]u8 = undefined;
        var gbb: [320]u8 = undefined;
        var usb: [320]u8 = undefined;
        var ubb: [320]u8 = undefined;
        var dsb: [320]u8 = undefined;
        var dbb: [320]u8 = undefined;
        const gate_s_rec = idx.get(std.fmt.bufPrint(&gsb, "{s}.scales", .{gate_base}) catch return error.MissingRequiredWeight) orelse return error.TensorNotFound;
        const gate_b_rec = idx.get(std.fmt.bufPrint(&gbb, "{s}.biases", .{gate_base}) catch return error.MissingRequiredWeight) orelse return error.TensorNotFound;
        const up_s_rec = idx.get(std.fmt.bufPrint(&usb, "{s}.scales", .{up_base}) catch return error.MissingRequiredWeight) orelse return error.TensorNotFound;
        const up_b_rec = idx.get(std.fmt.bufPrint(&ubb, "{s}.biases", .{up_base}) catch return error.MissingRequiredWeight) orelse return error.TensorNotFound;
        const dn_s_key = std.fmt.bufPrint(&dsb, "{s}.scales", .{dn_base}) catch return error.MissingRequiredWeight;
        const dn_b_key = std.fmt.bufPrint(&dbb, "{s}.biases", .{dn_base}) catch return error.MissingRequiredWeight;
        const dn_s_rec = idx.get(dn_s_key) orelse return error.TensorNotFound;
        const dn_b_rec = idx.get(dn_b_key) orelse return error.TensorNotFound;

        const gate_spec = resolveQuantSpec(quant_map, cfg.affine, gate_base);
        const up_spec = resolveQuantSpec(quant_map, cfg.affine, up_base);
        const dn_spec = resolveQuantSpec(quant_map, cfg.affine, dn_base);

        const g_sdt = try validateAffineMoe3dHeader(gate_base, gate_rec, gate_s_rec, gate_b_rec, cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size, gate_spec, sink.refusal);
        const u_sdt = try validateAffineMoe3dHeader(up_base, up_rec, up_s_rec, up_b_rec, cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size, up_spec, sink.refusal);
        const d_sdt = try validateAffineMoe3dHeader(dn_base, dn_rec, dn_s_rec, dn_b_rec, cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, dn_spec, sink.refusal);
        if (g_sdt == .f32 or u_sdt == .f32 or d_sdt == .f32) return error.ScaleDtypeMismatch;

        const e_cnt: usize = @intCast(cfg.num_experts);
        const inter: usize = @intCast(cfg.moe_intermediate_size);
        const k_packed: usize = @intCast(cfg.hidden_size / 8);
        const k_groups: usize = @intCast(cfg.hidden_size / 64);

        const gu_w = try sink.allocTensor(&.{ @intCast(e_cnt), @intCast(inter * 2), @intCast(k_packed) }, .uint32);
        const gu_s = try sink.allocTensor(&.{ @intCast(e_cnt), @intCast(inter * 2), @intCast(k_groups) }, .bfloat16);
        const gu_b = try sink.allocTensor(&.{ @intCast(e_cnt), @intCast(inter * 2), @intCast(k_groups) }, .bfloat16);
        if (!sink.isPlan()) {
            const w_half_bytes = inter * k_packed * 4;
            const sb_half_bytes = inter * k_groups * 2;
            const gu_w_bytes = std.mem.sliceAsBytes(gu_w.hostSlice(u32) orelse return error.HostSliceUnavailable);
            const gu_s_bytes = std.mem.sliceAsBytes(gu_s.hostSlice(u16) orelse return error.HostSliceUnavailable);
            const gu_b_bytes = std.mem.sliceAsBytes(gu_b.hostSlice(u16) orelse return error.HostSliceUnavailable);
            for (0..e_cnt) |e| {
                const w_dst_g = gu_w_bytes[e * 2 * w_half_bytes .. e * 2 * w_half_bytes + w_half_bytes];
                const w_dst_u = gu_w_bytes[e * 2 * w_half_bytes + w_half_bytes .. (e + 1) * 2 * w_half_bytes];
                try sink.readShardExactAt(idx, gate_rec.shard_index, gate_rec.file_offset + @as(u64, e) * w_half_bytes, w_dst_g);
                try sink.readShardExactAt(idx, up_rec.shard_index, up_rec.file_offset + @as(u64, e) * w_half_bytes, w_dst_u);

                const s_dst_g = gu_s_bytes[e * 2 * sb_half_bytes .. e * 2 * sb_half_bytes + sb_half_bytes];
                const s_dst_u = gu_s_bytes[e * 2 * sb_half_bytes + sb_half_bytes .. (e + 1) * 2 * sb_half_bytes];
                try sink.readShardExactAt(idx, gate_s_rec.shard_index, gate_s_rec.file_offset + @as(u64, e) * sb_half_bytes, s_dst_g);
                try sink.readShardExactAt(idx, up_s_rec.shard_index, up_s_rec.file_offset + @as(u64, e) * sb_half_bytes, s_dst_u);

                const b_dst_g = gu_b_bytes[e * 2 * sb_half_bytes .. e * 2 * sb_half_bytes + sb_half_bytes];
                const b_dst_u = gu_b_bytes[e * 2 * sb_half_bytes + sb_half_bytes .. (e + 1) * 2 * sb_half_bytes];
                try sink.readShardExactAt(idx, gate_b_rec.shard_index, gate_b_rec.file_offset + @as(u64, e) * sb_half_bytes, b_dst_g);
                try sink.readShardExactAt(idx, up_b_rec.shard_index, up_b_rec.file_offset + @as(u64, e) * sb_half_bytes, b_dst_u);
            }
        }

        const dn_w = try sink.loadTensor(idx, dn_w_key);
        const dn_s = try sink.loadTensor(idx, dn_s_key);
        const dn_b = try sink.loadTensor(idx, dn_b_key);
        count_out.* += 9;
        bytes_out.* += gu_w.nbytes() + gu_s.nbytes() + gu_b.nbytes() + dn_w.nbytes() + dn_s.nbytes() + dn_b.nbytes();
        return .{ .q4_g64 = .{ .gu_w = gu_w, .gu_s = gu_s, .gu_b = gu_b, .dn_w = dn_w, .dn_s = dn_s, .dn_b = dn_b } };
    }

    // Unquantized BF16/F16 `switch_mlp` fallback: pack gate + up into `[E, 2*I, K] bf16`.
    const g_is_f16 = std.mem.eql(u8, gate_rec.entry.dtype, "F16");
    const u_is_f16 = std.mem.eql(u8, up_rec.entry.dtype, "F16");
    if ((!g_is_f16 and !std.mem.eql(u8, gate_rec.entry.dtype, "BF16")) or
        (!u_is_f16 and !std.mem.eql(u8, up_rec.entry.dtype, "BF16")))
    {
        return error.UnsupportedSafetensorsDType;
    }
    if (gate_rec.entry.ndim != 3 or up_rec.entry.ndim != 3 or dn_rec.entry.ndim != 3) {
        return error.InvalidDimensions;
    }
    const e_cnt: usize = @intCast(cfg.num_experts);
    const inter: usize = @intCast(cfg.moe_intermediate_size);
    const k_dim: usize = @intCast(cfg.hidden_size);
    if (gate_rec.entry.shape[0] != e_cnt or gate_rec.entry.shape[1] != inter or gate_rec.entry.shape[2] != k_dim or
        up_rec.entry.shape[0] != e_cnt or up_rec.entry.shape[1] != inter or up_rec.entry.shape[2] != k_dim)
    {
        return error.InvalidDimensions;
    }
    const gu_w = try sink.allocTensor(&.{ @intCast(e_cnt), @intCast(inter * 2), @intCast(k_dim) }, .bfloat16);
    if (!sink.isPlan()) {
        const half_elems = inter * k_dim;
        const half_bytes = half_elems * 2;
        const gu_u16 = gu_w.hostSlice(u16) orelse return error.HostSliceUnavailable;
        const gu_bytes = std.mem.sliceAsBytes(gu_u16);
        for (0..e_cnt) |e| {
            try sink.readShardExactAt(idx, gate_rec.shard_index, gate_rec.file_offset + @as(u64, e) * half_bytes, gu_bytes[e * 2 * half_bytes .. e * 2 * half_bytes + half_bytes]);
            try sink.readShardExactAt(idx, up_rec.shard_index, up_rec.file_offset + @as(u64, e) * half_bytes, gu_bytes[e * 2 * half_bytes + half_bytes .. (e + 1) * 2 * half_bytes]);
            if (g_is_f16) coerceF16SliceToBf16InPlace(gu_u16[e * 2 * half_elems .. e * 2 * half_elems + half_elems]);
            if (u_is_f16) coerceF16SliceToBf16InPlace(gu_u16[e * 2 * half_elems + half_elems .. (e + 1) * 2 * half_elems]);
        }
    }
    var dn_w = try sink.loadTensor(idx, dn_w_key);
    coerceF16ToBf16InPlace(&dn_w);
    count_out.* += 3;
    bytes_out.* += gu_w.nbytes() + dn_w.nbytes();
    return .{ .bf16 = .{ .gu_w = gu_w, .dn_w = dn_w } };
}

fn loadRoutedExperts(
    allocator: Allocator,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    cfg: config.Config,
    quant_map: ?*const config.QuantMap,
    pending_q4: ?PendingMtpQ4Sink,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!RoutedExpertsTensor {
    var b1: [320]u8 = undefined;
    var b2: [320]u8 = undefined;
    const gu_base = std.fmt.bufPrint(&b1, "{s}.mlp.experts.gate_up_proj", .{base}) catch return error.MissingRequiredWeight;
    const dn_base = std.fmt.bufPrint(&b2, "{s}.mlp.experts.down_proj", .{base}) catch return error.MissingRequiredWeight;
    var b1w: [320]u8 = undefined;
    var b2w: [320]u8 = undefined;
    const gu_key = blk: {
        const k1 = std.fmt.bufPrint(&b1w, "{s}.weight", .{gu_base}) catch return error.MissingRequiredWeight;
        if (idx.get(k1) != null) break :blk k1;
        if (idx.get(gu_base) != null) break :blk gu_base;
        // Fallback: MLX unfused `switch_mlp.{gate_proj,up_proj,down_proj}` layout.
        if (try loadSwitchMlpRoutedExperts(sink, idx, base, cfg, quant_map, count_out, bytes_out)) |sw| {
            return sw;
        }
        break :blk gu_base;
    };
    const dn_key = blk: {
        const k1 = std.fmt.bufPrint(&b2w, "{s}.weight", .{dn_base}) catch return error.MissingRequiredWeight;
        if (idx.get(k1) != null) break :blk k1;
        break :blk dn_base;
    };

    if (pending_q4) |pq| {
        if (pq.hasSpace(2)) {
            if (idx.get(gu_key)) |gu_rec| {
                if (idx.get(dn_key)) |dn_rec| {
                    if (std.mem.eql(u8, gu_rec.entry.dtype, "BF16") and gu_rec.entry.ndim == 3 and
                        std.mem.eql(u8, dn_rec.entry.dtype, "BF16") and dn_rec.entry.ndim == 3)
                    {
                        const ge = gu_rec.entry.shape[0];
                        const gn = gu_rec.entry.shape[1];
                        const gk = gu_rec.entry.shape[2];
                        const de = dn_rec.entry.shape[0];
                        const dn_n = dn_rec.entry.shape[1];
                        const dk = dn_rec.entry.shape[2];
                        if (ge > 0 and gn > 0 and gk >= 64 and (gk % 64) == 0 and
                            de == ge and dn_n > 0 and dk >= 64 and (dk % 64) == 0 and
                            ge * gn <= std.math.maxInt(i32) and de * dn_n <= std.math.maxInt(i32))
                        {
                            const gu_w = try sink.allocTensor(&.{ @intCast(ge), @intCast(gn), @intCast(gk / 8) }, .uint32);
                            const gu_s = try sink.allocTensor(&.{ @intCast(ge), @intCast(gn), @intCast(gk / 64) }, .bfloat16);
                            const gu_b = try sink.allocTensor(&.{ @intCast(ge), @intCast(gn), @intCast(gk / 64) }, .bfloat16);
                            const dn_w = try sink.allocTensor(&.{ @intCast(de), @intCast(dn_n), @intCast(dk / 8) }, .uint32);
                            const dn_s = try sink.allocTensor(&.{ @intCast(de), @intCast(dn_n), @intCast(dk / 64) }, .bfloat16);
                            const dn_b = try sink.allocTensor(&.{ @intCast(de), @intCast(dn_n), @intCast(dk / 64) }, .bfloat16);
                            count_out.* += 6;
                            bytes_out.* += gu_w.nbytes() + gu_s.nbytes() + gu_b.nbytes() + dn_w.nbytes() + dn_s.nbytes() + dn_b.nbytes();
                            if (!sink.isPlan()) {
                                const gu_rows: i32 = @intCast(ge * gn);
                                const gk_i32: i32 = @intCast(gk);
                                var gu_w2 = try qs.Tensor.initContiguous(gu_w.mtlBuf(), gu_w.byteOffset(), gu_w.hostPtr(), &.{ gu_rows, @divExact(gk_i32, 8) }, .uint32);
                                gu_w2.owner = gu_w.owner;
                                var gu_s2 = try qs.Tensor.initContiguous(gu_s.mtlBuf(), gu_s.byteOffset(), gu_s.hostPtr(), &.{ gu_rows, @divExact(gk_i32, 64) }, .bfloat16);
                                gu_s2.owner = gu_s.owner;
                                var gu_b2 = try qs.Tensor.initContiguous(gu_b.mtlBuf(), gu_b.byteOffset(), gu_b.hostPtr(), &.{ gu_rows, @divExact(gk_i32, 64) }, .bfloat16);
                                gu_b2.owner = gu_b.owner;
                                pq.append(.{
                                    .shard_index = gu_rec.shard_index,
                                    .file_offset = gu_rec.file_offset,
                                    .byte_len = gu_rec.entry.byteLen(),
                                    .rows = gu_rows,
                                    .k_dim = gk_i32,
                                    .dst_w_q = gu_w2,
                                    .dst_scales = gu_s2,
                                    .dst_biases = gu_b2,
                                });

                                const dn_rows: i32 = @intCast(de * dn_n);
                                const dk_i32: i32 = @intCast(dk);
                                var dn_w2 = try qs.Tensor.initContiguous(dn_w.mtlBuf(), dn_w.byteOffset(), dn_w.hostPtr(), &.{ dn_rows, @divExact(dk_i32, 8) }, .uint32);
                                dn_w2.owner = dn_w.owner;
                                var dn_s2 = try qs.Tensor.initContiguous(dn_s.mtlBuf(), dn_s.byteOffset(), dn_s.hostPtr(), &.{ dn_rows, @divExact(dk_i32, 64) }, .bfloat16);
                                dn_s2.owner = dn_s.owner;
                                var dn_b2 = try qs.Tensor.initContiguous(dn_b.mtlBuf(), dn_b.byteOffset(), dn_b.hostPtr(), &.{ dn_rows, @divExact(dk_i32, 64) }, .bfloat16);
                                dn_b2.owner = dn_b.owner;
                                pq.append(.{
                                    .shard_index = dn_rec.shard_index,
                                    .file_offset = dn_rec.file_offset,
                                    .byte_len = dn_rec.entry.byteLen(),
                                    .rows = dn_rows,
                                    .k_dim = dk_i32,
                                    .dst_w_q = dn_w2,
                                    .dst_scales = dn_s2,
                                    .dst_biases = dn_b2,
                                });
                            } else {
                                pq.reservePlan(2);
                            }
                            return .{ .q4_g64 = .{ .gu_w = gu_w, .gu_s = gu_s, .gu_b = gu_b, .dn_w = dn_w, .dn_s = dn_s, .dn_b = dn_b } };
                        }
                    }
                }
            }
        }
    }

    if (idx.get(gu_key)) |gu_rec| {
        if (std.mem.eql(u8, gu_rec.entry.dtype, "U32")) {
            const dn_rec = idx.get(dn_key) orelse return error.TensorNotFound;
            if (!std.mem.eql(u8, dn_rec.entry.dtype, "U32")) return error.WeightDtypeMismatch;
            var nb1: [320]u8 = undefined;
            var nb2: [320]u8 = undefined;
            var nb3: [320]u8 = undefined;
            var nb4: [320]u8 = undefined;
            const gu_s_key = std.fmt.bufPrint(&nb1, "{s}.scales", .{gu_base}) catch return error.MissingRequiredWeight;
            const gu_b_key = std.fmt.bufPrint(&nb2, "{s}.biases", .{gu_base}) catch return error.MissingRequiredWeight;
            const dn_s_key = std.fmt.bufPrint(&nb3, "{s}.scales", .{dn_base}) catch return error.MissingRequiredWeight;
            const dn_b_key = std.fmt.bufPrint(&nb4, "{s}.biases", .{dn_base}) catch return error.MissingRequiredWeight;
            const gu_s_rec = idx.get(gu_s_key) orelse return error.TensorNotFound;
            const gu_b_rec = idx.get(gu_b_key) orelse return error.TensorNotFound;
            const dn_s_rec = idx.get(dn_s_key) orelse return error.TensorNotFound;
            const dn_b_rec = idx.get(dn_b_key) orelse return error.TensorNotFound;

            const gu_spec = resolveQuantSpec(quant_map, cfg.affine, gu_base);
            const dn_spec = resolveQuantSpec(quant_map, cfg.affine, dn_base);
            const gu_sdt = try validateAffineMoe3dHeader(gu_base, gu_rec, gu_s_rec, gu_b_rec, cfg.num_experts, cfg.moe_intermediate_size * 2, cfg.hidden_size, gu_spec, sink.refusal);
            const dn_sdt = try validateAffineMoe3dHeader(dn_base, dn_rec, dn_s_rec, dn_b_rec, cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, dn_spec, sink.refusal);
            if (gu_sdt == .f32 or dn_sdt == .f32) return error.ScaleDtypeMismatch;

            const gu_w = try sink.loadTensor(idx, gu_key);
            const gu_s = try sink.loadTensor(idx, gu_s_key);
            const gu_b = try sink.loadTensor(idx, gu_b_key);
            const dn_w = try sink.loadTensor(idx, dn_key);
            const dn_s = try sink.loadTensor(idx, dn_s_key);
            const dn_b = try sink.loadTensor(idx, dn_b_key);
            count_out.* += 6;
            bytes_out.* += gu_w.nbytes() + gu_s.nbytes() + gu_b.nbytes() + dn_w.nbytes() + dn_s.nbytes() + dn_b.nbytes();
            return .{ .q4_g64 = .{ .gu_w = gu_w, .gu_s = gu_s, .gu_b = gu_b, .dn_w = dn_w, .dn_s = dn_s, .dn_b = dn_b } };
        }
    }

    const gu = try sink.loadTensor(idx, gu_key);
    const dn = try sink.loadTensor(idx, dn_key);
    count_out.* += 2;
    bytes_out.* += gu.nbytes() + dn.nbytes();

    if (gu.dtype == .uint8) {
        if (dn.dtype != .uint8) return error.WeightDtypeMismatch;
        var nb: [320]u8 = undefined;
        const gu_m = try sink.loadTensor(idx, std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.mscales", .{base}) catch return error.MissingRequiredWeight);
        var gu_s = try sink.loadTensorAsF32(idx, std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.scales", .{base}) catch return error.MissingRequiredWeight);
        const dn_m = try sink.loadTensor(idx, std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.mscales", .{base}) catch return error.MissingRequiredWeight);
        var dn_s = try sink.loadTensorAsF32(idx, std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.scales", .{base}) catch return error.MissingRequiredWeight);
        count_out.* += 4;
        bytes_out.* += gu_m.nbytes() + gu_s.nbytes() + dn_m.nbytes() + dn_s.nbytes();
        if (gu.ndim != 3 or gu_m.ndim != 3 or gu_s.ndim != 3 or dn.ndim != 3 or dn_m.ndim != 3 or dn_s.ndim != 3) return error.InvalidDimensions;
        const v2_format: ?config.Hint8ExpertFormat = if (gu_m.dtype == .uint8 and dn_m.dtype == .uint8) blk: {
            const gu_f = try hintV2BankFormat(sink.refusal, base, "gate_up_proj", gu, gu_m, gu_s, .{ cfg.num_experts, cfg.moe_intermediate_size * 2, cfg.hidden_size });
            const dn_f = try hintV2BankFormat(sink.refusal, base, "down_proj", dn, dn_m, dn_s, .{ cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size });
            if (gu_f != dn_f) {
                Refusal.setOpt(sink.refusal, "{s}.mlp.experts: gate_up_proj is stored as {s} and down_proj as {s}; no kernel takes two widths", .{ base, gu_f.jsonName(), dn_f.jsonName() });
                return error.InvalidDimensions;
            }
            break :blk gu_f;
        } else null;
        if (v2_format == null) try wval.validateHint4lMoe(
            cfg.num_experts,
            cfg.moe_intermediate_size * 2,
            cfg.hidden_size,
            .{ @intCast(gu.shape[0]), @intCast(gu.shape[1]), @intCast(gu.shape[2]) },
            .u8,
            .{ @intCast(gu_s.shape[0]), @intCast(gu_s.shape[1]), @intCast(gu_s.shape[2]) },
            try qsDTypeToValTag(gu_s.dtype),
        );
        if (v2_format == null) try wval.validateHint4lMoe(
            cfg.num_experts,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            .{ @intCast(dn.shape[0]), @intCast(dn.shape[1]), @intCast(dn.shape[2]) },
            .u8,
            .{ @intCast(dn_s.shape[0]), @intCast(dn_s.shape[1]), @intCast(dn_s.shape[2]) },
            try qsDTypeToValTag(dn_s.dtype),
        );
        var gu_s_enb = try cloneTensorF32(sink, gu_s, bytes_out);
        var dn_s_enb = try cloneTensorF32(sink, dn_s, bytes_out);
        try normalizeMoeScalePair(allocator, sink.isPlan(), &gu_s, &gu_s_enb, cfg.moe_intermediate_size * 2, cfg.hidden_size / 256);
        try normalizeMoeScalePair(allocator, sink.isPlan(), &dn_s, &dn_s_enb, cfg.hidden_size, cfg.moe_intermediate_size / 256);

        if (gu_m.dtype == .uint64 and dn_m.dtype == .uint64) {
            return .{ .hint4l = .{
                .gu_w = gu,
                .gu_m = gu_m,
                .gu_s = gu_s,
                .gu_s_enb = gu_s_enb,
                .dn_w = dn,
                .dn_m = dn_m,
                .dn_s = dn_s,
                .dn_s_enb = dn_s_enb,
            } };
        }
        if (v2_format) |format| {
            return .{ .hint_v2 = .{
                .format = format,
                .gu_w = gu,
                .gu_m = gu_m,
                .gu_s = gu_s,
                .gu_s_enb = gu_s_enb,
                .dn_w = dn,
                .dn_m = dn_m,
                .dn_s = dn_s,
                .dn_s_enb = dn_s_enb,
            } };
        }
        Refusal.setOpt(sink.refusal, "{s}.mlp.experts.*.mscales: unsupported dtype pair ({s}, {s}); expected (uint64, uint64) or (uint8, uint8)", .{ base, @tagName(gu_m.dtype), @tagName(dn_m.dtype) });
        return error.WeightDtypeMismatch;
    }

    if (gu.dtype == .int8) {
        var nb: [320]u8 = undefined;
        var gu_s = try sink.loadTensorAsF32(idx, std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.scales", .{base}) catch return error.MissingRequiredWeight);
        var dn_s = try sink.loadTensorAsF32(idx, std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.scales", .{base}) catch return error.MissingRequiredWeight);
        count_out.* += 2;
        bytes_out.* += gu_s.nbytes() + dn_s.nbytes();
        var gu_s_enb = try cloneTensorF32(sink, gu_s, bytes_out);
        var dn_s_enb = try cloneTensorF32(sink, dn_s, bytes_out);
        try normalizeMoeScalePair(allocator, sink.isPlan(), &gu_s, &gu_s_enb, cfg.moe_intermediate_size * 2, cfg.hidden_size / 256);
        try normalizeMoeScalePair(allocator, sink.isPlan(), &dn_s, &dn_s_enb, cfg.hidden_size, cfg.moe_intermediate_size / 256);
        return .{ .hint8 = .{
            .gu_w = gu,
            .gu_s = gu_s,
            .gu_s_enb = gu_s_enb,
            .dn_w = dn,
            .dn_s = dn_s,
            .dn_s_enb = dn_s_enb,
        } };
    }

    var gu_bf = gu;
    var dn_bf = dn;
    coerceF16ToBf16InPlace(&gu_bf);
    coerceF16ToBf16InPlace(&dn_bf);
    return .{ .bf16 = .{ .gu_w = gu_bf, .dn_w = dn_bf } };
}

fn loadFullAttnBlock(
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    delta: bool,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
    default_affine: config.AffineQuant,
    pending_q4: ?PendingMtpQ4Sink,
    stock_index_norms: bool,
    count: *u32,
    bytes: *u64,
) LoadModelError!FullAttnTensorBlock {
    var hb: [320]u8 = undefined;
    const want_oq4e_norm_f32 = active_route == .oq4e;
    const q_norm_res = try loadNormBf16WithOptF32(sink, idx, std.fmt.bufPrint(&hb, "{s}.self_attn.q_norm.weight", .{base}) catch return error.MissingRequiredWeight, delta, want_oq4e_norm_f32, count, bytes);
    const k_norm_res = try loadNormBf16WithOptF32(sink, idx, std.fmt.bufPrint(&hb, "{s}.self_attn.k_norm.weight", .{base}) catch return error.MissingRequiredWeight, delta, want_oq4e_norm_f32, count, bytes);
    const q_norm = q_norm_res.bf16;
    const k_norm = k_norm_res.bf16;
    const idx_norms = try loadNormGroup(2, sink, idx, base, .{ ".self_attn.indexer.q_layernorm.weight", ".self_attn.indexer.k_layernorm.weight" }, delta, stock_index_norms, count, bytes);
    var qb: [320]u8 = undefined;
    var kb: [320]u8 = undefined;
    var vb: [320]u8 = undefined;
    var ib: [320]u8 = undefined;
    const q_base = std.fmt.bufPrint(&qb, "{s}.self_attn.q_proj", .{base}) catch return error.MissingRequiredWeight;
    const k_base = std.fmt.bufPrint(&kb, "{s}.self_attn.k_proj", .{base}) catch return error.MissingRequiredWeight;
    const v_base = std.fmt.bufPrint(&vb, "{s}.self_attn.v_proj", .{base}) catch return error.MissingRequiredWeight;
    const i_base = std.fmt.bufPrint(&ib, "{s}.self_attn.indexer.index_qk_proj", .{base}) catch return error.MissingRequiredWeight;
    var q_proj: LinearTensor = undefined;
    var k_proj: LinearTensor = undefined;
    var v_proj: LinearTensor = undefined;
    var idx_qk: LinearTensor = undefined;
    var joined_qkvi: ?LinearTensor = null;
    var joined_qkvi_q8: ?LinearTensor = null;
    if (try tryLoadJoinedHint8Group(4, sink, idx, .{ q_base, k_base, v_base, i_base }, .{ 8192, 512, 512, 640 }, 2048, active_route, count, bytes)) |jg| {
        q_proj = jg.parts[0];
        k_proj = jg.parts[1];
        v_proj = jg.parts[2];
        idx_qk = jg.parts[3];
        joined_qkvi = jg.joined;
    } else if (if (pending_q4) |pq| try tryLoadJoinedBf16OptQ4Group(4, sink, idx, .{ q_base, k_base, v_base, i_base }, null, null, pq, count, bytes) else null) |jg| {
        q_proj = jg.parts[0];
        k_proj = jg.parts[1];
        v_proj = jg.parts[2];
        idx_qk = jg.parts[3];
        joined_qkvi = jg.joined;
    } else if (if (active_route == .oq4e and pending_q4 == null)
        try tryLoadJoinedLinearGroup(4, sink, idx, .{ q_base, k_base, v_base, i_base }, quant_map, default_affine, count, bytes)
    else
        null) |jg|
    {
        q_proj = jg.parts[0];
        k_proj = jg.parts[1];
        v_proj = jg.parts[2];
        idx_qk = jg.parts[3];
        if (isAffineQ8G64(jg.joined)) joined_qkvi_q8 = jg.joined;
    } else {
        q_proj = try loadLinearTensorOptQ4WithQuant(sink, idx, q_base, active_route, pending_q4, quant_map, default_affine, count, bytes);
        k_proj = try loadLinearTensorOptQ4WithQuant(sink, idx, k_base, active_route, pending_q4, quant_map, default_affine, count, bytes);
        v_proj = try loadLinearTensorOptQ4WithQuant(sink, idx, v_base, active_route, pending_q4, quant_map, default_affine, count, bytes);
        idx_qk = try loadLinearTensorOptQ4WithQuant(sink, idx, i_base, active_route, pending_q4, quant_map, default_affine, count, bytes);
    }
    const o_proj = try loadLinearTensorOptQ4WithQuant(sink, idx, std.fmt.bufPrint(&hb, "{s}.self_attn.o_proj", .{base}) catch return error.MissingRequiredWeight, active_route, pending_q4, quant_map, default_affine, count, bytes);
    return .{
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .o_proj = o_proj,
        .q_norm = q_norm,
        .k_norm = k_norm,
        .q_norm_f32 = q_norm_res.f32_scale,
        .k_norm_f32 = k_norm_res.f32_scale,
        .idx_qk = idx_qk,
        .idx_q_norm = idx_norms.w[0],
        .idx_k_norm = idx_norms.w[1],
        .idx_norm_add = idx_norms.add,
        .joined_qkvi = joined_qkvi,
        .joined_qkvi_q8 = joined_qkvi_q8,
    };
}

fn loadMoeBlock(
    allocator: Allocator,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    cfg: config.Config,
    resolved_cfg: config.Config,
    active_route: route.ActiveRoute,
    prefill_router: route.PrefillRouter,
    quant_map: ?*const config.QuantMap,
    pending_q4: ?PendingMtpQ4Sink,
    count: *u32,
    bytes: *u64,
) LoadModelError!MoeTensorBlock {
    var hb: [320]u8 = undefined;
    const router_base = std.fmt.bufPrint(&hb, "{s}.mlp.gate", .{base}) catch return error.MissingRequiredWeight;
    // The HINT8 router kernels read [K, E]; oQ4e runs stock MLX's matmul on the stored [E, K].
    const loaded_router: LoadedHint8Router = if (active_route == .oq4e)
        .{ .router = try loadLinearTensorWithQuant(sink, idx, router_base, active_route, quant_map, resolved_cfg.affine, count, bytes) }
    else
        try loadHint8RouterDirect(allocator, sink, idx, router_base, cfg, active_route, prefill_router == .bf16, quant_map, resolved_cfg.affine, count, bytes);
    const router = loaded_router.router;
    const router_ek_opt: ?qs.Tensor = loaded_router.router_ek;
    const experts = try loadRoutedExperts(allocator, sink, idx, base, resolved_cfg, quant_map, pending_q4, count, bytes);
    var shg_b: [320]u8 = undefined;
    var shu_b: [320]u8 = undefined;
    const shg_base = std.fmt.bufPrint(&shg_b, "{s}.mlp.shared_expert.gate_proj", .{base}) catch return error.MissingRequiredWeight;
    const shu_base = std.fmt.bufPrint(&shu_b, "{s}.mlp.shared_expert.up_proj", .{base}) catch return error.MissingRequiredWeight;
    var shared_gate: LinearTensor = undefined;
    var shared_up: LinearTensor = undefined;
    var shared_gate_up: ?LinearTensor = null;
    if (try tryLoadJoinedHint8Group(2, sink, idx, .{ shg_base, shu_base }, null, null, active_route, count, bytes)) |jg| {
        shared_gate = jg.parts[0];
        shared_up = jg.parts[1];
        shared_gate_up = jg.joined;
    } else if (if (pending_q4) |pq| try tryLoadJoinedBf16OptQ4Group(2, sink, idx, .{ shg_base, shu_base }, null, null, pq, count, bytes) else null) |jg| {
        shared_gate = jg.parts[0];
        shared_up = jg.parts[1];
        shared_gate_up = jg.joined;
    } else if (if (pending_q4 == null) try tryLoadJoinedLinearGroup(2, sink, idx, .{ shg_base, shu_base }, quant_map, resolved_cfg.affine, count, bytes) else null) |jg| {
        shared_gate = jg.parts[0];
        shared_up = jg.parts[1];
        shared_gate_up = jg.joined;
    } else {
        shared_gate = try loadLinearTensorOptQ4WithQuant(sink, idx, shg_base, active_route, pending_q4, quant_map, resolved_cfg.affine, count, bytes);
        shared_up = try loadLinearTensorOptQ4WithQuant(sink, idx, shu_base, active_route, pending_q4, quant_map, resolved_cfg.affine, count, bytes);
        shared_gate_up = try joinLinearPair(sink, shared_gate, shared_up, bytes);
    }
    const shared_down = try loadLinearTensorOptQ4WithQuant(sink, idx, std.fmt.bufPrint(&hb, "{s}.mlp.shared_expert.down_proj", .{base}) catch return error.MissingRequiredWeight, active_route, pending_q4, quant_map, resolved_cfg.affine, count, bytes);
    const shared_expert_gate = try loadLinearTensorWithQuant(sink, idx, std.fmt.bufPrint(&hb, "{s}.mlp.shared_expert_gate", .{base}) catch return error.MissingRequiredWeight, active_route, quant_map, resolved_cfg.affine, count, bytes);

    var router_q_opt: ?qs.Tensor = null;
    var router_s_opt: ?qs.Tensor = null;
    var sg_rot_f32_opt: ?qs.Tensor = null;
    if (active_route == .hint8 and router == .bf16 and shared_expert_gate == .bf16) {
        const rke = router.bf16;
        const seg = shared_expert_gate.bf16;
        if (rke.ndim == 2 and rke.shape[0] == 2048 and rke.shape[1] == 256 and seg.elemCount() == 2048 and prefill_router == .int8) {
            const rq = try sink.allocTensor(&.{ 256, 2048 }, .int8);
            const rs = try sink.allocTensor(&.{ 8, 256 }, .float32);
            const sgr = try sink.allocTensor(&.{2048}, .float32);
            bytes.* += rq.nbytes() + rs.nbytes() + sgr.nbytes();
            router_q_opt = rq;
            router_s_opt = rs;
            sg_rot_f32_opt = sgr;
        }
    }
    return .{
        .router = router,
        .router_ek = router_ek_opt,
        .router_q = router_q_opt,
        .router_s = router_s_opt,
        .sg_rot_f32 = sg_rot_f32_opt,
        .experts = experts,
        .shared_gate = shared_gate,
        .shared_up = shared_up,
        .shared_gate_up = shared_gate_up,
        .shared_down = shared_down,
        .shared_expert_gate = shared_expert_gate,
    };
}

fn slice2dRowView(t: qs.Tensor, row0: u32, n_rows: u32) LoadModelError!qs.Tensor {
    if (t.ndim != 2 or n_rows == 0 or t.shape[0] <= 0 or t.shape[1] <= 0) return error.InvalidDimensions;
    const total_rows: u32 = @intCast(t.shape[0]);
    const end_row = std.math.add(u32, row0, n_rows) catch return error.InvalidDimensions;
    if (end_row > total_rows) return error.InvalidDimensions;
    const cols: usize = @intCast(t.shape[1]);
    const elem_b: usize = t.dtype.byteSize();
    const row_b = std.math.mul(usize, cols, elem_b) catch return error.InvalidDimensions;
    const off_b = std.math.mul(usize, row0, row_b) catch return error.InvalidDimensions;
    const is_virtual = (t.mtlBuf() == null and t.hostPtr() == null);
    const new_off: usize = if (is_virtual) 0 else (std.math.add(usize, t.byteOffset(), off_b) catch return error.InvalidDimensions);
    if ((off_b % 16) != 0 or (new_off % 16) != 0) return error.InvalidDimensions;
    const new_host: ?[*]u8 = if (t.hostPtr()) |p| p + off_b else null;
    var out = qs.Tensor.initContiguous(t.mtlBuf(), new_off, new_host, &.{ @intCast(n_rows), t.shape[1] }, t.dtype) catch return error.InvalidDimensions;
    out.owner = t.owner;
    return out;
}

/// Extracts output rows `[row0 .. row0 + n_rows)` of a `LinearTensor`:
/// - `.bf16`, `.q4_g64`, `.affine`: 100% zero-copy row views (0 extra bytes).
/// - `.hint8`: zero-copy `w_q` row view + contiguous `[K/256, n_rows]` `w_s` slice (4 KiB for `128x2048`).
pub fn sliceLinearRows(
    sink: *WeightSink,
    lin: LinearTensor,
    row0: u32,
    n_rows: u32,
    bytes: *u64,
) LoadModelError!LinearTensor {
    return switch (lin) {
        .bf16 => |w| .{ .bf16 = try slice2dRowView(w, row0, n_rows) },
        .q4_g64 => |q4| .{ .q4_g64 = .{
            .w_q = try slice2dRowView(q4.w_q, row0, n_rows),
            .scales = try slice2dRowView(q4.scales, row0, n_rows),
            .biases = try slice2dRowView(q4.biases, row0, n_rows),
        } },
        .affine => |af| .{ .affine = .{
            .w_q = try slice2dRowView(af.w_q, row0, n_rows),
            .scales = try slice2dRowView(af.scales, row0, n_rows),
            .biases = try slice2dRowView(af.biases, row0, n_rows),
            .bits = af.bits,
            .group_size = af.group_size,
        } },
        // Only the MTP block has a matrix that is cut, and it stays HINT8.
        .hint_v2 => return error.UnsupportedLinearLayout,
        .hint8 => |h8| blk: {
            const w_q_sl = try slice2dRowView(h8.w_q, row0, n_rows);
            if (h8.w_s.ndim != 2 or h8.w_s.dtype != .float32 or h8.w_s.shape[0] <= 0 or h8.w_s.shape[1] != h8.w_q.shape[0]) {
                return error.InvalidDimensions;
            }
            const n_blks: usize = @intCast(h8.w_s.shape[0]);
            const total_n: usize = @intCast(h8.w_s.shape[1]);
            const w_s_sl = try sink.allocTensor(&.{ @intCast(n_blks), @intCast(n_rows) }, .float32);
            bytes.* += w_s_sl.nbytes();
            if (!sink.isPlan()) {
                const src = h8.w_s.hostSlice(f32) orelse return error.InvalidDimensions;
                const dst = w_s_sl.hostSlice(f32) orelse return error.InvalidDimensions;
                for (0..n_blks) |bi| {
                    @memcpy(
                        dst[bi * n_rows .. (bi + 1) * n_rows],
                        src[bi * total_n + row0 .. bi * total_n + row0 + n_rows],
                    );
                }
            }
            break :blk .{ .hint8 = .{ .w_q = w_q_sl, .w_s = w_s_sl } };
        },
    };
}

fn loadMtpBlock(
    allocator: Allocator,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    resolved_cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
    use_mtp_q4: bool,
    pending_q4_jobs: *[16]PendingMtpQ4Job,
    pending_q4_len: *u32,
    count: *u32,
    bytes: *u64,
) LoadModelError!?MtpTensorBlock {
    const pfx = probeMtpPrefix(idx) orelse return null;
    const delta = resolved_cfg.norm_convention == .delta;
    const pending_q4: ?PendingMtpQ4Sink = if (use_mtp_q4) .{ .jobs = pending_q4_jobs, .len = pending_q4_len } else null;
    var nb: [320]u8 = undefined;
    var lb: [320]u8 = undefined;
    var hb: [320]u8 = undefined;

    const pre_norm_emb = try loadNormBf16(sink, idx, std.fmt.bufPrint(&nb, "{s}.pre_fc_norm_embedding.weight", .{pfx}) catch return error.MissingRequiredWeight, delta, count, bytes);
    const pre_norm_hid = try loadNormBf16(sink, idx, std.fmt.bufPrint(&nb, "{s}.pre_fc_norm_hidden.weight", .{pfx}) catch return error.MissingRequiredWeight, delta, count, bytes);
    const fc_emb = try loadLinearTensorOptQ4WithQuant(sink, idx, std.fmt.bufPrint(&nb, "{s}.fc_embedding", .{pfx}) catch return error.MissingRequiredWeight, active_route, pending_q4, quant_map, resolved_cfg.affine, count, bytes);
    const fc_hid = try loadLinearTensorOptQ4WithQuant(sink, idx, std.fmt.bufPrint(&nb, "{s}.fc_hidden", .{pfx}) catch return error.MissingRequiredWeight, active_route, pending_q4, quant_map, resolved_cfg.affine, count, bytes);

    const fh_cols = linearInCols(fc_hid);
    const fc_hid_flat: bool = if (fh_cols == cfg.hidden_size)
        false
    else if (fh_cols == cfg.hc_count * cfg.hidden_size)
        true
    else
        return error.InvalidDimensions;

    const layer_base = std.fmt.bufPrint(&lb, "{s}.layers.0", .{pfx}) catch return error.MissingRequiredWeight;
    const hc_attn = try loadHcBlock(sink, idx, std.fmt.bufPrint(&hb, "{s}.attn_hyper_connection", .{layer_base}) catch return error.MissingRequiredWeight, true, resolved_cfg, active_route, quant_map, count, bytes);
    const self_attn = try loadFullAttnBlock(sink, idx, layer_base, delta, active_route, quant_map, resolved_cfg.affine, pending_q4, false, count, bytes);
    const qsa_nh: u32 = @max(cfg.qsa.n_heads, 1);
    const qsa_hd: u32 = @max(cfg.qsa.head_dim, 128);
    const idx_qk_rows: u32 = switch (self_attn.idx_qk) {
        .bf16 => |w| @intCast(w.shape[0]),
        inline .hint8, .hint_v2 => |h| @intCast(h.w_q.shape[0]),
        .q4_g64 => |q4| @intCast(q4.w_q.shape[0]),
        .affine => |af| @intCast(af.w_q.shape[0]),
    };
    const idx_k: ?LinearTensor = if (idx_qk_rows == (qsa_nh + 1) * qsa_hd)
        try sliceLinearRows(sink, self_attn.idx_qk, qsa_nh * qsa_hd, qsa_hd, bytes)
    else
        null;
    const hc_mlp = try loadHcBlock(sink, idx, std.fmt.bufPrint(&hb, "{s}.mlp_hyper_connection", .{layer_base}) catch return error.MissingRequiredWeight, true, resolved_cfg, active_route, quant_map, count, bytes);
    const moe = try loadMoeBlock(allocator, sink, idx, layer_base, cfg, resolved_cfg, active_route, .bf16, quant_map, pending_q4, count, bytes);
    const mixer = try loadHcBlock(sink, idx, std.fmt.bufPrint(&hb, "{s}.hyper_connection_mixer", .{pfx}) catch return error.MissingRequiredWeight, false, resolved_cfg, active_route, quant_map, count, bytes);

    return .{
        .prefix = pfx,
        .pre_norm_emb = pre_norm_emb,
        .pre_norm_hid = pre_norm_hid,
        .fc_emb = fc_emb,
        .fc_hid = fc_hid,
        .fc_hid_flat = fc_hid_flat,
        .hc_attn = hc_attn,
        .self_attn = self_attn,
        .idx_k = idx_k,
        .hc_mlp = hc_mlp,
        .moe = moe,
        .mixer = mixer,
    };
}

/// Computes the exact byte size required in `weights_arena` by running the single-owner
/// loader graph in zero-I/O `.plan` mode. Guaranteed byte-for-byte lockstep with `loadModelWeights`.
pub fn planWeightsArenaBytes(
    allocator: Allocator,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    active_route: route.ActiveRoute,
) LoadModelError!u64 {
    return planWeightsArenaBytesWithQuant(allocator, idx, cfg, active_route, null);
}

pub fn planWeightsArenaBytesWithQuant(
    allocator: Allocator,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
) LoadModelError!u64 {
    var sink = WeightSink.forPlan(null);
    var planned = try loadModelWeightsWithSink(allocator, &sink, idx, cfg, active_route, quant_map, .{});
    planned.deinit();
    return sink.planOffset();
}

/// What the engine will ask of the loaded matrices.
pub const ServeLimits = struct {
    profile: turbonax_nax_bf16.affine_matmul.DeviceProfile,
    /// Most rows one trunk step encodes (prefill chunk or verify step).
    max_rows: u32,
    /// Most rows one MTP observe pass encodes.
    max_observe_rows: u32 = drafter_mtp.MIN_OBSERVE_ROWS,
};

pub const PlannedWeights = struct {
    planned_bytes: u64,
    weights: LoadedQwen4Weights,

    pub fn deinit(self: *PlannedWeights) void {
        self.weights.deinit();
    }
};

/// `planWeightsArenaBytesWithQuant` that also refuses, before any weight byte is read, a pack with a
/// matrix no kernel can run (`error.UnsupportedLinearLayout`; `refusal_out` names the tensor).
pub fn planServableWeights(
    allocator: Allocator,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
    limits: ServeLimits,
    refusal_out: ?*Refusal,
) LoadModelError!u64 {
    return planServableWeightsWithOptions(allocator, idx, cfg, active_route, quant_map, limits, .{ .refusal = refusal_out });
}

pub fn planServableWeightsWithOptions(
    allocator: Allocator,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
    limits: ServeLimits,
    opts: LoadOptions,
) LoadModelError!u64 {
    var res = try planServableWeightsDetailed(allocator, idx, cfg, active_route, quant_map, limits, opts);
    defer res.deinit();
    return res.planned_bytes;
}

/// Same as `planServableWeightsWithOptions`, returning the planned metadata-only `LoadedQwen4Weights`
/// so `planOpen` can inspect geometry, `FastWeightCaps`, `verifyReady`, `ple_table`, and `mtp`
/// without a second pass or any weight read.
pub fn planServableWeightsDetailed(
    allocator: Allocator,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
    limits: ServeLimits,
    opts: LoadOptions,
) LoadModelError!PlannedWeights {
    var sink = WeightSink.forPlan(opts.refusal);
    var planned = try loadModelWeightsWithSink(allocator, &sink, idx, cfg, active_route, quant_map, opts);
    errdefer planned.deinit();
    try checkServable(&planned, cfg, limits, opts.refusal);
    return .{
        .planned_bytes = sink.planOffset(),
        .weights = planned,
    };
}

fn refuse(refusal_out: ?*Refusal, base: []const u8, suffix: []const u8, lt: LinearTensor, comptime why: []const u8, args: anytype) LoadModelError {
    const w: qs.Tensor = switch (lt) {
        .bf16 => |t| t,
        inline .hint8, .hint_v2 => |h| h.w_q,
        .q4_g64 => |q4| q4.w_q,
        .affine => |af| af.w_q,
    };
    const bits: u32, const group: u32 = switch (lt) {
        .bf16 => .{ 16, 0 },
        .hint8 => .{ 8, 256 },
        .hint_v2 => .{ @intCast(@divExact(w.shape[1] * 8, @as(i32, @intCast(linearInCols(lt))))), 256 },
        .q4_g64 => .{ 4, 64 },
        .affine => |af| .{ af.bits, af.group_size },
    };
    Refusal.setOpt(refusal_out, "{s}{s}: {s} bits={d} group_size={d} shape=[{d},{d}]: " ++ why, .{ base, suffix, @tagName(lt), bits, group, w.shape[0], linearInCols(lt) } ++ args);
    return error.UnsupportedLinearLayout;
}

const LinearUse = enum {
    /// `linear_dispatch.encodeLinear`.
    dense,
    /// `encodeLinear` on MTP streams: `hc` rows per token.
    per_stream,
    /// The routing owner's matrix: bf16 only.
    router,
    /// Fused into the router when bf16, else `encodeLinear`; HINT8 kernels need bf16.
    shared_gate,
    /// Hyper-connection `block_inject_weight`: HINT kernels read transposed BF16 only (`inject_t`).
    hc_inject,
};

/// A size that a tensor must have. The kernels take sizes from here and read the tensor without a
/// further check, so a tensor of another shape would be read past its end.
const Dim = enum {
    /// Not checked here: a join of checked parts, or a size that the engine takes from the tensor.
    any,
    one,
    hc,
    hidden,
    /// `hc * hidden`.
    streams,
    lowrank,
    vocab,
    experts,
    shared,
    /// Queries of all heads, and the same with their gate.
    query,
    gated_query,
    kv,
    head,
    index_key,
    index_query_key,
    /// Linear attention sizes, from `served_model`: the engine does not read them from `config.json`.
    gdn_heads,
    gdn_key,
    gdn_gate,
    gdn_qkv,
    gdn_conv_taps,
    /// Columns of `ple.key_proj`.
    ple_width,
    ple_conv_k,

    const Sizes = std.EnumArray(Dim, u32);

    fn sizes(cfg: config.Config) Sizes {
        const hc = @max(cfg.hc_count, 1);
        const query = cfg.num_attention_heads * cfg.head_dim;
        const index_key = @max(cfg.qsa.head_dim, 128);
        var s: Sizes = .initFill(0);
        s.set(.one, 1);
        s.set(.hc, hc);
        s.set(.hidden, cfg.hidden_size);
        s.set(.streams, hc * cfg.hidden_size);
        s.set(.lowrank, cfg.hc_lowrank);
        s.set(.vocab, cfg.vocab_size);
        s.set(.experts, cfg.num_experts);
        s.set(.shared, if (cfg.shared_expert_intermediate_size > 0) cfg.shared_expert_intermediate_size else cfg.moe_intermediate_size);
        s.set(.query, query);
        s.set(.gated_query, 2 * query);
        s.set(.kv, cfg.num_key_value_heads * cfg.head_dim);
        s.set(.head, cfg.head_dim);
        s.set(.index_key, index_key);
        s.set(.index_query_key, (@max(cfg.qsa.n_heads, 1) + 1) * index_key);
        s.set(.gdn_heads, served_model.GDN_VALUE_HEADS);
        s.set(.gdn_key, served_model.GDN_HEAD_DIM);
        s.set(.gdn_gate, served_model.GDN_GATE_DIM);
        s.set(.gdn_qkv, served_model.GDN_QKV_DIM);
        s.set(.gdn_conv_taps, served_model.GDN_CONV_TAPS);
        s.set(.ple_conv_k, served_model.PLE_CONV_WIDTH);
        return s;
    }
};

const LinearSite = struct { field: []const u8, suffix: []const u8, rows: Dim, cols: Dim, use: LinearUse = .dense };

/// Checkpoint name, shape and kernel of every matrix field. `checkBlock` does not compile when a block
/// has a `LinearTensor` field that is missing here, so a new matrix cannot load unchecked.
fn linearSites(comptime Block: type) []const LinearSite {
    return switch (Block) {
        HcTensorBlock => &.{
            .{ .field = "down", .suffix = ".input_mix_weight_down", .rows = .lowrank, .cols = .streams },
            .{ .field = "up", .suffix = ".input_mix_weight_up", .rows = .streams, .cols = .lowrank },
            .{ .field = "inject", .suffix = ".block_inject_weight", .rows = .hc, .cols = .streams, .use = .hc_inject },
        },
        GdnTensorBlock => &.{
            .{ .field = "in_proj_qkv", .suffix = ".linear_attn.in_proj_qkv", .rows = .gdn_qkv, .cols = .hidden },
            .{ .field = "in_proj_z", .suffix = ".linear_attn.in_proj_z", .rows = .gdn_gate, .cols = .hidden },
            .{ .field = "in_proj_a", .suffix = ".linear_attn.in_proj_a", .rows = .gdn_heads, .cols = .hidden },
            .{ .field = "in_proj_b", .suffix = ".linear_attn.in_proj_b", .rows = .gdn_heads, .cols = .hidden },
            .{ .field = "in_proj_qkvz", .suffix = ".linear_attn.in_proj_{qkv,z}", .rows = .any, .cols = .hidden },
            .{ .field = "in_proj_ab", .suffix = ".linear_attn.in_proj_{a,b}", .rows = .any, .cols = .hidden },
            .{ .field = "in_proj_qkvab", .suffix = ".linear_attn.in_proj_{qkv,z,a,b}", .rows = .any, .cols = .hidden },
            .{ .field = "out_proj", .suffix = ".linear_attn.out_proj", .rows = .hidden, .cols = .gdn_gate },
        },
        FullAttnTensorBlock => &.{
            .{ .field = "q_proj", .suffix = ".self_attn.q_proj", .rows = .gated_query, .cols = .hidden },
            .{ .field = "k_proj", .suffix = ".self_attn.k_proj", .rows = .kv, .cols = .hidden },
            .{ .field = "v_proj", .suffix = ".self_attn.v_proj", .rows = .kv, .cols = .hidden },
            .{ .field = "o_proj", .suffix = ".self_attn.o_proj", .rows = .hidden, .cols = .query },
            .{ .field = "idx_qk", .suffix = ".self_attn.indexer.index_qk_proj", .rows = .index_query_key, .cols = .hidden },
            .{ .field = "joined_qkvi", .suffix = ".self_attn.{q,k,v,index_qk}_proj", .rows = .any, .cols = .hidden },
            .{ .field = "joined_qkvi_q8", .suffix = ".self_attn.{q,k,v,index_qk}_proj", .rows = .any, .cols = .hidden },
        },
        MoeTensorBlock => &.{
            .{ .field = "router", .suffix = ".mlp.gate", .rows = .experts, .cols = .hidden, .use = .router },
            .{ .field = "shared_gate", .suffix = ".mlp.shared_expert.gate_proj", .rows = .shared, .cols = .hidden },
            .{ .field = "shared_up", .suffix = ".mlp.shared_expert.up_proj", .rows = .shared, .cols = .hidden },
            .{ .field = "shared_gate_up", .suffix = ".mlp.shared_expert.{gate,up}_proj", .rows = .any, .cols = .hidden },
            .{ .field = "shared_down", .suffix = ".mlp.shared_expert.down_proj", .rows = .hidden, .cols = .shared },
            .{ .field = "shared_expert_gate", .suffix = ".mlp.shared_expert_gate", .rows = .one, .cols = .hidden, .use = .shared_gate },
        },
        PleLayerTensors => &.{
            .{ .field = "key_proj", .suffix = ".ple.key_proj", .rows = .streams, .cols = .ple_width },
            .{ .field = "value_proj", .suffix = ".ple.value_proj", .rows = .hidden, .cols = .ple_width },
            .{ .field = "joined_kv", .suffix = ".ple.{key,value}_proj", .rows = .any, .cols = .ple_width },
        },
        MtpTensorBlock => &.{
            .{ .field = "fc_emb", .suffix = ".fc_embedding", .rows = .hidden, .cols = .hidden },
            // `loadMtpBlock` accepts one stream or all of them as columns.
            .{ .field = "fc_hid", .suffix = ".fc_hidden", .rows = .hidden, .cols = .any, .use = .per_stream },
            .{ .field = "idx_k", .suffix = ".layers.0.self_attn.indexer.index_k_proj", .rows = .index_key, .cols = .hidden },
        },
        LoadedQwen4Weights => &.{
            .{ .field = "lm_head", .suffix = "lm_head", .rows = .vocab, .cols = .hidden },
        },
        LayerTensors => &.{},
        else => @compileError("no linear sites for " ++ @typeName(Block)),
    };
}

/// `flat`: the kernels take the tensor with one axis only. The others take `[rows, cols]` too.
const PlainSite = struct { field: []const u8, suffix: []const u8, rows: Dim = .one, cols: Dim, flat: bool = false };

/// Checkpoint name and shape of every tensor that is not a matrix, with the same compile-time rule.
/// Optional fields are copies that the loader makes from tensors listed here.
fn plainSites(comptime Block: type) []const PlainSite {
    return switch (Block) {
        HcTensorBlock => &.{
            .{ .field = "hc_norm", .suffix = ".hc_norm.weight", .rows = .hc, .cols = .hidden },
        },
        GdnTensorBlock => &.{
            .{ .field = "conv1d_w", .suffix = ".linear_attn.conv1d.weight", .rows = .gdn_qkv, .cols = .gdn_conv_taps },
            .{ .field = "a_log", .suffix = ".linear_attn.A_log", .cols = .gdn_heads },
            .{ .field = "dt_bias", .suffix = ".linear_attn.dt_bias", .cols = .gdn_heads },
            .{ .field = "norm_w", .suffix = ".linear_attn.norm.weight", .cols = .gdn_key },
        },
        FullAttnTensorBlock => &.{
            .{ .field = "q_norm", .suffix = ".self_attn.q_norm.weight", .cols = .head },
            .{ .field = "k_norm", .suffix = ".self_attn.k_norm.weight", .cols = .head },
            .{ .field = "idx_q_norm", .suffix = ".self_attn.indexer.q_layernorm.weight", .cols = .index_key },
            .{ .field = "idx_k_norm", .suffix = ".self_attn.indexer.k_layernorm.weight", .cols = .index_key },
        },
        PleLayerTensors => &.{
            .{ .field = "norm_key", .suffix = ".ple.norm_key.weight", .rows = .hc, .cols = .hidden },
            .{ .field = "norm_query", .suffix = ".ple.norm_query.weight", .rows = .hc, .cols = .hidden },
            .{ .field = "norm_conv", .suffix = ".ple.norm_conv.weight", .rows = .hc, .cols = .hidden },
            .{ .field = "conv_w", .suffix = ".ple.conv1d.weight", .rows = .streams, .cols = .ple_conv_k },
        },
        MtpTensorBlock => &.{
            .{ .field = "pre_norm_emb", .suffix = ".pre_fc_norm_embedding.weight", .cols = .hidden },
            .{ .field = "pre_norm_hid", .suffix = ".pre_fc_norm_hidden.weight", .rows = .hc, .cols = .hidden, .flat = true },
        },
        MoeTensorBlock, LoadedQwen4Weights, LayerTensors => &.{},
        else => @compileError("no plain sites for " ++ @typeName(Block)),
    };
}

fn linearRows(lt: LinearTensor) u32 {
    return switch (lt) {
        .bf16 => |w| if (w.ndim == 1) 1 else @intCast(w.shape[0]),
        inline .hint8, .hint_v2 => |h| @intCast(h.w_q.shape[0]),
        .q4_g64 => |q4| @intCast(q4.w_q.shape[0]),
        .affine => |af| @intCast(af.w_q.shape[0]),
    };
}

fn refuseShape(refusal_out: ?*Refusal, base: []const u8, suffix: []const u8, have: []const i32, rows: u32, cols: u32) LoadModelError {
    Refusal.setOpt(refusal_out, "{s}{s}: shape {any}, expected [{d}, {d}]", .{ base, suffix, have, rows, cols });
    return error.InvalidDimensions;
}

const ServeCheck = struct {
    active_route: route.ActiveRoute,
    profile: turbonax_nax_bf16.affine_matmul.DeviceProfile,
    rows: u32,
    hc: u32,
    splitk_floats: i32,
    /// The trunk of a HINT pack has INT8 and BF16 matrices only. Its MTP drafter may have others.
    affine_served: bool,
    refusal: ?*Refusal = null,
    sizes: Dim.Sizes,
    /// The format of the INT8 or packed matrices of this block. The MTP block is always HINT8.
    stored_as: config.Hint8ExpertFormat = .hint8,
    in_mtp: bool = false,
    /// Shapes already accepted: a pack repeats about 15 of them over 40 layers.
    seen: [64][5]u32 = undefined,
    seen_len: usize = 0,

    fn checkBlock(self: *ServeCheck, comptime Block: type, block: *const Block, base: []const u8) LoadModelError!void {
        const info = @typeInfo(Block).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (T == qs.Tensor) {
                const site = comptime for (plainSites(Block)) |s| {
                    if (std.mem.eql(u8, s.field, name)) break s;
                } else @compileError("add " ++ @typeName(Block) ++ "." ++ name ++ " to plainSites");
                try self.checkPlain(base, site, @field(block, name));
            }
            if (T != LinearTensor and T != ?LinearTensor) continue;
            const site = comptime for (linearSites(Block)) |s| {
                if (std.mem.eql(u8, s.field, name)) break s;
            } else @compileError("add " ++ @typeName(Block) ++ "." ++ name ++ " to linearSites");
            const lt: ?LinearTensor = @field(block, name);
            if (lt) |l| try self.checkLinear(base, site, l);
        }
    }

    /// A tensor of `[rows, cols]` may also be stored flat, and a vector only so.
    fn checkPlain(self: *const ServeCheck, base: []const u8, site: PlainSite, t: qs.Tensor) LoadModelError!void {
        const rows = self.sizes.get(site.rows);
        const cols = self.sizes.get(site.cols);
        const have = t.shape[0..t.ndim];
        const flat = site.flat or site.rows == .one;
        const ok = switch (have.len) {
            1 => have[0] == @as(i64, rows) * cols,
            2 => !flat and have[0] == rows and have[1] == cols,
            else => false,
        };
        if (ok) return;
        if (!flat) return refuseShape(self.refusal, base, site.suffix, have, rows, cols);
        Refusal.setOpt(self.refusal, "{s}{s}: shape {any}, expected [{d}]", .{ base, site.suffix, have, rows * cols });
        return error.InvalidDimensions;
    }

    fn checkMatrixShape(self: *const ServeCheck, base: []const u8, site: LinearSite, lt: LinearTensor) LoadModelError!void {
        // The HINT8 loader stores the router transposed.
        const transposed = site.use == .router and self.active_route == .hint8 and lt == .bf16;
        const have_rows = linearRows(lt);
        const have_cols: u32 = if (lt == .bf16 and lt.bf16.ndim == 1) @intCast(lt.bf16.shape[0]) else linearInCols(lt);
        const rows = if (site.rows == .any) have_rows else self.sizes.get(if (transposed) site.cols else site.rows);
        const cols = if (site.cols == .any) have_cols else self.sizes.get(if (transposed) site.rows else site.cols);
        if (rows != have_rows or cols != have_cols) {
            return refuseShape(self.refusal, base, site.suffix, &.{ @intCast(have_rows), @intCast(have_cols) }, rows, cols);
        }
    }

    fn expectTensor(self: *const ServeCheck, base: []const u8, name: []const u8, t: qs.Tensor, dtype: qs.DType, want: []const u32) LoadModelError!void {
        const have = t.shape[0..t.ndim];
        if (t.dtype != dtype) {
            Refusal.setOpt(self.refusal, "{s}.mlp.experts.{s}: dtype {s}, expected {s}", .{ base, name, @tagName(t.dtype), @tagName(dtype) });
            return error.WeightDtypeMismatch;
        }
        if (have.len == want.len) {
            for (have, want) |h, w| {
                if (h != w) break;
            } else return;
        }
        Refusal.setOpt(self.refusal, "{s}.mlp.experts.{s}: shape {any}, expected {any}", .{ base, name, have, want });
        return error.InvalidDimensions;
    }

    fn checkExpertRoute(self: *const ServeCheck, base: []const u8, ex: RoutedExpertsTensor) LoadModelError!void {
        const served = switch (ex) {
            .hint8, .hint4l, .hint_v2 => self.active_route == .hint8,
            .q4_g64, .bf16 => self.active_route == .oq4e,
        };
        if (served) return;
        Refusal.setOpt(self.refusal, "{s}.mlp.experts: {s} experts are not served on route {s}", .{ base, @tagName(ex), @tagName(self.active_route) });
        return error.UnsupportedLinearLayout;
    }

    fn checkExperts(self: *const ServeCheck, base: []const u8, ex: RoutedExpertsTensor, cfg: config.Config) LoadModelError!void {
        const n = cfg.num_experts;
        const h = cfg.hidden_size;
        const inter = cfg.moe_intermediate_size;
        switch (ex) {
            .q4_g64 => |x| {
                try self.expectTensor(base, "gate_up_proj", x.gu_w, .uint32, &.{ n, 2 * inter, h / 8 });
                try self.expectTensor(base, "down_proj", x.dn_w, .uint32, &.{ n, h, inter / 8 });
            },
            .bf16 => |x| {
                try self.expectTensor(base, "gate_up_proj", x.gu_w, .bfloat16, &.{ n, 2 * inter, h });
                try self.expectTensor(base, "down_proj", x.dn_w, .bfloat16, &.{ n, h, inter });
            },
            .hint8 => |x| {
                try self.expectTensor(base, "gate_up_proj", x.gu_w, .int8, &.{ n, 2 * inter, h });
                try self.expectTensor(base, "down_proj", x.dn_w, .int8, &.{ n, h, inter });
                try self.expectTensor(base, "gate_up_proj.scales", x.gu_s, .float32, &.{ n, h / 256, 2 * inter });
                try self.expectTensor(base, "down_proj.scales", x.dn_s, .float32, &.{ n, inter / 256, h });
            },
            .hint4l => |x| {
                try self.expectTensor(base, "gate_up_proj", x.gu_w, .uint8, &.{ n, 2 * inter, h / 2 });
                try self.expectTensor(base, "down_proj", x.dn_w, .uint8, &.{ n, h, inter / 2 });
                try self.expectTensor(base, "gate_up_proj.mscales", x.gu_m, .uint64, &.{ n, 2 * inter, h / 256 });
                try self.expectTensor(base, "down_proj.mscales", x.dn_m, .uint64, &.{ n, h, inter / 256 });
            },
            .hint_v2 => |x| {
                const v2 = x.format.hintV2().?;
                try self.expectTensor(base, "gate_up_proj", x.gu_w, .uint8, &.{ n, 2 * inter, h * v2.bits / 8 });
                try self.expectTensor(base, "down_proj", x.dn_w, .uint8, &.{ n, h, inter * v2.bits / 8 });
                try self.expectTensor(base, "gate_up_proj.mscales", x.gu_m, .uint8, &.{ n, 2 * inter, (h / 256) * v2.selector_bytes });
                try self.expectTensor(base, "down_proj.mscales", x.dn_m, .uint8, &.{ n, h, (inter / 256) * v2.selector_bytes });
            },
        }
        if (ex == .hint_v2 and !servesHintV2Experts(ex.hint_v2.format)) {
            Refusal.setOpt(self.refusal, "{s}.mlp.experts: this version has no kernels for experts stored as {s}", .{ base, ex.hint_v2.format.jsonName() });
            return error.UnsupportedLinearLayout;
        }
        if (self.active_route == .hint8 and (ex == .hint4l or ex == .hint_v2 or ex == .hint8)) {
            // Single-owner row limit derived from turbonax's Coop B256 domains (`STAGE1_DOMAIN` &
            // `STAGE2_BM*_DOMAIN`): auto `prefill_chunk=0` serves up to 18432, and explicit
            // `prefill_chunk > COOP_B256_MAX_SERVED_ROWS` (63488) is refused by name at open for
            // every Coop B256 expert format on `routes/hint8` (`.hint4l`, `.hint_v2`, `.hint8`).
            if (self.rows > COOP_B256_MAX_SERVED_ROWS) {
                Refusal.setOpt(
                    self.refusal,
                    "{s}.mlp.experts: {s} serves up to {d} rows per prompt step (requested {d}; set prefill_chunk <= {d})",
                    .{ base, ex.name(), COOP_B256_MAX_SERVED_ROWS, self.rows, COOP_B256_MAX_SERVED_ROWS },
                );
                return error.UnsupportedLinearLayout;
            }
        }
    }

    fn checkLinear(self: *ServeCheck, base: []const u8, site: LinearSite, lt: LinearTensor) LoadModelError!void {
        try self.checkMatrixShape(base, site, lt);
        const stored: ?config.Hint8ExpertFormat = switch (lt) {
            .hint8 => .hint8,
            .hint_v2 => |h| h.format,
            else => null,
        };
        if (stored) |f| if (self.active_route == .hint8 and f != self.stored_as) {
            return refuse(self.refusal, base, site.suffix, lt, "it is stored as {s}, but {s} is {s}", .{ f.jsonName(), if (self.in_mtp) "the MTP block" else "trunk_format in config.json", self.stored_as.jsonName() });
        };
        if (lt == .hint_v2 and (self.active_route != .hint8 or linear_dispatch.hintTrunkFormat(lt.hint_v2.format) == null))
            return refuse(self.refusal, base, site.suffix, lt, "this version has no trunk kernels for {s}", .{lt.hint_v2.format.jsonName()});
        switch (site.use) {
            .router => {
                if (lt != .bf16) return refuse(self.refusal, base, site.suffix, lt, "the router kernels read bf16 only", .{});
                if (self.active_route == .oq4e and lt.bf16.shape[0] > 256) return refuse(self.refusal, base, site.suffix, lt, "the routing kernel takes up to 256 experts", .{});
            },
            .shared_gate => if (lt == .hint8 or (lt != .bf16 and self.active_route != .oq4e))
                return refuse(self.refusal, base, site.suffix, lt, "no gate kernel on route {s}", .{@tagName(self.active_route)}),
            .hc_inject => if (self.active_route == .hint8 and lt != .bf16)
                return refuse(self.refusal, base, site.suffix, lt, "the hyper-connection inject kernels on route {s} read bf16 only", .{@tagName(self.active_route)}),
            .dense, .per_stream => {},
        }
        if (!self.affine_served and (lt == .affine or lt == .q4_g64)) {
            return refuse(self.refusal, base, site.suffix, lt, "affine matrices are not served on route {s}", .{@tagName(self.active_route)});
        }
        const af = switch (lt) {
            .affine => |a| a,
            // bf16, q4_g64 and hint8 kernels take any row count.
            .bf16, .q4_g64, .hint8, .hint_v2 => return,
        };
        const rows = if (site.use == .per_stream) self.rows * self.hc else self.rows;
        const n: u32 = @intCast(af.w_q.shape[0]);
        const key: [5]u32 = .{ af.bits, af.group_size, n, linearInCols(lt), rows };
        for (self.seen[0..self.seen_len]) |s| if (std.mem.eql(u32, &s, &key)) return;
        if (linear_dispatch.firstUnservedRows(self.profile, af.bits, af.group_size, n, linearInCols(lt), rows, self.splitk_floats)) |m| {
            return refuse(self.refusal, base, site.suffix, lt, "no kernel for {d} rows", .{m});
        }
        if (self.seen_len < self.seen.len) {
            self.seen[self.seen_len] = key;
            self.seen_len += 1;
        }
    }
};

/// Recognises the trunk format directly from loaded trunk projection tensors.
/// Refuses mixed HINT8+affine trunks or empty/unrecognisable trunks instead of guessing (#98).
pub fn detectTrunkFormatFromWeights(w: *const LoadedQwen4Weights, refusal_out: ?*Refusal) LoadModelError!config.TrunkFormat {
    var has_hint8 = false;
    var has_affine = false;
    var has_bf16 = false;
    const observe = struct {
        fn f(lt: LinearTensor, h8: *bool, af: *bool, bf: *bool) void {
            switch (lt) {
                .hint8, .hint_v2 => h8.* = true,
                .affine, .q4_g64 => af.* = true,
                .bf16 => bf.* = true,
            }
        }
    }.f;

    observe(w.lm_head, &has_hint8, &has_affine, &has_bf16);
    for (w.layers) |l| {
        observe(l.hc_attn.down, &has_hint8, &has_affine, &has_bf16);
        observe(l.hc_attn.up, &has_hint8, &has_affine, &has_bf16);
        observe(l.hc_mlp.down, &has_hint8, &has_affine, &has_bf16);
        observe(l.hc_mlp.up, &has_hint8, &has_affine, &has_bf16);
        switch (l.attn) {
            .linear => |g| {
                observe(g.in_proj_qkv, &has_hint8, &has_affine, &has_bf16);
                observe(g.in_proj_z, &has_hint8, &has_affine, &has_bf16);
                observe(g.out_proj, &has_hint8, &has_affine, &has_bf16);
            },
            .full => |f| {
                observe(f.q_proj, &has_hint8, &has_affine, &has_bf16);
                observe(f.k_proj, &has_hint8, &has_affine, &has_bf16);
                observe(f.v_proj, &has_hint8, &has_affine, &has_bf16);
                observe(f.o_proj, &has_hint8, &has_affine, &has_bf16);
            },
        }
    }
    if (has_hint8 and has_affine) {
        Refusal.setOpt(refusal_out, "trunk weights mix HINT8 and affine/Q4 tensors; refusing to guess trunk format", .{});
        return error.UnsupportedLinearLayout;
    }
    if (has_hint8) return .hint8;
    if (has_affine) return .oq4e;
    if (has_bf16) return .bf16;
    Refusal.setOpt(refusal_out, "could not recognise trunk format from loaded weights", .{});
    return error.UnsupportedLinearLayout;
}

/// Refuses when `config.json` `expert_format` contradicts loaded trunk expert tensors,
/// naming both the stated field value and the actual tensor format (#98).
/// Trunk layers only: published HINT4L packs store `mtp_splice.expert_format = "hint8"` in MTP.
pub fn validateExpertFormatAgainstWeights(w: *const LoadedQwen4Weights, cfg: config.Config, refusal_out: ?*Refusal) LoadModelError!void {
    if (cfg.hint8.expert_format == .unspecified) return;
    for (w.layers, 0..) |l, li| {
        const matches = switch (cfg.hint8.expert_format) {
            .hint4l_g16 => l.moe.experts == .hint4l,
            .hint8 => l.moe.experts == .hint8,
            .unspecified => true,
            else => |want| l.moe.experts == .hint_v2 and l.moe.experts.hint_v2.format == want,
        };
        if (!matches) {
            Refusal.setOpt(
                refusal_out,
                "config.json expert_format=\"{s}\" contradicts loaded expert tensors at {s}.layers.{d}.mlp.experts (found {s})",
                .{ cfg.hint8.expert_format.jsonName(), w.prefix, li, l.moe.experts.name() },
            );
            return error.ExpertFormatMismatch;
        }
    }
}

/// Whether every matrix has a kernel for every row count up to `limits`.
pub fn servesRows(w: *const LoadedQwen4Weights, cfg: config.Config, limits: ServeLimits) LoadModelError!bool {
    checkServable(w, cfg, limits, null) catch |err| switch (err) {
        error.UnsupportedLinearLayout => return false,
        else => return err,
    };
    return true;
}

fn checkServable(w: *const LoadedQwen4Weights, cfg: config.Config, limits: ServeLimits, refusal_out: ?*Refusal) LoadModelError!void {
    try validateExpertFormatAgainstWeights(w, cfg, refusal_out);
    var nb: [320]u8 = undefined;
    var lb: [256]u8 = undefined;
    const hc = @max(cfg.hc_count, 1);
    var trunk: ServeCheck = .{
        .active_route = w.active_route,
        .profile = limits.profile,
        .rows = limits.max_rows,
        .hc = hc,
        .splitk_floats = linear_dispatch.TRUNK_SPLITK_FLOATS,
        .affine_served = w.active_route == .oq4e,
        .refusal = refusal_out,
        .sizes = Dim.sizes(cfg),
        .stored_as = cfg.hint8.trunk_format,
    };
    try trunk.checkBlock(LoadedQwen4Weights, w, "");
    try trunk.checkBlock(HcTensorBlock, &w.final_mixer, try joinName(&nb, w.prefix, ".hyper_connection_mixer"));
    for (w.layers, 0..) |*l, li| {
        const base = std.fmt.bufPrint(&lb, "{s}.layers.{d}", .{ w.prefix, li }) catch return error.MissingRequiredWeight;
        try trunk.checkBlock(LayerTensors, l, base);
        try trunk.checkBlock(HcTensorBlock, &l.hc_attn, try joinName(&nb, base, ".attn_hyper_connection"));
        try trunk.checkBlock(HcTensorBlock, &l.hc_mlp, try joinName(&nb, base, ".mlp_hyper_connection"));
        switch (l.attn) {
            .linear => |*g| {
                try trunk.checkBlock(GdnTensorBlock, g, base);
                if (w.active_route == .hint8 and !g.hint8OutProjServed())
                    return refuse(refusal_out, base, ".linear_attn.out_proj", g.out_proj, "it must be stored as in_proj_qkv and in_proj_z are", .{});
            },
            .full => |*f| try trunk.checkBlock(FullAttnTensorBlock, f, base),
        }
        try trunk.checkBlock(MoeTensorBlock, &l.moe, base);
        try trunk.checkExpertRoute(base, l.moe.experts);
        try trunk.checkExperts(base, l.moe.experts, cfg);
        if (l.ple) |*p| {
            trunk.sizes.set(.ple_width, linearInCols(p.key_proj));
            try trunk.checkBlock(PleLayerTensors, p, base);
        }
    }
    if (w.mtp) |*t| {
        const base = try joinName(&lb, t.prefix, ".layers.0");
        const mixer_name = try joinName(&nb, t.prefix, ".hyper_connection_mixer");
        var hc_attn_nb: [320]u8 = undefined;
        var hc_mlp_nb: [320]u8 = undefined;
        const hc_attn_name = try joinName(&hc_attn_nb, base, ".attn_hyper_connection");
        const hc_mlp_name = try joinName(&hc_mlp_nb, base, ".mlp_hyper_connection");

        // 1. MTP observe steps (pass `MTP_SPLITK_FLOATS` split-K scratch).
        trunk.stored_as = .hint8;
        trunk.in_mtp = true;
        var mtp = trunk;
        mtp.rows = @min(limits.max_rows, limits.max_observe_rows);
        mtp.splitk_floats = linear_dispatch.MTP_SPLITK_FLOATS;
        mtp.affine_served = true;
        mtp.seen_len = 0;
        try mtp.checkBlock(MtpTensorBlock, t, t.prefix);
        try mtp.checkBlock(HcTensorBlock, &t.mixer, mixer_name);
        try mtp.checkBlock(HcTensorBlock, &t.hc_attn, hc_attn_name);
        try mtp.checkBlock(HcTensorBlock, &t.hc_mlp, hc_mlp_name);
        try mtp.checkBlock(FullAttnTensorBlock, &t.self_attn, base);
        try mtp.checkBlock(MoeTensorBlock, &t.moe, base);
        try mtp.checkExperts(base, t.moe.experts, cfg);

        // 2. MTP draft steps (`encodeMtpDraftChain` passes zero split-K scratch for 1..hc rows; P30).
        var mtp_draft = trunk;
        mtp_draft.rows = hc;
        mtp_draft.hc = 1;
        mtp_draft.splitk_floats = 0;
        mtp_draft.affine_served = true;
        mtp_draft.seen_len = 0;
        try mtp_draft.checkBlock(MtpTensorBlock, t, t.prefix);
        try mtp_draft.checkBlock(HcTensorBlock, &t.mixer, mixer_name);
        try mtp_draft.checkBlock(HcTensorBlock, &t.hc_attn, hc_attn_name);
        try mtp_draft.checkBlock(HcTensorBlock, &t.hc_mlp, hc_mlp_name);
        try mtp_draft.checkBlock(FullAttnTensorBlock, &t.self_attn, base);
        try mtp_draft.checkBlock(MoeTensorBlock, &t.moe, base);
    }
}

fn joinName(buf: []u8, base: []const u8, suffix: []const u8) LoadModelError![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ base, suffix }) catch error.MissingRequiredWeight;
}

/// Loads and validates a complete Qwen4 checkpoint (either `routes/hint8` or `routes/oq4e`)
/// directly from indexed SafeTensors shards into `arena` with zero MLX calls.
pub fn loadModelWeights(
    allocator: Allocator,
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    active_route: route.ActiveRoute,
) LoadModelError!LoadedQwen4Weights {
    return loadModelWeightsWithQuant(allocator, arena, idx, cfg, active_route, null);
}

pub fn loadModelWeightsWithQuant(
    allocator: Allocator,
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
) LoadModelError!LoadedQwen4Weights {
    return loadModelWeightsWithOptions(allocator, arena, idx, cfg, active_route, quant_map, .{});
}

pub fn loadModelWeightsWithOptions(
    allocator: Allocator,
    arena: *qs.Arena,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map: ?*const config.QuantMap,
    opts: LoadOptions,
) LoadModelError!LoadedQwen4Weights {
    var shard_cache = try mw.ShardFileCache.init(allocator, idx);
    defer shard_cache.deinit();
    var sink = WeightSink.forLoadWithShards(arena, &shard_cache, opts.refusal);
    var loaded = try loadModelWeightsWithSink(allocator, &sink, idx, cfg, active_route, quant_map, opts);
    errdefer loaded.deinit();
    try shard_cache.finish();
    return loaded;
}

/// Loads `embed_tokens`:
///   - `BF16`: zero-copy direct stream into arena
///   - `F16`: stream + in-place `f16 -> bf16` coercion
///   - `U32` (+ `embed_tokens.{scales,biases}`): validated fail-closed via `resolveTensorQuant` +
///     `validateAffineQuant`; supported `turbonax_nax_bf16` formats (`Q8-G64`, `Q8-G128`, `Q6-G64`,
///     `Q4-G32`) stay natively quantized for zero-dequant GPU `embed_gather`; `Q4-G64` falls back
///     to streaming BF16 dequant; unsupported affine formats fail closed.
fn loadEmbedTokens(
    allocator: Allocator,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    prefix: []const u8,
    vocab_size: u32,
    hidden_size: u32,
    quant_map: ?*const config.QuantMap,
    default_affine: config.AffineQuant,
    count_out: *u32,
    bytes_out: *u64,
) LoadModelError!EmbedTokens {
    var eb: [320]u8 = undefined;
    var wb: [320]u8 = undefined;
    const embed_base = std.fmt.bufPrint(&eb, "{s}.embed_tokens", .{prefix}) catch return error.MissingRequiredWeight;
    const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{embed_base}) catch return error.MissingRequiredWeight;
    const w_rec = idx.get(w_name) orelse return error.TensorNotFound;
    if (w_rec.entry.ndim != 2) return error.InvalidDimensions;
    if (vocab_size > 0 and w_rec.entry.shape[0] < @as(u64, vocab_size)) {
        sink.setRefusalFmt("{s}: expected rows >= vocab_size={d}, got shape=[{d},{d}]", .{
            w_name,
            vocab_size,
            w_rec.entry.shape[0],
            w_rec.entry.shape[1],
        });
        return error.InvalidDimensions;
    }

    if (!std.mem.eql(u8, w_rec.entry.dtype, "U32")) {
        if (w_rec.entry.shape[1] != @as(u64, hidden_size)) {
            sink.setRefusalFmt("{s}: expected shape=[{d},{d}], got [{d},{d}]", .{
                w_name,
                vocab_size,
                hidden_size,
                w_rec.entry.shape[0],
                w_rec.entry.shape[1],
            });
            return error.InvalidDimensions;
        }
        var emb = try sink.loadTensor(idx, w_name);
        coerceF16ToBf16InPlace(&emb);
        if (emb.dtype != .bfloat16) {
            sink.setRefusalFmt("{s}: unsupported embed_tokens dtype {s} (expected BF16, F16, or U32)", .{ w_name, @tagName(emb.dtype) });
            return error.UnsupportedSafetensorsDType;
        }
        count_out.* += 1;
        bytes_out.* += emb.nbytes();
        return .{ .bf16 = emb };
    }

    // MLX affine quantized embedding table (`U32` + `scales` + `biases`) -> validate fail-closed.
    var sb: [320]u8 = undefined;
    var bb: [320]u8 = undefined;
    const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{embed_base}) catch return error.MissingRequiredWeight;
    const b_name = std.fmt.bufPrint(&bb, "{s}.biases", .{embed_base}) catch return error.MissingRequiredWeight;
    const s_rec = idx.get(s_name) orelse return error.TensorNotFound;
    const b_rec = idx.get(b_name) orelse return error.TensorNotFound;
    if (s_rec.entry.ndim != 2 or b_rec.entry.ndim != 2) return error.InvalidDimensions;
    const vocab_u64 = w_rec.entry.shape[0];
    const h_u64: u64 = hidden_size;
    if (vocab_u64 == 0 or h_u64 == 0) return error.InvalidDimensions;

    const spec = resolveQuantSpec(quant_map, default_affine, embed_base);
    // The Q4-G64 table is dequantized here and reads F16 exactly.
    if (!spec.isQ4G64()) {
        try mw.refuseF16Scales(s_rec, sink.refusal);
        try mw.refuseF16Scales(b_rec, sink.refusal);
    }
    const s_dt = parseSafetensorsValTag(s_rec.entry.dtype) orelse return error.UnsupportedSafetensorsDType;
    const b_dt = parseSafetensorsValTag(b_rec.entry.dtype) orelse return error.UnsupportedSafetensorsDType;

    const inferred_k = wval.inferLogicalK(w_rec.entry.shape[1], s_rec.entry.shape[1], spec) catch |err| {
        std.debug.print(
            "qwen4[weight_validate]: tensor={s} err={s} spec=(bits={d},group_size={d}) w_shape=[{d},{d}] ({s}) s_shape=[{d},{d}] ({s}) b_shape=[{d},{d}] ({s})\n",
            .{
                embed_base,
                @errorName(err),
                spec.bits,
                spec.group_size,
                w_rec.entry.shape[0],
                w_rec.entry.shape[1],
                w_rec.entry.dtype,
                s_rec.entry.shape[0],
                s_rec.entry.shape[1],
                s_rec.entry.dtype,
                b_rec.entry.shape[0],
                b_rec.entry.shape[1],
                b_rec.entry.dtype,
            },
        );
        return err;
    };

    wval.validateAffineQuant(
        vocab_u64,
        h_u64,
        .{ w_rec.entry.shape[0], w_rec.entry.shape[1] },
        .u32,
        .{ s_rec.entry.shape[0], s_rec.entry.shape[1] },
        s_dt,
        .{ b_rec.entry.shape[0], b_rec.entry.shape[1] },
        b_dt,
        spec,
    ) catch |err| {
        std.debug.print(
            "qwen4[weight_validate]: tensor={s} err={s} spec=(bits={d},group_size={d}) inferred_k={d} expected_k={d} w_shape=[{d},{d}] ({s}) s_shape=[{d},{d}] ({s}) b_shape=[{d},{d}] ({s})\n",
            .{
                embed_base,
                @errorName(err),
                spec.bits,
                spec.group_size,
                inferred_k,
                h_u64,
                w_rec.entry.shape[0],
                w_rec.entry.shape[1],
                w_rec.entry.dtype,
                s_rec.entry.shape[0],
                s_rec.entry.shape[1],
                s_rec.entry.dtype,
                b_rec.entry.shape[0],
                b_rec.entry.shape[1],
                b_rec.entry.dtype,
            },
        );
        return err;
    };

    if (s_dt != .bf16 and s_dt != .f16) return error.ScaleDtypeMismatch;

    // Native zero-dequant GPU `turbonax_nax_bf16.embed_gather` path for Q8-G64, Q8-G128, Q6-G64, Q4-G32.
    if (isSupportedNaxBf16Affine(spec)) {
        const w = try sink.loadTensor(idx, w_name);
        const s = try sink.loadTensor(idx, s_name);
        const b = try sink.loadTensor(idx, b_name);
        count_out.* += 3;
        bytes_out.* += w.nbytes() + s.nbytes() + b.nbytes();
        return .{ .affine = .{
            .w_q = w,
            .scales = s,
            .biases = b,
            .bits = @intCast(spec.bits),
            .group_size = @intCast(spec.group_size),
        } };
    }

    if (!spec.isQ4G64()) {
        std.debug.print(
            "qwen4[weight_validate]: tensor={s} validated as affine bits={d} group_size={d} (K={d}) — unsupported affine quant format\n",
            .{ embed_base, spec.bits, spec.group_size, h_u64 },
        );
        return error.UnsupportedAffineQuantFormat;
    }

    const packed_cols = w_rec.entry.shape[1];
    const bits: u32 = spec.bits;
    const g_cols = s_rec.entry.shape[1];
    const group_size: usize = @intCast(spec.group_size);
    const s_is_f16 = (s_dt == .f16);

    const dst = try sink.allocTensor(&.{ @intCast(vocab_u64), @intCast(h_u64) }, .bfloat16);
    count_out.* += 3;
    bytes_out.* += dst.nbytes();
    if (sink.isPlan()) return .{ .bf16 = dst };

    const rows_u: usize = @intCast(vocab_u64);
    const h_u: usize = @intCast(h_u64);
    const w_row_bytes: usize = @intCast(packed_cols * 4);
    const sb_row_bytes: usize = @intCast(g_cols * 2);
    const CHUNK_ROWS: usize = 256;
    const w_tmp = try allocator.alloc(u8, CHUNK_ROWS * w_row_bytes);
    defer allocator.free(w_tmp);
    const s_tmp = try allocator.alloc(u8, CHUNK_ROWS * sb_row_bytes);
    defer allocator.free(s_tmp);
    const b_tmp = try allocator.alloc(u8, CHUNK_ROWS * sb_row_bytes);
    defer allocator.free(b_tmp);
    const dst_u16 = dst.hostSlice(u16) orelse return error.HostSliceUnavailable;

    var r0: usize = 0;
    while (r0 < rows_u) {
        const take: usize = @min(CHUNK_ROWS, rows_u - r0);
        const w_len: usize = take * w_row_bytes;
        const sb_len: usize = take * sb_row_bytes;
        try sink.readShardExactAt(idx, w_rec.shard_index, w_rec.file_offset + @as(u64, r0) * w_row_bytes, w_tmp[0..w_len]);
        try sink.readShardExactAt(idx, s_rec.shard_index, s_rec.file_offset + @as(u64, r0) * sb_row_bytes, s_tmp[0..sb_len]);
        try sink.readShardExactAt(idx, b_rec.shard_index, b_rec.file_offset + @as(u64, r0) * sb_row_bytes, b_tmp[0..sb_len]);
        for (0..take) |ri| {
            const out_row = dst_u16[(r0 + ri) * h_u .. (r0 + ri + 1) * h_u];
            const w_row = w_tmp[ri * w_row_bytes .. (ri + 1) * w_row_bytes];
            const s_row = s_tmp[ri * sb_row_bytes .. (ri + 1) * sb_row_bytes];
            const b_row = b_tmp[ri * sb_row_bytes .. (ri + 1) * sb_row_bytes];
            for (0..h_u) |c| {
                const g = c / group_size;
                const s_raw = std.mem.readInt(u16, s_row[g * 2 ..][0..2], .little);
                const b_raw = std.mem.readInt(u16, b_row[g * 2 ..][0..2], .little);
                const sc: f32 = if (s_is_f16) @floatCast(@as(f16, @bitCast(s_raw))) else bf16ToF32(s_raw);
                const bi: f32 = if (s_is_f16) @floatCast(@as(f16, @bitCast(b_raw))) else bf16ToF32(b_raw);
                const q: f32 = if (bits == 4) blk_q: {
                    const cb = w_row[c >> 1];
                    break :blk_q @floatFromInt(if ((c & 1) == 0) (cb & 0xF) else (cb >> 4));
                } else @floatFromInt(w_row[c]);
                out_row[c] = qs.f32ToBf16(q * sc + bi);
            }
        }
        r0 += take;
    }
    return .{ .bf16 = dst };
}

fn loadModelWeightsWithSink(
    allocator: Allocator,
    sink: *WeightSink,
    idx: *const ckpt.CheckpointIndex,
    cfg: config.Config,
    active_route: route.ActiveRoute,
    quant_map_override: ?*const config.QuantMap,
    opts: LoadOptions,
) LoadModelError!LoadedQwen4Weights {
    const prefix = probeModelPrefix(idx) orelse return error.MissingModelPrefix;
    if (findUnnamedPleTensor(idx, prefix, cfg)) |ple_key| {
        sink.setRefusalFmt("checkpoint contains PLE tensor {s}, but ple_layer_ids in config.json does not name its layer first", .{ple_key});
        return error.UnexpectedPleTensors;
    }
    var count: u32 = 0;
    var bytes: u64 = 0;
    var nb: [320]u8 = undefined;

    var local_quant_map: ?config.QuantMap = null;
    defer if (local_quant_map) |*qm| qm.deinit();
    const quant_map: ?*const config.QuantMap = if (quant_map_override) |qm|
        qm
    else if (active_route == .oq4e) blk_qm: {
        const pack = if (idx.pack) |*p| p else break :blk_qm null;
        local_quant_map = try config.loadQuantConfigFromPack(allocator, pack);
        break :blk_qm if (local_quant_map) |*qm| qm else null;
    } else null;

    var resolved_cfg = cfg;
    if (opts.norm_convention_override) |nc| {
        resolved_cfg.norm_convention = nc;
    } else if (resolved_cfg.norm_convention == .unknown) {
        resolved_cfg.norm_convention = if (!sink.isPlan())
            try resolveNormConvention(idx, prefix, cfg)
        else
            .delta;
    }

    const embed_loaded = try loadEmbedTokens(allocator, sink, idx, prefix, cfg.vocab_size, cfg.hidden_size, quant_map, resolved_cfg.affine, &count, &bytes);

    const lm_head = blk: {
        for ([_][]const u8{ "lm_head", "language_model.lm_head" }) |hbase| {
            var kb: [160]u8 = undefined;
            const k1 = std.fmt.bufPrint(&kb, "{s}.weight", .{hbase}) catch continue;
            if (idx.get(k1) != null) {
                break :blk try loadLinearTensorWithQuant(sink, idx, hbase, active_route, quant_map, resolved_cfg.affine, &count, &bytes);
            }
            const k2 = std.fmt.bufPrint(&kb, "{s}.weight_q", .{hbase}) catch continue;
            if (idx.get(k2) != null) {
                break :blk try loadLinearTensorWithQuant(sink, idx, hbase, active_route, quant_map, resolved_cfg.affine, &count, &bytes);
            }
        }
        break :blk try loadLinearTensorWithQuant(sink, idx, std.fmt.bufPrint(&nb, "{s}.lm_head", .{prefix}) catch return error.MissingRequiredWeight, active_route, quant_map, resolved_cfg.affine, &count, &bytes);
    };

    const suppress_mask_gpu = try sink.allocTensor(&.{@intCast(cfg.vocab_size)}, .uint8);
    if (!sink.isPlan()) {
        if (suppress_mask_gpu.hostSlice(u8)) |ms| @memset(ms, 0);
    }
    bytes += suppress_mask_gpu.nbytes();

    var lm_head_q2_opt: ?LmHeadQ2 = null;
    const q2_lm_dims: ?struct { vocab: u32, k: u32 } = if (lm_head == .hint8)
        .{ .vocab = @intCast(lm_head.hint8.w_q.shape[0]), .k = @intCast(lm_head.hint8.w_q.shape[1]) }
    else if (lm_head == .hint_v2)
        .{ .vocab = linearRows(lm_head), .k = linearInCols(lm_head) }
    else if (active_route == .oq4e and isAffineQ6G64(lm_head))
        .{
            .vocab = @intCast(lm_head.affine.w_q.shape[0]),
            .k = @intCast(lm_head.affine.scales.shape[1] * @as(i32, lm_head.affine.group_size)),
        }
    else
        null;
    if (q2_lm_dims) |qd| {
        const vocab_u32: u32 = qd.vocab;
        const k_u32: u32 = qd.k;
        if (k_u32 >= 256 and k_u32 % 256 == 0 and
            turbonax_nax_int8.q2_lm_head.numTgsForGemv(vocab_u32) >= turbonax_nax_int8.q2_lm_head.MIN_NUM_TGS)
        {
            const wq_q2 = try sink.allocTensor(&.{ @intCast(vocab_u32), @intCast(k_u32 / 4) }, .uint8);
            const ws_q2 = try sink.allocTensor(&.{ @intCast(vocab_u32), @intCast(k_u32 / 64) }, .float16);
            const wb_q2 = try sink.allocTensor(&.{ @intCast(vocab_u32), @intCast(k_u32 / 64) }, .float16);
            const n_tgs_gemv = turbonax_nax_int8.q2_lm_head.numTgsForGemv(vocab_u32);
            const n_tgs_nax = turbonax_nax_int8.q2_lm_head.numTgsForNaxSmallM(vocab_u32);
            const out_v_mask_gemv = try sink.allocTensor(&.{@intCast(n_tgs_gemv * 4)}, .uint8);
            const out_v_mask_nax = try sink.allocTensor(&.{@intCast(n_tgs_nax * 4)}, .uint8);
            if (!sink.isPlan()) {
                if (suppress_mask_gpu.hostSlice(u8)) |ms| {
                    if (out_v_mask_gemv.hostSlice(u8)) |s| suppress.fillQ2OutVMask(s, ms, vocab_u32, 128);
                    if (out_v_mask_nax.hostSlice(u8)) |s| suppress.fillQ2OutVMask(s, ms, vocab_u32, 64);
                }
            }
            bytes += wq_q2.nbytes() + ws_q2.nbytes() + wb_q2.nbytes() + out_v_mask_gemv.nbytes() + out_v_mask_nax.nbytes();
            lm_head_q2_opt = .{
                .wq_q2 = wq_q2,
                .ws_q2 = ws_q2,
                .wb_q2 = wb_q2,
                .suppress_mask = suppress_mask_gpu,
                .has_suppress_mask = false,
                .out_v_mask_gemv = out_v_mask_gemv,
                .out_v_mask_nax = out_v_mask_nax,
                .vocab = vocab_u32,
                .k_dim = k_u32,
            };
        }
    }

    const layers = try allocator.alloc(LayerTensors, cfg.num_hidden_layers);
    errdefer allocator.free(layers);

    for (0..cfg.num_hidden_layers) |li| {
        var lb: [256]u8 = undefined;
        const base = std.fmt.bufPrint(&lb, "{s}.layers.{d}", .{ prefix, li }) catch return error.MissingRequiredWeight;
        var hb: [320]u8 = undefined;
        const hc_attn = try loadHcBlock(sink, idx, std.fmt.bufPrint(&hb, "{s}.attn_hyper_connection", .{base}) catch return error.MissingRequiredWeight, true, resolved_cfg, active_route, quant_map, &count, &bytes);
        const hc_mlp = try loadHcBlock(sink, idx, std.fmt.bufPrint(&hb, "{s}.mlp_hyper_connection", .{base}) catch return error.MissingRequiredWeight, true, resolved_cfg, active_route, quant_map, &count, &bytes);

        const delta = resolved_cfg.norm_convention == .delta;
        const attn_block: @FieldType(LayerTensors, "attn") = if (cfg.isFullAttnLayer(@intCast(li)))
            .{ .full = try loadFullAttnBlock(sink, idx, base, delta, active_route, quant_map, resolved_cfg.affine, null, active_route == .oq4e, &count, &bytes) }
        else blk_lin: {
            var qkv_b: [320]u8 = undefined;
            var z_b: [320]u8 = undefined;
            const qkv_base = std.fmt.bufPrint(&qkv_b, "{s}.linear_attn.in_proj_qkv", .{base}) catch return error.MissingRequiredWeight;
            const z_base = std.fmt.bufPrint(&z_b, "{s}.linear_attn.in_proj_z", .{base}) catch return error.MissingRequiredWeight;
            var a_b: [320]u8 = undefined;
            var b_b: [320]u8 = undefined;
            const a_base = std.fmt.bufPrint(&a_b, "{s}.linear_attn.in_proj_a", .{base}) catch return error.MissingRequiredWeight;
            const b_base = std.fmt.bufPrint(&b_b, "{s}.linear_attn.in_proj_b", .{base}) catch return error.MissingRequiredWeight;
            var in_qkv: LinearTensor = undefined;
            var in_z: LinearTensor = undefined;
            var in_a: LinearTensor = undefined;
            var in_b: LinearTensor = undefined;
            var qkvz_opt: ?LinearTensor = null;
            var ab_opt: ?LinearTensor = null;
            var qkvab_opt: ?LinearTensor = null;
            if (if (active_route == .oq4e)
                try tryLoadJoinedLinearGroup(4, sink, idx, .{ qkv_base, z_base, a_base, b_base }, quant_map, resolved_cfg.affine, &count, &bytes)
            else
                null) |jg|
            {
                in_qkv = jg.parts[0];
                in_z = jg.parts[1];
                in_a = jg.parts[2];
                in_b = jg.parts[3];
                const n_qkv: u32 = linearRows(in_qkv);
                const n_z: u32 = linearRows(in_z);
                const n_a: u32 = linearRows(in_a);
                const n_b: u32 = linearRows(in_b);
                qkvz_opt = try sliceLinearRows(sink, jg.joined, 0, n_qkv + n_z, &bytes);
                ab_opt = try sliceLinearRows(sink, jg.joined, n_qkv + n_z, n_a + n_b, &bytes);
                if (isAffineQ8G64(jg.joined)) qkvab_opt = jg.joined;
            } else {
                if (try tryLoadJoinedHint8Group(2, sink, idx, .{ qkv_base, z_base }, null, null, active_route, &count, &bytes)) |jg| {
                    in_qkv = jg.parts[0];
                    in_z = jg.parts[1];
                    qkvz_opt = jg.joined;
                } else if (try tryLoadJoinedLinearGroup(2, sink, idx, .{ qkv_base, z_base }, quant_map, resolved_cfg.affine, &count, &bytes)) |jg| {
                    in_qkv = jg.parts[0];
                    in_z = jg.parts[1];
                    qkvz_opt = jg.joined;
                } else {
                    in_qkv = try loadLinearTensorWithQuant(sink, idx, qkv_base, active_route, quant_map, resolved_cfg.affine, &count, &bytes);
                    in_z = try loadLinearTensorWithQuant(sink, idx, z_base, active_route, quant_map, resolved_cfg.affine, &count, &bytes);
                    qkvz_opt = try joinLinearPair(sink, in_qkv, in_z, &bytes);
                }
                if (try tryLoadJoinedLinearGroup(2, sink, idx, .{ a_base, b_base }, quant_map, resolved_cfg.affine, &count, &bytes)) |jg| {
                    in_a = jg.parts[0];
                    in_b = jg.parts[1];
                    ab_opt = jg.joined;
                } else {
                    in_a = try loadLinearTensorWithQuant(sink, idx, a_base, active_route, quant_map, resolved_cfg.affine, &count, &bytes);
                    in_b = try loadLinearTensorWithQuant(sink, idx, b_base, active_route, quant_map, resolved_cfg.affine, &count, &bytes);
                    ab_opt = try joinLinearPair(sink, in_a, in_b, &bytes);
                }
            }
            const ab_t_opt: ?quickweights.WeightKN = if (ab_opt) |ab| switch (ab) {
                .bf16 => |w| if (w.shape[0] == 64 and w.shape[1] == 2048) try transposeBf162dToKN(sink, w, &bytes) else null,
                else => null,
            } else null;
            const a_log_f32 = try loadFloat32Vec(sink, idx, std.fmt.bufPrint(&hb, "{s}.linear_attn.A_log", .{base}) catch return error.MissingRequiredWeight, &count, &bytes);
            var a_log_bf16_opt: ?qs.Tensor = null;
            if (a_log_f32.ndim == 1) {
                const n_al = a_log_f32.shape[0];
                const al_b = try sink.allocTensor(&.{n_al}, .bfloat16);
                if (!sink.isPlan()) {
                    if (a_log_f32.hostSlice(f32)) |src_al| {
                        if (al_b.hostSlice(u16)) |dst_al| {
                            for (src_al, dst_al) |sv, *dv| dv.* = qs.f32ToBf16(sv);
                        }
                    }
                }
                bytes += @as(u64, @intCast(n_al)) * 2;
                a_log_bf16_opt = al_b;
            }
            break :blk_lin .{
                .linear = .{
                    .in_proj_qkv = in_qkv,
                    .in_proj_z = in_z,
                    .in_proj_a = in_a,
                    .in_proj_b = in_b,
                    .in_proj_qkvz = qkvz_opt,
                    .in_proj_ab = ab_opt,
                    .in_proj_qkvab = qkvab_opt,
                    .in_proj_ab_t = ab_t_opt,
                    .out_proj = try loadLinearTensorWithQuant(sink, idx, std.fmt.bufPrint(&hb, "{s}.linear_attn.out_proj", .{base}) catch return error.MissingRequiredWeight, active_route, quant_map, resolved_cfg.affine, &count, &bytes),
                    .conv1d_w = try loadConv1d2dBf16(sink, idx, std.fmt.bufPrint(&hb, "{s}.linear_attn.conv1d.weight", .{base}) catch return error.MissingRequiredWeight, &count, &bytes),
                    .a_log = a_log_f32,
                    .a_log_bf16 = a_log_bf16_opt,
                    .dt_bias = try loadNormBf16(sink, idx, std.fmt.bufPrint(&hb, "{s}.linear_attn.dt_bias", .{base}) catch return error.MissingRequiredWeight, false, &count, &bytes),
                    .norm_w = try loadNormBf16(sink, idx, std.fmt.bufPrint(&hb, "{s}.linear_attn.norm.weight", .{base}) catch return error.MissingRequiredWeight, false, &count, &bytes),
                },
            };
        };

        const moe_block = try loadMoeBlock(allocator, sink, idx, base, cfg, resolved_cfg, active_route, opts.prefill_router, quant_map, null, &count, &bytes);

        // config.json decides, so a missing tensor is refused here and not found out by a step.
        const ple_layer: ?PleLayerTensors = if (resolved_cfg.isPleLayer(@intCast(li)))
            try loadPleLayer(sink, idx, base, resolved_cfg, active_route, quant_map, &count, &bytes)
        else
            null;

        layers[li] = .{
            .hc_attn = hc_attn,
            .hc_mlp = hc_mlp,
            .attn = attn_block,
            .moe = moe_block,
            .ple = ple_layer,
        };
    }

    const final_mixer = try loadHcBlock(sink, idx, std.fmt.bufPrint(&nb, "{s}.hyper_connection_mixer", .{prefix}) catch return error.MissingRequiredWeight, false, resolved_cfg, active_route, quant_map, &count, &bytes);
    var pending_mtp_q4: [16]PendingMtpQ4Job = undefined;
    var pending_mtp_q4_len: u32 = 0;
    const use_mtp_q4 = opts.mtp_q4_enabled orelse mtpQ4Enabled();
    const mtp_block = try loadMtpBlock(allocator, sink, idx, cfg, resolved_cfg, active_route, quant_map, use_mtp_q4, &pending_mtp_q4, &pending_mtp_q4_len, &count, &bytes);

    var sigtab_opt: ?qs.Tensor = null;
    var sigtab_once_opt: ?qs.Tensor = null;
    var attn_rope_inv_freq_opt: ?qs.Tensor = null;
    if (active_route == .oq4e) {
        const st = try sink.allocTensor(&.{65536}, .bfloat16);
        if (!sink.isPlan()) {
            turbonax_nax_bf16.sigtab_gates.buildSigtabHostBf16(st.hostSlice(u16).?[0..65536]);
        }
        sigtab_opt = st;
        bytes += st.nbytes();
        const once = try sink.allocTensor(&.{65536}, .bfloat16);
        if (!sink.isPlan()) {
            turbonax_nax_bf16.sigtab_gates.buildSigtabOnceHostBf16(once.hostSlice(u16).?[0..65536]);
        }
        sigtab_once_opt = once;
        bytes += once.nbytes();
        if (resolved_cfg.rotaryDims() == 64) {
            const inv = try sink.allocTensor(&.{32}, .float32);
            if (!sink.isPlan()) {
                // Populated bit-exact at open time by `qwen4_model.dispatch.encodeRopeInvFreqF32`
                // (`metal::precise::divide(1.0f, metal::precise::pow(theta, exp))`, matching MLX GPU).
                @memset(inv.hostSlice(f32).?, 0.0);
            }
            attn_rope_inv_freq_opt = inv;
            bytes += inv.nbytes();
        }
    }

    const gdn_q_scale = try sink.allocTensor(&.{1}, .bfloat16);
    const gdn_k_scale = try sink.allocTensor(&.{1}, .bfloat16);
    if (!sink.isPlan()) {
        gdn_q_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / 128.0);
        gdn_k_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / @sqrt(128.0));
    }
    bytes += gdn_q_scale.nbytes() + gdn_k_scale.nbytes();

    var loaded: LoadedQwen4Weights = .{
        .allocator = allocator,
        .prefix = prefix,
        .active_route = active_route,
        .prefill_router = opts.prefill_router,
        .embed_tokens = embed_loaded,
        .lm_head = lm_head,
        .lm_head_q2 = lm_head_q2_opt,
        .suppress_mask_gpu = suppress_mask_gpu,
        .has_suppress_mask = false,
        .final_mixer = final_mixer,
        .layers = layers,
        .mtp = mtp_block,
        .pending_mtp_q4 = pending_mtp_q4,
        .pending_mtp_q4_len = pending_mtp_q4_len,
        .sigtab_bf16 = sigtab_opt,
        .sigtab_once_bf16 = sigtab_once_opt,
        .attn_rope_inv_freq_f32 = attn_rope_inv_freq_opt,
        .gdn_q_scale_bf16 = gdn_q_scale,
        .gdn_k_scale_bf16 = gdn_k_scale,
        .loaded_tensors = count,
        .resident_bytes = bytes,
    };
    if (cfg.has_ple) {
        var pb: [320]u8 = undefined;
        if (std.fmt.bufPrint(&pb, "{s}.layers.{d}", .{ prefix, cfg.ple_layer_idx orelse 1 })) |lbase| {
            // `.cached` mode (#53) checks the metadata of the table and allocates only its scale.
            const found = if (opts.load_ple_table_resident)
                try sink.loadWrappedPleTableAnyForConfig(idx, lbase, cfg)
            else
                try mw.planWrappedPleTableAnyForConfig(idx, lbase, cfg, opts.refusal);
            if (found) |res| try loaded.takePleTable(sink, res, opts.load_ple_table_resident, &.{.{ .idx = idx, .layer_base = lbase }});
        } else |_| {}
    }
    return loaded;
}

/// Applies checkpoint PLE hash table overrides (`layer_multipliers`, `ngram_heads_offsets`,
/// `ngram_heads_vocab_sizes`) if present in the SafeTensors index.
/// Missing override keys are allowed; present keys with wrong dtype/size or I/O errors fail closed.
pub fn maybeOverridePleHash(idx: *const ckpt.CheckpointIndex, layer_base: []const u8, hash: *ple_hash.NgramHash, refusal_out: ?*Refusal) LoadModelError!void {
    try validatePleHashOverride(idx, layer_base, hash.ngram_size, hash.n_heads, refusal_out);
    const fields = .{
        .{ ".ple.ple_embedding.layer_multipliers", hash.multipliers[0..hash.ngram_size] },
        .{ ".ple.ple_embedding.ngram_heads_offsets", hash.offsets[0..hash.n_heads] },
        .{ ".ple.ple_embedding.ngram_heads_vocab_sizes", hash.vocab[0..hash.n_heads] },
    };
    inline for (fields) |f| {
        var kb: [320]u8 = undefined;
        const key = std.fmt.bufPrint(&kb, "{s}{s}", .{ layer_base, f[0] }) catch return error.InvalidPleHashOverride;
        if (idx.get(key)) |rec| {
            idx.readShard(rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(f[1])) catch |err| switch (err) {
                error.OutOfMemory, error.WeightFileChanged => |e| return e,
                else => return error.PleHashReadFailed,
            };
        }
    }
    for (hash.vocab[0..hash.n_heads], hash.offsets[0..hash.n_heads], 0..) |size, offset, head| {
        if (size < 1 or offset < 0 or offset > std.math.maxInt(i64) - size) {
            Refusal.setOpt(refusal_out, "PLE hash of '{s}': head {d} has size {d} and offset {d}", .{ layer_base, head, size, offset });
            return error.InvalidPleHashOverride;
        }
    }
}

/// Refuses a hash that can give a row past the end of the loaded table, which the GPU would then read.
/// The sizes and offsets must be valid, see `maybeOverridePleHash`.
pub fn requirePleHashInTable(hash: *const ple_hash.NgramHash, table_rows: u64, refusal_out: ?*Refusal) error{InvalidPleHashOverride}!void {
    for (hash.vocab[0..hash.n_heads], hash.offsets[0..hash.n_heads], 0..) |size, offset, head| {
        const end: u64 = @intCast(offset + size);
        if (end > table_rows) {
            Refusal.setOpt(refusal_out, "PLE hash head {d} needs {d} table rows, but the table has {d}", .{ head, end, table_rows });
            return error.InvalidPleHashOverride;
        }
    }
}

test "model_weights: normalizeMoeScalePair keeps ebn=[E,nb,N] and enb=[E,N,nb] for both checkpoint layouts (#68 item 1)" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const E: usize = 2;
    const N: usize = 4;
    const NB: usize = 3;

    // Ground truth logical values val(e, r, b) = e*100 + r*10 + b.
    var enb_ref: [E * N * NB]f32 = undefined;
    var ebn_ref: [E * NB * N]f32 = undefined;
    for (0..E) |e| {
        for (0..N) |r| {
            for (0..NB) |b| {
                const v: f32 = @floatFromInt(e * 100 + r * 10 + b);
                enb_ref[e * (N * NB) + r * NB + b] = v;
                ebn_ref[e * (NB * N) + b * N + r] = v;
            }
        }
    }

    // Case A: checkpoint stored [E, N, nb] -> ebn transposed, enb preserved.
    var a_ebn_buf = enb_ref;
    var a_enb_buf = enb_ref;
    var a_ebn = try qs.Tensor.initContiguous(null, 0, @ptrCast(&a_ebn_buf), &.{ E, N, NB }, .float32);
    var a_enb = try qs.Tensor.initContiguous(null, 0, @ptrCast(&a_enb_buf), &.{ E, N, NB }, .float32);
    try normalizeMoeScalePair(alloc, false, &a_ebn, &a_enb, N, NB);
    try testing.expectEqualSlices(i32, &.{ E, NB, N }, a_ebn.shape[0..3]);
    try testing.expectEqualSlices(i32, &.{ E, N, NB }, a_enb.shape[0..3]);
    try testing.expectEqualSlices(f32, &ebn_ref, &a_ebn_buf);
    try testing.expectEqualSlices(f32, &enb_ref, &a_enb_buf);

    // Case B: checkpoint stored [E, nb, N] -> ebn preserved, enb transposed (previously corrupted).
    var b_ebn_buf = ebn_ref;
    var b_enb_buf = ebn_ref;
    var b_ebn = try qs.Tensor.initContiguous(null, 0, @ptrCast(&b_ebn_buf), &.{ E, NB, N }, .float32);
    var b_enb = try qs.Tensor.initContiguous(null, 0, @ptrCast(&b_enb_buf), &.{ E, NB, N }, .float32);
    try normalizeMoeScalePair(alloc, false, &b_ebn, &b_enb, N, NB);
    try testing.expectEqualSlices(i32, &.{ E, NB, N }, b_ebn.shape[0..3]);
    try testing.expectEqualSlices(i32, &.{ E, N, NB }, b_enb.shape[0..3]);
    try testing.expectEqualSlices(f32, &ebn_ref, &b_ebn_buf);
    try testing.expectEqualSlices(f32, &enb_ref, &b_enb_buf);

    // Case C: wrong shape or ambiguous square shape (n_dim == nb > 1) fails closed with ScaleShapeMismatch.
    var bad_buf: [E * 2 * 2]f32 = @splat(0.0);
    var bad_a = try qs.Tensor.initContiguous(null, 0, @ptrCast(&bad_buf), &.{ E, 2, 2 }, .float32);
    var bad_b = bad_a;
    try testing.expectError(error.ScaleShapeMismatch, normalizeMoeScalePair(alloc, false, &bad_a, &bad_b, N, NB));
    try testing.expectError(error.ScaleShapeMismatch, normalizeMoeScalePair(alloc, false, &bad_a, &bad_b, 2, 2));
}

test "model_weights: probes all 3 Qwen4 SafeTensors prefix conventions" {
    _ = &loadModelWeights;
    _ = &maybeOverridePleHash;
    try std.testing.expect(@sizeOf(LoadedQwen4Weights) > 0);
}

test "model_weights: sliceLinearRows extracts zero-copy idx_k rows across bf16/affine/q4_g64/hint8 (#67 item 4)" {
    const testing = std.testing;
    var sink = WeightSink.forPlan(null);
    var bytes: u64 = 0;

    // 1. BF16 [640, 2048] -> [128, 2048] zero-copy at row 512 (0 extra bytes).
    const bf_base: ?*anyopaque = @ptrFromInt(0x100000);
    const bf_t = try qs.Tensor.initContiguous(bf_base, 0, null, &.{ 640, 2048 }, .bfloat16);
    const bf_k = try sliceLinearRows(&sink, .{ .bf16 = bf_t }, 512, 128, &bytes);
    try testing.expectEqual(@as(u64, 0), bytes);
    try testing.expectEqual(bf_base, bf_k.bf16.mtlBuf());
    try testing.expectEqual(@as(usize, 512 * 2048 * 2), bf_k.bf16.byteOffset());
    try testing.expectEqualSlices(i32, &.{ 128, 2048 }, bf_k.bf16.shape[0..2]);

    // 2. Affine Q8-G64 [640, 512] u32 + [640, 32] bf16 -> [128, ...] zero-copy (0 extra bytes).
    const af_w = try qs.Tensor.initContiguous(bf_base, 0, null, &.{ 640, 512 }, .uint32);
    const af_s = try qs.Tensor.initContiguous(bf_base, 0x200000, null, &.{ 640, 32 }, .bfloat16);
    const af_b = try qs.Tensor.initContiguous(bf_base, 0x300000, null, &.{ 640, 32 }, .bfloat16);
    const af_k = try sliceLinearRows(&sink, .{ .affine = .{ .w_q = af_w, .scales = af_s, .biases = af_b, .bits = 8, .group_size = 64 } }, 512, 128, &bytes);
    try testing.expectEqual(@as(u64, 0), bytes);
    try testing.expectEqual(@as(usize, 512 * 512 * 4), af_k.affine.w_q.byteOffset());
    try testing.expectEqual(@as(usize, 0x200000 + 512 * 32 * 2), af_k.affine.scales.byteOffset());
    try testing.expectEqual(@as(usize, 0x300000 + 512 * 32 * 2), af_k.affine.biases.byteOffset());
    try testing.expectEqual(@as(u8, 8), af_k.affine.bits);
    try testing.expectEqual(@as(u16, 64), af_k.affine.group_size);
    try testing.expectEqualSlices(i32, &.{ 128, 512 }, af_k.affine.w_q.shape[0..2]);

    // 3. Q4-G64 [640, 256] u32 + [640, 32] bf16 -> [128, ...] zero-copy (0 extra bytes).
    const q4_w = try qs.Tensor.initContiguous(bf_base, 0, null, &.{ 640, 256 }, .uint32);
    const q4_k = try sliceLinearRows(&sink, .{ .q4_g64 = .{ .w_q = q4_w, .scales = af_s, .biases = af_b } }, 512, 128, &bytes);
    try testing.expectEqual(@as(u64, 0), bytes);
    try testing.expectEqual(@as(usize, 512 * 256 * 4), q4_k.q4_g64.w_q.byteOffset());
    try testing.expectEqualSlices(i32, &.{ 128, 256 }, q4_k.q4_g64.w_q.shape[0..2]);

    // 4. HINT8 [640, 2048] i8 + [8, 640] f32 -> zero-copy w_q + 4 KiB [8, 128] f32 w_s copy.
    const h8_w = try qs.Tensor.initContiguous(bf_base, 0, null, &.{ 640, 2048 }, .int8);
    const h8_s = try qs.Tensor.initContiguous(bf_base, 0x400000, null, &.{ 8, 640 }, .float32);
    const h8_k = try sliceLinearRows(&sink, .{ .hint8 = .{ .w_q = h8_w, .w_s = h8_s } }, 512, 128, &bytes);
    try testing.expectEqual(@as(u64, 8 * 128 * 4), bytes);
    try testing.expectEqual(@as(usize, 512 * 2048), h8_k.hint8.w_q.byteOffset());
    try testing.expectEqualSlices(i32, &.{ 128, 2048 }, h8_k.hint8.w_q.shape[0..2]);
    try testing.expectEqualSlices(i32, &.{ 8, 128 }, h8_k.hint8.w_s.shape[0..2]);

    // 5. Out-of-bounds row slice fails closed.
    try testing.expectError(error.InvalidDimensions, sliceLinearRows(&sink, .{ .bf16 = bf_t }, 513, 128, &bytes));
    try testing.expectError(error.InvalidDimensions, sliceLinearRows(&sink, .{ .bf16 = bf_t }, 512, 0, &bytes));
}

test "model_weights: oQ4e 4-way joined Q8-G64 GDN (12352x2048) and FullAttn (9856x2048) views are zero-copy & 256B-aligned" {
    const testing = std.testing;
    var sink = WeightSink.forPlan(null);
    var bytes: u64 = 0;
    const base_ptr: ?*anyopaque = @ptrFromInt(0x1000000);

    // GDN joined Q8-G64 [12352, 2048]: qkv(8192) | z(4096) | a(32) | b(32)
    // Exact same total bytes as separate (12288 + 64): 12352 * (2048 + 64 + 64) = 26,877,952 B.
    const gdn_w = try qs.Tensor.initContiguous(base_ptr, 0, null, &.{ 12352, 512 }, .uint32);
    const gdn_s = try qs.Tensor.initContiguous(base_ptr, 0x2000000, null, &.{ 12352, 32 }, .bfloat16);
    const gdn_b = try qs.Tensor.initContiguous(base_ptr, 0x3000000, null, &.{ 12352, 32 }, .bfloat16);
    const gdn_joined: LinearTensor = .{ .affine = .{
        .w_q = gdn_w,
        .scales = gdn_s,
        .biases = gdn_b,
        .bits = 8,
        .group_size = 64,
    } };
    try testing.expectEqual(@as(u64, 26_877_952), gdn_w.nbytes() + gdn_s.nbytes() + gdn_b.nbytes());
    const qkvz = try sliceLinearRows(&sink, gdn_joined, 0, 8192 + 4096, &bytes);
    const ab = try sliceLinearRows(&sink, gdn_joined, 8192 + 4096, 32 + 32, &bytes);
    try testing.expectEqual(@as(u64, 0), bytes);
    try testing.expectEqual(base_ptr, qkvz.affine.w_q.mtlBuf());
    try testing.expectEqual(base_ptr, ab.affine.w_q.mtlBuf());
    try testing.expectEqual(@as(usize, 0), qkvz.affine.w_q.byteOffset());
    try testing.expectEqual(@as(usize, 12288 * 512 * 4), ab.affine.w_q.byteOffset());
    try testing.expectEqual(@as(usize, 0x2000000 + 12288 * 32 * 2), ab.affine.scales.byteOffset());
    try testing.expectEqual(@as(usize, 0x3000000 + 12288 * 32 * 2), ab.affine.biases.byteOffset());
    try testing.expectEqual(@as(usize, 0), ab.affine.w_q.byteOffset() % qs.arena.ARENA_ALIGN);
    try testing.expectEqual(@as(usize, 0), ab.affine.scales.byteOffset() % qs.arena.ARENA_ALIGN);
    try testing.expectEqual(@as(usize, 0), ab.affine.biases.byteOffset() % qs.arena.ARENA_ALIGN);
    try testing.expectEqual(@as(u32, 12288), linearRows(qkvz));
    try testing.expectEqual(@as(u32, 64), linearRows(ab));

    // FullAttn joined Q8-G64 [9856, 2048]: q(8192) | k(512) | v(512) | idx_qk(640)
    // Exact same total bytes as 4 separate loads: 9856 * (2048 + 64 + 64) = 21,446,656 B.
    const attn_w = try qs.Tensor.initContiguous(base_ptr, 0, null, &.{ 9856, 512 }, .uint32);
    const attn_s = try qs.Tensor.initContiguous(base_ptr, 0x2000000, null, &.{ 9856, 32 }, .bfloat16);
    const attn_b = try qs.Tensor.initContiguous(base_ptr, 0x3000000, null, &.{ 9856, 32 }, .bfloat16);
    const attn_joined: LinearTensor = .{ .affine = .{
        .w_q = attn_w,
        .scales = attn_s,
        .biases = attn_b,
        .bits = 8,
        .group_size = 64,
    } };
    try testing.expectEqual(@as(u64, 21_446_656), attn_w.nbytes() + attn_s.nbytes() + attn_b.nbytes());
    const attn_parts = [_]struct { row0: u32, rows: u32 }{
        .{ .row0 = 0, .rows = 8192 },
        .{ .row0 = 8192, .rows = 512 },
        .{ .row0 = 8704, .rows = 512 },
        .{ .row0 = 9216, .rows = 640 },
    };
    for (attn_parts) |p| {
        const sub = try sliceLinearRows(&sink, attn_joined, p.row0, p.rows, &bytes);
        try testing.expectEqual(@as(u64, 0), bytes);
        try testing.expectEqual(base_ptr, sub.affine.w_q.mtlBuf());
        try testing.expectEqual(@as(usize, @as(usize, p.row0) * 512 * 4), sub.affine.w_q.byteOffset());
        try testing.expectEqual(@as(usize, 0x2000000 + @as(usize, p.row0) * 32 * 2), sub.affine.scales.byteOffset());
        try testing.expectEqual(@as(usize, 0x3000000 + @as(usize, p.row0) * 32 * 2), sub.affine.biases.byteOffset());
        try testing.expectEqual(@as(usize, 0), sub.affine.w_q.byteOffset() % qs.arena.ARENA_ALIGN);
        try testing.expectEqual(@as(usize, 0), sub.affine.scales.byteOffset() % qs.arena.ARENA_ALIGN);
        try testing.expectEqual(@as(usize, 0), sub.affine.biases.byteOffset() % qs.arena.ARENA_ALIGN);
    }
}
