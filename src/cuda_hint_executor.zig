// SPDX-License-Identifier: Apache-2.0
//! Native CUDA Executor for Qwen4-35B-A3B HINT2–HINT8 v2 SafeTensors Packs.
//!
//! Serves all 6 canonical HINT2–HINT8 v2 packs (`HINT8-E6-P4`, `HINT8-E5-P4`, `HINT8-E4-P4`,
//! `HINT6-E4-P4`, `HINT5-E3-P4`, `HINT4-E2-P4`), custom/mixed `--down-bits` compositions,
//! and plain HINT8 checkpoints directly from SafeTensors shards with ZERO repacking:
//! - Strict-IEEE CUDA kernels (`hint_fwht256_quant.cubin`, `hint_dense.cubin`,
//!   `hint_moe.cubin`, `hint_ops.cubin`) compiled WITHOUT `--use_fast_math`.
//! - Universal SM75+ WMMA INT8 (`hint_*_wmma`) and Blackwell/Ampere `mma.sync.m16n8k32`
//!   (`hint_*_tc`) prefill GEMMs + `__dp4a` decode GEMVs, bit-exact across paths.
//! - Host-resident `embed_tokens.weight` (0 VRAM) and host-streamed `NGRAM-HINT4`
//!   (`L4G16M8-B128F-V2`, 76 B/row, 0-ULP exact CPU decode, 0 VRAM).
//! - INT8 KV cache for all 10 Full-Attention/QSA layers (never FP4 KV) + exact FP32 GDN
//!   recurrent state for all 30 GDN layers.
//! - Optional `quickstream` (`VramSlabPool`) GPU VRAM streaming for routed MoE experts
//!   when VRAM budget is tight or `QS_VRAM_BUDGET_MIB` is set, with 0%-overhead resident
//!   fast path when all 40 layers fit in VRAM.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const qst = @import("quickstream");
const cuda = qs.backend.cuda;
const config_mod = @import("config.zig");
const ckpt = @import("shared/checkpoint_loader.zig");
const ple_hash = @import("shared/ple_hash.zig");
const ple_storage = @import("shared/ple_storage.zig");
const load_policy = @import("shared/load_policy.zig");
const pack_fs = @import("shared/pack_fs.zig");
const gpu_device = @import("shared/gpu_device.zig");
const memory_plan_mod = @import("memory_plan.zig");
const cuda_plan = @import("routes/cuda/plan.zig");
const qwen4_cuda = @import("qwen4_cuda");
const cuda_exec = @import("cuda_executor.zig");
const cuda_hint_dflash2 = @import("cuda_hint_dflash2.zig");
const cond_graph = @import("cuda_cond_graph.zig");

pub const N_LAYERS: usize = 40;
pub const N_GDN_LAYERS: usize = 30;
pub const N_QSA_LAYERS: usize = 10;
pub const N_EMBD: usize = 2048;
pub const HC: usize = 4;
pub const HC_DIM: usize = N_EMBD * HC; // 8192
pub const HC_LR: usize = 256;
pub const N_EXPERT: usize = 256;
pub const K_USED: usize = 8;
pub const FF_EXP: usize = 512;
pub const FF_SHARED: usize = 512;
pub const N_VOCAB: usize = 248320;
pub const RMS_EPS: f32 = 1.0e-6;
pub const PREFILL_CHUNK: usize = cuda_plan.HINT_PREFILL_CHUNK;
pub const LM_HEAD_BATCH: usize = cuda_plan.HINT_LM_HEAD_BATCH;
pub const MAX_SLOTS: usize = 16;

// GDN constants
pub const GDN_HK: usize = 16;
pub const GDN_HV: usize = 32;
pub const GDN_DK: usize = 128;
pub const GDN_C: usize = (2 * GDN_HK + GDN_HV) * GDN_DK; // 8192
pub const GDN_ZV: usize = GDN_HV * GDN_DK; // 4096
pub const GDN_CONV_HIST: usize = 3;

// QSA constants
pub const QSA_NH: usize = 16;
pub const QSA_NKV: usize = 2;
pub const QSA_HD: usize = 256;
pub const QSA_ID: usize = 128;
pub const QSA_IQ: usize = 4;
pub const QSA_BLK_SZ: usize = 4;
pub const QSA_PAGE_SIZE: usize = cuda_plan.QSA_PAGE_SIZE;
pub const QSA_TOPK_BLOCKS: usize = 512; // 2048 tokens
pub const QSA_CAP: usize = 2048 + QSA_BLK_SZ - 1; // 2051
pub const QSA_STEP_COUNT: usize = 4;

// SM120 Basalt attention / thin_bf16 launch constants (lifted verbatim from `cuda_prefill.zig`)
const THIN_SMEM: u32 = 49152;
const GDN_CHUNK_SMEM: u32 = 45632;
const BF_SCORE_SMEM: u32 = 17408;
const UNION_ATTN_SMEM: u32 = 49984;
const SPLIT_D_SMEM: u32 = 49664;
const UNION_LIMIT: i32 = 2048;
const PART_BLOCKS: usize = 4096;
const PART_KMAX: usize = 513;
const PART_FAN: usize = 16;

// PLE constants
pub const PLE_N_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 128;
pub const PLE_ROW_BYTES: usize = 76; // L4G16M8-B128F-V2
pub const PLE_HIST_LEN: usize = 9; // kernel=4, dilation=3
pub const PLE_SUBBATCH: usize = cuda_plan.HINT_PLE_SUBBATCH;

const ThinSegs = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    W: [3]u64 = @splat(0),
    Y: [3]u64 = @splat(0),
    N: [3]i32 = @splat(0),
    tile0: [4]i32 = @splat(0),
    _pad0: i32 = 0,
    ldy: [3]i64 = @splat(0),
    n: i32 = 0,
    _pad1: i32 = 0,
};

const RowQ = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    codes: u64 = 0,
    scales: u64 = 0,
    count: u64 = 0,
    pamax: u64 = 0,
};

const RopeTab = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    cos: u64 = 0,
    sin: u64 = 0,
    n_pos: i32 = 0,
    _pad0: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(ThinSegs) == 112);
    std.debug.assert(@sizeOf(RowQ) == 32);
    std.debug.assert(@sizeOf(RopeTab) == 24);
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

// ============================================================================
// Width / Layout Descriptors
// ============================================================================

pub const DenseWidth = enum(u8) {
    b4 = 0,
    b5 = 1,
    b6 = 2,
    b8 = 3,

    pub fn fromCodeBytesPerBlock(cb: usize) !DenseWidth {
        return switch (cb) {
            128 => .b4,
            160 => .b5,
            192 => .b6,
            256 => .b8,
            else => error.UnsupportedHintWidth,
        };
    }
};

pub const MoeWidth = enum(u8) {
    b2 = 0,
    b3 = 1,
    b4 = 2,
    b5 = 3,
    b6 = 4,
    b8 = 5,

    pub fn fromCodeBytesPerBlock(cb: usize) !MoeWidth {
        return switch (cb) {
            64 => .b2,
            96 => .b3,
            128 => .b4,
            160 => .b5,
            192 => .b6,
            256 => .b8,
            else => error.UnsupportedHintWidth,
        };
    }

    pub fn codeBytesPerBlock(self: MoeWidth) usize {
        return switch (self) {
            .b2 => 64,
            .b3 => 96,
            .b4 => 128,
            .b5 => 160,
            .b6 => 192,
            .b8 => 256,
        };
    }

    pub fn mscalesBytesPerBlock(self: MoeWidth) usize {
        return switch (self) {
            .b2 => 20,
            .b3, .b4, .b5, .b6 => 16,
            .b8 => 0,
        };
    }

    pub fn toConfigFormat(self: MoeWidth) config_mod.Hint8ExpertFormat {
        return switch (self) {
            .b2 => .hint2v2_s4d8,
            .b3 => .hint3v2_s16d16,
            .b4 => .hint4v2_s16d16,
            .b5 => .hint5v2_s16d16,
            .b6 => .hint6v2_s16d16,
            .b8 => .hint8,
        };
    }
};

pub fn checkedDenseWidth(ndim: usize, shape: []const u64, expected_n: i32, expected_k: i32) !DenseWidth {
    if (ndim != 2 or shape.len < 2 or expected_n <= 0 or expected_k <= 0) return error.InvalidShape;
    if (@rem(expected_k, 256) != 0) return error.InvalidShape;
    if (shape[0] != @as(u64, @intCast(expected_n))) return error.InvalidShape;
    const nb: u64 = @intCast(@divTrunc(expected_k, 256));
    if (nb == 0 or shape[1] == 0 or (shape[1] % nb) != 0) return error.InvalidShape;
    return DenseWidth.fromCodeBytesPerBlock(@intCast(shape[1] / nb));
}

pub fn checkedExpertWidth(ndim: usize, shape: []const u64, expected_n: usize, expected_k: usize) !MoeWidth {
    if (ndim != 3 or shape.len < 3 or shape[0] != N_EXPERT or shape[1] != expected_n) return error.InvalidShape;
    if (expected_k == 0 or (expected_k % 256) != 0) return error.InvalidShape;
    const nb: u64 = expected_k / 256;
    if (shape[2] == 0 or (shape[2] % nb) != 0) return error.InvalidShape;
    return MoeWidth.fromCodeBytesPerBlock(@intCast(shape[2] / nb));
}

pub const DenseWeight = struct {
    width: DenseWidth,
    n_out: i32,
    k_in: i32,
    codes: u64,
    mscales: u64, // 0 for b8
    scales: u64,
};

pub const MoeWeight = struct {
    width: MoeWidth,
    n_out: i32,
    k_in: i32,
    codes: u64, // device addr when resident; 0 when streamed
    mscales: u64,
    scales: u64,
};

pub const HcBlock = struct {
    norm: u64, // [8192] bf16
    down: DenseWeight, // [256, 8192]
    up: DenseWeight, // [8192, 256]
    inject: u64, // [4, 8192] bf16 (0 for final_mixer)
};

const GdnWeights = struct {
    in_proj_qkv: DenseWeight, // [8192, 2048]
    in_proj_z: DenseWeight, // [4096, 2048]
    in_proj_a: u64, // [32, 2048] bf16
    in_proj_b: u64, // [32, 2048] bf16
    conv1d_w: u64, // [8192, 4] bf16
    a_log_f32: u64, // [32] f32 (raw A_log, for standalone hint_ops)
    dt_bias: u64, // [32] bf16
    norm_w: u64, // [128] bf16 (delta_one = false)
    // Optional F32 converted copies for SM120 `gdn_prompt.cubin` (< 4 MB total across 30 layers)
    conv1d_f32: u64 = 0, // [8192, 4] f32
    ssm_a_f32: u64 = 0, // [32] f32 = -exp(A_log)
    dt_bias_f32: u64 = 0, // [32] f32
    norm_w_f32: u64 = 0, // [128] f32
    out_proj: DenseWeight, // [2048, 4096]
};

const QsaWeights = struct {
    q_proj: DenseWeight, // [8192, 2048]
    k_proj: DenseWeight, // [512, 2048]
    v_proj: DenseWeight, // [512, 2048]
    o_proj: DenseWeight, // [2048, 4096]
    idx_qk: DenseWeight, // [640, 2048]
    q_norm: u64, // [256] bf16
    k_norm: u64, // [256] bf16
    idx_q_norm: u64, // [128] bf16
    idx_k_norm: u64, // [128] bf16
    // Optional F32 delta-folded copies for SM120 `qsa_prompt_union` / `kernels.cubin` (< 3 KB/layer)
    q_norm_f32: u64 = 0,
    k_norm_f32: u64 = 0,
    idx_q_norm_f32: u64 = 0,
    idx_k_norm_f32: u64 = 0,
};

const PleWeights = struct {
    key_proj: DenseWeight, // [8192, 2048]
    value_proj: DenseWeight, // [2048, 2048]
    norm_key: u64, // [8192] bf16
    norm_query: u64, // [8192] bf16
    norm_conv: u64, // [8192] bf16
    conv1d_w: u64, // [8192, 4] bf16
};

const MoeWeights = struct {
    router: u64, // [256, 2048] bf16
    shared_gate_inp: u64, // [1, 2048] bf16
    shared_gate: DenseWeight, // [512, 2048]
    shared_up: DenseWeight, // [512, 2048]
    shared_down: DenseWeight, // [2048, 512]
    experts_gu: MoeWeight, // [256, 1024, 2048]
    experts_dn: MoeWeight, // [256, 2048, 512]
};

const LayerWeights = struct {
    is_qsa: bool = false,
    gdn_idx: usize = 0,
    qsa_idx: usize = 0,
    has_ple: bool = false,
    hc_attn: HcBlock = undefined,
    hc_mlp: HcBlock = undefined,
    gdn: GdnWeights = undefined,
    qsa: QsaWeights = undefined,
    ple: PleWeights = undefined,
    moe: MoeWeights = undefined,
};

// ============================================================================
// Exact Host L4G16M8-B128F-V2 PLE Table Reader (0 VRAM, 0-ULP vs hint_ple_v2.cu)
// ============================================================================

const PleShardDesc = struct {
    file_idx: u32,
    file_offset: u64,
    row_start: u64,
    num_rows: u64,
};

const MappedPleFile = struct {
    ptr: ?[*]const u8 = null,
    len: usize = 0,
};

const HostPleTable = struct {
    alloc: Allocator,
    mode: ple_storage.PleMode = .cached,
    files: []pack_fs.Shard = &.{},
    mmaps: []MappedPleFile = &.{},
    shards: []PleShardDesc = &.{},
    row_cache: ?ple_storage.PleRowCache = null,
    total_rows: u64 = 0,
    hash: ple_hash.NgramHash = undefined,
    active: bool = false,

    fn rintF32(x: f32) f32 {
        if (@abs(x) >= 8388608.0) return x;
        const fl = @floor(x);
        const frac = x - fl;
        if (frac > 0.5) return fl + 1.0;
        if (frac < 0.5) return fl;
        return if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
    }

    inline fn halfBitsToF32(code: u8) f32 {
        const c: u16 = code & 0xF;
        const h_bits: u16 = ((c & 7) * 384 + 192) | ((c & 8) << 12);
        const h: f16 = @bitCast(h_bits);
        return @floatCast(h);
    }

    inline fn decodeLevel(sel: u8, code: u8) f32 {
        const kScale: f32 = 0x1.0f06b0p+14;
        const kShift: f32 = 0x1.4a1c1ep+0;
        const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + 13)) * kScale;
        const d: f32 = @mulAdd(f32, @floatFromInt(sel >> 4), 2.0 * kShift, -15.0 * kShift);
        return rintF32(@mulAdd(f32, halfBitsToF32(code), s, d));
    }

    const PLE_LUT: [256][16]f32 = blk: {
        @setEvalBranchQuota(200_000);
        var tbl: [256][16]f32 = undefined;
        for (0..256) |sel| {
            for (0..16) |code| {
                tbl[sel][code] = decodeLevel(@intCast(sel), @intCast(code));
            }
        }
        break :blk tbl;
    };

    fn decodeRowF32(raw: *const [PLE_ROW_BYTES]u8, out: *[PLE_HEAD_DIM]f32) void {
        const row_scale: f32 = @bitCast(std.mem.readInt(u32, raw[72..76], .little));
        const scale_v: @Vector(16, f32) = @splat(row_scale);
        inline for (0..8) |g| {
            const lut = &PLE_LUT[raw[64 + g]];
            var vals: [16]f32 = undefined;
            inline for (0..8) |bi| {
                const byte = raw[g * 8 + bi];
                vals[bi * 2 + 0] = lut[byte & 0x0F];
                vals[bi * 2 + 1] = lut[byte >> 4];
            }
            const res: [16]f32 = @as(@Vector(16, f32), vals) * scale_v;
            out[g * 16 ..][0..16].* = res;
        }
    }

    fn resolvePleDir(alloc: Allocator, model_dir: []const u8, cfg: config_mod.Config) !?[]u8 {
        if (std.c.getenv("QS_PLE_TABLE_DIR")) |env_z| {
            const s = std.mem.span(env_z);
            if (s.len > 0) return try alloc.dupe(u8, s);
        }
        if (cfg.pleTableDir()) |d| {
            if (std.fs.path.isAbsolute(d)) {
                return try alloc.dupe(u8, d);
            }
            const cand = try std.fs.path.join(alloc, &.{ model_dir, d });
            if (ckpt.probeSafetensorsWeights(alloc, cand) catch false) return cand;
            alloc.free(cand);
        }
        // Check sibling `../Qwen4-35B-A3B-NGRAM-HINT4`
        if (std.fs.path.dirname(model_dir)) |parent| {
            const sib = try std.fs.path.join(alloc, &.{ parent, "Qwen4-35B-A3B-NGRAM-HINT4" });
            if (ckpt.probeSafetensorsWeights(alloc, sib) catch false) return sib;
            alloc.free(sib);
        }
        return null;
    }

    fn init(
        alloc: Allocator,
        model_dir: []const u8,
        model_idx: *const ckpt.CheckpointIndex,
        cfg: config_mod.Config,
    ) !HostPleTable {
        var self: HostPleTable = .{ .alloc = alloc };
        if (!cfg.has_ple) return self;

        // Read exact layer_multipliers, offsets, vocab_sizes from model checkpoint
        const mult_rec = model_idx.get("model.language_model.layers.1.ple.ple_embedding.layer_multipliers") orelse return error.MissingRequiredWeight;
        const off_rec = model_idx.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets") orelse return error.MissingRequiredWeight;
        const voc_rec = model_idx.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes") orelse return error.MissingRequiredWeight;

        self.hash = .{
            .ngram_size = cfg.ple.ngram_size,
            .heads_per_ngram = cfg.ple.heads_per_ngram,
            .n_heads = cfg.ple.numHeads(),
            .eos = cfg.ngram_eos,
        };
        try model_idx.readShard(mult_rec.shard_index, mult_rec.file_offset, std.mem.sliceAsBytes(self.hash.multipliers[0..self.hash.ngram_size]));
        try model_idx.readShard(off_rec.shard_index, off_rec.file_offset, std.mem.sliceAsBytes(self.hash.offsets[0..self.hash.n_heads]));
        try model_idx.readShard(voc_rec.shard_index, voc_rec.file_offset, std.mem.sliceAsBytes(self.hash.vocab[0..self.hash.n_heads]));

        // Check if shard_0 is in model_idx or in an external PLE directory
        const ple_dir_opt: ?[]u8 = if (model_idx.get("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") != null)
            try alloc.dupe(u8, model_dir)
        else
            try resolvePleDir(alloc, model_dir, cfg);
        const ple_dir = ple_dir_opt orelse return error.MissingPleTable;
        defer alloc.free(ple_dir);

        var ple_idx = try ckpt.indexCheckpointDir(alloc, ple_dir);
        defer ple_idx.deinit();

        const n_files = ple_idx.shard_names.len;
        self.files = try alloc.alloc(pack_fs.Shard, n_files);
        var opened: usize = 0;
        errdefer {
            for (self.files[0..opened]) |*s| {
                s.close();
                alloc.free(s.dir_path);
                alloc.free(s.name);
            }
            alloc.free(self.files);
            self.files = &.{};
        }
        for (0..n_files) |fi| {
            var sh = try ple_idx.openShard(@intCast(fi));
            errdefer sh.close();
            sh.dir_path = try alloc.dupe(u8, sh.dir_path);
            sh.name = try alloc.dupe(u8, sh.name);
            sh.disableReadahead();
            self.files[fi] = sh;
            opened += 1;
        }

        const n_shards: usize = cfg.ple.split_parts;
        self.shards = try alloc.alloc(PleShardDesc, n_shards);
        errdefer {
            alloc.free(self.shards);
            self.shards = &.{};
        }
        var row_cursor: u64 = 0;
        var nb: [256]u8 = undefined;
        for (0..n_shards) |si| {
            const key = std.fmt.bufPrint(&nb, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{si}) catch return error.MissingPleTable;
            const rec = ple_idx.get(key) orelse return error.MissingPleTable;
            if (rec.entry.shape.len < 2 or rec.entry.shape[1] != PLE_ROW_BYTES) return error.InvalidShape;
            const rows = rec.entry.shape[0];
            self.shards[si] = .{
                .file_idx = rec.shard_index,
                .file_offset = rec.file_offset,
                .row_start = row_cursor,
                .num_rows = rows,
            };
            row_cursor += rows;
        }
        self.total_rows = row_cursor;
        self.hash.total_rows = row_cursor;
        self.active = true;
        return self;
    }

    fn configureStorage(self: *HostPleTable, mode: ple_storage.PleMode, ple_cache_mb_opt: ?u32) !void {
        self.mode = mode;
        if (!self.active) return;
        if (mode == .resident) {
            self.mmaps = try self.alloc.alloc(MappedPleFile, self.files.len);
            @memset(self.mmaps, .{});
        } else {
            const raw_bytes = self.total_rows * PLE_ROW_BYTES;
            const budget_bytes = ple_storage.PleRowCache.effectiveBudgetBytes(
                ple_cache_mb_opt orelse ple_storage.DEFAULT_PLE_CACHE_MB,
                raw_bytes,
            );
            const plan = ple_storage.PleRowCache.planForBytes(budget_bytes, self.total_rows, PLE_HEAD_DIM * 2);
            self.row_cache = try ple_storage.PleRowCache.init(self.alloc, plan, PLE_HEAD_DIM * 2);
        }
    }

    fn populateResidentMmaps(self: *HostPleTable) void {
        if (!self.active or self.mode != .resident or self.mmaps.len == 0) return;
        const map_flags: std.c.MAP = comptime if (@hasField(std.c.MAP, "POPULATE"))
            .{ .TYPE = .PRIVATE, .POPULATE = true }
        else
            .{ .TYPE = .PRIVATE };
        for (self.files, 0..) |sh, fi| {
            const sz: usize = @intCast(sh.size());
            if (sz == 0) continue;
            const raw = std.c.mmap(null, sz, .{ .READ = true }, map_flags, sh.file.fd, 0);
            if (raw != std.c.MAP_FAILED) {
                const aligned: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(raw));
                if (@hasDecl(std.posix.MADV, "RANDOM")) {
                    std.posix.madvise(aligned, sz, std.posix.MADV.RANDOM) catch {};
                }
                if (@hasDecl(std.posix.MADV, "HUGEPAGE")) {
                    std.posix.madvise(aligned, sz, std.posix.MADV.HUGEPAGE) catch {};
                }
                self.mmaps[fi] = .{ .ptr = @ptrCast(raw), .len = sz };
            }
        }
    }

    fn pleCacheStats(self: *const HostPleTable) ple_storage.PleCacheStats {
        return if (self.row_cache) |*c| c.stats() else .{};
    }

    fn pleCacheBytes(self: *const HostPleTable) u64 {
        return self.pleCacheStats().allocated_bytes;
    }

    fn deinit(self: *HostPleTable) void {
        if (self.row_cache) |*c| {
            c.deinit(self.alloc);
            self.row_cache = null;
        }
        for (self.mmaps) |m| {
            if (m.ptr) |p| _ = std.c.munmap(@ptrCast(@alignCast(@constCast(p))), m.len);
        }
        if (self.mmaps.len > 0) self.alloc.free(self.mmaps);
        self.mmaps = &.{};
        for (self.files) |*s| {
            s.close();
            self.alloc.free(s.dir_path);
            self.alloc.free(s.name);
        }
        if (self.files.len > 0) self.alloc.free(self.files);
        if (self.shards.len > 0) self.alloc.free(self.shards);
        self.files = &.{};
        self.shards = &.{};
        self.active = false;
    }

    fn decodeRowBf16(raw: *const [PLE_ROW_BYTES]u8, out: *[PLE_HEAD_DIM]u16) void {
        const row_scale: f32 = @bitCast(std.mem.readInt(u32, raw[72..76], .little));
        const scale_v: @Vector(16, f32) = @splat(row_scale);
        const bias_v: @Vector(16, u32) = @splat(0x7FFF);
        const one_v: @Vector(16, u32) = @splat(1);
        const sh16: @Vector(16, u5) = @splat(16);
        inline for (0..8) |g| {
            const lut = &PLE_LUT[raw[64 + g]];
            var vals: [16]f32 = undefined;
            inline for (0..8) |bi| {
                const byte = raw[g * 8 + bi];
                vals[bi * 2 + 0] = lut[byte & 0x0F];
                vals[bi * 2 + 1] = lut[byte >> 4];
            }
            const res: @Vector(16, f32) = @as(@Vector(16, f32), vals) * scale_v;
            const bits: @Vector(16, u32) = @bitCast(res);
            const lsb = (bits >> sh16) & one_v;
            const rounded = (bits + bias_v + lsb) >> sh16;
            const bf16_v: @Vector(16, u16) = @truncate(rounded);
            out[g * 16 ..][0..16].* = bf16_v;
        }
    }

    inline fn findShardIdx(self: *const HostPleTable, r_u64: u64) usize {
        for (self.shards, 0..) |sd, si| {
            if (r_u64 < sd.row_start + sd.num_rows) return si;
        }
        return self.shards.len - 1;
    }

    fn gatherRowsRangeBf16(
        self: *HostPleTable,
        prev_ctx: []const u32,
        tokens: []const u32,
        out_bf16: []u16, // [tokens.len, 2048]
        start_ti: usize,
        end_ti: usize,
    ) !void {
        if (!self.active) {
            @memset(out_bf16[start_ti * N_EMBD .. end_ti * N_EMBD], 0);
            return;
        }
        const n_heads = self.hash.n_heads;
        const nsz = self.hash.ngram_size;
        var win: [ple_hash.MAX_NGRAM_SIZE]u32 = undefined;
        var rids: [ple_hash.MAX_HEADS]i64 = undefined;
        var raw_row: [PLE_ROW_BYTES]u8 = undefined;
        const has_mmap = (self.mmaps.len > 0);
        var mmap_ptrs: [ple_hash.MAX_HEADS]?*const [PLE_ROW_BYTES]u8 = undefined;

        for (start_ti..end_ti) |ti| {
            ple_hash.buildLinearWindow(prev_ctx[0 .. nsz - 1], tokens, ti, win[0..nsz]);
            self.hash.rowIdsFromWindow(win[0..nsz], rids[0..n_heads]);

            if (has_mmap) {
                // Issue software prefetches for all 16 heads up front for 16-way DRAM MLP!
                for (0..n_heads) |h| {
                    const rid = rids[h];
                    mmap_ptrs[h] = null;
                    if (rid < 0 or @as(u64, @intCast(rid)) >= self.total_rows) continue;
                    const r_u64: u64 = @intCast(rid);
                    const sd = self.shards[self.findShardIdx(r_u64)];
                    const off: usize = @intCast(sd.file_offset + (r_u64 - sd.row_start) * PLE_ROW_BYTES);
                    if (self.mmaps[sd.file_idx].ptr) |base_p| {
                        if (off + PLE_ROW_BYTES <= self.mmaps[sd.file_idx].len) {
                            const p: *const [PLE_ROW_BYTES]u8 = @ptrCast(base_p + off);
                            @prefetch(p, .{ .rw = .read, .locality = 0 });
                            mmap_ptrs[h] = p;
                        }
                    }
                }
            }

            for (0..n_heads) |h| {
                const rid = rids[h];
                const dst_slice = out_bf16[ti * N_EMBD + h * PLE_HEAD_DIM ..][0..PLE_HEAD_DIM];
                const dst: *[PLE_HEAD_DIM]u16 = @ptrCast(dst_slice);
                if (rid < 0 or @as(u64, @intCast(rid)) >= self.total_rows) {
                    @memset(dst, 0);
                    continue;
                }
                if (has_mmap) {
                    if (mmap_ptrs[h]) |row_ptr| {
                        decodeRowBf16(row_ptr, dst);
                        continue;
                    }
                }
                const r_u64: u64 = @intCast(rid);
                // Cached path: check bounded sharded CLOCK `PleRowCache`, else `pread` + decode + insert
                if (self.row_cache) |*cache| {
                    if (cache.get(r_u64, dst_slice)) continue;
                }
                const sd = self.shards[self.findShardIdx(r_u64)];
                const off = sd.file_offset + (r_u64 - sd.row_start) * PLE_ROW_BYTES;
                self.files[sd.file_idx].readAt(off, &raw_row) catch return error.PleDiskReadFailed;
                decodeRowBf16(&raw_row, dst);
                if (self.row_cache) |*cache| {
                    cache.put(r_u64, dst_slice);
                }
            }
        }
    }

    /// Resident-only fast gather: copies raw 76-byte `L4G16M8-B128F-V2` rows directly into `out_raw`
    /// (`3.37x` less host write + PCIe DMA traffic than decoded BF16; GPU decodes in `0.06 ms`!).
    fn gatherRawRowsRange(
        self: *const HostPleTable,
        prev_ctx: []const u32,
        tokens: []const u32,
        out_raw: []u8, // [tokens.len * n_heads * PLE_ROW_BYTES]
        start_ti: usize,
        end_ti: usize,
    ) void {
        const n_heads = self.hash.n_heads;
        const nsz = self.hash.ngram_size;
        const tok_stride = n_heads * PLE_ROW_BYTES;
        if (!self.active) {
            @memset(out_raw[start_ti * tok_stride .. end_ti * tok_stride], 0);
            return;
        }
        var win: [ple_hash.MAX_NGRAM_SIZE]u32 = undefined;
        var rids: [ple_hash.MAX_HEADS]i64 = undefined;
        var mmap_ptrs: [ple_hash.MAX_HEADS]?*const [PLE_ROW_BYTES]u8 = undefined;

        for (start_ti..end_ti) |ti| {
            ple_hash.buildLinearWindow(prev_ctx[0 .. nsz - 1], tokens, ti, win[0..nsz]);
            self.hash.rowIdsFromWindow(win[0..nsz], rids[0..n_heads]);

            for (0..n_heads) |h| {
                const rid = rids[h];
                mmap_ptrs[h] = null;
                if (rid < 0 or @as(u64, @intCast(rid)) >= self.total_rows) continue;
                const r_u64: u64 = @intCast(rid);
                const sd = self.shards[self.findShardIdx(r_u64)];
                const off: usize = @intCast(sd.file_offset + (r_u64 - sd.row_start) * PLE_ROW_BYTES);
                if (self.mmaps[sd.file_idx].ptr) |base_p| {
                    if (off + PLE_ROW_BYTES <= self.mmaps[sd.file_idx].len) {
                        const p: *const [PLE_ROW_BYTES]u8 = @ptrCast(base_p + off);
                        @prefetch(p, .{ .rw = .read, .locality = 0 });
                        mmap_ptrs[h] = p;
                    }
                }
            }

            const base_dst = ti * tok_stride;
            for (0..n_heads) |h| {
                const dst = out_raw[base_dst + h * PLE_ROW_BYTES ..][0..PLE_ROW_BYTES];
                if (mmap_ptrs[h]) |p| {
                    @memcpy(dst, p);
                } else {
                    @memset(dst, 0);
                }
            }
        }
    }

    fn gatherRowsBf16(
        self: *HostPleTable,
        prev_ctx: []const u32,
        tokens: []const u32,
        out_bf16: []u16,
    ) !void {
        return self.gatherRowsRangeBf16(prev_ctx, tokens, out_bf16, 0, tokens.len);
    }
};

// ============================================================================
// Optional QuickStream VRAM Expert Streamer (when VRAM budget spills experts)
// ============================================================================

const HostLayerExperts = struct {
    gu_codes: []u8 = &.{},
    gu_mscales: []u8 = &.{},
    gu_scales: []u8 = &.{},
    dn_codes: []u8 = &.{},
    dn_mscales: []u8 = &.{},
    dn_scales: []u8 = &.{},
};

const HintExpertStreamer = struct {
    alloc: Allocator,
    dev: qs.Device,
    hc: *qs.HoldContext,
    dma_stream: qs.Stream,
    pool: qst.VramSlabPool,
    num_slots: usize,
    gu_width: MoeWidth,
    dn_width: MoeWidth,
    gu_code_stride: usize, // bytes per expert for gate_up codes
    gu_ms_stride: usize,
    gu_sc_stride: usize,
    dn_code_stride: usize,
    dn_ms_stride: usize,
    dn_sc_stride: usize,
    // 6 parallel VRAM slab arrays indexed by slot_id in [0 .. num_slots - 1]
    v_gu_codes: qs.Buffer,
    v_gu_mscales: ?qs.Buffer,
    v_gu_scales: qs.Buffer,
    v_dn_codes: qs.Buffer,
    v_dn_mscales: ?qs.Buffer,
    v_dn_scales: qs.Buffer,
    v_gu_codes_addr: u64,
    v_gu_mscales_addr: u64,
    v_gu_scales_addr: u64,
    v_dn_codes_addr: u64,
    v_dn_mscales_addr: u64,
    v_dn_scales_addr: u64,
    // Host backing arrays for all 40 layers
    host_layers: [N_LAYERS]HostLayerExperts = @splat(.{}),
    // Staging buffers for routing IDs (D2H) and mapped slot IDs (H2D)
    h_exp_ids: []i32,
    h_slot_ids: []i32,
    d_slot_ids: qs.Buffer,
    d_slot_ids_addr: u64,
    hits: u64 = 0,
    misses: u64 = 0,

    fn init(
        alloc: Allocator,
        dev: qs.Device,
        hc: *qs.HoldContext,
        gu_w: MoeWidth,
        dn_w: MoeWidth,
        num_slots: usize,
    ) !HintExpertStreamer {
        const gu_nb: usize = N_EMBD / 256; // 8
        const dn_nb: usize = FF_EXP / 256; // 2
        const gu_code_stride = (2 * FF_EXP) * gu_nb * gu_w.codeBytesPerBlock();
        const gu_ms_stride = (2 * FF_EXP) * gu_nb * gu_w.mscalesBytesPerBlock();
        const gu_sc_stride = (2 * FF_EXP) * gu_nb * @sizeOf(f32);
        const dn_code_stride = N_EMBD * dn_nb * dn_w.codeBytesPerBlock();
        const dn_ms_stride = N_EMBD * dn_nb * dn_w.mscalesBytesPerBlock();
        const dn_sc_stride = N_EMBD * dn_nb * @sizeOf(f32);
        const slab_bytes = gu_code_stride + gu_ms_stride + gu_sc_stride + dn_code_stride + dn_ms_stride + dn_sc_stride;

        var dma_stream = try dev.createStream();
        errdefer dma_stream.deinit();

        var pool = try qst.VramSlabPool.init(
            alloc,
            0,
            @intCast(slab_bytes),
            N_LAYERS,
            N_EXPERT,
            @intCast(num_slots),
        );
        errdefer pool.deinit();

        var v_gu_codes = try qs.Buffer.allocDomainWithHoldContext(dev, num_slots * gu_code_stride, .device_local, hc);
        errdefer v_gu_codes.deinit();
        var v_gu_mscales: ?qs.Buffer = if (gu_ms_stride > 0) try qs.Buffer.allocDomainWithHoldContext(dev, num_slots * gu_ms_stride, .device_local, hc) else null;
        errdefer if (v_gu_mscales) |*b| b.deinit();
        var v_gu_scales = try qs.Buffer.allocDomainWithHoldContext(dev, num_slots * gu_sc_stride, .device_local, hc);
        errdefer v_gu_scales.deinit();

        var v_dn_codes = try qs.Buffer.allocDomainWithHoldContext(dev, num_slots * dn_code_stride, .device_local, hc);
        errdefer v_dn_codes.deinit();
        var v_dn_mscales: ?qs.Buffer = if (dn_ms_stride > 0) try qs.Buffer.allocDomainWithHoldContext(dev, num_slots * dn_ms_stride, .device_local, hc) else null;
        errdefer if (v_dn_mscales) |*b| b.deinit();
        var v_dn_scales = try qs.Buffer.allocDomainWithHoldContext(dev, num_slots * dn_sc_stride, .device_local, hc);
        errdefer v_dn_scales.deinit();

        const max_pairs = PREFILL_CHUNK * K_USED;
        const h_exp_ids = try alloc.alloc(i32, max_pairs);
        errdefer alloc.free(h_exp_ids);
        const h_slot_ids = try alloc.alloc(i32, max_pairs);
        errdefer alloc.free(h_slot_ids);
        var d_slot_ids = try qs.Buffer.allocDomainWithHoldContext(dev, max_pairs * @sizeOf(i32), .device_local, hc);
        errdefer d_slot_ids.deinit();

        return .{
            .alloc = alloc,
            .dev = dev,
            .hc = hc,
            .dma_stream = dma_stream,
            .pool = pool,
            .num_slots = num_slots,
            .gu_width = gu_w,
            .dn_width = dn_w,
            .gu_code_stride = gu_code_stride,
            .gu_ms_stride = gu_ms_stride,
            .gu_sc_stride = gu_sc_stride,
            .dn_code_stride = dn_code_stride,
            .dn_ms_stride = dn_ms_stride,
            .dn_sc_stride = dn_sc_stride,
            .v_gu_codes = v_gu_codes,
            .v_gu_mscales = v_gu_mscales,
            .v_gu_scales = v_gu_scales,
            .v_dn_codes = v_dn_codes,
            .v_dn_mscales = v_dn_mscales,
            .v_dn_scales = v_dn_scales,
            .v_gu_codes_addr = try cuda.bufferDeviceAddress(v_gu_codes),
            .v_gu_mscales_addr = if (v_gu_mscales) |b| try cuda.bufferDeviceAddress(b) else 0,
            .v_gu_scales_addr = try cuda.bufferDeviceAddress(v_gu_scales),
            .v_dn_codes_addr = try cuda.bufferDeviceAddress(v_dn_codes),
            .v_dn_mscales_addr = if (v_dn_mscales) |b| try cuda.bufferDeviceAddress(b) else 0,
            .v_dn_scales_addr = try cuda.bufferDeviceAddress(v_dn_scales),
            .h_exp_ids = h_exp_ids,
            .h_slot_ids = h_slot_ids,
            .d_slot_ids = d_slot_ids,
            .d_slot_ids_addr = try cuda.bufferDeviceAddress(d_slot_ids),
        };
    }

    fn deinit(self: *HintExpertStreamer) void {
        cuda.streamSynchronize(self.dma_stream) catch {};
        self.d_slot_ids.deinit();
        self.alloc.free(self.h_slot_ids);
        self.alloc.free(self.h_exp_ids);
        for (&self.host_layers) |*hl| {
            if (hl.gu_codes.len > 0) self.alloc.free(hl.gu_codes);
            if (hl.gu_mscales.len > 0) self.alloc.free(hl.gu_mscales);
            if (hl.gu_scales.len > 0) self.alloc.free(hl.gu_scales);
            if (hl.dn_codes.len > 0) self.alloc.free(hl.dn_codes);
            if (hl.dn_mscales.len > 0) self.alloc.free(hl.dn_mscales);
            if (hl.dn_scales.len > 0) self.alloc.free(hl.dn_scales);
        }
        self.v_dn_scales.deinit();
        if (self.v_dn_mscales) |*b| b.deinit();
        self.v_dn_codes.deinit();
        self.v_gu_scales.deinit();
        if (self.v_gu_mscales) |*b| b.deinit();
        self.v_gu_codes.deinit();
        self.pool.deinit();
        self.dma_stream.deinit();
    }

    fn recordReserved(self: *const HintExpertStreamer, reserved: *memory_plan_mod.Reserved) !void {
        try reserved.add(.weights, self.v_gu_codes.len);
        if (self.v_gu_mscales) |b| try reserved.add(.weights, b.len);
        try reserved.add(.weights, self.v_gu_scales.len);
        try reserved.add(.weights, self.v_dn_codes.len);
        if (self.v_dn_mscales) |b| try reserved.add(.weights, b.len);
        try reserved.add(.weights, self.v_dn_scales.len);
        try reserved.add(.weights, self.d_slot_ids.len);
    }

    fn stageLayerExperts(
        self: *HintExpertStreamer,
        layer: usize,
        scratch_buf: qs.Buffer,
        expert_ids_off: usize,
        num_pairs: usize,
        compute_stream: qs.Stream,
    ) !u64 {
        try cuda.streamSynchronize(compute_stream);
        try scratch_buf.copyToHost(self.dma_stream, std.mem.sliceAsBytes(self.h_exp_ids[0..num_pairs]), expert_ids_off);
        try cuda.streamSynchronize(self.dma_stream);

        const hl = &self.host_layers[layer];
        const layer_base: u32 = @intCast(layer * N_EXPERT);

        // Pass 1: pin already-resident experts in this layer
        for (0..num_pairs) |p| {
            const e_i32 = self.h_exp_ids[p];
            if (e_i32 < 0 or e_i32 >= N_EXPERT) continue;
            const gid = layer_base + @as(u32, @intCast(e_i32));
            if (self.pool.lookup(gid) != null) _ = self.pool.pin(gid);
        }

        // Pass 2: acquire/evict + DMA misses
        for (0..num_pairs) |p| {
            const e_i32 = self.h_exp_ids[p];
            if (e_i32 < 0 or e_i32 >= N_EXPERT) {
                self.h_slot_ids[p] = -1;
                continue;
            }
            const e: usize = @intCast(e_i32);
            const gid = layer_base + @as(u32, @intCast(e));
            switch (try self.pool.acquireOrEvict(gid)) {
                .hit => |slot_u32| {
                    self.hits += 1;
                    self.h_slot_ids[p] = @intCast(slot_u32);
                },
                .miss_promote => |m| {
                    self.misses += 1;
                    _ = self.pool.pin(gid);
                    const slot: usize = @intCast(m.slot);
                    self.h_slot_ids[p] = @intCast(slot);
                    try cuda.copyH2DAsync(self.dma_stream, self.v_gu_codes, slot * self.gu_code_stride, hl.gu_codes[e * self.gu_code_stride ..][0..self.gu_code_stride]);
                    if (self.v_gu_mscales) |ms_buf| {
                        try cuda.copyH2DAsync(self.dma_stream, ms_buf, slot * self.gu_ms_stride, hl.gu_mscales[e * self.gu_ms_stride ..][0..self.gu_ms_stride]);
                    }
                    try cuda.copyH2DAsync(self.dma_stream, self.v_gu_scales, slot * self.gu_sc_stride, hl.gu_scales[e * self.gu_sc_stride ..][0..self.gu_sc_stride]);

                    try cuda.copyH2DAsync(self.dma_stream, self.v_dn_codes, slot * self.dn_code_stride, hl.dn_codes[e * self.dn_code_stride ..][0..self.dn_code_stride]);
                    if (self.v_dn_mscales) |ms_buf| {
                        try cuda.copyH2DAsync(self.dma_stream, ms_buf, slot * self.dn_ms_stride, hl.dn_mscales[e * self.dn_ms_stride ..][0..self.dn_ms_stride]);
                    }
                    try cuda.copyH2DAsync(self.dma_stream, self.v_dn_scales, slot * self.dn_sc_stride, hl.dn_scales[e * self.dn_sc_stride ..][0..self.dn_sc_stride]);
                },
            }
        }
        try cuda.copyH2DAsync(self.dma_stream, self.d_slot_ids, 0, std.mem.sliceAsBytes(self.h_slot_ids[0..num_pairs]));
        try cuda.streamSynchronize(self.dma_stream);
        self.pool.unpinAll();
        return self.d_slot_ids_addr;
    }
};

// ============================================================================
// Loaded Strict-IEEE HINT2–HINT8 CUDA Kernels
// ============================================================================

pub const MAX_VERIFY_T: usize = cuda_exec.MAX_VERIFY_T;
const QSA_ATTN_CHUNKS: u32 = @intCast(cuda_exec.QSA_ATTN_CHUNKS);
const QSA_IDX_BLOCK: usize = cuda_exec.QSA_IDX_BLOCK;
const GDN_STATE_FLOATS: usize = cuda_exec.GDN_STATE_FLOATS;
const GDN_STATE_BYTES: usize = cuda_exec.GDN_STATE_BYTES;

// Exact Basalt SM120 attention / thin_bf16 symbols (lifted verbatim from `cuda_prefill.zig`)
const SYM_COPY_I32: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f15copy_i32_kernelEPiPKil";
const SYM_NORM_ROPE_BF16: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f16norm_rope_kernelILb0EttEEvPKT0_llPT1_llPKflflffffffPKiNS_7kernels7RopeTabEij";
const SYM_NORM_ROPE_F32: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f16norm_rope_kernelILb0EffEEvPKT0_llPT1_llPKflflffffffPKiNS_7kernels7RopeTabEij";
const SYM_KV_APPEND_BF16: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f16kv_append_kernelItEEvPKT_S6_lPKilPtS9_PaSA_S9_S9_NS_7kernels11KvHostPoolsESC_i";
const SYM_KV_APPEND_F32: [:0]const u8 = "_ZN6basalt7prefill11prefill_a3b43_GLOBAL__N__31479d8b_10_kernels_cu_bc0b335f16kv_append_kernelIfEEvPKT_S6_lPKilPtS9_PaSA_S9_S9_NS_7kernels11KvHostPoolsESC_i";
const SYM_THIN_BF16: [:0]const u8 = "_ZN6basalt7prefill39_GLOBAL__N__6ec157b3_7_gemm_cu_cc3c054611thin_kernelILb0EEEvPKtNS1_8ThinSegsEiif";
const SYM_GDN_GATES: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__849d6199_13_gdn_prompt_cu_1d4e960a16gdn_gates_kernelILi32EEEvPKfS4_S4_PfS5_l";
const SYM_GDN_PREPARE: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__849d6199_13_gdn_prompt_cu_1d4e960a18gdn_prepare_kernelI13__nv_bfloat16Li16ELi32EEEvPKfPKT_S5_S5_S5_fiPNS1_7QkChunkEPNS1_7ControlE";
const SYM_GDN_CHUNK: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__849d6199_13_gdn_prompt_cu_1d4e960a16gdn_chunk_kernelI13__nv_bfloat16Li16ELi32ELi32EEEvPfPKfPKT_S6_PKNS1_7QkChunkEPKNS1_7ControlEPS3_i";
const SYM_GDN_CONV_HIST: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__849d6199_13_gdn_prompt_cu_1d4e960a20gdn_conv_hist_kernelI13__nv_bfloat16Li16ELi32EEEvPfPKT_l";
const SYM_IDX_APPEND_FIRST: [:0]const u8 = "_ZN6basalt7kernels8q4_flash54_GLOBAL__N__c679195e_21_native_qsa_indexer_cu_1078a3b412append_firstILb0EEEvPKfS5_fPfS6_ffffffPKiNS0_7RopeTabE";
const SYM_IDX_APPEND_BLOCKS: [:0]const u8 = "_ZN6basalt7kernels8q4_flash54_GLOBAL__N__c679195e_21_native_qsa_indexer_cu_1078a3b413append_blocksILb0EEEvPKflliS5_fS5_S5_PfiPillffffffPKiNS0_7RopeTabE";
const SYM_IDX_APPEND_TAIL: [:0]const u8 = "_ZN6basalt7kernels8q4_flash54_GLOBAL__N__c679195e_21_native_qsa_indexer_cu_1078a3b411append_tailEPKfllPf";
const SYM_BLOCK_SCORES_BF16: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3124block_scores_bf16_kernelEPKflS3_PKilllPf";
const SYM_BLOCK_SCORES_TAIL: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3124block_scores_tail_kernelEPKfS3_PKilPf";
const SYM_PART_TOPK: [:0]const u8 = "_ZN6basalt7kernels49_GLOBAL__N__12403a67_16_qsa_topk_part_cu_a5f14ecc16partition_kernelEPKfPKilliPmPi";
const SYM_MERGE_FAN_CONT: [:0]const u8 = "_ZN6basalt7kernels49_GLOBAL__N__12403a67_16_qsa_topk_part_cu_a5f14ecc12merge_kernelILi33ELb0EEEvPKiliiiPmPi";
const SYM_MERGE_FEW_LAST: [:0]const u8 = "_ZN6basalt7kernels49_GLOBAL__N__12403a67_16_qsa_topk_part_cu_a5f14ecc12merge_kernelILi15ELb1EEEvPKiliiiPmPi";
const SYM_MERGE_FAN_LAST: [:0]const u8 = "_ZN6basalt7kernels49_GLOBAL__N__12403a67_16_qsa_topk_part_cu_a5f14ecc12merge_kernelILi33ELb1EEEvPKiliiiPmPi";
const SYM_UNION: [:0]const u8 = "_ZN6basalt7kernels52_GLOBAL__N__f91cbfd3_19_qsa_prompt_union_cu_7f3d784712union_kernelEPKiS3_iiiPNS1_9UnionTileE";
const SYM_UNION_ATTN: [:0]const u8 = "_ZN6basalt7kernels52_GLOBAL__N__f91cbfd3_19_qsa_prompt_union_cu_7f3d784717union_attn_kernelILb1ELb1ELb1EEEvPKvNS0_12QsaAttnPoolsEPKNS1_9UnionTileEiiiPfS4_PtNS1_4RowQE";
const SYM_SPLIT_D: [:0]const u8 = "_ZN6basalt7kernels52_GLOBAL__N__f91cbfd3_19_qsa_prompt_union_cu_7f3d784714split_d_kernelILb1ELb1ELb1EEEvPKvNS0_12QsaAttnPoolsEPKiS7_iPKNS1_9UnionTileEiiiPfS4_PtNS1_4RowQE";

// SM120 Decode / Verify / Commit / Sampler / MTP Draft Attention symbols (lifted verbatim from `cuda_executor.zig` / `cuda_mtp.zig`)
const SYM_GDN_GATES_WIN: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__b050d4ec_13_gdn_window_cu_d7c0359712gates_kernelILi8EEEvNS0_10DecRecArgsEiPf";
const SYM_GDN_SEG_CONV_8: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__b050d4ec_13_gdn_window_cu_d7c0359715seg_conv_kernelILi8EEEvNS0_10DecRecArgsEPKNS0_6SegRowEmPKNS0_6SegDstEmmPKfi";
const SYM_GDN_REC_SPLIT_8: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__b050d4ec_13_gdn_window_cu_d7c0359720rec_split_seg_kernelILi8EEEvNS0_10DecRecArgsEPKNS0_6SegRowEmPKNS0_6SegDstEmmPKfi";
const SYM_QSA_IDX_POST: [:0]const u8 = "_ZN6basalt7kernels8q4_flash49_GLOBAL__N__47cefc46_16_qsa_dec_fused_cu_c020f1b115idx_post_kernelILb0EEEvNS0_12QsaDecKvPostENS0_11QsaDecQPostEiiiiiNS2_8RopeArgsE";
const SYM_QSA_BS_1: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3122block_scores_rg_kernelILi1ELi0EEEvPKflS4_S4_PKiilPfi";
const SYM_QSA_BS_2: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3122block_scores_rg_kernelILi2ELi0EEEvPKflS4_S4_PKiilPfi";
const SYM_QSA_BS_4: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3122block_scores_rg_kernelILi4ELi0EEEvPKflS4_S4_PKiilPfi";
const SYM_QSA_BS_4X4: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3122block_scores_rg_kernelILi4ELi4EEEvPKflS4_S4_PKiilPfi";
const SYM_QSA_TOPK_CLUSTER: [:0]const u8 = "_ZN6basalt7kernels46_GLOBAL__N__ec37f70b_13_qsa_select_cu_8b384e3125block_topk_cluster_kernelILi8EEEvPKfPKillPi";
const SYM_QSA_KV_POST: [:0]const u8 = "_ZN6basalt7kernels8q4_flash49_GLOBAL__N__47cefc46_16_qsa_dec_fused_cu_c020f1b114kv_post_kernelILb0ELb1EEEvNS0_12QsaDecKvPostEiiiNS2_8RopeArgsE";
const SYM_QSA_Q_POST: [:0]const u8 = "_ZN6basalt7kernels8q4_flash49_GLOBAL__N__47cefc46_16_qsa_dec_fused_cu_c020f1b113q_post_kernelILb0EEEvNS0_11QsaDecQPostEiiiNS2_8RopeArgsE";
const SYM_QSA_VERIFY_ATTN_1: [:0]const u8 = "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede11verify_attnILi1ELi8ELi4ELb0EEEvNS2_8AttnArgsE";
const SYM_QSA_VERIFY_ATTN_WIDE: [:0]const u8 = "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede11verify_attnILi2ELi4ELi1ELb0EEEvNS2_8AttnArgsE";
const SYM_QSA_VERIFY_ATTN_MERGE: [:0]const u8 = "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede17verify_attn_mergeILb0EEEvNS2_8AttnArgsE";
const SYM_SAMPLER_GREEDY_CLUSTER: [:0]const u8 = "_ZN6basalt7kernels43_GLOBAL__N__76ec4c2a_10_sampler_cu_ba63258429sampler_greedy_cluster_kernelEPKfiPi";
const SYM_SAMPLER_GREEDY_TOP_PROB: [:0]const u8 = "_ZN6basalt7kernels43_GLOBAL__N__76ec4c2a_10_sampler_cu_ba63258438sampler_greedy_top_prob_cluster_kernelEPKfiPKiPiPf";
const SYM_SAMPLER_SORT: [:0]const u8 = "_ZN6basalt7kernels43_GLOBAL__N__76ec4c2a_10_sampler_cu_ba63258419sampler_sort_kernelEPKfiPKiiNS0_13SamplerParamsEiiP4int2PjPiS5_iPfPKS6_";
const SYM_SAMPLER_ONE_BLOCK: [:0]const u8 = "_ZN6basalt7kernels43_GLOBAL__N__76ec4c2a_10_sampler_cu_ba63258424sampler_one_block_kernelEPKfiPKiiNS0_13SamplerParamsEPiS5_iPf";
const SYM_GDN_COMMIT_BEGIN: [:0]const u8 = "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad23gdn_commit_begin_kernelEPNS0_9CommitCtlEPKiPVj";
const SYM_GDN_COMMIT_LAYERS: [:0]const u8 = "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad28gdn_commit_layers_dyn_kernelILi8EEEvNS0_15GdnCommitLayersEiPNS0_9CommitCtlE";
const SYM_QSA_COMMIT_LAYERS: [:0]const u8 = "_ZN6basalt7kernels8q4_flash54_GLOBAL__N__c679195e_21_native_qsa_indexer_cu_1078a3b413commit_layersILb0EEEvNS0_15QsaCommitLayersEffffffPKiNS0_7RopeTabE";
const SYM_MTP_STAGE: [:0]const u8 = "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad16mtp_stage_kernelENS1_12MtpStageArgsE";
const SYM_MTP_STEP_END: [:0]const u8 = "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad19mtp_step_end_kernelEPKiS3_PiS4_iPKfPfNS1_11StepEndCondEiS3_S6_";
const SYM_WINDOW_IDS: [:0]const u8 = "_ZN6basalt7kernels50_GLOBAL__N__8c1080e5_17_verify_kernels_cu_ed7ccfad17window_ids_kernelEPiiS2_x";
const SYM_DRAFT_ATTN_CHUNK: [:0]const u8 = "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede16draft_attn_chunkENS2_8AttnArgsE";
const SYM_DRAFT_MERGE: [:0]const u8 = "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__d48d7388_15_qsa_dec_attn_cu_393adede11draft_mergeENS2_8AttnArgsE";

pub const Sm120DecodeKernels = struct {
    kv_append_f32: qs.Pipeline,
    gdn_gates_win: qs.Pipeline,
    gdn_seg_conv_8: qs.Pipeline,
    gdn_rec_split_8: qs.Pipeline,
    qsa_idx_post: qs.Pipeline,
    qsa_bs_1: qs.Pipeline,
    qsa_bs_2: qs.Pipeline,
    qsa_bs_4: qs.Pipeline,
    qsa_bs_4x4: qs.Pipeline,
    qsa_topk_cluster: qs.Pipeline,
    qsa_kv_post: qs.Pipeline,
    qsa_q_post: qs.Pipeline,
    qsa_verify_attn_1: qs.Pipeline,
    qsa_verify_attn_wide: qs.Pipeline,
    qsa_verify_attn_merge: qs.Pipeline,
    sampler_greedy_cluster: qs.Pipeline,
    sampler_greedy_top_prob: qs.Pipeline,
    sampler_sort: qs.Pipeline,
    sampler_one_block: qs.Pipeline,
    gdn_commit_begin: qs.Pipeline,
    gdn_commit_layers: qs.Pipeline,
    qsa_commit_layers: qs.Pipeline,
    mtp_stage: qs.Pipeline,
    mtp_step_end: qs.Pipeline,
    window_ids: qs.Pipeline,
    draft_attn_chunk: qs.Pipeline,
    draft_merge: qs.Pipeline,

    fn initFromCache(cache: *HintKernels.HintCubinCache, dev: qs.Device, gpa: Allocator) !Sm120DecodeKernels {
        var loaded: std.ArrayListUnmanaged(qs.Pipeline) = .empty;
        defer loaded.deinit(gpa);
        errdefer for (loaded.items) |*p| p.deinit();

        const loadA = struct {
            fn f(c: *HintKernels.HintCubinCache, list: *std.ArrayListUnmanaged(qs.Pipeline), d: qs.Device, a: Allocator, fname: []const u8, sym: [:0]const u8, attrs: cuda.LaunchAttrs) !qs.Pipeline {
                const bytes = try c.get(fname);
                var p = try cuda_exec.Kernels.loadFromBytes(d, bytes, sym, attrs);
                errdefer p.deinit();
                try list.append(a, p);
                return p;
            }
        }.f;
        const plain: cuda.LaunchAttrs = .{};
        const pdl: cuda.LaunchAttrs = .{ .programmatic_dependent_launch = true };
        const cluster8_pdl: cuda.LaunchAttrs = .{ .cluster_dim = .{ 8, 1, 1 }, .programmatic_dependent_launch = true };

        return .{
            .kv_append_f32 = try loadA(cache, &loaded, dev, gpa, "kernels.cubin", SYM_KV_APPEND_F32, plain),
            .gdn_gates_win = try loadA(cache, &loaded, dev, gpa, "gdn_window.cubin", SYM_GDN_GATES_WIN, pdl),
            .gdn_seg_conv_8 = try loadA(cache, &loaded, dev, gpa, "gdn_window.cubin", SYM_GDN_SEG_CONV_8, pdl),
            .gdn_rec_split_8 = try loadA(cache, &loaded, dev, gpa, "gdn_window.cubin", SYM_GDN_REC_SPLIT_8, pdl),
            .qsa_idx_post = try loadA(cache, &loaded, dev, gpa, "qsa_dec_fused.cubin", SYM_QSA_IDX_POST, pdl),
            .qsa_bs_1 = try loadA(cache, &loaded, dev, gpa, "qsa_select.cubin", SYM_QSA_BS_1, pdl),
            .qsa_bs_2 = try loadA(cache, &loaded, dev, gpa, "qsa_select.cubin", SYM_QSA_BS_2, pdl),
            .qsa_bs_4 = try loadA(cache, &loaded, dev, gpa, "qsa_select.cubin", SYM_QSA_BS_4, pdl),
            .qsa_bs_4x4 = try loadA(cache, &loaded, dev, gpa, "qsa_select.cubin", SYM_QSA_BS_4X4, pdl),
            .qsa_topk_cluster = try loadA(cache, &loaded, dev, gpa, "qsa_select.cubin", SYM_QSA_TOPK_CLUSTER, cluster8_pdl),
            .qsa_kv_post = try loadA(cache, &loaded, dev, gpa, "qsa_dec_fused.cubin", SYM_QSA_KV_POST, plain),
            .qsa_q_post = try loadA(cache, &loaded, dev, gpa, "qsa_dec_fused.cubin", SYM_QSA_Q_POST, plain),
            .qsa_verify_attn_1 = try loadA(cache, &loaded, dev, gpa, "qsa_dec_attn.cubin", SYM_QSA_VERIFY_ATTN_1, pdl),
            .qsa_verify_attn_wide = try loadA(cache, &loaded, dev, gpa, "qsa_dec_attn.cubin", SYM_QSA_VERIFY_ATTN_WIDE, pdl),
            .qsa_verify_attn_merge = try loadA(cache, &loaded, dev, gpa, "qsa_dec_attn.cubin", SYM_QSA_VERIFY_ATTN_MERGE, pdl),
            .sampler_greedy_cluster = try loadA(cache, &loaded, dev, gpa, "sampler.cubin", SYM_SAMPLER_GREEDY_CLUSTER, cluster8_pdl),
            .sampler_greedy_top_prob = try loadA(cache, &loaded, dev, gpa, "sampler.cubin", SYM_SAMPLER_GREEDY_TOP_PROB, cluster8_pdl),
            .sampler_sort = try loadA(cache, &loaded, dev, gpa, "sampler.cubin", SYM_SAMPLER_SORT, plain),
            .sampler_one_block = try loadA(cache, &loaded, dev, gpa, "sampler.cubin", SYM_SAMPLER_ONE_BLOCK, plain),
            .gdn_commit_begin = try loadA(cache, &loaded, dev, gpa, "verify_kernels.cubin", SYM_GDN_COMMIT_BEGIN, plain),
            .gdn_commit_layers = try loadA(cache, &loaded, dev, gpa, "verify_kernels.cubin", SYM_GDN_COMMIT_LAYERS, plain),
            .qsa_commit_layers = try loadA(cache, &loaded, dev, gpa, "native_qsa_indexer.cubin", SYM_QSA_COMMIT_LAYERS, plain),
            .mtp_stage = try loadA(cache, &loaded, dev, gpa, "verify_kernels.cubin", SYM_MTP_STAGE, plain),
            .mtp_step_end = try loadA(cache, &loaded, dev, gpa, "verify_kernels.cubin", SYM_MTP_STEP_END, plain),
            .window_ids = try loadA(cache, &loaded, dev, gpa, "verify_kernels.cubin", SYM_WINDOW_IDS, plain),
            .draft_attn_chunk = try loadA(cache, &loaded, dev, gpa, "qsa_dec_attn.cubin", SYM_DRAFT_ATTN_CHUNK, pdl),
            .draft_merge = try loadA(cache, &loaded, dev, gpa, "qsa_dec_attn.cubin", SYM_DRAFT_MERGE, pdl),
        };
    }

    fn deinit(self: *Sm120DecodeKernels) void {
        inline for (comptime std.meta.fieldNames(Sm120DecodeKernels)) |name| {
            @field(self, name).deinit();
        }
    }
};

pub const Sm120AttnKernels = struct {
    copy_i32: qs.Pipeline,
    norm_rope_bf16: qs.Pipeline,
    norm_rope_f32: qs.Pipeline,
    kv_append_bf16: qs.Pipeline,
    thin_bf16: qs.Pipeline,
    gdn_gates: qs.Pipeline,
    gdn_prepare: qs.Pipeline,
    gdn_chunk: qs.Pipeline,
    gdn_conv_hist: qs.Pipeline,
    idx_append_first: qs.Pipeline,
    idx_append_blocks: qs.Pipeline,
    idx_append_tail: qs.Pipeline,
    block_scores_bf16: qs.Pipeline,
    block_scores_tail: qs.Pipeline,
    part_topk: qs.Pipeline,
    merge_fan_cont: qs.Pipeline,
    merge_few_last: qs.Pipeline,
    merge_fan_last: qs.Pipeline,
    union_k: qs.Pipeline,
    union_attn: qs.Pipeline,
    split_d: qs.Pipeline,
    dec: ?Sm120DecodeKernels = null,
    dir_owned: []u8 = &.{},

    fn initFromDir(dev: qs.Device, gpa: Allocator, dir: []const u8) !Sm120AttnKernels {
        var cache = try HintKernels.HintCubinCache.init(dev, gpa, dir);
        defer cache.deinit();

        var loaded: std.ArrayListUnmanaged(qs.Pipeline) = .empty;
        defer loaded.deinit(gpa);
        errdefer for (loaded.items) |*p| p.deinit();

        const load = struct {
            fn f(c: *HintKernels.HintCubinCache, list: *std.ArrayListUnmanaged(qs.Pipeline), d: qs.Device, a: Allocator, fname: []const u8, sym: [:0]const u8) !qs.Pipeline {
                const bytes = try c.get(fname);
                var p = try HintKernels.loadFromBytes(d, bytes, sym);
                errdefer p.deinit();
                try list.append(a, p);
                return p;
            }
        }.f;

        var k: Sm120AttnKernels = .{
            .copy_i32 = try load(&cache, &loaded, dev, gpa, "kernels.cubin", SYM_COPY_I32),
            .norm_rope_bf16 = try load(&cache, &loaded, dev, gpa, "kernels.cubin", SYM_NORM_ROPE_BF16),
            .norm_rope_f32 = try load(&cache, &loaded, dev, gpa, "kernels.cubin", SYM_NORM_ROPE_F32),
            .kv_append_bf16 = try load(&cache, &loaded, dev, gpa, "kernels.cubin", SYM_KV_APPEND_BF16),
            .thin_bf16 = try load(&cache, &loaded, dev, gpa, "gemm.cubin", SYM_THIN_BF16),
            .gdn_gates = try load(&cache, &loaded, dev, gpa, "gdn_prompt.cubin", SYM_GDN_GATES),
            .gdn_prepare = try load(&cache, &loaded, dev, gpa, "gdn_prompt.cubin", SYM_GDN_PREPARE),
            .gdn_chunk = try load(&cache, &loaded, dev, gpa, "gdn_prompt.cubin", SYM_GDN_CHUNK),
            .gdn_conv_hist = try load(&cache, &loaded, dev, gpa, "gdn_prompt.cubin", SYM_GDN_CONV_HIST),
            .idx_append_first = try load(&cache, &loaded, dev, gpa, "native_qsa_indexer.cubin", SYM_IDX_APPEND_FIRST),
            .idx_append_blocks = try load(&cache, &loaded, dev, gpa, "native_qsa_indexer.cubin", SYM_IDX_APPEND_BLOCKS),
            .idx_append_tail = try load(&cache, &loaded, dev, gpa, "native_qsa_indexer.cubin", SYM_IDX_APPEND_TAIL),
            .block_scores_bf16 = try load(&cache, &loaded, dev, gpa, "qsa_select.cubin", SYM_BLOCK_SCORES_BF16),
            .block_scores_tail = try load(&cache, &loaded, dev, gpa, "qsa_select.cubin", SYM_BLOCK_SCORES_TAIL),
            .part_topk = try load(&cache, &loaded, dev, gpa, "qsa_topk_part.cubin", SYM_PART_TOPK),
            .merge_fan_cont = try load(&cache, &loaded, dev, gpa, "qsa_topk_part.cubin", SYM_MERGE_FAN_CONT),
            .merge_few_last = try load(&cache, &loaded, dev, gpa, "qsa_topk_part.cubin", SYM_MERGE_FEW_LAST),
            .merge_fan_last = try load(&cache, &loaded, dev, gpa, "qsa_topk_part.cubin", SYM_MERGE_FAN_LAST),
            .union_k = try load(&cache, &loaded, dev, gpa, "qsa_prompt_union.cubin", SYM_UNION),
            .union_attn = try load(&cache, &loaded, dev, gpa, "qsa_prompt_union.cubin", SYM_UNION_ATTN),
            .split_d = try load(&cache, &loaded, dev, gpa, "qsa_prompt_union.cubin", SYM_SPLIT_D),
            .dec = null,
        };
        try cuda.setKernelLaunchAttrs(k.split_d, .{ .programmatic_dependent_launch = true });
        k.dec = Sm120DecodeKernels.initFromCache(&cache, dev, gpa) catch null;
        k.dir_owned = try gpa.dupe(u8, dir);
        return k;
    }

    fn initOpt(dev: qs.Device, gpa: Allocator, hint_cubin_dir: []const u8) ?Sm120AttnKernels {
        if (std.c.getenv("QS_CUDA_HINT_DISABLE_SM120_ATTN")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return null;
        }
        if (initFromDir(dev, gpa, hint_cubin_dir)) |k| return k else |_| {}
        if (std.c.getenv("QWEN4_CUDA_CUBIN_DIR")) |env_z| {
            const base = std.mem.span(env_z);
            if (base.len > 0) {
                if (initFromDir(dev, gpa, base)) |k| return k else |_| {}
                const subs = [_][]const u8{ "sm_120a", "sm_120", "sm_121a", "sm_121" };
                for (subs) |sub| {
                    const cand = std.fs.path.join(gpa, &.{ base, sub }) catch continue;
                    defer gpa.free(cand);
                    if (initFromDir(dev, gpa, cand)) |k| return k else |_| {}
                }
            }
        }
        return null;
    }

    fn deinit(self: *Sm120AttnKernels, gpa: Allocator) void {
        if (self.dir_owned.len > 0) gpa.free(self.dir_owned);
        self.dir_owned = &.{};
        if (self.dec) |*d| d.deinit();
        inline for (comptime std.meta.fieldNames(Sm120AttnKernels)) |name| {
            if (!comptime (std.mem.eql(u8, name, "dec") or std.mem.eql(u8, name, "dir_owned"))) {
                @field(self, name).deinit();
            }
        }
    }
};

pub const HintKernels = struct {
    fwht_f32: qs.Pipeline,
    fwht_bf16: qs.Pipeline,
    fwht_f16: qs.Pipeline,
    dense_gemv: [4]qs.Pipeline, // b4, b5, b6, b8 (f32)
    dense_gemv_r16_w4: qs.Pipeline, // b4 (f32, 16 rows/CTA 4x LUT-amortized)
    dense_gemv_v8_w4: qs.Pipeline, // b4 (f32, 8 warps/CTA SMEM-sx + __reduce_add_sync)
    dense_gemv_v8_w8: qs.Pipeline, // b8 (f32, 8 warps/CTA SMEM-sx + __reduce_add_sync)
    dense_lmhead_w4: qs.Pipeline, // b4 (f32, persistent 2-wave SMEM-sx + __ldcs)
    dense_lmhead_w8: qs.Pipeline, // b8 (f32, persistent 2-wave SMEM-sx + __ldcs)
    lmhead_pack_1b: [4]qs.Pipeline, // b4, b5, b6, b8 -> 1-bit sign + block alpha
    lmhead_x_bplanes: qs.Pipeline,
    lmhead_screen_1b_p2: [MAX_VERIFY_T]qs.Pipeline,
    lmhead_screen_1b_p3: [MAX_VERIFY_T]qs.Pipeline,
    lmhead_screen_1b_mtp_t0_p3: qs.Pipeline,
    lmhead_select_global: qs.Pipeline,
    lmhead_refine: [4]qs.Pipeline, // b4, b5, b6, b8 exact 0-ULP candidate refine
    lmhead_cand_argmax: qs.Pipeline,
    lmhead_cand_top_prob: qs.Pipeline,
    lmhead_cand_sampler_topk: qs.Pipeline,
    dense_gemv_smalln: [4]qs.Pipeline, // b4, b5, b6, b8 (f32, K-cooperative for N <= 640)
    dense_gemv_smalln_dual: [4]qs.Pipeline, // b4, b5, b6, b8 (f32, fused dual N <= 640)
    dense_gemv_mapped: [4]qs.Pipeline, // b4, b5, b6, b8 (f32, M=1 mapped shortlist rows for MTP head)
    dense_gemv_bf16: [4]qs.Pipeline, // b4, b5, b6, b8 (bf16)
    dense_verify_tc: [4]qs.Pipeline, // b4, b5, b6, b8 (f32, M=2..8 mma.sync.m16n8k32, 32 rows/CTA)
    dense_verify_tc_ks2: [4]qs.Pipeline, // b4, b5, b6, b8 (f32, M=2..8 mma.sync.m16n8k32, 16 rows/CTA K-split 2)
    dense_verify_tc_bf16: [4]qs.Pipeline, // b4, b5, b6, b8 (bf16, M=2..8 mma.sync.m16n8k32, 32 rows/CTA)
    dense_gemm_tc: [4]qs.Pipeline,
    dense_gemm_tc_bf16: [4]qs.Pipeline,
    dense_gemm_tc128: [4]qs.Pipeline,
    dense_gemm_tc128_bf16: [4]qs.Pipeline,
    dense_gemm_tc64_w4: qs.Pipeline,
    dense_gemm_tc64_w4_bf16: qs.Pipeline,
    dense_gemm_tc64_w8: qs.Pipeline,
    dense_gemm_tc64_w8_bf16: qs.Pipeline,
    dense_gemm_tc64m_w4: qs.Pipeline,
    dense_gemm_tc64m_w4_bf16: qs.Pipeline,
    dense_gemm_tc64m_w8: qs.Pipeline,
    dense_gemm_tc64m_w8_bf16: qs.Pipeline,
    dense_gemm_tc256n_w4: qs.Pipeline,
    dense_gemm_tc256n_w8: qs.Pipeline,
    unpack_w4_to_i8: qs.Pipeline,
    unpack_w5_to_i8: qs.Pipeline,
    dense_imma_qt_ks1_w4_bf16: qs.Pipeline,
    dense_imma_qt_ks1_w8_bf16: qs.Pipeline,
    hc_down_imma_sk8_w4: qs.Pipeline,
    hc_down_imma_sk8_w5: qs.Pipeline,
    hc_down_imma_sk8_w8: qs.Pipeline,
    hc_silu_up_sk8_w4_bf16: qs.Pipeline,
    hc_silu_up_sk8_w5_bf16: qs.Pipeline,
    hc_silu_up_sk8_w8_bf16: qs.Pipeline,
    hc_silu_up_mix_sk8_w4: qs.Pipeline,
    hc_silu_up_mix_sk8_w8: qs.Pipeline,
    hc_silu_up_mix_fwht_cluster_sk8_w4: qs.Pipeline,
    hc_silu_up_mix_fwht_cluster_sk8_w8: qs.Pipeline,
    init_bf16_sig_lut: qs.Pipeline,
    hc_red_silu_fwht_sk8: qs.Pipeline,
    hc_up_mix_fwht_a128_w4: qs.Pipeline,
    hc_up_mix_fwht_a128_w5: qs.Pipeline,
    hc_up_mix_fwht_a128_w8: qs.Pipeline,
    hc_silu_up_w4_bf16: qs.Pipeline,
    hc_silu_up_w8_bf16: qs.Pipeline,
    dense_imma_qt_ks2_w4: qs.Pipeline,
    dense_imma_qt_ks2_w8: qs.Pipeline,
    dense_imma_qt_ks4_w4: qs.Pipeline,
    dense_imma_qt_ks4_w5: qs.Pipeline,
    dense_imma_qt_ks4_w8: qs.Pipeline,
    dense_imma_qt_ks8_w4: qs.Pipeline,
    dense_imma_qt_ks8_w5: qs.Pipeline,
    dense_imma_qt_ks8_w8: qs.Pipeline,
    dense_imma_qt_ks16_w4: qs.Pipeline,
    dense_imma_qt_ks16_w5: qs.Pipeline,
    dense_imma_qt_ks16_w8: qs.Pipeline,
    dense_imma_qt_ks8_dual_w4: qs.Pipeline,
    dense_imma_qt_ks8_dual_w8: qs.Pipeline,
    dense_imma_qt_cl2_dual_w8: qs.Pipeline,
    hc_up_mix_fwht_rbf16: [4]qs.Pipeline, // b4, b5, b6, b8
    hc_up_mix_fwht_verify: [4]qs.Pipeline, // b4, b5, b6, b8
    dense_gemm_wmma: [4]qs.Pipeline,
    moe_group_small: qs.Pipeline,
    moe_gemv: [6]qs.Pipeline, // b2, b3, b4, b5, b6, b8
    moe_gemv_grouped: [6]qs.Pipeline, // b2, b3, b4, b5, b6, b8
    moe_gemv_grouped_r8_w4: qs.Pipeline, // b4 (f32, 8 rows/CTA 2x LUT-amortized)
    moe_imma_qt_w2: qs.Pipeline,
    moe_imma_qt_w3: qs.Pipeline,
    moe_imma_qt_w4: qs.Pipeline,
    moe_imma_qt_w8: qs.Pipeline,
    moe_coal_w2_k2048: qs.Pipeline,
    moe_coal_w2_k512: qs.Pipeline,
    moe_coal_w4_k2048: qs.Pipeline,
    moe_coal_w4_k512: qs.Pipeline,
    unpack_w2_to_i8: qs.Pipeline,
    moe_verify_tc: [6]qs.Pipeline, // b2, b3, b4, b5, b6, b8 (f32, M=2..8 mma.sync.m16n8k32)
    moe_gemm_tc: [6]qs.Pipeline,
    moe_gemm_tc128_bf16: [6]qs.Pipeline,
    moe_gemm_tc64m_w2_bf16: qs.Pipeline,
    moe_gemm_tc64m_w3_bf16: qs.Pipeline,
    moe_gemm_tc64m_w4_bf16: qs.Pipeline,
    moe_gemm_tc64m_w8_bf16: qs.Pipeline,
    moe_gemm_wmma: [6]qs.Pipeline,
    embed_broadcast: qs.Pipeline,
    embed_lookup_broadcast_f32: qs.Pipeline,
    embed_lookup_broadcast_bf16: qs.Pipeline,
    hc_write_norm: qs.Pipeline,
    hc_write_norm_fwht_inj_bf16: qs.Pipeline,
    moe_combine_hc_write_norm_fwht_inj_bf16: qs.Pipeline,
    hc_write_norm_fwht_inj_rbf16: qs.Pipeline,
    hc_read_rbf16_1024: qs.Pipeline,
    moe_combine_hc_read_rbf16_1024: qs.Pipeline,
    hc_inj_finalize: qs.Pipeline,
    hc_silu_scale: qs.Pipeline,
    hc_silu_scale_fwht_f32: qs.Pipeline,
    hc_mix: qs.Pipeline,
    hc_mix_fwht_bf16: qs.Pipeline,
    hc_mix_fwht_rbf16: qs.Pipeline,
    hc_inject: qs.Pipeline,
    hc_write: qs.Pipeline,
    hc_write_rbf16: qs.Pipeline,
    ple_gate_gv_norm: qs.Pipeline,
    ple_gate_gv_norm_rbf16: qs.Pipeline,
    ple_dilated_conv_add: qs.Pipeline,
    ple_dilated_conv_add_verify: qs.Pipeline,
    ple_dilated_conv_add_par: qs.Pipeline,
    ple_dilated_conv_add_par_rbf16: qs.Pipeline,
    ple_conv_hist_update: qs.Pipeline,
    ple_decode_packed_bf16: qs.Pipeline,
    copy_indexed_f32: qs.Pipeline,
    mtp_pre_fc_norm: qs.Pipeline,
    mtp_pre_fc_norm_fwht: qs.Pipeline,
    mtp_combine_r: qs.Pipeline,
    bf16_linear: qs.Pipeline,
    bf16_router_sg: qs.Pipeline,
    bf16_linear_tiled: qs.Pipeline,
    f32_to_bf16: qs.Pipeline,
    bf16_to_f32: qs.Pipeline,
    split_idx_qk: qs.Pipeline,
    gdn_conv1d_silu: qs.Pipeline,
    gdn_qk_norm: qs.Pipeline,
    gdn_recurrence: qs.Pipeline,
    gdn_out_norm_bf16: qs.Pipeline,
    gdn_out_norm_fwht_bf16: qs.Pipeline,
    gdn_out_norm_fwht_f32: qs.Pipeline,
    qsa_prep_q: qs.Pipeline,
    qsa_prep_kv_int8: qs.Pipeline,
    qsa_prep_idx_q: qs.Pipeline,
    qsa_pool_k: qs.Pipeline,
    qsa_update_tail: qs.Pipeline,
    qsa_block_scores: qs.Pipeline,
    qsa_topk512: qs.Pipeline,
    qsa_attn_gate_int8: qs.Pipeline,
    qsa_verify_attn_merge_fwht: qs.Pipeline,
    qsa_draft_merge_fwht: qs.Pipeline,
    repack_b8_to_b4: qs.Pipeline,
    moe_router_topk8: qs.Pipeline,
    moe_router_topk8_group: qs.Pipeline,
    moe_plan_tiles: qs.Pipeline,
    moe_plan_tiles_128: qs.Pipeline,
    moe_hist_64: qs.Pipeline,
    moe_scan_tiles_128: qs.Pipeline,
    moe_scan_tiles_64: qs.Pipeline,
    moe_scatter_64: qs.Pipeline,
    swiglu_fwht_quant: qs.Pipeline,
    swiglu_fwht_quant_bf16: qs.Pipeline,
    moe_combine: qs.Pipeline,
    moe_combine_bf16: qs.Pipeline,
    moe_combine_bf16_out: qs.Pipeline,
    moe_combine_bf16_out_gather: qs.Pipeline,
    argmax_stage1: qs.Pipeline,
    argmax_stage2: qs.Pipeline,

    const HintCubinCache = struct {
        gpa: Allocator,
        dir: []const u8,
        verified: ?cuda_exec.Kernels.CubinCache = null,
        map: std.StringHashMapUnmanaged([]u8) = .empty,

        fn init(dev: qs.Device, gpa: Allocator, dir: []const u8) !HintCubinCache {
            // When build-time embedded manifests are present (`-Dprecompile-cuda=true`), fail closed
            // through `cuda_exec.Kernels.CubinCache` so every HINT2-8 and Basalt attention `.cubin`
            // is SHA-256 verified against the embedded build-time `cubin.manifest`.
            if (qwen4_cuda.cubin_manifest.embedded_manifests.len > 0) {
                return .{
                    .gpa = gpa,
                    .dir = dir,
                    .verified = try cuda_exec.Kernels.CubinCache.init(dev, gpa, dir),
                };
            }
            // Developer builds (`-Dprecompile-cuda=false`): verify if `cubin.manifest` exists and
            // passes reference verification; otherwise allow `--hint-only` cubin directories.
            if (cuda_exec.Kernels.CubinCache.init(dev, gpa, dir)) |vc| {
                return .{ .gpa = gpa, .dir = dir, .verified = vc };
            } else |_| {}
            return .{ .gpa = gpa, .dir = dir };
        }

        fn deinit(self: *HintCubinCache) void {
            if (self.verified) |*vc| vc.deinit();
            var it = self.map.iterator();
            while (it.next()) |e| {
                self.gpa.free(e.key_ptr.*);
                self.gpa.free(e.value_ptr.*);
            }
            self.map.deinit(self.gpa);
        }

        fn get(self: *HintCubinCache, file_name: []const u8) ![]const u8 {
            if (self.verified) |*vc| return vc.get(file_name);
            if (self.map.get(file_name)) |b| return b;
            const path = try std.fs.path.join(self.gpa, &.{ self.dir, file_name });
            defer self.gpa.free(path);
            const bytes = cuda_exec.readEntireFileAlloc(self.gpa, path) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.WeightsUnreadable,
            };
            errdefer self.gpa.free(bytes);
            if (bytes.len < 4 or !std.mem.eql(u8, bytes[0..4], "\x7fELF")) return error.WeightsUnreadable;
            const k = try self.gpa.dupe(u8, file_name);
            errdefer self.gpa.free(k);
            try self.map.put(self.gpa, k, bytes);
            return bytes;
        }
    };

    fn loadFromBytes(dev: qs.Device, bytes: []const u8, sym: [:0]const u8) !qs.Pipeline {
        const plain: cuda.LaunchAttrs = .{};
        return cuda_exec.Kernels.loadFromBytes(dev, bytes, sym, plain);
    }

    fn init(dev: qs.Device, gpa: Allocator, dir: []const u8) !HintKernels {
        var cache = try HintCubinCache.init(dev, gpa, dir);
        defer cache.deinit();

        var loaded: std.ArrayListUnmanaged(qs.Pipeline) = .empty;
        defer loaded.deinit(gpa);
        errdefer for (loaded.items) |*p| p.deinit();

        const load = struct {
            fn f(c: *HintCubinCache, list: *std.ArrayListUnmanaged(qs.Pipeline), d: qs.Device, a: Allocator, fname: []const u8, sym: [:0]const u8) !qs.Pipeline {
                const bytes = try c.get(fname);
                var p = try loadFromBytes(d, bytes, sym);
                errdefer p.deinit();
                try list.append(a, p);
                return p;
            }
        }.f;

        const d_gemv_syms = [4][:0]const u8{
            "hint_dense_gemv_w4_f32",
            "hint_dense_gemv_w5_f32",
            "hint_dense_gemv_w6_f32",
            "hint_dense_gemv_w8_f32",
        };
        const d_gemv_smalln_syms = [4][:0]const u8{
            "hint_dense_gemv_smalln_w4_f32",
            "hint_dense_gemv_smalln_w5_f32",
            "hint_dense_gemv_smalln_w6_f32",
            "hint_dense_gemv_smalln_w8_f32",
        };
        const d_gemv_smalln_dual_syms = [4][:0]const u8{
            "hint_dense_gemv_smalln_dual_w4_f32",
            "hint_dense_gemv_smalln_dual_w5_f32",
            "hint_dense_gemv_smalln_dual_w6_f32",
            "hint_dense_gemv_smalln_dual_w8_f32",
        };
        const d_gemv_mapped_syms = [4][:0]const u8{
            "hint_dense_gemv_mapped_w4_f32",
            "hint_dense_gemv_mapped_w5_f32",
            "hint_dense_gemv_mapped_w6_f32",
            "hint_dense_gemv_mapped_w8_f32",
        };
        const d_gemv_bf_syms = [4][:0]const u8{
            "hint_dense_gemv_w4_bf16",
            "hint_dense_gemv_w5_bf16",
            "hint_dense_gemv_w6_bf16",
            "hint_dense_gemv_w8_bf16",
        };
        const d_vtc_syms = [4][:0]const u8{
            "hint_dense_verify_tc_w4_f32",
            "hint_dense_verify_tc_w5_f32",
            "hint_dense_verify_tc_w6_f32",
            "hint_dense_verify_tc_w8_f32",
        };
        const d_vtc_ks2_syms = [4][:0]const u8{
            "hint_dense_verify_tc_ks2_w4_f32",
            "hint_dense_verify_tc_ks2_w5_f32",
            "hint_dense_verify_tc_ks2_w6_f32",
            "hint_dense_verify_tc_ks2_w8_f32",
        };
        const d_vtc_bf_syms = [4][:0]const u8{
            "hint_dense_verify_tc_w4_bf16",
            "hint_dense_verify_tc_w5_bf16",
            "hint_dense_verify_tc_w6_bf16",
            "hint_dense_verify_tc_w8_bf16",
        };
        const d_tc_syms = [4][:0]const u8{
            "hint_dense_gemm_tc_w4_f32",
            "hint_dense_gemm_tc_w5_f32",
            "hint_dense_gemm_tc_w6_f32",
            "hint_dense_gemm_tc_w8_f32",
        };
        const d_tc_bf_syms = [4][:0]const u8{
            "hint_dense_gemm_tc_w4_bf16",
            "hint_dense_gemm_tc_w5_bf16",
            "hint_dense_gemm_tc_w6_bf16",
            "hint_dense_gemm_tc_w8_bf16",
        };
        const d_tc128_syms = [4][:0]const u8{
            "hint_dense_gemm_tc128_w4_f32",
            "hint_dense_gemm_tc128_w5_f32",
            "hint_dense_gemm_tc128_w6_f32",
            "hint_dense_gemm_tc128_w8_f32",
        };
        const d_tc128_bf_syms = [4][:0]const u8{
            "hint_dense_gemm_tc128_w4_bf16",
            "hint_dense_gemm_tc128_w5_bf16",
            "hint_dense_gemm_tc128_w6_bf16",
            "hint_dense_gemm_tc128_w8_bf16",
        };
        const d_hc_up_mix_syms = [4][:0]const u8{
            "hint_hc_up_mix_fwht_rbf16_w4",
            "hint_hc_up_mix_fwht_rbf16_w5",
            "hint_hc_up_mix_fwht_rbf16_w6",
            "hint_hc_up_mix_fwht_rbf16_w8",
        };
        const d_hc_up_mix_v_syms = [4][:0]const u8{
            "hint_hc_up_mix_fwht_verify_w4",
            "hint_hc_up_mix_fwht_verify_w5",
            "hint_hc_up_mix_fwht_verify_w6",
            "hint_hc_up_mix_fwht_verify_w8",
        };
        const d_wmma_syms = [4][:0]const u8{
            "hint_dense_gemm_wmma_w4_f32",
            "hint_dense_gemm_wmma_w5_f32",
            "hint_dense_gemm_wmma_w6_f32",
            "hint_dense_gemm_wmma_w8_f32",
        };
        const m_gemv_syms = [6][:0]const u8{
            "hint_moe_gemv_w2_f32",
            "hint_moe_gemv_w3_f32",
            "hint_moe_gemv_w4_f32",
            "hint_moe_gemv_w5_f32",
            "hint_moe_gemv_w6_f32",
            "hint_moe_gemv_w8_f32",
        };
        const m_gemv_grp_syms = [6][:0]const u8{
            "hint_moe_gemv_grouped_w2_f32",
            "hint_moe_gemv_grouped_w3_f32",
            "hint_moe_gemv_grouped_w4_f32",
            "hint_moe_gemv_grouped_w5_f32",
            "hint_moe_gemv_grouped_w6_f32",
            "hint_moe_gemv_grouped_w8_f32",
        };
        const m_vtc_syms = [6][:0]const u8{
            "hint_moe_verify_tc_w2_f32",
            "hint_moe_verify_tc_w3_f32",
            "hint_moe_verify_tc_w4_f32",
            "hint_moe_verify_tc_w5_f32",
            "hint_moe_verify_tc_w6_f32",
            "hint_moe_verify_tc_w8_f32",
        };
        const m_tc_syms = [6][:0]const u8{
            "hint_moe_gemm_tc_w2_f32",
            "hint_moe_gemm_tc_w3_f32",
            "hint_moe_gemm_tc_w4_f32",
            "hint_moe_gemm_tc_w5_f32",
            "hint_moe_gemm_tc_w6_f32",
            "hint_moe_gemm_tc_w8_f32",
        };
        const m_tc128_bf_syms = [6][:0]const u8{
            "hint_moe_gemm_tc128_w2_bf16",
            "hint_moe_gemm_tc128_w3_bf16",
            "hint_moe_gemm_tc128_w4_bf16",
            "hint_moe_gemm_tc128_w5_bf16",
            "hint_moe_gemm_tc128_w6_bf16",
            "hint_moe_gemm_tc128_w8_bf16",
        };
        const m_wmma_syms = [6][:0]const u8{
            "hint_moe_gemm_wmma_w2_f32",
            "hint_moe_gemm_wmma_w3_f32",
            "hint_moe_gemm_wmma_w4_f32",
            "hint_moe_gemm_wmma_w5_f32",
            "hint_moe_gemm_wmma_w6_f32",
            "hint_moe_gemm_wmma_w8_f32",
        };

        var dg: [4]qs.Pipeline = undefined;
        var dg_sm: [4]qs.Pipeline = undefined;
        var dg_smd: [4]qs.Pipeline = undefined;
        var dg_map: [4]qs.Pipeline = undefined;
        var dg_bf: [4]qs.Pipeline = undefined;
        var dvtc: [4]qs.Pipeline = undefined;
        var dvtc_ks2: [4]qs.Pipeline = undefined;
        var dvtc_bf: [4]qs.Pipeline = undefined;
        var dtc: [4]qs.Pipeline = undefined;
        var dtc_bf: [4]qs.Pipeline = undefined;
        var dtc128: [4]qs.Pipeline = undefined;
        var dtc128_bf: [4]qs.Pipeline = undefined;
        var dhc_up: [4]qs.Pipeline = undefined;
        var dhc_up_v: [4]qs.Pipeline = undefined;
        var dwm: [4]qs.Pipeline = undefined;
        var lm_pack: [4]qs.Pipeline = undefined;
        var lm_ref: [4]qs.Pipeline = undefined;
        const lm_pack_syms = [4][:0]const u8{
            "hint_lmhead_pack_1b_w4_kernel",
            "hint_lmhead_pack_1b_w5_kernel",
            "hint_lmhead_pack_1b_w6_kernel",
            "hint_lmhead_pack_1b_w8_kernel",
        };
        const lm_ref_syms = [4][:0]const u8{
            "hint_lmhead_refine_w4_kernel",
            "hint_lmhead_refine_w5_kernel",
            "hint_lmhead_refine_w6_kernel",
            "hint_lmhead_refine_w8_kernel",
        };
        for (0..4) |i| {
            dg[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_gemv_syms[i]);
            dg_sm[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_gemv_smalln_syms[i]);
            dg_smd[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_gemv_smalln_dual_syms[i]);
            dg_map[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_gemv_mapped_syms[i]);
            dg_bf[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_gemv_bf_syms[i]);
            dvtc[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_vtc_syms[i]);
            dvtc_ks2[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_vtc_ks2_syms[i]);
            dvtc_bf[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_vtc_bf_syms[i]);
            dtc[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_tc_syms[i]);
            dtc_bf[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_tc_bf_syms[i]);
            dtc128[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_tc128_syms[i]);
            dtc128_bf[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_tc128_bf_syms[i]);
            dhc_up[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_hc_up_mix_syms[i]);
            dhc_up_v[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_hc_up_mix_v_syms[i]);
            dwm[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_wmma_syms[i]);
            lm_pack[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", lm_pack_syms[i]);
            lm_ref[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", lm_ref_syms[i]);
        }
        var lm_scr_p2: [MAX_VERIFY_T]qs.Pipeline = undefined;
        var lm_scr_p3: [MAX_VERIFY_T]qs.Pipeline = undefined;
        const lm_scr_p2_syms = [MAX_VERIFY_T][:0]const u8{
            "hint_lmhead_screen_1b_m1_p2_kernel",
            "hint_lmhead_screen_1b_m2_p2_kernel",
            "hint_lmhead_screen_1b_m3_p2_kernel",
            "hint_lmhead_screen_1b_m4_p2_kernel",
            "hint_lmhead_screen_1b_m5_p2_kernel",
            "hint_lmhead_screen_1b_m6_p2_kernel",
            "hint_lmhead_screen_1b_m7_p2_kernel",
            "hint_lmhead_screen_1b_m8_p2_kernel",
        };
        const lm_scr_p3_syms = [MAX_VERIFY_T][:0]const u8{
            "hint_lmhead_screen_1b_m1_p3_kernel",
            "hint_lmhead_screen_1b_m2_p3_kernel",
            "hint_lmhead_screen_1b_m3_p3_kernel",
            "hint_lmhead_screen_1b_m4_p3_kernel",
            "hint_lmhead_screen_1b_m5_p3_kernel",
            "hint_lmhead_screen_1b_m6_p3_kernel",
            "hint_lmhead_screen_1b_m7_p3_kernel",
            "hint_lmhead_screen_1b_m8_p3_kernel",
        };
        for (0..MAX_VERIFY_T) |mi| {
            lm_scr_p2[mi] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", lm_scr_p2_syms[mi]);
            lm_scr_p3[mi] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", lm_scr_p3_syms[mi]);
        }
        var mg: [6]qs.Pipeline = undefined;
        var mgg: [6]qs.Pipeline = undefined;
        var mvtc: [6]qs.Pipeline = undefined;
        var mtc: [6]qs.Pipeline = undefined;
        var mtc128_bf: [6]qs.Pipeline = undefined;
        var mwm: [6]qs.Pipeline = undefined;
        for (0..6) |i| {
            mg[i] = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", m_gemv_syms[i]);
            mgg[i] = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", m_gemv_grp_syms[i]);
            mvtc[i] = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", m_vtc_syms[i]);
            mtc[i] = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", m_tc_syms[i]);
            mtc128_bf[i] = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", m_tc128_bf_syms[i]);
            mwm[i] = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", m_wmma_syms[i]);
        }

        return .{
            .fwht_f32 = try load(&cache, &loaded, dev, gpa, "hint_fwht256_quant.cubin", "hint_fwht256_quant_f32_kernel"),
            .fwht_bf16 = try load(&cache, &loaded, dev, gpa, "hint_fwht256_quant.cubin", "hint_fwht256_quant_bf16_kernel"),
            .fwht_f16 = try load(&cache, &loaded, dev, gpa, "hint_fwht256_quant.cubin", "hint_fwht256_quant_f16_kernel"),
            .dense_gemv = dg,
            .dense_gemv_r16_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemv_r16_w4_f32"),
            .dense_gemv_v8_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemv_v8_w4_f32"),
            .dense_gemv_v8_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemv_v8_w8_f32"),
            .dense_lmhead_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_lmhead_w4_f32"),
            .dense_lmhead_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_lmhead_w8_f32"),
            .lmhead_pack_1b = lm_pack,
            .lmhead_x_bplanes = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_lmhead_x_bplanes_kernel"),
            .lmhead_screen_1b_p2 = lm_scr_p2,
            .lmhead_screen_1b_p3 = lm_scr_p3,
            .lmhead_screen_1b_mtp_t0_p3 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_lmhead_screen_1b_mtp_t0_p3_kernel"),
            .lmhead_select_global = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_lmhead_select_global_kernel"),
            .lmhead_refine = lm_ref,
            .lmhead_cand_argmax = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_lmhead_cand_argmax_kernel"),
            .lmhead_cand_top_prob = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_lmhead_cand_top_prob_kernel"),
            .lmhead_cand_sampler_topk = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_lmhead_cand_sampler_topk_kernel"),
            .dense_gemv_smalln = dg_sm,
            .dense_gemv_smalln_dual = dg_smd,
            .dense_gemv_mapped = dg_map,
            .dense_gemv_bf16 = dg_bf,
            .dense_verify_tc = dvtc,
            .dense_verify_tc_ks2 = dvtc_ks2,
            .dense_verify_tc_bf16 = dvtc_bf,
            .dense_gemm_tc = dtc,
            .dense_gemm_tc_bf16 = dtc_bf,
            .dense_gemm_tc128 = dtc128,
            .dense_gemm_tc128_bf16 = dtc128_bf,
            .dense_gemm_tc64_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc64_w4_f32"),
            .dense_gemm_tc64_w4_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc64_w4_bf16"),
            .dense_gemm_tc64_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc64_w8_f32"),
            .dense_gemm_tc64_w8_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc64_w8_bf16"),
            .dense_gemm_tc64m_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc64m_w4_f32"),
            .dense_gemm_tc64m_w4_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc64m_w4_bf16"),
            .dense_gemm_tc64m_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc64m_w8_f32"),
            .dense_gemm_tc64m_w8_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc64m_w8_bf16"),
            .dense_gemm_tc256n_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc256n_w4_f32"),
            .dense_gemm_tc256n_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_gemm_tc256n_w8_f32"),
            .unpack_w4_to_i8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_unpack_w4_to_i8_kernel"),
            .unpack_w5_to_i8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_unpack_w5_to_i8_kernel"),
            .dense_imma_qt_ks1_w4_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks1_w4_bf16"),
            .dense_imma_qt_ks1_w8_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks1_w8_bf16"),
            .hc_down_imma_sk8_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_down_imma_sk8_w4_f32"),
            .hc_down_imma_sk8_w5 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_down_imma_sk8_w5_f32"),
            .hc_down_imma_sk8_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_down_imma_sk8_w8_f32"),
            .hc_silu_up_sk8_w4_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_silu_up_sk8_w4_bf16"),
            .hc_silu_up_sk8_w5_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_silu_up_sk8_w5_bf16"),
            .hc_silu_up_sk8_w8_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_silu_up_sk8_w8_bf16"),
            .hc_silu_up_mix_sk8_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_silu_up_mix_sk8_w4_f32"),
            .hc_silu_up_mix_sk8_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_silu_up_mix_sk8_w8_f32"),
            .hc_silu_up_mix_fwht_cluster_sk8_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_silu_up_mix_fwht_cluster_sk8_w4_f32"),
            .hc_silu_up_mix_fwht_cluster_sk8_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_silu_up_mix_fwht_cluster_sk8_w8_f32"),
            .init_bf16_sig_lut = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_init_bf16_sig_lut_f32"),
            .hc_red_silu_fwht_sk8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_red_silu_fwht_sk8_f32"),
            .hc_up_mix_fwht_a128_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_up_mix_fwht_a128_w4_f32"),
            .hc_up_mix_fwht_a128_w5 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_up_mix_fwht_a128_w5_f32"),
            .hc_up_mix_fwht_a128_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_up_mix_fwht_a128_w8_f32"),
            .hc_silu_up_w4_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_silu_up_w4_bf16"),
            .hc_silu_up_w8_bf16 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_hc_silu_up_w8_bf16"),
            .dense_imma_qt_ks2_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks2_w4_f32"),
            .dense_imma_qt_ks2_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks2_w8_f32"),
            .dense_imma_qt_ks4_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks4_w4_f32"),
            .dense_imma_qt_ks4_w5 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks4_w5_f32"),
            .dense_imma_qt_ks4_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks4_w8_f32"),
            .dense_imma_qt_ks8_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks8_w4_f32"),
            .dense_imma_qt_ks8_w5 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks8_w5_f32"),
            .dense_imma_qt_ks8_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks8_w8_f32"),
            .dense_imma_qt_ks16_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks16_w4_f32"),
            .dense_imma_qt_ks16_w5 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks16_w5_f32"),
            .dense_imma_qt_ks16_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks16_w8_f32"),
            .dense_imma_qt_ks8_dual_w4 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks8_dual_w4_f32"),
            .dense_imma_qt_ks8_dual_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_ks8_dual_w8_f32"),
            .dense_imma_qt_cl2_dual_w8 = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", "hint_dense_imma_qt_cl2_dual_w8_f32"),
            .hc_up_mix_fwht_rbf16 = dhc_up,
            .hc_up_mix_fwht_verify = dhc_up_v,
            .dense_gemm_wmma = dwm,
            .moe_group_small = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_group_small_kernel"),
            .moe_gemv = mg,
            .moe_gemv_grouped = mgg,
            .moe_gemv_grouped_r8_w4 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_gemv_grouped_r8_w4_f32"),
            .moe_imma_qt_w2 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_imma_qt_w2_f32"),
            .moe_imma_qt_w3 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_imma_qt_w3_f32"),
            .moe_imma_qt_w4 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_imma_qt_w4_f32"),
            .moe_imma_qt_w8 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_imma_qt_w8_f32"),
            .moe_coal_w2_k2048 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_coal_w2_k2048_f32"),
            .moe_coal_w2_k512 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_coal_w2_k512_f32"),
            .moe_coal_w4_k2048 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_coal_w4_k2048_f32"),
            .moe_coal_w4_k512 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_coal_w4_k512_f32"),
            .unpack_w2_to_i8 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_unpack_w2_to_i8_kernel"),
            .moe_verify_tc = mvtc,
            .moe_gemm_tc = mtc,
            .moe_gemm_tc128_bf16 = mtc128_bf,
            .moe_gemm_tc64m_w2_bf16 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_gemm_tc64m_w2_bf16"),
            .moe_gemm_tc64m_w3_bf16 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_gemm_tc64m_w3_bf16"),
            .moe_gemm_tc64m_w4_bf16 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_gemm_tc64m_w4_bf16"),
            .moe_gemm_tc64m_w8_bf16 = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", "hint_moe_gemm_tc64m_w8_bf16"),
            .moe_gemm_wmma = mwm,
            .embed_broadcast = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_embed_broadcast_f32_kernel"),
            .embed_lookup_broadcast_f32 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_embed_lookup_broadcast_f32_kernel"),
            .embed_lookup_broadcast_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_embed_lookup_broadcast_bf16_kernel"),
            .hc_write_norm = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_write_norm_f32_kernel"),
            .hc_write_norm_fwht_inj_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_write_norm_fwht_inj_bf16_kernel"),
            .moe_combine_hc_write_norm_fwht_inj_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_combine_hc_write_norm_fwht_inj_bf16_kernel"),
            .hc_write_norm_fwht_inj_rbf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_write_norm_fwht_inj_rbf16_kernel"),
            .hc_read_rbf16_1024 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_read_rbf16_1024_kernel"),
            .moe_combine_hc_read_rbf16_1024 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_combine_hc_read_rbf16_1024_kernel"),
            .hc_inj_finalize = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_inj_finalize_f32_kernel"),
            .hc_silu_scale = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_silu_scale_f32_kernel"),
            .hc_silu_scale_fwht_f32 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_silu_scale_fwht256_quant_f32_kernel"),
            .hc_mix = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_mix_f32_kernel"),
            .hc_mix_fwht_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_mix_fwht_bf16_kernel"),
            .hc_mix_fwht_rbf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_mix_fwht_rbf16_kernel"),
            .hc_inject = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_inject_bf16_kernel"),
            .hc_write = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_write_f32_kernel"),
            .hc_write_rbf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_write_rbf16_kernel"),
            .ple_gate_gv_norm = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_ple_gate_gv_norm_f32_kernel"),
            .ple_gate_gv_norm_rbf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_ple_gate_gv_norm_rbf16_kernel"),
            .ple_dilated_conv_add = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_ple_dilated_conv_add_f32_kernel"),
            .ple_dilated_conv_add_verify = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_ple_dilated_conv_add_verify_f32_kernel"),
            .ple_dilated_conv_add_par = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_ple_dilated_conv_add_par_f32_kernel"),
            .ple_dilated_conv_add_par_rbf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_ple_dilated_conv_add_par_rbf16_kernel"),
            .ple_conv_hist_update = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_ple_conv_hist_update_f32_kernel"),
            .ple_decode_packed_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ple_v2.cubin", "hint_ple_v2_decode_packed_bf16_kernel"),
            .copy_indexed_f32 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_copy_indexed_f32_kernel"),
            .mtp_pre_fc_norm = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_mtp_pre_fc_norm_f32_kernel"),
            .mtp_pre_fc_norm_fwht = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_mtp_pre_fc_norm_fwht_f32_kernel"),
            .mtp_combine_r = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_mtp_combine_r_f32_kernel"),
            .bf16_linear = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_bf16_linear_f32_kernel"),
            .bf16_router_sg = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_bf16_router_sg_f32_kernel"),
            .bf16_linear_tiled = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_bf16_linear_tiled_f32_kernel"),
            .f32_to_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_f32_to_bf16_kernel"),
            .bf16_to_f32 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_bf16_to_f32_kernel"),
            .split_idx_qk = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_split_idx_qk_f32_kernel"),
            .gdn_conv1d_silu = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_gdn_conv1d_silu_f32_kernel"),
            .gdn_qk_norm = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_gdn_qk_norm_f32_kernel"),
            .gdn_recurrence = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_gdn_recurrence_norm_gate_f32_kernel"),
            .gdn_out_norm_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_gdn_out_norm_bf16_kernel"),
            .gdn_out_norm_fwht_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_gdn_out_norm_fwht_bf16_kernel"),
            .gdn_out_norm_fwht_f32 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_gdn_out_norm_fwht_f32_kernel"),
            .qsa_prep_q = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_prep_q_f32_kernel"),
            .qsa_prep_kv_int8 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_prep_kv_int8_kernel"),
            .qsa_prep_idx_q = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_prep_idx_q_f32_kernel"),
            .qsa_pool_k = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_pool_k_f32_kernel"),
            .qsa_update_tail = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_update_tail_f32_kernel"),
            .qsa_block_scores = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_block_scores_f32_kernel"),
            .qsa_topk512 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_topk512_kernel"),
            .qsa_attn_gate_int8 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_attn_gate_int8_kernel"),
            .qsa_verify_attn_merge_fwht = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_verify_attn_merge_fwht_f32_kernel"),
            .qsa_draft_merge_fwht = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_draft_merge_fwht_f32_kernel"),
            .repack_b8_to_b4 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_repack_b8_to_b4_kernel"),
            .moe_router_topk8 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_router_topk8_f32_kernel"),
            .moe_router_topk8_group = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_router_topk8_group_f32_kernel"),
            .moe_plan_tiles = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_plan_tiles_kernel"),
            .moe_plan_tiles_128 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_plan_tiles_128_kernel"),
            .moe_hist_64 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_hist_64_kernel"),
            .moe_scan_tiles_128 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_scan_tiles_128_kernel"),
            .moe_scan_tiles_64 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_scan_tiles_64_kernel"),
            .moe_scatter_64 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_scatter_64_kernel"),
            .swiglu_fwht_quant = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_swiglu_fwht256_quant_f32_kernel"),
            .swiglu_fwht_quant_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_swiglu_fwht256_quant_bf16_kernel"),
            .moe_combine = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_combine_f32_kernel"),
            .moe_combine_bf16 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_combine_bf16_kernel"),
            .moe_combine_bf16_out = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_combine_bf16_out_kernel"),
            .moe_combine_bf16_out_gather = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_combine_bf16_out_gather_kernel"),
            .argmax_stage1 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_argmax_stage1_f32_kernel"),
            .argmax_stage2 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_argmax_stage2_f32_kernel"),
        };
    }

    fn enablePdl(self: *const HintKernels) !void {
        const pdl: cuda.LaunchAttrs = .{ .programmatic_dependent_launch = true };
        try cuda.setKernelLaunchAttrs(self.fwht_f32, pdl);
        try cuda.setKernelLaunchAttrs(self.fwht_bf16, pdl);
        for (self.dense_gemv) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_gemv_r16_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_gemv_v8_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_gemv_v8_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_lmhead_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_lmhead_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks1_w4_bf16, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks1_w8_bf16, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_down_imma_sk8_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_down_imma_sk8_w5, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_down_imma_sk8_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_silu_up_sk8_w4_bf16, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_silu_up_sk8_w5_bf16, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_silu_up_sk8_w8_bf16, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_silu_up_mix_sk8_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_silu_up_mix_sk8_w8, pdl);
        const cluster8_pdl: cuda.LaunchAttrs = .{ .cluster_dim = .{ 8, 1, 1 }, .programmatic_dependent_launch = true };
        try cuda.setKernelLaunchAttrs(self.hc_silu_up_mix_fwht_cluster_sk8_w4, cluster8_pdl);
        try cuda.setKernelLaunchAttrs(self.hc_silu_up_mix_fwht_cluster_sk8_w8, cluster8_pdl);
        try cuda.setKernelLaunchAttrs(self.hc_red_silu_fwht_sk8, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_up_mix_fwht_a128_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_up_mix_fwht_a128_w5, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_up_mix_fwht_a128_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_silu_up_w4_bf16, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_silu_up_w8_bf16, pdl);
        const cluster2_pdl: cuda.LaunchAttrs = .{ .cluster_dim = .{ 2, 1, 1 }, .programmatic_dependent_launch = true };
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks2_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks2_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks4_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks4_w5, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks4_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks8_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks8_w5, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks8_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks16_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks16_w5, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks16_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks8_dual_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_ks8_dual_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.dense_imma_qt_cl2_dual_w8, cluster2_pdl);
        try cuda.setKernelLaunchAttrs(self.qsa_verify_attn_merge_fwht, pdl);
        try cuda.setKernelLaunchAttrs(self.qsa_draft_merge_fwht, pdl);
        for (self.dense_gemv_smalln) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        for (self.dense_gemv_smalln_dual) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        for (self.dense_gemv_mapped) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        for (self.dense_gemv_bf16) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        for (self.dense_verify_tc) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        for (self.dense_verify_tc_ks2) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        for (self.dense_verify_tc_bf16) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_group_small, pdl);
        for (self.moe_gemv_grouped) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_gemv_grouped_r8_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_imma_qt_w2, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_imma_qt_w3, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_imma_qt_w4, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_imma_qt_w8, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_coal_w2_k2048, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_coal_w2_k512, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_coal_w4_k2048, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_coal_w4_k512, pdl);
        for (self.moe_verify_tc) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_write, pdl);
        try cuda.setKernelLaunchAttrs(self.bf16_linear, pdl);
        try cuda.setKernelLaunchAttrs(self.bf16_router_sg, pdl);
        try cuda.setKernelLaunchAttrs(self.qsa_verify_attn_merge_fwht, pdl);
        try cuda.setKernelLaunchAttrs(self.qsa_draft_merge_fwht, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_router_topk8, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_router_topk8_group, pdl);
        try cuda.setKernelLaunchAttrs(self.swiglu_fwht_quant, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_combine, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_write_norm_fwht_inj_bf16, pdl);
        try cuda.setKernelLaunchAttrs(self.moe_combine_hc_write_norm_fwht_inj_bf16, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_inj_finalize, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_silu_scale_fwht_f32, pdl);
        try cuda.setKernelLaunchAttrs(self.hc_mix_fwht_bf16, pdl);
        for (self.hc_up_mix_fwht_verify) |p| try cuda.setKernelLaunchAttrs(p, pdl);
        try cuda.setKernelLaunchAttrs(self.gdn_out_norm_fwht_f32, pdl);
        try cuda.setKernelLaunchAttrs(self.mtp_pre_fc_norm, pdl);
        try cuda.setKernelLaunchAttrs(self.mtp_pre_fc_norm_fwht, pdl);
        try cuda.setKernelLaunchAttrs(self.mtp_combine_r, pdl);
        try cuda.setKernelLaunchAttrs(self.split_idx_qk, pdl);
        try cuda.setKernelLaunchAttrs(self.embed_lookup_broadcast_f32, pdl);
        try cuda.setKernelLaunchAttrs(self.ple_dilated_conv_add_verify, pdl);
    }

    fn deinit(self: *HintKernels) void {
        inline for (comptime std.meta.fieldNames(HintKernels)) |name| {
            const fld = &@field(self, name);
            if (@TypeOf(fld.*) == qs.Pipeline) {
                fld.deinit();
            } else {
                for (fld) |*p| p.deinit();
            }
        }
    }
};

// ============================================================================
// Per-Slot Persistent State (GDN FP32 + QSA INT8 KV + PLE Dilated Conv)
// ============================================================================

const QsaSlotLayer = struct {
    k_q: u64, // [n_pages, 2, 4, 256] i8 (paged INT8 KV) or [2, max_ctx, 256] i8
    k_s: u64, // [n_pages, 2, 4, 4] f16 (per-64 scales) or [2, max_ctx] f32
    v_q: u64, // [n_pages, 2, 4, 256] i8
    v_s: u64, // [n_pages, 2, 4, 4] f16
    idx_tail: u64, // [4, 128] f32
    idx_dead: u64, // [128] f32 (SM120 QSA indexer dead/first block)
    idx_pool: u64, // [max_blocks, 128] f32
    idx_bpos: u64, // [max_blocks] i32 (SM120 QSA indexer block positions)
    tail_len: u32 = 0,
    nb_cached: u32 = 0,
};

const GdnSlotLayer = struct {
    state: u64, // [32, 128, 128] f32
    conv_hist: u64, // [3, 8192] f32
};

const SlotState = struct {
    buf: qs.Buffer,
    base_addr: u64 = 0,
    gdn: [N_GDN_LAYERS]GdnSlotLayer = undefined,
    qsa: [N_QSA_LAYERS]QsaSlotLayer = undefined,
    ple_conv_hist: u64 = 0, // [9, 8192] f32
    page_table: u64 = 0, // [n_pages] i32 identity page table
    ple_prev_toks: [8]u32 = @splat(0),
    ple_prev_valid: bool = false,
    kv_pos: u32 = 0,
};

// ============================================================================
// Scratch Workspace Offsets (Single Owner in `routes/cuda/plan.zig`, #358 B5)
// ============================================================================

const ScratchLayout = cuda_plan.HintScratchLayout;

// ============================================================================
// Deterministic Exact Model Card Sampler (matches Greedy + Top-K/Top-P/Temp)
// Reuses `ple_hash.splitmix64` (no duplicate PRNG, #358 B8) and scans full
// vocab when `top_k == 0` (no silent 128-cap, #358 N3).
// ============================================================================

pub fn sampleLogitsHost(logits: []const f32, sp: cuda_exec.SamplerParams) u32 {
    if (logits.len == 0) return 0;
    if (sp.greedy or sp.temperature <= 0.0 or sp.top_k == 1) {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: usize = 0;
        for (logits, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        return @intCast(best_i);
    }

    const r_u64 = ple_hash.splitmix64(sp.seed ^ (sp.counter *% 0x9E3779B97F4A7C15));
    const u: f32 = @as(f32, @floatFromInt(r_u64 >> 40)) * (1.0 / 16777216.0);
    const inv_t: f32 = 1.0 / sp.temperature;

    // Full-vocab path when `top_k == 0` (or `top_k > 128`) so `top_k == 0` is never silently truncated (#358 N3).
    if (sp.top_k <= 0 or sp.top_k > 128) {
        var max_v: f32 = -std.math.inf(f32);
        var max_i: usize = 0;
        for (logits, 0..) |v, i| {
            if (std.math.isFinite(v) and v > max_v) {
                max_v = v;
                max_i = i;
            }
        }
        if (!std.math.isFinite(max_v)) return 0;

        // First compute exact softmax normalization over all finite logits.
        var sum_p: f64 = 0.0;
        for (logits) |v| {
            if (!std.math.isFinite(v)) continue;
            sum_p += @exp(@as(f64, (v - max_v) * inv_t));
        }
        if (sum_p <= 0.0) return @intCast(max_i);

        // Apply optional min_p filter directly on normalized probabilities (no fixed 128 cap).
        const min_p_thresh: f64 = if (sp.min_p > 0.0 and sp.min_p < 1.0)
            (1.0 / sum_p) * @as(f64, sp.min_p)
        else
            0.0;
        var kept_sum: f64 = 0.0;
        for (logits) |v| {
            if (!std.math.isFinite(v)) continue;
            const p = @exp(@as(f64, (v - max_v) * inv_t)) / sum_p;
            if (p >= min_p_thresh) kept_sum += p;
        }
        if (kept_sum <= 0.0) return @intCast(max_i);
        var target: f64 = @as(f64, u) * kept_sum;
        var last_id: usize = max_i;
        for (logits, 0..) |v, i| {
            if (!std.math.isFinite(v)) continue;
            const p = @exp(@as(f64, (v - max_v) * inv_t)) / sum_p;
            if (p < min_p_thresh) continue;
            last_id = i;
            target -= p;
            if (target <= 0.0) return @intCast(i);
        }
        return @intCast(last_id);
    }

    const Cand = struct { v: f32, id: u32 };
    const k_cap: usize = @intCast(sp.top_k);
    var top: [128]Cand = undefined;
    var n_top: usize = 0;
    var min_idx: usize = 0;
    var min_val: f32 = -std.math.inf(f32);

    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) continue;
        if (n_top < k_cap) {
            top[n_top] = .{ .v = v, .id = @intCast(i) };
            n_top += 1;
            if (n_top == k_cap) {
                min_idx = 0;
                min_val = top[0].v;
                for (1..n_top) |j| {
                    if (top[j].v < min_val) {
                        min_val = top[j].v;
                        min_idx = j;
                    }
                }
            }
        } else if (v > min_val) {
            top[min_idx] = .{ .v = v, .id = @intCast(i) };
            min_idx = 0;
            min_val = top[0].v;
            for (1..n_top) |j| {
                if (top[j].v < min_val) {
                    min_val = top[j].v;
                    min_idx = j;
                }
            }
        }
    }
    if (n_top == 0) return 0;

    // Sort descending by logit, tie-break lower token id
    std.mem.sort(Cand, top[0..n_top], {}, struct {
        fn lt(_: void, a: Cand, b: Cand) bool {
            if (a.v != b.v) return a.v > b.v;
            return a.id < b.id;
        }
    }.lt);

    const max_v = top[0].v;
    var probs: [128]f32 = undefined;
    var sum_p: f32 = 0.0;
    for (0..n_top) |i| {
        const p = @exp((top[i].v - max_v) * inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0) return top[0].id;
    const inv_s = 1.0 / sum_p;
    for (0..n_top) |i| probs[i] *= inv_s;

    // Apply min_p and top_p truncation
    var keep: usize = n_top;
    if (sp.min_p > 0.0 and sp.min_p < 1.0) {
        const cutoff = probs[0] * sp.min_p;
        var m_keep: usize = 1;
        while (m_keep < keep and probs[m_keep] >= cutoff) : (m_keep += 1) {}
        keep = m_keep;
    }
    if (sp.top_p > 0.0 and sp.top_p < 1.0) {
        var cum: f32 = 0.0;
        var p_keep: usize = 0;
        for (0..keep) |i| {
            cum += probs[i];
            p_keep = i + 1;
            if (cum >= sp.top_p) break;
        }
        keep = @max(p_keep, 1);
    }

    var renorm: f32 = 0.0;
    for (0..keep) |i| renorm += probs[i];
    var target = u * renorm;
    for (0..keep) |i| {
        target -= probs[i];
        if (target <= 0.0) return top[i].id;
    }
    return top[keep - 1].id;
}

// ============================================================================
// CUDA HINT2–HINT8 Executor
// ============================================================================

const HintStepArg = enum { work };
pub const HintStepRoute = enum { cuda };
const HintStepScalars = struct { bytes: usize };

const HINT_STEP_KERNELS = [_][:0]const u8{
    "hint_fwht256_quant_f32_kernel",
    "hint_fwht256_quant_bf16_kernel",
    "hint_fwht256_quant_f16_kernel",
    "hint_dense_gemv_w4_f32",
    "hint_dense_gemv_w5_f32",
    "hint_dense_gemv_w6_f32",
    "hint_dense_gemv_w8_f32",
    "hint_dense_gemv_r16_w4_f32",
    "hint_dense_gemv_v8_w4_f32",
    "hint_dense_gemv_v8_w8_f32",
    "hint_dense_lmhead_w4_f32",
    "hint_dense_lmhead_w8_f32",
    "hint_dense_gemm_tc256n_w4_f32",
    "hint_dense_gemm_tc256n_w8_f32",
    "hint_unpack_w4_to_i8_kernel",
    "hint_unpack_w5_to_i8_kernel",
    "hint_unpack_w2_to_i8_kernel",
    "hint_dense_imma_qt_ks1_w4_bf16",
    "hint_dense_imma_qt_ks1_w8_bf16",
    "hint_hc_down_imma_sk8_w4_f32",
    "hint_hc_down_imma_sk8_w5_f32",
    "hint_hc_down_imma_sk8_w8_f32",
    "hint_hc_silu_up_sk8_w4_bf16",
    "hint_hc_silu_up_sk8_w5_bf16",
    "hint_hc_silu_up_sk8_w8_bf16",
    "hint_hc_silu_up_mix_sk8_w4_f32",
    "hint_hc_silu_up_mix_sk8_w8_f32",
    "hint_hc_silu_up_mix_fwht_cluster_sk8_w4_f32",
    "hint_hc_silu_up_mix_fwht_cluster_sk8_w8_f32",
    "hint_init_bf16_sig_lut_f32",
    "hint_hc_red_silu_fwht_sk8_f32",
    "hint_hc_up_mix_fwht_a128_w4_f32",
    "hint_hc_up_mix_fwht_a128_w5_f32",
    "hint_hc_up_mix_fwht_a128_w8_f32",
    "hint_hc_silu_up_w4_bf16",
    "hint_hc_silu_up_w8_bf16",
    "hint_dense_imma_qt_ks2_w4_f32",
    "hint_dense_imma_qt_ks2_w8_f32",
    "hint_dense_imma_qt_ks4_w4_f32",
    "hint_dense_imma_qt_ks4_w5_f32",
    "hint_dense_imma_qt_ks4_w8_f32",
    "hint_dense_imma_qt_ks8_w4_f32",
    "hint_dense_imma_qt_ks8_w5_f32",
    "hint_dense_imma_qt_ks8_w8_f32",
    "hint_dense_imma_qt_ks16_w4_f32",
    "hint_dense_imma_qt_ks16_w5_f32",
    "hint_dense_imma_qt_ks16_w8_f32",
    "hint_dense_imma_qt_ks8_dual_w4_f32",
    "hint_dense_imma_qt_ks8_dual_w8_f32",
    "hint_dense_imma_qt_cl2_dual_w8_f32",
    "hint_moe_imma_qt_w2_f32",
    "hint_moe_imma_qt_w3_f32",
    "hint_moe_imma_qt_w4_f32",
    "hint_moe_imma_qt_w8_f32",
    "hint_hc_read_rbf16_1024_kernel",
    "hint_moe_combine_hc_read_rbf16_1024_kernel",
    "hint_dense_gemv_smalln_w4_f32",
    "hint_dense_gemv_smalln_w5_f32",
    "hint_dense_gemv_smalln_w6_f32",
    "hint_dense_gemv_smalln_w8_f32",
    "hint_dense_gemv_smalln_dual_w4_f32",
    "hint_dense_gemv_smalln_dual_w5_f32",
    "hint_dense_gemv_smalln_dual_w6_f32",
    "hint_dense_gemv_smalln_dual_w8_f32",
    "hint_dense_gemv_mapped_w4_f32",
    "hint_dense_gemv_mapped_w5_f32",
    "hint_dense_gemv_mapped_w6_f32",
    "hint_dense_gemv_mapped_w8_f32",
    "hint_dense_gemv_w4_bf16",
    "hint_dense_gemv_w5_bf16",
    "hint_dense_gemv_w6_bf16",
    "hint_dense_gemv_w8_bf16",
    "hint_dense_verify_tc_w4_f32",
    "hint_dense_verify_tc_w5_f32",
    "hint_dense_verify_tc_w6_f32",
    "hint_dense_verify_tc_w8_f32",
    "hint_dense_verify_tc_ks2_w4_f32",
    "hint_dense_verify_tc_ks2_w5_f32",
    "hint_dense_verify_tc_ks2_w6_f32",
    "hint_dense_verify_tc_ks2_w8_f32",
    "hint_dense_verify_tc_w4_bf16",
    "hint_dense_verify_tc_w5_bf16",
    "hint_dense_verify_tc_w6_bf16",
    "hint_dense_verify_tc_w8_bf16",
    "hint_dense_gemm_tc_w4_f32",
    "hint_dense_gemm_tc_w5_f32",
    "hint_dense_gemm_tc_w6_f32",
    "hint_dense_gemm_tc_w8_f32",
    "hint_dense_gemm_tc_w4_bf16",
    "hint_dense_gemm_tc_w5_bf16",
    "hint_dense_gemm_tc_w6_bf16",
    "hint_dense_gemm_tc_w8_bf16",
    "hint_dense_gemm_tc128_w4_f32",
    "hint_dense_gemm_tc128_w5_f32",
    "hint_dense_gemm_tc128_w6_f32",
    "hint_dense_gemm_tc128_w8_f32",
    "hint_dense_gemm_tc128_w4_bf16",
    "hint_dense_gemm_tc128_w5_bf16",
    "hint_dense_gemm_tc128_w6_bf16",
    "hint_dense_gemm_tc128_w8_bf16",
    "hint_dense_gemm_tc64_w4_f32",
    "hint_dense_gemm_tc64_w4_bf16",
    "hint_dense_gemm_tc64_w8_f32",
    "hint_dense_gemm_tc64_w8_bf16",
    "hint_dense_gemm_tc64m_w4_f32",
    "hint_dense_gemm_tc64m_w4_bf16",
    "hint_dense_gemm_tc64m_w8_f32",
    "hint_dense_gemm_tc64m_w8_bf16",
    "hint_hc_up_mix_fwht_rbf16_w4",
    "hint_hc_up_mix_fwht_rbf16_w5",
    "hint_hc_up_mix_fwht_rbf16_w6",
    "hint_hc_up_mix_fwht_rbf16_w8",
    "hint_hc_up_mix_fwht_verify_w4",
    "hint_hc_up_mix_fwht_verify_w5",
    "hint_hc_up_mix_fwht_verify_w6",
    "hint_hc_up_mix_fwht_verify_w8",
    "hint_dense_gemm_wmma_w4_f32",
    "hint_dense_gemm_wmma_w5_f32",
    "hint_dense_gemm_wmma_w6_f32",
    "hint_dense_gemm_wmma_w8_f32",
    "hint_moe_gemv_w2_f32",
    "hint_moe_gemv_w3_f32",
    "hint_moe_gemv_w4_f32",
    "hint_moe_gemv_w5_f32",
    "hint_moe_gemv_w6_f32",
    "hint_moe_gemv_w8_f32",
    "hint_moe_gemm_tc_w2_f32",
    "hint_moe_gemm_tc_w3_f32",
    "hint_moe_gemm_tc_w4_f32",
    "hint_moe_gemm_tc_w5_f32",
    "hint_moe_gemm_tc_w6_f32",
    "hint_moe_gemm_tc_w8_f32",
    "hint_moe_gemm_tc128_w2_bf16",
    "hint_moe_gemm_tc128_w3_bf16",
    "hint_moe_gemm_tc128_w4_bf16",
    "hint_moe_gemm_tc128_w5_bf16",
    "hint_moe_gemm_tc128_w6_bf16",
    "hint_moe_gemm_tc128_w8_bf16",
    "hint_moe_gemm_tc64m_w2_bf16",
    "hint_moe_gemm_tc64m_w3_bf16",
    "hint_moe_gemm_tc64m_w4_bf16",
    "hint_moe_gemm_tc64m_w8_bf16",
    "hint_moe_gemm_wmma_w2_f32",
    "hint_moe_gemm_wmma_w3_f32",
    "hint_moe_gemm_wmma_w4_f32",
    "hint_moe_gemm_wmma_w5_f32",
    "hint_moe_gemm_wmma_w6_f32",
    "hint_moe_gemm_wmma_w8_f32",
    "hint_moe_group_small_kernel",
    "hint_moe_gemv_grouped_w2_f32",
    "hint_moe_gemv_grouped_w3_f32",
    "hint_moe_gemv_grouped_w4_f32",
    "hint_moe_gemv_grouped_w5_f32",
    "hint_moe_gemv_grouped_w6_f32",
    "hint_moe_gemv_grouped_w8_f32",
    "hint_moe_gemv_grouped_r8_w4_f32",
    "hint_moe_coal_w2_k2048_f32",
    "hint_moe_coal_w2_k512_f32",
    "hint_moe_coal_w4_k2048_f32",
    "hint_moe_coal_w4_k512_f32",
    "hint_moe_verify_tc_w2_f32",
    "hint_moe_verify_tc_w3_f32",
    "hint_moe_verify_tc_w4_f32",
    "hint_moe_verify_tc_w5_f32",
    "hint_moe_verify_tc_w6_f32",
    "hint_moe_verify_tc_w8_f32",
    "hint_embed_broadcast_f32_kernel",
    "hint_embed_lookup_broadcast_f32_kernel",
    "hint_embed_lookup_broadcast_bf16_kernel",
    "hint_hc_write_norm_f32_kernel",
    "hint_hc_write_norm_fwht_inj_bf16_kernel",
    "hint_moe_combine_hc_write_norm_fwht_inj_bf16_kernel",
    "hint_hc_write_norm_fwht_inj_rbf16_kernel",
    "hint_hc_inj_finalize_f32_kernel",
    "hint_hc_silu_scale_f32_kernel",
    "hint_hc_silu_scale_fwht256_quant_f32_kernel",
    "hint_hc_mix_f32_kernel",
    "hint_hc_mix_fwht_bf16_kernel",
    "hint_hc_mix_fwht_rbf16_kernel",
    "hint_hc_inject_bf16_kernel",
    "hint_hc_write_f32_kernel",
    "hint_hc_write_rbf16_kernel",
    "hint_ple_gate_gv_norm_f32_kernel",
    "hint_ple_gate_gv_norm_rbf16_kernel",
    "hint_ple_dilated_conv_add_f32_kernel",
    "hint_ple_dilated_conv_add_verify_f32_kernel",
    "hint_ple_dilated_conv_add_par_f32_kernel",
    "hint_ple_dilated_conv_add_par_rbf16_kernel",
    "hint_ple_conv_hist_update_f32_kernel",
    "hint_ple_v2_decode_packed_bf16_kernel",
    "hint_copy_indexed_f32_kernel",
    "hint_mtp_pre_fc_norm_f32_kernel",
    "hint_mtp_pre_fc_norm_fwht_f32_kernel",
    "hint_mtp_combine_r_f32_kernel",
    "hint_bf16_linear_f32_kernel",
    "hint_bf16_router_sg_f32_kernel",
    "hint_bf16_linear_tiled_f32_kernel",
    "hint_f32_to_bf16_kernel",
    "hint_bf16_to_f32_kernel",
    "hint_split_idx_qk_f32_kernel",
    "hint_gdn_conv1d_silu_f32_kernel",
    "hint_gdn_qk_norm_f32_kernel",
    "hint_gdn_recurrence_norm_gate_f32_kernel",
    "hint_gdn_out_norm_bf16_kernel",
    "hint_gdn_out_norm_fwht_bf16_kernel",
    "hint_gdn_out_norm_fwht_f32_kernel",
    "hint_qsa_prep_q_f32_kernel",
    "hint_qsa_prep_kv_int8_kernel",
    "hint_qsa_prep_idx_q_f32_kernel",
    "hint_qsa_pool_k_f32_kernel",
    "hint_qsa_update_tail_f32_kernel",
    "hint_qsa_block_scores_f32_kernel",
    "hint_qsa_topk512_kernel",
    "hint_qsa_attn_gate_int8_kernel",
    "hint_qsa_verify_attn_merge_fwht_f32_kernel",
    "hint_qsa_draft_merge_fwht_f32_kernel",
    "hint_repack_b8_to_b4_kernel",
    "hint_moe_router_topk8_f32_kernel",
    "hint_moe_router_topk8_group_f32_kernel",
    "hint_moe_plan_tiles_kernel",
    "hint_moe_plan_tiles_128_kernel",
    "hint_moe_hist_64_kernel",
    "hint_moe_scan_tiles_128_kernel",
    "hint_moe_scan_tiles_64_kernel",
    "hint_moe_scatter_64_kernel",
    "hint_swiglu_fwht256_quant_f32_kernel",
    "hint_swiglu_fwht256_quant_bf16_kernel",
    "hint_moe_combine_f32_kernel",
    "hint_moe_combine_bf16_kernel",
    "hint_moe_combine_bf16_out_kernel",
    "hint_moe_combine_bf16_out_gather_kernel",
    "hint_argmax_stage1_f32_kernel",
    "hint_argmax_stage2_f32_kernel",
    "hint_lmhead_pack_1b_w4_kernel",
    "hint_lmhead_pack_1b_w5_kernel",
    "hint_lmhead_pack_1b_w6_kernel",
    "hint_lmhead_pack_1b_w8_kernel",
    "hint_lmhead_x_bplanes_kernel",
    "hint_lmhead_screen_1b_m1_p2_kernel",
    "hint_lmhead_screen_1b_m2_p2_kernel",
    "hint_lmhead_screen_1b_m3_p2_kernel",
    "hint_lmhead_screen_1b_m4_p2_kernel",
    "hint_lmhead_screen_1b_m5_p2_kernel",
    "hint_lmhead_screen_1b_m6_p2_kernel",
    "hint_lmhead_screen_1b_m7_p2_kernel",
    "hint_lmhead_screen_1b_m8_p2_kernel",
    "hint_lmhead_screen_1b_m1_p3_kernel",
    "hint_lmhead_screen_1b_m2_p3_kernel",
    "hint_lmhead_screen_1b_m3_p3_kernel",
    "hint_lmhead_screen_1b_m4_p3_kernel",
    "hint_lmhead_screen_1b_m5_p3_kernel",
    "hint_lmhead_screen_1b_m6_p3_kernel",
    "hint_lmhead_screen_1b_m7_p3_kernel",
    "hint_lmhead_screen_1b_m8_p3_kernel",
    "hint_lmhead_screen_1b_mtp_t0_p3_kernel",
    "hint_lmhead_select_global_kernel",
    "hint_lmhead_refine_w4_kernel",
    "hint_lmhead_refine_w5_kernel",
    "hint_lmhead_refine_w6_kernel",
    "hint_lmhead_refine_w8_kernel",
    "hint_lmhead_cand_argmax_kernel",
    "hint_lmhead_cand_top_prob_kernel",
    "hint_lmhead_cand_sampler_topk_kernel",
    // Optional Basalt SM120 attention / thin_bf16 cubin symbols
    SYM_COPY_I32,
    SYM_NORM_ROPE_BF16,
    SYM_NORM_ROPE_F32,
    SYM_KV_APPEND_BF16,
    SYM_THIN_BF16,
    SYM_GDN_GATES,
    SYM_GDN_PREPARE,
    SYM_GDN_CHUNK,
    SYM_GDN_CONV_HIST,
    SYM_IDX_APPEND_FIRST,
    SYM_IDX_APPEND_BLOCKS,
    SYM_IDX_APPEND_TAIL,
    SYM_BLOCK_SCORES_BF16,
    SYM_BLOCK_SCORES_TAIL,
    SYM_PART_TOPK,
    SYM_MERGE_FAN_CONT,
    SYM_MERGE_FEW_LAST,
    SYM_MERGE_FAN_LAST,
    SYM_UNION,
    SYM_UNION_ATTN,
    SYM_SPLIT_D,
    // Optional Basalt SM120 decode / verify / commit / sampler / MTP draft attention symbols
    SYM_KV_APPEND_F32,
    SYM_GDN_GATES_WIN,
    SYM_GDN_SEG_CONV_8,
    SYM_GDN_REC_SPLIT_8,
    SYM_QSA_IDX_POST,
    SYM_QSA_BS_1,
    SYM_QSA_BS_2,
    SYM_QSA_BS_4,
    SYM_QSA_BS_4X4,
    SYM_QSA_TOPK_CLUSTER,
    SYM_QSA_KV_POST,
    SYM_QSA_Q_POST,
    SYM_QSA_VERIFY_ATTN_1,
    SYM_QSA_VERIFY_ATTN_WIDE,
    SYM_QSA_VERIFY_ATTN_MERGE,
    SYM_SAMPLER_GREEDY_CLUSTER,
    SYM_SAMPLER_GREEDY_TOP_PROB,
    SYM_SAMPLER_SORT,
    SYM_SAMPLER_ONE_BLOCK,
    SYM_GDN_COMMIT_BEGIN,
    SYM_GDN_COMMIT_LAYERS,
    SYM_QSA_COMMIT_LAYERS,
    SYM_MTP_STAGE,
    SYM_MTP_STEP_END,
    SYM_WINDOW_IDS,
    SYM_DRAFT_ATTN_CHUNK,
    SYM_DRAFT_MERGE,
};

fn validateHintStepDims(
    facts: *const qs.op_contract.Facts(HintStepArg),
    s: HintStepScalars,
) qs.op_contract.Error!qs.op_contract.Need(HintStepArg, void) {
    const wf = facts.get(.work) orelse return error.InvalidShape;
    const req_words = (s.bytes + 7) / 8;
    if (wf.ndim != 1 or s.bytes == 0 or req_words > std.math.maxInt(i32)) return error.InvalidShape;
    if (@as(u64, @intCast(wf.shape[0])) < req_words) return error.InvalidShape;
    return .{ .dims = {}, .elems = .init(.{ .work = req_words }) };
}

const HINT_STEP_CONTRACT: qs.op_contract.OpContract(HintStepArg, HintStepRoute, HintStepScalars, void) = .{
    .args = .init(.{
        .work = .{
            .role = .buffer_rw,
            .required = true,
            .rank = qs.op_contract.Rank.exact(1),
            .dtypes = qs.op_contract.DTypeSet.only(.uint64),
            .dtype_as = null,
            .layout = .init(.{ .cuda = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .index = .init(.{ .cuda = .{ .width = .i64, .counts = .elements } }),
    .kernels = .init(.{ .cuda = &HINT_STEP_KERNELS }),
    .dims = validateHintStepDims,
};

pub fn validateHintStepContract(buf_raw: *anyopaque, buf_len: usize, required_bytes: usize) qs.Error!qs.op_contract.Validated(HintStepRoute, void) {
    const words = buf_len / 8;
    if (required_bytes == 0 or buf_len < required_bytes or (buf_len % 8) != 0 or words > std.math.maxInt(i32)) return qs.Error.InvalidShape;
    const facts: qs.op_contract.Facts(HintStepArg) = .init(.{
        .work = .{
            .dtype = .uint64,
            .ndim = 1,
            .shape = .{ @intCast(words), 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .buffer_id = @intFromPtr(buf_raw),
            .byte_offset = 0,
        },
    });
    return qs.op_contract.validate(&HINT_STEP_CONTRACT, .cuda, &facts, .{ .bytes = required_bytes }) catch
        return qs.Error.InvalidShape;
}

pub const HintEnc = cuda_exec.CudaEnc(HintStepRoute);

pub const CudaHintExecutor = struct {
    pub const DEFAULT_USE_TARGET_LMHEAD_1B: bool = false;
    pub const DEFAULT_USE_DRAFT_LMHEAD_1B: bool = true;

    alloc: Allocator,
    dev: qs.Device,
    stream: qs.Stream,
    ple_dma_stream: qs.Stream,
    ple_dma_ev: cuda.GpuEvent,
    hc: *qs.HoldContext,
    host_hc: *qs.HoldContext,
    kernels: HintKernels,
    sm120_attn: ?Sm120AttnKernels = null,
    cubin_dir_owned: []u8 = &.{},
    cfg: config_mod.Config,
    max_ctx: u32,
    max_blocks: u32,
    max_slots: u32,
    effective_chunk: usize,
    sm_count: u32,
    delta_one: i32,
    log2_theta: f32,
    rope_theta_scale: f32,
    use_wmma: bool,
    use_tc64m_dense: bool = false,
    use_tc64m_moe: bool = false,

    // Device weight arena (trunk + resident experts)
    weight_bufs: std.ArrayListUnmanaged(qs.Buffer) = .empty,
    layers: [N_LAYERS]LayerWeights = undefined,
    final_mixer: HcBlock = undefined,
    lm_head: DenseWeight = undefined,
    lm_head_1b_bits: u64 = 0,
    lm_head_1b_alpha: u64 = 0,
    /// Target verify 1-bit `lm_head` screen: OFF by default (lossless full head; `QWEN4_LMHEAD_1B=1` opt-in).
    use_lmhead_1b: bool = DEFAULT_USE_TARGET_LMHEAD_1B,
    /// MTP draft 1-bit `lm_head` screen: ON by default (`QWEN4_MTP_LMHEAD_1B=0` opt-out; drafts are verified by the full target head).
    use_draft_lmhead_1b: bool = DEFAULT_USE_DRAFT_LMHEAD_1B,
    lmhead_1b_planes: i32 = 2,

    // Host-pinned embeddings [248320, 2048] bf16 (0 VRAM!) + VRAM hot cache (8192 rows = 32 MiB)
    // + PLE table (`resident` mmap or `cached` PleRowCache)
    embed_host_buf: qs.Buffer,
    embed_host_dev: u64,
    embed_host_bf16: []u16,
    emb_hot_dev: u64 = 0,
    ple_table: HostPleTable,

    // Optional QuickStream VRAM expert streamer (non-null when VRAM spills routed experts)
    streamer: ?HintExpertStreamer = null,

    // Per-slot persistent states
    slots: [MAX_SLOTS]?SlotState = @splat(null),

    // Shared scratch workspace + pinned host staging
    scratch_buf: qs.Buffer,
    scratch_addr: u64,
    o: ScratchLayout,
    ple_emb_buf: qs.Buffer,
    ple_emb_dev: u64,
    ple_emb_host_bf16: []u16,
    tok_host: []i32,
    steps_host: []i32,
    h_emb_stage: []u16,
    h_zero_stage: []u8,
    // Speculative verify (`M = 1..8` CUDA Graphs) + async commit stream + pinned verify I/O
    commit_stream: qs.Stream,
    commit_hc: *qs.HoldContext,
    commit_cmd: ?qs.CommandBuffer = null,
    commit_done_ev: cuda.GpuEvent,
    step_done_ev: cuda.GpuEvent,
    verify_hio_buf: qs.Buffer,
    verify_hio_addr: u64,
    vhio_out_tok: usize,
    vhio_out_sampled: usize,
    vhio_commit: usize,
    vhio_total: usize,
    verify_graphs: [MAX_VERIFY_T]?qs.ReplayGraph = @splat(null),
    verify_graphs_full: [MAX_VERIFY_T]?qs.ReplayGraph = @splat(null),
    commit_graph: ?qs.ReplayGraph = null,
    verify_runner: ?cond_graph.CondGraphRunner = null,
    verify_runner_tried: bool = false,
    verify_plain: [MAX_VERIFY_T]cond_graph.CUgraphExec = @splat(null),
    verify_plain_full: [MAX_VERIFY_T]cond_graph.CUgraphExec = @splat(null),
    commit_plain: cond_graph.CUgraphExec = null,
    df2_drafter: ?*cuda_hint_dflash2.HintDFlash2Drafter = null,
    last_verify_committed_df2: bool = false,
    last_verify_pos0: i32 = 0,
    last_verify_t: usize = 0,
    commit_epoch: i32 = 0,
    last_r_is_bf16: bool = false,
    last_r_rows: usize = 0,
    // Inline PLE prefetch state (populated during `HintMtpDrafter.draft()` while CPU spins on GPU)
    pre_ple_count: usize = 0,
    pre_ple_start_prev: [8]u32 = @splat(0),
    pre_ple_cur_prev: [8]u32 = @splat(0),
    pre_ple_toks: [MAX_VERIFY_T]u32 = @splat(0),
    memory_plan: memory_plan_mod.MemoryPlan = undefined,
    total_vram_bytes: u64 = 0,
    total_host_bytes: u64 = 0,

    fn resolveUseWmma() bool {
        if (std.c.getenv("QS_CUDA_HINT_FORCE_WMMA")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        }
        return false;
    }

    fn zeroDeviceRange(self: *CudaHintExecutor, buf: qs.Buffer, base_off: usize, bytes: usize) !void {
        var off: usize = 0;
        while (off < bytes) {
            const chunk = @min(self.h_zero_stage.len, bytes - off);
            try cuda.copyH2DAsync(self.stream, buf, base_off + off, self.h_zero_stage[0..chunk]);
            off += chunk;
        }
    }

    pub fn allocAndUploadChecked(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        name: []const u8,
        expected_bytes: usize,
        staging: []u8,
    ) !u64 {
        const rec = idx.get(name) orelse return error.MissingRequiredWeight;
        const nbytes: usize = @intCast(rec.entry.byteLen());
        if (nbytes != expected_bytes) return error.InvalidShape;
        var buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, alignUp(nbytes, 256), .device_local, self.hc);
        errdefer buf.deinit();
        const dst_addr = try cuda.bufferDeviceAddress(buf);
        try self.weight_bufs.append(self.alloc, buf);

        var shard = try idx.openShard(rec.shard_index);
        defer shard.close();
        var done: usize = 0;
        while (done < nbytes) {
            const chunk = @min(staging.len, nbytes - done);
            shard.readAt(rec.file_offset + done, staging[0..chunk]) catch return error.ShardReadFailed;
            try cuda.copyH2DAsync(self.stream, buf, done, staging[0..chunk]);
            try cuda.streamSynchronize(self.stream);
            done += chunk;
        }
        self.total_vram_bytes += alignUp(nbytes, 256);
        return dst_addr;
    }

    fn allocAndUploadGdnPermutedBuf(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        name: []const u8,
        expected_bytes: usize,
        row_bytes: usize,
        prefix_rows: usize,
        head_rows: usize,
    ) !u64 {
        const rec = idx.get(name) orelse return error.MissingRequiredWeight;
        const nbytes: usize = @intCast(rec.entry.byteLen());
        if (nbytes != expected_bytes) return error.InvalidShape;
        const raw = try self.alloc.alloc(u8, nbytes);
        defer self.alloc.free(raw);
        try idx.readShard(rec.shard_index, rec.file_offset, raw);

        const out = try self.alloc.alloc(u8, nbytes);
        defer self.alloc.free(out);
        const prefix_bytes = prefix_rows * row_bytes;
        if (prefix_bytes > 0) @memcpy(out[0..prefix_bytes], raw[0..prefix_bytes]);
        const head_bytes = head_rows * row_bytes;
        for (0..GDN_HV) |b| {
            const src_hv = (b % GDN_HK) * 2 + (b / GDN_HK);
            @memcpy(
                out[prefix_bytes + b * head_bytes ..][0..head_bytes],
                raw[prefix_bytes + src_hv * head_bytes ..][0..head_bytes],
            );
        }

        const alloc_bytes = alignUp(nbytes, 256);
        var buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, alloc_bytes, .device_local, self.hc);
        errdefer buf.deinit();
        const dst_addr = try cuda.bufferDeviceAddress(buf);
        try self.weight_bufs.append(self.alloc, buf);
        try cuda.copyH2DAsync(self.stream, buf, 0, out);
        try cuda.streamSynchronize(self.stream);
        self.total_vram_bytes += alloc_bytes;
        return dst_addr;
    }

    fn loadGdnQkvWeightPermuted(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        base: []const u8,
    ) !DenseWeight {
        var wb: [320]u8 = undefined;
        var mb: [320]u8 = undefined;
        var sb: [320]u8 = undefined;
        const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return error.MissingRequiredWeight;
        const m_name = std.fmt.bufPrint(&mb, "{s}.mscales", .{base}) catch return error.MissingRequiredWeight;
        const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingRequiredWeight;

        const w_rec = idx.get(w_name) orelse return error.MissingRequiredWeight;
        const width = try checkedDenseWidth(w_rec.entry.ndim, &w_rec.entry.shape, GDN_C, N_EMBD);
        const nb: usize = N_EMBD / 256;
        const cb: usize = switch (width) {
            .b4 => 128,
            .b5 => 160,
            .b6 => 192,
            .b8 => 256,
        };
        const ms_b: usize = if (width == .b8) 0 else 16;

        // Keep Q/K rows 0..4095 untouched; permute V rows 4096..8191 from SafeTensors [16,2] -> Basalt [2,16].
        const codes_addr = try self.allocAndUploadGdnPermutedBuf(idx, w_name, GDN_C * nb * cb, nb * cb, 2 * GDN_HK * GDN_DK, GDN_DK);
        const mscales_addr: u64 = if (width == .b8) 0 else try self.allocAndUploadGdnPermutedBuf(idx, m_name, GDN_C * nb * ms_b, nb * ms_b, 2 * GDN_HK * GDN_DK, GDN_DK);

        // Scales are block-major `[nb, GDN_C]` f32: permute V slice `4096..8191` within each block `g`.
        const s_rec = idx.get(s_name) orelse return error.MissingRequiredWeight;
        const s_bytes: usize = GDN_C * nb * @sizeOf(f32);
        if (s_rec.entry.byteLen() != s_bytes) return error.InvalidShape;
        const raw_s = try self.alloc.alloc(f32, GDN_C * nb);
        defer self.alloc.free(raw_s);
        try idx.readShard(s_rec.shard_index, s_rec.file_offset, std.mem.sliceAsBytes(raw_s));
        const out_s = try self.alloc.alloc(f32, GDN_C * nb);
        defer self.alloc.free(out_s);
        const qk_rows: usize = 2 * GDN_HK * GDN_DK;
        for (0..nb) |g| {
            const gb = g * GDN_C;
            @memcpy(out_s[gb .. gb + qk_rows], raw_s[gb .. gb + qk_rows]);
            for (0..GDN_HV) |b| {
                const src_hv = (b % GDN_HK) * 2 + (b / GDN_HK);
                @memcpy(
                    out_s[gb + qk_rows + b * GDN_DK ..][0..GDN_DK],
                    raw_s[gb + qk_rows + src_hv * GDN_DK ..][0..GDN_DK],
                );
            }
        }
        const s_alloc = alignUp(s_bytes, 256);
        var s_buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, s_alloc, .device_local, self.hc);
        errdefer s_buf.deinit();
        const scales_addr = try cuda.bufferDeviceAddress(s_buf);
        try self.weight_bufs.append(self.alloc, s_buf);
        try cuda.copyH2DAsync(self.stream, s_buf, 0, std.mem.sliceAsBytes(out_s));
        try cuda.streamSynchronize(self.stream);
        self.total_vram_bytes += s_alloc;

        return .{
            .width = width,
            .n_out = GDN_C,
            .k_in = N_EMBD,
            .codes = codes_addr,
            .mscales = mscales_addr,
            .scales = scales_addr,
        };
    }

    fn allocAndUploadF32FromBf16GdnPermuted(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        name: []const u8,
        expected_elems: usize,
        prefix_elems: usize,
        head_elems: usize,
    ) !u64 {
        const rec = idx.get(name) orelse return error.MissingRequiredWeight;
        if (rec.entry.byteLen() != expected_elems * @sizeOf(u16)) return error.InvalidShape;
        const raw_bf = try self.alloc.alloc(u16, expected_elems);
        defer self.alloc.free(raw_bf);
        try idx.readShard(rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(raw_bf));
        const f32_vals = try self.alloc.alloc(f32, expected_elems);
        defer self.alloc.free(f32_vals);
        for (0..prefix_elems) |i| f32_vals[i] = bf16BitsToF32(raw_bf[i]);
        for (0..GDN_HV) |b| {
            const src_hv = (b % GDN_HK) * 2 + (b / GDN_HK);
            for (0..head_elems) |j| {
                f32_vals[prefix_elems + b * head_elems + j] = bf16BitsToF32(raw_bf[prefix_elems + src_hv * head_elems + j]);
            }
        }
        const out_bytes = alignUp(expected_elems * @sizeOf(f32), 256);
        var buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, out_bytes, .device_local, self.hc);
        errdefer buf.deinit();
        const dst_addr = try cuda.bufferDeviceAddress(buf);
        try self.weight_bufs.append(self.alloc, buf);
        try cuda.copyH2DAsync(self.stream, buf, 0, std.mem.sliceAsBytes(f32_vals));
        try cuda.streamSynchronize(self.stream);
        self.total_vram_bytes += out_bytes;
        return dst_addr;
    }

    pub fn allocAndUploadF32FromBf16(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        name: []const u8,
        expected_elems: usize,
        add_one: bool,
    ) !u64 {
        const rec = idx.get(name) orelse return error.MissingRequiredWeight;
        const nbytes: usize = @intCast(rec.entry.byteLen());
        if (nbytes != expected_elems * @sizeOf(u16)) return error.InvalidShape;
        const raw_bf = try self.alloc.alloc(u16, expected_elems);
        defer self.alloc.free(raw_bf);
        try idx.readShard(rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(raw_bf));
        const f32_vals = try self.alloc.alloc(f32, expected_elems);
        defer self.alloc.free(f32_vals);
        const bias: f32 = if (add_one) 1.0 else 0.0;
        for (0..expected_elems) |i| f32_vals[i] = bf16BitsToF32(raw_bf[i]) + bias;
        const out_bytes = alignUp(expected_elems * @sizeOf(f32), 256);
        var buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, out_bytes, .device_local, self.hc);
        errdefer buf.deinit();
        const dst_addr = try cuda.bufferDeviceAddress(buf);
        try self.weight_bufs.append(self.alloc, buf);
        try cuda.copyH2DAsync(self.stream, buf, 0, std.mem.sliceAsBytes(f32_vals));
        try cuda.streamSynchronize(self.stream);
        self.total_vram_bytes += out_bytes;
        return dst_addr;
    }

    fn allocAndUploadNegExpALogF32(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        name: []const u8,
    ) !u64 {
        const rec = idx.get(name) orelse return error.MissingRequiredWeight;
        var f32_vals: [GDN_HV]f32 = undefined;
        if (std.mem.eql(u8, rec.entry.dtype, "F32")) {
            if (rec.entry.byteLen() != GDN_HV * @sizeOf(f32)) return error.InvalidShape;
            try idx.readShard(rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(&f32_vals));
        } else if (std.mem.eql(u8, rec.entry.dtype, "BF16")) {
            if (rec.entry.byteLen() != GDN_HV * @sizeOf(u16)) return error.InvalidShape;
            var bf_vals: [GDN_HV]u16 = undefined;
            try idx.readShard(rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(&bf_vals));
            for (0..GDN_HV) |i| f32_vals[i] = bf16BitsToF32(bf_vals[i]);
        } else {
            return error.InvalidShape;
        }
        var permuted: [GDN_HV]f32 = undefined;
        for (0..GDN_HV) |b| {
            const src_hv = (b % GDN_HK) * 2 + (b / GDN_HK);
            permuted[b] = -@exp(f32_vals[src_hv]);
        }
        var buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, 256, .device_local, self.hc);
        errdefer buf.deinit();
        const dst_addr = try cuda.bufferDeviceAddress(buf);
        try self.weight_bufs.append(self.alloc, buf);
        try cuda.copyH2DAsync(self.stream, buf, 0, std.mem.sliceAsBytes(&permuted));
        try cuda.streamSynchronize(self.stream);
        self.total_vram_bytes += 256;
        return dst_addr;
    }

    fn allocAndUploadALogF32(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        name: []const u8,
    ) !u64 {
        const rec = idx.get(name) orelse return error.MissingRequiredWeight;
        var f32_vals: [GDN_HV]f32 = undefined;
        if (std.mem.eql(u8, rec.entry.dtype, "F32")) {
            if (rec.entry.byteLen() != GDN_HV * @sizeOf(f32)) return error.InvalidShape;
            try idx.readShard(rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(&f32_vals));
        } else if (std.mem.eql(u8, rec.entry.dtype, "BF16")) {
            if (rec.entry.byteLen() != GDN_HV * @sizeOf(u16)) return error.InvalidShape;
            var bf_vals: [GDN_HV]u16 = undefined;
            try idx.readShard(rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(&bf_vals));
            for (0..GDN_HV) |i| f32_vals[i] = bf16BitsToF32(bf_vals[i]);
        } else {
            return error.InvalidShape;
        }
        var buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, 256, .device_local, self.hc);
        errdefer buf.deinit();
        const dst_addr = try cuda.bufferDeviceAddress(buf);
        try self.weight_bufs.append(self.alloc, buf);
        try cuda.copyH2DAsync(self.stream, buf, 0, std.mem.sliceAsBytes(&f32_vals));
        try cuda.streamSynchronize(self.stream);
        self.total_vram_bytes += 256;
        return dst_addr;
    }

    pub fn repackB8ToB4(
        self: *CudaHintExecutor,
        src_codes: u64,
        dst_codes: u64,
        dst_mscales: u64,
        total_elems: usize,
        dst_buf: qs.Buffer,
    ) !void {
        const num_g16: u64 = @intCast(total_elems / 16);
        const gx: u32 = @intCast((num_g16 + 255) / 256);
        const validated = try validateHintStepContract(dst_buf.raw, dst_buf.len, total_elems / 2);
        var cb = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
        defer cb.release();
        var enc = try cb.beginCompute();
        const ce = HintEnc.init(&enc, validated);
        try ce.bind(self.kernels.repack_b8_to_b4);
        try ce.setVal(&src_codes, 0);
        try ce.setVal(&dst_codes, 1);
        try ce.setVal(&dst_mscales, 2);
        try ce.setVal(&num_g16, 3);
        try ce.launch(.{ gx, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    pub fn loadDenseWeight(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        base: []const u8,
        expected_n: i32,
        expected_k: i32,
        staging: []u8,
    ) !DenseWeight {
        var wb: [320]u8 = undefined;
        var mb: [320]u8 = undefined;
        var sb: [320]u8 = undefined;
        const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return error.MissingRequiredWeight;
        const m_name = std.fmt.bufPrint(&mb, "{s}.mscales", .{base}) catch return error.MissingRequiredWeight;
        const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingRequiredWeight;

        const w_rec = idx.get(w_name) orelse return error.MissingRequiredWeight;
        const width = try checkedDenseWidth(w_rec.entry.ndim, &w_rec.entry.shape, expected_n, expected_k);
        const n_u: usize = @intCast(expected_n);
        const nb: usize = @intCast(@divTrunc(expected_k, 256));
        const cb: usize = switch (width) {
            .b4 => 128,
            .b5 => 160,
            .b6 => 192,
            .b8 => 256,
        };
        const ms_b: usize = if (width == .b8) 0 else 16;

        const codes_addr = try self.allocAndUploadChecked(idx, w_name, n_u * nb * cb, staging);
        const mscales_addr: u64 = if (width == .b8) 0 else try self.allocAndUploadChecked(idx, m_name, n_u * nb * ms_b, staging);
        const scales_addr = try self.allocAndUploadChecked(idx, s_name, n_u * nb * @sizeOf(f32), staging);

        return .{
            .width = width,
            .n_out = expected_n,
            .k_in = expected_k,
            .codes = codes_addr,
            .mscales = mscales_addr,
            .scales = scales_addr,
        };
    }

    fn loadDenseWeightMaybeUnpackW4(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        base: []const u8,
        expected_n: i32,
        expected_k: i32,
        staging: []u8,
    ) !DenseWeight {
        var wb: [320]u8 = undefined;
        var mb: [320]u8 = undefined;
        var sb: [320]u8 = undefined;
        const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return error.MissingRequiredWeight;
        const m_name = std.fmt.bufPrint(&mb, "{s}.mscales", .{base}) catch return error.MissingRequiredWeight;
        const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingRequiredWeight;
        const w_rec = idx.get(w_name) orelse return error.MissingRequiredWeight;
        const width = try checkedDenseWidth(w_rec.entry.ndim, &w_rec.entry.shape, expected_n, expected_k);
        if (width != .b4) return self.loadDenseWeight(idx, base, expected_n, expected_k, staging);

        const mem_info = cuda.memGetInfo(self.dev) catch return self.loadDenseWeight(idx, base, expected_n, expected_k, staging);
        if (mem_info.free_bytes < (2 << 30)) return self.loadDenseWeight(idx, base, expected_n, expected_k, staging);

        const n_u: usize = @intCast(expected_n);
        const k_u: usize = @intCast(expected_k);
        const nb: usize = k_u / 256;
        const w4_bytes: usize = n_u * nb * 128;
        const ms_bytes: usize = n_u * nb * 16;
        const w8_bytes: usize = n_u * nb * 256;

        // Upload W4 codes + mscales into temporary device buffers, unpack to 0-ULP exact W8 on GPU, free temps!
        var tmp_c = try qs.Buffer.allocDomainWithHoldContext(self.dev, alignUp(w4_bytes, 256), .device_local, self.hc);
        defer tmp_c.deinit();
        var tmp_m = try qs.Buffer.allocDomainWithHoldContext(self.dev, alignUp(ms_bytes, 256), .device_local, self.hc);
        defer tmp_m.deinit();

        const m_rec = idx.get(m_name) orelse return error.MissingRequiredWeight;
        if (w_rec.entry.byteLen() != w4_bytes or m_rec.entry.byteLen() != ms_bytes) return error.InvalidShape;
        const uploadTmp = struct {
            fn f(exec: *CudaHintExecutor, cidx: *const ckpt.CheckpointIndex, rec: anytype, dst_buf: qs.Buffer, nbytes: usize, stg: []u8) !void {
                var shard = try cidx.openShard(rec.shard_index);
                defer shard.close();
                var done: usize = 0;
                while (done < nbytes) {
                    const chunk = @min(stg.len, nbytes - done);
                    shard.readAt(rec.file_offset + done, stg[0..chunk]) catch return error.ShardReadFailed;
                    try cuda.copyH2DAsync(exec.stream, dst_buf, done, stg[0..chunk]);
                    try cuda.streamSynchronize(exec.stream);
                    done += chunk;
                }
            }
        }.f;
        try uploadTmp(self, idx, w_rec, tmp_c, w4_bytes, staging);
        try uploadTmp(self, idx, m_rec, tmp_m, ms_bytes, staging);

        const w8_alloc = alignUp(w8_bytes, 256);
        var w8_buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, w8_alloc, .device_local, self.hc);
        errdefer w8_buf.deinit();
        const w8_addr = try cuda.bufferDeviceAddress(w8_buf);
        const tmp_c_addr = try cuda.bufferDeviceAddress(tmp_c);
        const tmp_m_addr = try cuda.bufferDeviceAddress(tmp_m);

        const validated = try validateHintStepContract(w8_buf.raw, w8_buf.len, w8_bytes);
        var cb = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
        defer cb.release();
        var enc = try cb.beginCompute();
        const ce = HintEnc.init(&enc, validated);
        try self.encodeUnpackW4(ce, tmp_c_addr, tmp_m_addr, w8_addr, n_u * k_u);
        enc.end();
        _ = try cb.commitAndWait();

        try self.weight_bufs.append(self.alloc, w8_buf);
        self.total_vram_bytes += w8_alloc;
        const scales_addr = try self.allocAndUploadChecked(idx, s_name, n_u * nb * @sizeOf(f32), staging);
        return .{
            .width = .b8,
            .n_out = expected_n,
            .k_in = expected_k,
            .codes = w8_addr,
            .mscales = 0,
            .scales = scales_addr,
        };
    }

    pub fn loadHcBlock(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        base: []const u8,
        has_inject: bool,
        staging: []u8,
    ) !HcBlock {
        var nb: [320]u8 = undefined;
        const norm_name = std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base}) catch return error.MissingRequiredWeight;
        const norm = try self.allocAndUploadChecked(idx, norm_name, HC_DIM * @sizeOf(u16), staging);

        const down_base = std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base}) catch return error.MissingRequiredWeight;
        const down = try self.loadDenseWeightMaybeUnpackW4(idx, down_base, HC_LR, HC_DIM, staging);

        const up_base = std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base}) catch return error.MissingRequiredWeight;
        const up = try self.loadDenseWeightMaybeUnpackW4(idx, up_base, HC_DIM, HC_LR, staging);

        const inj: u64 = if (has_inject) blk: {
            const inj_name = std.fmt.bufPrint(&nb, "{s}.block_inject_weight.weight", .{base}) catch return error.MissingRequiredWeight;
            break :blk try self.allocAndUploadChecked(idx, inj_name, HC * HC_DIM * @sizeOf(u16), staging);
        } else 0;

        return .{ .norm = norm, .down = down, .up = up, .inject = inj };
    }

    fn readTensorToHostChecked(alloc: Allocator, idx: *const ckpt.CheckpointIndex, name: []const u8, expected_bytes: usize) ![]u8 {
        const rec = idx.get(name) orelse return error.MissingRequiredWeight;
        const nbytes: usize = @intCast(rec.entry.byteLen());
        if (nbytes != expected_bytes) return error.InvalidShape;
        const out = try alloc.alloc(u8, nbytes);
        errdefer alloc.free(out);
        try idx.readShard(rec.shard_index, rec.file_offset, out);
        return out;
    }

    fn resolveDeltaOne(cfg: config_mod.Config, idx: *const ckpt.CheckpointIndex) !i32 {
        switch (cfg.norm_convention) {
            .delta => return 1,
            .folded => return 0,
            .unknown => {},
        }
        const rec = idx.get("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight") orelse return error.MissingRequiredWeight;
        const sample_bytes = @min(@as(usize, @intCast(rec.entry.byteLen())), 4096);
        if (sample_bytes < 2 or (sample_bytes % 2) != 0) return error.InvalidShape;
        var buf: [4096]u8 = undefined;
        try idx.readShard(rec.shard_index, rec.file_offset, buf[0..sample_bytes]);
        const n_vals = sample_bytes / 2;
        var sum: f64 = 0.0;
        for (0..n_vals) |i| {
            const bits = std.mem.readInt(u16, buf[i * 2 ..][0..2], .little);
            sum += @as(f64, bf16BitsToF32(bits));
        }
        const mean = sum / @as(f64, @floatFromInt(n_vals));
        return switch (config_mod.detectNormConventionFromMean(mean)) {
            .delta => 1,
            .folded => 0,
            .unknown => error.InvalidShape,
        };
    }

    fn initSlotState(alloc: Allocator, dev: qs.Device, stream: qs.Stream, hc: *qs.HoldContext, zero_stage: []u8, max_ctx: u32, max_blocks: u32, eos: u32) !SlotState {
        var cur: usize = 0;
        const take = struct {
            fn f(c: *usize, bytes: usize) usize {
                const off = c.*;
                c.* = alignUp(off + bytes, 256);
                return off;
            }
        }.f;

        var gdn_offs: [N_GDN_LAYERS][2]usize = undefined;
        for (0..N_GDN_LAYERS) |gi| {
            gdn_offs[gi][0] = take(&cur, GDN_HV * GDN_DK * GDN_DK * @sizeOf(f32));
            gdn_offs[gi][1] = take(&cur, GDN_CONV_HIST * GDN_C * @sizeOf(f32));
        }
        var qsa_offs: [N_QSA_LAYERS][8]usize = undefined;
        const n_pages: usize = (@as(usize, max_ctx) + QSA_PAGE_SIZE - 1) / QSA_PAGE_SIZE;
        const qsa_kv_q_bytes: usize = n_pages * QSA_NKV * QSA_PAGE_SIZE * QSA_HD;
        const qsa_kv_s_bytes: usize = n_pages * QSA_NKV * QSA_PAGE_SIZE * (QSA_HD / 64) * 2;
        const mblk: usize = @max(max_blocks, 4);
        for (0..N_QSA_LAYERS) |fi| {
            qsa_offs[fi][0] = take(&cur, qsa_kv_q_bytes); // k_q
            qsa_offs[fi][1] = take(&cur, qsa_kv_s_bytes); // k_s
            qsa_offs[fi][2] = take(&cur, qsa_kv_q_bytes); // v_q
            qsa_offs[fi][3] = take(&cur, qsa_kv_s_bytes); // v_s
            qsa_offs[fi][4] = take(&cur, QSA_BLK_SZ * QSA_ID * @sizeOf(f32)); // idx_tail
            qsa_offs[fi][5] = take(&cur, QSA_ID * @sizeOf(f32)); // idx_dead
            qsa_offs[fi][6] = take(&cur, mblk * QSA_ID * @sizeOf(f32)); // idx_pool
            qsa_offs[fi][7] = take(&cur, mblk * @sizeOf(i32)); // idx_bpos
        }
        const ple_off = take(&cur, PLE_HIST_LEN * HC_DIM * @sizeOf(f32));
        const pt_off = take(&cur, n_pages * @sizeOf(i32));

        var buf = try qs.Buffer.allocDomainWithHoldContext(dev, alignUp(cur, 4096), .device_local, hc);
        errdefer buf.deinit();
        const base = try cuda.bufferDeviceAddress(buf);
        _ = zero_stage;
        try cuda.memsetD8(stream, buf, 0, 0, buf.len);

        // Initialize identity page table `[0, 1, 2, ..., n_pages - 1]` once (never zeroed on resetSlot).
        const pt_host = try alloc.alloc(i32, n_pages);
        defer alloc.free(pt_host);
        for (0..n_pages) |pi| pt_host[pi] = @intCast(pi);
        try cuda.copyH2DAsync(stream, buf, pt_off, std.mem.sliceAsBytes(pt_host));
        try cuda.streamSynchronize(stream);

        var st: SlotState = .{
            .buf = buf,
            .base_addr = base,
            .ple_conv_hist = base + ple_off,
            .page_table = base + pt_off,
        };
        @memset(&st.ple_prev_toks, eos);
        for (0..N_GDN_LAYERS) |gi| {
            st.gdn[gi] = .{ .state = base + gdn_offs[gi][0], .conv_hist = base + gdn_offs[gi][1] };
        }
        for (0..N_QSA_LAYERS) |fi| {
            st.qsa[fi] = .{
                .k_q = base + qsa_offs[fi][0],
                .k_s = base + qsa_offs[fi][1],
                .v_q = base + qsa_offs[fi][2],
                .v_s = base + qsa_offs[fi][3],
                .idx_tail = base + qsa_offs[fi][4],
                .idx_dead = base + qsa_offs[fi][5],
                .idx_pool = base + qsa_offs[fi][6],
                .idx_bpos = base + qsa_offs[fi][7],
            };
        }
        return st;
    }

    pub fn init(
        alloc: Allocator,
        model_dir: []const u8,
        cubin_dir: []const u8,
        cfg: config_mod.Config,
        max_ctx: u32,
        max_slots: u32,
        memory_budget: u64,
    ) !*CudaHintExecutor {
        return initWithPle(alloc, model_dir, cubin_dir, cfg, max_ctx, 0, max_slots, memory_budget, .auto, null);
    }

    pub fn initWithPle(
        alloc: Allocator,
        model_dir: []const u8,
        cubin_dir: []const u8,
        cfg: config_mod.Config,
        max_ctx: u32,
        prefill_chunk_opt: u32,
        max_slots: u32,
        memory_budget: u64,
        ple_mode_opt: ple_storage.PleModeOption,
        ple_cache_mb_opt: ?u32,
    ) !*CudaHintExecutor {
        const conc = @max(@min(max_slots, MAX_SLOTS), 1);
        const max_blocks: u32 = cuda_plan.hintMaxBlocks(max_ctx);

        var dev = try qs.Device.initBackend(.cuda);
        var stream = dev.createStream() catch |err| {
            dev.deinit();
            return err;
        };
        var ple_dma_stream = dev.createStream() catch |err| {
            stream.deinit();
            dev.deinit();
            return err;
        };
        var ple_dma_ev = cuda.GpuEvent.init(dev) catch |err| {
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const ledger = dev.ledger() catch |err| {
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const hc = qs.HoldContext.createForQueue(
            stream.raw,
            stream.vt.residencyAdd,
            stream.vt.residencyRemove,
            stream.vt.residencyCommit,
            ledger,
        ) catch |err| {
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const host_hc = qs.HoldContext.createForQueue(
            stream.raw,
            stream.vt.residencyAdd,
            stream.vt.residencyRemove,
            stream.vt.residencyCommit,
            ledger,
        ) catch |err| {
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        if (!dev.info.has_unified_memory) host_hc.ledger = null;

        var kernels = HintKernels.init(dev, alloc, cubin_dir) catch |err| {
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const use_wmma = resolveUseWmma();
        var sm120_attn: ?Sm120AttnKernels = if (!use_wmma) Sm120AttnKernels.initOpt(dev, alloc, cubin_dir) else null;
        if (sm120_attn != null) {
            kernels.enablePdl() catch {};
        }

        var idx = ckpt.indexCheckpointDir(alloc, model_dir) catch |err| {
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        defer idx.deinit();

        const delta_one = resolveDeltaOne(cfg, &idx) catch |err| {
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };

        // Load embeddings into pinned host memory (0 VRAM! Directly GPU-readable for rare tokens!)
        const emb_bytes: usize = N_VOCAB * N_EMBD * @sizeOf(u16);
        const emb_rec = idx.get("model.language_model.embed_tokens.weight") orelse {
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return error.MissingRequiredWeight;
        };
        if (@as(usize, @intCast(emb_rec.entry.byteLen())) != emb_bytes) {
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return error.InvalidShape;
        }
        var embed_host_buf = qs.Buffer.allocDomainWithHoldContext(dev, emb_bytes, .host_pinned, host_hc) catch |err| {
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const embed_host_dev = cuda.bufferDeviceAddress(embed_host_buf) catch |err| {
            embed_host_buf.deinit();
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const embed_host_u8 = embed_host_buf.sliceAs(u8, emb_bytes).?;
        idx.readShard(emb_rec.shard_index, emb_rec.file_offset, embed_host_u8) catch |err| {
            embed_host_buf.deinit();
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const embed_host_bf16 = embed_host_buf.sliceAs(u16, N_VOCAB * N_EMBD).?;

        // Open host PLE table (`resident` mmap vs `cached` bounded `PleRowCache`)
        var ple_table = HostPleTable.init(alloc, model_dir, &idx, cfg) catch |err| {
            embed_host_buf.deinit();
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };

        // Resolve PLE storage mode (`resident` vs `cached`) through the single-owner
        // `shared/load_policy.zig` policy shared with Metal and RDNA.
        const ple_raw_bytes: u64 = if (ple_table.active) ple_table.total_rows * PLE_ROW_BYTES else 0;
        const ple_cache_est: u64 = ple_storage.PleRowCache.effectiveBudgetBytes(
            ple_cache_mb_opt orelse ple_storage.DEFAULT_PLE_CACHE_MB,
            ple_raw_bytes,
        );
        const ple_stage_bytes: u64 = @as(u64, PREFILL_CHUNK) * N_EMBD * @sizeOf(u16);
        const policy_chunk: u32 = if (prefill_chunk_opt > 0) prefill_chunk_opt else @intCast(PREFILL_CHUNK);
        const policy_costs = [_]load_policy.ChunkCost{.{
            .chunk = policy_chunk,
            .in_memory = if (dev.info.has_unified_memory)
                .{ .gpu = ple_raw_bytes + emb_bytes + ple_stage_bytes }
            else
                .{ .gpu = 0, .host = ple_raw_bytes + emb_bytes + ple_stage_bytes },
            .on_disk = if (dev.info.has_unified_memory)
                .{ .gpu = ple_cache_est + emb_bytes + ple_stage_bytes }
            else
                .{ .gpu = 0, .host = ple_cache_est + emb_bytes + ple_stage_bytes },
        }};
        const ple_choice = load_policy.choose(.{
            .ple_mode = ple_mode_opt,
            .table_bytes = ple_raw_bytes,
            .chunks = &policy_costs,
            .gpu_limit = load_policy.MemoryLimit.of(memory_budget, gpu_device.memoryLimitBytes(dev)),
            .host_limit = if (dev.info.has_unified_memory)
                null
            else
                .{ .bytes = ple_storage.hostRamBytes(), .source = .host },
        });
        const resolved_ple_mode: ple_storage.PleMode = ple_choice.mode;
        ple_table.configureStorage(resolved_ple_mode, ple_cache_mb_opt) catch |err| {
            ple_table.deinit();
            embed_host_buf.deinit();
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };

        // Validate routed expert shapes and widths across ALL 40 layers (not just layer 0, #358 B7).
        var gu_w: MoeWidth = .b8;
        var dn_w: MoeWidth = .b8;
        for (0..N_LAYERS) |li| {
            var kbuf: [320]u8 = undefined;
            const gu_k = std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.weight", .{li}) catch unreachable;
            const gu_rec = idx.get(gu_k) orelse {
                ple_table.deinit();
                embed_host_buf.deinit();
                if (sm120_attn) |*sk| sk.deinit(alloc);
                kernels.deinit();
                host_hc.destroy();
                hc.destroy();
                stream.deinit();
                dev.deinit();
                return error.MissingRequiredWeight;
            };
            const cur_gu_w = checkedExpertWidth(gu_rec.entry.ndim, &gu_rec.entry.shape, 2 * FF_EXP, N_EMBD) catch |err| {
                ple_table.deinit();
                embed_host_buf.deinit();
                if (sm120_attn) |*sk| sk.deinit(alloc);
                kernels.deinit();
                host_hc.destroy();
                hc.destroy();
                stream.deinit();
                dev.deinit();
                return err;
            };
            const dn_k = std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.down_proj.weight", .{li}) catch unreachable;
            const dn_rec = idx.get(dn_k) orelse {
                ple_table.deinit();
                embed_host_buf.deinit();
                if (sm120_attn) |*sk| sk.deinit(alloc);
                kernels.deinit();
                host_hc.destroy();
                hc.destroy();
                stream.deinit();
                dev.deinit();
                return error.MissingRequiredWeight;
            };
            const cur_dn_w = checkedExpertWidth(dn_rec.entry.ndim, &dn_rec.entry.shape, N_EMBD, FF_EXP) catch |err| {
                ple_table.deinit();
                embed_host_buf.deinit();
                if (sm120_attn) |*sk| sk.deinit(alloc);
                kernels.deinit();
                host_hc.destroy();
                hc.destroy();
                stream.deinit();
                dev.deinit();
                return err;
            };
            if (li == 0) {
                gu_w = cur_gu_w;
                dn_w = cur_dn_w;
            } else if (cur_gu_w != gu_w or cur_dn_w != dn_w) {
                ple_table.deinit();
                embed_host_buf.deinit();
                if (sm120_attn) |*sk| sk.deinit(alloc);
                kernels.deinit();
                host_hc.destroy();
                hc.destroy();
                stream.deinit();
                dev.deinit();
                return error.InvalidShape;
            }
        }

        // Query live free VRAM ONCE BEFORE allocating GPU buffers so single-owner `quickplan`
        // never double-subtracts fixed allocations or falls back to 0 on error (#358 B5/N3).
        const pre_alloc_mem = cuda.memGetInfo(dev) catch |err| {
            ple_table.deinit();
            embed_host_buf.deinit();
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const raw_ceiling = gpu_device.memoryLimitBytes(dev);
        const device_ceiling: ?u64 = if (raw_ceiling > 0) raw_ceiling else null;

        const scratch_layout = ScratchLayout.compute(PREFILL_CHUNK, max_blocks);
        var scratch_buf = qs.Buffer.allocDomainWithHoldContext(dev, alignUp(scratch_layout.total_bytes, 4096), .device_local, hc) catch |err| {
            ple_table.deinit();
            embed_host_buf.deinit();
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const scratch_addr = cuda.bufferDeviceAddress(scratch_buf) catch |err| {
            scratch_buf.deinit();
            ple_table.deinit();
            embed_host_buf.deinit();
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };

        var ple_emb_buf = qs.Buffer.allocDomainWithHoldContext(dev, PREFILL_CHUNK * N_EMBD * @sizeOf(u16), .host_pinned, host_hc) catch |err| {
            scratch_buf.deinit();
            ple_table.deinit();
            embed_host_buf.deinit();
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const ple_emb_dev = cuda.bufferDeviceAddress(ple_emb_buf) catch |err| {
            ple_emb_buf.deinit();
            scratch_buf.deinit();
            ple_table.deinit();
            embed_host_buf.deinit();
            if (sm120_attn) |*sk| sk.deinit(alloc);
            kernels.deinit();
            host_hc.destroy();
            hc.destroy();
            ple_dma_ev.deinit();
            ple_dma_stream.deinit();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const ple_emb_host_bf16 = ple_emb_buf.sliceAs(u16, PREFILL_CHUNK * N_EMBD).?;

        const tok_host = try alloc.alloc(i32, PREFILL_CHUNK);
        const steps_host = try alloc.alloc(i32, PREFILL_CHUNK * QSA_STEP_COUNT);
        const h_emb_stage = try alloc.alloc(u16, PREFILL_CHUNK * N_EMBD);
        const h_zero_stage = try alloc.alloc(u8, 4 << 20);
        @memset(h_zero_stage, 0);

        // Pre-zero `o.zeros_dev` once so QSA can zero `qsa_rq_count` inside the same CB with 0 host syncs.
        try cuda.copyH2DAsync(stream, scratch_buf, scratch_layout.zeros_dev, h_zero_stage[0 .. PREFILL_CHUNK * @sizeOf(i32)]);
        try cuda.streamSynchronize(stream);

        const default_chunk: usize = if (sm120_attn != null) PREFILL_CHUNK else 256;
        const eff_chunk: usize = if (prefill_chunk_opt > 0) @min(@as(usize, prefill_chunk_opt), default_chunk) else default_chunk;

        var commit_stream = try dev.createStream();
        errdefer commit_stream.deinit();
        const commit_hc = try qs.HoldContext.createForQueue(
            commit_stream.raw,
            commit_stream.vt.residencyAdd,
            commit_stream.vt.residencyRemove,
            commit_stream.vt.residencyCommit,
            ledger,
        );
        errdefer commit_hc.destroy();
        var commit_done_ev = try cuda.GpuEvent.init(dev);
        errdefer commit_done_ev.deinit();
        var step_done_ev = try cuda.GpuEvent.init(dev);
        errdefer step_done_ev.deinit();

        // Pinned host I/O buffer for M = 1..8 CUDA Graph verify staging + outputs + commit header.
        const vhio_out_tok: usize = alignUp(scratch_layout.v_stage_bytes, 64);
        const vhio_out_sampled: usize = alignUp(vhio_out_tok + MAX_VERIFY_T * @sizeOf(i32), 64);
        const vhio_commit: usize = alignUp(vhio_out_sampled + MAX_VERIFY_T * @sizeOf(i32), 64);
        const vhio_total: usize = alignUp(vhio_commit + 256, 4096);
        var verify_hio_buf = try qs.Buffer.allocDomainWithHoldContext(dev, vhio_total, .host_pinned, host_hc);
        errdefer verify_hio_buf.deinit();
        const verify_hio_addr = try cuda.bufferDeviceAddress(verify_hio_buf);
        @memset(verify_hio_buf.sliceAs(u8, vhio_total).?, 0);

        const self = try alloc.create(CudaHintExecutor);
        const cubin_dir_owned = try alloc.dupe(u8, cubin_dir);
        errdefer alloc.free(cubin_dir_owned);
        self.* = .{
            .alloc = alloc,
            .dev = dev,
            .stream = stream,
            .ple_dma_stream = ple_dma_stream,
            .ple_dma_ev = ple_dma_ev,
            .hc = hc,
            .host_hc = host_hc,
            .kernels = kernels,
            .sm120_attn = sm120_attn,
            .cubin_dir_owned = cubin_dir_owned,
            .cfg = cfg,
            .max_ctx = max_ctx,
            .max_blocks = max_blocks,
            .max_slots = conc,
            .effective_chunk = eff_chunk,
            .sm_count = if (dev.info.gpu_core_count > 0) dev.info.gpu_core_count else 170,
            .delta_one = delta_one,
            .log2_theta = std.math.log2(cfg.rope_theta),
            .rope_theta_scale = @floatCast(std.math.pow(f64, @as(f64, cfg.rope_theta), -2.0 / 64.0)),
            .use_wmma = use_wmma,
            .use_tc64m_dense = blk: {
                if (std.c.getenv("QS_HINT_ENABLE_TC64M_DENSE")) |v| {
                    const s = std.mem.span(v);
                    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) break :blk true;
                }
                break :blk false;
            },
            .use_tc64m_moe = blk: {
                if (std.c.getenv("QS_HINT_ENABLE_TC64M_MOE")) |v| {
                    const s = std.mem.span(v);
                    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) break :blk true;
                }
                break :blk false;
            },
            .embed_host_buf = embed_host_buf,
            .embed_host_dev = embed_host_dev,
            .embed_host_bf16 = embed_host_bf16,
            .ple_table = ple_table,
            .scratch_buf = scratch_buf,
            .scratch_addr = scratch_addr,
            .o = scratch_layout,
            .ple_emb_buf = ple_emb_buf,
            .ple_emb_dev = ple_emb_dev,
            .ple_emb_host_bf16 = ple_emb_host_bf16,
            .tok_host = tok_host,
            .steps_host = steps_host,
            .h_emb_stage = h_emb_stage,
            .h_zero_stage = h_zero_stage,
            .commit_stream = commit_stream,
            .commit_hc = commit_hc,
            .commit_done_ev = commit_done_ev,
            .step_done_ev = step_done_ev,
            .verify_hio_buf = verify_hio_buf,
            .verify_hio_addr = verify_hio_addr,
            .vhio_out_tok = vhio_out_tok,
            .vhio_out_sampled = vhio_out_sampled,
            .vhio_commit = vhio_commit,
            .vhio_total = vhio_total,
            .total_vram_bytes = alignUp(scratch_layout.total_bytes, 4096),
            .total_host_bytes = emb_bytes + (if (resolved_ple_mode == .resident) ple_raw_bytes else self.ple_table.pleCacheBytes()),
        };
        errdefer self.deinit();

        // Upload hot embedding rows (`EMB_HOT_ROWS = 8192`, 32 MiB VRAM) so >90% of BPE tokens
        // read from VRAM at 1.8 TB/s in `hint_embed_lookup_broadcast_bf16_kernel`!
        {
            const hot_bytes: usize = @as(usize, cuda_plan.EMB_HOT_ROWS) * N_EMBD * @sizeOf(u16);
            const hot_alloc = alignUp(hot_bytes, 256);
            var hot_buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, hot_alloc, .device_local, self.hc);
            errdefer hot_buf.deinit();
            self.emb_hot_dev = try cuda.bufferDeviceAddress(hot_buf);
            try self.weight_bufs.append(self.alloc, hot_buf);
            try cuda.copyH2DAsync(self.stream, hot_buf, 0, embed_host_u8[0..hot_bytes]);
            try cuda.streamSynchronize(self.stream);
            self.total_vram_bytes += hot_alloc;
        }

        // Overlap background `mmap(MAP_POPULATE)` of the 11.3 GiB PLE table with VRAM weight upload!
        var ple_map_thr: ?std.Thread = null;
        var ple_map_joined = true;
        if (self.ple_table.active and self.ple_table.mode == .resident) {
            ple_map_thr = std.Thread.spawn(.{}, HostPleTable.populateResidentMmaps, .{&self.ple_table}) catch null;
            if (ple_map_thr == null) {
                self.ple_table.populateResidentMmaps();
            } else {
                ple_map_joined = false;
            }
        }
        errdefer if (!ple_map_joined) {
            ple_map_thr.?.join();
            ple_map_joined = true;
        };

        // Allocate slot states first so VRAM free query reflects remaining room for weights
        for (0..conc) |si| {
            self.slots[si] = try initSlotState(alloc, dev, stream, hc, h_zero_stage, max_ctx, max_blocks, cfg.ngram_eos);
            self.total_vram_bytes += self.slots[si].?.buf.len;
        }

        // Upload all trunk weights + small BF16 weights + final mixer + lm_head
        const staging = try alloc.alloc(u8, 32 << 20);
        defer alloc.free(staging);

        const want_sm120_f32 = (self.sm120_attn != null);
        const add_one = (self.delta_one != 0);
        var gdn_i: usize = 0;
        var qsa_i: usize = 0;
        var nb: [320]u8 = undefined;
        for (0..N_LAYERS) |li| {
            const is_full = cfg.isFullAttnLayer(@intCast(li));
            var lw: LayerWeights = .{
                .is_qsa = is_full,
                .gdn_idx = if (!is_full) gdn_i else 0,
                .qsa_idx = if (is_full) qsa_i else 0,
                .has_ple = cfg.isPleLayer(@intCast(li)),
            };
            if (!is_full) gdn_i += 1 else qsa_i += 1;

            const lbase = std.fmt.bufPrint(&nb, "model.language_model.layers.{d}", .{li}) catch return error.MissingRequiredWeight;
            var b2: [320]u8 = undefined;

            lw.hc_attn = try self.loadHcBlock(&idx, std.fmt.bufPrint(&b2, "{s}.attn_hyper_connection", .{lbase}) catch unreachable, true, staging);
            lw.hc_mlp = try self.loadHcBlock(&idx, std.fmt.bufPrint(&b2, "{s}.mlp_hyper_connection", .{lbase}) catch unreachable, true, staging);

            if (lw.has_ple) {
                lw.ple = .{
                    .key_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.ple.key_proj", .{lbase}) catch unreachable, HC_DIM, N_EMBD, staging),
                    .value_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.ple.value_proj", .{lbase}) catch unreachable, N_EMBD, N_EMBD, staging),
                    .norm_key = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.ple.norm_key.weight", .{lbase}) catch unreachable, HC_DIM * @sizeOf(u16), staging),
                    .norm_query = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.ple.norm_query.weight", .{lbase}) catch unreachable, HC_DIM * @sizeOf(u16), staging),
                    .norm_conv = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.ple.norm_conv.weight", .{lbase}) catch unreachable, HC_DIM * @sizeOf(u16), staging),
                    .conv1d_w = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.ple.conv1d.weight", .{lbase}) catch unreachable, HC_DIM * 4 * @sizeOf(u16), staging),
                };
            }

            if (!is_full) {
                lw.gdn = .{
                    .in_proj_qkv = if (want_sm120_f32)
                        try self.loadGdnQkvWeightPermuted(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_qkv", .{lbase}) catch unreachable)
                    else
                        try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_qkv", .{lbase}) catch unreachable, GDN_C, N_EMBD, staging),
                    .in_proj_z = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_z", .{lbase}) catch unreachable, GDN_ZV, N_EMBD, staging),
                    .in_proj_a = if (want_sm120_f32)
                        try self.allocAndUploadGdnPermutedBuf(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_a.weight", .{lbase}) catch unreachable, GDN_HV * N_EMBD * @sizeOf(u16), N_EMBD * @sizeOf(u16), 0, 1)
                    else
                        try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_a.weight", .{lbase}) catch unreachable, GDN_HV * N_EMBD * @sizeOf(u16), staging),
                    .in_proj_b = if (want_sm120_f32)
                        try self.allocAndUploadGdnPermutedBuf(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_b.weight", .{lbase}) catch unreachable, GDN_HV * N_EMBD * @sizeOf(u16), N_EMBD * @sizeOf(u16), 0, 1)
                    else
                        try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_b.weight", .{lbase}) catch unreachable, GDN_HV * N_EMBD * @sizeOf(u16), staging),
                    .conv1d_w = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.conv1d.weight", .{lbase}) catch unreachable, GDN_C * 4 * @sizeOf(u16), staging),
                    .a_log_f32 = try self.allocAndUploadALogF32(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.A_log", .{lbase}) catch unreachable),
                    .dt_bias = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.dt_bias", .{lbase}) catch unreachable, GDN_HV * @sizeOf(u16), staging),
                    .norm_w = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.norm.weight", .{lbase}) catch unreachable, GDN_DK * @sizeOf(u16), staging),
                    .conv1d_f32 = if (want_sm120_f32) try self.allocAndUploadF32FromBf16GdnPermuted(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.conv1d.weight", .{lbase}) catch unreachable, GDN_C * 4, 2 * GDN_HK * GDN_DK * 4, GDN_DK * 4) else 0,
                    .ssm_a_f32 = if (want_sm120_f32) try self.allocAndUploadNegExpALogF32(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.A_log", .{lbase}) catch unreachable) else 0,
                    .dt_bias_f32 = if (want_sm120_f32) try self.allocAndUploadF32FromBf16GdnPermuted(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.dt_bias", .{lbase}) catch unreachable, GDN_HV, 0, 1) else 0,
                    .norm_w_f32 = if (want_sm120_f32) try self.allocAndUploadF32FromBf16(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.norm.weight", .{lbase}) catch unreachable, GDN_DK, false) else 0,
                    .out_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.out_proj", .{lbase}) catch unreachable, N_EMBD, GDN_ZV, staging),
                };
            } else {
                lw.qsa = .{
                    .q_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.q_proj", .{lbase}) catch unreachable, QSA_NH * QSA_HD * 2, N_EMBD, staging),
                    .k_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.k_proj", .{lbase}) catch unreachable, QSA_NKV * QSA_HD, N_EMBD, staging),
                    .v_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.v_proj", .{lbase}) catch unreachable, QSA_NKV * QSA_HD, N_EMBD, staging),
                    .o_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.o_proj", .{lbase}) catch unreachable, N_EMBD, QSA_NH * QSA_HD, staging),
                    .idx_qk = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.indexer.index_qk_proj", .{lbase}) catch unreachable, (QSA_IQ + 1) * QSA_ID, N_EMBD, staging),
                    .q_norm = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.q_norm.weight", .{lbase}) catch unreachable, QSA_HD * @sizeOf(u16), staging),
                    .k_norm = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.k_norm.weight", .{lbase}) catch unreachable, QSA_HD * @sizeOf(u16), staging),
                    .idx_q_norm = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.indexer.q_layernorm.weight", .{lbase}) catch unreachable, QSA_ID * @sizeOf(u16), staging),
                    .idx_k_norm = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.indexer.k_layernorm.weight", .{lbase}) catch unreachable, QSA_ID * @sizeOf(u16), staging),
                    .q_norm_f32 = if (want_sm120_f32) try self.allocAndUploadF32FromBf16(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.q_norm.weight", .{lbase}) catch unreachable, QSA_HD, add_one) else 0,
                    .k_norm_f32 = if (want_sm120_f32) try self.allocAndUploadF32FromBf16(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.k_norm.weight", .{lbase}) catch unreachable, QSA_HD, add_one) else 0,
                    .idx_q_norm_f32 = if (want_sm120_f32) try self.allocAndUploadF32FromBf16(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.indexer.q_layernorm.weight", .{lbase}) catch unreachable, QSA_ID, add_one) else 0,
                    .idx_k_norm_f32 = if (want_sm120_f32) try self.allocAndUploadF32FromBf16(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.indexer.k_layernorm.weight", .{lbase}) catch unreachable, QSA_ID, add_one) else 0,
                };
            }

            lw.moe = .{
                .router = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.gate.weight", .{lbase}) catch unreachable, N_EXPERT * N_EMBD * @sizeOf(u16), staging),
                .shared_gate_inp = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert_gate.weight", .{lbase}) catch unreachable, N_EMBD * @sizeOf(u16), staging),
                .shared_gate = try self.loadDenseWeightMaybeUnpackW4(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert.gate_proj", .{lbase}) catch unreachable, FF_SHARED, N_EMBD, staging),
                .shared_up = try self.loadDenseWeightMaybeUnpackW4(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert.up_proj", .{lbase}) catch unreachable, FF_SHARED, N_EMBD, staging),
                .shared_down = try self.loadDenseWeightMaybeUnpackW4(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert.down_proj", .{lbase}) catch unreachable, N_EMBD, FF_SHARED, staging),
                .experts_gu = .{ .width = gu_w, .n_out = 2 * FF_EXP, .k_in = N_EMBD, .codes = 0, .mscales = 0, .scales = 0 },
                .experts_dn = .{ .width = dn_w, .n_out = N_EMBD, .k_in = FF_EXP, .codes = 0, .mscales = 0, .scales = 0 },
            };
            self.layers[li] = lw;
        }

        self.final_mixer = try self.loadHcBlock(&idx, "model.language_model.hyper_connection_mixer", false, staging);
        self.lm_head = try self.loadDenseWeight(&idx, "lm_head", N_VOCAB, N_EMBD, staging);
        self.use_lmhead_1b = if (std.c.getenv("QWEN4_LMHEAD_1B")) |v| (v[0] != 0 and v[0] != '0') else DEFAULT_USE_TARGET_LMHEAD_1B;
        self.use_draft_lmhead_1b = if (std.c.getenv("QWEN4_MTP_LMHEAD_1B")) |v| (v[0] != 0 and v[0] != '0') else DEFAULT_USE_DRAFT_LMHEAD_1B;
        self.lmhead_1b_planes = if (std.c.getenv("QWEN4_LMHEAD_1B_PLANES")) |v| blk: {
            if (v[0] == '3') break :blk 3;
            break :blk 2;
        } else 2;
        if (self.use_lmhead_1b or self.use_draft_lmhead_1b) {
            try self.buildLmHead1b();
        }

        // Single-owner `quickplan` planning (`routes/cuda/plan.zig:planCudaHintMemoryWithSpec`, #358 B5):
        // Uses exact uploaded trunk weight buffer lengths + pre-alloc live `memGetInfo` + device ceiling;
        // refuses fail-closed with `MemoryBudgetExceeded` on `BelowMinSlabs` (never clamps slots to 256).
        const fixed_w_lens = try alloc.alloc(u64, self.weight_bufs.items.len);
        defer alloc.free(fixed_w_lens);
        for (self.weight_bufs.items, 0..) |wb, wi| fixed_w_lens[wi] = wb.len;

        var pack_spec = cuda_plan.HintV2PackSpec.fromConfig(cfg);
        pack_spec.expert_gate_up_format = gu_w.toConfigFormat();
        pack_spec.expert_down_format = dn_w.toConfigFormat();
        const planned = cuda_plan.planCudaHintMemoryWithSpec(
            cfg,
            pack_spec,
            max_ctx,
            conc,
            dev.info.has_unified_memory,
            memory_plan_mod.quickplan.budgetFromOpen(memory_budget),
            device_ceiling,
            pre_alloc_mem.free_bytes,
            fixed_w_lens,
            null,
        ) catch |err| switch (err) {
            error.BelowMinSlabs => return error.MemoryBudgetExceeded,
            else => return err,
        };
        self.memory_plan = planned.plan;

        const gu_code_layer_bytes: usize = N_EXPERT * (2 * FF_EXP) * (N_EMBD / 256) * gu_w.codeBytesPerBlock();
        const gu_ms_layer_bytes: usize = N_EXPERT * (2 * FF_EXP) * (N_EMBD / 256) * gu_w.mscalesBytesPerBlock();
        const gu_sc_layer_bytes: usize = N_EXPERT * (2 * FF_EXP) * (N_EMBD / 256) * @sizeOf(f32);
        const dn_code_layer_bytes: usize = N_EXPERT * N_EMBD * (FF_EXP / 256) * dn_w.codeBytesPerBlock();
        const dn_ms_layer_bytes: usize = N_EXPERT * N_EMBD * (FF_EXP / 256) * dn_w.mscalesBytesPerBlock();
        const dn_sc_layer_bytes: usize = N_EXPERT * N_EMBD * (FF_EXP / 256) * @sizeOf(f32);
        const per_expert_bytes: usize = (gu_code_layer_bytes + gu_ms_layer_bytes + gu_sc_layer_bytes +
            dn_code_layer_bytes + dn_ms_layer_bytes + dn_sc_layer_bytes) / N_EXPERT;
        const all_experts_bytes: usize = N_LAYERS * N_EXPERT * per_expert_bytes;

        if (!planned.fit.streaming) {
            for (0..N_LAYERS) |li| {
                var b2: [320]u8 = undefined;
                self.layers[li].moe.experts_gu.codes = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.weight", .{li}) catch unreachable, gu_code_layer_bytes, staging);
                if (gu_w != .b8) {
                    self.layers[li].moe.experts_gu.mscales = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.mscales", .{li}) catch unreachable, gu_ms_layer_bytes, staging);
                }
                self.layers[li].moe.experts_gu.scales = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.scales", .{li}) catch unreachable, gu_sc_layer_bytes, staging);

                self.layers[li].moe.experts_dn.codes = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.weight", .{li}) catch unreachable, dn_code_layer_bytes, staging);
                if (dn_w != .b8) {
                    self.layers[li].moe.experts_dn.mscales = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.mscales", .{li}) catch unreachable, dn_ms_layer_bytes, staging);
                }
                self.layers[li].moe.experts_dn.scales = try self.allocAndUploadChecked(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.scales", .{li}) catch unreachable, dn_sc_layer_bytes, staging);
            }
            std.log.info(
                "qwen4 cuda-hint: loaded resident (trunk={s} exp_gu={s} exp_dn={s} ple={s} ple_mode={s} sm120_attn={} wmma={} chunk={d} vram={d:.2} GiB)",
                .{ @tagName(self.lm_head.width), @tagName(gu_w), @tagName(dn_w), if (self.ple_table.active) "host-l4g16m8" else "none", self.ple_table.mode.name(), self.sm120_attn != null, self.use_wmma, self.effective_chunk, @as(f64, @floatFromInt(self.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0) },
            );
        } else {
            const slots_fit: usize = @intCast(planned.fit.resident_slabs);
            var st = try HintExpertStreamer.init(alloc, dev, hc, gu_w, dn_w, slots_fit);
            errdefer st.deinit();
            for (0..N_LAYERS) |li| {
                var b2: [320]u8 = undefined;
                st.host_layers[li].gu_codes = try readTensorToHostChecked(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.weight", .{li}) catch unreachable, gu_code_layer_bytes);
                if (gu_w != .b8) {
                    st.host_layers[li].gu_mscales = try readTensorToHostChecked(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.mscales", .{li}) catch unreachable, gu_ms_layer_bytes);
                }
                st.host_layers[li].gu_scales = try readTensorToHostChecked(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.scales", .{li}) catch unreachable, gu_sc_layer_bytes);
                st.host_layers[li].dn_codes = try readTensorToHostChecked(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.weight", .{li}) catch unreachable, dn_code_layer_bytes);
                if (dn_w != .b8) {
                    st.host_layers[li].dn_mscales = try readTensorToHostChecked(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.mscales", .{li}) catch unreachable, dn_ms_layer_bytes);
                }
                st.host_layers[li].dn_scales = try readTensorToHostChecked(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.scales", .{li}) catch unreachable, dn_sc_layer_bytes);
            }
            self.total_vram_bytes += slots_fit * per_expert_bytes;
            self.total_host_bytes += all_experts_bytes;
            self.streamer = st;
            std.log.info(
                "qwen4 cuda-hint: loaded quickstream VRAM streaming (slots={d}/{d} trunk={s} exp_gu={s} exp_dn={s} ple_mode={s} sm120_attn={} vram={d:.2} GiB)",
                .{ slots_fit, N_LAYERS * N_EXPERT, @tagName(self.lm_head.width), @tagName(gu_w), @tagName(dn_w), self.ple_table.mode.name(), self.sm120_attn != null, @as(f64, @floatFromInt(self.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0) },
            );
        }

        // Wait for background PLE `mmap(MAP_POPULATE)` (if `.resident`) before serving requests.
        if (!ple_map_joined) {
            ple_map_thr.?.join();
            ple_map_joined = true;
        }

        // Non-circular post-load check (#358 B5): sum EVERY real allocated `.device_local`
        // `qs.Buffer.len` across weights, slot states, scratch, and streamer and verify against `memory_plan`.
        var reserved = self.memory_plan.count();
        try self.recordReserved(&reserved);
        if (self.memory_plan.verify(&reserved)) |mm| {
            std.log.err("qwen4 cuda-hint post-load memory mismatch on part={s}: planned={d} reserved={d}", .{ mm.part, mm.planned, mm.reserved });
            return error.MemoryPlanMismatch;
        }
        // Initialize Wave 12j HC atomic counters (`0`) and 0-ULP GPU BF16 sigmoid LUT once.
        {
            try self.zeroDeviceRange(self.scratch_buf, self.o.hc_blk_cnt, 8 * @sizeOf(u32));
            const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len, self.o.total_bytes);
            var cb = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
            defer cb.release();
            var enc = try cb.beginCompute();
            const ce = HintEnc.init(&enc, validated);
            const d_lut = self.sptr(self.o.bf16_sig_lut);
            try ce.bind(self.kernels.init_bf16_sig_lut);
            try ce.setVal(&d_lut, 0);
            try ce.launch(.{ 256, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        self.warmVerifyWindows() catch {};

        return self;
    }

    pub fn pleModeName(self: *const CudaHintExecutor) []const u8 {
        return self.ple_table.mode.name();
    }

    pub fn pleCacheStats(self: *const CudaHintExecutor) ple_storage.PleCacheStats {
        return self.ple_table.pleCacheStats();
    }

    pub fn pleCacheBytes(self: *const CudaHintExecutor) u64 {
        return self.ple_table.pleCacheBytes();
    }

    pub fn recordReserved(self: *const CudaHintExecutor, reserved: *memory_plan_mod.Reserved) !void {
        for (self.weight_bufs.items) |wb| try reserved.add(.weights, wb.len);
        if (self.streamer) |*s| try s.recordReserved(reserved);
        for (self.slots) |sl| {
            if (sl) |s| try reserved.add(.slot_state, s.buf.len);
        }
        try reserved.add(.scratch, self.scratch_buf.len);
    }

    pub fn deinit(self: *CudaHintExecutor) void {
        const alloc = self.alloc;
        self.drainCommit() catch {};
        cuda.streamSynchronize(self.commit_stream) catch {};
        cuda.streamSynchronize(self.ple_dma_stream) catch {};
        cuda.streamSynchronize(self.stream) catch {};
        for (&self.verify_graphs) |*vg| {
            if (vg.*) |*g| g.deinit();
            vg.* = null;
        }
        for (&self.verify_graphs_full) |*vg| {
            if (vg.*) |*g| g.deinit();
            vg.* = null;
        }
        if (self.commit_graph) |*cg| cg.deinit();
        self.commit_graph = null;
        if (self.verify_runner) |*vr| {
            vr.syncCommitIfBusy() catch {};
            vr.syncIfBusy() catch {};
            for (&self.verify_plain) |*vp| {
                vr.destroyExec(vp.*);
                vp.* = null;
            }
            for (&self.verify_plain_full) |*vp| {
                vr.destroyExec(vp.*);
                vp.* = null;
            }
            vr.destroyExec(self.commit_plain);
            self.commit_plain = null;
            vr.deinit();
            self.verify_runner = null;
        }
        if (self.streamer) |*s| s.deinit();
        for (&self.slots) |*sl| {
            if (sl.*) |*s| {
                s.buf.deinit();
                sl.* = null;
            }
        }
        self.verify_hio_buf.deinit();
        self.step_done_ev.deinit();
        self.commit_done_ev.deinit();
        self.commit_hc.destroy();
        self.commit_stream.deinit();
        alloc.free(self.h_zero_stage);
        alloc.free(self.h_emb_stage);
        alloc.free(self.steps_host);
        alloc.free(self.tok_host);
        self.ple_emb_buf.deinit();
        self.scratch_buf.deinit();
        for (self.weight_bufs.items) |*b| b.deinit();
        self.weight_bufs.deinit(alloc);
        self.ple_table.deinit();
        self.embed_host_buf.deinit();
        if (self.sm120_attn) |*sk| sk.deinit(alloc);
        if (self.cubin_dir_owned.len > 0) alloc.free(self.cubin_dir_owned);
        self.kernels.deinit();
        self.host_hc.destroy();
        self.hc.destroy();
        self.ple_dma_ev.deinit();
        self.ple_dma_stream.deinit();
        self.stream.deinit();
        self.dev.deinit();
        alloc.destroy(self);
    }

    pub fn resetSlot(self: *CudaHintExecutor, slot: u32) !void {
        if (slot >= self.max_slots) return error.InvalidSlot;
        try self.drainCommit();
        var st = &(self.slots[slot] orelse return error.InvalidSlot);
        // Fast device-side VRAM memset (`cuda.memsetD8`, <0.1 ms vs ~17 ms PCIe H2D!).
        // All 30 GDN layers live contiguously at the start of `st.buf`.
        const gdn_start = st.gdn[0].state;
        const gdn_end = st.gdn[N_GDN_LAYERS - 1].conv_hist + GDN_CONV_HIST * GDN_C * @sizeOf(f32);
        try cuda.memsetD8(self.stream, st.buf, @intCast(gdn_start - st.base_addr), 0, @intCast(gdn_end - gdn_start));
        for (0..N_QSA_LAYERS) |fi| {
            try cuda.memsetD8(self.stream, st.buf, @intCast(st.qsa[fi].idx_tail - st.base_addr), 0, QSA_BLK_SZ * QSA_ID * @sizeOf(f32));
            try cuda.memsetD8(self.stream, st.buf, @intCast(st.qsa[fi].idx_dead - st.base_addr), 0, QSA_ID * @sizeOf(f32));
        }
        try cuda.memsetD8(self.stream, st.buf, @intCast(st.ple_conv_hist - st.base_addr), 0, PLE_HIST_LEN * HC_DIM * @sizeOf(f32));
        try cuda.streamSynchronize(self.stream);
        for (0..N_QSA_LAYERS) |fi| {
            st.qsa[fi].tail_len = 0;
            st.qsa[fi].nb_cached = 0;
        }
        @memset(&st.ple_prev_toks, self.cfg.ngram_eos);
        st.ple_prev_valid = false;
        st.kv_pos = 0;
        if (slot == 0) {
            self.last_verify_t = 0;
            self.last_r_rows = 0;
        }
    }

    pub inline fn sptr(self: *const CudaHintExecutor, off: usize) u64 {
        return self.scratch_addr + off;
    }

    pub inline fn vhptr(self: *const CudaHintExecutor, off: usize) u64 {
        return self.verify_hio_addr + off;
    }

    pub fn hasDecodeVerify(self: *const CudaHintExecutor) bool {
        return self.sm120_attn != null and self.sm120_attn.?.dec != null and self.streamer == null;
    }

    /// Registers all HINT + SM120 kernels used inside `HintMtpDrafter` with `runner` so
    /// CUDA 12.4 Conditional Graphs (`CondGraphRunner`) replay with identical PDL/cluster attrs.
    pub fn registerMtpCondKernels(self: *const CudaHintExecutor, runner: *cond_graph.CondGraphRunner) !void {
        const plain: cuda.LaunchAttrs = .{};
        const pdl: cuda.LaunchAttrs = .{ .programmatic_dependent_launch = true };
        const cluster8_pdl: cuda.LaunchAttrs = .{ .cluster_dim = .{ 8, 1, 1 }, .programmatic_dependent_launch = true };

        // 1. Register HINT cubin kernels used by MTP
        var hcache = try HintKernels.HintCubinCache.init(self.dev, self.alloc, self.cubin_dir_owned);
        defer hcache.deinit();
        const regH = struct {
            fn f(r: *cond_graph.CondGraphRunner, c: *HintKernels.HintCubinCache, pipe: qs.Pipeline, fname: []const u8, sym: [:0]const u8, attrs: cuda.LaunchAttrs) !void {
                const bytes = try c.get(fname);
                try r.registerKernel(pipe, fname, bytes, sym, attrs);
            }
        }.f;
        const hk = &self.kernels;
        try regH(runner, &hcache, hk.fwht_f32, "hint_fwht256_quant.cubin", "hint_fwht256_quant_f32_kernel", pdl);
        try regH(runner, &hcache, hk.fwht_bf16, "hint_fwht256_quant.cubin", "hint_fwht256_quant_bf16_kernel", pdl);
        try regH(runner, &hcache, hk.embed_lookup_broadcast_f32, "hint_ops.cubin", "hint_embed_lookup_broadcast_f32_kernel", pdl);
        try regH(runner, &hcache, hk.ple_gate_gv_norm, "hint_ops.cubin", "hint_ple_gate_gv_norm_f32_kernel", pdl);
        try regH(runner, &hcache, hk.ple_dilated_conv_add_verify, "hint_ops.cubin", "hint_ple_dilated_conv_add_verify_f32_kernel", pdl);
        try regH(runner, &hcache, hk.gdn_out_norm_fwht_f32, "hint_ops.cubin", "hint_gdn_out_norm_fwht_f32_kernel", pdl);
        try regH(runner, &hcache, hk.split_idx_qk, "hint_ops.cubin", "hint_split_idx_qk_f32_kernel", pdl);
        try regH(runner, &hcache, hk.copy_indexed_f32, "hint_ops.cubin", "hint_copy_indexed_f32_kernel", plain);
        try regH(runner, &hcache, hk.hc_write_norm_fwht_inj_bf16, "hint_ops.cubin", "hint_hc_write_norm_fwht_inj_bf16_kernel", pdl);
        try regH(runner, &hcache, hk.moe_combine_hc_write_norm_fwht_inj_bf16, "hint_ops.cubin", "hint_moe_combine_hc_write_norm_fwht_inj_bf16_kernel", pdl);
        try regH(runner, &hcache, hk.hc_inj_finalize, "hint_ops.cubin", "hint_hc_inj_finalize_f32_kernel", pdl);
        try regH(runner, &hcache, hk.hc_silu_scale_fwht_f32, "hint_ops.cubin", "hint_hc_silu_scale_fwht256_quant_f32_kernel", pdl);
        try regH(runner, &hcache, hk.hc_mix_fwht_bf16, "hint_ops.cubin", "hint_hc_mix_fwht_bf16_kernel", pdl);
        try regH(runner, &hcache, hk.hc_write, "hint_ops.cubin", "hint_hc_write_f32_kernel", pdl);
        try regH(runner, &hcache, hk.mtp_pre_fc_norm_fwht, "hint_ops.cubin", "hint_mtp_pre_fc_norm_fwht_f32_kernel", pdl);
        try regH(runner, &hcache, hk.mtp_combine_r, "hint_ops.cubin", "hint_mtp_combine_r_f32_kernel", pdl);
        try regH(runner, &hcache, hk.bf16_router_sg, "hint_ops.cubin", "hint_bf16_router_sg_f32_kernel", pdl);
        try regH(runner, &hcache, hk.moe_router_topk8_group, "hint_ops.cubin", "hint_moe_router_topk8_group_f32_kernel", pdl);
        try regH(runner, &hcache, hk.swiglu_fwht_quant, "hint_ops.cubin", "hint_swiglu_fwht256_quant_f32_kernel", pdl);
        try regH(runner, &hcache, hk.moe_combine, "hint_ops.cubin", "hint_moe_combine_f32_kernel", pdl);
        try regH(runner, &hcache, hk.argmax_stage1, "hint_ops.cubin", "hint_argmax_stage1_f32_kernel", plain);
        try regH(runner, &hcache, hk.argmax_stage2, "hint_ops.cubin", "hint_argmax_stage2_f32_kernel", plain);

        // Dense decode/verify kernels across all 4 widths
        const d_gemv_syms = [4][:0]const u8{ "hint_dense_gemv_w4_f32", "hint_dense_gemv_w5_f32", "hint_dense_gemv_w6_f32", "hint_dense_gemv_w8_f32" };
        const d_sm_syms = [4][:0]const u8{ "hint_dense_gemv_smalln_w4_f32", "hint_dense_gemv_smalln_w5_f32", "hint_dense_gemv_smalln_w6_f32", "hint_dense_gemv_smalln_w8_f32" };
        const d_smd_syms = [4][:0]const u8{ "hint_dense_gemv_smalln_dual_w4_f32", "hint_dense_gemv_smalln_dual_w5_f32", "hint_dense_gemv_smalln_dual_w6_f32", "hint_dense_gemv_smalln_dual_w8_f32" };
        const d_map_syms = [4][:0]const u8{ "hint_dense_gemv_mapped_w4_f32", "hint_dense_gemv_mapped_w5_f32", "hint_dense_gemv_mapped_w6_f32", "hint_dense_gemv_mapped_w8_f32" };
        const d_bf_syms = [4][:0]const u8{ "hint_dense_gemv_w4_bf16", "hint_dense_gemv_w5_bf16", "hint_dense_gemv_w6_bf16", "hint_dense_gemv_w8_bf16" };
        const d_vtc_syms = [4][:0]const u8{ "hint_dense_verify_tc_w4_f32", "hint_dense_verify_tc_w5_f32", "hint_dense_verify_tc_w6_f32", "hint_dense_verify_tc_w8_f32" };
        const d_vtck_syms = [4][:0]const u8{ "hint_dense_verify_tc_ks2_w4_f32", "hint_dense_verify_tc_ks2_w5_f32", "hint_dense_verify_tc_ks2_w6_f32", "hint_dense_verify_tc_ks2_w8_f32" };
        const d_vtcbf_syms = [4][:0]const u8{ "hint_dense_verify_tc_w4_bf16", "hint_dense_verify_tc_w5_bf16", "hint_dense_verify_tc_w6_bf16", "hint_dense_verify_tc_w8_bf16" };
        for (0..4) |i| {
            try regH(runner, &hcache, hk.dense_gemv[i], "hint_dense.cubin", d_gemv_syms[i], pdl);
            try regH(runner, &hcache, hk.dense_gemv_smalln[i], "hint_dense.cubin", d_sm_syms[i], pdl);
            try regH(runner, &hcache, hk.dense_gemv_smalln_dual[i], "hint_dense.cubin", d_smd_syms[i], pdl);
            try regH(runner, &hcache, hk.dense_gemv_mapped[i], "hint_dense.cubin", d_map_syms[i], pdl);
            try regH(runner, &hcache, hk.dense_gemv_bf16[i], "hint_dense.cubin", d_bf_syms[i], pdl);
            try regH(runner, &hcache, hk.dense_verify_tc[i], "hint_dense.cubin", d_vtc_syms[i], pdl);
            try regH(runner, &hcache, hk.dense_verify_tc_ks2[i], "hint_dense.cubin", d_vtck_syms[i], pdl);
            try regH(runner, &hcache, hk.dense_verify_tc_bf16[i], "hint_dense.cubin", d_vtcbf_syms[i], pdl);
        }
        try regH(runner, &hcache, hk.dense_gemv_r16_w4, "hint_dense.cubin", "hint_dense_gemv_r16_w4_f32", pdl);
        try regH(runner, &hcache, hk.dense_gemv_v8_w4, "hint_dense.cubin", "hint_dense_gemv_v8_w4_f32", pdl);
        try regH(runner, &hcache, hk.dense_gemv_v8_w8, "hint_dense.cubin", "hint_dense_gemv_v8_w8_f32", pdl);
        try regH(runner, &hcache, hk.dense_lmhead_w4, "hint_dense.cubin", "hint_dense_lmhead_w4_f32", pdl);
        try regH(runner, &hcache, hk.dense_lmhead_w8, "hint_dense.cubin", "hint_dense_lmhead_w8_f32", pdl);
        const lm_ref_syms = [4][:0]const u8{
            "hint_lmhead_refine_w4_kernel",
            "hint_lmhead_refine_w5_kernel",
            "hint_lmhead_refine_w6_kernel",
            "hint_lmhead_refine_w8_kernel",
        };
        for (0..4) |i| {
            try regH(runner, &hcache, hk.lmhead_refine[i], "hint_dense.cubin", lm_ref_syms[i], pdl);
        }
        const lm_scr_p2_syms = [MAX_VERIFY_T][:0]const u8{
            "hint_lmhead_screen_1b_m1_p2_kernel",
            "hint_lmhead_screen_1b_m2_p2_kernel",
            "hint_lmhead_screen_1b_m3_p2_kernel",
            "hint_lmhead_screen_1b_m4_p2_kernel",
            "hint_lmhead_screen_1b_m5_p2_kernel",
            "hint_lmhead_screen_1b_m6_p2_kernel",
            "hint_lmhead_screen_1b_m7_p2_kernel",
            "hint_lmhead_screen_1b_m8_p2_kernel",
        };
        const lm_scr_p3_syms = [MAX_VERIFY_T][:0]const u8{
            "hint_lmhead_screen_1b_m1_p3_kernel",
            "hint_lmhead_screen_1b_m2_p3_kernel",
            "hint_lmhead_screen_1b_m3_p3_kernel",
            "hint_lmhead_screen_1b_m4_p3_kernel",
            "hint_lmhead_screen_1b_m5_p3_kernel",
            "hint_lmhead_screen_1b_m6_p3_kernel",
            "hint_lmhead_screen_1b_m7_p3_kernel",
            "hint_lmhead_screen_1b_m8_p3_kernel",
        };
        for (0..MAX_VERIFY_T) |mi| {
            try regH(runner, &hcache, hk.lmhead_screen_1b_p2[mi], "hint_dense.cubin", lm_scr_p2_syms[mi], pdl);
            try regH(runner, &hcache, hk.lmhead_screen_1b_p3[mi], "hint_dense.cubin", lm_scr_p3_syms[mi], pdl);
        }
        // `hint_fwht256_quant_bf16_kernel` and `hint_hc_up_mix_fwht_a128` trigger PDL before finishing
        // `x_q`/`x_s_bm` stores, so `lmhead_x_bplanes` must run plain (no PDL) to avoid reading stale inputs.
        try regH(runner, &hcache, hk.lmhead_x_bplanes, "hint_dense.cubin", "hint_lmhead_x_bplanes_kernel", .{});
        try regH(runner, &hcache, hk.lmhead_screen_1b_mtp_t0_p3, "hint_dense.cubin", "hint_lmhead_screen_1b_mtp_t0_p3_kernel", pdl);
        try regH(runner, &hcache, hk.lmhead_select_global, "hint_dense.cubin", "hint_lmhead_select_global_kernel", pdl);
        try regH(runner, &hcache, hk.lmhead_cand_argmax, "hint_dense.cubin", "hint_lmhead_cand_argmax_kernel", pdl);
        try regH(runner, &hcache, hk.lmhead_cand_top_prob, "hint_dense.cubin", "hint_lmhead_cand_top_prob_kernel", pdl);
        try regH(runner, &hcache, hk.lmhead_cand_sampler_topk, "hint_dense.cubin", "hint_lmhead_cand_sampler_topk_kernel", pdl);
        try regH(runner, &hcache, hk.hc_silu_up_w4_bf16, "hint_dense.cubin", "hint_hc_silu_up_w4_bf16", pdl);
        try regH(runner, &hcache, hk.hc_silu_up_w8_bf16, "hint_dense.cubin", "hint_hc_silu_up_w8_bf16", pdl);
        try regH(runner, &hcache, hk.hc_down_imma_sk8_w4, "hint_dense.cubin", "hint_hc_down_imma_sk8_w4_f32", pdl);
        try regH(runner, &hcache, hk.hc_down_imma_sk8_w5, "hint_dense.cubin", "hint_hc_down_imma_sk8_w5_f32", pdl);
        try regH(runner, &hcache, hk.hc_down_imma_sk8_w8, "hint_dense.cubin", "hint_hc_down_imma_sk8_w8_f32", pdl);
        try regH(runner, &hcache, hk.hc_silu_up_sk8_w4_bf16, "hint_dense.cubin", "hint_hc_silu_up_sk8_w4_bf16", pdl);
        try regH(runner, &hcache, hk.hc_silu_up_sk8_w5_bf16, "hint_dense.cubin", "hint_hc_silu_up_sk8_w5_bf16", pdl);
        try regH(runner, &hcache, hk.hc_silu_up_sk8_w8_bf16, "hint_dense.cubin", "hint_hc_silu_up_sk8_w8_bf16", pdl);
        try regH(runner, &hcache, hk.hc_silu_up_mix_sk8_w4, "hint_dense.cubin", "hint_hc_silu_up_mix_sk8_w4_f32", pdl);
        try regH(runner, &hcache, hk.hc_silu_up_mix_sk8_w8, "hint_dense.cubin", "hint_hc_silu_up_mix_sk8_w8_f32", pdl);
        try regH(runner, &hcache, hk.hc_silu_up_mix_fwht_cluster_sk8_w4, "hint_dense.cubin", "hint_hc_silu_up_mix_fwht_cluster_sk8_w4_f32", cluster8_pdl);
        try regH(runner, &hcache, hk.hc_silu_up_mix_fwht_cluster_sk8_w8, "hint_dense.cubin", "hint_hc_silu_up_mix_fwht_cluster_sk8_w8_f32", cluster8_pdl);
        try regH(runner, &hcache, hk.hc_red_silu_fwht_sk8, "hint_dense.cubin", "hint_hc_red_silu_fwht_sk8_f32", pdl);
        try regH(runner, &hcache, hk.hc_up_mix_fwht_a128_w4, "hint_dense.cubin", "hint_hc_up_mix_fwht_a128_w4_f32", pdl);
        try regH(runner, &hcache, hk.hc_up_mix_fwht_a128_w5, "hint_dense.cubin", "hint_hc_up_mix_fwht_a128_w5_f32", pdl);
        try regH(runner, &hcache, hk.hc_up_mix_fwht_a128_w8, "hint_dense.cubin", "hint_hc_up_mix_fwht_a128_w8_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks1_w4_bf16, "hint_dense.cubin", "hint_dense_imma_qt_ks1_w4_bf16", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks1_w8_bf16, "hint_dense.cubin", "hint_dense_imma_qt_ks1_w8_bf16", pdl);
        const cluster2_pdl: cuda.LaunchAttrs = .{ .cluster_dim = .{ 2, 1, 1 }, .programmatic_dependent_launch = true };
        try regH(runner, &hcache, hk.qsa_verify_attn_merge_fwht, "hint_ops.cubin", "hint_qsa_verify_attn_merge_fwht_f32_kernel", pdl);
        try regH(runner, &hcache, hk.qsa_draft_merge_fwht, "hint_ops.cubin", "hint_qsa_draft_merge_fwht_f32_kernel", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks2_w4, "hint_dense.cubin", "hint_dense_imma_qt_ks2_w4_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks2_w8, "hint_dense.cubin", "hint_dense_imma_qt_ks2_w8_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks4_w4, "hint_dense.cubin", "hint_dense_imma_qt_ks4_w4_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks4_w5, "hint_dense.cubin", "hint_dense_imma_qt_ks4_w5_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks4_w8, "hint_dense.cubin", "hint_dense_imma_qt_ks4_w8_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks8_w4, "hint_dense.cubin", "hint_dense_imma_qt_ks8_w4_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks8_w5, "hint_dense.cubin", "hint_dense_imma_qt_ks8_w5_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks8_w8, "hint_dense.cubin", "hint_dense_imma_qt_ks8_w8_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks16_w4, "hint_dense.cubin", "hint_dense_imma_qt_ks16_w4_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks16_w5, "hint_dense.cubin", "hint_dense_imma_qt_ks16_w5_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks16_w8, "hint_dense.cubin", "hint_dense_imma_qt_ks16_w8_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks8_dual_w4, "hint_dense.cubin", "hint_dense_imma_qt_ks8_dual_w4_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_ks8_dual_w8, "hint_dense.cubin", "hint_dense_imma_qt_ks8_dual_w8_f32", pdl);
        try regH(runner, &hcache, hk.dense_imma_qt_cl2_dual_w8, "hint_dense.cubin", "hint_dense_imma_qt_cl2_dual_w8_f32", cluster2_pdl);
        // Also dense_gemm_tc for M=2..8 large fallback (e.g. lm_head or fc_hidden with m_hc > 8)
        const d_tc_syms = [4][:0]const u8{ "hint_dense_gemm_tc_w4_f32", "hint_dense_gemm_tc_w5_f32", "hint_dense_gemm_tc_w6_f32", "hint_dense_gemm_tc_w8_f32" };
        const d_tc_bf_syms = [4][:0]const u8{ "hint_dense_gemm_tc_w4_bf16", "hint_dense_gemm_tc_w5_bf16", "hint_dense_gemm_tc_w6_bf16", "hint_dense_gemm_tc_w8_bf16" };
        const d_tc128_syms = [4][:0]const u8{ "hint_dense_gemm_tc128_w4_f32", "hint_dense_gemm_tc128_w5_f32", "hint_dense_gemm_tc128_w6_f32", "hint_dense_gemm_tc128_w8_f32" };
        const d_tc128_bf_syms = [4][:0]const u8{ "hint_dense_gemm_tc128_w4_bf16", "hint_dense_gemm_tc128_w5_bf16", "hint_dense_gemm_tc128_w6_bf16", "hint_dense_gemm_tc128_w8_bf16" };
        for (0..4) |i| {
            try regH(runner, &hcache, hk.dense_gemm_tc[i], "hint_dense.cubin", d_tc_syms[i], plain);
            try regH(runner, &hcache, hk.dense_gemm_tc_bf16[i], "hint_dense.cubin", d_tc_bf_syms[i], plain);
            try regH(runner, &hcache, hk.dense_gemm_tc128[i], "hint_dense.cubin", d_tc128_syms[i], plain);
            try regH(runner, &hcache, hk.dense_gemm_tc128_bf16[i], "hint_dense.cubin", d_tc128_bf_syms[i], plain);
        }
        try regH(runner, &hcache, hk.dense_gemm_tc64_w4, "hint_dense.cubin", "hint_dense_gemm_tc64_w4_f32", plain);
        try regH(runner, &hcache, hk.dense_gemm_tc64_w4_bf16, "hint_dense.cubin", "hint_dense_gemm_tc64_w4_bf16", plain);
        try regH(runner, &hcache, hk.dense_gemm_tc64_w8, "hint_dense.cubin", "hint_dense_gemm_tc64_w8_f32", plain);
        try regH(runner, &hcache, hk.dense_gemm_tc64_w8_bf16, "hint_dense.cubin", "hint_dense_gemm_tc64_w8_bf16", plain);

        // MoE grouped GEMV kernels across all 6 widths
        const m_grp_syms = [6][:0]const u8{
            "hint_moe_gemv_grouped_w2_f32",
            "hint_moe_gemv_grouped_w3_f32",
            "hint_moe_gemv_grouped_w4_f32",
            "hint_moe_gemv_grouped_w5_f32",
            "hint_moe_gemv_grouped_w6_f32",
            "hint_moe_gemv_grouped_w8_f32",
        };
        for (0..6) |i| {
            try regH(runner, &hcache, hk.moe_gemv_grouped[i], "hint_moe.cubin", m_grp_syms[i], pdl);
        }
        try regH(runner, &hcache, hk.moe_gemv_grouped_r8_w4, "hint_moe.cubin", "hint_moe_gemv_grouped_r8_w4_f32", pdl);
        try regH(runner, &hcache, hk.moe_imma_qt_w2, "hint_moe.cubin", "hint_moe_imma_qt_w2_f32", pdl);
        try regH(runner, &hcache, hk.moe_imma_qt_w3, "hint_moe.cubin", "hint_moe_imma_qt_w3_f32", pdl);
        try regH(runner, &hcache, hk.moe_imma_qt_w4, "hint_moe.cubin", "hint_moe_imma_qt_w4_f32", pdl);
        try regH(runner, &hcache, hk.moe_imma_qt_w8, "hint_moe.cubin", "hint_moe_imma_qt_w8_f32", pdl);
        try regH(runner, &hcache, hk.moe_coal_w2_k2048, "hint_moe.cubin", "hint_moe_coal_w2_k2048_f32", pdl);
        try regH(runner, &hcache, hk.moe_coal_w2_k512, "hint_moe.cubin", "hint_moe_coal_w2_k512_f32", pdl);
        try regH(runner, &hcache, hk.moe_coal_w4_k2048, "hint_moe.cubin", "hint_moe_coal_w4_k2048_f32", pdl);
        try regH(runner, &hcache, hk.moe_coal_w4_k512, "hint_moe.cubin", "hint_moe_coal_w4_k512_f32", pdl);

        // 2. Register SM120 decode/verify/commit/MTP kernels
        const sk = &(self.sm120_attn orelse return error.UnsupportedOperation);
        const dec = &(sk.dec orelse return error.UnsupportedOperation);
        var scache = try HintKernels.HintCubinCache.init(self.dev, self.alloc, sk.dir_owned);
        defer scache.deinit();
        try regH(runner, &scache, dec.gdn_gates_win, "gdn_window.cubin", SYM_GDN_GATES_WIN, pdl);
        try regH(runner, &scache, dec.gdn_seg_conv_8, "gdn_window.cubin", SYM_GDN_SEG_CONV_8, pdl);
        try regH(runner, &scache, dec.gdn_rec_split_8, "gdn_window.cubin", SYM_GDN_REC_SPLIT_8, pdl);
        try regH(runner, &scache, dec.qsa_idx_post, "qsa_dec_fused.cubin", SYM_QSA_IDX_POST, pdl);
        try regH(runner, &scache, dec.qsa_bs_1, "qsa_select.cubin", SYM_QSA_BS_1, pdl);
        try regH(runner, &scache, dec.qsa_bs_2, "qsa_select.cubin", SYM_QSA_BS_2, pdl);
        try regH(runner, &scache, dec.qsa_bs_4, "qsa_select.cubin", SYM_QSA_BS_4, pdl);
        try regH(runner, &scache, dec.qsa_bs_4x4, "qsa_select.cubin", SYM_QSA_BS_4X4, pdl);
        try regH(runner, &scache, dec.qsa_topk_cluster, "qsa_select.cubin", SYM_QSA_TOPK_CLUSTER, cluster8_pdl);
        try regH(runner, &scache, dec.qsa_kv_post, "qsa_dec_fused.cubin", SYM_QSA_KV_POST, plain);
        try regH(runner, &scache, dec.qsa_q_post, "qsa_dec_fused.cubin", SYM_QSA_Q_POST, plain);
        try regH(runner, &scache, dec.qsa_verify_attn_1, "qsa_dec_attn.cubin", SYM_QSA_VERIFY_ATTN_1, pdl);
        try regH(runner, &scache, dec.qsa_verify_attn_wide, "qsa_dec_attn.cubin", SYM_QSA_VERIFY_ATTN_WIDE, pdl);
        try regH(runner, &scache, dec.qsa_verify_attn_merge, "qsa_dec_attn.cubin", SYM_QSA_VERIFY_ATTN_MERGE, pdl);
        try regH(runner, &scache, dec.sampler_greedy_cluster, "sampler.cubin", SYM_SAMPLER_GREEDY_CLUSTER, cluster8_pdl);
        try regH(runner, &scache, dec.sampler_greedy_top_prob, "sampler.cubin", SYM_SAMPLER_GREEDY_TOP_PROB, cluster8_pdl);
        try regH(runner, &scache, dec.sampler_sort, "sampler.cubin", SYM_SAMPLER_SORT, plain);
        try regH(runner, &scache, dec.sampler_one_block, "sampler.cubin", SYM_SAMPLER_ONE_BLOCK, plain);
        try regH(runner, &scache, dec.gdn_commit_begin, "verify_kernels.cubin", SYM_GDN_COMMIT_BEGIN, plain);
        try regH(runner, &scache, dec.gdn_commit_layers, "verify_kernels.cubin", SYM_GDN_COMMIT_LAYERS, plain);
        try regH(runner, &scache, dec.qsa_commit_layers, "native_qsa_indexer.cubin", SYM_QSA_COMMIT_LAYERS, plain);
        try regH(runner, &scache, dec.mtp_stage, "verify_kernels.cubin", SYM_MTP_STAGE, plain);
        try regH(runner, &scache, dec.mtp_step_end, "verify_kernels.cubin", SYM_MTP_STEP_END, plain);
        try regH(runner, &scache, dec.window_ids, "verify_kernels.cubin", SYM_WINDOW_IDS, plain);
        try regH(runner, &scache, dec.draft_attn_chunk, "qsa_dec_attn.cubin", SYM_DRAFT_ATTN_CHUNK, pdl);
        try regH(runner, &scache, dec.draft_merge, "qsa_dec_attn.cubin", SYM_DRAFT_MERGE, pdl);
    }

    fn ensureVerifyRunner(self: *CudaHintExecutor) ?*cond_graph.CondGraphRunner {
        if (self.verify_runner != null) return &self.verify_runner.?;
        if (self.verify_runner_tried or !self.hasDecodeVerify()) return null;
        self.verify_runner_tried = true;
        var runner = (cond_graph.CondGraphRunner.init(self.alloc, self.dev) catch return null) orelse return null;
        self.registerMtpCondKernels(&runner) catch {
            runner.deinit();
            return null;
        };
        self.verify_runner = runner;
        return &self.verify_runner.?;
    }

    pub fn lastResidualAddr(self: *const CudaHintExecutor) u64 {
        return self.sptr(self.o.R);
    }

    pub fn lastResidualIsBf16(self: *const CudaHintExecutor) bool {
        return self.last_r_is_bf16;
    }

    pub fn lastResidualRows(self: *const CudaHintExecutor) usize {
        return self.last_r_rows;
    }

    pub fn drainCommit(self: *CudaHintExecutor) !void {
        if (self.verify_runner) |*vr| {
            try vr.syncCommitIfBusy();
        }
        if (self.commit_cmd) |*cmd| {
            _ = try cmd.wait();
            cmd.release();
            self.commit_cmd = null;
        }
    }

    pub fn encodeFwhtQuant(self: *CudaHintExecutor, ce: HintEnc, x_in: u64, x_q: u64, x_s_bm: u64, x_s_rm: u64, m: i32, k: i32) !void {
        try ce.bind(self.kernels.fwht_f32);
        try ce.setVal(&x_in, 0);
        try ce.setVal(&x_q, 1);
        try ce.setVal(&x_s_bm, 2);
        try ce.setVal(&x_s_rm, 3);
        try ce.setVal(&m, 4);
        try ce.setVal(&k, 5);
        const nb: u32 = @intCast(@divExact(k, 256));
        const gy: u32 = @intCast(@divTrunc(m + 3, 4));
        try ce.launch(.{ nb, gy, 1 }, .{ 32, 4, 1 });
    }

    pub fn encodeFwhtQuantBf16(self: *CudaHintExecutor, ce: HintEnc, x_in: u64, x_q: u64, x_s_bm: u64, x_s_rm: u64, m: i32, k: i32) !void {
        try ce.bind(self.kernels.fwht_bf16);
        try ce.setVal(&x_in, 0);
        try ce.setVal(&x_q, 1);
        try ce.setVal(&x_s_bm, 2);
        try ce.setVal(&x_s_rm, 3);
        try ce.setVal(&m, 4);
        try ce.setVal(&k, 5);
        const nb: u32 = @intCast(@divExact(k, 256));
        const gy: u32 = @intCast(@divTrunc(m + 3, 4));
        try ce.launch(.{ nb, gy, 1 }, .{ 32, 4, 1 });
    }

    fn encodeFwhtQuantF16(self: *CudaHintExecutor, ce: HintEnc, x_in: u64, x_q: u64, x_s_bm: u64, x_s_rm: u64, m: i32, k: i32) !void {
        try ce.bind(self.kernels.fwht_f16);
        try ce.setVal(&x_in, 0);
        try ce.setVal(&x_q, 1);
        try ce.setVal(&x_s_bm, 2);
        try ce.setVal(&x_s_rm, 3);
        try ce.setVal(&m, 4);
        try ce.setVal(&k, 5);
        const nb: u32 = @intCast(@divExact(k, 256));
        const gy: u32 = @intCast(@divTrunc(m + 3, 4));
        try ce.launch(.{ nb, gy, 1 }, .{ 32, 4, 1 });
    }

    fn encodeUnpackW4(self: *CudaHintExecutor, ce: HintEnc, w_codes: u64, w_mscales: u64, dst_i8: u64, total_elems: usize) !void {
        const total_g32: i32 = @intCast(total_elems >> 5);
        const gx: u32 = @min(@as(u32, 1024), @as(u32, @intCast(@divTrunc(total_g32 + 255, 256))));
        try ce.bind(self.kernels.unpack_w4_to_i8);
        try ce.setVal(&w_codes, 0);
        try ce.setVal(&w_mscales, 1);
        try ce.setVal(&dst_i8, 2);
        try ce.setVal(&total_g32, 3);
        try ce.launch(.{ gx, 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeUnpackW5(self: *CudaHintExecutor, ce: HintEnc, w_codes: u64, w_mscales: u64, dst_i8: u64, total_elems: usize) !void {
        const total_g16: i32 = @intCast(total_elems >> 4);
        const gx: u32 = @min(@as(u32, 1024), @as(u32, @intCast(@divTrunc(total_g16 + 255, 256))));
        try ce.bind(self.kernels.unpack_w5_to_i8);
        try ce.setVal(&w_codes, 0);
        try ce.setVal(&w_mscales, 1);
        try ce.setVal(&dst_i8, 2);
        try ce.setVal(&total_g16, 3);
        try ce.launch(.{ gx, 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeUnpackW2(self: *CudaHintExecutor, ce: HintEnc, w_codes: u64, w_mscales: u64, dst_i8: u64, total_elems: usize) !void {
        const total_b256: i32 = @intCast(total_elems >> 8);
        const gx: u32 = @min(@as(u32, 1024), @as(u32, @intCast(@divTrunc(total_b256 + 15, 16))));
        try ce.bind(self.kernels.unpack_w2_to_i8);
        try ce.setVal(&w_codes, 0);
        try ce.setVal(&w_mscales, 1);
        try ce.setVal(&dst_i8, 2);
        try ce.setVal(&total_b256, 3);
        try ce.launch(.{ gx, 1, 1 }, .{ 256, 1, 1 });
    }

    pub fn encodeDenseLinear(self: *CudaHintExecutor, ce: HintEnc, x_q: u64, x_s_bm: u64, w_in: DenseWeight, y_out: u64, m: i32) !void {
        var w = w_in;
        const nb: i32 = @divTrunc(w.k_in, 256);

        // Wave 5/8 Verify (`M = 2..8`): Cold-DRAM-verified Zero-SMEM `quad_transpose` K-cooperative
        // `mma.sync.m16n8k32`:
        //   - Wave 8 (`micro_w8c`): WITH sLut4, `ks16` crushes `ks8` on `K=4096` (`out_proj`, 40x/rd):
        //     W4 `10.52 -> 7.25 us` (-0.131 ms/rd!), W8 `7.45 -> 7.03 us` (-0.017 ms/rd!).
        if (m >= 1 and m <= 8 and !self.use_wmma and (w.width == .b4 or w.width == .b5 or w.width == .b8)) {
            if (w.n_out >= 512 and w.k_in == 4096) {
                const pipe = switch (w.width) {
                    .b8 => self.kernels.dense_imma_qt_ks16_w8,
                    .b5 => self.kernels.dense_imma_qt_ks16_w5,
                    else => self.kernels.dense_imma_qt_ks16_w4,
                };
                try ce.bind(pipe);
                try ce.setVal(&x_q, 0);
                try ce.setVal(&x_s_bm, 1);
                try ce.setVal(&w.codes, 2);
                try ce.setVal(&w.mscales, 3);
                try ce.setVal(&w.scales, 4);
                try ce.setVal(&y_out, 5);
                try ce.setVal(&m, 6);
                try ce.setVal(&w.n_out, 7);
                try ce.setVal(&w.k_in, 8);
                try ce.launch(.{ @intCast(@divTrunc(w.n_out + 15, 16)), 1, 1 }, .{ 512, 1, 1 });
                return;
            } else if (w.n_out >= 512 and w.n_out < 65536 and w.k_in == 2048) {
                const use_ks4 = (w.n_out >= 8192);
                const pipe = if (use_ks4)
                    switch (w.width) {
                        .b8 => self.kernels.dense_imma_qt_ks4_w8,
                        .b5 => self.kernels.dense_imma_qt_ks4_w5,
                        else => self.kernels.dense_imma_qt_ks4_w4,
                    }
                else switch (w.width) {
                    .b8 => self.kernels.dense_imma_qt_ks8_w8,
                    .b5 => self.kernels.dense_imma_qt_ks8_w5,
                    else => self.kernels.dense_imma_qt_ks8_w4,
                };
                const bdim: u32 = if (use_ks4) 128 else 256;
                try ce.bind(pipe);
                try ce.setVal(&x_q, 0);
                try ce.setVal(&x_s_bm, 1);
                try ce.setVal(&w.codes, 2);
                try ce.setVal(&w.mscales, 3);
                try ce.setVal(&w.scales, 4);
                try ce.setVal(&y_out, 5);
                try ce.setVal(&m, 6);
                try ce.setVal(&w.n_out, 7);
                try ce.setVal(&w.k_in, 8);
                try ce.launch(.{ @intCast(@divTrunc(w.n_out + 15, 16)), 1, 1 }, .{ bdim, 1, 1 });
                return;
            } else if (w.n_out >= 65536 and w.k_in == 2048) {
                // Wave 9 (`micro_w9b`/`micro_w9c`): `ks8` (`256` thr) beats `ks4_w4` (`212.4 vs 227.3 us`)
                // on HINT4 W4 AND beats `dense_gemv_w8` (`308.2 vs 323.2 us`, 1.65 TB/s!) on HINT8 W8!
                const pipe = switch (w.width) {
                    .b8 => self.kernels.dense_imma_qt_ks8_w8,
                    .b5 => self.kernels.dense_imma_qt_ks8_w5,
                    else => self.kernels.dense_imma_qt_ks8_w4,
                };
                try ce.bind(pipe);
                try ce.setVal(&x_q, 0);
                try ce.setVal(&x_s_bm, 1);
                try ce.setVal(&w.codes, 2);
                try ce.setVal(&w.mscales, 3);
                try ce.setVal(&w.scales, 4);
                try ce.setVal(&y_out, 5);
                try ce.setVal(&m, 6);
                try ce.setVal(&w.n_out, 7);
                try ce.setVal(&w.k_in, 8);
                try ce.launch(.{ @intCast(@divTrunc(w.n_out + 15, 16)), 1, 1 }, .{ 256, 1, 1 });
                return;
            }
        }

        // Wave 4 Prefill (`m >= 64`): one-shot W4/W5 -> I8 unpack (~0.01 ms/mat!) upgrades ALL
        // HINT4/HINT5 dense prefill GEMMs to full 574-TOPS `BK=128` W8 Tensor Cores.
        if (m >= 64 and !self.use_wmma and (w.width == .b4 or w.width == .b5)) {
            const w_elems: usize = @as(usize, @intCast(w.n_out)) * @as(usize, @intCast(w.k_in));
            if (w_elems <= self.o.unpack_w_bytes) {
                const dst_i8 = self.sptr(self.o.unpack_w);
                if (w.width == .b5) {
                    try self.encodeUnpackW5(ce, w.codes, w.mscales, dst_i8, w_elems);
                } else {
                    try self.encodeUnpackW4(ce, w.codes, w.mscales, dst_i8, w_elems);
                }
                w.width = .b8;
                w.codes = dst_i8;
                w.mscales = 0;
            }
        }

        const wi: usize = @backingInt(w.width);
        const use_smalln = (m >= 1 and m <= 8 and w.n_out <= 640 and nb >= 4);
        const use_tc256n_w8 = (m >= 64 and w.width == .b8 and w.n_out == 256 and !self.use_wmma);
        const use_tc256n_w4 = (m >= 64 and w.width == .b4 and w.n_out == 256 and !self.use_wmma);
        const use_tc64_w8 = (m >= 64 and w.width == .b8 and w.n_out <= 640 and w.n_out != 512 and !use_tc256n_w8 and !self.use_wmma);
        const use_tc64_w4 = (m >= 64 and w.width == .b4 and w.n_out <= 640 and !use_tc256n_w4 and !self.use_wmma);
        const use_tc64m_w8 = (m >= 64 and w.width == .b8 and !use_tc256n_w8 and !use_tc64_w8 and self.use_tc64m_dense and !self.use_wmma);
        const use_tc64m_w4 = (m >= 64 and w.width == .b4 and !use_tc256n_w4 and !use_tc64_w4 and self.use_tc64m_dense and !self.use_wmma);
        const use_tc128 = (m >= 64 and !use_tc256n_w8 and !use_tc256n_w4 and !use_tc64_w8 and !use_tc64_w4 and !use_tc64m_w8 and !use_tc64m_w4 and !self.use_wmma);
        const pipe = if (use_smalln)
            self.kernels.dense_gemv_smalln[wi]
        else if (m < 16)
            self.kernels.dense_gemv[wi]
        else if (self.use_wmma)
            self.kernels.dense_gemm_wmma[wi]
        else if (use_tc256n_w8)
            self.kernels.dense_gemm_tc256n_w8
        else if (use_tc256n_w4)
            self.kernels.dense_gemm_tc256n_w4
        else if (use_tc64_w8)
            self.kernels.dense_gemm_tc64_w8
        else if (use_tc64_w4)
            self.kernels.dense_gemm_tc64_w4
        else if (use_tc64m_w8)
            self.kernels.dense_gemm_tc64m_w8
        else if (use_tc64m_w4)
            self.kernels.dense_gemm_tc64m_w4
        else if (use_tc128)
            self.kernels.dense_gemm_tc128[wi]
        else
            self.kernels.dense_gemm_tc[wi];

        try ce.bind(pipe);
        if (use_tc256n_w8) {
            try ce.setShared(81920);
        } else if (use_tc256n_w4) {
            try ce.setShared(77824);
        } else if (use_tc64_w8 or use_tc64m_w8) {
            try ce.setShared(36864);
        } else if (use_tc64_w4) {
            try ce.setShared(45056);
        } else if (use_tc64m_w4) {
            try ce.setShared(46592);
        } else if (use_tc128) {
            const smem: usize = switch (w.width) {
                .b8 => 98304,
                .b4 => 75776,
                else => 34816,
            };
            try ce.setShared(smem);
        }
        try ce.setVal(&x_q, 0);
        try ce.setVal(&x_s_bm, 1);
        try ce.setVal(&w.codes, 2);
        try ce.setVal(&w.mscales, 3);
        try ce.setVal(&w.scales, 4);
        try ce.setVal(&y_out, 5);
        try ce.setVal(&m, 6);
        try ce.setVal(&w.n_out, 7);
        try ce.setVal(&w.k_in, 8);
        if (use_smalln) {
            // 16 warps (512 thr) = ZERO K-loop for hc_down (K=8192, nb=32) -> 4.89 us W8 / 5.06 us W4!
            const thr: u32 = if (nb >= 32) 512 else if (nb >= 16) 256 else 128;
            try ce.launch(.{ @intCast(w.n_out), 1, 1 }, .{ thr, 1, 1 });
        } else if (m < 16) {
            const use_8w = (w.n_out >= 1024 and (w.width == .b4 or w.n_out >= 65536));
            const gx: u32 = @intCast(if (use_8w) @divTrunc(w.n_out + 7, 8) else @divTrunc(w.n_out + 3, 4));
            const gy: u32 = @intCast(@divTrunc(m + 15, 16));
            const bx: u32 = if (use_8w) 256 else 128;
            try ce.launch(.{ gx, gy, 1 }, .{ bx, 1, 1 });
        } else if (use_tc256n_w8 or use_tc256n_w4) {
            const gy: u32 = @intCast(@divTrunc(m + 63, 64));
            try ce.launch(.{ 1, gy, 1 }, .{ 256, 1, 1 });
        } else if (use_tc64_w8 or use_tc64_w4) {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 63, 64));
            const gy: u32 = @intCast(@divTrunc(m + 127, 128));
            try ce.launch(.{ gx, gy, 1 }, .{ 256, 1, 1 });
        } else if (use_tc64m_w8 or use_tc64m_w4) {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 127, 128));
            const gy: u32 = @intCast(@divTrunc(m + 63, 64));
            try ce.launch(.{ gx, gy, 1 }, .{ 256, 1, 1 });
        } else if (use_tc128) {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 127, 128));
            const gy: u32 = @intCast(@divTrunc(m + 127, 128));
            const bdim: u32 = if (w.width == .b4) 512 else 256;
            try ce.launch(.{ gx, gy, 1 }, .{ bdim, 1, 1 });
        } else {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 63, 64));
            const gy: u32 = @intCast(@divTrunc(m + 63, 64));
            try ce.launch(.{ gx, gy, 1 }, .{ 256, 1, 1 });
        }
    }

    pub fn encodeDenseLinearDualSmallN(
        self: *CudaHintExecutor,
        ce: HintEnc,
        x_q: u64,
        x_s_bm: u64,
        w1: DenseWeight,
        y1: u64,
        w2: DenseWeight,
        y2: u64,
        m: i32,
    ) !void {
        const nb: i32 = @divTrunc(w1.k_in, 256);
        if (w1.width == w2.width and w1.n_out == w2.n_out and w1.k_in == w2.k_in) {
            // Wave 7 (`micro_w6c`/`micro_w7b`): on BOTH W8 and W4 `N<=640, K=2048` cold DRAM,
            // `smalln_dual` (1024 CTAs) beats `ks8_dual` (64 CTAs) by -0.20 ms/rd!
            if (m >= 1 and m <= 8 and w1.n_out <= 640 and nb >= 4 and nb <= 32) {
                const wi: usize = @backingInt(w1.width);
                try ce.bind(self.kernels.dense_gemv_smalln_dual[wi]);
                try ce.setVal(&x_q, 0);
                try ce.setVal(&x_s_bm, 1);
                try ce.setVal(&w1.codes, 2);
                try ce.setVal(&w1.mscales, 3);
                try ce.setVal(&w1.scales, 4);
                try ce.setVal(&y1, 5);
                try ce.setVal(&w2.codes, 6);
                try ce.setVal(&w2.mscales, 7);
                try ce.setVal(&w2.scales, 8);
                try ce.setVal(&y2, 9);
                try ce.setVal(&m, 10);
                try ce.setVal(&w1.n_out, 11);
                try ce.setVal(&w1.k_in, 12);
                try ce.launch(.{ @intCast(w1.n_out * 2), 1, 1 }, .{ 128, 1, 1 });
                return;
            }
        }
        try self.encodeDenseLinear(ce, x_q, x_s_bm, w1, y1, m);
        try self.encodeDenseLinear(ce, x_q, x_s_bm, w2, y2, m);
    }

    pub fn encodeDenseLinearMapped(
        self: *CudaHintExecutor,
        ce: HintEnc,
        x_q: u64,
        x_s_bm: u64,
        w: DenseWeight,
        ids_ptr: u64,
        y_out: u64,
        n_map: i32,
    ) !void {
        const wi: usize = @backingInt(w.width);
        try ce.bind(self.kernels.dense_gemv_mapped[wi]);
        try ce.setVal(&x_q, 0);
        try ce.setVal(&x_s_bm, 1);
        try ce.setVal(&w.codes, 2);
        try ce.setVal(&w.mscales, 3);
        try ce.setVal(&w.scales, 4);
        try ce.setVal(&ids_ptr, 5);
        try ce.setVal(&y_out, 6);
        try ce.setVal(&n_map, 7);
        try ce.setVal(&w.k_in, 8);
        try ce.setVal(&w.n_out, 9);
        if (w.width == .b4 or w.width == .b8) {
            try ce.launch(.{ @intCast(@divTrunc(n_map + 7, 8)), 1, 1 }, .{ 256, 1, 1 });
        } else {
            try ce.launch(.{ @intCast(@divTrunc(n_map + 3, 4)), 1, 1 }, .{ 128, 1, 1 });
        }
    }

    pub fn encodeDenseLinearBf16(self: *CudaHintExecutor, ce: HintEnc, x_q: u64, x_s_bm: u64, w_in: DenseWeight, y_out: u64, m: i32) !void {
        var w = w_in;
        // Wave 6/7 (`micro_w6c`/`micro_w7b`): `imma_qt_ks1` for `hc_up` decode (`K=256, M=2..8`)
        // on BOTH W8 (2.84 vs 3.94 us) and W4 (3.39 vs 4.19 us, sLut4), 0-ULP bit-exact!
        if (m >= 2 and m <= 8 and !self.use_wmma and (w.width == .b8 or w.width == .b4) and w.k_in == 256) {
            const is_w4 = (w.width == .b4);
            try ce.bind(if (is_w4) self.kernels.dense_imma_qt_ks1_w4_bf16 else self.kernels.dense_imma_qt_ks1_w8_bf16);
            try ce.setVal(&x_q, 0);
            try ce.setVal(&x_s_bm, 1);
            try ce.setVal(&w.codes, 2);
            try ce.setVal(&w.mscales, 3);
            try ce.setVal(&w.scales, 4);
            try ce.setVal(&y_out, 5);
            try ce.setVal(&m, 6);
            try ce.setVal(&w.n_out, 7);
            try ce.setVal(&w.k_in, 8);
            if (is_w4) {
                try ce.launch(.{ @intCast(@divTrunc(w.n_out + 127, 128)), 1, 1 }, .{ 256, 1, 1 });
            } else {
                try ce.launch(.{ @intCast(@divTrunc(w.n_out + 63, 64)), 1, 1 }, .{ 128, 1, 1 });
            }
            return;
        }
        if (m >= 64 and !self.use_wmma and (w.width == .b4 or w.width == .b5)) {
            const w_elems: usize = @as(usize, @intCast(w.n_out)) * @as(usize, @intCast(w.k_in));
            if (w_elems <= self.o.unpack_w_bytes) {
                const dst_i8 = self.sptr(self.o.unpack_w);
                if (w.width == .b5) {
                    try self.encodeUnpackW5(ce, w.codes, w.mscales, dst_i8, w_elems);
                } else {
                    try self.encodeUnpackW4(ce, w.codes, w.mscales, dst_i8, w_elems);
                }
                w.width = .b8;
                w.codes = dst_i8;
                w.mscales = 0;
            }
        }
        const wi: usize = @backingInt(w.width);
        const use_tc64_w8 = (m >= 64 and w.width == .b8 and w.n_out <= 640 and w.n_out != 512 and !self.use_wmma);
        const use_tc64_w4 = (m >= 64 and w.width == .b4 and w.n_out <= 640 and !self.use_wmma);
        const use_tc64m_w8 = (m >= 64 and w.width == .b8 and !use_tc64_w8 and self.use_tc64m_dense and !self.use_wmma);
        const use_tc64m_w4 = (m >= 64 and w.width == .b4 and !use_tc64_w4 and self.use_tc64m_dense and !self.use_wmma);
        const use_tc128 = (m >= 64 and !use_tc64_w8 and !use_tc64_w4 and !use_tc64m_w8 and !use_tc64m_w4 and !self.use_wmma);
        const pipe = if (m < 16)
            self.kernels.dense_gemv_bf16[wi]
        else if (use_tc64_w8)
            self.kernels.dense_gemm_tc64_w8_bf16
        else if (use_tc64_w4)
            self.kernels.dense_gemm_tc64_w4_bf16
        else if (use_tc64m_w8)
            self.kernels.dense_gemm_tc64m_w8_bf16
        else if (use_tc64m_w4)
            self.kernels.dense_gemm_tc64m_w4_bf16
        else if (use_tc128)
            self.kernels.dense_gemm_tc128_bf16[wi]
        else
            self.kernels.dense_gemm_tc_bf16[wi];

        try ce.bind(pipe);
        if (use_tc64_w8 or use_tc64m_w8) {
            try ce.setShared(36864);
        } else if (use_tc64_w4) {
            try ce.setShared(45056);
        } else if (use_tc64m_w4) {
            try ce.setShared(46592);
        } else if (use_tc128) {
            const smem: usize = switch (w.width) {
                .b8 => 98304,
                .b4 => 75776,
                else => 34816,
            };
            try ce.setShared(smem);
        }
        try ce.setVal(&x_q, 0);
        try ce.setVal(&x_s_bm, 1);
        try ce.setVal(&w.codes, 2);
        try ce.setVal(&w.mscales, 3);
        try ce.setVal(&w.scales, 4);
        try ce.setVal(&y_out, 5);
        try ce.setVal(&m, 6);
        try ce.setVal(&w.n_out, 7);
        try ce.setVal(&w.k_in, 8);
        if (m < 16) {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 3, 4));
            const gy: u32 = @intCast(@divTrunc(m + 15, 16));
            try ce.launch(.{ gx, gy, 1 }, .{ 128, 1, 1 });
        } else if (use_tc64_w8 or use_tc64_w4) {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 63, 64));
            const gy: u32 = @intCast(@divTrunc(m + 127, 128));
            try ce.launch(.{ gx, gy, 1 }, .{ 256, 1, 1 });
        } else if (use_tc64m_w8 or use_tc64m_w4) {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 127, 128));
            const gy: u32 = @intCast(@divTrunc(m + 63, 64));
            try ce.launch(.{ gx, gy, 1 }, .{ 256, 1, 1 });
        } else if (use_tc128) {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 127, 128));
            const gy: u32 = @intCast(@divTrunc(m + 127, 128));
            const bdim: u32 = if (w.width == .b4) 512 else 256;
            try ce.launch(.{ gx, gy, 1 }, .{ bdim, 1, 1 });
        } else {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 63, 64));
            const gy: u32 = @intCast(@divTrunc(m + 63, 64));
            try ce.launch(.{ gx, gy, 1 }, .{ 256, 1, 1 });
        }
    }

    fn encodeF32ToBf16(self: *CudaHintExecutor, ce: HintEnc, src: u64, dst: u64, count: usize) !void {
        try ce.bind(self.kernels.f32_to_bf16);
        try ce.setVal(&src, 0);
        try ce.setVal(&dst, 1);
        try ce.setVal(&count, 2);
        try ce.launch(.{ @intCast((count + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeThinBf16(
        _: *CudaHintExecutor,
        ce: HintEnc,
        sk: *const Sm120AttnKernels,
        x_addr: u64,
        W: []const u64,
        Y: []const u64,
        N: []const i32,
        ldy: []const i64,
        T: usize,
        K: usize,
    ) !void {
        var sg: ThinSegs = .{};
        sg.n = @intCast(W.len);
        var tile_acc: i32 = 0;
        for (0..W.len) |i| {
            sg.W[i] = W[i];
            sg.Y[i] = Y[i];
            sg.N[i] = N[i];
            sg.tile0[i] = tile_acc;
            sg.ldy[i] = ldy[i];
            tile_acc += @divTrunc(N[i] + 63, 64);
        }
        sg.tile0[W.len] = tile_acc;

        const T_i32: i32 = @intCast(T);
        const K_i32: i32 = @intCast(K);
        const beta: f32 = 0.0;
        try ce.bind(sk.thin_bf16);
        try ce.setShared(THIN_SMEM);
        try ce.setVal(&x_addr, 0);
        try ce.setVal(&sg, 1);
        try ce.setVal(&T_i32, 2);
        try ce.setVal(&K_i32, 3);
        try ce.setVal(&beta, 4);
        try ce.launch(.{ @intCast(tile_acc), @intCast((T + 63) / 64), 1 }, .{ 128, 1, 1 });
    }

    fn encodeNormRope(
        self: *CudaHintExecutor,
        ce: HintEnc,
        sk: *const Sm120AttnKernels,
        is_bf16: bool,
        src: u64,
        s_ld: i64,
        s_hs: i64,
        dst: u64,
        d_ld: i64,
        d_hs: i64,
        w: u64,
        T: usize,
        heads: i64,
        dim: i32,
        pos0: i64,
    ) !void {
        const rope: cuda_exec.RopeArgs = .{ .theta_scale = self.rope_theta_scale };
        const rt: RopeTab = .{};
        const eps: f32 = RMS_EPS;
        const rows: u32 = @intCast(T * @as(usize, @intCast(heads)));
        try ce.bind(if (is_bf16) sk.norm_rope_bf16 else sk.norm_rope_f32);
        try ce.setVal(&src, 0);
        try ce.setVal(&s_ld, 1);
        try ce.setVal(&s_hs, 2);
        try ce.setVal(&dst, 3);
        try ce.setVal(&d_ld, 4);
        try ce.setVal(&d_hs, 5);
        try ce.setVal(&w, 6);
        try ce.setVal(&heads, 7);
        try ce.setVal(&eps, 8);
        try ce.setVal(&pos0, 9);
        try ce.setVal(&rope.theta_scale, 10);
        try ce.setVal(&rope.freq_scale, 11);
        try ce.setVal(&rope.corr_low, 12);
        try ce.setVal(&rope.corr_high, 13);
        try ce.setVal(&rope.ext_factor, 14);
        try ce.setVal(&rope.mscale, 15);
        try ce.setVal(&rope.mtab, 16);
        try ce.setVal(&rt, 17);
        try ce.setVal(&dim, 18);
        try ce.setVal(&rows, 19);
        try ce.launch(.{ 1 + (rows - 1) / 4, 1, 1 }, .{ 128, 1, 1 });
    }

    pub fn encodeBf16RouterSg(self: *CudaHintExecutor, ce: HintEnc, x: u64, w_r: u64, w_sg: u64, y_r: u64, y_sg: u64, m: i32, n_r: i32, k: i32) !void {
        try ce.bind(self.kernels.bf16_router_sg);
        try ce.setVal(&x, 0);
        try ce.setVal(&w_r, 1);
        try ce.setVal(&w_sg, 2);
        try ce.setVal(&y_r, 3);
        try ce.setVal(&y_sg, 4);
        try ce.setVal(&m, 5);
        try ce.setVal(&n_r, 6);
        try ce.setVal(&k, 7);
        try ce.launch(.{ @intCast(@divTrunc(n_r + 3, 4) + 1), @intCast(m), 1 }, .{ 128, 1, 1 });
    }

    pub fn encodeBf16Linear(self: *CudaHintExecutor, ce: HintEnc, x: u64, w: u64, y: u64, m: i32, n: i32, k: i32) !void {
        if (m >= 16) {
            try ce.bind(self.kernels.bf16_linear_tiled);
            try ce.setVal(&x, 0);
            try ce.setVal(&w, 1);
            try ce.setVal(&y, 2);
            try ce.setVal(&m, 3);
            try ce.setVal(&n, 4);
            try ce.setVal(&k, 5);
            try ce.launch(.{ @intCast(@divTrunc(n + 31, 32)), @intCast(@divTrunc(m + 31, 32)), 1 }, .{ 256, 1, 1 });
            return;
        }
        try ce.bind(self.kernels.bf16_linear);
        try ce.setVal(&x, 0);
        try ce.setVal(&w, 1);
        try ce.setVal(&y, 2);
        try ce.setVal(&m, 3);
        try ce.setVal(&n, 4);
        try ce.setVal(&k, 5);
        try ce.launch(.{ @intCast(@divTrunc(n + 3, 4)), @intCast(m), 1 }, .{ 128, 1, 1 });
    }

    pub fn encodeHcRead(self: *CudaHintExecutor, ce: HintEnc, hc_blk: HcBlock, m: i32, fuse_prev_write: bool, use_rbf16: bool) !void {
        return self.encodeHcReadExComb(ce, hc_blk, m, fuse_prev_write, false, use_rbf16, true, false, false, false);
    }

    pub fn encodeHcReadEx(
        self: *CudaHintExecutor,
        ce: HintEnc,
        hc_blk: HcBlock,
        m: i32,
        fuse_prev_write: bool,
        use_rbf16: bool,
        want_mixed_f32: bool,
        want_mixed_bf16: bool,
        want_fwht_bm: bool,
        want_fwht_rm: bool,
    ) !void {
        return self.encodeHcReadExComb(ce, hc_blk, m, fuse_prev_write, false, use_rbf16, want_mixed_f32, want_mixed_bf16, want_fwht_bm, want_fwht_rm);
    }

    pub fn encodeHcReadExComb(
        self: *CudaHintExecutor,
        ce: HintEnc,
        hc_blk: HcBlock,
        m: i32,
        fuse_prev_write: bool,
        fuse_prev_moe_combine: bool,
        use_rbf16: bool,
        want_mixed_f32: bool,
        want_mixed_bf16: bool,
        want_fwht_bm: bool,
        want_fwht_rm: bool,
    ) !void {
        const d_R = self.sptr(self.o.R);
        const d_br: u64 = if (fuse_prev_write) self.sptr(self.o.br_out) else 0;
        const d_inj_in: u64 = if (fuse_prev_write or fuse_prev_moe_combine) self.sptr(self.o.inj) else 0;
        const d_nf = self.sptr(self.o.n_flat);
        const d_xq = self.sptr(self.o.x_q);
        const d_xs = self.sptr(self.o.x_s_bm);
        const d_xs_rm = self.sptr(self.o.x_s_rm);
        const d_down = self.sptr(self.o.hc_down);
        const d_up = self.sptr(self.o.hc_up);
        const eps: f32 = RMS_EPS;
        const d1: i32 = self.delta_one;
        const inv_hc: f32 = 0.25;

        // Zero-`n_flat` BF16-residual prefill path (`use_rbf16`):
        // 1024-thread 1-CTA/token fused HC Read (eliminates all 81 `hc_inj_finalize` launches AND
        // fuses 39/40 `moe_combine_bf16_out_gather` directly into SMEM `sh_bo[2048]`!).
        if (use_rbf16) {
            const d_inj_out: u64 = if (hc_blk.inject != 0) self.sptr(self.o.inj) else 0;
            // When fusing `moe_combine`, `o.br_out` is unused and non-overlaid with the MoE overlay,
            // so `inv_rms_out` lives safely at `o.br_out` until `hc_up_mix_fwht_rbf16` finishes!
            const d_inv_rms: u64 = if (fuse_prev_moe_combine) self.sptr(self.o.br_out) else d_nf;
            if (fuse_prev_moe_combine) {
                const d_mdn = self.sptr(self.o.moe_down);
                const d_ewts = self.sptr(self.o.exp_wts);
                const d_tok_to_sorted = self.sptr(self.o.sorted_out_rows);
                const d_sh_d = self.sptr(self.o.sh_down);
                const d_sg = self.sptr(self.o.sg_logit);
                const kt_i32: i32 = K_USED;
                try ce.bind(self.kernels.moe_combine_hc_read_rbf16_1024);
                try ce.setVal(&d_R, 0);
                try ce.setVal(&d_inj_in, 1);
                try ce.setVal(&hc_blk.norm, 2);
                try ce.setVal(&hc_blk.inject, 3);
                try ce.setVal(&d_inv_rms, 4);
                try ce.setVal(&d_xq, 5);
                try ce.setVal(&d_xs, 6);
                try ce.setVal(&d_inj_out, 7);
                try ce.setVal(&d_mdn, 8);
                try ce.setVal(&d_ewts, 9);
                try ce.setVal(&d_tok_to_sorted, 10);
                try ce.setVal(&d_sh_d, 11);
                try ce.setVal(&d_sg, 12);
                try ce.setVal(&m, 13);
                try ce.setVal(&kt_i32, 14);
                try ce.setVal(&eps, 15);
                try ce.setVal(&inv_hc, 16);
                try ce.setVal(&d1, 17);
                try ce.launch(.{ @intCast(m), 1, 1 }, .{ 512, 1, 1 });
            } else {
                // Wave 4: 256-thread per-stream `hc_write_norm_fwht_inj_rbf16` is 2.7 ms faster than
                // 512-thread `hc_read_rbf16_1024` on the 42 non-MoE layers!
                const d_inj_part: u64 = if (hc_blk.inject != 0) self.sptr(self.o.hc_inj_part) else 0;
                try ce.bind(self.kernels.hc_write_norm_fwht_inj_rbf16);
                try ce.setVal(&d_R, 0);
                try ce.setVal(&d_br, 1);
                try ce.setVal(&d_inj_in, 2);
                try ce.setVal(&hc_blk.norm, 3);
                try ce.setVal(&hc_blk.inject, 4);
                try ce.setVal(&d_inv_rms, 5);
                try ce.setVal(&d_xq, 6);
                try ce.setVal(&d_xs, 7);
                try ce.setVal(&d_inj_part, 8);
                try ce.setVal(&m, 9);
                try ce.setVal(&eps, 10);
                try ce.setVal(&d1, 11);
                try ce.launch(.{ HC, @intCast(m), 1 }, .{ 256, 1, 1 });
            }

            try self.encodeDenseLinear(ce, d_xq, d_xs, hc_blk.down, d_down, m);

            // Write quantized `down_q`/`down_s` into unused `d_up` (`o.hc_up`), completely disjoint
            // from output `d_xq`/`d_xs` so `hc_up_mix_fwht_rbf16` never aliases input & output!
            // Also fuse `hc_inj_finalize` for the non-MoE layers (0 extra launches!).
            const d_down_q = d_up;
            const d_down_s = d_up + alignUp(@as(usize, @intCast(m)) * HC_LR, 256);
            const fuse_inj_part: u64 = if (!fuse_prev_moe_combine and hc_blk.inject != 0) self.sptr(self.o.hc_inj_part) else 0;
            const fuse_inj_out: u64 = if (!fuse_prev_moe_combine and hc_blk.inject != 0) d_inj_out else 0;
            try ce.bind(self.kernels.hc_silu_scale_fwht_f32);
            try ce.setVal(&d_down, 0);
            try ce.setVal(&d_down_q, 1);
            try ce.setVal(&d_down_s, 2);
            try ce.setVal(&fuse_inj_part, 3);
            try ce.setVal(&fuse_inj_out, 4);
            try ce.setVal(&m, 5);
            try ce.setVal(&inv_hc, 6);
            try ce.launch(.{ @intCast(@divTrunc(m + 3, 4)), 1, 1 }, .{ 32, 4, 1 });

            // FUSED hc_up (K=256, N=4*2048) + hc_mix (R_bf16) + H256 FWHT quant:
            // Unpack W4/W5 `hc_up` (2 MiB -> 0.002 ms!) to I8 so HINT4/HINT5 run at full W8 speed!
            var up_w = hc_blk.up;
            if (m >= 64 and !self.use_wmma and (up_w.width == .b4 or up_w.width == .b5)) {
                const up_elems: usize = @as(usize, @intCast(up_w.n_out)) * @as(usize, @intCast(up_w.k_in));
                if (up_elems <= self.o.unpack_w_bytes) {
                    const dst_i8 = self.sptr(self.o.unpack_w);
                    if (up_w.width == .b5) {
                        try self.encodeUnpackW5(ce, up_w.codes, up_w.mscales, dst_i8, up_elems);
                    } else {
                        try self.encodeUnpackW4(ce, up_w.codes, up_w.mscales, dst_i8, up_elems);
                    }
                    up_w.width = .b8;
                    up_w.codes = dst_i8;
                    up_w.mscales = 0;
                }
            }
            const out_f32: u64 = if (want_mixed_f32) self.sptr(self.o.mixed) else 0;
            const out_bf16: u64 = if (want_mixed_bf16) self.sptr(self.o.mixed_bf) else 0;
            const out_xq: u64 = if (want_fwht_bm or want_fwht_rm) d_xq else 0;
            const out_bm: u64 = if (want_fwht_bm) d_xs else 0;
            const out_rm: u64 = if (want_fwht_rm) d_xs_rm else 0;
            const up_wi: usize = @backingInt(up_w.width);
            const up_is_w8 = (up_w.width == .b8);
            const up_smem: usize = if (up_is_w8) 81920 else if (up_w.width == .b4) 45056 else 40960;
            try ce.bind(self.kernels.hc_up_mix_fwht_rbf16[up_wi]);
            try ce.setShared(up_smem);
            try ce.setVal(&d_down_q, 0);
            try ce.setVal(&d_down_s, 1);
            try ce.setVal(&up_w.codes, 2);
            try ce.setVal(&up_w.mscales, 3);
            try ce.setVal(&up_w.scales, 4);
            try ce.setVal(&d_R, 5);
            try ce.setVal(&d_inv_rms, 6); // inv_rms [M, 4] f32
            try ce.setVal(&hc_blk.norm, 7);
            try ce.setVal(&out_f32, 8);
            try ce.setVal(&out_bf16, 9);
            try ce.setVal(&out_xq, 10);
            try ce.setVal(&out_bm, 11);
            try ce.setVal(&out_rm, 12);
            try ce.setVal(&m, 13);
            try ce.setVal(&inv_hc, 14);
            try ce.setVal(&d1, 15);
            if (up_is_w8) {
                try ce.launch(.{ N_EMBD / 256, @intCast(@divTrunc(m + 63, 64)), 1 }, .{ 512, 1, 1 });
            } else {
                try ce.launch(.{ N_EMBD / 256, @intCast(@divTrunc(m + 31, 32)), 1 }, .{ 256, 1, 1 });
            }
            return;
        }

        // High-throughput fused BF16-n_flat path (`m >= 1` with FP32 R: decode/verify + streamer/fallback):
        if (!self.use_wmma) {
            const d_inj_part: u64 = if (hc_blk.inject != 0) self.sptr(self.o.hc_inj_part) else 0;
            if (fuse_prev_moe_combine) {
                const d_mdn = self.sptr(self.o.moe_down);
                const d_ewts = self.sptr(self.o.exp_wts);
                const d_sh_d = self.sptr(self.o.sh_down);
                const d_sg = self.sptr(self.o.sg_logit);
                try ce.bind(self.kernels.moe_combine_hc_write_norm_fwht_inj_bf16);
                try ce.setVal(&d_R, 0);
                try ce.setVal(&d_mdn, 1);
                try ce.setVal(&d_ewts, 2);
                try ce.setVal(&d_sh_d, 3);
                try ce.setVal(&d_sg, 4);
                try ce.setVal(&d_inj_in, 5);
                try ce.setVal(&hc_blk.norm, 6);
                try ce.setVal(&hc_blk.inject, 7);
                try ce.setVal(&d_nf, 8);
                try ce.setVal(&d_xq, 9);
                try ce.setVal(&d_xs, 10);
                try ce.setVal(&d_inj_part, 11);
                try ce.setVal(&m, 12);
                try ce.setVal(&eps, 13);
                try ce.setVal(&d1, 14);
                try ce.launch(.{ HC, @intCast(m), 1 }, .{ 256, 1, 1 });
            } else {
                try ce.bind(self.kernels.hc_write_norm_fwht_inj_bf16);
                try ce.setVal(&d_R, 0);
                try ce.setVal(&d_br, 1);
                try ce.setVal(&d_inj_in, 2);
                try ce.setVal(&hc_blk.norm, 3);
                try ce.setVal(&hc_blk.inject, 4);
                try ce.setVal(&d_nf, 5);
                try ce.setVal(&d_xq, 6);
                try ce.setVal(&d_xs, 7);
                try ce.setVal(&d_inj_part, 8);
                try ce.setVal(&m, 9);
                try ce.setVal(&eps, 10);
                try ce.setVal(&d1, 11);
                try ce.launch(.{ HC, @intCast(m), 1 }, .{ 256, 1, 1 });
            }

            const d_inj_out_f: u64 = if (hc_blk.inject != 0) self.sptr(self.o.inj) else 0;
            const use_hc_sk8 = (m >= 1 and m <= 8 and
                (hc_blk.down.width == .b4 or hc_blk.down.width == .b5 or hc_blk.down.width == .b8) and
                hc_blk.down.n_out == HC_LR and hc_blk.down.k_in == HC_DIM and
                (hc_blk.up.width == .b4 or hc_blk.up.width == .b5 or hc_blk.up.width == .b8) and hc_blk.up.k_in == HC_LR and hc_blk.up.n_out == HC_DIM);
            if (use_hc_sk8) {
                const dn_pipe = switch (hc_blk.down.width) {
                    .b4 => self.kernels.hc_down_imma_sk8_w4,
                    .b5 => self.kernels.hc_down_imma_sk8_w5,
                    else => self.kernels.hc_down_imma_sk8_w8,
                };
                try ce.bind(dn_pipe);
                try ce.setVal(&d_xq, 0);
                try ce.setVal(&d_xs, 1);
                try ce.setVal(&hc_blk.down.codes, 2);
                try ce.setVal(&hc_blk.down.mscales, 3);
                try ce.setVal(&hc_blk.down.scales, 4);
                try ce.setVal(&d_down, 5);
                try ce.setVal(&m, 6);
                try ce.setVal(&hc_blk.down.n_out, 7);
                try ce.setVal(&hc_blk.down.k_in, 8);
                try ce.launch(.{ @intCast(@divTrunc(hc_blk.down.n_out + 15, 16)), 8, 1 }, .{ 128, 1, 1 });

                if (!want_mixed_bf16) {
                    const d_mixed_out = self.sptr(self.o.mixed);
                    const d_mid_xq = self.sptr(self.o.hc_mid_xq);
                    const d_mid_xs = self.sptr(self.o.hc_mid_xs);
                    const d_sig_lut = self.sptr(self.o.bf16_sig_lut);
                    const d_blk_cnt = self.sptr(self.o.hc_blk_cnt);
                    try ce.bind(self.kernels.hc_red_silu_fwht_sk8);
                    try ce.setVal(&d_down, 0);
                    try ce.setVal(&d_inj_part, 1);
                    try ce.setVal(&d_inj_out_f, 2);
                    try ce.setVal(&d_mid_xq, 3);
                    try ce.setVal(&d_mid_xs, 4);
                    try ce.setVal(&m, 5);
                    try ce.setVal(&inv_hc, 6);
                    try ce.launch(.{ @intCast(m), 1, 1 }, .{ 32, 1, 1 });

                    const out_xq: u64 = if (want_fwht_bm or want_fwht_rm) d_xq else 0;
                    const out_bm: u64 = if (want_fwht_bm) d_xs else 0;
                    const out_rm: u64 = if (want_fwht_rm) d_xs_rm else 0;
                    const up_a128 = switch (hc_blk.up.width) {
                        .b4 => self.kernels.hc_up_mix_fwht_a128_w4,
                        .b5 => self.kernels.hc_up_mix_fwht_a128_w5,
                        else => self.kernels.hc_up_mix_fwht_a128_w8,
                    };
                    try ce.bind(up_a128);
                    try ce.setVal(&d_mid_xq, 0);
                    try ce.setVal(&d_mid_xs, 1);
                    try ce.setVal(&d_nf, 2);
                    try ce.setVal(&hc_blk.up.codes, 3);
                    try ce.setVal(&hc_blk.up.mscales, 4);
                    try ce.setVal(&hc_blk.up.scales, 5);
                    try ce.setVal(&d_sig_lut, 6);
                    try ce.setVal(&d_mixed_out, 7);
                    try ce.setVal(&out_xq, 8);
                    try ce.setVal(&out_bm, 9);
                    try ce.setVal(&out_rm, 10);
                    try ce.setVal(&d_blk_cnt, 11);
                    try ce.setVal(&m, 12);
                    try ce.setVal(&inv_hc, 13);
                    try ce.launch(.{ N_EMBD / 16, 1, 1 }, .{ 128, 1, 1 });
                    return;
                }

                const up_is_small = (hc_blk.up.width == .b4 or hc_blk.up.width == .b5);
                const up_pipe = switch (hc_blk.up.width) {
                    .b4 => self.kernels.hc_silu_up_sk8_w4_bf16,
                    .b5 => self.kernels.hc_silu_up_sk8_w5_bf16,
                    else => self.kernels.hc_silu_up_sk8_w8_bf16,
                };
                try ce.bind(up_pipe);
                try ce.setVal(&d_down, 0);
                try ce.setVal(&d_inj_part, 1);
                try ce.setVal(&d_inj_out_f, 2);
                try ce.setVal(&hc_blk.up.codes, 3);
                try ce.setVal(&hc_blk.up.mscales, 4);
                try ce.setVal(&hc_blk.up.scales, 5);
                try ce.setVal(&d_up, 6);
                try ce.setVal(&m, 7);
                try ce.setVal(&hc_blk.up.n_out, 8);
                try ce.setVal(&inv_hc, 9);
                if (up_is_small) {
                    try ce.launch(.{ @intCast(@divTrunc(hc_blk.up.n_out + 63, 64)), 1, 1 }, .{ 128, 1, 1 });
                } else {
                    try ce.launch(.{ @intCast(@divTrunc(hc_blk.up.n_out + 127, 128)), 1, 1 }, .{ 256, 1, 1 });
                }
            } else {
                try self.encodeDenseLinear(ce, d_xq, d_xs, hc_blk.down, d_down, m);

                // Wave 8 (`micro_w8`/`micro_w8b`): Fused `hc_silu_up_{w4,w8}_bf16` eliminates ALL 81
                // `hc_silu_scale_fwht_f32` launches/rd + global `x_q/x_s` round-trips (0-ULP bit-exact!):
                //   W4: `6.54 -> 5.01 us` (-0.15 ms/rd), W8: `4.64 -> 3.53 us` (-0.12 ms/rd)!
                if (m >= 1 and m <= 8 and (hc_blk.up.width == .b4 or hc_blk.up.width == .b8) and hc_blk.up.k_in == 256) {
                    const pipe = if (hc_blk.up.width == .b4) self.kernels.hc_silu_up_w4_bf16 else self.kernels.hc_silu_up_w8_bf16;
                    try ce.bind(pipe);
                    try ce.setVal(&d_down, 0);
                    try ce.setVal(&d_inj_part, 1);
                    try ce.setVal(&d_inj_out_f, 2);
                    try ce.setVal(&hc_blk.up.codes, 3);
                    try ce.setVal(&hc_blk.up.mscales, 4);
                    try ce.setVal(&hc_blk.up.scales, 5);
                    try ce.setVal(&d_up, 6);
                    try ce.setVal(&m, 7);
                    try ce.setVal(&hc_blk.up.n_out, 8);
                    try ce.setVal(&inv_hc, 9);
                    try ce.launch(.{ @intCast(@divTrunc(hc_blk.up.n_out + 127, 128)), 1, 1 }, .{ 256, 1, 1 });
                } else {
                    try ce.bind(self.kernels.hc_silu_scale_fwht_f32);
                    try ce.setVal(&d_down, 0);
                    try ce.setVal(&d_xq, 1);
                    try ce.setVal(&d_xs, 2);
                    try ce.setVal(&d_inj_part, 3);
                    try ce.setVal(&d_inj_out_f, 4);
                    try ce.setVal(&m, 5);
                    try ce.setVal(&inv_hc, 6);
                    if (m <= 16) {
                        try ce.launch(.{ @intCast(m), 1, 1 }, .{ 32, 1, 1 });
                    } else {
                        try ce.launch(.{ @intCast(@divTrunc(m + 3, 4)), 1, 1 }, .{ 32, 4, 1 });
                    }
                    try self.encodeDenseLinearBf16(ce, d_xq, d_xs, hc_blk.up, d_up, m);
                }
            }

            const out_f32: u64 = if (want_mixed_f32) self.sptr(self.o.mixed) else 0;
            const out_bf16: u64 = if (want_mixed_bf16) self.sptr(self.o.mixed_bf) else 0;
            const out_xq: u64 = if (want_fwht_bm or want_fwht_rm) d_xq else 0;
            const out_bm: u64 = if (want_fwht_bm) d_xs else 0;
            const out_rm: u64 = if (want_fwht_rm) d_xs_rm else 0;
            try ce.bind(self.kernels.hc_mix_fwht_bf16);
            try ce.setVal(&d_up, 0);
            try ce.setVal(&d_nf, 1);
            try ce.setVal(&out_f32, 2);
            try ce.setVal(&out_bf16, 3);
            try ce.setVal(&out_xq, 4);
            try ce.setVal(&out_bm, 5);
            try ce.setVal(&out_rm, 6);
            try ce.setVal(&m, 7);
            try ce.setVal(&inv_hc, 8);
            if (m <= 16) {
                try ce.launch(.{ N_EMBD / 256, @intCast(m), 1 }, .{ 32, 1, 1 });
            } else {
                try ce.launch(.{ N_EMBD / 256, @intCast(@divTrunc(m + 3, 4)), 1 }, .{ 32, 4, 1 });
            }
            return;
        }

        const h_i32: i32 = N_EMBD;
        const hc_i32: i32 = HC;
        // 1. Optional deferred HC write + per-stream RMSNorm -> n_flat [M, 8192]
        try ce.bind(self.kernels.hc_write_norm);
        try ce.setVal(&d_R, 0);
        try ce.setVal(&d_br, 1);
        try ce.setVal(&d_inj_in, 2);
        try ce.setVal(&hc_blk.norm, 3);
        try ce.setVal(&d_nf, 4);
        try ce.setVal(&m, 5);
        try ce.setVal(&h_i32, 6);
        try ce.setVal(&hc_i32, 7);
        try ce.setVal(&eps, 8);
        try ce.setVal(&d1, 9);
        try ce.launch(.{ HC, @intCast(m), 1 }, .{ 256, 1, 1 });

        // 2. FWHT-256 + quant n_flat [M, 8192] -> down [M, 256]
        try self.encodeFwhtQuant(ce, d_nf, d_xq, d_xs, 0, m, HC_DIM);
        try self.encodeDenseLinear(ce, d_xq, d_xs, hc_blk.down, d_down, m);

        // 3. silu(down * 0.25) -> FWHT-256 + quant -> up [M, 8192]
        const cnt_down: i32 = m * @as(i32, HC_LR);
        try ce.bind(self.kernels.hc_silu_scale);
        try ce.setVal(&d_down, 0);
        try ce.setVal(&d_down, 1);
        try ce.setVal(&cnt_down, 2);
        try ce.setVal(&inv_hc, 3);
        try ce.launch(.{ @intCast(@divTrunc(cnt_down + 255, 256)), 1, 1 }, .{ 256, 1, 1 });

        try self.encodeFwhtQuant(ce, d_down, d_xq, d_xs, 0, m, HC_LR);
        try self.encodeDenseLinear(ce, d_xq, d_xs, hc_blk.up, d_up, m);

        // 4. Stream mix -> mixed [M, 2048]
        const d_mixed = self.sptr(self.o.mixed);
        try ce.bind(self.kernels.hc_mix);
        try ce.setVal(&d_up, 0);
        try ce.setVal(&d_nf, 1);
        try ce.setVal(&d_mixed, 2);
        try ce.setVal(&m, 3);
        try ce.setVal(&h_i32, 4);
        try ce.setVal(&hc_i32, 5);
        try ce.setVal(&inv_hc, 6);
        try ce.launch(.{ @intCast(@divTrunc(m * @as(i32, N_EMBD) + 255, 256)), 1, 1 }, .{ 256, 1, 1 });

        // 5. Optional branch injection [M, 4]
        if (hc_blk.inject != 0) {
            const d_inj_out = self.sptr(self.o.inj);
            const kh_i32: i32 = HC_DIM;
            try ce.bind(self.kernels.hc_inject);
            try ce.setVal(&d_nf, 0);
            try ce.setVal(&hc_blk.inject, 1);
            try ce.setVal(&d_inj_out, 2);
            try ce.setVal(&m, 3);
            try ce.setVal(&kh_i32, 4);
            try ce.setVal(&hc_i32, 5);
            try ce.setVal(&inv_hc, 6);
            try ce.launch(.{ HC, @intCast(m), 1 }, .{ 256, 1, 1 });
        }

        if (want_mixed_bf16) {
            try self.encodeF32ToBf16(ce, d_mixed, self.sptr(self.o.mixed_bf), @intCast(m * @as(i32, N_EMBD)));
        }
        if (want_fwht_bm or want_fwht_rm) {
            try self.encodeFwhtQuant(ce, d_mixed, d_xq, if (want_fwht_bm) d_xs else 0, if (want_fwht_rm) d_xs_rm else 0, m, N_EMBD);
        }
    }

    fn encodeSm120Gdn(
        self: *CudaHintExecutor,
        ce: HintEnc,
        sk: *const Sm120AttnKernels,
        lw: *const LayerWeights,
        g_st: *const GdnSlotLayer,
        m: i32,
        m_usize: usize,
        use_rbf16: bool,
    ) !void {
        const g = &lw.gdn;
        const d_mixed_bf = self.sptr(self.o.mixed_bf);
        const d_xq = self.sptr(self.o.x_q);
        const d_xs_bm = self.sptr(self.o.x_s_bm);
        const d_br = self.sptr(self.o.br_out);
        const d_qkv = self.sptr(self.o.qkv);
        const d_z = self.sptr(self.o.z_or_gv);
        const d_ab = self.sptr(self.o.gdn_ab);
        const d_gate = self.sptr(self.o.gdn_gate);
        const d_beta = self.sptr(self.o.gdn_beta);
        const d_y = self.sptr(self.o.gdn_y);
        const d_work = self.sptr(self.o.gdn_work);
        const eps: f32 = RMS_EPS;

        try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, g.in_proj_qkv, d_qkv, m);
        try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, g.in_proj_z, d_z, m);
        try self.encodeThinBf16(
            ce,
            sk,
            d_mixed_bf,
            &.{ g.in_proj_a, g.in_proj_b },
            &.{ d_ab, d_ab + GDN_HV * @sizeOf(f32) },
            &.{ GDN_HV, GDN_HV },
            &.{ 2 * GDN_HV, 2 * GDN_HV },
            m_usize,
            N_EMBD,
        );

        const T_i64: i64 = @intCast(m_usize);
        try ce.bind(sk.gdn_gates);
        try ce.setVal(&d_ab, 0);
        try ce.setVal(&g.dt_bias_f32, 1);
        try ce.setVal(&g.ssm_a_f32, 2);
        try ce.setVal(&d_gate, 3);
        try ce.setVal(&d_beta, 4);
        try ce.setVal(&T_i64, 5);
        try ce.launch(.{ @intCast((m_usize * GDN_HV + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

        const chunks = (m_usize + 15) / 16;
        const qk_addr = d_work;
        const ctl_addr = d_work + GDN_HK * chunks * 8192;

        try ce.bind(sk.gdn_prepare);
        try ce.setVal(&g_st.conv_hist, 0);
        try ce.setVal(&d_qkv, 1);
        try ce.setVal(&g.conv1d_f32, 2);
        try ce.setVal(&d_gate, 3);
        try ce.setVal(&d_beta, 4);
        try ce.setVal(&eps, 5);
        try ce.setVal(&m, 6);
        try ce.setVal(&qk_addr, 7);
        try ce.setVal(&ctl_addr, 8);
        try ce.launch(.{ @intCast(GDN_HK * chunks), 1, 1 }, .{ 256, 1, 1 });

        try ce.bind(sk.gdn_chunk);
        try ce.setShared(GDN_CHUNK_SMEM);
        try ce.setVal(&g_st.state, 0);
        try ce.setVal(&g_st.conv_hist, 1);
        try ce.setVal(&d_qkv, 2);
        try ce.setVal(&g.conv1d_f32, 3);
        try ce.setVal(&qk_addr, 4);
        try ce.setVal(&ctl_addr, 5);
        try ce.setVal(&d_y, 6);
        try ce.setVal(&m, 7);
        try ce.launch(.{ @intCast(GDN_HV * (GDN_DK / 32)), 1, 1 }, .{ 160, 1, 1 });

        try ce.bind(sk.gdn_conv_hist);
        try ce.setVal(&g_st.conv_hist, 0);
        try ce.setVal(&d_qkv, 1);
        try ce.setVal(&T_i64, 2);
        try ce.launch(.{ @intCast(GDN_C / 128), 1, 1 }, .{ 128, 1, 1 });

        // Fused GDN output RMSNorm + un-permute Basalt [2,16] -> ST [16,2] + sigmoid(z) + H256 FWHT quant!
        try ce.bind(self.kernels.gdn_out_norm_fwht_bf16);
        try ce.setVal(&d_y, 0);
        try ce.setVal(&d_z, 1);
        try ce.setVal(&g.norm_w_f32, 2);
        try ce.setVal(&d_xq, 3);
        try ce.setVal(&d_xs_bm, 4);
        try ce.setVal(&m, 5);
        try ce.setVal(&eps, 6);
        try ce.launch(.{ GDN_ZV / 256, @intCast(@divTrunc(m + 3, 4)), 1 }, .{ 32, 4, 1 });

        if (use_rbf16) {
            try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, g.out_proj, d_br, m);
        } else {
            try self.encodeDenseLinear(ce, d_xq, d_xs_bm, g.out_proj, d_br, m);
        }
    }

    fn encodeSm120Qsa(
        self: *CudaHintExecutor,
        ce: HintEnc,
        sk: *const Sm120AttnKernels,
        lw: *const LayerWeights,
        st: *const SlotState,
        q_st: *const QsaSlotLayer,
        m: i32,
        m_usize: usize,
        pos0: usize,
        use_rbf16: bool,
    ) !void {
        const f = &lw.qsa;
        const d_xq = self.sptr(self.o.x_q);
        const d_xs_bm = self.sptr(self.o.x_s_bm);
        const d_br = self.sptr(self.o.br_out);
        const Qfb = self.sptr(self.o.qsa_Qfb);
        const qb = self.sptr(self.o.qsa_qb);
        const Kb = self.sptr(self.o.qsa_k);
        const Vb = self.sptr(self.o.qsa_v);
        const idx_qk = self.sptr(self.o.qsa_idx_qk);
        const q_idx = self.sptr(self.o.qsa_idx_q_rot);
        const idx_raw = self.sptr(self.o.qsa_idx_raw);
        const attn_h = self.sptr(self.o.qsa_attn_h);
        const sel_ids = self.sptr(self.o.qsa_sel_ids);
        const sel_scores = self.sptr(self.o.qsa_scores);
        const attn_scratch = self.sptr(self.o.qsa_attn);
        const steps_dev = self.sptr(self.o.steps_dev);
        const T_i64: i64 = @intCast(m_usize);

        try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, f.q_proj, Qfb, m);
        try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, f.k_proj, Kb, m);
        try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, f.v_proj, Vb, m);
        try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.idx_qk, idx_qk, m);

        try ce.bind(self.kernels.split_idx_qk);
        try ce.setVal(&idx_qk, 0);
        try ce.setVal(&q_idx, 1);
        try ce.setVal(&idx_raw, 2);
        try ce.setVal(&m, 3);
        try ce.launch(.{ @intCast((m_usize * 640 + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

        const p0_i64: i64 = @intCast(pos0);
        try self.encodeNormRope(ce, sk, true, Kb, QSA_NKV * QSA_HD, QSA_HD, Kb, QSA_NKV * QSA_HD, QSA_HD, f.k_norm_f32, m_usize, QSA_NKV, QSA_HD, p0_i64);

        {
            const ps_i64: i64 = QSA_PAGE_SIZE;
            const zero64: u64 = 0;
            const empty_host: cuda_exec.KvHostPools = .{};
            const nkv_i32: i32 = QSA_NKV;
            try ce.bind(sk.kv_append_bf16);
            try ce.setVal(&Kb, 0);
            try ce.setVal(&Vb, 1);
            try ce.setVal(&p0_i64, 2);
            try ce.setVal(&st.page_table, 3);
            try ce.setVal(&ps_i64, 4);
            try ce.setVal(&zero64, 5);
            try ce.setVal(&zero64, 6);
            try ce.setVal(&q_st.k_q, 7);
            try ce.setVal(&q_st.v_q, 8);
            try ce.setVal(&q_st.k_s, 9);
            try ce.setVal(&q_st.v_s, 10);
            try ce.setVal(&empty_host, 11);
            try ce.setVal(&empty_host, 12);
            try ce.setVal(&nkv_i32, 13);
            try ce.launch(.{ @intCast(m_usize), QSA_NKV, 8 }, .{ 64, 1, 1 });
        }

        try self.encodeNormRope(ce, sk, true, Qfb, QSA_NH * 2 * QSA_HD, 2 * QSA_HD, qb, QSA_NH * QSA_HD, QSA_HD, f.q_norm_f32, m_usize, QSA_NH, QSA_HD, p0_i64);
        try self.encodeNormRope(ce, sk, false, q_idx, QSA_IQ * QSA_ID, QSA_ID, q_idx, QSA_IQ * QSA_ID, QSA_ID, f.idx_q_norm_f32, m_usize, QSA_IQ, QSA_ID, p0_i64);

        {
            const rope: cuda_exec.RopeArgs = .{ .theta_scale = self.rope_theta_scale };
            const rt: RopeTab = .{};
            const eps: f32 = RMS_EPS;
            const pos_base: i32 = 0;
            const pstride: i32 = QSA_ID;

            if (pos0 == 0) {
                try ce.bind(sk.idx_append_first);
                try ce.setVal(&idx_raw, 0);
                try ce.setVal(&f.idx_k_norm_f32, 1);
                try ce.setVal(&eps, 2);
                try ce.setVal(&q_st.idx_dead, 3);
                try ce.setVal(&q_st.idx_pool, 4);
                try ce.setVal(&rope.theta_scale, 5);
                try ce.setVal(&rope.freq_scale, 6);
                try ce.setVal(&rope.corr_low, 7);
                try ce.setVal(&rope.corr_high, 8);
                try ce.setVal(&rope.ext_factor, 9);
                try ce.setVal(&rope.mscale, 10);
                try ce.setVal(&rope.mtab, 11);
                try ce.setVal(&rt, 12);
                try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            }

            const first_blk: i64 = if (p0_i64 <= 3) 0 else @divTrunc(p0_i64, 4);
            const hi_blk: i64 = if (p0_i64 + T_i64 - 1 >= 3) @divTrunc(p0_i64 + T_i64 - 4, 4) else -1;
            if (hi_blk >= first_blk) {
                try ce.bind(sk.idx_append_blocks);
                try ce.setVal(&idx_raw, 0);
                try ce.setVal(&T_i64, 1);
                try ce.setVal(&p0_i64, 2);
                try ce.setVal(&pos_base, 3);
                try ce.setVal(&f.idx_k_norm_f32, 4);
                try ce.setVal(&eps, 5);
                try ce.setVal(&q_st.idx_tail, 6);
                try ce.setVal(&q_st.idx_dead, 7);
                try ce.setVal(&q_st.idx_pool, 8);
                try ce.setVal(&pstride, 9);
                try ce.setVal(&q_st.idx_bpos, 10);
                try ce.setVal(&first_blk, 11);
                try ce.setVal(&hi_blk, 12);
                try ce.setVal(&rope.theta_scale, 13);
                try ce.setVal(&rope.freq_scale, 14);
                try ce.setVal(&rope.corr_low, 15);
                try ce.setVal(&rope.corr_high, 16);
                try ce.setVal(&rope.ext_factor, 17);
                try ce.setVal(&rope.mscale, 18);
                try ce.setVal(&rope.mtab, 19);
                try ce.setVal(&rt, 20);
                try ce.launch(.{ @intCast(hi_blk - first_blk + 1), 1, 1 }, .{ 256, 1, 1 });
            }

            try ce.bind(sk.idx_append_tail);
            try ce.setVal(&idx_raw, 0);
            try ce.setVal(&T_i64, 1);
            try ce.setVal(&p0_i64, 2);
            try ce.setVal(&q_st.idx_tail, 3);
            try ce.launch(.{ QSA_BLK_SZ - 1, 1, 1 }, .{ QSA_ID, 1, 1 });
        }

        {
            const last_nbid: usize = @intCast(self.steps_host[(m_usize - 1) * QSA_STEP_COUNT + 2]);
            const cols: usize = @min(@as(usize, self.max_blocks), ((last_nbid + 2 + 63) / 64) * 64);
            const sel_stride: usize = @max(cols, 64);
            const max_rows_by_buf = self.o.qsa_scores_bytes / (sel_stride * @sizeOf(f32));
            const win_raw = (max_rows_by_buf / 256) * 256;
            const sel_win: usize = if (win_raw >= 256) @min(win_raw, 4096) else @max(@min(max_rows_by_buf, 256), 1);

            var t0: usize = 0;
            while (t0 < m_usize) {
                const nb = @min(sel_win, m_usize - t0);
                const steps0 = steps_dev + t0 * QSA_STEP_COUNT * @sizeOf(i32);
                const q_idx0 = q_idx + t0 * QSA_IQ * QSA_ID * @sizeOf(f32);
                const active: usize = @intCast(self.steps_host[(t0 + nb - 1) * QSA_STEP_COUNT + 2] + 1);
                const reach: usize = @min(active, sel_stride);

                const tiles = (nb + 31) / 32;
                const stages = (reach + 31) / 32;
                var stripes = (4 * @as(usize, self.sm_count) + tiles - 1) / tiles;
                if (stripes > stages / 8) stripes = stages / 8;
                if (stripes < 1) stripes = 1;

                const ps_i64: i64 = QSA_ID;
                const nb_i64: i64 = @intCast(nb);
                const stride_i64: i64 = @intCast(sel_stride);
                const reach_i64: i64 = @intCast(reach);

                try ce.bind(sk.block_scores_bf16);
                try ce.setShared(BF_SCORE_SMEM);
                try ce.setVal(&q_st.idx_pool, 0);
                try ce.setVal(&ps_i64, 1);
                try ce.setVal(&q_idx0, 2);
                try ce.setVal(&steps0, 3);
                try ce.setVal(&nb_i64, 4);
                try ce.setVal(&stride_i64, 5);
                try ce.setVal(&reach_i64, 6);
                try ce.setVal(&sel_scores, 7);
                try ce.launch(.{ @intCast(stripes), @intCast(tiles), 1 }, .{ 256, 1, 1 });

                try ce.bind(sk.block_scores_tail);
                try ce.setVal(&q_st.idx_dead, 0);
                try ce.setVal(&q_idx0, 1);
                try ce.setVal(&steps0, 2);
                try ce.setVal(&stride_i64, 3);
                try ce.setVal(&sel_scores, 4);
                try ce.launch(.{ @intCast(nb), 1, 1 }, .{ 32, 1, 1 });

                const parts: usize = (reach + PART_BLOCKS - 1) / PART_BLOCKS;
                const per_q: usize = if (parts > 1) parts * PART_KMAX * @sizeOf(u64) else 0;
                if (per_q > 0 and self.o.qsa_attn_bytes < per_q) return error.InvalidShape;
                const sub_max: usize = if (per_q > 0) self.o.qsa_attn_bytes / per_q else nb;
                const cap_i64: i64 = QSA_CAP;
                const parts_i32: i32 = @intCast(parts);

                var q0: usize = 0;
                while (q0 < nb) {
                    const nq = @min(sub_max, nb - q0);
                    const st_sub = steps0 + q0 * QSA_STEP_COUNT * @sizeOf(i32);
                    const sc_sub = sel_scores + q0 * sel_stride * @sizeOf(f32);
                    const ids_sub = sel_ids + (t0 + q0) * QSA_CAP * @sizeOf(i32);

                    try ce.bind(sk.part_topk);
                    try ce.setVal(&sc_sub, 0);
                    try ce.setVal(&st_sub, 1);
                    try ce.setVal(&stride_i64, 2);
                    try ce.setVal(&cap_i64, 3);
                    try ce.setVal(&parts_i32, 4);
                    try ce.setVal(&attn_scratch, 5);
                    try ce.setVal(&ids_sub, 6);
                    try ce.launch(.{ @intCast(nq * parts), 1, 1 }, .{ 256, 1, 1 });

                    if (parts > 1) {
                        var stride_p: usize = 1;
                        const null64: u64 = 0;
                        while (parts > stride_p * PART_FAN) : (stride_p *= PART_FAN) {
                            const groups_p = (parts + stride_p * PART_FAN - 1) / (stride_p * PART_FAN);
                            const st_p_i32: i32 = @intCast(stride_p);
                            const gr_p_i32: i32 = @intCast(groups_p);
                            try ce.bind(sk.merge_fan_cont);
                            try ce.setVal(&st_sub, 0);
                            try ce.setVal(&cap_i64, 1);
                            try ce.setVal(&parts_i32, 2);
                            try ce.setVal(&st_p_i32, 3);
                            try ce.setVal(&gr_p_i32, 4);
                            try ce.setVal(&attn_scratch, 5);
                            try ce.setVal(&null64, 6);
                            try ce.launch(.{ @intCast(nq * groups_p), 1, 1 }, .{ 256, 1, 1 });
                        }
                        const rem_lists = (parts + stride_p - 1) / stride_p;
                        const st_p_i32: i32 = @intCast(stride_p);
                        const one_i32: i32 = 1;
                        try ce.bind(if (rem_lists <= 7) sk.merge_few_last else sk.merge_fan_last);
                        try ce.setVal(&st_sub, 0);
                        try ce.setVal(&cap_i64, 1);
                        try ce.setVal(&parts_i32, 2);
                        try ce.setVal(&st_p_i32, 3);
                        try ce.setVal(&one_i32, 4);
                        try ce.setVal(&attn_scratch, 5);
                        try ce.setVal(&ids_sub, 6);
                        try ce.launch(.{ @intCast(nq), 1, 1 }, .{ 256, 1, 1 });
                    }
                    q0 += nq;
                }
                t0 += nb;
            }
        }

        const groups: usize = (m_usize + 7) / 8;
        const tiles_addr = self.sptr(self.o.qsa_attn);
        // `rq.codes == 0` skips Basalt's internal row-i8 quantizer; `union_attn`/`split_d` write exact FP16 gated output to `attn_h`.
        const rq: RowQ = .{};
        const pools: cuda_exec.QsaAttnPools = .{
            .k_q = q_st.k_q,
            .v_q = q_st.v_q,
            .k_scale = q_st.k_s,
            .v_scale = q_st.v_s,
            .page_table = st.page_table,
            .kv_fp4 = 0,
        };

        const cap_i32: i32 = QSA_CAP;
        const lim_i32: i32 = UNION_LIMIT;
        const nkv_i32: i32 = QSA_NKV;
        const ps_i32: i32 = QSA_PAGE_SIZE;
        const zero64: u64 = 0;

        try ce.bind(sk.union_k);
        try ce.setVal(&sel_ids, 0);
        try ce.setVal(&steps_dev, 1);
        try ce.setVal(&m, 2);
        try ce.setVal(&cap_i32, 3);
        try ce.setVal(&lim_i32, 4);
        try ce.setVal(&tiles_addr, 5);
        try ce.launch(.{ @intCast(groups), 1, 1 }, .{ 256, 1, 1 });

        try ce.bind(sk.union_attn);
        try ce.setShared(UNION_ATTN_SMEM);
        try ce.setVal(&qb, 0);
        try ce.setVal(&pools, 1);
        try ce.setVal(&tiles_addr, 2);
        try ce.setVal(&m, 3);
        try ce.setVal(&nkv_i32, 4);
        try ce.setVal(&ps_i32, 5);
        try ce.setVal(&zero64, 6);
        try ce.setVal(&Qfb, 7);
        try ce.setVal(&attn_h, 8);
        try ce.setVal(&rq, 9);
        try ce.launch(.{ @intCast(groups), QSA_NKV, 1 }, .{ 256, 1, 1 });

        try ce.bind(sk.split_d);
        try ce.setShared(SPLIT_D_SMEM);
        try ce.setVal(&qb, 0);
        try ce.setVal(&pools, 1);
        try ce.setVal(&sel_ids, 2);
        try ce.setVal(&steps_dev, 3);
        try ce.setVal(&cap_i32, 4);
        try ce.setVal(&tiles_addr, 5);
        try ce.setVal(&m, 6);
        try ce.setVal(&nkv_i32, 7);
        try ce.setVal(&ps_i32, 8);
        try ce.setVal(&zero64, 9);
        try ce.setVal(&Qfb, 10);
        try ce.setVal(&attn_h, 11);
        try ce.setVal(&rq, 12);
        try ce.launch(.{ @intCast(m_usize), 1, QSA_NKV }, .{ 256, 1, 1 });

        try self.encodeFwhtQuantF16(ce, attn_h, d_xq, d_xs_bm, 0, m, QSA_NH * QSA_HD);
        if (use_rbf16) {
            try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, f.o_proj, d_br, m);
        } else {
            try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.o_proj, d_br, m);
        }
    }

    fn encodeChunkForward(
        self: *CudaHintExecutor,
        slot: u32,
        tokens: []const u32,
        emit_last_logits: bool,
        greedy_only: bool,
        last_row_only: bool,
        gpu_sampler_opt: ?cuda_exec.SamplerParams,
    ) !i32 {
        @setEvalBranchQuota(10000);
        var st = &(self.slots[slot] orelse return error.InvalidSlot);
        const m_usize = tokens.len;
        std.debug.assert(m_usize >= 1 and m_usize <= self.effective_chunk);
        const m: i32 = @intCast(m_usize);
        const kv_pos: i32 = @intCast(st.kv_pos);
        const pos0: usize = st.kv_pos;
        const use_rbf16 = (m >= 16 and !self.use_wmma and self.streamer == null and self.sm120_attn != null);

        // 1. Validate tokens up front (fail closed on out-of-range token ID, #358 N3).
        for (tokens) |tok| {
            if (tok >= N_VOCAB) return error.InvalidTokenId;
        }

        // 2. Defer PLE gather until RIGHT AFTER Embed + Layer 0 are committed to GPU so:
        //    (a) 0 OS threads preempt main thread before/during Layer 0 launch (0.0 ms post-embed bubble!)
        //    (b) 12-thread PLE gather (~5 ms) + `ple_dma_stream` 72 MB H2D copy (~1.5 ms) finish
        //        100% OVERLAPPED with Layer 0 GPU execution (~13.5 ms) -> 0.0 ms PLE DMA bubble!
        const ctx_len = self.cfg.ple.ngram_size - 1;
        const PleJob = struct {
            table: *HostPleTable,
            prev: []const u32,
            toks: []const u32,
            dst: []u16,
            s0: usize,
            e0: usize,
            err: ?anyerror = null,

            fn run(j: *@This()) void {
                j.table.gatherRowsRangeBf16(j.prev, j.toks, j.dst, j.s0, j.e0) catch |e| {
                    j.err = e;
                };
            }
        };

        // 3. Prepare token IDs / QSA step metadata (zero CPU embedding gather in `use_rbf16`!).
        for (tokens, 0..) |tok, ti| {
            if (use_rbf16) {
                self.tok_host[ti] = @intCast(tok);
            } else {
                @memcpy(
                    self.h_emb_stage[ti * N_EMBD ..][0..N_EMBD],
                    self.embed_host_bf16[@as(usize, tok) * N_EMBD ..][0..N_EMBD],
                );
            }
            if (self.sm120_attn != null) {
                const pos_i32: i32 = @intCast(pos0 + ti);
                const n_kv: i32 = pos_i32 + 1;
                const n_bid: i32 = @divTrunc(n_kv, @as(i32, QSA_BLK_SZ));
                const width: i32 = @min(n_kv, @as(i32, QSA_CAP));
                self.steps_host[ti * 4 + 0] = pos_i32;
                self.steps_host[ti * 4 + 1] = n_kv;
                self.steps_host[ti * 4 + 2] = n_bid;
                self.steps_host[ti * 4 + 3] = width;
            }
        }

        // Upload token IDs (or legacy BF16 emb rows) + QSA step metadata
        const d_emb = self.sptr(self.o.emb_bf16);
        const d_tok = self.sptr(self.o.tok_dev);
        if (use_rbf16) {
            try cuda.copyH2DAsync(self.stream, self.scratch_buf, self.o.tok_dev, std.mem.sliceAsBytes(self.tok_host[0..m_usize]));
        } else {
            try cuda.copyH2DAsync(self.stream, self.scratch_buf, self.o.emb_bf16, std.mem.sliceAsBytes(self.h_emb_stage[0 .. m_usize * N_EMBD]));
        }
        if (self.sm120_attn != null) {
            try cuda.copyH2DAsync(self.stream, self.scratch_buf, self.o.steps_dev, std.mem.sliceAsBytes(self.steps_host[0 .. m_usize * QSA_STEP_COUNT]));
        }

        const d_R = self.sptr(self.o.R);
        const d_mixed = self.sptr(self.o.mixed);
        const d_mixed_bf = self.sptr(self.o.mixed_bf);
        const d_br = self.sptr(self.o.br_out);
        const d_xq = self.sptr(self.o.x_q);
        const d_xs_bm = self.sptr(self.o.x_s_bm);
        const d_xs_rm = self.sptr(self.o.x_s_rm);
        const h_i32: i32 = N_EMBD;
        const hc_i32: i32 = HC;
        const eps: f32 = RMS_EPS;

        const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len, self.o.total_bytes);
        var cb = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
        var cb_open = true;
        errdefer if (cb_open) cb.release();
        var enc = try cb.beginCompute();
        var enc_open = true;
        errdefer if (enc_open) enc.end();
        var ce = HintEnc.init(&enc, validated);

        // Broadcast embeddings -> R (`R_bf16` via GPU hot-cache lookup when `use_rbf16`, else FP32 `R`)
        if (use_rbf16) {
            const n_hot: i32 = @intCast(cuda_plan.EMB_HOT_ROWS);
            try ce.bind(self.kernels.embed_lookup_broadcast_bf16);
            try ce.setVal(&self.embed_host_dev, 0);
            try ce.setVal(&self.emb_hot_dev, 1);
            try ce.setVal(&d_tok, 2);
            try ce.setVal(&d_R, 3);
            try ce.setVal(&m, 4);
            try ce.setVal(&n_hot, 5);
            try ce.launch(.{ @intCast(m_usize), 1, 1 }, .{ 256, 1, 1 });
        } else {
            try ce.bind(self.kernels.embed_broadcast);
            try ce.setVal(&d_emb, 0);
            try ce.setVal(&d_R, 1);
            try ce.setVal(&m, 2);
            try ce.setVal(&h_i32, 3);
            try ce.setVal(&hc_i32, 4);
            try ce.launch(.{ @intCast(@divTrunc(m * @as(i32, N_EMBD) + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
        }

        var deferred_write = false;
        var deferred_moe_combine = false;

        // Overlap 16-thread PLE raw gather with Embed + ALL of Layer 0 (~15 ms GPU) so
        // Layer-1 PLE DMA finishes with 0.0 ms GPU idle bubble!
        const PleBgCoord = struct {
            table: *const HostPleTable,
            prev: []const u32,
            toks: []const u32,
            dst: []u8,
            fn run(c: *@This()) void {
                const RawJob = struct {
                    table: *const HostPleTable,
                    prev: []const u32,
                    toks: []const u32,
                    dst: []u8,
                    s0: usize,
                    e0: usize,
                    fn run(j: *@This()) void {
                        j.table.gatherRawRowsRange(j.prev, j.toks, j.dst, j.s0, j.e0);
                    }
                };
                const max_ple_thr: usize = 16;
                var raw_jobs: [max_ple_thr]RawJob = undefined;
                var ple_threads: [max_ple_thr]?std.Thread = @splat(null);
                const m_n = c.toks.len;
                const n_ple_thr = @min(max_ple_thr, (m_n + 31) / 32);
                const slice = (m_n + n_ple_thr - 1) / n_ple_thr;
                for (0..n_ple_thr) |ti| {
                    const s0 = ti * slice;
                    const e0 = @min(m_n, s0 + slice);
                    raw_jobs[ti] = .{
                        .table = c.table,
                        .prev = c.prev,
                        .toks = c.toks,
                        .dst = c.dst,
                        .s0 = s0,
                        .e0 = e0,
                    };
                    if (s0 < e0) {
                        ple_threads[ti] = std.Thread.spawn(.{}, RawJob.run, .{&raw_jobs[ti]}) catch null;
                        if (ple_threads[ti] == null) raw_jobs[ti].run();
                    }
                }
                for (0..n_ple_thr) |ti| {
                    if (ple_threads[ti]) |thr| thr.join();
                }
            }
        };
        const ple_bg_enabled = (m_usize >= 64 and self.ple_table.active and self.ple_table.mmaps.len > 0);
        const ple_raw_bytes = if (ple_bg_enabled) (m_usize * self.ple_table.hash.n_heads * PLE_ROW_BYTES) else 0;
        var ple_bg_coord: PleBgCoord = .{
            .table = &self.ple_table,
            .prev = st.ple_prev_toks[0..ctx_len],
            .toks = tokens,
            .dst = if (ple_bg_enabled) self.ple_emb_buf.sliceAs(u8, ple_raw_bytes).? else &.{},
        };
        // Wave 5: Do NOT spawn 16 PLE threads before Layer 0 is enqueued/committed!
        // Spawning OS threads right after embed_lookup preempted the main thread for 8.3 ms.
        // Instead, enqueue Embed + ALL of Layer 0 uninterrupted, commitAsync() at Layer 1,
        // then run 12-thread PLE gather (~4 ms) + DMA (~1.5 ms) 100% hidden behind Layer 0 (~14 ms GPU)!
        var ple_bg_thread: ?std.Thread = null;
        errdefer if (ple_bg_thread) |thr| thr.join();

        for (0..N_LAYERS) |li| {
            const lw = &self.layers[li];

            // 0. Layer-1 PLE injection right BEFORE pre-attention HC read
            if (lw.has_ple and self.ple_table.active) {
                enc.end();
                enc_open = false;
                try cb.commitAsync();
                cb.release();
                cb_open = false;

                const use_packed_gpu_ple = (self.ple_table.mmaps.len > 0);
                if (use_packed_gpu_ple) {
                    const raw_bytes = m_usize * self.ple_table.hash.n_heads * PLE_ROW_BYTES;
                    const raw_dst = self.ple_emb_buf.sliceAs(u8, raw_bytes).?;
                    if (ple_bg_thread) |thr| {
                        thr.join();
                        ple_bg_thread = null;
                    } else if (m_usize >= 64) {
                        ple_bg_coord.run();
                    } else {
                        self.ple_table.gatherRawRowsRange(st.ple_prev_toks[0..ctx_len], tokens, raw_dst, 0, m_usize);
                    }
                    try cuda.copyH2DAsync(self.ple_dma_stream, self.scratch_buf, self.o.ple_raw, raw_dst);
                } else {
                    if (m_usize >= 64) {
                        const max_ple_thr: usize = 16;
                        var ple_jobs: [max_ple_thr]PleJob = undefined;
                        var ple_threads: [max_ple_thr]?std.Thread = @splat(null);
                        const n_ple_thr = @min(max_ple_thr, (m_usize + 31) / 32);
                        const slice = (m_usize + n_ple_thr - 1) / n_ple_thr;
                        for (0..n_ple_thr) |ti| {
                            const s0 = ti * slice;
                            const e0 = @min(m_usize, s0 + slice);
                            ple_jobs[ti] = .{
                                .table = &self.ple_table,
                                .prev = st.ple_prev_toks[0..ctx_len],
                                .toks = tokens,
                                .dst = self.ple_emb_host_bf16[0 .. m_usize * N_EMBD],
                                .s0 = s0,
                                .e0 = e0,
                            };
                            if (s0 < e0) {
                                ple_threads[ti] = std.Thread.spawn(.{}, PleJob.run, .{&ple_jobs[ti]}) catch null;
                                if (ple_threads[ti] == null) ple_jobs[ti].run();
                            }
                        }
                        var ple_err: ?anyerror = null;
                        for (0..n_ple_thr) |ti| {
                            if (ple_threads[ti]) |thr| thr.join();
                            if (ple_jobs[ti].err) |e| ple_err = e;
                        }
                        if (ple_err) |e| return e;
                    } else {
                        try self.ple_table.gatherRowsBf16(st.ple_prev_toks[0..ctx_len], tokens, self.ple_emb_host_bf16[0 .. m_usize * N_EMBD]);
                    }
                    try cuda.copyH2DAsync(self.ple_dma_stream, self.scratch_buf, self.o.ple_emb, std.mem.sliceAsBytes(self.ple_emb_host_bf16[0 .. m_usize * N_EMBD]));
                }
                try self.ple_dma_ev.record(self.ple_dma_stream);
                try self.ple_dma_ev.waitOnStream(self.stream);

                cb = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
                cb_open = true;
                enc = try cb.beginCompute();
                enc_open = true;
                ce = HintEnc.init(&enc, validated);

                if (use_packed_gpu_ple) {
                    const d_ple_raw = self.sptr(self.o.ple_raw);
                    const d_ple_dst = self.sptr(self.o.ple_emb);
                    const n_rows_i32: i32 = @intCast(m_usize * self.ple_table.hash.n_heads);
                    try ce.bind(self.kernels.ple_decode_packed_bf16);
                    try ce.setVal(&d_ple_raw, 0);
                    try ce.setVal(&d_ple_dst, 1);
                    try ce.setVal(&n_rows_i32, 2);
                    try ce.launch(.{ @intCast(@divTrunc(n_rows_i32 + 3, 4)), 1, 1 }, .{ 128, 1, 1 });
                }

                if (deferred_write) {
                    const d_inj = self.sptr(self.o.inj);
                    if (use_rbf16) {
                        try ce.bind(self.kernels.hc_write_rbf16);
                        try ce.setVal(&d_R, 0);
                        try ce.setVal(&d_br, 1);
                        try ce.setVal(&d_inj, 2);
                        try ce.setVal(&m, 3);
                        try ce.launch(.{ HC, @intCast(m), 1 }, .{ 256, 1, 1 });
                    } else {
                        try ce.bind(self.kernels.hc_write);
                        try ce.setVal(&d_R, 0);
                        try ce.setVal(&d_br, 1);
                        try ce.setVal(&d_inj, 2);
                        try ce.setVal(&m, 3);
                        try ce.setVal(&h_i32, 4);
                        try ce.setVal(&hc_i32, 5);
                        try ce.launch(.{ @intCast(@divTrunc(m * @as(i32, HC_DIM) + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
                    }
                    deferred_write = false;
                }

                const d_ple_vram = self.sptr(self.o.ple_emb);
                const d_key_raw = self.sptr(self.o.ple_key);
                const d_val = self.sptr(self.o.ple_val);
                const d_gv = self.sptr(self.o.ple_gv);
                const d_gvn = self.sptr(self.o.ple_gvn);
                const ch_i32: i32 = HC_DIM;
                const r_elem_bytes: usize = if (use_rbf16) @sizeOf(u16) else @sizeOf(f32);

                // Sub-batch Layer-1 PLE by `PLE_SUBBATCH = 2048` reading BF16 PLE at 1.8 TB/s from VRAM `o.ple_emb`!
                var s0: usize = 0;
                while (s0 < m_usize) {
                    const sb: usize = @min(PLE_SUBBATCH, m_usize - s0);
                    const sb_i32: i32 = @intCast(sb);
                    const d_ple_sub = d_ple_vram + s0 * N_EMBD * @sizeOf(u16);
                    const d_R_sub = d_R + s0 * HC_DIM * r_elem_bytes;

                    try self.encodeFwhtQuantBf16(ce, d_ple_sub, d_xq, d_xs_bm, 0, sb_i32, N_EMBD);
                    try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.ple.key_proj, d_key_raw, sb_i32);
                    try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.ple.value_proj, d_val, sb_i32);

                    try ce.bind(if (use_rbf16) self.kernels.ple_gate_gv_norm_rbf16 else self.kernels.ple_gate_gv_norm);
                    try ce.setVal(&d_R_sub, 0);
                    try ce.setVal(&d_key_raw, 1);
                    try ce.setVal(&d_val, 2);
                    try ce.setVal(&lw.ple.norm_key, 3);
                    try ce.setVal(&lw.ple.norm_query, 4);
                    try ce.setVal(&lw.ple.norm_conv, 5);
                    try ce.setVal(&d_gv, 6);
                    try ce.setVal(&d_gvn, 7);
                    try ce.setVal(&sb_i32, 8);
                    try ce.setVal(&h_i32, 9);
                    try ce.setVal(&hc_i32, 10);
                    try ce.setVal(&eps, 11);
                    try ce.setVal(&self.delta_one, 12);
                    try ce.launch(.{ HC, @intCast(sb), 1 }, .{ 256, 1, 1 });

                    if (use_rbf16) {
                        try ce.bind(self.kernels.ple_dilated_conv_add_par_rbf16);
                        try ce.setVal(&d_R_sub, 0);
                        try ce.setVal(&d_gv, 1);
                        try ce.setVal(&d_gvn, 2);
                        try ce.setVal(&lw.ple.conv1d_w, 3);
                        try ce.setVal(&st.ple_conv_hist, 4);
                        try ce.setVal(&sb_i32, 5);
                        try ce.setVal(&ch_i32, 6);
                        try ce.launch(.{ HC_DIM / 256, @intCast(sb), 1 }, .{ 256, 1, 1 });

                        try ce.bind(self.kernels.ple_conv_hist_update);
                        try ce.setVal(&d_gvn, 0);
                        try ce.setVal(&st.ple_conv_hist, 1);
                        try ce.setVal(&sb_i32, 2);
                        try ce.setVal(&ch_i32, 3);
                        try ce.launch(.{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });
                    } else if (sb >= 16) {
                        try ce.bind(self.kernels.ple_dilated_conv_add_par);
                        try ce.setVal(&d_R_sub, 0);
                        try ce.setVal(&d_gv, 1);
                        try ce.setVal(&d_gvn, 2);
                        try ce.setVal(&lw.ple.conv1d_w, 3);
                        try ce.setVal(&st.ple_conv_hist, 4);
                        try ce.setVal(&sb_i32, 5);
                        try ce.setVal(&ch_i32, 6);
                        try ce.launch(.{ HC_DIM / 256, @intCast(sb), 1 }, .{ 256, 1, 1 });

                        try ce.bind(self.kernels.ple_conv_hist_update);
                        try ce.setVal(&d_gvn, 0);
                        try ce.setVal(&st.ple_conv_hist, 1);
                        try ce.setVal(&sb_i32, 2);
                        try ce.setVal(&ch_i32, 3);
                        try ce.launch(.{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });
                    } else {
                        try ce.bind(self.kernels.ple_dilated_conv_add);
                        try ce.setVal(&d_R_sub, 0);
                        try ce.setVal(&d_gv, 1);
                        try ce.setVal(&d_gvn, 2);
                        try ce.setVal(&lw.ple.conv1d_w, 3);
                        try ce.setVal(&st.ple_conv_hist, 4);
                        try ce.setVal(&sb_i32, 5);
                        try ce.setVal(&ch_i32, 6);
                        try ce.launch(.{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });
                    }

                    s0 += sb;
                }
            }

            // 1. Pre-attention HC read + fused FWHT quant (+ BF16 mixed for SM120 GDN `a/b` and DFlash2 taps)
            const use_sm120 = (self.sm120_attn != null);
            const df2_tap_k: ?u32 = if (slot == 0)
                if (self.df2_drafter) |df2| df2.tapSlotForLayer(li) else null
            else
                null;
            try self.encodeHcReadExComb(
                ce,
                lw.hc_attn,
                m,
                deferred_write,
                deferred_moe_combine,
                use_rbf16,
                !use_sm120,
                (use_sm120 and !lw.is_qsa) or (use_sm120 and df2_tap_k != null),
                true,
                false,
            );
            deferred_write = false;
            deferred_moe_combine = false;
            if (df2_tap_k) |tap_k| {
                const df2 = self.df2_drafter.?;
                const cap_n: usize = @min(m_usize, cuda_hint_dflash2.MAX_TAP_ROWS);
                const src_row0: usize = m_usize - cap_n;
                if (use_sm120) {
                    try df2.encodeCapturePrefillTapBf16(ce.enc, d_mixed_bf, src_row0, 0, cap_n, tap_k);
                } else {
                    try df2.encodeCapturePrefillTapF32(ce.enc, d_mixed, src_row0, 0, cap_n, tap_k);
                }
            }

            // 2. Attention (GDN or QSA)
            if (self.sm120_attn) |*sk| {
                if (!lw.is_qsa) {
                    try self.encodeSm120Gdn(ce, sk, lw, &st.gdn[lw.gdn_idx], m, m_usize, use_rbf16);
                } else {
                    try self.encodeSm120Qsa(ce, sk, lw, st, &st.qsa[lw.qsa_idx], m, m_usize, pos0, use_rbf16);
                }
            } else if (!lw.is_qsa) {
                const g = &lw.gdn;
                const g_st = &st.gdn[lw.gdn_idx];
                const d_qkv = self.sptr(self.o.qkv);
                const d_z = self.sptr(self.o.z_or_gv);
                const d_a = self.sptr(self.o.gdn_a);
                const d_b = self.sptr(self.o.gdn_b);
                const d_y = self.sptr(self.o.gdn_y);

                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, g.in_proj_qkv, d_qkv, m);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, g.in_proj_z, d_z, m);
                try self.encodeBf16Linear(ce, d_mixed, g.in_proj_a, d_a, m, GDN_HV, N_EMBD);
                try self.encodeBf16Linear(ce, d_mixed, g.in_proj_b, d_b, m, GDN_HV, N_EMBD);

                const c_i32: i32 = GDN_C;
                try ce.bind(self.kernels.gdn_conv1d_silu);
                try ce.setVal(&d_qkv, 0);
                try ce.setVal(&g.conv1d_w, 1);
                try ce.setVal(&g_st.conv_hist, 2);
                try ce.setVal(&m, 3);
                try ce.setVal(&c_i32, 4);
                try ce.launch(.{ GDN_C / 256, 1, 1 }, .{ 256, 1, 1 });

                const hk_i32: i32 = GDN_HK;
                const hv_i32: i32 = GDN_HV;
                const dk_i32: i32 = GDN_DK;
                try ce.bind(self.kernels.gdn_qk_norm);
                try ce.setVal(&d_qkv, 0);
                try ce.setVal(&m, 1);
                try ce.setVal(&c_i32, 2);
                try ce.setVal(&hk_i32, 3);
                try ce.setVal(&dk_i32, 4);
                try ce.setVal(&eps, 5);
                try ce.launch(.{ 2 * GDN_HK, @intCast(m), 1 }, .{ 32, 1, 1 });

                try ce.bind(self.kernels.gdn_recurrence);
                try ce.setVal(&d_qkv, 0);
                try ce.setVal(&d_z, 1);
                try ce.setVal(&d_a, 2);
                try ce.setVal(&d_b, 3);
                try ce.setVal(&g.a_log_f32, 4);
                try ce.setVal(&g.dt_bias, 5);
                try ce.setVal(&g.norm_w, 6);
                try ce.setVal(&g_st.state, 7);
                try ce.setVal(&d_y, 8);
                try ce.setVal(&m, 9);
                try ce.setVal(&c_i32, 10);
                try ce.setVal(&hk_i32, 11);
                try ce.setVal(&hv_i32, 12);
                try ce.setVal(&eps, 13);
                try ce.launch(.{ GDN_HV, 1, 1 }, .{ 512, 1, 1 });

                try self.encodeFwhtQuant(ce, d_y, d_xq, d_xs_bm, 0, m, GDN_ZV);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, g.out_proj, d_br, m);
            } else {
                const f = &lw.qsa;
                const q_st = &st.qsa[lw.qsa_idx];
                // All fallback QSA scratch pointers live inside the disjoint QSA overlay (`effective_chunk <= 256`).
                const d_q_proj = self.sptr(self.o.qsa_Qfb);
                const d_q_rot = self.sptr(self.o.qsa_qb);
                const d_q_gate = self.sptr(self.o.qsa_attn_h);
                const d_k = self.sptr(self.o.qsa_k);
                const d_v = self.sptr(self.o.qsa_v);
                const d_idx_qk = self.sptr(self.o.qsa_idx_qk);
                const d_idx_q = self.sptr(self.o.qsa_idx_q_rot);
                const d_attn_out = self.sptr(self.o.qsa_sel_ids);

                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.q_proj, d_q_proj, m);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.k_proj, d_k, m);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.v_proj, d_v, m);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.idx_qk, d_idx_qk, m);

                // Q split + norm + NeoX RoPE 64
                try ce.bind(self.kernels.qsa_prep_q);
                try ce.setVal(&d_q_proj, 0);
                try ce.setVal(&f.q_norm, 1);
                try ce.setVal(&d_q_rot, 2);
                try ce.setVal(&d_q_gate, 3);
                try ce.setVal(&m, 4);
                try ce.setVal(&kv_pos, 5);
                try ce.setVal(&eps, 6);
                try ce.setVal(&self.log2_theta, 7);
                try ce.setVal(&self.delta_one, 8);
                try ce.launch(.{ QSA_NH, @intCast(m), 1 }, .{ 32, 1, 1 });

                // K norm + RoPE + INT8 KV write + V INT8 KV write
                const max_ctx_i32: i32 = @intCast(self.max_ctx);
                try ce.bind(self.kernels.qsa_prep_kv_int8);
                try ce.setVal(&d_k, 0);
                try ce.setVal(&d_v, 1);
                try ce.setVal(&f.k_norm, 2);
                try ce.setVal(&q_st.k_q, 3);
                try ce.setVal(&q_st.k_s, 4);
                try ce.setVal(&q_st.v_q, 5);
                try ce.setVal(&q_st.v_s, 6);
                try ce.setVal(&m, 7);
                try ce.setVal(&kv_pos, 8);
                try ce.setVal(&max_ctx_i32, 9);
                try ce.setVal(&eps, 10);
                try ce.setVal(&self.log2_theta, 11);
                try ce.setVal(&self.delta_one, 12);
                try ce.launch(.{ QSA_NKV, @intCast(m), 1 }, .{ 32, 1, 1 });

                // Indexer Q norm + RoPE
                try ce.bind(self.kernels.qsa_prep_idx_q);
                try ce.setVal(&d_idx_qk, 0);
                try ce.setVal(&f.idx_q_norm, 1);
                try ce.setVal(&d_idx_q, 2);
                try ce.setVal(&m, 3);
                try ce.setVal(&kv_pos, 4);
                try ce.setVal(&eps, 5);
                try ce.setVal(&self.log2_theta, 6);
                try ce.setVal(&self.delta_one, 7);
                try ce.launch(.{ QSA_IQ, @intCast(m), 1 }, .{ 32, 1, 1 });

                // Indexer K 4-token block pooling + tail update
                const tail_len_i32: i32 = @intCast(q_st.tail_len);
                const nb_cached_i32: i32 = @intCast(q_st.nb_cached);
                const cat_len: u32 = q_st.tail_len + @as(u32, @intCast(m_usize));
                const n_new: u32 = cat_len / @as(u32, QSA_BLK_SZ);
                const n_new_i32: i32 = @intCast(n_new);
                if (n_new > 0) {
                    try ce.bind(self.kernels.qsa_pool_k);
                    try ce.setVal(&d_idx_qk, 0);
                    try ce.setVal(&f.idx_k_norm, 1);
                    try ce.setVal(&q_st.idx_tail, 2);
                    try ce.setVal(&q_st.idx_pool, 3);
                    try ce.setVal(&m, 4);
                    try ce.setVal(&tail_len_i32, 5);
                    try ce.setVal(&nb_cached_i32, 6);
                    try ce.setVal(&n_new_i32, 7);
                    try ce.setVal(&eps, 8);
                    try ce.setVal(&self.log2_theta, 9);
                    try ce.setVal(&self.delta_one, 10);
                    try ce.launch(.{ n_new, 1, 1 }, .{ 32, 1, 1 });
                }
                const new_rem: u32 = cat_len % @as(u32, QSA_BLK_SZ);
                if (new_rem > 0) {
                    try ce.bind(self.kernels.qsa_update_tail);
                    try ce.setVal(&d_idx_qk, 0);
                    try ce.setVal(&q_st.idx_tail, 1);
                    try ce.setVal(&m, 2);
                    try ce.setVal(&tail_len_i32, 3);
                    try ce.setVal(&n_new_i32, 4);
                    try ce.launch(.{ 1, 1, 1 }, .{ 128, 1, 1 });
                }
                const nb_after: u32 = q_st.nb_cached + n_new;
                q_st.nb_cached = nb_after;
                q_st.tail_len = new_rem;

                // Sparse block scoring + top-512 when nb_after > 512
                var d_top_blocks: u64 = 0;
                const topk_i32: i32 = QSA_TOPK_BLOCKS;
                if (nb_after > QSA_TOPK_BLOCKS) {
                    const nb_after_i32: i32 = @intCast(nb_after);
                    const d_scores = self.sptr(self.o.qsa_scores);
                    d_top_blocks = self.sptr(self.o.qsa_top_blocks);
                    try ce.bind(self.kernels.qsa_block_scores);
                    try ce.setVal(&d_idx_q, 0);
                    try ce.setVal(&q_st.idx_pool, 1);
                    try ce.setVal(&d_scores, 2);
                    try ce.setVal(&m, 3);
                    try ce.setVal(&kv_pos, 4);
                    try ce.setVal(&nb_after_i32, 5);
                    try ce.launch(.{ (nb_after + 3) / 4, @intCast(m), 1 }, .{ 128, 1, 1 });

                    try ce.bind(self.kernels.qsa_topk512);
                    try ce.setVal(&d_scores, 0);
                    try ce.setVal(&d_top_blocks, 1);
                    try ce.setVal(&m, 2);
                    try ce.setVal(&kv_pos, 3);
                    try ce.setVal(&nb_after_i32, 4);
                    try ce.setVal(&topk_i32, 5);
                    try ce.launch(.{ @intCast(m), 1, 1 }, .{ 256, 1, 1 });
                }

                // Causal INT8-KV Attention + Sigmoid Output Gate
                try ce.bind(self.kernels.qsa_attn_gate_int8);
                try ce.setVal(&d_q_rot, 0);
                try ce.setVal(&d_q_gate, 1);
                try ce.setVal(&q_st.k_q, 2);
                try ce.setVal(&q_st.k_s, 3);
                try ce.setVal(&q_st.v_q, 4);
                try ce.setVal(&q_st.v_s, 5);
                try ce.setVal(&d_top_blocks, 6);
                try ce.setVal(&d_attn_out, 7);
                try ce.setVal(&m, 8);
                try ce.setVal(&kv_pos, 9);
                try ce.setVal(&max_ctx_i32, 10);
                try ce.setVal(&topk_i32, 11);
                try ce.launch(.{ QSA_NH, @intCast(m), 1 }, .{ 128, 1, 1 });

                try self.encodeFwhtQuant(ce, d_attn_out, d_xq, d_xs_bm, 0, m, QSA_NH * QSA_HD);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.o_proj, d_br, m);
            }

            // 3. Fused post-attn HC write + pre-MLP HC read (+ BF16 mixed + FWHT quant for shared & routed!)
            try self.encodeHcReadEx(ce, lw.hc_mlp, m, true, use_rbf16, !use_sm120, use_sm120, true, true);

            // 4. MoE Router + Shared Expert + Routed Experts
            const d_rlog = self.sptr(self.o.router_logits);
            const d_sg = self.sptr(self.o.sg_logit);
            const d_eids = self.sptr(self.o.exp_ids);
            const d_ewts = self.sptr(self.o.exp_wts);
            const d_xrows = self.sptr(self.o.x_row_ids);

            if (self.sm120_attn) |*sk| {
                try self.encodeThinBf16(
                    ce,
                    sk,
                    d_mixed_bf,
                    &.{ lw.moe.router, lw.moe.shared_gate_inp },
                    &.{ d_rlog, d_sg },
                    &.{ N_EXPERT, 1 },
                    &.{ N_EXPERT, 1 },
                    m_usize,
                    N_EMBD,
                );
            } else {
                try self.encodeBf16Linear(ce, d_mixed, lw.moe.router, d_rlog, m, N_EXPERT, N_EMBD);
                try self.encodeBf16Linear(ce, d_mixed, lw.moe.shared_gate_inp, d_sg, m, 1, N_EMBD);
            }

            const e_i32: i32 = N_EXPERT;
            const kt_i32: i32 = K_USED;
            try ce.bind(self.kernels.moe_router_topk8);
            try ce.setVal(&d_rlog, 0);
            try ce.setVal(&d_eids, 1);
            try ce.setVal(&d_ewts, 2);
            try ce.setVal(&d_xrows, 3);
            try ce.setVal(&m, 4);
            try ce.setVal(&e_i32, 5);
            try ce.setVal(&kt_i32, 6);
            try ce.launch(.{ @intCast(@divTrunc(m + 3, 4)), 1, 1 }, .{ 32, 4, 1 });

            // Shared expert (uses quantized `mixed` produced directly by `encodeHcReadEx`!)
            const d_sh_g = self.sptr(self.o.sh_gate);
            const d_sh_u = self.sptr(self.o.sh_up);
            const d_sh_d = self.sptr(self.o.sh_down);
            if (use_rbf16) {
                try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, lw.moe.shared_gate, d_sh_g, m);
                try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, lw.moe.shared_up, d_sh_u, m);
            } else {
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.moe.shared_gate, d_sh_g, m);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.moe.shared_up, d_sh_u, m);
            }

            // Routed experts: resident vs QuickStream VRAM streaming
            const num_pairs: i32 = m * @as(i32, K_USED);
            const d_mgu = self.sptr(self.o.moe_gate_up);
            const d_mdn = self.sptr(self.o.moe_down);
            const gu_wi: usize = @backingInt(lw.moe.experts_gu.width);
            const dn_wi: usize = @backingInt(lw.moe.experts_dn.width);
            const gu_n: i32 = 2 * FF_EXP;
            const gu_k: i32 = N_EMBD;
            const dn_n: i32 = N_EMBD;
            const dn_k: i32 = FF_EXP;

            var gu_codes = lw.moe.experts_gu.codes;
            var gu_mscales = lw.moe.experts_gu.mscales;
            var gu_scales = lw.moe.experts_gu.scales;
            var dn_codes = lw.moe.experts_dn.codes;
            var dn_mscales = lw.moe.experts_dn.mscales;
            var dn_scales = lw.moe.experts_dn.scales;
            var active_eids = d_eids;

            if (self.streamer) |*s| {
                // Flush encoder so router IDs are visible, stream missing experts, resume encoder
                enc.end();
                enc_open = false;
                _ = try cb.commitAndWait();
                cb.release();
                cb_open = false;
                active_eids = try s.stageLayerExperts(li, self.scratch_buf, self.o.exp_ids, @intCast(num_pairs), self.stream);
                gu_codes = s.v_gu_codes_addr;
                gu_mscales = s.v_gu_mscales_addr;
                gu_scales = s.v_gu_scales_addr;
                dn_codes = s.v_dn_codes_addr;
                dn_mscales = s.v_dn_mscales_addr;
                dn_scales = s.v_dn_scales_addr;
                cb = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
                cb_open = true;
                enc = try cb.beginCompute();
                enc_open = true;
                ce = HintEnc.init(&enc, validated);
            }

            const use_moe_tc128_bf16 = (m >= 16 and self.streamer == null and !self.use_wmma);

            if (m < 16 or self.streamer != null) {
                // Decode/verify/streamed GEMV path (F32 output)
                const sr_row1: i32 = 1;
                const sr_blk1: i32 = m;
                try ce.bind(self.kernels.moe_gemv[gu_wi]);
                try ce.setVal(&d_xq, 0);
                try ce.setVal(&d_xs_bm, 1);
                try ce.setVal(&gu_codes, 2);
                try ce.setVal(&gu_mscales, 3);
                try ce.setVal(&gu_scales, 4);
                try ce.setVal(&active_eids, 5);
                try ce.setVal(&d_xrows, 6);
                try ce.setVal(&d_mgu, 7);
                try ce.setVal(&num_pairs, 8);
                try ce.setVal(&gu_n, 9);
                try ce.setVal(&gu_k, 10);
                try ce.setVal(&sr_row1, 11);
                try ce.setVal(&sr_blk1, 12);
                try ce.launch(.{ @intCast(@divTrunc(gu_n + 3, 4)), @intCast(num_pairs), 1 }, .{ 128, 1, 1 });

                // Fused SwiGLU + FWHT-256 + quant on [num_pairs, 1024 -> 512]
                const null_ptr: u64 = 0;
                const ff_i32: i32 = FF_EXP;
                try ce.bind(self.kernels.swiglu_fwht_quant);
                try ce.setVal(&d_mgu, 0);
                try ce.setVal(&null_ptr, 1);
                try ce.setVal(&d_xq, 2);
                try ce.setVal(&null_ptr, 3);
                try ce.setVal(&d_xs_rm, 4);
                try ce.setVal(&num_pairs, 5);
                try ce.setVal(&ff_i32, 6);
                try ce.launch(.{ FF_EXP / 256, @intCast(@divTrunc(num_pairs + 3, 4)), 1 }, .{ 32, 4, 1 });

                const sr_row2: i32 = FF_EXP / 256;
                const sr_blk2: i32 = 1;
                try ce.bind(self.kernels.moe_gemv[dn_wi]);
                try ce.setVal(&d_xq, 0);
                try ce.setVal(&d_xs_rm, 1);
                try ce.setVal(&dn_codes, 2);
                try ce.setVal(&dn_mscales, 3);
                try ce.setVal(&dn_scales, 4);
                try ce.setVal(&active_eids, 5);
                try ce.setVal(&null_ptr, 6);
                try ce.setVal(&d_mdn, 7);
                try ce.setVal(&num_pairs, 8);
                try ce.setVal(&dn_n, 9);
                try ce.setVal(&dn_k, 10);
                try ce.setVal(&sr_row2, 11);
                try ce.setVal(&sr_blk2, 12);
                try ce.launch(.{ @intCast(@divTrunc(dn_n + 3, 4)), @intCast(num_pairs), 1 }, .{ 128, 1, 1 });
            } else if (use_moe_tc128_bf16) {
                // Fast grouped MoE prefill path (BF16 overlaid IO):
                // Prefer 2-CTA/SM `tc64m` (BM=64xBN=128) for W2/W4/W8 when `use_rbf16` & `use_tc64m_moe`!
                const d_sx = self.sptr(self.o.sorted_x_rows);
                const d_so = self.sptr(self.o.sorted_out_rows);
                const d_te = self.sptr(self.o.tile_expert);
                const d_ts = self.sptr(self.o.tile_start);
                const d_tc = self.sptr(self.o.tile_count);
                const d_nt = self.sptr(self.o.num_tiles);
                const gu_ok_64m = (lw.moe.experts_gu.width == .b2 or lw.moe.experts_gu.width == .b3 or lw.moe.experts_gu.width == .b4 or lw.moe.experts_gu.width == .b8);
                const dn_ok_64m = (lw.moe.experts_dn.width == .b2 or lw.moe.experts_dn.width == .b3 or lw.moe.experts_dn.width == .b4 or lw.moe.experts_dn.width == .b8);
                const use_64m = (use_rbf16 and self.use_tc64m_moe and gu_ok_64m and dn_ok_64m);
                const max_tiles: i32 = if (use_64m)
                    @intCast(N_EXPERT + @divTrunc(@as(usize, @intCast(num_pairs)) + 63, 64))
                else
                    @intCast(N_EXPERT + @divTrunc(@as(usize, @intCast(num_pairs)) + 127, 128));

                if (use_rbf16) {
                    try ce.bind(self.kernels.moe_hist_64);
                    try ce.setVal(&active_eids, 0);
                    try ce.setVal(&d_xrows, 1);
                    try ce.setVal(&num_pairs, 2);
                    try ce.setVal(&e_i32, 3);
                    try ce.launch(.{ 64, 1, 1 }, .{ 256, 1, 1 });

                    try ce.bind(if (use_64m) self.kernels.moe_scan_tiles_64 else self.kernels.moe_scan_tiles_128);
                    try ce.setVal(&d_xrows, 0);
                    try ce.setVal(&d_te, 1);
                    try ce.setVal(&d_ts, 2);
                    try ce.setVal(&d_tc, 3);
                    try ce.setVal(&d_nt, 4);
                    try ce.setVal(&e_i32, 5);
                    try ce.setVal(&max_tiles, 6);
                    try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });

                    try ce.bind(self.kernels.moe_scatter_64);
                    try ce.setVal(&active_eids, 0);
                    try ce.setVal(&d_xrows, 1);
                    try ce.setVal(&d_sx, 2);
                    try ce.setVal(&d_so, 3); // tok_to_sorted [M, K_top]
                    try ce.setVal(&num_pairs, 4);
                    try ce.setVal(&kt_i32, 5);
                    try ce.setVal(&e_i32, 6);
                    try ce.launch(.{ 64, 1, 1 }, .{ 256, 1, 1 });
                } else {
                    try ce.bind(self.kernels.moe_plan_tiles_128);
                    try ce.setVal(&active_eids, 0);
                    try ce.setVal(&d_sx, 1);
                    try ce.setVal(&d_so, 2);
                    try ce.setVal(&d_te, 3);
                    try ce.setVal(&d_ts, 4);
                    try ce.setVal(&d_tc, 5);
                    try ce.setVal(&d_nt, 6);
                    try ce.setVal(&m, 7);
                    try ce.setVal(&kt_i32, 8);
                    try ce.setVal(&e_i32, 9);
                    try ce.setVal(&max_tiles, 10);
                    try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
                }

                const null_ptr: u64 = 0;
                // Wave 5: Keep inline 512-thr `moe_tc128_w4` (108.4 ms) / `moe_tc128_w2` (109.4 ms);
                // one-shot MoE unpack + W8 was 143.5 ms (+35 ms slower on real skewed prefill!).
                const gu_eff_w = lw.moe.experts_gu.width;
                const gu_eff_codes = gu_codes;
                const gu_eff_ms = gu_mscales;
                const gu_eff_wi: usize = @backingInt(gu_eff_w);
                const gu_smem: usize = if (use_64m) switch (gu_eff_w) {
                    .b8 => 36864,
                    .b4 => 46592,
                    .b3 => 41472,
                    .b2 => 40960,
                    else => 36864,
                } else switch (gu_eff_w) {
                    .b8 => 98304,
                    .b4 => 90112,
                    .b3, .b2 => 81920,
                    else => 36864,
                };
                const gu_bdim: u32 = if (use_64m) 256 else switch (gu_eff_w) {
                    .b4, .b3, .b2 => 512,
                    else => 256,
                };
                const gu_pipe = if (use_64m) switch (gu_eff_w) {
                    .b2 => self.kernels.moe_gemm_tc64m_w2_bf16,
                    .b3 => self.kernels.moe_gemm_tc64m_w3_bf16,
                    .b4 => self.kernels.moe_gemm_tc64m_w4_bf16,
                    .b8 => self.kernels.moe_gemm_tc64m_w8_bf16,
                    else => unreachable,
                } else self.kernels.moe_gemm_tc128_bf16[gu_eff_wi];
                const sr_row1: i32 = 1;
                const sr_blk1: i32 = m;
                try ce.bind(gu_pipe);
                try ce.setShared(gu_smem);
                try ce.setVal(&d_xq, 0);
                try ce.setVal(&d_xs_bm, 1);
                try ce.setVal(&gu_eff_codes, 2);
                try ce.setVal(&gu_eff_ms, 3);
                try ce.setVal(&gu_scales, 4);
                try ce.setVal(&d_te, 5);
                try ce.setVal(&d_ts, 6);
                try ce.setVal(&d_tc, 7);
                try ce.setVal(&d_sx, 8);
                try ce.setVal(&null_ptr, 9);
                try ce.setVal(&d_mgu, 10);
                try ce.setVal(&max_tiles, 11);
                try ce.setVal(&gu_n, 12);
                try ce.setVal(&gu_k, 13);
                try ce.setVal(&sr_row1, 14);
                try ce.setVal(&sr_blk1, 15);
                try ce.launch(.{ @intCast(@divTrunc(gu_n + 127, 128)), @intCast(max_tiles), 1 }, .{ gu_bdim, 1, 1 });

                const ff_i32: i32 = FF_EXP;
                try ce.bind(self.kernels.swiglu_fwht_quant_bf16);
                try ce.setVal(&d_mgu, 0);
                try ce.setVal(&null_ptr, 1);
                try ce.setVal(&d_xq, 2);
                try ce.setVal(&null_ptr, 3);
                try ce.setVal(&d_xs_rm, 4);
                try ce.setVal(&num_pairs, 5);
                try ce.setVal(&ff_i32, 6);
                try ce.launch(.{ FF_EXP / 256, @intCast(@divTrunc(num_pairs + 3, 4)), 1 }, .{ 32, 4, 1 });

                const dn_eff_w = lw.moe.experts_dn.width;
                const dn_eff_codes = dn_codes;
                const dn_eff_ms = dn_mscales;
                const dn_eff_wi: usize = @backingInt(dn_eff_w);
                const dn_smem: usize = if (use_64m) switch (dn_eff_w) {
                    .b8 => 36864,
                    .b4 => 46592,
                    .b3 => 41472,
                    .b2 => 40960,
                    else => 36864,
                } else switch (dn_eff_w) {
                    .b8 => 98304,
                    .b4 => 90112,
                    .b3, .b2 => 81920,
                    else => 36864,
                };
                const dn_bdim: u32 = if (use_64m) 256 else switch (dn_eff_w) {
                    .b4, .b3, .b2 => 512,
                    else => 256,
                };
                const dn_pipe = if (use_64m) switch (dn_eff_w) {
                    .b2 => self.kernels.moe_gemm_tc64m_w2_bf16,
                    .b3 => self.kernels.moe_gemm_tc64m_w3_bf16,
                    .b4 => self.kernels.moe_gemm_tc64m_w4_bf16,
                    .b8 => self.kernels.moe_gemm_tc64m_w8_bf16,
                    else => unreachable,
                } else self.kernels.moe_gemm_tc128_bf16[dn_eff_wi];
                const sr_row2: i32 = FF_EXP / 256;
                const sr_blk2: i32 = 1;
                const dn_out_rows: u64 = if (use_rbf16) null_ptr else d_so;
                try ce.bind(dn_pipe);
                try ce.setShared(dn_smem);
                try ce.setVal(&d_xq, 0);
                try ce.setVal(&d_xs_rm, 1);
                try ce.setVal(&dn_eff_codes, 2);
                try ce.setVal(&dn_eff_ms, 3);
                try ce.setVal(&dn_scales, 4);
                try ce.setVal(&d_te, 5);
                try ce.setVal(&d_ts, 6);
                try ce.setVal(&d_tc, 7);
                try ce.setVal(&null_ptr, 8);
                try ce.setVal(&dn_out_rows, 9);
                try ce.setVal(&d_mdn, 10);
                try ce.setVal(&max_tiles, 11);
                try ce.setVal(&dn_n, 12);
                try ce.setVal(&dn_k, 13);
                try ce.setVal(&sr_row2, 14);
                try ce.setVal(&sr_blk2, 15);
                try ce.launch(.{ @intCast(@divTrunc(dn_n + 127, 128)), @intCast(max_tiles), 1 }, .{ dn_bdim, 1, 1 });
            } else {
                // Universal WMMA grouped MoE prefill path (F32 output)
                const d_sx = self.sptr(self.o.sorted_x_rows);
                const d_so = self.sptr(self.o.sorted_out_rows);
                const d_te = self.sptr(self.o.tile_expert);
                const d_ts = self.sptr(self.o.tile_start);
                const d_tc = self.sptr(self.o.tile_count);
                const d_nt = self.sptr(self.o.num_tiles);
                const max_tiles: i32 = @intCast(N_EXPERT + @divTrunc(@as(usize, @intCast(num_pairs)) + 63, 64));

                try ce.bind(self.kernels.moe_plan_tiles);
                try ce.setVal(&active_eids, 0);
                try ce.setVal(&d_sx, 1);
                try ce.setVal(&d_so, 2);
                try ce.setVal(&d_te, 3);
                try ce.setVal(&d_ts, 4);
                try ce.setVal(&d_tc, 5);
                try ce.setVal(&d_nt, 6);
                try ce.setVal(&m, 7);
                try ce.setVal(&kt_i32, 8);
                try ce.setVal(&e_i32, 9);
                try ce.setVal(&max_tiles, 10);
                try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });

                const pipe_gu = if (self.use_wmma) self.kernels.moe_gemm_wmma[gu_wi] else self.kernels.moe_gemm_tc[gu_wi];
                const sr_row1: i32 = 1;
                const sr_blk1: i32 = m;
                try ce.bind(pipe_gu);
                try ce.setVal(&d_xq, 0);
                try ce.setVal(&d_xs_bm, 1);
                try ce.setVal(&gu_codes, 2);
                try ce.setVal(&gu_mscales, 3);
                try ce.setVal(&gu_scales, 4);
                try ce.setVal(&d_te, 5);
                try ce.setVal(&d_ts, 6);
                try ce.setVal(&d_tc, 7);
                try ce.setVal(&d_sx, 8);
                try ce.setVal(&d_so, 9);
                try ce.setVal(&d_mgu, 10);
                try ce.setVal(&max_tiles, 11);
                try ce.setVal(&gu_n, 12);
                try ce.setVal(&gu_k, 13);
                try ce.setVal(&sr_row1, 14);
                try ce.setVal(&sr_blk1, 15);
                try ce.launch(.{ @intCast(@divTrunc(gu_n + 63, 64)), @intCast(max_tiles), 1 }, .{ 256, 1, 1 });

                const null_ptr: u64 = 0;
                const ff_i32: i32 = FF_EXP;
                try ce.bind(self.kernels.swiglu_fwht_quant);
                try ce.setVal(&d_mgu, 0);
                try ce.setVal(&null_ptr, 1);
                try ce.setVal(&d_xq, 2);
                try ce.setVal(&null_ptr, 3);
                try ce.setVal(&d_xs_rm, 4);
                try ce.setVal(&num_pairs, 5);
                try ce.setVal(&ff_i32, 6);
                try ce.launch(.{ FF_EXP / 256, @intCast(@divTrunc(num_pairs + 3, 4)), 1 }, .{ 32, 4, 1 });

                const pipe_dn = if (self.use_wmma) self.kernels.moe_gemm_wmma[dn_wi] else self.kernels.moe_gemm_tc[dn_wi];
                const sr_row2: i32 = FF_EXP / 256;
                const sr_blk2: i32 = 1;
                try ce.bind(pipe_dn);
                try ce.setVal(&d_xq, 0);
                try ce.setVal(&d_xs_rm, 1);
                try ce.setVal(&dn_codes, 2);
                try ce.setVal(&dn_mscales, 3);
                try ce.setVal(&dn_scales, 4);
                try ce.setVal(&d_te, 5);
                try ce.setVal(&d_ts, 6);
                try ce.setVal(&d_tc, 7);
                try ce.setVal(&d_so, 8);
                try ce.setVal(&d_so, 9);
                try ce.setVal(&d_mdn, 10);
                try ce.setVal(&max_tiles, 11);
                try ce.setVal(&dn_n, 12);
                try ce.setVal(&dn_k, 13);
                try ce.setVal(&sr_row2, 14);
                try ce.setVal(&sr_blk2, 15);
                try ce.launch(.{ @intCast(@divTrunc(dn_n + 63, 64)), @intCast(max_tiles), 1 }, .{ 256, 1, 1 });
            }

            // Shared expert SwiGLU + FWHT-256 + down_proj
            const sh_d_i32: i32 = FF_SHARED;
            const null_ptr: u64 = 0;
            try ce.bind(if (use_rbf16) self.kernels.swiglu_fwht_quant_bf16 else self.kernels.swiglu_fwht_quant);
            try ce.setVal(&d_sh_g, 0);
            try ce.setVal(&d_sh_u, 1);
            try ce.setVal(&d_xq, 2);
            try ce.setVal(&d_xs_bm, 3);
            try ce.setVal(&null_ptr, 4);
            try ce.setVal(&m, 5);
            try ce.setVal(&sh_d_i32, 6);
            try ce.launch(.{ FF_SHARED / 256, @intCast(@divTrunc(m + 3, 4)), 1 }, .{ 32, 4, 1 });
            if (use_moe_tc128_bf16) {
                try self.encodeDenseLinearBf16(ce, d_xq, d_xs_bm, lw.moe.shared_down, d_sh_d, m);
                if (use_rbf16) {
                    const next_has_ple = (li + 1 < N_LAYERS and self.layers[li + 1].has_ple and self.ple_table.active);
                    if (!next_has_ple) {
                        // Fuse `moe_combine_bf16_out_gather` into the next layer's 1024-thread HC Read
                        // (eliminates 39/40 `moe_combine` launches + 14 GB of `br_out` DRAM traffic)!
                        deferred_moe_combine = true;
                        deferred_write = false;
                    } else {
                        const d_tok_to_sorted = self.sptr(self.o.sorted_out_rows);
                        try ce.bind(self.kernels.moe_combine_bf16_out_gather);
                        try ce.setVal(&d_mdn, 0);
                        try ce.setVal(&d_ewts, 1);
                        try ce.setVal(&d_tok_to_sorted, 2);
                        try ce.setVal(&d_sh_d, 3);
                        try ce.setVal(&d_sg, 4);
                        try ce.setVal(&d_br, 5);
                        try ce.setVal(&m, 6);
                        try ce.setVal(&h_i32, 7);
                        try ce.setVal(&kt_i32, 8);
                        const comb_elems: i32 = m * @as(i32, N_EMBD / 8);
                        try ce.launch(.{ @intCast(@divTrunc(comb_elems + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
                        deferred_write = true;
                    }
                } else {
                    try ce.bind(self.kernels.moe_combine_bf16);
                    try ce.setVal(&d_mdn, 0);
                    try ce.setVal(&d_ewts, 1);
                    try ce.setVal(&d_sh_d, 2);
                    try ce.setVal(&d_sg, 3);
                    try ce.setVal(&d_br, 4);
                    try ce.setVal(&m, 5);
                    try ce.setVal(&h_i32, 6);
                    try ce.setVal(&kt_i32, 7);
                    const comb_elems: i32 = m * @as(i32, N_EMBD / 8);
                    try ce.launch(.{ @intCast(@divTrunc(comb_elems + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
                    deferred_write = true;
                }
            } else {
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.moe.shared_down, d_sh_d, m);
                try ce.bind(self.kernels.moe_combine);
                try ce.setVal(&d_mdn, 0);
                try ce.setVal(&d_ewts, 1);
                try ce.setVal(&d_sh_d, 2);
                try ce.setVal(&d_sg, 3);
                try ce.setVal(&d_br, 4);
                try ce.setVal(&m, 5);
                try ce.setVal(&h_i32, 6);
                try ce.setVal(&kt_i32, 7);
                const comb_elems: i32 = m * @as(i32, N_EMBD);
                try ce.launch(.{ @intCast(@divTrunc(comb_elems + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
                deferred_write = true;
            }
        }

        if (ple_bg_thread) |thr| {
            thr.join();
            ple_bg_thread = null;
        }

        // 5. Final HC mixer + LM head (only on the last token row when emit_last_logits is true)
        var used_gpu_sampler = false;
        if (emit_last_logits) {
            const one: i32 = 1;
            if (use_rbf16 and last_row_only and m_usize > 1) {
                // Wave 6: Flush Layer-39 deferred MoE combine / HC write into ALL `m` rows of `R_bf16`
                // (so MTP `prefillFromExec` sees all `m` post-Layer-39 residual rows intact), then run
                // `final_mixer`'s `hc_down + hc_silu + hc_up_mix_fwht` ONLY on the 1 last row `m - 1`
                // (eliminates `m - 1` dead rows of `final_mixer` -> -0.80 ms prefill, 0-ULP bit-exact!).
                const d_inv_rms: u64 = if (deferred_moe_combine) self.sptr(self.o.br_out) else self.sptr(self.o.n_flat);
                const d_inj = self.sptr(self.o.inj);
                const kt_i32: i32 = K_USED;
                const zero64: u64 = 0;
                const d1: i32 = self.delta_one;
                const inv_hc: f32 = 0.25;
                if (deferred_moe_combine) {
                    const d_mdn = self.sptr(self.o.moe_down);
                    const d_ewts = self.sptr(self.o.exp_wts);
                    const d_tok_to_sorted = self.sptr(self.o.sorted_out_rows);
                    const d_sh_d = self.sptr(self.o.sh_down);
                    const d_sg = self.sptr(self.o.sg_logit);
                    try ce.bind(self.kernels.moe_combine_hc_read_rbf16_1024);
                    try ce.setVal(&d_R, 0);
                    try ce.setVal(&d_inj, 1);
                    try ce.setVal(&self.final_mixer.norm, 2);
                    try ce.setVal(&zero64, 3);
                    try ce.setVal(&d_inv_rms, 4);
                    try ce.setVal(&d_xq, 5);
                    try ce.setVal(&d_xs_bm, 6);
                    try ce.setVal(&zero64, 7);
                    try ce.setVal(&d_mdn, 8);
                    try ce.setVal(&d_ewts, 9);
                    try ce.setVal(&d_tok_to_sorted, 10);
                    try ce.setVal(&d_sh_d, 11);
                    try ce.setVal(&d_sg, 12);
                    try ce.setVal(&m, 13);
                    try ce.setVal(&kt_i32, 14);
                    try ce.setVal(&eps, 15);
                    try ce.setVal(&inv_hc, 16);
                    try ce.setVal(&d1, 17);
                    try ce.launch(.{ @intCast(m), 1, 1 }, .{ 512, 1, 1 });
                } else if (deferred_write) {
                    try ce.bind(self.kernels.hc_write_norm_fwht_inj_rbf16);
                    try ce.setVal(&d_R, 0);
                    try ce.setVal(&d_br, 1);
                    try ce.setVal(&d_inj, 2);
                    try ce.setVal(&self.final_mixer.norm, 3);
                    try ce.setVal(&zero64, 4);
                    try ce.setVal(&d_inv_rms, 5);
                    try ce.setVal(&d_xq, 6);
                    try ce.setVal(&d_xs_bm, 7);
                    try ce.setVal(&zero64, 8);
                    try ce.setVal(&m, 9);
                    try ce.setVal(&eps, 10);
                    try ce.setVal(&d1, 11);
                    try ce.launch(.{ HC, @intCast(m), 1 }, .{ 256, 1, 1 });
                }

                // Now compute `final_mixer` ONLY for the 1 last row `d_R_last` (stride `m = 1`!)
                const d_R_last = d_R + (m_usize - 1) * HC_DIM * @sizeOf(u16);
                const d_down = self.sptr(self.o.hc_down);
                const d_up = self.sptr(self.o.hc_up);
                try ce.bind(self.kernels.hc_write_norm_fwht_inj_rbf16);
                try ce.setVal(&d_R_last, 0);
                try ce.setVal(&zero64, 1);
                try ce.setVal(&zero64, 2);
                try ce.setVal(&self.final_mixer.norm, 3);
                try ce.setVal(&zero64, 4);
                try ce.setVal(&d_inv_rms, 5);
                try ce.setVal(&d_xq, 6);
                try ce.setVal(&d_xs_bm, 7);
                try ce.setVal(&zero64, 8);
                try ce.setVal(&one, 9);
                try ce.setVal(&eps, 10);
                try ce.setVal(&d1, 11);
                try ce.launch(.{ HC, 1, 1 }, .{ 256, 1, 1 });

                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, self.final_mixer.down, d_down, one);

                const d_down_q = d_up;
                const d_down_s = d_up + alignUp(HC_LR, 256);
                try ce.bind(self.kernels.hc_silu_scale_fwht_f32);
                try ce.setVal(&d_down, 0);
                try ce.setVal(&d_down_q, 1);
                try ce.setVal(&d_down_s, 2);
                try ce.setVal(&zero64, 3);
                try ce.setVal(&zero64, 4);
                try ce.setVal(&one, 5);
                try ce.setVal(&inv_hc, 6);
                try ce.launch(.{ 1, 1, 1 }, .{ 32, 1, 1 });

                const up_w = self.final_mixer.up;
                const up_wi: usize = @backingInt(up_w.width);
                const up_is_w8 = (up_w.width == .b8);
                const up_smem: usize = if (up_is_w8) 81920 else if (up_w.width == .b4) 45056 else 40960;
                try ce.bind(self.kernels.hc_up_mix_fwht_rbf16[up_wi]);
                try ce.setShared(up_smem);
                try ce.setVal(&d_down_q, 0);
                try ce.setVal(&d_down_s, 1);
                try ce.setVal(&up_w.codes, 2);
                try ce.setVal(&up_w.mscales, 3);
                try ce.setVal(&up_w.scales, 4);
                try ce.setVal(&d_R_last, 5);
                try ce.setVal(&d_inv_rms, 6);
                try ce.setVal(&self.final_mixer.norm, 7);
                try ce.setVal(&zero64, 8);
                try ce.setVal(&zero64, 9);
                try ce.setVal(&d_xq, 10);
                try ce.setVal(&d_xs_bm, 11);
                try ce.setVal(&zero64, 12);
                try ce.setVal(&one, 13);
                try ce.setVal(&inv_hc, 14);
                try ce.setVal(&d1, 15);
                try ce.launch(.{ N_EMBD / 256, 1, 1 }, .{ if (up_is_w8) @as(u32, 512) else @as(u32, 256), 1, 1 });
            } else {
                try self.encodeHcReadExComb(ce, self.final_mixer, m, deferred_write, deferred_moe_combine, use_rbf16, true, false, false, false);
                const last_mixed = d_mixed + (m_usize - 1) * N_EMBD * @sizeOf(f32);
                try self.encodeFwhtQuant(ce, last_mixed, d_xq, d_xs_bm, 0, one, N_EMBD);
            }
            const d_logits = self.sptr(self.o.logits);
            try self.encodeDenseLinear(ce, d_xq, d_xs_bm, self.lm_head, d_logits, one);

            if (greedy_only) {
                if (self.sm120_attn) |*sk| {
                    if (sk.dec) |*dec| {
                        const n_vocab_i32: i32 = N_VOCAB;
                        const out_tok_p = self.vhptr(self.vhio_out_tok);
                        try ce.bind(dec.sampler_greedy_cluster);
                        try ce.setVal(&d_logits, 0);
                        try ce.setVal(&n_vocab_i32, 1);
                        try ce.setVal(&out_tok_p, 2);
                        try ce.launch(.{ 8, 1, 1 }, .{ 1024, 1, 1 });
                        used_gpu_sampler = true;
                    }
                }
                if (!used_gpu_sampler) {
                    const d_av = self.sptr(self.o.arg_vals);
                    const d_ai = self.sptr(self.o.arg_ids);
                    const d_oid = self.sptr(self.o.out_id);
                    const d_oval = self.sptr(self.o.out_val);
                    const v_i32: i32 = N_VOCAB;
                    const nb_arg: i32 = 256;
                    try ce.bind(self.kernels.argmax_stage1);
                    try ce.setVal(&d_logits, 0);
                    try ce.setVal(&d_av, 1);
                    try ce.setVal(&d_ai, 2);
                    try ce.setVal(&v_i32, 3);
                    try ce.launch(.{ 256, 1, 1 }, .{ 256, 1, 1 });

                    try ce.bind(self.kernels.argmax_stage2);
                    try ce.setVal(&d_av, 0);
                    try ce.setVal(&d_ai, 1);
                    try ce.setVal(&d_oid, 2);
                    try ce.setVal(&d_oval, 3);
                    try ce.setVal(&nb_arg, 4);
                    try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
                }
            } else if (gpu_sampler_opt) |in_sp| {
                // Wave 6: Run GPU `sampler_sort` / `sampler_one_block` inside the SAME prefill CB
                // (eliminates 1 MB D2H copy + extra sync + CPU `sampleLogitsHost` -> -3 ms Card TTFT!).
                if (self.sm120_attn) |*sk| {
                    if (sk.dec) |*dec| {
                        const k = cuda_exec.sampledK(in_sp.top_k);
                        if (!in_sp.greedy and in_sp.temperature > 0.0 and k > 1 and in_sp.min_p < 1.0 and k <= 64) {
                            if (k <= 32) {
                                try self.encodeSamplerSort(ce, dec, 1, in_sp, k, self.vhptr(self.vhio_out_sampled));
                            } else {
                                try self.encodeSamplerOneBlock(ce, dec, 1, in_sp, self.vhptr(self.vhio_out_sampled));
                            }
                            used_gpu_sampler = true;
                        }
                    }
                }
            }
        }

        if (enc_open) {
            enc.end();
            enc_open = false;
        }
        if (cb_open) {
            _ = try cb.commitAndWait();
            cb.release();
            cb_open = false;
        }

        // Advance slot cursors
        var next_prev: [8]u32 = st.ple_prev_toks;
        ple_hash.advancePrevCtx(st.ple_prev_toks[0..ctx_len], tokens, next_prev[0..ctx_len]);
        st.ple_prev_toks = next_prev;
        st.ple_prev_valid = true;
        st.kv_pos += @intCast(m_usize);
        if (slot == 0) {
            self.last_r_is_bf16 = use_rbf16;
            self.last_r_rows = m_usize;
        }

        if (emit_last_logits) {
            if (used_gpu_sampler) {
                const hio_i32 = self.verify_hio_buf.sliceAs(i32, self.vhio_total / 4).?;
                const idx = if (greedy_only) self.vhio_out_tok / 4 else self.vhio_out_sampled / 4;
                return hio_i32[idx];
            }
            if (greedy_only) {
                var tok_id: i32 = 0;
                try self.scratch_buf.copyToHost(self.stream, std.mem.sliceAsBytes((&tok_id)[0..1]), self.o.out_id);
                try cuda.streamSynchronize(self.stream);
                return tok_id;
            }
        }
        return -1;
    }

    // ========================================================================
    // Speculative Verify (`M = 1..8` CUDA Graphs) + Async Commit + GPU Sampler
    // ========================================================================

    fn spinWaitResult(self: *CudaHintExecutor, slot_ptr: *const i32) qs.Error!i32 {
        return cuda_exec.spinWaitNonNegWithEvent(slot_ptr, &self.step_done_ev);
    }

    fn spinWaitRunner(vr: *cond_graph.CondGraphRunner, slot_ptr: *const i32) qs.Error!i32 {
        var polls: u32 = 0;
        while (true) {
            const v = @atomicLoad(i32, slot_ptr, .acquire);
            if (v >= 0) return v;
            polls +%= 1;
            if ((polls & 0x3FFF) == 0) {
                if (try vr.streamDone()) {
                    const v2 = @atomicLoad(i32, slot_ptr, .acquire);
                    if (v2 >= 0) return v2;
                    return error.CommandBufferExecutionFailed;
                }
            }
            std.atomic.spinLoopHint();
        }
    }

    fn encodeSamplerSort(
        self: *const CudaHintExecutor,
        ce: HintEnc,
        dec: *const Sm120DecodeKernels,
        n_rows: usize,
        pv: cuda_exec.SamplerParams,
        k: i32,
        out_addr: u64,
    ) qs.Error!void {
        const logits_p = self.sptr(self.o.logits);
        const n_vocab_i32: i32 = @intCast(N_VOCAB);
        const n_blocks_i32: i32 = @intCast((N_VOCAB + 4095) / 4096);
        const cand_p = self.sptr(self.o.v_samp_tmp);
        const done_p = self.sptr(self.o.v_samp_cnt);
        const zero64: u64 = 0;
        const zero32: i32 = 0;
        try ce.bind(dec.sampler_sort);
        try ce.setVal(&logits_p, 0);
        try ce.setVal(&n_vocab_i32, 1);
        try ce.setVal(&zero64, 2);
        try ce.setVal(&zero32, 3);
        try ce.setVal(&pv, 4);
        try ce.setVal(&k, 5);
        try ce.setVal(&n_blocks_i32, 6);
        try ce.setVal(&cand_p, 7);
        try ce.setVal(&done_p, 8);
        try ce.setVal(&out_addr, 9);
        try ce.setVal(&zero64, 10);
        try ce.setVal(&zero32, 11);
        try ce.setVal(&zero64, 12);
        try ce.setVal(&zero64, 13);
        try ce.launch(.{ @intCast(n_blocks_i32), @intCast(n_rows), 1 }, .{ 512, 1, 1 });
    }

    fn encodeSamplerOneBlock(
        self: *const CudaHintExecutor,
        ce: HintEnc,
        dec: *const Sm120DecodeKernels,
        n_rows: usize,
        p: cuda_exec.SamplerParams,
        out_addr: u64,
    ) qs.Error!void {
        const logits_p = self.sptr(self.o.logits);
        const n_vocab_i32: i32 = @intCast(N_VOCAB);
        const zero64: u64 = 0;
        const zero32: i32 = 0;
        try ce.bind(dec.sampler_one_block);
        try ce.setVal(&logits_p, 0);
        try ce.setVal(&n_vocab_i32, 1);
        try ce.setVal(&zero64, 2);
        try ce.setVal(&zero32, 3);
        try ce.setVal(&p, 4);
        try ce.setVal(&out_addr, 5);
        try ce.setVal(&zero64, 6);
        try ce.setVal(&zero32, 7);
        try ce.setVal(&zero64, 8);
        try ce.launch(.{ @intCast(n_rows), 1, 1 }, .{ 1024, 1, 1 });
    }

    fn buildLmHead1b(self: *CudaHintExecutor) !void {
        const n_vocab: usize = N_VOCAB;
        const n_tiles32: usize = (n_vocab + 31) / 32;
        const bits_bytes = alignUp(n_tiles32 * 64 * 32 * @sizeOf(u32), 256);
        const alpha_bytes = alignUp(n_tiles32 * 8 * 32 * @sizeOf(u16), 256);

        var bits_buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, bits_bytes, .device_local, self.hc);
        errdefer bits_buf.deinit();
        var alpha_buf = try qs.Buffer.allocDomainWithHoldContext(self.dev, alpha_bytes, .device_local, self.hc);
        errdefer alpha_buf.deinit();
        const bits_addr = try cuda.bufferDeviceAddress(bits_buf);
        const alpha_addr = try cuda.bufferDeviceAddress(alpha_buf);

        const wi: usize = @backingInt(self.lm_head.width);
        const n_i32: i32 = @intCast(N_VOCAB);
        const validated = try validateHintStepContract(bits_buf.raw, bits_buf.len, bits_bytes);
        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        const ce = HintEnc.init(&enc, validated);
        try ce.bind(self.kernels.lmhead_pack_1b[wi]);
        try ce.setVal(&self.lm_head.codes, 0);
        try ce.setVal(&self.lm_head.mscales, 1);
        try ce.setVal(&self.lm_head.scales, 2);
        try ce.setVal(&bits_addr, 3);
        try ce.setVal(&alpha_addr, 4);
        try ce.setVal(&n_i32, 5);
        try ce.launch(.{ @intCast((n_vocab + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cmd.commitAndWait();

        try self.weight_bufs.append(self.alloc, bits_buf);
        try self.weight_bufs.append(self.alloc, alpha_buf);
        self.total_vram_bytes += bits_bytes + alpha_bytes;
        self.lm_head_1b_bits = bits_addr;
        self.lm_head_1b_alpha = alpha_addr;
    }

    pub fn ensureLmHead1b(self: *CudaHintExecutor) !void {
        if (self.lm_head_1b_bits != 0) return;
        try self.buildLmHead1b();
    }

    /// Encodes FWHT-256 quant + 2-bit sign-sketch screen + exact 0-ULP HINT B256F refine
    /// across all `N_VOCAB` rows for DFlash2 draft candidates (`t = D1 = 7`), writing
    /// `[t, k_max]` exact candidate logits/IDs into `d_logits_base` (disjoint from `scratch_buf`).
    pub fn encodeLmHead1bDraftScreenRefine(
        self: *CudaHintExecutor,
        enc: *qs.Encoder,
        raw_rec: ?*cond_graph.Recorder,
        d_act_bf16: u64,
        d_xq: u64,
        d_xs_bm: u64,
        d_logits_base: u64,
        t: usize,
        k_max: usize,
        t_min: i32,
    ) qs.Error!void {
        if (t < 1 or t > MAX_VERIFY_T or self.lm_head_1b_bits == 0) return error.InvalidShape;
        const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len, self.o.total_bytes);
        const ce = if (raw_rec) |r| HintEnc.initRecorder(enc, validated, r) else HintEnc.init(enc, validated);
        const t_i32: i32 = @intCast(t);
        const t_u32: u32 = @intCast(t);
        const n_i32: i32 = N_VOCAB;
        const n_planes: i32 = 3;
        const k_max_i32: i32 = @intCast(k_max);
        const zero64: u64 = 0;

        try self.encodeFwhtQuantBf16(ce, d_act_bf16, d_xq, d_xs_bm, 0, t_i32, N_EMBD);

        const d_cand_logits = d_logits_base + LMHEAD_1B_CAND_LOGITS_OFF;
        const d_cand_ids = d_logits_base + LMHEAD_1B_CAND_IDS_OFF;
        const d_xplanes = d_logits_base + LMHEAD_1B_XPLANES_OFF;
        const d_xs_eff = d_logits_base + LMHEAD_1B_XSEFF_OFF;
        const d_xb_eff = d_logits_base + LMHEAD_1B_XBEFF_OFF;
        const d_ghist = d_logits_base + LMHEAD_1B_GHIST_OFF;
        const d_ccnt = d_logits_base + LMHEAD_1B_CCNT_OFF;
        const d_scores = d_logits_base + LMHEAD_1B_SCORES_OFF;

        try ce.bind(self.kernels.lmhead_x_bplanes);
        try ce.setVal(&d_xq, 0);
        try ce.setVal(&d_xs_bm, 1);
        try ce.setVal(&d_xplanes, 2);
        try ce.setVal(&d_xs_eff, 3);
        try ce.setVal(&d_xb_eff, 4);
        try ce.setVal(&d_ghist, 5);
        try ce.setVal(&d_ccnt, 6);
        try ce.setVal(&t_i32, 7);
        try ce.setVal(&n_planes, 8);
        try ce.launch(.{ t_u32, 1, 1 }, .{ 256, 1, 1 });

        try ce.bind(self.kernels.lmhead_screen_1b_p3[t - 1]);
        try ce.setVal(&self.lm_head_1b_bits, 0);
        try ce.setVal(&self.lm_head_1b_alpha, 1);
        try ce.setVal(&d_xplanes, 2);
        try ce.setVal(&d_xs_eff, 3);
        try ce.setVal(&d_xb_eff, 4);
        try ce.setVal(&d_scores, 5);
        try ce.setVal(&d_ghist, 6);
        try ce.setVal(&n_i32, 7);
        try ce.launch(.{ @intCast(LMHEAD_1B_VERIFY_CTAS), 1, 1 }, .{ 256, 1, 1 });

        try ce.bind(self.kernels.lmhead_select_global);
        try ce.setVal(&d_scores, 0);
        try ce.setVal(&d_ghist, 1);
        try ce.setVal(&zero64, 2);
        try ce.setVal(&d_cand_ids, 3);
        try ce.setVal(&d_ccnt, 4);
        try ce.setVal(&n_i32, 5);
        try ce.setVal(&n_i32, 6);
        try ce.setVal(&k_max_i32, 7);
        try ce.setVal(&t_min, 8);
        try ce.launch(.{ 128, t_u32, 1 }, .{ 256, 1, 1 });

        const wi: usize = @backingInt(self.lm_head.width);
        try ce.bind(self.kernels.lmhead_refine[wi]);
        try ce.setVal(&d_xq, 0);
        try ce.setVal(&d_xs_bm, 1);
        try ce.setVal(&self.lm_head.codes, 2);
        try ce.setVal(&self.lm_head.mscales, 3);
        try ce.setVal(&self.lm_head.scales, 4);
        try ce.setVal(&d_cand_ids, 5);
        try ce.setVal(&d_ccnt, 6);
        try ce.setVal(&d_cand_logits, 7);
        try ce.setVal(&t_i32, 8);
        try ce.setVal(&n_i32, 9);
        try ce.setVal(&k_max_i32, 10);
        try ce.launch(.{ @intCast((k_max + 3) / 4), t_u32, 1 }, .{ 128, 1, 1 });
    }

    pub const LMHEAD_1B_VERIFY_CTAS: usize = (N_VOCAB + 255) / 256; // 970
    pub const LMHEAD_1B_VERIFY_KMAX: usize = 2048;
    pub const LMHEAD_1B_VERIFY_TMIN: i32 = 512;
    pub const LMHEAD_1B_CAND_LOGITS_OFF: usize = 0; // [T, 2048] f32 = 64 KB
    pub const LMHEAD_1B_CAND_IDS_OFF: usize = 64 * 1024; // [T, 2048] i32 = 64 KB
    pub const LMHEAD_1B_XPLANES_OFF: usize = 128 * 1024; // [T, 8, 4, 8] u32 = 8 KB
    pub const LMHEAD_1B_XSEFF_OFF: usize = 136 * 1024; // [T, 8] f32 = 256 B
    pub const LMHEAD_1B_XBEFF_OFF: usize = 137 * 1024; // [T, 8] f32 = 256 B
    pub const LMHEAD_1B_GHIST_OFF: usize = 140 * 1024; // [T, 512] u32 = 16 KB
    pub const LMHEAD_1B_CCNT_OFF: usize = 160 * 1024; // [T] i32 = 32 B
    pub const LMHEAD_1B_SCORES_OFF: usize = 256 * 1024; // [T, 248320] f16 = 3.97 MB

    pub fn encodeLmHead1bVerify(
        self: *const CudaHintExecutor,
        ce: HintEnc,
        d_xq: u64,
        d_xs_bm: u64,
        d_logits_base: u64,
        t: usize,
        out_tok_p: u64,
    ) qs.Error!void {
        const t_i32: i32 = @intCast(t);
        const t_u32: u32 = @intCast(t);
        const n_i32: i32 = N_VOCAB;
        const n_planes: i32 = self.lmhead_1b_planes;
        const k_max_i32: i32 = @intCast(LMHEAD_1B_VERIFY_KMAX);
        const t_min_i32: i32 = LMHEAD_1B_VERIFY_TMIN;
        const zero64: u64 = 0;

        const d_cand_logits = d_logits_base + LMHEAD_1B_CAND_LOGITS_OFF;
        const d_cand_ids = d_logits_base + LMHEAD_1B_CAND_IDS_OFF;
        const d_xplanes = d_logits_base + LMHEAD_1B_XPLANES_OFF;
        const d_xs_eff = d_logits_base + LMHEAD_1B_XSEFF_OFF;
        const d_xb_eff = d_logits_base + LMHEAD_1B_XBEFF_OFF;
        const d_ghist = d_logits_base + LMHEAD_1B_GHIST_OFF;
        const d_ccnt = d_logits_base + LMHEAD_1B_CCNT_OFF;
        const d_scores = d_logits_base + LMHEAD_1B_SCORES_OFF;

        // 1a. Pack x_q -> exact mid-riser P-bit planes + zero g_hist & cand_count (< 0.7 us)
        try ce.bind(self.kernels.lmhead_x_bplanes);
        try ce.setVal(&d_xq, 0);
        try ce.setVal(&d_xs_bm, 1);
        try ce.setVal(&d_xplanes, 2);
        try ce.setVal(&d_xs_eff, 3);
        try ce.setVal(&d_xb_eff, 4);
        try ce.setVal(&d_ghist, 5);
        try ce.setVal(&d_ccnt, 6);
        try ce.setVal(&t_i32, 7);
        try ce.setVal(&n_planes, 8);
        try ce.launch(.{ t_u32, 1, 1 }, .{ 256, 1, 1 });

        // 1b. 1-bit sign screen across 248K rows -> fp16 scores + 512-bin global histogram
        const scr_pipe = if (n_planes == 3) self.kernels.lmhead_screen_1b_p3[t - 1] else self.kernels.lmhead_screen_1b_p2[t - 1];
        try ce.bind(scr_pipe);
        try ce.setVal(&self.lm_head_1b_bits, 0);
        try ce.setVal(&self.lm_head_1b_alpha, 1);
        try ce.setVal(&d_xplanes, 2);
        try ce.setVal(&d_xs_eff, 3);
        try ce.setVal(&d_xb_eff, 4);
        try ce.setVal(&d_scores, 5);
        try ce.setVal(&d_ghist, 6);
        try ce.setVal(&n_i32, 7);
        try ce.launch(.{ @intCast(LMHEAD_1B_VERIFY_CTAS), 1, 1 }, .{ 256, 1, 1 });

        // 1c. Exact global histogram cutoff -> collect global top 512..2048 distinct vocab IDs (zero CTA crowding!)
        try ce.bind(self.kernels.lmhead_select_global);
        try ce.setVal(&d_scores, 0);
        try ce.setVal(&d_ghist, 1);
        try ce.setVal(&zero64, 2);
        try ce.setVal(&d_cand_ids, 3);
        try ce.setVal(&d_ccnt, 4);
        try ce.setVal(&n_i32, 5);
        try ce.setVal(&n_i32, 6);
        try ce.setVal(&k_max_i32, 7);
        try ce.setVal(&t_min_i32, 8);
        try ce.launch(.{ 128, t_u32, 1 }, .{ 256, 1, 1 });

        // 2. Exact 0-ULP strict-IEEE HINT B256F refine on active global candidates
        const wi: usize = @backingInt(self.lm_head.width);
        try ce.bind(self.kernels.lmhead_refine[wi]);
        try ce.setVal(&d_xq, 0);
        try ce.setVal(&d_xs_bm, 1);
        try ce.setVal(&self.lm_head.codes, 2);
        try ce.setVal(&self.lm_head.mscales, 3);
        try ce.setVal(&self.lm_head.scales, 4);
        try ce.setVal(&d_cand_ids, 5);
        try ce.setVal(&d_ccnt, 6);
        try ce.setVal(&d_cand_logits, 7);
        try ce.setVal(&t_i32, 8);
        try ce.setVal(&n_i32, 9);
        try ce.setVal(&k_max_i32, 10);
        try ce.launch(.{ @intCast((LMHEAD_1B_VERIFY_KMAX + 3) / 4), t_u32, 1 }, .{ 128, 1, 1 });

        // 3. Exact argmax + system fence directly to pinned host out_tok
        try ce.bind(self.kernels.lmhead_cand_argmax);
        try ce.setVal(&d_cand_logits, 0);
        try ce.setVal(&d_cand_ids, 1);
        try ce.setVal(&d_ccnt, 2);
        try ce.setVal(&k_max_i32, 3);
        try ce.setVal(&out_tok_p, 4);
        try ce.launch(.{ 1, t_u32, 1 }, .{ 256, 1, 1 });
    }

    pub fn encodeLmHead1bMtp(
        self: *const CudaHintExecutor,
        ce: HintEnc,
        d_xq: u64,
        d_xs_bm: u64,
        d_logits_base: u64,
        dvocab_addr: u64,
        tier: usize,
        n_static: i32,
        n_total: i32,
        d_oid: u64,
        d_oprob: u64,
    ) qs.Error!void {
        const one_i32: i32 = 1;
        const two_i32: i32 = 2;
        const n_vocab_i32: i32 = N_VOCAB;
        const zero64: u64 = 0;

        const d_cand_logits = d_logits_base + 0;
        const d_cand_ids = d_logits_base + 8 * 1024;
        const d_xplanes = d_logits_base + 16 * 1024;
        const d_xs_eff = d_logits_base + 17 * 1024;
        const d_xb_eff = d_logits_base + 18 * 1024;
        const d_ghist = d_logits_base + 20 * 1024;
        const d_ccnt = d_logits_base + 24 * 1024;
        const d_scores = d_logits_base + 32 * 1024;

        // 1a. Pack x_q -> 2-bit planes + zero g_hist & cand_count (M=1, < 0.6 us)
        try ce.bind(self.kernels.lmhead_x_bplanes);
        try ce.setVal(&d_xq, 0);
        try ce.setVal(&d_xs_bm, 1);
        try ce.setVal(&d_xplanes, 2);
        try ce.setVal(&d_xs_eff, 3);
        try ce.setVal(&d_xb_eff, 4);
        try ce.setVal(&d_ghist, 5);
        try ce.setVal(&d_ccnt, 6);
        try ce.setVal(&one_i32, 7);
        try ce.setVal(&two_i32, 8);
        try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });

        var k_max: usize = undefined;
        if (tier == 0) {
            const n_ctas: usize = @intCast(@divTrunc(n_total + 127, 128)); // 200 CTAs -> 100% SM occupancy!
            k_max = 256;
            const k_max_i32: i32 = @intCast(k_max);
            const t_min_i32: i32 = 128;
            try ce.bind(self.kernels.lmhead_screen_1b_mtp_t0_p3);
            try ce.setVal(&self.lm_head_1b_bits, 0);
            try ce.setVal(&self.lm_head_1b_alpha, 1);
            try ce.setVal(&dvocab_addr, 2);
            try ce.setVal(&d_xplanes, 3);
            try ce.setVal(&d_xs_eff, 4);
            try ce.setVal(&d_xb_eff, 5);
            try ce.setVal(&d_scores, 6);
            try ce.setVal(&d_ghist, 7);
            try ce.setVal(&n_static, 8);
            try ce.setVal(&n_total, 9);
            try ce.setVal(&n_vocab_i32, 10);
            try ce.launch(.{ @intCast(n_ctas), 1, 1 }, .{ 128, 1, 1 });

            try ce.bind(self.kernels.lmhead_select_global);
            try ce.setVal(&d_scores, 0);
            try ce.setVal(&d_ghist, 1);
            try ce.setVal(&dvocab_addr, 2);
            try ce.setVal(&d_cand_ids, 3);
            try ce.setVal(&d_ccnt, 4);
            try ce.setVal(&n_total, 5);
            try ce.setVal(&n_static, 6);
            try ce.setVal(&k_max_i32, 7);
            try ce.setVal(&t_min_i32, 8);
            try ce.launch(.{ 16, 1, 1 }, .{ 256, 1, 1 });
        } else {
            k_max = LMHEAD_1B_VERIFY_KMAX;
            const k_max_i32: i32 = @intCast(k_max);
            const t_min_i32: i32 = LMHEAD_1B_VERIFY_TMIN;
            try ce.bind(self.kernels.lmhead_screen_1b_p2[0]);
            try ce.setVal(&self.lm_head_1b_bits, 0);
            try ce.setVal(&self.lm_head_1b_alpha, 1);
            try ce.setVal(&d_xplanes, 2);
            try ce.setVal(&d_xs_eff, 3);
            try ce.setVal(&d_xb_eff, 4);
            try ce.setVal(&d_scores, 5);
            try ce.setVal(&d_ghist, 6);
            try ce.setVal(&n_vocab_i32, 7);
            try ce.launch(.{ @intCast(LMHEAD_1B_VERIFY_CTAS), 1, 1 }, .{ 256, 1, 1 });

            try ce.bind(self.kernels.lmhead_select_global);
            try ce.setVal(&d_scores, 0);
            try ce.setVal(&d_ghist, 1);
            try ce.setVal(&zero64, 2);
            try ce.setVal(&d_cand_ids, 3);
            try ce.setVal(&d_ccnt, 4);
            try ce.setVal(&n_vocab_i32, 5);
            try ce.setVal(&n_vocab_i32, 6);
            try ce.setVal(&k_max_i32, 7);
            try ce.setVal(&t_min_i32, 8);
            try ce.launch(.{ 128, 1, 1 }, .{ 256, 1, 1 });
        }

        const k_max_i32: i32 = @intCast(k_max);
        const wi: usize = @backingInt(self.lm_head.width);
        try ce.bind(self.kernels.lmhead_refine[wi]);
        try ce.setVal(&d_xq, 0);
        try ce.setVal(&d_xs_bm, 1);
        try ce.setVal(&self.lm_head.codes, 2);
        try ce.setVal(&self.lm_head.mscales, 3);
        try ce.setVal(&self.lm_head.scales, 4);
        try ce.setVal(&d_cand_ids, 5);
        try ce.setVal(&d_ccnt, 6);
        try ce.setVal(&d_cand_logits, 7);
        try ce.setVal(&one_i32, 8);
        try ce.setVal(&n_vocab_i32, 9);
        try ce.setVal(&k_max_i32, 10);
        try ce.launch(.{ @intCast((k_max + 3) / 4), 1, 1 }, .{ 128, 1, 1 });

        try ce.bind(self.kernels.lmhead_cand_top_prob);
        try ce.setVal(&d_cand_logits, 0);
        try ce.setVal(&d_cand_ids, 1);
        try ce.setVal(&d_ccnt, 2);
        try ce.setVal(&k_max_i32, 3);
        try ce.setVal(&d_oid, 4);
        try ce.setVal(&d_oprob, 5);
        try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
    }

    fn encodeVerifyWindow(
        self: *CudaHintExecutor,
        ce: HintEnc,
        t: usize,
        rg: ?*qs.ReplayGraph,
        lanes: *std.ArrayListUnmanaged(cuda.GraphLaneSpan),
        use_1b_head: bool,
    ) !void {
        @setEvalBranchQuota(10000);
        const sk = &(self.sm120_attn orelse return error.UnsupportedBackend);
        const dec = &(sk.dec orelse return error.UnsupportedBackend);
        const st = &(self.slots[0] orelse return error.InvalidSlot);

        const t_i32: i32 = @intCast(t);
        const t_u32: u32 = @intCast(t);
        const h_i32: i32 = N_EMBD;
        const hc_i32: i32 = HC;
        const eps: f32 = RMS_EPS;
        const n_hot: i32 = @intCast(cuda_plan.EMB_HOT_ROWS);

        const d_R = self.sptr(self.o.R);
        const d_mixed = self.sptr(self.o.mixed);
        const d_br = self.sptr(self.o.br_out);
        const d_inj = self.sptr(self.o.inj);
        const d_xq = self.sptr(self.o.x_q);
        const d_xs_bm = self.sptr(self.o.x_s_bm);
        const d_xs_rm = self.sptr(self.o.x_s_rm);
        const d_v_tok = self.sptr(self.o.v_tok);
        const d_v_steps = self.sptr(self.o.v_steps);
        const d_v_pos_q = self.sptr(self.o.v_pos_q);
        const d_v_pos_k = self.sptr(self.o.v_pos_k);
        const d_v_pos_i = self.sptr(self.o.v_pos_i);
        const d_v_ple = self.sptr(self.o.v_ple_row);
        const d_v_seg = self.sptr(self.o.v_seg_row);
        const d_v_gab = self.sptr(self.o.v_gdn_gab);

        const rope: cuda_exec.RopeArgs = .{ .theta_scale = self.rope_theta_scale };

        // 0. Stage contiguous pinned host verify header -> VRAM (`v_stage_base`) in one GPU launch.
        {
            const n4: usize = self.o.v_stage_bytes / 16;
            const stage: cuda_exec.MtpStageArgs = .{
                .ns = 0,
                .fdst = self.sptr(self.o.v_stage_base),
                .fsrc = self.verify_hio_addr,
                .n4 = @intCast(n4),
            };
            const fb: u32 = @intCast(@min((n4 + 255) / 256, 30));
            try ce.bind(dec.mtp_stage);
            try ce.setVal(&stage, 0);
            try ce.launch(.{ @max(fb, 1), 1, 1 }, .{ 256, 1, 1 });
        }

        // 1. GPU BF16 embedding lookup + 4-stream FP32 HC broadcast -> `d_R [t, 8192]`.
        {
            try ce.bind(self.kernels.embed_lookup_broadcast_f32);
            try ce.setVal(&self.embed_host_dev, 0);
            try ce.setVal(&self.emb_hot_dev, 1);
            try ce.setVal(&d_v_tok, 2);
            try ce.setVal(&d_R, 3);
            try ce.setVal(&t_i32, 4);
            try ce.setVal(&h_i32, 5);
            try ce.setVal(&hc_i32, 6);
            try ce.setVal(&n_hot, 7);
            try ce.launch(.{ @intCast(@divTrunc(t_i32 * h_i32 + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
        }

        var deferred_write = false;
        var deferred_moe_combine = false;
        var df2_commit_span: ?cuda.GraphLaneSpan = null;
        const gdn_base_slot = st.gdn[0].state;

        for (0..N_LAYERS) |li| {
            const lw = &self.layers[li];

            // Layer-1 PLE injection (read-only on `ple_conv_hist` when `t > 1`, writing `v_ple_hist_snap`)
            if (lw.has_ple and self.ple_table.active) {
                if (deferred_write) {
                    try ce.bind(self.kernels.hc_write);
                    try ce.setVal(&d_R, 0);
                    try ce.setVal(&d_br, 1);
                    try ce.setVal(&d_inj, 2);
                    try ce.setVal(&t_i32, 3);
                    try ce.setVal(&h_i32, 4);
                    try ce.setVal(&hc_i32, 5);
                    try ce.launch(.{ @intCast(@divTrunc(t_i32 * @as(i32, HC_DIM) + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
                    deferred_write = false;
                }
                const d_key_raw = self.sptr(self.o.ple_key);
                const d_val = self.sptr(self.o.ple_val);
                const d_gv = self.sptr(self.o.ple_gv);
                const d_gvn = self.sptr(self.o.ple_gvn);
                const d_ple_snap = self.sptr(self.o.v_ple_hist_snap);
                const ch_i32: i32 = HC_DIM;
                const in_place_i32: i32 = 0;

                try self.encodeFwhtQuantBf16(ce, d_v_ple, d_xq, d_xs_bm, 0, t_i32, N_EMBD);
                const ple_fork: u32 = ce.cmdCount(rg);
                const ple_val_start: u32 = ple_fork;
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.ple.value_proj, d_val, t_i32);
                const ple_val_end: u32 = ce.cmdCount(rg);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.ple.key_proj, d_key_raw, t_i32);
                const ple_join: u32 = ce.cmdCount(rg);
                try lanes.append(self.alloc, .{
                    .fork_before_cmd = ple_fork,
                    .start_cmd = ple_val_start,
                    .end_cmd = ple_val_end,
                    .join_before_cmd = ple_join,
                    .lane = 1,
                    .disable_pdl = false,
                });

                try ce.bind(self.kernels.ple_gate_gv_norm);
                try ce.setVal(&d_R, 0);
                try ce.setVal(&d_key_raw, 1);
                try ce.setVal(&d_val, 2);
                try ce.setVal(&lw.ple.norm_key, 3);
                try ce.setVal(&lw.ple.norm_query, 4);
                try ce.setVal(&lw.ple.norm_conv, 5);
                try ce.setVal(&d_gv, 6);
                try ce.setVal(&d_gvn, 7);
                try ce.setVal(&t_i32, 8);
                try ce.setVal(&h_i32, 9);
                try ce.setVal(&hc_i32, 10);
                try ce.setVal(&eps, 11);
                try ce.setVal(&self.delta_one, 12);
                try ce.launch(.{ HC, t_u32, 1 }, .{ 256, 1, 1 });

                try ce.bind(self.kernels.ple_dilated_conv_add_verify);
                try ce.setVal(&d_R, 0);
                try ce.setVal(&d_gv, 1);
                try ce.setVal(&d_gvn, 2);
                try ce.setVal(&lw.ple.conv1d_w, 3);
                try ce.setVal(&st.ple_conv_hist, 4);
                try ce.setVal(&d_ple_snap, 5);
                try ce.setVal(&t_i32, 6);
                try ce.setVal(&ch_i32, 7);
                try ce.setVal(&in_place_i32, 8);
                try ce.launch(.{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });
            }

            // (A) Pre-attention HC read -> `d_mixed` (FP32) + `d_xq/d_xs_bm` (FWHT I8)
            // Wave 8: fuses previous layer's `moe_combine` directly on layers 2..39 (eliminates 38 launches + `d_br` traffic!)
            try self.encodeHcReadExComb(ce, lw.hc_attn, t_i32, deferred_write, deferred_moe_combine, false, true, false, true, false);
            deferred_write = false;
            deferred_moe_combine = false;
            if (self.df2_drafter) |df2| {
                if (df2.tapSlotForLayer(li)) |tap_k| {
                    try df2.encodeCaptureVerifyTap(ce.enc, ce.raw_rec, d_mixed, t, tap_k);
                    if (tap_k == cuda_hint_dflash2.N_TAPS - 1) {
                        const df2_fork: u32 = ce.cmdCount(rg);
                        try df2.encodeCommitBodyRec(ce.enc, ce.raw_rec, df2.tap_base, d_v_steps, t);
                        const df2_end: u32 = ce.cmdCount(rg);
                        df2_commit_span = .{
                            .fork_before_cmd = df2_fork,
                            .start_cmd = df2_fork,
                            .end_cmd = df2_end,
                            .join_before_cmd = df2_end,
                            .lane = 3,
                            .disable_pdl = true,
                        };
                    }
                }
            }

            // (B) Sequence Mixer: SM120 GDN (`gdn_window`) or SM120 QSA (`qsa_dec_fused` + `qsa_dec_attn`)
            if (!lw.is_qsa) {
                const gi = lw.gdn_idx;
                const g = &lw.gdn;
                const qkv_p = self.sptr(self.o.v_gdn_qkv_L + gi * MAX_VERIFY_T * GDN_C * @sizeOf(f32));
                const h_p = self.sptr(self.o.v_gdn_h_L + gi * MAX_VERIFY_T * GDN_C * @sizeOf(f32));
                const gate_p = self.sptr(self.o.v_gdn_gate_L + gi * MAX_VERIFY_T * GDN_HV * @sizeOf(f32));
                const beta_p = self.sptr(self.o.v_gdn_beta_L + gi * MAX_VERIFY_T * GDN_HV * @sizeOf(f32));
                const z_p = self.sptr(self.o.z_or_gv);
                const y_p = self.sptr(self.o.gdn_y);
                const state_off: u64 = @as(u64, gi) * GDN_STATE_FLOATS;
                const zero_u64: u64 = 0;

                const ra: cuda_exec.DecRecArgs = .{
                    .state = gdn_base_slot + @as(u64, gi) * GDN_STATE_BYTES,
                    .qkv = qkv_p,
                    .conv_w = g.conv1d_f32,
                    .x = d_mixed,
                    .w_alpha = g.in_proj_a,
                    .w_beta = g.in_proj_b,
                    .dt = g.dt_bias_f32,
                    .ssm_a = g.ssm_a_f32,
                    .z = z_p,
                    .gamma = g.norm_w_f32,
                    .h = h_p,
                    .gate = gate_p,
                    .beta = beta_p,
                    .o = y_p,
                    .yq = 0,
                    .C = GDN_C,
                    .n_embd = N_EMBD,
                    .h_k = GDN_HK,
                    .h_v = GDN_HV,
                    .eps = RMS_EPS,
                    .single_in_place = 0,
                    .early_trigger = 1,
                    .gate_act = 0,
                };

                // Wave 8: 3-lane GDN overlap (100% disjoint outputs & read-only inputs!):
                //   Lane 1: `in_proj_z` (joins ONLY right before `gdn_out_norm_fwht_f32`! Hides 100% of `in_proj_z` behind `qkv+conv+rec`!)
                //   Lane 2: `gdn_gates_win` (joins right before `gdn_seg_conv_8`!)
                //   Lane 0: `in_proj_qkv` -> `gdn_seg_conv_8` -> `gdn_rec_split_8`
                const gdn_fork: u32 = ce.cmdCount(rg);
                const z_start: u32 = gdn_fork;
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, g.in_proj_z, z_p, t_i32);
                const z_end: u32 = ce.cmdCount(rg);

                const gates_start: u32 = z_end;
                try ce.bind(dec.gdn_gates_win);
                try ce.setVal(&ra, 0);
                try ce.setVal(&t_i32, 1);
                try ce.setVal(&d_v_gab, 2);
                try ce.launch(.{ GDN_HV, @intCast((t + 3) / 4), 1 }, .{ 128, 1, 1 });
                const gates_end: u32 = ce.cmdCount(rg);

                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, g.in_proj_qkv, qkv_p, t_i32);

                const conv_cmd: u32 = ce.cmdCount(rg);
                try lanes.append(self.alloc, .{
                    .fork_before_cmd = gdn_fork,
                    .start_cmd = gates_start,
                    .end_cmd = gates_end,
                    .join_before_cmd = conv_cmd,
                    .lane = 2,
                    .disable_pdl = false,
                });

                try ce.bind(dec.gdn_seg_conv_8);
                try ce.setVal(&ra, 0);
                try ce.setVal(&d_v_seg, 1);
                try ce.setVal(&state_off, 2);
                try ce.setVal(&zero_u64, 3);
                try ce.setVal(&zero_u64, 4);
                try ce.setVal(&zero_u64, 5);
                try ce.setVal(&d_v_gab, 6);
                try ce.setVal(&t_i32, 7);
                try ce.launch(.{ GDN_HK + GDN_HV, t_u32, 1 }, .{ 128, 1, 1 });

                try ce.bind(dec.gdn_rec_split_8);
                try ce.setVal(&ra, 0);
                try ce.setVal(&d_v_seg, 1);
                try ce.setVal(&state_off, 2);
                try ce.setVal(&zero_u64, 3);
                try ce.setVal(&zero_u64, 4);
                try ce.setVal(&zero_u64, 5);
                try ce.setVal(&d_v_gab, 6);
                try ce.setVal(&t_i32, 7);
                try ce.launch(.{ GDN_HV * 4, t_u32, 1 }, .{ 128, 1, 1 });

                const gdn_norm_cmd: u32 = ce.cmdCount(rg);
                try lanes.append(self.alloc, .{
                    .fork_before_cmd = gdn_fork,
                    .start_cmd = z_start,
                    .end_cmd = z_end,
                    .join_before_cmd = gdn_norm_cmd,
                    .lane = 1,
                    .disable_pdl = false,
                });

                // Fused RMSNorm + un-permute Basalt [2,16] -> ST [16,2] + sigmoid(z) + H256 FWHT quant
                try ce.bind(self.kernels.gdn_out_norm_fwht_f32);
                try ce.setVal(&y_p, 0);
                try ce.setVal(&z_p, 1);
                try ce.setVal(&g.norm_w_f32, 2);
                try ce.setVal(&d_xq, 3);
                try ce.setVal(&d_xs_bm, 4);
                try ce.setVal(&t_i32, 5);
                try ce.setVal(&eps, 6);
                try ce.launch(.{ GDN_ZV / 256, @intCast(@divTrunc(t_i32 + 3, 4)), 1 }, .{ 32, 4, 1 });

                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, g.out_proj, d_br, t_i32);
            } else {
                const qi = lw.qsa_idx;
                const f = &lw.qsa;
                const q_st = &st.qsa[qi];
                const idx_qk_p = self.sptr(self.o.qsa_idx_qk);
                const qidx_p = self.sptr(self.o.qsa_idx_q_rot);
                const idx_raw_p = self.sptr(self.o.v_idx_raw_L + qi * MAX_VERIFY_T * QSA_ID * @sizeOf(f32));
                const tail_snap_p = self.sptr(self.o.v_idx_tail_snap_L + qi * 31 * QSA_ID * @sizeOf(f32));
                const qfull_p = self.sptr(self.o.qsa_Qfb);
                const qcur_p = self.sptr(self.o.v_qsa_q_rot);
                const kcur_p = self.sptr(self.o.qsa_k);
                const vcur_p = self.sptr(self.o.qsa_v);
                const scores_p = self.sptr(self.o.qsa_scores);
                const sel_p = self.sptr(self.o.qsa_sel_ids);
                const attn_o_p = self.sptr(self.o.v_qsa_attn_o);
                const attn_gated_p = self.sptr(self.o.qsa_attn_h);

                const kv_base: cuda_exec.QsaDecKvPost = .{
                    .kcur = kcur_p,
                    .vcur = vcur_p,
                    .pos_k = d_v_pos_k,
                    .pos_stride = 0,
                    .k_norm = f.k_norm_f32,
                    .steps = d_v_steps,
                    .k_q = q_st.k_q,
                    .v_q = q_st.v_q,
                    .k_scale = q_st.k_s,
                    .v_scale = q_st.v_s,
                    .page_table = st.page_table,
                    .idx_raw = idx_raw_p,
                    .idx_k_norm = f.idx_k_norm_f32,
                    .tail = q_st.idx_tail,
                    .dead = q_st.idx_dead,
                    .pooled = q_st.idx_pool,
                    .block_pos = q_st.idx_bpos,
                    .tail_snap = tail_snap_p,
                    .max_cells = @intCast(self.max_ctx),
                    .pooled_stride = QSA_ID,
                    .eps = RMS_EPS,
                    .part = 0,
                };
                const q_base: cuda_exec.QsaDecQPost = .{
                    .q_full = qfull_p,
                    .qcur = qcur_p,
                    .pos_q = d_v_pos_q,
                    .q_norm = f.q_norm_f32,
                    .q_idx = qidx_p,
                    .pos_i = d_v_pos_i,
                    .idx_q_norm = f.idx_q_norm_f32,
                    .eps = RMS_EPS,
                    .rot = 0,
                    .part = 0,
                };

                // Wave 8: 3-lane QSA overlap (matching Track A exact 3-way QSA preamble, `disable_pdl = false`!):
                //   Lane 1: `idx_qk + split + idx_post + block_scores + topk`
                //   Lane 2: `v+k` (dual small-N) + `kv_post`
                //   Lane 0: `q_proj` + `q_post`
                const qsa_fork: u32 = ce.cmdCount(rg);
                const idx_start: u32 = qsa_fork;
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.idx_qk, idx_qk_p, t_i32);
                try ce.bind(self.kernels.split_idx_qk);
                try ce.setVal(&idx_qk_p, 0);
                try ce.setVal(&qidx_p, 1);
                try ce.setVal(&idx_raw_p, 2);
                try ce.setVal(&t_i32, 3);
                try ce.launch(.{ @intCast((t * 640 + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

                {
                    var kp = kv_base;
                    kp.part = 2;
                    var qp = q_base;
                    qp.part = 2;
                    const n_kv: i32 = QSA_NKV;
                    const n_head: i32 = QSA_NH;
                    const idx_heads: i32 = QSA_IQ;
                    const q_blocks: i32 = t_i32 * @as(i32, QSA_IQ);
                    try ce.bind(dec.qsa_idx_post);
                    try ce.setVal(&kp, 0);
                    try ce.setVal(&qp, 1);
                    try ce.setVal(&t_i32, 2);
                    try ce.setVal(&n_kv, 3);
                    try ce.setVal(&n_head, 4);
                    try ce.setVal(&idx_heads, 5);
                    try ce.setVal(&q_blocks, 6);
                    try ce.setVal(&rope, 7);
                    try ce.launch(.{ @intCast(q_blocks + 1), 1, 1 }, .{ 256, 1, 1 });
                }

                {
                    const ps: i64 = QSA_ID;
                    const mb: i64 = @intCast(self.max_blocks);
                    const skip_id: i32 = 1;
                    const score_pipe = if (t == 1) dec.qsa_bs_1 else if (t == 2) dec.qsa_bs_2 else if (t <= 4) dec.qsa_bs_4 else dec.qsa_bs_4x4;
                    const score_grid: [3]u32 = if (t <= 4) .{ self.sm_count * 2, 1, 1 } else .{ self.sm_count, 2, 1 };
                    try ce.bind(score_pipe);
                    try ce.setVal(&q_st.idx_pool, 0);
                    try ce.setVal(&ps, 1);
                    try ce.setVal(&q_st.idx_dead, 2);
                    try ce.setVal(&qidx_p, 3);
                    try ce.setVal(&d_v_steps, 4);
                    try ce.setVal(&t_i32, 5);
                    try ce.setVal(&mb, 6);
                    try ce.setVal(&scores_p, 7);
                    try ce.setVal(&skip_id, 8);
                    try ce.launch(score_grid, .{ 256, 1, 1 });

                    const cap: i64 = QSA_CAP;
                    try ce.bind(dec.qsa_topk_cluster);
                    try ce.setVal(&scores_p, 0);
                    try ce.setVal(&d_v_steps, 1);
                    try ce.setVal(&mb, 2);
                    try ce.setVal(&cap, 3);
                    try ce.setVal(&sel_p, 4);
                    try ce.launch(.{ 8, t_u32, 1 }, .{ 1024, 1, 1 });
                }
                const idx_end: u32 = ce.cmdCount(rg);

                // Lane 2: V+K (fused dual small-N GEMV) + KV post
                const kv_start: u32 = idx_end;
                try self.encodeDenseLinearDualSmallN(ce, d_xq, d_xs_bm, f.v_proj, vcur_p, f.k_proj, kcur_p, t_i32);
                {
                    var kp = kv_base;
                    kp.part = 1;
                    const n_kv: i32 = QSA_NKV;
                    const pg: i32 = QSA_PAGE_SIZE;
                    try ce.bind(dec.qsa_kv_post);
                    try ce.setVal(&kp, 0);
                    try ce.setVal(&t_i32, 1);
                    try ce.setVal(&n_kv, 2);
                    try ce.setVal(&pg, 3);
                    try ce.setVal(&rope, 4);
                    try ce.launch(.{ t_u32 * @as(u32, QSA_NKV), 1, 1 }, .{ 256, 1, 1 });
                }
                const kv_end: u32 = ce.cmdCount(rg);

                // Lane 0: Q projection + Q post
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.q_proj, qfull_p, t_i32);
                {
                    var qp = q_base;
                    qp.part = 1;
                    const n_head: i32 = QSA_NH;
                    const idx_heads: i32 = QSA_IQ;
                    try ce.bind(dec.qsa_q_post);
                    try ce.setVal(&qp, 0);
                    try ce.setVal(&t_i32, 1);
                    try ce.setVal(&n_head, 2);
                    try ce.setVal(&idx_heads, 3);
                    try ce.setVal(&rope, 4);
                    try ce.launch(.{ t_u32 * @as(u32, QSA_NH), 1, 1 }, .{ 256, 1, 1 });
                }
                const qsa_join: u32 = ce.cmdCount(rg);
                try lanes.append(self.alloc, .{
                    .fork_before_cmd = qsa_fork,
                    .start_cmd = idx_start,
                    .end_cmd = idx_end,
                    .join_before_cmd = qsa_join,
                    .lane = 1,
                    .disable_pdl = false,
                });
                try lanes.append(self.alloc, .{
                    .fork_before_cmd = qsa_fork,
                    .start_cmd = kv_start,
                    .end_cmd = kv_end,
                    .join_before_cmd = qsa_join,
                    .lane = 2,
                    .disable_pdl = false,
                });

                // 5. Sparse Attention (`verify_attn` + `verify_attn_merge` -> FP32 `attn_gated_p`)
                {
                    const aa: cuda_exec.AttnArgs = .{
                        .q = qcur_p,
                        .p = .{
                            .k_q = q_st.k_q,
                            .v_q = q_st.v_q,
                            .k_scale = q_st.k_s,
                            .v_scale = q_st.v_s,
                            .page_table = st.page_table,
                        },
                        .ids = sel_p,
                        .steps = d_v_steps,
                        .scratch = self.sptr(self.o.v_qsa_attn_split),
                        .attn = attn_o_p,
                        .q_full = qfull_p,
                        .attn_gated = attn_gated_p,
                        .xq = d_xq,
                        .n_rows = t_i32,
                    };
                    if (t == 1) {
                        try ce.bind(dec.qsa_verify_attn_1);
                        try ce.setVal(&aa, 0);
                        try ce.setShared(84992);
                        try ce.launch(.{ QSA_ATTN_CHUNKS, QSA_NKV, 1 }, .{ 256, 1, 1 });
                    } else {
                        try ce.bind(dec.qsa_verify_attn_wide);
                        try ce.setVal(&aa, 0);
                        try ce.setShared(34304);
                        try ce.launch(.{ QSA_ATTN_CHUNKS, QSA_NKV, t_u32 }, .{ 128, 1, 1 });
                    }
                    // Wave 12e: Fused QSA verify merge + gate + H256 FWHT quant (eliminates 10 `fwht256_quant` launches/rd!)
                    try ce.bind(self.kernels.qsa_verify_attn_merge_fwht);
                    try ce.setVal(&aa.scratch, 0);
                    try ce.setVal(&aa.steps, 1);
                    try ce.setVal(&aa.q_full, 2);
                    try ce.setVal(&d_xq, 3);
                    try ce.setVal(&d_xs_bm, 4);
                    try ce.setVal(&aa.n_kv_heads, 5);
                    try ce.setVal(&aa.n_chunks, 6);
                    try ce.setVal(&aa.stride, 7);
                    try ce.setVal(&t_i32, 8);
                    try ce.setShared(2 * QSA_ATTN_CHUNKS * @sizeOf(f32));
                    try ce.launch(.{ QSA_NH, t_u32, 1 }, .{ 256, 1, 1 });
                }

                // 6. o_proj -> `d_br` (`d_xq/d_xs_bm` already produced by fused `qsa_verify_attn_merge_fwht`!)
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, f.o_proj, d_br, t_i32);
            }

            // (C) Post-attention HC read (fuses attention `hc_write`) -> `d_mixed` + `d_xq/d_xs_bm/d_xs_rm`
            try self.encodeHcReadEx(ce, lw.hc_mlp, t_i32, true, false, true, false, true, true);

            // (D) MoE: Router + Unique-Expert Grouper + Expert-Deduplicating Grouped GEMV + Shared Expert + Combine
            {
                const d_rl = self.sptr(self.o.router_logits);
                const d_sg = self.sptr(self.o.sg_logit);
                const d_ewts = self.sptr(self.o.exp_wts);
                const d_u_exp = self.sptr(self.o.v_moe_u_exp);
                const d_u_off = self.sptr(self.o.v_moe_u_off);
                const d_u_pair = self.sptr(self.o.v_moe_u_pair);
                const d_u_cnt = self.sptr(self.o.v_moe_u_count);
                const d_sh_g = self.sptr(self.o.sh_gate);
                const d_sh_u = self.sptr(self.o.sh_up);
                const d_sh_d = self.sptr(self.o.sh_down);
                const d_mgu = self.sptr(self.o.moe_gate_up);
                const d_mdn = self.sptr(self.o.moe_down);
                const pairs_i32: i32 = t_i32 * @as(i32, K_USED);
                const pairs_u32: u32 = @intCast(pairs_i32);

                // 2-lane MoE overlap: run Router + TopK8 uncontested first, then fork Lane 1 Shared Expert
                // behind routed `moe_gu + swiglu + moe_dn` so 1024-CTA `shared_gate+up` never starves 1-CTA `topk8_group`!
                const d_sh_xq = self.sptr(self.o.hc_up);
                const d_sh_xs = d_sh_xq + 4096;
                const d_rt_xq = d_sh_xq + 8192;
                const d_rt_xs = d_sh_xq + 40960;

                // Router + Shared Gate + TopK8 + Grouper (129-CTA single-read multi-row router + TopK8 grouper!)
                const kt_i32: i32 = K_USED;
                try self.encodeBf16RouterSg(ce, d_mixed, lw.moe.router, lw.moe.shared_gate_inp, d_rl, d_sg, t_i32, N_EXPERT, N_EMBD);
                try ce.bind(self.kernels.moe_router_topk8_group);
                try ce.setVal(&d_rl, 0);
                try ce.setVal(&d_ewts, 1);
                try ce.setVal(&d_u_exp, 2);
                try ce.setVal(&d_u_off, 3);
                try ce.setVal(&d_u_pair, 4);
                try ce.setVal(&d_u_cnt, 5);
                try ce.setVal(&t_i32, 6);
                try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
                const moe_fork: u32 = ce.cmdCount(rg);

                // Grouped MoE gate_up (`pair_shift = 3` => `xr = pair >> 3`):
                // Wave 10c: Coalesced zero-K-loop W2/W4 kernels (`-0.38 ms/rd` W2, `-0.21 ms/rd` W4, 0-ULP bit-exact!).
                {
                    const gu_n: i32 = 2 * FF_EXP;
                    const gu_k: i32 = N_EMBD;
                    const sh3: i32 = 3;
                    const nb_gu: i32 = N_EMBD / 256;
                    const one_i32: i32 = 1;
                    const gu_w = lw.moe.experts_gu.width;
                    // Wave 10d: `imma_qt_w2` (1.50 ms/40L, 92% DRAM roofline, 1024 CTAs preserving Lane 1 Shared Expert overlap)
                    // beats 8192-CTA `coal_w2` by -0.21 ms/rd end-to-end; keep `coal_w4` for W4 (`HINT8`) where it won cleanly!
                    const use_coal_w2 = false;
                    const use_coal_w4 = (t >= 1 and t <= 8 and !self.use_wmma and gu_w == .b4 and gu_k == 2048);
                    const use_qt = (!use_coal_w2 and !use_coal_w4 and !self.use_wmma and (gu_w == .b3 or (t >= 2 and (gu_w == .b2 or gu_w == .b8))));
                    const gu_pipe = if (use_coal_w2)
                        self.kernels.moe_coal_w2_k2048
                    else if (use_coal_w4)
                        self.kernels.moe_coal_w4_k2048
                    else if (use_qt) switch (gu_w) {
                        .b2 => self.kernels.moe_imma_qt_w2,
                        .b3 => self.kernels.moe_imma_qt_w3,
                        .b8 => self.kernels.moe_imma_qt_w8,
                        else => unreachable,
                    } else self.kernels.moe_gemv_grouped[@backingInt(gu_w)];
                    try ce.bind(gu_pipe);
                    try ce.setVal(&d_xq, 0);
                    try ce.setVal(&d_xs_rm, 1);
                    try ce.setVal(&lw.moe.experts_gu.codes, 2);
                    try ce.setVal(&lw.moe.experts_gu.mscales, 3);
                    try ce.setVal(&lw.moe.experts_gu.scales, 4);
                    try ce.setVal(&d_u_exp, 5);
                    try ce.setVal(&d_u_off, 6);
                    try ce.setVal(&d_u_pair, 7);
                    try ce.setVal(&d_u_cnt, 8);
                    try ce.setVal(&d_mgu, 9);
                    try ce.setVal(&gu_n, 10);
                    try ce.setVal(&gu_k, 11);
                    try ce.setVal(&sh3, 12);
                    try ce.setVal(&nb_gu, 13);
                    try ce.setVal(&one_i32, 14);
                    if (use_coal_w2) {
                        try ce.launch(.{ pairs_u32, (2 * FF_EXP + 7) / 8, 1 }, .{ 256, 1, 1 });
                    } else if (use_coal_w4) {
                        try ce.launch(.{ pairs_u32, (2 * FF_EXP + 15) / 16, 1 }, .{ 256, 1, 1 });
                    } else if (use_qt) {
                        try ce.launch(.{ (2 * FF_EXP + 63) / 64, pairs_u32, 1 }, .{ 128, 1, 1 });
                    } else {
                        try ce.launch(.{ (2 * FF_EXP + 7) / 8, pairs_u32, 1 }, .{ 256, 1, 1 });
                    }
                }

                // SwiGLU + FWHT-256 quant on routed gate_up -> disjoint `d_rt_xq / d_rt_xs`
                {
                    const ff_i32: i32 = FF_EXP;
                    const zero_u64: u64 = 0;
                    try ce.bind(self.kernels.swiglu_fwht_quant);
                    try ce.setVal(&d_mgu, 0);
                    try ce.setVal(&zero_u64, 1);
                    try ce.setVal(&d_rt_xq, 2);
                    try ce.setVal(&zero_u64, 3);
                    try ce.setVal(&d_rt_xs, 4);
                    try ce.setVal(&pairs_i32, 5);
                    try ce.setVal(&ff_i32, 6);
                    try ce.launch(.{ FF_EXP / 256, pairs_u32, 1 }, .{ 32, 1, 1 });
                }

                // Grouped MoE down (`pair_shift = 0` => `xr = pair`)
                // Wave 10c: Coalesced zero-K-loop W2/W4 kernels (`-0.08 ms/rd` W2, `-0.51 ms/rd` W4, 0-ULP bit-exact!).
                {
                    const dn_n: i32 = N_EMBD;
                    const dn_k: i32 = FF_EXP;
                    const sh0: i32 = 0;
                    const nb_dn: i32 = FF_EXP / 256;
                    const one_i32: i32 = 1;
                    const dn_w = lw.moe.experts_dn.width;
                    const use_coal_w2 = false;
                    const use_coal_w4 = (t >= 1 and t <= 8 and !self.use_wmma and dn_w == .b4 and dn_k == 512);
                    const use_qt = (!use_coal_w2 and !use_coal_w4 and !self.use_wmma and (dn_w == .b3 or (t >= 2 and (dn_w == .b2 or dn_w == .b8))));
                    const dn_pipe = if (use_coal_w2)
                        self.kernels.moe_coal_w2_k512
                    else if (use_coal_w4)
                        self.kernels.moe_coal_w4_k512
                    else if (use_qt) switch (dn_w) {
                        .b2 => self.kernels.moe_imma_qt_w2,
                        .b3 => self.kernels.moe_imma_qt_w3,
                        .b8 => self.kernels.moe_imma_qt_w8,
                        else => unreachable,
                    } else self.kernels.moe_gemv_grouped[@backingInt(dn_w)];
                    try ce.bind(dn_pipe);
                    try ce.setVal(&d_rt_xq, 0);
                    try ce.setVal(&d_rt_xs, 1);
                    try ce.setVal(&lw.moe.experts_dn.codes, 2);
                    try ce.setVal(&lw.moe.experts_dn.mscales, 3);
                    try ce.setVal(&lw.moe.experts_dn.scales, 4);
                    try ce.setVal(&d_u_exp, 5);
                    try ce.setVal(&d_u_off, 6);
                    try ce.setVal(&d_u_pair, 7);
                    try ce.setVal(&d_u_cnt, 8);
                    try ce.setVal(&d_mdn, 9);
                    try ce.setVal(&dn_n, 10);
                    try ce.setVal(&dn_k, 11);
                    try ce.setVal(&sh0, 12);
                    try ce.setVal(&nb_dn, 13);
                    try ce.setVal(&one_i32, 14);
                    if (use_coal_w2) {
                        try ce.launch(.{ pairs_u32, (N_EMBD + 15) / 16, 1 }, .{ 128, 1, 1 });
                    } else if (use_coal_w4) {
                        try ce.launch(.{ pairs_u32, (N_EMBD + 63) / 64, 1 }, .{ 256, 1, 1 });
                    } else if (use_qt) {
                        try ce.launch(.{ (N_EMBD + 63) / 64, pairs_u32, 1 }, .{ 128, 1, 1 });
                    } else {
                        try ce.launch(.{ (N_EMBD + 7) / 8, pairs_u32, 1 }, .{ 256, 1, 1 });
                    }
                }

                // Lane 1: Entire shared expert (`gate+up` dual -> `swiglu` -> `shared_down`)
                const sh_start: u32 = ce.cmdCount(rg);
                try self.encodeDenseLinearDualSmallN(ce, d_xq, d_xs_bm, lw.moe.shared_gate, d_sh_g, lw.moe.shared_up, d_sh_u, t_i32);
                {
                    const sh_ff: i32 = FF_SHARED;
                    const zero_u64: u64 = 0;
                    try ce.bind(self.kernels.swiglu_fwht_quant);
                    try ce.setVal(&d_sh_g, 0);
                    try ce.setVal(&d_sh_u, 1);
                    try ce.setVal(&d_sh_xq, 2);
                    try ce.setVal(&d_sh_xs, 3);
                    try ce.setVal(&zero_u64, 4);
                    try ce.setVal(&t_i32, 5);
                    try ce.setVal(&sh_ff, 6);
                    try ce.launch(.{ FF_SHARED / 256, t_u32, 1 }, .{ 32, 1, 1 });
                }
                try self.encodeDenseLinear(ce, d_sh_xq, d_sh_xs, lw.moe.shared_down, d_sh_d, t_i32);
                const sh_end: u32 = ce.cmdCount(rg);
                try lanes.append(self.alloc, .{
                    .fork_before_cmd = moe_fork,
                    .start_cmd = sh_start,
                    .end_cmd = sh_end,
                    .join_before_cmd = sh_end,
                    .lane = 1,
                    .disable_pdl = false,
                });

                // Wave 8/9: On layers `1..39` (and layer `0` when PLE is inactive), fuse `moe_combine` directly
                // into the next layer's (or `final_mixer`'s) `moe_combine_hc_write_norm_fwht_inj_bf16`!
                // Note: `moe_combine_hc_write_norm_fwht_inj_bf16` updates `d_R` in-place cleanly for MTP!
                const next_has_ple = (li + 1 < N_LAYERS and self.layers[li + 1].has_ple and self.ple_table.active);
                const can_fuse_combine = (!self.use_wmma and !next_has_ple);
                if (can_fuse_combine) {
                    deferred_moe_combine = true;
                    deferred_write = false;
                } else {
                    try ce.bind(self.kernels.moe_combine);
                    try ce.setVal(&d_mdn, 0);
                    try ce.setVal(&d_ewts, 1);
                    try ce.setVal(&d_sh_d, 2);
                    try ce.setVal(&d_sg, 3);
                    try ce.setVal(&d_br, 4);
                    try ce.setVal(&t_i32, 5);
                    try ce.setVal(&h_i32, 6);
                    try ce.setVal(&kt_i32, 7);
                    try ce.launch(.{ @intCast(@divTrunc(t_i32 * h_i32 + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
                    deferred_write = true;
                    deferred_moe_combine = false;
                }
            }
        }

        // Flush Layer-39 `hc_write` into `d_R` only when not fused directly into `final_mixer`.
        if (deferred_write) {
            try ce.bind(self.kernels.hc_write);
            try ce.setVal(&d_R, 0);
            try ce.setVal(&d_br, 1);
            try ce.setVal(&d_inj, 2);
            try ce.setVal(&t_i32, 3);
            try ce.setVal(&h_i32, 4);
            try ce.setVal(&hc_i32, 5);
            try ce.launch(.{ @intCast(@divTrunc(t_i32 * @as(i32, HC_DIM) + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
        }

        if (df2_commit_span) |*sp| {
            sp.join_before_cmd = ce.cmdCount(rg);
            try lanes.append(self.alloc, sp.*);
        }

        // Final HC mixer (fuses Layer-39 `moe_combine + hc_write` when `deferred_moe_combine`!) + LM head + GPU greedy argmax
        try self.encodeHcReadExComb(ce, self.final_mixer, t_i32, false, deferred_moe_combine, false, false, false, true, false);
        const d_logits = self.sptr(self.o.logits);
        const out_tok_p = self.vhptr(self.vhio_out_tok);
        if (use_1b_head and self.lm_head_1b_bits != 0) {
            try self.encodeLmHead1bVerify(ce, d_xq, d_xs_bm, d_logits, t, out_tok_p);
        } else {
            try self.encodeDenseLinear(ce, d_xq, d_xs_bm, self.lm_head, d_logits, t_i32);
            const n_vocab_i32: i32 = N_VOCAB;
            try ce.bind(dec.sampler_greedy_cluster);
            try ce.setVal(&d_logits, 0);
            try ce.setVal(&n_vocab_i32, 1);
            try ce.setVal(&out_tok_p, 2);
            try ce.launch(.{ 8, t_u32, 1 }, .{ 1024, 1, 1 });
        }
    }

    fn encodeCommit(
        self: *const CudaHintExecutor,
        ce: HintEnc,
    ) !void {
        const sk = &(self.sm120_attn orelse return error.UnsupportedBackend);
        const dec = &(sk.dec orelse return error.UnsupportedBackend);
        const st = &(self.slots[0] orelse return error.InvalidSlot);

        const cd = self.sptr(self.o.v_commit_data);
        const ctl = self.sptr(self.o.v_commit_ctl);
        const epoch_p = cd + (2 + MAX_VERIFY_T + N_GDN_LAYERS) * 4;
        const begun_p = epoch_p + 4;

        // 0. Stage commit_data (256 B) from pinned host -> VRAM
        {
            const stage: cuda_exec.MtpStageArgs = .{
                .ns = 0,
                .fdst = cd,
                .fsrc = self.vhptr(self.vhio_commit),
                .n4 = 256 / 16,
            };
            try ce.bind(dec.mtp_stage);
            try ce.setVal(&stage, 0);
            try ce.launch(.{ 1, 1, 1 }, .{ 256, 1, 1 });
        }

        // 1. Initialize GDN commit epoch counters
        try ce.bind(dec.gdn_commit_begin);
        try ce.setVal(&ctl, 0);
        try ce.setVal(&epoch_p, 1);
        try ce.setVal(&begun_p, 2);
        try ce.launch(.{ 1, 1, 1 }, .{ 1, 1, 1 });

        // 2. Commit all 10 QSA indexers (restore tail from snapshot + append n_keep rows)
        var qa: cuda_exec.QsaCommitLayers = .{
            .pos = cd + 2 * 4,
            .rope_pos = self.sptr(self.o.v_pos_k),
            .rope_stride = QSA_NKV,
            .epsilon = RMS_EPS,
            .n_layers = N_QSA_LAYERS,
            .n_tok = MAX_VERIFY_T,
        };
        for (0..N_LAYERS) |li| {
            const lw = &self.layers[li];
            if (!lw.is_qsa) continue;
            const qi = lw.qsa_idx;
            const q_st = &st.qsa[qi];
            qa.layer[qi] = .{
                .raw = self.sptr(self.o.v_idx_raw_L + qi * MAX_VERIFY_T * QSA_ID * @sizeOf(f32)),
                .tail_snap = self.sptr(self.o.v_idx_tail_snap_L + qi * 31 * QSA_ID * @sizeOf(f32)),
                .gamma = lw.qsa.idx_k_norm_f32,
                .tail = q_st.idx_tail,
                .dead = q_st.idx_dead,
                .pooled = q_st.idx_pool,
                .block_pos = q_st.idx_bpos,
                .max_cells = @intCast(self.max_ctx),
                .pooled_stride = QSA_ID,
            };
        }
        const theta_scale: f32 = self.rope_theta_scale;
        const freq_scale: f32 = 1.0;
        const zero_f32: f32 = 0.0;
        const mscale: f32 = 1.0;
        const null_u64: u64 = 0;
        const rt: cuda_exec.RopeTab = .{};
        try ce.bind(dec.qsa_commit_layers);
        try ce.setVal(&qa, 0);
        try ce.setVal(&theta_scale, 1);
        try ce.setVal(&freq_scale, 2);
        try ce.setVal(&zero_f32, 3);
        try ce.setVal(&zero_f32, 4);
        try ce.setVal(&zero_f32, 5);
        try ce.setVal(&mscale, 6);
        try ce.setVal(&null_u64, 7);
        try ce.setVal(&rt, 8);
        try ce.launch(.{ N_QSA_LAYERS, 1, 1 }, .{ 256, 1, 1 });

        // 3. Restore PLE conv history to snapshot `n_keep - 1`
        const ple_hist_addr = st.ple_conv_hist;
        const ple_snap_addr = self.sptr(self.o.v_ple_hist_snap);
        const ple_stride: i64 = PLE_HIST_LEN * HC_DIM;
        const idx_p = cd + 4;
        try ce.bind(self.kernels.copy_indexed_f32);
        try ce.setVal(&ple_hist_addr, 0);
        try ce.setVal(&ple_snap_addr, 1);
        try ce.setVal(&ple_stride, 2);
        try ce.setVal(&idx_p, 3);
        try ce.setVal(&ple_stride, 4);
        try ce.launch(.{ 64, 1, 1 }, .{ 256, 1, 1 });

        // 4. Commit all 30 GDN layers' recurrent state + conv history for `n_keep` rows
        const ga: cuda_exec.GdnCommitLayers = .{
            .state = st.gdn[0].state,
            .h = self.sptr(self.o.v_gdn_h_L),
            .qkv = self.sptr(self.o.v_gdn_qkv_L),
            .gate = self.sptr(self.o.v_gdn_gate_L),
            .beta = self.sptr(self.o.v_gdn_beta_L),
            .state_stride = GDN_STATE_FLOATS,
            .h_stride = MAX_VERIFY_T * GDN_C,
            .gb_stride = MAX_VERIFY_T * GDN_HV,
            .C = GDN_C,
            .h_k = GDN_HK,
            .h_v = GDN_HV,
            .n_layers = N_GDN_LAYERS,
            .n_keep = cd,
            .conv_only = 0,
            .in_place = cd + (2 + MAX_VERIFY_T) * 4,
        };
        const conv_blocks: i32 = (GDN_C + 127) / 128;
        try ce.bind(dec.gdn_commit_layers);
        try ce.setVal(&ga, 0);
        try ce.setVal(&conv_blocks, 1);
        try ce.setVal(&ctl, 2);
        try ce.launch(.{ @min(self.sm_count, 128), 1, 1 }, .{ 32, 4, 1 });
    }

    fn preuploadGraph(s: qs.Stream, hc: *qs.HoldContext, g: *const qs.ReplayGraph) !void {
        var cmd = try qs.CommandBuffer.beginWithHoldContext(s, false, hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try g.replay(&enc, &.{});
        enc.end();
    }

    pub fn preuploadStreamGraph(self: *CudaHintExecutor, g: *const qs.ReplayGraph) !void {
        try preuploadGraph(self.stream, self.hc, g);
    }

    pub fn commitAsyncChecked(self: *CudaHintExecutor, cmd: *qs.CommandBuffer) !void {
        _ = self;
        try cmd.commitAsync();
    }

    pub fn invalidateVerifyGraphs(self: *CudaHintExecutor) void {
        if (self.verify_runner) |*vr| {
            vr.syncIfBusy() catch {};
            for (&self.verify_plain) |*vp| {
                vr.destroyExec(vp.*);
                vp.* = null;
            }
            for (&self.verify_plain_full) |*vp| {
                vr.destroyExec(vp.*);
                vp.* = null;
            }
        }
        for (&self.verify_graphs) |*vg| {
            if (vg.*) |*g| g.deinit();
            vg.* = null;
        }
        for (&self.verify_graphs_full) |*vg| {
            if (vg.*) |*g| g.deinit();
            vg.* = null;
        }
        self.last_verify_committed_df2 = false;
    }

    pub fn warmVerifyWindows(self: *CudaHintExecutor) !void {
        if (!self.hasDecodeVerify() or self.slots[0] == null) return;
        for (1..MAX_VERIFY_T + 1) |t| try self.ensureVerifyGraph(t);
        try self.ensureCommitGraph();
        // Prime `verify_plain[0]` + `commit_plain` once at init and reset slot 0 so fresh servers
        // eliminate the ~0.23 ms/round cold first-launch overhead across verify and MTP graphs.
        var warm_out: [1]u32 = .{0};
        self.verifyWindowEx(&.{0}, 0, &warm_out, null, null) catch {};
        self.commitWindow(&.{0}, 0, 1) catch {};
        self.resetSlot(0) catch {};
    }

    fn ensureVerifyGraph(self: *CudaHintExecutor, t: usize) !void {
        if (t < 1 or t > MAX_VERIFY_T) return error.InvalidShape;
        const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len, self.o.total_bytes);
        if (self.ensureVerifyRunner()) |vr| {
            if (self.verify_plain[t - 1] != null) return;
            var rec = cond_graph.Recorder.init(self.alloc);
            defer rec.deinit();
            var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
            defer lanes.deinit(self.alloc);
            var dummy_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
            const ce = HintEnc.initRecorder(&dummy_enc, validated, &rec);
            try self.encodeVerifyWindow(ce, t, null, &lanes, self.use_lmhead_1b);
            self.verify_plain[t - 1] = try vr.capturePlainGraph(&rec, lanes.items);
            return;
        }
        if (self.verify_graphs[t - 1] != null) return;
        var g = qs.ReplayGraph.init(self.alloc);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.alloc);
        var rec_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = HintEnc.init(&rec_enc, validated);
        try self.encodeVerifyWindow(ce, t, &g, &lanes, self.use_lmhead_1b);
        try g.bakeReplayBatch();
        const set_lanes = lanes.items.len > 0;
        if (set_lanes) {
            try cuda.setNextReplayGraphLanes(self.stream, lanes.items);
        }
        errdefer if (set_lanes) cuda.setNextReplayGraphLanes(self.stream, &.{}) catch {};
        try preuploadGraph(self.stream, self.hc, &g);
        self.verify_graphs[t - 1] = g;
    }

    fn ensureVerifyGraphFull(self: *CudaHintExecutor, t: usize) !void {
        if (t < 1 or t > MAX_VERIFY_T) return error.InvalidShape;
        if (!self.use_lmhead_1b) return self.ensureVerifyGraph(t);
        const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len, self.o.total_bytes);
        if (self.ensureVerifyRunner()) |vr| {
            if (self.verify_plain_full[t - 1] != null) return;
            var rec = cond_graph.Recorder.init(self.alloc);
            defer rec.deinit();
            var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
            defer lanes.deinit(self.alloc);
            var dummy_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
            const ce = HintEnc.initRecorder(&dummy_enc, validated, &rec);
            try self.encodeVerifyWindow(ce, t, null, &lanes, false);
            self.verify_plain_full[t - 1] = try vr.capturePlainGraph(&rec, lanes.items);
            return;
        }
        if (self.verify_graphs_full[t - 1] != null) return;
        var g = qs.ReplayGraph.init(self.alloc);
        errdefer g.deinit();
        var lanes: std.ArrayListUnmanaged(cuda.GraphLaneSpan) = .empty;
        defer lanes.deinit(self.alloc);
        var rec_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = HintEnc.init(&rec_enc, validated);
        try self.encodeVerifyWindow(ce, t, &g, &lanes, false);
        try g.bakeReplayBatch();
        const set_lanes = lanes.items.len > 0;
        if (set_lanes) {
            try cuda.setNextReplayGraphLanes(self.stream, lanes.items);
        }
        errdefer if (set_lanes) cuda.setNextReplayGraphLanes(self.stream, &.{}) catch {};
        try preuploadGraph(self.stream, self.hc, &g);
        self.verify_graphs_full[t - 1] = g;
    }

    fn ensureCommitGraph(self: *CudaHintExecutor) !void {
        const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len, self.o.total_bytes);
        if (self.ensureVerifyRunner()) |vr| {
            if (self.commit_plain != null) return;
            var rec = cond_graph.Recorder.init(self.alloc);
            defer rec.deinit();
            var dummy_enc: qs.Encoder = .{ .vt = self.commit_stream.vt, .raw = null };
            const ce = HintEnc.initRecorder(&dummy_enc, validated, &rec);
            try self.encodeCommit(ce);
            self.commit_plain = try vr.capturePlainGraph(&rec, &.{});
            return;
        }
        if (self.commit_graph != null) return;
        var g = qs.ReplayGraph.init(self.alloc);
        errdefer g.deinit();
        var rec_enc: qs.Encoder = .{ .vt = self.commit_stream.vt, .raw = null };
        try rec_enc.attachRecorder(&g);
        const ce = HintEnc.init(&rec_enc, validated);
        try self.encodeCommit(ce);
        try g.bakeReplayBatch();
        try preuploadGraph(self.commit_stream, self.commit_hc, &g);
        self.commit_graph = g;
    }

    /// Begins incremental host PLE prefetch into `verify_hio_buf` during `HintMtpDrafter.draft()`,
    /// hiding 100% of host PLE gather behind GPU MTP execution (0-ULP bit-exact).
    pub fn beginPlePrefetch(self: *CudaHintExecutor, root_tok: u32) void {
        self.pre_ple_count = 0;
        if (!self.ple_table.active) return;
        const st = &(self.slots[0] orelse return);
        self.pre_ple_start_prev = st.ple_prev_toks;
        self.pre_ple_cur_prev = st.ple_prev_toks;
        self.prefetchPleRow(root_tok);
    }

    pub fn prefetchPleRow(self: *CudaHintExecutor, tok: u32) void {
        if (!self.ple_table.active or self.pre_ple_count >= MAX_VERIFY_T) return;
        const ctx_len = self.cfg.ple.ngram_size - 1;
        const hio_u16 = self.verify_hio_buf.sliceAs(u16, self.vhio_total / 2) orelse return;
        const off_ple = (self.o.v_ple_row - self.o.v_stage_base) / 2;
        const row = self.pre_ple_count;
        const t_arr = [_]u32{tok};
        self.ple_table.gatherRowsBf16(
            self.pre_ple_cur_prev[0..ctx_len],
            &t_arr,
            hio_u16[off_ple + row * N_EMBD ..][0..N_EMBD],
        ) catch {
            self.pre_ple_count = 0;
            return;
        };
        var next_prev: [8]u32 = self.pre_ple_cur_prev;
        ple_hash.advancePrevCtx(self.pre_ple_cur_prev[0..ctx_len], &t_arr, next_prev[0..ctx_len]);
        self.pre_ple_cur_prev = next_prev;
        self.pre_ple_toks[row] = tok;
        self.pre_ple_count = row + 1;
    }

    /// Runs a captured `T`-row (`1 <= T <= 8`) CUDA Graph speculative verification round on slot 0.
    /// Strictly read-only on GDN/QSA-indexer/PLE states when `T > 1`; caller follows with `commitWindow`.
    /// When `T == 1`, updates all states in place (`commitWindow(1)` is a fast cursor advance).
    pub fn verifyWindowEx(
        self: *CudaHintExecutor,
        tokens: []const u32,
        pos0: u32,
        out_tokens: []u32,
        sampler_opt: ?cuda_exec.SamplerParams,
        out_logits_opt: ?[]f32,
    ) !void {
        const t = tokens.len;
        if (t < 1 or t > MAX_VERIFY_T or out_tokens.len < t) return error.InvalidShape;
        if (@as(usize, pos0) + t > self.max_ctx) return error.InvalidShape;
        const sk = &(self.sm120_attn orelse return error.UnsupportedBackend);
        const dec = &(sk.dec orelse return error.UnsupportedBackend);
        const st = &(self.slots[0] orelse return error.InvalidSlot);

        self.last_verify_committed_df2 = false;
        try self.ensureVerifyGraph(t);

        var sp: cuda_exec.SamplerParams = .{};
        var samp_k: i32 = 1;
        var use_gpu_sampler = false;
        var use_host_sampler = false;
        if (out_logits_opt == null) {
            if (sampler_opt) |in_sp| {
                const k = cuda_exec.sampledK(in_sp.top_k);
                if (!in_sp.greedy and in_sp.temperature > 0.0 and k > 1 and in_sp.min_p < 1.0) {
                    sp = in_sp;
                    sp.counter = @intCast(pos0);
                    if (k <= 64) {
                        samp_k = k;
                        use_gpu_sampler = true;
                    } else {
                        use_host_sampler = true;
                    }
                }
            }
        }

        // Pack pinned host verify header (`tok`, `steps`, `pos_q`, `pos_k`, `pos_i`, `ple_row`, `seg_row`)
        const hio_u8 = self.verify_hio_buf.sliceAs(u8, self.vhio_total).?;
        const hio_i32 = self.verify_hio_buf.sliceAs(i32, self.vhio_total / 4).?;
        const hio_u16 = self.verify_hio_buf.sliceAs(u16, self.vhio_total / 2).?;
        const base_off = self.o.v_stage_base;
        const off_tok = (self.o.v_tok - base_off) / 4;
        const off_steps = (self.o.v_steps - base_off) / 4;
        const off_pq = (self.o.v_pos_q - base_off) / 4;
        const off_pk = (self.o.v_pos_k - base_off) / 4;
        const off_pi = (self.o.v_pos_i - base_off) / 4;
        const off_ple = (self.o.v_ple_row - base_off) / 2;
        const seg_dst: [*]cuda_exec.SegRow = @ptrCast(@alignCast(&hio_u8[self.o.v_seg_row - base_off]));

        for (0..t) |row| {
            const tok_i32: i32 = @intCast(tokens[row]);
            const pos: i32 = @intCast(pos0 + @as(u32, @intCast(row)));
            const n_kv = pos + 1;
            const n_bid = @divTrunc(n_kv, @as(i32, QSA_IDX_BLOCK));
            const width: i32 = @min(n_kv, @as(i32, QSA_CAP));
            hio_i32[off_tok + row] = tok_i32;
            const sb = off_steps + row * QSA_STEP_COUNT;
            hio_i32[sb + 0] = pos;
            hio_i32[sb + 1] = n_kv;
            hio_i32[sb + 2] = n_bid;
            hio_i32[sb + 3] = width;
            @memset(hio_i32[off_pq + row * QSA_NH ..][0..QSA_NH], pos);
            @memset(hio_i32[off_pk + row * QSA_NKV ..][0..QSA_NKV], pos);
            @memset(hio_i32[off_pi + row * QSA_IQ ..][0..QSA_IQ], pos);
            seg_dst[row] = .{
                .gdn = st.gdn[0].state,
                .row0 = 0,
                .j = @intCast(row),
                .n = @intCast(t),
                .n_keep = @intCast(t),
                .slot = 0,
                .pos = pos,
                .tree_parent = 0,
            };
        }

        // Gather `t` BF16 PLE rows directly into pinned verify header (`0.000 ms` when pre-gathered during `draft()`!).
        if (self.ple_table.active) {
            const ctx_len = self.cfg.ple.ngram_size - 1;
            const hit = (self.pre_ple_count == t and
                std.mem.eql(u32, self.pre_ple_start_prev[0..ctx_len], st.ple_prev_toks[0..ctx_len]) and
                std.mem.eql(u32, self.pre_ple_toks[0..t], tokens));
            self.pre_ple_count = 0;
            if (!hit) {
                try self.ple_table.gatherRowsBf16(st.ple_prev_toks[0..ctx_len], tokens, hio_u16[off_ple .. off_ple + t * N_EMBD]);
            }
        }

        for (0..t) |row| {
            @atomicStore(i32, &hio_i32[self.vhio_out_tok / 4 + row], -1, .release);
            if (use_gpu_sampler) {
                @atomicStore(i32, &hio_i32[self.vhio_out_sampled / 4 + row], -1, .release);
            }
        }

        const use_1b_card = self.use_lmhead_1b and self.lm_head_1b_bits != 0 and use_gpu_sampler and
            sp.penalty_last_n <= 0 and sp.logit_bias == 0 and sp.allow_mask == 0 and
            sp.tfs_z == 0.0 and sp.typical_p == 0.0 and sp.top_a == 0.0 and
            sp.xtc_prob == 0.0 and sp.dyna_low == 0.0 and sp.dyna_high == 0.0 and sp.smooth_factor == 0.0 and
            samp_k <= 64;
        const need_full_logits = (out_logits_opt != null or use_host_sampler or (use_gpu_sampler and !use_1b_card));
        if (need_full_logits) try self.ensureVerifyGraphFull(t);

        if (self.verify_runner) |*vr| {
            // Wave 10g: Direct driver launch on Priority `-5` multi-lane CUDA Graph (`USE_NODE_PRIORITY=8`)
            // with zero `qs.CommandBuffer` host overhead and GPU-side commit ordering!
            try vr.waitCommitOnRun();
            if (use_gpu_sampler) {
                const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len, self.o.total_bytes);
                if (use_1b_card) {
                    try vr.launchAsync(self.verify_plain[t - 1]);
                    var srec = cond_graph.Recorder.init(self.alloc);
                    defer srec.deinit();
                    var dummy_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
                    const ce = HintEnc.initRecorder(&dummy_enc, validated, &srec);
                    const d_logits = self.sptr(self.o.logits);
                    const d_cand_logits = d_logits + LMHEAD_1B_CAND_LOGITS_OFF;
                    const d_cand_ids = d_logits + LMHEAD_1B_CAND_IDS_OFF;
                    const d_ccnt = d_logits + LMHEAD_1B_CCNT_OFF;
                    const k_max_i32: i32 = @intCast(LMHEAD_1B_VERIFY_KMAX);
                    const out_s = self.vhptr(self.vhio_out_sampled);
                    try ce.bind(self.kernels.lmhead_cand_sampler_topk);
                    try ce.setVal(&d_cand_logits, 0);
                    try ce.setVal(&d_cand_ids, 1);
                    try ce.setVal(&d_ccnt, 2);
                    try ce.setVal(&k_max_i32, 3);
                    try ce.setVal(&samp_k, 4);
                    try ce.setVal(&sp.temperature, 5);
                    try ce.setVal(&sp.top_p, 6);
                    try ce.setVal(&sp.min_p, 7);
                    try ce.setVal(&sp.seed, 8);
                    try ce.setVal(&sp.counter, 9);
                    try ce.setVal(&out_s, 10);
                    try ce.launch(.{ 1, @intCast(t), 1 }, .{ 256, 1, 1 });
                    try vr.launchRecorderAsync(&srec);
                } else {
                    const exec_full = if (self.use_lmhead_1b) self.verify_plain_full[t - 1] else self.verify_plain[t - 1];
                    try vr.launchAsync(exec_full);
                    var srec = cond_graph.Recorder.init(self.alloc);
                    defer srec.deinit();
                    var dummy_enc: qs.Encoder = .{ .vt = self.stream.vt, .raw = null };
                    const ce = HintEnc.initRecorder(&dummy_enc, validated, &srec);
                    if (samp_k <= 32) {
                        try self.encodeSamplerSort(ce, dec, t, sp, samp_k, self.vhptr(self.vhio_out_sampled));
                    } else {
                        try self.encodeSamplerOneBlock(ce, dec, t, sp, self.vhptr(self.vhio_out_sampled));
                    }
                    try vr.launchRecorderAsync(&srec);
                }
                try vr.recordStepDone();
                for (0..t) |row| {
                    out_tokens[row] = @intCast(try spinWaitRunner(vr, &hio_i32[self.vhio_out_sampled / 4 + row]));
                }
            } else if (out_logits_opt != null or use_host_sampler) {
                const exec_full = if (self.use_lmhead_1b) self.verify_plain_full[t - 1] else self.verify_plain[t - 1];
                try vr.launchAsync(exec_full);
                try vr.syncIfBusy();
                const bytes = t * N_VOCAB * @sizeOf(f32);
                if (out_logits_opt) |lg| {
                    try self.scratch_buf.copyToHost(self.stream, std.mem.sliceAsBytes(lg[0 .. t * N_VOCAB])[0..bytes], self.o.logits);
                    try cuda.streamSynchronize(self.stream);
                    for (0..t) |row| {
                        if (sampler_opt) |s_in| {
                            var rs = s_in;
                            rs.counter = @intCast(pos0 + @as(u32, @intCast(row)));
                            out_tokens[row] = sampleLogitsHost(lg[row * N_VOCAB ..][0..N_VOCAB], rs);
                        } else {
                            out_tokens[row] = @intCast(@max(@atomicLoad(i32, &hio_i32[self.vhio_out_tok / 4 + row], .acquire), 0));
                        }
                    }
                } else {
                    const tmp = try self.alloc.alloc(f32, t * N_VOCAB);
                    defer self.alloc.free(tmp);
                    try self.scratch_buf.copyToHost(self.stream, std.mem.sliceAsBytes(tmp)[0..bytes], self.o.logits);
                    try cuda.streamSynchronize(self.stream);
                    for (0..t) |row| {
                        var rs = sp;
                        rs.counter = @intCast(pos0 + @as(u32, @intCast(row)));
                        out_tokens[row] = sampleLogitsHost(tmp[row * N_VOCAB ..][0..N_VOCAB], rs);
                    }
                }
            } else {
                try vr.launchAsync(self.verify_plain[t - 1]);
                try vr.recordStepDone();
                for (0..t) |row| {
                    out_tokens[row] = @intCast(try spinWaitRunner(vr, &hio_i32[self.vhio_out_tok / 4 + row]));
                }
            }
        } else {
            // Order `self.stream` after any pending async commit on `commit_stream` on the GPU
            // (zero CPU synchronization stall before `cuGraphLaunch`!).
            if (self.commit_cmd != null) {
                try self.commit_done_ev.waitOnStream(self.stream);
            }

            if (use_gpu_sampler) {
                const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len, self.o.total_bytes);
                var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
                defer cmd.release();
                var enc = try cmd.beginCompute();
                if (use_1b_card) {
                    try self.verify_graphs[t - 1].?.replay(&enc, &.{});
                    const ce = HintEnc.init(&enc, validated);
                    const d_logits = self.sptr(self.o.logits);
                    const d_cand_logits = d_logits + LMHEAD_1B_CAND_LOGITS_OFF;
                    const d_cand_ids = d_logits + LMHEAD_1B_CAND_IDS_OFF;
                    const d_ccnt = d_logits + LMHEAD_1B_CCNT_OFF;
                    const k_max_i32: i32 = @intCast(LMHEAD_1B_VERIFY_KMAX);
                    const out_s = self.vhptr(self.vhio_out_sampled);
                    try ce.bind(self.kernels.lmhead_cand_sampler_topk);
                    try ce.setVal(&d_cand_logits, 0);
                    try ce.setVal(&d_cand_ids, 1);
                    try ce.setVal(&d_ccnt, 2);
                    try ce.setVal(&k_max_i32, 3);
                    try ce.setVal(&samp_k, 4);
                    try ce.setVal(&sp.temperature, 5);
                    try ce.setVal(&sp.top_p, 6);
                    try ce.setVal(&sp.min_p, 7);
                    try ce.setVal(&sp.seed, 8);
                    try ce.setVal(&sp.counter, 9);
                    try ce.setVal(&out_s, 10);
                    try ce.launch(.{ 1, @intCast(t), 1 }, .{ 256, 1, 1 });
                } else {
                    const g_full = if (self.use_lmhead_1b) &self.verify_graphs_full[t - 1].? else &self.verify_graphs[t - 1].?;
                    try g_full.replay(&enc, &.{});
                    const ce = HintEnc.init(&enc, validated);
                    if (samp_k <= 32) {
                        try self.encodeSamplerSort(ce, dec, t, sp, samp_k, self.vhptr(self.vhio_out_sampled));
                    } else {
                        try self.encodeSamplerOneBlock(ce, dec, t, sp, self.vhptr(self.vhio_out_sampled));
                    }
                }
                enc.end();
                try cmd.commitAsync();
                try self.step_done_ev.record(self.stream);
                for (0..t) |row| {
                    out_tokens[row] = @intCast(try self.spinWaitResult(&hio_i32[self.vhio_out_sampled / 4 + row]));
                }
            } else if (out_logits_opt != null or use_host_sampler) {
                var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
                defer cmd.release();
                var enc = try cmd.beginCompute();
                const g_full = if (self.use_lmhead_1b) &self.verify_graphs_full[t - 1].? else &self.verify_graphs[t - 1].?;
                try g_full.replay(&enc, &.{});
                enc.end();
                _ = try cmd.commitAndWait();
                const bytes = t * N_VOCAB * @sizeOf(f32);
                if (out_logits_opt) |lg| {
                    try self.scratch_buf.copyToHost(self.stream, std.mem.sliceAsBytes(lg[0 .. t * N_VOCAB])[0..bytes], self.o.logits);
                    try cuda.streamSynchronize(self.stream);
                    for (0..t) |row| {
                        if (sampler_opt) |s_in| {
                            var rs = s_in;
                            rs.counter = @intCast(pos0 + @as(u32, @intCast(row)));
                            out_tokens[row] = sampleLogitsHost(lg[row * N_VOCAB ..][0..N_VOCAB], rs);
                        } else {
                            out_tokens[row] = @intCast(@max(@atomicLoad(i32, &hio_i32[self.vhio_out_tok / 4 + row], .acquire), 0));
                        }
                    }
                } else {
                    const tmp = try self.alloc.alloc(f32, t * N_VOCAB);
                    defer self.alloc.free(tmp);
                    try self.scratch_buf.copyToHost(self.stream, std.mem.sliceAsBytes(tmp)[0..bytes], self.o.logits);
                    try cuda.streamSynchronize(self.stream);
                    for (0..t) |row| {
                        var rs = sp;
                        rs.counter = @intCast(pos0 + @as(u32, @intCast(row)));
                        out_tokens[row] = sampleLogitsHost(tmp[row * N_VOCAB ..][0..N_VOCAB], rs);
                    }
                }
            } else {
                var cmd = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
                defer cmd.release();
                var enc = try cmd.beginCompute();
                try self.verify_graphs[t - 1].?.replay(&enc, &.{});
                enc.end();
                try cmd.commitAsync();
                try self.step_done_ev.record(self.stream);
                for (0..t) |row| {
                    out_tokens[row] = @intCast(try self.spinWaitResult(&hio_i32[self.vhio_out_tok / 4 + row]));
                }
            }
        }

        self.last_verify_committed_df2 = (self.df2_drafter != null);
        self.last_verify_pos0 = @intCast(pos0);
        self.last_verify_t = t;
        self.last_r_is_bf16 = false;
        self.last_r_rows = t;
    }

    /// Commits the first `n_keep` rows (`1 <= n_keep <= last_verify_t`) of the most recent verify
    /// window asynchronously on `self.commit_stream` (overlaps 100% with MTP drafting on `self.stream`!).
    pub fn commitWindow(self: *CudaHintExecutor, tokens: []const u32, pos0: u32, n_keep: usize) !void {
        if (n_keep < 1 or n_keep > self.last_verify_t or tokens.len < n_keep) return error.InvalidShape;
        var st = &(self.slots[0] orelse return error.InvalidSlot);
        const ctx_len = self.cfg.ple.ngram_size - 1;
        var next_prev: [8]u32 = st.ple_prev_toks;
        ple_hash.advancePrevCtx(st.ple_prev_toks[0..ctx_len], tokens[0..n_keep], next_prev[0..ctx_len]);
        st.ple_prev_toks = next_prev;
        st.ple_prev_valid = true;
        st.kv_pos = pos0 + @as(u32, @intCast(n_keep));

        try self.drainCommit();
        try self.ensureCommitGraph();
        const hio_i32 = self.verify_hio_buf.sliceAs(i32, self.vhio_total / 4).?;
        const cb = self.vhio_commit / 4;
        hio_i32[cb + 0] = @intCast(n_keep);
        hio_i32[cb + 1] = @intCast(n_keep - 1);
        for (0..MAX_VERIFY_T) |row| {
            hio_i32[cb + 2 + row] = if (row < n_keep) @as(i32, @intCast(pos0)) + @as(i32, @intCast(row)) else -1;
        }
        @memset(hio_i32[cb + 2 + MAX_VERIFY_T ..][0..N_GDN_LAYERS], 0);
        self.commit_epoch +%= 1;
        if (self.commit_epoch == 0) self.commit_epoch = 1;
        hio_i32[cb + 2 + MAX_VERIFY_T + N_GDN_LAYERS] = self.commit_epoch;
        @atomicStore(i32, &hio_i32[cb + 2 + MAX_VERIFY_T + N_GDN_LAYERS + 1], 0, .seq_cst);

        if (self.verify_runner) |*vr| {
            try vr.launchCommitAsync(self.commit_plain);
            return;
        }

        var cmd = try qs.CommandBuffer.beginWithHoldContext(self.commit_stream, false, self.commit_hc);
        errdefer cmd.release();
        var enc = try cmd.beginCompute();
        try self.commit_graph.?.replay(&enc, &.{});
        enc.end();
        try cmd.commitAsync();
        try self.commit_done_ev.record(self.commit_stream);
        self.commit_cmd = cmd;
    }

    pub fn prefillTokens(
        self: *CudaHintExecutor,
        slot: u32,
        tokens: []const u32,
        is_last_chunk: bool,
        sampler_opt: ?cuda_exec.SamplerParams,
        out_logits: ?[]f32,
    ) !u32 {
        if (slot == 0) try self.drainCommit();
        var pos: usize = 0;
        var next_tok: u32 = 0;
        while (pos < tokens.len) {
            const take = @min(self.effective_chunk, tokens.len - pos);
            const chunk_pos0: usize = if (slot == 0 and self.slots[0] != null) self.slots[0].?.kv_pos else 0;
            const is_final = is_last_chunk and (pos + take == tokens.len);
            const want_greedy_gpu = is_final and out_logits == null and (sampler_opt == null or sampler_opt.?.greedy);
            const gpu_sp: ?cuda_exec.SamplerParams = if (is_final and out_logits == null and !want_greedy_gpu) sampler_opt else null;
            const gid = try self.encodeChunkForward(slot, tokens[pos .. pos + take], is_final, want_greedy_gpu, true, gpu_sp);
            if (slot == 0) {
                if (self.df2_drafter) |df2| {
                    const cap_n: usize = @min(take, cuda_hint_dflash2.MAX_TAP_ROWS);
                    const src_row0: usize = take - cap_n;
                    try df2.commitTaps(0, cap_n, chunk_pos0 + src_row0);
                }
            }
            if (is_final) {
                if (want_greedy_gpu or gid >= 0) {
                    next_tok = @intCast(@max(gid, 0));
                } else if (out_logits) |dst| {
                    try self.scratch_buf.copyToHost(self.stream, std.mem.sliceAsBytes(dst[0..N_VOCAB]), self.o.logits);
                    try cuda.streamSynchronize(self.stream);
                    if (sampler_opt) |sp| next_tok = sampleLogitsHost(dst[0..N_VOCAB], sp);
                } else if (sampler_opt) |sp| {
                    const tmp = try self.alloc.alloc(f32, N_VOCAB);
                    defer self.alloc.free(tmp);
                    try self.scratch_buf.copyToHost(self.stream, std.mem.sliceAsBytes(tmp), self.o.logits);
                    try cuda.streamSynchronize(self.stream);
                    next_tok = sampleLogitsHost(tmp, sp);
                }
            }
            pos += take;
        }
        return next_tok;
    }

    pub fn decodeToken(
        self: *CudaHintExecutor,
        slot: u32,
        token: u32,
        sampler_opt: ?cuda_exec.SamplerParams,
        out_logits: ?[]f32,
    ) !u32 {
        if (slot == 0 and self.hasDecodeVerify()) {
            const st = &(self.slots[0] orelse return error.InvalidSlot);
            const pos0 = st.kv_pos;
            var out: [1]u32 = .{0};
            try self.verifyWindowEx(&.{token}, pos0, &out, sampler_opt, out_logits);
            try self.commitWindow(&.{token}, pos0, 1);
            return out[0];
        }
        const one = [_]u32{token};
        return self.prefillTokens(slot, &one, true, sampler_opt, out_logits);
    }

    /// Runs batched prompt prefill for `tokens` and streams EVERY token row's exact FP32 logits
    /// (`[tokens.len, N_VOCAB]`) via `row_sink.on_rows(row_sink.ctx, row_offset, n_rows, logits)`
    /// so `qsrv --prompt-logits-dump` and `kld_run.sh` work natively on HINT2-8 packs.
    pub fn prefillAllLogits(
        self: *CudaHintExecutor,
        slot: u32,
        tokens: []const u32,
        row_sink: anytype,
    ) !void {
        if (tokens.len == 0) return;
        const logits_host = try self.alloc.alloc(f32, LM_HEAD_BATCH * N_VOCAB);
        defer self.alloc.free(logits_host);
        const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len, self.o.total_bytes);
        const d_mixed = self.sptr(self.o.mixed);
        const d_xq = self.sptr(self.o.x_q);
        const d_xs_bm = self.sptr(self.o.x_s_bm);
        const d_logits = self.sptr(self.o.logits);

        var pos: usize = 0;
        while (pos < tokens.len) {
            const take = @min(self.effective_chunk, tokens.len - pos);
            // Run all 40 layers + final HC mixer on `take` tokens (leaves `d_mixed[0..take, 2048]` live).
            _ = try self.encodeChunkForward(slot, tokens[pos .. pos + take], true, false, false, null);

            var r: usize = 0;
            while (r < take) {
                const batch = @min(LM_HEAD_BATCH, take - r);
                const b_i32: i32 = @intCast(batch);
                const row_mixed = d_mixed + r * N_EMBD * @sizeOf(f32);
                var cb = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
                defer cb.release();
                var enc = try cb.beginCompute();
                const ce = HintEnc.init(&enc, validated);
                try self.encodeFwhtQuant(ce, row_mixed, d_xq, d_xs_bm, 0, b_i32, N_EMBD);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, self.lm_head, d_logits, b_i32);
                enc.end();
                _ = try cb.commitAndWait();

                const bytes = batch * N_VOCAB * @sizeOf(f32);
                try self.scratch_buf.copyToHost(self.stream, std.mem.sliceAsBytes(logits_host[0 .. batch * N_VOCAB])[0..bytes], self.o.logits);
                try cuda.streamSynchronize(self.stream);
                try row_sink.on_rows(row_sink.ctx, pos + r, batch, logits_host[0 .. batch * N_VOCAB]);
                r += batch;
            }
            pos += take;
        }
    }

    pub fn readLastGreedyVal(self: *CudaHintExecutor) !f32 {
        var val: f32 = 0.0;
        try self.scratch_buf.copyToHost(self.stream, std.mem.sliceAsBytes((&val)[0..1]), self.o.out_val);
        try cuda.streamSynchronize(self.stream);
        return val;
    }

    pub fn slotPos(self: *const CudaHintExecutor, slot: u32) ?u32 {
        if (slot >= self.max_slots) return null;
        return if (self.slots[slot]) |s| s.kv_pos else null;
    }
};

test "cuda_hint_executor (#358 B7/B9/N3): malformed shapes refused, non-circular step contract, and full-vocab top_k=0 sampling" {
    const testing = std.testing;
    // Dense width validation: valid vs bad ndim / bad N / non-multiple K / unknown block bytes.
    try testing.expectEqual(DenseWidth.b8, try checkedDenseWidth(2, &.{ 2048, 2048 }, 2048, 2048));
    try testing.expectEqual(DenseWidth.b4, try checkedDenseWidth(2, &.{ 2048, 1024 }, 2048, 2048));
    try testing.expectError(error.InvalidShape, checkedDenseWidth(3, &.{ 2048, 2048 }, 2048, 2048));
    try testing.expectError(error.InvalidShape, checkedDenseWidth(2, &.{ 1024, 2048 }, 2048, 2048));
    try testing.expectError(error.InvalidShape, checkedDenseWidth(2, &.{ 2048, 1025 }, 2048, 2048));
    try testing.expectError(error.UnsupportedHintWidth, checkedDenseWidth(2, &.{ 2048, 512 }, 2048, 2048));

    // Expert width validation: valid vs bad ndim / wrong N_EXPERT / non-multiple width.
    try testing.expectEqual(MoeWidth.b4, try checkedExpertWidth(3, &.{ 256, 1024, 1024 }, 1024, 2048));
    try testing.expectEqual(MoeWidth.b2, try checkedExpertWidth(3, &.{ 256, 2048, 128 }, 2048, 512));
    try testing.expectError(error.InvalidShape, checkedExpertWidth(2, &.{ 256, 1024, 1024 }, 1024, 2048));
    try testing.expectError(error.InvalidShape, checkedExpertWidth(3, &.{ 128, 1024, 1024 }, 1024, 2048));
    try testing.expectError(error.InvalidShape, checkedExpertWidth(3, &.{ 256, 1024, 1025 }, 1024, 2048));

    // Non-circular step contract rejects undersized buffer.
    var dummy: u8 = 0;
    const req = ScratchLayout.compute(PREFILL_CHUNK, 256).total_bytes;
    _ = try validateHintStepContract(@ptrCast(&dummy), req, req);
    try testing.expectError(qs.Error.InvalidShape, validateHintStepContract(@ptrCast(&dummy), req - 1, req));

    // Full-vocab `top_k == 0` sampling can select index > 128 (never silently capped at 128).
    var logits: [200]f32 = @splat(-50.0);
    logits[180] = 10.0;
    const sp_full: cuda_exec.SamplerParams = .{
        .greedy = false,
        .temperature = 1.0,
        .top_p = 1.0,
        .min_p = 0.0,
        .top_k = 0,
        .seed = 42,
        .counter = 0,
    };
    try testing.expectEqual(@as(u32, 180), sampleLogitsHost(&logits, sp_full));

    // #517 B4: target verify 1-bit head defaults OFF (lossless full head); draft head defaults ON.
    try testing.expectEqual(false, CudaHintExecutor.DEFAULT_USE_TARGET_LMHEAD_1B);
    try testing.expectEqual(true, CudaHintExecutor.DEFAULT_USE_DRAFT_LMHEAD_1B);
}
