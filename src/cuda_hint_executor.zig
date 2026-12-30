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
const pack_fs = @import("shared/pack_fs.zig");
const cuda_exec = @import("cuda_executor.zig");
const cuda_vram_stream = @import("cuda_vram_stream.zig");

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
pub const PREFILL_CHUNK: usize = 256;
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
pub const QSA_TOPK_BLOCKS: usize = 512; // 2048 tokens

// PLE constants
pub const PLE_N_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 128;
pub const PLE_ROW_BYTES: usize = 76; // L4G16M8-B128F-V2
pub const PLE_HIST_LEN: usize = 9; // kernel=4, dilation=3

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
};

const DenseWeight = struct {
    width: DenseWidth,
    n_out: i32,
    k_in: i32,
    codes: u64,
    mscales: u64, // 0 for b8
    scales: u64,
};

const MoeWeight = struct {
    width: MoeWidth,
    n_out: i32,
    k_in: i32,
    codes: u64, // device addr when resident; 0 when streamed
    mscales: u64,
    scales: u64,
};

const HcBlock = struct {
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
    a_log_f32: u64, // [32] f32 (converted from bf16 at load)
    dt_bias: u64, // [32] bf16
    norm_w: u64, // [128] bf16 (delta_one = false)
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

const HostPleTable = struct {
    alloc: Allocator,
    files: []pack_fs.Shard = &.{},
    shards: []PleShardDesc = &.{},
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

    fn decodeRowF32(raw: *const [PLE_ROW_BYTES]u8, out: *[PLE_HEAD_DIM]f32) void {
        const row_scale: f32 = @bitCast(std.mem.readInt(u32, raw[72..76], .little));
        for (0..8) |g| {
            const sel = raw[64 + g];
            const base = g * 16;
            for (0..8) |bi| {
                const byte = raw[g * 8 + bi];
                out[base + bi * 2 + 0] = decodeLevel(sel, byte & 0x0F) * row_scale;
                out[base + bi * 2 + 1] = decodeLevel(sel, byte >> 4) * row_scale;
            }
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

    fn deinit(self: *HostPleTable) void {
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

    fn gatherRowsF32(
        self: *const HostPleTable,
        prev_ctx: []const u32,
        tokens: []const u32,
        out_f32: []f32, // [tokens.len, 2048]
    ) !void {
        if (!self.active) {
            @memset(out_f32, 0.0);
            return;
        }
        const n_heads = self.hash.n_heads;
        const nsz = self.hash.ngram_size;
        var win: [ple_hash.MAX_NGRAM_SIZE]u32 = undefined;
        var rids: [ple_hash.MAX_HEADS]i64 = undefined;
        var raw_row: [PLE_ROW_BYTES]u8 = undefined;

        for (0..tokens.len) |ti| {
            ple_hash.buildLinearWindow(prev_ctx[0 .. nsz - 1], tokens, ti, win[0..nsz]);
            self.hash.rowIdsFromWindow(win[0..nsz], rids[0..n_heads]);
            for (0..n_heads) |h| {
                const rid = rids[h];
                const dst: *[PLE_HEAD_DIM]f32 = @ptrCast(out_f32[ti * N_EMBD + h * PLE_HEAD_DIM ..][0..PLE_HEAD_DIM]);
                if (rid < 0 or @as(u64, @intCast(rid)) >= self.total_rows) {
                    @memset(dst, 0.0);
                    continue;
                }
                const r_u64: u64 = @intCast(rid);
                // Binary search shard (uniform shards -> O(1) hint then verify)
                var si: usize = @intCast(@min(r_u64 / @max(self.shards[0].num_rows, 1), self.shards.len - 1));
                while (si > 0 and r_u64 < self.shards[si].row_start) si -= 1;
                while (si + 1 < self.shards.len and r_u64 >= self.shards[si].row_start + self.shards[si].num_rows) si += 1;
                const sd = self.shards[si];
                const local_row = r_u64 - sd.row_start;
                const off = sd.file_offset + local_row * PLE_ROW_BYTES;
                self.files[sd.file_idx].readAt(off, &raw_row) catch return error.PleDiskReadFailed;
                decodeRowF32(&raw_row, dst);
            }
        }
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
            N_EXPERT,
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

    fn stageLayerExperts(
        self: *HintExpertStreamer,
        layer: usize,
        d_expert_ids: u64,
        num_pairs: usize,
        compute_stream: qs.Stream,
    ) !u64 {
        try cuda.streamSynchronize(compute_stream);
        try cuda.copyD2HAsync(self.dma_stream, std.mem.sliceAsBytes(self.h_exp_ids[0..num_pairs]), d_expert_ids);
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
                    try cuda.copyH2DAsync(self.dma_stream, self.v_gu_codes_addr + slot * self.gu_code_stride, hl.gu_codes[e * self.gu_code_stride ..][0..self.gu_code_stride]);
                    if (self.v_gu_mscales_addr != 0) {
                        try cuda.copyH2DAsync(self.dma_stream, self.v_gu_mscales_addr + slot * self.gu_ms_stride, hl.gu_mscales[e * self.gu_ms_stride ..][0..self.gu_ms_stride]);
                    }
                    try cuda.copyH2DAsync(self.dma_stream, self.v_gu_scales_addr + slot * self.gu_sc_stride, hl.gu_scales[e * self.gu_sc_stride ..][0..self.gu_sc_stride]);

                    try cuda.copyH2DAsync(self.dma_stream, self.v_dn_codes_addr + slot * self.dn_code_stride, hl.dn_codes[e * self.dn_code_stride ..][0..self.dn_code_stride]);
                    if (self.v_dn_mscales_addr != 0) {
                        try cuda.copyH2DAsync(self.dma_stream, self.v_dn_mscales_addr + slot * self.dn_ms_stride, hl.dn_mscales[e * self.dn_ms_stride ..][0..self.dn_ms_stride]);
                    }
                    try cuda.copyH2DAsync(self.dma_stream, self.v_dn_scales_addr + slot * self.dn_sc_stride, hl.dn_scales[e * self.dn_sc_stride ..][0..self.dn_sc_stride]);
                },
            }
        }
        try cuda.copyH2DAsync(self.dma_stream, self.d_slot_ids_addr, std.mem.sliceAsBytes(self.h_slot_ids[0..num_pairs]));
        try cuda.streamSynchronize(self.dma_stream);
        self.pool.unpinAll();
        return self.d_slot_ids_addr;
    }
};

// ============================================================================
// Loaded Strict-IEEE HINT2–HINT8 CUDA Kernels
// ============================================================================

const HintKernels = struct {
    fwht_f32: qs.Pipeline,
    dense_gemv: [4]qs.Pipeline, // b4, b5, b6, b8
    dense_gemm_tc: [4]qs.Pipeline,
    dense_gemm_wmma: [4]qs.Pipeline,
    moe_gemv: [6]qs.Pipeline, // b2, b3, b4, b5, b6, b8
    moe_gemm_tc: [6]qs.Pipeline,
    moe_gemm_wmma: [6]qs.Pipeline,
    embed_broadcast: qs.Pipeline,
    hc_write_norm: qs.Pipeline,
    hc_silu_scale: qs.Pipeline,
    hc_mix: qs.Pipeline,
    hc_inject: qs.Pipeline,
    hc_write: qs.Pipeline,
    ple_gate_gv_norm: qs.Pipeline,
    ple_dilated_conv_add: qs.Pipeline,
    bf16_linear: qs.Pipeline,
    gdn_conv1d_silu: qs.Pipeline,
    gdn_qk_norm: qs.Pipeline,
    gdn_recurrence: qs.Pipeline,
    qsa_prep_q: qs.Pipeline,
    qsa_prep_kv_int8: qs.Pipeline,
    qsa_prep_idx_q: qs.Pipeline,
    qsa_pool_k: qs.Pipeline,
    qsa_update_tail: qs.Pipeline,
    qsa_block_scores: qs.Pipeline,
    qsa_topk512: qs.Pipeline,
    qsa_attn_gate_int8: qs.Pipeline,
    moe_router_topk8: qs.Pipeline,
    moe_plan_tiles: qs.Pipeline,
    swiglu_fwht_quant: qs.Pipeline,
    moe_combine: qs.Pipeline,
    argmax_stage1: qs.Pipeline,
    argmax_stage2: qs.Pipeline,

    fn loadFromBytes(dev: qs.Device, bytes: []const u8, sym: [:0]const u8) !qs.Pipeline {
        const plain: cuda.LaunchAttrs = .{};
        return cuda_exec.Kernels.loadFromBytes(dev, bytes, sym, plain);
    }

    fn init(dev: qs.Device, gpa: Allocator, dir: []const u8) !HintKernels {
        var cache = cuda_exec.Kernels.CubinCache.init(gpa, dir);
        defer cache.deinit();

        var loaded: std.ArrayListUnmanaged(qs.Pipeline) = .empty;
        defer loaded.deinit(gpa);
        errdefer for (loaded.items) |*p| p.deinit();

        const load = struct {
            fn f(c: *cuda_exec.Kernels.CubinCache, list: *std.ArrayListUnmanaged(qs.Pipeline), d: qs.Device, a: Allocator, fname: []const u8, sym: [:0]const u8) !qs.Pipeline {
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
        const d_tc_syms = [4][:0]const u8{
            "hint_dense_gemm_tc_w4_f32",
            "hint_dense_gemm_tc_w5_f32",
            "hint_dense_gemm_tc_w6_f32",
            "hint_dense_gemm_tc_w8_f32",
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
        const m_tc_syms = [6][:0]const u8{
            "hint_moe_gemm_tc_w2_f32",
            "hint_moe_gemm_tc_w3_f32",
            "hint_moe_gemm_tc_w4_f32",
            "hint_moe_gemm_tc_w5_f32",
            "hint_moe_gemm_tc_w6_f32",
            "hint_moe_gemm_tc_w8_f32",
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
        var dtc: [4]qs.Pipeline = undefined;
        var dwm: [4]qs.Pipeline = undefined;
        for (0..4) |i| {
            dg[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_gemv_syms[i]);
            dtc[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_tc_syms[i]);
            dwm[i] = try load(&cache, &loaded, dev, gpa, "hint_dense.cubin", d_wmma_syms[i]);
        }
        var mg: [6]qs.Pipeline = undefined;
        var mtc: [6]qs.Pipeline = undefined;
        var mwm: [6]qs.Pipeline = undefined;
        for (0..6) |i| {
            mg[i] = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", m_gemv_syms[i]);
            mtc[i] = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", m_tc_syms[i]);
            mwm[i] = try load(&cache, &loaded, dev, gpa, "hint_moe.cubin", m_wmma_syms[i]);
        }

        return .{
            .fwht_f32 = try load(&cache, &loaded, dev, gpa, "hint_fwht256_quant.cubin", "hint_fwht256_quant_f32_kernel"),
            .dense_gemv = dg,
            .dense_gemm_tc = dtc,
            .dense_gemm_wmma = dwm,
            .moe_gemv = mg,
            .moe_gemm_tc = mtc,
            .moe_gemm_wmma = mwm,
            .embed_broadcast = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_embed_broadcast_f32_kernel"),
            .hc_write_norm = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_write_norm_f32_kernel"),
            .hc_silu_scale = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_silu_scale_f32_kernel"),
            .hc_mix = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_mix_f32_kernel"),
            .hc_inject = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_inject_bf16_kernel"),
            .hc_write = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_hc_write_f32_kernel"),
            .ple_gate_gv_norm = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_ple_gate_gv_norm_f32_kernel"),
            .ple_dilated_conv_add = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_ple_dilated_conv_add_f32_kernel"),
            .bf16_linear = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_bf16_linear_f32_kernel"),
            .gdn_conv1d_silu = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_gdn_conv1d_silu_f32_kernel"),
            .gdn_qk_norm = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_gdn_qk_norm_f32_kernel"),
            .gdn_recurrence = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_gdn_recurrence_norm_gate_f32_kernel"),
            .qsa_prep_q = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_prep_q_f32_kernel"),
            .qsa_prep_kv_int8 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_prep_kv_int8_kernel"),
            .qsa_prep_idx_q = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_prep_idx_q_f32_kernel"),
            .qsa_pool_k = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_pool_k_f32_kernel"),
            .qsa_update_tail = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_update_tail_f32_kernel"),
            .qsa_block_scores = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_block_scores_f32_kernel"),
            .qsa_topk512 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_topk512_kernel"),
            .qsa_attn_gate_int8 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_qsa_attn_gate_int8_kernel"),
            .moe_router_topk8 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_router_topk8_f32_kernel"),
            .moe_plan_tiles = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_plan_tiles_kernel"),
            .swiglu_fwht_quant = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_swiglu_fwht256_quant_f32_kernel"),
            .moe_combine = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_moe_combine_f32_kernel"),
            .argmax_stage1 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_argmax_stage1_f32_kernel"),
            .argmax_stage2 = try load(&cache, &loaded, dev, gpa, "hint_ops.cubin", "hint_argmax_stage2_f32_kernel"),
        };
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
    k_q: u64, // [2, max_ctx, 256] i8
    k_s: u64, // [2, max_ctx] f32
    v_q: u64, // [2, max_ctx, 256] i8
    v_s: u64, // [2, max_ctx] f32
    idx_tail: u64, // [4, 128] f32
    idx_pool: u64, // [max_blocks, 128] f32
    tail_len: u32 = 0,
    nb_cached: u32 = 0,
};

const GdnSlotLayer = struct {
    state: u64, // [32, 128, 128] f32
    conv_hist: u64, // [3, 8192] f32
};

const SlotState = struct {
    buf: qs.Buffer,
    gdn: [N_GDN_LAYERS]GdnSlotLayer = undefined,
    qsa: [N_QSA_LAYERS]QsaSlotLayer = undefined,
    ple_conv_hist: u64 = 0, // [9, 8192] f32
    ple_prev_toks: [8]u32 = @splat(0),
    ple_prev_valid: bool = false,
    kv_pos: u32 = 0,
};

// ============================================================================
// Scratch Workspace Offsets (Single Shared Buffer for Decode + Chunked Prefill)
// ============================================================================

const ScratchLayout = struct {
    emb_bf16: usize, // [M, 2048] u16
    R: usize, // [M, 8192] f32
    n_flat: usize, // [M, 8192] f32
    mixed: usize, // [M, 2048] f32
    br_out: usize, // [M, 2048] f32
    inj: usize, // [M, 4] f32
    hc_down: usize, // [M, 256] f32
    hc_up: usize, // [M, 8192] f32
    x_q: usize, // [max(M*8192, M*8*512)] i8
    x_s_bm: usize, // [max(32*M, 2*M*8)] f32
    x_s_rm: usize, // [max(M*32, M*8*2)] f32
    // Attention / GDN / PLE
    qkv: usize, // [M, 8192] f32 (also PLE key_raw, QSA q_proj)
    z_or_gv: usize, // [M, 8192] f32 (GDN z [M, 4096], PLE gv [M, 8192])
    gvn: usize, // [M, 8192] f32 (PLE gvn, also QSA q_rot+q_gate)
    gdn_a: usize, // [M, 32] f32
    gdn_b: usize, // [M, 32] f32
    gdn_y: usize, // [M, 4096] f32 (also QSA attn_out)
    qsa_k: usize, // [M, 512] f32
    qsa_v: usize, // [M, 512] f32
    qsa_idx_qk: usize, // [M, 640] f32
    qsa_idx_q_rot: usize, // [M, 512] f32
    qsa_scores: usize, // [M, max_blocks] f32
    qsa_top_blocks: usize, // [M, 512] i32
    ple_emb: usize, // [M, 2048] f32
    ple_val: usize, // [M, 2048] f32
    // MoE
    router_logits: usize, // [M, 256] f32
    sg_logit: usize, // [M] f32
    exp_ids: usize, // [M * 8] i32
    exp_wts: usize, // [M * 8] f32
    x_row_ids: usize, // [M * 8] i32
    sorted_x_rows: usize, // [M * 8] i32
    sorted_out_rows: usize, // [M * 8] i32
    tile_expert: usize, // [max_tiles] i32
    tile_start: usize, // [max_tiles] i32
    tile_count: usize, // [max_tiles] i32
    num_tiles: usize, // [1] i32
    moe_gate_up: usize, // [M * 8, 1024] f32
    moe_down: usize, // [M * 8, 2048] f32
    sh_gate: usize, // [M, 512] f32
    sh_up: usize, // [M, 512] f32
    sh_down: usize, // [M, 2048] f32
    // Logits & Argmax
    logits: usize, // [N_VOCAB] f32
    arg_vals: usize, // [256] f32
    arg_ids: usize, // [256] i32
    out_id: usize, // [1] i32
    out_val: usize, // [1] f32
    total_bytes: usize,

    fn compute(max_m: usize, max_blocks: usize) ScratchLayout {
        var cur: usize = 0;
        const take = struct {
            fn f(c: *usize, bytes: usize) usize {
                const off = c.*;
                c.* = alignUp(off + bytes, 256);
                return off;
            }
        }.f;
        const pairs = max_m * K_USED;
        const max_tiles = N_EXPERT + (pairs + 63) / 64 + 8;

        var o: ScratchLayout = undefined;
        o.emb_bf16 = take(&cur, max_m * N_EMBD * @sizeOf(u16));
        o.R = take(&cur, max_m * HC_DIM * @sizeOf(f32));
        o.n_flat = take(&cur, max_m * HC_DIM * @sizeOf(f32));
        o.mixed = take(&cur, max_m * N_EMBD * @sizeOf(f32));
        o.br_out = take(&cur, max_m * N_EMBD * @sizeOf(f32));
        o.inj = take(&cur, max_m * HC * @sizeOf(f32));
        o.hc_down = take(&cur, max_m * HC_LR * @sizeOf(f32));
        o.hc_up = take(&cur, max_m * HC_DIM * @sizeOf(f32));
        o.x_q = take(&cur, @max(max_m * HC_DIM, pairs * FF_EXP));
        o.x_s_bm = take(&cur, @max(max_m * 32, pairs * 2) * @sizeOf(f32));
        o.x_s_rm = take(&cur, @max(max_m * 32, pairs * 2) * @sizeOf(f32));
        o.qkv = take(&cur, max_m * HC_DIM * @sizeOf(f32));
        o.z_or_gv = take(&cur, max_m * HC_DIM * @sizeOf(f32));
        o.gvn = take(&cur, max_m * HC_DIM * @sizeOf(f32));
        o.gdn_a = take(&cur, max_m * GDN_HV * @sizeOf(f32));
        o.gdn_b = take(&cur, max_m * GDN_HV * @sizeOf(f32));
        o.gdn_y = take(&cur, max_m * GDN_ZV * @sizeOf(f32));
        o.qsa_k = take(&cur, max_m * QSA_NKV * QSA_HD * @sizeOf(f32));
        o.qsa_v = take(&cur, max_m * QSA_NKV * QSA_HD * @sizeOf(f32));
        o.qsa_idx_qk = take(&cur, max_m * (QSA_IQ + 1) * QSA_ID * @sizeOf(f32));
        o.qsa_idx_q_rot = take(&cur, max_m * QSA_IQ * QSA_ID * @sizeOf(f32));
        o.qsa_scores = take(&cur, max_m * @max(max_blocks, 64) * @sizeOf(f32));
        o.qsa_top_blocks = take(&cur, max_m * QSA_TOPK_BLOCKS * @sizeOf(i32));
        o.ple_emb = take(&cur, max_m * N_EMBD * @sizeOf(f32));
        o.ple_val = take(&cur, max_m * N_EMBD * @sizeOf(f32));
        o.router_logits = take(&cur, max_m * N_EXPERT * @sizeOf(f32));
        o.sg_logit = take(&cur, max_m * @sizeOf(f32));
        o.exp_ids = take(&cur, pairs * @sizeOf(i32));
        o.exp_wts = take(&cur, pairs * @sizeOf(f32));
        o.x_row_ids = take(&cur, pairs * @sizeOf(i32));
        o.sorted_x_rows = take(&cur, pairs * @sizeOf(i32));
        o.sorted_out_rows = take(&cur, pairs * @sizeOf(i32));
        o.tile_expert = take(&cur, max_tiles * @sizeOf(i32));
        o.tile_start = take(&cur, max_tiles * @sizeOf(i32));
        o.tile_count = take(&cur, max_tiles * @sizeOf(i32));
        o.num_tiles = take(&cur, @sizeOf(i32));
        o.moe_gate_up = take(&cur, pairs * (2 * FF_EXP) * @sizeOf(f32));
        o.moe_down = take(&cur, pairs * N_EMBD * @sizeOf(f32));
        o.sh_gate = take(&cur, max_m * FF_SHARED * @sizeOf(f32));
        o.sh_up = take(&cur, max_m * FF_SHARED * @sizeOf(f32));
        o.sh_down = take(&cur, max_m * N_EMBD * @sizeOf(f32));
        o.logits = take(&cur, N_VOCAB * @sizeOf(f32));
        o.arg_vals = take(&cur, 256 * @sizeOf(f32));
        o.arg_ids = take(&cur, 256 * @sizeOf(i32));
        o.out_id = take(&cur, @sizeOf(i32));
        o.out_val = take(&cur, @sizeOf(f32));
        o.total_bytes = cur;
        return o;
    }
};

// ============================================================================
// Deterministic Exact Model Card Sampler (matches Greedy + Top-K/Top-P/Temp)
// ============================================================================

fn splitmix64(x0: u64) u64 {
    var z = x0 +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

pub fn sampleLogitsHost(logits: []const f32, sp: cuda_exec.SamplerParams) u32 {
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

    const Cand = struct { v: f32, id: u32 };
    const k_cap: usize = if (sp.top_k > 0) @min(@as(usize, @intCast(sp.top_k)), 128) else 128;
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

    const inv_t: f32 = 1.0 / sp.temperature;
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
    const r_u64 = splitmix64(sp.seed ^ (sp.counter *% 0x9E3779B97F4A7C15));
    const u: f32 = @as(f32, @floatFromInt(r_u64 >> 40)) * (1.0 / 16777216.0);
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
const HintStepRoute = enum { cuda };
const HintStepScalars = struct { bytes: usize };

const HINT_STEP_KERNELS = [_][:0]const u8{
    "hint_fwht256_quant_f32_kernel",
    "hint_dense_gemv_w4_f32",
    "hint_dense_gemv_w5_f32",
    "hint_dense_gemv_w6_f32",
    "hint_dense_gemv_w8_f32",
    "hint_dense_gemm_tc_w4_f32",
    "hint_dense_gemm_tc_w5_f32",
    "hint_dense_gemm_tc_w6_f32",
    "hint_dense_gemm_tc_w8_f32",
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
    "hint_moe_gemm_wmma_w2_f32",
    "hint_moe_gemm_wmma_w3_f32",
    "hint_moe_gemm_wmma_w4_f32",
    "hint_moe_gemm_wmma_w5_f32",
    "hint_moe_gemm_wmma_w6_f32",
    "hint_moe_gemm_wmma_w8_f32",
    "hint_embed_broadcast_f32_kernel",
    "hint_hc_write_norm_f32_kernel",
    "hint_hc_silu_scale_f32_kernel",
    "hint_hc_mix_f32_kernel",
    "hint_hc_inject_bf16_kernel",
    "hint_hc_write_f32_kernel",
    "hint_ple_gate_gv_norm_f32_kernel",
    "hint_ple_dilated_conv_add_f32_kernel",
    "hint_bf16_linear_f32_kernel",
    "hint_gdn_conv1d_silu_f32_kernel",
    "hint_gdn_qk_norm_f32_kernel",
    "hint_gdn_recurrence_norm_gate_f32_kernel",
    "hint_qsa_prep_q_f32_kernel",
    "hint_qsa_prep_kv_int8_kernel",
    "hint_qsa_prep_idx_q_f32_kernel",
    "hint_qsa_pool_k_f32_kernel",
    "hint_qsa_update_tail_f32_kernel",
    "hint_qsa_block_scores_f32_kernel",
    "hint_qsa_topk512_kernel",
    "hint_qsa_attn_gate_int8_kernel",
    "hint_moe_router_topk8_f32_kernel",
    "hint_moe_plan_tiles_kernel",
    "hint_swiglu_fwht256_quant_f32_kernel",
    "hint_moe_combine_f32_kernel",
    "hint_argmax_stage1_f32_kernel",
    "hint_argmax_stage2_f32_kernel",
};

fn validateHintStepDims(
    facts: *const qs.op_contract.Facts(HintStepArg),
    s: HintStepScalars,
) qs.op_contract.Error!qs.op_contract.Need(HintStepArg, void) {
    const wf = facts.get(.work) orelse return error.InvalidShape;
    if (wf.ndim != 1 or s.bytes == 0 or s.bytes > std.math.maxInt(i32)) return error.InvalidShape;
    if (@as(u64, @intCast(wf.shape[0])) < s.bytes) return error.InvalidShape;
    return .{ .dims = {}, .elems = .init(.{ .work = s.bytes }) };
}

const HINT_STEP_CONTRACT: qs.op_contract.OpContract(HintStepArg, HintStepRoute, HintStepScalars, void) = .{
    .args = .init(.{
        .work = .{
            .role = .buffer_rw,
            .required = true,
            .rank = qs.op_contract.Rank.exact(1),
            .dtypes = qs.op_contract.DTypeSet.only(.uint8),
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

fn validateHintStepContract(buf_raw: *anyopaque, bytes: usize) qs.Error!qs.op_contract.Validated(HintStepRoute, void) {
    if (bytes == 0 or bytes > std.math.maxInt(i32)) return qs.Error.InvalidShape;
    const facts: qs.op_contract.Facts(HintStepArg) = .init(.{
        .work = .{
            .dtype = .uint8,
            .ndim = 1,
            .shape = .{ @intCast(bytes), 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .buffer_id = @intFromPtr(buf_raw),
            .byte_offset = 0,
        },
    });
    return qs.op_contract.validate(&HINT_STEP_CONTRACT, .cuda, &facts, .{ .bytes = bytes }) catch
        return qs.Error.InvalidShape;
}

const HintEnc = cuda_exec.CudaEnc(HintStepRoute);

pub const CudaHintExecutor = struct {
    alloc: Allocator,
    dev: qs.Device,
    stream: qs.Stream,
    hc: *qs.HoldContext,
    kernels: HintKernels,
    cfg: config_mod.Config,
    max_ctx: u32,
    max_blocks: u32,
    max_slots: u32,
    delta_one: i32,
    log2_theta: f32,
    use_wmma: bool,

    // Device weight arena (trunk + resident experts)
    weight_bufs: std.ArrayListUnmanaged(qs.Buffer) = .empty,
    layers: [N_LAYERS]LayerWeights = undefined,
    final_mixer: HcBlock = undefined,
    lm_head: DenseWeight = undefined,

    // Host-resident embeddings [248320, 2048] bf16 (0 VRAM!) + host-streamed PLE table (0 VRAM!)
    embed_host_bf16: []u16,
    ple_table: HostPleTable,

    // Optional QuickStream VRAM expert streamer (non-null when VRAM spills routed experts)
    streamer: ?HintExpertStreamer = null,

    // Per-slot persistent states
    slots: [MAX_SLOTS]?SlotState = @splat(null),

    // Shared scratch workspace + host staging
    scratch_buf: qs.Buffer,
    scratch_addr: u64,
    o: ScratchLayout,
    h_emb_stage: []u16,
    h_ple_stage: []f32,
    h_zero_stage: []u8,
    total_vram_bytes: u64 = 0,
    total_host_bytes: u64 = 0,

    fn resolveUseWmma() bool {
        if (std.c.getenv("QS_CUDA_HINT_FORCE_WMMA")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        }
        return false;
    }

    fn zeroDeviceRange(self: *CudaHintExecutor, addr: u64, bytes: usize) !void {
        var off: usize = 0;
        while (off < bytes) {
            const chunk = @min(self.h_zero_stage.len, bytes - off);
            try cuda.copyH2DAsync(self.stream, addr + off, self.h_zero_stage[0..chunk]);
            off += chunk;
        }
    }

    fn allocAndUpload(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        name: []const u8,
        staging: []u8,
    ) !u64 {
        const rec = idx.get(name) orelse return error.MissingRequiredWeight;
        const nbytes: usize = @intCast(rec.entry.byteLen());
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
            try cuda.copyH2DAsync(self.stream, dst_addr + done, staging[0..chunk]);
            try cuda.streamSynchronize(self.stream);
            done += chunk;
        }
        self.total_vram_bytes += alignUp(nbytes, 256);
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
            try idx.readShard(rec.shard_index, rec.file_offset, std.mem.sliceAsBytes(&f32_vals));
        } else if (std.mem.eql(u8, rec.entry.dtype, "BF16")) {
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
        try cuda.copyH2DAsync(self.stream, dst_addr, std.mem.sliceAsBytes(&f32_vals));
        try cuda.streamSynchronize(self.stream);
        self.total_vram_bytes += 256;
        return dst_addr;
    }

    fn loadDenseWeight(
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
        if (w_rec.entry.ndim != 2 or w_rec.entry.shape[0] != @as(u64, @intCast(expected_n))) {
            return error.InvalidShape;
        }
        const nb: usize = @intCast(@divExact(expected_k, 256));
        const cb: usize = @intCast(@divExact(w_rec.entry.shape[1], nb));
        const width = try DenseWidth.fromCodeBytesPerBlock(cb);

        const codes_addr = try self.allocAndUpload(idx, w_name, staging);
        const mscales_addr: u64 = if (width == .b8) 0 else try self.allocAndUpload(idx, m_name, staging);
        const scales_addr = try self.allocAndUpload(idx, s_name, staging);

        return .{
            .width = width,
            .n_out = expected_n,
            .k_in = expected_k,
            .codes = codes_addr,
            .mscales = mscales_addr,
            .scales = scales_addr,
        };
    }

    fn loadHcBlock(
        self: *CudaHintExecutor,
        idx: *const ckpt.CheckpointIndex,
        base: []const u8,
        has_inject: bool,
        staging: []u8,
    ) !HcBlock {
        var nb: [320]u8 = undefined;
        const norm_name = std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base}) catch return error.MissingRequiredWeight;
        const norm = try self.allocAndUpload(idx, norm_name, staging);

        const down_base = std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base}) catch return error.MissingRequiredWeight;
        const down = try self.loadDenseWeight(idx, down_base, HC_LR, HC_DIM, staging);

        const up_base = std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base}) catch return error.MissingRequiredWeight;
        const up = try self.loadDenseWeight(idx, up_base, HC_DIM, HC_LR, staging);

        const inj: u64 = if (has_inject) blk: {
            const inj_name = std.fmt.bufPrint(&nb, "{s}.block_inject_weight.weight", .{base}) catch return error.MissingRequiredWeight;
            break :blk try self.allocAndUpload(idx, inj_name, staging);
        } else 0;

        return .{ .norm = norm, .down = down, .up = up, .inject = inj };
    }

    fn readTensorToHost(alloc: Allocator, idx: *const ckpt.CheckpointIndex, name: []const u8) ![]u8 {
        const rec = idx.get(name) orelse return error.MissingRequiredWeight;
        const nbytes: usize = @intCast(rec.entry.byteLen());
        const out = try alloc.alloc(u8, nbytes);
        errdefer alloc.free(out);
        try idx.readShard(rec.shard_index, rec.file_offset, out);
        return out;
    }

    fn detectDeltaOne(idx: *const ckpt.CheckpointIndex) !i32 {
        const rec = idx.get("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight") orelse return 1;
        const sample_bytes = @min(@as(usize, @intCast(rec.entry.byteLen())), 4096);
        var buf: [4096]u8 = undefined;
        try idx.readShard(rec.shard_index, rec.file_offset, buf[0..sample_bytes]);
        const n_vals = sample_bytes / 2;
        var sum: f64 = 0.0;
        for (0..n_vals) |i| {
            const bits = std.mem.readInt(u16, buf[i * 2 ..][0..2], .little);
            sum += @as(f64, bf16BitsToF32(bits));
        }
        const mean = sum / @as(f64, @floatFromInt(@max(n_vals, 1)));
        return if (mean < 0.5) 1 else 0;
    }

    fn initSlotState(dev: qs.Device, stream: qs.Stream, hc: *qs.HoldContext, zero_stage: []u8, max_ctx: u32, max_blocks: u32, eos: u32) !SlotState {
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
        var qsa_offs: [N_QSA_LAYERS][6]usize = undefined;
        const ctx: usize = max_ctx;
        const mblk: usize = @max(max_blocks, 4);
        for (0..N_QSA_LAYERS) |fi| {
            qsa_offs[fi][0] = take(&cur, QSA_NKV * ctx * QSA_HD); // k_q
            qsa_offs[fi][1] = take(&cur, QSA_NKV * ctx * @sizeOf(f32)); // k_s
            qsa_offs[fi][2] = take(&cur, QSA_NKV * ctx * QSA_HD); // v_q
            qsa_offs[fi][3] = take(&cur, QSA_NKV * ctx * @sizeOf(f32)); // v_s
            qsa_offs[fi][4] = take(&cur, QSA_BLK_SZ * QSA_ID * @sizeOf(f32)); // idx_tail
            qsa_offs[fi][5] = take(&cur, mblk * QSA_ID * @sizeOf(f32)); // idx_pool
        }
        const ple_off = take(&cur, PLE_HIST_LEN * HC_DIM * @sizeOf(f32));

        var buf = try qs.Buffer.allocDomainWithHoldContext(dev, alignUp(cur, 4096), .device_local, hc);
        errdefer buf.deinit();
        const base = try cuda.bufferDeviceAddress(buf);
        try cuda_exec.zeroDeviceBuf(stream, buf, zero_stage);
        try cuda.streamSynchronize(stream);

        var st: SlotState = .{ .buf = buf, .ple_conv_hist = base + ple_off };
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
                .idx_pool = base + qsa_offs[fi][5],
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
        const conc = @max(@min(max_slots, MAX_SLOTS), 1);
        const max_blocks: u32 = max_ctx / @as(u32, QSA_BLK_SZ) + 2;

        var dev = try qs.Device.initBackend(.cuda);
        var stream = dev.createStream() catch |err| {
            dev.deinit();
            return err;
        };
        const hc = qs.HoldContext.createForQueue(
            stream.raw,
            stream.vt.residencyAdd,
            stream.vt.residencyRemove,
            stream.vt.residencyCommit,
            dev.ledger() catch |err| {
                stream.deinit();
                dev.deinit();
                return err;
            },
        ) catch |err| {
            stream.deinit();
            dev.deinit();
            return err;
        };
        var kernels = HintKernels.init(dev, alloc, cubin_dir) catch |err| {
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return err;
        };

        var idx = ckpt.indexCheckpointDir(alloc, model_dir) catch |err| {
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return err;
        };
        defer idx.deinit();

        const delta_one = detectDeltaOne(&idx) catch |err| {
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return err;
        };

        // Load embeddings into host memory (0 VRAM!)
        const emb_raw = readTensorToHost(alloc, &idx, "model.language_model.embed_tokens.weight") catch |err| {
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return err;
        };
        if (emb_raw.len != N_VOCAB * N_EMBD * @sizeOf(u16)) {
            alloc.free(emb_raw);
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return error.InvalidShape;
        }
        const embed_host_bf16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, emb_raw));

        // Open host-streamed PLE table (0 VRAM!)
        var ple_table = HostPleTable.init(alloc, model_dir, &idx, cfg) catch |err| {
            alloc.free(emb_raw);
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return err;
        };

        // Determine routed expert widths from layer 0
        const gu0_rec = idx.get("model.language_model.layers.0.mlp.experts.gate_up_proj.weight") orelse {
            ple_table.deinit();
            alloc.free(emb_raw);
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return error.MissingRequiredWeight;
        };
        const dn0_rec = idx.get("model.language_model.layers.0.mlp.experts.down_proj.weight") orelse {
            ple_table.deinit();
            alloc.free(emb_raw);
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return error.MissingRequiredWeight;
        };
        const gu_w = MoeWidth.fromCodeBytesPerBlock(@intCast(@divExact(gu0_rec.entry.shape[2], N_EMBD / 256))) catch |err| {
            ple_table.deinit();
            alloc.free(emb_raw);
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const dn_w = MoeWidth.fromCodeBytesPerBlock(@intCast(@divExact(dn0_rec.entry.shape[2], FF_EXP / 256))) catch |err| {
            ple_table.deinit();
            alloc.free(emb_raw);
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return err;
        };

        const scratch_layout = ScratchLayout.compute(PREFILL_CHUNK, max_blocks);
        var scratch_buf = qs.Buffer.allocDomainWithHoldContext(dev, alignUp(scratch_layout.total_bytes, 4096), .device_local, hc) catch |err| {
            ple_table.deinit();
            alloc.free(emb_raw);
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return err;
        };
        const scratch_addr = cuda.bufferDeviceAddress(scratch_buf) catch |err| {
            scratch_buf.deinit();
            ple_table.deinit();
            alloc.free(emb_raw);
            kernels.deinit();
            hc.destroy();
            stream.deinit();
            dev.deinit();
            return err;
        };

        const h_emb_stage = try alloc.alloc(u16, PREFILL_CHUNK * N_EMBD);
        const h_ple_stage = try alloc.alloc(f32, PREFILL_CHUNK * N_EMBD);
        const h_zero_stage = try alloc.alloc(u8, 4 << 20);
        @memset(h_zero_stage, 0);

        const self = try alloc.create(CudaHintExecutor);
        self.* = .{
            .alloc = alloc,
            .dev = dev,
            .stream = stream,
            .hc = hc,
            .kernels = kernels,
            .cfg = cfg,
            .max_ctx = max_ctx,
            .max_blocks = max_blocks,
            .max_slots = conc,
            .delta_one = delta_one,
            .log2_theta = std.math.log2(cfg.rope_theta),
            .use_wmma = resolveUseWmma(),
            .embed_host_bf16 = embed_host_bf16,
            .ple_table = ple_table,
            .scratch_buf = scratch_buf,
            .scratch_addr = scratch_addr,
            .o = scratch_layout,
            .h_emb_stage = h_emb_stage,
            .h_ple_stage = h_ple_stage,
            .h_zero_stage = h_zero_stage,
            .total_vram_bytes = alignUp(scratch_layout.total_bytes, 4096),
            .total_host_bytes = emb_raw.len + (if (ple_table.active) ple_table.total_rows * PLE_ROW_BYTES else 0),
        };
        errdefer self.deinit();

        // Allocate slot states first so VRAM free query reflects remaining room for weights
        for (0..conc) |si| {
            self.slots[si] = try initSlotState(dev, stream, hc, h_zero_stage, max_ctx, max_blocks, cfg.ngram_eos);
            self.total_vram_bytes += self.slots[si].?.buf.len;
        }

        // Upload all trunk weights + small BF16 weights + final mixer + lm_head
        const staging = try alloc.alloc(u8, 32 << 20);
        defer alloc.free(staging);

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
                    .norm_key = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.ple.norm_key.weight", .{lbase}) catch unreachable, staging),
                    .norm_query = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.ple.norm_query.weight", .{lbase}) catch unreachable, staging),
                    .norm_conv = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.ple.norm_conv.weight", .{lbase}) catch unreachable, staging),
                    .conv1d_w = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.ple.conv1d.weight", .{lbase}) catch unreachable, staging),
                };
            }

            if (!is_full) {
                lw.gdn = .{
                    .in_proj_qkv = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_qkv", .{lbase}) catch unreachable, GDN_C, N_EMBD, staging),
                    .in_proj_z = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_z", .{lbase}) catch unreachable, GDN_ZV, N_EMBD, staging),
                    .in_proj_a = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_a.weight", .{lbase}) catch unreachable, staging),
                    .in_proj_b = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_b.weight", .{lbase}) catch unreachable, staging),
                    .conv1d_w = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.conv1d.weight", .{lbase}) catch unreachable, staging),
                    .a_log_f32 = try self.allocAndUploadALogF32(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.A_log", .{lbase}) catch unreachable),
                    .dt_bias = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.dt_bias", .{lbase}) catch unreachable, staging),
                    .norm_w = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.norm.weight", .{lbase}) catch unreachable, staging),
                    .out_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.linear_attn.out_proj", .{lbase}) catch unreachable, N_EMBD, GDN_ZV, staging),
                };
            } else {
                lw.qsa = .{
                    .q_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.q_proj", .{lbase}) catch unreachable, QSA_NH * QSA_HD * 2, N_EMBD, staging),
                    .k_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.k_proj", .{lbase}) catch unreachable, QSA_NKV * QSA_HD, N_EMBD, staging),
                    .v_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.v_proj", .{lbase}) catch unreachable, QSA_NKV * QSA_HD, N_EMBD, staging),
                    .o_proj = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.o_proj", .{lbase}) catch unreachable, N_EMBD, QSA_NH * QSA_HD, staging),
                    .idx_qk = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.indexer.index_qk_proj", .{lbase}) catch unreachable, (QSA_IQ + 1) * QSA_ID, N_EMBD, staging),
                    .q_norm = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.q_norm.weight", .{lbase}) catch unreachable, staging),
                    .k_norm = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.k_norm.weight", .{lbase}) catch unreachable, staging),
                    .idx_q_norm = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.indexer.q_layernorm.weight", .{lbase}) catch unreachable, staging),
                    .idx_k_norm = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.self_attn.indexer.k_layernorm.weight", .{lbase}) catch unreachable, staging),
                };
            }

            lw.moe = .{
                .router = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.gate.weight", .{lbase}) catch unreachable, staging),
                .shared_gate_inp = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert_gate.weight", .{lbase}) catch unreachable, staging),
                .shared_gate = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert.gate_proj", .{lbase}) catch unreachable, FF_SHARED, N_EMBD, staging),
                .shared_up = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert.up_proj", .{lbase}) catch unreachable, FF_SHARED, N_EMBD, staging),
                .shared_down = try self.loadDenseWeight(&idx, std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert.down_proj", .{lbase}) catch unreachable, N_EMBD, FF_SHARED, staging),
                .experts_gu = .{ .width = gu_w, .n_out = 2 * FF_EXP, .k_in = N_EMBD, .codes = 0, .mscales = 0, .scales = 0 },
                .experts_dn = .{ .width = dn_w, .n_out = N_EMBD, .k_in = FF_EXP, .codes = 0, .mscales = 0, .scales = 0 },
            };
            self.layers[li] = lw;
        }

        self.final_mixer = try self.loadHcBlock(&idx, "model.language_model.hyper_connection_mixer", false, staging);
        self.lm_head = try self.loadDenseWeight(&idx, "lm_head", N_VOCAB, N_EMBD, staging);

        // Decide resident vs QuickStream VRAM streaming for the 40 layers' routed expert banks
        const per_expert_bytes: usize =
            (2 * FF_EXP) * (N_EMBD / 256) * (gu_w.codeBytesPerBlock() + gu_w.mscalesBytesPerBlock() + 4) +
            N_EMBD * (FF_EXP / 256) * (dn_w.codeBytesPerBlock() + dn_w.mscalesBytesPerBlock() + 4);
        const all_experts_bytes: usize = N_LAYERS * N_EXPERT * per_expert_bytes;

        const mem_info = cuda.memGetInfo(dev) catch cuda.MemInfo{ .free_bytes = 0, .total_bytes = 0 };
        const env_budget = cuda_vram_stream.envVramBudgetBytes();
        const eff_budget: ?usize = env_budget orelse (if (memory_budget > 0) @as(usize, @intCast(memory_budget)) else null);
        const avail_for_experts: usize = if (eff_budget) |b|
            (if (b > self.total_vram_bytes + (256 << 20)) b - self.total_vram_bytes - (256 << 20) else 0)
        else if (mem_info.free_bytes > (512 << 20))
            mem_info.free_bytes - (512 << 20)
        else
            0;

        const use_streaming = (avail_for_experts < all_experts_bytes);
        if (!use_streaming) {
            for (0..N_LAYERS) |li| {
                var b2: [320]u8 = undefined;
                self.layers[li].moe.experts_gu.codes = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.weight", .{li}) catch unreachable, staging);
                if (gu_w != .b8) {
                    self.layers[li].moe.experts_gu.mscales = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.mscales", .{li}) catch unreachable, staging);
                }
                self.layers[li].moe.experts_gu.scales = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.scales", .{li}) catch unreachable, staging);

                self.layers[li].moe.experts_dn.codes = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.weight", .{li}) catch unreachable, staging);
                if (dn_w != .b8) {
                    self.layers[li].moe.experts_dn.mscales = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.mscales", .{li}) catch unreachable, staging);
                }
                self.layers[li].moe.experts_dn.scales = try self.allocAndUpload(&idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.scales", .{li}) catch unreachable, staging);
            }
            std.log.info(
                "qwen4 cuda-hint: loaded resident (trunk={s} exp_gu={s} exp_dn={s} ple={s} wmma={} vram={d:.2} GiB)",
                .{ @tagName(self.lm_head.width), @tagName(gu_w), @tagName(dn_w), if (self.ple_table.active) "host-l4g16m8" else "none", self.use_wmma, @as(f64, @floatFromInt(self.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0) },
            );
        } else {
            const slots_fit = @max(@min(avail_for_experts / per_expert_bytes, N_LAYERS * N_EXPERT - 1), N_EXPERT);
            var st = try HintExpertStreamer.init(alloc, dev, hc, gu_w, dn_w, slots_fit);
            errdefer st.deinit();
            for (0..N_LAYERS) |li| {
                var b2: [320]u8 = undefined;
                st.host_layers[li].gu_codes = try readTensorToHost(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.weight", .{li}) catch unreachable);
                if (gu_w != .b8) {
                    st.host_layers[li].gu_mscales = try readTensorToHost(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.mscales", .{li}) catch unreachable);
                }
                st.host_layers[li].gu_scales = try readTensorToHost(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.scales", .{li}) catch unreachable);
                st.host_layers[li].dn_codes = try readTensorToHost(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.weight", .{li}) catch unreachable);
                if (dn_w != .b8) {
                    st.host_layers[li].dn_mscales = try readTensorToHost(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.mscales", .{li}) catch unreachable);
                }
                st.host_layers[li].dn_scales = try readTensorToHost(alloc, &idx, std.fmt.bufPrint(&b2, "model.language_model.layers.{d}.mlp.experts.down_proj.scales", .{li}) catch unreachable);
            }
            self.total_vram_bytes += slots_fit * per_expert_bytes;
            self.total_host_bytes += all_experts_bytes;
            self.streamer = st;
            std.log.info(
                "qwen4 cuda-hint: loaded quickstream VRAM streaming (slots={d}/{d} trunk={s} exp_gu={s} exp_dn={s} vram={d:.2} GiB)",
                .{ slots_fit, N_LAYERS * N_EXPERT, @tagName(self.lm_head.width), @tagName(gu_w), @tagName(dn_w), @as(f64, @floatFromInt(self.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0) },
            );
        }

        return self;
    }

    pub fn deinit(self: *CudaHintExecutor) void {
        const alloc = self.alloc;
        cuda.streamSynchronize(self.stream) catch {};
        if (self.streamer) |*s| s.deinit();
        for (&self.slots) |*sl| {
            if (sl.*) |*s| {
                s.buf.deinit();
                sl.* = null;
            }
        }
        alloc.free(self.h_zero_stage);
        alloc.free(self.h_ple_stage);
        alloc.free(self.h_emb_stage);
        self.scratch_buf.deinit();
        for (self.weight_bufs.items) |*b| b.deinit();
        self.weight_bufs.deinit(alloc);
        self.ple_table.deinit();
        alloc.free(std.mem.sliceAsBytes(self.embed_host_bf16));
        self.kernels.deinit();
        self.hc.destroy();
        self.stream.deinit();
        self.dev.deinit();
        alloc.destroy(self);
    }

    pub fn resetSlot(self: *CudaHintExecutor, slot: u32) !void {
        if (slot >= self.max_slots) return error.InvalidSlot;
        var st = &(self.slots[slot] orelse return error.InvalidSlot);
        for (0..N_GDN_LAYERS) |gi| {
            try self.zeroDeviceRange(st.gdn[gi].state, GDN_HV * GDN_DK * GDN_DK * @sizeOf(f32));
            try self.zeroDeviceRange(st.gdn[gi].conv_hist, GDN_CONV_HIST * GDN_C * @sizeOf(f32));
        }
        for (0..N_QSA_LAYERS) |fi| {
            try self.zeroDeviceRange(st.qsa[fi].idx_tail, QSA_BLK_SZ * QSA_ID * @sizeOf(f32));
            st.qsa[fi].tail_len = 0;
            st.qsa[fi].nb_cached = 0;
        }
        try self.zeroDeviceRange(st.ple_conv_hist, PLE_HIST_LEN * HC_DIM * @sizeOf(f32));
        try cuda.streamSynchronize(self.stream);
        @memset(&st.ple_prev_toks, self.cfg.ngram_eos);
        st.ple_prev_valid = false;
        st.kv_pos = 0;
    }

    inline fn sptr(self: *const CudaHintExecutor, off: usize) u64 {
        return self.scratch_addr + off;
    }

    fn encodeFwhtQuant(self: *CudaHintExecutor, ce: HintEnc, x_in: u64, x_q: u64, x_s_bm: u64, x_s_rm: u64, m: i32, k: i32) !void {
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

    fn encodeDenseLinear(self: *CudaHintExecutor, ce: HintEnc, x_q: u64, x_s_bm: u64, w: DenseWeight, y_out: u64, m: i32) !void {
        const wi: usize = @intFromEnum(w.width);
        const pipe = if (m < 16)
            self.kernels.dense_gemv[wi]
        else if (self.use_wmma)
            self.kernels.dense_gemm_wmma[wi]
        else
            self.kernels.dense_gemm_tc[wi];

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
        if (m < 16) {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 3, 4));
            const gy: u32 = @intCast(@divTrunc(m + 15, 16));
            try ce.launch(.{ gx, gy, 1 }, .{ 128, 1, 1 });
        } else {
            const gx: u32 = @intCast(@divTrunc(w.n_out + 63, 64));
            const gy: u32 = @intCast(@divTrunc(m + 63, 64));
            try ce.launch(.{ gx, gy, 1 }, .{ 256, 1, 1 });
        }
    }

    fn encodeBf16Linear(self: *CudaHintExecutor, ce: HintEnc, x: u64, w: u64, y: u64, m: i32, n: i32, k: i32) !void {
        try ce.bind(self.kernels.bf16_linear);
        try ce.setVal(&x, 0);
        try ce.setVal(&w, 1);
        try ce.setVal(&y, 2);
        try ce.setVal(&m, 3);
        try ce.setVal(&n, 4);
        try ce.setVal(&k, 5);
        try ce.launch(.{ @intCast(@divTrunc(n + 3, 4)), @intCast(m), 1 }, .{ 128, 1, 1 });
    }

    fn encodeHcRead(self: *CudaHintExecutor, ce: HintEnc, hc_blk: HcBlock, m: i32, fuse_prev_write: bool) !void {
        const d_R = self.sptr(self.o.R);
        const d_br: u64 = if (fuse_prev_write) self.sptr(self.o.br_out) else 0;
        const d_inj_in: u64 = if (fuse_prev_write) self.sptr(self.o.inj) else 0;
        const d_nf = self.sptr(self.o.n_flat);
        const h_i32: i32 = N_EMBD;
        const hc_i32: i32 = HC;
        const eps: f32 = RMS_EPS;
        const d1: i32 = self.delta_one;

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
        const d_xq = self.sptr(self.o.x_q);
        const d_xs = self.sptr(self.o.x_s_bm);
        try self.encodeFwhtQuant(ce, d_nf, d_xq, d_xs, 0, m, HC_DIM);
        const d_down = self.sptr(self.o.hc_down);
        try self.encodeDenseLinear(ce, d_xq, d_xs, hc_blk.down, d_down, m);

        // 3. silu(down * 0.25) -> FWHT-256 + quant -> up [M, 8192]
        const cnt_down: i32 = m * @as(i32, HC_LR);
        const inv_hc: f32 = 0.25;
        try ce.bind(self.kernels.hc_silu_scale);
        try ce.setVal(&d_down, 0);
        try ce.setVal(&d_down, 1);
        try ce.setVal(&cnt_down, 2);
        try ce.setVal(&inv_hc, 3);
        try ce.launch(.{ @intCast(@divTrunc(cnt_down + 255, 256)), 1, 1 }, .{ 256, 1, 1 });

        try self.encodeFwhtQuant(ce, d_down, d_xq, d_xs, 0, m, HC_LR);
        const d_up = self.sptr(self.o.hc_up);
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
    }

    fn encodeChunkForward(
        self: *CudaHintExecutor,
        slot: u32,
        tokens: []const u32,
        emit_last_logits: bool,
        greedy_only: bool,
    ) !i32 {
        var st = &(self.slots[slot] orelse return error.InvalidSlot);
        const m_usize = tokens.len;
        std.debug.assert(m_usize >= 1 and m_usize <= PREFILL_CHUNK);
        const m: i32 = @intCast(m_usize);
        const kv_pos: i32 = @intCast(st.kv_pos);

        // 1. Gather BF16 token embeddings + host PLE n-gram rows
        for (tokens, 0..) |tok, ti| {
            const t_clamped = @min(@as(usize, tok), N_VOCAB - 1);
            @memcpy(
                self.h_emb_stage[ti * N_EMBD ..][0..N_EMBD],
                self.embed_host_bf16[t_clamped * N_EMBD ..][0..N_EMBD],
            );
        }
        const ctx_len = self.cfg.ple.ngram_size - 1;
        if (self.ple_table.active) {
            try self.ple_table.gatherRowsF32(st.ple_prev_toks[0..ctx_len], tokens, self.h_ple_stage[0 .. m_usize * N_EMBD]);
        } else {
            @memset(self.h_ple_stage[0 .. m_usize * N_EMBD], 0.0);
        }

        // Upload BF16 embedding rows + PLE emb rows to scratch
        const d_emb = self.sptr(self.o.emb_bf16);
        try cuda.copyH2DAsync(self.stream, d_emb, std.mem.sliceAsBytes(self.h_emb_stage[0 .. m_usize * N_EMBD]));
        if (self.ple_table.active) {
            try cuda.copyH2DAsync(self.stream, self.sptr(self.o.ple_emb), std.mem.sliceAsBytes(self.h_ple_stage[0 .. m_usize * N_EMBD]));
        }

        // Run all 40 layers (splitting command buffer ONLY if QuickStream VRAM streaming needs host-assisted expert DMA)
        const d_R = self.sptr(self.o.R);
        const d_mixed = self.sptr(self.o.mixed);
        const d_br = self.sptr(self.o.br_out);
        const d_xq = self.sptr(self.o.x_q);
        const d_xs_bm = self.sptr(self.o.x_s_bm);
        const d_xs_rm = self.sptr(self.o.x_s_rm);
        const h_i32: i32 = N_EMBD;
        const hc_i32: i32 = HC;
        const eps: f32 = RMS_EPS;

        const validated = try validateHintStepContract(self.scratch_buf.raw, self.scratch_buf.len);
        var cb = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
        errdefer cb.release();
        var enc = try cb.beginCompute();
        var ce = HintEnc.init(&enc, validated);

        // Broadcast BF16 embeddings -> FP32 R [M, 4, 2048]
        try ce.bind(self.kernels.embed_broadcast);
        try ce.setVal(&d_emb, 0);
        try ce.setVal(&d_R, 1);
        try ce.setVal(&m, 2);
        try ce.setVal(&h_i32, 3);
        try ce.setVal(&hc_i32, 4);
        try ce.launch(.{ @intCast(@divTrunc(m * @as(i32, N_EMBD) + 255, 256)), 1, 1 }, .{ 256, 1, 1 });

        var deferred_write = false;

        for (0..N_LAYERS) |li| {
            const lw = &self.layers[li];

            // 0. Layer-1 PLE injection right BEFORE pre-attention HC read
            if (lw.has_ple and self.ple_table.active) {
                if (deferred_write) {
                    const d_inj = self.sptr(self.o.inj);
                    try ce.bind(self.kernels.hc_write);
                    try ce.setVal(&d_R, 0);
                    try ce.setVal(&d_br, 1);
                    try ce.setVal(&d_inj, 2);
                    try ce.setVal(&m, 3);
                    try ce.setVal(&h_i32, 4);
                    try ce.setVal(&hc_i32, 5);
                    try ce.launch(.{ @intCast(@divTrunc(m * @as(i32, HC_DIM) + 255, 256)), 1, 1 }, .{ 256, 1, 1 });
                    deferred_write = false;
                }
                const d_ple_emb = self.sptr(self.o.ple_emb);
                const d_key_raw = self.sptr(self.o.qkv);
                const d_val = self.sptr(self.o.ple_val);
                const d_gv = self.sptr(self.o.z_or_gv);
                const d_gvn = self.sptr(self.o.gvn);

                try self.encodeFwhtQuant(ce, d_ple_emb, d_xq, d_xs_bm, 0, m, N_EMBD);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.ple.key_proj, d_key_raw, m);
                try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.ple.value_proj, d_val, m);

                try ce.bind(self.kernels.ple_gate_gv_norm);
                try ce.setVal(&d_R, 0);
                try ce.setVal(&d_key_raw, 1);
                try ce.setVal(&d_val, 2);
                try ce.setVal(&lw.ple.norm_key, 3);
                try ce.setVal(&lw.ple.norm_query, 4);
                try ce.setVal(&lw.ple.norm_conv, 5);
                try ce.setVal(&d_gv, 6);
                try ce.setVal(&d_gvn, 7);
                try ce.setVal(&m, 8);
                try ce.setVal(&h_i32, 9);
                try ce.setVal(&hc_i32, 10);
                try ce.setVal(&eps, 11);
                try ce.setVal(&self.delta_one, 12);
                try ce.launch(.{ HC, @intCast(m), 1 }, .{ 256, 1, 1 });

                const ch_i32: i32 = HC_DIM;
                try ce.bind(self.kernels.ple_dilated_conv_add);
                try ce.setVal(&d_R, 0);
                try ce.setVal(&d_gv, 1);
                try ce.setVal(&d_gvn, 2);
                try ce.setVal(&lw.ple.conv1d_w, 3);
                try ce.setVal(&st.ple_conv_hist, 4);
                try ce.setVal(&m, 5);
                try ce.setVal(&ch_i32, 6);
                try ce.launch(.{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 });
            }

            // 1. Pre-attention HC read
            try self.encodeHcRead(ce, lw.hc_attn, m, deferred_write);
            deferred_write = false;

            // Quantize `mixed [M, 2048]` once for all attention projections
            try self.encodeFwhtQuant(ce, d_mixed, d_xq, d_xs_bm, 0, m, N_EMBD);

            // 2. Attention (GDN or QSA)
            if (!lw.is_qsa) {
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
                const d_q_proj = self.sptr(self.o.qkv);
                const d_q_rot = self.sptr(self.o.z_or_gv);
                const d_q_gate = self.sptr(self.o.gvn);
                const d_k = self.sptr(self.o.qsa_k);
                const d_v = self.sptr(self.o.qsa_v);
                const d_idx_qk = self.sptr(self.o.qsa_idx_qk);
                const d_idx_q = self.sptr(self.o.qsa_idx_q_rot);
                const d_attn_out = self.sptr(self.o.gdn_y);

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

            // 3. Fused post-attn HC write + pre-MLP HC read
            try self.encodeHcRead(ce, lw.hc_mlp, m, true);

            // 4. MoE Router + Shared Expert + Routed Experts
            const d_rlog = self.sptr(self.o.router_logits);
            const d_sg = self.sptr(self.o.sg_logit);
            const d_eids = self.sptr(self.o.exp_ids);
            const d_ewts = self.sptr(self.o.exp_wts);
            const d_xrows = self.sptr(self.o.x_row_ids);

            try self.encodeBf16Linear(ce, d_mixed, lw.moe.router, d_rlog, m, N_EXPERT, N_EMBD);
            try self.encodeBf16Linear(ce, d_mixed, lw.moe.shared_gate_inp, d_sg, m, 1, N_EMBD);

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
            try ce.launch(.{ @intCast(m), 1, 1 }, .{ 256, 1, 1 });

            // Shared expert (uses quantized `mixed`)
            try self.encodeFwhtQuant(ce, d_mixed, d_xq, d_xs_bm, d_xs_rm, m, N_EMBD);
            const d_sh_g = self.sptr(self.o.sh_gate);
            const d_sh_u = self.sptr(self.o.sh_up);
            const d_sh_d = self.sptr(self.o.sh_down);
            try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.moe.shared_gate, d_sh_g, m);
            try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.moe.shared_up, d_sh_u, m);

            // Routed experts: resident vs QuickStream VRAM streaming
            const num_pairs: i32 = m * @as(i32, K_USED);
            const d_mgu = self.sptr(self.o.moe_gate_up);
            const d_mdn = self.sptr(self.o.moe_down);
            const gu_wi: usize = @intFromEnum(lw.moe.experts_gu.width);
            const dn_wi: usize = @intFromEnum(lw.moe.experts_dn.width);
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
                _ = try cb.commitAndWait();
                cb.release();
                active_eids = try s.stageLayerExperts(li, d_eids, @intCast(num_pairs), self.stream);
                gu_codes = s.v_gu_codes_addr;
                gu_mscales = s.v_gu_mscales_addr;
                gu_scales = s.v_gu_scales_addr;
                dn_codes = s.v_dn_codes_addr;
                dn_mscales = s.v_dn_mscales_addr;
                dn_scales = s.v_dn_scales_addr;
                cb = try qs.CommandBuffer.beginWithHoldContext(self.stream, false, self.hc);
                enc = try cb.beginCompute();
                ce = HintEnc.init(&enc, validated);
            }

            if (m < 16 or self.streamer != null) {
                // Decode/verify/streamed GEMV path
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
            } else {
                // Zero-drain grouped MoE TC/WMMA prefill path!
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
            try ce.bind(self.kernels.swiglu_fwht_quant);
            try ce.setVal(&d_sh_g, 0);
            try ce.setVal(&d_sh_u, 1);
            try ce.setVal(&d_xq, 2);
            try ce.setVal(&d_xs_bm, 3);
            try ce.setVal(&null_ptr, 4);
            try ce.setVal(&m, 5);
            try ce.setVal(&sh_d_i32, 6);
            try ce.launch(.{ FF_SHARED / 256, @intCast(@divTrunc(m + 3, 4)), 1 }, .{ 32, 4, 1 });
            try self.encodeDenseLinear(ce, d_xq, d_xs_bm, lw.moe.shared_down, d_sh_d, m);

            // Combine routed + shared -> br_out [M, 2048]
            try ce.bind(self.kernels.moe_combine);
            try ce.setVal(&d_mdn, 0);
            try ce.setVal(&d_ewts, 1);
            try ce.setVal(&d_sh_d, 2);
            try ce.setVal(&d_sg, 3);
            try ce.setVal(&d_br, 4);
            try ce.setVal(&m, 5);
            try ce.setVal(&h_i32, 6);
            try ce.setVal(&kt_i32, 7);
            try ce.launch(.{ @intCast(@divTrunc(m * @as(i32, N_EMBD) + 255, 256)), 1, 1 }, .{ 256, 1, 1 });

            deferred_write = true;
        }

        // 5. Final HC mixer + LM head (only on the last token row when emit_last_logits is true)
        if (emit_last_logits) {
            try self.encodeHcRead(ce, self.final_mixer, m, deferred_write);
            const last_mixed = d_mixed + (m_usize - 1) * N_EMBD * @sizeOf(f32);
            const one: i32 = 1;
            try self.encodeFwhtQuant(ce, last_mixed, d_xq, d_xs_bm, 0, one, N_EMBD);
            const d_logits = self.sptr(self.o.logits);
            try self.encodeDenseLinear(ce, d_xq, d_xs_bm, self.lm_head, d_logits, one);

            if (greedy_only) {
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
        }

        enc.end();
        _ = try cb.commitAndWait();
        cb.release();

        // Advance slot cursors
        var next_prev: [8]u32 = st.ple_prev_toks;
        ple_hash.advancePrevCtx(st.ple_prev_toks[0..ctx_len], tokens, next_prev[0..ctx_len]);
        st.ple_prev_toks = next_prev;
        st.ple_prev_valid = true;
        st.kv_pos += @intCast(m_usize);

        if (emit_last_logits and greedy_only) {
            var tok_id: i32 = 0;
            try cuda.copyD2HAsync(self.stream, std.mem.sliceAsBytes((&tok_id)[0..1]), self.sptr(self.o.out_id));
            try cuda.streamSynchronize(self.stream);
            return tok_id;
        }
        return 0;
    }

    pub fn prefillTokens(
        self: *CudaHintExecutor,
        slot: u32,
        tokens: []const u32,
        is_last_chunk: bool,
        sampler_opt: ?cuda_exec.SamplerParams,
        out_logits: ?[]f32,
    ) !u32 {
        var pos: usize = 0;
        var next_tok: u32 = 0;
        while (pos < tokens.len) {
            const take = @min(PREFILL_CHUNK, tokens.len - pos);
            const is_final = is_last_chunk and (pos + take == tokens.len);
            const want_greedy_gpu = is_final and out_logits == null and (sampler_opt == null or sampler_opt.?.greedy);
            const gid = try self.encodeChunkForward(slot, tokens[pos .. pos + take], is_final, want_greedy_gpu);
            if (is_final) {
                if (want_greedy_gpu) {
                    next_tok = @intCast(@max(gid, 0));
                } else if (out_logits) |dst| {
                    try cuda.copyD2HAsync(self.stream, std.mem.sliceAsBytes(dst[0..N_VOCAB]), self.sptr(self.o.logits));
                    try cuda.streamSynchronize(self.stream);
                    if (sampler_opt) |sp| next_tok = sampleLogitsHost(dst[0..N_VOCAB], sp);
                } else if (sampler_opt) |sp| {
                    const tmp = try self.alloc.alloc(f32, N_VOCAB);
                    defer self.alloc.free(tmp);
                    try cuda.copyD2HAsync(self.stream, std.mem.sliceAsBytes(tmp), self.sptr(self.o.logits));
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
        const one = [_]u32{token};
        return self.prefillTokens(slot, &one, true, sampler_opt, out_logits);
    }

    pub fn slotPos(self: *const CudaHintExecutor, slot: u32) ?u32 {
        if (slot >= self.max_slots) return null;
        return if (self.slots[slot]) |s| s.kv_pos else null;
    }
};
