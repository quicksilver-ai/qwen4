// SPDX-License-Identifier: Apache-2.0
//! Fail-closed SafeTensors HINT2–HINT8 weight planner & direct-ROCr HSA loader for `routes/rdna`.
//!
//! Supported pack layouts (`work/rdna-hint2-8/DESIGN.md`):
//!   - 2D trunk weights: `HINT8` (`I8 [N, K]` + `F32 [K/256, N]`, or 1-D `F32 [N]` iff `K==256`)
//!     and `HINT{4,5,6}v2` (`U8 [N, K*B/8]` + `U8 [N, K/16]` `-RM-V2` + `F32 [K/256, N]`,
//!     or 2-D `F32 [1, N]` iff `K==256`).
//!   - 3D routed experts (`E=256`): `HINT{2,3,4,5,6}v2` (`b256-plane`, `G8M5` `20 B/256w` for HINT2,
//!     `G16M8` `16 B/256w` for HINT3..6) + `F32 [E, N, K/256]`, or `HINT8` (`I8 [E, N, K]` + `F32 [E, N, K/256]`).
//!   - Shared PLE table: reuses `ple_storage.PleDiskTable` (`L4G16M8-B128F-V2`, `76 B/row`, `0 B` GPU VRAM).
//!   - `embed_tokens.weight`: kept host-resident (`BF16 [vocab, 2048]`, saves `0.947 GiB` GPU VRAM).
//!   - Zero weight transposes at load, zero 768 MiB expert unpack scratch, dynamic VRAM budget refusal.

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const hint_v2 = @import("quickgroup_formats_msl").hint_v2;
const config = @import("../config.zig");
const memory_plan = @import("../memory_plan.zig");
const ckpt = @import("checkpoint_loader.zig");
const st = @import("safetensors_manifest.zig");
const pack_fs = @import("pack_fs.zig");
const ple_storage = @import("ple_storage.zig");
const ple_table_loader = @import("ple_table_loader.zig");
const ple_hash = @import("ple_hash.zig");
const mw = @import("metal_weights.zig");
const model_weights = @import("model_weights.zig");
const load_policy = @import("load_policy.zig");

pub const ALIGN_BYTES: u64 = 256;
pub const STREAM_CHUNK_BYTES: usize = 32 * 1024 * 1024;

pub const LoadError = ckpt.LoadIndexError || ckpt.ReadShardError || ple_storage.PleDiskOpenError || ple_table_loader.OpenExternalPleError || model_weights.LoadModelError || qs.Error || error{
    UnsupportedHintWidth,
    InvalidHintTensorShape,
    InvalidHintTensorDType,
    MissingHintTensor,
    AmbiguousNormConvention,
    MemoryBudgetExceeded,
    ArenaOutOfMemory,
    OutOfMemory,
};

fn alignUp(v: u64) u64 {
    return (v + ALIGN_BYTES - 1) & ~(ALIGN_BYTES - 1);
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToF16Bits(v: f32) u16 {
    const x: u32 = @bitCast(v);
    const sign: u32 = (x >> 16) & 0x8000;
    const mag: u32 = x & 0x7FFF_FFFF;
    if (mag >= 0x7F80_0000) {
        return @intCast(sign | 0x7C00 | (if (mag > 0x7F80_0000) @as(u32, 0x0200) else 0));
    }
    if (mag > 0x477F_EFFF) return @intCast(sign | 0x7C00);
    if (mag < 0x3880_0000) {
        if (mag < 0x3300_0000) return @intCast(sign);
        const exp: u32 = mag >> 23;
        const mant: u32 = (mag & 0x007F_FFFF) | 0x0080_0000;
        const shift: u5 = @intCast(113 - exp);
        const rb_shift: u5 = shift + 12;
        const round_bit: u32 = @as(u32, 1) << rb_shift;
        const sticky: u32 = if ((mant & (round_bit - 1)) != 0) 1 else 0;
        const q: u32 = mant >> (rb_shift + 1);
        const inc: u32 = if ((mant & round_bit) != 0 and (sticky != 0 or (q & 1) != 0)) 1 else 0;
        return @intCast(sign | (q + inc));
    }
    const bias: u32 = mag - 0x3800_0000;
    const lsb: u32 = (bias >> 13) & 1;
    return @intCast(sign | ((bias + 0x0FFF + lsb) >> 13));
}

pub const HintTensorRef = struct {
    w_off: u64 = 0,
    m_off: u64 = 0,
    s_off: u64 = 0,
    bits: u8 = 8,
    n: u32 = 0,
    k: u32 = 0,
    e: u32 = 1,
};

pub const RdnaHintHcWeights = struct {
    hc_norm_off: u64 = 0,
    hc_dn: HintTensorRef = .{},
    hc_up: HintTensorRef = .{},
    inject_bf16_off: u64 = 0,
};

pub const RdnaHintLayerWeights = struct {
    is_full_attn: bool = false,
    attn_hc: RdnaHintHcWeights = .{},
    mlp_hc: RdnaHintHcWeights = .{},

    // GDN (linear_attn)
    in_proj_qkv: HintTensorRef = .{},
    in_proj_z: HintTensorRef = .{},
    in_proj_ba_bf16_off: u64 = 0,
    conv1d_f32_off: u64 = 0,
    a_log_f32_off: u64 = 0,
    dt_bias_f32_off: u64 = 0,
    ssm_norm_f32_off: u64 = 0,
    gdn_out: HintTensorRef = .{},

    // QSA (full self_attn)
    q_proj: HintTensorRef = .{},
    k_proj: HintTensorRef = .{},
    v_proj: HintTensorRef = .{},
    o_proj: HintTensorRef = .{},
    index_qk: HintTensorRef = .{},
    q_norm_f32_off: u64 = 0,
    k_norm_f32_off: u64 = 0,
    idx_q_norm_f32_off: u64 = 0,
    idx_k_norm_f32_off: u64 = 0,

    // PLE (optional, layer ple_layer_idx)
    has_ple: bool = false,
    ple_key: HintTensorRef = .{},
    ple_val: HintTensorRef = .{},
    ple_conv1d_f16_off: u64 = 0,
    ple_norm_conv_f32_off: u64 = 0,
    ple_norm_key_f32_off: u64 = 0,
    ple_norm_query_f32_off: u64 = 0,

    // MoE + shared expert
    router_bf16_off: u64 = 0,
    exp_gu: HintTensorRef = .{},
    exp_dn: HintTensorRef = .{},
    shexp_gate_proj: HintTensorRef = .{},
    shexp_up_proj: HintTensorRef = .{},
    shexp_down_proj: HintTensorRef = .{},
    shexp_gate_f32_off: u64 = 0,
};

pub const RdnaHintMtpWeights = struct {
    pre_fc_norm_emb_f32_off: u64 = 0,
    pre_fc_norm_hid_f32_off: u64 = 0,
    fc_emb: HintTensorRef = .{},
    fc_hid: HintTensorRef = .{},
    final_hc_norm_off: u64 = 0,
    final_hc_dn: HintTensorRef = .{},
    final_hc_up: HintTensorRef = .{},
    layer: RdnaHintLayerWeights = .{},
};

pub const HintPlanSummary = struct {
    gpu_weight_bytes: u64,
    host_embed_bytes: u64,
    ple_cache_bytes: u64,
    ple_raw_bytes: u64 = 0,
    ple_resident_eligible: bool = false,
    has_ple: bool,
    has_mtp: bool,
    trunk_bits: u8,
    expert_bits: u8,
    prefix: []const u8,
};

/// In-RAM resident compressed PLE table (`ple_mode=resident`, 0 B GPU VRAM, 0 NVMe `pread`s and
/// 0 minor page faults on hot path). Holds the raw compressed `HINT4v2` / `HINT4` / `BF16` rows
/// contiguously in host RAM and decodes 0-ULP identically to `PleDiskTable` via `ple_storage.decodePleRowBf16`.
pub const PleResidentTable = struct {
    allocator: Allocator,
    format: mw.WrappedPleFormat,
    row_bytes: u64,
    total_rows: u64,
    head_dim: usize,
    raw_bytes: []u8,

    pub fn deinit(self: *PleResidentTable) void {
        self.allocator.free(self.raw_bytes);
        self.raw_bytes = &.{};
    }

    fn gatherRangeF32(
        self: *const PleResidentTable,
        nh: *const ple_hash.NgramHash,
        prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32,
        tokens: []const u32,
        t_start: usize,
        t_end: usize,
        out_f32: []f32,
        err_flag: *std.atomic.Value(u8),
    ) void {
        const n_heads: usize = nh.n_heads;
        const nsz: usize = nh.ngram_size;
        const rb: usize = @intCast(self.row_bytes);
        const hdim: usize = self.head_dim;
        var win_buf: [ple_hash.MAX_NGRAM_SIZE]u32 = undefined;
        var bf16_row: [256]u16 = undefined;
        const per_tok = std.math.mul(usize, n_heads, hdim) catch {
            err_flag.store(3, .release);
            return;
        };
        const out_need = std.math.mul(usize, t_end, per_tok) catch {
            err_flag.store(3, .release);
            return;
        };
        if (hdim > bf16_row.len or out_f32.len < out_need) {
            err_flag.store(3, .release);
            return;
        }
        for (t_start..t_end) |ti| {
            ple_hash.buildLinearWindow(prev_ctx[0 .. nsz - 1], tokens, ti, win_buf[0..nsz]);
            const tok_base = ti * per_tok;
            for (0..n_heads) |h| {
                const row_id_i64 = nh.rowIdForHead(win_buf[0..nsz], h);
                if (row_id_i64 < 0) {
                    err_flag.store(2, .release);
                    return;
                }
                const row_id: u64 = @intCast(row_id_i64);
                if (row_id >= self.total_rows) {
                    err_flag.store(2, .release);
                    return;
                }
                const raw_off: usize = @intCast(row_id * self.row_bytes);
                if (rb > self.raw_bytes.len or raw_off > self.raw_bytes.len - rb) {
                    err_flag.store(1, .release);
                    return;
                }
                ple_storage.decodePleRowBf16(self.format, self.raw_bytes[raw_off .. raw_off + rb], &.{}, &.{}, 0, bf16_row[0..hdim]) catch {
                    err_flag.store(1, .release);
                    return;
                };
                const dst = out_f32[tok_base + h * hdim ..][0..hdim];
                for (bf16_row[0..hdim], dst) |b16, *d| {
                    d.* = @bitCast(@as(u32, b16) << 16);
                }
            }
        }
    }

    pub fn gatherLinearF32(
        self: *const PleResidentTable,
        nh: *const ple_hash.NgramHash,
        prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32,
        tokens: []const u32,
        out_f32: []f32,
    ) ple_storage.PleReadError!void {
        if (tokens.len == 0) return;
        var err_flag: std.atomic.Value(u8) = .init(0);
        if (tokens.len <= 32) {
            self.gatherRangeF32(nh, prev_ctx, tokens, 0, tokens.len, out_f32, &err_flag);
        } else {
            const max_t: usize = 8;
            const n_threads: usize = @min(max_t, (tokens.len + 31) / 32);
            const per_t = (tokens.len + n_threads - 1) / n_threads;
            var threads: [max_t]?std.Thread = @splat(null);
            for (0..n_threads) |wi| {
                const s0 = wi * per_t;
                if (s0 >= tokens.len) break;
                const s1 = @min(tokens.len, s0 + per_t);
                if (wi + 1 == n_threads or s1 == tokens.len) {
                    self.gatherRangeF32(nh, prev_ctx, tokens, s0, s1, out_f32, &err_flag);
                } else {
                    threads[wi] = std.Thread.spawn(.{}, gatherRangeF32, .{ self, nh, prev_ctx, tokens, s0, s1, out_f32, &err_flag }) catch {
                        self.gatherRangeF32(nh, prev_ctx, tokens, s0, s1, out_f32, &err_flag);
                        continue;
                    };
                }
            }
            for (&threads) |*th| {
                if (th.*) |t| t.join();
            }
        }
        return switch (err_flag.load(.acquire)) {
            0 => {},
            2 => error.PleRowOutOfBounds,
            3 => error.PleRowWidthMismatch,
            else => error.PleDiskReadFailed,
        };
    }
};

pub const RdnaHintWeights = struct {
    allocator: Allocator,
    arena: qs.Arena,
    gpu_bytes: u64,
    embed_bf16_map: pack_fs.MappedShard,
    embed_bf16_bytes: []const u8,
    vocab_size: u32,
    hidden_size: u32,
    trunk_bits: u8,
    expert_bits: u8,
    norm_convention: config.NormConvention,

    final_hc_norm_off: u64,
    final_hc_dn: HintTensorRef,
    final_hc_up: HintTensorRef,
    lm_head: HintTensorRef,
    layers: []RdnaHintLayerWeights,
    mtp: ?RdnaHintMtpWeights = null,

    ple_disk: ?*ple_storage.PleDiskTable = null,
    ple_resident: ?PleResidentTable = null,
    ple_ext_index: ?ckpt.CheckpointIndex = null,
    ple_own_index: ?ckpt.CheckpointIndex = null,

    pub fn deinit(self: *RdnaHintWeights) void {
        if (self.ple_resident) |*pr| pr.deinit();
        if (self.ple_disk) |pd| pd.destroy();
        if (self.ple_ext_index) |*ix| ix.deinit();
        if (self.ple_own_index) |*ix| ix.deinit();
        self.allocator.free(self.layers);
        self.embed_bf16_map.deinit();
        self.arena.deinit();
    }

    pub fn gatherEmbedRowF32(self: *const RdnaHintWeights, token_id: u32, dst: []f32) void {
        std.debug.assert(dst.len == self.hidden_size);
        const tid: usize = if (token_id < self.vocab_size) token_id else 0;
        const row_off: usize = tid * self.hidden_size * 2;
        const row = self.embed_bf16_bytes[row_off .. row_off + self.hidden_size * 2];
        for (0..self.hidden_size) |i| {
            const b16 = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
            dst[i] = bf16ToF32(b16);
        }
    }
};

fn detectPrefix(idx: *const ckpt.CheckpointIndex) LoadError![]const u8 {
    const cands = [_][]const u8{ "model.language_model", "language_model.model", "model" };
    var buf: [160]u8 = undefined;
    for (cands) |pfx| {
        const key = std.fmt.bufPrint(&buf, "{s}.embed_tokens.weight", .{pfx}) catch continue;
        if (idx.get(key) != null) return pfx;
    }
    return error.MissingHintTensor;
}

fn requireTensor(
    idx: *const ckpt.CheckpointIndex,
    name: []const u8,
    refusal: ?*model_weights.Refusal,
) LoadError!ckpt.IndexedTensor {
    return idx.get(name) orelse {
        model_weights.Refusal.setOpt(refusal, "HINT pack missing required tensor '{s}'", .{name});
        return error.MissingHintTensor;
    };
}

fn checkShape(t: st.TensorEntry, want: []const u64, name: []const u8, refusal: ?*model_weights.Refusal) LoadError!void {
    if (t.ndim != want.len) {
        model_weights.Refusal.setOpt(refusal, "HINT tensor '{s}': expected ndim={d}, got {d}", .{ name, want.len, t.ndim });
        return error.InvalidHintTensorShape;
    }
    for (want, 0..) |w, i| {
        if (t.shape[i] != w) {
            model_weights.Refusal.setOpt(refusal, "HINT tensor '{s}': dim[{d}] expected {d}, got {d}", .{ name, i, w, t.shape[i] });
            return error.InvalidHintTensorShape;
        }
    }
}

fn checkDType(t: st.TensorEntry, want: []const u8, name: []const u8, refusal: ?*model_weights.Refusal) LoadError!void {
    if (!std.mem.eql(u8, t.dtype, want)) {
        model_weights.Refusal.setOpt(refusal, "HINT tensor '{s}': expected dtype {s}, got {s}", .{ name, want, t.dtype });
        return error.InvalidHintTensorDType;
    }
}

fn validate2DHintTensor(
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    n: u32,
    k: u32,
    expected_bits: u8,
    refusal: ?*model_weights.Refusal,
) LoadError!struct { w: ckpt.IndexedTensor, m: ?ckpt.IndexedTensor, s: ckpt.IndexedTensor, bits: u8 } {
    if ((k & 255) != 0 or k == 0 or n == 0) return error.InvalidHintTensorShape;
    const n_blk: u64 = k / 256;

    var wb: [256]u8 = undefined;
    var mb: [256]u8 = undefined;
    var sb: [256]u8 = undefined;
    const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return error.MissingHintTensor;
    const m_name = std.fmt.bufPrint(&mb, "{s}.mscales", .{base}) catch return error.MissingHintTensor;
    const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingHintTensor;

    const tw = try requireTensor(idx, w_name, refusal);
    const ts = try requireTensor(idx, s_name, refusal);
    try checkDType(ts.entry, "F32", s_name, refusal);

    if (expected_bits == 8) {
        if (idx.get(m_name) != null) {
            model_weights.Refusal.setOpt(refusal, "HINT8 tensor '{s}' unexpectedly carries .mscales", .{base});
            return error.InvalidHintTensorShape;
        }
        try checkDType(tw.entry, "I8", w_name, refusal);
        try checkShape(tw.entry, &.{ n, k }, w_name, refusal);
        // Reviewer Point 2: I8 with K==256 uses 1-D [N]; K>256 uses 2-D [K/256, N].
        if (k == 256) {
            try checkShape(ts.entry, &.{n}, s_name, refusal);
        } else {
            try checkShape(ts.entry, &.{ n_blk, n }, s_name, refusal);
        }
        return .{ .w = tw, .m = null, .s = ts, .bits = 8 };
    }

    if (expected_bits != 4 and expected_bits != 5 and expected_bits != 6) {
        return error.UnsupportedHintWidth;
    }
    const spec = hint_v2.specForBits(expected_bits) orelse return error.UnsupportedHintWidth;
    const tm = try requireTensor(idx, m_name, refusal);
    try checkDType(tw.entry, "U8", w_name, refusal);
    try checkDType(tm.entry, "U8", m_name, refusal);
    const code_cols: u64 = n_blk * @as(u64, spec.block_bytes);
    const ms_cols: u64 = n_blk * @as(u64, spec.mscales_block_bytes);
    try checkShape(tw.entry, &.{ n, code_cols }, w_name, refusal);
    // Strict -RM-V2 row-major mscales [N, (K/256)*16]: refuses legacy block-major [K/256, N, 16]!
    try checkShape(tm.entry, &.{ n, ms_cols }, m_name, refusal);
    // Reviewer Point 2: packed U8 with K==256 uses 2-D [1, N] (refuses 1-D [N]!).
    try checkShape(ts.entry, &.{ n_blk, n }, s_name, refusal);
    return .{ .w = tw, .m = tm, .s = ts, .bits = expected_bits };
}

fn validate3DHintTensor(
    idx: *const ckpt.CheckpointIndex,
    base: []const u8,
    e: u32,
    n: u32,
    k: u32,
    expected_bits: u8,
    refusal: ?*model_weights.Refusal,
) LoadError!struct { w: ckpt.IndexedTensor, m: ?ckpt.IndexedTensor, s: ckpt.IndexedTensor, bits: u8 } {
    if ((k & 255) != 0 or k == 0 or n == 0 or e == 0) return error.InvalidHintTensorShape;
    const n_blk: u64 = k / 256;

    var wb: [256]u8 = undefined;
    var mb: [256]u8 = undefined;
    var sb: [256]u8 = undefined;
    const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return error.MissingHintTensor;
    const m_name = std.fmt.bufPrint(&mb, "{s}.mscales", .{base}) catch return error.MissingHintTensor;
    const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return error.MissingHintTensor;

    const tw = try requireTensor(idx, w_name, refusal);
    const ts = try requireTensor(idx, s_name, refusal);
    try checkDType(ts.entry, "F32", s_name, refusal);
    // Strict [E, N, K/256] scale layout (refuses transposed [E, K/256, N]!).
    try checkShape(ts.entry, &.{ e, n, n_blk }, s_name, refusal);

    if (expected_bits == 8) {
        if (idx.get(m_name) != null) {
            model_weights.Refusal.setOpt(refusal, "HINT8 expert tensor '{s}' unexpectedly carries .mscales", .{base});
            return error.InvalidHintTensorShape;
        }
        try checkDType(tw.entry, "I8", w_name, refusal);
        try checkShape(tw.entry, &.{ e, n, k }, w_name, refusal);
        return .{ .w = tw, .m = null, .s = ts, .bits = 8 };
    }

    const spec = hint_v2.specForBits(expected_bits) orelse return error.UnsupportedHintWidth;
    const tm = try requireTensor(idx, m_name, refusal);
    try checkDType(tw.entry, "U8", w_name, refusal);
    try checkDType(tm.entry, "U8", m_name, refusal);
    const code_cols: u64 = n_blk * @as(u64, spec.block_bytes);
    const ms_cols: u64 = n_blk * @as(u64, spec.mscales_block_bytes);
    try checkShape(tw.entry, &.{ e, n, code_cols }, w_name, refusal);
    try checkShape(tm.entry, &.{ e, n, ms_cols }, m_name, refusal);
    return .{ .w = tw, .m = tm, .s = ts, .bits = expected_bits };
}

/// Pure metadata bump-planner / real GPU uploader sharing ONE layout walk so planned bytes
/// and allocated offsets are guaranteed identical (single-owner invariant).
const Sink = struct {
    allocator: Allocator,
    idx: *const ckpt.CheckpointIndex,
    arena: ?*qs.Arena = null,
    queue: ?qs.Queue = null,
    cursor: u64 = 0,
    stage: []u8 = &.{},
    norm_convention: config.NormConvention = .delta,
    refusal: ?*model_weights.Refusal = null,

    fn allocSlot(self: *Sink, nbytes: u64) u64 {
        const off = alignUp(self.cursor);
        self.cursor = off + nbytes;
        return off;
    }

    fn uploadRaw(self: *Sink, t: ckpt.IndexedTensor) LoadError!u64 {
        const nbytes = t.entry.byteLen();
        const off = self.allocSlot(nbytes);
        const arena = self.arena orelse return off;
        const q = self.queue orelse return off;

        var shard = try self.idx.openShard(t.shard_index);
        defer shard.close();

        var done: u64 = 0;
        while (done < nbytes) {
            const take: usize = @intCast(@min(nbytes - done, self.stage.len));
            shard.readAt(t.file_offset + done, self.stage[0..take]) catch return error.ShardReadFailed;
            try arena.buf.copyFromHost(q, off + done, self.stage[0..take]);
            done += take;
        }
        return off;
    }

    fn uploadBf16AsF32(self: *Sink, t: ckpt.IndexedTensor, apply_delta: bool) LoadError!u64 {
        const elems = t.entry.byteLen() / 2;
        const out_bytes = elems * 4;
        const off = self.allocSlot(out_bytes);
        const arena = self.arena orelse return off;
        const q = self.queue orelse return off;

        const raw = try self.allocator.alloc(u8, @intCast(t.entry.byteLen()));
        defer self.allocator.free(raw);
        try self.idx.readShard(t.shard_index, t.file_offset, raw);

        const out_f32 = try self.allocator.alloc(f32, @intCast(elems));
        defer self.allocator.free(out_f32);
        const add_one: f32 = if (apply_delta and self.norm_convention == .delta) 1.0 else 0.0;
        const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
        for (u16s, out_f32) |b16, *dst| dst.* = bf16ToF32(b16) + add_one;

        try arena.buf.copyFromHost(q, off, std.mem.sliceAsBytes(out_f32));
        return off;
    }

    fn uploadBf16AsF16(self: *Sink, t: ckpt.IndexedTensor) LoadError!u64 {
        const elems = t.entry.byteLen() / 2;
        const out_bytes = elems * 2;
        const off = self.allocSlot(out_bytes);
        const arena = self.arena orelse return off;
        const q = self.queue orelse return off;

        const raw = try self.allocator.alloc(u8, @intCast(t.entry.byteLen()));
        defer self.allocator.free(raw);
        try self.idx.readShard(t.shard_index, t.file_offset, raw);

        const out_f16 = try self.allocator.alloc(u16, @intCast(elems));
        defer self.allocator.free(out_f16);
        const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
        for (u16s, out_f16) |b16, *dst| dst.* = f32ToF16Bits(bf16ToF32(b16));

        try arena.buf.copyFromHost(q, off, std.mem.sliceAsBytes(out_f16));
        return off;
    }

    fn uploadALogAsSsmA(self: *Sink, t: ckpt.IndexedTensor) LoadError!u64 {
        const is_bf16 = std.mem.eql(u8, t.entry.dtype, "BF16");
        const is_f32 = std.mem.eql(u8, t.entry.dtype, "F32");
        if (!is_bf16 and !is_f32) return error.InvalidHintTensorDType;
        const elems = t.entry.byteLen() / (if (is_bf16) @as(u64, 2) else @as(u64, 4));
        const out_bytes = elems * 4;
        const off = self.allocSlot(out_bytes);
        const arena = self.arena orelse return off;
        const q = self.queue orelse return off;

        const raw = try self.allocator.alloc(u8, @intCast(t.entry.byteLen()));
        defer self.allocator.free(raw);
        try self.idx.readShard(t.shard_index, t.file_offset, raw);

        const out_f32 = try self.allocator.alloc(f32, @intCast(elems));
        defer self.allocator.free(out_f32);
        // Lifted pf_gdn_scan / k_delta128_* compute g = exp(ssm_a * softplus(alpha + dt_bias)),
        // so safetensors A_log converts once at load to ssm_a = -exp(A_log) in f32.
        if (is_bf16) {
            const src_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            for (src_u16, out_f32) |b16, *dst| dst.* = -@exp(bf16ToF32(b16));
        } else {
            const src_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
            for (src_f32, out_f32) |al, *dst| dst.* = -@exp(al);
        }

        try arena.buf.copyFromHost(q, off, std.mem.sliceAsBytes(out_f32));
        return off;
    }

    fn uploadConcatBf16Raw(self: *Sink, ta: ckpt.IndexedTensor, tb: ckpt.IndexedTensor) LoadError!u64 {
        const b_bytes = tb.entry.byteLen();
        const a_bytes = ta.entry.byteLen();
        const out_bytes = b_bytes + a_bytes;
        const off = self.allocSlot(out_bytes);
        const arena = self.arena orelse return off;
        const q = self.queue orelse return off;

        const raw = try self.allocator.alloc(u8, @intCast(out_bytes));
        defer self.allocator.free(raw);
        // GDN in_proj_ba order: [in_proj_b (32, 2048) | in_proj_a (32, 2048)] in native BF16!
        try self.idx.readShard(tb.shard_index, tb.file_offset, raw[0..@intCast(b_bytes)]);
        try self.idx.readShard(ta.shard_index, ta.file_offset, raw[@intCast(b_bytes)..]);
        try arena.buf.copyFromHost(q, off, raw);
        return off;
    }

    fn upload2DHint(self: *Sink, base: []const u8, n: u32, k: u32, bits: u8) LoadError!HintTensorRef {
        const t = try validate2DHintTensor(self.idx, base, n, k, bits, self.refusal);
        const w_off = try self.uploadRaw(t.w);
        const m_off = if (t.m) |tm| try self.uploadRaw(tm) else 0;
        // 2D `.scales` is `[K/256, N]` on disk, matching `w_s[g * N + n]` directly in gemv & wmma kernels.
        const s_off = try self.uploadRaw(t.s);
        return .{ .w_off = w_off, .m_off = m_off, .s_off = s_off, .bits = t.bits, .n = n, .k = k, .e = 1 };
    }

    fn upload3DHint(self: *Sink, base: []const u8, e: u32, n: u32, k: u32, bits: u8) LoadError!HintTensorRef {
        const t = try validate3DHintTensor(self.idx, base, e, n, k, bits, self.refusal);
        const w_off = try self.uploadRaw(t.w);
        const m_off = if (t.m) |tm| try self.uploadRaw(tm) else 0;
        const s_off = try self.uploadRaw(t.s);
        return .{ .w_off = w_off, .m_off = m_off, .s_off = s_off, .bits = t.bits, .n = n, .k = k, .e = e };
    }
};

fn walkHc(sink: *Sink, base: []const u8, trunk_bits: u8, with_inject: bool) LoadError!RdnaHintHcWeights {
    var nb: [256]u8 = undefined;
    var out: RdnaHintHcWeights = .{};

    const norm_name = std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base}) catch return error.MissingHintTensor;
    const tn = try requireTensor(sink.idx, norm_name, sink.refusal);
    try checkDType(tn.entry, "BF16", norm_name, sink.refusal);
    try checkShape(tn.entry, &.{8192}, norm_name, sink.refusal);
    out.hc_norm_off = try sink.uploadBf16AsF32(tn, true);

    const dn_base = std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base}) catch return error.MissingHintTensor;
    out.hc_dn = try sink.upload2DHint(dn_base, 256, 8192, trunk_bits);

    const up_base = std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base}) catch return error.MissingHintTensor;
    out.hc_up = try sink.upload2DHint(up_base, 8192, 256, trunk_bits);

    if (with_inject) {
        const inj_name = std.fmt.bufPrint(&nb, "{s}.block_inject_weight.weight", .{base}) catch return error.MissingHintTensor;
        const ti = try requireTensor(sink.idx, inj_name, sink.refusal);
        try checkDType(ti.entry, "BF16", inj_name, sink.refusal);
        try checkShape(ti.entry, &.{ 4, 8192 }, inj_name, sink.refusal);
        out.inject_bf16_off = try sink.uploadBf16AsF32(ti, false);
    }
    return out;
}

fn walkLayer(
    sink: *Sink,
    layer_base: []const u8,
    is_full_attn: bool,
    has_ple: bool,
    trunk_bits: u8,
    expert_bits: u8,
) LoadError!RdnaHintLayerWeights {
    var b: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    var l: RdnaHintLayerWeights = .{ .is_full_attn = is_full_attn, .has_ple = has_ple };

    const ahc = std.fmt.bufPrint(&b, "{s}.attn_hyper_connection", .{layer_base}) catch return error.MissingHintTensor;
    l.attn_hc = try walkHc(sink, ahc, trunk_bits, true);

    if (is_full_attn) {
        l.q_proj = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.self_attn.q_proj", .{layer_base}) catch return error.MissingHintTensor, 8192, 2048, trunk_bits);
        l.k_proj = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.self_attn.k_proj", .{layer_base}) catch return error.MissingHintTensor, 512, 2048, trunk_bits);
        l.v_proj = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.self_attn.v_proj", .{layer_base}) catch return error.MissingHintTensor, 512, 2048, trunk_bits);
        l.o_proj = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.self_attn.o_proj", .{layer_base}) catch return error.MissingHintTensor, 2048, 4096, trunk_bits);
        l.index_qk = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.self_attn.indexer.index_qk_proj", .{layer_base}) catch return error.MissingHintTensor, 640, 2048, trunk_bits);

        const qn_name = std.fmt.bufPrint(&b, "{s}.self_attn.q_norm.weight", .{layer_base}) catch return error.MissingHintTensor;
        const qn = try requireTensor(sink.idx, qn_name, sink.refusal);
        try checkDType(qn.entry, "BF16", qn_name, sink.refusal);
        try checkShape(qn.entry, &.{256}, qn_name, sink.refusal);
        l.q_norm_f32_off = try sink.uploadBf16AsF32(qn, true);

        const kn_name = std.fmt.bufPrint(&b, "{s}.self_attn.k_norm.weight", .{layer_base}) catch return error.MissingHintTensor;
        const kn = try requireTensor(sink.idx, kn_name, sink.refusal);
        try checkDType(kn.entry, "BF16", kn_name, sink.refusal);
        try checkShape(kn.entry, &.{256}, kn_name, sink.refusal);
        l.k_norm_f32_off = try sink.uploadBf16AsF32(kn, true);

        const iqn_name = std.fmt.bufPrint(&b, "{s}.self_attn.indexer.q_layernorm.weight", .{layer_base}) catch return error.MissingHintTensor;
        const iqn = try requireTensor(sink.idx, iqn_name, sink.refusal);
        try checkDType(iqn.entry, "BF16", iqn_name, sink.refusal);
        try checkShape(iqn.entry, &.{128}, iqn_name, sink.refusal);
        l.idx_q_norm_f32_off = try sink.uploadBf16AsF32(iqn, true);

        const ikn_name = std.fmt.bufPrint(&b, "{s}.self_attn.indexer.k_layernorm.weight", .{layer_base}) catch return error.MissingHintTensor;
        const ikn = try requireTensor(sink.idx, ikn_name, sink.refusal);
        try checkDType(ikn.entry, "BF16", ikn_name, sink.refusal);
        try checkShape(ikn.entry, &.{128}, ikn_name, sink.refusal);
        l.idx_k_norm_f32_off = try sink.uploadBf16AsF32(ikn, true);
    } else {
        l.in_proj_qkv = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.linear_attn.in_proj_qkv", .{layer_base}) catch return error.MissingHintTensor, 8192, 2048, trunk_bits);
        l.in_proj_z = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.linear_attn.in_proj_z", .{layer_base}) catch return error.MissingHintTensor, 4096, 2048, trunk_bits);
        l.gdn_out = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.linear_attn.out_proj", .{layer_base}) catch return error.MissingHintTensor, 2048, 4096, trunk_bits);

        const ta_name = std.fmt.bufPrint(&b, "{s}.linear_attn.in_proj_a.weight", .{layer_base}) catch return error.MissingHintTensor;
        const tb_name = std.fmt.bufPrint(&b2, "{s}.linear_attn.in_proj_b.weight", .{layer_base}) catch return error.MissingHintTensor;
        const ta = try requireTensor(sink.idx, ta_name, sink.refusal);
        const tb = try requireTensor(sink.idx, tb_name, sink.refusal);
        try checkDType(ta.entry, "BF16", ta_name, sink.refusal);
        try checkDType(tb.entry, "BF16", tb_name, sink.refusal);
        try checkShape(ta.entry, &.{ 32, 2048 }, ta_name, sink.refusal);
        try checkShape(tb.entry, &.{ 32, 2048 }, tb_name, sink.refusal);
        l.in_proj_ba_bf16_off = try sink.uploadConcatBf16Raw(ta, tb);

        const tc_name = std.fmt.bufPrint(&b, "{s}.linear_attn.conv1d.weight", .{layer_base}) catch return error.MissingHintTensor;
        const tc = try requireTensor(sink.idx, tc_name, sink.refusal);
        try checkDType(tc.entry, "BF16", tc_name, sink.refusal);
        try checkShape(tc.entry, &.{ 8192, 1, 4 }, tc_name, sink.refusal);
        l.conv1d_f32_off = try sink.uploadBf16AsF32(tc, false);

        const tal_name = std.fmt.bufPrint(&b, "{s}.linear_attn.A_log", .{layer_base}) catch return error.MissingHintTensor;
        const tal = try requireTensor(sink.idx, tal_name, sink.refusal);
        if (!std.mem.eql(u8, tal.entry.dtype, "BF16") and !std.mem.eql(u8, tal.entry.dtype, "F32")) {
            model_weights.Refusal.setOpt(sink.refusal, "HINT tensor '{s}': expected dtype BF16 or F32, got {s}", .{ tal_name, tal.entry.dtype });
            return error.InvalidHintTensorDType;
        }
        try checkShape(tal.entry, &.{32}, tal_name, sink.refusal);
        l.a_log_f32_off = try sink.uploadALogAsSsmA(tal);

        const tdt_name = std.fmt.bufPrint(&b, "{s}.linear_attn.dt_bias", .{layer_base}) catch return error.MissingHintTensor;
        const tdt = try requireTensor(sink.idx, tdt_name, sink.refusal);
        try checkDType(tdt.entry, "BF16", tdt_name, sink.refusal);
        try checkShape(tdt.entry, &.{32}, tdt_name, sink.refusal);
        l.dt_bias_f32_off = try sink.uploadBf16AsF32(tdt, false);

        // linear_attn.norm.weight is NEVER +1 (even under delta norm convention!).
        const tsn_name = std.fmt.bufPrint(&b, "{s}.linear_attn.norm.weight", .{layer_base}) catch return error.MissingHintTensor;
        const tsn = try requireTensor(sink.idx, tsn_name, sink.refusal);
        try checkDType(tsn.entry, "BF16", tsn_name, sink.refusal);
        try checkShape(tsn.entry, &.{128}, tsn_name, sink.refusal);
        l.ssm_norm_f32_off = try sink.uploadBf16AsF32(tsn, false);
    }

    if (has_ple) {
        l.ple_key = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.ple.key_proj", .{layer_base}) catch return error.MissingHintTensor, 8192, 2048, trunk_bits);
        l.ple_val = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.ple.value_proj", .{layer_base}) catch return error.MissingHintTensor, 2048, 2048, trunk_bits);

        const pc_name = std.fmt.bufPrint(&b, "{s}.ple.conv1d.weight", .{layer_base}) catch return error.MissingHintTensor;
        const pc = try requireTensor(sink.idx, pc_name, sink.refusal);
        try checkDType(pc.entry, "BF16", pc_name, sink.refusal);
        try checkShape(pc.entry, &.{ 8192, 1, 4 }, pc_name, sink.refusal);
        l.ple_conv1d_f16_off = try sink.uploadBf16AsF16(pc);

        const pnc_name = std.fmt.bufPrint(&b, "{s}.ple.norm_conv.weight", .{layer_base}) catch return error.MissingHintTensor;
        const pnc = try requireTensor(sink.idx, pnc_name, sink.refusal);
        try checkDType(pnc.entry, "BF16", pnc_name, sink.refusal);
        try checkShape(pnc.entry, &.{8192}, pnc_name, sink.refusal);
        l.ple_norm_conv_f32_off = try sink.uploadBf16AsF32(pnc, true);

        const pnk_name = std.fmt.bufPrint(&b, "{s}.ple.norm_key.weight", .{layer_base}) catch return error.MissingHintTensor;
        const pnk = try requireTensor(sink.idx, pnk_name, sink.refusal);
        try checkDType(pnk.entry, "BF16", pnk_name, sink.refusal);
        try checkShape(pnk.entry, &.{8192}, pnk_name, sink.refusal);
        l.ple_norm_key_f32_off = try sink.uploadBf16AsF32(pnk, true);

        const pnq_name = std.fmt.bufPrint(&b, "{s}.ple.norm_query.weight", .{layer_base}) catch return error.MissingHintTensor;
        const pnq = try requireTensor(sink.idx, pnq_name, sink.refusal);
        try checkDType(pnq.entry, "BF16", pnq_name, sink.refusal);
        try checkShape(pnq.entry, &.{8192}, pnq_name, sink.refusal);
        l.ple_norm_query_f32_off = try sink.uploadBf16AsF32(pnq, true);
    }

    const mhc = std.fmt.bufPrint(&b, "{s}.mlp_hyper_connection", .{layer_base}) catch return error.MissingHintTensor;
    l.mlp_hc = try walkHc(sink, mhc, trunk_bits, true);

    const r_name = std.fmt.bufPrint(&b, "{s}.mlp.gate.weight", .{layer_base}) catch return error.MissingHintTensor;
    const tr = try requireTensor(sink.idx, r_name, sink.refusal);
    try checkDType(tr.entry, "BF16", r_name, sink.refusal);
    try checkShape(tr.entry, &.{ 256, 2048 }, r_name, sink.refusal);
    l.router_bf16_off = try sink.uploadRaw(tr);

    l.exp_gu = try sink.upload3DHint(std.fmt.bufPrint(&b, "{s}.mlp.experts.gate_up_proj", .{layer_base}) catch return error.MissingHintTensor, 256, 1024, 2048, expert_bits);
    l.exp_dn = try sink.upload3DHint(std.fmt.bufPrint(&b, "{s}.mlp.experts.down_proj", .{layer_base}) catch return error.MissingHintTensor, 256, 2048, 512, expert_bits);

    l.shexp_gate_proj = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.mlp.shared_expert.gate_proj", .{layer_base}) catch return error.MissingHintTensor, 512, 2048, trunk_bits);
    l.shexp_up_proj = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.mlp.shared_expert.up_proj", .{layer_base}) catch return error.MissingHintTensor, 512, 2048, trunk_bits);
    l.shexp_down_proj = try sink.upload2DHint(std.fmt.bufPrint(&b, "{s}.mlp.shared_expert.down_proj", .{layer_base}) catch return error.MissingHintTensor, 2048, 512, trunk_bits);

    const sg_name = std.fmt.bufPrint(&b, "{s}.mlp.shared_expert_gate.weight", .{layer_base}) catch return error.MissingHintTensor;
    const tsg = try requireTensor(sink.idx, sg_name, sink.refusal);
    try checkDType(tsg.entry, "BF16", sg_name, sink.refusal);
    try checkShape(tsg.entry, &.{ 1, 2048 }, sg_name, sink.refusal);
    l.shexp_gate_f32_off = try sink.uploadBf16AsF32(tsg, false);

    return l;
}

fn walkMtp(sink: *Sink) LoadError!?RdnaHintMtpWeights {
    if (sink.idx.get("mtp.fc_embedding.weight") == null) return null;
    var m: RdnaHintMtpWeights = .{};

    const pfe = try requireTensor(sink.idx, "mtp.pre_fc_norm_embedding.weight", sink.refusal);
    try checkDType(pfe.entry, "BF16", "mtp.pre_fc_norm_embedding.weight", sink.refusal);
    try checkShape(pfe.entry, &.{2048}, "mtp.pre_fc_norm_embedding.weight", sink.refusal);
    m.pre_fc_norm_emb_f32_off = try sink.uploadBf16AsF32(pfe, true);

    const pfh = try requireTensor(sink.idx, "mtp.pre_fc_norm_hidden.weight", sink.refusal);
    try checkDType(pfh.entry, "BF16", "mtp.pre_fc_norm_hidden.weight", sink.refusal);
    try checkShape(pfh.entry, &.{8192}, "mtp.pre_fc_norm_hidden.weight", sink.refusal);
    m.pre_fc_norm_hid_f32_off = try sink.uploadBf16AsF32(pfh, true);

    // MTP splice tensors are always HINT8 (trunk_bits=8, expert_bits=8).
    m.fc_emb = try sink.upload2DHint("mtp.fc_embedding", 2048, 2048, 8);
    m.fc_hid = try sink.upload2DHint("mtp.fc_hidden", 2048, 2048, 8);
    const fhc = try walkHc(sink, "mtp.hyper_connection_mixer", 8, false);
    m.final_hc_norm_off = fhc.hc_norm_off;
    m.final_hc_dn = fhc.hc_dn;
    m.final_hc_up = fhc.hc_up;
    m.layer = try walkLayer(sink, "mtp.layers.0", true, false, 8, 8);
    return m;
}

fn setMissingPleRefusal(
    allocator: Allocator,
    model_dir: []const u8,
    cfg: config.Config,
    refusal: ?*model_weights.Refusal,
) void {
    ple_table_loader.setMissingPleTableRefusal(allocator, model_dir, &cfg, null, false, refusal);
}

fn openExternalPleIndex(
    allocator: Allocator,
    model_dir: []const u8,
    cfg: config.Config,
    refusal: ?*model_weights.Refusal,
) LoadError!?ckpt.CheckpointIndex {
    return ple_table_loader.openExternalPleIndex(allocator, model_dir, &cfg, null, refusal);
}

fn openPleDiskTable(
    allocator: Allocator,
    model_dir: []const u8,
    own_idx: *const ckpt.CheckpointIndex,
    prefix: []const u8,
    cfg: config.Config,
    ple_cache_mb: u32,
    refusal: ?*model_weights.Refusal,
) LoadError!struct { disk: *ple_storage.PleDiskTable, ext_idx: ?ckpt.CheckpointIndex } {
    const ple_li: u32 = cfg.ple_layer_idx orelse 1;
    var lb_own: [256]u8 = undefined;
    const own_base = std.fmt.bufPrint(&lb_own, "{s}.layers.{d}", .{ prefix, ple_li }) catch return error.MissingPleTable;

    // 1. Check own checkpoint first.
    if (try mw.planWrappedPleTableAnyForConfig(own_idx, own_base, cfg, refusal)) |plan| {
        const cache_plan = try ple_storage.PleRowCache.planForTable(plan.format, plan.row_bytes, plan.total_rows, plan.table.nbytes(), ple_cache_mb);
        const pd = try ple_storage.PleDiskTable.createWithPlanForConfig(allocator, own_idx, own_base, null, cache_plan, cfg);
        return .{ .disk = pd, .ext_idx = null };
    }

    // 2. Check sibling ple_ngram_table.dir (e.g., Qwen4-35B-A3B-NGRAM-HINT4).
    var ext_idx = (try openExternalPleIndex(allocator, model_dir, cfg, refusal)) orelse {
        setMissingPleRefusal(allocator, model_dir, cfg, refusal);
        return error.MissingPleTable;
    };
    errdefer ext_idx.deinit();

    var lb_ext: [256]u8 = undefined;
    const ext_prefixes = [_][]const u8{ prefix, "model.language_model", "language_model.model", "model" };
    for (ext_prefixes) |epfx| {
        const lbase = std.fmt.bufPrint(&lb_ext, "{s}.layers.{d}", .{ epfx, ple_li }) catch continue;
        if (try mw.planWrappedPleTableAnyForConfig(&ext_idx, lbase, cfg, refusal)) |plan| {
            const cache_plan = try ple_storage.PleRowCache.planForTable(plan.format, plan.row_bytes, plan.total_rows, plan.table.nbytes(), ple_cache_mb);
            const pd = try ple_storage.PleDiskTable.createWithPlanForConfig(allocator, &ext_idx, lbase, null, cache_plan, cfg);
            return .{ .disk = pd, .ext_idx = ext_idx };
        }
    }
    setMissingPleRefusal(allocator, model_dir, cfg, refusal);
    return error.MissingPleTable;
}

fn loadPleResidentFromIndex(
    allocator: Allocator,
    idx: *const ckpt.CheckpointIndex,
    lbase: []const u8,
    cfg: config.Config,
    refusal: ?*model_weights.Refusal,
) LoadError!PleResidentTable {
    var layout = (try mw.collectPleDiskLayoutForConfig(allocator, idx, lbase, cfg)) orelse return error.MissingPleTable;
    defer layout.deinit();
    if (layout.format == .q4_g32) return error.MissingPleTable;
    const head_dim = try ple_storage.validatePleRowWidth(
        layout.format,
        layout.row_bytes,
        cfg.hidden_size,
        ple_storage.expectedPleHeadCount(cfg),
        refusal,
    );
    const total_bytes: u64 = layout.total_rows * layout.row_bytes;
    const raw = try allocator.alloc(u8, @intCast(total_bytes));
    errdefer allocator.free(raw);

    const ReadCtx = struct {
        idx: *const ckpt.CheckpointIndex,
        shard_idx: u32,
        file_off: u64,
        dst: []u8,
        err_flag: *std.atomic.Value(u8),
        fn run(c: @This()) void {
            c.idx.readShard(c.shard_idx, c.file_off, c.dst) catch {
                c.err_flag.store(1, .release);
            };
        }
    };
    var err_flag: std.atomic.Value(u8) = .init(0);
    const max_t: usize = 8;
    var threads: [max_t]?std.Thread = @splat(null);
    var ti: usize = 0;
    for (layout.shards) |sh| {
        const dst_off: usize = @intCast(sh.row_start * layout.row_bytes);
        const dst_len: usize = @intCast((sh.row_end - sh.row_start) * layout.row_bytes);
        const job: ReadCtx = .{
            .idx = idx,
            .shard_idx = @intCast(sh.w_shard_index),
            .file_off = sh.w_file_offset,
            .dst = raw[dst_off .. dst_off + dst_len],
            .err_flag = &err_flag,
        };
        if (ti < max_t) {
            threads[ti] = std.Thread.spawn(.{}, ReadCtx.run, .{job}) catch blk: {
                job.run();
                break :blk null;
            };
            ti += 1;
        } else {
            job.run();
        }
    }
    for (threads[0..ti]) |th| {
        if (th) |t| t.join();
    }
    if (err_flag.load(.acquire) != 0) return error.ShardReadFailed;

    return .{
        .allocator = allocator,
        .format = layout.format,
        .row_bytes = layout.row_bytes,
        .total_rows = layout.total_rows,
        .head_dim = head_dim,
        .raw_bytes = raw,
    };
}

fn openPleResidentTable(
    allocator: Allocator,
    model_dir: []const u8,
    own_idx: *const ckpt.CheckpointIndex,
    prefix: []const u8,
    cfg: config.Config,
    refusal: ?*model_weights.Refusal,
) LoadError!PleResidentTable {
    const ple_li: u32 = cfg.ple_layer_idx orelse 1;
    var lb_own: [256]u8 = undefined;
    const own_base = std.fmt.bufPrint(&lb_own, "{s}.layers.{d}", .{ prefix, ple_li }) catch return error.MissingPleTable;

    if (try mw.planWrappedPleTableAnyForConfig(own_idx, own_base, cfg, refusal)) |_| {
        return loadPleResidentFromIndex(allocator, own_idx, own_base, cfg, refusal);
    }

    var ext_idx = (try openExternalPleIndex(allocator, model_dir, cfg, refusal)) orelse {
        setMissingPleRefusal(allocator, model_dir, cfg, refusal);
        return error.MissingPleTable;
    };
    defer ext_idx.deinit();

    var lb_ext: [256]u8 = undefined;
    const ext_prefixes = [_][]const u8{ prefix, "model.language_model", "language_model.model", "model" };
    for (ext_prefixes) |epfx| {
        const lbase = std.fmt.bufPrint(&lb_ext, "{s}.layers.{d}", .{ epfx, ple_li }) catch continue;
        if (try mw.planWrappedPleTableAnyForConfig(&ext_idx, lbase, cfg, refusal)) |_| {
            return loadPleResidentFromIndex(allocator, &ext_idx, lbase, cfg, refusal);
        }
    }
    setMissingPleRefusal(allocator, model_dir, cfg, refusal);
    return error.MissingPleTable;
}

fn validateSupportedWidths(cfg: config.Config, refusal: ?*model_weights.Refusal) LoadError!void {
    if (cfg.hint8.expert_format == .hint4l_g16 or cfg.hint8.trunk_format == .hint4l_g16) {
        model_weights.Refusal.setOpt(refusal, "RDNA HINT: hint4l-g16 experts are not supported on rdna_hint (use HINT2-8 v2 or HINT8 packs)", .{});
        return error.UnsupportedHintWidth;
    }
    const tb = cfg.hint8.trunk_bits;
    const eb = cfg.hint8.expert_bits;
    if (tb != 4 and tb != 5 and tb != 6 and tb != 8) {
        model_weights.Refusal.setOpt(refusal, "RDNA HINT: unsupported trunk width {d} (supported: 4, 5, 6, 8)", .{tb});
        return error.UnsupportedHintWidth;
    }
    if (eb != 2 and eb != 3 and eb != 4 and eb != 5 and eb != 6 and eb != 8) {
        model_weights.Refusal.setOpt(refusal, "RDNA HINT: unsupported expert width {d} (supported: 2, 3, 4, 5, 6, 8)", .{eb});
        return error.UnsupportedHintWidth;
    }
}

const PlePlan = struct {
    ple_cache_bytes: u64 = 0,
    ple_raw_bytes: u64 = 0,
    ple_resident_eligible: bool = false,
};

fn planPleForConfig(
    allocator: Allocator,
    model_dir: []const u8,
    idx: *const ckpt.CheckpointIndex,
    prefix: []const u8,
    cfg: config.Config,
    ple_cache_mb: u32,
    refusal: ?*model_weights.Refusal,
) LoadError!PlePlan {
    var out: PlePlan = .{};
    if (!cfg.has_ple) return out;
    const ple_li: u32 = cfg.ple_layer_idx orelse 1;
    var lb_own: [256]u8 = undefined;
    const own_base = std.fmt.bufPrint(&lb_own, "{s}.layers.{d}", .{ prefix, ple_li }) catch return error.MissingPleTable;
    const ple_n_heads = ple_storage.expectedPleHeadCount(cfg);
    if (try mw.planWrappedPleTableAnyForConfig(idx, own_base, cfg, refusal)) |plan| {
        _ = try ple_storage.validatePleRowWidth(plan.format, plan.row_bytes, cfg.hidden_size, ple_n_heads, refusal);
        const cp = try ple_storage.PleRowCache.planForTable(plan.format, plan.row_bytes, plan.total_rows, plan.table.nbytes(), ple_cache_mb);
        out.ple_cache_bytes = cp.allocated_bytes;
        out.ple_raw_bytes = plan.table.nbytes();
        out.ple_resident_eligible = (plan.format != .q4_g32);
        return out;
    }
    var ext_idx = (try openExternalPleIndex(allocator, model_dir, cfg, refusal)) orelse {
        setMissingPleRefusal(allocator, model_dir, cfg, refusal);
        return error.MissingPleTable;
    };
    defer ext_idx.deinit();
    var lb_ext: [256]u8 = undefined;
    const ext_prefixes = [_][]const u8{ prefix, "model.language_model", "language_model.model", "model" };
    for (ext_prefixes) |epfx| {
        const lbase = std.fmt.bufPrint(&lb_ext, "{s}.layers.{d}", .{ epfx, ple_li }) catch continue;
        if (try mw.planWrappedPleTableAnyForConfig(&ext_idx, lbase, cfg, refusal)) |plan| {
            _ = try ple_storage.validatePleRowWidth(plan.format, plan.row_bytes, cfg.hidden_size, ple_n_heads, refusal);
            const cp = try ple_storage.PleRowCache.planForTable(plan.format, plan.row_bytes, plan.total_rows, plan.table.nbytes(), ple_cache_mb);
            out.ple_cache_bytes = cp.allocated_bytes;
            out.ple_raw_bytes = plan.table.nbytes();
            out.ple_resident_eligible = (plan.format != .q4_g32);
            return out;
        }
    }
    setMissingPleRefusal(allocator, model_dir, cfg, refusal);
    return error.MissingPleTable;
}

/// Plans exact GPU weight bytes & validates EVERY tensor shape/dtype BEFORE GPU allocation.
pub fn planWeights(
    allocator: Allocator,
    model_dir: []const u8,
    cfg: config.Config,
    ple_cache_mb: u32,
    refusal: ?*model_weights.Refusal,
) LoadError!HintPlanSummary {
    try validateSupportedWidths(cfg, refusal);

    var idx = try ckpt.indexCheckpointDir(allocator, model_dir);
    defer idx.deinit();

    const prefix = try detectPrefix(&idx);
    var eb_buf: [160]u8 = undefined;
    const emb_name = std.fmt.bufPrint(&eb_buf, "{s}.embed_tokens.weight", .{prefix}) catch return error.MissingHintTensor;
    const emb = try requireTensor(&idx, emb_name, refusal);
    try checkDType(emb.entry, "BF16", emb_name, refusal);
    try checkShape(emb.entry, &.{ cfg.vocab_size, cfg.hidden_size }, emb_name, refusal);

    var sink: Sink = .{
        .allocator = allocator,
        .idx = &idx,
        .refusal = refusal,
    };

    var lb: [256]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const lbase = std.fmt.bufPrint(&lb, "{s}.layers.{d}", .{ prefix, li }) catch return error.MissingHintTensor;
        _ = try walkLayer(&sink, lbase, cfg.isFullAttnLayer(@intCast(li)), cfg.isPleLayer(@intCast(li)), cfg.hint8.trunk_bits, cfg.hint8.expert_bits);
    }

    const fhc_base = std.fmt.bufPrint(&lb, "{s}.hyper_connection_mixer", .{prefix}) catch return error.MissingHintTensor;
    _ = try walkHc(&sink, fhc_base, cfg.hint8.trunk_bits, false);
    _ = try sink.upload2DHint("lm_head", cfg.vocab_size, cfg.hidden_size, cfg.hint8.trunk_bits);
    const mtp_opt = try walkMtp(&sink);

    const ple_plan = try planPleForConfig(allocator, model_dir, &idx, prefix, cfg, ple_cache_mb, refusal);

    return .{
        .gpu_weight_bytes = alignUp(sink.cursor),
        .host_embed_bytes = emb.entry.byteLen(),
        .ple_cache_bytes = ple_plan.ple_cache_bytes,
        .ple_raw_bytes = ple_plan.ple_raw_bytes,
        .ple_resident_eligible = ple_plan.ple_resident_eligible,
        .has_ple = cfg.has_ple,
        .has_mtp = mtp_opt != null,
        .trunk_bits = cfg.hint8.trunk_bits,
        .expert_bits = cfg.hint8.expert_bits,
        .prefix = prefix,
    };
}

/// Loads all HINT2–8 tensors into a single GPU `weights_arena` (`embed_tokens` host-resident,
/// PLE via `PleResidentTable` when `use_ple_resident` else `PleDiskTable`), enforcing exact shape/dtype/norm checks and `max_gpu_bytes`.
pub fn loadWeights(
    allocator: Allocator,
    ctx: *qs.Context,
    model_dir: []const u8,
    cfg: config.Config,
    ple_cache_mb: u32,
    use_ple_resident: bool,
    max_gpu_bytes: u64,
    ple_hash_opt: ?*ple_hash.NgramHash,
    refusal: ?*model_weights.Refusal,
) LoadError!RdnaHintWeights {
    const plan = try planWeights(allocator, model_dir, cfg, ple_cache_mb, refusal);
    if (max_gpu_bytes > 0 and plan.gpu_weight_bytes > max_gpu_bytes) {
        model_weights.Refusal.setOpt(
            refusal,
            "HINT{d}-E{d} weights require {d:.2} GiB GPU VRAM (budget {d:.2} GiB)",
            .{
                plan.trunk_bits,
                plan.expert_bits,
                @as(f64, @floatFromInt(plan.gpu_weight_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(max_gpu_bytes)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
        return error.MemoryBudgetExceeded;
    }

    var own_idx = try ckpt.indexCheckpointDir(allocator, model_dir);
    errdefer own_idx.deinit();

    const prefix = try detectPrefix(&own_idx);
    const norm_conv: config.NormConvention = if (cfg.norm_convention != .unknown)
        cfg.norm_convention
    else
        model_weights.resolveNormConvention(&own_idx, prefix, cfg) catch return error.AmbiguousNormConvention;
    if (norm_conv == .unknown) return error.AmbiguousNormConvention;

    // 1. Read-only mmap embed_tokens BF16 [vocab, hidden] (0 B GPU VRAM, 0 B anonymous heap).
    var eb_buf: [160]u8 = undefined;
    const emb_name = std.fmt.bufPrint(&eb_buf, "{s}.embed_tokens.weight", .{prefix}) catch return error.MissingHintTensor;
    const emb = try requireTensor(&own_idx, emb_name, refusal);
    const emb_byte_len: u64 = @as(u64, cfg.vocab_size) * @as(u64, cfg.hidden_size) * 2;
    var embed_map = blk: {
        var sh_file = try own_idx.openShard(emb.shard_index);
        defer sh_file.close();
        var mapped = sh_file.mapReadOnly(true) catch return error.ShardReadFailed;
        errdefer mapped.deinit();
        try own_idx.requireUnchanged(emb.shard_index, &sh_file);
        break :blk mapped;
    };
    errdefer embed_map.deinit();
    const emb_map_bytes = embed_map.bytes();
    if (emb.file_offset > emb_map_bytes.len or emb_byte_len > emb_map_bytes.len - emb.file_offset) {
        return error.ShardReadFailed;
    }
    const embed_bf16_bytes = emb_map_bytes[@intCast(emb.file_offset) .. @intCast(emb.file_offset + emb_byte_len)];

    // 2. Allocate single GPU weights arena and stream tensors cleanly.
    var arena = try memory_plan.createArena(ctx, .weights, plan.gpu_weight_bytes, refusal);
    errdefer arena.deinit();

    const stage = try allocator.alloc(u8, STREAM_CHUNK_BYTES);
    defer allocator.free(stage);

    var sink: Sink = .{
        .allocator = allocator,
        .idx = &own_idx,
        .arena = &arena,
        .queue = ctx.queue,
        .stage = stage,
        .norm_convention = norm_conv,
        .refusal = refusal,
    };

    const layers = try allocator.alloc(RdnaHintLayerWeights, cfg.num_hidden_layers);
    errdefer allocator.free(layers);

    var lb: [256]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const lbase = std.fmt.bufPrint(&lb, "{s}.layers.{d}", .{ prefix, li }) catch return error.MissingHintTensor;
        layers[li] = try walkLayer(&sink, lbase, cfg.isFullAttnLayer(@intCast(li)), cfg.isPleLayer(@intCast(li)), cfg.hint8.trunk_bits, cfg.hint8.expert_bits);
    }

    const fhc_base = std.fmt.bufPrint(&lb, "{s}.hyper_connection_mixer", .{prefix}) catch return error.MissingHintTensor;
    const fhc = try walkHc(&sink, fhc_base, cfg.hint8.trunk_bits, false);
    const lm_head = try sink.upload2DHint("lm_head", cfg.vocab_size, cfg.hidden_size, cfg.hint8.trunk_bits);
    const mtp_opt = try walkMtp(&sink);

    std.debug.assert(alignUp(sink.cursor) == plan.gpu_weight_bytes);

    // 3. Open PLE table (resident compressed host table when budget permits; otherwise PleDiskTable)
    //    & apply checkpoint hash overrides.
    var ple_disk: ?*ple_storage.PleDiskTable = null;
    errdefer if (ple_disk) |pd| pd.destroy();
    var ple_resident: ?PleResidentTable = null;
    errdefer if (ple_resident) |*pr| pr.deinit();
    var ple_ext_idx: ?ckpt.CheckpointIndex = null;
    errdefer if (ple_ext_idx) |*ix| ix.deinit();
    var keep_own_idx: ?ckpt.CheckpointIndex = null;
    if (cfg.has_ple) {
        var total_rows: u64 = 0;
        if (use_ple_resident and plan.ple_resident_eligible) {
            ple_resident = try openPleResidentTable(allocator, model_dir, &own_idx, prefix, cfg, refusal);
            total_rows = ple_resident.?.total_rows;
        } else {
            const opened = try openPleDiskTable(allocator, model_dir, &own_idx, prefix, cfg, ple_cache_mb, refusal);
            ple_disk = opened.disk;
            ple_ext_idx = opened.ext_idx;
            total_rows = opened.disk.total_rows;
        }
        if (ple_hash_opt) |nh| {
            const ple_li: u32 = cfg.ple_layer_idx orelse 1;
            var lb_p: [256]u8 = undefined;
            const own_base = std.fmt.bufPrint(&lb_p, "{s}.layers.{d}", .{ prefix, ple_li }) catch return error.MissingPleTable;
            try model_weights.maybeOverridePleHash(&own_idx, own_base, nh, refusal);
            try model_weights.requirePleHashInTable(nh, total_rows, refusal);
        }
        if (ple_resident != null or ple_ext_idx != null) {
            own_idx.deinit();
        } else {
            keep_own_idx = own_idx;
        }
    } else {
        own_idx.deinit();
    }

    return .{
        .allocator = allocator,
        .arena = arena,
        .gpu_bytes = plan.gpu_weight_bytes,
        .embed_bf16_map = embed_map,
        .embed_bf16_bytes = embed_bf16_bytes,
        .vocab_size = cfg.vocab_size,
        .hidden_size = cfg.hidden_size,
        .trunk_bits = cfg.hint8.trunk_bits,
        .expert_bits = cfg.hint8.expert_bits,
        .norm_convention = norm_conv,
        .final_hc_norm_off = fhc.hc_norm_off,
        .final_hc_dn = fhc.hc_dn,
        .final_hc_up = fhc.hc_up,
        .lm_head = lm_head,
        .layers = layers,
        .mtp = mtp_opt,
        .ple_disk = ple_disk,
        .ple_resident = ple_resident,
        .ple_ext_index = ple_ext_idx,
        .ple_own_index = keep_own_idx,
    };
}

// ---------------------------------------------------------------------------
// GPU-free synthetic header-only SafeTensors unit tests (N4 & P4)
// ---------------------------------------------------------------------------

const TestTensorSpec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
};

fn testElemBytes(dtype: []const u8) u64 {
    if (std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "F16")) return 2;
    if (std.mem.eql(u8, dtype, "I8") or std.mem.eql(u8, dtype, "U8")) return 1;
    if (std.mem.eql(u8, dtype, "I64") or std.mem.eql(u8, dtype, "U64")) return 8;
    return 4;
}

fn writeSyntheticSafeTensorsHeader(
    alloc: Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    filename: []const u8,
    specs: []const TestTensorSpec,
) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    try buf.appendNTimes(alloc, 0, 8);
    try buf.append(alloc, '{');
    var off: u64 = 0;
    for (specs, 0..) |sp, i| {
        if (i > 0) try buf.append(alloc, ',');
        var nbytes: u64 = testElemBytes(sp.dtype);
        for (sp.shape) |d| nbytes *= d;
        const end = off + nbytes;
        try buf.print(alloc, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ sp.name, sp.dtype });
        for (sp.shape, 0..) |d, di| {
            if (di > 0) try buf.append(alloc, ',');
            try buf.print(alloc, "{d}", .{d});
        }
        try buf.print(alloc, "],\"data_offsets\":[{d},{d}]}}", .{ off, end });
        off = end;
    }
    try buf.append(alloc, '}');
    std.mem.writeInt(u64, buf.items[0..8], buf.items.len - 8, .little);
    var file = try dir.createFile(io, filename, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, buf.items);
    try file.setLength(io, buf.items.len + off);
}

const SynthHintOpts = struct {
    trunk_bits: u8 = 8,
    expert_bits: u8 = 4,
    swap_expert_scales: bool = false,
    old_block_major_mscales: bool = false,
    hint8_extra_mscales_2d: bool = false,
    hint8_extra_mscales_3d: bool = false,
    bad_q_norm_dtype: bool = false,
    include_mtp: bool = false,
};

fn buildSynthHintPack(alloc: Allocator, dir: std.Io.Dir, io: std.Io, opts: SynthHintOpts) !config.Config {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    var specs: std.ArrayList(TestTensorSpec) = .empty;
    const add = struct {
        fn f(al: Allocator, list: *std.ArrayList(TestTensorSpec), name: []const u8, dtype: []const u8, shape: []const u64) !void {
            try list.append(al, .{
                .name = try al.dupe(u8, name),
                .dtype = dtype,
                .shape = try al.dupe(u64, shape),
            });
        }
    }.f;

    const add2D = struct {
        fn f(
            al: Allocator,
            list: *std.ArrayList(TestTensorSpec),
            base: []const u8,
            n: u64,
            k: u64,
            bits: u8,
            o: SynthHintOpts,
        ) !void {
            const n_blk = k / 256;
            const w_name = try std.fmt.allocPrint(al, "{s}.weight", .{base});
            const m_name = try std.fmt.allocPrint(al, "{s}.mscales", .{base});
            const s_name = try std.fmt.allocPrint(al, "{s}.scales", .{base});
            if (bits == 8) {
                try add(al, list, w_name, "I8", &.{ n, k });
                if (k == 256) {
                    try add(al, list, s_name, "F32", &.{n});
                } else {
                    try add(al, list, s_name, "F32", &.{ n_blk, n });
                }
                if (o.hint8_extra_mscales_2d) {
                    try add(al, list, m_name, "U8", &.{ n, n_blk * 16 });
                }
            } else {
                const sp = hint_v2.specForBits(bits).?;
                try add(al, list, w_name, "U8", &.{ n, n_blk * sp.block_bytes });
                if (o.old_block_major_mscales) {
                    try add(al, list, m_name, "U8", &.{ n_blk, n, sp.mscales_block_bytes });
                } else {
                    try add(al, list, m_name, "U8", &.{ n, n_blk * sp.mscales_block_bytes });
                }
                try add(al, list, s_name, "F32", &.{ n_blk, n });
            }
        }
    }.f;

    const add3D = struct {
        fn f(
            al: Allocator,
            list: *std.ArrayList(TestTensorSpec),
            base: []const u8,
            e: u64,
            n: u64,
            k: u64,
            bits: u8,
            o: SynthHintOpts,
        ) !void {
            const n_blk = k / 256;
            const w_name = try std.fmt.allocPrint(al, "{s}.weight", .{base});
            const m_name = try std.fmt.allocPrint(al, "{s}.mscales", .{base});
            const s_name = try std.fmt.allocPrint(al, "{s}.scales", .{base});
            if (o.swap_expert_scales) {
                try add(al, list, s_name, "F32", &.{ e, n_blk, n });
            } else {
                try add(al, list, s_name, "F32", &.{ e, n, n_blk });
            }
            if (bits == 8) {
                try add(al, list, w_name, "I8", &.{ e, n, k });
                if (o.hint8_extra_mscales_3d) {
                    try add(al, list, m_name, "U8", &.{ e, n, n_blk * 16 });
                }
            } else {
                const sp = hint_v2.specForBits(bits).?;
                try add(al, list, w_name, "U8", &.{ e, n, n_blk * sp.block_bytes });
                try add(al, list, m_name, "U8", &.{ e, n, n_blk * sp.mscales_block_bytes });
            }
        }
    }.f;

    const addHc = struct {
        fn f(
            al: Allocator,
            list: *std.ArrayList(TestTensorSpec),
            base: []const u8,
            bits: u8,
            with_inject: bool,
            o: SynthHintOpts,
        ) !void {
            try add(al, list, try std.fmt.allocPrint(al, "{s}.hc_norm.weight", .{base}), "BF16", &.{8192});
            try add2D(al, list, try std.fmt.allocPrint(al, "{s}.input_mix_weight_down", .{base}), 256, 8192, bits, o);
            try add2D(al, list, try std.fmt.allocPrint(al, "{s}.input_mix_weight_up", .{base}), 8192, 256, bits, o);
            if (with_inject) {
                try add(al, list, try std.fmt.allocPrint(al, "{s}.block_inject_weight.weight", .{base}), "BF16", &.{ 4, 8192 });
            }
        }
    }.f;

    const addLayer = struct {
        fn f(
            al: Allocator,
            list: *std.ArrayList(TestTensorSpec),
            lb: []const u8,
            is_full: bool,
            tb: u8,
            eb: u8,
            o: SynthHintOpts,
        ) !void {
            try addHc(al, list, try std.fmt.allocPrint(al, "{s}.attn_hyper_connection", .{lb}), tb, true, o);
            if (is_full) {
                try add2D(al, list, try std.fmt.allocPrint(al, "{s}.self_attn.q_proj", .{lb}), 8192, 2048, tb, o);
                try add2D(al, list, try std.fmt.allocPrint(al, "{s}.self_attn.k_proj", .{lb}), 512, 2048, tb, o);
                try add2D(al, list, try std.fmt.allocPrint(al, "{s}.self_attn.v_proj", .{lb}), 512, 2048, tb, o);
                try add2D(al, list, try std.fmt.allocPrint(al, "{s}.self_attn.o_proj", .{lb}), 2048, 4096, tb, o);
                try add2D(al, list, try std.fmt.allocPrint(al, "{s}.self_attn.indexer.index_qk_proj", .{lb}), 640, 2048, tb, o);
                try add(al, list, try std.fmt.allocPrint(al, "{s}.self_attn.q_norm.weight", .{lb}), if (o.bad_q_norm_dtype) "F32" else "BF16", &.{256});
                try add(al, list, try std.fmt.allocPrint(al, "{s}.self_attn.k_norm.weight", .{lb}), "BF16", &.{256});
                try add(al, list, try std.fmt.allocPrint(al, "{s}.self_attn.indexer.q_layernorm.weight", .{lb}), "BF16", &.{128});
                try add(al, list, try std.fmt.allocPrint(al, "{s}.self_attn.indexer.k_layernorm.weight", .{lb}), "BF16", &.{128});
            } else {
                try add2D(al, list, try std.fmt.allocPrint(al, "{s}.linear_attn.in_proj_qkv", .{lb}), 8192, 2048, tb, o);
                try add2D(al, list, try std.fmt.allocPrint(al, "{s}.linear_attn.in_proj_z", .{lb}), 4096, 2048, tb, o);
                try add2D(al, list, try std.fmt.allocPrint(al, "{s}.linear_attn.out_proj", .{lb}), 2048, 4096, tb, o);
                try add(al, list, try std.fmt.allocPrint(al, "{s}.linear_attn.in_proj_a.weight", .{lb}), "BF16", &.{ 32, 2048 });
                try add(al, list, try std.fmt.allocPrint(al, "{s}.linear_attn.in_proj_b.weight", .{lb}), "BF16", &.{ 32, 2048 });
                try add(al, list, try std.fmt.allocPrint(al, "{s}.linear_attn.conv1d.weight", .{lb}), "BF16", &.{ 8192, 1, 4 });
                try add(al, list, try std.fmt.allocPrint(al, "{s}.linear_attn.A_log", .{lb}), "F32", &.{32});
                try add(al, list, try std.fmt.allocPrint(al, "{s}.linear_attn.dt_bias", .{lb}), "BF16", &.{32});
                try add(al, list, try std.fmt.allocPrint(al, "{s}.linear_attn.norm.weight", .{lb}), "BF16", &.{128});
            }
            try addHc(al, list, try std.fmt.allocPrint(al, "{s}.mlp_hyper_connection", .{lb}), tb, true, o);
            try add(al, list, try std.fmt.allocPrint(al, "{s}.mlp.gate.weight", .{lb}), "BF16", &.{ 256, 2048 });
            try add3D(al, list, try std.fmt.allocPrint(al, "{s}.mlp.experts.gate_up_proj", .{lb}), 256, 1024, 2048, eb, o);
            try add3D(al, list, try std.fmt.allocPrint(al, "{s}.mlp.experts.down_proj", .{lb}), 256, 2048, 512, eb, o);
            try add2D(al, list, try std.fmt.allocPrint(al, "{s}.mlp.shared_expert.gate_proj", .{lb}), 512, 2048, tb, o);
            try add2D(al, list, try std.fmt.allocPrint(al, "{s}.mlp.shared_expert.up_proj", .{lb}), 512, 2048, tb, o);
            try add2D(al, list, try std.fmt.allocPrint(al, "{s}.mlp.shared_expert.down_proj", .{lb}), 2048, 512, tb, o);
            try add(al, list, try std.fmt.allocPrint(al, "{s}.mlp.shared_expert_gate.weight", .{lb}), "BF16", &.{ 1, 2048 });
        }
    }.f;

    var cfg: config.Config = .{};
    cfg.vocab_size = 512;
    cfg.hidden_size = 2048;
    cfg.num_hidden_layers = 4;
    cfg.full_attention_interval = 4;
    cfg.has_ple = false;
    cfg.hint8.enabled = true;
    cfg.hint8.trunk_bits = opts.trunk_bits;
    cfg.hint8.expert_bits = opts.expert_bits;

    const pfx = "model.language_model";
    try add(a, &specs, pfx ++ ".embed_tokens.weight", "BF16", &.{ cfg.vocab_size, cfg.hidden_size });
    for (0..cfg.num_hidden_layers) |li| {
        const lb = try std.fmt.allocPrint(a, "{s}.layers.{d}", .{ pfx, li });
        try addLayer(a, &specs, lb, cfg.isFullAttnLayer(@intCast(li)), opts.trunk_bits, opts.expert_bits, opts);
    }
    try addHc(a, &specs, pfx ++ ".hyper_connection_mixer", opts.trunk_bits, false, opts);
    try add2D(a, &specs, "lm_head", cfg.vocab_size, cfg.hidden_size, opts.trunk_bits, opts);
    if (opts.include_mtp) {
        const clean_mtp: SynthHintOpts = .{ .trunk_bits = 8, .expert_bits = 8 };
        try add(a, &specs, "mtp.pre_fc_norm_embedding.weight", "BF16", &.{2048});
        try add(a, &specs, "mtp.pre_fc_norm_hidden.weight", "BF16", &.{8192});
        try add2D(a, &specs, "mtp.fc_embedding", 2048, 2048, 8, clean_mtp);
        try add2D(a, &specs, "mtp.fc_hidden", 2048, 2048, 8, clean_mtp);
        try addHc(a, &specs, "mtp.hyper_connection_mixer", 8, false, clean_mtp);
        try addLayer(a, &specs, "mtp.layers.0", true, 8, 8, clean_mtp);
    }

    try writeSyntheticSafeTensorsHeader(alloc, dir, io, "model.safetensors", specs.items);
    return cfg;
}

test "rdna_hint_weights: header-only pack planner accepts valid packs and refuses malformed layouts (N4/P4)" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = t.io;

    // 1. Valid HINT8-E8 (plain HINT8 expert scales [E, N, K/256] + 1-D K=256 scales) + MTP
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const cfg = try buildSynthHintPack(alloc, tmp.dir, io, .{ .trunk_bits = 8, .expert_bits = 8, .include_mtp = true });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        var refusal: model_weights.Refusal = .{};
        const sum = try planWeights(alloc, dir_path, cfg, 256, &refusal);
        try t.expectEqual(@as(u8, 8), sum.trunk_bits);
        try t.expectEqual(@as(u8, 8), sum.expert_bits);
        try t.expect(sum.has_mtp);
        try t.expect(sum.gpu_weight_bytes > 0);
    }

    // 2. Valid HINT4-E2 (-RM-V2 mscales + G8M5 20B expert mscales)
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const cfg = try buildSynthHintPack(alloc, tmp.dir, io, .{ .trunk_bits = 4, .expert_bits = 2 });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        const sum = try planWeights(alloc, dir_path, cfg, 256, null);
        try t.expectEqual(@as(u8, 4), sum.trunk_bits);
        try t.expectEqual(@as(u8, 2), sum.expert_bits);
    }

    // 3. Swapped expert scales [E, K/256, N] refused
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const cfg = try buildSynthHintPack(alloc, tmp.dir, io, .{ .trunk_bits = 8, .expert_bits = 4, .swap_expert_scales = true });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        var refusal: model_weights.Refusal = .{};
        try t.expectError(error.InvalidHintTensorShape, planWeights(alloc, dir_path, cfg, 256, &refusal));
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "gate_up_proj.scales") != null);
    }

    // 4. Legacy block-major 2D mscales [K/256, N, 16] refused
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const cfg = try buildSynthHintPack(alloc, tmp.dir, io, .{ .trunk_bits = 4, .expert_bits = 4, .old_block_major_mscales = true });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        try t.expectError(error.InvalidHintTensorShape, planWeights(alloc, dir_path, cfg, 256, null));
    }

    // 5. HINT8 with unexpected .mscales (2D trunk & 3D expert) refused
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const cfg = try buildSynthHintPack(alloc, tmp.dir, io, .{ .trunk_bits = 8, .expert_bits = 8, .hint8_extra_mscales_2d = true });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        var refusal: model_weights.Refusal = .{};
        try t.expectError(error.InvalidHintTensorShape, planWeights(alloc, dir_path, cfg, 256, &refusal));
        try t.expect(std.mem.indexOf(u8, refusal.slice(), ".mscales") != null);
    }
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const cfg = try buildSynthHintPack(alloc, tmp.dir, io, .{ .trunk_bits = 8, .expert_bits = 8, .hint8_extra_mscales_3d = true });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        var refusal: model_weights.Refusal = .{};
        try t.expectError(error.InvalidHintTensorShape, planWeights(alloc, dir_path, cfg, 256, &refusal));
        try t.expect(std.mem.indexOf(u8, refusal.slice(), ".mscales") != null);
    }

    // 6. Unsupported widths refused cleanly
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var cfg: config.Config = .{};
        cfg.hint8.enabled = true;
        cfg.hint8.trunk_bits = 3;
        cfg.hint8.expert_bits = 4;
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        try t.expectError(error.UnsupportedHintWidth, planWeights(alloc, dir_path, cfg, 256, null));
        cfg.hint8.trunk_bits = 8;
        cfg.hint8.expert_bits = 7;
        try t.expectError(error.UnsupportedHintWidth, planWeights(alloc, dir_path, cfg, 256, null));
    }

    // 7. P4: Refusal text for q_norm has exact sliced tensor name with zero NUL/garbage padding
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const cfg = try buildSynthHintPack(alloc, tmp.dir, io, .{ .trunk_bits = 8, .expert_bits = 4, .bad_q_norm_dtype = true });
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        var refusal: model_weights.Refusal = .{};
        try t.expectError(error.InvalidHintTensorDType, planWeights(alloc, dir_path, cfg, 256, &refusal));
        const msg = refusal.slice();
        try t.expect(std.mem.indexOf(u8, msg, "'model.language_model.layers.3.self_attn.q_norm.weight': expected dtype BF16, got F32") != null);
        try t.expect(std.mem.indexOfScalar(u8, msg, 0) == null);
    }

    // 8. HINT4L (`hint4l-g16`) experts refused by name on `rdna_hint`, while HINT4v2 (`hint4v2-g16-m8` with `is_hint4l_experts=true`) passes width check
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var cfg: config.Config = .{};
        cfg.hint8.enabled = true;
        cfg.hint8.trunk_bits = 8;
        cfg.hint8.expert_bits = 4;
        cfg.hint8.is_hint4l_experts = true;
        cfg.hint8.expert_format = .hint4l_g16;
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
        defer alloc.free(dir_path);
        var refusal: model_weights.Refusal = .{};
        try t.expectError(error.UnsupportedHintWidth, planWeights(alloc, dir_path, cfg, 256, &refusal));
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "hint4l-g16") != null);

        cfg.hint8.expert_format = .hint4v2_s16d16;
        try validateSupportedWidths(cfg, &refusal);
    }
}

test "rdna_hint_weights: PleResidentTable matches PleDiskTable 0-ULP on <=32 and >32 token prompts" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const n_heads: usize = 4;
    const head_dim: usize = 16;
    const rows_per_head: usize = 32;
    const total_rows: usize = n_heads * rows_per_head;
    const row_bytes: usize = head_dim * 2; // BF16
    const data_bytes: usize = total_rows * row_bytes;

    // Build deterministic BF16 table tensor in a minimal safetensors file.
    const hdr = std.fmt.comptimePrint(
        "{{\"model.language_model.layers.1.ple.ple_embedding.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ total_rows, head_dim, data_bytes },
    );
    var file_buf = try alloc.alloc(u8, 8 + hdr.len + data_bytes);
    defer alloc.free(file_buf);
    std.mem.writeInt(u64, file_buf[0..8], hdr.len, .little);
    @memcpy(file_buf[8 .. 8 + hdr.len], hdr);
    const raw_bf16 = std.mem.bytesAsSlice(u16, file_buf[8 + hdr.len ..]);
    var prng = std.Random.DefaultPrng.init(0x51E0_2026);
    for (raw_bf16) |*w| {
        const f: f32 = (prng.random().float(f32) - 0.5) * 4.0;
        w.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_buf });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    var idx = try ckpt.indexCheckpointDir(alloc, dir_path);
    defer idx.deinit();

    var cfg: config.Config = .{};
    cfg.hidden_size = @intCast(n_heads * head_dim);
    cfg.has_ple = true;
    cfg.ple_layer_idx = 1;
    cfg.ple = .{
        .ngram_size = 3,
        .heads_per_ngram = 2,
        .ngram_vocab_size_base = rows_per_head,
        .divisible_by = 1,
    };

    var nh: ple_hash.NgramHash = .{
        .ngram_size = 3,
        .heads_per_ngram = 2,
        .n_heads = n_heads,
        .eos = 999,
        .multipliers = .{ 1_000_003, 1_000_033, 1_000_037, 0, 0, 0, 0, 0 },
        .total_rows = total_rows,
    };
    for (0..n_heads) |h| {
        nh.vocab[h] = @intCast(rows_per_head);
        nh.offsets[h] = @intCast(h * rows_per_head);
    }

    const lbase = "model.language_model.layers.1";
    const plan = (try mw.planWrappedPleTableAnyForConfig(&idx, lbase, cfg, null)).?;
    const cache_plan = try ple_storage.PleRowCache.planForTable(plan.format, plan.row_bytes, plan.total_rows, plan.table.nbytes(), 16);
    var disk = try ple_storage.PleDiskTable.createWithPlanForConfig(alloc, &idx, lbase, null, cache_plan, cfg);
    defer disk.destroy();

    var resident = try loadPleResidentFromIndex(alloc, &idx, lbase, cfg, null);
    defer resident.deinit();

    // Undersized output buffer fails closed with PleRowWidthMismatch.
    var small_out: [8]f32 = @splat(0);
    try t.expectError(
        error.PleRowWidthMismatch,
        resident.gatherLinearF32(&nh, .{ 0, 0, 0, 0, 0, 0, 0, 0 }, &.{1}, small_out[0..]),
    );

    // Row width must fit hidden_size and is checked at open: reject both narrower and wider tables.
    var cfg_narrow = cfg;
    cfg_narrow.hidden_size = @intCast(n_heads * (head_dim * 2));
    try t.expectError(error.PleRowWidthMismatch, loadPleResidentFromIndex(alloc, &idx, lbase, cfg_narrow, null));

    var cfg_wide = cfg;
    cfg_wide.hidden_size = @intCast(n_heads * (head_dim / 2));
    try t.expectError(error.PleRowWidthMismatch, loadPleResidentFromIndex(alloc, &idx, lbase, cfg_wide, null));

    const prev_ctx: [ple_hash.MAX_NGRAM_SIZE]u32 = .{ 42, 137, 0, 0, 0, 0, 0, 0 };
    for ([_]usize{ 12, 97 }) |n_tok| {
        const toks = try alloc.alloc(u32, n_tok);
        defer alloc.free(toks);
        for (toks, 0..) |*tk, i| tk.* = @intCast((i * 73 + 19) % 1024);

        const out_elems = n_tok * n_heads * head_dim;
        const disk_bf16 = try alloc.alloc(u16, out_elems);
        defer alloc.free(disk_bf16);
        const res_f32 = try alloc.alloc(f32, out_elems);
        defer alloc.free(res_f32);

        try disk.gatherLinear(&nh, prev_ctx, toks, head_dim, disk_bf16);
        try resident.gatherLinearF32(&nh, prev_ctx, toks, res_f32);

        for (disk_bf16, res_f32) |b16, got_f32| {
            const want_bits: u32 = @as(u32, b16) << 16;
            const got_bits: u32 = @bitCast(got_f32);
            try t.expectEqual(want_bits, got_bits);
        }
    }
}

test "rdna_hint_weights: external PLE loader handles missing, damaged, empty/no-table, and wrong SHA-256 (#540)" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var root_tmp = t.tmpDir(.{});
    defer root_tmp.cleanup();
    try root_tmp.dir.createDirPath(io, "pack");

    // Write a minimal valid safetensors file with no PLE tensors inside `pack/`.
    const hdr = "{\"dummy\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var st_buf: [8 + hdr.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, st_buf[0..8], hdr.len, .little);
    @memcpy(st_buf[8..][0..hdr.len], hdr);
    try root_tmp.dir.writeFile(io, .{ .sub_path = "pack/model.safetensors", .data = &st_buf });

    const root_dir = try root_tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root_dir);
    const model_dir = try std.fs.path.join(alloc, &.{ root_dir, "pack" });
    defer alloc.free(model_dir);

    var idx = try ckpt.indexCheckpointDir(alloc, model_dir);
    defer idx.deinit();

    // 1. Table missing (sibling directory configured, pinned HINT4 repo, absent on disk).
    var cfg: config.Config = .{};
    cfg.has_ple = true;
    cfg.ple_layer_idx = 1;
    const dir_name = "Qwen4-35B-A3B-NGRAM-HINT4";
    @memcpy(cfg.ple_table_dir_buf[0..dir_name.len], dir_name);
    cfg.ple_table_dir_len = dir_name.len;
    const repo_name = load_policy.PINNED_NGRAM_HINT4_REPO;
    @memcpy(cfg.ple_table_repo_buf[0..repo_name.len], repo_name);
    cfg.ple_table_repo_len = repo_name.len;

    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.MissingPleTable,
            planPleForConfig(alloc, model_dir, &idx, "model.language_model", cfg, 256, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "hf download ") != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "qpk add -g ") != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "MLX_SERVE_QWEN4_NGRAM_TABLE") == null);
    }

    // 2. Folder without a table:
    //    (a) empty sibling folder (no safetensors) -> MissingPleTable with "cannot be used" (NOT "not found").
    try root_tmp.dir.createDirPath(io, dir_name);
    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.MissingPleTable,
            planPleForConfig(alloc, model_dir, &idx, "model.language_model", cfg, 256, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "cannot be used") != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "not found") == null);
    }
    //    (b) sibling folder with valid safetensors but no PLE shards -> MissingPleTable naming next step.
    try root_tmp.dir.writeFile(io, .{ .sub_path = dir_name ++ "/model.safetensors", .data = &st_buf });
    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.MissingPleTable,
            planPleForConfig(alloc, model_dir, &idx, "model.language_model", cfg, 256, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "hf download ") != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "MLX_SERVE_QWEN4_NGRAM_TABLE") == null);
    }

    // 3. Table damaged (corrupt safetensors inside sibling folder) -> PleTableUnreadable, NOT "not found".
    try root_tmp.dir.writeFile(io, .{ .sub_path = dir_name ++ "/model.safetensors", .data = "corrupt" });
    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.PleTableUnreadable,
            planPleForConfig(alloc, model_dir, &idx, "model.language_model", cfg, 256, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "cannot be used") != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "not found") == null);
    }
    // Restore valid dummy safetensors for SHA-256 checks.
    try root_tmp.dir.writeFile(io, .{ .sub_path = dir_name ++ "/model.safetensors", .data = &st_buf });

    // 4. Wrong SHA-256 / missing manifest when config declares ple_ngram_table.sha256 -> PleTableDigestMismatch.
    var cfg_sha = cfg;
    const want_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    @memcpy(cfg_sha.ple_table_sha256_buf[0..want_sha.len], want_sha);
    cfg_sha.has_ple_table_sha256 = true;
    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.PleTableDigestMismatch,
            planPleForConfig(alloc, model_dir, &idx, "model.language_model", cfg_sha, 256, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "missing ple_ngram_table.json") != null);
    }
    try root_tmp.dir.writeFile(io, .{ .sub_path = dir_name ++ "/ple_ngram_table.json", .data = "{\"wrong\":true}" });
    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.PleTableDigestMismatch,
            planPleForConfig(alloc, model_dir, &idx, "model.language_model", cfg_sha, 256, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "sha256 mismatch") != null);
    }

    // 4b. Unopenable/damaged path inside model_dir (e.g. regular file at `pack/<dir>`) MUST fail closed
    //     with PleTableUnreadable ("cannot be opened") rather than silently falling back to beside.
    try root_tmp.dir.writeFile(io, .{ .sub_path = "pack/" ++ dir_name, .data = "not a directory" });
    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.PleTableUnreadable,
            planPleForConfig(alloc, model_dir, &idx, "model.language_model", cfg, 256, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "cannot be opened") != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "not found") == null);
    }
    try root_tmp.dir.deleteFile(io, "pack/" ++ dir_name);

    // 5. No ple_table_dir declared in config.json -> MissingPleTable naming pack, no Metal env var.
    var cfg_nodir = cfg;
    cfg_nodir.ple_table_dir_len = 0;
    cfg_nodir.ple_table_repo_len = 0;
    {
        var refusal: model_weights.Refusal = .{};
        try t.expectError(
            error.MissingPleTable,
            planPleForConfig(alloc, model_dir, &idx, "model.language_model", cfg_nodir, 256, &refusal),
        );
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "Qwen4-35B-A3B-NGRAM-HINT4") != null);
        try t.expect(std.mem.indexOf(u8, refusal.slice(), "MLX_SERVE_QWEN4_NGRAM_TABLE") == null);
    }
}
