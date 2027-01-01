// SPDX-License-Identifier: Apache-2.0
//! Index of a Basalt model file (`.basalt`), for the CUDA executor (`routes/cuda`).
//!
//! The format is Basalt's own (https://github.com/jesdga95/basalt, `include/basalt/core/model_format.hpp`,
//! read at v0.11.0). The file starts with a header and a table of named sections. This module finds every
//! tensor of a Qwen4 pack by its llama.cpp name and checks its range. It reads no tensor data.
//!
//! Two tables hold the tensors. `int8` has the projections and the output head as int8 rows, from the sections
//! `dense_i8` and `head_i8`. `tensors` has the rest: norms, gates and BF16 matrices from `dense`, E4M3 rows
//! from `hc_fp8`, embedding and n-gram table from `gguf`. The indexer's q and k are in both, as BF16 and as
//! int8 rows. The routed experts are in `experts`, one blob each.

const std = @import("std");
const Allocator = std.mem.Allocator;

const MAGIC = "BASALTMF";
const HEADER_BYTES = 64 << 10;
const SECTION_ALIGN = 2 << 20;
const MAX_SECTIONS = (HEADER_BYTES - @sizeOf(FileHeader)) / @sizeOf(SectionEntry);
/// NVFP4 in the expert layout: E2M1 codes, one UE4M3 scale per 16 values.
const EXPERT_NVFP4 = 40;

pub const Error = error{ OutOfMemory, InvalidPack, UnsupportedPack, ReadFailed };

const FileHeader = extern struct {
    magic: [8]u8,
    version: u32,
    n_sections: u32,
    file_bytes: u64,
    part: u8,
    extra_parts: u8,
    reserved: [6]u8,
    pack_id: [32]u8,
};
const SectionEntry = extern struct {
    name: [64]u8,
    offset: u64,
    bytes: u64,
    sha256: [32]u8,
    part: u8,
    reserved: [15]u8,
};
comptime {
    std.debug.assert(@sizeOf(FileHeader) == 64);
    std.debug.assert(@sizeOf(SectionEntry) == 128);
}

/// A byte range of the file.
pub const Range = struct { offset: u64, bytes: u64 };

pub const Form = enum {
    f32,
    f16,
    bf16,
    /// Codes `[rows][cols]`, then one FP32 scale for each row in `scales`.
    int8_rows,
    /// E4M3 codes `[rows][cols]`, then one BF16 scale for each row in `scales`.
    fp8_rows,
    /// GGML blocks of 32 values.
    q8_0,
    iq4_nl,

    fn bytesFor(form: Form, values: u64) ?u64 {
        return switch (form) {
            .f32 => std.math.mul(u64, values, 4) catch null,
            .f16, .bf16 => std.math.mul(u64, values, 2) catch null,
            .int8_rows, .fp8_rows => values,
            .q8_0 => if (values % 32 == 0) std.math.mul(u64, values / 32, 34) catch null else null,
            .iq4_nl => if (values % 32 == 0) std.math.mul(u64, values / 32, 18) catch null else null,
        };
    }
};

pub const Tensor = struct {
    form: Form,
    /// Values next to each other in memory.
    cols: u64,
    rows: u64,
    data: Range,
    /// Only for `int8_rows` and `fp8_rows`.
    scales: ?Range = null,
};

/// The routed experts of one layer: `count` blobs of `blob_bytes`, one after the other.
pub const ExpertLayer = struct { offset: u64, blob_bytes: u64 };

pub const Table = std.StringHashMapUnmanaged(Tensor);

pub const PleConsts = struct {
    mult: [3]u64 = @splat(0),
    vocab: [16]u64 = @splat(0),
    offset: [16]u64 = @splat(0),
    eos: i32 = 248044,
    present: bool = false,
};

pub const MtpPack = struct {
    dense: Range,
    tensors: Table = .empty,
    experts: Range,
    draft_vocab: ?Range = null,
};

pub const ValidatedScaledTensor = struct {
    data: Range,
    scales: Range,
};

pub const ValidatedHcBlock = struct {
    norm: Range,
    down: ValidatedScaledTensor,
    up: ValidatedScaledTensor,
    inject: Range = .{ .offset = 0, .bytes = 0 },
};

pub const ValidatedQsaLayer = struct {
    attn_q: ValidatedScaledTensor,
    attn_k: ValidatedScaledTensor,
    attn_v: ValidatedScaledTensor,
    attn_output: ValidatedScaledTensor,
    attn_q_norm: Range,
    attn_k_norm: Range,
    idx_q_proj: Range,
    idx_k_proj: Range,
    idx_q_i8: ?ValidatedScaledTensor,
    idx_k_i8: ?ValidatedScaledTensor,
    idx_q_norm: Range,
    idx_k_norm: Range,
};

pub const ValidatedGdnLayer = struct {
    attn_qkv: ValidatedScaledTensor,
    attn_gate: ValidatedScaledTensor,
    ssm_out: ValidatedScaledTensor,
    ssm_conv1d: Range,
    ssm_alpha: Range,
    ssm_beta: Range,
    ssm_dt_bias: Range,
    ssm_a: Range,
    ssm_norm: Range,
};

pub const ValidatedLayer = struct {
    is_qsa: bool,
    hc_attn: ValidatedHcBlock,
    hc_ffn: ValidatedHcBlock,
    attn: union(enum) {
        qsa: ValidatedQsaLayer,
        gdn: ValidatedGdnLayer,
    },
    router: Range,
    shexp_gate_inp: Range,
    shexp_gate: ValidatedScaledTensor,
    shexp_up: ValidatedScaledTensor,
    shexp_down: ValidatedScaledTensor,
};

pub const ValidatedMtpPack = struct {
    dense: Range,
    experts: Range,
    draft_vocab: ?Range,
    fc_embedding: Range,
    fc_hidden: Range,
    pre_fc_norm_embedding: Range,
    pre_fc_norm_hidden: Range,
    attn_hc: ValidatedHcBlock,
    mlp_hc: ValidatedHcBlock,
    mixer_hc: ValidatedHcBlock,
    q_proj: Range,
    k_proj: Range,
    v_proj: Range,
    o_proj: Range,
    q_norm: Range,
    k_norm: Range,
    router: Range,
    shexp_gate: Range,
    shexp_up: Range,
    shexp_down: Range,
    shexp_gate_inp: Range,
};

/// Reads the index of a pack and checks everything that the CUDA executor uses. This is the only way to the place of a
/// tensor: the tables by name are private, so a tensor that nobody checked cannot be read.
pub fn open(gpa: Allocator, source: anytype, why: *Why) Error!ValidatedQwen4Pack {
    var pack = try Pack.open(gpa, source, why);
    defer pack.deinit();
    return pack.validateQwen4Pack(why);
}

/// The checked places of all tensors, as absolute ranges of the file. It owns no memory.
pub const ValidatedQwen4Pack = struct {
    sec_dense: Range,
    sec_dense_i8: Range,
    sec_hc_fp8: Range,
    sec_head_i8: Range,
    sec_experts: Range,
    sec_gguf: Range,
    expert_blob_bytes: u64,
    token_embd: Tensor,
    ple_table: Tensor,
    ple: PleConsts,
    output_head: ValidatedScaledTensor,
    output_hc: ValidatedHcBlock,
    ple_key: Range,
    ple_value: Range,
    ple_norm_key: Range,
    ple_norm_query: Range,
    ple_norm_conv: Range,
    ple_conv1d: Range,
    layers: [QWEN4_NUM_LAYERS]ValidatedLayer,
    mtp: ?ValidatedMtpPack,
    dflash2: ?ValidatedDFlash2Pack = null,

    /// What the memory plan counts for the weights.
    pub fn sectionBytes(self: *const ValidatedQwen4Pack) SectionBytes {
        var bytes: SectionBytes = .{
            .dense = self.sec_dense.bytes,
            .dense_i8 = self.sec_dense_i8.bytes,
            .hc_fp8 = self.sec_hc_fp8.bytes,
            .head_i8 = self.sec_head_i8.bytes,
            .experts = self.sec_experts.bytes,
            .emb = self.token_embd.data.bytes,
            .ple = self.ple_table.data.bytes,
        };
        if (self.mtp) |m| {
            bytes.mtp_dense = m.dense.bytes;
            // The drafter loads only the experts, not what may follow them.
            bytes.mtp_experts = @as(u64, QWEN4_NUM_EXPERTS) * QWEN4_MTP_Q2_BLOB_BYTES;
            if (m.draft_vocab) |dv| bytes.mtp_draft_vocab = dv.bytes;
        }
        return bytes;
    }
};

pub const ValidatedDFlash2Layer = struct {
    input_ln: Tensor,
    post_ln: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    conv_a_base: Tensor,
    conv_a_proj: Tensor,
    conv_f_base: Tensor,
    conv_f_proj: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
};

pub const ValidatedDFlash2Pack = struct {
    section: Range,
    draft_vocab: ?Range = null,
    layers: u32,
    block: u32,
    mask_token_id: i32,
    target_layers: [5]u32,
    window: u32,
    causal: bool,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    ff: u32,
    rope_theta: f32,
    eps: f32,
    conv_group: u32,
    rank: u32,
    top_k: u32,
    pred_codebook: Tensor,
    succ_codebook: Tensor,
    fc: Tensor,
    hidden_norm: Tensor,
    final_norm: Tensor,
    sel_h_proj: Tensor,
    layer_weights: [5]ValidatedDFlash2Layer,
};

pub const DFlash2Pack = struct {
    section: Range,
    draft_vocab: ?Range = null,
    layers: u32,
    block: u32,
    mask_token_id: i32,
    target_layers: []const u32,
    window: u32,
    causal: bool,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    ff: u32,
    rope_theta: f32,
    eps: f32,
    conv_group: u32,
    rank: u32,
    top_k: u32,
    tensors: Table = .empty,
};

/// Exact byte sizes of the loaded `.basalt` sections used by single-owner CUDA memory planning.
pub const SectionBytes = struct {
    dense: u64,
    dense_i8: u64,
    hc_fp8: u64,
    head_i8: u64,
    experts: u64,
    emb: u64,
    ple: u64,
    mtp_dense: u64 = 0,
    mtp_experts: u64 = 0,
    mtp_draft_vocab: u64 = 0,
};

pub const QWEN4_NUM_LAYERS: usize = 40;
pub const QWEN4_NUM_EXPERTS: u32 = 256;
pub const QWEN4_EXPERT_BLOB_BYTES: u64 = 1_769_488;
pub const QWEN4_MTP_Q2_BLOB_BYTES: u64 = 884_736;
pub const QWEN4_VOCAB_SIZE: u64 = 248_320;
pub const QWEN4_HIDDEN_SIZE: u64 = 2048;
pub const QWEN4_HC_DIM: u64 = 8192;
pub const QWEN4_HC_LR: u64 = 256;
pub const QWEN4_PLE_HEAD_DIM: u64 = 128;
/// Rows the drafter adds to the draft vocabulary for tokens of the context.
pub const QWEN4_DRAFT_CTX_ROWS: usize = 512;

const Pack = struct {
    arena: std.heap.ArenaAllocator,
    sections: std.StringHashMapUnmanaged(Range) = .empty,
    tensors: Table = .empty,
    int8: Table = .empty,
    experts: []const ExpertLayer = &.{},
    experts_per_layer: u32 = 0,
    ple: PleConsts = .{},
    mtp: ?MtpPack = null,
    dflash2: ?DFlash2Pack = null,

    pub fn deinit(self: *Pack) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// `source` has `fn size(source) u64` and `fn readAt(source, offset: u64, dst: []u8) !void`, as
    /// `pack_fs.Shard` does. `why` gets a message for `InvalidPack` and `UnsupportedPack`.
    pub fn open(gpa: Allocator, source: anytype, why: *Why) Error!Pack {
        var pack: Pack = .{ .arena = .init(gpa) };
        errdefer pack.arena.deinit();
        try pack.readSections(source, why);
        try pack.readDense(source, why);
        try pack.readExperts(source, why);
        try pack.readMeta(source, why);
        try pack.readMtp(source, why);
        return pack;
    }

    fn readSections(self: *Pack, source: anytype, why: *Why) Error!void {
        const a = self.arena.allocator();
        const size: u64 = source.size();
        if (size < HEADER_BYTES) return why.invalid("the file is smaller than its header", .{});
        const head = try a.alloc(u8, HEADER_BYTES);
        try read(source, 0, head, why);
        const h = std.mem.bytesToValue(FileHeader, head[0..@sizeOf(FileHeader)]);
        if (!std.mem.eql(u8, &h.magic, MAGIC)) return why.invalid("not a Basalt model file", .{});
        if (h.version != 2 and h.version != 3) return why.unsupported("file version {d}; versions 2 and 3 are supported", .{h.version});
        if (h.part != 0 or h.extra_parts != 0) return why.unsupported("a pack in more than one file", .{});
        if (h.file_bytes != size) return why.invalid("the header says {d} bytes, the file has {d}", .{ h.file_bytes, size });
        if (h.n_sections > MAX_SECTIONS) return why.invalid("{d} sections do not fit in the header", .{h.n_sections});
        for (0..h.n_sections) |i| {
            const at = @sizeOf(FileHeader) + i * @sizeOf(SectionEntry);
            const e = std.mem.bytesToValue(SectionEntry, head[at..][0..@sizeOf(SectionEntry)]);
            const end = std.mem.indexOfScalar(u8, &e.name, 0) orelse return why.invalid("section {d} has a name without an end", .{i});
            const name = try a.dupe(u8, e.name[0..end]);
            if (e.offset % SECTION_ALIGN != 0 or e.offset < HEADER_BYTES or !fits(size, e.offset, e.bytes))
                return why.invalid("section '{s}' is outside the file", .{name});
            const slot = try self.sections.getOrPut(a, name);
            if (slot.found_existing) return why.invalid("two sections are named '{s}'", .{name});
            slot.value_ptr.* = .{ .offset = e.offset, .bytes = e.bytes };
        }
    }

    fn section(self: *const Pack, name: []const u8, why: *Why) Error!Range {
        return self.sections.get(name) orelse why.invalid("section '{s}' is missing", .{name});
    }

    fn text(self: *Pack, source: anytype, name: []const u8, max: u64, why: *Why) Error![]u8 {
        const r = try self.section(name, why);
        if (r.bytes > max) return why.invalid("section '{s}' has {d} bytes, more than {d}", .{ name, r.bytes, max });
        const bytes = try self.arena.allocator().alloc(u8, @intCast(r.bytes));
        try read(source, r.offset, bytes, why);
        return bytes;
    }

    /// Rows of `dense.index`: name, file, kind, offset, bytes, two loader columns, ne0, ne1, and more. The data of a
    /// row of kind 0 is in another section.
    fn readDense(self: *Pack, source: anytype, why: *Why) Error!void {
        const pool = try self.section("dense", why);
        const index = try self.text(source, "dense.index", 16 << 20, why);
        var lines = std.mem.tokenizeAny(u8, index, "\r\n\x00");
        const first = lines.next() orelse "";
        if (!std.mem.eql(u8, first, "# dense index v3")) return why.unsupported("dense index '{s}'", .{first});
        while (lines.next()) |line| {
            if (line[0] == '#') continue;
            var words = std.mem.tokenizeScalar(u8, line, ' ');
            const name = words.next() orelse continue;
            var n: [8]u64 = undefined;
            for (&n) |*v| v.* = std.fmt.parseInt(u64, words.next() orelse "", 10) catch
                return why.invalid("dense index row '{s}'", .{name});
            const file, const kind, const offset, const bytes, _, _, const cols, const ne1 = n;
            if (file != 0) return why.unsupported("tensor '{s}' is in file {d} of the pack", .{ name, file });
            const form: Form = switch (kind) {
                0 => if (bytes == 0) continue else return why.unsupported("tensor '{s}' is stored in planes", .{name}),
                2 => .f32,
                4 => .bf16,
                5 => .f16,
                else => return why.unsupported("tensor '{s}' has storage kind {d}", .{ name, kind }),
            };
            try self.add(&self.tensors, name, form, cols, @max(ne1, 1), pool, offset, bytes, null, why);
        }
    }

    fn readExperts(self: *Pack, source: anytype, why: *Why) Error!void {
        const pool = try self.section("experts", why);
        const layout = try self.text(source, "experts.layout", 1 << 20, why);
        var lines = std.mem.tokenizeAny(u8, layout, "\r\n\x00");
        const first = lines.next() orelse "";
        if (!std.mem.startsWith(u8, first, "# experts v6: ")) return why.unsupported("expert layout '{s}'", .{first});
        const key = "n_expert ";
        const at = std.mem.indexOf(u8, first, key) orelse return why.invalid("the expert layout has no expert count", .{});
        const digits = first[at + key.len ..];
        const end = std.mem.indexOfNone(u8, digits, "0123456789") orelse digits.len;
        self.experts_per_layer = std.fmt.parseInt(u32, digits[0..end], 10) catch 0;
        if (self.experts_per_layer == 0) return why.invalid("the expert layout has no expert count", .{});

        const a = self.arena.allocator();
        var layers: std.ArrayListUnmanaged(ExpertLayer) = .empty;
        while (lines.next()) |line| {
            var words = std.mem.tokenizeScalar(u8, line, ' ');
            var n: [5]u64 = undefined;
            const layer = words.next() orelse continue;
            n[0] = std.fmt.parseInt(u64, layer, 10) catch return why.invalid("expert layout row '{s}'", .{line});
            for (n[1..]) |*v| v.* = std.fmt.parseInt(u64, words.next() orelse "", 10) catch
                return why.invalid("expert layout row '{s}'", .{line});
            if (n[0] != layers.items.len) return why.invalid("expert layer {d} is out of order", .{n[0]});
            if (n[1] != EXPERT_NVFP4 or n[2] != EXPERT_NVFP4)
                return why.unsupported("the experts of layer {d} have types {d} and {d}; only NVFP4 is supported", .{ n[0], n[1], n[2] });
            const all = std.math.mul(u64, n[4], self.experts_per_layer) catch std.math.maxInt(u64);
            if (n[4] == 0 or !fits(pool.bytes, n[3], all)) return why.invalid("the experts of layer {d} are outside their section", .{n[0]});
            try layers.append(a, .{ .offset = pool.offset + n[3], .blob_bytes = n[4] });
        }
        if (layers.items.len == 0) return why.invalid("the expert layout has no layers", .{});
        self.experts = layers.items;
    }

    const Meta = struct {
        const I8 = struct { offset: u64, in: u64, out: u64, scales_offset: u64 };
        const Fp8 = struct { rows: u64, cols: u64, codes: u64, scales: u64 };
        const Gguf = struct { type_id: u32, shape: []const u64, bytes: u64, offset: u64 };
        const GgufKv = struct {
            @"qwen4exp.ple.layer_multipliers": ?[]const u64 = null,
            @"qwen4exp.ple.head_vocab_sizes": ?[]const u64 = null,
            @"qwen4exp.ple.head_offsets": ?[]const u64 = null,
            @"qwen4exp.ple.eos_token_id": ?i64 = null,
        };
        const Df2Tensor = struct { shape: []const u64, offset: u64, bytes: u64, type: []const u8 };
        const Df2 = struct {
            section: []const u8 = "dflash2",
            layers: u32,
            block: u32,
            mask_token_id: i32,
            target_layers: []const u32,
            window: u32,
            causal: bool = true,
            heads: u32,
            kv_heads: u32,
            head_dim: u32,
            ff: u32,
            rope_theta: f64,
            eps: f64,
            conv_group: u32,
            rank: u32,
            top_k: u32,
            tensors: std.json.ArrayHashMap(Df2Tensor),
        };
        dense_i8: struct { tensors: std.json.ArrayHashMap(I8) },
        hc_fp8: struct { tensors: std.json.ArrayHashMap(Fp8) },
        head_i8: struct { in: u64, out: u64, scales_offset: u64 },
        tensors: std.json.ArrayHashMap(Gguf),
        gguf_kv: ?GgufKv = null,
        dflash2: ?Df2 = null,
    };

    fn readMeta(self: *Pack, source: anytype, why: *Why) Error!void {
        const json = try self.text(source, "meta", 64 << 20, why);
        const meta = std.json.parseFromSliceLeaky(Meta, self.arena.allocator(), std.mem.trimEnd(u8, json, "\x00"), .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return why.unsupported("the metadata has no usable tables of int8, FP8 and GGUF tensors ({s})", .{@errorName(err)}),
        };
        const i8_pool = try self.section("dense_i8", why);
        var i8s = meta.dense_i8.tensors.map.iterator();
        while (i8s.next()) |e| {
            const t = e.value_ptr.*;
            try self.add(&self.int8, e.key_ptr.*, .int8_rows, t.in, t.out, i8_pool, t.offset, null, t.scales_offset, why);
        }
        const fp8_pool = try self.section("hc_fp8", why);
        var fp8s = meta.hc_fp8.tensors.map.iterator();
        while (fp8s.next()) |e| {
            const t = e.value_ptr.*;
            try self.add(&self.tensors, e.key_ptr.*, .fp8_rows, t.cols, t.rows, fp8_pool, t.codes, null, t.scales, why);
        }
        const head = meta.head_i8;
        try self.add(&self.int8, "output.weight", .int8_rows, head.in, head.out, try self.section("head_i8", why), 0, null, head.scales_offset, why);
        const gguf = try self.section("gguf", why);
        var ggufs = meta.tensors.map.iterator();
        while (ggufs.next()) |e| {
            const t = e.value_ptr.*;
            const form: Form = switch (t.type_id) {
                8 => .q8_0,
                20 => .iq4_nl,
                else => return why.unsupported("tensor '{s}' has GGML type {d}", .{ e.key_ptr.*, t.type_id }),
            };
            if (t.shape.len != 2) return why.unsupported("tensor '{s}' has {d} dimensions", .{ e.key_ptr.*, t.shape.len });
            try self.add(&self.tensors, e.key_ptr.*, form, t.shape[0], t.shape[1], gguf, t.offset, t.bytes, null, why);
        }
        if (meta.gguf_kv) |kv| {
            const has_any = kv.@"qwen4exp.ple.layer_multipliers" != null or
                kv.@"qwen4exp.ple.head_vocab_sizes" != null or
                kv.@"qwen4exp.ple.head_offsets" != null or
                kv.@"qwen4exp.ple.eos_token_id" != null;
            if (has_any) {
                const m = kv.@"qwen4exp.ple.layer_multipliers" orelse return why.invalid("PLE metadata missing layer_multipliers", .{});
                const v = kv.@"qwen4exp.ple.head_vocab_sizes" orelse return why.invalid("PLE metadata missing head_vocab_sizes", .{});
                const o = kv.@"qwen4exp.ple.head_offsets" orelse return why.invalid("PLE metadata missing head_offsets", .{});
                if (m.len != 3 or v.len != 16 or o.len != 16) {
                    return why.invalid("PLE metadata array lengths ({d}/{d}/{d}) must be 3/16/16", .{ m.len, v.len, o.len });
                }
                for (0..16) |h| {
                    if (v[h] == 0) return why.invalid("PLE head {d} has vocab 0", .{h});
                    const end_row = std.math.add(u64, o[h], v[h]) catch
                        return why.invalid("PLE head {d} offset+vocab overflows u64", .{h});
                    if (end_row > std.math.maxInt(u32)) {
                        return why.invalid("PLE head {d} offset+vocab ({d}) exceeds u32 max", .{ h, end_row });
                    }
                }
                if (kv.@"qwen4exp.ple.eos_token_id") |eos| {
                    if (eos < 0 or eos > std.math.maxInt(i32)) {
                        return why.invalid("PLE eos_token_id {d} out of i32 range", .{eos});
                    }
                    self.ple.eos = @intCast(eos);
                }
                @memcpy(&self.ple.mult, m[0..3]);
                @memcpy(&self.ple.vocab, v[0..16]);
                @memcpy(&self.ple.offset, o[0..16]);
                self.ple.present = true;
            }
        }
        if (meta.dflash2) |df| {
            if (self.sections.get(df.section)) |df_sec| {
                const a = self.arena.allocator();
                var dpack: DFlash2Pack = .{
                    .section = df_sec,
                    .draft_vocab = self.sections.get("mtp/draft_vocab"),
                    .layers = df.layers,
                    .block = df.block,
                    .mask_token_id = df.mask_token_id,
                    .target_layers = try a.dupe(u32, df.target_layers),
                    .window = df.window,
                    .causal = df.causal,
                    .heads = df.heads,
                    .kv_heads = df.kv_heads,
                    .head_dim = df.head_dim,
                    .ff = df.ff,
                    .rope_theta = @floatCast(df.rope_theta),
                    .eps = @floatCast(df.eps),
                    .conv_group = df.conv_group,
                    .rank = df.rank,
                    .top_k = df.top_k,
                };
                var dit = df.tensors.map.iterator();
                while (dit.next()) |e| {
                    const t = e.value_ptr.*;
                    const form: Form = if (std.mem.eql(u8, t.type, "BF16"))
                        .bf16
                    else if (std.mem.eql(u8, t.type, "Q8_0"))
                        .q8_0
                    else if (std.mem.eql(u8, t.type, "F32"))
                        .f32
                    else if (std.mem.eql(u8, t.type, "F16"))
                        .f16
                    else
                        return why.unsupported("dflash2 tensor '{s}' has type '{s}'", .{ e.key_ptr.*, t.type });
                    var rows: u64 = 1;
                    var cols: u64 = 1;
                    if (t.shape.len == 1) {
                        cols = t.shape[0];
                    } else if (t.shape.len == 2) {
                        rows = t.shape[0];
                        cols = t.shape[1];
                    } else if (t.shape.len == 3) {
                        rows = t.shape[0] * t.shape[1];
                        cols = t.shape[2];
                    } else {
                        return why.unsupported("dflash2 tensor '{s}' has {d} dims", .{ e.key_ptr.*, t.shape.len });
                    }
                    try self.add(&dpack.tensors, e.key_ptr.*, form, cols, rows, df_sec, t.offset, t.bytes, null, why);
                }
                self.dflash2 = dpack;
            }
        }
    }

    fn checkRangeInSection(sec: Range, r: Range) bool {
        return r.offset >= sec.offset and fits(sec.bytes, r.offset - sec.offset, r.bytes);
    }

    fn requireTensor(
        table: *const Table,
        sec: Range,
        name: []const u8,
        form: Form,
        cols: u64,
        rows: u64,
        need_scales: bool,
        why: *Why,
    ) Error!Tensor {
        const t = table.get(name) orelse return why.invalid("missing required tensor '{s}'", .{name});
        if (t.form != form) {
            return why.invalid("tensor '{s}' has form {s}, expected {s}", .{ name, @tagName(t.form), @tagName(form) });
        }
        if (t.cols != cols or t.rows != rows) {
            return why.invalid("tensor '{s}' has shape {d}x{d}, expected {d}x{d}", .{ name, t.rows, t.cols, rows, cols });
        }
        if (!checkRangeInSection(sec, t.data)) {
            return why.invalid("tensor '{s}' data is outside its expected section", .{name});
        }
        if (need_scales) {
            const sc = t.scales orelse return why.invalid("tensor '{s}' is missing scales", .{name});
            if (!checkRangeInSection(sec, sc)) {
                return why.invalid("tensor '{s}' scales are outside its expected section", .{name});
            }
        }
        return t;
    }

    fn toScaled(t: Tensor) ValidatedScaledTensor {
        return .{ .data = t.data, .scales = t.scales.? };
    }

    /// Single-owner load-time validator for Qwen4-35B-A3B NVFP4 `.basalt` packs.
    /// Checks every tensor's form, shape, and section bounds, contiguous uniform expert layout,
    /// PLE table bounds (`vocab > 0`, `offset + vocab <= table_rows`, `0 <= eos < vocab`), and
    /// optional MTP tensors fail-closed, returning the typed `ValidatedQwen4Pack` table.
    pub fn validateQwen4Pack(self: *const Pack, why: *Why) Error!ValidatedQwen4Pack {
        const s_dense = try self.section("dense", why);
        const s_i8 = try self.section("dense_i8", why);
        const s_hc = try self.section("hc_fp8", why);
        const s_head = try self.section("head_i8", why);
        const s_exp = try self.section("experts", why);
        const s_gguf = try self.section("gguf", why);

        // 1. Expert layout: exactly 40 layers x 256 NVFP4 experts, uniform 1,769,488 B, contiguous with zero padding.
        if (self.experts.len != QWEN4_NUM_LAYERS) {
            return why.invalid("expert layout has {d} layers, expected {d}", .{ self.experts.len, QWEN4_NUM_LAYERS });
        }
        if (self.experts_per_layer != QWEN4_NUM_EXPERTS) {
            return why.invalid("expert layout has {d} experts/layer, expected {d}", .{ self.experts_per_layer, QWEN4_NUM_EXPERTS });
        }
        const layer_stride: u64 = @as(u64, QWEN4_NUM_EXPERTS) * QWEN4_EXPERT_BLOB_BYTES;
        const expected_total_exp: u64 = @as(u64, QWEN4_NUM_LAYERS) * layer_stride;
        if (s_exp.bytes < expected_total_exp) {
            return why.invalid("experts section has {d} bytes, expected at least {d}", .{ s_exp.bytes, expected_total_exp });
        }
        for (self.experts, 0..) |el, l| {
            if (el.blob_bytes != QWEN4_EXPERT_BLOB_BYTES) {
                return why.invalid("expert layer {d} has blob_bytes={d}, expected {d}", .{ l, el.blob_bytes, QWEN4_EXPERT_BLOB_BYTES });
            }
            const expected_off = s_exp.offset + @as(u64, l) * layer_stride;
            if (el.offset != expected_off) {
                return why.invalid("expert layer {d} offset {d} is not contiguous (expected {d})", .{ l, el.offset, expected_off });
            }
        }

        // 2. Embeddings & PLE n-gram table + PLE head bounds.
        const t_emb = try requireTensor(&self.tensors, s_gguf, "token_embd.weight", .q8_0, QWEN4_HIDDEN_SIZE, QWEN4_VOCAB_SIZE, false, why);
        if (!self.ple.present) return why.invalid("missing required PLE n-gram metadata", .{});
        if (self.ple.eos < 0 or @as(u64, @intCast(self.ple.eos)) >= QWEN4_VOCAB_SIZE) {
            return why.invalid("PLE eos_token_id {d} out of vocab range [0, {d})", .{ self.ple.eos, QWEN4_VOCAB_SIZE });
        }
        const t_ple = self.tensors.get("per_layer_token_embd.weight") orelse
            return why.invalid("missing required tensor 'per_layer_token_embd.weight'", .{});
        if (t_ple.form != .iq4_nl or t_ple.cols != QWEN4_PLE_HEAD_DIM or t_ple.rows == 0) {
            return why.invalid("tensor 'per_layer_token_embd.weight' has invalid form/shape {s} {d}x{d}", .{ @tagName(t_ple.form), t_ple.rows, t_ple.cols });
        }
        if (!checkRangeInSection(s_gguf, t_ple.data)) {
            return why.invalid("tensor 'per_layer_token_embd.weight' is outside 'gguf' section", .{});
        }
        for (0..16) |h| {
            const v = self.ple.vocab[h];
            const o = self.ple.offset[h];
            if (v == 0) return why.invalid("PLE head {d} has vocab 0", .{h});
            const end_row = std.math.add(u64, o, v) catch return why.invalid("PLE head {d} offset+vocab overflows u64", .{h});
            if (end_row > std.math.maxInt(u32)) return why.invalid("PLE head {d} offset+vocab exceeds u32 max", .{h});
            if (end_row > t_ple.rows) {
                return why.invalid("PLE head {d} range [{d}, {d}) exceeds table rows {d}", .{ h, o, end_row, t_ple.rows });
            }
        }

        // 3. Output head + output HC + layer 1 PLE weights.
        const output_head = toScaled(try requireTensor(&self.int8, s_head, "output.weight", .int8_rows, QWEN4_HIDDEN_SIZE, QWEN4_VOCAB_SIZE, true, why));
        const output_hc: ValidatedHcBlock = .{
            .norm = (try requireTensor(&self.tensors, s_dense, "output_hc_norm.weight", .f32, QWEN4_HC_DIM, 1, false, why)).data,
            .down = toScaled(try requireTensor(&self.tensors, s_hc, "output_hc_down.weight", .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true, why)),
            .up = toScaled(try requireTensor(&self.tensors, s_hc, "output_hc_up.weight", .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true, why)),
        };

        const ple_key = (try requireTensor(&self.tensors, s_dense, "blk.1.ple_key.weight", .bf16, QWEN4_HIDDEN_SIZE, QWEN4_HC_DIM, false, why)).data;
        const ple_value = (try requireTensor(&self.tensors, s_dense, "blk.1.ple_value.weight", .bf16, QWEN4_HIDDEN_SIZE, QWEN4_HIDDEN_SIZE, false, why)).data;
        const ple_norm_key = (try requireTensor(&self.tensors, s_dense, "blk.1.ple_norm_key.weight", .f32, QWEN4_HC_DIM, 1, false, why)).data;
        const ple_norm_query = (try requireTensor(&self.tensors, s_dense, "blk.1.ple_norm_query.weight", .f32, QWEN4_HC_DIM, 1, false, why)).data;
        const ple_norm_conv = (try requireTensor(&self.tensors, s_dense, "blk.1.ple_norm_conv.weight", .f32, QWEN4_HC_DIM, 1, false, why)).data;
        const ple_conv1d = (try requireTensor(&self.tensors, s_dense, "blk.1.ple_conv1d.weight", .f16, 4, QWEN4_HC_DIM, false, why)).data;

        // 4. All 40 transformer layers (30 GDN + 10 QSA).
        var layers: [QWEN4_NUM_LAYERS]ValidatedLayer = undefined;
        var nbuf: [128]u8 = undefined;
        const nm = struct {
            fn f(b: *[128]u8, l: usize, suffix: []const u8) []const u8 {
                return std.fmt.bufPrint(b, "blk.{d}.{s}", .{ l, suffix }) catch unreachable;
            }
        }.f;
        for (0..QWEN4_NUM_LAYERS) |l| {
            const hc_attn: ValidatedHcBlock = .{
                .norm = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "hc_attn_norm.weight"), .f32, QWEN4_HC_DIM, 1, false, why)).data,
                .down = toScaled(try requireTensor(&self.tensors, s_hc, nm(&nbuf, l, "hc_attn_down.weight"), .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true, why)),
                .up = toScaled(try requireTensor(&self.tensors, s_hc, nm(&nbuf, l, "hc_attn_up.weight"), .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true, why)),
                .inject = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "hc_attn_inject.weight"), .bf16, QWEN4_HC_DIM, 4, false, why)).data,
            };
            const hc_ffn: ValidatedHcBlock = .{
                .norm = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "hc_ffn_norm.weight"), .f32, QWEN4_HC_DIM, 1, false, why)).data,
                .down = toScaled(try requireTensor(&self.tensors, s_hc, nm(&nbuf, l, "hc_ffn_down.weight"), .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true, why)),
                .up = toScaled(try requireTensor(&self.tensors, s_hc, nm(&nbuf, l, "hc_ffn_up.weight"), .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true, why)),
                .inject = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "hc_ffn_inject.weight"), .bf16, QWEN4_HC_DIM, 4, false, why)).data,
            };

            const is_qsa = (l % 4 == 3);
            const attn_union: @FieldType(ValidatedLayer, "attn") = if (is_qsa) blk: {
                const attn_q = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "attn_q.weight"), .int8_rows, 2048, 8192, true, why));
                const attn_k = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "attn_k.weight"), .int8_rows, 2048, 512, true, why));
                const attn_v = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "attn_v.weight"), .int8_rows, 2048, 512, true, why));
                const attn_output = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "attn_output.weight"), .int8_rows, 4096, 2048, true, why));
                const attn_q_norm = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "attn_q_norm.weight"), .f32, 256, 1, false, why)).data;
                const attn_k_norm = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "attn_k_norm.weight"), .f32, 256, 1, false, why)).data;
                const idx_q_proj = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "indexer.q_proj.weight"), .bf16, 2048, 512, false, why)).data;
                const idx_k_proj = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "indexer.k_proj.weight"), .bf16, 2048, 128, false, why)).data;
                const iq_name = nm(&nbuf, l, "indexer.q_proj.weight");
                const idx_q_i8: ?ValidatedScaledTensor = if (self.int8.contains(iq_name))
                    toScaled(try requireTensor(&self.int8, s_i8, iq_name, .int8_rows, 2048, 512, true, why))
                else
                    null;
                const ik_name = nm(&nbuf, l, "indexer.k_proj.weight");
                const idx_k_i8: ?ValidatedScaledTensor = if (self.int8.contains(ik_name))
                    toScaled(try requireTensor(&self.int8, s_i8, ik_name, .int8_rows, 2048, 128, true, why))
                else
                    null;
                const idx_q_norm = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "indexer.q_norm.weight"), .f32, 128, 1, false, why)).data;
                const idx_k_norm = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "indexer.k_norm.weight"), .f32, 128, 1, false, why)).data;
                break :blk .{ .qsa = .{
                    .attn_q = attn_q,
                    .attn_k = attn_k,
                    .attn_v = attn_v,
                    .attn_output = attn_output,
                    .attn_q_norm = attn_q_norm,
                    .attn_k_norm = attn_k_norm,
                    .idx_q_proj = idx_q_proj,
                    .idx_k_proj = idx_k_proj,
                    .idx_q_i8 = idx_q_i8,
                    .idx_k_i8 = idx_k_i8,
                    .idx_q_norm = idx_q_norm,
                    .idx_k_norm = idx_k_norm,
                } };
            } else blk: {
                const attn_qkv = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "attn_qkv.weight"), .int8_rows, 2048, 8192, true, why));
                const attn_gate = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "attn_gate.weight"), .int8_rows, 2048, 4096, true, why));
                const ssm_out = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "ssm_out.weight"), .int8_rows, 4096, 2048, true, why));
                const ssm_conv1d = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "ssm_conv1d.weight"), .f32, 4, 8192, false, why)).data;
                const ssm_alpha = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "ssm_alpha.weight"), .bf16, 2048, 32, false, why)).data;
                const ssm_beta = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "ssm_beta.weight"), .bf16, 2048, 32, false, why)).data;
                const ssm_dt_bias = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "ssm_dt.bias"), .f32, 32, 1, false, why)).data;
                const ssm_a = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "ssm_a"), .f32, 32, 1, false, why)).data;
                const ssm_norm = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "ssm_norm.weight"), .f32, 128, 1, false, why)).data;
                break :blk .{ .gdn = .{
                    .attn_qkv = attn_qkv,
                    .attn_gate = attn_gate,
                    .ssm_out = ssm_out,
                    .ssm_conv1d = ssm_conv1d,
                    .ssm_alpha = ssm_alpha,
                    .ssm_beta = ssm_beta,
                    .ssm_dt_bias = ssm_dt_bias,
                    .ssm_a = ssm_a,
                    .ssm_norm = ssm_norm,
                } };
            };

            layers[l] = .{
                .is_qsa = is_qsa,
                .hc_attn = hc_attn,
                .hc_ffn = hc_ffn,
                .attn = attn_union,
                .router = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "ffn_gate_inp.weight"), .bf16, 2048, 256, false, why)).data,
                .shexp_gate_inp = (try requireTensor(&self.tensors, s_dense, nm(&nbuf, l, "ffn_gate_inp_shexp.weight"), .bf16, 2048, 1, false, why)).data,
                .shexp_gate = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "ffn_gate_shexp.weight"), .int8_rows, 2048, 512, true, why)),
                .shexp_up = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "ffn_up_shexp.weight"), .int8_rows, 2048, 512, true, why)),
                .shexp_down = toScaled(try requireTensor(&self.int8, s_i8, nm(&nbuf, l, "ffn_down_shexp.weight"), .int8_rows, 512, 2048, true, why)),
            };
        }

        // 5. Optional MTP drafter section (dense, experts, and 6 FP8 HC weights in `hc_fp8`).
        const v_mtp: ?ValidatedMtpPack = if (self.mtp) |mtp| blk: {
            const min_mtp_exp: u64 = @as(u64, QWEN4_NUM_EXPERTS) * QWEN4_MTP_Q2_BLOB_BYTES;
            if (mtp.experts.bytes < min_mtp_exp) {
                return why.invalid("mtp/experts has {d} bytes, expected at least {d}", .{ mtp.experts.bytes, min_mtp_exp });
            }
            if (mtp.draft_vocab) |dv| {
                const max_ids = QWEN4_VOCAB_SIZE - QWEN4_DRAFT_CTX_ROWS;
                if (dv.bytes == 0 or dv.bytes % 4 != 0 or dv.bytes / 4 > max_ids)
                    return why.invalid("section 'mtp/draft_vocab' has {d} bytes, expected 1 to {d} ids of 4 bytes", .{ dv.bytes, max_ids });
            }
            break :blk .{
                .dense = mtp.dense,
                .experts = mtp.experts,
                .draft_vocab = mtp.draft_vocab,
                .fc_embedding = (try requireTensor(&mtp.tensors, mtp.dense, "fc_embedding.weight", .q8_0, 2048, 2048, false, why)).data,
                .fc_hidden = (try requireTensor(&mtp.tensors, mtp.dense, "fc_hidden.weight", .q8_0, 2048, 2048, false, why)).data,
                .pre_fc_norm_embedding = (try requireTensor(&mtp.tensors, mtp.dense, "pre_fc_norm_embedding.weight", .f32, 2048, 1, false, why)).data,
                .pre_fc_norm_hidden = (try requireTensor(&mtp.tensors, mtp.dense, "pre_fc_norm_hidden.weight", .f32, 8192, 1, false, why)).data,
                .attn_hc = .{
                    .norm = (try requireTensor(&mtp.tensors, mtp.dense, "attn_hyper_connection.hc_norm.weight", .f32, 8192, 1, false, why)).data,
                    .down = toScaled(try requireTensor(&self.tensors, s_hc, "mtp.attn_hyper_connection.input_mix_weight_down.weight", .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true, why)),
                    .up = toScaled(try requireTensor(&self.tensors, s_hc, "mtp.attn_hyper_connection.input_mix_weight_up.weight", .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true, why)),
                    .inject = (try requireTensor(&mtp.tensors, mtp.dense, "attn_hyper_connection.block_inject_weight.weight", .bf16, 8192, 4, false, why)).data,
                },
                .mlp_hc = .{
                    .norm = (try requireTensor(&mtp.tensors, mtp.dense, "mlp_hyper_connection.hc_norm.weight", .f32, 8192, 1, false, why)).data,
                    .down = toScaled(try requireTensor(&self.tensors, s_hc, "mtp.mlp_hyper_connection.input_mix_weight_down.weight", .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true, why)),
                    .up = toScaled(try requireTensor(&self.tensors, s_hc, "mtp.mlp_hyper_connection.input_mix_weight_up.weight", .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true, why)),
                    .inject = (try requireTensor(&mtp.tensors, mtp.dense, "mlp_hyper_connection.block_inject_weight.weight", .bf16, 8192, 4, false, why)).data,
                },
                .mixer_hc = .{
                    .norm = (try requireTensor(&mtp.tensors, mtp.dense, "hyper_connection_mixer.hc_norm.weight", .f32, 8192, 1, false, why)).data,
                    .down = toScaled(try requireTensor(&self.tensors, s_hc, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true, why)),
                    .up = toScaled(try requireTensor(&self.tensors, s_hc, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true, why)),
                },
                .q_proj = (try requireTensor(&mtp.tensors, mtp.dense, "self_attn.q_proj.weight", .q8_0, 2048, 8192, false, why)).data,
                .k_proj = (try requireTensor(&mtp.tensors, mtp.dense, "self_attn.k_proj.weight", .q8_0, 2048, 512, false, why)).data,
                .v_proj = (try requireTensor(&mtp.tensors, mtp.dense, "self_attn.v_proj.weight", .q8_0, 2048, 512, false, why)).data,
                .o_proj = (try requireTensor(&mtp.tensors, mtp.dense, "self_attn.o_proj.weight", .q8_0, 4096, 2048, false, why)).data,
                .q_norm = (try requireTensor(&mtp.tensors, mtp.dense, "self_attn.q_norm.weight", .f32, 256, 1, false, why)).data,
                .k_norm = (try requireTensor(&mtp.tensors, mtp.dense, "self_attn.k_norm.weight", .f32, 256, 1, false, why)).data,
                .router = (try requireTensor(&mtp.tensors, mtp.dense, "mlp.gate.weight", .bf16, 2048, 256, false, why)).data,
                .shexp_gate = (try requireTensor(&mtp.tensors, mtp.dense, "mlp.shared_expert.gate_proj.weight", .q8_0, 2048, 512, false, why)).data,
                .shexp_up = (try requireTensor(&mtp.tensors, mtp.dense, "mlp.shared_expert.up_proj.weight", .q8_0, 2048, 512, false, why)).data,
                .shexp_down = (try requireTensor(&mtp.tensors, mtp.dense, "mlp.shared_expert.down_proj.weight", .q8_0, 512, 2048, false, why)).data,
                .shexp_gate_inp = (try requireTensor(&mtp.tensors, mtp.dense, "mlp.shared_expert_gate.weight", .bf16, 2048, 1, false, why)).data,
            };
        } else null;

        // 6. Optional DFlash2 5-layer block-parallel drafter section (flat validated tensors, no arena refs).
        const v_df2: ?ValidatedDFlash2Pack = if (self.dflash2) |df| blk_df2: {
            if (df.layers != 5) return why.unsupported("dflash2 layers={d}, expected 5", .{df.layers});
            if (df.target_layers.len != 5) return why.invalid("dflash2 target_layers len={d}, expected 5", .{df.target_layers.len});
            if (df.block != 8 or df.heads != 16 or df.kv_heads != 2 or df.head_dim != 128 or
                df.ff != 6144 or df.conv_group != 16 or df.rank != 256 or df.top_k != 16)
            {
                return why.unsupported(
                    "dflash2 geometry unsupported (block={d} heads={d} kv={d} hd={d} ff={d} cg={d} rank={d} top_k={d})",
                    .{ df.block, df.heads, df.kv_heads, df.head_dim, df.ff, df.conv_group, df.rank, df.top_k },
                );
            }
            if (df.window < 8 or df.window > 1_048_576) {
                return why.invalid("dflash2 window={d} out of supported range [8, 1048576]", .{df.window});
            }
            if (df.mask_token_id < 0 or @as(u64, @intCast(df.mask_token_id)) >= QWEN4_VOCAB_SIZE) {
                return why.invalid("dflash2 mask_token_id={d} out of vocab range [0, {d})", .{ df.mask_token_id, QWEN4_VOCAB_SIZE });
            }
            if (!std.math.isFinite(df.rope_theta) or df.rope_theta <= 0.0) {
                return why.invalid("dflash2 rope_theta={d} must be finite and positive", .{df.rope_theta});
            }
            if (!std.math.isFinite(df.eps) or df.eps <= 0.0) {
                return why.invalid("dflash2 eps={d} must be finite and positive", .{df.eps});
            }
            var tl: [5]u32 = undefined;
            for (df.target_layers[0..5], 0..) |layer_id, idx| {
                if (layer_id >= QWEN4_NUM_LAYERS) {
                    return why.invalid("dflash2 target_layers[{d}]={d} out of range [0, {d})", .{ idx, layer_id, QWEN4_NUM_LAYERS });
                }
                if (idx > 0 and layer_id <= tl[idx - 1]) {
                    return why.invalid("dflash2 target_layers must be strictly increasing", .{});
                }
                tl[idx] = layer_id;
            }
            const reqDf2 = struct {
                fn f(
                    tbl: *const Table,
                    sec: Range,
                    name: []const u8,
                    expected_form: ?Form,
                    expected_rows: u64,
                    expected_cols: u64,
                    w: *Why,
                ) Error!Tensor {
                    const t = tbl.get(name) orelse return w.invalid("dflash2 tensor '{s}' is missing", .{name});
                    if (expected_form) |ef| {
                        if (t.form != ef) return w.unsupported("dflash2 tensor '{s}' has form {s}, expected {s}", .{ name, @tagName(t.form), @tagName(ef) });
                    } else if (t.form != .bf16 and t.form != .f16) {
                        return w.unsupported("dflash2 tensor '{s}' has form {s}, expected bf16 or f16", .{ name, @tagName(t.form) });
                    }
                    if (t.rows != expected_rows or t.cols != expected_cols) {
                        return w.invalid("dflash2 tensor '{s}' has shape [{d}, {d}], expected [{d}, {d}]", .{ name, t.rows, t.cols, expected_rows, expected_cols });
                    }
                    if (!checkRangeInSection(sec, t.data)) return w.invalid("dflash2 tensor '{s}' exceeds dflash2 section", .{name});
                    return t;
                }
            }.f;
            const q_dim: u64 = @as(u64, df.heads) * @as(u64, df.head_dim); // 2048
            const kv_dim: u64 = @as(u64, df.kv_heads) * @as(u64, df.head_dim); // 256
            const conv_proj_rows: u64 = 4 * (QWEN4_HIDDEN_SIZE / @as(u64, df.conv_group)); // 512
            var lw: [5]ValidatedDFlash2Layer = undefined;
            var df_nbuf: [128]u8 = undefined;
            const dfNm = struct {
                fn f(b: *[128]u8, l: usize, s: []const u8) []const u8 {
                    return std.fmt.bufPrint(b, "layers.{d}.{s}", .{ l, s }) catch unreachable;
                }
            }.f;
            for (0..5) |l| {
                lw[l] = .{
                    .input_ln = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "input_layernorm.weight"), .bf16, 1, QWEN4_HIDDEN_SIZE, why),
                    .post_ln = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "post_attention_layernorm.weight"), .bf16, 1, QWEN4_HIDDEN_SIZE, why),
                    .q_norm = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "self_attn.q_norm.weight"), .bf16, 1, df.head_dim, why),
                    .k_norm = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "self_attn.k_norm.weight"), .bf16, 1, df.head_dim, why),
                    .conv_a_base = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "attention_conv.base_kernel"), .bf16, 4, QWEN4_HIDDEN_SIZE, why),
                    .conv_a_proj = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "attention_conv.kernel_projection.weight"), .bf16, conv_proj_rows, QWEN4_HIDDEN_SIZE, why),
                    .conv_f_base = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "mlp_conv.base_kernel"), .bf16, 4, QWEN4_HIDDEN_SIZE, why),
                    .conv_f_proj = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "mlp_conv.kernel_projection.weight"), .bf16, conv_proj_rows, QWEN4_HIDDEN_SIZE, why),
                    .q = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "self_attn.q_proj.weight"), .q8_0, q_dim, QWEN4_HIDDEN_SIZE, why),
                    .k = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "self_attn.k_proj.weight"), .q8_0, kv_dim, QWEN4_HIDDEN_SIZE, why),
                    .v = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "self_attn.v_proj.weight"), .q8_0, kv_dim, QWEN4_HIDDEN_SIZE, why),
                    .o = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "self_attn.o_proj.weight"), .q8_0, QWEN4_HIDDEN_SIZE, q_dim, why),
                    .gate = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "mlp.gate_proj.weight"), .q8_0, df.ff, QWEN4_HIDDEN_SIZE, why),
                    .up = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "mlp.up_proj.weight"), .q8_0, df.ff, QWEN4_HIDDEN_SIZE, why),
                    .down = try reqDf2(&df.tensors, df.section, dfNm(&df_nbuf, l, "mlp.down_proj.weight"), .q8_0, QWEN4_HIDDEN_SIZE, df.ff, why),
                };
            }
            const pred_cb = try reqDf2(&df.tensors, df.section, "candidate_selector.predecessor_codebook", null, QWEN4_VOCAB_SIZE, df.rank, why);
            const succ_cb = try reqDf2(&df.tensors, df.section, "candidate_selector.successor_codebook", pred_cb.form, QWEN4_VOCAB_SIZE, df.rank, why);
            break :blk_df2 .{
                .section = df.section,
                .draft_vocab = df.draft_vocab,
                .layers = df.layers,
                .block = df.block,
                .mask_token_id = df.mask_token_id,
                .target_layers = tl,
                .window = df.window,
                .causal = df.causal,
                .heads = df.heads,
                .kv_heads = df.kv_heads,
                .head_dim = df.head_dim,
                .ff = df.ff,
                .rope_theta = df.rope_theta,
                .eps = df.eps,
                .conv_group = df.conv_group,
                .rank = df.rank,
                .top_k = df.top_k,
                .pred_codebook = pred_cb,
                .succ_codebook = succ_cb,
                .fc = try reqDf2(&df.tensors, df.section, "fc.weight", .q8_0, QWEN4_HIDDEN_SIZE, 5 * QWEN4_HIDDEN_SIZE, why),
                .hidden_norm = try reqDf2(&df.tensors, df.section, "hidden_norm.weight", .bf16, 1, QWEN4_HIDDEN_SIZE, why),
                .final_norm = try reqDf2(&df.tensors, df.section, "norm.weight", .bf16, 1, QWEN4_HIDDEN_SIZE, why),
                .sel_h_proj = try reqDf2(&df.tensors, df.section, "candidate_selector.hidden_projection.weight", .bf16, df.rank, QWEN4_HIDDEN_SIZE, why),
                .layer_weights = lw,
            };
        } else null;

        return .{
            .sec_dense = s_dense,
            .sec_dense_i8 = s_i8,
            .sec_hc_fp8 = s_hc,
            .sec_head_i8 = s_head,
            .sec_experts = s_exp,
            .sec_gguf = s_gguf,
            .expert_blob_bytes = QWEN4_EXPERT_BLOB_BYTES,
            .token_embd = t_emb,
            .ple_table = t_ple,
            .ple = self.ple,
            .output_head = output_head,
            .output_hc = output_hc,
            .ple_key = ple_key,
            .ple_value = ple_value,
            .ple_norm_key = ple_norm_key,
            .ple_norm_query = ple_norm_query,
            .ple_norm_conv = ple_norm_conv,
            .ple_conv1d = ple_conv1d,
            .layers = layers,
            .mtp = v_mtp,
            .dflash2 = v_df2,
        };
    }

    fn readMtp(self: *Pack, source: anytype, why: *Why) Error!void {
        const dense = self.sections.get("mtp/dense") orelse return;
        const experts = try self.section("mtp/experts", why);
        const index = try self.text(source, "mtp/dense.index", 1 << 20, why);
        var mtp: MtpPack = .{
            .dense = dense,
            .experts = experts,
            .draft_vocab = self.sections.get("mtp/draft_vocab"),
        };
        var lines = std.mem.tokenizeAny(u8, index, "\r\n\x00");
        while (lines.next()) |line| {
            if (line[0] == '#') continue;
            var words = std.mem.tokenizeScalar(u8, line, ' ');
            const name = words.next() orelse continue;
            const kind_str = words.next() orelse return why.invalid("mtp dense index row '{s}'", .{name});
            const form: Form = if (std.mem.eql(u8, kind_str, "q8_0"))
                .q8_0
            else if (std.mem.eql(u8, kind_str, "f32"))
                .f32
            else if (std.mem.eql(u8, kind_str, "bf16"))
                .bf16
            else if (std.mem.eql(u8, kind_str, "f16"))
                .f16
            else
                return why.unsupported("mtp tensor '{s}' has kind '{s}'", .{ name, kind_str });
            const rows = std.fmt.parseInt(u64, words.next() orelse "", 10) catch
                return why.invalid("mtp dense index row '{s}'", .{name});
            const cols = std.fmt.parseInt(u64, words.next() orelse "", 10) catch
                return why.invalid("mtp dense index row '{s}'", .{name});
            const off = std.fmt.parseInt(u64, words.next() orelse "", 10) catch
                return why.invalid("mtp dense index row '{s}'", .{name});
            const bytes = std.fmt.parseInt(u64, words.next() orelse "", 10) catch
                return why.invalid("mtp dense index row '{s}'", .{name});
            try self.add(&mtp.tensors, name, form, cols, @max(rows, 1), dense, off, bytes, null, why);
        }
        self.mtp = mtp;
    }

    /// `offset` and `scales` are relative to `pool`. `stored` is the size the pack states, if it states one.
    fn add(self: *Pack, table: *Table, name: []const u8, form: Form, cols: u64, rows: u64, pool: Range, offset: u64, stored: ?u64, scales: ?u64, why: *Why) Error!void {
        const values = std.math.mul(u64, cols, rows) catch 0;
        const bytes = form.bytesFor(values) orelse 0;
        if (bytes == 0 or (stored orelse bytes) != bytes)
            return why.invalid("tensor '{s}' is {d} x {d} {s} but has {d} bytes", .{ name, rows, cols, @tagName(form), stored orelse 0 });
        if (!fits(pool.bytes, offset, bytes)) return why.invalid("tensor '{s}' is outside its section", .{name});
        const scale_range: ?Range = if (scales) |at| blk: {
            const n = rows * @as(u64, if (form == .int8_rows) 4 else 2);
            if (!fits(pool.bytes, at, n)) return why.invalid("the scales of tensor '{s}' are outside its section", .{name});
            break :blk .{ .offset = pool.offset + at, .bytes = n };
        } else null;
        const a = self.arena.allocator();
        const slot = try table.getOrPut(a, try a.dupe(u8, name));
        if (slot.found_existing) return why.invalid("tensor '{s}' is stored twice", .{name});
        slot.value_ptr.* = .{ .form = form, .cols = cols, .rows = rows, .data = .{ .offset = pool.offset + offset, .bytes = bytes }, .scales = scale_range };
    }
};

/// The reason of the last refusal, in a fixed buffer.
pub const Why = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Why) []const u8 {
        return self.buf[0..self.len];
    }
    fn set(self: *Why, comptime fmt: []const u8, args: anytype) void {
        var w: std.Io.Writer = .fixed(&self.buf);
        w.print(fmt, args) catch {}; // A long name is cut off.
        self.len = w.end;
    }
    fn invalid(self: *Why, comptime fmt: []const u8, args: anytype) error{InvalidPack} {
        self.set(fmt, args);
        return error.InvalidPack;
    }
    fn unsupported(self: *Why, comptime fmt: []const u8, args: anytype) error{UnsupportedPack} {
        self.set(fmt, args);
        return error.UnsupportedPack;
    }
};

fn fits(size: u64, offset: u64, bytes: u64) bool {
    return offset <= size and bytes <= size - offset;
}

fn read(source: anytype, offset: u64, dst: []u8, why: *Why) Error!void {
    source.readAt(offset, dst) catch |err| {
        why.set("reading {d} bytes at {d}: {s}", .{ dst.len, offset, @errorName(err) });
        return error.ReadFailed;
    };
}

const TestSource = struct {
    bytes: []const u8,
    fn size(s: TestSource) u64 {
        return s.bytes.len;
    }
    fn readAt(s: TestSource, offset: u64, dst: []u8) !void {
        if (!fits(s.bytes.len, offset, dst.len)) return error.EndOfStream;
        @memcpy(dst, s.bytes[@intCast(offset)..][0..dst.len]);
    }
};

const TestSection = struct { []const u8, []const u8 };
const test_meta =
    \\{"format":"x","dense_i8":{"tensors":{"blk.0.attn_q.weight":{"offset":0,"in":4,"out":2,"scales_offset":8,"scales_zero":0}}},
    \\"hc_fp8":{"tensors":{"blk.0.hc_attn_up.weight":{"rows":2,"cols":4,"codes":0,"scales":8}}},
    \\"head_i8":{"in":4,"out":2,"scales_offset":8},
    \\"tensors":{"token_embd.weight":{"type":"Q8_0","type_id":8,"shape":[32,2],"bytes":68,"offset":0}}}
;
const test_index = "# dense index v3\n# align 64 pool 64 tensors 2\n" ++
    "blk.0.attn_q.weight 0 0 0 0 0 0 4 2 8 0 32 0\nblk.0.hc_attn_norm.weight 0 2 0 32 0 32 8 0 0 0 1 0\nblk.0.ffn_gate_inp.weight 0 4 32 16 32 16 4 2 0 0 1 0\n";
const test_layout = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 2, total 64); an NVFP4 blob\n0 40 40 0 16\n1 40 40 32 16\n";
const test_sections = [_]TestSection{
    .{ "dense", &@as([48]u8, @splat(1)) },  .{ "dense.index", test_index },          .{ "experts", &@as([64]u8, @splat(2)) },
    .{ "experts.layout", test_layout },     .{ "gguf", &@as([68]u8, @splat(3)) },    .{ "dense_i8", &@as([16]u8, @splat(4)) },
    .{ "hc_fp8", &@as([12]u8, @splat(5)) }, .{ "head_i8", &@as([16]u8, @splat(6)) }, .{ "meta", test_meta },
};

fn testPack(gpa: Allocator, sections: []const TestSection) ![]u8 {
    const last = sections[sections.len - 1];
    const bytes = try gpa.alloc(u8, sections.len * SECTION_ALIGN + last[1].len);
    @memset(bytes, 0);
    var h = std.mem.zeroes(FileHeader);
    h.magic = MAGIC.*;
    h.version = 2;
    h.n_sections = @intCast(sections.len);
    h.file_bytes = bytes.len;
    bytes[0..@sizeOf(FileHeader)].* = std.mem.toBytes(h);
    for (sections, 0..) |s, i| {
        var e = std.mem.zeroes(SectionEntry);
        @memcpy(e.name[0..s[0].len], s[0]);
        e.offset = (i + 1) * SECTION_ALIGN;
        e.bytes = s[1].len;
        bytes[@sizeOf(FileHeader) + i * @sizeOf(SectionEntry) ..][0..@sizeOf(SectionEntry)].* = std.mem.toBytes(e);
        @memcpy(bytes[@intCast(e.offset)..][0..s[1].len], s[1]);
    }
    return bytes;
}

test "basalt_pack: every tensor is found, with its form, shape and absolute range" {
    const gpa = std.testing.allocator;
    const bytes = try testPack(gpa, &test_sections);
    defer gpa.free(bytes);
    var why: Why = .{};
    var pack = try Pack.open(gpa, TestSource{ .bytes = bytes }, &why);
    defer pack.deinit();
    try std.testing.expectEqual(@as(u32, 4), pack.tensors.count());
    try std.testing.expectEqual(@as(u32, 2), pack.int8.count());
    const q = pack.int8.get("blk.0.attn_q.weight").?;
    try std.testing.expectEqual(Tensor{ .form = .int8_rows, .cols = 4, .rows = 2, .data = .{ .offset = 6 * SECTION_ALIGN, .bytes = 8 }, .scales = .{ .offset = 6 * SECTION_ALIGN + 8, .bytes = 8 } }, q);
    const gate = pack.tensors.get("blk.0.ffn_gate_inp.weight").?;
    try std.testing.expectEqual(Form.bf16, gate.form);
    try std.testing.expectEqual(Range{ .offset = SECTION_ALIGN + 32, .bytes = 16 }, gate.data);
    try std.testing.expectEqual(@as(u64, 4), pack.tensors.get("blk.0.hc_attn_up.weight").?.scales.?.bytes);
    try std.testing.expectEqual(@as(u32, 2), pack.experts_per_layer);
    try std.testing.expectEqualSlices(ExpertLayer, &.{ .{ .offset = 3 * SECTION_ALIGN, .blob_bytes = 16 }, .{ .offset = 3 * SECTION_ALIGN + 32, .blob_bytes = 16 } }, pack.experts);
}

test "basalt_pack: broken and foreign packs are refused with a reason" {
    const gpa = std.testing.allocator;
    const Case = struct { section: usize, text: []const u8, err: Error, says: []const u8 };
    const cases = [_]Case{
        .{ .section = 1, .text = "# dense index v4\n", .err = error.UnsupportedPack, .says = "dense index v4" },
        .{ .section = 1, .text = "# dense index v3\na 0 2 40 32 0 32 8 0 0\n", .err = error.InvalidPack, .says = "'a' is outside its section" },
        .{ .section = 1, .text = "# dense index v3\na 0 2 0 32 0 32 9 0 0\n", .err = error.InvalidPack, .says = "1 x 9 f32 but has 32 bytes" },
        .{ .section = 1, .text = "# dense index v3\na 0 2 18446744073709551615 32 0 32 8 0 0\n", .err = error.InvalidPack, .says = "outside" },
        .{ .section = 1, .text = "# dense index v3\na 0 2 0 32 0 32 8 0 0\na 0 2 0 32 0 32 8 0 0\n", .err = error.InvalidPack, .says = "stored twice" },
        .{ .section = 1, .text = "# dense index v3\na 0 2 0\n", .err = error.InvalidPack, .says = "row 'a'" },
        .{ .section = 3, .text = "# experts v6: (n_expert 2,\n0 46 46 0 16\n", .err = error.UnsupportedPack, .says = "only NVFP4" },
        .{ .section = 3, .text = "# experts v6: (n_expert 2,\n0 40 40 48 16\n", .err = error.InvalidPack, .says = "outside" },
        .{ .section = 8, .text = "{}", .err = error.UnsupportedPack, .says = "metadata" },
    };
    for (cases) |c| {
        var sections = test_sections;
        sections[c.section][1] = c.text;
        const bytes = try testPack(gpa, &sections);
        defer gpa.free(bytes);
        var why: Why = .{};
        try std.testing.expectError(c.err, Pack.open(gpa, TestSource{ .bytes = bytes }, &why));
        std.testing.expect(std.mem.indexOf(u8, why.message(), c.says) != null) catch |err| {
            std.debug.print("got '{s}', wanted '{s}'\n", .{ why.message(), c.says });
            return err;
        };
    }
    const bytes = try testPack(gpa, &test_sections);
    defer gpa.free(bytes);
    var why: Why = .{};
    for ([_]usize{ 0, 100, HEADER_BYTES, bytes.len - 1 }) |n|
        try std.testing.expectError(error.InvalidPack, Pack.open(gpa, TestSource{ .bytes = bytes[0..n] }, &why));
    bytes[@offsetOf(FileHeader, "extra_parts")] = 1;
    try std.testing.expectError(error.UnsupportedPack, Pack.open(gpa, TestSource{ .bytes = bytes }, &why));
}

/// For the GPU tests on a box with the published pack: it passes the check and has the drafter, the indexer's int8 rows
/// and the draft vocabulary, which a pack may leave out.
pub fn verifyPublishedQwen4Pack(allocator: Allocator, path: []const u8) !void {
    const pack_fs = @import("pack_fs.zig");
    var f = try pack_fs.openOperatorFile(allocator, path);
    defer f.close();
    var why: Why = .{};
    errdefer std.debug.print("{s}\n", .{why.message()});
    const pack = try open(allocator, f, &why);
    for (pack.layers) |layer| switch (layer.attn) {
        .qsa => |q| try std.testing.expect(q.idx_q_i8 != null and q.idx_k_i8 != null),
        .gdn => {},
    };
    const mtp = pack.mtp orelse return error.TestUnexpectedResult;
    try std.testing.expect(mtp.draft_vocab != null);
}

fn buildSyntheticValidQwen4Pack(gpa: Allocator) !Pack {
    var pack: Pack = .{ .arena = .init(gpa) };
    errdefer pack.arena.deinit();
    const a = pack.arena.allocator();

    const s_dense: Range = .{ .offset = 1 * SECTION_ALIGN, .bytes = 256 << 20 };
    const s_i8: Range = .{ .offset = 200 * SECTION_ALIGN, .bytes = 2048 << 20 };
    const s_hc: Range = .{ .offset = 1400 * SECTION_ALIGN, .bytes = 512 << 20 };
    const s_head: Range = .{ .offset = 1800 * SECTION_ALIGN, .bytes = 600 << 20 };
    const exp_total: u64 = @as(u64, QWEN4_NUM_LAYERS) * @as(u64, QWEN4_NUM_EXPERTS) * QWEN4_EXPERT_BLOB_BYTES;
    const s_exp: Range = .{ .offset = 2200 * SECTION_ALIGN, .bytes = exp_total };
    const s_gguf: Range = .{ .offset = 12000 * SECTION_ALIGN, .bytes = 16 << 30 };

    try pack.sections.put(a, "dense", s_dense);
    try pack.sections.put(a, "dense_i8", s_i8);
    try pack.sections.put(a, "hc_fp8", s_hc);
    try pack.sections.put(a, "head_i8", s_head);
    try pack.sections.put(a, "experts", s_exp);
    try pack.sections.put(a, "gguf", s_gguf);

    const putT = struct {
        fn f(alloc: Allocator, tbl: *Table, sec: Range, name: []const u8, form: Form, cols: u64, rows: u64, has_scales: bool) !void {
            const bytes = form.bytesFor(cols * rows).?;
            const sc: ?Range = if (has_scales) .{ .offset = sec.offset + bytes, .bytes = rows * @as(u64, if (form == .int8_rows) 4 else 2) } else null;
            try tbl.put(alloc, try alloc.dupe(u8, name), .{
                .form = form,
                .cols = cols,
                .rows = rows,
                .data = .{ .offset = sec.offset, .bytes = bytes },
                .scales = sc,
            });
        }
    }.f;

    try putT(a, &pack.tensors, s_gguf, "token_embd.weight", .q8_0, QWEN4_HIDDEN_SIZE, QWEN4_VOCAB_SIZE, false);
    try putT(a, &pack.tensors, s_gguf, "per_layer_token_embd.weight", .iq4_nl, QWEN4_PLE_HEAD_DIM, 16 * 1024, false);
    try putT(a, &pack.int8, s_head, "output.weight", .int8_rows, QWEN4_HIDDEN_SIZE, QWEN4_VOCAB_SIZE, true);
    try putT(a, &pack.tensors, s_dense, "output_hc_norm.weight", .f32, QWEN4_HC_DIM, 1, false);
    try putT(a, &pack.tensors, s_hc, "output_hc_down.weight", .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true);
    try putT(a, &pack.tensors, s_hc, "output_hc_up.weight", .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true);

    try putT(a, &pack.tensors, s_dense, "blk.1.ple_key.weight", .bf16, QWEN4_HIDDEN_SIZE, QWEN4_HC_DIM, false);
    try putT(a, &pack.tensors, s_dense, "blk.1.ple_value.weight", .bf16, QWEN4_HIDDEN_SIZE, QWEN4_HIDDEN_SIZE, false);
    try putT(a, &pack.tensors, s_dense, "blk.1.ple_norm_key.weight", .f32, QWEN4_HC_DIM, 1, false);
    try putT(a, &pack.tensors, s_dense, "blk.1.ple_norm_query.weight", .f32, QWEN4_HC_DIM, 1, false);
    try putT(a, &pack.tensors, s_dense, "blk.1.ple_norm_conv.weight", .f32, QWEN4_HC_DIM, 1, false);
    try putT(a, &pack.tensors, s_dense, "blk.1.ple_conv1d.weight", .f16, 4, QWEN4_HC_DIM, false);

    var nbuf: [128]u8 = undefined;
    const nm = struct {
        fn f(b: *[128]u8, l: usize, suffix: []const u8) []const u8 {
            return std.fmt.bufPrint(b, "blk.{d}.{s}", .{ l, suffix }) catch unreachable;
        }
    }.f;
    for (0..QWEN4_NUM_LAYERS) |l| {
        try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "hc_attn_norm.weight"), .f32, QWEN4_HC_DIM, 1, false);
        try putT(a, &pack.tensors, s_hc, nm(&nbuf, l, "hc_attn_down.weight"), .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true);
        try putT(a, &pack.tensors, s_hc, nm(&nbuf, l, "hc_attn_up.weight"), .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true);
        try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "hc_attn_inject.weight"), .bf16, QWEN4_HC_DIM, 4, false);
        try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "hc_ffn_norm.weight"), .f32, QWEN4_HC_DIM, 1, false);
        try putT(a, &pack.tensors, s_hc, nm(&nbuf, l, "hc_ffn_down.weight"), .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true);
        try putT(a, &pack.tensors, s_hc, nm(&nbuf, l, "hc_ffn_up.weight"), .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true);
        try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "hc_ffn_inject.weight"), .bf16, QWEN4_HC_DIM, 4, false);
        if (l % 4 == 3) {
            try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "attn_q.weight"), .int8_rows, 2048, 8192, true);
            try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "attn_k.weight"), .int8_rows, 2048, 512, true);
            try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "attn_v.weight"), .int8_rows, 2048, 512, true);
            try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "attn_output.weight"), .int8_rows, 4096, 2048, true);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "attn_q_norm.weight"), .f32, 256, 1, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "attn_k_norm.weight"), .f32, 256, 1, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "indexer.q_proj.weight"), .bf16, 2048, 512, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "indexer.k_proj.weight"), .bf16, 2048, 128, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "indexer.q_norm.weight"), .f32, 128, 1, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "indexer.k_norm.weight"), .f32, 128, 1, false);
        } else {
            try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "attn_qkv.weight"), .int8_rows, 2048, 8192, true);
            try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "attn_gate.weight"), .int8_rows, 2048, 4096, true);
            try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "ssm_out.weight"), .int8_rows, 4096, 2048, true);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "ssm_conv1d.weight"), .f32, 4, 8192, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "ssm_alpha.weight"), .bf16, 2048, 32, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "ssm_beta.weight"), .bf16, 2048, 32, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "ssm_dt.bias"), .f32, 32, 1, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "ssm_a"), .f32, 32, 1, false);
            try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "ssm_norm.weight"), .f32, 128, 1, false);
        }
        try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "ffn_gate_inp.weight"), .bf16, 2048, 256, false);
        try putT(a, &pack.tensors, s_dense, nm(&nbuf, l, "ffn_gate_inp_shexp.weight"), .bf16, 2048, 1, false);
        try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "ffn_gate_shexp.weight"), .int8_rows, 2048, 512, true);
        try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "ffn_up_shexp.weight"), .int8_rows, 2048, 512, true);
        try putT(a, &pack.int8, s_i8, nm(&nbuf, l, "ffn_down_shexp.weight"), .int8_rows, 512, 2048, true);
    }

    const experts = try a.alloc(ExpertLayer, QWEN4_NUM_LAYERS);
    const layer_stride = @as(u64, QWEN4_NUM_EXPERTS) * QWEN4_EXPERT_BLOB_BYTES;
    for (0..QWEN4_NUM_LAYERS) |l| {
        experts[l] = .{ .offset = s_exp.offset + @as(u64, l) * layer_stride, .blob_bytes = QWEN4_EXPERT_BLOB_BYTES };
    }
    pack.experts = experts;
    pack.experts_per_layer = QWEN4_NUM_EXPERTS;
    pack.ple = .{
        .mult = .{ 3, 5, 7 },
        .vocab = @splat(1024),
        .offset = .{ 0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360 },
        .eos = 248044,
        .present = true,
    };

    const s_mtp: Range = .{ .offset = 21000 * SECTION_ALIGN, .bytes = 64 << 20 };
    pack.mtp = .{
        .dense = s_mtp,
        .experts = .{ .offset = 21100 * SECTION_ALIGN, .bytes = QWEN4_NUM_EXPERTS * QWEN4_MTP_Q2_BLOB_BYTES },
        .draft_vocab = .{ .offset = 21300 * SECTION_ALIGN, .bytes = 65536 * 4 },
    };
    for ([_]struct { []const u8, Form, u64, u64 }{
        .{ "fc_embedding.weight", .q8_0, 2048, 2048 },
        .{ "fc_hidden.weight", .q8_0, 2048, 2048 },
        .{ "pre_fc_norm_embedding.weight", .f32, 2048, 1 },
        .{ "pre_fc_norm_hidden.weight", .f32, 8192, 1 },
        .{ "attn_hyper_connection.hc_norm.weight", .f32, 8192, 1 },
        .{ "attn_hyper_connection.block_inject_weight.weight", .bf16, 8192, 4 },
        .{ "mlp_hyper_connection.hc_norm.weight", .f32, 8192, 1 },
        .{ "mlp_hyper_connection.block_inject_weight.weight", .bf16, 8192, 4 },
        .{ "hyper_connection_mixer.hc_norm.weight", .f32, 8192, 1 },
        .{ "self_attn.q_proj.weight", .q8_0, 2048, 8192 },
        .{ "self_attn.k_proj.weight", .q8_0, 2048, 512 },
        .{ "self_attn.v_proj.weight", .q8_0, 2048, 512 },
        .{ "self_attn.o_proj.weight", .q8_0, 4096, 2048 },
        .{ "self_attn.q_norm.weight", .f32, 256, 1 },
        .{ "self_attn.k_norm.weight", .f32, 256, 1 },
        .{ "mlp.gate.weight", .bf16, 2048, 256 },
        .{ "mlp.shared_expert.gate_proj.weight", .q8_0, 2048, 512 },
        .{ "mlp.shared_expert.up_proj.weight", .q8_0, 2048, 512 },
        .{ "mlp.shared_expert.down_proj.weight", .q8_0, 512, 2048 },
        .{ "mlp.shared_expert_gate.weight", .bf16, 2048, 1 },
    }) |t| try putT(a, &pack.mtp.?.tensors, s_mtp, t[0], t[1], t[2], t[3], false);
    for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer" }) |block| {
        var name_buf: [96]u8 = undefined;
        try putT(a, &pack.tensors, s_hc, try std.fmt.bufPrint(&name_buf, "mtp.{s}.input_mix_weight_down.weight", .{block}), .fp8_rows, QWEN4_HC_DIM, QWEN4_HC_LR, true);
        try putT(a, &pack.tensors, s_hc, try std.fmt.bufPrint(&name_buf, "mtp.{s}.input_mix_weight_up.weight", .{block}), .fp8_rows, QWEN4_HC_LR, QWEN4_HC_DIM, true);
    }
    return pack;
}

test "basalt_pack: every tensor of a pack must be there with its shape, its scales and in its section" {
    const gpa = std.testing.allocator;
    var pack = try buildSyntheticValidQwen4Pack(gpa);
    defer pack.deinit();
    var why: Why = .{};
    for ([_]*Table{ &pack.tensors, &pack.int8, &pack.mtp.?.tensors }) |table| {
        var it = table.iterator();
        while (it.next()) |entry| {
            errdefer std.debug.print("not checked: {s}\n", .{entry.key_ptr.*});
            const good = entry.value_ptr.*;
            defer entry.value_ptr.* = good;

            entry.value_ptr.rows += 1;
            // Any number of rows is right for the PLE table, but each must be 128 wide.
            if (std.mem.eql(u8, entry.key_ptr.*, "per_layer_token_embd.weight")) entry.value_ptr.cols += 1;
            try std.testing.expectError(error.InvalidPack, pack.validateQwen4Pack(&why));
            try std.testing.expect(std.mem.indexOf(u8, why.message(), entry.key_ptr.*) != null);

            entry.value_ptr.* = good;
            entry.value_ptr.data.offset = 0;
            try std.testing.expectError(error.InvalidPack, pack.validateQwen4Pack(&why));

            if (good.scales == null) continue;
            entry.value_ptr.* = good;
            entry.value_ptr.scales = null;
            try std.testing.expectError(error.InvalidPack, pack.validateQwen4Pack(&why));
        }
    }
    _ = try pack.validateQwen4Pack(&why);
    pack.mtp.?.experts.bytes -= 1;
    try std.testing.expectError(error.InvalidPack, pack.validateQwen4Pack(&why));
}

test "basalt_pack: validateQwen4Pack accepts valid pack and refuses malformed packs fail-closed" {
    const gpa = std.testing.allocator;
    {
        var ok_pack = try buildSyntheticValidQwen4Pack(gpa);
        defer ok_pack.deinit();
        var why: Why = .{};
        const vp = try ok_pack.validateQwen4Pack(&why);
        try std.testing.expectEqual(QWEN4_EXPERT_BLOB_BYTES, vp.expert_blob_bytes);
        try std.testing.expectEqual(true, vp.layers[3].is_qsa);
        try std.testing.expectEqual(false, vp.layers[0].is_qsa);
    }

    const Mutation = enum {
        ple_vocab_zero,
        ple_offset_vocab_overflow_u32,
        ple_offset_vocab_past_table,
        ple_eos_negative,
        ple_eos_past_vocab,
        expert_inter_layer_padding,
        expert_wrong_blob_bytes,
        tensor_wrong_form,
        tensor_wrong_rows,
        tensor_wrong_cols,
        tensor_missing_scales,
        tensor_wrong_section,
        tensor_missing,
        draft_vocab_empty,
        draft_vocab_partial_id,
        draft_vocab_too_long,
    };
    const Case = struct { mut: Mutation, says: []const u8 };
    const cases = [_]Case{
        .{ .mut = .ple_vocab_zero, .says = "vocab 0" },
        .{ .mut = .ple_offset_vocab_overflow_u32, .says = "u32 max" },
        .{ .mut = .ple_offset_vocab_past_table, .says = "exceeds table rows" },
        .{ .mut = .ple_eos_negative, .says = "eos_token_id" },
        .{ .mut = .ple_eos_past_vocab, .says = "eos_token_id" },
        .{ .mut = .expert_inter_layer_padding, .says = "not contiguous" },
        .{ .mut = .expert_wrong_blob_bytes, .says = "blob_bytes" },
        .{ .mut = .tensor_wrong_form, .says = "has form" },
        .{ .mut = .tensor_wrong_rows, .says = "has shape" },
        .{ .mut = .tensor_wrong_cols, .says = "has shape" },
        .{ .mut = .tensor_missing_scales, .says = "missing scales" },
        .{ .mut = .tensor_wrong_section, .says = "outside its expected section" },
        .{ .mut = .tensor_missing, .says = "missing required tensor" },
        .{ .mut = .draft_vocab_empty, .says = "mtp/draft_vocab" },
        .{ .mut = .draft_vocab_partial_id, .says = "mtp/draft_vocab" },
        .{ .mut = .draft_vocab_too_long, .says = "mtp/draft_vocab" },
    };

    for (cases) |tc| {
        var p = try buildSyntheticValidQwen4Pack(gpa);
        defer p.deinit();
        switch (tc.mut) {
            .ple_vocab_zero => p.ple.vocab[3] = 0,
            .ple_offset_vocab_overflow_u32 => {
                p.ple.offset[0] = std.math.maxInt(u32);
                p.ple.vocab[0] = 16;
            },
            .ple_offset_vocab_past_table => {
                p.ple.offset[15] = 16 * 1024;
                p.ple.vocab[15] = 1024;
            },
            .ple_eos_negative => p.ple.eos = -1,
            .ple_eos_past_vocab => p.ple.eos = @intCast(QWEN4_VOCAB_SIZE),
            .expert_inter_layer_padding => {
                const mut_exp = @constCast(p.experts);
                mut_exp[1].offset += 4096;
            },
            .expert_wrong_blob_bytes => {
                const mut_exp = @constCast(p.experts);
                mut_exp[0].blob_bytes = 1_000_000;
            },
            .tensor_wrong_form => p.tensors.getPtr("blk.0.ffn_gate_inp.weight").?.form = .f32,
            .tensor_wrong_rows => p.int8.getPtr("output.weight").?.rows = 1000,
            .tensor_wrong_cols => p.int8.getPtr("blk.3.attn_q.weight").?.cols = 1024,
            .tensor_missing_scales => p.int8.getPtr("blk.0.attn_qkv.weight").?.scales = null,
            .tensor_wrong_section => p.tensors.getPtr("blk.0.hc_attn_norm.weight").?.data.offset = 0,
            .tensor_missing => _ = p.tensors.remove("blk.1.ple_conv1d.weight"),
            .draft_vocab_empty => p.mtp.?.draft_vocab.?.bytes = 0,
            .draft_vocab_partial_id => p.mtp.?.draft_vocab.?.bytes += 2,
            .draft_vocab_too_long => p.mtp.?.draft_vocab.?.bytes = (QWEN4_VOCAB_SIZE - QWEN4_DRAFT_CTX_ROWS + 1) * 4,
        }
        var why: Why = .{};
        try std.testing.expectError(error.InvalidPack, p.validateQwen4Pack(&why));
        if (std.mem.indexOf(u8, why.message(), tc.says) == null) {
            std.debug.print("mutation {s}: got '{s}', wanted '{s}'\n", .{ @tagName(tc.mut), why.message(), tc.says });
            return error.TestUnexpectedResult;
        }
    }

    // Raw Pack.open checks: out-of-range i64 eos and vocab=0 in JSON metadata refused before any cast.
    const bad_ple_metas = [_]struct { json: []const u8, says: []const u8 }{
        .{
            .json =
            \\{"format":"x","dense_i8":{"tensors":{"blk.0.attn_q.weight":{"offset":0,"in":4,"out":2,"scales_offset":8}}},
            \\"hc_fp8":{"tensors":{"blk.0.hc_attn_up.weight":{"rows":2,"cols":4,"codes":0,"scales":8}}},
            \\"head_i8":{"in":4,"out":2,"scales_offset":8},
            \\"tensors":{"token_embd.weight":{"type":"Q8_0","type_id":8,"shape":[32,2],"bytes":68,"offset":0}},
            \\"gguf_kv":{"qwen4exp.ple.layer_multipliers":[3,5,7],"qwen4exp.ple.head_vocab_sizes":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],"qwen4exp.ple.head_offsets":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"qwen4exp.ple.eos_token_id":9999999999}}
            ,
            .says = "eos_token_id",
        },
        .{
            .json =
            \\{"format":"x","dense_i8":{"tensors":{"blk.0.attn_q.weight":{"offset":0,"in":4,"out":2,"scales_offset":8}}},
            \\"hc_fp8":{"tensors":{"blk.0.hc_attn_up.weight":{"rows":2,"cols":4,"codes":0,"scales":8}}},
            \\"head_i8":{"in":4,"out":2,"scales_offset":8},
            \\"tensors":{"token_embd.weight":{"type":"Q8_0","type_id":8,"shape":[32,2],"bytes":68,"offset":0}},
            \\"gguf_kv":{"qwen4exp.ple.layer_multipliers":[3,5,7],"qwen4exp.ple.head_vocab_sizes":[0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],"qwen4exp.ple.head_offsets":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}}
            ,
            .says = "vocab 0",
        },
    };
    for (bad_ple_metas) |tc| {
        var sections = test_sections;
        sections[8][1] = tc.json;
        const bytes = try testPack(gpa, &sections);
        defer gpa.free(bytes);
        var why: Why = .{};
        try std.testing.expectError(error.InvalidPack, Pack.open(gpa, TestSource{ .bytes = bytes }, &why));
        try std.testing.expect(std.mem.indexOf(u8, why.message(), tc.says) != null);
    }
}

test "basalt_pack: raw Pack.open refuses malformed MTP sections and dense.index rows fail-closed" {
    const gpa = std.testing.allocator;
    const mtp_dense = &@as([128]u8, @splat(7));
    const mtp_experts = &@as([64]u8, @splat(8));

    // 1. Valid MTP section with all 4 supported dtypes (q8_0, f32, bf16, f16).
    {
        const good_idx =
            "# mtp dense index\n" ++
            "fc_embedding.weight q8_0 1 32 0 34\n" ++
            "norm.weight f32 1 4 34 16\n" ++
            "gate.weight bf16 2 4 50 16\n" ++
            "half.weight f16 2 4 66 16\n";
        var secs = test_sections ++ [_]TestSection{
            .{ "mtp/dense", mtp_dense },
            .{ "mtp/experts", mtp_experts },
            .{ "mtp/dense.index", good_idx },
        };
        const bytes = try testPack(gpa, &secs);
        defer gpa.free(bytes);
        var why: Why = .{};
        var pack = try Pack.open(gpa, TestSource{ .bytes = bytes }, &why);
        defer pack.deinit();
        const mtp = pack.mtp orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(u32, 4), mtp.tensors.count());
        try std.testing.expectEqual(Form.q8_0, mtp.tensors.get("fc_embedding.weight").?.form);
        try std.testing.expectEqual(Form.f32, mtp.tensors.get("norm.weight").?.form);
        try std.testing.expectEqual(Form.bf16, mtp.tensors.get("gate.weight").?.form);
        try std.testing.expectEqual(Form.f16, mtp.tensors.get("half.weight").?.form);
    }

    // 2. mtp/dense without mtp/experts -> InvalidPack.
    {
        var secs = test_sections ++ [_]TestSection{
            .{ "mtp/dense", mtp_dense },
            .{ "mtp/dense.index", "norm.weight f32 1 4 0 16\n" },
        };
        const bytes = try testPack(gpa, &secs);
        defer gpa.free(bytes);
        var why: Why = .{};
        try std.testing.expectError(error.InvalidPack, Pack.open(gpa, TestSource{ .bytes = bytes }, &why));
        try std.testing.expect(std.mem.indexOf(u8, why.message(), "mtp/experts") != null);
    }

    // 3. mtp/dense without mtp/dense.index -> InvalidPack.
    {
        var secs = test_sections ++ [_]TestSection{
            .{ "mtp/dense", mtp_dense },
            .{ "mtp/experts", mtp_experts },
        };
        const bytes = try testPack(gpa, &secs);
        defer gpa.free(bytes);
        var why: Why = .{};
        try std.testing.expectError(error.InvalidPack, Pack.open(gpa, TestSource{ .bytes = bytes }, &why));
        try std.testing.expect(std.mem.indexOf(u8, why.message(), "mtp/dense.index") != null);
    }

    // 4. Malformed mtp/dense.index rows: unknown kind, truncated row, wrong byte size, OOB offset, duplicate tensor.
    const BadIdx = struct { text: []const u8, err: Error, says: []const u8 };
    const bad_cases = [_]BadIdx{
        .{ .text = "bad_kind.weight int4 1 32 0 16\n", .err = error.UnsupportedPack, .says = "bad_kind.weight" },
        .{ .text = "truncated.weight f32 1 4 0\n", .err = error.InvalidPack, .says = "truncated.weight" },
        .{ .text = "missing_kind.weight\n", .err = error.InvalidPack, .says = "missing_kind.weight" },
        .{ .text = "bad_bytes.weight f32 1 4 0 20\n", .err = error.InvalidPack, .says = "bad_bytes.weight" },
        .{ .text = "oob.weight f32 1 4 120 16\n", .err = error.InvalidPack, .says = "oob.weight" },
        .{ .text = "dup.weight f32 1 4 0 16\ndup.weight f32 1 4 16 16\n", .err = error.InvalidPack, .says = "stored twice" },
    };
    for (bad_cases) |tc| {
        var secs = test_sections ++ [_]TestSection{
            .{ "mtp/dense", mtp_dense },
            .{ "mtp/experts", mtp_experts },
            .{ "mtp/dense.index", tc.text },
        };
        const bytes = try testPack(gpa, &secs);
        defer gpa.free(bytes);
        var why: Why = .{};
        try std.testing.expectError(tc.err, Pack.open(gpa, TestSource{ .bytes = bytes }, &why));
        try std.testing.expect(std.mem.indexOf(u8, why.message(), tc.says) != null);
    }
}

fn attachSyntheticDFlash2(pack: *Pack) !void {
    const a = pack.arena.allocator();
    const s_df2: Range = .{ .offset = 22000 * SECTION_ALIGN, .bytes = 512 << 20 };
    const tl = try a.dupe(u32, &.{ 19, 23, 27, 31, 35 });
    var df: DFlash2Pack = .{
        .section = s_df2,
        .layers = 5,
        .block = 8,
        .mask_token_id = 248077,
        .target_layers = tl,
        .window = 2048,
        .causal = true,
        .heads = 16,
        .kv_heads = 2,
        .head_dim = 128,
        .ff = 6144,
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
        .conv_group = 16,
        .rank = 256,
        .top_k = 16,
    };
    const putDf = struct {
        fn f(alloc: Allocator, tbl: *Table, sec: Range, name: []const u8, form: Form, rows: u64, cols: u64) !void {
            const bytes = form.bytesFor(rows * cols).?;
            try tbl.put(alloc, try alloc.dupe(u8, name), .{
                .form = form,
                .rows = rows,
                .cols = cols,
                .data = .{ .offset = sec.offset, .bytes = bytes },
                .scales = null,
            });
        }
    }.f;
    try putDf(a, &df.tensors, s_df2, "candidate_selector.predecessor_codebook", .bf16, QWEN4_VOCAB_SIZE, 256);
    try putDf(a, &df.tensors, s_df2, "candidate_selector.successor_codebook", .bf16, QWEN4_VOCAB_SIZE, 256);
    try putDf(a, &df.tensors, s_df2, "fc.weight", .q8_0, QWEN4_HIDDEN_SIZE, 5 * QWEN4_HIDDEN_SIZE);
    try putDf(a, &df.tensors, s_df2, "hidden_norm.weight", .bf16, 1, QWEN4_HIDDEN_SIZE);
    try putDf(a, &df.tensors, s_df2, "norm.weight", .bf16, 1, QWEN4_HIDDEN_SIZE);
    try putDf(a, &df.tensors, s_df2, "candidate_selector.hidden_projection.weight", .bf16, 256, QWEN4_HIDDEN_SIZE);
    var nbuf: [128]u8 = undefined;
    for (0..5) |l| {
        const nm = struct {
            fn f(b: *[128]u8, idx: usize, s: []const u8) []const u8 {
                return std.fmt.bufPrint(b, "layers.{d}.{s}", .{ idx, s }) catch unreachable;
            }
        }.f;
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "input_layernorm.weight"), .bf16, 1, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "post_attention_layernorm.weight"), .bf16, 1, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "self_attn.q_norm.weight"), .bf16, 1, 128);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "self_attn.k_norm.weight"), .bf16, 1, 128);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "attention_conv.base_kernel"), .bf16, 4, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "attention_conv.kernel_projection.weight"), .bf16, 512, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "mlp_conv.base_kernel"), .bf16, 4, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "mlp_conv.kernel_projection.weight"), .bf16, 512, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "self_attn.q_proj.weight"), .q8_0, 2048, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "self_attn.k_proj.weight"), .q8_0, 256, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "self_attn.v_proj.weight"), .q8_0, 256, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "self_attn.o_proj.weight"), .q8_0, QWEN4_HIDDEN_SIZE, 2048);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "mlp.gate_proj.weight"), .q8_0, 6144, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "mlp.up_proj.weight"), .q8_0, 6144, QWEN4_HIDDEN_SIZE);
        try putDf(a, &df.tensors, s_df2, nm(&nbuf, l, "mlp.down_proj.weight"), .q8_0, QWEN4_HIDDEN_SIZE, 6144);
    }
    pack.dflash2 = df;
}

test "basalt_pack (#518): validateQwen4Pack validates DFlash2 scalars, target_layers, and every tensor shape/form/bounds" {
    const gpa = std.testing.allocator;
    var pack = try buildSyntheticValidQwen4Pack(gpa);
    defer pack.deinit();
    try attachSyntheticDFlash2(&pack);
    var why: Why = .{};

    // 1. Valid DFlash2 pack passes.
    {
        const vp = try pack.validateQwen4Pack(&why);
        const df = vp.dflash2 orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(u32, 5), df.layers);
        try std.testing.expectEqual(@as(i32, 248077), df.mask_token_id);
        try std.testing.expectEqual([5]u32{ 19, 23, 27, 31, 35 }, df.target_layers);
    }

    // 2. Scalar & target_layers negative cases.
    const df_ptr = &pack.dflash2.?;
    const orig_df = df_ptr.*;
    const scalar_cases = [_]struct {
        mutate: *const fn (*DFlash2Pack) void,
        err: Error,
        says: []const u8,
    }{
        .{ .mutate = struct {
            fn m(d: *DFlash2Pack) void {
                d.layers = 4;
            }
        }.m, .err = error.UnsupportedPack, .says = "layers=4" },
        .{ .mutate = struct {
            fn m(d: *DFlash2Pack) void {
                d.block = 4;
            }
        }.m, .err = error.UnsupportedPack, .says = "geometry unsupported" },
        .{ .mutate = struct {
            fn m(d: *DFlash2Pack) void {
                d.window = 4;
            }
        }.m, .err = error.InvalidPack, .says = "window=4" },
        .{ .mutate = struct {
            fn m(d: *DFlash2Pack) void {
                d.mask_token_id = -1;
            }
        }.m, .err = error.InvalidPack, .says = "mask_token_id" },
        .{ .mutate = struct {
            fn m(d: *DFlash2Pack) void {
                d.mask_token_id = @intCast(QWEN4_VOCAB_SIZE);
            }
        }.m, .err = error.InvalidPack, .says = "mask_token_id" },
        .{ .mutate = struct {
            fn m(d: *DFlash2Pack) void {
                d.rope_theta = 0.0;
            }
        }.m, .err = error.InvalidPack, .says = "rope_theta" },
        .{ .mutate = struct {
            fn m(d: *DFlash2Pack) void {
                d.eps = std.math.nan(f32);
            }
        }.m, .err = error.InvalidPack, .says = "eps" },
        .{ .mutate = struct {
            fn m(d: *DFlash2Pack) void {
                d.target_layers = &.{ 19, 23, 23, 31, 35 };
            }
        }.m, .err = error.InvalidPack, .says = "strictly increasing" },
        .{ .mutate = struct {
            fn m(d: *DFlash2Pack) void {
                d.target_layers = &.{ 19, 23, 27, 31, 40 };
            }
        }.m, .err = error.InvalidPack, .says = "target_layers[4]=40" },
    };
    for (scalar_cases) |tc| {
        df_ptr.* = orig_df;
        tc.mutate(df_ptr);
        try std.testing.expectError(tc.err, pack.validateQwen4Pack(&why));
        try std.testing.expect(std.mem.indexOf(u8, why.message(), tc.says) != null);
    }
    df_ptr.* = orig_df;

    // 3. Every DFlash2 tensor shape, section bounds, and dtype is checked.
    var it = df_ptr.tensors.iterator();
    while (it.next()) |entry| {
        const good = entry.value_ptr.*;
        defer entry.value_ptr.* = good;

        entry.value_ptr.rows += 1;
        try std.testing.expectError(error.InvalidPack, pack.validateQwen4Pack(&why));
        try std.testing.expect(std.mem.indexOf(u8, why.message(), entry.key_ptr.*) != null);

        entry.value_ptr.* = good;
        entry.value_ptr.cols += 1;
        try std.testing.expectError(error.InvalidPack, pack.validateQwen4Pack(&why));

        entry.value_ptr.* = good;
        entry.value_ptr.data.offset = 0;
        try std.testing.expectError(error.InvalidPack, pack.validateQwen4Pack(&why));

        entry.value_ptr.* = good;
        entry.value_ptr.form = .f32;
        try std.testing.expectError(error.UnsupportedPack, pack.validateQwen4Pack(&why));
    }

    // 4. Codebook form mismatch (pred=bf16, succ=f16) is refused.
    const succ = df_ptr.tensors.getPtr("candidate_selector.successor_codebook").?;
    const orig_succ = succ.*;
    defer succ.* = orig_succ;
    succ.form = .f16;
    try std.testing.expectError(error.UnsupportedPack, pack.validateQwen4Pack(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.message(), "successor_codebook") != null);
}
