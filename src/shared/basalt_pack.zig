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

pub const Pack = struct {
    arena: std.heap.ArenaAllocator,
    sections: std.StringHashMapUnmanaged(Range) = .empty,
    tensors: Table = .empty,
    int8: Table = .empty,
    experts: []const ExpertLayer = &.{},
    experts_per_layer: u32 = 0,
    ple: PleConsts = .{},
    mtp: ?MtpPack = null,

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
        dense_i8: struct { tensors: std.json.ArrayHashMap(I8) },
        hc_fp8: struct { tensors: std.json.ArrayHashMap(Fp8) },
        head_i8: struct { in: u64, out: u64, scales_offset: u64 },
        tensors: std.json.ArrayHashMap(Gguf),
        gguf_kv: ?GgufKv = null,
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
            if (kv.@"qwen4exp.ple.layer_multipliers") |m| {
                if (kv.@"qwen4exp.ple.head_vocab_sizes") |v| {
                    if (kv.@"qwen4exp.ple.head_offsets") |o| {
                        if (m.len == 3 and v.len == 16 and o.len == 16) {
                            @memcpy(&self.ple.mult, m[0..3]);
                            @memcpy(&self.ple.vocab, v[0..16]);
                            @memcpy(&self.ple.offset, o[0..16]);
                            if (kv.@"qwen4exp.ple.eos_token_id") |eos| self.ple.eos = @intCast(eos);
                            self.ple.present = true;
                        }
                    }
                }
            }
        }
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
        if (mtp.draft_vocab) |dv| {
            if (dv.bytes == 0 or dv.bytes % 4 != 0)
                return why.invalid("section 'mtp/draft_vocab' has {d} bytes (not a non-empty multiple of 4)", .{dv.bytes});
        }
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

// Set QWEN4_BASALT_PACK to check a real pack.
test "basalt_pack: the published Qwen4 35B pack has every tensor of its 40 layers" {
    const path = std.c.getenv("QWEN4_BASALT_PACK") orelse return error.SkipZigTest;
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY });
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    const File = struct {
        fd: c_int,
        len: u64,
        fn size(f: @This()) u64 {
            return f.len;
        }
        fn readAt(f: @This(), offset: u64, dst: []u8) !void {
            var done: usize = 0;
            while (done < dst.len) {
                const n = std.c.pread(f.fd, dst[done..].ptr, dst.len - done, @intCast(offset + done));
                if (n <= 0) return error.EndOfStream;
                done += @intCast(n);
            }
        }
    };
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    var why: Why = .{};
    errdefer std.debug.print("{s}\n", .{why.message()});
    var pack = try Pack.open(std.testing.allocator, File{ .fd = fd, .len = @intCast(end) }, &why);
    defer pack.deinit();
    try std.testing.expectEqual(@as(usize, 40), pack.experts.len);
    try std.testing.expectEqual(@as(u32, 256), pack.experts_per_layer);
    var gdn: u32 = 0;
    for (0..40) |l| {
        for ([_][]const u8{ "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_ffn_down", "hc_ffn_up", "ffn_gate_inp" }) |n|
            try expectTensor(&pack.tensors, l, n);
        for ([_][]const u8{ "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp" }) |n| try expectTensor(&pack.int8, l, n);
        var buf: [64]u8 = undefined;
        if (pack.int8.contains(try std.fmt.bufPrint(&buf, "blk.{d}.attn_qkv.weight", .{l}))) {
            gdn += 1;
            for ([_][]const u8{ "attn_gate", "ssm_out" }) |n| try expectTensor(&pack.int8, l, n);
            for ([_][]const u8{ "ssm_conv1d", "ssm_alpha", "ssm_beta", "ssm_norm" }) |n| try expectTensor(&pack.tensors, l, n);
        } else {
            for ([_][]const u8{ "attn_q", "attn_k", "attn_v", "attn_output", "indexer.q_proj", "indexer.k_proj" }) |n| try expectTensor(&pack.int8, l, n);
            for ([_][]const u8{ "attn_q_norm", "attn_k_norm", "indexer.q_proj", "indexer.k_proj" }) |n| try expectTensor(&pack.tensors, l, n);
        }
    }
    try std.testing.expect(pack.int8.contains("output.weight"));
    try std.testing.expectEqual(Form.iq4_nl, pack.tensors.get("per_layer_token_embd.weight").?.form);
    try std.testing.expectEqual(@as(u32, 30), gdn);
    const mtp = pack.mtp orelse return error.TestUnexpectedResult;
    try std.testing.expect(mtp.tensors.contains("fc_embedding.weight"));
    try std.testing.expect(mtp.tensors.contains("self_attn.q_proj.weight"));
    try std.testing.expect(mtp.draft_vocab != null);
}

fn expectTensor(table: *const Table, layer: usize, name: []const u8) !void {
    var buf: [64]u8 = undefined;
    const full = try std.fmt.bufPrint(&buf, "blk.{d}.{s}.weight", .{ layer, name });
    if (!table.contains(full)) {
        std.debug.print("missing {s}\n", .{full});
        return error.TestUnexpectedResult;
    }
}
