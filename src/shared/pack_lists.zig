// SPDX-License-Identifier: Apache-2.0
//! The packs that `quickpack.yaml` pins, as far as a load plan reads them: headers, small JSON files and a few values.
//! `pack_fs` opens a pack by a path below `ROOT` from here, so `qs_engine_pack_bytes_v1` plans a pack that is not on the
//! disk with the same planner as `open`. `scripts/update-pack-manifests.sh` writes `src/pack_lists/`.

const std = @import("std");
const st = @import("safetensors_manifest.zig");

const Allocator = std.mem.Allocator;

/// The folder that holds every listed pack. It has no separator at its start, so it is no path that a user has by chance.
pub const ROOT = "qwen4-list:";

pub const SAFETENSORS = "model.safetensors";

pub const File = struct { name: []const u8, data: []const u8 };

pub const List = struct {
    name: []const u8,
    files: []const File,

    fn file(self: *const List, name: []const u8) ?[]const u8 {
        for (self.files) |f| if (std.mem.eql(u8, f.name, name)) return f.data;
        return null;
    }

    /// The `source:` of the pack in quickpack.yaml.
    pub fn source(self: *const List) []const u8 {
        const tensors = self.file("tensors.tsv").?;
        return tensors["# ".len .. std.mem.indexOfScalar(u8, tensors, '\n').?];
    }

    fn isGguf(self: *const List) bool {
        return self.file("files.tsv") != null;
    }

    /// The name of file `i` of the published pack, or null after the last one. Only the files that the plan needs.
    pub fn fileName(self: *const List, i: usize) ?[]const u8 {
        var n = i;
        for (self.files) |f| {
            if (std.mem.endsWith(u8, f.name, ".tsv")) continue;
            if (n == 0) return f.name;
            n -= 1;
        }
        return if (n == 0 and !self.isGguf()) SAFETENSORS else null;
    }

    pub fn open(self: *const List, allocator: Allocator, name: []const u8) OpenError!OpenFile {
        if (std.mem.endsWith(u8, name, ".tsv")) return error.NotFound;
        if (!self.isGguf() and std.mem.eql(u8, name, SAFETENSORS)) return self.safetensors(allocator);
        const data = self.file(name) orelse return error.NotFound;
        if (!std.mem.endsWith(u8, name, ".gguf")) return .{ .allocator = allocator, .head = data, .size = data.len };
        var rows = std.mem.tokenizeScalar(u8, self.file("files.tsv").?, '\n');
        while (rows.next()) |row| {
            const tab = std.mem.indexOfScalar(u8, row, '\t') orelse return error.InvalidList;
            if (!std.mem.eql(u8, row[0..tab], name)) continue;
            return .{ .allocator = allocator, .head = data, .size = std.fmt.parseInt(u64, row[tab + 1 ..], 10) catch return error.InvalidList };
        }
        return error.InvalidList;
    }

    /// One SafeTensors file with every tensor of the pack.
    fn safetensors(self: *const List, allocator: Allocator) OpenError!OpenFile {
        var head: std.Io.Writer.Allocating = .init(allocator);
        defer head.deinit();
        var values: std.ArrayList(Value) = .empty;
        errdefer freeValues(allocator, &values);
        const w = &head.writer;
        w.splatByteAll(' ', 8) catch return error.OutOfMemory; // the length of the JSON text
        var end: u64 = 0;
        var rows = std.mem.tokenizeScalar(u8, self.file("tensors.tsv").?, '\n');
        while (rows.next()) |text| {
            if (text[0] == '#') continue;
            const row = try Row.parse(text);
            var layers: Numbers = .{ .text = row.layers };
            while (try layers.next()) |layer| {
                var shards: Numbers = .{ .text = row.shards };
                while (try shards.next()) |shard| {
                    var name_buf: [320]u8 = undefined;
                    const name = try row.name(&name_buf, layer, shard);
                    const start = end;
                    end = std.math.add(u64, start, row.bytes) catch return error.InvalidList;
                    w.print("{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{ if (start == 0) "{" else ",", name, row.dtype, row.shape(), start, end }) catch return error.OutOfMemory;
                    const encoded = try self.value(name) orelse continue;
                    const decoder = std.base64.standard.Decoder;
                    const len = decoder.calcSizeForSlice(encoded) catch return error.InvalidList;
                    if (len == 0 or len > row.bytes) return error.InvalidList;
                    const bytes = try allocator.alloc(u8, len);
                    errdefer allocator.free(bytes);
                    decoder.decode(bytes, encoded) catch return error.InvalidList;
                    try values.append(allocator, .{ .offset = start, .bytes = bytes });
                }
            }
        }
        if (end == 0) return error.InvalidList;
        w.writeByte('}') catch return error.OutOfMemory;
        if (values.items.len != self.valueCount()) return error.InvalidList;

        const bytes = try head.toOwnedSlice();
        errdefer allocator.free(bytes);
        std.mem.writeInt(u64, bytes[0..8], bytes.len - 8, .little);
        for (values.items) |*v| v.offset += bytes.len;
        const size = std.math.add(u64, bytes.len, end) catch return error.InvalidList;
        return .{ .allocator = allocator, .head = bytes, .owns_head = true, .values = try values.toOwnedSlice(allocator), .size = size };
    }

    fn value(self: *const List, name: []const u8) error{InvalidList}!?[]const u8 {
        var rows = std.mem.tokenizeScalar(u8, self.file("values.tsv") orelse return null, '\n');
        while (rows.next()) |row| {
            const tab = std.mem.indexOfScalar(u8, row, '\t') orelse return error.InvalidList;
            if (std.mem.eql(u8, row[0..tab], name)) return row[tab + 1 ..];
        }
        return null;
    }

    fn valueCount(self: *const List) usize {
        return std.mem.count(u8, self.file("values.tsv") orelse return 0, "\n");
    }
};

pub const OpenError = error{
    NotFound,
    /// A file in `src/pack_lists/` is not as the script writes it.
    InvalidList,
    OutOfMemory,
};

const Value = struct { offset: u64, bytes: []u8 };

fn freeValues(allocator: Allocator, values: *std.ArrayList(Value)) void {
    for (values.items) |v| allocator.free(v.bytes);
    values.deinit(allocator);
}

/// A file of a listed pack. It has the size of the published file, but only some of its bytes.
pub const OpenFile = struct {
    allocator: Allocator,
    /// The first bytes of the file.
    head: []const u8,
    owns_head: bool = false,
    values: []Value = &.{},
    size: u64,

    pub fn close(self: *OpenFile) void {
        for (self.values) |v| self.allocator.free(v.bytes);
        self.allocator.free(self.values);
        if (self.owns_head) self.allocator.free(self.head);
    }

    /// Fails for a byte that is not in the list. So a plan that needs one is refused, not wrong.
    pub fn readAt(self: *const OpenFile, offset: u64, dst: []u8) error{NotListed}!void {
        if (copyFrom(self.head, 0, offset, dst)) return;
        for (self.values) |v| if (copyFrom(v.bytes, v.offset, offset, dst)) return;
        return error.NotListed;
    }

    fn copyFrom(bytes: []const u8, at: u64, offset: u64, dst: []u8) bool {
        if (offset < at) return false;
        const skip = offset - at;
        if (skip > bytes.len or dst.len > bytes.len - skip) return false;
        @memcpy(dst, bytes[@intCast(skip)..][0..dst.len]);
        return true;
    }
};

/// A row of tensors.tsv: a tensor name in which L and S stand for the numbers of `layers` and `shards`.
const Row = struct {
    template: []const u8,
    layers: []const u8,
    shards: []const u8,
    dtype: []const u8,
    bytes: u64,
    shape_buf: [128]u8,
    shape_len: usize,

    fn parse(text: []const u8) error{InvalidList}!Row {
        var cells = std.mem.splitScalar(u8, text, '\t');
        var row: Row = undefined;
        row.template = cells.next() orelse return error.InvalidList;
        row.layers = cells.next() orelse return error.InvalidList;
        row.shards = cells.next() orelse return error.InvalidList;
        row.dtype = cells.next() orelse return error.InvalidList;
        const dims = cells.next() orelse return error.InvalidList;
        if (dims.len > row.shape_buf.len) return error.InvalidList;
        row.bytes = st.dtypeBytes(row.dtype) orelse return error.InvalidList;
        var each = std.mem.splitScalar(u8, dims, 'x');
        while (each.next()) |d| {
            const n = std.fmt.parseInt(u64, d, 10) catch return error.InvalidList;
            row.bytes = std.math.mul(u64, row.bytes, n) catch return error.InvalidList;
        }
        if (row.bytes == 0) return error.InvalidList;
        row.shape_len = dims.len;
        _ = std.mem.replace(u8, dims, "x", ",", &row.shape_buf);
        return row;
    }

    fn shape(self: *const Row) []const u8 {
        return self.shape_buf[0..self.shape_len];
    }

    fn name(self: *const Row, buf: []u8, layer: ?u32, shard: ?u32) error{InvalidList}![]const u8 {
        var w: std.Io.Writer = .fixed(buf);
        var rest = self.template;
        for ([_]?u32{ layer, shard }, [_][]const []const u8{ &.{"layers.L"}, &.{ "shard_S", "shard.S", "shards_S", "shards.S" } }) |number, markers| {
            const n = number orelse continue;
            const at = for (markers) |m| {
                if (std.mem.indexOf(u8, rest, m)) |i| break i + m.len - 1;
            } else return error.InvalidList;
            w.print("{s}{d}", .{ rest[0..at], n }) catch return error.InvalidList;
            rest = rest[at + 1 ..];
        }
        w.writeAll(rest) catch return error.InvalidList;
        return w.buffered();
    }
};

/// The numbers of "0-2,4". For "-", a name without a number, it gives null once as the number.
const Numbers = struct {
    text: []const u8,
    at: u32 = 0,
    last: ?u32 = null,

    fn next(self: *Numbers) error{InvalidList}!??u32 {
        if (std.mem.eql(u8, self.text, "-")) {
            self.text = "";
            return @as(?u32, null);
        }
        if (self.last) |last| if (self.at < last) {
            self.at += 1;
            return self.at;
        };
        if (self.text.len == 0) return null;
        const comma = std.mem.indexOfScalar(u8, self.text, ',') orelse self.text.len;
        const part = self.text[0..comma];
        self.text = self.text[@min(comma + 1, self.text.len)..];
        const dash = std.mem.indexOfScalar(u8, part, '-') orelse part.len;
        self.at = std.fmt.parseInt(u32, part[0..dash], 10) catch return error.InvalidList;
        self.last = if (dash == part.len) self.at else std.fmt.parseInt(u32, part[dash + 1 ..], 10) catch return error.InvalidList;
        if (self.last.? < self.at) return error.InvalidList;
        return self.at;
    }
};

fn embed(comptime name: []const u8, comptime files: []const []const u8) List {
    comptime var all: [files.len]File = undefined;
    inline for (files, &all) |f, *out| out.* = .{ .name = f, .data = @embedFile("../pack_lists/" ++ name ++ "/" ++ f) };
    const done = all;
    return .{ .name = name, .files = &done };
}

const HINT_FILES = &[_][]const u8{ "tensors.tsv", "values.tsv", "config.json" };

/// Every folder in `src/pack_lists/`.
pub const LISTS = [_]List{
    embed("Qwen4-35B-A3B-HINT8", HINT_FILES),
    embed("Qwen4-35B-A3B-HINT8-E6-P4", HINT_FILES),
    embed("Qwen4-35B-A3B-HINT8-E5-P4", HINT_FILES),
    embed("Qwen4-35B-A3B-HINT8-E4-P4", HINT_FILES),
    embed("Qwen4-35B-A3B-HINT6-E4-P4", HINT_FILES),
    embed("Qwen4-35B-A3B-HINT5-E3-P4", HINT_FILES),
    embed("Qwen4-35B-A3B-HINT4-E2-P4", HINT_FILES),
    embed("Qwen4-35B-A3B-oQ4e-mtp", HINT_FILES),
    embed("Qwen4-35B-A3B-GGUF-UD-Q4_K_M", &.{ "tensors.tsv", "files.tsv", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf" }),
    embed("Qwen4-35B-A3B-NGRAM-HINT4", &.{ "tensors.tsv", "ple_ngram_table.json" }),
    embed("Qwen4-35B-A3B-Dflash2", &.{ "tensors.tsv", "config.json" }),
};

pub fn isListed(path: []const u8) bool {
    return std.mem.startsWith(u8, path, ROOT);
}

/// The list with the path `ROOT/<name>`.
pub fn find(path: []const u8) ?*const List {
    if (!isListed(path)) return null;
    const name = std.mem.trim(u8, path[ROOT.len..], "/");
    for (&LISTS) |*l| if (std.mem.eql(u8, l.name, name)) return l;
    return null;
}

/// The list of the pack with exactly this `source:` in quickpack.yaml.
pub fn bySource(source: []const u8) ?*const List {
    for (&LISTS) |*l| if (std.mem.eql(u8, l.source(), source)) return l;
    return null;
}

test "pack_lists: names and numbers of a row" {
    const testing = std.testing;
    const row = try Row.parse("m.layers.L.ple.shards.S.weight\t1,3-4\t0-1\tU32\t10x16");
    try testing.expectEqual(@as(u64, 640), row.bytes);
    try testing.expectEqualStrings("10,16", row.shape());
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(testing.allocator);
    var layers: Numbers = .{ .text = row.layers };
    while (try layers.next()) |layer| {
        var shards: Numbers = .{ .text = row.shards };
        while (try shards.next()) |shard| {
            var buf: [64]u8 = undefined;
            try got.print(testing.allocator, "{s}\n", .{try row.name(&buf, layer, shard)});
        }
    }
    try testing.expectEqualStrings(
        \\m.layers.1.ple.shards.0.weight
        \\m.layers.1.ple.shards.1.weight
        \\m.layers.3.ple.shards.0.weight
        \\m.layers.3.ple.shards.1.weight
        \\m.layers.4.ple.shards.0.weight
        \\m.layers.4.ple.shards.1.weight
        \\
    , got.items);

    const plain = try Row.parse("norm.weight\t-\t-\tBF16\t8");
    var none: Numbers = .{ .text = plain.layers };
    const number = (try none.next()).?;
    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("norm.weight", try plain.name(&buf, number, number));
    try testing.expect(try none.next() == null);

    for ([_][]const u8{ "a\t-\t-\tU8", "a\t-\t-\tQ9\t4", "a\t-\t-\tU8\t4x", "a\t-\t-\tU8\t0" }) |bad| try testing.expectError(error.InvalidList, Row.parse(bad));
    var backwards: Numbers = .{ .text = "4-2" };
    try testing.expectError(error.InvalidList, backwards.next());
}

test "pack_lists: a file has its header and its values, and every other byte is an error" {
    const testing = std.testing;
    const list: List = .{ .name = "x", .files = &.{
        .{ .name = "tensors.tsv", .data = "# hf://o/x@1\n# name\na.weight\t-\t-\tU8\t100\nb.scale\t-\t-\tBF16\t1\n" },
        .{ .name = "values.tsv", .data = "b.scale\tgD8=\n" },
        .{ .name = "config.json", .data = "{}" },
    } };
    try testing.expectEqualStrings("hf://o/x@1", list.source());
    try testing.expectEqualStrings("config.json", list.fileName(0).?);
    try testing.expectEqualStrings(SAFETENSORS, list.fileName(1).?);
    try testing.expectEqual(null, list.fileName(2));
    try testing.expectError(error.NotFound, list.open(testing.allocator, "values.tsv"));

    var f = try list.open(testing.allocator, SAFETENSORS);
    defer f.close();
    try testing.expectEqual(f.head.len + 102, f.size);
    var manifest = try st.parseSafetensorsHeader(testing.allocator, f.head);
    defer manifest.deinit();
    try testing.expect(manifest.fitsInFile(f.size));
    const b = manifest.find("b.scale").?;
    var two: [2]u8 = undefined;
    try f.readAt(manifest.data_base_offset + b.data_start, &two);
    try testing.expectEqualSlices(u8, &.{ 0x80, 0x3f }, &two);
    try testing.expectError(error.NotListed, f.readAt(manifest.data_base_offset, &two));
    try testing.expectError(error.NotListed, f.readAt(f.head.len - 1, &two));
    try testing.expectError(error.NotListed, f.readAt(f.size - 1, &two));
}
