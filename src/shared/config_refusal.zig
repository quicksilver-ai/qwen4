// SPDX-License-Identifier: Apache-2.0
//! The one place that refuses a value of a config file or of the metadata of a GGUF (#411). `refuse` cannot be called without the file, the key, the
//! value and what is allowed, and it is the only code that returns `error.ConfigRefused`. A function that reads a config
//! file has the error set `Error`, so a refusal without a reason does not compile.

const std = @import("std");

pub const Error = error{ ConfigRefused, OutOfMemory };

/// The text of a refusal. A text that is too long ends with "...".
pub const Text = struct {
    buf: [1024]u8 = @splat(0),
    len: usize = 0,

    pub fn slice(self: *const Text) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn setFmt(self: *Text, comptime fmt: []const u8, args: anytype) void {
        self.len = printCut(&self.buf, fmt, args).len;
    }
};

/// Prints into `buf`. A text that does not fit is cut and ends with "...".
pub fn printCut(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    w.print(fmt, args) catch {
        @memcpy(buf[buf.len - 3 ..], "...");
        return buf;
    };
    return w.buffered();
}

/// Where a value is, in the words of the file: `config.json: text_config.quantization_config.bits`.
pub const Place = struct {
    file: []const u8,
    /// The objects around the key, outermost first. An empty one is left out.
    sections: [3][]const u8 = @splat(""),
    /// Empty: the whole file.
    key: []const u8 = "",
    /// The entry of a list.
    index: ?usize = null,

    pub fn format(self: Place, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("{s}: ", .{self.file});
        if (self.key.len == 0) return w.writeAll("the file");
        for (self.sections) |s| if (s.len > 0) try w.print("{s}.", .{s});
        try w.writeAll(self.key);
        if (self.index) |i| try w.print("[{d}]", .{i});
    }
};

pub const Value = union(enum) {
    json: std.json.Value,
    int: u64,
    float: f64,
    /// Printed with the digits of a 32-bit float: 1e-6, not 9.999999974752427e-7.
    float32: f32,
    /// A list of this many entries.
    list: u64,
    missing,
    /// For a value that is better described than printed.
    words: []const u8,

    fn printFloat(w: *std.Io.Writer, f: anytype) std.Io.Writer.Error!void {
        const size = @abs(f);
        // Without an exponent, 1e300 has 301 digits.
        return if (size == 0 or (size >= 1e-3 and size < 1e15)) w.print("{d}", .{f}) else w.print("{e}", .{f});
    }

    pub fn format(self: Value, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self) {
            .missing => return w.writeAll("missing"),
            .int => |n| return w.print("{d}", .{n}),
            inline .float, .float32 => |f| return printFloat(w, f),
            .list => |n| return w.print("a list of {d} entries", .{n}),
            .words => |s| return w.writeAll(s),
            .json => |v| switch (v) {
                .null => return w.writeAll("null"),
                .bool => |b| return w.print("{}", .{b}),
                .integer => |n| return w.print("{d}", .{n}),
                .float => |f| return printFloat(w, f),
                .number_string => |s| return w.writeAll(s),
                .array => |a| return w.print("a list of {d} entries", .{a.items.len}),
                .object => return w.writeAll("an object"),
                // A template can be long, and the end of the text says what is allowed.
                .string => |s| return if (s.len <= 80) w.print("\"{s}\"", .{s}) else w.print("\"{s}...\"", .{s[0..80]}),
            },
        }
    }
};

/// Writes `<file>: <key> is <value>, it must be <allowed>` to `sink`, which has a `setFmt` that cuts long texts.
pub fn refuse(sink: anytype, place: Place, value: Value, comptime allowed: []const u8, args: anytype) error{ConfigRefused} {
    sink.setFmt("{f} is {f}, it must be " ++ allowed, .{ place, value } ++ args);
    return error.ConfigRefused;
}

/// One object of a config file. It knows where it is, so every refusal names the full key.
pub fn Reader(comptime Sink: type) type {
    return struct {
        const Self = @This();

        obj: std.json.ObjectMap,
        file: []const u8,
        sections: [3][]const u8 = @splat(""),
        sink: Sink,

        pub fn refuseKey(self: Self, key: []const u8, value: Value, comptime allowed: []const u8, args: anytype) error{ConfigRefused} {
            return refuse(self.sink, .{ .file = self.file, .sections = self.sections, .key = key }, value, allowed, args);
        }

        pub fn refuseEntry(self: Self, key: []const u8, index: usize, value: Value, comptime allowed: []const u8, args: anytype) error{ConfigRefused} {
            return refuse(self.sink, .{ .file = self.file, .sections = self.sections, .key = key, .index = index }, value, allowed, args);
        }

        /// The value at `key`, null if the key is absent or `null`: published configs write `null` for a value that they
        /// do not set.
        pub fn get(self: Self, key: []const u8) ?std.json.Value {
            const v = self.obj.get(key) orelse return null;
            return if (v == .null) null else v;
        }

        /// The number at `key`. A value that is no `T` is refused: the default of the engine in its place would run
        /// another model than the file describes.
        pub fn number(self: Self, comptime T: type, key: []const u8) error{ConfigRefused}!?T {
            const v = self.get(key) orelse return null;
            if (T == f32) {
                const f: f32 = switch (v) {
                    .float => |f| @floatCast(f),
                    .integer => |i| @floatFromInt(i),
                    else => std.math.inf(f32),
                };
                return if (std.math.isFinite(f)) f else self.refuseKey(key, .{ .json = v }, "a number in the range of a 32-bit float", .{});
            }
            if (v == .integer) if (std.math.cast(T, v.integer)) |n| return n;
            return self.refuseKey(key, .{ .json = v }, "a whole number from 0 to {d}", .{std.math.maxInt(T)});
        }

        pub fn boolean(self: Self, key: []const u8) error{ConfigRefused}!?bool {
            const v = self.get(key) orelse return null;
            return if (v == .bool) v.bool else self.refuseKey(key, .{ .json = v }, "true or false", .{});
        }

        /// The text at `key`; an empty one is refused.
        pub fn string(self: Self, key: []const u8) error{ConfigRefused}!?[]const u8 {
            const v = self.get(key) orelse return null;
            return if (v == .string and v.string.len > 0) v.string else self.refuseKey(key, .{ .json = v }, "a text that is not empty", .{});
        }

        pub fn list(self: Self, key: []const u8) error{ConfigRefused}!?[]const std.json.Value {
            const v = self.get(key) orelse return null;
            return if (v == .array) v.array.items else self.refuseKey(key, .{ .json = v }, "a list", .{});
        }

        pub fn object(self: Self, key: []const u8) error{ConfigRefused}!?Self {
            return if (self.get(key)) |v| try self.within(key, v) else null;
        }

        /// The object `v`, which is at `key`.
        pub fn within(self: Self, key: []const u8, v: std.json.Value) error{ConfigRefused}!Self {
            if (v != .object) return self.refuseKey(key, .{ .json = v }, "an object", .{});
            var sub = self;
            sub.obj = v.object;
            for (&sub.sections) |*s| if (s.len == 0) {
                s.* = key;
                break;
            };
            return sub;
        }
    };
}

/// Parses a whole config file. Its root must be an object. `arena` holds the values, and the keys that the file has.
pub fn parseFile(arena: std.mem.Allocator, file: []const u8, raw: []const u8, sink: anytype) Error!Reader(@TypeOf(sink)) {
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{}) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        var buf: [96]u8 = undefined;
        return refuse(sink, .{ .file = file }, .{ .words = printCut(&buf, "not valid JSON ({s})", .{@errorName(err)}) }, "one JSON object, without a key that is there twice", .{});
    };
    if (parsed != .object) return refuse(sink, .{ .file = file }, .{ .json = parsed }, "one JSON object", .{});
    return .{ .obj = parsed.object, .file = file, .sink = sink };
}

test "config refusal: the text names the file, the whole key, the value and what is allowed" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var text: Text = .{};
    const root = try parseFile(arena.allocator(), "config.json", "{\"a\":{\"b\":{\"c\":-1,\"d\":\"\",\"e\":[1,2]}},\"n\":null}", &text);
    const b = (try (try root.object("a")).?.object("b")).?;
    try std.testing.expectError(error.ConfigRefused, b.number(u32, "c"));
    try std.testing.expectEqualStrings("config.json: a.b.c is -1, it must be a whole number from 0 to 4294967295", text.slice());
    try std.testing.expectError(error.ConfigRefused, b.string("d"));
    try std.testing.expectEqualStrings("config.json: a.b.d is \"\", it must be a text that is not empty", text.slice());
    try std.testing.expectError(error.ConfigRefused, b.boolean("e"));
    try std.testing.expectEqualStrings("config.json: a.b.e is a list of 2 entries, it must be true or false", text.slice());
    try std.testing.expect(try root.number(u32, "n") == null and try root.object("x") == null);
    for ([_][]const u8{ "{", "{\"a\":1,\"a\":2}" }) |bad| {
        try std.testing.expectError(error.ConfigRefused, parseFile(arena.allocator(), "config.json", bad, &text));
        try std.testing.expect(std.mem.startsWith(u8, text.slice(), "config.json: the file is not valid JSON ("));
    }
    try std.testing.expectError(error.ConfigRefused, parseFile(arena.allocator(), "config.json", "[]", &text));
    try std.testing.expectEqualStrings("config.json: the file is a list of 0 entries, it must be one JSON object", text.slice());
}

test "config refusal: a long text is cut, never emptied" {
    var text: Text = .{};
    text.setFmt("{s}", .{&@as([2000]u8, @splat('x'))});
    try std.testing.expectEqual(text.buf.len, text.len);
    try std.testing.expect(std.mem.endsWith(u8, text.slice(), "xx..."));
}
