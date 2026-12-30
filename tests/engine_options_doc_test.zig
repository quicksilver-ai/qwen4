// SPDX-License-Identifier: Apache-2.0
//! The option list of the README ("Engine Options") is `route.ENGINE_OPTIONS`: every option once, with its values
//! and its default, and no option that the engine does not have.
//! A list item starts with: - `name` (<values>, default `<JSON>`): <text>

const std = @import("std");
const route = @import("qwen4").route;
const README = @embedFile("README.md");

/// The start of the list item for `option`, up to its text.
fn itemStart(buf: []u8, option: route.options_schema.OptionSpec) ![]const u8 {
    var w = std.Io.Writer.fixed(buf);
    try w.print("- `{s}` (", .{option.name});
    switch (option.kind) {
        .choice => for (option.choices, 0..) |choice, i| {
            try w.print("{s}`\"{s}\"`", .{ if (i == 0) "" else " | ", choice });
        },
        .boolean => try w.writeAll("`true` | `false`"),
        .integer => try w.print("integer `>= {d}`", .{option.min_int.?}),
        .path => try w.writeAll("path"),
        else => return error.KindWithoutForm,
    }
    try w.print(", default `{s}`): ", .{option.default_json});
    return w.buffered();
}

/// Compares `readme` with `ENGINE_OPTIONS` and returns the first item start that is missing, double or unknown.
fn firstDifference(buf: []u8, readme: []const u8) !?[]const u8 {
    const heading = "\n### Engine Options (";
    const start = std.mem.indexOf(u8, readme, heading) orelse return heading;
    const rest = readme[start + heading.len ..];
    const section = rest[0 .. std.mem.indexOf(u8, rest, "\n## ") orelse rest.len];
    for (route.ENGINE_OPTIONS) |option| {
        const item = try itemStart(buf, option);
        var found: usize = 0;
        var lines = std.mem.splitScalar(u8, section, '\n');
        while (lines.next()) |line| found += @intFromBool(std.mem.startsWith(u8, line, item) and line.len > item.len);
        if (found != 1) return item;
    }
    var items: usize = 0;
    var lines = std.mem.splitScalar(u8, section, '\n');
    while (lines.next()) |line| items += @intFromBool(std.mem.startsWith(u8, line, "- "));
    if (items != route.ENGINE_OPTIONS.len) return "an item that is not an engine option";
    return null;
}

test "engine options: the README lists every option once, with its values and its default" {
    var buf: [512]u8 = undefined;
    if (try firstDifference(&buf, README)) |item| {
        std.debug.print("README.md, \"Engine Options\": expected exactly one item: {s}\n", .{item});
        return error.ReadmeDiffersFromEngineOptions;
    }
}

test "engine options: a missing, double, changed or unknown item in the README is found" {
    const a = std.testing.allocator;
    var buf: [512]u8 = undefined;
    const list = "\n### Engine Options (";
    const chunk = "- `prefill_chunk` (integer `>= 0`, default `512`): ";
    const Case = struct { old: []const u8, new: []const u8, expected: []const u8 };
    for ([_]Case{
        .{ .old = chunk, .new = "", .expected = chunk },
        .{ .old = chunk, .new = chunk ++ "text\n" ++ chunk, .expected = chunk },
        .{ .old = chunk, .new = "- `prefill_chunk` (integer `>= 0`, default `2048`): ", .expected = chunk },
        .{ .old = chunk, .new = "- `no_option` (path, default `\"\"`): text\n" ++ chunk, .expected = "an item that is not an engine option" },
        .{ .old = list, .new = "\n### Options (", .expected = list },
    }) |case| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, README, case.old));
        const changed = try std.mem.replaceOwned(u8, a, README, case.old, case.new);
        defer a.free(changed);
        try std.testing.expectEqualStrings(case.expected, (try firstDifference(&buf, changed)) orelse "no difference");
    }
}
