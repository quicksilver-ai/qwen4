// SPDX-License-Identifier: Apache-2.0
//! The option list of the README ("Engine Options") is `route.ENGINE_OPTIONS`: every option once, with its values
//! and its default, and no option that the engine does not have.
//! A list item starts with: - `name` (<values>, default `<JSON>`): <text>

const std = @import("std");
const route = @import("qwen4").route;
const README = @embedFile("README.md");
const RECIPE_CHOICES = @embedFile("RECIPE-CHOICES.md");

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
        .string => try w.writeAll("string"),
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
    const chunk = "- `prefill_chunk` (integer `>= 0`, default `0`): ";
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

fn isEnvVarChar(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
}

fn extractSection(doc: []const u8, heading: []const u8) ?[]const u8 {
    const start = std.mem.indexOf(u8, doc, heading) orelse return null;
    const rest = doc[start + heading.len ..];
    const end = std.mem.indexOf(u8, rest, "\n## ") orelse rest.len;
    return rest[0..end];
}

fn collectBacktickEnvVars(allocator: std.mem.Allocator, text: []const u8, out: *std.StringHashMap(void)) !void {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, "`")) |open_i| {
        const start = open_i + 1;
        const close_i = std.mem.indexOfPos(u8, text, start, "`") orelse break;
        pos = close_i + 1;
        const token = text[start..close_i];
        if (!std.mem.startsWith(u8, token, "MLX_SERVE_QWEN4_") and !std.mem.startsWith(u8, token, "QWEN4_")) continue;
        var all_ident = token.len > 0;
        for (token) |c| {
            if (!isEnvVarChar(c)) {
                all_ident = false;
                break;
            }
        }
        if (all_ident) try out.put(try allocator.dupe(u8, token), {});
    }
}

fn collectQuotedEnvVarsFromSource(allocator: std.mem.Allocator, src: []const u8, out: *std.StringHashMap(void)) !void {
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw_line| {
        const trimmed = std.mem.trimStart(u8, raw_line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "//")) continue;
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, raw_line, pos, "\"")) |open_i| {
            const start = open_i + 1;
            const close_i = std.mem.indexOfPos(u8, raw_line, start, "\"") orelse break;
            pos = close_i + 1;
            const token = raw_line[start..close_i];
            if (!std.mem.startsWith(u8, token, "MLX_SERVE_QWEN4_") and !std.mem.startsWith(u8, token, "QWEN4_")) continue;
            var all_ident = token.len > 0;
            for (token) |c| {
                if (!isEnvVarChar(c)) {
                    all_ident = false;
                    break;
                }
            }
            if (!all_ident) continue;
            if (!out.contains(token)) {
                try out.put(try allocator.dupe(u8, token), {});
            }
        }
    }
}

fn validateSectionAKeys(allocator: std.mem.Allocator, doc: []const u8) !void {
    const sec_a = extractSection(doc, "\n## A. ") orelse return error.MissingSectionA;
    var doc_keys = std.StringHashMap(usize).init(allocator);
    defer doc_keys.deinit();

    var lines = std.mem.splitScalar(u8, sec_a, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "|")) continue;
        if (std.mem.startsWith(u8, line, "| Choice |") or std.mem.startsWith(u8, line, "|---")) continue;
        var cols = std.mem.splitScalar(u8, line, '|');
        _ = cols.next(); // leading empty
        _ = cols.next(); // Choice
        const key_col = std.mem.trim(u8, cols.next() orelse continue, " \t\r");
        if (key_col.len < 3 or key_col[0] != '`' or key_col[key_col.len - 1] != '`') continue;
        const key = key_col[1 .. key_col.len - 1];
        const gop = try doc_keys.getOrPut(key);
        if (!gop.found_existing) gop.value_ptr.* = 0;
        gop.value_ptr.* += 1;
    }

    for (route.ENGINE_OPTIONS) |opt| {
        const count = doc_keys.get(opt.name) orelse return error.MissingRecipeChoiceKey;
        if (count != 1) return error.DuplicateRecipeChoiceKey;
    }
    if (doc_keys.count() != route.ENGINE_OPTIONS.len) return error.ExtraRecipeChoiceKey;
}

fn validateEnvVarsAgainstDoc(
    allocator: std.mem.Allocator,
    doc: []const u8,
    code_vars: *const std.StringHashMap(void),
) !void {
    const sec_a = extractSection(doc, "\n## A. ") orelse return error.MissingSectionA;
    const sec_c = extractSection(doc, "\n## C. ") orelse return error.MissingSectionC;

    var doc_vars = std.StringHashMap(void).init(allocator);
    try collectBacktickEnvVars(allocator, sec_a, &doc_vars);
    try collectBacktickEnvVars(allocator, sec_c, &doc_vars);

    var cit = code_vars.keyIterator();
    while (cit.next()) |key| {
        if (!doc_vars.contains(key.*)) return error.UndocumentedEnvVar;
    }

    var dit = doc_vars.keyIterator();
    while (dit.next()) |key| {
        if (std.mem.eql(u8, key.*, "QWEN4_RDNA_HSACO_PATH")) continue;
        if (!code_vars.contains(key.*)) return error.StaleDocumentedEnvVar;
    }
}

test "recipe choices: docs/RECIPE-CHOICES.md Section A matches route.ENGINE_OPTIONS 1-to-1" {
    const a = std.testing.allocator;
    try validateSectionAKeys(a, RECIPE_CHOICES);

    // Red-first: dropping a documented key fails validateSectionAKeys.
    const dropped = try std.mem.replaceOwned(u8, a, RECIPE_CHOICES, "| `ngram_table` |", "| `missing_opt` |");
    defer a.free(dropped);
    try std.testing.expectError(error.MissingRecipeChoiceKey, validateSectionAKeys(a, dropped));
}

test "recipe choices: every MLX_SERVE_QWEN4_* and QWEN4_* env var in src/ and groups/ is documented in Section A or C" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var code_vars = std.StringHashMap(void).init(a);
    for ([_][]const u8{ "src", "groups" }) |root_dir_name| {
        var dir = try cwd.openDir(io, root_dir_name, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(a);
        defer walker.deinit();
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
            const rel = try std.fs.path.join(a, &.{ root_dir_name, entry.path });
            const bytes = try cwd.readFileAlloc(io, rel, a, .limited(4 * 1024 * 1024));
            try collectQuotedEnvVarsFromSource(a, bytes, &code_vars);
        }
    }

    try validateEnvVarsAgainstDoc(a, RECIPE_CHOICES, &code_vars);

    // Red-first 1: an undocumented env var in source fails validateEnvVarsAgainstDoc.
    var with_extra = std.StringHashMap(void).init(a);
    var it = code_vars.keyIterator();
    while (it.next()) |k| try with_extra.put(k.*, {});
    try collectQuotedEnvVarsFromSource(a, "const v = std.c.getenv(\"MLX_SERVE_QWEN4_UNLISTED_KNOB\");\n", &with_extra);
    try std.testing.expectError(error.UndocumentedEnvVar, validateEnvVarsAgainstDoc(a, RECIPE_CHOICES, &with_extra));

    // Red-first 2: a stale env var in docs/RECIPE-CHOICES.md fails validateEnvVarsAgainstDoc.
    const with_stale = try std.mem.replaceOwned(
        u8,
        a,
        RECIPE_CHOICES,
        "- `QWEN4_HOST_TEST`",
        "- `QWEN4_HOST_TEST`\n  - `MLX_SERVE_QWEN4_DEAD_STALE_VAR`",
    );
    try std.testing.expectError(error.StaleDocumentedEnvVar, validateEnvVarsAgainstDoc(a, with_stale, &code_vars));
}
