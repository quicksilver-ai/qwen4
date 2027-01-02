// SPDX-License-Identifier: Apache-2.0
//! `qs_engine_pack_bytes_v1` (quicksilver#2381): the memory of a pack that is not on the disk.

const std = @import("std");
const testing = std.testing;
const qwen4 = @import("qwen4");
const lists = qwen4.pack_lists;
const vt = qwen4.vtable;

const GIB: u64 = 1 << 30;

var no_ctx: u8 = 0;
const test_host: vt.Host = .{ .ctx = &no_ctx, .log = quiet, .wake = noWake };
fn quiet(_: *anyopaque, _: *const vt.LogMsg) callconv(.c) void {}
fn noWake(_: *anyopaque) callconv(.c) void {}

fn packBytes(source: []const u8, budget: u64, options: []const u8, why: *vt.Verdict) ?u64 {
    const o: vt.Open = .{
        .model_dir = vt.Str.of(""),
        .model_type = vt.Str.of(""),
        .config_json = vt.Str.of(""),
        .context = 0,
        .max_concurrent = 1,
        .memory_budget = budget,
        .settings_json = vt.Str.of(""),
        .options_json = vt.Str.of(options),
        .host = &test_host,
    };
    var bytes: u64 = 0;
    why.* = qwen4.engine_entry.qs_engine_pack_bytes_v1(&o, vt.Str.of(source), &bytes);
    return if (why.isOk()) bytes else null;
}

fn expectBytes(source: []const u8, budget: u64, options: []const u8) !u64 {
    var why: vt.Verdict = .{};
    return packBytes(source, budget, options, &why) orelse {
        std.debug.print("{s}: {s}\n", .{ source, why.whySlice() });
        return error.Refused;
    };
}

fn sourceOf(name: []const u8) []const u8 {
    for (&lists.LISTS) |*l| if (std.mem.eql(u8, l.name, name)) return l.source();
    unreachable;
}

test "pack_bytes: HINT4-E2-P4 fits a 24 GB Mac with the table on the disk, and not 12 GiB" {
    const source = sourceOf("Qwen4-35B-A3B-HINT4-E2-P4");
    const options = "{\"draft_model\":\"Qwen4-35B-A3B-Dflash2\"}";
    try testing.expect(try expectBytes(source, 20 * GIB, options) <= 20 * GIB);
    try testing.expect(try expectBytes(source, 12 * GIB, options) > 12 * GIB);
}

test "pack_bytes: a pack, a revision or a drafter that the engine does not know is refused by its name" {
    var why: vt.Verdict = .{};
    for ([_][]const u8{ "", "Qwen4-35B-A3B-HINT4-E2-P4", "hf://OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4@0000000000000000000000000000000000000000" }) |source| {
        try testing.expectEqual(null, packBytes(source, 0, "", &why));
        try testing.expectEqual(vt.Verdict.Code.unsupported, why.code);
        try testing.expect(std.mem.indexOf(u8, why.whySlice(), source) != null);
    }
    try testing.expectEqual(null, packBytes(sourceOf("Qwen4-35B-A3B-HINT4-E2-P4"), 0, "{\"draft_model\":\"/no/such/drafter\"}", &why));
    try testing.expect(std.mem.indexOf(u8, why.whySlice(), "draft_model '/no/such/drafter'") != null);
}
