// SPDX-License-Identifier: Apache-2.0
//! Runs Quickpack's static supply-chain & fixture scanner (`packages/quickpack/src/scanner.zig`)
//! over the repo source tree and fails closed on any HIGH finding so raw binary fixtures or
//! scanner-blocking files can never break `qpk install`.

const std = @import("std");
const scanner = @import("quickpack_scanner");

fn shouldSkipTopLevel(name: []const u8) bool {
    return std.mem.eql(u8, name, ".git") or
        std.mem.eql(u8, name, ".zig-cache") or
        std.mem.eql(u8, name, "zig-out") or
        std.mem.eql(u8, name, "zig-pkg") or
        std.mem.eql(u8, name, ".quickpack") or
        std.mem.eql(u8, name, ".claude") or
        std.mem.eql(u8, name, ".DS_Store");
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: qwen4-qpk-scan <path> [path...]\n", .{});
        std.process.exit(2);
    }

    var targets = std.ArrayList([]const u8).empty;
    defer targets.deinit(gpa);

    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, ".")) {
            var dir = try std.Io.Dir.cwd().openDir(init.io, ".", .{ .iterate = true });
            defer dir.close(init.io);
            var it = dir.iterate();
            while (try it.next(init.io)) |entry| {
                if (shouldSkipTopLevel(entry.name)) continue;
                try targets.append(gpa, try init.arena.allocator().dupe(u8, entry.name));
            }
        } else {
            try targets.append(gpa, arg);
        }
    }
    std.mem.sort([]const u8, targets.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);

    var total_files: usize = 0;
    var total_bytes: u64 = 0;
    var total_high: usize = 0;
    var total_warnings: usize = 0;

    for (targets.items) |target| {
        var rep = try scanner.scanPath(gpa, target, .package);
        defer rep.deinit();
        total_files += rep.files_scanned;
        total_bytes += rep.bytes_scanned;
        total_high += rep.high_count;
        total_warnings += rep.warning_count;
        for (rep.findings.items) |f| {
            if (f.severity == .high) {
                std.debug.print("[HIGH] {s}:{d} ({s}): {s}\n", .{ f.path, f.line, f.rule, f.detail });
            }
        }
    }

    std.debug.print("[qwen4-qpk-scan] {d} files ({d} bytes) -> {d} HIGH, {d} WARN\n", .{
        total_files, total_bytes, total_high, total_warnings,
    });
    if (total_high > 0) std.process.exit(2);
}
