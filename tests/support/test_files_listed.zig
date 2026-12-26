// SPDX-License-Identifier: Apache-2.0
//! No test file is forgotten: each `tests/*_test.zig` is in one of the two shared programs, or it is on the list of
//! files that run alone. A focused step of its own (`gpu-row-invariance` and others) is not enough, because
//! `zig build test` and `zig build gpu-test` do not run those. build.zig runs this check every time: a forgotten file
//! changes no input of any program, so a cached result would hide it.

const std = @import("std");
const testing = std.testing;

/// Files that run alone, each for a reason:
/// - they claim the one-model slot of `engine_entry` (#140): engine_lifecycle, issue14, plan_open, gpu_issue37 and
///   gpu_qwen4_model_parity; plan_open and the two gpu files also change the environment
/// - gpu_model_reach_validation runs with Metal's shader validation on
/// - gpu_rdna_producer_domain needs an AMD GPU: `gpu-test` on a Mac does not run it, `gpu-compile` builds it
const ALONE = [_][]const u8{
    "engine_lifecycle_test.zig",
    "gpu_issue37_oq4e_mtp_8k_test.zig",
    "gpu_model_reach_validation_test.zig",
    "gpu_qwen4_model_parity_test.zig",
    "gpu_rdna_producer_domain_test.zig",
    "issue14_rewind_contract_test.zig",
    "plan_open_test.zig",
};

fn read(path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(testing.io, path, testing.allocator, .limited(1024 * 1024));
}

fn imports(root: []const u8, file: []const u8) !bool {
    const line = try std.fmt.allocPrint(testing.allocator, "\n    _ = @import(\"{s}\");", .{file});
    defer testing.allocator.free(line);
    return std.mem.indexOf(u8, root, line) != null;
}

test "every test file is in a shared program or runs alone" {
    const host = try read("tests/host_tests.zig");
    defer testing.allocator.free(host);
    const gpu = try read("tests/gpu_tests.zig");
    defer testing.allocator.free(gpu);
    const build = try read("build.zig");
    defer testing.allocator.free(build);

    var dir = try std.Io.Dir.cwd().openDir(testing.io, "tests", .{ .iterate = true });
    defer dir.close(testing.io);
    var walker = try dir.walk(testing.allocator);
    defer walker.deinit();
    var files: usize = 0;
    var alone: usize = 0;
    var wrong: usize = 0;
    while (try walker.next(testing.io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, "_test.zig")) continue;
        files += 1;
        const is_gpu = std.mem.startsWith(u8, entry.path, "gpu_");
        const shared = try imports(if (is_gpu) gpu else host, entry.path);
        const other = try imports(if (is_gpu) host else gpu, entry.path);
        const by_itself = for (ALONE) |f| {
            if (std.mem.eql(u8, f, entry.path)) break true;
        } else false;
        if (by_itself) {
            alone += 1;
            const path = try std.fmt.allocPrint(testing.allocator, "\"tests/{s}\"", .{entry.path});
            defer testing.allocator.free(path);
            if (std.mem.indexOf(u8, build, path) == null) {
                wrong += 1;
                std.debug.print("tests/{s} runs alone, but build.zig has no program for it\n", .{entry.path});
            }
        }
        if (shared == by_itself or other) {
            wrong += 1;
            std.debug.print("tests/{s} must be in tests/{s}, or in ALONE in this file, and nowhere else\n", .{ entry.path, if (is_gpu) "gpu_tests.zig" else "host_tests.zig" });
        }
    }
    try testing.expectEqual(@as(usize, 0), wrong);
    try testing.expectEqual(ALONE.len, alone);
    try testing.expect(files > ALONE.len);
}
