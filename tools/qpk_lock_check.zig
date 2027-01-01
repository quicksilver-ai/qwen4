// SPDX-License-Identifier: Apache-2.0
//! Verifies that `quickpack.lock` agrees with `quickpack.yaml` for every declared entrypoint
//! target (`metal/macos/arm64`, `rdna4/linux/x86_64`, and `cuda/linux/x86_64`) using Quickpack's
//! single-owner `quickpack_lookup.checkLock` — the exact same check `qsrv` runs at startup.
//! Fails closed on `ResolutionDrift`, `LockSectionMissing`, or malformed lockfiles.

const std = @import("std");
const qpl = @import("quickpack_lookup");

const TARGETS = [_]struct {
    backend: []const u8,
    os: []const u8,
    arch: []const u8,
}{
    .{ .backend = "metal", .os = "macos", .arch = "arm64" },
    .{ .backend = "rdna4", .os = "linux", .arch = "x86_64" },
    .{ .backend = "cuda", .os = "linux", .arch = "x86_64" },
    .{ .backend = "cuda", .os = "linux", .arch = "arm64" },
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const project_dir: []const u8 = if (args.len >= 2) args[1] else ".";

    for (TARGETS) |t| {
        const triple = try qpl.tripleFor(t.backend, t.os, t.arch);
        var check = qpl.checkLock(gpa, init.io, project_dir, triple) catch |err| {
            std.debug.print(
                "[qwen4-qpk-lock] FAIL: '{s}/quickpack.lock' failed checkLock({s}/{s}/{s}) with {s}: {f}\n",
                .{ project_dir, triple.backend, triple.os, triple.arch, @errorName(err), qpl.errorHintFor(err, .project) },
            );
            std.process.exit(2);
        };
        defer check.deinit(gpa);
        std.debug.print(
            "[qwen4-qpk-lock] OK: '{s}/quickpack.lock' matches quickpack.yaml for {s} (backend={s})\n",
            .{ project_dir, check.section_key, check.backend },
        );
    }
}
