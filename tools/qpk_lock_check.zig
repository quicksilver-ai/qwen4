// SPDX-License-Identifier: Apache-2.0
//! Verifies that `quickpack.lock` agrees with `quickpack.yaml` using Quickpack's
//! single-owner `quickpack_lookup.checkLock` — the exact same check `qsrv` runs at startup.
//! Fails closed on `ResolutionDrift`, malformed lockfiles, or missing target sections so
//! manifest edits can never land with a stale `quickpack.lock`.

const std = @import("std");
const qpl = @import("quickpack_lookup");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const project_dir: []const u8 = if (args.len >= 2) args[1] else ".";

    const triple = try qpl.tripleFor("metal", "macos", "arm64");
    var check = qpl.checkLock(gpa, init.io, project_dir, triple) catch |err| {
        std.debug.print(
            "[qwen4-qpk-lock] FAIL: '{s}/quickpack.lock' failed checkLock({s}/{s}/{s}) with {s}: {s}\n",
            .{ project_dir, triple.backend, triple.os, triple.arch, @errorName(err), qpl.errorHint(err) },
        );
        std.process.exit(2);
    };
    defer check.deinit(gpa);

    std.debug.print(
        "[qwen4-qpk-lock] OK: '{s}/quickpack.lock' matches quickpack.yaml for {s} (backend={s})\n",
        .{ project_dir, check.section_key, check.backend },
    );
}
