// SPDX-License-Identifier: Apache-2.0
//! Single-owner exporter for Quicksilver's generated `qs_fus__llm_greedy_argmax_f32`
//! portable C++14 KGDAG kernel unit (`packages/groups/llm/kernels/llm_core.qkh.hpp`),
//! consumed by `scripts/build-rdna-hsaco.sh` when compiling an AOT RDNA HSACO bundle
//! on hosts without `zig` installed.

const std = @import("std");
const catalog = @import("quickgroup_catalog");

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len != 2) {
        std.debug.print("usage: rdna-export-argmax <output.qk.hpp>\n", .{});
        std.process.exit(2);
    }

    const out_path = args[1];
    const unit = catalog.metal_units.getFusion("qs_fus__llm_greedy_argmax_f32");
    if (std.fs.path.dirname(out_path)) |dir| {
        if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(init.io, dir);
    }
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = out_path, .data = unit.source });
}
