// SPDX-License-Identifier: Apache-2.0
//! `qwen4_cuda` — Qwen4 NVIDIA CUDA SM120 kernel group catalog and fusion graph specs.
//!
//! Single-owner source of truth for:
//! - Every AOT `.cubin` unit (`units.CUBIN_UNITS`, 36 units across 6 kernel groups) and its
//!   exact `fast_math` vs `strict_ieee` compile flag contract matching `scripts/build-cuda-cubins.sh`.
//! - Every SM120 fusion graph (`graphs.FUSION_GRAPHS`) and multi-stream CUDA Graph lane rule
//!   (Shared Expert Lane 1 overlap, QSA 3-way overlap, PDL/plain launch policies).

const std = @import("std");

pub const units = @import("src/units.zig");
pub const graphs = @import("src/graphs.zig");
pub const kgdag_graphs = @import("src/kgdag_graphs.zig");
pub const dispatch = @import("src/dispatch.zig");
pub const generated = @import("qwen4_cuda_fusion_generated");
pub const cubin_manifest = @import("qwen4_cuda_cubin_manifest");

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

test {
    _ = kgdag_graphs;
    _ = dispatch;
}

test "qwen4_cuda: 36 units are unique, cover all 6 groups, and match 13 fast_math + 23 strict_ieee" {
    try std.testing.expectEqual(@as(usize, 36), units.CUBIN_UNITS.len);
    try std.testing.expectEqual(units.FAST_MATH_UNIT_COUNT, units.countByMathMode(.fast_math));
    try std.testing.expectEqual(units.STRICT_IEEE_UNIT_COUNT, units.countByMathMode(.strict_ieee));

    // Every kernel group owns at least one unit.
    inline for (std.meta.fields(units.KernelGroup)) |f| {
        const g: units.KernelGroup = @fromBackingInt(@intCast(f.value));
        try std.testing.expect(units.countByGroup(g) > 0);
        try std.testing.expect(std.mem.startsWith(u8, g.packageName(), "quickgroup-cuda-"));
    }

    // No duplicate stems or upstream paths.
    for (units.CUBIN_UNITS, 0..) |a, i| {
        try std.testing.expect(a.stem.len > 0);
        try std.testing.expect(std.mem.endsWith(u8, a.upstream_rel_path, ".cu"));
        var fname_buf: [64]u8 = undefined;
        const fname = try a.cubinFilename(&fname_buf);
        try std.testing.expect(std.mem.endsWith(u8, fname, ".cubin"));
        for (units.CUBIN_UNITS[i + 1 ..]) |b| {
            try std.testing.expect(!std.mem.eql(u8, a.stem, b.stem));
            try std.testing.expect(!std.mem.eql(u8, a.upstream_rel_path, b.upstream_rel_path));
        }
    }
}

test "qwen4_cuda: every fusion graph references registered cubin stems and valid CUDA Graph lanes" {
    try std.testing.expectEqual(@as(usize, std.meta.fields(graphs.FusionGraphId).len), graphs.FUSION_GRAPHS.len);
    for (graphs.FUSION_GRAPHS) |fg| {
        try std.testing.expect(fg.unit_stems.len > 0);
        try std.testing.expect(fg.zero_cpu_drains);
        for (fg.unit_stems) |stem| {
            try std.testing.expect(units.findUnit(stem) != null);
        }
        for (fg.overlap_rules) |rule| {
            try std.testing.expect(rule.lane >= 1 and rule.lane < graphs.MAX_GRAPH_LANES);
            try std.testing.expect(rule.fork_anchor.len > 0 and rule.join_anchor.len > 0);
        }
    }
    // Every unit in CUBIN_UNITS is referenced by at least one fusion graph.
    for (units.CUBIN_UNITS) |u| {
        var used = false;
        for (graphs.FUSION_GRAPHS) |fg| {
            for (fg.unit_stems) |s| {
                if (std.mem.eql(u8, s, u.stem)) used = true;
            }
        }
        try std.testing.expect(used);
    }
}

test "qwen4_cuda: quickpack manifest declares cuda endpoint" {
    try std.testing.expect(std.mem.indexOf(u8, PACKAGE_MANIFEST, "name: qwen4-cuda") != null);
    try std.testing.expect(std.mem.indexOf(u8, PACKAGE_MANIFEST, "- cuda") != null);
}
