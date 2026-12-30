// SPDX-License-Identifier: Apache-2.0
//! Build-time CUDA KGDAG -> `.cu` device shader & Zig manifest generator (`qwen4-cuda-fusion-gen`).
//!
//! Imports Quicksilver's `quickgroup_fusion` DAG compiler directly (`backend = .cuda`),
//! emits self-contained C++14 CUDA shaders (`<id>_cuda.cu`) plus a combined AOT compilation
//! unit (`qwen4_cuda_kgdag_bundle.cu`) and `qwen4_cuda_fusion_generated.zig` manifest.

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const kgdag_graphs = @import("qwen4_cuda_kgdag_graphs");

const tree = fusion.tree;
const params = fusion.params;
const codegen = fusion.codegen;

const MAX_UNIT_BYTES = 8 * 1024 * 1024;

const LoadedUnit = struct {
    include_name: []u8,
    content: []u8,
};

/// Normalizes `qs_kernel.h` for offline `nvcc -arch=sm_120a --cubin` AOT compilation:
/// preserves `QS_OFFSETOF`'s `__builtin_offsetof` path (first `#if defined(__CUDACC_RTC__)`)
/// while enabling the CUDA device intrinsics block (`#if defined(__CUDACC_RTC__)` thereafter)
/// under `nvcc` (`__CUDACC__`). Zero hand-written macro duplication; `QsIdentityHook`, `QsChain`,
/// and all portable `qs_kernel.h` primitives come directly from single-owner `qs_kernel.h`.
fn patchQsKernelHForNvcc(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    const needle = "#if defined(__CUDACC_RTC__)";
    const repl = "#if defined(__CUDACC_RTC__) || defined(__CUDACC__)";
    const first = std.mem.indexOf(u8, raw, needle) orelse return allocator.dupe(u8, raw);
    const keep_end = first + needle.len;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, raw[0..keep_end]);
    var pos: usize = keep_end;
    while (std.mem.indexOfPos(u8, raw, pos, needle)) |idx| {
        try out.appendSlice(allocator, raw[pos..idx]);
        try out.appendSlice(allocator, repl);
        pos = idx + needle.len;
    }
    try out.appendSlice(allocator, raw[pos..]);
    return out.toOwnedSlice(allocator);
}

fn unitIncludeName(allocator: std.mem.Allocator, raw_path: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, raw_path, "/groups/")) |pos| {
        const tail = raw_path[pos + "/groups/".len ..];
        if (std.mem.indexOf(u8, tail, "/kernels/")) |kpos| {
            const grp = tail[0..kpos];
            const rel = tail[kpos + "/kernels/".len ..];
            return std.fmt.allocPrint(allocator, "{s}/{s}", .{ grp, rel });
        }
    }
    if (std.mem.startsWith(u8, raw_path, "groups/")) {
        const tail = raw_path["groups/".len..];
        if (std.mem.indexOf(u8, tail, "/kernels/")) |kpos| {
            const grp = tail[0..kpos];
            const rel = tail[kpos + "/kernels/".len ..];
            return std.fmt.allocPrint(allocator, "{s}/{s}", .{ grp, rel });
        }
    }
    return allocator.dupe(u8, std.fs.path.basename(raw_path));
}

fn findUnit(units: []const LoadedUnit, include_name: []const u8) ?[]const u8 {
    for (units) |u| {
        if (std.mem.eql(u8, u.include_name, include_name)) return u.content;
    }
    return null;
}

fn emitOneCudaGraph(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    out_dir: []const u8,
    zig_w: *std.Io.Writer,
    bundle_cu: *std.ArrayList(u8),
    qs_kernel_h: []const u8,
    units: []const LoadedUnit,
    comptime root: tree.Root,
    comptime math_mode: []const u8,
    comptime uses_pdl: bool,
) !void {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk params.deriveRootAbiLayout(root, .cuda);
    };
    const hdr = try codegen.emitRootHeaderBody(allocator, root, abi, .fast_lossless, .cuda);
    defer allocator.free(hdr);
    const kbody = try codegen.emitDeviceKernelBody(allocator, root, abi, .fast_lossless, .cuda);
    defer allocator.free(kbody);

    const unique_headers = comptime blk: {
        var hdrs: [12][]const u8 = undefined;
        var count: usize = 0;
        const Helper = struct {
            fn add(arr: *[12][]const u8, n: *usize, h: []const u8) void {
                for (arr[0..n.*]) |existing| {
                    if (std.mem.eql(u8, existing, h)) return;
                }
                arr[n.*] = h;
                n.* += 1;
            }
            fn addNode(arr: *[12][]const u8, n: *usize, node: *const tree.KernelNode) void {
                if (node.prologue) |p| addNode(arr, n, p);
                add(arr, n, node.contract.cpp_header);
                if (node.epilogue) |e| addNode(arr, n, e);
            }
        };
        Helper.add(&hdrs, &count, root.contract().cpp_header);
        switch (root) {
            .map => |mp| {
                Helper.addNode(&hdrs, &count, mp.slots.in);
                Helper.addNode(&hdrs, &count, mp.slots.store);
            },
            else => @compileError("qwen4_cuda KGDAG generator supports map cores"),
        }
        var out: [count][]const u8 = undefined;
        @memcpy(&out, hdrs[0..count]);
        break :blk out;
    };

    var cu: std.ArrayList(u8) = .empty;
    defer cu.deinit(allocator);
    try cu.appendSlice(allocator, "// SPDX-License-Identifier: Apache-2.0\n");
    try cu.appendSlice(allocator, "// AUTO-GENERATED Qwen4 NVIDIA CUDA (SM120) KGDAG kernel.\n");
    try cu.appendSlice(allocator, qs_kernel_h);
    try cu.append(allocator, '\n');
    inline for (unique_headers) |hname| {
        const unit_src = findUnit(units, hname) orelse {
            std.debug.print("qwen4-cuda-fusion-gen: missing kernel header '{s}'\n", .{hname});
            return error.MissingKernelHeader;
        };
        try cu.appendSlice(allocator, unit_src);
        try cu.append(allocator, '\n');
    }
    try cu.appendSlice(allocator, hdr);
    try cu.append(allocator, '\n');
    try cu.appendSlice(allocator, kbody);
    try cu.append(allocator, '\n');

    // Append into combined bundle (all .qkh.hpp files carry #ifndef include guards).
    inline for (unique_headers) |hname| {
        const unit_src = findUnit(units, hname).?;
        try bundle_cu.appendSlice(allocator, unit_src);
        try bundle_cu.append(allocator, '\n');
    }
    try bundle_cu.appendSlice(allocator, hdr);
    try bundle_cu.append(allocator, '\n');
    try bundle_cu.appendSlice(allocator, kbody);
    try bundle_cu.append(allocator, '\n');

    const rid = root.id();
    const fname = try std.fmt.allocPrint(allocator, "{s}_cuda.cu", .{rid});
    defer allocator.free(fname);
    const full_path = try std.fs.path.join(allocator, &.{ out_dir, fname });
    defer allocator.free(full_path);
    try cwd.writeFile(io, .{ .sub_path = full_path, .data = cu.items });

    try zig_w.print(
        "pub const {s}_cuda_fn: [:0]const u8 = \"qs_fus__{s}\";\n" ++
            "pub const {s}_cuda_src: []const u8 = @embedFile(\"{s}\");\n" ++
            "pub const {s}_cuda_math_mode: []const u8 = \"{s}\";\n" ++
            "pub const {s}_cuda_pdl: bool = {};\n",
        .{ rid, rid, rid, fname, rid, math_mode, rid, uses_pdl },
    );
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 4) {
        std.debug.print("usage: qwen4-cuda-fusion-gen <out_dir> <qs_kernel.h> <unit.qkh.hpp...>\n", .{});
        return error.InvalidArguments;
    }

    const out_dir = args[1];
    const qs_kernel_h_path = args[2];
    const unit_paths = args[3..];
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);

    const qs_kernel_h_raw = try cwd.readFileAlloc(io, qs_kernel_h_path, allocator, .limited(MAX_UNIT_BYTES));
    defer allocator.free(qs_kernel_h_raw);
    const qs_kernel_h = try patchQsKernelHForNvcc(allocator, qs_kernel_h_raw);
    defer allocator.free(qs_kernel_h);

    var units: std.ArrayList(LoadedUnit) = .empty;
    defer {
        for (units.items) |u| {
            allocator.free(u.include_name);
            allocator.free(u.content);
        }
        units.deinit(allocator);
    }

    for (unit_paths) |p| {
        const inc = try unitIncludeName(allocator, p);
        const content = try cwd.readFileAlloc(io, p, allocator, .limited(MAX_UNIT_BYTES));
        try units.append(allocator, .{ .include_name = inc, .content = content });
    }

    var zig_aw: std.Io.Writer.Allocating = .init(allocator);
    defer zig_aw.deinit();
    const zw = &zig_aw.writer;
    try zw.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try zw.writeAll("// AUTO-GENERATED by qwen4-cuda-fusion-gen (build-time artifact).\n\n");

    var bundle_cu: std.ArrayList(u8) = .empty;
    defer bundle_cu.deinit(allocator);
    try bundle_cu.appendSlice(allocator, "// SPDX-License-Identifier: Apache-2.0\n");
    try bundle_cu.appendSlice(allocator, "// AUTO-GENERATED Qwen4 CUDA SM120 KGDAG AOT cubin bundle.\n");
    try bundle_cu.appendSlice(allocator, qs_kernel_h);
    try bundle_cu.append(allocator, '\n');

    inline for (kgdag_graphs.ALL_GRAPHS) |entry| {
        try emitOneCudaGraph(
            allocator,
            io,
            cwd,
            out_dir,
            zw,
            &bundle_cu,
            qs_kernel_h,
            units.items,
            entry.graph.single,
            entry.math_mode,
            entry.uses_pdl,
        );
    }

    try zw.writeAll("pub const kgdag_bundle_cu: []const u8 = @embedFile(\"qwen4_cuda_kgdag_bundle.cu\");\n");
    try zw.print("pub const graph_count: usize = {d};\n", .{kgdag_graphs.ALL_GRAPHS.len});

    const bundle_path = try std.fs.path.join(allocator, &.{ out_dir, "qwen4_cuda_kgdag_bundle.cu" });
    defer allocator.free(bundle_path);
    try cwd.writeFile(io, .{ .sub_path = bundle_path, .data = bundle_cu.items });

    const zig_path = try std.fs.path.join(allocator, &.{ out_dir, "qwen4_cuda_fusion_generated.zig" });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = zig_aw.written() });
}
