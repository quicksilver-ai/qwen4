// SPDX-License-Identifier: Apache-2.0
//! Build-time DAG -> Metal 4.0 device shader & Zig bundle generator (`qwen4-fusion-gen`).
//!
//! Imports Quicksilver's `quickgroup_fusion` DAG compiler directly and consumes single-owner
//! HINT4 LUTs from `davidtai/turbonax` (`nax_int8_luts.qkh.hpp`) with zero vendoring.

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const qwen4_model_graphs = @import("qwen4_model_graphs");

const tree = fusion.tree;
const params = fusion.params;
const codegen = fusion.codegen;

const MAX_UNIT_BYTES = 8 * 1024 * 1024;

const LoadedUnit = struct {
    include_name: []u8,
    content: []u8,
};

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

/// Extracts a single-source `int8_t <name>[<expected_len>] = { ... };` table from
/// `turbonax_luts_h` (`nax_int8_luts.qkh.hpp`) and emits it as `pub const <name>: [N]i8`
/// into `qwen4_fusion_generated.zig` so CPU and GPU decoders share one source of truth.
fn emitHint4LutConst(
    zig_w: *std.Io.Writer,
    turbonax_luts_h: []const u8,
    comptime name: []const u8,
    comptime expected_len: usize,
) !void {
    const marker = std.fmt.comptimePrint("{s}[{d}]", .{ name, expected_len });
    const start_pos = std.mem.indexOf(u8, turbonax_luts_h, marker) orelse {
        std.debug.print("qwen4-fusion-gen: missing LUT '{s}' in turbonax_luts.qkh.hpp\n", .{marker});
        return error.MissingHint4Lut;
    };
    const after_marker = turbonax_luts_h[start_pos + marker.len ..];
    const body_start = if (std.mem.indexOf(u8, after_marker, "#endif")) |ep|
        ep + "#endif".len
    else if (std.mem.indexOfScalar(u8, after_marker, '{')) |bp|
        bp + 1
    else
        return error.MalformedHint4Lut;
    const body_tail = after_marker[body_start..];
    const body_end = std.mem.indexOf(u8, body_tail, "};") orelse return error.MalformedHint4Lut;
    const body = body_tail[0..body_end];

    var vals: [expected_len]i8 = undefined;
    var count: usize = 0;
    var i: usize = 0;
    while (i < body.len) {
        const ch = body[i];
        if (ch == '/' and i + 1 < body.len and body[i + 1] == '/') {
            while (i < body.len and body[i] != '\n') : (i += 1) {}
            continue;
        }
        if (ch == '-' or (ch >= '0' and ch <= '9')) {
            const num_start = i;
            if (ch == '-') i += 1;
            while (i < body.len and body[i] >= '0' and body[i] <= '9') : (i += 1) {}
            if (count >= expected_len) return error.MalformedHint4Lut;
            vals[count] = std.fmt.parseInt(i8, body[num_start..i], 10) catch return error.MalformedHint4Lut;
            count += 1;
        } else {
            i += 1;
        }
    }
    if (count != expected_len) {
        std.debug.print("qwen4-fusion-gen: LUT '{s}' parsed {d} entries, expected {d}\n", .{ name, count, expected_len });
        return error.MalformedHint4Lut;
    }

    try zig_w.print("pub const {s}: [{d}]i8 = .{{\n", .{ name, expected_len });
    for (vals, 0..) |v, idx| {
        if ((idx % 16) == 0) try zig_w.writeAll("    ");
        try zig_w.print("{d},", .{v});
        if ((idx % 16) == 15) try zig_w.writeAll("\n") else try zig_w.writeAll(" ");
    }
    try zig_w.writeAll("};\n\n");
}

fn emitOneGraph(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    out_dir: []const u8,
    zig_w: *std.Io.Writer,
    qs_kernel_h: []const u8,
    turbonax_luts_h: []const u8,
    units: []const LoadedUnit,
    comptime entry: qwen4_model_graphs.GraphEntry,
) !void {
    const root = entry.graph.single;
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk params.deriveRootAbiLayout(root, .metal);
    };
    const hdr = try codegen.emitRootHeaderBody(allocator, root, abi, .fast_lossless, .metal);
    defer allocator.free(hdr);
    const kbody = try codegen.emitDeviceKernelBody(allocator, root, abi, .fast_lossless, .metal);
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
        if (entry.base_header) |h| Helper.add(&hdrs, &count, h);
        Helper.add(&hdrs, &count, root.contract().cpp_header);
        switch (root) {
            .map => |mp| {
                Helper.addNode(&hdrs, &count, mp.slots.in);
                Helper.addNode(&hdrs, &count, mp.slots.store);
            },
            else => @compileError("qwen4_model only uses map cores"),
        }
        var out: [count][]const u8 = undefined;
        @memcpy(&out, hdrs[0..count]);
        break :blk out;
    };

    var msl: std.ArrayList(u8) = .empty;
    defer msl.deinit(allocator);
    try msl.appendSlice(allocator, "// SPDX-License-Identifier: Apache-2.0\n");
    try msl.appendSlice(allocator, "// AUTO-GENERATED Qwen4 Model-Specific Metal 4.0 KGDAG kernel.\n");
    try msl.appendSlice(allocator, qs_kernel_h);
    try msl.append(allocator, '\n');
    const fc_push = codegen.metalFnConstParamRefPush(abi);
    if (fc_push.len > 0) {
        try msl.appendSlice(allocator, fc_push);
        try msl.append(allocator, '\n');
    }
    if (std.mem.indexOf(u8, qs_kernel_h, "qs_hint4_lut_g16") != null) {
        try msl.appendSlice(allocator, "#define QS_HINT4_LUT_G16_DEFINED 1\n#define QS_HINT4_LUT_G32_DEFINED 1\n#define QS_MXFP4_E2M1_X2_I8_DEFINED 1\n#define QS_MXFP4_BYTE_TO_I8X2_DEFINED 1\n");
    }
    try msl.appendSlice(allocator, turbonax_luts_h);
    try msl.append(allocator, '\n');
    inline for (unique_headers) |hname| {
        const unit_src = findUnit(units, hname) orelse {
            std.debug.print("qwen4-fusion-gen: missing kernel header '{s}'\n", .{hname});
            return error.MissingKernelHeader;
        };
        try msl.appendSlice(allocator, unit_src);
        try msl.append(allocator, '\n');
    }
    try msl.appendSlice(allocator, hdr);
    try msl.append(allocator, '\n');
    try msl.appendSlice(allocator, kbody);
    try msl.append(allocator, '\n');

    const rid = root.id();
    const fname = try std.fmt.allocPrint(allocator, "{s}_metal.metal", .{rid});
    defer allocator.free(fname);
    const full_path = try std.fs.path.join(allocator, &.{ out_dir, fname });
    defer allocator.free(full_path);
    try cwd.writeFile(io, .{ .sub_path = full_path, .data = msl.items });

    try zig_w.print(
        "pub const {s}_metal_fn: [:0]const u8 = \"qs_fus__{s}\";\n" ++
            "pub const {s}_metal_msl: []const u8 = @embedFile(\"{s}\");\n" ++
            "pub const {s}_metal_math_mode: qs.types.MathMode = .{s};\n",
        .{ rid, rid, rid, fname, rid, entry.math_mode },
    );
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 5) {
        std.debug.print("usage: qwen4-fusion-gen <out_dir> <qs_kernel.h> <turbonax_luts.qkh.hpp> <unit.qkh.hpp...>\n", .{});
        return error.InvalidArguments;
    }

    const out_dir = args[1];
    const qs_kernel_h_path = args[2];
    const turbonax_luts_path = args[3];
    const unit_paths = args[4..];
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);

    const qs_kernel_h = try cwd.readFileAlloc(io, qs_kernel_h_path, allocator, .limited(MAX_UNIT_BYTES));
    defer allocator.free(qs_kernel_h);
    const turbonax_luts_h = try cwd.readFileAlloc(io, turbonax_luts_path, allocator, .limited(MAX_UNIT_BYTES));
    defer allocator.free(turbonax_luts_h);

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
    try zw.writeAll(
        "// AUTO-GENERATED by qwen4-fusion-gen (build-time artifact).\n" ++
            "const qs = @import(\"quicksilver\");\n\n",
    );

    try emitHint4LutConst(zw, turbonax_luts_h, "qs_hint4_lut_g16", 256);
    try emitHint4LutConst(zw, turbonax_luts_h, "qs_hint4_lut_g16_m8", 4096);

    inline for (qwen4_model_graphs.GRAPHS) |entry| {
        try emitOneGraph(
            allocator,
            io,
            cwd,
            out_dir,
            zw,
            qs_kernel_h,
            turbonax_luts_h,
            units.items,
            entry,
        );
    }

    const zig_path = try std.fs.path.join(allocator, &.{ out_dir, "qwen4_fusion_generated.zig" });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = zig_aw.written() });
}
