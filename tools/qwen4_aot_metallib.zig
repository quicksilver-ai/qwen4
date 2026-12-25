// SPDX-License-Identifier: Apache-2.0
//! Build-time single-`.metallib` AOT precompiler (`qwen4-aot-metallib`).
//!
//! Captures the exact set of served kernels from `served_capture.collectServedKernels` (ONE source
//! of truth derived directly from `forward_dataflow` — zero hand-typed lists!), compiles every
//! unique non-Quicksilver-precompiled MSL unit in parallel to Metal 4.0 `.air` using exact
//! `qs.math_mode.metalCompileOptions` flags, links them into ONE `qwen4_served.metallib`, and
//! writes `qwen4_served_metallib.zig` containing the embedded bytes + `qs.PrecompiledEntry` manifest.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const served_capture = @import("served_capture");

const CompileUnit = struct {
    source: []const u8,
    sha256: [32]u8,
    math_mode: qs.MathMode,
    fn_name: []const u8,
};

fn resolveMetalTool(allocator: std.mem.Allocator, io: std.Io, name: []const u8) ![]u8 {
    const res = try std.process.run(allocator, io, .{
        .argv = &.{ "/usr/bin/xcrun", "-f", name },
    });
    defer allocator.free(res.stderr);
    if (res.term != .exited or res.term.exited != 0) {
        allocator.free(res.stdout);
        std.debug.print("qwen4-aot-metallib: xcrun -f {s} failed: {s}\n", .{ name, res.stderr });
        return error.MetalToolchainUnavailable;
    }
    const trimmed = std.mem.trimEnd(u8, res.stdout, "\r\n \t");
    const out = try allocator.dupe(u8, trimmed);
    allocator.free(res.stdout);
    return out;
}

fn compileOneAir(
    allocator: std.mem.Allocator,
    io: std.Io,
    metal_bin: []const u8,
    tmp_dir: []const u8,
    idx: usize,
    unit: CompileUnit,
) ![]u8 {
    const msl_path = try std.fmt.allocPrint(allocator, "{s}/u{d:0>4}.metal", .{ tmp_dir, idx });
    defer allocator.free(msl_path);
    const air_path = try std.fmt.allocPrint(allocator, "{s}/u{d:0>4}.air", .{ tmp_dir, idx });
    errdefer allocator.free(air_path);

    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(io, .{ .sub_path = msl_path, .data = unit.source });

    const unit_std = qs.metal_units.declaredMetalStd(unit.source) orelse .metal4_0;
    const co = qs.math_mode.metalCompileOptions(unit.math_mode, unit_std);
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);
    // Compile at `-O2` targeting the unit's declared Metal std (default Metal 4.0 / macOS 26.2+;
    // NAX cooperative tensor load intrinsics require `-mmacosx-version-min=26.2`; runs natively on 26.2+ and 27+).
    try argv.appendSlice(allocator, &.{
        metal_bin,
        unit_std.stdFlag(),
        "-mmacosx-version-min=26.2",
        "-O2",
    });
    try argv.appendSlice(allocator, co.cli_flags);
    try argv.appendSlice(allocator, &.{ "-c", msl_path, "-o", air_path });

    const res = try std.process.run(allocator, io, .{ .argv = argv.items });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print(
            "qwen4-aot-metallib: metal compile failed for unit {d} (fn={s}, mode={s}):\n{s}\n",
            .{ idx, unit.fn_name, unit.math_mode.name(), res.stderr },
        );
        return error.MetalCompileFailed;
    }
    return air_path;
}

const WorkerCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    metal_bin: []const u8,
    tmp_dir: []const u8,
    units: []const CompileUnit,
    air_paths: []?[]u8,
    next_idx: std.atomic.Value(usize),
    failed: std.atomic.Value(u8),

    fn run(self: *WorkerCtx) void {
        while (self.failed.load(.acquire) == 0) {
            const i = self.next_idx.fetchAdd(1, .monotonic);
            if (i >= self.units.len) break;
            const air = compileOneAir(self.allocator, self.io, self.metal_bin, self.tmp_dir, i, self.units[i]) catch {
                self.failed.store(1, .release);
                return;
            };
            self.air_paths[i] = air;
        }
    }
};

fn writeStub(io: std.Io, cwd: std.Io.Dir, out_dir: []const u8) !void {
    const zig_path = try std.fs.path.join(std.heap.page_allocator, &.{ out_dir, "qwen4_served_metallib.zig" });
    defer std.heap.page_allocator.free(zig_path);
    const stub =
        \\// SPDX-License-Identifier: Apache-2.0
        \\pub const Entry = extern struct {
        \\    source_sha256: [32]u8,
        \\    lang_ver: u32,
        \\    math_mode: i32,
        \\};
        \\pub const Archive = struct {
        \\    metallib: []const u8,
        \\    manifest: []const Entry,
        \\};
        \\pub const enabled: bool = false;
        \\pub const unit_count: usize = 0;
        \\pub const archives = [_]Archive{};
        \\
    ;
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = stub });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 2) {
        std.debug.print("usage: qwen4-aot-metallib <out_dir> [--disable]\n", .{});
        return error.InvalidArguments;
    }
    const out_dir = args[1];
    const disabled = (args.len >= 3 and std.mem.eql(u8, args[2], "--disable")) or (comptime builtin.os.tag != .macos);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);

    if (disabled) {
        try writeStub(io, cwd, out_dir);
        return;
    }

    var captured = try served_capture.collectServedKernels(allocator);
    defer served_capture.freeCaptured(allocator, &captured);

    // Deduplicate to unique `(source_sha256, math_mode)` units NOT already precompiled by Quicksilver's own `metal_units`.
    // Partition into minimal symbol-disjoint archive buckets (normally 1 single `qwen4_served.metallib`;
    // a secondary bucket is only created if temporary `turbonax_staging` exports a colliding symbol name).
    var units: std.ArrayList(CompileUnit) = .empty;
    defer units.deinit(allocator);
    var unit_bucket: std.ArrayList(usize) = .empty;
    defer unit_bucket.deinit(allocator);
    var num_buckets: usize = 1;

    for (captured.items) |k| {
        if (qs.metal_units.expectsPrecompiled(k.source, k.math_mode)) continue;
        var dup = false;
        for (units.items) |u| {
            if (u.math_mode == k.math_mode and std.mem.eql(u8, &u.sha256, &k.source_sha256)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            var chosen_bucket: usize = 0;
            while (true) : (chosen_bucket += 1) {
                var clash = false;
                for (units.items, unit_bucket.items) |u, ub| {
                    if (ub == chosen_bucket and std.mem.eql(u8, u.fn_name, k.fn_name)) {
                        clash = true;
                        break;
                    }
                }
                if (!clash) break;
            }
            if (chosen_bucket + 1 > num_buckets) num_buckets = chosen_bucket + 1;
            try units.append(allocator, .{
                .source = k.source,
                .sha256 = k.source_sha256,
                .math_mode = k.math_mode,
                .fn_name = k.fn_name,
            });
            try unit_bucket.append(allocator, chosen_bucket);
        }
    }

    if (units.items.len == 0) {
        try writeStub(io, cwd, out_dir);
        return;
    }

    const metal_bin = try resolveMetalTool(allocator, io, "metal");
    defer allocator.free(metal_bin);
    const metallib_bin = try resolveMetalTool(allocator, io, "metallib");
    defer allocator.free(metallib_bin);

    const tmp_dir = try std.fs.path.join(allocator, &.{ out_dir, "air_tmp" });
    defer allocator.free(tmp_dir);
    try cwd.createDirPath(io, tmp_dir);

    const air_paths = try allocator.alloc(?[]u8, units.items.len);
    defer {
        for (air_paths) |p_opt| if (p_opt) |p| allocator.free(p);
        allocator.free(air_paths);
    }
    @memset(air_paths, null);

    const cpu_count = std.Thread.getCpuCount() catch 4;
    const n_workers = @min(@max(cpu_count, 1), @min(units.items.len, 8));
    var wctx: WorkerCtx = .{
        .allocator = allocator,
        .io = io,
        .metal_bin = metal_bin,
        .tmp_dir = tmp_dir,
        .units = units.items,
        .air_paths = air_paths,
        .next_idx = .init(0),
        .failed = .init(0),
    };

    var threads: [8]?std.Thread = @splat(null);
    for (0..n_workers) |t| {
        threads[t] = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});
    }
    for (0..n_workers) |t| {
        if (threads[t]) |th| th.join();
    }
    if (wctx.failed.load(.acquire) != 0) return error.MetalCompileFailed;

    // Link each conflict-free bucket into its `.metallib` (`qwen4_served.metallib` for bucket 0).
    for (0..num_buckets) |bi| {
        const fname = if (bi == 0)
            try allocator.dupe(u8, "qwen4_served.metallib")
        else
            try std.fmt.allocPrint(allocator, "qwen4_served_{d}.metallib", .{bi});
        defer allocator.free(fname);
        const metallib_path = try std.fs.path.join(allocator, &.{ out_dir, fname });
        defer allocator.free(metallib_path);

        var link_argv: std.ArrayList([]const u8) = .empty;
        defer link_argv.deinit(allocator);
        try link_argv.append(allocator, metallib_bin);
        for (air_paths, unit_bucket.items) |p_opt, ub| {
            if (ub == bi) try link_argv.append(allocator, p_opt.?);
        }
        try link_argv.appendSlice(allocator, &.{ "-o", metallib_path });
        const link_res = try std.process.run(allocator, io, .{ .argv = link_argv.items });
        defer allocator.free(link_res.stdout);
        defer allocator.free(link_res.stderr);
        if (link_res.term != .exited or link_res.term.exited != 0) {
            std.debug.print("qwen4-aot-metallib: metallib link failed for bucket {d}:\n{s}\n", .{ bi, link_res.stderr });
            return error.MetallibLinkFailed;
        }
    }

    // Emit `qwen4_served_metallib.zig` with embedded `.metallib` archive(s) + manifests.
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;
    try w.print(
        \\// SPDX-License-Identifier: Apache-2.0
        \\// AUTO-GENERATED by `qwen4-aot-metallib` from `served_capture` (single source of truth).
        \\pub const Entry = extern struct {{
        \\    source_sha256: [32]u8,
        \\    lang_ver: u32,
        \\    math_mode: i32,
        \\}};
        \\pub const Archive = struct {{
        \\    metallib: []const u8,
        \\    manifest: []const Entry,
        \\}};
        \\pub const enabled: bool = true;
        \\pub const unit_count: usize = {d};
        \\
    , .{units.items.len});

    // Emit manifest entries matching the exact `lang_ver` queried by `PipelineCache`:
    // - Cataloged `qs.metal_units` with a declared std (e.g. `qs_mlx_nax_splitk_accum` = `.metal3_2`)
    //   use `declaredMetalStd(source).langVer()`.
    // - All other Metal 4.0 units emit BOTH Metal 4.0 (0x00040000, macOS 26 / M5 Ultra) and
    //   Metal 4.1 (0x00040001, macOS 27) pointing at the SAME single `.metallib` archive.
    const default_lang_vers = [_]u32{ qs.math_mode.MetalStd.metal4_0.langVer(), (4 << 16) | 1 };
    for (0..num_buckets) |bi| {
        try w.print("const manifest_{d} = [_]Entry{{\n", .{bi});
        for (units.items, unit_bucket.items) |u, ub| {
            if (ub != bi) continue;
            var single_lv: [1]u32 = undefined;
            const unit_lvs: []const u32 = if (qs.metal_units.declaredMetalStd(u.source)) |ds| blk_lv: {
                if (ds == .metal4_0) break :blk_lv &default_lang_vers;
                single_lv[0] = ds.langVer();
                break :blk_lv &single_lv;
            } else &default_lang_vers;
            for (unit_lvs) |lv| {
                try w.writeAll("    .{ .source_sha256 = .{");
                for (u.sha256, 0..) |b, byte_i| {
                    if (byte_i > 0) try w.writeAll(",");
                    try w.print("0x{x:0>2}", .{b});
                }
                try w.print("}}, .lang_ver = 0x{x:0>8}, .math_mode = {d} }}, // {s}\n", .{
                    lv,
                    @intFromEnum(u.math_mode),
                    u.fn_name,
                });
            }
        }
        try w.writeAll("};\n");
    }

    try w.writeAll("pub const archives = [_]Archive{\n");
    for (0..num_buckets) |bi| {
        if (bi == 0) {
            try w.writeAll("    .{ .metallib = @embedFile(\"qwen4_served.metallib\"), .manifest = &manifest_0 },\n");
        } else {
            try w.print("    .{{ .metallib = @embedFile(\"qwen4_served_{d}.metallib\"), .manifest = &manifest_{d} }},\n", .{ bi, bi });
        }
    }
    try w.writeAll("};\n");

    const zig_path = try std.fs.path.join(allocator, &.{ out_dir, "qwen4_served_metallib.zig" });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = aw.written() });
}
