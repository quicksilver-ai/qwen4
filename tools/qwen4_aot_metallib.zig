// SPDX-License-Identifier: Apache-2.0
//! Build-time single-`.metallib` AOT precompiler (`qwen4-aot-metallib`).
//!
//! Captures the exact set of served kernels from `served_capture.collectServedKernels` (ONE source
//! of truth derived directly from `forward_dataflow` — zero hand-typed lists!), pins and verifies
//! the Metal toolchain via Quicksilver's `fetch-pinned.sh --verify-only metal-toolchain` when
//! `--fetch-pinned <path>` is supplied, compiles every unique non-Quicksilver-precompiled MSL unit
//! in parallel to Metal 4.0 `.air` using exact `qs.math_mode.metalCompileOptions` flags under an
//! allow-listed environment (`DEVELOPER_DIR`, `PATH=/usr/bin:/bin`, `TMPDIR`, `-isysroot`), links
//! them into ONE `qwen4_served.metallib`, and writes:
//!   - `qwen4_served_metallib.zig`: embedded `.metallib` bytes, `qs.PrecompiledEntry` manifest,
//!     and toolchain identity provenance constants.
//!   - `qwen4_aot_identity.json`: structured build-receipt provenance for `scripts/package-qwen4.sh`.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const served_capture = @import("served_capture");
const quickengine_abi = @import("quickengine_abi");

const compiled_engine_abi_version: u32 = quickengine_abi.engine_abi.version;
const compiled_model_abi_version: u32 = quickengine_abi.model_vtable.model_abi_version;
const compiled_engine_struct_size: usize = @sizeOf(quickengine_abi.engine_abi.Engine);

const CompileUnit = struct {
    source: []const u8,
    sha256: [32]u8,
    math_mode: qs.MathMode,
    fn_name: []const u8,
};

pub const VerifiedRecord = struct {
    metal_bin: []const u8,
    metallib_bin: []const u8,
    admitted_ver: []const u8,
    full_ver: []const u8,
    installed_dir: []const u8,
    developer_dir: []const u8,
};

pub const VerifyParseError = error{
    EmptyOutput,
    MultiLineOutput,
    InvalidCharacter,
    WrongFieldCount,
    EmptyField,
    RelativePath,
};

/// Parses the 6-field TSV record emitted by `scripts/ci/fetch-pinned.sh --verify-only metal-toolchain`:
///   `<metal_bin>\t<metallib_bin>\t<admitted_ver>\t<full_ver>\t<installed_dir>\t<developer_dir>\n`
pub fn parseVerifyRecord(stdout: []const u8) VerifyParseError!VerifiedRecord {
    var line = stdout;
    if (line.len > 0 and line[line.len - 1] == '\n') {
        line = line[0 .. line.len - 1];
        if (line.len > 0 and line[line.len - 1] == '\r') {
            line = line[0 .. line.len - 1];
        }
    }
    if (line.len == 0) return VerifyParseError.EmptyOutput;
    if (std.mem.indexOfAny(u8, line, "\r\n") != null) return VerifyParseError.MultiLineOutput;
    if (std.mem.indexOfScalar(u8, line, 0) != null) return VerifyParseError.InvalidCharacter;

    var fields: [6][]const u8 = undefined;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, line, '\t');
    while (it.next()) |field| {
        if (count >= fields.len) return VerifyParseError.WrongFieldCount;
        fields[count] = field;
        count += 1;
    }
    if (count != fields.len) return VerifyParseError.WrongFieldCount;
    for (fields) |f| {
        if (f.len == 0) return VerifyParseError.EmptyField;
    }
    if (!std.fs.path.isAbsolute(fields[0]) or
        !std.fs.path.isAbsolute(fields[1]) or
        !std.fs.path.isAbsolute(fields[4]) or
        !std.fs.path.isAbsolute(fields[5]))
    {
        return VerifyParseError.RelativePath;
    }
    return .{
        .metal_bin = fields[0],
        .metallib_bin = fields[1],
        .admitted_ver = fields[2],
        .full_ver = fields[3],
        .installed_dir = fields[4],
        .developer_dir = fields[5],
    };
}

const ToolchainIdentity = struct {
    metal_bin: []u8,
    metallib_bin: []u8,
    admitted_ver: []u8,
    full_ver: []u8,
    developer_dir: []u8,
    sdk_path: []u8,
    sdk_version: []u8,
    sdk_build_version: []u8,
    metal_bin_sha256: [64]u8,
    metallib_bin_sha256: [64]u8,

    fn deinit(self: *ToolchainIdentity, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_bin);
        allocator.free(self.metallib_bin);
        allocator.free(self.admitted_ver);
        allocator.free(self.full_ver);
        allocator.free(self.developer_dir);
        allocator.free(self.sdk_path);
        allocator.free(self.sdk_version);
        allocator.free(self.sdk_build_version);
    }
};

fn buildAllowlistedEnv(
    allocator: std.mem.Allocator,
    developer_dir: []const u8,
    tmp_dir: []const u8,
) !std.process.Environ.Map {
    var env = std.process.Environ.Map.init(allocator);
    errdefer env.deinit();
    try env.put("PATH", "/usr/bin:/bin");
    if (developer_dir.len > 0) try env.put("DEVELOPER_DIR", developer_dir);
    try env.put("TMPDIR", tmp_dir);
    try env.put("HOME", tmp_dir);
    return env;
}

fn hashFileSha256Hex(io: std.Io, path: []const u8) ![64]u8 {
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var reader = f.reader(io, &.{});
    while (true) {
        const n = try reader.interface.readSliceShort(&buf);
        if (n == 0) break;
        hasher.update(buf[0..n]);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn queryXcrunField(
    allocator: std.mem.Allocator,
    io: std.Io,
    xcrun_bin: []const u8,
    flag: []const u8,
    env_map: *const std.process.Environ.Map,
) ![]u8 {
    const res = try std.process.run(allocator, io, .{
        .argv = &.{ xcrun_bin, "--sdk", "macosx", flag },
        .environ_map = env_map,
    });
    defer allocator.free(res.stderr);
    if (res.term != .exited or res.term.exited != 0) {
        allocator.free(res.stdout);
        std.debug.print("qwen4-aot-metallib: {s} --sdk macosx {s} failed: {s}\n", .{ xcrun_bin, flag, res.stderr });
        return error.MetalToolchainUnavailable;
    }
    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (trimmed.len == 0) {
        allocator.free(res.stdout);
        return error.MetalToolchainUnavailable;
    }
    const out = try allocator.dupe(u8, trimmed);
    allocator.free(res.stdout);
    return out;
}

fn resolveMetalToolFallback(allocator: std.mem.Allocator, io: std.Io, name: []const u8) ![]u8 {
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

fn resolveToolchainIdentity(
    allocator: std.mem.Allocator,
    io: std.Io,
    fetch_pinned_opt: ?[]const u8,
    tmp_dir: []const u8,
) !ToolchainIdentity {
    if (fetch_pinned_opt) |fetch_pinned_path| {
        const res = try std.process.run(allocator, io, .{
            .argv = &.{ "/bin/bash", fetch_pinned_path, "--verify-only", "metal-toolchain" },
        });
        defer allocator.free(res.stdout);
        defer allocator.free(res.stderr);
        if (res.term != .exited or res.term.exited != 0) {
            std.debug.print(
                "qwen4-aot-metallib: pinned Metal toolchain verification failed.\n" ++
                    "  verify command: /bin/bash {s} --verify-only metal-toolchain\n" ++
                    "  admitted pairs: see quicksilver/scripts/ci/pins.tsv (e.g. Metal 32023.921/32023.922 @ Xcode 27.2)\n" ++
                    "  stderr:\n{s}\n",
                .{ fetch_pinned_path, res.stderr },
            );
            return error.MetalToolchainUnavailable;
        }
        const rec = parseVerifyRecord(res.stdout) catch |err| {
            std.debug.print("qwen4-aot-metallib: invalid fetch-pinned record ({s})\n", .{@errorName(err)});
            return error.MetalToolchainUnavailable;
        };

        var env_map = try buildAllowlistedEnv(allocator, rec.developer_dir, tmp_dir);
        defer env_map.deinit();

        const dev_xcrun = try std.fmt.allocPrint(allocator, "{s}/usr/bin/xcrun", .{rec.developer_dir});
        defer allocator.free(dev_xcrun);
        const xcrun_bin: []const u8 = if (std.Io.Dir.cwd().openFile(io, dev_xcrun, .{})) |f| blk: {
            f.close(io);
            break :blk dev_xcrun;
        } else |_| "/usr/bin/xcrun";

        const sdk_path = try queryXcrunField(allocator, io, xcrun_bin, "--show-sdk-path", &env_map);
        errdefer allocator.free(sdk_path);
        const sdk_ver = try queryXcrunField(allocator, io, xcrun_bin, "--show-sdk-version", &env_map);
        errdefer allocator.free(sdk_ver);
        const sdk_build = try queryXcrunField(allocator, io, xcrun_bin, "--show-sdk-build-version", &env_map);
        errdefer allocator.free(sdk_build);

        const metal_sha = try hashFileSha256Hex(io, rec.metal_bin);
        const metallib_sha = try hashFileSha256Hex(io, rec.metallib_bin);

        const metal_bin = try allocator.dupe(u8, rec.metal_bin);
        errdefer allocator.free(metal_bin);
        const metallib_bin = try allocator.dupe(u8, rec.metallib_bin);
        errdefer allocator.free(metallib_bin);
        const admitted_ver = try allocator.dupe(u8, rec.admitted_ver);
        errdefer allocator.free(admitted_ver);
        const full_ver = try allocator.dupe(u8, rec.full_ver);
        errdefer allocator.free(full_ver);
        const developer_dir = try allocator.dupe(u8, rec.developer_dir);
        errdefer allocator.free(developer_dir);

        return .{
            .metal_bin = metal_bin,
            .metallib_bin = metallib_bin,
            .admitted_ver = admitted_ver,
            .full_ver = full_ver,
            .developer_dir = developer_dir,
            .sdk_path = sdk_path,
            .sdk_version = sdk_ver,
            .sdk_build_version = sdk_build,
            .metal_bin_sha256 = metal_sha,
            .metallib_bin_sha256 = metallib_sha,
        };
    }

    // Standalone CLI fallback when `--fetch-pinned` is omitted.
    const metal_bin = try resolveMetalToolFallback(allocator, io, "metal");
    errdefer allocator.free(metal_bin);
    const metallib_bin = try resolveMetalToolFallback(allocator, io, "metallib");
    errdefer allocator.free(metallib_bin);

    var env_map = try buildAllowlistedEnv(allocator, "", tmp_dir);
    defer env_map.deinit();

    const sdk_path = try queryXcrunField(allocator, io, "/usr/bin/xcrun", "--show-sdk-path", &env_map);
    errdefer allocator.free(sdk_path);
    const sdk_ver = try queryXcrunField(allocator, io, "/usr/bin/xcrun", "--show-sdk-version", &env_map);
    errdefer allocator.free(sdk_ver);
    const sdk_build = try queryXcrunField(allocator, io, "/usr/bin/xcrun", "--show-sdk-build-version", &env_map);
    errdefer allocator.free(sdk_build);

    const ver_res = try std.process.run(allocator, io, .{
        .argv = &.{ metal_bin, "--version" },
        .environ_map = &env_map,
    });
    defer allocator.free(ver_res.stdout);
    defer allocator.free(ver_res.stderr);
    const ver_raw = if (ver_res.stdout.len > 0) ver_res.stdout else ver_res.stderr;
    const first_nl = std.mem.indexOfScalar(u8, ver_raw, '\n') orelse ver_raw.len;
    const full_ver = try allocator.dupe(u8, std.mem.trim(u8, ver_raw[0..first_nl], " \t\r"));
    errdefer allocator.free(full_ver);

    const metal_sha = try hashFileSha256Hex(io, metal_bin);
    const metallib_sha = try hashFileSha256Hex(io, metallib_bin);

    return .{
        .metal_bin = metal_bin,
        .metallib_bin = metallib_bin,
        .admitted_ver = try allocator.dupe(u8, "unpinned"),
        .full_ver = full_ver,
        .developer_dir = try allocator.dupe(u8, ""),
        .sdk_path = sdk_path,
        .sdk_version = sdk_ver,
        .sdk_build_version = sdk_build,
        .metal_bin_sha256 = metal_sha,
        .metallib_bin_sha256 = metallib_sha,
    };
}

fn compileOneAir(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: *const ToolchainIdentity,
    env_map: *const std.process.Environ.Map,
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
        tc.metal_bin,
        "-isysroot",
        tc.sdk_path,
        unit_std.stdFlag(),
        "-mmacosx-version-min=26.2",
        "-O2",
    });
    try argv.appendSlice(allocator, co.cli_flags);
    try argv.appendSlice(allocator, &.{ "-c", msl_path, "-o", air_path });

    const res = try std.process.run(allocator, io, .{
        .argv = argv.items,
        .environ_map = env_map,
    });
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
    tc: *const ToolchainIdentity,
    env_map: *const std.process.Environ.Map,
    tmp_dir: []const u8,
    units: []const CompileUnit,
    air_paths: []?[]u8,
    next_idx: std.atomic.Value(usize),
    failed: std.atomic.Value(u8),

    fn run(self: *WorkerCtx) void {
        while (self.failed.load(.acquire) == 0) {
            const i = self.next_idx.fetchAdd(1, .monotonic);
            if (i >= self.units.len) break;
            const air = compileOneAir(self.allocator, self.io, self.tc, self.env_map, self.tmp_dir, i, self.units[i]) catch {
                self.failed.store(1, .release);
                return;
            };
            self.air_paths[i] = air;
        }
    }
};

fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

fn writeStub(allocator: std.mem.Allocator, io: std.Io, cwd: std.Io.Dir, out_dir: []const u8) !void {
    const zig_path = try std.fs.path.join(allocator, &.{ out_dir, "qwen4_served_metallib.zig" });
    defer allocator.free(zig_path);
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
        \\pub const toolchain_admitted_version: []const u8 = "";
        \\pub const toolchain_full_version: []const u8 = "";
        \\pub const sdk_version: []const u8 = "";
        \\pub const sdk_build_version: []const u8 = "";
        \\pub const metal_bin_sha256: []const u8 = "";
        \\pub const metallib_bin_sha256: []const u8 = "";
        \\pub const archive_sha256s = [_][]const u8{};
        \\pub const archives = [_]Archive{};
        \\
    ;
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = stub });

    const id_path = try std.fs.path.join(allocator, &.{ out_dir, "qwen4_aot_identity.json" });
    defer allocator.free(id_path);
    const id_stub = try std.fmt.allocPrint(allocator,
        \\{{
        \\  "enabled": false,
        \\  "unit_count": 0,
        \\  "engine_abi": {d},
        \\  "model_abi": {d},
        \\  "engine_struct_size": {d},
        \\  "archives": []
        \\}}
        \\
    , .{ compiled_engine_abi_version, compiled_model_abi_version, compiled_engine_struct_size });
    defer allocator.free(id_stub);
    try cwd.writeFile(io, .{ .sub_path = id_path, .data = id_stub });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 2) {
        std.debug.print("usage: qwen4-aot-metallib <out_dir> [--disable] [--fetch-pinned <path>]\n", .{});
        return error.InvalidArguments;
    }
    const out_dir = args[1];
    var disabled_flag = false;
    var fetch_pinned_opt: ?[]const u8 = null;
    var arg_i: usize = 2;
    while (arg_i < args.len) : (arg_i += 1) {
        if (std.mem.eql(u8, args[arg_i], "--disable")) {
            disabled_flag = true;
        } else if (std.mem.eql(u8, args[arg_i], "--fetch-pinned")) {
            if (arg_i + 1 >= args.len) return error.InvalidArguments;
            arg_i += 1;
            fetch_pinned_opt = args[arg_i];
        } else {
            std.debug.print("qwen4-aot-metallib: unknown argument '{s}'\n", .{args[arg_i]});
            return error.InvalidArguments;
        }
    }
    const disabled = disabled_flag or (comptime builtin.os.tag != .macos);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);

    if (disabled) {
        try writeStub(allocator, io, cwd, out_dir);
        return;
    }

    var captured = try served_capture.collectServedKernels(allocator);
    defer served_capture.freeCaptured(allocator, &captured);

    // Deduplicate to unique `(source_sha256, math_mode)` units NOT already precompiled by Quicksilver's own `metal_units`.
    // Partition into minimal symbol-disjoint archive buckets (normally 1 single `qwen4_served.metallib`;
    // a secondary bucket is only created if two kernels export a colliding symbol name).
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
        try writeStub(allocator, io, cwd, out_dir);
        return;
    }

    const tmp_dir = try std.fs.path.join(allocator, &.{ out_dir, "air_tmp" });
    defer allocator.free(tmp_dir);
    try cwd.createDirPath(io, tmp_dir);

    var tc = try resolveToolchainIdentity(allocator, io, fetch_pinned_opt, tmp_dir);
    defer tc.deinit(allocator);

    var env_map = try buildAllowlistedEnv(allocator, tc.developer_dir, tmp_dir);
    defer env_map.deinit();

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
        .tc = &tc,
        .env_map = &env_map,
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

    const archive_names = try allocator.alloc([]u8, num_buckets);
    var archive_names_inited: usize = 0;
    defer {
        for (archive_names[0..archive_names_inited]) |n| allocator.free(n);
        allocator.free(archive_names);
    }
    const archive_shas = try allocator.alloc([64]u8, num_buckets);
    defer allocator.free(archive_shas);

    // Link each conflict-free bucket into its `.metallib` (`qwen4_served.metallib` for bucket 0).
    for (0..num_buckets) |bi| {
        const fname = if (bi == 0)
            try allocator.dupe(u8, "qwen4_served.metallib")
        else
            try std.fmt.allocPrint(allocator, "qwen4_served_{d}.metallib", .{bi});
        archive_names[bi] = fname;
        archive_names_inited = bi + 1;
        const metallib_path = try std.fs.path.join(allocator, &.{ out_dir, fname });
        defer allocator.free(metallib_path);

        var link_argv: std.ArrayList([]const u8) = .empty;
        defer link_argv.deinit(allocator);
        try link_argv.append(allocator, tc.metallib_bin);
        for (air_paths, unit_bucket.items) |p_opt, ub| {
            if (ub == bi) try link_argv.append(allocator, p_opt.?);
        }
        try link_argv.appendSlice(allocator, &.{ "-o", metallib_path });
        const link_res = try std.process.run(allocator, io, .{
            .argv = link_argv.items,
            .environ_map = &env_map,
        });
        defer allocator.free(link_res.stdout);
        defer allocator.free(link_res.stderr);
        if (link_res.term != .exited or link_res.term.exited != 0) {
            std.debug.print("qwen4-aot-metallib: metallib link failed for bucket {d}:\n{s}\n", .{ bi, link_res.stderr });
            return error.MetallibLinkFailed;
        }
        archive_shas[bi] = try hashFileSha256Hex(io, metallib_path);
    }

    // Emit `qwen4_served_metallib.zig` with embedded `.metallib` archive(s), manifests, and toolchain provenance.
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
        \\pub const toolchain_admitted_version: []const u8 = 
    , .{units.items.len});
    try writeJsonString(w, tc.admitted_ver);
    try w.writeAll(";\npub const toolchain_full_version: []const u8 = ");
    try writeJsonString(w, tc.full_ver);
    try w.writeAll(";\npub const sdk_version: []const u8 = ");
    try writeJsonString(w, tc.sdk_version);
    try w.writeAll(";\npub const sdk_build_version: []const u8 = ");
    try writeJsonString(w, tc.sdk_build_version);
    try w.writeAll(";\npub const metal_bin_sha256: []const u8 = ");
    try writeJsonString(w, &tc.metal_bin_sha256);
    try w.writeAll(";\npub const metallib_bin_sha256: []const u8 = ");
    try writeJsonString(w, &tc.metallib_bin_sha256);
    try w.writeAll(";\npub const archive_sha256s = [_][]const u8{\n");
    for (0..num_buckets) |bi| {
        try w.writeAll("    ");
        try writeJsonString(w, &archive_shas[bi]);
        try w.writeAll(",\n");
    }
    try w.writeAll("};\n");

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
        try w.print("    .{{ .metallib = @embedFile(\"{s}\"), .manifest = &manifest_{d} }},\n", .{ archive_names[bi], bi });
    }
    try w.writeAll("};\n");

    const zig_path = try std.fs.path.join(allocator, &.{ out_dir, "qwen4_served_metallib.zig" });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = aw.written() });

    // Emit `qwen4_aot_identity.json` provenance + compiled ABI receipt for `scripts/package-qwen4.sh`.
    var jaw: std.Io.Writer.Allocating = .init(allocator);
    defer jaw.deinit();
    const jw = &jaw.writer;
    try jw.print("{{\n  \"enabled\": true,\n  \"unit_count\": {d},\n  \"engine_abi\": {d},\n  \"model_abi\": {d},\n  \"engine_struct_size\": {d},\n  \"admitted_version\": ", .{
        units.items.len,
        compiled_engine_abi_version,
        compiled_model_abi_version,
        compiled_engine_struct_size,
    });
    try writeJsonString(jw, tc.admitted_ver);
    try jw.writeAll(",\n  \"compiler_version\": ");
    try writeJsonString(jw, tc.full_ver);
    try jw.writeAll(",\n  \"sdk_version\": ");
    try writeJsonString(jw, tc.sdk_version);
    try jw.writeAll(",\n  \"sdk_build_version\": ");
    try writeJsonString(jw, tc.sdk_build_version);
    try jw.writeAll(",\n  \"metal_bin_sha256\": ");
    try writeJsonString(jw, &tc.metal_bin_sha256);
    try jw.writeAll(",\n  \"metallib_bin_sha256\": ");
    try writeJsonString(jw, &tc.metallib_bin_sha256);
    try jw.writeAll(",\n  \"archives\": [");
    for (0..num_buckets) |bi| {
        if (bi > 0) try jw.writeByte(',');
        try jw.writeAll("\n    {\"name\": ");
        try writeJsonString(jw, archive_names[bi]);
        try jw.writeAll(", \"sha256\": ");
        try writeJsonString(jw, &archive_shas[bi]);
        try jw.writeByte('}');
    }
    try jw.writeAll("\n  ]\n}\n");

    const id_path = try std.fs.path.join(allocator, &.{ out_dir, "qwen4_aot_identity.json" });
    defer allocator.free(id_path);
    try cwd.writeFile(io, .{ .sub_path = id_path, .data = jaw.written() });
}

test "qwen4_aot_metallib: parseVerifyRecord enforces exact 6-field TSV contract" {
    const ok = try parseVerifyRecord("/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/Applications/Xcode.app/Contents/Developer\n");
    try std.testing.expectEqualStrings("/tc/bin/metal", ok.metal_bin);
    try std.testing.expectEqualStrings("/tc/bin/metallib", ok.metallib_bin);
    try std.testing.expectEqualStrings("32023.922", ok.admitted_ver);
    try std.testing.expectEqualStrings("32023.922.4", ok.full_ver);
    try std.testing.expectEqualStrings("/tc/bin", ok.installed_dir);
    try std.testing.expectEqualStrings("/Applications/Xcode.app/Contents/Developer", ok.developer_dir);

    try std.testing.expectError(VerifyParseError.EmptyOutput, parseVerifyRecord(""));
    try std.testing.expectError(VerifyParseError.MultiLineOutput, parseVerifyRecord("/a\t/b\t1\t2\t/c\t/d\nextra\n"));
    try std.testing.expectError(VerifyParseError.WrongFieldCount, parseVerifyRecord("/a\t/b\t1\t2\t/c\n"));
    try std.testing.expectError(VerifyParseError.WrongFieldCount, parseVerifyRecord("/a\t/b\t1\t2\t/c\t/d\textra\n"));
    try std.testing.expectError(VerifyParseError.EmptyField, parseVerifyRecord("/a\t\t1\t2\t/c\t/d\n"));
    try std.testing.expectError(VerifyParseError.RelativePath, parseVerifyRecord("bin/metal\t/b\t1\t2\t/c\t/d\n"));
}
