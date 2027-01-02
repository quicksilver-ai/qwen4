// SPDX-License-Identifier: Apache-2.0
//! Build-time single-`.metallib` AOT precompiler (`qwen4-aot-metallib`).
//!
//! Captures the exact set of served kernels from `served_capture.collectServedKernels` (ONE source
//! of truth derived directly from `forward_dataflow` — zero hand-typed lists!), pins and verifies
//! the Metal toolchain via `metal_toolchain.sh --verify-only metal-toolchain` of `quickgroup-common` +
//! exported `metal_verify_record` and `metal_cli`, compiles every unique non-Quicksilver-precompiled
//! MSL unit in parallel to `.air` using `metal_cli.probeMinOsFlag` + `metal_cli.runMetalCompile`
//! under `metal_cli.buildAllowListedEnv`, links them into ONE `qwen4_served.metallib`, verifies
//! every linked `.metallib` via `metal_cli.verifyMetallibMatchesSdk` plus upper-bound macOS
//! target check, and writes:
//!   - `qwen4_served_metallib.zig`: embedded `.metallib` bytes, `qs.PrecompiledEntry` manifest,
//!     and toolchain identity provenance constants.
//!   - `qwen4_aot_identity.json`: structured build-receipt provenance for `scripts/package-qwen4.sh`.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const served_capture = @import("served_capture");
const quickengine_abi = @import("quickengine_abi");
const metal_cli = @import("metal_cli");
const metal_verify_record = @import("metal_verify_record");

const compiled_engine_abi_version: u32 = quickengine_abi.engine_abi.version;
const compiled_model_abi_version: u32 = quickengine_abi.model_vtable.model_abi_version;
const compiled_engine_struct_size: usize = @sizeOf(quickengine_abi.engine_abi.Engine);

const MAX_LINKED_METALLIB_BYTES: usize = 256 * 1024 * 1024;

const CompileUnit = struct {
    source: []const u8,
    sha256: [32]u8,
    math_mode: qs.MathMode,
    fn_name: []const u8,
};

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

const MinOsFlags = struct {
    metal32: ?[]const u8 = null,
    metal40: ?[]const u8 = null,

    fn forStd(self: MinOsFlags, unit_std: qs.math_mode.MetalStd) ?[]const u8 {
        return switch (unit_std) {
            .metal3_2 => self.metal32,
            .metal4_0 => self.metal40,
        };
    }
};

pub const VerifyMetallibError = metal_cli.MetalCliError || error{
    MetallibVersionAboveTarget,
};

/// Fail-closed verification of a linked macOS `.metallib` archive:
/// 1. Delegates MTLB header, macOS platform, function-count, uniform AIR version, and lower-bound
///    (`platform_version >= min_os`) checks to Quicksilver's single-owner `metal_cli.verifyMetallibMatchesSdk`.
/// 2. Refuses any archive built for a newer macOS `(major, minor) > (max_os.major, max_os.minor)`
///    (patch updates such as `27.2.1` on `27.2` remain accepted).
pub fn verifyLinkedMetallib(
    bytes: []const u8,
    min_os: []const u8,
    max_os: []const u8,
) VerifyMetallibError!metal_cli.MetallibVersionInfo {
    const info = try metal_cli.verifyMetallibMatchesSdk(bytes, min_os);
    const max_ver = try metal_cli.parseSdkVersion(max_os);
    if (info.platform_version.major > max_ver.major or
        (info.platform_version.major == max_ver.major and info.platform_version.minor > max_ver.minor))
    {
        return error.MetallibVersionAboveMaxOs;
    }
    return info;
}

fn sha256HexBytes(data: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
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

fn resolveDeveloperDirFallback(allocator: std.mem.Allocator, io: std.Io) ![]u8 {
    const res = try std.process.run(allocator, io, .{
        .argv = &.{ "/usr/bin/xcode-select", "-p" },
    });
    defer allocator.free(res.stderr);
    if (res.term != .exited or res.term.exited != 0) {
        allocator.free(res.stdout);
        std.debug.print("qwen4-aot-metallib: xcode-select -p failed: {s}\n", .{res.stderr});
        return error.MetalToolchainUnavailable;
    }
    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (trimmed.len == 0 or !std.fs.path.isAbsolute(trimmed)) {
        allocator.free(res.stdout);
        return error.MetalToolchainUnavailable;
    }
    const out = try allocator.dupe(u8, trimmed);
    allocator.free(res.stdout);
    return out;
}

fn resolveMetalToolFallback(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    name: []const u8,
) ![]u8 {
    const res = try std.process.run(allocator, io, .{
        .argv = &.{ "/usr/bin/xcrun", "-sdk", "macosx", "-f", name },
        .environ_map = env_map,
    });
    defer allocator.free(res.stderr);
    if (res.term != .exited or res.term.exited != 0) {
        allocator.free(res.stdout);
        std.debug.print("qwen4-aot-metallib: xcrun -sdk macosx -f {s} failed: {s}\n", .{ name, res.stderr });
        return error.MetalToolchainUnavailable;
    }
    const trimmed = std.mem.trimEnd(u8, res.stdout, "\r\n \t");
    if (trimmed.len == 0 or !std.fs.path.isAbsolute(trimmed)) {
        allocator.free(res.stdout);
        return error.MetalToolchainUnavailable;
    }
    const out = try allocator.dupe(u8, trimmed);
    allocator.free(res.stdout);
    return out;
}

fn resolveToolchainIdentity(
    allocator: std.mem.Allocator,
    io: std.Io,
    toolchain_check_opt: ?[]const u8,
    tmp_dir: []const u8,
) !ToolchainIdentity {
    if (toolchain_check_opt) |toolchain_check| {
        const res = try std.process.run(allocator, io, .{
            .argv = &.{ "/bin/bash", toolchain_check, "--verify-only", "metal-toolchain" },
        });
        defer allocator.free(res.stdout);
        defer allocator.free(res.stderr);
        if (res.term != .exited or res.term.exited != 0) {
            std.debug.print(
                "qwen4-aot-metallib: pinned Metal toolchain verification failed.\n" ++
                    "  verify command: /bin/bash {s} --verify-only metal-toolchain\n" ++
                    "  admitted pairs: see metal_toolchain.tsv beside it (e.g. Metal 32023.921/32023.922 @ Xcode 27.2)\n" ++
                    "  stderr:\n{s}\n",
                .{ toolchain_check, res.stderr },
            );
            return error.MetalToolchainUnavailable;
        }
        const rec = metal_verify_record.parse(res.stdout) catch |err| {
            std.debug.print("qwen4-aot-metallib: invalid record of the toolchain check ({s})\n", .{@errorName(err)});
            return error.MetalToolchainUnavailable;
        };

        var env_map = try metal_cli.buildAllowListedEnv(allocator, rec.developer_dir, tmp_dir, tmp_dir);
        defer env_map.deinit();

        const sdk_path = try metal_cli.queryXcrun(allocator, io, rec.developer_dir, &env_map, "--show-sdk-path");
        errdefer allocator.free(sdk_path);
        if (!std.fs.path.isAbsolute(sdk_path)) return metal_cli.MetalCliError.InvalidSdkPath;
        const sdk_ver = try metal_cli.queryXcrun(allocator, io, rec.developer_dir, &env_map, "--show-sdk-version");
        errdefer allocator.free(sdk_ver);
        const sdk_build = try metal_cli.queryXcrun(allocator, io, rec.developer_dir, &env_map, "--show-sdk-build-version");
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

    // Standalone CLI fallback when `--toolchain-check` is omitted.
    const developer_dir = try resolveDeveloperDirFallback(allocator, io);
    errdefer allocator.free(developer_dir);

    var env_map = try metal_cli.buildAllowListedEnv(allocator, developer_dir, tmp_dir, tmp_dir);
    defer env_map.deinit();

    const metal_bin = try resolveMetalToolFallback(allocator, io, &env_map, "metal");
    errdefer allocator.free(metal_bin);
    const metallib_bin = try resolveMetalToolFallback(allocator, io, &env_map, "metallib");
    errdefer allocator.free(metallib_bin);

    const sdk_path = try metal_cli.queryXcrun(allocator, io, developer_dir, &env_map, "--show-sdk-path");
    errdefer allocator.free(sdk_path);
    if (!std.fs.path.isAbsolute(sdk_path)) return metal_cli.MetalCliError.InvalidSdkPath;
    const sdk_ver = try metal_cli.queryXcrun(allocator, io, developer_dir, &env_map, "--show-sdk-version");
    errdefer allocator.free(sdk_ver);
    const sdk_build = try metal_cli.queryXcrun(allocator, io, developer_dir, &env_map, "--show-sdk-build-version");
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
        .developer_dir = developer_dir,
        .sdk_path = sdk_path,
        .sdk_version = sdk_ver,
        .sdk_build_version = sdk_build,
        .metal_bin_sha256 = metal_sha,
        .metallib_bin_sha256 = metallib_sha,
    };
}

fn probeMinOsForStd(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: *const ToolchainIdentity,
    tmp_dir: []const u8,
    unit_std: qs.math_mode.MetalStd,
) !?[]const u8 {
    const std_flag = unit_std.stdFlag();
    const tag = switch (unit_std) {
        .metal3_2 => "32",
        .metal4_0 => "40",
    };
    const probe_src = try std.fmt.allocPrint(allocator, "{s}/probe_{s}.metal", .{ tmp_dir, tag });
    defer allocator.free(probe_src);
    const probe_air = try std.fmt.allocPrint(allocator, "{s}/probe_{s}.air", .{ tmp_dir, tag });
    defer allocator.free(probe_air);

    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = probe_src,
        .data = metal_cli.defaultProbeSource(std_flag),
    });

    const probe = try metal_cli.probeMinOsFlag(allocator, io, .{
        .metal_bin = tc.metal_bin,
        .sdk_path = tc.sdk_path,
        .std_flag = std_flag,
        .fallback_min_os_flag = unit_std.minOsFlag(),
        .developer_dir = tc.developer_dir,
        .tmp_dir = tmp_dir,
        .src_path = probe_src,
        .out_path = probe_air,
    });
    defer probe.deinit(allocator);
    return probe.min_os_flag;
}

fn compileOneAir(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: *const ToolchainIdentity,
    min_os_flags: MinOsFlags,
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

    const unit_std = catalog.metal_units.declaredMetalStd(unit.source) orelse .metal4_0;
    const co = qs.math_mode.metalCompileOptions(unit.math_mode, unit_std);

    const res = try metal_cli.runMetalCompile(allocator, io, .{
        .metal_bin = tc.metal_bin,
        .flags = .{
            .sdk_path = tc.sdk_path,
            .std_flag = co.std_flag,
            .min_os_flag = min_os_flags.forStd(unit_std),
            .opt_flag = "-O2",
            .math_flags = co.cli_flags,
        },
        .output_kind = .air_object,
        .src_path = msl_path,
        .out_path = air_path,
    }, env_map);
    defer res.deinit(allocator);
    if (res.exit_code == null or res.exit_code.? != 0) {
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
    min_os_flags: MinOsFlags,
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
            const air = compileOneAir(
                self.allocator,
                self.io,
                self.tc,
                self.min_os_flags,
                self.env_map,
                self.tmp_dir,
                i,
                self.units[i],
            ) catch {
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

fn bucketExpectedMinOs(
    units: []const CompileUnit,
    unit_bucket: []const usize,
    bi: usize,
    min_os_flags: MinOsFlags,
    sdk_version: []const u8,
) []const u8 {
    var best: ?[]const u8 = null;
    for (units, unit_bucket) |u, ub| {
        if (ub != bi) continue;
        const unit_std = catalog.metal_units.declaredMetalStd(u.source) orelse .metal4_0;
        const mf = min_os_flags.forStd(unit_std) orelse continue;
        const ver = mf["-mmacosx-version-min=".len..];
        if (best) |cur| {
            const cur_v = metal_cli.parseSdkVersion(cur) catch continue;
            const new_v = metal_cli.parseSdkVersion(ver) catch continue;
            if (new_v.lessThan(cur_v)) best = ver;
        } else {
            best = ver;
        }
    }
    return best orelse sdk_version;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 2) {
        std.debug.print("usage: qwen4-aot-metallib <out_dir> [--toolchain-check <path>] [--max-macos <ver>]\n", .{});
        return error.InvalidArguments;
    }
    const out_dir = args[1];
    var toolchain_check_opt: ?[]const u8 = null;
    var max_macos_opt: ?[]const u8 = null;
    var arg_i: usize = 2;
    while (arg_i < args.len) : (arg_i += 1) {
        if (std.mem.eql(u8, args[arg_i], "--toolchain-check")) {
            if (arg_i + 1 >= args.len) return error.InvalidArguments;
            arg_i += 1;
            toolchain_check_opt = args[arg_i];
        } else if (std.mem.eql(u8, args[arg_i], "--max-macos")) {
            if (arg_i + 1 >= args.len) return error.InvalidArguments;
            arg_i += 1;
            max_macos_opt = args[arg_i];
        } else {
            std.debug.print("qwen4-aot-metallib: unknown argument '{s}'\n", .{args[arg_i]});
            return error.InvalidArguments;
        }
    }
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);

    if (comptime builtin.os.tag != .macos) {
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
        if (catalog.metal_units.expectsPrecompiled(k.source, k.math_mode)) continue;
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

    var tc = try resolveToolchainIdentity(allocator, io, toolchain_check_opt, tmp_dir);
    defer tc.deinit(allocator);

    var env_map = try metal_cli.buildAllowListedEnv(allocator, tc.developer_dir, tmp_dir, tmp_dir);
    defer env_map.deinit();

    var has_metal32 = false;
    var has_metal40 = false;
    for (units.items) |u| {
        const unit_std = catalog.metal_units.declaredMetalStd(u.source) orelse .metal4_0;
        switch (unit_std) {
            .metal3_2 => has_metal32 = true,
            .metal4_0 => has_metal40 = true,
        }
    }
    var min_os_flags: MinOsFlags = .{};
    if (has_metal32) {
        min_os_flags.metal32 = try probeMinOsForStd(allocator, io, &tc, tmp_dir, .metal3_2);
    }
    if (has_metal40) {
        min_os_flags.metal40 = try probeMinOsForStd(allocator, io, &tc, tmp_dir, .metal4_0);
    }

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
        .min_os_flags = min_os_flags,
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

    const max_target_os = max_macos_opt orelse tc.sdk_version;

    // Link each conflict-free bucket into its `.metallib` (`qwen4_served.metallib` for bucket 0)
    // and fail closed if its MTLB platform or AIR version does not match the target SDK contract.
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

        const linked_bytes = try cwd.readFileAlloc(io, metallib_path, allocator, .limited(MAX_LINKED_METALLIB_BYTES));
        defer allocator.free(linked_bytes);
        const min_os = bucketExpectedMinOs(units.items, unit_bucket.items, bi, min_os_flags, tc.sdk_version);
        _ = verifyLinkedMetallib(linked_bytes, min_os, max_target_os) catch |err| {
            std.debug.print(
                "qwen4-aot-metallib: linked archive '{s}' failed MTLB version check (min='{s}', max='{s}', err={s})\n",
                .{ fname, min_os, max_target_os, @errorName(err) },
            );
            return err;
        };
        archive_shas[bi] = sha256HexBytes(linked_bytes);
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

    // Emit ONE manifest entry per unit recording its minimum required Metal language version
    // (`declaredMetalStd(source) orelse .metal4_0`). At load time, `registerServedMetallib`
    // relabels every compatible entry (`entry.lang_ver <= api_ver`) to
    // `qs.backend.effectiveMetalLangVer(dev.info.api_version)`, matching `quicksilver`'s
    // `precompiled_catalog.ensureRegistered` single-owner rule.
    for (0..num_buckets) |bi| {
        try w.print("const manifest_{d} = [_]Entry{{\n", .{bi});
        for (units.items, unit_bucket.items) |u, ub| {
            if (ub != bi) continue;
            const unit_std = catalog.metal_units.declaredMetalStd(u.source) orelse .metal4_0;
            const lv = unit_std.langVer();
            try w.writeAll("    .{ .source_sha256 = .{");
            for (u.sha256, 0..) |b, byte_i| {
                if (byte_i > 0) try w.writeAll(",");
                try w.print("0x{x:0>2}", .{b});
            }
            try w.print("}}, .lang_ver = 0x{x:0>8}, .math_mode = {d} }}, // {s}\n", .{
                lv,
                @backingInt(u.math_mode),
                u.fn_name,
            });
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

fn buildSyntheticMetallibForTest(
    allocator: std.mem.Allocator,
    platform: u8,
    plat_ver: metal_cli.SemVer3,
    air_versions: []const metal_cli.AirVersion,
) ![]u8 {
    var fn_list: std.ArrayList(u8) = .empty;
    defer fn_list.deinit(allocator);
    for (air_versions) |av| {
        const rec_size: u32 = 4 + (4 + 2 + 8) + 4;
        var sz_b: [4]u8 = undefined;
        std.mem.writeInt(u32, &sz_b, rec_size, .little);
        try fn_list.appendSlice(allocator, &sz_b);
        try fn_list.appendSlice(allocator, "VERS");
        var vl: [2]u8 = undefined;
        std.mem.writeInt(u16, &vl, 8, .little);
        try fn_list.appendSlice(allocator, &vl);
        var vb: [8]u8 = @splat(0);
        std.mem.writeInt(u16, vb[0..2], av.major, .little);
        std.mem.writeInt(u16, vb[2..4], av.minor, .little);
        std.mem.writeInt(u16, vb[4..6], 4, .little);
        std.mem.writeInt(u16, vb[6..8], 0, .little);
        try fn_list.appendSlice(allocator, &vb);
        try fn_list.appendSlice(allocator, "ENDT");
    }

    const total = metal_cli.METALLIB_HEADER_SIZE + 4 + fn_list.items.len;
    const buf = try allocator.alloc(u8, total);
    @memset(buf, 0);
    @memcpy(buf[0..4], metal_cli.METALLIB_MAGIC);
    std.mem.writeInt(u16, buf[4..6], 0x8001, .little);
    std.mem.writeInt(u16, buf[6..8], 2, .little);
    std.mem.writeInt(u16, buf[8..10], 9, .little);
    buf[11] = 0x80 | (platform & 0x7f);
    std.mem.writeInt(u16, buf[12..14], plat_ver.major, .little);
    buf[14] = plat_ver.minor;
    buf[15] = plat_ver.patch;
    std.mem.writeInt(u64, buf[16..24], total, .little);
    std.mem.writeInt(u64, buf[24..32], metal_cli.METALLIB_HEADER_SIZE, .little);
    std.mem.writeInt(u64, buf[32..40], fn_list.items.len, .little);
    std.mem.writeInt(u32, buf[metal_cli.METALLIB_HEADER_SIZE..][0..4], @intCast(air_versions.len), .little);
    @memcpy(buf[metal_cli.METALLIB_HEADER_SIZE + 4 ..], fn_list.items);
    return buf;
}

test "qwen4_aot_metallib: metal_verify_record.parse enforces Quicksilver single-owner conformance cases" {
    for (metal_verify_record.conformance_cases) |tc| {
        if (tc.expected_error) |want_err| {
            try std.testing.expectError(want_err, metal_verify_record.parse(tc.input));
        } else {
            const ok = try metal_verify_record.parse(tc.input);
            try std.testing.expectEqualStrings("/tc/bin/metal", ok.metal_bin);
            try std.testing.expectEqualStrings("/tc/bin/metallib", ok.metallib_bin);
            try std.testing.expectEqualStrings("32023.922", ok.admitted_ver);
            try std.testing.expectEqualStrings("32023.922.4", ok.full_ver);
            try std.testing.expectEqualStrings("/tc/bin", ok.installed_dir);
            try std.testing.expectEqualStrings("/dev/dir", ok.developer_dir);
        }
    }
}

test "qwen4_aot_metallib: verifyLinkedMetallib accepts target/patch and refuses older, newer macOS, and mixed AIR archives" {
    const a = std.testing.allocator;

    // 1. Exact macOS 27.2 archive with uniform AIR 2.9 passes.
    const ok_27_2 = try buildSyntheticMetallibForTest(a, metal_cli.METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2 }, &.{
        .{ .major = 2, .minor = 9 },
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(ok_27_2);
    const info = try verifyLinkedMetallib(ok_27_2, "27.2", "27.2");
    try std.testing.expectEqual(@as(u32, 2), info.function_count);
    try std.testing.expectEqual(@as(u16, 27), info.platform_version.major);
    try std.testing.expectEqual(@as(u8, 2), info.platform_version.minor);

    // 2. Patch version (27.2.1) on target 27.2 passes.
    const patch_27_2_1 = try buildSyntheticMetallibForTest(a, metal_cli.METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2, .patch = 1 }, &.{
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(patch_27_2_1);
    _ = try verifyLinkedMetallib(patch_27_2_1, "27.2", "27.2");

    // 3. Downgraded archive (26.2 < 27.2) fails closed via metal_cli.
    const older_26_2 = try buildSyntheticMetallibForTest(a, metal_cli.METALLIB_PLATFORM_MACOS, .{ .major = 26, .minor = 2 }, &.{
        .{ .major = 2, .minor = 8 },
    });
    defer a.free(older_26_2);
    try std.testing.expectError(error.MetallibVersionBelowSdk, verifyLinkedMetallib(older_26_2, "27.2", "27.2"));

    // 4. Archive built for a newer macOS (minor 27.3 > 27.2 or major 28.0 > 27.2) fails closed.
    const newer_27_3 = try buildSyntheticMetallibForTest(a, metal_cli.METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 3 }, &.{
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(newer_27_3);
    try std.testing.expectError(error.MetallibVersionAboveMaxOs, verifyLinkedMetallib(newer_27_3, "27.2", "27.2"));
    try std.testing.expectError(error.MetallibVersionAboveMaxOs, verifyLinkedMetallib(newer_27_3, "26.0", "27.2"));

    const newer_28_0 = try buildSyntheticMetallibForTest(a, metal_cli.METALLIB_PLATFORM_MACOS, .{ .major = 28, .minor = 0 }, &.{
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(newer_28_0);
    try std.testing.expectError(error.MetallibVersionAboveMaxOs, verifyLinkedMetallib(newer_28_0, "27.2", "27.2"));

    // 5. Mixed AIR (2.9 + 2.8) fails closed via metal_cli.
    const mixed_air = try buildSyntheticMetallibForTest(a, metal_cli.METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2 }, &.{
        .{ .major = 2, .minor = 9 },
        .{ .major = 2, .minor = 8 },
    });
    defer a.free(mixed_air);
    try std.testing.expectError(error.MetallibMixedAirVersion, verifyLinkedMetallib(mixed_air, "27.2", "27.2"));

    // 6. Non-macOS platform, empty archive, and truncated archive fail closed.
    const non_macos = try buildSyntheticMetallibForTest(a, 2, .{ .major = 27, .minor = 2 }, &.{
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(non_macos);
    try std.testing.expectError(error.UnsupportedMetallibPlatform, verifyLinkedMetallib(non_macos, "27.2", "27.2"));

    const empty_lib = try buildSyntheticMetallibForTest(a, metal_cli.METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2 }, &.{});
    defer a.free(empty_lib);
    try std.testing.expectError(error.InvalidMetallib, verifyLinkedMetallib(empty_lib, "27.2", "27.2"));
    try std.testing.expectError(error.InvalidMetallib, verifyLinkedMetallib(ok_27_2[0 .. ok_27_2.len - 1], "27.2", "27.2"));
}
