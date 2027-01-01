// SPDX-License-Identifier: Apache-2.0
//! Build-time AOT RDNA HSACO embedder (`qwen4-rdna-aot`).
//!
//! Validates the compiled AMDGPU COv6 ELF64 HSACO bundles (`gfx1151` and `gfx1201`)
//! produced by `scripts/build-rdna-hsaco.sh`, copies them into the output directory for
//! `@embedFile`, and emits:
//!   - `qwen4_served_rdna_hsaco.zig`: embedded `gfx1151` & `gfx1201` HSACO byte slices
//!     and SHA-256 digests so `libqwen4.so` is 100% self-contained (`rt_jit == 0`).
//!   - `qwen4_rdna_aot_identity.json`: structured build-receipt provenance for
//!     `scripts/package-qwen4.sh` (`engine_abi`, `model_abi`, `engine_struct_size`,
//!     `compiler_version`, `clang_bin_sha256`, bundle sizes, and SHA-256 digests).

const std = @import("std");
const quickengine_abi = @import("quickengine_abi");

const compiled_engine_abi_version: u32 = quickengine_abi.engine_abi.version;
const compiled_model_abi_version: u32 = quickengine_abi.model_vtable.model_abi_version;
const compiled_engine_struct_size: usize = @sizeOf(quickengine_abi.engine_abi.Engine);

const MAX_HSACO_BYTES: usize = 64 * 1024 * 1024;
const MAX_BIN_HASH_BYTES: usize = 256 * 1024 * 1024;
const EM_AMDGPU: u16 = 224;

fn readAndValidateHsaco(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !struct { bytes: []u8, sha256_hex: [64]u8 } {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(MAX_HSACO_BYTES));
    errdefer allocator.free(bytes);

    if (bytes.len < 64 or
        !std.mem.eql(u8, bytes[0..4], "\x7fELF") or
        bytes[4] != 2 or // ELFCLASS64
        bytes[5] != 1) // ELFDATA2LSB
    {
        std.debug.print("qwen4-rdna-aot: '{s}' is not a valid ELF64 LE HSACO bundle\n", .{path});
        return error.InvalidHsacoFormat;
    }
    const e_machine = std.mem.readInt(u16, bytes[18..20], .little);
    if (e_machine != EM_AMDGPU) {
        std.debug.print("qwen4-rdna-aot: '{s}' has e_machine={d}, expected EM_AMDGPU ({d})\n", .{ path, e_machine, EM_AMDGPU });
        return error.InvalidHsacoFormat;
    }

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    return .{ .bytes = bytes, .sha256_hex = hex };
}

fn jsonEscapeAlloc(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => if (c >= 0x20) try out.append(allocator, c),
        }
    }
    return out.toOwnedSlice(allocator);
}

fn probeCompilerIdentity(
    allocator: std.mem.Allocator,
    io: std.Io,
    clang_path: []const u8,
) !struct { version_escaped: []u8, bin_sha256: [64]u8 } {
    const res = try std.process.run(allocator, io, .{
        .argv = &.{ clang_path, "--version" },
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    const first_line_raw = blk: {
        const src = if (res.stdout.len > 0) res.stdout else res.stderr;
        const nl = std.mem.indexOfAny(u8, src, "\r\n") orelse src.len;
        break :blk std.mem.trim(u8, src[0..nl], " \t");
    };
    if (first_line_raw.len == 0) return error.CompilerVersionUnavailable;
    const escaped = try jsonEscapeAlloc(allocator, first_line_raw);
    errdefer allocator.free(escaped);

    const bin_bytes = try std.Io.Dir.cwd().readFileAlloc(io, clang_path, allocator, .limited(MAX_BIN_HASH_BYTES));
    defer allocator.free(bin_bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bin_bytes, &digest, .{});
    return .{
        .version_escaped = escaped,
        .bin_sha256 = std.fmt.bytesToHex(digest, .lower),
    };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len != 5) {
        std.debug.print("usage: qwen4-rdna-aot <out_dir> <gfx1151.hsaco> <gfx1201.hsaco> <clang_path>\n", .{});
        std.process.exit(2);
    }

    const out_dir_path = args[1];
    const g11_in = args[2];
    const g12_in = args[3];
    const clang_path = args[4];

    const g11 = try readAndValidateHsaco(allocator, init.io, g11_in);
    defer allocator.free(g11.bytes);
    const g12 = try readAndValidateHsaco(allocator, init.io, g12_in);
    defer allocator.free(g12.bytes);
    const comp = try probeCompilerIdentity(allocator, init.io, clang_path);
    defer allocator.free(comp.version_escaped);

    try std.Io.Dir.cwd().createDirPath(init.io, out_dir_path);
    var out_dir = try std.Io.Dir.cwd().openDir(init.io, out_dir_path, .{});
    defer out_dir.close(init.io);

    try out_dir.writeFile(init.io, .{ .sub_path = "qwen4_rdna_gfx1151.hsaco", .data = g11.bytes });
    try out_dir.writeFile(init.io, .{ .sub_path = "qwen4_rdna_gfx1201.hsaco", .data = g12.bytes });

    const zig_src = try std.fmt.allocPrint(allocator,
        \\// SPDX-License-Identifier: Apache-2.0
        \\// Generated by tools/qwen4_rdna_aot.zig — do not edit.
        \\pub const enabled: bool = true;
        \\pub const gfx1151_hsaco: []const u8 = @embedFile("qwen4_rdna_gfx1151.hsaco");
        \\pub const gfx1201_hsaco: []const u8 = @embedFile("qwen4_rdna_gfx1201.hsaco");
        \\pub const gfx1151_sha256: []const u8 = "{s}";
        \\pub const gfx1201_sha256: []const u8 = "{s}";
        \\pub const compiler_version: []const u8 = "{s}";
        \\
    , .{ g11.sha256_hex, g12.sha256_hex, comp.version_escaped });
    defer allocator.free(zig_src);
    try out_dir.writeFile(init.io, .{ .sub_path = "qwen4_served_rdna_hsaco.zig", .data = zig_src });

    const id_json = try std.fmt.allocPrint(allocator,
        \\{{
        \\  "enabled": true,
        \\  "engine_abi": {d},
        \\  "model_abi": {d},
        \\  "engine_struct_size": {d},
        \\  "compiler_version": "{s}",
        \\  "clang_bin_sha256": "{s}",
        \\  "bundles": [
        \\    {{ "chip": "gfx1151", "bytes": {d}, "sha256": "{s}" }},
        \\    {{ "chip": "gfx1201", "bytes": {d}, "sha256": "{s}" }}
        \\  ]
        \\}}
        \\
    , .{
        compiled_engine_abi_version,
        compiled_model_abi_version,
        compiled_engine_struct_size,
        comp.version_escaped,
        comp.bin_sha256,
        g11.bytes.len,
        g11.sha256_hex,
        g12.bytes.len,
        g12.sha256_hex,
    });
    defer allocator.free(id_json);
    try out_dir.writeFile(init.io, .{ .sub_path = "qwen4_rdna_aot_identity.json", .data = id_json });
}
