// SPDX-License-Identifier: Apache-2.0
//! CUDA `.cubin` symbol resolver and SHA-256 manifest verifier for Basalt kernels.
//!
//! - Uses the single shared `elf64.zig` ELF64 reader (no duplicate header/section walks).
//! - Pins every loaded `.cubin` against `cubin.manifest` (Basalt commit `14a54d72`, GPU SM
//!   architecture `sm_120`/`sm_120a`/`sm_121`/`sm_121a`, and per-file SHA-256 digest).
//! - Strips file-private (`namespace {}`) nvcc anonymous-namespace hashes when resolving
//!   `STT_FUNC` symbols inside verified cubins.

const std = @import("std");
const elf = std.elf;
const elf64 = @import("elf64.zig");

pub const EXPECTED_BASALT_COMMIT = "14a54d72";
pub const MANIFEST_FILENAME = "cubin.manifest";
pub const MANIFEST_HEADER = "# qwen4-cuda-cubin-manifest v1";

pub const Error = error{
    InvalidCubin,
    SymbolNotFound,
    AmbiguousSymbol,
    InvalidCubinManifest,
    CubinArchMismatch,
    UnpinnedCubin,
    CubinChecksumMismatch,
    OutOfMemory,
};

/// Returns true if `mangled` matches `needle` after stripping any `_GLOBAL__N__<digits/hex/ident>`
/// or `_NV_ANON_NAMESPACE` anonymous-namespace length-prefixed component from both strings.
pub fn matchesNormalized(mangled: []const u8, needle: []const u8) bool {
    if (std.mem.eql(u8, mangled, needle)) return true;
    var mi: usize = 0;
    var ni: usize = 0;
    while (true) {
        while (mi < mangled.len) {
            if (skipAnonComponent(mangled, mi)) |next_mi| {
                mi = next_mi;
                continue;
            }
            break;
        }
        while (ni < needle.len) {
            if (skipAnonComponent(needle, ni)) |next_ni| {
                ni = next_ni;
                continue;
            }
            break;
        }
        if (mi >= mangled.len or ni >= needle.len) return mi == mangled.len and ni == needle.len;
        if (mangled[mi] != needle[ni]) return false;
        mi += 1;
        ni += 1;
    }
}

fn skipAnonComponent(s: []const u8, at: usize) ?usize {
    if (at >= s.len or s[at] < '1' or s[at] > '9') return null;
    var i = at;
    var comp_len: usize = 0;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {
        comp_len = std.math.mul(usize, comp_len, 10) catch return null;
        comp_len = std.math.add(usize, comp_len, s[i] - '0') catch return null;
        if (comp_len > s.len) return null;
    }
    if (i == at or comp_len > s.len - i) return null;
    const comp = s[i .. i + comp_len];
    if (std.mem.startsWith(u8, comp, "_GLOBAL__N__") or
        std.mem.eql(u8, comp, "_NV_ANON_NAMESPACE"))
    {
        return i + comp_len;
    }
    return null;
}

fn findUniqueFunc(
    cubin: []const u8,
    ctx: anytype,
    comptime matches: fn (@TypeOf(ctx), [:0]const u8) bool,
) Error![:0]const u8 {
    const parsed = elf64.Elf64.parse(cubin) catch return error.InvalidCubin;
    const State = struct {
        user_ctx: @TypeOf(ctx),
        found: ?[:0]const u8 = null,

        fn onFunc(self: *@This(), name_z: [:0]const u8, _: elf.Elf64_Sym) anyerror!void {
            if (matches(self.user_ctx, name_z)) {
                if (self.found != null) return error.AmbiguousSymbol;
                self.found = name_z;
            }
        }
    };
    var st: State = .{ .user_ctx = ctx };
    parsed.forEachFuncSymbol(elf.SHT_SYMTAB, &st, State.onFunc) catch |err| switch (err) {
        error.AmbiguousSymbol => return error.AmbiguousSymbol,
        else => return error.InvalidCubin,
    };
    return st.found orelse error.SymbolNotFound;
}

/// Finds the exact null-terminated mangled `STT_FUNC` symbol inside `cubin` matching `needle`
/// (exact or normalized with anonymous-namespace hashes removed).
pub fn findFunctionSymbol(cubin: []const u8, needle: []const u8) Error![:0]const u8 {
    const Ctx = struct {
        needle: []const u8,
        fn match(c: @This(), name_z: [:0]const u8) bool {
            return matchesNormalized(name_z, c.needle);
        }
    };
    return findUniqueFunc(cubin, Ctx{ .needle = needle }, Ctx.match);
}

/// Finds the unique `STT_FUNC` symbol inside `cubin` whose name contains all substrings in
/// `parts` in order.
pub fn findFunctionContaining(cubin: []const u8, parts: []const []const u8) Error![:0]const u8 {
    const Ctx = struct {
        parts: []const []const u8,
        fn match(c: @This(), name_z: [:0]const u8) bool {
            var pos: usize = 0;
            for (c.parts) |part| {
                const idx = std.mem.indexOfPos(u8, name_z, pos, part) orelse return false;
                pos = idx + part.len;
            }
            return true;
        }
    };
    return findUniqueFunc(cubin, Ctx{ .parts = parts }, Ctx.match);
}

/// Pinned SHA-256 + Basalt version + SM architecture manifest (`cubin.manifest`).
pub const Manifest = struct {
    gpa: std.mem.Allocator,
    basalt_commit: []u8,
    arch: []u8,
    digests: std.StringHashMapUnmanaged([32]u8) = .empty,

    pub fn deinit(self: *Manifest) void {
        var it = self.digests.iterator();
        while (it.next()) |e| self.gpa.free(e.key_ptr.*);
        self.digests.deinit(self.gpa);
        self.gpa.free(self.basalt_commit);
        self.gpa.free(self.arch);
        self.* = undefined;
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) Error!Manifest {
        var lines = std.mem.tokenizeAny(u8, text, "\r\n");
        const first = std.mem.trim(u8, lines.next() orelse "", " \t");
        if (!std.mem.eql(u8, first, MANIFEST_HEADER)) return error.InvalidCubinManifest;

        var commit: ?[]const u8 = null;
        var arch: ?[]const u8 = null;
        var digests: std.StringHashMapUnmanaged([32]u8) = .empty;
        errdefer {
            var it = digests.iterator();
            while (it.next()) |e| gpa.free(e.key_ptr.*);
            digests.deinit(gpa);
        }

        while (lines.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t");
            if (line.len == 0 or line[0] == '#') continue;
            if (std.mem.startsWith(u8, line, "basalt_commit ")) {
                const v = std.mem.trim(u8, line["basalt_commit ".len..], " \t");
                if (v.len == 0 or commit != null) return error.InvalidCubinManifest;
                commit = v;
                continue;
            }
            if (std.mem.startsWith(u8, line, "arch ")) {
                const v = std.mem.trim(u8, line["arch ".len..], " \t");
                if (v.len == 0 or arch != null) return error.InvalidCubinManifest;
                arch = v;
                continue;
            }
            var parts = std.mem.tokenizeAny(u8, line, " \t");
            const hex = parts.next() orelse return error.InvalidCubinManifest;
            const file_name = parts.next() orelse return error.InvalidCubinManifest;
            if (parts.next() != null) return error.InvalidCubinManifest;
            if (hex.len != 64 or file_name.len == 0) return error.InvalidCubinManifest;
            if (std.mem.indexOfAny(u8, file_name, "/\\") != null) return error.InvalidCubinManifest;
            var digest: [32]u8 = undefined;
            _ = std.fmt.hexToBytes(&digest, hex) catch return error.InvalidCubinManifest;
            if (digests.contains(file_name)) return error.InvalidCubinManifest;
            const key = try gpa.dupe(u8, file_name);
            errdefer gpa.free(key);
            try digests.put(gpa, key, digest);
        }

        const c = commit orelse return error.InvalidCubinManifest;
        const a = arch orelse return error.InvalidCubinManifest;
        if (!std.mem.eql(u8, c, EXPECTED_BASALT_COMMIT)) return error.InvalidCubinManifest;
        if (digests.count() == 0) return error.InvalidCubinManifest;

        const commit_dup = try gpa.dupe(u8, c);
        errdefer gpa.free(commit_dup);
        const arch_dup = try gpa.dupe(u8, a);
        return .{
            .gpa = gpa,
            .basalt_commit = commit_dup,
            .arch = arch_dup,
            .digests = digests,
        };
    }

    /// Checks that the manifest's `arch` (`sm_<major><minor>` or `sm_<major><minor>a`) matches the
    /// active CUDA device's compute capability (refuses e.g. `sm_120a` cubins on `sm_121` GB10).
    pub fn verifyArchForDevice(self: *const Manifest, cc_major: u32, cc_minor: u32) Error!void {
        var plain_buf: [16]u8 = undefined;
        var accel_buf: [16]u8 = undefined;
        const plain = std.fmt.bufPrint(&plain_buf, "sm_{d}{d}", .{ cc_major, cc_minor }) catch return error.CubinArchMismatch;
        const accel = std.fmt.bufPrint(&accel_buf, "sm_{d}{d}a", .{ cc_major, cc_minor }) catch return error.CubinArchMismatch;
        if (!std.mem.eql(u8, self.arch, plain) and !std.mem.eql(u8, self.arch, accel)) {
            return error.CubinArchMismatch;
        }
    }

    /// Verifies that `file_name` is pinned in the manifest and `bytes` matches its SHA-256 digest.
    pub fn verifyFile(self: *const Manifest, file_name: []const u8, bytes: []const u8) Error!void {
        const expected = self.digests.get(file_name) orelse return error.UnpinnedCubin;
        var actual: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &actual, .{});
        if (!std.mem.eql(u8, &actual, &expected)) return error.CubinChecksumMismatch;
    }
};

test "basalt_cubin: strips anonymous namespace hash component" {
    try std.testing.expect(matchesNormalized(
        "_ZN6basalt7kernels44_GLOBAL__N__a2569b2d_11_i8p_head_cu_9d73f7da15i8p_pack_kernelEPhl",
        "_ZN6basalt7kernels15i8p_pack_kernelEPhl",
    ));
    try std.testing.expect(matchesNormalized(
        "_ZN6basalt7kernels44_GLOBAL__N__a2569b2d_11_i8p_head_cu_9d73f7da15i8p_pack_kernelEPhl",
        "_ZN6basalt7kernels44_GLOBAL__N__deadbeef_11_i8p_head_cu_1234567815i8p_pack_kernelEPhl",
    ));
    try std.testing.expect(!matchesNormalized(
        "_ZN6basalt7kernels44_GLOBAL__N__a2569b2d_11_i8p_head_cu_9d73f7da15i8p_pack_kernelEPhl",
        "_ZN6basalt7kernels15i8p_rows_kernelEPhl",
    ));
    try std.testing.expect(matchesNormalized(
        "_ZN9mkmid_a3b5k_midILi1ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
        "_ZN9mkmid_a3b5k_midILi1ELi1001ELi1001ELi1001ELb0EEEvNS_2MPE",
    ));
}

test "basalt_cubin: manifest pins commit, SM arch, and per-file SHA-256 fail-closed" {
    const gpa = std.testing.allocator;
    const payload = "synthetic-cubin-bytes";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);

    const text = try std.fmt.allocPrint(
        gpa,
        "{s}\nbasalt_commit {s}\narch sm_121a\n{s}  dense_sk.cubin\n",
        .{ MANIFEST_HEADER, EXPECTED_BASALT_COMMIT, &hex },
    );
    defer gpa.free(text);

    var m = try Manifest.parse(gpa, text);
    defer m.deinit();
    try m.verifyArchForDevice(12, 1);
    try std.testing.expectError(error.CubinArchMismatch, m.verifyArchForDevice(12, 0));
    try m.verifyFile("dense_sk.cubin", payload);
    try std.testing.expectError(error.CubinChecksumMismatch, m.verifyFile("dense_sk.cubin", "tampered"));
    try std.testing.expectError(error.UnpinnedCubin, m.verifyFile("other.cubin", payload));

    const bad_commit = try std.fmt.allocPrint(
        gpa,
        "{s}\nbasalt_commit deadbeef\narch sm_120a\n{s}  dense_sk.cubin\n",
        .{ MANIFEST_HEADER, &hex },
    );
    defer gpa.free(bad_commit);
    try std.testing.expectError(error.InvalidCubinManifest, Manifest.parse(gpa, bad_commit));
}
