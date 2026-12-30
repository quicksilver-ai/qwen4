// SPDX-License-Identifier: Apache-2.0
//! Pure-Zig ELF64 symbol resolver for CUDA `.cubin` modules compiled from Basalt kernels.
//!
//! File-private (`namespace {}`) CUDA kernels carry a per-build hash in their Itanium mangled
//! symbol name (`_GLOBAL__N__<hex>_<len>_<file>_cu_<hex>`). This module reads the ELF64 `.symtab`
//! and `.strtab` directly (zero external tool dependency) and matches kernels after stripping any
//! anonymous-namespace prefix segment, returning the exact mangled symbol string present in the
//! `.cubin` for `cuModuleGetFunction`.

const std = @import("std");
const elf = std.elf;

pub const Error = error{
    InvalidCubin,
    SymbolNotFound,
    AmbiguousSymbol,
    OutOfMemory,
};

/// Returns true if `mangled` matches `needle` after stripping any `_GLOBAL__N__<digits/hex/ident>`
/// or `_NV_ANON_NAMESPACE` anonymous-namespace length-prefixed component from both strings.
///
/// That lets callers pass either a normalized symbol name or a symbol captured from another build
/// path/hash and still resolve the exact `STT_FUNC` entry present in any freshly built `.cubin`.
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

/// If `s[at..]` starts with `<decimal_len>_GLOBAL__N__...` (where the digits give the exact byte
/// length of the identifier starting at `_GLOBAL__N__`), returns the index immediately after that
/// identifier. Otherwise returns `null`.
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

/// Finds the exact null-terminated mangled `STT_FUNC` symbol inside `cubin` matching `needle`
/// (exact or normalized with anonymous-namespace hashes removed). Returns a slice directly into
/// `cubin`'s `.strtab` (sentinel-terminated).
pub fn findFunctionSymbol(cubin: []const u8, needle: []const u8) Error![:0]const u8 {
    if (cubin.len < @sizeOf(elf.Elf64_Ehdr) or !std.mem.eql(u8, cubin[0..4], "\x7fELF")) {
        return error.InvalidCubin;
    }
    const hdr = std.mem.bytesToValue(elf.Elf64_Ehdr, cubin[0..@sizeOf(elf.Elf64_Ehdr)]);
    if (cubin[elf.EI.CLASS] != elf.ELFCLASS64 or cubin[elf.EI.DATA] != elf.ELFDATA2LSB) {
        return error.InvalidCubin;
    }
    if (hdr.e_shentsize != @sizeOf(elf.Elf64_Shdr)) return error.InvalidCubin;
    const sh_total = std.math.mul(u64, hdr.e_shnum, hdr.e_shentsize) catch return error.InvalidCubin;
    if (hdr.e_shoff > cubin.len or sh_total > cubin.len - hdr.e_shoff) return error.InvalidCubin;

    var found: ?[:0]const u8 = null;
    for (0..hdr.e_shnum) |si| {
        const sh_off: usize = @intCast(hdr.e_shoff + si * hdr.e_shentsize);
        const sh = std.mem.bytesToValue(elf.Elf64_Shdr, cubin[sh_off..][0..@sizeOf(elf.Elf64_Shdr)]);
        if (sh.sh_type != elf.SHT_SYMTAB) continue;
        if (sh.sh_entsize != @sizeOf(elf.Elf64_Sym)) return error.InvalidCubin;
        if (sh.sh_link >= hdr.e_shnum) return error.InvalidCubin;
        if (sh.sh_offset > cubin.len or sh.sh_size > cubin.len - sh.sh_offset) return error.InvalidCubin;

        const str_sh_off: usize = @intCast(hdr.e_shoff + sh.sh_link * hdr.e_shentsize);
        const str_sh = std.mem.bytesToValue(elf.Elf64_Shdr, cubin[str_sh_off..][0..@sizeOf(elf.Elf64_Shdr)]);
        if (str_sh.sh_offset > cubin.len or str_sh.sh_size > cubin.len - str_sh.sh_offset) return error.InvalidCubin;
        const strtab = cubin[@intCast(str_sh.sh_offset)..][0..@intCast(str_sh.sh_size)];

        const n_syms: usize = @intCast(sh.sh_size / @sizeOf(elf.Elf64_Sym));
        for (0..n_syms) |i| {
            const sym_off: usize = @intCast(sh.sh_offset + i * @sizeOf(elf.Elf64_Sym));
            const sym = std.mem.bytesToValue(elf.Elf64_Sym, cubin[sym_off..][0..@sizeOf(elf.Elf64_Sym)]);
            if (sym.st_type() != elf.STT_FUNC) continue;
            if (sym.st_name == 0 or sym.st_name >= strtab.len) continue;
            const tail = strtab[sym.st_name..];
            const nul = std.mem.indexOfScalar(u8, tail, 0) orelse continue;
            const name_z: [:0]const u8 = tail[0..nul :0];
            if (matchesNormalized(name_z, needle)) {
                if (found != null) return error.AmbiguousSymbol;
                found = name_z;
            }
        }
    }
    return found orelse error.SymbolNotFound;
}

/// Finds the unique `STT_FUNC` symbol inside `cubin` whose normalized name contains ALL
/// substrings in `parts` in order. Useful when template arguments contain anonymous-namespace
/// types whose exact mangling varies across builds.
pub fn findFunctionContaining(cubin: []const u8, parts: []const []const u8) Error![:0]const u8 {
    if (cubin.len < @sizeOf(elf.Elf64_Ehdr) or !std.mem.eql(u8, cubin[0..4], "\x7fELF")) {
        return error.InvalidCubin;
    }
    const hdr = std.mem.bytesToValue(elf.Elf64_Ehdr, cubin[0..@sizeOf(elf.Elf64_Ehdr)]);
    if (cubin[elf.EI.CLASS] != elf.ELFCLASS64 or cubin[elf.EI.DATA] != elf.ELFDATA2LSB) {
        return error.InvalidCubin;
    }
    if (hdr.e_shentsize != @sizeOf(elf.Elf64_Shdr)) return error.InvalidCubin;
    const sh_total = std.math.mul(u64, hdr.e_shnum, hdr.e_shentsize) catch return error.InvalidCubin;
    if (hdr.e_shoff > cubin.len or sh_total > cubin.len - hdr.e_shoff) return error.InvalidCubin;

    var found: ?[:0]const u8 = null;
    for (0..hdr.e_shnum) |si| {
        const sh_off: usize = @intCast(hdr.e_shoff + si * hdr.e_shentsize);
        const sh = std.mem.bytesToValue(elf.Elf64_Shdr, cubin[sh_off..][0..@sizeOf(elf.Elf64_Shdr)]);
        if (sh.sh_type != elf.SHT_SYMTAB) continue;
        if (sh.sh_entsize != @sizeOf(elf.Elf64_Sym)) return error.InvalidCubin;
        if (sh.sh_link >= hdr.e_shnum) return error.InvalidCubin;
        if (sh.sh_offset > cubin.len or sh.sh_size > cubin.len - sh.sh_offset) return error.InvalidCubin;

        const str_sh_off: usize = @intCast(hdr.e_shoff + sh.sh_link * hdr.e_shentsize);
        const str_sh = std.mem.bytesToValue(elf.Elf64_Shdr, cubin[str_sh_off..][0..@sizeOf(elf.Elf64_Shdr)]);
        if (str_sh.sh_offset > cubin.len or str_sh.sh_size > cubin.len - str_sh.sh_offset) return error.InvalidCubin;
        const strtab = cubin[@intCast(str_sh.sh_offset)..][0..@intCast(str_sh.sh_size)];

        const n_syms: usize = @intCast(sh.sh_size / @sizeOf(elf.Elf64_Sym));
        for (0..n_syms) |i| {
            const sym_off: usize = @intCast(sh.sh_offset + i * @sizeOf(elf.Elf64_Sym));
            const sym = std.mem.bytesToValue(elf.Elf64_Sym, cubin[sym_off..][0..@sizeOf(elf.Elf64_Sym)]);
            if (sym.st_type() != elf.STT_FUNC) continue;
            if (sym.st_name == 0 or sym.st_name >= strtab.len) continue;
            const tail = strtab[sym.st_name..];
            const nul = std.mem.indexOfScalar(u8, tail, 0) orelse continue;
            const name_z: [:0]const u8 = tail[0..nul :0];
            var pos: usize = 0;
            var ok = true;
            for (parts) |part| {
                const idx = std.mem.indexOfPos(u8, name_z, pos, part) orelse {
                    ok = false;
                    break;
                };
                pos = idx + part.len;
            }
            if (ok) {
                if (found != null) return error.AmbiguousSymbol;
                found = name_z;
            }
        }
    }
    return found orelse error.SymbolNotFound;
}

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
