// SPDX-License-Identifier: Apache-2.0
//! Single-owner ELF64 little-endian reader shared by CUDA `.cubin` (`basalt_cubin.zig`) and
//! AMDGPU `.hsaco` (`rdna_hsaco_abi.zig`) inspection in `quicksilver-ai/qwen4`.
//!
//! Validates ELF64 header, section header table bounds, linked string tables, and symbol
//! entries strictly fail-closed with zero heap allocations.

const std = @import("std");
const elf = std.elf;

pub const Error = error{
    InvalidElf64,
};

pub fn checkedSlice(buf: []const u8, off: u64, len: u64) Error![]const u8 {
    if (off > buf.len or len > buf.len - off) return error.InvalidElf64;
    const s: usize = @intCast(off);
    const n: usize = @intCast(len);
    return buf[s .. s + n];
}

pub fn readU16Le(buf: []const u8, off: usize) Error!u16 {
    if (off > buf.len or 2 > buf.len - off) return error.InvalidElf64;
    return std.mem.readInt(u16, buf[off..][0..2], .little);
}

pub fn readU32Le(buf: []const u8, off: usize) Error!u32 {
    if (off > buf.len or 4 > buf.len - off) return error.InvalidElf64;
    return std.mem.readInt(u32, buf[off..][0..4], .little);
}

pub fn readStructLe(comptime T: type, buf: []const u8, off: usize) Error!T {
    const sz = @sizeOf(T);
    if (off > buf.len or sz > buf.len - off) return error.InvalidElf64;
    var out: T = undefined;
    @memcpy(std.mem.asBytes(&out), buf[off .. off + sz]);
    return out;
}

pub fn readCStringZ(strtab: []const u8, off: usize) Error![:0]const u8 {
    if (off >= strtab.len) return error.InvalidElf64;
    const nul = std.mem.indexOfScalarPos(u8, strtab, off, 0) orelse return error.InvalidElf64;
    return strtab[off..nul :0];
}

pub const SymTab = struct {
    syms: []const u8,
    strtab: []const u8,
    count: usize,

    pub fn at(self: SymTab, idx: usize) Error!elf.Elf64_Sym {
        if (idx >= self.count) return error.InvalidElf64;
        return readStructLe(elf.Elf64_Sym, self.syms, idx * @sizeOf(elf.Elf64_Sym));
    }

    pub fn nameZ(self: SymTab, sym: elf.Elf64_Sym) Error![:0]const u8 {
        return readCStringZ(self.strtab, sym.st_name);
    }
};

pub const Elf64 = struct {
    bytes: []const u8,
    ehdr: elf.Elf64_Ehdr,

    pub fn parse(bytes: []const u8) Error!Elf64 {
        if (bytes.len < @sizeOf(elf.Elf64_Ehdr)) return error.InvalidElf64;
        const ehdr = try readStructLe(elf.Elf64_Ehdr, bytes, 0);
        if (!std.mem.eql(u8, ehdr.e_ident[0..4], elf.MAGIC)) return error.InvalidElf64;
        if (ehdr.e_ident[elf.EI_CLASS] != elf.ELFCLASS64) return error.InvalidElf64;
        if (ehdr.e_ident[elf.EI_DATA] != elf.ELFDATA2LSB) return error.InvalidElf64;
        if (ehdr.e_shnum == 0 or ehdr.e_shentsize != @sizeOf(elf.Elf64_Shdr)) return error.InvalidElf64;
        const sh_table_bytes = std.math.mul(u64, ehdr.e_shnum, @sizeOf(elf.Elf64_Shdr)) catch return error.InvalidElf64;
        _ = try checkedSlice(bytes, ehdr.e_shoff, sh_table_bytes);
        return .{ .bytes = bytes, .ehdr = ehdr };
    }

    pub fn sectionCount(self: Elf64) usize {
        return self.ehdr.e_shnum;
    }

    pub fn sectionAt(self: Elf64, idx: usize) Error!elf.Elf64_Shdr {
        if (idx >= self.ehdr.e_shnum) return error.InvalidElf64;
        const off: usize = @intCast(self.ehdr.e_shoff + @as(u64, idx) * @sizeOf(elf.Elf64_Shdr));
        return readStructLe(elf.Elf64_Shdr, self.bytes, off);
    }

    pub fn sectionData(self: Elf64, sh: elf.Elf64_Shdr) Error![]const u8 {
        return checkedSlice(self.bytes, sh.sh_offset, sh.sh_size);
    }

    pub fn symTabForSection(self: Elf64, sh: elf.Elf64_Shdr) Error!SymTab {
        if (sh.sh_entsize != @sizeOf(elf.Elf64_Sym)) return error.InvalidElf64;
        const str_sh = try self.sectionAt(sh.sh_link);
        const strtab = try self.sectionData(str_sh);
        const syms = try self.sectionData(sh);
        return .{
            .syms = syms,
            .strtab = strtab,
            .count = syms.len / @sizeOf(elf.Elf64_Sym),
        };
    }

    /// Walks every `STT_FUNC` symbol across all sections matching `sh_type` (e.g. `SHT_SYMTAB`).
    pub fn forEachFuncSymbol(
        self: Elf64,
        sh_type: u32,
        ctx: anytype,
        comptime cb: fn (@TypeOf(ctx), [:0]const u8, elf.Elf64_Sym) anyerror!void,
    ) anyerror!void {
        for (0..self.sectionCount()) |si| {
            const sh = try self.sectionAt(si);
            if (sh.sh_type != sh_type) continue;
            const tab = try self.symTabForSection(sh);
            for (0..tab.count) |i| {
                const sym = try tab.at(i);
                if (sym.st_type() != elf.STT_FUNC) continue;
                if (sym.st_name == 0 or sym.st_name >= tab.strtab.len) continue;
                const name_z = tab.nameZ(sym) catch continue;
                try cb(ctx, name_z, sym);
            }
        }
    }
};
