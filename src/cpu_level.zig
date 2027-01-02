// SPDX-License-Identifier: Apache-2.0
//! What a library built for x86-64-v3 needs from the processor and the operating system.

const std = @import("std");

/// The registers that name the features. A register that the processor does not have is 0.
pub const Processor = struct {
    leaf1_ecx: u32,
    leaf7_ebx: u32,
    extended1_ecx: u32,
    /// The register state that the operating system saves.
    xcr0: u32,
};

/// `Verdict` and `Str` of the engine interface for `cpu_gate.zig`, which cannot use the packages of the library: those
/// are built for x86-64-v3. `root.zig` compares the sizes.
pub const GateVerdict = extern struct { code: u8, rest: [4103]u8 };
pub const GateStr = extern struct { ptr: ?[*]const u8, len: usize };

const Need = struct {
    name: []const u8,
    register: std.meta.FieldEnum(Processor),
    mask: u32,
};

pub const OSXSAVE: u32 = 1 << 27;

/// x86-64-v3 and the levels below it. An older processor runs LZCNT as BSR and TZCNT as BSF, which give other
/// numbers and no error.
const needs = [_]Need{
    .{ .name = "SSE3", .register = .leaf1_ecx, .mask = 1 << 0 },
    .{ .name = "SSSE3", .register = .leaf1_ecx, .mask = 1 << 9 },
    .{ .name = "FMA", .register = .leaf1_ecx, .mask = 1 << 12 },
    .{ .name = "CMPXCHG16B", .register = .leaf1_ecx, .mask = 1 << 13 },
    .{ .name = "SSE4.1", .register = .leaf1_ecx, .mask = 1 << 19 },
    .{ .name = "SSE4.2", .register = .leaf1_ecx, .mask = 1 << 20 },
    .{ .name = "MOVBE", .register = .leaf1_ecx, .mask = 1 << 22 },
    .{ .name = "POPCNT", .register = .leaf1_ecx, .mask = 1 << 23 },
    .{ .name = "OSXSAVE", .register = .leaf1_ecx, .mask = OSXSAVE },
    .{ .name = "AVX", .register = .leaf1_ecx, .mask = 1 << 28 },
    .{ .name = "F16C", .register = .leaf1_ecx, .mask = 1 << 29 },
    .{ .name = "BMI1", .register = .leaf7_ebx, .mask = 1 << 3 },
    .{ .name = "AVX2", .register = .leaf7_ebx, .mask = 1 << 5 },
    .{ .name = "BMI2", .register = .leaf7_ebx, .mask = 1 << 8 },
    .{ .name = "LAHF", .register = .extended1_ecx, .mask = 1 << 0 },
    .{ .name = "LZCNT", .register = .extended1_ecx, .mask = 1 << 5 },
    .{ .name = "saved AVX registers", .register = .xcr0, .mask = 0b110 },
};

/// The line for the user when this computer cannot run the library, or null.
pub fn refusal(processor: Processor) ?[]const u8 {
    inline for (needs) |need| {
        if (@field(processor, @tagName(need.register)) & need.mask != need.mask) {
            return "qwen4: this ready-built library needs a processor with AVX2 (x86-64-v3); this computer has no " ++
                need.name ++ ". Build qwen4 from source.\n";
        }
    }
    return null;
}

test "cpu_level: every missing feature is refused by its name" {
    var full: Processor = .{ .leaf1_ecx = 0, .leaf7_ebx = 0, .extended1_ecx = 0, .xcr0 = 0 };
    inline for (needs) |need| @field(full, @tagName(need.register)) |= need.mask;
    try std.testing.expectEqual(null, refusal(full));

    inline for (needs) |need| {
        comptime var bit: u32 = 1;
        inline while (bit != 0) : (bit <<= 1) {
            if (need.mask & bit == 0) continue;
            var less = full;
            @field(less, @tagName(need.register)) &= ~bit;
            const line = refusal(less) orelse return error.NotRefused;
            try std.testing.expect(std.mem.indexOf(u8, line, "has no " ++ need.name ++ ". Build") != null);
        }
    }
}

test "cpu_level: the needs are the registers of x86-64-v3" {
    // Intel SDM, CPUID: leaf 1 ECX, leaf 7 EBX, leaf 0x80000001 ECX. XCR0: SSE and AVX state.
    const haswell: Processor = .{ .leaf1_ecx = 0x7ffafbbf, .leaf7_ebx = 0x000027ab, .extended1_ecx = 0x21, .xcr0 = 0b111 };
    try std.testing.expectEqual(null, refusal(haswell));
    const nehalem: Processor = .{ .leaf1_ecx = 0x0098e3bd, .leaf7_ebx = 0, .extended1_ecx = 0x1, .xcr0 = 0 };
    try std.testing.expect(refusal(nehalem) != null);
}
