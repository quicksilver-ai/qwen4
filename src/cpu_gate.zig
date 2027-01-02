// SPDX-License-Identifier: Apache-2.0
//! The exported functions of a library that is built for x86-64-v3. build.zig compiles this file as an object of its
//! own for plain x86-64, so an older processor can run it: it asks the processor first, and only then calls the
//! engine. Nothing here may call other code of the library before the check.

const std = @import("std");
const cpu_level = @import("cpu_level.zig");

extern fn qwen4_v3_engine_plugin_init_v2(out_table: ?*anyopaque, cap: u32, out_written: ?*u32) callconv(.c) c_int;
extern fn qwen4_v3_engine_options_schema_v1(out_buf: ?[*]u8, cap: usize) callconv(.c) usize;
extern fn qwen4_v3_engine_pack_bytes_v1(o: ?*const anyopaque, pack_source: cpu_level.GateStr, bytes: ?*u64) callconv(.c) cpu_level.GateVerdict;
extern fn qwen4_v3_model_vtable_v3(out_table: ?*anyopaque, cap: u32, out_written: ?*u32) callconv(.c) c_int;

export fn qs_engine_plugin_init_v2(out_table: ?*anyopaque, cap: u32, out_written: ?*u32) callconv(.c) c_int {
    if (!processorFits()) {
        if (out_written) |written| written.* = 0;
        return -1;
    }
    return qwen4_v3_engine_plugin_init_v2(out_table, cap, out_written);
}

/// 0 is no valid length of an option list, so qsrv stops here too.
export fn qs_engine_options_schema_v1(out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
    if (!processorFits()) return 0;
    return qwen4_v3_engine_options_schema_v1(out_buf, cap);
}

export fn qs_engine_pack_bytes_v1(o: ?*const anyopaque, pack_source: cpu_level.GateStr, bytes: ?*u64) callconv(.c) cpu_level.GateVerdict {
    const unsupported = 1;
    if (!processorFits()) return .{ .code = unsupported, .rest = @splat(0) };
    return qwen4_v3_engine_pack_bytes_v1(o, pack_source, bytes);
}

export fn qs_model_vtable_v3(out_table: ?*anyopaque, cap: u32, out_written: ?*u32) callconv(.c) c_int {
    if (!processorFits()) {
        if (out_written) |written| written.* = 0;
        return -1;
    }
    return qwen4_v3_model_vtable_v3(out_table, cap, out_written);
}

/// These functions return only a number, so the reason goes to stderr.
fn processorFits() bool {
    const line = cpu_level.refusal(readProcessor()) orelse return true;
    _ = std.os.linux.write(2, line.ptr, line.len);
    return false;
}

fn readProcessor() cpu_level.Processor {
    const leaf1_ecx = cpuid(1).ecx;
    return .{
        .leaf1_ecx = leaf1_ecx,
        .leaf7_ebx = if (cpuid(0).eax >= 7) cpuid(7).ebx else 0,
        .extended1_ecx = if (cpuid(0x8000_0000).eax >= 0x8000_0001) cpuid(0x8000_0001).ecx else 0,
        .xcr0 = if (leaf1_ecx & cpu_level.OSXSAVE != 0) readXcr0() else 0,
    };
}

const Leaf = struct { eax: u32, ebx: u32, ecx: u32 };

fn cpuid(leaf: u32) Leaf {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (@as(u32, 0)),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx };
}

fn readXcr0() u32 {
    var eax: u32 = undefined;
    var edx: u32 = undefined;
    // XGETBV as bytes: the assembler refuses its name for plain x86-64.
    asm volatile (".byte 0x0f, 0x01, 0xd0"
        : [eax] "={eax}" (eax),
          [edx] "={edx}" (edx),
        : [register] "{ecx}" (@as(u32, 0)),
    );
    return eax;
}
