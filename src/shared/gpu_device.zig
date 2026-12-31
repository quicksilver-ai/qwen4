// SPDX-License-Identifier: Apache-2.0
//! The only file in `src/` that opens a GPU device (#107). On macOS, `tests/support/no_gpu_device.c`
//! stops every host test that opens a Metal device in another way.
//!
//! `zig build test` sets `QWEN4_HOST_TEST` for its runs, so host tests can run beside GPU work. Only
//! there does the engine work without a GPU: `load_bytes` plans without a device profile, and `open`
//! gives a handle without an executor. Everywhere else a Metal pack needs a GPU with neural
//! accelerators and a new enough macOS. `load_bytes` and `open` refuse any other machine and say why.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const route = @import("../route.zig");
const pack_fs = @import("pack_fs.zig");
pub const Refusal = @import("metal_weights.zig").Refusal;

const Allocator = std.mem.Allocator;

pub const needs_gpu = "qwen4 needs an M5 GPU (Metal 4 neural accelerators)";
/// The minimum macOS of the package (`macos_min` in `scripts/package-qwen4.sh`).
pub const min_macos = "27.2";
pub const needs_macos = "qwen4 needs macOS " ++ min_macos ++ " or later";

pub const MachineError = error{ MetalNaxUnavailable, UnsupportedMacos };
pub const ProbeError = error{NoGpuDevice};

pub const HostTestMachine = struct { gpu: qs.DeviceInfo, macos: []const u8 };

/// The machine that a host test pretends to have, to test how it is judged. Its GPU cannot be opened.
pub var host_test_machine: ?HostTestMachine = null;

/// Always false outside test builds, so the variable cannot turn off the GPU of a served engine.
fn isHostTest() bool {
    if (comptime !builtin.is_test) return false;
    return std.c.getenv("QWEN4_HOST_TEST") != null;
}

/// True only in a host test that pretends no GPU: a handle without an executor is allowed.
pub fn isHostTestWithoutGpu() bool {
    return isHostTest() and host_test_machine == null;
}

/// Maps a `quicksilver.DeviceInfo` backend tag to `route.BackendKind`.
pub fn backendKindFromDevice(info: *const qs.DeviceInfo) route.BackendKind {
    return switch (info.backend) {
        .metal => .metal,
        .cuda => .cuda,
        .rdna4_hsa, .hip => .rdna,
    };
}

/// Testable core of `probeBackendKind`: invokes `open_fn` to open the active GPU device and
/// fails closed with `error.NoGpuDevice` carrying `last_err_fn()` when no GPU opens (never
/// falling through to `.cpu` in production).
pub fn probeBackendKindFromOpener(
    open_fn: fn () qs.Error!qs.DeviceInfo,
    last_err_fn: fn () []const u8,
    refusal_out: ?*Refusal,
) error{NoGpuDevice}!route.BackendKind {
    const info = open_fn() catch |err| {
        const detail = last_err_fn();
        if (detail.len > 0) {
            Refusal.setOpt(refusal_out, "qwen4: GPU device unavailable: {s}", .{detail});
        } else {
            Refusal.setOpt(refusal_out, "qwen4: GPU device unavailable: {s}", .{@errorName(err)});
        }
        return error.NoGpuDevice;
    };
    return backendKindFromDevice(&info);
}

fn openDefaultDeviceInfo() qs.Error!qs.DeviceInfo {
    var dev = try qs.Device.initDefault();
    defer dev.deinit();
    return dev.info;
}

pub const KfdRdnaInfo = struct {
    gfx_target_version: u32,
    vram_bytes: u64,
};

fn parsePropU64(text: []const u8, key: []const u8) ?u64 {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, key)) {
            const rest = trimmed[key.len..];
            if (rest.len > 0 and (rest[0] == ' ' or rest[0] == '\t')) {
                const val = std.mem.trim(u8, rest, " \t");
                return std.fmt.parseInt(u64, val, 10) catch null;
            }
        }
    }
    return null;
}

/// Non-invasive Linux KFD sysfs probe (`0` HSA calls) so `cLoadBytes` / `probeHostChip` never
/// trigger an extra `hsa_init` + `hsa_shut_down` cycle before `open` (which breaks `rocprofv3`).
pub fn probeKfdRdnaDevice() ?KfdRdnaInfo {
    if (comptime builtin.os.tag != .linux) return null;
    if (isHostTest()) return null;

    var want_gpu_idx: usize = 0;
    if (std.c.getenv("ROCR_VISIBLE_DEVICES")) |raw| {
        const s = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
        if (s.len > 0) {
            const first = std.mem.sliceTo(s, ',');
            want_gpu_idx = std.fmt.parseInt(usize, first, 10) catch 0;
        }
    }

    var gpu_idx: usize = 0;
    var pbuf: [128]u8 = undefined;
    var fbuf: [4096]u8 = undefined;
    var mbuf: [1024]u8 = undefined;
    for (0..32) |node| {
        const prop_path = std.fmt.bufPrint(&pbuf, "/sys/class/kfd/kfd/topology/nodes/{d}/properties", .{node}) catch continue;
        const prop = pack_fs.readSysfsSmall(prop_path, &fbuf) orelse continue;
        const simds = parsePropU64(prop, "simd_count") orelse 0;
        const gfx_ver = parsePropU64(prop, "gfx_target_version") orelse 0;
        if (simds == 0 or gfx_ver == 0) continue;
        if (gpu_idx == want_gpu_idx) {
            var vram: u64 = 0;
            for (0..8) |bank| {
                const mpath = std.fmt.bufPrint(&pbuf, "/sys/class/kfd/kfd/topology/nodes/{d}/mem_banks/{d}/properties", .{ node, bank }) catch continue;
                const mprop = pack_fs.readSysfsSmall(mpath, &mbuf) orelse break;
                const htype = parsePropU64(mprop, "heap_type") orelse 0;
                const sz = parsePropU64(mprop, "size_in_bytes") orelse 0;
                if ((htype == 1 or htype == 2) and sz > vram) vram = sz;
            }
            return .{
                .gfx_target_version = @intCast(gfx_ver),
                .vram_bytes = vram,
            };
        }
        gpu_idx += 1;
    }
    return null;
}

/// Single owner of the active hardware `BackendKind` read by `load_bytes` and `open`.
///
/// Precedence:
/// 1. In host tests (`QWEN4_HOST_TEST` in test builds):
///    - If `host_test_machine` is set, maps `host_test_machine.gpu`.
///    - Otherwise returns `.cpu` without touching any hardware driver.
/// 2. In production (including builds that include both CUDA and AMD runtimes):
///    - On Linux with a supported KFD RDNA GPU (when `QUICKSILVER_ENDPOINT` does not request CUDA),
///      resolves `.rdna` via KFD sysfs without an extra `hsa_init`/`hsa_shut_down` cycle.
///    - Otherwise opens `qs.Device.initDefault()` (honoring `quickdevice` / `QUICKSILVER_ENDPOINT`) so
///      the device that is opened decides, never a compile-time flag or operating system tag.
///    - If no GPU device opens, fails closed with `error.NoGpuDevice` carrying
///      `qs.backend.lastDefaultError()` (never silently falls back to `.cpu`).
pub fn probeBackendKind(refusal_out: ?*Refusal) error{NoGpuDevice}!route.BackendKind {
    if (isHostTest()) {
        if (host_test_machine) |*m| return backendKindFromDevice(&m.gpu);
        return .cpu;
    }
    if (comptime builtin.os.tag == .linux) {
        const ep = if (std.c.getenv("QUICKSILVER_ENDPOINT")) |raw| std.mem.sliceTo(raw, 0) else "";
        if (!std.mem.eql(u8, ep, "cuda")) {
            if (probeKfdRdnaDevice()) |kfd| {
                if (kfd.gfx_target_version == 110501 or kfd.gfx_target_version == 120001) {
                    return .rdna;
                }
            }
        }
    }
    return probeBackendKindFromOpener(openDefaultDeviceInfo, qs.backend.lastDefaultError, refusal_out);
}

fn macosVersion(buf: []u8) []const u8 {
    if (comptime builtin.os.tag == .macos) {
        var len: usize = buf.len;
        if (std.c.sysctlbyname("kern.osproductversion", buf.ptr, &len, null, 0) == 0) return std.mem.sliceTo(buf[0..len], 0);
    }
    return "(unknown version)";
}

/// Compares major and minor. A version that cannot be read is not new enough.
fn isNewEnough(version: []const u8) bool {
    var have = std.mem.splitScalar(u8, version, '.');
    var need = std.mem.splitScalar(u8, min_macos, '.');
    while (need.next()) |n| {
        const want = std.fmt.parseInt(u32, n, 10) catch unreachable;
        const got = std.fmt.parseInt(u32, have.next() orelse "0", 10) catch return false;
        if (got != want) return got > want;
    }
    return true;
}

/// Every kernel of the Metal routes needs the neural accelerators of the GPU, and the package is
/// built for `min_macos`. A GPU that no macOS update helps is refused for the GPU.
fn requireMachine(info: *const qs.DeviceInfo, macos: []const u8, refusal_out: ?*Refusal) MachineError!void {
    const name = if (info.name().len > 0) info.name() else "another GPU";
    if (info.backend == .metal) {
        // quicksilver reports no accelerators on a macOS before 26.2, also on an M5.
        var on_new_macos = info.observation;
        on_new_macos.os_at_least_macos_26_2 = 1;
        if ((info.supportsNax() or qs.capability.naxEligible(on_new_macos)) and !isNewEnough(macos)) {
            Refusal.setOpt(refusal_out, needs_macos ++ "; this Mac has macOS {s} (GPU {s})", .{ macos, name });
            return error.UnsupportedMacos;
        }
        if (info.supportsNax()) return;
    }
    Refusal.setOpt(refusal_out, needs_gpu ++ "; this machine has {s}", .{name});
    return error.MetalNaxUnavailable;
}

pub fn openMetalContext(allocator: Allocator, refusal_out: ?*Refusal) (qs.Error || MachineError || error{HostTestWithoutGpu})!qs.Context {
    if (isHostTest()) {
        if (host_test_machine) |*m| try requireMachine(&m.gpu, m.macos, refusal_out);
        return error.HostTestWithoutGpu;
    }
    var ctx = try qs.Context.init(allocator);
    errdefer ctx.deinit();
    var buf: [64]u8 = undefined;
    try requireMachine(&ctx.dev.info, macosVersion(&buf), refusal_out);
    return ctx;
}

pub fn openRdnaContext(allocator: Allocator) error{RdnaHsaUnavailable}!qs.Context {
    return openRdnaContextDetailed(allocator, null);
}

pub fn openRdnaContextDetailed(allocator: Allocator, err_out: ?*Refusal) error{RdnaHsaUnavailable}!qs.Context {
    if (isHostTest()) return error.RdnaHsaUnavailable;
    return qs.Context.initBackend(allocator, .rdna4_hsa) catch |err| {
        const backend_err = if (qs.backend.getVTable(.rdna4_hsa)) |vt| vt.lastError() else |_| "";
        if (backend_err.len > 0) {
            Refusal.setOpt(err_out, "{s} ({s})", .{ backend_err, @errorName(err) });
        } else {
            const fallback_err = qs.lastError();
            if (fallback_err.len > 0) {
                Refusal.setOpt(err_out, "{s} ({s})", .{ fallback_err, @errorName(err) });
            } else {
                Refusal.setOpt(err_out, "{s}", .{@errorName(err)});
            }
        }
        return error.RdnaHsaUnavailable;
    };
}

/// The default device of a Metal route, for its profile only. Null if there is none.
pub fn openDefaultDevice(refusal_out: ?*Refusal) MachineError!?qs.Device {
    if (isHostTest()) {
        if (host_test_machine) |*m| try requireMachine(&m.gpu, m.macos, refusal_out);
        return null;
    }
    var dev = qs.Device.initDefault() catch return null;
    errdefer dev.deinit();
    var buf: [64]u8 = undefined;
    try requireMachine(&dev.info, macosVersion(&buf), refusal_out);
    return dev;
}

/// The most memory that the device lets this process allocate; 0 if it is not known. A server
/// without a configured budget uses the same limit.
pub fn memoryLimitBytes(dev: qs.Device) u64 {
    const ledger = dev.ledger() catch return 0;
    return ledger.effectiveAllocLimitBytes();
}

test "gpu_device: parsePropU64 parses KFD sysfs topology properties" {
    const sample =
        \\cpu_cores_count 0
        \\simd_count 80
        \\gfx_target_version 110501
        \\gfx_target_version_extra 999
        \\size_in_bytes 129922760704
        \\heap_type 1
        \\
    ;
    try std.testing.expectEqual(@as(?u64, 80), parsePropU64(sample, "simd_count"));
    try std.testing.expectEqual(@as(?u64, 110501), parsePropU64(sample, "gfx_target_version"));
    try std.testing.expectEqual(@as(?u64, 129922760704), parsePropU64(sample, "size_in_bytes"));
    try std.testing.expectEqual(@as(?u64, 1), parsePropU64(sample, "heap_type"));
    try std.testing.expectEqual(@as(?u64, null), parsePropU64(sample, "missing_key"));
    try std.testing.expectEqual(@as(?u64, null), parsePropU64(sample, "gfx_target"));
}
