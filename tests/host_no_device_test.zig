// SPDX-License-Identifier: Apache-2.0
//! In a host test the engine finds no GPU device (#107). `tests/support/no_gpu_device.c` stops every
//! host test that opens one without `src/shared/gpu_device.zig`.

const std = @import("std");
const testing = std.testing;
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");

const a = testing.allocator;
const gpu_device = qwen4.gpu_device;

/// A Mac as quicksilver would report it.
pub fn machine(arch: []const u8, name: []const u8, macos: []const u8) gpu_device.HostTestMachine {
    var version = std.mem.splitScalar(u8, macos, '.');
    const major = std.fmt.parseInt(u32, version.first(), 10) catch unreachable;
    const minor = std.fmt.parseInt(u32, version.next().?, 10) catch unreachable;
    var obs: qs.capability.QdObservation = .{};
    obs.setArchName(arch);
    obs.setName(name);
    obs.os_at_least_macos_26_2 = @intFromBool(major > 26 or (major == 26 and minor >= 2));
    return .{ .gpu = .fromMetalObservation(obs), .macos = macos };
}

test "the engine refuses every device in a host test" {
    try testing.expectError(error.HostTestWithoutGpu, gpu_device.openMetalContext(a, null));
    try testing.expectError(error.RdnaHsaUnavailable, gpu_device.openRdnaContext(a));
    try testing.expect(try gpu_device.openDefaultDevice(null) == null);
}

test "a GPU without neural accelerators and a macOS that is too old are refused, each with its own text" {
    const gpu_text = "qwen4 needs an M5 GPU (Metal 4 neural accelerators); this machine has Apple M3 Max";
    defer gpu_device.host_test_machine = null;
    for ([_]struct { arch: []const u8, name: []const u8, macos: []const u8, err: anyerror, why: []const u8 }{
        .{ .arch = "applegpu_g15s", .name = "Apple M3 Max", .macos = "27.2", .err = error.MetalNaxUnavailable, .why = gpu_text },
        // A macOS update does not help this Mac, so the text does not ask for one.
        .{ .arch = "applegpu_g15s", .name = "Apple M3 Max", .macos = "26.1", .err = error.MetalNaxUnavailable, .why = gpu_text },
        // quicksilver reports no accelerators before macOS 26.2, and reports them from there on.
        .{ .arch = "applegpu_g17s", .name = "Apple M5 Max", .macos = "26.1", .err = error.UnsupportedMacos, .why = "qwen4 needs macOS 27.2 or later; this Mac has macOS 26.1 (GPU Apple M5 Max)" },
        .{ .arch = "applegpu_g17s", .name = "Apple M5 Max", .macos = "27.1.1", .err = error.UnsupportedMacos, .why = "qwen4 needs macOS 27.2 or later; this Mac has macOS 27.1.1 (GPU Apple M5 Max)" },
        .{ .arch = "applegpu_g17s", .name = "Apple M5 Max", .macos = "27.2", .err = error.HostTestWithoutGpu, .why = "" },
        .{ .arch = "applegpu_g17s", .name = "Apple M5 Max", .macos = "27.10.1", .err = error.HostTestWithoutGpu, .why = "" },
        .{ .arch = "applegpu_g17s", .name = "Apple M5 Max", .macos = "28.0", .err = error.HostTestWithoutGpu, .why = "" },
    }) |tc| {
        gpu_device.host_test_machine = machine(tc.arch, tc.name, tc.macos);
        var refusal: qwen4.metal_weights.Refusal = .{};
        try testing.expectError(tc.err, gpu_device.openMetalContext(a, &refusal));
        try testing.expectEqualStrings(tc.why, refusal.slice());
    }

    // An AMD GPU has no route for a Metal pack.
    gpu_device.host_test_machine = .{ .gpu = .{ .backend = .rdna4_hsa }, .macos = "27.2" };
    try testing.expectError(error.MetalNaxUnavailable, gpu_device.openMetalContext(a, null));
}

test "probeBackendKind and backendKindFromDevice cover every backend and host-test branch" {
    const route = qwen4.route;
    defer gpu_device.host_test_machine = null;

    // Host test without a pretended machine returns .cpu without touching hardware.
    gpu_device.host_test_machine = null;
    try testing.expectEqual(route.BackendKind.cpu, try gpu_device.probeBackendKind(null));

    // Direct DeviceInfo mapping for every supported quicksilver backend kind.
    try testing.expectEqual(route.BackendKind.metal, gpu_device.backendKindFromDevice(&.{ .backend = .metal }));
    try testing.expectEqual(route.BackendKind.cuda, gpu_device.backendKindFromDevice(&.{ .backend = .cuda }));
    try testing.expectEqual(route.BackendKind.rdna, gpu_device.backendKindFromDevice(&.{ .backend = .rdna4_hsa }));
    try testing.expectEqual(route.BackendKind.rdna, gpu_device.backendKindFromDevice(&.{ .backend = .hip }));

    // Host test with host_test_machine set follows the device backend (not OS or build flags).
    gpu_device.host_test_machine = machine("applegpu_g17s", "Apple M5 Max", "27.2");
    try testing.expectEqual(route.BackendKind.metal, try gpu_device.probeBackendKind(null));
    gpu_device.host_test_machine = .{ .gpu = .{ .backend = .cuda }, .macos = "27.2" };
    try testing.expectEqual(route.BackendKind.cuda, try gpu_device.probeBackendKind(null));
    gpu_device.host_test_machine = .{ .gpu = .{ .backend = .rdna4_hsa }, .macos = "27.2" };
    try testing.expectEqual(route.BackendKind.rdna, try gpu_device.probeBackendKind(null));
    gpu_device.host_test_machine = .{ .gpu = .{ .backend = .hip }, .macos = "27.2" };
    try testing.expectEqual(route.BackendKind.rdna, try gpu_device.probeBackendKind(null));

    // Production path (probeBackendKindFromOpener): a failed device open NEVER becomes .cpu;
    // it fails closed with error.NoGpuDevice carrying the backend's lastDefaultError() string.
    const FailingOpener = struct {
        fn open() qs.Error!qs.DeviceInfo {
            return error.BackendUnavailable;
        }
        fn lastErr() []const u8 {
            return "cuda driver init failed: CUDA_ERROR_NO_DEVICE";
        }
    };
    var refusal: qwen4.metal_weights.Refusal = .{};
    try testing.expectError(
        error.NoGpuDevice,
        gpu_device.probeBackendKindFromOpener(FailingOpener.open, FailingOpener.lastErr, &refusal),
    );
    try testing.expect(std.mem.indexOf(u8, refusal.slice(), "CUDA_ERROR_NO_DEVICE") != null);

    // Production path with a live CUDA opener returns .cuda directly.
    const CudaOpener = struct {
        fn open() qs.Error!qs.DeviceInfo {
            return .{ .backend = .cuda };
        }
        fn lastErr() []const u8 {
            return "";
        }
    };
    try testing.expectEqual(
        route.BackendKind.cuda,
        try gpu_device.probeBackendKindFromOpener(CudaOpener.open, CudaOpener.lastErr, null),
    );
}

test "probeBackendKind propagates backend deviceInitDefault lastError reason (#537)" {
    const qd = qs.backend.quickdevice;
    var host: qd.HostProbe = .{};
    defer host.deinit(a);
    const eps = try a.alloc([]const u8, 1);
    eps[0] = try a.dupe(u8, "rdna4");
    const gpus = try a.alloc(qd.probe.ProbedGpu, 1);
    gpus[0] = .{
        .id = try a.dupe(u8, "amd-rdna4-synthetic"),
        .profile = .{},
        .endpoints = eps,
    };
    host.gpus = gpus;

    qs.backend.resetDefaultResolutionCacheForTest();
    defer qs.backend.resetDefaultResolutionCacheForTest();

    _ = try qs.backend.resolveDefaultCachedWithProbeForTest(&host, null, &.{"rdna4"});

    // Fails in rdna4_hsa.decodeAndValidateRdnaConfig before touching /dev/kfd or dlopen,
    // recording the real thread-local backend reason while backend.lastDefaultError() stays empty.
    const RealRdnaInitFail = struct {
        fn open() qs.Error!qs.DeviceInfo {
            const vt = try qs.backend.defaultVTableChecked();
            var info: qs.DeviceInfo = .{};
            _ = try vt.deviceInitDefault(.{ .flags = 0 }, &info);
            return info;
        }
    };

    var refusal: qwen4.metal_weights.Refusal = .{};
    try testing.expectError(
        error.NoGpuDevice,
        gpu_device.probeBackendKindWithProductionError(RealRdnaInitFail.open, &refusal),
    );
    try testing.expect(std.mem.indexOf(u8, refusal.slice(), "qwen4: GPU device unavailable: ") != null);
    try testing.expect(std.mem.indexOf(u8, refusal.slice(), "quickrdna4 requires host BackendConfig transport flags") != null);
}

test "the minimum macOS of the engine is the one of the package" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const script = try std.Io.Dir.cwd().readFileAlloc(io, "scripts/package-qwen4.sh", a, .limited(1 << 20));
    defer a.free(script);
    try testing.expect(std.mem.indexOf(u8, script, "macos_min=\"" ++ gpu_device.min_macos ++ "\"") != null);
}
