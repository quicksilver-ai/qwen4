// SPDX-License-Identifier: Apache-2.0
//! 100% Composable DAG Anti-Stub-Hook Audit for `quicksilver-ai/qwen4` (`groups/qwen4_model/`).
//!
//! Enforces the same non-negotiable invariant as `davidtai/turbonax`:
//! Every `struct *Core` in `groups/qwen4_model/kernels/*.qkh.hpp` MUST genuinely invoke
//! `Binding::` hooks (zero dummy stub hooks, zero MLX includes). Includes a red-first
//! mutant proving a stub core without `Binding::` fails closed.

const std = @import("std");
const testing = std.testing;

const MODEL_KERNEL_UNITS = [_][]const u8{
    "groups/qwen4_model/kernels/ple_gather.qkh.hpp",
    "groups/qwen4_model/kernels/ple_gate_sig.qkh.hpp",
    "groups/qwen4_model/kernels/ple_tree_conv_add.qkh.hpp",
    "groups/qwen4_model/kernels/dflash2_dyn_conv.qkh.hpp",
    "groups/qwen4_model/kernels/dflash2_target_tap.qkh.hpp",
    "groups/qwen4_model/kernels/moe_route_sort.qkh.hpp",
    "groups/qwen4_model/kernels/moe_router_topk_mlx.qkh.hpp",
    "groups/qwen4_model/kernels/gdn_prep.qkh.hpp",
    "groups/qwen4_model/kernels/qkvi_split.qkh.hpp",
    "groups/qwen4_model/kernels/quant_bf16_to_q4_g64.qkh.hpp",
    "groups/qwen4_model/kernels/q4_g64_moe_decode.qkh.hpp",
    "groups/qwen4_model/kernels/argmax_finite_f32.qkh.hpp",
    "groups/qwen4_model/kernels/spec_commit_gather.qkh.hpp",
};

fn auditCoresInSource(src: []const u8) !usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, "struct ")) |s_idx| {
        const name_start = s_idx + "struct ".len;
        var name_end = name_start;
        while (name_end < src.len and (std.ascii.isAlphanumeric(src[name_end]) or src[name_end] == '_')) {
            name_end += 1;
        }
        const name = src[name_start..name_end];
        pos = name_end;
        if (!std.mem.endsWith(u8, name, "Core")) continue;

        var brace_idx = name_end;
        while (brace_idx < src.len and std.ascii.isWhitespace(src[brace_idx])) brace_idx += 1;
        if (brace_idx >= src.len or src[brace_idx] != '{') continue;

        var depth: usize = 0;
        var cur = brace_idx;
        while (cur < src.len) : (cur += 1) {
            if (src[cur] == '{') {
                depth += 1;
            } else if (src[cur] == '}') {
                depth -= 1;
                if (depth == 0) break;
            }
        }
        if (depth != 0) return error.UnbalancedBraces;
        const body = src[brace_idx .. cur + 1];
        pos = cur + 1;

        if (std.mem.indexOf(u8, body, "Binding::") == null) {
            return error.StubHookCoreDetected;
        }
        count += 1;
    }
    return count;
}

test "qwen4_model: 100% of model kernel cores invoke real Binding:: hooks and have zero MLX references" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var total_cores: usize = 0;
    for (MODEL_KERNEL_UNITS) |rel| {
        const bytes = try cwd.readFileAlloc(io, rel, testing.allocator, .limited(2 * 1024 * 1024));
        defer testing.allocator.free(bytes);
        try testing.expect(std.mem.indexOf(u8, bytes, "mlx/") == null);
        try testing.expect(std.mem.indexOf(u8, bytes, "mlx_array") == null);
        const n = try auditCoresInSource(bytes);
        try testing.expect(n > 0);
        total_cores += n;
    }
    try testing.expectEqual(@as(usize, 19), total_cores); // PleGatherCore, PleGateSigCore, PleTreeConvAddCore, Dflash2DynConvCore, Dflash2DynConvRmsNormCore, Dflash2TargetTapCore, MoeRouteSortCore, GdnConvQkNormCore, GdnDecayBetaCore, GdnStockLinearCore, QkviSplitCore, QuantBf16ToQ4G64Core, Q4G64MoeDecodeS1SwigluCore, Q4G64MoeDecodeS2SumSharedCore, ArgmaxFiniteF32Stage1Core, ArgmaxFiniteF32Stage2Core, RowGather2dCore, KvPathGatherAppendCore, MoeRouterTopkMlxCore
}

test "qwen4_model: red-first mutant catches stub core omitting Binding::" {
    const stub =
        \\namespace qs_cores {
        \\struct FakeModelStubCore {
        \\    template <typename Binding, typename Bindings, typename Params>
        \\    static void run(Bindings b, Params p) { (void)b; (void)p; }
        \\};
        \\}
    ;
    try testing.expectError(error.StubHookCoreDetected, auditCoresInSource(stub));
}

fn checkLicensePackaging(zon_bytes: []const u8, notice_bytes: []const u8, mlx_bytes: []const u8) !void {
    for ([_][]const u8{ "\"LICENSE\"", "\"NOTICE\"", "\"THIRD-PARTY-MLX.txt\"" }) |entry| {
        if (std.mem.indexOf(u8, zon_bytes, entry) == null) return error.MissingZonLicensePath;
    }
    if (std.mem.indexOf(u8, notice_bytes, "Apple Inc.") == null or
        std.mem.indexOf(u8, notice_bytes, "THIRD-PARTY-MLX.txt") == null)
    {
        return error.MissingNoticeMlxAttribution;
    }
    if (std.mem.indexOf(u8, mlx_bytes, "Apple Inc.") == null or
        std.mem.indexOf(u8, mlx_bytes, "Permission is hereby granted, free of charge") == null)
    {
        return error.InvalidThirdPartyMlxLicense;
    }
}

test "qwen4: ships LICENSE, NOTICE, and THIRD-PARTY-MLX.txt in build.zig.zon" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const zon = try cwd.readFileAlloc(io, "build.zig.zon", testing.allocator, .limited(256 * 1024));
    defer testing.allocator.free(zon);
    const notice = try cwd.readFileAlloc(io, "NOTICE", testing.allocator, .limited(256 * 1024));
    defer testing.allocator.free(notice);
    const mlx_txt = try cwd.readFileAlloc(io, "THIRD-PARTY-MLX.txt", testing.allocator, .limited(256 * 1024));
    defer testing.allocator.free(mlx_txt);
    const lic = try cwd.readFileAlloc(io, "LICENSE", testing.allocator, .limited(256 * 1024));
    defer testing.allocator.free(lic);
    try testing.expect(lic.len > 0);

    try checkLicensePackaging(zon, notice, mlx_txt);

    // Red-first mutant: dropping THIRD-PARTY-MLX.txt from build.zig.zon fails closed.
    try testing.expectError(error.MissingZonLicensePath, checkLicensePackaging(
        ".{ .paths = .{ \"LICENSE\", \"NOTICE\" } }",
        notice,
        mlx_txt,
    ));
}

const ForbiddenDispatchPattern = struct {
    needle: []const u8,
    err: anyerror,
};

const FORBIDDEN_PROD_DISPATCH_PATTERNS = [_]ForbiddenDispatchPattern{
    .{ .needle = "dispatch_ticket_kernels", .err = error.HandMadeDispatchTicketDetected },
    .{ .needle = "mintMlxCompatTicket", .err = error.ExemptionTicketMintDetected },
    .{ .needle = "mintReplayTicket", .err = error.ExemptionTicketMintDetected },
    .{ .needle = "mintTestTicket", .err = error.ExemptionTicketMintDetected },
    .{ .needle = ".encSetKernel(", .err = error.RawVtableDispatchDetected },
    .{ .needle = ".encLaunchBlocks(", .err = error.RawVtableDispatchDetected },
    .{ .needle = ".encLaunchThreads(", .err = error.RawVtableDispatchDetected },
    .{ .needle = ".setBytes(", .err = error.RawSetBytesDetected },
};

fn stripZigLineComments(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trimStart(u8, line, " \t\r");
        if (!std.mem.startsWith(u8, trimmed, "//")) {
            try out.appendSlice(allocator, line);
        }
        try out.append(allocator, '\n');
    }
    return out.toOwnedSlice(allocator);
}

fn auditProdDispatchSource(allocator: std.mem.Allocator, src: []const u8) !void {
    const code = try stripZigLineComments(allocator, src);
    defer allocator.free(code);
    for (FORBIDDEN_PROD_DISPATCH_PATTERNS) |pat| {
        if (std.mem.indexOf(u8, code, pat.needle) != null) {
            return pat.err;
        }
    }
}

test "qwen4 #90: production src/ and groups/ contain zero hand-made tickets, raw vtable launches, or setBytes" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var scanned: usize = 0;

    for ([_][]const u8{ "src", "groups" }) |root_dir_name| {
        var dir = try cwd.openDir(io, root_dir_name, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(testing.allocator);
        defer walker.deinit();
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
            const rel = try std.fs.path.join(testing.allocator, &.{ root_dir_name, entry.path });
            defer testing.allocator.free(rel);
            const bytes = try cwd.readFileAlloc(io, rel, testing.allocator, .limited(4 * 1024 * 1024));
            defer testing.allocator.free(bytes);
            auditProdDispatchSource(testing.allocator, bytes) catch |err| {
                std.debug.print("[qwen4-audit] FAIL in {s}: {s}\n", .{ rel, @errorName(err) });
                return err;
            };
            scanned += 1;
        }
    }
    try testing.expect(scanned >= 20);
}

test "qwen4 #90: red-first mutants catch hand-made tickets, exemption mints, raw vtable launches, and setBytes" {
    try testing.expectError(
        error.HandMadeDispatchTicketDetected,
        auditProdDispatchSource(testing.allocator, "const t: op_contract.DispatchTicket = .{ .dispatch_ticket_kernels = &ids };"),
    );
    try testing.expectError(
        error.ExemptionTicketMintDetected,
        auditProdDispatchSource(testing.allocator, "const t = op_contract.mintTestTicket();"),
    );
    try testing.expectError(
        error.ExemptionTicketMintDetected,
        auditProdDispatchSource(testing.allocator, "const t = op_contract.mintMlxCompatTicket();"),
    );
    try testing.expectError(
        error.RawVtableDispatchDetected,
        auditProdDispatchSource(testing.allocator, "enc.vt.encSetKernel(raw, p.raw);"),
    );
    try testing.expectError(
        error.RawVtableDispatchDetected,
        auditProdDispatchSource(testing.allocator, "enc.vt.encLaunchBlocks(raw, g, t);"),
    );
    try testing.expectError(
        error.RawSetBytesDetected,
        auditProdDispatchSource(testing.allocator, "try self.enc.setBytes(@ptrCast(ptr), @sizeOf(T), slot);"),
    );
}
