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
    "groups/qwen4_model/kernels/dense_sdpa_tree.qkh.hpp",
    "groups/qwen4_model/kernels/q6_g64_to_q2_g64.qkh.hpp",
    "groups/qwen4_model/kernels/q2_top32_rerank_q6_g64.qkh.hpp",
    "groups/qwen4_model/kernels/mtp_oq4e_prep_qk.qkh.hpp",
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
    try testing.expectEqual(@as(usize, 24), total_cores); // PleGatherCore, PleGateSigCore, PleTreeConvAddCore, Dflash2DynConvCore, Dflash2DynConvRmsNormCore, Dflash2TargetTapCore, MoeRouteSortCore, GdnConvQkNormCore, GdnDecayBetaCore, GdnStockLinearCore, QkviSplitCore, QuantBf16ToQ4G64Core, Q4G64MoeDecodeS1SwigluCore, Q4G64MoeDecodeS2SumSharedCore, ArgmaxFiniteF32Stage1Core, ArgmaxFiniteF32Stage2Core, RowGather2dCore, KvPathGatherAppendCore, MoeRouterTopkMlxCore, DenseSdpaTreeD256Core, Q6G64ToQ2G64Core, CastBf16ToF16Core, Q2Top32RerankQ6G64Core, MtpOq4ePrepQkCore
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

/// Unconditionally forbidden across every production file in `src/` and `groups/`.
const FORBIDDEN_ALWAYS_PATTERNS = [_]ForbiddenDispatchPattern{
    .{ .needle = "dispatch_ticket_kernels", .err = error.HandMadeDispatchTicketDetected },
    .{ .needle = "mintMlxCompatTicket", .err = error.ExemptionTicketMintDetected },
    .{ .needle = "mintReplayTicket", .err = error.ExemptionTicketMintDetected },
    .{ .needle = "mintTestTicket", .err = error.ExemptionTicketMintDetected },
    .{ .needle = ".setBytes(", .err = error.RawSetBytesDetected },
};

/// Bare backend vtable launch/bytes names: catches both direct calls (`enc.vt.encLaunchBlocks(...)`),
/// function-pointer aliases (`const f = enc.vt.encLaunchBlocks`), and `@call(..., enc.vt.encSetKernel, ...)`.
/// Allowlisted ONLY for the host capture `MockVTable` (`src/shared/served_capture.zig`) and the
/// trailing unit-test mock VTables in `src/metal_executor.zig` / `src/routes/gpu_step.zig`.
const FORBIDDEN_VTABLE_DISPATCH_NAMES = [_]ForbiddenDispatchPattern{
    .{ .needle = "encSetKernel", .err = error.RawVtableDispatchDetected },
    .{ .needle = "encLaunchBlocks", .err = error.RawVtableDispatchDetected },
    .{ .needle = "encLaunchThreads", .err = error.RawVtableDispatchDetected },
    .{ .needle = "encSetBytes", .err = error.RawVtableDispatchDetected },
    .{ .needle = "encReplayBatch", .err = error.RawVtableDispatchDetected },
};

fn isMockVtableFile(rel_path: []const u8) bool {
    return std.mem.eql(u8, rel_path, "src/shared/served_capture.zig");
}

fn isTrailingTestMockFile(rel_path: []const u8) bool {
    return std.mem.eql(u8, rel_path, "src/metal_executor.zig") or
        std.mem.eql(u8, rel_path, "src/routes/gpu_step.zig");
}

fn isAllowedDispatchTicketParamFile(rel_path: []const u8) bool {
    return std.mem.eql(u8, rel_path, "groups/qwen4_model/src/dispatch.zig");
}

fn countOccurrences(haystack: []const u8, needle: []const u8) usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        count += 1;
        pos = idx + needle.len;
    }
    return count;
}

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

fn prodPrefixForTrailingTestFile(code: []const u8) []const u8 {
    if (std.mem.indexOf(u8, code, "\ntest \"")) |idx| {
        return code[0..idx];
    }
    return code;
}

fn auditProdDispatchSource(allocator: std.mem.Allocator, rel_path: []const u8, src: []const u8) !void {
    const code = try stripZigLineComments(allocator, src);
    defer allocator.free(code);

    for (FORBIDDEN_ALWAYS_PATTERNS) |pat| {
        if (std.mem.indexOf(u8, code, pat.needle) != null) {
            return pat.err;
        }
    }

    // Refuse any direct `DispatchTicket` reference (blocks `std.mem.zeroes(op_contract.DispatchTicket)`,
    // forged literals, etc.) everywhere except the single `dispatchWithHook` parameter in `dispatch.zig`.
    const dt_count = countOccurrences(code, "DispatchTicket");
    if (isAllowedDispatchTicketParamFile(rel_path)) {
        if (dt_count > 1 or (dt_count == 1 and std.mem.indexOf(u8, code, "ticket: op_contract.DispatchTicket,") == null)) {
            return error.DirectDispatchTicketRefDetected;
        }
    } else if (dt_count > 0) {
        return error.DirectDispatchTicketRefDetected;
    }

    if (!isMockVtableFile(rel_path)) {
        const vtable_scope = if (isTrailingTestMockFile(rel_path)) prodPrefixForTrailingTestFile(code) else code;
        for (FORBIDDEN_VTABLE_DISPATCH_NAMES) |pat| {
            if (std.mem.indexOf(u8, vtable_scope, pat.needle) != null) {
                return pat.err;
            }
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
            auditProdDispatchSource(testing.allocator, rel, bytes) catch |err| {
                std.debug.print("[qwen4-audit] FAIL in {s}: {s}\n", .{ rel, @errorName(err) });
                return err;
            };
            scanned += 1;
        }
    }
    try testing.expect(scanned >= 20);
}

test "qwen4 #90: red-first mutants catch hand-made/zeroed tickets, exemption mints, aliased/bare raw vtable launches, and setBytes" {
    const p = "src/zz_audit_probe.zig";
    // 1. Hand-made ticket literal and zero-initialized DispatchTicket (blocks #1747 / #566 bypass)
    try testing.expectError(
        error.HandMadeDispatchTicketDetected,
        auditProdDispatchSource(testing.allocator, p, "const t = .{ .dispatch_ticket_kernels = &ids };"),
    );
    try testing.expectError(
        error.DirectDispatchTicketRefDetected,
        auditProdDispatchSource(testing.allocator, p, "const t = std.mem.zeroes(op_contract.DispatchTicket); try enc.bindPipeline(t, pso);"),
    );
    // Even inside the allowlisted dispatch.zig, a second DispatchTicket (e.g. zeroes) MUST fail closed.
    try testing.expectError(
        error.DirectDispatchTicketRefDetected,
        auditProdDispatchSource(
            testing.allocator,
            "groups/qwen4_model/src/dispatch.zig",
            "fn dispatchWithHook(ticket: op_contract.DispatchTicket,) void {}\nconst bad = std.mem.zeroes(op_contract.DispatchTicket);",
        ),
    );
    // 2. Public exemption mints
    try testing.expectError(
        error.ExemptionTicketMintDetected,
        auditProdDispatchSource(testing.allocator, p, "const t = op_contract.mintTestTicket();"),
    );
    try testing.expectError(
        error.ExemptionTicketMintDetected,
        auditProdDispatchSource(testing.allocator, p, "const t = op_contract.mintMlxCompatTicket();"),
    );
    try testing.expectError(
        error.ExemptionTicketMintDetected,
        auditProdDispatchSource(testing.allocator, p, "const t = op_contract.mintReplayTicket();"),
    );
    // 3. Bare & aliased vtable dispatch names (direct call, function-pointer alias, @call, encSetBytes, encReplayBatch)
    try testing.expectError(
        error.RawVtableDispatchDetected,
        auditProdDispatchSource(testing.allocator, p, "const launch = enc.vt.encLaunchBlocks; launch(raw, g, t);"),
    );
    try testing.expectError(
        error.RawVtableDispatchDetected,
        auditProdDispatchSource(testing.allocator, p, "@call(.auto, enc.vt.encSetKernel, .{ raw, p.raw });"),
    );
    try testing.expectError(
        error.RawVtableDispatchDetected,
        auditProdDispatchSource(testing.allocator, p, "enc.vt.encLaunchThreads(raw, g, t);"),
    );
    try testing.expectError(
        error.RawVtableDispatchDetected,
        auditProdDispatchSource(testing.allocator, p, "enc.vt.encSetBytes(raw, ptr, len, 0);"),
    );
    try testing.expectError(
        error.RawVtableDispatchDetected,
        auditProdDispatchSource(testing.allocator, p, "if (enc.vt.encReplayBatch) |f| f(raw, batch);"),
    );
    // Production code before `test "` in trailing-test-mock files MUST still fail closed.
    try testing.expectError(
        error.RawVtableDispatchDetected,
        auditProdDispatchSource(
            testing.allocator,
            "src/metal_executor.zig",
            "fn bad(enc: *qs.Encoder) void { const f = enc.vt.encLaunchBlocks; _ = f; }\ntest \"x\" {}",
        ),
    );
    // 4. Raw Encoder.setBytes
    try testing.expectError(
        error.RawSetBytesDetected,
        auditProdDispatchSource(testing.allocator, p, "try self.enc.setBytes(@ptrCast(ptr), @sizeOf(T), slot);"),
    );
}

fn isAllowedFcWrapperFile(rel_path: []const u8) bool {
    return std.mem.eql(u8, rel_path, "src/shared/fc_dispatch.zig");
}

/// Scans stripped Zig source for any direct `encode*Fc(` call (including `encodeFc(`).
/// Outside `src/shared/fc_dispatch.zig`, production `src/` MUST route all function-constant
/// dispatches through `fc_dispatch` so a prewarm miss specializes once from the prebuilt
/// `.metallib` instead of failing a live request with `PipelineNotPrepared`.
fn auditNoDirectFcEncodeInSrc(allocator: std.mem.Allocator, rel_path: []const u8, src: []const u8) !void {
    if (isAllowedFcWrapperFile(rel_path)) return;
    const code = try stripZigLineComments(allocator, src);
    defer allocator.free(code);

    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, code, pos, "encode")) |idx| {
        const before_ok = idx == 0 or !(std.ascii.isAlphanumeric(code[idx - 1]) or code[idx - 1] == '_');
        if (before_ok) {
            var end = idx + "encode".len;
            while (end < code.len and (std.ascii.isAlphanumeric(code[end]) or code[end] == '_')) : (end += 1) {}
            const ident = code[idx..end];
            if (std.mem.endsWith(u8, ident, "Fc") and end < code.len and code[end] == '(') {
                return error.DirectFcEncodeOutsideWrapperDetected;
            }
            pos = end;
        } else {
            pos = idx + "encode".len;
        }
    }
}

test "qwen4 #82: production src/ routes 100% of encode*Fc calls through src/shared/fc_dispatch.zig" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var scanned: usize = 0;

    var dir = try cwd.openDir(io, "src", .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(testing.allocator);
    defer walker.deinit();
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const rel = try std.fs.path.join(testing.allocator, &.{ "src", entry.path });
        defer testing.allocator.free(rel);
        const bytes = try cwd.readFileAlloc(io, rel, testing.allocator, .limited(4 * 1024 * 1024));
        defer testing.allocator.free(bytes);
        auditNoDirectFcEncodeInSrc(testing.allocator, rel, bytes) catch |err| {
            std.debug.print("[qwen4-fc-audit] FAIL in {s}: {s}\n", .{ rel, @errorName(err) });
            return err;
        };
        scanned += 1;
    }
    try testing.expect(scanned >= 15);
}

test "qwen4 #82: red-first mutants catch direct encode*Fc calls outside src/shared/fc_dispatch.zig" {
    const p = "src/routes/zz_fc_probe.zig";
    try testing.expectError(
        error.DirectFcEncodeOutsideWrapperDetected,
        auditNoDirectFcEncodeInSrc(testing.allocator, p, "_ = try turbonax_nax_int8.encodeGemvFc(dev, cache, enc, spec);"),
    );
    try testing.expectError(
        error.DirectFcEncodeOutsideWrapperDetected,
        auditNoDirectFcEncodeInSrc(testing.allocator, p, "_ = try turbonax_nax_bf16.q4_row_inv.encodeFc(dev, cache, enc, spec);"),
    );
    // Allowed inside the single-owner wrapper itself, and non-FC encode calls are allowed everywhere.
    try auditNoDirectFcEncodeInSrc(testing.allocator, "src/shared/fc_dispatch.zig", "_ = try turbonax_nax_int8.encodeGemvFc(dev, cache, enc, spec);");
    try auditNoDirectFcEncodeInSrc(testing.allocator, p, "_ = try fc_dispatch.encodeGemv(dev, cache, enc, spec);");
}

fn containsIdentifier(code: []const u8, ident: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, code, pos, ident)) |idx| {
        const before_ok = idx == 0 or !(std.ascii.isAlphanumeric(code[idx - 1]) or code[idx - 1] == '_');
        const end = idx + ident.len;
        const after_ok = end == code.len or !(std.ascii.isAlphanumeric(code[end]) or code[end] == '_');
        if (before_ok and after_ok) return true;
        pos = idx + 1;
    }
    return false;
}

fn isAllowedFcCacheConstructorFile(rel_path: []const u8) bool {
    return std.mem.eql(u8, rel_path, "src/shared/fc_dispatch.zig") or
        std.mem.eql(u8, rel_path, "src/metal_executor.zig") or
        std.mem.eql(u8, rel_path, "src/shared/served_capture.zig");
}

/// Enforces single-owner FC prewarm state across `src/`:
/// 1. Zero per-call `require_fc` identifiers anywhere in `src/` (no scratch-struct `= false` defaults).
/// 2. Zero duplicate `fc_pipelines_prewarmed` owners outside `src/metal_executor.zig`.
/// 3. Outside `fc_dispatch.zig`, `metal_executor.zig`, and offline `served_capture.zig`, production
///    dispatchers must forward their `FcCache`/`FcContext` and never construct one locally.
/// 4. Production code in `src/metal_executor.zig` never downgrades a live call via `.runtimeOnly(`.
fn auditOneOwnerFcPrewarmInSrc(allocator: std.mem.Allocator, rel_path: []const u8, src: []const u8) !void {
    const code = try stripZigLineComments(allocator, src);
    defer allocator.free(code);

    if (containsIdentifier(code, "require_fc")) {
        return error.PerCallRequireFcFlagDetected;
    }

    if (!std.mem.eql(u8, rel_path, "src/metal_executor.zig") and
        containsIdentifier(code, "fc_pipelines_prewarmed"))
    {
        return error.DuplicateFcPrewarmFlagOwnerDetected;
    }

    const prod = prodPrefixForTrailingTestFile(code);
    if (std.mem.eql(u8, rel_path, "src/metal_executor.zig")) {
        if (std.mem.indexOf(u8, prod, ".runtimeOnly(") != null or
            std.mem.indexOf(u8, prod, ".prewarmed(") != null or
            containsIdentifier(prod, "is_prewarmed"))
        {
            return error.LiveExecutorRuntimeOnlyFcCacheDetected;
        }
        return;
    }

    if (!std.mem.eql(u8, rel_path, "src/shared/fc_dispatch.zig") and
        std.mem.indexOf(u8, prod, ".fromOwner(") != null)
    {
        return error.UnauthorizedFcCacheConstructionDetected;
    }

    if (!isAllowedFcCacheConstructorFile(rel_path)) {
        if (containsIdentifier(prod, "is_prewarmed")) {
            return error.UnauthorizedFcCacheConstructionDetected;
        }
        for ([_][]const u8{
            ".runtimeOnly(",
            ".prewarmed(",
            "FcCache{",
            "FcContext{",
        }) |needle| {
            if (std.mem.indexOf(u8, prod, needle) != null) {
                return error.UnauthorizedFcCacheConstructionDetected;
            }
        }
    }
}

test "qwen4 #208: single-owner FcCache prewarm invariant across src/ (zero require_fc, one owner)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var scanned: usize = 0;

    var dir = try cwd.openDir(io, "src", .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(testing.allocator);
    defer walker.deinit();
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const rel = try std.fs.path.join(testing.allocator, &.{ "src", entry.path });
        defer testing.allocator.free(rel);
        const bytes = try cwd.readFileAlloc(io, rel, testing.allocator, .limited(4 * 1024 * 1024));
        defer testing.allocator.free(bytes);
        auditOneOwnerFcPrewarmInSrc(testing.allocator, rel, bytes) catch |err| {
            std.debug.print("[qwen4-fc-owner-audit] FAIL in {s}: {s}\n", .{ rel, @errorName(err) });
            return err;
        };
        scanned += 1;
    }
    try testing.expect(scanned >= 15);
}

test "qwen4 #208: red-first mutants catch per-call require_fc, duplicate owner, and local FcCache construction" {
    const p = "src/shared/drafter_mtp.zig";
    try testing.expectError(
        error.PerCallRequireFcFlagDetected,
        auditOneOwnerFcPrewarmInSrc(testing.allocator, p, "const S = struct { require_fc: bool = false };"),
    );
    try testing.expectError(
        error.DuplicateFcPrewarmFlagOwnerDetected,
        auditOneOwnerFcPrewarmInSrc(testing.allocator, "src/shared/model_weights.zig", "fc_pipelines_prewarmed: bool = false,"),
    );
    try testing.expectError(
        error.UnauthorizedFcCacheConstructionDetected,
        auditOneOwnerFcPrewarmInSrc(testing.allocator, p, "const c = fc_dispatch.FcCache.runtimeOnly(raw);"),
    );
    try testing.expectError(
        error.UnauthorizedFcCacheConstructionDetected,
        auditOneOwnerFcPrewarmInSrc(testing.allocator, p, "try encodeQsaAppendRawKeys(dev, .fromOwner(pcache.raw, true), enc);"),
    );
    try testing.expectError(
        error.UnauthorizedFcCacheConstructionDetected,
        auditOneOwnerFcPrewarmInSrc(testing.allocator, "src/shared/served_capture.zig", "const c = fc_dispatch.FcCache.fromOwner(raw, true);"),
    );
    try testing.expectError(
        error.UnauthorizedFcCacheConstructionDetected,
        auditOneOwnerFcPrewarmInSrc(testing.allocator, p, "try encodeQsaAppendRawKeys(dev, .runtimeOnly(raw), enc);"),
    );
    try testing.expectError(
        error.UnauthorizedFcCacheConstructionDetected,
        auditOneOwnerFcPrewarmInSrc(testing.allocator, p, "try encodeQsaAppendRawKeys(dev, .{ .raw = raw, .is_prewarmed = false }, enc);"),
    );
    try testing.expectError(
        error.LiveExecutorRuntimeOnlyFcCacheDetected,
        auditOneOwnerFcPrewarmInSrc(testing.allocator, "src/metal_executor.zig", "const c = fc_dispatch.FcCache.runtimeOnly(&self.ctx.pipelines);"),
    );
    // Allowed: forwarding `pcache` in dispatchers and `.fromOwner(&self.ctx.pipelines, self.fc_pipelines_prewarmed)` in MetalExecutor.
    try auditOneOwnerFcPrewarmInSrc(testing.allocator, p, "try encodeQsaAppendRawKeys(dev, pcache, enc);");
    try auditOneOwnerFcPrewarmInSrc(testing.allocator, "src/metal_executor.zig", "return .fromOwner(&self.ctx.pipelines, self.fc_pipelines_prewarmed);");
}

/// Outside `src/shared/fc_dispatch.zig`, production `src/` MUST route all Q8-G64 single and
/// Group4 dispatches through `fc_dispatch.encodeQ8G64` / `fc_dispatch.encodeGroup4Q8G64` so
/// load-time FC specialization and `lateFcSpecializations()` tracking are never bypassed.
/// Matches `encodeQ8G64(` and `encodeGroup4Q8G64(` on ANY receiver other than `fc_dispatch.`
/// (catching module/alias receivers like `rq.encodeQ8G64(` and bare aliased calls), while
/// allowing `fn encodeQ8G64(` declarations and `src/shared/fc_dispatch.zig` itself.
fn auditNoDirectQ8G64EncodeInSrc(allocator: std.mem.Allocator, rel_path: []const u8, src: []const u8) !void {
    if (isAllowedFcWrapperFile(rel_path)) return;
    const code = try stripZigLineComments(allocator, src);
    defer allocator.free(code);
    const prod = if (isTrailingTestMockFile(rel_path)) prodPrefixForTrailingTestFile(code) else code;

    for ([_][]const u8{
        "encodeQ8G64(",
        "encodeGroup4Q8G64(",
    }) |needle| {
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, prod, pos, needle)) |idx| {
            pos = idx + needle.len;
            const before_ok = idx == 0 or !(std.ascii.isAlphanumeric(prod[idx - 1]) or prod[idx - 1] == '_');
            if (!before_ok) continue;

            // Walk backwards past whitespace to find either `.` (method/member call) or `fn` (declaration).
            var back = idx;
            while (back > 0 and std.ascii.isWhitespace(prod[back - 1])) : (back -= 1) {}
            if (back > 0 and prod[back - 1] == '.') {
                var recv_end = back - 1;
                while (recv_end > 0 and std.ascii.isWhitespace(prod[recv_end - 1])) : (recv_end -= 1) {}
                var recv_start = recv_end;
                while (recv_start > 0 and (std.ascii.isAlphanumeric(prod[recv_start - 1]) or prod[recv_start - 1] == '_')) : (recv_start -= 1) {}
                const receiver = prod[recv_start..recv_end];
                if (!std.mem.eql(u8, receiver, "fc_dispatch")) {
                    return error.DirectQ8G64EncodeOutsideWrapperDetected;
                }
            } else {
                var kw_start = back;
                while (kw_start > 0 and (std.ascii.isAlphanumeric(prod[kw_start - 1]) or prod[kw_start - 1] == '_')) : (kw_start -= 1) {}
                const prev_word = prod[kw_start..back];
                if (!std.mem.eql(u8, prev_word, "fn")) {
                    return error.DirectQ8G64EncodeOutsideWrapperDetected;
                }
            }
        }
    }
}

test "qwen4: production src/ routes 100% of Q8-G64 row_exact_qmv dispatches through src/shared/fc_dispatch.zig" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var scanned: usize = 0;

    var dir = try cwd.openDir(io, "src", .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(testing.allocator);
    defer walker.deinit();
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const rel = try std.fs.path.join(testing.allocator, &.{ "src", entry.path });
        defer testing.allocator.free(rel);
        const bytes = try cwd.readFileAlloc(io, rel, testing.allocator, .limited(4 * 1024 * 1024));
        defer testing.allocator.free(bytes);
        auditNoDirectQ8G64EncodeInSrc(testing.allocator, rel, bytes) catch |err| {
            std.debug.print("[qwen4-q8-fc-audit] FAIL in {s}: {s}\n", .{ rel, @errorName(err) });
            return err;
        };
        scanned += 1;
    }
    try testing.expect(scanned >= 15);
}

test "qwen4: red-first mutants catch direct row_exact_qmv Q8-G64 dispatch outside src/shared/fc_dispatch.zig" {
    const p = "src/routes/forward_dataflow.zig";
    try testing.expectError(
        error.DirectQ8G64EncodeOutsideWrapperDetected,
        auditNoDirectQ8G64EncodeInSrc(testing.allocator, p, "_ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(dev, pcache.raw, enc, spec);"),
    );
    try testing.expectError(
        error.DirectQ8G64EncodeOutsideWrapperDetected,
        auditNoDirectQ8G64EncodeInSrc(testing.allocator, p, "_ = try turbonax_nax_bf16.row_exact_qmv.encodeGroup4Q8G64(dev, pcache.raw, enc, spec);"),
    );
    try testing.expectError(
        error.DirectQ8G64EncodeOutsideWrapperDetected,
        auditNoDirectQ8G64EncodeInSrc(testing.allocator, p, "const rq = turbonax_nax_bf16.row_exact_qmv; _ = rq.encodeQ8G64(dev, pcache.raw, enc, spec);"),
    );
    try testing.expectError(
        error.DirectQ8G64EncodeOutsideWrapperDetected,
        auditNoDirectQ8G64EncodeInSrc(testing.allocator, p, "const rq = turbonax_nax_bf16.row_exact_qmv; _ = rq.encodeGroup4Q8G64(dev, pcache.raw, enc, spec);"),
    );
    try testing.expectError(
        error.DirectQ8G64EncodeOutsideWrapperDetected,
        auditNoDirectQ8G64EncodeInSrc(testing.allocator, p, "_ = try encodeQ8G64(dev, pcache.raw, enc, spec);"),
    );
    try auditNoDirectQ8G64EncodeInSrc(testing.allocator, "src/shared/fc_dispatch.zig", "_ = try turbonax_nax_bf16.row_exact_qmv.encodeQ8G64(dev, cache.raw, enc, spec);");
    try auditNoDirectQ8G64EncodeInSrc(testing.allocator, p, "_ = try fc_dispatch.encodeQ8G64(dev, pcache, enc, spec);");
    try auditNoDirectQ8G64EncodeInSrc(testing.allocator, p, "_ = try fc_dispatch.encodeGroup4Q8G64(dev, pcache, enc, spec);");
    try auditNoDirectQ8G64EncodeInSrc(testing.allocator, p, "pub fn encodeQ8G64(x: u32) void { _ = x; }");
}
