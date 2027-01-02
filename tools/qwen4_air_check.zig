// SPDX-License-Identifier: Apache-2.0
//! Metal 4.0 LLVM AIR Lint Tool for `quicksilver-ai/qwen4` (`qwen4-air-check`).
//!
//! Compiles ALL generated `qwen4_model` Metal 4.0 KGDAG shaders (`*_metal.metal`) to LLVM AIR
//! (`xcrun -sdk macosx metal -std=metal4.0 -O2 -S -emit-llvm`) in parallel on CPU (0 GPU calls,
//! <2s wall time) and enforces:
//!   1. Compile-clean Metal 4.0 AIR for every generated shader (and exact expected shader coverage)
//!   2. Exact kernel entry `define ... @qs_fus__<graph_id>(` with ZERO outlined helper functions
//!   3. Strict private-stack `alloca` budget (`0` allocas / zero stack array spills per shader)
//!
//! Usage:
//!   qwen4-air-check [--require-metal4] <generated_dir> [out_ok_path]

const std = @import("std");
const builtin = @import("builtin");

const MAX_IR_BYTES: usize = 16 * 1024 * 1024;
const MAX_CMD_IO_BYTES: usize = 4 * 1024 * 1024;
const MAX_WORKERS: usize = 8;

const ShaderSpec = struct {
    graph_id: []const u8,
    max_allocas: usize = 0,
    max_outlined: usize = 0,
};

/// The `qwen4_model` KGDAG shaders. Adding a new graph to `groups/qwen4_model/src/graphs.zig`
/// without updating this table fails closed because the directory scan verifies exact coverage.
const EXPECTED_SHADERS = [_]ShaderSpec{
    // PLE n-gram table gather, gate activation & tree dilated conv add (12 graphs)
    .{ .graph_id = "qwen4_ple_gather_host_bf16" },
    .{ .graph_id = "qwen4_ple_gather_host_hint4l" },
    .{ .graph_id = "qwen4_ple_gather_host_hint4xl" },
    .{ .graph_id = "qwen4_ple_gather_host_q4_g32" },
    .{ .graph_id = "qwen4_ple_gather_host_hint4v2_s16d16" },
    .{ .graph_id = "qwen4_ple_gather_dev_bf16" },
    .{ .graph_id = "qwen4_ple_gather_dev_hint4l" },
    .{ .graph_id = "qwen4_ple_gather_dev_hint4xl" },
    .{ .graph_id = "qwen4_ple_gather_dev_q4_g32" },
    .{ .graph_id = "qwen4_ple_gather_dev_hint4v2_s16d16" },
    .{ .graph_id = "qwen4_ple_gate_sig_bf16" },
    .{ .graph_id = "qwen4_ple_tree_conv_add_bf16" },
    // DFlash2 grouped dynamic conv & fused RMSNorm (4 graphs)
    .{ .graph_id = "qwen4_dflash2_dyn_conv_stage0" },
    .{ .graph_id = "qwen4_dflash2_dyn_conv_stage1" },
    .{ .graph_id = "qwen4_dflash2_dyn_conv_rmsnorm" },
    .{ .graph_id = "qwen4_dflash2_dyn_conv_rmsnorm_ragged" },
    // DFlash2 4-stream HC target tap (3 graphs)
    .{ .graph_id = "qwen4_dflash2_target_tap_mean" },
    .{ .graph_id = "qwen4_dflash2_target_tap_sum" },
    .{ .graph_id = "qwen4_dflash2_target_tap_stream0" },
    // Deterministic single-TG MoE routing CSR sort (2 graphs)
    .{ .graph_id = "qwen4_moe_route_sort_bf16" },
    .{ .graph_id = "qwen4_moe_route_sort_f32" },
    .{ .graph_id = "qwen4_moe_router_topk_mlx_bf16" },
    // GDN pre-recurrence preparation & 13..63 linear-decay stock recurrence (6 graphs)
    .{ .graph_id = "qwen4_gdn_conv_qk_norm_bf16" },
    .{ .graph_id = "qwen4_gdn_decay_beta_bf16" },
    .{ .graph_id = "qwen4_gdn_decay_beta_linear_bf16" },
    .{ .graph_id = "qwen4_gdn_decay_beta_f32_gate_bf16" },
    .{ .graph_id = "qwen4_gdn_stock_bf16" },
    .{ .graph_id = "qwen4_gdn_stock_f32" },
    // Single-pass vectorized joined Q/K/V/IdxQK split (1 graph)
    .{ .graph_id = "qwen4_qkvi_split_bf16" },
    // Load-time HINT4L G16-U64 -> INT8 unpack (1 graph)
    .{ .graph_id = "qwen4_hint4l_unpack_g16_u64" },
    // Load-time all-arena 16 KiB GPU page-table prefault & write-touch (2 graphs)
    .{ .graph_id = "qwen4_gpu_prefault_pages_u32" },
    .{ .graph_id = "qwen4_gpu_write_touch_pages_u32" },
    // Load-time BF16 -> MLX affine Q4-G64 quantizer (1 graph)
    .{ .graph_id = "qwen4_quant_bf16_to_q4_g64" },
    // M=1 affine Q4-G64 MoE decode Stage 1 SwiGLU + Stage 2 sum+shared (2 graphs)
    .{ .graph_id = "qwen4_q4_g64_moe_decode_s1_swiglu" },
    .{ .graph_id = "qwen4_q4_g64_moe_decode_s2_sum_shared" },
    // Two-stage deterministic F32 argmax + non-finite detector (2 graphs)
    .{ .graph_id = "qwen4_argmax_finite_f32_stage1" },
    .{ .graph_id = "qwen4_argmax_finite_f32_stage2" },
    // Two-stage deterministic F32 Top-K (K <= 64) + minimal-SMEM K=1 + non-finite detector (4 graphs)
    .{ .graph_id = "qwen4_topk_finite_f32_stage1" },
    .{ .graph_id = "qwen4_topk_finite_f32_stage1_k1" },
    .{ .graph_id = "qwen4_topk_finite_f32_stage2" },
    .{ .graph_id = "qwen4_topk_finite_f32_stage2_k1" },
    // Stage-1 deterministic BF16 `uint4` argmax & Top-K (K <= 64) + minimal-SMEM K=1 (3 graphs)
    .{ .graph_id = "qwen4_argmax_finite_bf16_stage1" },
    .{ .graph_id = "qwen4_topk_finite_bf16_stage1" },
    .{ .graph_id = "qwen4_topk_finite_bf16_stage1_k1" },
    // M=1 HINT8 MoE decode Stage 1 + Stage 2 sum+shared (2 graphs)
    .{ .graph_id = "qwen4_hint8_moe_decode_s1" },
    .{ .graph_id = "qwen4_hint8_moe_decode_s2_wsum_shared" },
    // Speculative-tree commit gather KGDAGs (3 graphs)
    .{ .graph_id = "qwen4_row_gather_bf16" },
    .{ .graph_id = "qwen4_row_gather_f32" },
    .{ .graph_id = "qwen4_kv_path_gather_append_bf16" },
    // Fused QSA pooled-key prep KGDAG (1 graph)
    .{ .graph_id = "qwen4_qsa_pool_k_prep_bf16" },
    // Load-time MLX-exact FP32 RoPE inverse frequencies (1 graph)
    .{ .graph_id = "qwen4_rope_inv_freq_f32" },
    // Tree-aware dense GQA SDPA D=256 (1 graph)
    .{ .graph_id = "qwen4_dense_sdpa_tree_d256_bf16" },
    // Load-time affine Q6-G64 -> Q2-G64 LM-head quantizer (1 graph)
    .{ .graph_id = "qwen4_q6_g64_to_q2_g64" },
    // Q2 Pass-2 Top-32 exact affine Q6-G64 rescore + greedy argmax (1 graph)
    .{ .graph_id = "qwen4_q2_top32_rerank_q6_g64" },
    // Fused oQ4e MTP Q/K prep + device-position MRoPE + KV append (1 graph; static prep uses turbonax_qsa.encodeOq4ePrepQk)
    .{ .graph_id = "qwen4_mtp_oq4e_prep_qk_dyn_bf16" },
    // Vectorized BF16 -> FP16 cast for oQ4e Q2 LM-head Pass 1 (1 graph)
    .{ .graph_id = "qwen4_cast_bf16_to_f16" },
    // Greedy speculative verdict + lazy MTP pre-draft metadata (1 graph)
    .{ .graph_id = "qwen4_mtp_lazy_verdict" },
    // Fused QSA indexer Q RMSNorm + device-position NeoX RoPE (1 graph)
    .{ .graph_id = "qwen4_qsa_q_norm_rope_dev_bf16" },
    // Device-driven speculative commit & greedy tree verify KGDAGs (#207 item 2, 2 graphs)
    .{ .graph_id = "qwen4_kv_path_gather_append_dyn_bf16" },
    .{ .graph_id = "qwen4_spec_verify_greedy" },
    // Split and turn of the vision encoder's Q/K/V (1 graph)
    .{ .graph_id = "qwen4_vision_qkv_turn_bf16" },
};

const MetalToolchain = struct {
    metal_bin: []u8,
    developer_dir: ?[]u8,

    fn deinit(self: *MetalToolchain, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_bin);
        if (self.developer_dir) |d| allocator.free(d);
    }
};

pub const AirAuditSummary = struct {
    lines: usize = 0,
    branches: usize = 0,
    fast_ops: usize = 0,
    alloca_count: usize = 0,
    outlined_count: usize = 0,
    found_kernel_entry: bool = false,
};

fn parseDefinedFnName(line: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, line, "define ")) return null;
    const at = std.mem.indexOfScalar(u8, line, '@') orelse return null;
    const rest = line[at + 1 ..];
    const paren = std.mem.indexOfScalar(u8, rest, '(') orelse return null;
    return rest[0..paren];
}

fn hasStandaloneToken(line: []const u8, token: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, line, pos, token)) |hit| {
        const before_ok = (hit == 0) or !std.ascii.isAlphanumeric(line[hit - 1]) and line[hit - 1] != '_';
        const after = hit + token.len;
        const after_ok = (after == line.len) or !std.ascii.isAlphanumeric(line[after]) and line[after] != '_';
        if (before_ok and after_ok) return true;
        pos = hit + 1;
    }
    return false;
}

/// Inspect emitted LLVM AIR text for a single shader and enforce entry, outlined-helper, and
/// private-stack `alloca` invariants.
pub fn auditAirIr(
    ir_text: []const u8,
    expected_fn_name: []const u8,
    max_allocas: usize,
    max_outlined: usize,
    verbose_errors: bool,
) !AirAuditSummary {
    var summary: AirAuditSummary = .{};
    var in_fn = false;

    const trimmed_ir = std.mem.trimEnd(u8, ir_text, "\r\n");
    var lines = std.mem.splitScalar(u8, trimmed_ir, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        summary.lines += 1;

        if (parseDefinedFnName(line)) |fn_name| {
            if (std.mem.eql(u8, fn_name, expected_fn_name)) {
                in_fn = true;
                summary.found_kernel_entry = true;
            } else if (std.mem.startsWith(u8, fn_name, "_GLOBAL__sub_I_") and
                std.mem.indexOf(u8, line, "section \"air.static_init\"") != null)
            {
                // Metal 4.0 emits a compiler-generated `_GLOBAL__sub_I_*` static-init stub
                // in `section "air.static_init"` whenever `[[function_constant]]` globals
                // exist in the TU; it runs once at library specialization, not per thread.
                in_fn = false;
            } else {
                in_fn = true;
                summary.outlined_count += 1;
                if (verbose_errors) {
                    std.debug.print(
                        "[qwen4-air-check] FAIL ({s}): unintended outlined function @{s}\n",
                        .{ expected_fn_name, fn_name },
                    );
                }
            }
            continue;
        }

        if (in_fn) {
            if (std.mem.eql(u8, line, "}")) {
                in_fn = false;
                continue;
            }
            const trimmed = std.mem.trimStart(u8, line, " \t");
            if (std.mem.startsWith(u8, trimmed, "br ") or std.mem.startsWith(u8, trimmed, "switch ")) {
                summary.branches += 1;
            }
            if (std.mem.indexOf(u8, trimmed, " alloca ") != null) {
                summary.alloca_count += 1;
                if (verbose_errors) {
                    std.debug.print(
                        "[qwen4-air-check] FAIL ({s}): stack alloca detected: {s}\n",
                        .{ expected_fn_name, trimmed },
                    );
                }
            }
            if ((std.mem.indexOfScalar(u8, trimmed, '=') != null or std.mem.indexOf(u8, trimmed, "call ") != null) and
                (hasStandaloneToken(trimmed, "fast") or hasStandaloneToken(trimmed, "reassoc")))
            {
                summary.fast_ops += 1;
            }
        }
    }

    if (!summary.found_kernel_entry) {
        if (verbose_errors) {
            std.debug.print("[qwen4-air-check] FAIL ({s}): missing kernel AIR definition @{s}\n", .{ expected_fn_name, expected_fn_name });
        }
        return error.MissingKernelEntry;
    }
    if (summary.outlined_count > max_outlined) {
        return error.OutlinedHelperDetected;
    }
    if (summary.alloca_count > max_allocas) {
        return error.AllocaBudgetExceeded;
    }
    return summary;
}

fn compileMetal4TextAir(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: MetalToolchain,
    src_path: []const u8,
    out_ll_path: []const u8,
    quiet_on_error: bool,
) !void {
    const argv = [_][]const u8{
        tc.metal_bin,
        "-std=metal4.0",
        "-O2",
        "-S",
        "-emit-llvm",
        src_path,
        "-o",
        out_ll_path,
    };

    const res = std.process.run(allocator, io, .{
        .argv = &argv,
        .stdout_limit = .limited(MAX_CMD_IO_BYTES),
        .stderr_limit = .limited(MAX_CMD_IO_BYTES),
    }) catch |err| {
        if (!quiet_on_error) {
            std.debug.print("[qwen4-air-check] failed to spawn metal compiler '{s}': {s}\n", .{ tc.metal_bin, @errorName(err) });
        }
        return error.MetalCompileFailed;
    };
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    switch (res.term) {
        .exited => |code| if (code != 0) {
            if (!quiet_on_error) {
                std.debug.print(
                    "[qwen4-air-check] metal4.0 compile failed (rc={d}) for {s}:\n{s}\n",
                    .{ code, src_path, res.stderr },
                );
            }
            return error.MetalCompileFailed;
        },
        else => {
            if (!quiet_on_error) {
                std.debug.print("[qwen4-air-check] metal4.0 compile terminated abnormally for {s}\n", .{src_path});
            }
            return error.MetalCompileFailed;
        },
    }
}

fn findMetalViaXcrun(
    allocator: std.mem.Allocator,
    io: std.Io,
    dev_dir_override: ?[]const u8,
) !?[]u8 {
    var env_assign: ?[]u8 = null;
    defer if (env_assign) |e| allocator.free(e);

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);

    if (dev_dir_override) |dev_dir| {
        env_assign = try std.fmt.allocPrint(allocator, "DEVELOPER_DIR={s}", .{dev_dir});
        try argv.appendSlice(allocator, &.{ "/usr/bin/env", env_assign.?, "/usr/bin/xcrun", "-sdk", "macosx", "--find", "metal" });
    } else {
        try argv.appendSlice(allocator, &.{ "/usr/bin/xcrun", "-sdk", "macosx", "--find", "metal" });
    }

    const res = std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .limited(8192),
        .stderr_limit = .limited(64 * 1024),
    }) catch return null;
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    if (res.term != .exited or res.term.exited != 0) return null;
    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (trimmed.len == 0) return null;
    return try allocator.dupe(u8, trimmed);
}

fn probeMetal4Toolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    work_dir: []const u8,
    tc: MetalToolchain,
) !bool {
    const probe_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void _qwen4_metal4_probe(device float* out [[buffer(0)]]) {
        \\    out[0] = 1.0f;
        \\}
        \\
    ;
    const probe_path = try std.fs.path.join(allocator, &.{ work_dir, "air_metal4_probe.metal" });
    defer allocator.free(probe_path);
    const probe_ll = try std.fs.path.join(allocator, &.{ work_dir, "air_metal4_probe.ll" });
    defer allocator.free(probe_ll);

    try cwd.writeFile(io, .{ .sub_path = probe_path, .data = probe_src });
    compileMetal4TextAir(allocator, io, tc, probe_path, probe_ll, true) catch return false;
    return true;
}

/// Discover an Apple Metal 4.0 compiler (`metal -std=metal4.0 -O2 -S -emit-llvm`):
///   1. If `DEVELOPER_DIR` is set, resolve strictly via that `DEVELOPER_DIR`.
///   2. Try default `xcrun -sdk macosx --find metal`.
///   3. Probe `/Applications/Xcode*.app/Contents/Developer` and `$HOME/Applications/Xcode*.app/Contents/Developer`.
fn discoverMetal4Toolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    work_dir: []const u8,
    env_dev_dir: ?[]const u8,
    home_dir: ?[]const u8,
) !?MetalToolchain {
    if (env_dev_dir) |dev_dir| {
        if (dev_dir.len > 0) {
            if (try findMetalViaXcrun(allocator, io, dev_dir)) |metal_bin| {
                var tc: MetalToolchain = .{
                    .metal_bin = metal_bin,
                    .developer_dir = try allocator.dupe(u8, dev_dir),
                };
                if (try probeMetal4Toolchain(allocator, io, cwd, work_dir, tc)) return tc;
                tc.deinit(allocator);
            }
            return null;
        }
    }

    if (try findMetalViaXcrun(allocator, io, null)) |metal_bin| {
        var tc: MetalToolchain = .{ .metal_bin = metal_bin, .developer_dir = null };
        if (try probeMetal4Toolchain(allocator, io, cwd, work_dir, tc)) return tc;
        tc.deinit(allocator);
    }

    const scan_cmd = if (home_dir) |h|
        try std.fmt.allocPrint(
            allocator,
            "for d in /Applications/Xcode*.app/Contents/Developer \"{s}\"/Applications/Xcode*.app/Contents/Developer; do [ -d \"$d\" ] && printf '%s\\n' \"$d\"; done | LC_ALL=C sort -r",
            .{h},
        )
    else
        try allocator.dupe(
            u8,
            "for d in /Applications/Xcode*.app/Contents/Developer; do [ -d \"$d\" ] && printf '%s\\n' \"$d\"; done | LC_ALL=C sort -r",
        );
    defer allocator.free(scan_cmd);

    const scan = std.process.run(allocator, io, .{
        .argv = &.{ "/bin/sh", "-c", scan_cmd },
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch return null;
    defer allocator.free(scan.stdout);
    defer allocator.free(scan.stderr);

    if (scan.term != .exited or scan.term.exited != 0) return null;
    var lines = std.mem.splitScalar(u8, scan.stdout, '\n');
    while (lines.next()) |raw_line| {
        const cand = std.mem.trim(u8, raw_line, " \t\r");
        if (cand.len == 0) continue;
        if (try findMetalViaXcrun(allocator, io, cand)) |metal_bin| {
            var tc: MetalToolchain = .{
                .metal_bin = metal_bin,
                .developer_dir = try allocator.dupe(u8, cand),
            };
            if (try probeMetal4Toolchain(allocator, io, cwd, work_dir, tc)) return tc;
            tc.deinit(allocator);
        }
    }
    return null;
}

const WorkerResult = struct {
    summary: AirAuditSummary = .{},
    err: ?anyerror = null,
};

const WorkerCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
    work_dir: []const u8,
    next_idx: std.atomic.Value(usize),
    results: *[EXPECTED_SHADERS.len]WorkerResult,
};

fn workerMain(ctx: *WorkerCtx) void {
    while (true) {
        const idx = ctx.next_idx.fetchAdd(1, .monotonic);
        if (idx >= EXPECTED_SHADERS.len) return;
        const spec = EXPECTED_SHADERS[idx];
        ctx.results[idx] = checkOneShader(ctx.allocator, ctx.io, ctx.cwd, ctx.tc, ctx.gen_dir, ctx.work_dir, spec);
    }
}

fn checkOneShader(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
    work_dir: []const u8,
    spec: ShaderSpec,
) WorkerResult {
    const src_name = std.fmt.allocPrint(allocator, "{s}_metal.metal", .{spec.graph_id}) catch |e| return .{ .err = e };
    defer allocator.free(src_name);
    const src_path = std.fs.path.join(allocator, &.{ gen_dir, src_name }) catch |e| return .{ .err = e };
    defer allocator.free(src_path);

    const ll_name = std.fmt.allocPrint(allocator, "{s}_metal.ll", .{spec.graph_id}) catch |e| return .{ .err = e };
    defer allocator.free(ll_name);
    const ll_path = std.fs.path.join(allocator, &.{ work_dir, ll_name }) catch |e| return .{ .err = e };
    defer allocator.free(ll_path);

    compileMetal4TextAir(allocator, io, tc, src_path, ll_path, false) catch |e| return .{ .err = e };

    const ir_text = cwd.readFileAlloc(io, ll_path, allocator, .limited(MAX_IR_BYTES)) catch |e| return .{ .err = e };
    defer allocator.free(ir_text);

    const expected_fn = std.fmt.allocPrint(allocator, "qs_fus__{s}", .{spec.graph_id}) catch |e| return .{ .err = e };
    defer allocator.free(expected_fn);

    const summary = auditAirIr(ir_text, expected_fn, spec.max_allocas, spec.max_outlined, true) catch |e| return .{ .err = e };
    return .{ .summary = summary, .err = null };
}

fn verifyExactGeneratedShaderCoverage(io: std.Io, cwd: std.Io.Dir, gen_dir: []const u8) !void {
    var dir = try cwd.openDir(io, gen_dir, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    var metal_count: usize = 0;
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, "_metal.metal")) continue;
        metal_count += 1;
        const graph_id = entry.name[0 .. entry.name.len - "_metal.metal".len];
        var known = false;
        for (EXPECTED_SHADERS) |spec| {
            if (std.mem.eql(u8, spec.graph_id, graph_id)) {
                known = true;
                break;
            }
        }
        if (!known) {
            std.debug.print("[qwen4-air-check] FAIL: unaudited generated shader '{s}' (add to EXPECTED_SHADERS)\n", .{entry.name});
            return error.UnauditedShaderPresent;
        }
    }
    if (metal_count != EXPECTED_SHADERS.len) {
        std.debug.print(
            "[qwen4-air-check] FAIL: expected {d} generated *_metal.metal shaders in {s}, found {d}\n",
            .{ EXPECTED_SHADERS.len, gen_dir, metal_count },
        );
        return error.ShaderCountMismatch;
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    var require_metal4 = false;
    var generated_dir: ?[]const u8 = null;
    var out_ok_path: ?[]const u8 = null;

    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--require-metal4")) {
            require_metal4 = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("usage: qwen4-air-check [--require-metal4] <generated_dir> [out_ok_path]\n", .{});
            std.process.exit(2);
        } else if (generated_dir == null) {
            generated_dir = arg;
        } else if (out_ok_path == null) {
            out_ok_path = arg;
        } else {
            std.debug.print("usage: qwen4-air-check [--require-metal4] <generated_dir> [out_ok_path]\n", .{});
            std.process.exit(2);
        }
    }

    const gen_dir = generated_dir orelse {
        std.debug.print("usage: qwen4-air-check [--require-metal4] <generated_dir> [out_ok_path]\n", .{});
        std.process.exit(2);
    };

    const cwd = std.Io.Dir.cwd();
    try verifyExactGeneratedShaderCoverage(io, cwd, gen_dir);

    const tmp_root = init.environ_map.get("TMPDIR") orelse "/tmp";
    const owned_work_dir: ?[]u8 = if (out_ok_path == null)
        try std.fs.path.join(allocator, &.{ tmp_root, "qwen4-air-check" })
    else
        null;
    defer if (owned_work_dir) |d| allocator.free(d);

    const work_dir: []const u8 = if (out_ok_path) |ok_p|
        (std.fs.path.dirname(ok_p) orelse ".")
    else
        owned_work_dir.?;
    try cwd.createDirPath(io, work_dir);

    const ci_val = init.environ_map.get("CI");
    const in_ci = (ci_val != null and ci_val.?.len > 0);

    if (builtin.os.tag != .macos) {
        if (require_metal4) {
            std.debug.print("[qwen4-air-check] FAIL: --require-metal4 set on non-macOS host\n", .{});
            return error.Metal4ToolchainUnavailable;
        }
        std.debug.print("[qwen4-air-check] SKIP: non-macOS host\n", .{});
        if (out_ok_path) |ok_p| try cwd.writeFile(io, .{ .sub_path = ok_p, .data = "skip-non-macos\n" });
        return;
    }

    const env_dev_dir = init.environ_map.get("DEVELOPER_DIR");
    const home_dir = init.environ_map.get("HOME");
    var maybe_tc = try discoverMetal4Toolchain(allocator, io, cwd, work_dir, env_dev_dir, home_dir);
    if (maybe_tc == null) {
        if (in_ci or require_metal4) {
            std.debug.print(
                "[qwen4-air-check] FAIL: Metal 4.0 toolchain unavailable (DEVELOPER_DIR='{s}')\n",
                .{env_dev_dir orelse ""},
            );
            return error.Metal4ToolchainUnavailable;
        }
        std.debug.print(
            "[qwen4-air-check] SKIP: Metal 4.0 toolchain unavailable outside CI (set DEVELOPER_DIR or pass --require-metal4)\n",
            .{},
        );
        if (out_ok_path) |ok_p| try cwd.writeFile(io, .{ .sub_path = ok_p, .data = "skip-no-metal4\n" });
        return;
    }
    defer maybe_tc.?.deinit(allocator);

    var results: [EXPECTED_SHADERS.len]WorkerResult = @splat(.{});
    var ctx: WorkerCtx = .{
        .allocator = allocator,
        .io = io,
        .cwd = cwd,
        .tc = maybe_tc.?,
        .gen_dir = gen_dir,
        .work_dir = work_dir,
        .next_idx = std.atomic.Value(usize).init(0),
        .results = &results,
    };

    const n_workers = @min(MAX_WORKERS, EXPECTED_SHADERS.len);
    var threads: [MAX_WORKERS]?std.Thread = @splat(null);
    for (0..n_workers) |w| {
        threads[w] = try std.Thread.spawn(.{}, workerMain, .{&ctx});
    }
    for (threads[0..n_workers]) |maybe_t| {
        if (maybe_t) |t| t.join();
    }

    var failures: usize = 0;
    for (EXPECTED_SHADERS, results) |spec, r| {
        if (r.err) |e| {
            failures += 1;
            std.debug.print("[qwen4-air-check] FAIL ({s}): {s}\n", .{ spec.graph_id, @errorName(e) });
        } else {
            std.debug.print(
                "[qwen4-air-check] PASS ({s}): lines={d} br={d} fmf={d} allocas={d} outlined={d}\n",
                .{ spec.graph_id, r.summary.lines, r.summary.branches, r.summary.fast_ops, r.summary.alloca_count, r.summary.outlined_count },
            );
        }
    }
    if (failures > 0) return error.AirLintFailed;

    if (out_ok_path) |ok_p| {
        try cwd.writeFile(io, .{ .sub_path = ok_p, .data = "ok\n" });
    }
}

test "qwen4-air-check: clean single-kernel AIR passes 0-alloca and 0-outlined gates" {
    const clean_ir =
        \\; ModuleID = 'clean.metal'
        \\define void @qs_fus__qwen4_demo(float addrspace(1)* %0) #0 {
        \\  %2 = load float, float addrspace(1)* %0, align 4
        \\  %3 = fadd reassoc nnan ninf nsz arcp afn float %2, 1.000000e+00
        \\  store float %3, float addrspace(1)* %0, align 4
        \\  ret void
        \\}
        \\
    ;
    const s = try auditAirIr(clean_ir, "qs_fus__qwen4_demo", 0, 0, false);
    try std.testing.expect(s.found_kernel_entry);
    try std.testing.expectEqual(@as(usize, 0), s.alloca_count);
    try std.testing.expectEqual(@as(usize, 0), s.outlined_count);
    try std.testing.expectEqual(@as(usize, 1), s.fast_ops);
}

test "qwen4-air-check: red-first mutants catch stack alloca spill, outlined helper, and missing entry" {
    const spill_ir =
        \\define void @qs_fus__qwen4_demo() #0 {
        \\  %1 = alloca [4 x float], align 4
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(error.AllocaBudgetExceeded, auditAirIr(spill_ir, "qs_fus__qwen4_demo", 0, 0, false));

    const outlined_ir =
        \\define void @qs_fus__qwen4_demo() #0 {
        \\  call void @_Z10helper_fnv()
        \\  ret void
        \\}
        \\define internal void @_Z10helper_fnv() #1 {
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(error.OutlinedHelperDetected, auditAirIr(outlined_ir, "qs_fus__qwen4_demo", 0, 0, false));

    const wrong_entry_ir =
        \\define void @qs_fus__other_kernel() #0 {
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(error.MissingKernelEntry, auditAirIr(wrong_entry_ir, "qs_fus__qwen4_demo", 0, 0, false));
}
