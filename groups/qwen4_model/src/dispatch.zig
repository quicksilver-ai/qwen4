// SPDX-License-Identifier: Apache-2.0
//! CBC-validated typed runtime dispatchers for `qwen4_model` composable KGDAG kernels:
//! - `encodePleGatherHost` / `encodePleGatherDevice` (`PleGatherCore`: BF16, HINT4L, HINT4XL)
//! - `encodeDflash2DynConv` (`Dflash2DynConvCore`: Stage 0 & Stage 1)
//! - `encodeDflash2DynConvRmsNorm` (`Dflash2DynConvRmsNormCore`: fused Stage 1 + residual + RMSNorm)
//! - `encodeDflash2TargetTap` (`Dflash2TargetTapCore`: `mean`, `sum`, `stream0`)
//!
//! Zero hidden GPU allocations, zero mid-step drains, direct active-encoder dispatch only.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qwen4_fusion_generated");
const graphs = @import("graphs.zig");
const kernel_hook = @import("kernel_hook.zig");

const op_contract = qs.op_contract;

// Temporary unvalidated-dispatch exemption tracked by https://github.com/quicksilver-ai/qwen4/issues/90.
// All 31 dispatches in this file predate op_contract.validate and construct DispatchTicket directly
// here; #90 replaces bundleTicket with per-kernel contracts + val.ticket() and deletes this helper.
fn bundleTicket(comptime fn_name_z: [:0]const u8) op_contract.DispatchTicket {
    const ids = comptime [_]u64{op_contract.pipelineKernelId(fn_name_z)};
    return .{ .dispatch_ticket_kernels = &ids };
}

inline fn dispatchWithHook(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    kernel_name: []const u8,
    grid: [3]u32,
    tg: [3]u32,
) qs.Error!void {
    kernel_hook.emit(.{
        .kernel = kernel_name,
        .stage = "qwen4_model",
        .grid = grid,
        .tg = tg,
    });
    return enc.launchThreadgroups(ticket, grid, tg);
}

pub const Dflash2DynConvParams = graphs.Dflash2DynConvParams;
pub const Dflash2DynConvRmsNormParams = graphs.Dflash2DynConvRmsNormParams;
pub const Dflash2TargetTapParams = graphs.Dflash2TargetTapParams;

pub const PleRowFormat = enum(u8) {
    bf16 = 0,
    hint4l_g16 = 1,
    hint4xl_g16_m8 = 2,
    q4_g32 = 3,
};

pub const TargetTapMode = enum(u8) {
    mean = 0,
    sum = 1,
    stream0 = 2,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorViolated,
    InvalidShape,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn alignUp32(v: u32) u32 {
    return (v + 31) & ~@as(u32, 31);
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

// ── 1. Zero-Copy GPU PLE N-Gram Table Gather ─────────────────────────────────

pub const PleGatherHostBuffers = struct {
    /// Wrapped resident PLE table as `uint64 [pages, 512]` (keeps <= 32 GiB below u32 element limit).
    table: qs.Tensor,
    /// Unpacked `[total_tokens, ngram_size]` uint32 token window table.
    toks: qs.Tensor,
    /// 80-entry int64 parameter descriptor (`[0]=total_toks, [1]=n_heads, ...`).
    params_i64: qs.Tensor,
    /// Output `[total_tokens, n_heads, dim]` bfloat16 gathered PLE embeddings.
    out: qs.Tensor,
};

pub const PleGatherDeviceBuffers = struct {
    /// Wrapped resident PLE table as `uint64 [pages, 512]`.
    table: qs.Tensor,
    /// Unevaluated device `[B, W]` int32 draft token IDs.
    ids_2d: qs.Tensor,
    /// Per-lane `[B, ngram_size - 1]` uint32 prior history tokens.
    prev_hist: qs.Tensor,
    /// 81-entry int64 parameter descriptor (`[80] = W`).
    params_i64: qs.Tensor,
    /// Output `[B * W, n_heads, dim]` bfloat16 gathered PLE embeddings.
    out: qs.Tensor,
};

pub const PleGatherOptions = struct {
    total_tokens: u32,
    n_heads: u32,
    format: PleRowFormat,
};

fn encodePleHostGraph(
    comptime g: fusion.tree.Graph,
    comptime bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: PleGatherHostBuffers,
    total_tokens: u32,
    n_heads: u32,
) DispatchError!DispatchResult {
    if (total_tokens == 0 or n_heads == 0) return error.InvalidShape;
    if (bufs.table.dtype != .uint64 or bufs.toks.dtype != .uint32 or bufs.params_i64.dtype != .int64 or bufs.out.dtype != .bfloat16) {
        return error.InvalidDType;
    }
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;
    const root = g.single;
    const total_rows = std.math.mul(u32, total_tokens, n_heads) catch return error.InvalidShape;
    const grid = [3]u32{ ceilDiv(total_rows, 4), 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    const ticket = comptime bundleTicket(bundle.fn_name_z);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(bufs.table, comptime bufSlot(root, "table"));
    try enc.setTensorReadOnly(bufs.params_i64, comptime bufSlot(root, "params_i64"));
    try enc.setTensorReadOnly(bufs.toks, comptime bufSlot(root, "toks"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

fn encodePleDeviceGraph(
    comptime g: fusion.tree.Graph,
    comptime bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: PleGatherDeviceBuffers,
    total_tokens: u32,
    n_heads: u32,
) DispatchError!DispatchResult {
    if (total_tokens == 0 or n_heads == 0) return error.InvalidShape;
    if (bufs.table.dtype != .uint64 or bufs.ids_2d.dtype != .int32 or bufs.prev_hist.dtype != .uint32 or bufs.params_i64.dtype != .int64 or bufs.out.dtype != .bfloat16) {
        return error.InvalidDType;
    }
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;
    const root = g.single;
    const total_rows = std.math.mul(u32, total_tokens, n_heads) catch return error.InvalidShape;
    const grid = [3]u32{ ceilDiv(total_rows, 4), 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    const ticket = comptime bundleTicket(bundle.fn_name_z);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(bufs.table, comptime bufSlot(root, "table"));
    try enc.setTensorReadOnly(bufs.params_i64, comptime bufSlot(root, "params_i64"));
    try enc.setTensorReadOnly(bufs.ids_2d, comptime bufSlot(root, "ids_2d"));
    try enc.setTensorReadOnly(bufs.prev_hist, comptime bufSlot(root, "prev_hist"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodePleGatherHost(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: PleGatherHostBuffers,
    opts: PleGatherOptions,
) DispatchError!DispatchResult {
    return switch (opts.format) {
        .bf16 => encodePleHostGraph(graphs.graph_qwen4_ple_gather_host_bf16, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_host_bf16_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_host_bf16_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_host_bf16_metal_math_mode }, dev, cache, enc, bufs, opts.total_tokens, opts.n_heads),
        .hint4l_g16 => encodePleHostGraph(graphs.graph_qwen4_ple_gather_host_hint4l, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_host_hint4l_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_host_hint4l_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_host_hint4l_metal_math_mode }, dev, cache, enc, bufs, opts.total_tokens, opts.n_heads),
        .hint4xl_g16_m8 => encodePleHostGraph(graphs.graph_qwen4_ple_gather_host_hint4xl, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_host_hint4xl_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_host_hint4xl_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_host_hint4xl_metal_math_mode }, dev, cache, enc, bufs, opts.total_tokens, opts.n_heads),
        .q4_g32 => encodePleHostGraph(graphs.graph_qwen4_ple_gather_host_q4_g32, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_host_q4_g32_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_host_q4_g32_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_host_q4_g32_metal_math_mode }, dev, cache, enc, bufs, opts.total_tokens, opts.n_heads),
    };
}

pub fn encodePleGatherDevice(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: PleGatherDeviceBuffers,
    opts: PleGatherOptions,
) DispatchError!DispatchResult {
    return switch (opts.format) {
        .bf16 => encodePleDeviceGraph(graphs.graph_qwen4_ple_gather_dev_bf16, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_dev_bf16_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_dev_bf16_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_dev_bf16_metal_math_mode }, dev, cache, enc, bufs, opts.total_tokens, opts.n_heads),
        .hint4l_g16 => encodePleDeviceGraph(graphs.graph_qwen4_ple_gather_dev_hint4l, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_dev_hint4l_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_dev_hint4l_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_dev_hint4l_metal_math_mode }, dev, cache, enc, bufs, opts.total_tokens, opts.n_heads),
        .hint4xl_g16_m8 => encodePleDeviceGraph(graphs.graph_qwen4_ple_gather_dev_hint4xl, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_dev_hint4xl_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_dev_hint4xl_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_dev_hint4xl_metal_math_mode }, dev, cache, enc, bufs, opts.total_tokens, opts.n_heads),
        .q4_g32 => encodePleDeviceGraph(graphs.graph_qwen4_ple_gather_dev_q4_g32, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_dev_q4_g32_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_dev_q4_g32_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_dev_q4_g32_metal_math_mode }, dev, cache, enc, bufs, opts.total_tokens, opts.n_heads),
    };
}

// ── 2. DFlash2 Grouped Dynamic Conv & Fused RMSNorm ──────────────────────────

pub const Dflash2DynConvBuffers = struct {
    x_in: qs.Tensor,
    base_w: qs.Tensor,
    dyn_flat: qs.Tensor,
    res: ?qs.Tensor,
    y_out: qs.Tensor,
};

pub const Dflash2DynConvOptions = struct {
    b_dim: u32,
    lb_dim: u32,
    h_dim: u32,
    ks_dim: u32,
    gs_dim: u32,
    stage: u32,
};

pub fn encodeDflash2DynConv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Dflash2DynConvBuffers,
    opts: Dflash2DynConvOptions,
) DispatchError!DispatchResult {
    if (opts.b_dim == 0 or opts.lb_dim == 0 or opts.h_dim == 0 or opts.ks_dim == 0 or opts.gs_dim == 0) return error.InvalidShape;
    if ((opts.h_dim % opts.gs_dim) != 0) return error.InvalidShape;
    if (opts.stage > 1) return error.InvalidShape;

    const p: Dflash2DynConvParams = .{
        .b_dim = opts.b_dim,
        .lb_dim = opts.lb_dim,
        .h_dim = opts.h_dim,
        .ks_dim = opts.ks_dim,
        .gs_dim = opts.gs_dim,
        .stage = opts.stage,
    };
    const grid = [3]u32{ ceilDiv(opts.lb_dim * opts.h_dim, 256), opts.b_dim, 1 };
    const tg = [3]u32{ 256, 1, 1 };

    if (opts.stage == 0) {
        const root = graphs.graph_qwen4_dflash2_dyn_conv_stage0.single;
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_dflash2_dyn_conv_stage0_metal_fn,
            .msl_source = fusion_gen.qwen4_dflash2_dyn_conv_stage0_metal_msl,
            .math_mode = fusion_gen.qwen4_dflash2_dyn_conv_stage0_metal_math_mode,
        });
        if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
        const ticket = comptime bundleTicket(fusion_gen.qwen4_dflash2_dyn_conv_stage0_metal_fn);
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(bufs.x_in, comptime bufSlot(root, "x_in"));
        try enc.setTensorReadOnly(bufs.base_w, comptime bufSlot(root, "base_w"));
        try enc.setTensorReadOnly(bufs.dyn_flat, comptime bufSlot(root, "dyn_flat"));
        try enc.setTensor(bufs.y_out, comptime bufSlot(root, "y_out"));
        try enc.setValue(Dflash2DynConvParams, &p, comptime paramsSlot(root));
        try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
        return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
    } else {
        const res = bufs.res orelse return error.InvalidShape;
        const root = graphs.graph_qwen4_dflash2_dyn_conv_stage1.single;
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_dflash2_dyn_conv_stage1_metal_fn,
            .msl_source = fusion_gen.qwen4_dflash2_dyn_conv_stage1_metal_msl,
            .math_mode = fusion_gen.qwen4_dflash2_dyn_conv_stage1_metal_math_mode,
        });
        if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
        const ticket = comptime bundleTicket(fusion_gen.qwen4_dflash2_dyn_conv_stage1_metal_fn);
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(bufs.x_in, comptime bufSlot(root, "x_in"));
        try enc.setTensorReadOnly(bufs.base_w, comptime bufSlot(root, "base_w"));
        try enc.setTensorReadOnly(bufs.dyn_flat, comptime bufSlot(root, "dyn_flat"));
        try enc.setTensorReadOnly(res, comptime bufSlot(root, "res"));
        try enc.setTensor(bufs.y_out, comptime bufSlot(root, "y_out"));
        try enc.setValue(Dflash2DynConvParams, &p, comptime paramsSlot(root));
        try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
        return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
    }
}

pub const Dflash2DynConvRmsNormBuffers = struct {
    x_in: qs.Tensor,
    base_w: qs.Tensor,
    dyn_flat: qs.Tensor,
    res: qs.Tensor,
    norm_w: qs.Tensor,
    res_out: qs.Tensor,
    norm_out: qs.Tensor,
};

pub const Dflash2DynConvRmsNormOptions = struct {
    b_dim: u32,
    lb_dim: u32,
    h_dim: u32,
    ks_dim: u32,
    gs_dim: u32,
    eps: f32,
};

pub fn encodeDflash2DynConvRmsNorm(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Dflash2DynConvRmsNormBuffers,
    opts: Dflash2DynConvRmsNormOptions,
) DispatchError!DispatchResult {
    if (opts.b_dim == 0 or opts.lb_dim == 0 or opts.h_dim == 0 or opts.h_dim > 4096 or opts.ks_dim == 0 or opts.gs_dim == 0) return error.InvalidShape;
    if ((opts.h_dim % opts.gs_dim) != 0) return error.InvalidShape;

    const root = graphs.graph_qwen4_dflash2_dyn_conv_rmsnorm.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_dflash2_dyn_conv_rmsnorm_metal_fn,
        .msl_source = fusion_gen.qwen4_dflash2_dyn_conv_rmsnorm_metal_msl,
        .math_mode = fusion_gen.qwen4_dflash2_dyn_conv_rmsnorm_metal_math_mode,
    });
    const tg_x = alignUp32(ceilDiv(opts.h_dim, 4));
    if (pso.max_tg_threads < tg_x) return error.OccupancyFloorViolated;

    const p: Dflash2DynConvRmsNormParams = .{
        .b_dim = opts.b_dim,
        .lb_dim = opts.lb_dim,
        .h_dim = opts.h_dim,
        .ks_dim = opts.ks_dim,
        .gs_dim = opts.gs_dim,
        .eps_bits = @bitCast(opts.eps),
    };
    const grid = [3]u32{ 1, opts.lb_dim, opts.b_dim };
    const tg = [3]u32{ tg_x, 1, 1 };

    const ticket = comptime bundleTicket(fusion_gen.qwen4_dflash2_dyn_conv_rmsnorm_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(bufs.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(bufs.base_w, comptime bufSlot(root, "base_w"));
    try enc.setTensorReadOnly(bufs.dyn_flat, comptime bufSlot(root, "dyn_flat"));
    try enc.setTensorReadOnly(bufs.res, comptime bufSlot(root, "res"));
    try enc.setTensorReadOnly(bufs.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensor(bufs.res_out, comptime bufSlot(root, "res_out"));
    try enc.setTensor(bufs.norm_out, comptime bufSlot(root, "norm_out"));
    try enc.setValue(Dflash2DynConvRmsNormParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 3. DFlash2 4-Stream HC Target Tap ────────────────────────────────────────

pub const Dflash2TargetTapBuffers = struct {
    h_streams: qs.Tensor,
    tap_out: qs.Tensor,
};

pub const Dflash2TargetTapOptions = struct {
    m_rows: u32,
    hc_count: u32,
    h_dim: u32,
    num_taps: u32,
    tap_idx: u32,
    mode: TargetTapMode,
};

fn encodeTapGraph(
    comptime g: fusion.tree.Graph,
    comptime bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Dflash2TargetTapBuffers,
    opts: Dflash2TargetTapOptions,
) DispatchError!DispatchResult {
    if (opts.m_rows == 0 or opts.hc_count == 0 or opts.h_dim == 0 or opts.num_taps == 0 or opts.tap_idx >= opts.num_taps) {
        return error.InvalidShape;
    }
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const root = g.single;
    const p: Dflash2TargetTapParams = .{
        .m_rows = opts.m_rows,
        .hc_count = opts.hc_count,
        .h_dim = opts.h_dim,
        .num_taps = opts.num_taps,
        .tap_idx = opts.tap_idx,
    };
    const total = std.math.mul(u32, opts.m_rows, opts.h_dim) catch return error.InvalidShape;
    const grid = [3]u32{ ceilDiv(total, 256), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(bundle.fn_name_z);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(bufs.h_streams, comptime bufSlot(root, "h_streams"));
    try enc.setTensor(bufs.tap_out, comptime bufSlot(root, "tap_out"));
    try enc.setValue(Dflash2TargetTapParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeDflash2TargetTap(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Dflash2TargetTapBuffers,
    opts: Dflash2TargetTapOptions,
) DispatchError!DispatchResult {
    return switch (opts.mode) {
        .mean => encodeTapGraph(graphs.graph_qwen4_dflash2_target_tap_mean, .{ .fn_name_z = fusion_gen.qwen4_dflash2_target_tap_mean_metal_fn, .msl_source = fusion_gen.qwen4_dflash2_target_tap_mean_metal_msl, .math_mode = fusion_gen.qwen4_dflash2_target_tap_mean_metal_math_mode }, dev, cache, enc, bufs, opts),
        .sum => encodeTapGraph(graphs.graph_qwen4_dflash2_target_tap_sum, .{ .fn_name_z = fusion_gen.qwen4_dflash2_target_tap_sum_metal_fn, .msl_source = fusion_gen.qwen4_dflash2_target_tap_sum_metal_msl, .math_mode = fusion_gen.qwen4_dflash2_target_tap_sum_metal_math_mode }, dev, cache, enc, bufs, opts),
        .stream0 => encodeTapGraph(graphs.graph_qwen4_dflash2_target_tap_stream0, .{ .fn_name_z = fusion_gen.qwen4_dflash2_target_tap_stream0_metal_fn, .msl_source = fusion_gen.qwen4_dflash2_target_tap_stream0_metal_msl, .math_mode = fusion_gen.qwen4_dflash2_target_tap_stream0_metal_math_mode }, dev, cache, enc, bufs, opts),
    };
}

// ── 4. Deterministic MoE Routing CSR Sort ────────────────────────────────────

pub const MoeRouteSortParams = graphs.MoeRouteSortParams;
pub const GdnConvQkNormParams = graphs.GdnConvQkNormParams;
pub const GdnDecayBetaParams = graphs.GdnDecayBetaParams;

pub const MoeRouteSortSpec = struct {
    r_inds: qs.Tensor,
    r_scores: qs.Tensor,
    expert_offsets: qs.Tensor,
    token_indices: qs.Tensor,
    sorted_weights: qs.Tensor,
    m_tokens: u32,
    topk: u32,
    num_experts: u32,
};

fn encodeMoeRouteSortGraph(
    comptime g: fusion.tree.Graph,
    comptime bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeRouteSortSpec,
) DispatchError!DispatchResult {
    if (spec.m_tokens == 0 or spec.topk == 0 or spec.num_experts == 0 or spec.num_experts > 512) return error.InvalidShape;
    const total = std.math.mul(u32, spec.m_tokens, spec.topk) catch return error.InvalidShape;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const tg_x: u32 = if (total <= 128) 32 else 512;
    if (pso.max_tg_threads < tg_x) return error.OccupancyFloorViolated;
    const root = g.single;
    const p: MoeRouteSortParams = .{
        .m_tokens = spec.m_tokens,
        .topk = spec.topk,
        .num_experts = spec.num_experts,
    };
    const grid = [3]u32{ 1, 1, 1 };
    const tg = [3]u32{ tg_x, 1, 1 };
    const ticket = comptime bundleTicket(bundle.fn_name_z);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.r_inds, comptime bufSlot(root, "r_inds"));
    try enc.setTensorReadOnly(spec.r_scores, comptime bufSlot(root, "r_scores"));
    try enc.setTensor(spec.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensor(spec.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensor(spec.sorted_weights, comptime bufSlot(root, "sorted_weights"));
    try enc.setValue(MoeRouteSortParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeMoeRouteSort(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeRouteSortSpec,
) DispatchError!DispatchResult {
    return switch (spec.r_scores.dtype) {
        .bfloat16 => encodeMoeRouteSortGraph(graphs.graph_qwen4_moe_route_sort_bf16, .{
            .fn_name_z = fusion_gen.qwen4_moe_route_sort_bf16_metal_fn,
            .msl_source = fusion_gen.qwen4_moe_route_sort_bf16_metal_msl,
            .math_mode = fusion_gen.qwen4_moe_route_sort_bf16_metal_math_mode,
        }, dev, cache, enc, spec),
        .float32 => encodeMoeRouteSortGraph(graphs.graph_qwen4_moe_route_sort_f32, .{
            .fn_name_z = fusion_gen.qwen4_moe_route_sort_f32_metal_fn,
            .msl_source = fusion_gen.qwen4_moe_route_sort_f32_metal_msl,
            .math_mode = fusion_gen.qwen4_moe_route_sort_f32_metal_math_mode,
        }, dev, cache, enc, spec),
        else => error.InvalidDType,
    };
}

// ── 4b. MoE routing with stock MLX's result ─────────────────────────────────

pub const MoeRouterTopkMlxSpec = struct {
    /// Router logits `[M, E]` bf16, 1..256 experts.
    logits: qs.Tensor,
    /// Chosen experts `[M * topk]` uint32, ascending by (probability, index) as stock returns them.
    inds: qs.Tensor,
    /// Their scores `[M * topk]` bf16, normalized over the chosen experts.
    scores: qs.Tensor,
    /// 1..16.
    topk: u32,
};

/// Softmax, top-k and normalization of the router logits with the bits, choice and order of stock MLX.
pub fn encodeMoeRouterTopkMlx(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeRouterTopkMlxSpec,
) DispatchError!DispatchResult {
    if (spec.logits.dtype != .bfloat16 or spec.inds.dtype != .uint32 or spec.scores.dtype != .bfloat16) return error.InvalidDType;
    if (!isRowContiguous(spec.logits) or !isRowContiguous(spec.inds) or !isRowContiguous(spec.scores)) return error.InvalidShape;
    if (spec.logits.ndim != 2) return error.InvalidShape;
    const m_rows = try op_contract.checkedPosDimU32(spec.logits.shape[0]);
    const num_e = try op_contract.checkedPosDimU32(spec.logits.shape[1]);
    if (num_e > 256 or spec.topk == 0 or spec.topk > 16 or spec.topk > num_e) return error.InvalidShape;
    const pairs = try op_contract.checkedMulU64(m_rows, spec.topk);
    if (spec.inds.elemCount() != pairs or spec.scores.elemCount() != pairs) return error.InvalidShape;

    const root = graphs.graph_qwen4_moe_router_topk_mlx_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_moe_router_topk_mlx_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_moe_router_topk_mlx_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_moe_router_topk_mlx_bf16_metal_math_mode,
    });
    if (pso.simd_width != 32) return error.OccupancyFloorViolated;
    const p: graphs.MoeRouterTopkMlxParams = .{ .topk = spec.topk, .num_experts = num_e };
    const grid = [3]u32{ 1, m_rows, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_moe_router_topk_mlx_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.logits, comptime bufSlot(root, "logits"));
    try enc.setTensor(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setValue(graphs.MoeRouterTopkMlxParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 5. Fused GDN Pre-Recurrence Preparation ──────────────────────────────────

pub const GdnConvQkNormSpec = struct {
    qkv_in: qs.Tensor,
    conv_w: qs.Tensor,
    conv_state_io: qs.Tensor,
    q_out: qs.Tensor,
    k_out: qs.Tensor,
    v_out: qs.Tensor,
    m_rows: u32,
    hk: u32,
    hv: u32,
    dk: u32,
    conv_k: u32,
    eps: f32,
    /// Optional row stride of `qkv_in` (elements). `0` defaults to `(2 * hk + hv) * dk`.
    qkv_stride: u32 = 0,
};

pub fn encodeGdnConvQkNorm(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnConvQkNormSpec,
) DispatchError!DispatchResult {
    if (spec.m_rows == 0 or spec.hk == 0 or spec.hv == 0 or spec.dk == 0 or spec.dk > 128 or spec.conv_k == 0 or spec.conv_k > 4) {
        return error.InvalidShape;
    }
    const root = graphs.graph_qwen4_gdn_conv_qk_norm_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_gdn_conv_qk_norm_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_gdn_conv_qk_norm_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_gdn_conv_qk_norm_bf16_metal_math_mode,
    });
    const tg_x: u32 = if (spec.dk == 128) 32 else alignUp32(spec.dk);
    if (pso.max_tg_threads < tg_x) return error.OccupancyFloorViolated;
    const p: GdnConvQkNormParams = .{
        .m_rows = spec.m_rows,
        .hk = spec.hk,
        .hv = spec.hv,
        .dk = spec.dk,
        .conv_k = spec.conv_k,
        .eps = spec.eps,
        .qkv_stride = spec.qkv_stride,
    };
    const grid = [3]u32{ 2 * spec.hk + spec.hv, 1, 1 };
    const tg = [3]u32{ tg_x, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_gdn_conv_qk_norm_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.conv_w, comptime bufSlot(root, "conv_w"));
    try enc.setTensor(spec.conv_state_io, comptime bufSlot(root, "conv_state_io"));
    try enc.setTensorReadOnly(spec.qkv_in, comptime bufSlot(root, "qkv_in"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setTensor(spec.k_out, comptime bufSlot(root, "k_out"));
    try enc.setTensor(spec.v_out, comptime bufSlot(root, "v_out"));
    try enc.setValue(GdnConvQkNormParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub const GdnDecayBetaSpec = struct {
    a_in: qs.Tensor,
    b_in: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    g_out: qs.Tensor,
    beta_out: qs.Tensor,
    m_rows: u32,
    hv: u32,
    /// Optional row stride of `a_in` (elements). `0` defaults to `hv`.
    a_stride: u32 = 0,
    /// Optional row stride of `b_in` (elements). `0` defaults to `hv`.
    b_stride: u32 = 0,
    /// Optional column offset into `b_in` per row (e.g. `hv` when reading joined `[m, 2*hv]` `gdn_ab`).
    b_off: u32 = 0,
};

pub fn encodeGdnDecayBeta(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnDecayBetaSpec,
) DispatchError!DispatchResult {
    if (spec.m_rows == 0 or spec.hv == 0) return error.InvalidShape;
    const root = graphs.graph_qwen4_gdn_decay_beta_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_gdn_decay_beta_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_gdn_decay_beta_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_gdn_decay_beta_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: GdnDecayBetaParams = .{
        .m_rows = spec.m_rows,
        .hv = spec.hv,
        .a_stride = spec.a_stride,
        .b_stride = spec.b_stride,
        .b_off = spec.b_off,
    };
    const total = std.math.mul(u32, spec.m_rows, spec.hv) catch return error.InvalidShape;
    const grid = [3]u32{ ceilDiv(total, 256), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_gdn_decay_beta_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.a_in, comptime bufSlot(root, "a_in"));
    try enc.setTensorReadOnly(spec.a_log, comptime bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.b_in, comptime bufSlot(root, "b_in"));
    try enc.setTensor(spec.g_out, comptime bufSlot(root, "g_out"));
    try enc.setTensor(spec.beta_out, comptime bufSlot(root, "beta_out"));
    try enc.setValue(GdnDecayBetaParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeGdnDecayBetaLinear(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnDecayBetaSpec,
) DispatchError!DispatchResult {
    if (spec.m_rows == 0 or spec.hv == 0) return error.InvalidShape;
    if (spec.a_in.dtype != .bfloat16 or spec.b_in.dtype != .bfloat16 or spec.a_log.dtype != .float32 or spec.dt_bias.dtype != .bfloat16) {
        return error.InvalidShape;
    }
    if (spec.g_out.dtype != .float32 or spec.beta_out.dtype != .float32) return error.InvalidShape;
    const root = graphs.graph_qwen4_gdn_decay_beta_linear_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_gdn_decay_beta_linear_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_gdn_decay_beta_linear_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_gdn_decay_beta_linear_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: GdnDecayBetaParams = .{
        .m_rows = spec.m_rows,
        .hv = spec.hv,
        .a_stride = spec.a_stride,
        .b_stride = spec.b_stride,
        .b_off = spec.b_off,
    };
    const total = std.math.mul(u32, spec.m_rows, spec.hv) catch return error.InvalidShape;
    const grid = [3]u32{ ceilDiv(total, 256), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_gdn_decay_beta_linear_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.a_in, comptime bufSlot(root, "a_in"));
    try enc.setTensorReadOnly(spec.a_log, comptime bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.b_in, comptime bufSlot(root, "b_in"));
    try enc.setTensor(spec.g_out, comptime bufSlot(root, "g_out"));
    try enc.setTensor(spec.beta_out, comptime bufSlot(root, "beta_out"));
    try enc.setValue(GdnDecayBetaParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub const GdnStockSpec = struct {
    q_in: qs.Tensor,
    k_in: qs.Tensor,
    v_in: qs.Tensor,
    g_in: qs.Tensor,
    beta_in: qs.Tensor,
    state_io: qs.Tensor,
    y_out: qs.Tensor,
    m_rows: u32,
    hk: u32,
    hv: u32,
};

pub fn encodeGdnStock(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnStockSpec,
) DispatchError!DispatchResult {
    if (spec.m_rows == 0 or spec.hk == 0 or spec.hv == 0 or (spec.hv % spec.hk) != 0) return error.InvalidShape;
    if (spec.q_in.dtype != .bfloat16 or spec.k_in.dtype != .bfloat16 or spec.v_in.dtype != .bfloat16 or spec.y_out.dtype != .bfloat16) {
        return error.InvalidShape;
    }
    if (spec.g_in.dtype != .float32 or spec.beta_in.dtype != .float32) return error.InvalidShape;
    const is_bf16_st = switch (spec.state_io.dtype) {
        .bfloat16 => true,
        .float32 => false,
        else => return error.InvalidShape,
    };
    const p: graphs.GdnStockParams = .{
        .m_rows = spec.m_rows,
        .hk = spec.hk,
        .hv = spec.hv,
    };
    const grid = [3]u32{ 1, 32, spec.hv };
    const tg = [3]u32{ 128, 1, 1 };
    if (is_bf16_st) {
        const root = graphs.graph_qwen4_gdn_stock_bf16.single;
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_gdn_stock_bf16_metal_fn,
            .msl_source = fusion_gen.qwen4_gdn_stock_bf16_metal_msl,
            .math_mode = fusion_gen.qwen4_gdn_stock_bf16_metal_math_mode,
        });
        if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;
        const ticket = comptime bundleTicket(fusion_gen.qwen4_gdn_stock_bf16_metal_fn);
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(spec.q_in, comptime bufSlot(root, "q_in"));
        try enc.setTensorReadOnly(spec.k_in, comptime bufSlot(root, "k_in"));
        try enc.setTensorReadOnly(spec.v_in, comptime bufSlot(root, "v_in"));
        try enc.setTensorReadOnly(spec.g_in, comptime bufSlot(root, "g_in"));
        try enc.setTensorReadOnly(spec.beta_in, comptime bufSlot(root, "beta_in"));
        try enc.setTensor(spec.state_io, comptime bufSlot(root, "state_io"));
        try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
        try enc.setValue(graphs.GdnStockParams, &p, comptime paramsSlot(root));
        try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
        return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
    } else {
        const root = graphs.graph_qwen4_gdn_stock_f32.single;
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_gdn_stock_f32_metal_fn,
            .msl_source = fusion_gen.qwen4_gdn_stock_f32_metal_msl,
            .math_mode = fusion_gen.qwen4_gdn_stock_f32_metal_math_mode,
        });
        if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;
        const ticket = comptime bundleTicket(fusion_gen.qwen4_gdn_stock_f32_metal_fn);
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(spec.q_in, comptime bufSlot(root, "q_in"));
        try enc.setTensorReadOnly(spec.k_in, comptime bufSlot(root, "k_in"));
        try enc.setTensorReadOnly(spec.v_in, comptime bufSlot(root, "v_in"));
        try enc.setTensorReadOnly(spec.g_in, comptime bufSlot(root, "g_in"));
        try enc.setTensorReadOnly(spec.beta_in, comptime bufSlot(root, "beta_in"));
        try enc.setTensor(spec.state_io, comptime bufSlot(root, "state_io"));
        try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
        try enc.setValue(graphs.GdnStockParams, &p, comptime paramsSlot(root));
        try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
        return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
    }
}

// ── 6. Qwen4 PLE Signed-Sqrt-Sigmoid Gate ────────────────────────────────────

pub const PleGateSigSpec = struct {
    gate_sum: qs.Tensor,
    g_sig_out: qs.Tensor,
    inv_sqrt_h: f32,
};

pub fn encodePleGateSig(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleGateSigSpec,
) DispatchError!DispatchResult {
    if (spec.gate_sum.dtype != .bfloat16 or spec.g_sig_out.dtype != .bfloat16) return error.InvalidShape;
    const count: u32 = std.math.cast(u32, spec.gate_sum.elemCount()) orelse return error.InvalidShape;
    if (count == 0 or spec.g_sig_out.elemCount() != spec.gate_sum.elemCount()) return error.InvalidShape;
    const root = graphs.graph_qwen4_ple_gate_sig_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_ple_gate_sig_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_ple_gate_sig_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_ple_gate_sig_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: graphs.PleGateSigParams = .{
        .count = count,
        .inv_sqrt_h = spec.inv_sqrt_h,
    };
    const grid = [3]u32{ ceilDiv(count, 256), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_ple_gate_sig_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.gate_sum, comptime bufSlot(root, "gate_sum"));
    try enc.setTensor(spec.g_sig_out, comptime bufSlot(root, "g_sig_out"));
    try enc.setValue(graphs.PleGateSigParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 7. Single-Pass Vectorized Joined Q/K/V/IdxQK Split ───────────────────────

pub const QkviSplitSpec = struct {
    /// `[M, 9856]` bf16 (`q_proj(8192) | k_proj(512) | v_proj(512) | idx_qk(640)`), 16-byte aligned.
    qkvi: qs.Tensor,
    /// `[M, 16, 256]` bf16, 16-byte aligned.
    q_raw: qs.Tensor,
    /// `[M, 16, 256]` bf16, 16-byte aligned.
    q_gate: qs.Tensor,
    /// `[M, 2, 256]` bf16, 16-byte aligned.
    k_raw: qs.Tensor,
    /// `[M, 2, 256]` bf16, 16-byte aligned.
    v_raw: qs.Tensor,
    /// `[M, 640]` bf16, 16-byte aligned.
    qsa_qk_raw: qs.Tensor,
    /// `[M, 128]` bf16, 16-byte aligned.
    qsa_k_raw: qs.Tensor,
    m_rows: u32,
};

pub fn encodeQkviSplit(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QkviSplitSpec,
) DispatchError!DispatchResult {
    if (spec.m_rows == 0) return error.InvalidShape;
    if (spec.qkvi.dtype != .bfloat16 or spec.q_raw.dtype != .bfloat16 or spec.q_gate.dtype != .bfloat16 or
        spec.k_raw.dtype != .bfloat16 or spec.v_raw.dtype != .bfloat16 or
        spec.qsa_qk_raw.dtype != .bfloat16 or spec.qsa_k_raw.dtype != .bfloat16)
        return error.InvalidShape;
    const m_u64: u64 = spec.m_rows;
    if (spec.qkvi.elemCount() != m_u64 * 9856 or
        spec.q_raw.elemCount() != m_u64 * 4096 or spec.q_gate.elemCount() != m_u64 * 4096 or
        spec.k_raw.elemCount() != m_u64 * 512 or spec.v_raw.elemCount() != m_u64 * 512 or
        spec.qsa_qk_raw.elemCount() != m_u64 * 640 or spec.qsa_k_raw.elemCount() != m_u64 * 128)
        return error.InvalidShape;
    if ((spec.qkvi.byteOffset() | spec.q_raw.byteOffset() | spec.q_gate.byteOffset() |
        spec.k_raw.byteOffset() | spec.v_raw.byteOffset() |
        spec.qsa_qk_raw.byteOffset() | spec.qsa_k_raw.byteOffset()) & 15 != 0)
        return error.InvalidShape;

    const root = graphs.graph_qwen4_qkvi_split_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_qkvi_split_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_qkvi_split_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_qkvi_split_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: graphs.QkviSplitParams = .{ .m_rows = spec.m_rows };
    const grid = [3]u32{ 5, spec.m_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_qkvi_split_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.qkvi, comptime bufSlot(root, "qkvi"));
    try enc.setTensor(spec.q_raw, comptime bufSlot(root, "q_raw"));
    try enc.setTensor(spec.q_gate, comptime bufSlot(root, "q_gate"));
    try enc.setTensor(spec.k_raw, comptime bufSlot(root, "k_raw"));
    try enc.setTensor(spec.v_raw, comptime bufSlot(root, "v_raw"));
    try enc.setTensor(spec.qsa_qk_raw, comptime bufSlot(root, "qsa_qk_raw"));
    try enc.setTensor(spec.qsa_k_raw, comptime bufSlot(root, "qsa_k_raw"));
    try enc.setValue(graphs.QkviSplitParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 8. HINT4L G16-U64 -> INT8 Load-Time Unpack ───────────────────────────────

pub const Hint4lUnpackG16U64Spec = struct {
    /// Packed 4-bit weights `[E, N, K / 2]` or `[total_rows, K / 2]` uint8, 8-byte aligned.
    w_pack: qs.Tensor,
    /// Packed 4-bit micro-scales `[E, N, K / 256]` or `[total_rows, K / 256]` uint64.
    m_scales: qs.Tensor,
    /// Output unpacked `[E, N, K]` or `[total_rows, K]` int8, 16-byte aligned.
    q_out: qs.Tensor,
    total_rows: u32,
    k_dim: u32,
    /// Optional cap on launched threadgroups for persistent grid-stride co-scheduling (`0` = full grid).
    max_tgs: u32 = 0,
};

pub fn encodeHint4lUnpackG16U64(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lUnpackG16U64Spec,
) DispatchError!DispatchResult {
    if (spec.total_rows == 0 or spec.k_dim < 256 or (spec.k_dim % 256) != 0) return error.InvalidShape;
    if (spec.w_pack.dtype != .uint8 or spec.m_scales.dtype != .uint64 or spec.q_out.dtype != .int8) return error.InvalidShape;
    const rows_u64: u64 = spec.total_rows;
    const k_u64: u64 = spec.k_dim;
    if (spec.w_pack.elemCount() != rows_u64 * (k_u64 / 2) or
        spec.m_scales.elemCount() != rows_u64 * (k_u64 / 256) or
        spec.q_out.elemCount() != rows_u64 * k_u64)
        return error.InvalidShape;
    if ((spec.w_pack.byteOffset() & 7) != 0 or (spec.m_scales.byteOffset() & 7) != 0 or (spec.q_out.byteOffset() & 15) != 0) return error.InvalidShape;

    const root = graphs.graph_qwen4_hint4l_unpack_g16_u64.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_hint4l_unpack_g16_u64_metal_fn,
        .msl_source = fusion_gen.qwen4_hint4l_unpack_g16_u64_metal_msl,
        .math_mode = fusion_gen.qwen4_hint4l_unpack_g16_u64_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const total_chunks16: u64 = rows_u64 * (k_u64 / 16);
    const chunks_per_tg: u64 = 256 * 32;
    const total_blocks: u32 = std.math.cast(u32, (total_chunks16 + chunks_per_tg - 1) / chunks_per_tg) orelse return error.InvalidShape;
    const grid_x: u32 = if (spec.max_tgs > 0) @min(total_blocks, spec.max_tgs) else total_blocks;
    const p: graphs.Hint4lUnpackG16U64Params = .{
        .total_rows = spec.total_rows,
        .k_dim = spec.k_dim,
        .grid_blocks = grid_x,
    };
    const grid = [3]u32{ grid_x, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_hint4l_unpack_g16_u64_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.w_pack, comptime bufSlot(root, "w_pack"));
    try enc.setTensorReadOnly(spec.m_scales, comptime bufSlot(root, "m_scales"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(graphs.Hint4lUnpackG16U64Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 9. GPU 16 KiB Page-Table Prefault ────────────────────────────────────────

pub const GpuPrefaultPagesSpec = struct {
    /// Read-only view over the arena buffer to prefault (`num_pages` 16 KiB pages, 4-byte aligned).
    src_u32: qs.Tensor,
    /// Scratch sink `[grid_x * 8] uint32` (`>= ceil(num_pages / 256) * 8` u32s).
    out_sink: qs.Tensor,
    /// Number of 16 KiB pages to touch (`>= 1`).
    num_pages: u32,
};

pub fn encodeGpuPrefaultPages(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GpuPrefaultPagesSpec,
) DispatchError!DispatchResult {
    if (spec.num_pages == 0) return error.InvalidShape;
    if (spec.src_u32.dtype != .uint32 or spec.out_sink.dtype != .uint32) return error.InvalidShape;
    if ((spec.src_u32.byteOffset() & 3) != 0 or (spec.out_sink.byteOffset() & 3) != 0) return error.InvalidShape;
    const grid_x: u32 = (spec.num_pages + 255) / 256;
    if (spec.out_sink.elemCount() < @as(u64, grid_x) * 8) return error.InvalidShape;

    const root = graphs.graph_qwen4_gpu_prefault_pages_u32.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_gpu_prefault_pages_u32_metal_fn,
        .msl_source = fusion_gen.qwen4_gpu_prefault_pages_u32_metal_msl,
        .math_mode = fusion_gen.qwen4_gpu_prefault_pages_u32_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: graphs.GpuPrefaultPagesParams = .{ .num_pages = spec.num_pages };
    const grid = [3]u32{ grid_x, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_gpu_prefault_pages_u32_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.src_u32, comptime bufSlot(root, "src_u32"));
    try enc.setTensor(spec.out_sink, comptime bufSlot(root, "out_sink"));
    try enc.setValue(graphs.GpuPrefaultPagesParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub const RopeInvFreqF32Spec = struct {
    /// Output `[half_dim] float32` (`half_dim >= 1`).
    out_f32: qs.Tensor,
    /// RoPE base theta (e.g. `10_000_000.0`).
    theta: f32,
};

/// Populates `inv_freq[i] = 1.0f / precise::pow(theta, (2*i)/(2*half_dim))` on GPU
/// (bit-identical to Stock MLX 0.33.0's `1.0 / (base ** (mx.arange(0, dim, 2, float32) / dim))`).
pub fn encodeRopeInvFreqF32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RopeInvFreqF32Spec,
) DispatchError!DispatchResult {
    if (spec.out_f32.dtype != .float32 or spec.out_f32.ndim != 1 or spec.out_f32.shape[0] <= 0) return error.InvalidShape;
    if (!isRowContiguous(spec.out_f32)) return error.InvalidShape;
    const half_dim: u32 = @intCast(spec.out_f32.shape[0]);
    const root = graphs.graph_qwen4_rope_inv_freq_f32.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_rope_inv_freq_f32_metal_fn,
        .msl_source = fusion_gen.qwen4_rope_inv_freq_f32_metal_msl,
        .math_mode = fusion_gen.qwen4_rope_inv_freq_f32_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;
    const p: graphs.RopeInvFreqF32Params = .{
        .half_dim = half_dim,
        .theta_bits = @bitCast(spec.theta),
    };
    const grid = [3]u32{ (half_dim + 31) / 32, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_rope_inv_freq_f32_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(spec.out_f32, comptime bufSlot(root, "out_f32"));
    try enc.setValue(graphs.RopeInvFreqF32Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

fn isRowContiguous(t: qs.Tensor) bool {
    if (t.ndim == 0 or t.ndim > 8) return false;
    var expected: i64 = 1;
    var di: usize = t.ndim;
    while (di > 0) {
        di -= 1;
        if (t.shape[di] <= 0) return false;
        if (t.shape[di] > 1 and t.strides[di] != expected) return false;
        expected = std.math.mul(i64, expected, t.shape[di]) catch return false;
    }
    return true;
}

// ── 10. Load-Time BF16 -> Affine Q4-G64 Quantizer ────────────────────────────

pub const QuantBf16ToQ4G64Spec = struct {
    /// Contiguous 2D `[rows, K]` or 3D `[E, N, K]` bfloat16 (`K >= 64`, `K % 64 == 0`).
    x_in: qs.Tensor,
    /// Output packed Q4 weights `[rows, K/8]` or `[E, N, K/8]` uint32.
    w_q: qs.Tensor,
    /// Output group scales `[rows, K/64]` or `[E, N, K/64]` bfloat16.
    scales: qs.Tensor,
    /// Output group biases `[rows, K/64]` or `[E, N, K/64]` bfloat16.
    biases: qs.Tensor,
};

pub fn encodeQuantBf16ToQ4G64(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantBf16ToQ4G64Spec,
) DispatchError!DispatchResult {
    if (spec.x_in.dtype != .bfloat16 or spec.w_q.dtype != .uint32 or
        spec.scales.dtype != .bfloat16 or spec.biases.dtype != .bfloat16)
        return error.InvalidDType;
    if (!isRowContiguous(spec.x_in) or !isRowContiguous(spec.w_q) or
        !isRowContiguous(spec.scales) or !isRowContiguous(spec.biases))
        return error.InvalidShape;
    if (spec.x_in.ndim != 2 and spec.x_in.ndim != 3) return error.InvalidShape;
    if (spec.w_q.ndim != spec.x_in.ndim or spec.scales.ndim != spec.x_in.ndim or spec.biases.ndim != spec.x_in.ndim)
        return error.InvalidShape;

    const last: usize = spec.x_in.ndim - 1;
    var rows_u64: u64 = 1;
    for (0..last) |d| {
        const dim = spec.x_in.shape[d];
        if (dim <= 0) return error.InvalidShape;
        if (spec.w_q.shape[d] != dim or spec.scales.shape[d] != dim or spec.biases.shape[d] != dim)
            return error.InvalidShape;
        rows_u64 = std.math.mul(u64, rows_u64, @intCast(dim)) catch return error.InvalidShape;
    }
    const k_i32 = spec.x_in.shape[last];
    if (k_i32 < 64 or @rem(k_i32, 64) != 0) return error.InvalidShape;
    const k_u64: u64 = @intCast(k_i32);
    if (@as(u64, @intCast(spec.w_q.shape[last])) != k_u64 / 8 or
        @as(u64, @intCast(spec.scales.shape[last])) != k_u64 / 64 or
        @as(u64, @intCast(spec.biases.shape[last])) != k_u64 / 64)
        return error.InvalidShape;

    const total_groups_u64 = std.math.mul(u64, rows_u64, k_u64 / 64) catch return error.InvalidShape;
    const total_groups: u32 = std.math.cast(u32, total_groups_u64) orelse return error.InvalidShape;
    if (total_groups == 0) return error.InvalidShape;

    const root = graphs.graph_qwen4_quant_bf16_to_q4_g64.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_quant_bf16_to_q4_g64_metal_fn,
        .msl_source = fusion_gen.qwen4_quant_bf16_to_q4_g64_metal_msl,
        .math_mode = fusion_gen.qwen4_quant_bf16_to_q4_g64_metal_math_mode,
    });
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;

    const p: graphs.QuantBf16ToQ4G64Params = .{ .total_groups = total_groups };
    const grid = [3]u32{ ceilDiv(total_groups, 4), 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_quant_bf16_to_q4_g64_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensor(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensor(spec.scales, comptime bufSlot(root, "scales"));
    try enc.setTensor(spec.biases, comptime bufSlot(root, "biases"));
    try enc.setValue(graphs.QuantBf16ToQ4G64Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 11. Affine Q4-G64 M=1 MoE Decode (Stage 1 SwiGLU & Stage 2 Sum+Shared) ──

pub const Q4G64MoeDecodeS1SwigluSpec = struct {
    /// Input activation `[1, H]` bfloat16.
    x_in: qs.Tensor,
    /// Packed gate+up weights `[E, 2*I, H/8]` uint32.
    w_q: qs.Tensor,
    /// Group scales `[E, 2*I, H/64]` bfloat16.
    scales: qs.Tensor,
    /// Group biases `[E, 2*I, H/64]` bfloat16.
    biases: qs.Tensor,
    /// Selected expert indices `[topk]` (or `[1, topk]`) uint32.
    inds: qs.Tensor,
    /// Output SwiGLU activations `[topk, I]` bfloat16.
    act_out: qs.Tensor,
};

pub fn buildQ4G64MoeDecodeS1FnConstants(e_dim: u32, i_dim: u32, h_dim: u32, topk: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_qwen4_q4_g64_moe_decode_s1_swiglu.single;
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "e_dim", &fc, e_dim);
    try fusion.params.putFnConst(root, "i_dim", &fc, i_dim);
    try fusion.params.putFnConst(root, "h_dim", &fc, h_dim);
    try fusion.params.putFnConst(root, "topk", &fc, topk);
    return fc;
}

/// Pre-compiles and caches the `(e_dim, i_dim, h_dim, topk)`-specialized
/// `Q4G64MoeDecodeS1SwigluCore` Metal pipeline at model load.
pub fn prewarmQ4G64MoeDecodeS1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    e_dim: u32,
    i_dim: u32,
    h_dim: u32,
    topk: u32,
) DispatchError!qs.Pipeline {
    if (e_dim == 0 or i_dim == 0 or h_dim < 64 or (h_dim % 64) != 0 or topk == 0) return error.InvalidShape;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_fn,
        .msl_source = fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_msl,
        .math_mode = fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_math_mode,
    };
    const fc = try buildQ4G64MoeDecodeS1FnConstants(e_dim, i_dim, h_dim, topk);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    return pso;
}

fn encodeQ4G64MoeDecodeS1SwigluImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4G64MoeDecodeS1SwigluSpec,
) DispatchError!DispatchResult {
    if (spec.x_in.dtype != .bfloat16 or spec.w_q.dtype != .uint32 or
        spec.scales.dtype != .bfloat16 or spec.biases.dtype != .bfloat16 or
        spec.inds.dtype != .uint32 or spec.act_out.dtype != .bfloat16)
        return error.InvalidDType;
    if (!isRowContiguous(spec.x_in) or !isRowContiguous(spec.w_q) or
        !isRowContiguous(spec.scales) or !isRowContiguous(spec.biases) or
        !isRowContiguous(spec.inds) or !isRowContiguous(spec.act_out))
        return error.InvalidShape;

    if (spec.x_in.ndim != 2 or spec.x_in.shape[0] != 1) return error.InvalidShape;
    if (spec.w_q.ndim != 3 or spec.scales.ndim != 3 or spec.biases.ndim != 3) return error.InvalidShape;
    if (spec.act_out.ndim != 2) return error.InvalidShape;

    const h_i32 = spec.x_in.shape[1];
    if (h_i32 < 64 or @rem(h_i32, 64) != 0) return error.InvalidShape;
    const e_i32 = spec.w_q.shape[0];
    const two_i = spec.w_q.shape[1];
    const topk_i32 = spec.act_out.shape[0];
    const i_i32 = spec.act_out.shape[1];
    if (e_i32 <= 0 or i_i32 <= 0 or topk_i32 <= 0) return error.InvalidShape;
    if (two_i != i_i32 * 2) return error.InvalidShape;
    if (spec.w_q.shape[2] != @divExact(h_i32, 8)) return error.InvalidShape;
    if (spec.scales.shape[0] != e_i32 or spec.scales.shape[1] != two_i or spec.scales.shape[2] != @divExact(h_i32, 64))
        return error.InvalidShape;
    if (spec.biases.shape[0] != e_i32 or spec.biases.shape[1] != two_i or spec.biases.shape[2] != @divExact(h_i32, 64))
        return error.InvalidShape;
    const inds_ok = (spec.inds.ndim == 1 and spec.inds.shape[0] == topk_i32) or
        (spec.inds.ndim == 2 and spec.inds.shape[0] == 1 and spec.inds.shape[1] == topk_i32);
    if (!inds_ok) return error.InvalidShape;

    const e_dim: u32 = @intCast(e_i32);
    const i_dim: u32 = @intCast(i_i32);
    const h_dim: u32 = @intCast(h_i32);
    const topk: u32 = @intCast(topk_i32);

    const root = graphs.graph_qwen4_q4_g64_moe_decode_s1_swiglu.single;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_fn,
        .msl_source = fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_msl,
        .math_mode = fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_math_mode,
    };
    const p: graphs.Q4G64MoeDecodeS1Params = .{
        .e_dim = e_dim,
        .i_dim = i_dim,
        .h_dim = h_dim,
        .topk = topk,
    };
    const grid = [3]u32{ ceilDiv(i_dim, 8), topk, 1 };
    const tg = [3]u32{ 64, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_fn);
    const pso = if (comptime require_fc) blk: {
        const fc = try buildQ4G64MoeDecodeS1FnConstants(e_dim, i_dim, h_dim, topk);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, ticket, bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(ticket, pso_rt);
        try enc.setValue(graphs.Q4G64MoeDecodeS1Params, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.scales, comptime bufSlot(root, "scales"));
    try enc.setTensorReadOnly(spec.biases, comptime bufSlot(root, "biases"));
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.act_out, comptime bufSlot(root, "act_out"));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeQ4G64MoeDecodeS1Swiglu(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4G64MoeDecodeS1SwigluSpec,
) DispatchError!DispatchResult {
    return encodeQ4G64MoeDecodeS1SwigluImpl(false, dev, cache, enc, spec);
}

/// Fail-closed specialized M=1 Q4-G64 MoE Stage-1 dispatch. Requires `prewarmQ4G64MoeDecodeS1Fc`
/// to have been called at model load; never falls back to runtime Params or compiles at request time.
pub fn encodeQ4G64MoeDecodeS1SwigluFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4G64MoeDecodeS1SwigluSpec,
) DispatchError!DispatchResult {
    return encodeQ4G64MoeDecodeS1SwigluImpl(true, dev, cache, enc, spec);
}

pub const Q4G64MoeDecodeS2SumSharedSpec = struct {
    /// Input SwiGLU activations `[topk, I]` bfloat16.
    act_in: qs.Tensor,
    /// Packed down weights `[E, H, I/8]` uint32.
    w_q: qs.Tensor,
    /// Group scales `[E, H, I/64]` bfloat16.
    scales: qs.Tensor,
    /// Group biases `[E, H, I/64]` bfloat16.
    biases: qs.Tensor,
    /// Selected expert indices `[topk]` (or `[1, topk]`) uint32.
    inds: qs.Tensor,
    /// Routing scores `[topk]` (or `[1, topk]`) bfloat16.
    scores: qs.Tensor,
    /// Shared expert down projection output `[1, H]` bfloat16.
    sh_down: qs.Tensor,
    /// Shared expert gate scalar logit `[1]` (or `[1, 1]`) bfloat16.
    sg_logit: qs.Tensor,
    /// Combined MoE + shared output `[1, H]` bfloat16.
    y_out: qs.Tensor,
};

pub fn buildQ4G64MoeDecodeS2FnConstants(e_dim: u32, h_dim: u32, i_dim: u32, topk: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_qwen4_q4_g64_moe_decode_s2_sum_shared.single;
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "e_dim", &fc, e_dim);
    try fusion.params.putFnConst(root, "h_dim", &fc, h_dim);
    try fusion.params.putFnConst(root, "i_dim", &fc, i_dim);
    try fusion.params.putFnConst(root, "topk", &fc, topk);
    return fc;
}

/// Pre-compiles and caches the `(e_dim, h_dim, i_dim, topk)`-specialized
/// `Q4G64MoeDecodeS2SumSharedCore` Metal pipeline at model load.
pub fn prewarmQ4G64MoeDecodeS2Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    e_dim: u32,
    h_dim: u32,
    i_dim: u32,
    topk: u32,
) DispatchError!qs.Pipeline {
    if (e_dim == 0 or h_dim == 0 or i_dim < 64 or (i_dim % 64) != 0 or topk == 0) return error.InvalidShape;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_fn,
        .msl_source = fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_msl,
        .math_mode = fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_math_mode,
    };
    const fc = try buildQ4G64MoeDecodeS2FnConstants(e_dim, h_dim, i_dim, topk);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    return pso;
}

fn encodeQ4G64MoeDecodeS2SumSharedImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4G64MoeDecodeS2SumSharedSpec,
) DispatchError!DispatchResult {
    if (spec.act_in.dtype != .bfloat16 or spec.w_q.dtype != .uint32 or
        spec.scales.dtype != .bfloat16 or spec.biases.dtype != .bfloat16 or
        spec.inds.dtype != .uint32 or spec.scores.dtype != .bfloat16 or
        spec.sh_down.dtype != .bfloat16 or spec.sg_logit.dtype != .bfloat16 or
        spec.y_out.dtype != .bfloat16)
        return error.InvalidDType;
    if (!isRowContiguous(spec.act_in) or !isRowContiguous(spec.w_q) or
        !isRowContiguous(spec.scales) or !isRowContiguous(spec.biases) or
        !isRowContiguous(spec.inds) or !isRowContiguous(spec.scores) or
        !isRowContiguous(spec.sh_down) or !isRowContiguous(spec.sg_logit) or
        !isRowContiguous(spec.y_out))
        return error.InvalidShape;

    if (spec.act_in.ndim != 2) return error.InvalidShape;
    if (spec.w_q.ndim != 3 or spec.scales.ndim != 3 or spec.biases.ndim != 3) return error.InvalidShape;
    if (spec.y_out.ndim != 2 or spec.y_out.shape[0] != 1) return error.InvalidShape;

    const topk_i32 = spec.act_in.shape[0];
    const i_i32 = spec.act_in.shape[1];
    const e_i32 = spec.w_q.shape[0];
    const h_i32 = spec.w_q.shape[1];
    if (e_i32 <= 0 or h_i32 <= 0 or topk_i32 <= 0) return error.InvalidShape;
    if (i_i32 < 64 or @rem(i_i32, 64) != 0) return error.InvalidShape;
    if (spec.w_q.shape[2] != @divExact(i_i32, 8)) return error.InvalidShape;
    if (spec.scales.shape[0] != e_i32 or spec.scales.shape[1] != h_i32 or spec.scales.shape[2] != @divExact(i_i32, 64))
        return error.InvalidShape;
    if (spec.biases.shape[0] != e_i32 or spec.biases.shape[1] != h_i32 or spec.biases.shape[2] != @divExact(i_i32, 64))
        return error.InvalidShape;
    if (spec.y_out.shape[1] != h_i32) return error.InvalidShape;
    const inds_ok = (spec.inds.ndim == 1 and spec.inds.shape[0] == topk_i32) or
        (spec.inds.ndim == 2 and spec.inds.shape[0] == 1 and spec.inds.shape[1] == topk_i32);
    const scores_ok = (spec.scores.ndim == 1 and spec.scores.shape[0] == topk_i32) or
        (spec.scores.ndim == 2 and spec.scores.shape[0] == 1 and spec.scores.shape[1] == topk_i32);
    const sh_ok = (spec.sh_down.ndim == 2 and spec.sh_down.shape[0] == 1 and spec.sh_down.shape[1] == h_i32) or
        (spec.sh_down.ndim == 1 and spec.sh_down.shape[0] == h_i32);
    if (!inds_ok or !scores_ok or !sh_ok or spec.sg_logit.elemCount() != 1) return error.InvalidShape;

    const e_dim: u32 = @intCast(e_i32);
    const h_dim: u32 = @intCast(h_i32);
    const i_dim: u32 = @intCast(i_i32);
    const topk: u32 = @intCast(topk_i32);

    const root = graphs.graph_qwen4_q4_g64_moe_decode_s2_sum_shared.single;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_fn,
        .msl_source = fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_msl,
        .math_mode = fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_math_mode,
    };
    const p: graphs.Q4G64MoeDecodeS2Params = .{
        .e_dim = e_dim,
        .h_dim = h_dim,
        .i_dim = i_dim,
        .topk = topk,
    };
    const grid = [3]u32{ ceilDiv(h_dim, 8), 1, 1 };
    const tg = [3]u32{ 64, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_fn);
    const pso = if (comptime require_fc) blk: {
        const fc = try buildQ4G64MoeDecodeS2FnConstants(e_dim, h_dim, i_dim, topk);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, ticket, bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(ticket, pso_rt);
        try enc.setValue(graphs.Q4G64MoeDecodeS2Params, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.act_in, comptime bufSlot(root, "act_in"));
    try enc.setTensorReadOnly(spec.scales, comptime bufSlot(root, "scales"));
    try enc.setTensorReadOnly(spec.biases, comptime bufSlot(root, "biases"));
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensorReadOnly(spec.sh_down, comptime bufSlot(root, "sh_down"));
    try enc.setTensorReadOnly(spec.sg_logit, comptime bufSlot(root, "sg_logit"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeQ4G64MoeDecodeS2SumShared(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4G64MoeDecodeS2SumSharedSpec,
) DispatchError!DispatchResult {
    return encodeQ4G64MoeDecodeS2SumSharedImpl(false, dev, cache, enc, spec);
}

/// Fail-closed specialized M=1 Q4-G64 MoE Stage-2 dispatch. Requires `prewarmQ4G64MoeDecodeS2Fc`
/// to have been called at model load; never falls back to runtime Params or compiles at request time.
pub fn encodeQ4G64MoeDecodeS2SumSharedFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4G64MoeDecodeS2SumSharedSpec,
) DispatchError!DispatchResult {
    return encodeQ4G64MoeDecodeS2SumSharedImpl(true, dev, cache, enc, spec);
}

// ── 12. Two-Stage Deterministic F32 Argmax + Non-Finite Detector ─────────────

pub const ArgmaxFiniteF32Stage1Spec = struct {
    /// Input logits `[M, V]` float32.
    logits: qs.Tensor,
    /// Scratch partial max values `[>= M, 64]` float32.
    part_val: qs.Tensor,
    /// Scratch partial max indices `[>= M, 64]` int32.
    part_idx: qs.Tensor,
    /// Monotone non-finite flag `[>= 1]` uint32 (set to `1u` on any NaN / +/-Inf; never cleared).
    nonfinite_flag: qs.Tensor,
    /// Optional `[>= V]` uint8/bool_ suppression mask (`!= 0` = suppressed, skipped from argmax & finite check).
    suppress_mask: ?qs.Tensor = null,
};

pub fn encodeArgmaxFiniteF32Stage1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ArgmaxFiniteF32Stage1Spec,
) DispatchError!DispatchResult {
    if (spec.logits.dtype != .float32 or spec.part_val.dtype != .float32 or
        spec.part_idx.dtype != .int32 or spec.nonfinite_flag.dtype != .uint32)
        return error.InvalidDType;
    if (!isRowContiguous(spec.logits) or !isRowContiguous(spec.part_val) or
        !isRowContiguous(spec.part_idx) or !isRowContiguous(spec.nonfinite_flag))
        return error.InvalidShape;
    if (spec.logits.ndim != 2) return error.InvalidShape;

    const m_i32 = spec.logits.shape[0];
    const v_i32 = spec.logits.shape[1];
    if (m_i32 <= 0 or v_i32 <= 0) return error.InvalidShape;
    const m_rows: u32 = @intCast(m_i32);
    const vocab: u32 = @intCast(v_i32);

    if (spec.suppress_mask) |sm| {
        if (sm.dtype != .uint8 and sm.dtype != .bool_) return error.InvalidDType;
        if (!isRowContiguous(sm) or sm.elemCount() < vocab) return error.InvalidShape;
    }

    const pv_ok = (spec.part_val.ndim == 2 and spec.part_val.shape[0] >= m_i32 and spec.part_val.shape[1] == 64) or
        (spec.part_val.ndim == 1 and spec.part_val.elemCount() >= @as(u64, m_rows) * 64);
    const pi_ok = (spec.part_idx.ndim == 2 and spec.part_idx.shape[0] >= m_i32 and spec.part_idx.shape[1] == 64) or
        (spec.part_idx.ndim == 1 and spec.part_idx.elemCount() >= @as(u64, m_rows) * 64);
    if (!pv_ok or !pi_ok) return error.InvalidShape;
    if (spec.nonfinite_flag.elemCount() < 1) return error.InvalidShape;

    const root1 = graphs.graph_qwen4_argmax_finite_f32_stage1.single;
    const pso1 = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_argmax_finite_f32_stage1_metal_fn,
        .msl_source = fusion_gen.qwen4_argmax_finite_f32_stage1_metal_msl,
        .math_mode = fusion_gen.qwen4_argmax_finite_f32_stage1_metal_math_mode,
    });
    if (pso1.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p1: graphs.ArgmaxFiniteF32Stage1Params = .{
        .m_rows = m_rows,
        .vocab = vocab,
        .has_mask = if (spec.suppress_mask != null) 1 else 0,
    };
    const grid1 = [3]u32{ 64, m_rows, 1 };
    const tg1 = [3]u32{ 256, 1, 1 };
    const ticket1 = comptime bundleTicket(fusion_gen.qwen4_argmax_finite_f32_stage1_metal_fn);
    try enc.bindPipeline(ticket1, pso1);
    try enc.setTensorReadOnly(spec.logits, comptime bufSlot(root1, "logits"));
    try enc.setTensorReadOnly(spec.suppress_mask orelse spec.logits, comptime bufSlot(root1, "mask"));
    try enc.setTensor(spec.part_val, comptime bufSlot(root1, "part_val"));
    try enc.setTensor(spec.part_idx, comptime bufSlot(root1, "part_idx"));
    try enc.setTensor(spec.nonfinite_flag, comptime bufSlot(root1, "nonfinite_flag"));
    try enc.setValue(graphs.ArgmaxFiniteF32Stage1Params, &p1, comptime paramsSlot(root1));
    try dispatchWithHook(enc, ticket1, root1.map.id, grid1, tg1);
    return .{ .grid = grid1, .tg = tg1, .max_tg_threads = pso1.max_tg_threads };
}

pub const ArgmaxFiniteF32Spec = struct {
    /// Input logits `[M, V]` float32.
    logits: qs.Tensor,
    /// Scratch partial max values `[>= M, 64]` float32.
    part_val: qs.Tensor,
    /// Scratch partial max indices `[>= M, 64]` int32.
    part_idx: qs.Tensor,
    /// Output token IDs `[>= dst_offset + M]` int32.
    out_ids: qs.Tensor,
    /// Monotone non-finite flag `[>= 1]` uint32 (set to `1u` on any NaN / +/-Inf; never cleared).
    nonfinite_flag: qs.Tensor,
    /// Element offset into `out_ids` where `row 0..M-1` are written.
    dst_offset: u32 = 0,
    /// Optional `[>= V]` uint8/bool_ suppression mask (`!= 0` = suppressed).
    suppress_mask: ?qs.Tensor = null,
};

pub fn encodeArgmaxFiniteF32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ArgmaxFiniteF32Spec,
) DispatchError!DispatchResult {
    if (spec.out_ids.dtype != .int32) return error.InvalidDType;
    if (!isRowContiguous(spec.out_ids)) return error.InvalidShape;
    if (spec.logits.ndim != 2 or spec.logits.shape[0] <= 0) return error.InvalidShape;
    const m_rows: u32 = @intCast(spec.logits.shape[0]);
    const out_need = std.math.add(u64, spec.dst_offset, m_rows) catch return error.InvalidShape;
    if (spec.out_ids.elemCount() < out_need) return error.InvalidShape;

    const r1 = try encodeArgmaxFiniteF32Stage1(dev, cache, enc, .{
        .logits = spec.logits,
        .part_val = spec.part_val,
        .part_idx = spec.part_idx,
        .nonfinite_flag = spec.nonfinite_flag,
        .suppress_mask = spec.suppress_mask,
    });

    enc.memoryBarrierBuffers();

    // Stage 2: reduce 64 partials per row -> out_ids[dst_offset + row]
    const root2 = graphs.graph_qwen4_argmax_finite_f32_stage2.single;
    const pso2 = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_argmax_finite_f32_stage2_metal_fn,
        .msl_source = fusion_gen.qwen4_argmax_finite_f32_stage2_metal_msl,
        .math_mode = fusion_gen.qwen4_argmax_finite_f32_stage2_metal_math_mode,
    });
    if (pso2.max_tg_threads < 64) return error.OccupancyFloorViolated;
    const p2: graphs.ArgmaxFiniteF32Stage2Params = .{
        .m_rows = m_rows,
        .dst_offset = spec.dst_offset,
    };
    const grid2 = [3]u32{ m_rows, 1, 1 };
    const tg2 = [3]u32{ 64, 1, 1 };
    const ticket2 = comptime bundleTicket(fusion_gen.qwen4_argmax_finite_f32_stage2_metal_fn);
    try enc.bindPipeline(ticket2, pso2);
    try enc.setTensorReadOnly(spec.part_val, comptime bufSlot(root2, "part_val"));
    try enc.setTensorReadOnly(spec.part_idx, comptime bufSlot(root2, "part_idx"));
    try enc.setTensor(spec.out_ids, comptime bufSlot(root2, "out_ids"));
    try enc.setValue(graphs.ArgmaxFiniteF32Stage2Params, &p2, comptime paramsSlot(root2));
    try dispatchWithHook(enc, ticket2, root2.map.id, grid2, tg2);

    return .{ .grid = grid2, .tg = tg2, .max_tg_threads = @min(r1.max_tg_threads, pso2.max_tg_threads) };
}

// ── 12b. Two-Stage Deterministic F32 Top-K (K <= 64) + Non-Finite Detector ──

pub const MAX_GPU_TOPK: u32 = 64;

pub const TopKFiniteF32Spec = struct {
    /// Input logits `[M, V]` float32 (`M >= 1`, `V >= 1`).
    logits: qs.Tensor,
    /// Scratch partial top-K values `[>= M, 64 * k_req]` (or 1D `>= M * 64 * k_req`) float32.
    part_val: qs.Tensor,
    /// Scratch partial top-K indices `[>= M, 64 * k_req]` (or 1D `>= M * 64 * k_req`) int32.
    part_idx: qs.Tensor,
    /// Output sorted top-K values `[>= M, k_req]` (or 1D `>= M * k_req`) float32.
    out_val: qs.Tensor,
    /// Output sorted top-K indices `[>= M, k_req]` (or 1D `>= M * k_req`) int32.
    out_idx: qs.Tensor,
    /// Monotone non-finite flag `[>= 1]` uint32 (set to `1u` on any NaN / +/-Inf; never cleared).
    nonfinite_flag: qs.Tensor,
    /// Requested top-K count (`1..64`).
    k_req: u32,
    /// Optional `[>= V]` uint8/bool_ suppression mask (`!= 0` = suppressed).
    suppress_mask: ?qs.Tensor = null,
};

pub fn encodeTopKFiniteF32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TopKFiniteF32Spec,
) DispatchError!DispatchResult {
    if (spec.k_req == 0 or spec.k_req > MAX_GPU_TOPK) return error.InvalidShape;
    if (spec.logits.dtype != .float32 or spec.part_val.dtype != .float32 or
        spec.part_idx.dtype != .int32 or spec.out_val.dtype != .float32 or
        spec.out_idx.dtype != .int32 or spec.nonfinite_flag.dtype != .uint32)
        return error.InvalidDType;
    if (!isRowContiguous(spec.logits) or !isRowContiguous(spec.part_val) or
        !isRowContiguous(spec.part_idx) or !isRowContiguous(spec.out_val) or
        !isRowContiguous(spec.out_idx) or !isRowContiguous(spec.nonfinite_flag))
        return error.InvalidShape;
    if (spec.logits.ndim != 2) return error.InvalidShape;

    const m_i32 = spec.logits.shape[0];
    const v_i32 = spec.logits.shape[1];
    if (m_i32 <= 0 or v_i32 <= 0) return error.InvalidShape;
    const m_rows: u32 = @intCast(m_i32);
    const vocab: u32 = @intCast(v_i32);
    if (spec.suppress_mask) |sm| {
        if (sm.dtype != .uint8 and sm.dtype != .bool_) return error.InvalidDType;
        if (!isRowContiguous(sm) or sm.elemCount() < vocab) return error.InvalidShape;
    }
    const part_need = @as(u64, m_rows) * 64 * @as(u64, spec.k_req);
    const out_need = @as(u64, m_rows) * @as(u64, spec.k_req);
    if (spec.part_val.elemCount() < part_need or spec.part_idx.elemCount() < part_need) return error.InvalidShape;
    if (spec.out_val.elemCount() < out_need or spec.out_idx.elemCount() < out_need) return error.InvalidShape;
    if (spec.nonfinite_flag.elemCount() < 1) return error.InvalidShape;

    const root1 = graphs.graph_qwen4_topk_finite_f32_stage1.single;
    const pso1 = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_topk_finite_f32_stage1_metal_fn,
        .msl_source = fusion_gen.qwen4_topk_finite_f32_stage1_metal_msl,
        .math_mode = fusion_gen.qwen4_topk_finite_f32_stage1_metal_math_mode,
    });
    if (pso1.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p1: graphs.TopKFiniteF32Stage1Params = .{
        .m_rows = m_rows,
        .vocab = vocab,
        .k_req = spec.k_req,
        .has_mask = if (spec.suppress_mask != null) 1 else 0,
    };
    const grid1 = [3]u32{ 64, m_rows, 1 };
    const tg1 = [3]u32{ 256, 1, 1 };
    const ticket1 = comptime bundleTicket(fusion_gen.qwen4_topk_finite_f32_stage1_metal_fn);
    try enc.bindPipeline(ticket1, pso1);
    try enc.setTensorReadOnly(spec.logits, comptime bufSlot(root1, "logits"));
    try enc.setTensorReadOnly(spec.suppress_mask orelse spec.logits, comptime bufSlot(root1, "mask"));
    try enc.setTensor(spec.part_val, comptime bufSlot(root1, "part_val"));
    try enc.setTensor(spec.part_idx, comptime bufSlot(root1, "part_idx"));
    try enc.setTensor(spec.nonfinite_flag, comptime bufSlot(root1, "nonfinite_flag"));
    try enc.setValue(graphs.TopKFiniteF32Stage1Params, &p1, comptime paramsSlot(root1));
    try dispatchWithHook(enc, ticket1, root1.map.id, grid1, tg1);

    enc.memoryBarrierBuffers();

    const root2 = graphs.graph_qwen4_topk_finite_f32_stage2.single;
    const pso2 = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_topk_finite_f32_stage2_metal_fn,
        .msl_source = fusion_gen.qwen4_topk_finite_f32_stage2_metal_msl,
        .math_mode = fusion_gen.qwen4_topk_finite_f32_stage2_metal_math_mode,
    });
    if (pso2.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p2: graphs.TopKFiniteF32Stage2Params = .{
        .m_rows = m_rows,
        .k_req = spec.k_req,
    };
    const grid2 = [3]u32{ m_rows, 1, 1 };
    const tg2 = [3]u32{ 256, 1, 1 };
    const ticket2 = comptime bundleTicket(fusion_gen.qwen4_topk_finite_f32_stage2_metal_fn);
    try enc.bindPipeline(ticket2, pso2);
    try enc.setTensorReadOnly(spec.part_val, comptime bufSlot(root2, "part_val"));
    try enc.setTensorReadOnly(spec.part_idx, comptime bufSlot(root2, "part_idx"));
    try enc.setTensor(spec.out_val, comptime bufSlot(root2, "out_val"));
    try enc.setTensor(spec.out_idx, comptime bufSlot(root2, "out_idx"));
    try enc.setValue(graphs.TopKFiniteF32Stage2Params, &p2, comptime paramsSlot(root2));
    try dispatchWithHook(enc, ticket2, root2.map.id, grid2, tg2);

    return .{ .grid = grid2, .tg = tg2, .max_tg_threads = @min(pso1.max_tg_threads, pso2.max_tg_threads) };
}

// ── 13. Small-M (M >= 1) HINT8 MoE Decode (Stage 1 & Stage 2 Weighted Sum + Shared) ──

/// Served Qwen4-35B-A3B HINT8 small-M MoE decode geometry constants.
pub const HINT8_DEC_K: u32 = 2048;
pub const HINT8_DEC_INTER: u32 = 512;
pub const HINT8_DEC_TOPK: u32 = 8;
pub const HINT8_DEC_E: u32 = 256;

pub const Hint8MoeDecodeS1Spec = struct {
    /// Pre-rotated input activation `[M, K]` bfloat16 (`M >= 1`, `K >= 256`, `K % 256 == 0`).
    x_rot: qs.Tensor,
    /// Block-256 rotated INT8 gate+up weights `[E, N, K]` int8.
    w_q: qs.Tensor,
    /// Per-block scales `[E, K/256, N]` float32 (`EBN` layout, matching `model_weights.zig`).
    w_s: qs.Tensor,
    /// Selected expert indices `[M * topk]` (or `[M, topk]`) uint32.
    inds: qs.Tensor,
    /// Output gate+up pre-activations `[M * topk, N]` bfloat16.
    y_out: qs.Tensor,
};

pub fn buildHint8MoeDecodeS1FnConstants(e_dim: u32, n_dim: u32, k_dim: u32, topk: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_qwen4_hint8_moe_decode_s1.single;
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "e_dim", &fc, e_dim);
    try fusion.params.putFnConst(root, "n_dim", &fc, n_dim);
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    try fusion.params.putFnConst(root, "topk", &fc, topk);
    return fc;
}

/// Pre-compiles and caches the `(e_dim, n_dim, k_dim, topk)`-specialized `Hint8MoeDecodeS1Core`
/// Metal pipeline at model load (covers all `M >= 1` decode and verify widths).
pub fn prewarmHint8MoeDecodeS1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    e_dim: u32,
    n_dim: u32,
    k_dim: u32,
    topk: u32,
) DispatchError!qs.Pipeline {
    if (e_dim == 0 or n_dim == 0 or k_dim < 256 or (k_dim % 256) != 0 or topk == 0) return error.InvalidShape;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_hint8_moe_decode_s1_metal_fn,
        .msl_source = fusion_gen.qwen4_hint8_moe_decode_s1_metal_msl,
        .math_mode = fusion_gen.qwen4_hint8_moe_decode_s1_metal_math_mode,
    };
    const fc = try buildHint8MoeDecodeS1FnConstants(e_dim, n_dim, k_dim, topk);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    return pso;
}

fn encodeHint8MoeDecodeS1Impl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8MoeDecodeS1Spec,
) DispatchError!DispatchResult {
    if (spec.x_rot.dtype != .bfloat16 or spec.w_q.dtype != .int8 or
        spec.w_s.dtype != .float32 or spec.inds.dtype != .uint32 or
        spec.y_out.dtype != .bfloat16)
        return error.InvalidDType;
    if (!isRowContiguous(spec.x_rot) or !isRowContiguous(spec.w_q) or
        !isRowContiguous(spec.w_s) or !isRowContiguous(spec.inds) or
        !isRowContiguous(spec.y_out))
        return error.InvalidShape;
    if (spec.x_rot.ndim != 2 or spec.x_rot.shape[0] <= 0) return error.InvalidShape;
    if (spec.w_q.ndim != 3 or spec.w_s.ndim != 3 or spec.y_out.ndim != 2) return error.InvalidShape;

    const m_i32 = spec.x_rot.shape[0];
    const k_i32 = spec.x_rot.shape[1];
    if (k_i32 < 256 or @rem(k_i32, 256) != 0) return error.InvalidShape;
    const e_i32 = spec.w_q.shape[0];
    const n_i32 = spec.w_q.shape[1];
    const total_pairs = spec.y_out.shape[0];
    if (e_i32 <= 0 or n_i32 <= 0 or total_pairs <= 0 or @rem(total_pairs, m_i32) != 0) return error.InvalidShape;
    const topk_i32 = @divExact(total_pairs, m_i32);
    if (topk_i32 <= 0) return error.InvalidShape;
    if (spec.w_q.shape[2] != k_i32 or spec.y_out.shape[1] != n_i32) return error.InvalidShape;
    if (spec.w_s.shape[0] != e_i32 or spec.w_s.shape[1] != @divExact(k_i32, 256) or spec.w_s.shape[2] != n_i32)
        return error.InvalidShape;
    const inds_ok = (spec.inds.ndim == 1 and spec.inds.shape[0] == total_pairs) or
        (spec.inds.ndim == 2 and spec.inds.shape[0] == m_i32 and spec.inds.shape[1] == topk_i32);
    if (!inds_ok) return error.InvalidShape;
    if ((spec.x_rot.byteOffset() & 15) != 0 or (spec.w_q.byteOffset() & 15) != 0) return error.InvalidShape;

    const root = graphs.graph_qwen4_hint8_moe_decode_s1.single;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_hint8_moe_decode_s1_metal_fn,
        .msl_source = fusion_gen.qwen4_hint8_moe_decode_s1_metal_msl,
        .math_mode = fusion_gen.qwen4_hint8_moe_decode_s1_metal_math_mode,
    };
    const p: graphs.Hint8MoeDecodeS1Params = .{
        .e_dim = @intCast(e_i32),
        .n_dim = @intCast(n_i32),
        .k_dim = @intCast(k_i32),
        .topk = @intCast(topk_i32),
    };
    const grid = [3]u32{ ceilDiv(@intCast(n_i32), 8), @intCast(topk_i32), @intCast(m_i32) };
    const tg = [3]u32{ 64, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_hint8_moe_decode_s1_metal_fn);
    const pso = if (comptime require_fc) blk: {
        const fc = try buildHint8MoeDecodeS1FnConstants(p.e_dim, p.n_dim, p.k_dim, p.topk);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, ticket, bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(ticket, pso_rt);
        try enc.setValue(graphs.Hint8MoeDecodeS1Params, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.w_s, comptime bufSlot(root, "w_s"));
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeHint8MoeDecodeS1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8MoeDecodeS1Spec,
) DispatchError!DispatchResult {
    return encodeHint8MoeDecodeS1Impl(false, dev, cache, enc, spec);
}

/// Fail-closed specialized HINT8 MoE Stage-1 dispatch. Requires `prewarmHint8MoeDecodeS1Fc`
/// at model load; never falls back to runtime Params or compiles at request time.
pub fn encodeHint8MoeDecodeS1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8MoeDecodeS1Spec,
) DispatchError!DispatchResult {
    return encodeHint8MoeDecodeS1Impl(true, dev, cache, enc, spec);
}

pub const Hint8MoeDecodeS2WsumSharedSpec = struct {
    /// Pre-rotated SwiGLU activations `[M * topk, I]` bfloat16 (`M >= 1`, `I >= 256`, `I % 256 == 0`).
    act_rot: qs.Tensor,
    /// Block-256 rotated INT8 down weights `[E, H, I]` int8.
    w_q: qs.Tensor,
    /// Per-block scales `[E, I/256, H]` float32 (`EBN` layout, matching `model_weights.zig`).
    w_s: qs.Tensor,
    /// Selected expert indices `[M * topk]` (or `[M, topk]`) uint32.
    inds: qs.Tensor,
    /// Routing scores `[M * topk]` (or `[M, topk]`) bfloat16.
    scores: qs.Tensor,
    /// Shared expert down projection output `[M, H]` (or `[H]` when `M == 1`) bfloat16.
    sh_down: qs.Tensor,
    /// Shared expert gate logits `[M]` (or `[M, 1]`) bfloat16.
    sg_logit: qs.Tensor,
    /// Combined MoE + shared output `[M, H]` bfloat16.
    y_out: qs.Tensor,
};

pub fn buildHint8MoeDecodeS2FnConstants(e_dim: u32, h_dim: u32, i_dim: u32, topk: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_qwen4_hint8_moe_decode_s2_wsum_shared.single;
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "e_dim", &fc, e_dim);
    try fusion.params.putFnConst(root, "h_dim", &fc, h_dim);
    try fusion.params.putFnConst(root, "i_dim", &fc, i_dim);
    try fusion.params.putFnConst(root, "topk", &fc, topk);
    return fc;
}

/// Pre-compiles and caches the `(e_dim, h_dim, i_dim, topk)`-specialized
/// `Hint8MoeDecodeS2WsumSharedCore` Metal pipeline at model load (covers all `M >= 1` widths).
pub fn prewarmHint8MoeDecodeS2Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    e_dim: u32,
    h_dim: u32,
    i_dim: u32,
    topk: u32,
) DispatchError!qs.Pipeline {
    if (e_dim == 0 or h_dim == 0 or i_dim < 256 or (i_dim % 256) != 0 or topk == 0) return error.InvalidShape;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_fn,
        .msl_source = fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_msl,
        .math_mode = fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_math_mode,
    };
    const fc = try buildHint8MoeDecodeS2FnConstants(e_dim, h_dim, i_dim, topk);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;
    return pso;
}

fn encodeHint8MoeDecodeS2WsumSharedImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8MoeDecodeS2WsumSharedSpec,
) DispatchError!DispatchResult {
    if (spec.act_rot.dtype != .bfloat16 or spec.w_q.dtype != .int8 or
        spec.w_s.dtype != .float32 or spec.inds.dtype != .uint32 or
        spec.scores.dtype != .bfloat16 or spec.sh_down.dtype != .bfloat16 or
        spec.sg_logit.dtype != .bfloat16 or spec.y_out.dtype != .bfloat16)
        return error.InvalidDType;
    if (!isRowContiguous(spec.act_rot) or !isRowContiguous(spec.w_q) or
        !isRowContiguous(spec.w_s) or !isRowContiguous(spec.inds) or
        !isRowContiguous(spec.scores) or !isRowContiguous(spec.sh_down) or
        !isRowContiguous(spec.sg_logit) or !isRowContiguous(spec.y_out))
        return error.InvalidShape;
    if (spec.act_rot.ndim != 2 or spec.w_q.ndim != 3 or spec.w_s.ndim != 3) return error.InvalidShape;
    if (spec.y_out.ndim != 2 or spec.y_out.shape[0] <= 0) return error.InvalidShape;

    const m_i32 = spec.y_out.shape[0];
    const total_pairs = spec.act_rot.shape[0];
    const i_i32 = spec.act_rot.shape[1];
    const e_i32 = spec.w_q.shape[0];
    const h_i32 = spec.w_q.shape[1];
    if (e_i32 <= 0 or h_i32 <= 0 or total_pairs <= 0 or @rem(total_pairs, m_i32) != 0) return error.InvalidShape;
    const topk_i32 = @divExact(total_pairs, m_i32);
    if (topk_i32 <= 0) return error.InvalidShape;
    if (i_i32 < 256 or @rem(i_i32, 256) != 0) return error.InvalidShape;
    if (spec.w_q.shape[2] != i_i32 or spec.y_out.shape[1] != h_i32) return error.InvalidShape;
    if (spec.w_s.shape[0] != e_i32 or spec.w_s.shape[1] != @divExact(i_i32, 256) or spec.w_s.shape[2] != h_i32)
        return error.InvalidShape;
    const inds_ok = (spec.inds.ndim == 1 and spec.inds.shape[0] == total_pairs) or
        (spec.inds.ndim == 2 and spec.inds.shape[0] == m_i32 and spec.inds.shape[1] == topk_i32);
    const scores_ok = (spec.scores.ndim == 1 and spec.scores.shape[0] == total_pairs) or
        (spec.scores.ndim == 2 and spec.scores.shape[0] == m_i32 and spec.scores.shape[1] == topk_i32);
    const sh_ok = (m_i32 == 1 and spec.sh_down.ndim == 1 and spec.sh_down.shape[0] == h_i32) or
        (spec.sh_down.ndim == 2 and spec.sh_down.shape[0] == m_i32 and spec.sh_down.shape[1] == h_i32);
    const sg_ok = spec.sg_logit.elemCount() == @as(usize, @intCast(m_i32));
    if (!inds_ok or !scores_ok or !sh_ok or !sg_ok) return error.InvalidShape;
    if ((spec.act_rot.byteOffset() & 15) != 0 or (spec.w_q.byteOffset() & 15) != 0) return error.InvalidShape;

    const root = graphs.graph_qwen4_hint8_moe_decode_s2_wsum_shared.single;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_fn,
        .msl_source = fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_msl,
        .math_mode = fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_math_mode,
    };
    const p: graphs.Hint8MoeDecodeS2Params = .{
        .e_dim = @intCast(e_i32),
        .h_dim = @intCast(h_i32),
        .i_dim = @intCast(i_i32),
        .topk = @intCast(topk_i32),
    };
    const grid = [3]u32{ ceilDiv(@intCast(h_i32), 4), @intCast(m_i32), 1 };
    const tg = [3]u32{ 32, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_fn);
    const pso = if (comptime require_fc) blk: {
        const fc = try buildHint8MoeDecodeS2FnConstants(p.e_dim, p.h_dim, p.i_dim, p.topk);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, ticket, bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(ticket, pso_rt);
        try enc.setValue(graphs.Hint8MoeDecodeS2Params, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.act_rot, comptime bufSlot(root, "act_rot"));
    try enc.setTensorReadOnly(spec.w_s, comptime bufSlot(root, "w_s"));
    try enc.setTensorReadOnly(spec.inds, comptime bufSlot(root, "inds"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensorReadOnly(spec.sh_down, comptime bufSlot(root, "sh_down"));
    try enc.setTensorReadOnly(spec.sg_logit, comptime bufSlot(root, "sg_logit"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeHint8MoeDecodeS2WsumShared(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8MoeDecodeS2WsumSharedSpec,
) DispatchError!DispatchResult {
    return encodeHint8MoeDecodeS2WsumSharedImpl(false, dev, cache, enc, spec);
}

/// Fail-closed specialized HINT8 MoE Stage-2 dispatch. Requires `prewarmHint8MoeDecodeS2Fc`
/// at model load; never falls back to runtime Params or compiles at request time.
pub fn encodeHint8MoeDecodeS2WsumSharedFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8MoeDecodeS2WsumSharedSpec,
) DispatchError!DispatchResult {
    return encodeHint8MoeDecodeS2WsumSharedImpl(true, dev, cache, enc, spec);
}

pub const PleTreeConvAddSpec = struct {
    conv_cat: qs.Tensor, // [state_len + W, ch] bf16
    conv_w: qs.Tensor, // [ch, 1, K] or [ch, K] bf16
    tap_idx: qs.Tensor, // [W * K] i32
    gv: qs.Tensor, // [W, ch] or [W, hc, h] bf16
    stream_in: qs.Tensor, // [W, ch] or [W, hc, h] bf16
    out: qs.Tensor, // [W, ch] or [W, hc, h] bf16
    w_nodes: u32,
    ch: u32,
    k_size: u32,
};

pub fn encodePleTreeConvAdd(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleTreeConvAddSpec,
) DispatchError!DispatchResult {
    if (spec.w_nodes == 0 or spec.ch == 0 or spec.k_size == 0 or spec.k_size > 8) return error.InvalidShape;
    if (spec.conv_cat.dtype != .bfloat16 or spec.conv_w.dtype != .bfloat16 or
        spec.tap_idx.dtype != .int32 or spec.gv.dtype != .bfloat16 or
        spec.stream_in.dtype != .bfloat16 or spec.out.dtype != .bfloat16)
        return error.InvalidDType;
    if (!isRowContiguous(spec.conv_cat) or !isRowContiguous(spec.conv_w) or
        !isRowContiguous(spec.tap_idx) or !isRowContiguous(spec.gv) or
        !isRowContiguous(spec.stream_in) or !isRowContiguous(spec.out))
        return error.InvalidShape;
    const expected_elems: usize = @as(usize, spec.w_nodes) * @as(usize, spec.ch);
    if (spec.gv.elemCount() != expected_elems or
        spec.stream_in.elemCount() != expected_elems or
        spec.out.elemCount() != expected_elems or
        spec.conv_w.elemCount() != @as(usize, spec.ch) * @as(usize, spec.k_size) or
        spec.tap_idx.elemCount() != @as(usize, spec.w_nodes) * @as(usize, spec.k_size))
        return error.InvalidShape;

    const root = graphs.graph_qwen4_ple_tree_conv_add_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_ple_tree_conv_add_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_ple_tree_conv_add_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_ple_tree_conv_add_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: graphs.PleTreeConvAddParams = .{
        .w_nodes = spec.w_nodes,
        .ch = spec.ch,
        .k_size = spec.k_size,
    };
    const grid = [3]u32{ ceilDiv(spec.ch, 256), spec.w_nodes, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_ple_tree_conv_add_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.conv_cat, comptime bufSlot(root, "conv_cat"));
    try enc.setTensorReadOnly(spec.conv_w, comptime bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.tap_idx, comptime bufSlot(root, "tap_idx"));
    try enc.setTensorReadOnly(spec.gv, comptime bufSlot(root, "gv"));
    try enc.setTensorReadOnly(spec.stream_in, comptime bufSlot(root, "stream_in"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setValue(graphs.PleTreeConvAddParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 14. Speculative-Tree Commit Gather KGDAGs ───────────────────────────────

pub const RowGatherBf16Args = struct {
    src: qs.Tensor, // [*, width] bf16
    row_idx: qs.Tensor, // [n_rows] i32
    dst: qs.Tensor, // [n_rows, width] bf16
    n_rows: u32,
    width: u32,
};

pub fn encodeRowGatherBf16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: RowGatherBf16Args,
) DispatchError!DispatchResult {
    if (args.n_rows == 0 or args.width == 0) return error.InvalidShape;
    if (args.src.dtype != .bfloat16 or args.row_idx.dtype != .int32 or args.dst.dtype != .bfloat16) {
        return error.InvalidDType;
    }
    if (!isRowContiguous(args.src) or !isRowContiguous(args.row_idx) or !isRowContiguous(args.dst)) {
        return error.InvalidShape;
    }
    const dst_need: u64 = @as(u64, args.n_rows) * @as(u64, args.width);
    if (args.src.elemCount() < args.width or args.row_idx.elemCount() < args.n_rows or args.dst.elemCount() < dst_need) {
        return error.InvalidShape;
    }

    const root = graphs.graph_qwen4_row_gather_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_row_gather_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_row_gather_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_row_gather_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: graphs.RowGatherBf16Params = .{
        .n_rows = args.n_rows,
        .width = args.width,
    };
    const grid = [3]u32{ ceilDiv(args.width, 256), args.n_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_row_gather_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.src, comptime bufSlot(root, "src"));
    try enc.setTensorReadOnly(args.row_idx, comptime bufSlot(root, "row_idx"));
    try enc.setTensor(args.dst, comptime bufSlot(root, "dst"));
    try enc.setValue(graphs.RowGatherBf16Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub const KvPathGatherAppendArgs = struct {
    cand_k: qs.Tensor, // [1, hkv, active_len, hd] bf16
    cand_v: qs.Tensor, // [1, hkv, active_len, hd] bf16
    cand_kraw: qs.Tensor, // [active_len, qsa_hd] bf16
    path: qs.Tensor, // [k_commit] i32
    kv_k_dst: qs.Tensor, // [1, hkv, ctx_win, hd] bf16
    kv_v_dst: qs.Tensor, // [1, hkv, ctx_win, hd] bf16
    kraw_dst: qs.Tensor, // [k_commit, qsa_hd] bf16
    k_commit: u32,
    hkv: u32,
    hd: u32,
    qsa_hd: u32,
    active_len: u32,
    ctx_win: u32,
    base_pos: u32,
};

pub fn encodeKvPathGatherAppend(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: KvPathGatherAppendArgs,
) DispatchError!DispatchResult {
    if (args.k_commit == 0 or args.hkv == 0 or args.hd == 0 or args.active_len == 0 or args.ctx_win == 0) {
        return error.InvalidShape;
    }
    const end_pos = std.math.add(u32, args.base_pos, args.k_commit) catch return error.InvalidShape;
    if (end_pos > args.ctx_win) return error.InvalidShape;
    const kv_elems = std.math.mul(u32, args.hkv, args.hd) catch return error.InvalidShape;
    const total_elems = std.math.add(u32, kv_elems, args.qsa_hd) catch return error.InvalidShape;
    if (total_elems == 0) return error.InvalidShape;

    if (args.cand_k.dtype != .bfloat16 or args.cand_v.dtype != .bfloat16 or
        args.cand_kraw.dtype != .bfloat16 or args.path.dtype != .int32 or
        args.kv_k_dst.dtype != .bfloat16 or args.kv_v_dst.dtype != .bfloat16 or
        args.kraw_dst.dtype != .bfloat16)
        return error.InvalidDType;
    if (!isRowContiguous(args.cand_k) or !isRowContiguous(args.cand_v) or
        !isRowContiguous(args.cand_kraw) or !isRowContiguous(args.path) or
        !isRowContiguous(args.kv_k_dst) or !isRowContiguous(args.kv_v_dst) or
        !isRowContiguous(args.kraw_dst))
        return error.InvalidShape;

    const cand_kv_need: u64 = @as(u64, kv_elems) * @as(u64, args.active_len);
    const dst_kv_need: u64 = @as(u64, kv_elems) * @as(u64, args.ctx_win);
    const cand_kraw_need: u64 = @as(u64, args.active_len) * @as(u64, args.qsa_hd);
    const dst_kraw_need: u64 = @as(u64, args.k_commit) * @as(u64, args.qsa_hd);
    if (args.cand_k.elemCount() < cand_kv_need or args.cand_v.elemCount() < cand_kv_need or
        args.kv_k_dst.elemCount() < dst_kv_need or args.kv_v_dst.elemCount() < dst_kv_need or
        args.cand_kraw.elemCount() < cand_kraw_need or args.kraw_dst.elemCount() < dst_kraw_need or
        args.path.elemCount() < args.k_commit)
        return error.InvalidShape;

    const root = graphs.graph_qwen4_kv_path_gather_append_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_kv_path_gather_append_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_kv_path_gather_append_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_kv_path_gather_append_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: graphs.KvPathGatherAppendParams = .{
        .k_commit = args.k_commit,
        .hkv = args.hkv,
        .hd = args.hd,
        .qsa_hd = args.qsa_hd,
        .active_len = args.active_len,
        .ctx_win = args.ctx_win,
        .base_pos = args.base_pos,
    };
    const grid = [3]u32{ ceilDiv(total_elems, 256), args.k_commit, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_kv_path_gather_append_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.cand_k, comptime bufSlot(root, "cand_k"));
    try enc.setTensorReadOnly(args.cand_v, comptime bufSlot(root, "cand_v"));
    try enc.setTensorReadOnly(args.cand_kraw, comptime bufSlot(root, "cand_kraw"));
    try enc.setTensorReadOnly(args.path, comptime bufSlot(root, "path"));
    try enc.setTensor(args.kv_k_dst, comptime bufSlot(root, "kv_k_dst"));
    try enc.setTensor(args.kv_v_dst, comptime bufSlot(root, "kv_v_dst"));
    try enc.setTensor(args.kraw_dst, comptime bufSlot(root, "kraw_dst"));
    try enc.setValue(graphs.KvPathGatherAppendParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 15. Fused QSA Pooled-Key Preparation KGDAG ───────────────────────────────

pub const QsaPoolKPrepArgs = struct {
    /// Raw concatenated keys `[>= n_blocks * ratio, 128]` BF16, row-contiguous.
    k_cat: qs.Tensor,
    /// `idx_k_norm` RMSNorm weight `[128]` BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Destination QSA K pool `[>= nb_cached + n_blocks, 128]` BF16, row-contiguous.
    k_pool: qs.Tensor,
    n_blocks: u32,
    ratio: u32,
    nb_cached: u32,
    rope_dims: u32,
    pos_base: u32 = 0,
    eps: f32,
    rope_theta: f32,
};

pub fn encodeQsaPoolKPrep(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: QsaPoolKPrepArgs,
) DispatchError!DispatchResult {
    if (args.n_blocks == 0 or args.ratio == 0) return error.InvalidShape;
    if (args.rope_dims != 0 and args.rope_dims != 64 and args.rope_dims != 128) return error.InvalidShape;
    if (!std.math.isFinite(args.eps) or !std.math.isFinite(args.rope_theta) or args.rope_theta <= 0.0) {
        return error.InvalidShape;
    }
    if (args.k_cat.dtype != .bfloat16 or args.norm_w.dtype != .bfloat16 or args.k_pool.dtype != .bfloat16) {
        return error.InvalidDType;
    }
    if (!isRowContiguous(args.k_cat) or !isRowContiguous(args.norm_w) or !isRowContiguous(args.k_pool)) {
        return error.InvalidShape;
    }
    const need_in: u64 = @as(u64, args.n_blocks) * @as(u64, args.ratio) * 128;
    const end_blk: u64 = @as(u64, args.nb_cached) + @as(u64, args.n_blocks);
    const need_out: u64 = end_blk * 128;
    if (args.k_cat.elemCount() < need_in or args.norm_w.elemCount() != 128 or args.k_pool.elemCount() < need_out) {
        return error.InvalidShape;
    }

    const root = graphs.graph_qwen4_qsa_pool_k_prep_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_qsa_pool_k_prep_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_qsa_pool_k_prep_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_qsa_pool_k_prep_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const log2_base: f32 = std.math.log2(args.rope_theta);
    const p: graphs.QsaPoolKPrepParams = .{
        .n_blocks = args.n_blocks,
        .rope_dims = args.rope_dims,
        .pos_base = args.pos_base,
        .eps_bits = @bitCast(args.eps),
        .log2_base_bits = @bitCast(log2_base),
        .ratio = args.ratio,
        .nb_cached = args.nb_cached,
    };
    const grid = [3]u32{ ceilDiv(args.n_blocks, 8), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = comptime bundleTicket(fusion_gen.qwen4_qsa_pool_k_prep_bf16_metal_fn);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(args.k_cat, comptime bufSlot(root, "k_cat"));
    try enc.setTensor(args.k_pool, comptime bufSlot(root, "k_pool"));
    try enc.setValue(graphs.QsaPoolKPrepParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

test "qwen4_model: encodeQsaPoolKPrep matches 6-op stock chain 0-ULP on Metal GPU" {
    var ctx = qs.Context.init(std.testing.allocator) catch return;
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const Cases = [_]struct { n_blocks: u32, nb_cached: u32, rope_dims: u32, pos_base: u32 }{
        .{ .n_blocks = 1, .nb_cached = 0, .rope_dims = 64, .pos_base = 0 },
        .{ .n_blocks = 1, .nb_cached = 512, .rope_dims = 64, .pos_base = 0 }, // one decode block
        .{ .n_blocks = 19, .nb_cached = 7, .rope_dims = 64, .pos_base = 0 },
        .{ .n_blocks = 9, .nb_cached = 3, .rope_dims = 128, .pos_base = 0 },
    };
    const ratio: u32 = 4;
    const eps: f32 = 1e-6;
    const theta: f32 = 10_000_000.0;

    for (Cases) |tc| {
        try arena.reset();
        const k_cat = try arena.allocTensor(&.{ @intCast(tc.n_blocks * ratio), 128 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        const k_pool_ref = try arena.allocTensor(&.{ @intCast(tc.nb_cached + tc.n_blocks), 128 }, .bfloat16);
        const k_pool_fus = try arena.allocTensor(&.{ @intCast(tc.nb_cached + tc.n_blocks), 128 }, .bfloat16);
        const in_f32 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), @intCast(ratio), 128 }, .float32);
        const mean_f32 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), 128 }, .float32);
        const mean_bf16 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), 128 }, .bfloat16);
        const norm_bf16 = try arena.allocTensor(&.{ @intCast(tc.n_blocks), 128 }, .bfloat16);
        const rot_bf16 = try arena.allocTensor(&.{ 1, 1, @intCast(tc.n_blocks), 128 }, .bfloat16);

        var prng = std.Random.DefaultPrng.init(0x95a00001 ^ tc.n_blocks ^ tc.rope_dims);
        const k_s = k_cat.hostSlice(u16).?;
        for (k_s) |*dst| {
            const fv: f32 = (prng.random().float(f32) - 0.5) * 4.0;
            dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
        }
        // Plant adversarial rounding-grouping row in block 0:
        // x[0] = 1.0 (bf16 0x3f80), x[1] = x[33] = 2^-12 (bf16 0x3980), all other channels 0.
        // Differentiates qs_rms_norm_bf16 vec8 grouping (ss = 1.0) from naive strided grouping (ss = 1 + 2^-23).
        for (0..ratio) |r| {
            const row = k_s[r * 128 .. (r + 1) * 128];
            @memset(row, 0);
            row[0] = 0x3f80;
            row[1] = 0x3980;
            row[33] = 0x3980;
        }
        for (norm_w.hostSlice(u16).?) |*dst| {
            const fv: f32 = 0.5 + prng.random().float(f32);
            dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
        }
        @memset(k_pool_ref.hostSlice(u16).?, 0x3c00);
        @memset(k_pool_fus.hostSlice(u16).?, 0x3c00);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();

        // Reference 6-op chain
        var k_3d = try qs.Tensor.initContiguous(k_cat.mtlBuf(), k_cat.byteOffset(), k_cat.hostPtr(), &.{ @intCast(tc.n_blocks), @intCast(ratio), 128 }, .bfloat16);
        k_3d.owner = k_cat.owner;
        try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, k_3d, in_f32);
        enc.memoryBarrierBuffers();
        try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, in_f32, mean_f32, 1, .mean, .mlx);
        enc.memoryBarrierBuffers();
        try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, mean_f32, mean_bf16);
        enc.memoryBarrierBuffers();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, mean_bf16, norm_w, norm_bf16, eps, .fast_lossless);
        enc.memoryBarrierBuffers();
        var norm_4d = try qs.Tensor.initContiguous(norm_bf16.mtlBuf(), norm_bf16.byteOffset(), norm_bf16.hostPtr(), &.{ 1, 1, @intCast(tc.n_blocks), 128 }, .bfloat16);
        norm_4d.owner = norm_bf16.owner;
        try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, norm_4d, rot_bf16, tc.rope_dims, false, theta, @floatFromInt(ratio), @intCast(tc.nb_cached), .mlx);
        enc.memoryBarrierBuffers();
        const dst_off_b: usize = @as(usize, tc.nb_cached) * 128 * 2;
        const dst_ref_adv = try k_pool_ref.advanceBytes(dst_off_b);
        var dst_ref = try qs.Tensor.initContiguous(dst_ref_adv.mtlBuf(), dst_ref_adv.byteOffset(), dst_ref_adv.hostPtr(), &.{ @intCast(tc.n_blocks), 128 }, .bfloat16);
        dst_ref.owner = dst_ref_adv.owner;
        var rot_2d = try qs.Tensor.initContiguous(rot_bf16.mtlBuf(), rot_bf16.byteOffset(), rot_bf16.hostPtr(), &.{ @intCast(tc.n_blocks), 128 }, .bfloat16);
        rot_2d.owner = rot_bf16.owner;
        try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, rot_2d, dst_ref);

        // Fused 1-dispatch KGDAG
        _ = try encodeQsaPoolKPrep(ctx.dev, &ctx.pipelines, &enc, .{
            .k_cat = k_cat,
            .norm_w = norm_w,
            .k_pool = k_pool_fus,
            .n_blocks = tc.n_blocks,
            .ratio = ratio,
            .nb_cached = tc.nb_cached,
            .rope_dims = tc.rope_dims,
            .pos_base = tc.pos_base,
            .eps = eps,
            .rope_theta = theta,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, k_pool_ref.hostSlice(u16).?, k_pool_fus.hostSlice(u16).?);
    }

    // Wide-range 100,000-block stress test (12.8M BF16 outputs, exponents across 2^-12..2^2)
    // run in 10 x 10,000-block batches to verify 0-ULP equivalence under rounding midpoints.
    var stress_arena = try ctx.createArena(64 * 1024 * 1024);
    defer stress_arena.deinit();
    const batch_blocks: u32 = 10_000;
    const total_batches: u32 = 10;
    var prng_s = std.Random.DefaultPrng.init(0x57ce5501);
    for (0..total_batches) |bi| {
        try stress_arena.reset();
        const k_cat = try stress_arena.allocTensor(&.{ @intCast(batch_blocks * ratio), 128 }, .bfloat16);
        const norm_w = try stress_arena.allocTensor(&.{128}, .bfloat16);
        const k_pool_ref = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .bfloat16);
        const k_pool_fus = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .bfloat16);
        const in_f32 = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), @intCast(ratio), 128 }, .float32);
        const mean_f32 = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .float32);
        const mean_bf16 = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .bfloat16);
        const norm_bf16 = try stress_arena.allocTensor(&.{ @intCast(batch_blocks), 128 }, .bfloat16);
        const rot_bf16 = try stress_arena.allocTensor(&.{ 1, 1, @intCast(batch_blocks), 128 }, .bfloat16);

        const k_s = k_cat.hostSlice(u16).?;
        for (k_s) |*dst| {
            const rbits = prng_s.random().int(u32);
            const sign: u16 = @intCast((rbits & 1) << 15);
            // Exponent in [115..129] -> 2^-12 .. 2^2 (covers sub-ULP sum collisions & normal scales).
            const exp_u: u16 = @intCast(115 + ((rbits >> 1) % 15));
            const mant: u16 = @intCast((rbits >> 8) & 0x7f);
            dst.* = sign | (exp_u << 7) | mant;
        }
        // Re-plant the adversarial row on block 0 of batch 0 with unit weights and near-midpoint weight.
        if (bi == 0) {
            for (0..ratio) |r| {
                const row = k_s[r * 128 .. (r + 1) * 128];
                @memset(row, 0);
                row[0] = 0x3f80;
                row[1] = 0x3980;
                row[33] = 0x3980;
            }
        }
        for (norm_w.hostSlice(u16).?) |*dst| {
            const fv: f32 = 0.5 + prng_s.random().float(f32);
            dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
        }

        const rope_d: u32 = if ((bi & 1) == 0) 64 else 128;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();

        var k_3d = try qs.Tensor.initContiguous(k_cat.mtlBuf(), k_cat.byteOffset(), k_cat.hostPtr(), &.{ @intCast(batch_blocks), @intCast(ratio), 128 }, .bfloat16);
        k_3d.owner = k_cat.owner;
        try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, k_3d, in_f32);
        enc.memoryBarrierBuffers();
        try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, in_f32, mean_f32, 1, .mean, .mlx);
        enc.memoryBarrierBuffers();
        try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, mean_f32, mean_bf16);
        enc.memoryBarrierBuffers();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, mean_bf16, norm_w, norm_bf16, eps, .fast_lossless);
        enc.memoryBarrierBuffers();
        var norm_4d = try qs.Tensor.initContiguous(norm_bf16.mtlBuf(), norm_bf16.byteOffset(), norm_bf16.hostPtr(), &.{ 1, 1, @intCast(batch_blocks), 128 }, .bfloat16);
        norm_4d.owner = norm_bf16.owner;
        try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, norm_4d, rot_bf16, rope_d, false, theta, @floatFromInt(ratio), 0, .mlx);
        enc.memoryBarrierBuffers();
        var rot_2d = try qs.Tensor.initContiguous(rot_bf16.mtlBuf(), rot_bf16.byteOffset(), rot_bf16.hostPtr(), &.{ @intCast(batch_blocks), 128 }, .bfloat16);
        rot_2d.owner = rot_bf16.owner;
        try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, rot_2d, k_pool_ref);

        _ = try encodeQsaPoolKPrep(ctx.dev, &ctx.pipelines, &enc, .{
            .k_cat = k_cat,
            .norm_w = norm_w,
            .k_pool = k_pool_fus,
            .n_blocks = batch_blocks,
            .ratio = ratio,
            .nb_cached = 0,
            .rope_dims = rope_d,
            .pos_base = 0,
            .eps = eps,
            .rope_theta = theta,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, k_pool_ref.hostSlice(u16).?, k_pool_fus.hostSlice(u16).?);
    }
}

test "qwen4_model: encodeHint8MoeDecodeS1+S2 M=2,4,8,16 matches M=1 0-ULP on Metal GPU" {
    if (comptime @import("builtin").os.tag != .macos) return;
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch return;
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const e_dim: u32 = 16;
    const h_dim: u32 = 512;
    const i_dim: u32 = 256;
    const n_dim: u32 = i_dim * 2;
    const topk: u32 = 8;

    const w_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(n_dim), @intCast(h_dim) }, .int8);
    const s_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim / 256), @intCast(n_dim) }, .float32);
    const w_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim) }, .int8);
    const s_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(i_dim / 256), @intCast(h_dim) }, .float32);

    var prng = std.Random.DefaultPrng.init(0x38_8888_1234);
    for (w_gu.hostSlice(i8).?) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -120, 120));
    for (w_dn.hostSlice(i8).?) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -120, 120));
    for (s_gu.hostSlice(f32).?) |*v| v.* = prng.random().float(f32) * 0.02 + 0.001;
    for (s_dn.hostSlice(f32).?) |*v| v.* = prng.random().float(f32) * 0.02 + 0.001;

    for ([_]u32{ 2, 4, 8, 16 }) |m| {
        const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
        const inds = try arena.allocTensor(&.{@intCast(m * topk)}, .uint32);
        const scores = try arena.allocTensor(&.{@intCast(m * topk)}, .bfloat16);
        const act_rot = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(i_dim) }, .bfloat16);
        const sh_down = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
        const sg_logit = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
        const y1_m = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(n_dim) }, .bfloat16);
        const y2_m = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);

        for ([_]qs.Tensor{ x_rot, scores, act_rot, sh_down, sg_logit }) |t| {
            for (t.hostSlice(u16).?) |*dst| {
                const fv: f32 = (prng.random().float(f32) - 0.5) * 2.0;
                dst.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
            }
        }
        for (inds.hostSlice(u32).?) |*v| v.* = prng.random().uintLessThan(u32, e_dim);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try encodeHint8MoeDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .x_rot = x_rot,
                .w_q = w_gu,
                .w_s = s_gu,
                .inds = inds,
                .y_out = y1_m,
            });
            _ = try encodeHint8MoeDecodeS2WsumShared(ctx.dev, &ctx.pipelines, &enc, .{
                .act_rot = act_rot,
                .w_q = w_dn,
                .w_s = s_dn,
                .inds = inds,
                .scores = scores,
                .sh_down = sh_down,
                .sg_logit = sg_logit,
                .y_out = y2_m,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const x1 = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
        const inds1 = try arena.allocTensor(&.{@intCast(topk)}, .uint32);
        const sc1 = try arena.allocTensor(&.{@intCast(topk)}, .bfloat16);
        const a1 = try arena.allocTensor(&.{ @intCast(topk), @intCast(i_dim) }, .bfloat16);
        const sh1 = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
        const sg1 = try arena.allocTensor(&.{1}, .bfloat16);
        const y1_1 = try arena.allocTensor(&.{ @intCast(topk), @intCast(n_dim) }, .bfloat16);
        const y2_1 = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);

        for (0..m) |tok| {
            @memcpy(x1.hostSlice(u16).?, x_rot.hostSlice(u16).?[tok * h_dim .. (tok + 1) * h_dim]);
            @memcpy(inds1.hostSlice(u32).?, inds.hostSlice(u32).?[tok * topk .. (tok + 1) * topk]);
            @memcpy(sc1.hostSlice(u16).?, scores.hostSlice(u16).?[tok * topk .. (tok + 1) * topk]);
            @memcpy(a1.hostSlice(u16).?, act_rot.hostSlice(u16).?[tok * topk * i_dim .. (tok + 1) * topk * i_dim]);
            @memcpy(sh1.hostSlice(u16).?, sh_down.hostSlice(u16).?[tok * h_dim .. (tok + 1) * h_dim]);
            sg1.hostSlice(u16).?[0] = sg_logit.hostSlice(u16).?[tok];

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try encodeHint8MoeDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .x_rot = x1,
                .w_q = w_gu,
                .w_s = s_gu,
                .inds = inds1,
                .y_out = y1_1,
            });
            _ = try encodeHint8MoeDecodeS2WsumShared(ctx.dev, &ctx.pipelines, &enc, .{
                .act_rot = a1,
                .w_q = w_dn,
                .w_s = s_dn,
                .inds = inds1,
                .scores = sc1,
                .sh_down = sh1,
                .sg_logit = sg1,
                .y_out = y2_1,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqualSlices(u16, y1_1.hostSlice(u16).?, y1_m.hostSlice(u16).?[tok * topk * n_dim .. (tok + 1) * topk * n_dim]);
            try std.testing.expectEqualSlices(u16, y2_1.hostSlice(u16).?, y2_m.hostSlice(u16).?[tok * h_dim .. (tok + 1) * h_dim]);
        }
    }
}

test "qwen4_model: Hint8MoeDecodeS1+S2 function-constant specialization matches runtime 0-ULP with zero request-time compiles" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const e_dim: u32 = 16;
    const h_dim: u32 = 256;
    const i_dim: u32 = 256;
    const n_dim: u32 = 512;
    const topk: u32 = 4;

    const w_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(n_dim), @intCast(h_dim) }, .int8);
    const s_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim / 256), @intCast(n_dim) }, .float32);
    const w_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim) }, .int8);
    const s_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(i_dim / 256), @intCast(h_dim) }, .float32);

    var seed: u64 = 0x51a7_7301;
    const nextRand = struct {
        fn u(s: *u64) u32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @truncate(s.* >> 32);
        }
        fn bf(s: *u64) u16 {
            const v: f32 = (@as(f32, @floatFromInt(u(s) & 0xFFFF)) / 32768.0 - 1.0) * 0.4;
            const b: u32 = @bitCast(v);
            return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
        }
    };
    for (w_gu.hostSlice(i8).?) |*v| v.* = @intCast(@as(i32, @intCast(nextRand.u(&seed) & 0xFF)) - 128);
    for (s_gu.hostSlice(f32).?) |*v| v.* = 0.01 + @as(f32, @floatFromInt(nextRand.u(&seed) & 0xFF)) * 0.0002;
    for (w_dn.hostSlice(i8).?) |*v| v.* = @intCast(@as(i32, @intCast(nextRand.u(&seed) & 0xFF)) - 128);
    for (s_dn.hostSlice(f32).?) |*v| v.* = 0.01 + @as(f32, @floatFromInt(nextRand.u(&seed) & 0xFF)) * 0.0002;

    const m: u32 = 4;
    const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
    const inds = try arena.allocTensor(&.{@intCast(m * topk)}, .uint32);
    const scores = try arena.allocTensor(&.{@intCast(m * topk)}, .bfloat16);
    const act_rot = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(i_dim) }, .bfloat16);
    const sh_down = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
    const sg_logit = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
    const y1_base = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(n_dim) }, .bfloat16);
    const y2_base = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);
    const y1_fc = try arena.allocTensor(&.{ @intCast(m * topk), @intCast(n_dim) }, .bfloat16);
    const y2_fc = try arena.allocTensor(&.{ @intCast(m), @intCast(h_dim) }, .bfloat16);

    for (x_rot.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    for (inds.hostSlice(u32).?) |*v| v.* = nextRand.u(&seed) % e_dim;
    for (scores.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    for (act_rot.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    for (sh_down.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    for (sg_logit.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);

    // 1. Unprewarmed fail-closed FC dispatch returns PipelineNotPrepared; runtime path runs base PSO.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try std.testing.expectError(error.PipelineNotPrepared, encodeHint8MoeDecodeS1Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x_rot = x_rot, .w_q = w_gu, .w_s = s_gu, .inds = inds, .y_out = y1_fc }));
        try std.testing.expectError(error.PipelineNotPrepared, encodeHint8MoeDecodeS2WsumSharedFc(ctx.dev, &ctx.pipelines, &enc, .{ .act_rot = act_rot, .w_q = w_dn, .w_s = s_dn, .inds = inds, .scores = scores, .sh_down = sh_down, .sg_logit = sg_logit, .y_out = y2_fc }));
        _ = try encodeHint8MoeDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{ .x_rot = x_rot, .w_q = w_gu, .w_s = s_gu, .inds = inds, .y_out = y1_base });
        _ = try encodeHint8MoeDecodeS2WsumShared(ctx.dev, &ctx.pipelines, &enc, .{ .act_rot = act_rot, .w_q = w_dn, .w_s = s_dn, .inds = inds, .scores = scores, .sh_down = sh_down, .sg_logit = sg_logit, .y_out = y2_base });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base_count = ctx.pipelines.count();

    // 2. Load-time prewarm adds exactly 2 specialized FC pipelines (S1 + S2).
    _ = try prewarmHint8MoeDecodeS1Fc(ctx.dev, &ctx.pipelines, e_dim, n_dim, h_dim, topk);
    _ = try prewarmHint8MoeDecodeS2Fc(ctx.dev, &ctx.pipelines, e_dim, h_dim, i_dim, topk);
    try std.testing.expectEqual(base_count + 2, ctx.pipelines.count());

    // 3. Subsequent fail-closed FC dispatch hits prewarmed pipelines with zero request-time compiles & 0-ULP parity.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try encodeHint8MoeDecodeS1Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x_rot = x_rot, .w_q = w_gu, .w_s = s_gu, .inds = inds, .y_out = y1_fc });
        _ = try encodeHint8MoeDecodeS2WsumSharedFc(ctx.dev, &ctx.pipelines, &enc, .{ .act_rot = act_rot, .w_q = w_dn, .w_s = s_dn, .inds = inds, .scores = scores, .sh_down = sh_down, .sg_logit = sg_logit, .y_out = y2_fc });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(base_count + 2, ctx.pipelines.count());
    try std.testing.expectEqualSlices(u16, y1_base.hostSlice(u16).?, y1_fc.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, y2_base.hostSlice(u16).?, y2_fc.hostSlice(u16).?);
}

test "qwen4_model: Q4G64MoeDecodeS1+S2 function-constant specialization matches runtime 0-ULP and fails closed" {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const e_dim: u32 = 16;
    const h_dim: u32 = 256;
    const i_dim: u32 = 128;
    const topk: u32 = 4;

    const w_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(2 * i_dim), @intCast(h_dim / 8) }, .uint32);
    const sc_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(2 * i_dim), @intCast(h_dim / 64) }, .bfloat16);
    const bi_gu = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(2 * i_dim), @intCast(h_dim / 64) }, .bfloat16);
    const w_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim / 8) }, .uint32);
    const sc_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim / 64) }, .bfloat16);
    const bi_dn = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(i_dim / 64) }, .bfloat16);
    const x_in = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
    const inds = try arena.allocTensor(&.{@intCast(topk)}, .uint32);
    const scores = try arena.allocTensor(&.{@intCast(topk)}, .bfloat16);
    const sh_down = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
    const sg_logit = try arena.allocTensor(&.{1}, .bfloat16);
    const act_base = try arena.allocTensor(&.{ @intCast(topk), @intCast(i_dim) }, .bfloat16);
    const act_fc = try arena.allocTensor(&.{ @intCast(topk), @intCast(i_dim) }, .bfloat16);
    const y_base = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);
    const y_fc = try arena.allocTensor(&.{ 1, @intCast(h_dim) }, .bfloat16);

    var seed: u64 = 0x51a7_7305;
    const nextRand = struct {
        fn u(s: *u64) u32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @truncate(s.* >> 32);
        }
        fn bf(s: *u64) u16 {
            const v: f32 = (@as(f32, @floatFromInt(u(s) & 0xFFFF)) / 32768.0 - 1.0) * 0.35;
            const b: u32 = @bitCast(v);
            return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
        }
    };
    for (w_gu.hostSlice(u32).?) |*v| v.* = nextRand.u(&seed);
    for (w_dn.hostSlice(u32).?) |*v| v.* = nextRand.u(&seed);
    for ([_]qs.Tensor{ sc_gu, bi_gu, sc_dn, bi_dn, x_in, scores, sh_down, sg_logit }) |t| {
        for (t.hostSlice(u16).?) |*v| v.* = nextRand.bf(&seed);
    }
    for (inds.hostSlice(u32).?) |*v| v.* = nextRand.u(&seed) % e_dim;

    // 1. Fail-closed before prewarm + runtime reference.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try std.testing.expectError(error.PipelineNotPrepared, encodeQ4G64MoeDecodeS1SwigluFc(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .w_q = w_gu,
            .scales = sc_gu,
            .biases = bi_gu,
            .inds = inds,
            .act_out = act_fc,
        }));
        try std.testing.expectError(error.PipelineNotPrepared, encodeQ4G64MoeDecodeS2SumSharedFc(ctx.dev, &ctx.pipelines, &enc, .{
            .act_in = act_base,
            .w_q = w_dn,
            .scales = sc_dn,
            .biases = bi_dn,
            .inds = inds,
            .scores = scores,
            .sh_down = sh_down,
            .sg_logit = sg_logit,
            .y_out = y_fc,
        }));
        _ = try encodeQ4G64MoeDecodeS1Swiglu(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .w_q = w_gu,
            .scales = sc_gu,
            .biases = bi_gu,
            .inds = inds,
            .act_out = act_base,
        });
        enc.memoryBarrierBuffers();
        _ = try encodeQ4G64MoeDecodeS2SumShared(ctx.dev, &ctx.pipelines, &enc, .{
            .act_in = act_base,
            .w_q = w_dn,
            .scales = sc_dn,
            .biases = bi_dn,
            .inds = inds,
            .scores = scores,
            .sh_down = sh_down,
            .sg_logit = sg_logit,
            .y_out = y_base,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base_count = ctx.pipelines.count();

    // 2. Load-time prewarm adds exactly 2 specialized FC pipelines (S1 + S2).
    _ = try prewarmQ4G64MoeDecodeS1Fc(ctx.dev, &ctx.pipelines, e_dim, i_dim, h_dim, topk);
    _ = try prewarmQ4G64MoeDecodeS2Fc(ctx.dev, &ctx.pipelines, e_dim, h_dim, i_dim, topk);
    try std.testing.expectEqual(base_count + 2, ctx.pipelines.count());

    // 3. Fail-closed FC path executes with zero request-time compiles and 0-ULP parity.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try encodeQ4G64MoeDecodeS1SwigluFc(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .w_q = w_gu,
            .scales = sc_gu,
            .biases = bi_gu,
            .inds = inds,
            .act_out = act_fc,
        });
        enc.memoryBarrierBuffers();
        _ = try encodeQ4G64MoeDecodeS2SumSharedFc(ctx.dev, &ctx.pipelines, &enc, .{
            .act_in = act_fc,
            .w_q = w_dn,
            .scales = sc_dn,
            .biases = bi_dn,
            .inds = inds,
            .scores = scores,
            .sh_down = sh_down,
            .sg_logit = sg_logit,
            .y_out = y_fc,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(base_count + 2, ctx.pipelines.count());
    try std.testing.expectEqualSlices(u16, act_base.hostSlice(u16).?, act_fc.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, y_base.hostSlice(u16).?, y_fc.hostSlice(u16).?);
}
