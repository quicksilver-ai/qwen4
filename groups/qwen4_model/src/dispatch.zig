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

const op_contract = qs.op_contract;

pub const Dflash2DynConvParams = graphs.Dflash2DynConvParams;
pub const Dflash2DynConvRmsNormParams = graphs.Dflash2DynConvRmsNormParams;
pub const Dflash2TargetTapParams = graphs.Dflash2TargetTapParams;

pub const PleRowFormat = enum(u8) {
    bf16 = 0,
    hint4l_g16 = 1,
    hint4xl_g16_m8 = 2,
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(bufs.table, comptime bufSlot(root, "table"));
    try enc.setTensorReadOnly(bufs.params_i64, comptime bufSlot(root, "params_i64"));
    try enc.setTensorReadOnly(bufs.toks, comptime bufSlot(root, "toks"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try enc.dispatchThreadgroups(grid, tg);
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(bufs.table, comptime bufSlot(root, "table"));
    try enc.setTensorReadOnly(bufs.params_i64, comptime bufSlot(root, "params_i64"));
    try enc.setTensorReadOnly(bufs.ids_2d, comptime bufSlot(root, "ids_2d"));
    try enc.setTensorReadOnly(bufs.prev_hist, comptime bufSlot(root, "prev_hist"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try enc.dispatchThreadgroups(grid, tg);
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
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(bufs.x_in, comptime bufSlot(root, "x_in"));
        try enc.setTensorReadOnly(bufs.base_w, comptime bufSlot(root, "base_w"));
        try enc.setTensorReadOnly(bufs.dyn_flat, comptime bufSlot(root, "dyn_flat"));
        try enc.setTensor(bufs.y_out, comptime bufSlot(root, "y_out"));
        try enc.setValue(Dflash2DynConvParams, &p, comptime paramsSlot(root));
        try enc.dispatchThreadgroups(grid, tg);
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
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(bufs.x_in, comptime bufSlot(root, "x_in"));
        try enc.setTensorReadOnly(bufs.base_w, comptime bufSlot(root, "base_w"));
        try enc.setTensorReadOnly(bufs.dyn_flat, comptime bufSlot(root, "dyn_flat"));
        try enc.setTensorReadOnly(res, comptime bufSlot(root, "res"));
        try enc.setTensor(bufs.y_out, comptime bufSlot(root, "y_out"));
        try enc.setValue(Dflash2DynConvParams, &p, comptime paramsSlot(root));
        try enc.dispatchThreadgroups(grid, tg);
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

    enc.setPipeline(pso);
    try enc.setTensorReadOnly(bufs.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(bufs.base_w, comptime bufSlot(root, "base_w"));
    try enc.setTensorReadOnly(bufs.dyn_flat, comptime bufSlot(root, "dyn_flat"));
    try enc.setTensorReadOnly(bufs.res, comptime bufSlot(root, "res"));
    try enc.setTensorReadOnly(bufs.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensor(bufs.res_out, comptime bufSlot(root, "res_out"));
    try enc.setTensor(bufs.norm_out, comptime bufSlot(root, "norm_out"));
    try enc.setValue(Dflash2DynConvRmsNormParams, &p, comptime paramsSlot(root));
    try enc.dispatchThreadgroups(grid, tg);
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(bufs.h_streams, comptime bufSlot(root, "h_streams"));
    try enc.setTensor(bufs.tap_out, comptime bufSlot(root, "tap_out"));
    try enc.setValue(Dflash2TargetTapParams, &p, comptime paramsSlot(root));
    try enc.dispatchThreadgroups(grid, tg);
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
