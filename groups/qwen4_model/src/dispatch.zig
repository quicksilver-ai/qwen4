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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(spec.r_inds, comptime bufSlot(root, "r_inds"));
    try enc.setTensorReadOnly(spec.r_scores, comptime bufSlot(root, "r_scores"));
    try enc.setTensor(spec.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensor(spec.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensor(spec.sorted_weights, comptime bufSlot(root, "sorted_weights"));
    try enc.setValue(MoeRouteSortParams, &p, comptime paramsSlot(root));
    try enc.dispatchThreadgroups(grid, tg);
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(spec.conv_w, comptime bufSlot(root, "conv_w"));
    try enc.setTensor(spec.conv_state_io, comptime bufSlot(root, "conv_state_io"));
    try enc.setTensorReadOnly(spec.qkv_in, comptime bufSlot(root, "qkv_in"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setTensor(spec.k_out, comptime bufSlot(root, "k_out"));
    try enc.setTensor(spec.v_out, comptime bufSlot(root, "v_out"));
    try enc.setValue(GdnConvQkNormParams, &p, comptime paramsSlot(root));
    try enc.dispatchThreadgroups(grid, tg);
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(spec.a_in, comptime bufSlot(root, "a_in"));
    try enc.setTensorReadOnly(spec.a_log, comptime bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.b_in, comptime bufSlot(root, "b_in"));
    try enc.setTensor(spec.g_out, comptime bufSlot(root, "g_out"));
    try enc.setTensor(spec.beta_out, comptime bufSlot(root, "beta_out"));
    try enc.setValue(GdnDecayBetaParams, &p, comptime paramsSlot(root));
    try enc.dispatchThreadgroups(grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(spec.gate_sum, comptime bufSlot(root, "gate_sum"));
    try enc.setTensor(spec.g_sig_out, comptime bufSlot(root, "g_sig_out"));
    try enc.setValue(graphs.PleGateSigParams, &p, comptime paramsSlot(root));
    try enc.dispatchThreadgroups(grid, tg);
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(spec.qkvi, comptime bufSlot(root, "qkvi"));
    try enc.setTensor(spec.q_raw, comptime bufSlot(root, "q_raw"));
    try enc.setTensor(spec.q_gate, comptime bufSlot(root, "q_gate"));
    try enc.setTensor(spec.k_raw, comptime bufSlot(root, "k_raw"));
    try enc.setTensor(spec.v_raw, comptime bufSlot(root, "v_raw"));
    try enc.setTensor(spec.qsa_qk_raw, comptime bufSlot(root, "qsa_qk_raw"));
    try enc.setTensor(spec.qsa_k_raw, comptime bufSlot(root, "qsa_k_raw"));
    try enc.setValue(graphs.QkviSplitParams, &p, comptime paramsSlot(root));
    try enc.dispatchThreadgroups(grid, tg);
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
    const p: graphs.Hint4lUnpackG16U64Params = .{
        .total_rows = spec.total_rows,
        .k_dim = spec.k_dim,
    };
    const total_chunks16: u64 = rows_u64 * (k_u64 / 16);
    const chunks_per_tg: u64 = 256 * 32;
    const grid_x: u32 = std.math.cast(u32, (total_chunks16 + chunks_per_tg - 1) / chunks_per_tg) orelse return error.InvalidShape;
    const grid = [3]u32{ grid_x, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(spec.w_pack, comptime bufSlot(root, "w_pack"));
    try enc.setTensorReadOnly(spec.m_scales, comptime bufSlot(root, "m_scales"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(graphs.Hint4lUnpackG16U64Params, &p, comptime paramsSlot(root));
    try enc.dispatchThreadgroups(grid, tg);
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
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(spec.src_u32, comptime bufSlot(root, "src_u32"));
    try enc.setTensor(spec.out_sink, comptime bufSlot(root, "out_sink"));
    try enc.setValue(graphs.GpuPrefaultPagesParams, &p, comptime paramsSlot(root));
    try enc.dispatchThreadgroups(grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}
