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
const contracts = @import("contracts.zig");
const kernel_hook = @import("kernel_hook.zig");

const op_contract = qs.op_contract;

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
pub const Dflash2DynConvRmsNormRaggedParams = graphs.Dflash2DynConvRmsNormRaggedParams;
pub const Dflash2TargetTapParams = graphs.Dflash2TargetTapParams;

pub const PleRowFormat = enum(u8) {
    bf16 = 0,
    hint4l_g16 = 1,
    hint4xl_g16_m8 = 2,
    q4_g32 = 3,
    hint4v2_s16d16 = 4,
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
    dim: u32,
    ngram_sz: u32,
    w_len: u32 = 0,
    format: PleRowFormat,
};

fn pleRowReadBytes(format: PleRowFormat, dim: u32) DispatchError!u64 {
    if (dim == 0) return error.InvalidShape;
    return switch (format) {
        .bf16 => try op_contract.checkedMulU64(dim, 2),
        .hint4l_g16 => if (dim <= 128) 72 else error.InvalidShape,
        .hint4xl_g16_m8, .hint4v2_s16d16 => if (dim <= 128) 76 else error.InvalidShape,
        .q4_g32 => if (dim <= 128) 80 else error.InvalidShape,
    };
}

pub fn verifyPleParamsMatch(
    params_i64: qs.Tensor,
    total_tokens: u32,
    n_heads: u32,
    ngram_sz: u32,
    dim: u32,
    format: PleRowFormat,
    w_len_opt: ?u32,
) DispatchError!u64 {
    if (n_heads == 0 or n_heads > 32) return error.InvalidShape;
    const min_row_bytes = try pleRowReadBytes(format, dim);
    const need_len: usize = if (w_len_opt != null) 81 else 80;
    const ps = params_i64.hostSlice(i64) orelse return error.InvalidShape;
    if (ps.len < need_len) return error.InvalidShape;
    if (ps[0] != @as(i64, total_tokens)) return error.InvalidShape;
    if (ps[1] != @as(i64, n_heads)) return error.InvalidShape;
    const hpn = ps[2];
    if (hpn <= 0) return error.InvalidShape;
    if (ps[3] != @as(i64, ngram_sz)) return error.InvalidShape;
    if (ps[5] != @as(i64, dim)) return error.InvalidShape;
    const row_bytes_i64 = ps[6];
    if (row_bytes_i64 <= 0) return error.InvalidShape;
    const row_bytes: u64 = @intCast(row_bytes_i64);
    if (row_bytes < min_row_bytes) return error.InvalidShape;
    const max_order: i64 = 2 + @divTrunc(@as(i64, n_heads) - 1, hpn);
    if (max_order > @as(i64, ngram_sz)) return error.InvalidShape;
    if (w_len_opt) |w_len| {
        if (ps[80] != @as(i64, w_len)) return error.InvalidShape;
    }
    var max_row_end: u64 = 0;
    for (0..@as(usize, n_heads)) |h| {
        const vocab_i = ps[16 + h];
        const off_i = ps[48 + h];
        if (vocab_i <= 0 or off_i < 0) return error.InvalidShape;
        const end_row = try op_contract.checkedAddU64(@intCast(off_i), @intCast(vocab_i));
        if (end_row > max_row_end) max_row_end = end_row;
    }
    const table_bytes = try op_contract.checkedMulU64(max_row_end, row_bytes);
    return (try op_contract.checkedAddU64(table_bytes, 7)) / 8;
}

pub fn verifyIndexBounds(idx_tensor: qs.Tensor, count: u32, upper_excl: u32) DispatchError!void {
    if (upper_excl == 0) return error.InvalidShape;
    const slice = idx_tensor.hostSlice(i32) orelse return error.InvalidShape;
    if (slice.len < count) return error.InvalidShape;
    const limit: i32 = std.math.cast(i32, upper_excl) orelse return error.InvalidShape;
    for (slice[0..count]) |v| {
        if (v < 0 or v >= limit) return error.InvalidShape;
    }
}

fn encodePleHostGraph(
    comptime g: fusion.tree.Graph,
    comptime bundle: qs.KernelBundle,
    comptime ple_route: contracts.PleRoute,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: PleGatherHostBuffers,
    opts: PleGatherOptions,
) DispatchError!DispatchResult {
    if (opts.n_heads == 0 or opts.n_heads > 32) return error.InvalidShape;
    const table_u64_elems = try verifyPleParamsMatch(bufs.params_i64, opts.total_tokens, opts.n_heads, opts.ngram_sz, opts.dim, opts.format, null);
    const facts: op_contract.Facts(contracts.PleGatherHostArg) = .init(.{
        .table = bufs.table.facts(),
        .toks = bufs.toks.facts(),
        .params_i64 = bufs.params_i64.facts(),
        .out = bufs.out.facts(),
    });
    const val = try op_contract.validate(&contracts.PLE_GATHER_HOST_CONTRACT, ple_route, &facts, .{
        .total_tokens = opts.total_tokens,
        .n_heads = opts.n_heads,
        .ngram_sz = opts.ngram_sz,
        .dim = opts.dim,
        .table_u64_elems = table_u64_elems,
    });
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;
    const root = g.single;
    const grid = [3]u32{ ceilDiv(val.dims.total_rows, 4), 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    const ticket = val.ticket();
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
    comptime ple_route: contracts.PleRoute,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: PleGatherDeviceBuffers,
    opts: PleGatherOptions,
) DispatchError!DispatchResult {
    if (opts.n_heads == 0 or opts.n_heads > 32) return error.InvalidShape;
    const table_u64_elems = try verifyPleParamsMatch(bufs.params_i64, opts.total_tokens, opts.n_heads, opts.ngram_sz, opts.dim, opts.format, opts.w_len);
    const facts: op_contract.Facts(contracts.PleGatherDeviceArg) = .init(.{
        .table = bufs.table.facts(),
        .ids_2d = bufs.ids_2d.facts(),
        .prev_hist = bufs.prev_hist.facts(),
        .params_i64 = bufs.params_i64.facts(),
        .out = bufs.out.facts(),
    });
    const val = try op_contract.validate(&contracts.PLE_GATHER_DEVICE_CONTRACT, ple_route, &facts, .{
        .total_tokens = opts.total_tokens,
        .n_heads = opts.n_heads,
        .ngram_sz = opts.ngram_sz,
        .dim = opts.dim,
        .w_len = opts.w_len,
        .table_u64_elems = table_u64_elems,
    });
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;
    const root = g.single;
    const grid = [3]u32{ ceilDiv(val.dims.total_rows, 4), 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    const ticket = val.ticket();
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
        .bf16 => encodePleHostGraph(graphs.graph_qwen4_ple_gather_host_bf16, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_host_bf16_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_host_bf16_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_host_bf16_metal_math_mode }, .bf16, dev, cache, enc, bufs, opts),
        .hint4l_g16 => encodePleHostGraph(graphs.graph_qwen4_ple_gather_host_hint4l, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_host_hint4l_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_host_hint4l_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_host_hint4l_metal_math_mode }, .hint4l_g16, dev, cache, enc, bufs, opts),
        .hint4xl_g16_m8 => encodePleHostGraph(graphs.graph_qwen4_ple_gather_host_hint4xl, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_host_hint4xl_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_host_hint4xl_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_host_hint4xl_metal_math_mode }, .hint4xl_g16_m8, dev, cache, enc, bufs, opts),
        .q4_g32 => encodePleHostGraph(graphs.graph_qwen4_ple_gather_host_q4_g32, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_host_q4_g32_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_host_q4_g32_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_host_q4_g32_metal_math_mode }, .q4_g32, dev, cache, enc, bufs, opts),
        .hint4v2_s16d16 => encodePleHostGraph(graphs.graph_qwen4_ple_gather_host_hint4v2_s16d16, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_host_hint4v2_s16d16_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_host_hint4v2_s16d16_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_host_hint4v2_s16d16_metal_math_mode }, .hint4v2_s16d16, dev, cache, enc, bufs, opts),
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
        .bf16 => encodePleDeviceGraph(graphs.graph_qwen4_ple_gather_dev_bf16, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_dev_bf16_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_dev_bf16_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_dev_bf16_metal_math_mode }, .bf16, dev, cache, enc, bufs, opts),
        .hint4l_g16 => encodePleDeviceGraph(graphs.graph_qwen4_ple_gather_dev_hint4l, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_dev_hint4l_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_dev_hint4l_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_dev_hint4l_metal_math_mode }, .hint4l_g16, dev, cache, enc, bufs, opts),
        .hint4xl_g16_m8 => encodePleDeviceGraph(graphs.graph_qwen4_ple_gather_dev_hint4xl, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_dev_hint4xl_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_dev_hint4xl_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_dev_hint4xl_metal_math_mode }, .hint4xl_g16_m8, dev, cache, enc, bufs, opts),
        .q4_g32 => encodePleDeviceGraph(graphs.graph_qwen4_ple_gather_dev_q4_g32, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_dev_q4_g32_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_dev_q4_g32_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_dev_q4_g32_metal_math_mode }, .q4_g32, dev, cache, enc, bufs, opts),
        .hint4v2_s16d16 => encodePleDeviceGraph(graphs.graph_qwen4_ple_gather_dev_hint4v2_s16d16, .{ .fn_name_z = fusion_gen.qwen4_ple_gather_dev_hint4v2_s16d16_metal_fn, .msl_source = fusion_gen.qwen4_ple_gather_dev_hint4v2_s16d16_metal_msl, .math_mode = fusion_gen.qwen4_ple_gather_dev_hint4v2_s16d16_metal_math_mode }, .hint4v2_s16d16, dev, cache, enc, bufs, opts),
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
    if (opts.stage > 1) return error.InvalidShape;
    const dc_route: contracts.DynConvRoute = if (opts.stage == 0) .stage0 else .stage1;
    const facts: op_contract.Facts(contracts.DynConvArg) = .init(.{
        .x_in = bufs.x_in.facts(),
        .base_w = bufs.base_w.facts(),
        .dyn_flat = bufs.dyn_flat.facts(),
        .res = if (bufs.res) |r| r.facts() else null,
        .y_out = bufs.y_out.facts(),
    });
    const val = try op_contract.validate(&contracts.DFLASH2_DYN_CONV_CONTRACT, dc_route, &facts, .{
        .b_dim = opts.b_dim,
        .lb_dim = opts.lb_dim,
        .h_dim = opts.h_dim,
        .ks_dim = opts.ks_dim,
        .gs_dim = opts.gs_dim,
        .stage = opts.stage,
    });

    const p: Dflash2DynConvParams = .{
        .b_dim = opts.b_dim,
        .lb_dim = opts.lb_dim,
        .h_dim = opts.h_dim,
        .ks_dim = opts.ks_dim,
        .gs_dim = opts.gs_dim,
        .stage = opts.stage,
    };
    const grid = [3]u32{ ceilDiv(val.dims.lb_h, 256), opts.b_dim, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();

    if (opts.stage == 0) {
        const root = graphs.graph_qwen4_dflash2_dyn_conv_stage0.single;
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_dflash2_dyn_conv_stage0_metal_fn,
            .msl_source = fusion_gen.qwen4_dflash2_dyn_conv_stage0_metal_msl,
            .math_mode = fusion_gen.qwen4_dflash2_dyn_conv_stage0_metal_math_mode,
        });
        if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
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
    const facts: op_contract.Facts(contracts.DynConvRmsNormArg) = .init(.{
        .x_in = bufs.x_in.facts(),
        .base_w = bufs.base_w.facts(),
        .dyn_flat = bufs.dyn_flat.facts(),
        .res = bufs.res.facts(),
        .norm_w = bufs.norm_w.facts(),
        .res_out = bufs.res_out.facts(),
        .norm_out = bufs.norm_out.facts(),
    });
    const val = try op_contract.validate(&contracts.DFLASH2_DYN_CONV_RMSNORM_CONTRACT, .metal, &facts, .{
        .b_dim = opts.b_dim,
        .lb_dim = opts.lb_dim,
        .h_dim = opts.h_dim,
        .ks_dim = opts.ks_dim,
        .gs_dim = opts.gs_dim,
    });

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

    const ticket = val.ticket();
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

/// Packed 4-word request descriptor matching `turbonax` `RequestTable` (`{place, row0, rows, pos}`).
pub const Dflash2DynConvRmsNormRaggedReq = struct {
    place: u32,
    row0: u32,
    rows: u32,
    pos: u32,
};

pub const Dflash2DynConvRmsNormRaggedBuffers = struct {
    x_in: qs.Tensor,
    base_w: qs.Tensor,
    dyn_flat: qs.Tensor,
    res: qs.Tensor,
    req_table: qs.Tensor,
    norm_w: qs.Tensor,
    res_out: qs.Tensor,
    norm_out: qs.Tensor,
};

pub const Dflash2DynConvRmsNormRaggedOptions = struct {
    requests: []const Dflash2DynConvRmsNormRaggedReq,
    total_rows: u32,
    h_dim: u32,
    ks_dim: u32,
    gs_dim: u32,
    eps: f32,
};

fn validateDflash2DynConvRmsNormRaggedRequests(
    requests: []const Dflash2DynConvRmsNormRaggedReq,
    total_rows: u32,
) DispatchError!u32 {
    if (requests.len == 0 or requests.len > 256 or total_rows == 0) {
        return error.InvalidShape;
    }
    var max_rows: u32 = 0;
    for (requests, 0..) |a, i| {
        if (a.rows == 0) return error.InvalidShape;
        const a_end: u64 = @as(u64, a.row0) + @as(u64, a.rows);
        if (a_end > total_rows) return error.InvalidShape;
        if (a.rows > max_rows) max_rows = a.rows;
        for (requests[i + 1 ..]) |b| {
            const b_end: u64 = @as(u64, b.row0) + @as(u64, b.rows);
            if (@as(u64, a.row0) < b_end and @as(u64, b.row0) < a_end) return error.InvalidShape;
        }
    }
    return max_rows;
}

/// Encodes packed-ragged multi-request Stage-1 DynConv + residual + RMSNorm on the single-owner
/// `Dflash2DynConvRmsNormCore` (`qwen4_dflash2_dyn_conv_rmsnorm_ragged`).
/// Validates pairwise-disjoint `[row0, row0 + rows)` inside `0..total_rows` and writes `req_table`
/// from validated `opts.requests` before bind.
pub fn encodeDflash2DynConvRmsNormRagged(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Dflash2DynConvRmsNormRaggedBuffers,
    opts: Dflash2DynConvRmsNormRaggedOptions,
) DispatchError!DispatchResult {
    if (!std.math.isFinite(opts.eps) or opts.eps < 0.0) {
        return error.InvalidShape;
    }
    const max_rows = try validateDflash2DynConvRmsNormRaggedRequests(opts.requests, opts.total_rows);
    const b_dim: u32 = @intCast(opts.requests.len);
    const facts: op_contract.Facts(contracts.DynConvRmsNormRaggedArg) = .init(.{
        .x_in = bufs.x_in.facts(),
        .base_w = bufs.base_w.facts(),
        .dyn_flat = bufs.dyn_flat.facts(),
        .res = bufs.res.facts(),
        .req_table = bufs.req_table.facts(),
        .norm_w = bufs.norm_w.facts(),
        .res_out = bufs.res_out.facts(),
        .norm_out = bufs.norm_out.facts(),
    });
    const val = try op_contract.validate(&contracts.DFLASH2_DYN_CONV_RMSNORM_RAGGED_CONTRACT, .metal, &facts, .{
        .b_dim = b_dim,
        .total_rows = opts.total_rows,
        .max_rows = max_rows,
        .h_dim = opts.h_dim,
        .ks_dim = opts.ks_dim,
        .gs_dim = opts.gs_dim,
    });

    const rt_dst = bufs.req_table.hostSlice(u32) orelse return error.InvalidShape;
    if (rt_dst.len < opts.requests.len * 4) return error.InvalidShape;

    const root = graphs.graph_qwen4_dflash2_dyn_conv_rmsnorm_ragged.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_dflash2_dyn_conv_rmsnorm_ragged_metal_fn,
        .msl_source = fusion_gen.qwen4_dflash2_dyn_conv_rmsnorm_ragged_metal_msl,
        .math_mode = fusion_gen.qwen4_dflash2_dyn_conv_rmsnorm_ragged_metal_math_mode,
    });
    const tg_x = alignUp32(ceilDiv(opts.h_dim, 4));
    if (pso.max_tg_threads < tg_x) return error.OccupancyFloorViolated;

    for (opts.requests, 0..) |r, bi| {
        rt_dst[bi * 4 + 0] = r.place;
        rt_dst[bi * 4 + 1] = r.row0;
        rt_dst[bi * 4 + 2] = r.rows;
        rt_dst[bi * 4 + 3] = r.pos;
    }

    const p: Dflash2DynConvRmsNormRaggedParams = .{
        .b_dim = b_dim,
        .lb_dim = max_rows,
        .h_dim = opts.h_dim,
        .ks_dim = opts.ks_dim,
        .gs_dim = opts.gs_dim,
        .eps_bits = @bitCast(opts.eps),
    };
    const grid = [3]u32{ 1, max_rows, b_dim };
    const tg = [3]u32{ tg_x, 1, 1 };

    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(bufs.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(bufs.base_w, comptime bufSlot(root, "base_w"));
    try enc.setTensorReadOnly(bufs.dyn_flat, comptime bufSlot(root, "dyn_flat"));
    try enc.setTensorReadOnly(bufs.res, comptime bufSlot(root, "res"));
    try enc.setTensorReadOnly(bufs.req_table, comptime bufSlot(root, "req_table"));
    try enc.setTensorReadOnly(bufs.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensor(bufs.res_out, comptime bufSlot(root, "res_out"));
    try enc.setTensor(bufs.norm_out, comptime bufSlot(root, "norm_out"));
    try enc.setValue(Dflash2DynConvRmsNormRaggedParams, &p, comptime paramsSlot(root));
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
    comptime tap_route: contracts.TargetTapRoute,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Dflash2TargetTapBuffers,
    opts: Dflash2TargetTapOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.TargetTapArg) = .init(.{
        .h_streams = bufs.h_streams.facts(),
        .tap_out = bufs.tap_out.facts(),
    });
    const val = try op_contract.validate(&contracts.DFLASH2_TARGET_TAP_CONTRACT, tap_route, &facts, .{
        .m_rows = opts.m_rows,
        .hc_count = opts.hc_count,
        .h_dim = opts.h_dim,
        .num_taps = opts.num_taps,
        .tap_idx = opts.tap_idx,
    });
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
    const grid = [3]u32{ ceilDiv(val.dims.total, 256), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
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
        .mean => encodeTapGraph(graphs.graph_qwen4_dflash2_target_tap_mean, .{ .fn_name_z = fusion_gen.qwen4_dflash2_target_tap_mean_metal_fn, .msl_source = fusion_gen.qwen4_dflash2_target_tap_mean_metal_msl, .math_mode = fusion_gen.qwen4_dflash2_target_tap_mean_metal_math_mode }, .mean, dev, cache, enc, bufs, opts),
        .sum => encodeTapGraph(graphs.graph_qwen4_dflash2_target_tap_sum, .{ .fn_name_z = fusion_gen.qwen4_dflash2_target_tap_sum_metal_fn, .msl_source = fusion_gen.qwen4_dflash2_target_tap_sum_metal_msl, .math_mode = fusion_gen.qwen4_dflash2_target_tap_sum_metal_math_mode }, .sum, dev, cache, enc, bufs, opts),
        .stream0 => encodeTapGraph(graphs.graph_qwen4_dflash2_target_tap_stream0, .{ .fn_name_z = fusion_gen.qwen4_dflash2_target_tap_stream0_metal_fn, .msl_source = fusion_gen.qwen4_dflash2_target_tap_stream0_metal_msl, .math_mode = fusion_gen.qwen4_dflash2_target_tap_stream0_metal_math_mode }, .stream0, dev, cache, enc, bufs, opts),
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
    comptime contract: *const op_contract.OpContract(contracts.MoeRouteSortArg, contracts.MetalRoute, contracts.MoeRouteSortScalars, contracts.MoeRouteSortDims),
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: MoeRouteSortSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.MoeRouteSortArg) = .init(.{
        .r_inds = spec.r_inds.facts(),
        .r_scores = spec.r_scores.facts(),
        .expert_offsets = spec.expert_offsets.facts(),
        .token_indices = spec.token_indices.facts(),
        .sorted_weights = spec.sorted_weights.facts(),
    });
    const val = try op_contract.validate(contract, .metal, &facts, .{
        .m_tokens = spec.m_tokens,
        .topk = spec.topk,
        .num_experts = spec.num_experts,
    });
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const tg_x: u32 = if (val.dims.total <= 128) 32 else 512;
    if (pso.max_tg_threads < tg_x) return error.OccupancyFloorViolated;
    const root = g.single;
    const p: MoeRouteSortParams = .{
        .m_tokens = spec.m_tokens,
        .topk = spec.topk,
        .num_experts = spec.num_experts,
    };
    const grid = [3]u32{ 1, 1, 1 };
    const tg = [3]u32{ tg_x, 1, 1 };
    const ticket = val.ticket();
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
        }, &contracts.MOE_ROUTE_SORT_BF16_CONTRACT, dev, cache, enc, spec),
        .float32 => encodeMoeRouteSortGraph(graphs.graph_qwen4_moe_route_sort_f32, .{
            .fn_name_z = fusion_gen.qwen4_moe_route_sort_f32_metal_fn,
            .msl_source = fusion_gen.qwen4_moe_route_sort_f32_metal_msl,
            .math_mode = fusion_gen.qwen4_moe_route_sort_f32_metal_math_mode,
        }, &contracts.MOE_ROUTE_SORT_F32_CONTRACT, dev, cache, enc, spec),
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
    const facts: op_contract.Facts(contracts.MoeRouterTopkMlxArg) = .init(.{
        .logits = spec.logits.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
    });
    const val = try op_contract.validate(&contracts.MOE_ROUTER_TOPK_MLX_CONTRACT, .metal, &facts, .{ .topk = spec.topk });

    const root = graphs.graph_qwen4_moe_router_topk_mlx_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_moe_router_topk_mlx_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_moe_router_topk_mlx_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_moe_router_topk_mlx_bf16_metal_math_mode,
    });
    if (pso.simd_width != 32) return error.OccupancyFloorViolated;
    const p: graphs.MoeRouterTopkMlxParams = .{ .topk = spec.topk, .num_experts = val.dims.num_e };
    const grid = [3]u32{ 1, val.dims.m_rows, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    const ticket = val.ticket();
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
    const facts: op_contract.Facts(contracts.GdnConvQkNormArg) = .init(.{
        .qkv_in = spec.qkv_in.facts(),
        .conv_w = spec.conv_w.facts(),
        .conv_state_io = spec.conv_state_io.facts(),
        .q_out = spec.q_out.facts(),
        .k_out = spec.k_out.facts(),
        .v_out = spec.v_out.facts(),
    });
    const val = try op_contract.validate(&contracts.GDN_CONV_QK_NORM_CONTRACT, .metal, &facts, .{
        .m_rows = spec.m_rows,
        .hk = spec.hk,
        .hv = spec.hv,
        .dk = spec.dk,
        .conv_k = spec.conv_k,
        .qkv_stride = spec.qkv_stride,
    });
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
    const ticket = val.ticket();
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
    /// Opt-in overflow-safe exact F32 gate `g = -(exp(a_log) * softplus_f32_exact(a + dt_bias))`
    /// matching oQ4e `GdnOq4eDecodeStepCore` (`M=1..16`) and `GdnWyPrepV6Core(GateF32=true)` (`M>=64`).
    /// Defaults to `false` so HINT8/HINT4L callers keep 0-byte AIR parity.
    gate_f32: bool = false,
};

pub fn encodeGdnDecayBeta(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnDecayBetaSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.GdnDecayBetaArg) = .init(.{
        .a_in = spec.a_in.facts(),
        .b_in = spec.b_in.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .g_out = spec.g_out.facts(),
        .beta_out = spec.beta_out.facts(),
    });
    const route: contracts.GdnDecayBetaRoute = if (spec.gate_f32) .f32_gate else .default;
    const val = try op_contract.validate(&contracts.GDN_DECAY_BETA_CONTRACT, route, &facts, .{
        .m_rows = spec.m_rows,
        .hv = spec.hv,
        .a_stride = spec.a_stride,
        .b_stride = spec.b_stride,
        .b_off = spec.b_off,
    });
    const root = graphs.graph_qwen4_gdn_decay_beta_bf16.single;
    const root_f32 = graphs.graph_qwen4_gdn_decay_beta_f32_gate_bf16.single;
    comptime {
        std.debug.assert(bufSlot(root, "a_in") == bufSlot(root_f32, "a_in"));
        std.debug.assert(bufSlot(root, "a_log") == bufSlot(root_f32, "a_log"));
        std.debug.assert(bufSlot(root, "dt_bias") == bufSlot(root_f32, "dt_bias"));
        std.debug.assert(bufSlot(root, "b_in") == bufSlot(root_f32, "b_in"));
        std.debug.assert(bufSlot(root, "g_out") == bufSlot(root_f32, "g_out"));
        std.debug.assert(bufSlot(root, "beta_out") == bufSlot(root_f32, "beta_out"));
        std.debug.assert(paramsSlot(root) == paramsSlot(root_f32));
    }
    const bundle: qs.KernelBundle = if (spec.gate_f32) .{
        .fn_name_z = fusion_gen.qwen4_gdn_decay_beta_f32_gate_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_gdn_decay_beta_f32_gate_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_gdn_decay_beta_f32_gate_bf16_metal_math_mode,
    } else .{
        .fn_name_z = fusion_gen.qwen4_gdn_decay_beta_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_gdn_decay_beta_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_gdn_decay_beta_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: GdnDecayBetaParams = .{
        .m_rows = spec.m_rows,
        .hv = spec.hv,
        .a_stride = spec.a_stride,
        .b_stride = spec.b_stride,
        .b_off = spec.b_off,
    };
    const grid = [3]u32{ ceilDiv(val.dims.total, 256), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.a_in, comptime bufSlot(root, "a_in"));
    try enc.setTensorReadOnly(spec.a_log, comptime bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.b_in, comptime bufSlot(root, "b_in"));
    try enc.setTensor(spec.g_out, comptime bufSlot(root, "g_out"));
    try enc.setTensor(spec.beta_out, comptime bufSlot(root, "beta_out"));
    try enc.setValue(GdnDecayBetaParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, if (spec.gate_f32) root_f32.map.id else root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub fn encodeGdnDecayBetaLinear(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnDecayBetaSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.GdnDecayBetaArg) = .init(.{
        .a_in = spec.a_in.facts(),
        .b_in = spec.b_in.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .g_out = spec.g_out.facts(),
        .beta_out = spec.beta_out.facts(),
    });
    const val = try op_contract.validate(&contracts.GDN_DECAY_BETA_CONTRACT, .linear, &facts, .{
        .m_rows = spec.m_rows,
        .hv = spec.hv,
        .a_stride = spec.a_stride,
        .b_stride = spec.b_stride,
        .b_off = spec.b_off,
    });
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
    const grid = [3]u32{ ceilDiv(val.dims.total, 256), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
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
    const facts: op_contract.Facts(contracts.GdnStockArg) = .init(.{
        .q_in = spec.q_in.facts(),
        .k_in = spec.k_in.facts(),
        .v_in = spec.v_in.facts(),
        .g_in = spec.g_in.facts(),
        .beta_in = spec.beta_in.facts(),
        .state_io = spec.state_io.facts(),
        .y_out = spec.y_out.facts(),
    });
    const scalars: contracts.GdnStockScalars = .{
        .m_rows = spec.m_rows,
        .hk = spec.hk,
        .hv = spec.hv,
    };
    const p: graphs.GdnStockParams = .{
        .m_rows = spec.m_rows,
        .hk = spec.hk,
        .hv = spec.hv,
    };
    const grid = [3]u32{ 1, 32, spec.hv };
    const tg = [3]u32{ 128, 1, 1 };
    if (spec.state_io.dtype == .bfloat16) {
        const val = try op_contract.validate(&contracts.GDN_STOCK_BF16_CONTRACT, .metal, &facts, scalars);
        const ticket = val.ticket();
        const root = graphs.graph_qwen4_gdn_stock_bf16.single;
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_gdn_stock_bf16_metal_fn,
            .msl_source = fusion_gen.qwen4_gdn_stock_bf16_metal_msl,
            .math_mode = fusion_gen.qwen4_gdn_stock_bf16_metal_math_mode,
        });
        if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;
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
    } else if (spec.state_io.dtype == .float32) {
        const val = try op_contract.validate(&contracts.GDN_STOCK_F32_CONTRACT, .metal, &facts, scalars);
        const ticket = val.ticket();
        const root = graphs.graph_qwen4_gdn_stock_f32.single;
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_gdn_stock_f32_metal_fn,
            .msl_source = fusion_gen.qwen4_gdn_stock_f32_metal_msl,
            .math_mode = fusion_gen.qwen4_gdn_stock_f32_metal_math_mode,
        });
        if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;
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
        return error.InvalidDType;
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
    const facts: op_contract.Facts(contracts.PleGateSigArg) = .init(.{
        .gate_sum = spec.gate_sum.facts(),
        .g_sig_out = spec.g_sig_out.facts(),
    });
    const val = try op_contract.validate(&contracts.PLE_GATE_SIG_CONTRACT, .metal, &facts, {});
    const count = val.dims.count;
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
    const ticket = val.ticket();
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
    const facts: op_contract.Facts(contracts.QkviSplitArg) = .init(.{
        .qkvi = spec.qkvi.facts(),
        .q_raw = spec.q_raw.facts(),
        .q_gate = spec.q_gate.facts(),
        .k_raw = spec.k_raw.facts(),
        .v_raw = spec.v_raw.facts(),
        .qsa_qk_raw = spec.qsa_qk_raw.facts(),
        .qsa_k_raw = spec.qsa_k_raw.facts(),
    });
    const val = try op_contract.validate(&contracts.QKVI_SPLIT_CONTRACT, .metal, &facts, .{ .m_rows = spec.m_rows });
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
    const ticket = val.ticket();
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
    const facts: op_contract.Facts(contracts.Hint4lUnpackArg) = .init(.{
        .w_pack = spec.w_pack.facts(),
        .m_scales = spec.m_scales.facts(),
        .q_out = spec.q_out.facts(),
    });
    const val = try op_contract.validate(&contracts.HINT4L_UNPACK_G16_U64_CONTRACT, .metal, &facts, .{
        .total_rows = spec.total_rows,
        .k_dim = spec.k_dim,
    });
    const root = graphs.graph_qwen4_hint4l_unpack_g16_u64.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_hint4l_unpack_g16_u64_metal_fn,
        .msl_source = fusion_gen.qwen4_hint4l_unpack_g16_u64_metal_msl,
        .math_mode = fusion_gen.qwen4_hint4l_unpack_g16_u64_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const total_blocks = val.dims.total_blocks;
    const grid_x: u32 = if (spec.max_tgs > 0) @min(total_blocks, spec.max_tgs) else total_blocks;
    const p: graphs.Hint4lUnpackG16U64Params = .{
        .total_rows = spec.total_rows,
        .k_dim = spec.k_dim,
        .grid_blocks = grid_x,
    };
    const grid = [3]u32{ grid_x, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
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
    const facts: op_contract.Facts(contracts.GpuPrefaultArg) = .init(.{
        .src_u32 = spec.src_u32.facts(),
        .out_sink = spec.out_sink.facts(),
    });
    const val = try op_contract.validate(&contracts.GPU_PREFAULT_PAGES_CONTRACT, .metal, &facts, .{ .num_pages = spec.num_pages });
    const root = graphs.graph_qwen4_gpu_prefault_pages_u32.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_gpu_prefault_pages_u32_metal_fn,
        .msl_source = fusion_gen.qwen4_gpu_prefault_pages_u32_metal_msl,
        .math_mode = fusion_gen.qwen4_gpu_prefault_pages_u32_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: graphs.GpuPrefaultPagesParams = .{ .num_pages = spec.num_pages };
    const grid = [3]u32{ val.dims.grid_x, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.src_u32, comptime bufSlot(root, "src_u32"));
    try enc.setTensor(spec.out_sink, comptime bufSlot(root, "out_sink"));
    try enc.setValue(graphs.GpuPrefaultPagesParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub const GpuWriteTouchPagesSpec = struct {
    /// Destination buffer `[num_pages, 4096] uint32` (writes 1 zero `u32` per 16 KiB page).
    dst_u32: qs.Tensor,
    /// Number of 16 KiB pages to write-touch (`>= 1`).
    num_pages: u32,
};

pub fn encodeGpuWriteTouchPages(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GpuWriteTouchPagesSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.GpuWriteTouchArg) = .init(.{
        .dst_u32 = spec.dst_u32.facts(),
    });
    const val = try op_contract.validate(&contracts.GPU_WRITE_TOUCH_PAGES_CONTRACT, .metal, &facts, .{ .num_pages = spec.num_pages });
    const root = graphs.graph_qwen4_gpu_write_touch_pages_u32.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_gpu_write_touch_pages_u32_metal_fn,
        .msl_source = fusion_gen.qwen4_gpu_write_touch_pages_u32_metal_msl,
        .math_mode = fusion_gen.qwen4_gpu_write_touch_pages_u32_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: graphs.GpuWriteTouchPagesParams = .{ .num_pages = spec.num_pages };
    const grid = [3]u32{ val.dims.grid_x, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(spec.dst_u32, comptime bufSlot(root, "dst_u32"));
    try enc.setValue(graphs.GpuWriteTouchPagesParams, &p, comptime paramsSlot(root));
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
    const facts: op_contract.Facts(contracts.RopeInvFreqArg) = .init(.{
        .out_f32 = spec.out_f32.facts(),
    });
    const val = try op_contract.validate(&contracts.ROPE_INV_FREQ_F32_CONTRACT, .metal, &facts, {});
    const half_dim = val.dims.half_dim;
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
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(spec.out_f32, comptime bufSlot(root, "out_f32"));
    try enc.setValue(graphs.RopeInvFreqF32Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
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
    const facts: op_contract.Facts(contracts.QuantBf16ToQ4G64Arg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .scales = spec.scales.facts(),
        .biases = spec.biases.facts(),
    });
    const val = try op_contract.validate(&contracts.QUANT_BF16_TO_Q4_G64_CONTRACT, .metal, &facts, {});
    const total_groups = val.dims.total_groups;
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
    const ticket = val.ticket();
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
    const facts: op_contract.Facts(contracts.Q4G64MoeS1Arg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .scales = spec.scales.facts(),
        .biases = spec.biases.facts(),
        .inds = spec.inds.facts(),
        .act_out = spec.act_out.facts(),
    });
    const val = try op_contract.validate(&contracts.Q4_G64_MOE_DECODE_S1_CONTRACT, .metal, &facts, {});
    const root = graphs.graph_qwen4_q4_g64_moe_decode_s1_swiglu.single;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_fn,
        .msl_source = fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_msl,
        .math_mode = fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_math_mode,
    };
    const p: graphs.Q4G64MoeDecodeS1Params = .{
        .e_dim = val.dims.e_dim,
        .i_dim = val.dims.i_dim,
        .h_dim = val.dims.h_dim,
        .topk = val.dims.topk,
    };
    const grid = [3]u32{ ceilDiv(val.dims.i_dim, 8), val.dims.topk, 1 };
    const tg = [3]u32{ 64, 1, 1 };
    const ticket = val.ticket();
    const pso = if (comptime require_fc) blk: {
        const fc = try buildQ4G64MoeDecodeS1FnConstants(p.e_dim, p.i_dim, p.h_dim, p.topk);
        const pso_fc = try cache.requireBundleFc(dev, bundle, &fc);
        if (pso_fc.max_tg_threads < 64) return error.OccupancyFloorViolated;
        try fusion.params.bindSpecialized(root, enc, ticket, pso_fc, &p);
        break :blk pso_fc;
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        if (pso_rt.max_tg_threads < 64) return error.OccupancyFloorViolated;
        try enc.bindPipeline(ticket, pso_rt);
        try enc.setValue(graphs.Q4G64MoeDecodeS1Params, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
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
    const facts: op_contract.Facts(contracts.Q4G64MoeS2Arg) = .init(.{
        .act_in = spec.act_in.facts(),
        .w_q = spec.w_q.facts(),
        .scales = spec.scales.facts(),
        .biases = spec.biases.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .sh_down = spec.sh_down.facts(),
        .sg_logit = spec.sg_logit.facts(),
        .y_out = spec.y_out.facts(),
    });
    const val = try op_contract.validate(&contracts.Q4_G64_MOE_DECODE_S2_CONTRACT, .metal, &facts, {});
    const root = graphs.graph_qwen4_q4_g64_moe_decode_s2_sum_shared.single;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_fn,
        .msl_source = fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_msl,
        .math_mode = fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_math_mode,
    };
    const p: graphs.Q4G64MoeDecodeS2Params = .{
        .e_dim = val.dims.e_dim,
        .h_dim = val.dims.h_dim,
        .i_dim = val.dims.i_dim,
        .topk = val.dims.topk,
    };
    const grid = [3]u32{ ceilDiv(val.dims.h_dim, 8), 1, 1 };
    const tg = [3]u32{ 64, 1, 1 };
    const ticket = val.ticket();
    const pso = if (comptime require_fc) blk: {
        const fc = try buildQ4G64MoeDecodeS2FnConstants(p.e_dim, p.h_dim, p.i_dim, p.topk);
        const pso_fc = try cache.requireBundleFc(dev, bundle, &fc);
        if (pso_fc.max_tg_threads < 64) return error.OccupancyFloorViolated;
        try fusion.params.bindSpecialized(root, enc, ticket, pso_fc, &p);
        break :blk pso_fc;
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        if (pso_rt.max_tg_threads < 64) return error.OccupancyFloorViolated;
        try enc.bindPipeline(ticket, pso_rt);
        try enc.setValue(graphs.Q4G64MoeDecodeS2Params, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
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
    const facts: op_contract.Facts(contracts.ArgmaxStage1Arg) = .init(.{
        .logits = spec.logits.facts(),
        .mask = if (spec.suppress_mask) |sm| sm.facts() else null,
        .part_val = spec.part_val.facts(),
        .part_idx = spec.part_idx.facts(),
        .nonfinite_flag = spec.nonfinite_flag.facts(),
    });
    const val = try op_contract.validate(&contracts.ARGMAX_FINITE_F32_STAGE1_CONTRACT, .metal, &facts, {});
    const root1 = graphs.graph_qwen4_argmax_finite_f32_stage1.single;
    const pso1 = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_argmax_finite_f32_stage1_metal_fn,
        .msl_source = fusion_gen.qwen4_argmax_finite_f32_stage1_metal_msl,
        .math_mode = fusion_gen.qwen4_argmax_finite_f32_stage1_metal_math_mode,
    });
    if (pso1.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p1: graphs.ArgmaxFiniteF32Stage1Params = .{
        .m_rows = val.dims.m_rows,
        .vocab = val.dims.vocab,
        .has_mask = if (spec.suppress_mask != null) 1 else 0,
    };
    const grid1 = [3]u32{ 64, val.dims.m_rows, 1 };
    const tg1 = [3]u32{ 256, 1, 1 };
    const ticket1 = val.ticket();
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
    if (spec.logits.ndim != 2 or spec.logits.shape[0] <= 0) return error.InvalidShape;
    const m_rows: u32 = @intCast(spec.logits.shape[0]);
    const facts2: op_contract.Facts(contracts.ArgmaxStage2Arg) = .init(.{
        .part_val = spec.part_val.facts(),
        .part_idx = spec.part_idx.facts(),
        .out_ids = spec.out_ids.facts(),
    });
    const val2 = try op_contract.validate(&contracts.ARGMAX_FINITE_F32_STAGE2_CONTRACT, .metal, &facts2, .{
        .m_rows = m_rows,
        .dst_offset = spec.dst_offset,
    });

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
    const ticket2 = val2.ticket();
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

fn encodeTopKFiniteF32Route(
    comptime tk_route: contracts.TopKRoute,
    comptime g1: fusion.tree.Graph,
    comptime b1: qs.KernelBundle,
    comptime g2: fusion.tree.Graph,
    comptime b2: qs.KernelBundle,
    comptime s2_tg_threads: u32,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TopKFiniteF32Spec,
) DispatchError!DispatchResult {
    const facts1: op_contract.Facts(contracts.TopKStage1Arg) = .init(.{
        .logits = spec.logits.facts(),
        .mask = if (spec.suppress_mask) |sm| sm.facts() else null,
        .part_val = spec.part_val.facts(),
        .part_idx = spec.part_idx.facts(),
        .nonfinite_flag = spec.nonfinite_flag.facts(),
    });
    const val1 = try op_contract.validate(&contracts.TOPK_FINITE_F32_STAGE1_CONTRACT, tk_route, &facts1, .{ .k_req = spec.k_req });
    const facts2: op_contract.Facts(contracts.TopKStage2Arg) = .init(.{
        .part_val = spec.part_val.facts(),
        .part_idx = spec.part_idx.facts(),
        .out_val = spec.out_val.facts(),
        .out_idx = spec.out_idx.facts(),
    });
    const val2 = try op_contract.validate(&contracts.TOPK_FINITE_F32_STAGE2_CONTRACT, tk_route, &facts2, .{
        .m_rows = val1.dims.m_rows,
        .k_req = spec.k_req,
    });

    const root1 = g1.single;
    const pso1 = try cache.getOrCompileBundle(dev, b1);
    if (pso1.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p1: graphs.TopKFiniteF32Stage1Params = .{
        .m_rows = val1.dims.m_rows,
        .vocab = val1.dims.vocab,
        .k_req = spec.k_req,
        .has_mask = if (spec.suppress_mask != null) 1 else 0,
    };
    const grid1 = [3]u32{ 64, val1.dims.m_rows, 1 };
    const tg1 = [3]u32{ 256, 1, 1 };
    const ticket1 = val1.ticket();
    try enc.bindPipeline(ticket1, pso1);
    try enc.setTensorReadOnly(spec.logits, comptime bufSlot(root1, "logits"));
    try enc.setTensorReadOnly(spec.suppress_mask orelse spec.logits, comptime bufSlot(root1, "mask"));
    try enc.setTensor(spec.part_val, comptime bufSlot(root1, "part_val"));
    try enc.setTensor(spec.part_idx, comptime bufSlot(root1, "part_idx"));
    try enc.setTensor(spec.nonfinite_flag, comptime bufSlot(root1, "nonfinite_flag"));
    try enc.setValue(graphs.TopKFiniteF32Stage1Params, &p1, comptime paramsSlot(root1));
    try dispatchWithHook(enc, ticket1, root1.map.id, grid1, tg1);

    enc.memoryBarrierBuffers();

    const root2 = g2.single;
    const pso2 = try cache.getOrCompileBundle(dev, b2);
    if (pso2.max_tg_threads < s2_tg_threads) return error.OccupancyFloorViolated;
    const p2: graphs.TopKFiniteF32Stage2Params = .{
        .m_rows = val1.dims.m_rows,
        .k_req = spec.k_req,
    };
    const grid2 = [3]u32{ val1.dims.m_rows, 1, 1 };
    const tg2 = [3]u32{ s2_tg_threads, 1, 1 };
    const ticket2 = val2.ticket();
    try enc.bindPipeline(ticket2, pso2);
    try enc.setTensorReadOnly(spec.part_val, comptime bufSlot(root2, "part_val"));
    try enc.setTensorReadOnly(spec.part_idx, comptime bufSlot(root2, "part_idx"));
    try enc.setTensor(spec.out_val, comptime bufSlot(root2, "out_val"));
    try enc.setTensor(spec.out_idx, comptime bufSlot(root2, "out_idx"));
    try enc.setValue(graphs.TopKFiniteF32Stage2Params, &p2, comptime paramsSlot(root2));
    try dispatchWithHook(enc, ticket2, root2.map.id, grid2, tg2);

    return .{ .grid = grid2, .tg = tg2, .max_tg_threads = @min(pso1.max_tg_threads, pso2.max_tg_threads) };
}

pub fn encodeTopKFiniteF32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TopKFiniteF32Spec,
) DispatchError!DispatchResult {
    if (spec.k_req == 1) {
        return encodeTopKFiniteF32Route(
            .k1,
            graphs.graph_qwen4_topk_finite_f32_stage1_k1,
            .{
                .fn_name_z = fusion_gen.qwen4_topk_finite_f32_stage1_k1_metal_fn,
                .msl_source = fusion_gen.qwen4_topk_finite_f32_stage1_k1_metal_msl,
                .math_mode = fusion_gen.qwen4_topk_finite_f32_stage1_k1_metal_math_mode,
            },
            graphs.graph_qwen4_topk_finite_f32_stage2_k1,
            .{
                .fn_name_z = fusion_gen.qwen4_topk_finite_f32_stage2_k1_metal_fn,
                .msl_source = fusion_gen.qwen4_topk_finite_f32_stage2_k1_metal_msl,
                .math_mode = fusion_gen.qwen4_topk_finite_f32_stage2_k1_metal_math_mode,
            },
            64,
            dev,
            cache,
            enc,
            spec,
        );
    }
    return encodeTopKFiniteF32Route(
        .general,
        graphs.graph_qwen4_topk_finite_f32_stage1,
        .{
            .fn_name_z = fusion_gen.qwen4_topk_finite_f32_stage1_metal_fn,
            .msl_source = fusion_gen.qwen4_topk_finite_f32_stage1_metal_msl,
            .math_mode = fusion_gen.qwen4_topk_finite_f32_stage1_metal_math_mode,
        },
        graphs.graph_qwen4_topk_finite_f32_stage2,
        .{
            .fn_name_z = fusion_gen.qwen4_topk_finite_f32_stage2_metal_fn,
            .msl_source = fusion_gen.qwen4_topk_finite_f32_stage2_metal_msl,
            .math_mode = fusion_gen.qwen4_topk_finite_f32_stage2_metal_math_mode,
        },
        512,
        dev,
        cache,
        enc,
        spec,
    );
}

// ── 12c. Two-Stage Deterministic BF16 Argmax & Top-K (K <= 64) + Non-Finite Detector ──

pub const ArgmaxFiniteBf16Stage1Spec = struct {
    /// Input logits `[M, V]` bfloat16 (16-byte aligned `byte_offset`).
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

pub fn encodeArgmaxFiniteBf16Stage1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ArgmaxFiniteBf16Stage1Spec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.ArgmaxStage1Arg) = .init(.{
        .logits = spec.logits.facts(),
        .mask = if (spec.suppress_mask) |sm| sm.facts() else null,
        .part_val = spec.part_val.facts(),
        .part_idx = spec.part_idx.facts(),
        .nonfinite_flag = spec.nonfinite_flag.facts(),
    });
    const val = try op_contract.validate(&contracts.ARGMAX_FINITE_BF16_STAGE1_CONTRACT, .metal, &facts, {});
    const root1 = graphs.graph_qwen4_argmax_finite_bf16_stage1.single;
    const pso1 = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_argmax_finite_bf16_stage1_metal_fn,
        .msl_source = fusion_gen.qwen4_argmax_finite_bf16_stage1_metal_msl,
        .math_mode = fusion_gen.qwen4_argmax_finite_bf16_stage1_metal_math_mode,
    });
    if (pso1.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p1: graphs.ArgmaxFiniteBf16Stage1Params = .{
        .m_rows = val.dims.m_rows,
        .vocab = val.dims.vocab,
        .has_mask = if (spec.suppress_mask != null) 1 else 0,
    };
    const grid1 = [3]u32{ 64, val.dims.m_rows, 1 };
    const tg1 = [3]u32{ 256, 1, 1 };
    const ticket1 = val.ticket();
    try enc.bindPipeline(ticket1, pso1);
    try enc.setTensorReadOnly(spec.logits, comptime bufSlot(root1, "logits"));
    try enc.setTensorReadOnly(spec.suppress_mask orelse spec.logits, comptime bufSlot(root1, "mask"));
    try enc.setTensor(spec.part_val, comptime bufSlot(root1, "part_val"));
    try enc.setTensor(spec.part_idx, comptime bufSlot(root1, "part_idx"));
    try enc.setTensor(spec.nonfinite_flag, comptime bufSlot(root1, "nonfinite_flag"));
    try enc.setValue(graphs.ArgmaxFiniteBf16Stage1Params, &p1, comptime paramsSlot(root1));
    try dispatchWithHook(enc, ticket1, root1.map.id, grid1, tg1);
    return .{ .grid = grid1, .tg = tg1, .max_tg_threads = pso1.max_tg_threads };
}

pub const ArgmaxFiniteBf16Spec = struct {
    /// Input logits `[M, V]` bfloat16 (16-byte aligned `byte_offset`).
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

pub fn encodeArgmaxFiniteBf16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: ArgmaxFiniteBf16Spec,
) DispatchError!DispatchResult {
    if (spec.logits.ndim != 2 or spec.logits.shape[0] <= 0) return error.InvalidShape;
    const m_rows: u32 = @intCast(spec.logits.shape[0]);
    const facts2: op_contract.Facts(contracts.ArgmaxStage2Arg) = .init(.{
        .part_val = spec.part_val.facts(),
        .part_idx = spec.part_idx.facts(),
        .out_ids = spec.out_ids.facts(),
    });
    const val2 = try op_contract.validate(&contracts.ARGMAX_FINITE_F32_STAGE2_CONTRACT, .metal, &facts2, .{
        .m_rows = m_rows,
        .dst_offset = spec.dst_offset,
    });

    const r1 = try encodeArgmaxFiniteBf16Stage1(dev, cache, enc, .{
        .logits = spec.logits,
        .part_val = spec.part_val,
        .part_idx = spec.part_idx,
        .nonfinite_flag = spec.nonfinite_flag,
        .suppress_mask = spec.suppress_mask,
    });

    enc.memoryBarrierBuffers();

    // Reuse existing F32 Stage-2 kernel unchanged (`part_val: f32`, `part_idx: i32`).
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
    const ticket2 = val2.ticket();
    try enc.bindPipeline(ticket2, pso2);
    try enc.setTensorReadOnly(spec.part_val, comptime bufSlot(root2, "part_val"));
    try enc.setTensorReadOnly(spec.part_idx, comptime bufSlot(root2, "part_idx"));
    try enc.setTensor(spec.out_ids, comptime bufSlot(root2, "out_ids"));
    try enc.setValue(graphs.ArgmaxFiniteF32Stage2Params, &p2, comptime paramsSlot(root2));
    try dispatchWithHook(enc, ticket2, root2.map.id, grid2, tg2);

    return .{ .grid = grid2, .tg = tg2, .max_tg_threads = @min(r1.max_tg_threads, pso2.max_tg_threads) };
}

pub const TopKFiniteBf16Spec = struct {
    /// Input logits `[M, V]` bfloat16 (`M >= 1`, `V >= 1`, 16-byte aligned `byte_offset`).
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

fn encodeTopKFiniteBf16Route(
    comptime tk_route: contracts.TopKRoute,
    comptime g1: fusion.tree.Graph,
    comptime b1: qs.KernelBundle,
    comptime g2: fusion.tree.Graph,
    comptime b2: qs.KernelBundle,
    comptime s2_tg_threads: u32,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TopKFiniteBf16Spec,
) DispatchError!DispatchResult {
    const facts1: op_contract.Facts(contracts.TopKStage1Arg) = .init(.{
        .logits = spec.logits.facts(),
        .mask = if (spec.suppress_mask) |sm| sm.facts() else null,
        .part_val = spec.part_val.facts(),
        .part_idx = spec.part_idx.facts(),
        .nonfinite_flag = spec.nonfinite_flag.facts(),
    });
    const val1 = try op_contract.validate(&contracts.TOPK_FINITE_BF16_STAGE1_CONTRACT, tk_route, &facts1, .{ .k_req = spec.k_req });
    const facts2: op_contract.Facts(contracts.TopKStage2Arg) = .init(.{
        .part_val = spec.part_val.facts(),
        .part_idx = spec.part_idx.facts(),
        .out_val = spec.out_val.facts(),
        .out_idx = spec.out_idx.facts(),
    });
    const val2 = try op_contract.validate(&contracts.TOPK_FINITE_F32_STAGE2_CONTRACT, tk_route, &facts2, .{
        .m_rows = val1.dims.m_rows,
        .k_req = spec.k_req,
    });

    const root1 = g1.single;
    const pso1 = try cache.getOrCompileBundle(dev, b1);
    if (pso1.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p1: graphs.TopKFiniteBf16Stage1Params = .{
        .m_rows = val1.dims.m_rows,
        .vocab = val1.dims.vocab,
        .k_req = spec.k_req,
        .has_mask = if (spec.suppress_mask != null) 1 else 0,
    };
    const grid1 = [3]u32{ 64, val1.dims.m_rows, 1 };
    const tg1 = [3]u32{ 256, 1, 1 };
    const ticket1 = val1.ticket();
    try enc.bindPipeline(ticket1, pso1);
    try enc.setTensorReadOnly(spec.logits, comptime bufSlot(root1, "logits"));
    try enc.setTensorReadOnly(spec.suppress_mask orelse spec.logits, comptime bufSlot(root1, "mask"));
    try enc.setTensor(spec.part_val, comptime bufSlot(root1, "part_val"));
    try enc.setTensor(spec.part_idx, comptime bufSlot(root1, "part_idx"));
    try enc.setTensor(spec.nonfinite_flag, comptime bufSlot(root1, "nonfinite_flag"));
    try enc.setValue(graphs.TopKFiniteBf16Stage1Params, &p1, comptime paramsSlot(root1));
    try dispatchWithHook(enc, ticket1, root1.map.id, grid1, tg1);

    enc.memoryBarrierBuffers();

    // Reuse existing F32 Stage-2 kernel unchanged (`part_val: f32`, `part_idx: i32`).
    const root2 = g2.single;
    const pso2 = try cache.getOrCompileBundle(dev, b2);
    if (pso2.max_tg_threads < s2_tg_threads) return error.OccupancyFloorViolated;
    const p2: graphs.TopKFiniteF32Stage2Params = .{
        .m_rows = val1.dims.m_rows,
        .k_req = spec.k_req,
    };
    const grid2 = [3]u32{ val1.dims.m_rows, 1, 1 };
    const tg2 = [3]u32{ s2_tg_threads, 1, 1 };
    const ticket2 = val2.ticket();
    try enc.bindPipeline(ticket2, pso2);
    try enc.setTensorReadOnly(spec.part_val, comptime bufSlot(root2, "part_val"));
    try enc.setTensorReadOnly(spec.part_idx, comptime bufSlot(root2, "part_idx"));
    try enc.setTensor(spec.out_val, comptime bufSlot(root2, "out_val"));
    try enc.setTensor(spec.out_idx, comptime bufSlot(root2, "out_idx"));
    try enc.setValue(graphs.TopKFiniteF32Stage2Params, &p2, comptime paramsSlot(root2));
    try dispatchWithHook(enc, ticket2, root2.map.id, grid2, tg2);

    return .{ .grid = grid2, .tg = tg2, .max_tg_threads = @min(pso1.max_tg_threads, pso2.max_tg_threads) };
}

pub fn encodeTopKFiniteBf16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TopKFiniteBf16Spec,
) DispatchError!DispatchResult {
    if (spec.k_req == 1) {
        return encodeTopKFiniteBf16Route(
            .k1,
            graphs.graph_qwen4_topk_finite_bf16_stage1_k1,
            .{
                .fn_name_z = fusion_gen.qwen4_topk_finite_bf16_stage1_k1_metal_fn,
                .msl_source = fusion_gen.qwen4_topk_finite_bf16_stage1_k1_metal_msl,
                .math_mode = fusion_gen.qwen4_topk_finite_bf16_stage1_k1_metal_math_mode,
            },
            graphs.graph_qwen4_topk_finite_f32_stage2_k1,
            .{
                .fn_name_z = fusion_gen.qwen4_topk_finite_f32_stage2_k1_metal_fn,
                .msl_source = fusion_gen.qwen4_topk_finite_f32_stage2_k1_metal_msl,
                .math_mode = fusion_gen.qwen4_topk_finite_f32_stage2_k1_metal_math_mode,
            },
            64,
            dev,
            cache,
            enc,
            spec,
        );
    }
    return encodeTopKFiniteBf16Route(
        .general,
        graphs.graph_qwen4_topk_finite_bf16_stage1,
        .{
            .fn_name_z = fusion_gen.qwen4_topk_finite_bf16_stage1_metal_fn,
            .msl_source = fusion_gen.qwen4_topk_finite_bf16_stage1_metal_msl,
            .math_mode = fusion_gen.qwen4_topk_finite_bf16_stage1_metal_math_mode,
        },
        graphs.graph_qwen4_topk_finite_f32_stage2,
        .{
            .fn_name_z = fusion_gen.qwen4_topk_finite_f32_stage2_metal_fn,
            .msl_source = fusion_gen.qwen4_topk_finite_f32_stage2_metal_msl,
            .math_mode = fusion_gen.qwen4_topk_finite_f32_stage2_metal_math_mode,
        },
        512,
        dev,
        cache,
        enc,
        spec,
    );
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
    const facts: op_contract.Facts(contracts.Hint8MoeS1Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .w_q = spec.w_q.facts(),
        .w_s = spec.w_s.facts(),
        .inds = spec.inds.facts(),
        .y_out = spec.y_out.facts(),
    });
    const val = try op_contract.validate(&contracts.HINT8_MOE_DECODE_S1_CONTRACT, .metal, &facts, {});
    const root = graphs.graph_qwen4_hint8_moe_decode_s1.single;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_hint8_moe_decode_s1_metal_fn,
        .msl_source = fusion_gen.qwen4_hint8_moe_decode_s1_metal_msl,
        .math_mode = fusion_gen.qwen4_hint8_moe_decode_s1_metal_math_mode,
    };
    const p: graphs.Hint8MoeDecodeS1Params = .{
        .e_dim = val.dims.e_dim,
        .n_dim = val.dims.n_dim,
        .k_dim = val.dims.k_dim,
        .topk = val.dims.topk,
    };
    const grid = [3]u32{ ceilDiv(val.dims.n_dim, 8), val.dims.topk, val.dims.m_dim };
    const tg = [3]u32{ 64, 1, 1 };
    const ticket = val.ticket();
    const pso = if (comptime require_fc) blk: {
        const fc = try buildHint8MoeDecodeS1FnConstants(p.e_dim, p.n_dim, p.k_dim, p.topk);
        const pso_fc = try cache.requireBundleFc(dev, bundle, &fc);
        if (pso_fc.max_tg_threads < 64) return error.OccupancyFloorViolated;
        try fusion.params.bindSpecialized(root, enc, ticket, pso_fc, &p);
        break :blk pso_fc;
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        if (pso_rt.max_tg_threads < 64) return error.OccupancyFloorViolated;
        try enc.bindPipeline(ticket, pso_rt);
        try enc.setValue(graphs.Hint8MoeDecodeS1Params, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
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
    const facts: op_contract.Facts(contracts.Hint8MoeS2Arg) = .init(.{
        .act_rot = spec.act_rot.facts(),
        .w_q = spec.w_q.facts(),
        .w_s = spec.w_s.facts(),
        .inds = spec.inds.facts(),
        .scores = spec.scores.facts(),
        .sh_down = spec.sh_down.facts(),
        .sg_logit = spec.sg_logit.facts(),
        .y_out = spec.y_out.facts(),
    });
    const val = try op_contract.validate(&contracts.HINT8_MOE_DECODE_S2_CONTRACT, .metal, &facts, {});
    const root = graphs.graph_qwen4_hint8_moe_decode_s2_wsum_shared.single;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_fn,
        .msl_source = fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_msl,
        .math_mode = fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_math_mode,
    };
    const p: graphs.Hint8MoeDecodeS2Params = .{
        .e_dim = val.dims.e_dim,
        .h_dim = val.dims.h_dim,
        .i_dim = val.dims.i_dim,
        .topk = val.dims.topk,
    };
    const grid = [3]u32{ ceilDiv(val.dims.h_dim, 4), val.dims.m_dim, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    const ticket = val.ticket();
    const pso = if (comptime require_fc) blk: {
        const fc = try buildHint8MoeDecodeS2FnConstants(p.e_dim, p.h_dim, p.i_dim, p.topk);
        const pso_fc = try cache.requireBundleFc(dev, bundle, &fc);
        if (pso_fc.max_tg_threads < 32) return error.OccupancyFloorViolated;
        try fusion.params.bindSpecialized(root, enc, ticket, pso_fc, &p);
        break :blk pso_fc;
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        if (pso_rt.max_tg_threads < 32) return error.OccupancyFloorViolated;
        try enc.bindPipeline(ticket, pso_rt);
        try enc.setValue(graphs.Hint8MoeDecodeS2Params, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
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
    conv_cat: qs.Tensor, // [src_rows, ch] bf16
    conv_w: qs.Tensor, // [ch, 1, K] or [ch, K] bf16
    tap_idx: qs.Tensor, // [W * K] i32
    gv: qs.Tensor, // [W, ch] or [W, hc, h] bf16
    stream_in: qs.Tensor, // [W, ch] or [W, hc, h] bf16
    out: qs.Tensor, // [W, ch] or [W, hc, h] bf16
    src_rows: u32,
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
    const facts: op_contract.Facts(contracts.PleTreeConvAddArg) = .init(.{
        .conv_cat = spec.conv_cat.facts(),
        .conv_w = spec.conv_w.facts(),
        .tap_idx = spec.tap_idx.facts(),
        .gv = spec.gv.facts(),
        .stream_in = spec.stream_in.facts(),
        .out = spec.out.facts(),
    });
    const val = try op_contract.validate(&contracts.PLE_TREE_CONV_ADD_CONTRACT, .metal, &facts, .{
        .src_rows = spec.src_rows,
        .w_nodes = spec.w_nodes,
        .ch = spec.ch,
        .k_size = spec.k_size,
    });
    const n_taps = std.math.mul(u32, spec.w_nodes, spec.k_size) catch return error.InvalidShape;
    try verifyIndexBounds(spec.tap_idx, n_taps, spec.src_rows);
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
    const ticket = val.ticket();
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
    src: qs.Tensor, // [src_rows, width] bf16
    row_idx: qs.Tensor, // [n_rows] i32
    dst: qs.Tensor, // [n_rows, width] bf16
    src_rows: u32,
    n_rows: u32,
    width: u32,
    /// Set `true` only when `row_idx` is populated by an earlier GPU kernel in the same
    /// submission (e.g. `qwen4_spec_verify_greedy`), skipping host-memory `verifyIndexBounds`
    /// so the CPU never races with an in-flight GPU write.
    device_written_idx: bool = false,
};

pub fn encodeRowGatherBf16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: RowGatherBf16Args,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.RowGatherBf16Arg) = .init(.{
        .src = args.src.facts(),
        .row_idx = args.row_idx.facts(),
        .dst = args.dst.facts(),
    });
    const val = try op_contract.validate(&contracts.ROW_GATHER_BF16_CONTRACT, .metal, &facts, .{
        .src_rows = args.src_rows,
        .n_rows = args.n_rows,
        .width = args.width,
    });
    if (!args.device_written_idx) {
        try verifyIndexBounds(args.row_idx, args.n_rows, args.src_rows);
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
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.src, comptime bufSlot(root, "src"));
    try enc.setTensorReadOnly(args.row_idx, comptime bufSlot(root, "row_idx"));
    try enc.setTensor(args.dst, comptime bufSlot(root, "dst"));
    try enc.setValue(graphs.RowGatherBf16Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub const RowGatherF32Args = struct {
    src: qs.Tensor, // [src_rows, width] f32
    row_idx: qs.Tensor, // [n_rows] i32
    dst: qs.Tensor, // [n_rows, width] f32
    src_rows: u32,
    n_rows: u32,
    width: u32,
    device_written_idx: bool = false,
};

pub fn encodeRowGatherF32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: RowGatherF32Args,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.RowGatherBf16Arg) = .init(.{
        .src = args.src.facts(),
        .row_idx = args.row_idx.facts(),
        .dst = args.dst.facts(),
    });
    const val = try op_contract.validate(&contracts.ROW_GATHER_F32_CONTRACT, .metal, &facts, .{
        .src_rows = args.src_rows,
        .n_rows = args.n_rows,
        .width = args.width,
    });
    if (!args.device_written_idx) {
        try verifyIndexBounds(args.row_idx, args.n_rows, args.src_rows);
    }
    const root = graphs.graph_qwen4_row_gather_f32.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_row_gather_f32_metal_fn,
        .msl_source = fusion_gen.qwen4_row_gather_f32_metal_msl,
        .math_mode = fusion_gen.qwen4_row_gather_f32_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: graphs.RowGatherF32Params = .{
        .n_rows = args.n_rows,
        .width = args.width,
    };
    const grid = [3]u32{ ceilDiv(args.width, 256), args.n_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.src, comptime bufSlot(root, "src"));
    try enc.setTensorReadOnly(args.row_idx, comptime bufSlot(root, "row_idx"));
    try enc.setTensor(args.dst, comptime bufSlot(root, "dst"));
    try enc.setValue(graphs.RowGatherF32Params, &p, comptime paramsSlot(root));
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
    const facts: op_contract.Facts(contracts.KvPathGatherAppendArg) = .init(.{
        .cand_k = args.cand_k.facts(),
        .cand_v = args.cand_v.facts(),
        .cand_kraw = args.cand_kraw.facts(),
        .path = args.path.facts(),
        .kv_k_dst = args.kv_k_dst.facts(),
        .kv_v_dst = args.kv_v_dst.facts(),
        .kraw_dst = args.kraw_dst.facts(),
    });
    const val = try op_contract.validate(&contracts.KV_PATH_GATHER_APPEND_CONTRACT, .metal, &facts, .{
        .k_commit = args.k_commit,
        .hkv = args.hkv,
        .hd = args.hd,
        .qsa_hd = args.qsa_hd,
        .active_len = args.active_len,
        .ctx_win = args.ctx_win,
        .base_pos = args.base_pos,
    });
    try verifyIndexBounds(args.path, args.k_commit, args.active_len);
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
    const grid = [3]u32{ ceilDiv(val.dims.total_elems, 256), args.k_commit, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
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
    const facts: op_contract.Facts(contracts.QsaPoolKPrepArg) = .init(.{
        .k_cat = args.k_cat.facts(),
        .norm_w = args.norm_w.facts(),
        .k_pool = args.k_pool.facts(),
    });
    const val = try op_contract.validate(&contracts.QSA_POOL_K_PREP_CONTRACT, .metal, &facts, .{
        .n_blocks = args.n_blocks,
        .ratio = args.ratio,
        .nb_cached = args.nb_cached,
        .rope_dims = args.rope_dims,
        .pos_base = args.pos_base,
        .eps = args.eps,
        .rope_theta = args.rope_theta,
    });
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
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(args.k_cat, comptime bufSlot(root, "k_cat"));
    try enc.setTensor(args.k_pool, comptime bufSlot(root, "k_pool"));
    try enc.setValue(graphs.QsaPoolKPrepParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 17. Tree-Aware Dense GQA SDPA (`DenseSdpaTreeD256Core`, D=256) ──────────

pub const DenseSdpaTreeD256Args = struct {
    /// Query `[1, hq, sq_len, 256]` bf16 (`1 <= sq_len <= 16`).
    q: qs.Tensor,
    /// Persistent KV history `[1, hkv, hist_kv_cap, 256]` bf16 (`kv_pos <= hist_kv_cap`).
    k_hist: qs.Tensor,
    v_hist: qs.Tensor,
    /// Candidate KV `[1, hkv, cand_kv_cap, 256]` bf16 (`sq_len <= cand_kv_cap`).
    k_cand: qs.Tensor,
    v_cand: qs.Tensor,
    /// Per-node ancestor bitmask `[>= sq_len]` u32 (0 => linear causal `0..sq`; otherwise bit `sq`
    /// must be set and no bit above `sq` may be set).
    anc_masks: qs.Tensor,
    /// Output `[1, hq, sq_len, 256]` bf16.
    out: qs.Tensor,
    kv_pos: u32,
    scale: f32,
};

pub fn validateDenseSdpaTreeAncMasks(anc_masks: qs.Tensor, sq_len: u32) DispatchError!void {
    if (sq_len == 0 or sq_len > 16) return error.InvalidShape;
    const anc_host = anc_masks.hostSlice(u32) orelse return error.InvalidShape;
    if (anc_host.len < sq_len) return error.InvalidShape;
    for (0..sq_len) |sq| {
        const mask = anc_host[sq];
        if (mask != 0) {
            const self_bit: u32 = @as(u32, 1) << @intCast(sq);
            const allowed: u32 = (@as(u32, 1) << @as(u5, @intCast(sq + 1))) - 1;
            if ((mask & self_bit) == 0 or (mask & ~allowed) != 0) return error.InvalidShape;
        }
    }
}

pub fn encodeDenseSdpaTreeD256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: DenseSdpaTreeD256Args,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.DenseSdpaTreeD256Arg) = .init(.{
        .q = args.q.facts(),
        .k_hist = args.k_hist.facts(),
        .v_hist = args.v_hist.facts(),
        .k_cand = args.k_cand.facts(),
        .v_cand = args.v_cand.facts(),
        .anc_masks = args.anc_masks.facts(),
        .out = args.out.facts(),
    });
    const val = try op_contract.validate(&contracts.DENSE_SDPA_TREE_D256_CONTRACT, .metal, &facts, .{
        .kv_pos = args.kv_pos,
        .scale = args.scale,
    });
    const d = val.dims;
    try validateDenseSdpaTreeAncMasks(args.anc_masks, d.sq_len);

    const root = graphs.graph_qwen4_dense_sdpa_tree_d256_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_dense_sdpa_tree_d256_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_dense_sdpa_tree_d256_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_dense_sdpa_tree_d256_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 1024) return error.OccupancyFloorViolated;

    const p: graphs.DenseSdpaTreeD256Params = .{
        .hq = d.hq,
        .hkv = d.hkv,
        .sq_len = d.sq_len,
        .kv_pos = args.kv_pos,
        .hist_kv_cap = d.hist_kv_cap,
        .cand_kv_cap = d.cand_kv_cap,
        .scale_bits = @bitCast(args.scale),
    };
    const grid = [3]u32{ d.sq_len, d.hq, 1 };
    const tg = [3]u32{ 1024, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(args.k_hist, comptime bufSlot(root, "k_hist"));
    try enc.setTensorReadOnly(args.v_hist, comptime bufSlot(root, "v_hist"));
    try enc.setTensorReadOnly(args.k_cand, comptime bufSlot(root, "k_cand"));
    try enc.setTensorReadOnly(args.v_cand, comptime bufSlot(root, "v_cand"));
    try enc.setTensorReadOnly(args.anc_masks, comptime bufSlot(root, "anc_masks"));
    try enc.setTensor(args.out, comptime bufSlot(root, "out"));
    try enc.setValue(graphs.DenseSdpaTreeD256Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 22. Load-Time Affine Q6-G64 -> Q2-G64 LM-Head Quantizer ──────────────────

pub const Q6G64ToQ2G64Args = struct {
    w_q: qs.Tensor, // [N, K * 6 / 32] u32
    scales: qs.Tensor, // [N, K / 64] bf16
    biases: qs.Tensor, // [N, K / 64] bf16
    wq_q2: qs.Tensor, // [N, K / 4] u8 (16-byte aligned)
    ws_q2: qs.Tensor, // [N, K / 64] f16
    wb_q2: qs.Tensor, // [N, K / 64] f16
};

pub fn encodeQ6G64ToQ2G64(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: Q6G64ToQ2G64Args,
) DispatchError!DispatchResult {
    if ((args.wq_q2.byteOffset() % 16) != 0) return error.InvalidShape;
    const facts: op_contract.Facts(contracts.Q6G64ToQ2G64Arg) = .init(.{
        .w_q = args.w_q.facts(),
        .scales = args.scales.facts(),
        .biases = args.biases.facts(),
        .wq_q2 = args.wq_q2.facts(),
        .ws_q2 = args.ws_q2.facts(),
        .wb_q2 = args.wb_q2.facts(),
    });
    const val = try op_contract.validate(&contracts.Q6_G64_TO_Q2_G64_CONTRACT, .metal, &facts, {});
    const d = val.dims;
    const root = graphs.graph_qwen4_q6_g64_to_q2_g64.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_q6_g64_to_q2_g64_metal_fn,
        .msl_source = fusion_gen.qwen4_q6_g64_to_q2_g64_metal_msl,
        .math_mode = fusion_gen.qwen4_q6_g64_to_q2_g64_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: graphs.Q6G64ToQ2G64Params = .{
        .n_rows = d.n_rows,
        .k_dim = d.k_dim,
    };
    const total_g: u64 = @as(u64, d.n_rows) * @as(u64, d.k_dim / 64);
    const gx: u32 = @intCast((total_g + 255) / 256);
    const grid = [3]u32{ gx, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(args.scales, comptime bufSlot(root, "scales"));
    try enc.setTensorReadOnly(args.biases, comptime bufSlot(root, "biases"));
    try enc.setTensor(args.wq_q2, comptime bufSlot(root, "wq_q2"));
    try enc.setTensor(args.ws_q2, comptime bufSlot(root, "ws_q2"));
    try enc.setTensor(args.wb_q2, comptime bufSlot(root, "wb_q2"));
    try enc.setValue(graphs.Q6G64ToQ2G64Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 23. Q2 Pass-2 Top-32 Exact Affine Q6-G64 Rescore + Greedy Argmax ─────────

pub const Q2Top32RerankQ6G64Args = struct {
    x_bf16: qs.Tensor, // [M, K] bf16
    w_q: qs.Tensor, // [V, K * 6 / 32] u32
    scales: qs.Tensor, // [V, K / 64] bf16
    biases: qs.Tensor, // [V, K / 64] bf16
    out_v: qs.Tensor, // [M, num_tgs, 4] f32
    out_i: qs.Tensor, // [M, num_tgs, 4] i32
    top_ids: qs.Tensor, // [>= M] i32
    nonfinite_flag: qs.Tensor, // [>= 1] u32
};

pub fn encodeQ2Top32RerankQ6G64(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: Q2Top32RerankQ6G64Args,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.Q2Top32RerankQ6G64Arg) = .init(.{
        .x_bf16 = args.x_bf16.facts(),
        .w_q = args.w_q.facts(),
        .scales = args.scales.facts(),
        .biases = args.biases.facts(),
        .out_v = args.out_v.facts(),
        .out_i = args.out_i.facts(),
        .top_ids = args.top_ids.facts(),
        .nonfinite_flag = args.nonfinite_flag.facts(),
    });
    const val = try op_contract.validate(&contracts.Q2_TOP32_RERANK_Q6_G64_CONTRACT, .metal, &facts, {});
    const d = val.dims;
    const root = graphs.graph_qwen4_q2_top32_rerank_q6_g64.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_q2_top32_rerank_q6_g64_metal_fn,
        .msl_source = fusion_gen.qwen4_q2_top32_rerank_q6_g64_metal_msl,
        .math_mode = fusion_gen.qwen4_q2_top32_rerank_q6_g64_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: graphs.Q2Top32RerankQ6G64Params = .{
        .m_rows = d.m_rows,
        .k_dim = d.k_dim,
        .vocab = d.vocab,
        .num_tgs = d.num_tgs,
    };
    const grid = [3]u32{ 1, d.m_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.x_bf16, comptime bufSlot(root, "x_bf16"));
    try enc.setTensorReadOnly(args.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(args.scales, comptime bufSlot(root, "scales"));
    try enc.setTensorReadOnly(args.biases, comptime bufSlot(root, "biases"));
    try enc.setTensorReadOnly(args.out_v, comptime bufSlot(root, "out_v"));
    try enc.setTensorReadOnly(args.out_i, comptime bufSlot(root, "out_i"));
    try enc.setTensor(args.top_ids, comptime bufSlot(root, "top_ids"));
    try enc.setTensor(args.nonfinite_flag, comptime bufSlot(root, "nonfinite_flag"));
    try enc.setValue(graphs.Q2Top32RerankQ6G64Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 25. Vectorized BF16 -> FP16 Cast ─────────────────────────────────────────

pub const CastBf16ToF16Args = struct {
    x_bf16: qs.Tensor,
    x_f16: qs.Tensor,
};

pub fn encodeCastBf16ToF16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: CastBf16ToF16Args,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.CastBf16ToF16Arg) = .init(.{
        .x_bf16 = args.x_bf16.facts(),
        .x_f16 = args.x_f16.facts(),
    });
    const val = try op_contract.validate(&contracts.CAST_BF16_TO_F16_CONTRACT, .metal, &facts, {});
    const d = val.dims;
    const root = graphs.graph_qwen4_cast_bf16_to_f16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_cast_bf16_to_f16_metal_fn,
        .msl_source = fusion_gen.qwen4_cast_bf16_to_f16_metal_msl,
        .math_mode = fusion_gen.qwen4_cast_bf16_to_f16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: graphs.CastBf16ToF16Params = .{ .count = d.count };
    const n_threads: u32 = (d.count + 3) / 4;
    const gx: u32 = (n_threads + 255) / 256;
    const grid = [3]u32{ gx, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.x_bf16, comptime bufSlot(root, "x_bf16"));
    try enc.setTensor(args.x_f16, comptime bufSlot(root, "x_f16"));
    try enc.setValue(graphs.CastBf16ToF16Params, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 26. Device-Position oQ4e MTP Q/K Prep + MRoPE + KV Append ────────────────

pub const MtpOq4ePrepQkDynArgs = struct {
    q_proj: qs.Tensor, // [R, 16 * 2 * 256] bf16
    k_proj: qs.Tensor, // [R, 2 * 256] bf16
    v_proj: qs.Tensor, // [R, 2 * 256] bf16
    q_scale: qs.Tensor, // [256] f32
    k_scale: qs.Tensor, // [256] f32
    inv_freq: qs.Tensor, // [32] f32
    pos_dev: qs.Tensor, // [1] i32 (device-resident base RoPE position)
    queries: qs.Tensor, // [1, 16, R, 256] bf16
    kv_k_cache: qs.Tensor, // [1, 2, kv_max_seq, 256] bf16
    kv_v_cache: qs.Tensor, // [1, 2, kv_max_seq, 256] bf16
    gate_sig: qs.Tensor, // [R, 16 * 256] bf16
    rope_pos_delta: u32,
    kv_write_pos: u32,
    eps: f32 = 1e-6,
};

pub fn encodeMtpOq4ePrepQkDyn(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: MtpOq4ePrepQkDynArgs,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.MtpOq4ePrepQkDynArg) = .init(.{
        .q_proj = args.q_proj.facts(),
        .k_proj = args.k_proj.facts(),
        .v_proj = args.v_proj.facts(),
        .q_scale = args.q_scale.facts(),
        .k_scale = args.k_scale.facts(),
        .inv_freq = args.inv_freq.facts(),
        .pos_dev = args.pos_dev.facts(),
        .queries = args.queries.facts(),
        .kv_k_cache = args.kv_k_cache.facts(),
        .kv_v_cache = args.kv_v_cache.facts(),
        .gate_sig = args.gate_sig.facts(),
    });
    const val = try op_contract.validate(&contracts.MTP_OQ4E_PREP_QK_DYN_CONTRACT, .metal, &facts, .{
        .rope_pos = args.rope_pos_delta,
        .kv_write_pos = args.kv_write_pos,
        .eps = args.eps,
    });
    const d = val.dims;
    const root = graphs.graph_qwen4_mtp_oq4e_prep_qk_dyn_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_mtp_oq4e_prep_qk_dyn_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_mtp_oq4e_prep_qk_dyn_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_mtp_oq4e_prep_qk_dyn_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;

    const p: graphs.MtpOq4ePrepQkDynParams = .{
        .q_len = d.rows,
        .rope_pos = args.rope_pos_delta,
        .kv_write_pos = args.kv_write_pos,
        .kv_max_seq = d.kv_max_seq,
        .eps = args.eps,
    };
    const grid = [3]u32{ 18, d.rows, 1 };
    const tg = [3]u32{ 64, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.q_proj, comptime bufSlot(root, "q_proj"));
    try enc.setTensorReadOnly(args.k_proj, comptime bufSlot(root, "k_proj"));
    try enc.setTensorReadOnly(args.v_proj, comptime bufSlot(root, "v_proj"));
    try enc.setTensorReadOnly(args.q_scale, comptime bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(args.k_scale, comptime bufSlot(root, "k_scale"));
    try enc.setTensorReadOnly(args.inv_freq, comptime bufSlot(root, "inv_freq"));
    try enc.setTensorReadOnly(args.pos_dev, comptime bufSlot(root, "pos_dev"));
    try enc.setTensor(args.queries, comptime bufSlot(root, "queries"));
    try enc.setTensor(args.kv_k_cache, comptime bufSlot(root, "kv_k_cache"));
    try enc.setTensor(args.kv_v_cache, comptime bufSlot(root, "kv_v_cache"));
    try enc.setTensor(args.gate_sig, comptime bufSlot(root, "gate_sig"));
    try enc.setValue(graphs.MtpOq4ePrepQkDynParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 27. Greedy Speculative Verdict + Lazy MTP Metadata ───────────────────────

pub const MtpLazyVerdictArgs = struct {
    verify_argmax: qs.Tensor, // [>= active_len] i32
    draft_ids_in: qs.Tensor, // [>= active_len] i32
    verify_nonfinite: qs.Tensor, // [>= 1] u32
    eos_ids: qs.Tensor, // [>= max(n_eos, 1)] u32
    out_next_draft_ids: qs.Tensor, // [>= 1 + d_next] i32
    out_ctrl: qs.Tensor, // [>= 136] i32
    out_ancb: qs.Tensor, // [>= d_next] u32
    out_gids: qs.Tensor, // [>= d_next * 64] i32
    out_vflags: qs.Tensor, // [>= d_next * 64] i32
    active_len: u32,
    d_next: u32,
    p0: u32,
    pos_base: u32,
    n_htail: u32,
    n_extra_max: u32,
    n_eos: u32,
    vocab_size: u32,
};

pub fn encodeMtpLazyVerdict(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: MtpLazyVerdictArgs,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.MtpLazyVerdictArg) = .init(.{
        .verify_argmax = args.verify_argmax.facts(),
        .draft_ids_in = args.draft_ids_in.facts(),
        .verify_nonfinite = args.verify_nonfinite.facts(),
        .eos_ids = args.eos_ids.facts(),
        .out_next_draft_ids = args.out_next_draft_ids.facts(),
        .out_ctrl = args.out_ctrl.facts(),
        .out_ancb = args.out_ancb.facts(),
        .out_gids = args.out_gids.facts(),
        .out_vflags = args.out_vflags.facts(),
    });
    const val = try op_contract.validate(&contracts.MTP_LAZY_VERDICT_CONTRACT, .metal, &facts, .{
        .active_len = args.active_len,
        .d_next = args.d_next,
        .p0 = args.p0,
        .pos_base = args.pos_base,
        .n_htail = args.n_htail,
        .n_extra_max = args.n_extra_max,
        .n_eos = args.n_eos,
        .vocab_size = args.vocab_size,
    });
    const root = graphs.graph_qwen4_mtp_lazy_verdict.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_mtp_lazy_verdict_metal_fn,
        .msl_source = fusion_gen.qwen4_mtp_lazy_verdict_metal_msl,
        .math_mode = fusion_gen.qwen4_mtp_lazy_verdict_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const p: graphs.MtpLazyVerdictParams = .{
        .active_len = args.active_len,
        .d_next = args.d_next,
        .p0 = args.p0,
        .pos_base = args.pos_base,
        .n_htail = args.n_htail,
        .n_extra_max = args.n_extra_max,
        .n_eos = args.n_eos,
        .vocab_size = args.vocab_size,
    };
    const grid = [3]u32{ 1, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.verify_argmax, comptime bufSlot(root, "verify_argmax"));
    try enc.setTensorReadOnly(args.draft_ids_in, comptime bufSlot(root, "draft_ids_in"));
    try enc.setTensorReadOnly(args.verify_nonfinite, comptime bufSlot(root, "verify_nonfinite"));
    try enc.setTensorReadOnly(args.eos_ids, comptime bufSlot(root, "eos_ids"));
    try enc.setTensor(args.out_next_draft_ids, comptime bufSlot(root, "out_next_draft_ids"));
    try enc.setTensor(args.out_ctrl, comptime bufSlot(root, "out_ctrl"));
    try enc.setTensor(args.out_ancb, comptime bufSlot(root, "out_ancb"));
    try enc.setTensor(args.out_gids, comptime bufSlot(root, "out_gids"));
    try enc.setTensor(args.out_vflags, comptime bufSlot(root, "out_vflags"));
    try enc.setValue(graphs.MtpLazyVerdictParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 28. Fused QSA Indexer Q RMSNorm + Device-Position NeoX RoPE ──────────────

pub const QsaQNormRopeDevArgs = struct {
    q_in: qs.Tensor, // [n_heads, 128] bf16
    norm_w: qs.Tensor, // [128] bf16
    pos_dev: qs.Tensor, // [1] i32
    q_out: qs.Tensor, // [1, n_heads, 1, 128] bf16
    n_heads: u32,
    pos_delta: u32,
    rope_dims: u32,
    eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
};

pub fn encodeQsaQNormRopeDev(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: QsaQNormRopeDevArgs,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.QsaQNormRopeDevArg) = .init(.{
        .q_in = args.q_in.facts(),
        .norm_w = args.norm_w.facts(),
        .pos_dev = args.pos_dev.facts(),
        .q_out = args.q_out.facts(),
    });
    const val = try op_contract.validate(&contracts.QSA_Q_NORM_ROPE_DEV_CONTRACT, .metal, &facts, .{
        .n_heads = args.n_heads,
        .pos_delta = args.pos_delta,
        .rope_dims = args.rope_dims,
        .eps = args.eps,
        .rope_theta = args.rope_theta,
    });
    const root = graphs.graph_qwen4_qsa_q_norm_rope_dev_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_qsa_q_norm_rope_dev_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_qsa_q_norm_rope_dev_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_qsa_q_norm_rope_dev_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const log2_base: f32 = @log2(args.rope_theta);
    const p: graphs.QsaQNormRopeDevParams = .{
        .n_heads = args.n_heads,
        .pos_delta = args.pos_delta,
        .rope_dims = args.rope_dims,
        .eps_bits = @bitCast(args.eps),
        .log2_base_bits = @bitCast(log2_base),
    };
    const grid = [3]u32{ args.n_heads, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(args.q_in, comptime bufSlot(root, "q_in"));
    try enc.setTensorReadOnly(args.pos_dev, comptime bufSlot(root, "pos_dev"));
    try enc.setTensor(args.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(graphs.QsaQNormRopeDevParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 29. Device-Driven Speculative KV Path Gather Append (#207 item 2) ────────

pub const KvPathGatherAppendDynArgs = struct {
    cand_k: qs.Tensor,
    cand_v: qs.Tensor,
    cand_kraw: qs.Tensor,
    path: qs.Tensor,
    n_path: qs.Tensor,
    kv_k_dst: qs.Tensor,
    kv_v_dst: qs.Tensor,
    kraw_dst: qs.Tensor,
    max_k_commit: u32,
    hkv: u32,
    hd: u32,
    qsa_hd: u32,
    active_len: u32,
    ctx_win: u32,
    base_pos: u32,
};

pub fn encodeKvPathGatherAppendDyn(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: KvPathGatherAppendDynArgs,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.KvPathGatherAppendDynArg) = .init(.{
        .cand_k = args.cand_k.facts(),
        .cand_v = args.cand_v.facts(),
        .cand_kraw = args.cand_kraw.facts(),
        .path = args.path.facts(),
        .n_path = args.n_path.facts(),
        .kv_k_dst = args.kv_k_dst.facts(),
        .kv_v_dst = args.kv_v_dst.facts(),
        .kraw_dst = args.kraw_dst.facts(),
    });
    const val = try op_contract.validate(&contracts.KV_PATH_GATHER_APPEND_DYN_CONTRACT, .metal, &facts, .{
        .k_commit = args.max_k_commit,
        .hkv = args.hkv,
        .hd = args.hd,
        .qsa_hd = args.qsa_hd,
        .active_len = args.active_len,
        .ctx_win = args.ctx_win,
        .base_pos = args.base_pos,
    });
    const root = graphs.graph_qwen4_kv_path_gather_append_dyn_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_kv_path_gather_append_dyn_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_kv_path_gather_append_dyn_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_kv_path_gather_append_dyn_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const p: graphs.KvPathGatherAppendDynParams = .{
        .k_commit = args.max_k_commit,
        .hkv = args.hkv,
        .hd = args.hd,
        .qsa_hd = args.qsa_hd,
        .active_len = args.active_len,
        .ctx_win = args.ctx_win,
        .base_pos = args.base_pos,
    };
    const grid = [3]u32{ ceilDiv(val.dims.total_elems, 256), args.max_k_commit, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.cand_k, comptime bufSlot(root, "cand_k"));
    try enc.setTensorReadOnly(args.cand_v, comptime bufSlot(root, "cand_v"));
    try enc.setTensorReadOnly(args.cand_kraw, comptime bufSlot(root, "cand_kraw"));
    try enc.setTensorReadOnly(args.path, comptime bufSlot(root, "path"));
    try enc.setTensorReadOnly(args.n_path, comptime bufSlot(root, "n_path"));
    try enc.setTensor(args.kv_k_dst, comptime bufSlot(root, "kv_k_dst"));
    try enc.setTensor(args.kv_v_dst, comptime bufSlot(root, "kv_v_dst"));
    try enc.setTensor(args.kraw_dst, comptime bufSlot(root, "kraw_dst"));
    try enc.setValue(graphs.KvPathGatherAppendDynParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 30. Greedy Speculative-Tree Verifier (#207 item 2) ───────────────────────

pub const SpecVerifyGreedyArgs = struct {
    verify_in_i32: qs.Tensor,
    verify_argmax: qs.Tensor,
    verify_nonfinite: qs.Tensor,
    out_path: qs.Tensor,
    out_n_path: qs.Tensor,
    out_conv_rows: qs.Tensor,
    out_ple_rows: qs.Tensor,
    out_df2_pos: qs.Tensor,
    out_df2_draft_ids: qs.Tensor,
    out_df2_q_pos: qs.Tensor,
    out_df2_attn_meta: qs.Tensor,
    out_meta: qs.Tensor,
    active_len: u32,
    vocab_size: u32,
    n_eos: u32,
    rem_budget: u32,
    max_tokens_rem: u32,
    think_end_tok: u32 = std.math.maxInt(u32),
    base_pos: u32,
    ple_state_len: u32,
    df2_head: u32,
    df2_ctx_len: u32,
    df2_base_pos: u32,
    df2_ring_cap: u32,
    df2_sliding_window: u32,
    df2_q_len: u32,
    df2_attn_want: u32,
};

pub fn encodeSpecVerifyGreedy(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    args: SpecVerifyGreedyArgs,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.SpecVerifyGreedyArg) = .init(.{
        .verify_in_i32 = args.verify_in_i32.facts(),
        .verify_argmax = args.verify_argmax.facts(),
        .verify_nonfinite = args.verify_nonfinite.facts(),
        .out_path = args.out_path.facts(),
        .out_n_path = args.out_n_path.facts(),
        .out_conv_rows = args.out_conv_rows.facts(),
        .out_ple_rows = args.out_ple_rows.facts(),
        .out_df2_pos = args.out_df2_pos.facts(),
        .out_df2_draft_ids = args.out_df2_draft_ids.facts(),
        .out_df2_q_pos = args.out_df2_q_pos.facts(),
        .out_df2_attn_meta = args.out_df2_attn_meta.facts(),
        .out_meta = args.out_meta.facts(),
    });
    const val = try op_contract.validate(&contracts.SPEC_VERIFY_GREEDY_CONTRACT, .metal, &facts, .{
        .active_len = args.active_len,
        .vocab_size = args.vocab_size,
        .n_eos = args.n_eos,
        .rem_budget = args.rem_budget,
        .max_tokens_rem = args.max_tokens_rem,
        .ple_state_len = args.ple_state_len,
        .df2_ring_cap = args.df2_ring_cap,
        .df2_sliding_window = args.df2_sliding_window,
        .df2_q_len = args.df2_q_len,
        .df2_attn_want = args.df2_attn_want,
    });
    const root = graphs.graph_qwen4_spec_verify_greedy.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_spec_verify_greedy_metal_fn,
        .msl_source = fusion_gen.qwen4_spec_verify_greedy_metal_msl,
        .math_mode = fusion_gen.qwen4_spec_verify_greedy_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const p: graphs.SpecVerifyGreedyParams = .{
        .active_len = args.active_len,
        .vocab_size = args.vocab_size,
        .n_eos = args.n_eos,
        .rem_budget = args.rem_budget,
        .max_tokens_rem = args.max_tokens_rem,
        .think_end_tok = args.think_end_tok,
        .base_pos = args.base_pos,
        .ple_state_len = args.ple_state_len,
        .df2_head = args.df2_head,
        .df2_ctx_len = args.df2_ctx_len,
        .df2_base_pos = args.df2_base_pos,
        .df2_ring_cap = args.df2_ring_cap,
        .df2_sliding_window = args.df2_sliding_window,
        .df2_q_len = args.df2_q_len,
        .df2_attn_want = args.df2_attn_want,
    };
    const grid = [3]u32{ 1, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(args.verify_in_i32, comptime bufSlot(root, "verify_in_i32"));
    try enc.setTensorReadOnly(args.verify_argmax, comptime bufSlot(root, "verify_argmax"));
    try enc.setTensorReadOnly(args.verify_nonfinite, comptime bufSlot(root, "verify_nonfinite"));
    try enc.setTensor(args.out_path, comptime bufSlot(root, "out_path"));
    try enc.setTensor(args.out_n_path, comptime bufSlot(root, "out_n_path"));
    try enc.setTensor(args.out_conv_rows, comptime bufSlot(root, "out_conv_rows"));
    try enc.setTensor(args.out_ple_rows, comptime bufSlot(root, "out_ple_rows"));
    try enc.setTensor(args.out_df2_pos, comptime bufSlot(root, "out_df2_pos"));
    try enc.setTensor(args.out_df2_draft_ids, comptime bufSlot(root, "out_df2_draft_ids"));
    try enc.setTensor(args.out_df2_q_pos, comptime bufSlot(root, "out_df2_q_pos"));
    try enc.setTensor(args.out_df2_attn_meta, comptime bufSlot(root, "out_df2_attn_meta"));
    try enc.setTensor(args.out_meta, comptime bufSlot(root, "out_meta"));
    try enc.setValue(graphs.SpecVerifyGreedyParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

pub const VisionQkvTurnSpec = struct {
    /// `[patches, 3, 16, 72]` bf16. All five tensors are 8-byte aligned.
    qkv: qs.Tensor,
    /// `[patches, 36, 2]` f32, as `vision_tables.writeTurns` fills it.
    turns: qs.Tensor,
    /// `[patches, 16, 72]` bf16, as are `k` and `v`.
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    patches: u32,
};

pub fn encodeVisionQkvTurn(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: VisionQkvTurnSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(contracts.VisionQkvTurnArg) = .init(.{
        .qkv = spec.qkv.facts(),
        .turns = spec.turns.facts(),
        .q = spec.q.facts(),
        .k = spec.k.facts(),
        .v = spec.v.facts(),
    });
    const val = try op_contract.validate(&contracts.VISION_QKV_TURN_CONTRACT, .metal, &facts, .{ .patches = spec.patches });
    const root = graphs.graph_qwen4_vision_qkv_turn_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_vision_qkv_turn_bf16_metal_fn,
        .msl_source = fusion_gen.qwen4_vision_qkv_turn_bf16_metal_msl,
        .math_mode = fusion_gen.qwen4_vision_qkv_turn_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: graphs.VisionQkvTurnParams = .{ .patches = spec.patches };
    const grid = [3]u32{ std.math.divCeil(u32, spec.patches * 144, 256) catch unreachable, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.qkv, comptime bufSlot(root, "qkv"));
    try enc.setTensorReadOnly(spec.turns, comptime bufSlot(root, "turns"));
    try enc.setTensor(spec.q, comptime bufSlot(root, "q"));
    try enc.setTensor(spec.k, comptime bufSlot(root, "k"));
    try enc.setTensor(spec.v, comptime bufSlot(root, "v"));
    try enc.setValue(graphs.VisionQkvTurnParams, &p, comptime paramsSlot(root));
    try dispatchWithHook(enc, ticket, root.map.id, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

test "qwen4_model dispatch: validateDenseSdpaTreeAncMasks accepts valid trees and refuses all 4 malformed cases" {
    // Valid: all-zero linear fallback + valid 4-node branching tree (0 <- 1, 0 <- 2 <- 3).
    var ok_zero = [_]u32{ 0, 0, 0, 0 };
    const t_zero = try qs.Tensor.initContiguous(@ptrCast(&ok_zero), 0, @ptrCast(&ok_zero), &.{4}, .uint32);
    try validateDenseSdpaTreeAncMasks(t_zero, 4);

    var ok_tree = [_]u32{ 0b0001, 0b0011, 0b0101, 0b1101 };
    const t_tree = try qs.Tensor.initContiguous(@ptrCast(&ok_tree), 0, @ptrCast(&ok_tree), &.{4}, .uint32);
    try validateDenseSdpaTreeAncMasks(t_tree, 4);

    // 1. Missing self-bit on node 2 (mask=0b0001 lacks bit 2)
    var bad_self = [_]u32{ 0b0001, 0b0011, 0b0001, 0b1101 };
    const t_self = try qs.Tensor.initContiguous(@ptrCast(&bad_self), 0, @ptrCast(&bad_self), &.{4}, .uint32);
    try std.testing.expectError(error.InvalidShape, validateDenseSdpaTreeAncMasks(t_self, 4));

    // 2. Bit above sq on node 1 (bit 2 set on sq=1)
    var bad_above_sq = [_]u32{ 0b0001, 0b0111, 0b0101, 0b1101 };
    const t_above_sq = try qs.Tensor.initContiguous(@ptrCast(&bad_above_sq), 0, @ptrCast(&bad_above_sq), &.{4}, .uint32);
    try std.testing.expectError(error.InvalidShape, validateDenseSdpaTreeAncMasks(t_above_sq, 4));

    // 3. Bit >= sq_len (bit 4 set on sq=3 with sq_len=4)
    var bad_ge_sqlen = [_]u32{ 0b0001, 0b0011, 0b0101, 0b11101 };
    const t_ge_sqlen = try qs.Tensor.initContiguous(@ptrCast(&bad_ge_sqlen), 0, @ptrCast(&bad_ge_sqlen), &.{4}, .uint32);
    try std.testing.expectError(error.InvalidShape, validateDenseSdpaTreeAncMasks(t_ge_sqlen, 4));

    // 4. Bit >= 16 (bit 16 set on sq=3)
    var bad_ge_16 = [_]u32{ 0b0001, 0b0011, 0b0101, (1 << 16) | 0b1101 };
    const t_ge_16 = try qs.Tensor.initContiguous(@ptrCast(&bad_ge_16), 0, @ptrCast(&bad_ge_16), &.{4}, .uint32);
    try std.testing.expectError(error.InvalidShape, validateDenseSdpaTreeAncMasks(t_ge_16, 4));
}

test "qwen4_model dispatch: verifyPleParamsMatch & verifyIndexBounds refuse mismatched/OOB inputs (#102/#109)" {
    var ps_buf: [81]i64 = @splat(0);
    ps_buf[0] = 15; // total_tokens
    ps_buf[1] = 8; // n_heads
    ps_buf[2] = 4; // heads_per_ngram
    ps_buf[3] = 3; // ngram_sz
    ps_buf[5] = 128; // dim
    ps_buf[6] = 256; // row_bytes
    for (0..8) |h| {
        ps_buf[16 + h] = 16;
        ps_buf[48 + h] = @intCast(h * 16);
    }
    ps_buf[80] = 5; // w_len
    const t = try qs.Tensor.initContiguous(
        @ptrCast(&ps_buf),
        0,
        @ptrCast(&ps_buf),
        &.{81},
        .int64,
    );
    // max_row_end = 7*16 + 16 = 128; 128 * 256 = 32768 B -> 4096 u64 elements
    try std.testing.expectEqual(@as(u64, 4096), try verifyPleParamsMatch(t, 15, 8, 3, 128, .bf16, null));
    try std.testing.expectEqual(@as(u64, 4096), try verifyPleParamsMatch(t, 15, 8, 3, 128, .bf16, 5));

    // Mismatched total_tokens, n_heads, ngram_sz, dim, w_len -> all refused fail-closed
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 16, 8, 3, 128, .bf16, null));
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 4, 3, 128, .bf16, null));
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 2, 128, .bf16, null));
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 3, 64, .bf16, null));
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 3, 128, .bf16, 3));

    // Format-specific row_bytes minimum (1 byte too small -> refused; exact -> accepted)
    const fmt_cases = [_]struct { fmt: PleRowFormat, min_bytes: i64 }{
        .{ .fmt = .bf16, .min_bytes = 256 },
        .{ .fmt = .hint4l_g16, .min_bytes = 72 },
        .{ .fmt = .hint4xl_g16_m8, .min_bytes = 76 },
        .{ .fmt = .q4_g32, .min_bytes = 80 },
        .{ .fmt = .hint4v2_s16d16, .min_bytes = 76 },
    };
    for (fmt_cases) |fc| {
        ps_buf[6] = fc.min_bytes;
        const exp_u64: u64 = (@as(u64, 128) * @as(u64, @intCast(fc.min_bytes)) + 7) / 8;
        try std.testing.expectEqual(exp_u64, try verifyPleParamsMatch(t, 15, 8, 3, 128, fc.fmt, null));
        ps_buf[6] = fc.min_bytes - 1;
        try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 3, 128, fc.fmt, null));
    }

    // Quantized formats have fixed 128-column layouts -> dim > 128 refused; bf16 allows dim = 129 with row_bytes = 258
    ps_buf[5] = 129;
    ps_buf[6] = 258;
    try std.testing.expectEqual(@as(u64, (128 * 258 + 7) / 8), try verifyPleParamsMatch(t, 15, 8, 3, 129, .bf16, null));
    for ([_]PleRowFormat{ .hint4l_g16, .hint4xl_g16_m8, .q4_g32, .hint4v2_s16d16 }) |qfmt| {
        try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 3, 129, qfmt, null));
    }
    ps_buf[5] = 128;

    // row_bytes <= 0, vocab <= 0, offset < 0 -> refused fail-closed (#109 PLE table extent)
    ps_buf[6] = 0;
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 3, 128, .bf16, null));
    ps_buf[6] = 256;
    ps_buf[16 + 7] = 0;
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 3, 128, .bf16, null));
    ps_buf[16 + 7] = 16;
    ps_buf[48 + 7] = -1;
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 3, 128, .bf16, null));
    ps_buf[48 + 7] = 7 * 16;

    // hpn == 0 or max_order > ngram_sz -> refused fail-closed
    ps_buf[2] = 0;
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 3, 128, .bf16, null));
    ps_buf[2] = 2; // 2 + (8-1)/2 = 5 > 3
    try std.testing.expectError(error.InvalidShape, verifyPleParamsMatch(t, 15, 8, 3, 128, .bf16, null));

    // #109 item 1: device-indexed gather bounds (`tap_idx`, `row_idx`, `path`)
    var idx_buf = [_]i32{ 0, 2, 5, 7 };
    const idx_t = try qs.Tensor.initContiguous(@ptrCast(&idx_buf), 0, @ptrCast(&idx_buf), &.{4}, .int32);
    try verifyIndexBounds(idx_t, 4, 8);
    try std.testing.expectError(error.InvalidShape, verifyIndexBounds(idx_t, 4, 7)); // 7 >= 7 OOB
    idx_buf[2] = -1;
    try std.testing.expectError(error.InvalidShape, verifyIndexBounds(idx_t, 4, 8)); // negative index OOB

    // Tensor with no host pointer -> refused fail-closed even when underlying values are in-bounds
    idx_buf[2] = 5;
    const no_host_t = try qs.Tensor.initContiguous(@ptrCast(&idx_buf), 0, null, &.{4}, .int32);
    try std.testing.expectError(error.InvalidShape, verifyIndexBounds(no_host_t, 4, 8));

    // Ragged DFlash2 DynConv+RMSNorm request table validation (gaps OK; empty/zero/OOB/overlap/overflow refused)
    const gap_reqs = [_]Dflash2DynConvRmsNormRaggedReq{
        .{ .place = 3, .row0 = 0, .rows = 2, .pos = 0 },
        .{ .place = 1, .row0 = 4, .rows = 5, .pos = 10 },
    };
    try std.testing.expectEqual(@as(u32, 5), try validateDflash2DynConvRmsNormRaggedRequests(&gap_reqs, 10));
    try std.testing.expectError(error.InvalidShape, validateDflash2DynConvRmsNormRaggedRequests(&.{}, 4));
    try std.testing.expectError(error.InvalidShape, validateDflash2DynConvRmsNormRaggedRequests(&gap_reqs, 0));
    try std.testing.expectError(error.InvalidShape, validateDflash2DynConvRmsNormRaggedRequests(&gap_reqs, 8)); // 4+5 > 8
    try std.testing.expectError(error.InvalidShape, validateDflash2DynConvRmsNormRaggedRequests(&.{
        .{ .place = 0, .row0 = 0, .rows = 0, .pos = 0 },
    }, 4));
    try std.testing.expectError(error.InvalidShape, validateDflash2DynConvRmsNormRaggedRequests(&.{
        .{ .place = 0, .row0 = std.math.maxInt(u32), .rows = 2, .pos = 0 },
    }, std.math.maxInt(u32)));
    try std.testing.expectError(error.InvalidShape, validateDflash2DynConvRmsNormRaggedRequests(&.{
        .{ .place = 0, .row0 = 0, .rows = 3, .pos = 0 },
        .{ .place = 1, .row0 = 2, .rows = 2, .pos = 0 },
    }, 5));
    try std.testing.expectError(error.InvalidShape, validateDflash2DynConvRmsNormRaggedRequests(&.{
        .{ .place = 1, .row0 = 2, .rows = 2, .pos = 0 },
        .{ .place = 0, .row0 = 0, .rows = 3, .pos = 0 },
    }, 5));
    var too_many: [257]Dflash2DynConvRmsNormRaggedReq = undefined;
    for (&too_many, 0..) |*r, i| r.* = .{ .place = @intCast(i), .row0 = @intCast(i), .rows = 1, .pos = 0 };
    try std.testing.expectError(error.InvalidShape, validateDflash2DynConvRmsNormRaggedRequests(&too_many, 257));
}
