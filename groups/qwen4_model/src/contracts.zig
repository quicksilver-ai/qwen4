// SPDX-License-Identifier: Apache-2.0
//! Single-owner fail-closed `op_contract` declarations for all `qwen4_model` KGDAG graphs
//! (covering all production dispatches in `dispatch.zig`, zero hand-made tickets; #90).

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("qwen4_fusion_generated");

const op_contract = qs.op_contract;
const DType = qs.DType;
const DTypeSet = op_contract.DTypeSet;
const Rank = op_contract.Rank;
const LayoutCap = op_contract.LayoutCap;
const IndexRule = op_contract.IndexRule;

pub const MetalRoute = enum(u8) { metal };

fn roArg(
    comptime Route: type,
    comptime rank: Rank,
    comptime dtypes: DTypeSet,
    comptime extent: op_contract.Extent,
) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = extent,
        .in_place_with = null,
    };
}

fn optRoArg(
    comptime Route: type,
    comptime rank: Rank,
    comptime dtypes: DTypeSet,
    comptime extent: op_contract.Extent,
) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = false,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = extent,
        .in_place_with = null,
    };
}

fn woArg(
    comptime Route: type,
    comptime rank: Rank,
    comptime dtypes: DTypeSet,
    comptime extent: op_contract.Extent,
) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = extent,
        .in_place_with = null,
    };
}

fn rwArg(
    comptime Route: type,
    comptime rank: Rank,
    comptime dtypes: DTypeSet,
    comptime extent: op_contract.Extent,
) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_rw,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = extent,
        .in_place_with = null,
    };
}

fn indexU32(comptime Route: type) std.enums.EnumArray(Route, IndexRule) {
    return .initFill(.{ .width = .u32, .counts = .elements });
}

fn indexI64(comptime Route: type) std.enums.EnumArray(Route, IndexRule) {
    return .initFill(.{ .width = .i64, .counts = .elements });
}

const DT_BF16 = DTypeSet.only(.bfloat16);
const DT_F16 = DTypeSet.only(.float16);
const DT_F32 = DTypeSet.only(.float32);
const DT_U8 = DTypeSet.only(.uint8);
const DT_I8 = DTypeSet.only(.int8);
const DT_U32 = DTypeSet.only(.uint32);
const DT_I32 = DTypeSet.only(.int32);
const DT_U64 = DTypeSet.only(.uint64);
const DT_I64 = DTypeSet.only(.int64);
const DT_MASK = DTypeSet.fromSlice(&.{ .uint8, .bool_ });

// ── 1. PLE Gather (Host & Device, 6 formats each = 12 graphs) ────────────────

pub const PleRoute = enum(u8) {
    bf16,
    hint4l_g16,
    hint4xl_g16_m8,
    q4_g32,
    hint4v2_s16d16,
};

pub const PleGatherHostArg = enum(u8) { table, toks, params_i64, out };
pub const PleGatherHostScalars = struct { total_tokens: u32, n_heads: u32, ngram_sz: u32, dim: u32, table_u64_elems: u64 };
pub const PleGatherDeviceScalars = struct { total_tokens: u32, n_heads: u32, ngram_sz: u32, dim: u32, w_len: u32, table_u64_elems: u64 };
pub const PleGatherDims = struct { total_rows: u32 };

fn isByteOffsetAligned(f: op_contract.ArgFacts, comptime align_bytes: u64) bool {
    return (f.byte_offset & (align_bytes - 1)) == 0;
}

fn validatePleGatherHostDims(
    facts: *const op_contract.Facts(PleGatherHostArg),
    s: PleGatherHostScalars,
) op_contract.Error!op_contract.Need(PleGatherHostArg, PleGatherDims) {
    if (s.total_tokens == 0 or s.n_heads == 0 or s.n_heads > 32 or s.ngram_sz == 0 or s.ngram_sz > 8 or s.dim == 0 or s.table_u64_elems == 0) {
        return error.InvalidShape;
    }
    // Vectorized fast paths in `ple_gather.qkh.hpp` cast `table` to `uint2*` and `out` to `vec<bfloat,4>*` (8 B alignment).
    const tf = facts.get(.table) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    if (!isByteOffsetAligned(tf, 8) or !isByteOffsetAligned(of, 8)) {
        return error.InvalidShape;
    }
    const total_rows = std.math.mul(u32, s.total_tokens, s.n_heads) catch return error.InvalidShape;
    return .{
        .dims = .{ .total_rows = total_rows },
        .elems = .init(.{
            .table = s.table_u64_elems,
            .toks = try op_contract.checkedMulU64(s.total_tokens, s.ngram_sz),
            .params_i64 = 80,
            .out = try op_contract.checkedMulU64(total_rows, s.dim),
        }),
    };
}

pub const PLE_GATHER_HOST_CONTRACT: op_contract.OpContract(PleGatherHostArg, PleRoute, PleGatherHostScalars, PleGatherDims) = .{
    .args = .init(.{
        .table = roArg(PleRoute, Rank.range(1, 4), DT_U64, .at_least),
        .toks = roArg(PleRoute, Rank.range(1, 4), DT_U32, .at_least),
        .params_i64 = roArg(PleRoute, Rank.range(1, 2), DT_I64, .at_least),
        .out = woArg(PleRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{
        .bf16 = &.{fusion_gen.qwen4_ple_gather_host_bf16_metal_fn},
        .hint4l_g16 = &.{fusion_gen.qwen4_ple_gather_host_hint4l_metal_fn},
        .hint4xl_g16_m8 = &.{fusion_gen.qwen4_ple_gather_host_hint4xl_metal_fn},
        .q4_g32 = &.{fusion_gen.qwen4_ple_gather_host_q4_g32_metal_fn},
        .hint4v2_s16d16 = &.{fusion_gen.qwen4_ple_gather_host_hint4v2_s16d16_metal_fn},
    }),
    .index = indexI64(PleRoute),
    .dims = validatePleGatherHostDims,
};

pub const PleGatherDeviceArg = enum(u8) { table, ids_2d, prev_hist, params_i64, out };

fn validatePleGatherDeviceDims(
    facts: *const op_contract.Facts(PleGatherDeviceArg),
    s: PleGatherDeviceScalars,
) op_contract.Error!op_contract.Need(PleGatherDeviceArg, PleGatherDims) {
    if (s.total_tokens == 0 or s.n_heads == 0 or s.n_heads > 32 or s.ngram_sz < 2 or s.ngram_sz > 8 or s.dim == 0 or s.w_len == 0 or (s.total_tokens % s.w_len) != 0 or s.table_u64_elems == 0) {
        return error.InvalidShape;
    }
    // Vectorized fast paths in `ple_gather.qkh.hpp` cast `table` to `uint2*` and `out` to `vec<bfloat,4>*` (8 B alignment).
    const tf = facts.get(.table) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    if (!isByteOffsetAligned(tf, 8) or !isByteOffsetAligned(of, 8)) {
        return error.InvalidShape;
    }
    const b_dim: u64 = s.total_tokens / s.w_len;
    const total_rows = std.math.mul(u32, s.total_tokens, s.n_heads) catch return error.InvalidShape;
    return .{
        .dims = .{ .total_rows = total_rows },
        .elems = .init(.{
            .table = s.table_u64_elems,
            .ids_2d = s.total_tokens,
            .prev_hist = try op_contract.checkedMulU64(b_dim, s.ngram_sz - 1),
            .params_i64 = 81,
            .out = try op_contract.checkedMulU64(total_rows, s.dim),
        }),
    };
}

pub const PLE_GATHER_DEVICE_CONTRACT: op_contract.OpContract(PleGatherDeviceArg, PleRoute, PleGatherDeviceScalars, PleGatherDims) = .{
    .args = .init(.{
        .table = roArg(PleRoute, Rank.range(1, 4), DT_U64, .at_least),
        .ids_2d = roArg(PleRoute, Rank.range(1, 4), DT_I32, .at_least),
        .prev_hist = roArg(PleRoute, Rank.range(1, 4), DT_U32, .at_least),
        .params_i64 = roArg(PleRoute, Rank.range(1, 2), DT_I64, .at_least),
        .out = woArg(PleRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{
        .bf16 = &.{fusion_gen.qwen4_ple_gather_dev_bf16_metal_fn},
        .hint4l_g16 = &.{fusion_gen.qwen4_ple_gather_dev_hint4l_metal_fn},
        .hint4xl_g16_m8 = &.{fusion_gen.qwen4_ple_gather_dev_hint4xl_metal_fn},
        .q4_g32 = &.{fusion_gen.qwen4_ple_gather_dev_q4_g32_metal_fn},
        .hint4v2_s16d16 = &.{fusion_gen.qwen4_ple_gather_dev_hint4v2_s16d16_metal_fn},
    }),
    .index = indexI64(PleRoute),
    .dims = validatePleGatherDeviceDims,
};

// ── 2. DFlash2 Grouped Dynamic Conv & Fused RMSNorm (3 graphs) ───────────────

pub const DynConvRoute = enum(u8) { stage0, stage1 };
pub const DynConvArg = enum(u8) { x_in, base_w, dyn_flat, res, y_out };
pub const DynConvScalars = struct { b_dim: u32, lb_dim: u32, h_dim: u32, ks_dim: u32, gs_dim: u32, stage: u32 };
pub const DynConvDims = struct { lb_h: u32 };

fn validateDynConvDims(
    facts: *const op_contract.Facts(DynConvArg),
    s: DynConvScalars,
) op_contract.Error!op_contract.Need(DynConvArg, DynConvDims) {
    if (s.b_dim == 0 or s.lb_dim == 0 or s.h_dim == 0 or s.ks_dim == 0 or s.gs_dim == 0) return error.InvalidShape;
    if ((s.h_dim % s.gs_dim) != 0 or s.stage > 1) return error.InvalidShape;
    if (s.stage == 1 and facts.get(.res) == null) return error.InvalidShape;
    const lb_h = std.math.mul(u32, s.lb_dim, s.h_dim) catch return error.InvalidShape;
    const blh = try op_contract.checkedMulU64(s.b_dim, lb_h);
    const two_ks = try op_contract.checkedMulU64(2, s.ks_dim);
    const base_elems = try op_contract.checkedMulU64(two_ks, s.h_dim);
    const groups: u64 = s.h_dim / s.gs_dim;
    const dyn_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.b_dim, s.lb_dim), two_ks), groups);
    return .{
        .dims = .{ .lb_h = lb_h },
        .elems = .init(.{
            .x_in = blh,
            .base_w = base_elems,
            .dyn_flat = dyn_elems,
            .res = if (s.stage == 1) blh else 0,
            .y_out = blh,
        }),
    };
}

pub const DFLASH2_DYN_CONV_CONTRACT: op_contract.OpContract(DynConvArg, DynConvRoute, DynConvScalars, DynConvDims) = .{
    .args = .init(.{
        .x_in = roArg(DynConvRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .base_w = roArg(DynConvRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .dyn_flat = roArg(DynConvRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .res = optRoArg(DynConvRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .y_out = woArg(DynConvRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{
        .stage0 = &.{fusion_gen.qwen4_dflash2_dyn_conv_stage0_metal_fn},
        .stage1 = &.{fusion_gen.qwen4_dflash2_dyn_conv_stage1_metal_fn},
    }),
    .index = indexU32(DynConvRoute),
    .dims = validateDynConvDims,
};

pub const DynConvRmsNormArg = enum(u8) { x_in, base_w, dyn_flat, res, norm_w, res_out, norm_out };
pub const DynConvRmsNormScalars = struct { b_dim: u32, lb_dim: u32, h_dim: u32, ks_dim: u32, gs_dim: u32 };

fn validateDynConvRmsNormDims(
    _: *const op_contract.Facts(DynConvRmsNormArg),
    s: DynConvRmsNormScalars,
) op_contract.Error!op_contract.Need(DynConvRmsNormArg, void) {
    if (s.b_dim == 0 or s.lb_dim == 0 or s.h_dim == 0 or s.h_dim > 4096 or s.ks_dim == 0 or s.gs_dim == 0) return error.InvalidShape;
    if ((s.h_dim % s.gs_dim) != 0) return error.InvalidShape;
    const blh = try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.b_dim, s.lb_dim), s.h_dim);
    const two_ks = try op_contract.checkedMulU64(2, s.ks_dim);
    const base_elems = try op_contract.checkedMulU64(two_ks, s.h_dim);
    const groups: u64 = s.h_dim / s.gs_dim;
    const dyn_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.b_dim, s.lb_dim), two_ks), groups);
    return .{
        .dims = {},
        .elems = .init(.{
            .x_in = blh,
            .base_w = base_elems,
            .dyn_flat = dyn_elems,
            .res = blh,
            .norm_w = s.h_dim,
            .res_out = blh,
            .norm_out = blh,
        }),
    };
}

pub const DFLASH2_DYN_CONV_RMSNORM_CONTRACT: op_contract.OpContract(DynConvRmsNormArg, MetalRoute, DynConvRmsNormScalars, void) = .{
    .args = .init(.{
        .x_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .base_w = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .dyn_flat = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .res = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .norm_w = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .at_least),
        .res_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .norm_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_dflash2_dyn_conv_rmsnorm_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateDynConvRmsNormDims,
};

pub const DynConvRmsNormRaggedArg = enum(u8) { x_in, base_w, dyn_flat, res, req_table, norm_w, res_out, norm_out };
pub const DynConvRmsNormRaggedScalars = struct { b_dim: u32, total_rows: u32, max_rows: u32, h_dim: u32, ks_dim: u32, gs_dim: u32 };

pub const DFLASH2_DYN_CONV_RAGGED_MAX_B: u32 = 256;

fn validateDynConvRmsNormRaggedDims(
    _: *const op_contract.Facts(DynConvRmsNormRaggedArg),
    s: DynConvRmsNormRaggedScalars,
) op_contract.Error!op_contract.Need(DynConvRmsNormRaggedArg, void) {
    if (s.b_dim == 0 or s.b_dim > DFLASH2_DYN_CONV_RAGGED_MAX_B or s.total_rows == 0 or s.max_rows == 0 or s.max_rows > s.total_rows or
        s.h_dim == 0 or s.h_dim > 4096 or s.ks_dim == 0 or s.gs_dim == 0)
    {
        return error.InvalidShape;
    }
    if ((s.h_dim % s.gs_dim) != 0) return error.InvalidShape;
    const trh = try op_contract.checkedMulU64(s.total_rows, s.h_dim);
    const two_ks = try op_contract.checkedMulU64(2, s.ks_dim);
    const base_elems = try op_contract.checkedMulU64(two_ks, s.h_dim);
    const groups: u64 = s.h_dim / s.gs_dim;
    const dyn_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.total_rows, two_ks), groups);
    const rt_elems = try op_contract.checkedMulU64(s.b_dim, 4);
    return .{
        .dims = {},
        .elems = .init(.{
            .x_in = trh,
            .base_w = base_elems,
            .dyn_flat = dyn_elems,
            .res = trh,
            .req_table = rt_elems,
            .norm_w = s.h_dim,
            .res_out = trh,
            .norm_out = trh,
        }),
    };
}

pub const DFLASH2_DYN_CONV_RMSNORM_RAGGED_CONTRACT: op_contract.OpContract(DynConvRmsNormRaggedArg, MetalRoute, DynConvRmsNormRaggedScalars, void) = .{
    .args = .init(.{
        .x_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .base_w = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .dyn_flat = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .res = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .req_table = roArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
        .norm_w = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .at_least),
        .res_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .norm_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_dflash2_dyn_conv_rmsnorm_ragged_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateDynConvRmsNormRaggedDims,
};

// ── 3. DFlash2 4-Stream HC Target Tap (3 graphs) ─────────────────────────────

pub const TargetTapRoute = enum(u8) { mean, sum, stream0 };
pub const TargetTapArg = enum(u8) { h_streams, tap_out };
pub const TargetTapScalars = struct { m_rows: u32, hc_count: u32, h_dim: u32, num_taps: u32, tap_idx: u32 };
pub const TargetTapDims = struct { total: u32 };

fn validateTargetTapDims(
    _: *const op_contract.Facts(TargetTapArg),
    s: TargetTapScalars,
) op_contract.Error!op_contract.Need(TargetTapArg, TargetTapDims) {
    if (s.m_rows == 0 or s.hc_count == 0 or s.h_dim == 0 or s.num_taps == 0 or s.tap_idx >= s.num_taps) return error.InvalidShape;
    const total = std.math.mul(u32, s.m_rows, s.h_dim) catch return error.InvalidShape;
    const in_elems = try op_contract.checkedMulU64(total, s.hc_count);
    const out_elems = try op_contract.checkedMulU64(total, s.num_taps);
    return .{
        .dims = .{ .total = total },
        .elems = .init(.{
            .h_streams = in_elems,
            .tap_out = out_elems,
        }),
    };
}

pub const DFLASH2_TARGET_TAP_CONTRACT: op_contract.OpContract(TargetTapArg, TargetTapRoute, TargetTapScalars, TargetTapDims) = .{
    .args = .init(.{
        .h_streams = roArg(TargetTapRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .tap_out = woArg(TargetTapRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{
        .mean = &.{fusion_gen.qwen4_dflash2_target_tap_mean_metal_fn},
        .sum = &.{fusion_gen.qwen4_dflash2_target_tap_sum_metal_fn},
        .stream0 = &.{fusion_gen.qwen4_dflash2_target_tap_stream0_metal_fn},
    }),
    .index = indexU32(TargetTapRoute),
    .dims = validateTargetTapDims,
};

// ── 4. MoE Route Sort (2 graphs) & Router TopK MLX (1 graph) ─────────────────

pub const MoeRouteSortArg = enum(u8) { r_inds, r_scores, expert_offsets, token_indices, sorted_weights };
pub const MoeRouteSortScalars = struct { m_tokens: u32, topk: u32, num_experts: u32 };
pub const MoeRouteSortDims = struct { total: u32 };

fn validateMoeRouteSortDims(
    _: *const op_contract.Facts(MoeRouteSortArg),
    s: MoeRouteSortScalars,
) op_contract.Error!op_contract.Need(MoeRouteSortArg, MoeRouteSortDims) {
    if (s.m_tokens == 0 or s.topk == 0 or s.num_experts == 0 or s.num_experts > 512) return error.InvalidShape;
    const total = std.math.mul(u32, s.m_tokens, s.topk) catch return error.InvalidShape;
    return .{
        .dims = .{ .total = total },
        .elems = .init(.{
            .r_inds = total,
            .r_scores = total,
            .expert_offsets = @as(u64, s.num_experts) + 1,
            .token_indices = total,
            .sorted_weights = total,
        }),
    };
}

pub const MOE_ROUTE_SORT_BF16_CONTRACT: op_contract.OpContract(MoeRouteSortArg, MetalRoute, MoeRouteSortScalars, MoeRouteSortDims) = .{
    .args = .init(.{
        .r_inds = roArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
        .r_scores = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .at_least),
        .expert_offsets = woArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
        .token_indices = woArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
        .sorted_weights = woArg(MetalRoute, Rank.range(1, 2), DT_F32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_moe_route_sort_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateMoeRouteSortDims,
};

pub const MOE_ROUTE_SORT_F32_CONTRACT: op_contract.OpContract(MoeRouteSortArg, MetalRoute, MoeRouteSortScalars, MoeRouteSortDims) = .{
    .args = .init(.{
        .r_inds = roArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
        .r_scores = roArg(MetalRoute, Rank.range(1, 2), DT_F32, .at_least),
        .expert_offsets = woArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
        .token_indices = woArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
        .sorted_weights = woArg(MetalRoute, Rank.range(1, 2), DT_F32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_moe_route_sort_f32_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateMoeRouteSortDims,
};

pub const MoeRouterTopkMlxArg = enum(u8) { logits, inds, scores };
pub const MoeRouterTopkMlxScalars = struct { topk: u32 };
pub const MoeRouterTopkMlxDims = struct { m_rows: u32, num_e: u32 };

fn validateMoeRouterTopkMlxDims(
    facts: *const op_contract.Facts(MoeRouterTopkMlxArg),
    s: MoeRouterTopkMlxScalars,
) op_contract.Error!op_contract.Need(MoeRouterTopkMlxArg, MoeRouterTopkMlxDims) {
    const lf = facts.get(.logits) orelse return error.InvalidShape;
    const m_rows = try op_contract.checkedPosDimU32(lf.shape[0]);
    const num_e = try op_contract.checkedPosDimU32(lf.shape[1]);
    if (num_e > 256 or s.topk == 0 or s.topk > 16 or s.topk > num_e) return error.InvalidShape;
    const pairs = try op_contract.checkedMulU64(m_rows, s.topk);
    return .{
        .dims = .{ .m_rows = m_rows, .num_e = num_e },
        .elems = .init(.{
            .logits = try op_contract.checkedMulU64(m_rows, num_e),
            .inds = pairs,
            .scores = pairs,
        }),
    };
}

pub const MOE_ROUTER_TOPK_MLX_CONTRACT: op_contract.OpContract(MoeRouterTopkMlxArg, MetalRoute, MoeRouterTopkMlxScalars, MoeRouterTopkMlxDims) = .{
    .args = .init(.{
        .logits = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .inds = woArg(MetalRoute, Rank.range(1, 2), DT_U32, .exact),
        .scores = woArg(MetalRoute, Rank.range(1, 2), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_moe_router_topk_mlx_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateMoeRouterTopkMlxDims,
};

// ── 5. GDN Pre-Recurrence & Stock Recurrence (5 graphs) ──────────────────────

pub const GdnConvQkNormArg = enum(u8) { qkv_in, conv_w, conv_state_io, q_out, k_out, v_out };
pub const GdnConvQkNormScalars = struct { m_rows: u32, hk: u32, hv: u32, dk: u32, conv_k: u32, qkv_stride: u32 };

fn validateGdnConvQkNormDims(
    _: *const op_contract.Facts(GdnConvQkNormArg),
    s: GdnConvQkNormScalars,
) op_contract.Error!op_contract.Need(GdnConvQkNormArg, void) {
    if (s.m_rows == 0 or s.hk == 0 or s.hv == 0 or s.dk == 0 or s.dk > 128 or s.conv_k == 0 or s.conv_k > 4) {
        return error.InvalidShape;
    }
    const c_heads = try op_contract.checkedAddU64(try op_contract.checkedMulU64(2, s.hk), s.hv);
    const c_dim = try op_contract.checkedMulU64(c_heads, s.dk);
    const stride: u64 = if (s.qkv_stride != 0) blk: {
        if (s.qkv_stride < c_dim) return error.InvalidShape;
        break :blk s.qkv_stride;
    } else c_dim;
    const qkv_need = if (s.m_rows == 1)
        c_dim
    else
        try op_contract.checkedAddU64(try op_contract.checkedMulU64(s.m_rows - 1, stride), c_dim);
    const conv_st_rows: u64 = if (s.conv_k > 1) s.conv_k - 1 else 1;
    return .{
        .dims = {},
        .elems = .init(.{
            .qkv_in = qkv_need,
            .conv_w = try op_contract.checkedMulU64(c_dim, s.conv_k),
            .conv_state_io = try op_contract.checkedMulU64(conv_st_rows, c_dim),
            .q_out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.m_rows, s.hk), s.dk),
            .k_out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.m_rows, s.hk), s.dk),
            .v_out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.m_rows, s.hv), s.dk),
        }),
    };
}

pub const GDN_CONV_QK_NORM_CONTRACT: op_contract.OpContract(GdnConvQkNormArg, MetalRoute, GdnConvQkNormScalars, void) = .{
    .args = .init(.{
        .qkv_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .conv_w = roArg(MetalRoute, Rank.range(1, 3), DT_BF16, .at_least),
        .conv_state_io = rwArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .q_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .k_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .v_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_gdn_conv_qk_norm_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateGdnConvQkNormDims,
};

pub const GdnDecayBetaRoute = enum(u8) { default, linear, f32_gate };
pub const GdnDecayBetaArg = enum(u8) { a_in, b_in, a_log, dt_bias, g_out, beta_out };
pub const GdnDecayBetaScalars = struct { m_rows: u32, hv: u32, a_stride: u32, b_stride: u32, b_off: u32 };
pub const GdnDecayBetaDims = struct { total: u32 };

fn validateGdnDecayBetaDims(
    _: *const op_contract.Facts(GdnDecayBetaArg),
    s: GdnDecayBetaScalars,
) op_contract.Error!op_contract.Need(GdnDecayBetaArg, GdnDecayBetaDims) {
    if (s.m_rows == 0 or s.hv == 0) return error.InvalidShape;
    // Kernel uses `b_stride = (b_stride != 0) ? b_stride : hv` (`gdn_prep.qkh.hpp:416`),
    // so `b_stride == 0` with `b_off > 0` would disagree on row stride (`hv` vs `b_off + hv`).
    if (s.b_stride == 0 and s.b_off > 0) return error.InvalidShape;
    const total = std.math.mul(u32, s.m_rows, s.hv) catch return error.InvalidShape;
    const a_str: u64 = if (s.a_stride != 0) blk: {
        if (s.a_stride < s.hv) return error.InvalidShape;
        break :blk s.a_stride;
    } else s.hv;
    const b_end = try op_contract.checkedAddU64(s.b_off, s.hv);
    const b_str: u64 = if (s.b_stride != 0) blk: {
        if (s.b_stride < b_end) return error.InvalidShape;
        break :blk s.b_stride;
    } else s.hv;
    const a_need = try op_contract.checkedAddU64(try op_contract.checkedMulU64(s.m_rows - 1, a_str), s.hv);
    const b_need = try op_contract.checkedAddU64(try op_contract.checkedMulU64(s.m_rows - 1, b_str), b_end);
    return .{
        .dims = .{ .total = total },
        .elems = .init(.{
            .a_in = a_need,
            .b_in = b_need,
            .a_log = s.hv,
            .dt_bias = s.hv,
            .g_out = total,
            .beta_out = total,
        }),
    };
}

pub const GDN_DECAY_BETA_CONTRACT: op_contract.OpContract(GdnDecayBetaArg, GdnDecayBetaRoute, GdnDecayBetaScalars, GdnDecayBetaDims) = .{
    .args = .init(.{
        .a_in = roArg(GdnDecayBetaRoute, Rank.range(1, 3), DT_BF16, .at_least),
        .b_in = roArg(GdnDecayBetaRoute, Rank.range(1, 3), DT_BF16, .at_least),
        .a_log = roArg(GdnDecayBetaRoute, Rank.range(1, 2), DT_F32, .at_least),
        .dt_bias = roArg(GdnDecayBetaRoute, Rank.range(1, 2), DT_BF16, .at_least),
        .g_out = woArg(GdnDecayBetaRoute, Rank.range(1, 3), DT_F32, .at_least),
        .beta_out = woArg(GdnDecayBetaRoute, Rank.range(1, 3), DT_F32, .at_least),
    }),
    .kernels = .init(.{
        .default = &.{fusion_gen.qwen4_gdn_decay_beta_bf16_metal_fn},
        .linear = &.{fusion_gen.qwen4_gdn_decay_beta_linear_bf16_metal_fn},
        .f32_gate = &.{fusion_gen.qwen4_gdn_decay_beta_f32_gate_bf16_metal_fn},
    }),
    .index = indexU32(GdnDecayBetaRoute),
    .dims = validateGdnDecayBetaDims,
};

pub const GdnStockArg = enum(u8) { q_in, k_in, v_in, g_in, beta_in, state_io, y_out };
pub const GdnStockScalars = struct { m_rows: u32, hk: u32, hv: u32 };

fn validateGdnStockDimsAligned(
    comptime state_align_mask: usize,
    facts: *const op_contract.Facts(GdnStockArg),
    s: GdnStockScalars,
) op_contract.Error!op_contract.Need(GdnStockArg, void) {
    if (s.m_rows == 0 or s.hk == 0 or s.hv == 0 or (s.hv % s.hk) != 0) return error.InvalidShape;
    const qf = facts.get(.q_in) orelse return error.InvalidShape;
    const kf = facts.get(.k_in) orelse return error.InvalidShape;
    const vf = facts.get(.v_in) orelse return error.InvalidShape;
    const gf = facts.get(.g_in) orelse return error.InvalidShape;
    const bf = facts.get(.beta_in) orelse return error.InvalidShape;
    const sf = facts.get(.state_io) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    // Vector loads in `gdn_prep.qkh.hpp`: `q_in`/`k_in` use `vec<bfloat,4>` (8 B),
    // `state_io` uses `vec<bfloat,4>` (8 B) or `float4` (16 B), `g_in`/`beta_in` use `float` (4 B).
    if ((qf.byte_offset & 7) != 0 or (kf.byte_offset & 7) != 0 or
        (sf.byte_offset & state_align_mask) != 0 or
        (gf.byte_offset & 3) != 0 or (bf.byte_offset & 3) != 0 or
        (vf.byte_offset & 1) != 0 or (yf.byte_offset & 1) != 0)
    {
        return error.InvalidShape;
    }
    const m_hk_128 = try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.m_rows, s.hk), 128);
    const m_hv = try op_contract.checkedMulU64(s.m_rows, s.hv);
    const m_hv_128 = try op_contract.checkedMulU64(m_hv, 128);
    const st_elems = try op_contract.checkedMulU64(s.hv, 128 * 128);
    return .{
        .dims = {},
        .elems = .init(.{
            .q_in = m_hk_128,
            .k_in = m_hk_128,
            .v_in = m_hv_128,
            .g_in = m_hv,
            .beta_in = m_hv,
            .state_io = st_elems,
            .y_out = m_hv_128,
        }),
    };
}

fn validateGdnStockBf16Dims(
    facts: *const op_contract.Facts(GdnStockArg),
    s: GdnStockScalars,
) op_contract.Error!op_contract.Need(GdnStockArg, void) {
    return validateGdnStockDimsAligned(7, facts, s);
}

fn validateGdnStockF32Dims(
    facts: *const op_contract.Facts(GdnStockArg),
    s: GdnStockScalars,
) op_contract.Error!op_contract.Need(GdnStockArg, void) {
    return validateGdnStockDimsAligned(15, facts, s);
}

pub const GDN_STOCK_BF16_CONTRACT: op_contract.OpContract(GdnStockArg, MetalRoute, GdnStockScalars, void) = .{
    .args = .init(.{
        .q_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .k_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .v_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .g_in = roArg(MetalRoute, Rank.range(1, 4), DT_F32, .at_least),
        .beta_in = roArg(MetalRoute, Rank.range(1, 4), DT_F32, .at_least),
        .state_io = rwArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .y_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_gdn_stock_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateGdnStockBf16Dims,
};

pub const GDN_STOCK_F32_CONTRACT: op_contract.OpContract(GdnStockArg, MetalRoute, GdnStockScalars, void) = .{
    .args = .init(.{
        .q_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .k_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .v_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .g_in = roArg(MetalRoute, Rank.range(1, 4), DT_F32, .at_least),
        .beta_in = roArg(MetalRoute, Rank.range(1, 4), DT_F32, .at_least),
        .state_io = rwArg(MetalRoute, Rank.range(1, 4), DT_F32, .at_least),
        .y_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_gdn_stock_f32_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateGdnStockF32Dims,
};

// ── 6. PLE Gate Sigmoid (1 graph) ────────────────────────────────────────────

pub const PleGateSigArg = enum(u8) { gate_sum, g_sig_out };
pub const PleGateSigDims = struct { count: u32 };

fn validatePleGateSigDims(
    facts: *const op_contract.Facts(PleGateSigArg),
    _: void,
) op_contract.Error!op_contract.Need(PleGateSigArg, PleGateSigDims) {
    const gf = facts.get(.gate_sum) orelse return error.InvalidShape;
    var elems: u64 = 1;
    for (gf.shape[0..gf.ndim]) |d| {
        if (d <= 0) return error.InvalidShape;
        elems = try op_contract.checkedMulU64(elems, @intCast(d));
    }
    const count = std.math.cast(u32, elems) orelse return error.InvalidShape;
    if (count == 0) return error.InvalidShape;
    return .{
        .dims = .{ .count = count },
        .elems = .init(.{
            .gate_sum = elems,
            .g_sig_out = elems,
        }),
    };
}

pub const PLE_GATE_SIG_CONTRACT: op_contract.OpContract(PleGateSigArg, MetalRoute, void, PleGateSigDims) = .{
    .args = .init(.{
        .gate_sum = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .exact),
        .g_sig_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_ple_gate_sig_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validatePleGateSigDims,
};

// ── 7. Joined QKVI Split (1 graph) ───────────────────────────────────────────

pub const QkviSplitArg = enum(u8) { qkvi, q_raw, q_gate, k_raw, v_raw, qsa_qk_raw, qsa_k_raw };
pub const QkviSplitScalars = struct { m_rows: u32 };

fn validateQkviSplitDims(
    facts: *const op_contract.Facts(QkviSplitArg),
    s: QkviSplitScalars,
) op_contract.Error!op_contract.Need(QkviSplitArg, void) {
    if (s.m_rows == 0) return error.InvalidShape;
    inline for (std.enums.values(QkviSplitArg)) |a| {
        const f = facts.get(a) orelse return error.InvalidShape;
        if ((f.byte_offset & 15) != 0) return error.InvalidShape;
    }
    const m: u64 = s.m_rows;
    return .{
        .dims = {},
        .elems = .init(.{
            .qkvi = try op_contract.checkedMulU64(m, 9856),
            .q_raw = try op_contract.checkedMulU64(m, 4096),
            .q_gate = try op_contract.checkedMulU64(m, 4096),
            .k_raw = try op_contract.checkedMulU64(m, 512),
            .v_raw = try op_contract.checkedMulU64(m, 512),
            .qsa_qk_raw = try op_contract.checkedMulU64(m, 640),
            .qsa_k_raw = try op_contract.checkedMulU64(m, 128),
        }),
    };
}

pub const QKVI_SPLIT_CONTRACT: op_contract.OpContract(QkviSplitArg, MetalRoute, QkviSplitScalars, void) = .{
    .args = .init(.{
        .qkvi = roArg(MetalRoute, Rank.range(1, 3), DT_BF16, .exact),
        .q_raw = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .exact),
        .q_gate = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .exact),
        .k_raw = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .exact),
        .v_raw = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .exact),
        .qsa_qk_raw = woArg(MetalRoute, Rank.range(1, 3), DT_BF16, .exact),
        .qsa_k_raw = woArg(MetalRoute, Rank.range(1, 3), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_qkvi_split_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateQkviSplitDims,
};

// ── 8. HINT4L G16-U64 -> INT8 Unpack (1 graph) ───────────────────────────────

pub const Hint4lUnpackArg = enum(u8) { w_pack, m_scales, q_out };
pub const Hint4lUnpackScalars = struct { total_rows: u32, k_dim: u32 };
pub const Hint4lUnpackDims = struct { total_blocks: u32 };

fn validateHint4lUnpackDims(
    facts: *const op_contract.Facts(Hint4lUnpackArg),
    s: Hint4lUnpackScalars,
) op_contract.Error!op_contract.Need(Hint4lUnpackArg, Hint4lUnpackDims) {
    if (s.total_rows == 0 or s.k_dim < 256 or (s.k_dim % 256) != 0) return error.InvalidShape;
    const wf = facts.get(.w_pack) orelse return error.InvalidShape;
    const mf = facts.get(.m_scales) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    if ((wf.byte_offset & 7) != 0 or (mf.byte_offset & 7) != 0 or (qf.byte_offset & 15) != 0) return error.InvalidShape;

    const rows: u64 = s.total_rows;
    const k: u64 = s.k_dim;
    const total_chunks16 = try op_contract.checkedMulU64(rows, k / 16);
    const chunks_per_tg: u64 = 256 * 32;
    const total_blocks = std.math.cast(u32, (total_chunks16 + chunks_per_tg - 1) / chunks_per_tg) orelse return error.InvalidShape;
    return .{
        .dims = .{ .total_blocks = total_blocks },
        .elems = .init(.{
            .w_pack = try op_contract.checkedMulU64(rows, k / 2),
            .m_scales = try op_contract.checkedMulU64(rows, k / 256),
            .q_out = try op_contract.checkedMulU64(rows, k),
        }),
    };
}

pub const HINT4L_UNPACK_G16_U64_CONTRACT: op_contract.OpContract(Hint4lUnpackArg, MetalRoute, Hint4lUnpackScalars, Hint4lUnpackDims) = .{
    .args = .init(.{
        .w_pack = roArg(MetalRoute, Rank.range(1, 3), DT_U8, .exact),
        .m_scales = roArg(MetalRoute, Rank.range(1, 3), DT_U64, .exact),
        .q_out = woArg(MetalRoute, Rank.range(1, 3), DT_I8, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_hint4l_unpack_g16_u64_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateHint4lUnpackDims,
};

// ── 9. GPU Prefault Pages (1 graph) & RoPE InvFreq (1 graph) ─────────────────

pub const GpuPrefaultArg = enum(u8) { src_u32, out_sink };
pub const GpuPrefaultScalars = struct { num_pages: u32 };
pub const GpuPrefaultDims = struct { grid_x: u32 };

fn validateGpuPrefaultDims(
    facts: *const op_contract.Facts(GpuPrefaultArg),
    s: GpuPrefaultScalars,
) op_contract.Error!op_contract.Need(GpuPrefaultArg, GpuPrefaultDims) {
    if (s.num_pages == 0) return error.InvalidShape;
    const sf = facts.get(.src_u32) orelse return error.InvalidShape;
    const of = facts.get(.out_sink) orelse return error.InvalidShape;
    if ((sf.byte_offset & 3) != 0 or (of.byte_offset & 3) != 0) return error.InvalidShape;
    const grid_x: u32 = (s.num_pages + 255) / 256;
    const src_elems = try op_contract.checkedAddU64(
        try op_contract.checkedMulU64(@as(u64, s.num_pages - 1), 4096),
        1,
    );
    return .{
        .dims = .{ .grid_x = grid_x },
        .elems = .init(.{
            .src_u32 = src_elems,
            .out_sink = @as(u64, grid_x) * 8,
        }),
    };
}

pub const GPU_PREFAULT_PAGES_CONTRACT: op_contract.OpContract(GpuPrefaultArg, MetalRoute, GpuPrefaultScalars, GpuPrefaultDims) = .{
    .args = .init(.{
        .src_u32 = roArg(MetalRoute, Rank.range(1, 4), DT_U32, .at_least),
        .out_sink = woArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_gpu_prefault_pages_u32_metal_fn} }),
    .index = indexI64(MetalRoute),
    .dims = validateGpuPrefaultDims,
};

pub const GpuWriteTouchArg = enum(u8) { dst_u32 };

fn validateGpuWriteTouchDims(
    facts: *const op_contract.Facts(GpuWriteTouchArg),
    s: GpuPrefaultScalars,
) op_contract.Error!op_contract.Need(GpuWriteTouchArg, GpuPrefaultDims) {
    if (s.num_pages == 0) return error.InvalidShape;
    const df = facts.get(.dst_u32) orelse return error.InvalidShape;
    if ((df.byte_offset & 3) != 0) return error.InvalidShape;
    const grid_x: u32 = (s.num_pages + 255) / 256;
    const dst_elems = try op_contract.checkedAddU64(
        try op_contract.checkedMulU64(@as(u64, s.num_pages - 1), 4096),
        1,
    );
    return .{
        .dims = .{ .grid_x = grid_x },
        .elems = .init(.{
            .dst_u32 = dst_elems,
        }),
    };
}

pub const GPU_WRITE_TOUCH_PAGES_CONTRACT: op_contract.OpContract(GpuWriteTouchArg, MetalRoute, GpuPrefaultScalars, GpuPrefaultDims) = .{
    .args = .init(.{
        .dst_u32 = woArg(MetalRoute, Rank.range(1, 4), DT_U32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_gpu_write_touch_pages_u32_metal_fn} }),
    .index = indexI64(MetalRoute),
    .dims = validateGpuWriteTouchDims,
};

pub const RopeInvFreqArg = enum(u8) { out_f32 };
pub const RopeInvFreqDims = struct { half_dim: u32 };

fn validateRopeInvFreqDims(
    facts: *const op_contract.Facts(RopeInvFreqArg),
    _: void,
) op_contract.Error!op_contract.Need(RopeInvFreqArg, RopeInvFreqDims) {
    const of = facts.get(.out_f32) orelse return error.InvalidShape;
    const half_dim = try op_contract.checkedPosDimU32(of.shape[0]);
    return .{
        .dims = .{ .half_dim = half_dim },
        .elems = .init(.{ .out_f32 = half_dim }),
    };
}

pub const ROPE_INV_FREQ_F32_CONTRACT: op_contract.OpContract(RopeInvFreqArg, MetalRoute, void, RopeInvFreqDims) = .{
    .args = .init(.{
        .out_f32 = woArg(MetalRoute, Rank.exact(1), DT_F32, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_rope_inv_freq_f32_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateRopeInvFreqDims,
};

// ── 10. BF16 -> Affine Q4-G64 Quantizer (1 graph) ────────────────────────────

pub const QuantBf16ToQ4G64Arg = enum(u8) { x_in, w_q, scales, biases };
pub const QuantBf16ToQ4G64Dims = struct { total_groups: u32 };

fn validateQuantBf16ToQ4G64Dims(
    facts: *const op_contract.Facts(QuantBf16ToQ4G64Arg),
    _: void,
) op_contract.Error!op_contract.Need(QuantBf16ToQ4G64Arg, QuantBf16ToQ4G64Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales) orelse return error.InvalidShape;
    const bf = facts.get(.biases) orelse return error.InvalidShape;
    if (wf.ndim != xf.ndim or sf.ndim != xf.ndim or bf.ndim != xf.ndim) return error.InvalidShape;

    const last: usize = xf.ndim - 1;
    var rows_u64: u64 = 1;
    for (0..last) |d| {
        const dim = xf.shape[d];
        if (dim <= 0 or wf.shape[d] != dim or sf.shape[d] != dim or bf.shape[d] != dim) return error.InvalidShape;
        rows_u64 = try op_contract.checkedMulU64(rows_u64, @intCast(dim));
    }
    const k_i32 = xf.shape[last];
    if (k_i32 < 64 or @rem(k_i32, 64) != 0) return error.InvalidShape;
    const k_u64: u64 = @intCast(k_i32);
    if (wf.shape[last] != @divExact(k_i32, 8) or
        sf.shape[last] != @divExact(k_i32, 64) or
        bf.shape[last] != @divExact(k_i32, 64)) return error.InvalidShape;

    const total_groups_u64 = try op_contract.checkedMulU64(rows_u64, k_u64 / 64);
    const total_groups = std.math.cast(u32, total_groups_u64) orelse return error.InvalidShape;
    if (total_groups == 0) return error.InvalidShape;
    return .{
        .dims = .{ .total_groups = total_groups },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(rows_u64, k_u64),
            .w_q = try op_contract.checkedMulU64(rows_u64, k_u64 / 8),
            .scales = total_groups_u64,
            .biases = total_groups_u64,
        }),
    };
}

pub const QUANT_BF16_TO_Q4_G64_CONTRACT: op_contract.OpContract(QuantBf16ToQ4G64Arg, MetalRoute, void, QuantBf16ToQ4G64Dims) = .{
    .args = .init(.{
        .x_in = roArg(MetalRoute, Rank.range(2, 3), DT_BF16, .exact),
        .w_q = woArg(MetalRoute, Rank.range(2, 3), DT_U32, .exact),
        .scales = woArg(MetalRoute, Rank.range(2, 3), DT_BF16, .exact),
        .biases = woArg(MetalRoute, Rank.range(2, 3), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_quant_bf16_to_q4_g64_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateQuantBf16ToQ4G64Dims,
};

// ── 11. Affine Q4-G64 M=1 MoE Decode S1 & S2 (2 graphs) ──────────────────────

pub const Q4G64MoeS1Arg = enum(u8) { x_in, w_q, scales, biases, inds, act_out };
pub const Q4G64MoeS1Dims = struct { e_dim: u32, i_dim: u32, h_dim: u32, topk: u32 };

pub const Q4_G64_MOE_DECODE_MAX_M: u32 = 1;

fn validateQ4G64MoeS1Dims(
    facts: *const op_contract.Facts(Q4G64MoeS1Arg),
    _: void,
) op_contract.Error!op_contract.Need(Q4G64MoeS1Arg, Q4G64MoeS1Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales) orelse return error.InvalidShape;
    const bf = facts.get(.biases) orelse return error.InvalidShape;
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const af = facts.get(.act_out) orelse return error.InvalidShape;

    if (xf.shape[0] != @as(i32, @intCast(Q4_G64_MOE_DECODE_MAX_M))) return error.InvalidShape;
    const h_i32 = xf.shape[1];
    if (h_i32 < 64 or @rem(h_i32, 64) != 0) return error.InvalidShape;
    const e_i32 = wf.shape[0];
    const two_i = wf.shape[1];
    const topk_i32 = af.shape[0];
    const i_i32 = af.shape[1];
    if (e_i32 <= 0 or i_i32 <= 0 or topk_i32 <= 0 or two_i != i_i32 * 2) return error.InvalidShape;
    if (wf.shape[2] != @divExact(h_i32, 8)) return error.InvalidShape;
    if (sf.shape[0] != e_i32 or sf.shape[1] != two_i or sf.shape[2] != @divExact(h_i32, 64)) return error.InvalidShape;
    if (bf.shape[0] != e_i32 or bf.shape[1] != two_i or bf.shape[2] != @divExact(h_i32, 64)) return error.InvalidShape;
    const inds_ok = (inf.ndim == 1 and inf.shape[0] == topk_i32) or
        (inf.ndim == 2 and inf.shape[0] == 1 and inf.shape[1] == topk_i32);
    if (!inds_ok) return error.InvalidShape;

    const e_u: u64 = @intCast(e_i32);
    const two_i_u: u64 = @intCast(two_i);
    const h_u: u64 = @intCast(h_i32);
    const topk_u: u64 = @intCast(topk_i32);
    const i_u: u64 = @intCast(i_i32);
    const e_2i = try op_contract.checkedMulU64(e_u, two_i_u);
    return .{
        .dims = .{ .e_dim = @intCast(e_i32), .i_dim = @intCast(i_i32), .h_dim = @intCast(h_i32), .topk = @intCast(topk_i32) },
        .elems = .init(.{
            .x_in = h_u,
            .w_q = try op_contract.checkedMulU64(e_2i, h_u / 8),
            .scales = try op_contract.checkedMulU64(e_2i, h_u / 64),
            .biases = try op_contract.checkedMulU64(e_2i, h_u / 64),
            .inds = topk_u,
            .act_out = try op_contract.checkedMulU64(topk_u, i_u),
        }),
    };
}

pub const Q4_G64_MOE_DECODE_S1_CONTRACT: op_contract.OpContract(Q4G64MoeS1Arg, MetalRoute, void, Q4G64MoeS1Dims) = .{
    .args = .init(.{
        .x_in = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .w_q = roArg(MetalRoute, Rank.exact(3), DT_U32, .exact),
        .scales = roArg(MetalRoute, Rank.exact(3), DT_BF16, .exact),
        .biases = roArg(MetalRoute, Rank.exact(3), DT_BF16, .exact),
        .inds = roArg(MetalRoute, Rank.range(1, 2), DT_U32, .exact),
        .act_out = woArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_q4_g64_moe_decode_s1_swiglu_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateQ4G64MoeS1Dims,
};

pub const Q4G64MoeS2Arg = enum(u8) { act_in, w_q, scales, biases, inds, scores, sh_down, sg_logit, y_out };
pub const Q4G64MoeS2Dims = struct { e_dim: u32, h_dim: u32, i_dim: u32, topk: u32 };

fn validateQ4G64MoeS2Dims(
    facts: *const op_contract.Facts(Q4G64MoeS2Arg),
    _: void,
) op_contract.Error!op_contract.Need(Q4G64MoeS2Arg, Q4G64MoeS2Dims) {
    const af = facts.get(.act_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales) orelse return error.InvalidShape;
    const bf = facts.get(.biases) orelse return error.InvalidShape;
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const shf = facts.get(.sh_down) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    if (yf.shape[0] != 1) return error.InvalidShape;
    const topk_i32 = af.shape[0];
    const i_i32 = af.shape[1];
    const e_i32 = wf.shape[0];
    const h_i32 = wf.shape[1];
    if (e_i32 <= 0 or h_i32 <= 0 or topk_i32 <= 0) return error.InvalidShape;
    if (i_i32 < 64 or @rem(i_i32, 64) != 0) return error.InvalidShape;
    if (wf.shape[2] != @divExact(i_i32, 8)) return error.InvalidShape;
    if (sf.shape[0] != e_i32 or sf.shape[1] != h_i32 or sf.shape[2] != @divExact(i_i32, 64)) return error.InvalidShape;
    if (bf.shape[0] != e_i32 or bf.shape[1] != h_i32 or bf.shape[2] != @divExact(i_i32, 64)) return error.InvalidShape;
    if (yf.shape[1] != h_i32) return error.InvalidShape;
    const inds_ok = (inf.ndim == 1 and inf.shape[0] == topk_i32) or
        (inf.ndim == 2 and inf.shape[0] == 1 and inf.shape[1] == topk_i32);
    const scores_ok = (scf.ndim == 1 and scf.shape[0] == topk_i32) or
        (scf.ndim == 2 and scf.shape[0] == 1 and scf.shape[1] == topk_i32);
    const sh_ok = (shf.ndim == 2 and shf.shape[0] == 1 and shf.shape[1] == h_i32) or
        (shf.ndim == 1 and shf.shape[0] == h_i32);
    if (!inds_ok or !scores_ok or !sh_ok) return error.InvalidShape;

    const e_h = try op_contract.checkedMulU64(@intCast(e_i32), @intCast(h_i32));
    const i_u: u64 = @intCast(i_i32);
    const topk_u: u64 = @intCast(topk_i32);
    const h_u: u64 = @intCast(h_i32);
    return .{
        .dims = .{ .e_dim = @intCast(e_i32), .h_dim = @intCast(h_i32), .i_dim = @intCast(i_i32), .topk = @intCast(topk_i32) },
        .elems = .init(.{
            .act_in = try op_contract.checkedMulU64(topk_u, i_u),
            .w_q = try op_contract.checkedMulU64(e_h, i_u / 8),
            .scales = try op_contract.checkedMulU64(e_h, i_u / 64),
            .biases = try op_contract.checkedMulU64(e_h, i_u / 64),
            .inds = topk_u,
            .scores = topk_u,
            .sh_down = h_u,
            .sg_logit = 1,
            .y_out = h_u,
        }),
    };
}

pub const Q4_G64_MOE_DECODE_S2_CONTRACT: op_contract.OpContract(Q4G64MoeS2Arg, MetalRoute, void, Q4G64MoeS2Dims) = .{
    .args = .init(.{
        .act_in = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .w_q = roArg(MetalRoute, Rank.exact(3), DT_U32, .exact),
        .scales = roArg(MetalRoute, Rank.exact(3), DT_BF16, .exact),
        .biases = roArg(MetalRoute, Rank.exact(3), DT_BF16, .exact),
        .inds = roArg(MetalRoute, Rank.range(1, 2), DT_U32, .exact),
        .scores = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .exact),
        .sh_down = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .exact),
        .sg_logit = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .exact),
        .y_out = woArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_q4_g64_moe_decode_s2_sum_shared_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateQ4G64MoeS2Dims,
};

// ── 12. Argmax & Top-K Finite F32 (4 graphs) ─────────────────────────────────

pub const ArgmaxStage1Arg = enum(u8) { logits, mask, part_val, part_idx, nonfinite_flag };
pub const ArgmaxStage1Dims = struct { m_rows: u32, vocab: u32 };

fn validateArgmaxStage1Dims(
    facts: *const op_contract.Facts(ArgmaxStage1Arg),
    _: void,
) op_contract.Error!op_contract.Need(ArgmaxStage1Arg, ArgmaxStage1Dims) {
    const lf = facts.get(.logits) orelse return error.InvalidShape;
    const pvf = facts.get(.part_val) orelse return error.InvalidShape;
    const pif = facts.get(.part_idx) orelse return error.InvalidShape;
    const m_rows = try op_contract.checkedPosDimU32(lf.shape[0]);
    const vocab = try op_contract.checkedPosDimU32(lf.shape[1]);
    const pv_ok = (pvf.ndim == 2 and pvf.shape[0] >= lf.shape[0] and pvf.shape[1] == 64) or (pvf.ndim == 1);
    const pi_ok = (pif.ndim == 2 and pif.shape[0] >= lf.shape[0] and pif.shape[1] == 64) or (pif.ndim == 1);
    if (!pv_ok or !pi_ok) return error.InvalidShape;
    const part_need = try op_contract.checkedMulU64(m_rows, 64);
    return .{
        .dims = .{ .m_rows = m_rows, .vocab = vocab },
        .elems = .init(.{
            .logits = try op_contract.checkedMulU64(m_rows, vocab),
            .mask = if (facts.get(.mask) != null) vocab else 0,
            .part_val = part_need,
            .part_idx = part_need,
            .nonfinite_flag = 1,
        }),
    };
}

pub const ARGMAX_FINITE_F32_STAGE1_CONTRACT: op_contract.OpContract(ArgmaxStage1Arg, MetalRoute, void, ArgmaxStage1Dims) = .{
    .args = .init(.{
        .logits = roArg(MetalRoute, Rank.exact(2), DT_F32, .exact),
        .mask = optRoArg(MetalRoute, Rank.range(1, 2), DT_MASK, .at_least),
        .part_val = woArg(MetalRoute, Rank.range(1, 2), DT_F32, .at_least),
        .part_idx = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .nonfinite_flag = rwArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_argmax_finite_f32_stage1_metal_fn} }),
    .index = indexI64(MetalRoute),
    .dims = validateArgmaxStage1Dims,
};

pub const ArgmaxStage2Arg = enum(u8) { part_val, part_idx, out_ids };
pub const ArgmaxStage2Scalars = struct { m_rows: u32, dst_offset: u32 };

fn validateArgmaxStage2Dims(
    _: *const op_contract.Facts(ArgmaxStage2Arg),
    s: ArgmaxStage2Scalars,
) op_contract.Error!op_contract.Need(ArgmaxStage2Arg, void) {
    if (s.m_rows == 0) return error.InvalidShape;
    const part_need = try op_contract.checkedMulU64(s.m_rows, 64);
    const out_need = try op_contract.checkedAddU64(s.dst_offset, s.m_rows);
    return .{
        .dims = {},
        .elems = .init(.{
            .part_val = part_need,
            .part_idx = part_need,
            .out_ids = out_need,
        }),
    };
}

pub const ARGMAX_FINITE_F32_STAGE2_CONTRACT: op_contract.OpContract(ArgmaxStage2Arg, MetalRoute, ArgmaxStage2Scalars, void) = .{
    .args = .init(.{
        .part_val = roArg(MetalRoute, Rank.range(1, 2), DT_F32, .at_least),
        .part_idx = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_ids = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_argmax_finite_f32_stage2_metal_fn} }),
    .index = indexI64(MetalRoute),
    .dims = validateArgmaxStage2Dims,
};

pub const TopKRoute = enum(u8) { k1, general };
pub const TopKStage1Arg = enum(u8) { logits, mask, part_val, part_idx, nonfinite_flag };
pub const TopKStage1Scalars = struct { k_req: u32 };
pub const TopKStage1Dims = struct { m_rows: u32, vocab: u32 };

fn validateTopKStage1Dims(
    facts: *const op_contract.Facts(TopKStage1Arg),
    s: TopKStage1Scalars,
) op_contract.Error!op_contract.Need(TopKStage1Arg, TopKStage1Dims) {
    if (s.k_req == 0 or s.k_req > 64) return error.InvalidShape;
    const lf = facts.get(.logits) orelse return error.InvalidShape;
    const m_rows = try op_contract.checkedPosDimU32(lf.shape[0]);
    const vocab = try op_contract.checkedPosDimU32(lf.shape[1]);
    const part_need = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m_rows, 64), s.k_req);
    return .{
        .dims = .{ .m_rows = m_rows, .vocab = vocab },
        .elems = .init(.{
            .logits = try op_contract.checkedMulU64(m_rows, vocab),
            .mask = if (facts.get(.mask) != null) vocab else 0,
            .part_val = part_need,
            .part_idx = part_need,
            .nonfinite_flag = 1,
        }),
    };
}

pub const TOPK_FINITE_F32_STAGE1_CONTRACT: op_contract.OpContract(TopKStage1Arg, TopKRoute, TopKStage1Scalars, TopKStage1Dims) = .{
    .args = .init(.{
        .logits = roArg(TopKRoute, Rank.exact(2), DT_F32, .exact),
        .mask = optRoArg(TopKRoute, Rank.range(1, 2), DT_MASK, .at_least),
        .part_val = woArg(TopKRoute, Rank.range(1, 2), DT_F32, .at_least),
        .part_idx = woArg(TopKRoute, Rank.range(1, 2), DT_I32, .at_least),
        .nonfinite_flag = rwArg(TopKRoute, Rank.range(1, 2), DT_U32, .at_least),
    }),
    .kernels = .init(.{
        .k1 = &.{fusion_gen.qwen4_topk_finite_f32_stage1_k1_metal_fn},
        .general = &.{fusion_gen.qwen4_topk_finite_f32_stage1_metal_fn},
    }),
    .index = indexI64(TopKRoute),
    .dims = validateTopKStage1Dims,
};

pub const TopKStage2Arg = enum(u8) { part_val, part_idx, out_val, out_idx };
pub const TopKStage2Scalars = struct { m_rows: u32, k_req: u32 };

fn validateTopKStage2Dims(
    _: *const op_contract.Facts(TopKStage2Arg),
    s: TopKStage2Scalars,
) op_contract.Error!op_contract.Need(TopKStage2Arg, void) {
    if (s.m_rows == 0 or s.k_req == 0 or s.k_req > 64) return error.InvalidShape;
    const out_need = try op_contract.checkedMulU64(s.m_rows, s.k_req);
    const part_need = try op_contract.checkedMulU64(out_need, 64);
    return .{
        .dims = {},
        .elems = .init(.{
            .part_val = part_need,
            .part_idx = part_need,
            .out_val = out_need,
            .out_idx = out_need,
        }),
    };
}

pub const TOPK_FINITE_F32_STAGE2_CONTRACT: op_contract.OpContract(TopKStage2Arg, TopKRoute, TopKStage2Scalars, void) = .{
    .args = .init(.{
        .part_val = roArg(TopKRoute, Rank.range(1, 2), DT_F32, .at_least),
        .part_idx = roArg(TopKRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_val = woArg(TopKRoute, Rank.range(1, 2), DT_F32, .at_least),
        .out_idx = woArg(TopKRoute, Rank.range(1, 2), DT_I32, .at_least),
    }),
    .kernels = .init(.{
        .k1 = &.{fusion_gen.qwen4_topk_finite_f32_stage2_k1_metal_fn},
        .general = &.{fusion_gen.qwen4_topk_finite_f32_stage2_metal_fn},
    }),
    .index = indexI64(TopKRoute),
    .dims = validateTopKStage2Dims,
};

// ── 12c. Stage-1 Argmax & Top-K Finite BF16 (`uint4` 16-byte aligned, 3 graphs) ──

fn validateArgmaxBf16Stage1Dims(
    facts: *const op_contract.Facts(ArgmaxStage1Arg),
    _: void,
) op_contract.Error!op_contract.Need(ArgmaxStage1Arg, ArgmaxStage1Dims) {
    const lf = facts.get(.logits) orelse return error.InvalidShape;
    // Vectorized `uint4` (`8 x bfloat` = 16 B) loads in `argmax_finite_bf16.qkh.hpp` require 16 B base alignment.
    if (!isByteOffsetAligned(lf, 16)) return error.InvalidShape;
    return validateArgmaxStage1Dims(facts, {});
}

pub const ARGMAX_FINITE_BF16_STAGE1_CONTRACT: op_contract.OpContract(ArgmaxStage1Arg, MetalRoute, void, ArgmaxStage1Dims) = .{
    .args = .init(.{
        .logits = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .mask = optRoArg(MetalRoute, Rank.range(1, 2), DT_MASK, .at_least),
        .part_val = woArg(MetalRoute, Rank.range(1, 2), DT_F32, .at_least),
        .part_idx = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .nonfinite_flag = rwArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_argmax_finite_bf16_stage1_metal_fn} }),
    .index = indexI64(MetalRoute),
    .dims = validateArgmaxBf16Stage1Dims,
};

fn validateTopKBf16Stage1Dims(
    facts: *const op_contract.Facts(TopKStage1Arg),
    s: TopKStage1Scalars,
) op_contract.Error!op_contract.Need(TopKStage1Arg, TopKStage1Dims) {
    const lf = facts.get(.logits) orelse return error.InvalidShape;
    // Vectorized `uint4` (`8 x bfloat` = 16 B) loads in `topk_finite_bf16.qkh.hpp` require 16 B base alignment.
    if (!isByteOffsetAligned(lf, 16)) return error.InvalidShape;
    return validateTopKStage1Dims(facts, s);
}

pub const TOPK_FINITE_BF16_STAGE1_CONTRACT: op_contract.OpContract(TopKStage1Arg, TopKRoute, TopKStage1Scalars, TopKStage1Dims) = .{
    .args = .init(.{
        .logits = roArg(TopKRoute, Rank.exact(2), DT_BF16, .exact),
        .mask = optRoArg(TopKRoute, Rank.range(1, 2), DT_MASK, .at_least),
        .part_val = woArg(TopKRoute, Rank.range(1, 2), DT_F32, .at_least),
        .part_idx = woArg(TopKRoute, Rank.range(1, 2), DT_I32, .at_least),
        .nonfinite_flag = rwArg(TopKRoute, Rank.range(1, 2), DT_U32, .at_least),
    }),
    .kernels = .init(.{
        .k1 = &.{fusion_gen.qwen4_topk_finite_bf16_stage1_k1_metal_fn},
        .general = &.{fusion_gen.qwen4_topk_finite_bf16_stage1_metal_fn},
    }),
    .index = indexI64(TopKRoute),
    .dims = validateTopKBf16Stage1Dims,
};

// ── 13. Small-M HINT8 MoE Decode S1 & S2 (2 graphs) ──────────────────────────

pub const Hint8MoeS1Arg = enum(u8) { x_rot, w_q, w_s, inds, y_out };
pub const Hint8MoeS1Dims = struct { m_dim: u32, e_dim: u32, n_dim: u32, k_dim: u32, topk: u32 };

fn validateHint8MoeS1Dims(
    facts: *const op_contract.Facts(Hint8MoeS1Arg),
    _: void,
) op_contract.Error!op_contract.Need(Hint8MoeS1Arg, Hint8MoeS1Dims) {
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.w_s) orelse return error.InvalidShape;
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m_i32 = xf.shape[0];
    const k_i32 = xf.shape[1];
    if (m_i32 <= 0 or k_i32 < 256 or @rem(k_i32, 256) != 0) return error.InvalidShape;
    const e_i32 = wf.shape[0];
    const n_i32 = wf.shape[1];
    const total_pairs = yf.shape[0];
    if (e_i32 <= 0 or n_i32 <= 0 or total_pairs <= 0 or @rem(total_pairs, m_i32) != 0) return error.InvalidShape;
    const topk_i32 = @divExact(total_pairs, m_i32);
    if (topk_i32 <= 0) return error.InvalidShape;
    if (wf.shape[2] != k_i32 or yf.shape[1] != n_i32) return error.InvalidShape;
    if (sf.shape[0] != e_i32 or sf.shape[1] != @divExact(k_i32, 256) or sf.shape[2] != n_i32) return error.InvalidShape;
    const inds_ok = (inf.ndim == 1 and inf.shape[0] == total_pairs) or
        (inf.ndim == 2 and inf.shape[0] == m_i32 and inf.shape[1] == topk_i32);
    if (!inds_ok) return error.InvalidShape;
    if ((xf.byte_offset & 15) != 0 or (wf.byte_offset & 15) != 0) return error.InvalidShape;

    const m_u: u64 = @intCast(m_i32);
    const k_u: u64 = @intCast(k_i32);
    const e_u: u64 = @intCast(e_i32);
    const n_u: u64 = @intCast(n_i32);
    const pairs_u: u64 = @intCast(total_pairs);
    return .{
        .dims = .{ .m_dim = @intCast(m_i32), .e_dim = @intCast(e_i32), .n_dim = @intCast(n_i32), .k_dim = @intCast(k_i32), .topk = @intCast(topk_i32) },
        .elems = .init(.{
            .x_rot = try op_contract.checkedMulU64(m_u, k_u),
            .w_q = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_u, n_u), k_u),
            .w_s = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_u, k_u / 256), n_u),
            .inds = pairs_u,
            .y_out = try op_contract.checkedMulU64(pairs_u, n_u),
        }),
    };
}

pub const HINT8_MOE_DECODE_S1_CONTRACT: op_contract.OpContract(Hint8MoeS1Arg, MetalRoute, void, Hint8MoeS1Dims) = .{
    .args = .init(.{
        .x_rot = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .w_q = roArg(MetalRoute, Rank.exact(3), DT_I8, .exact),
        .w_s = roArg(MetalRoute, Rank.exact(3), DT_F32, .exact),
        .inds = roArg(MetalRoute, Rank.range(1, 2), DT_U32, .exact),
        .y_out = woArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_hint8_moe_decode_s1_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateHint8MoeS1Dims,
};

pub const Hint8MoeS2Arg = enum(u8) { act_rot, w_q, w_s, inds, scores, sh_down, sg_logit, y_out };
pub const Hint8MoeS2Dims = struct { m_dim: u32, e_dim: u32, h_dim: u32, i_dim: u32, topk: u32 };

fn validateHint8MoeS2Dims(
    facts: *const op_contract.Facts(Hint8MoeS2Arg),
    _: void,
) op_contract.Error!op_contract.Need(Hint8MoeS2Arg, Hint8MoeS2Dims) {
    const af = facts.get(.act_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.w_s) orelse return error.InvalidShape;
    const inf = facts.get(.inds) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const shf = facts.get(.sh_down) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m_i32 = yf.shape[0];
    const total_pairs = af.shape[0];
    const i_i32 = af.shape[1];
    const e_i32 = wf.shape[0];
    const h_i32 = wf.shape[1];
    if (m_i32 <= 0 or e_i32 <= 0 or h_i32 <= 0 or total_pairs <= 0 or @rem(total_pairs, m_i32) != 0) return error.InvalidShape;
    const topk_i32 = @divExact(total_pairs, m_i32);
    if (topk_i32 <= 0 or i_i32 < 256 or @rem(i_i32, 256) != 0) return error.InvalidShape;
    if (wf.shape[2] != i_i32 or yf.shape[1] != h_i32) return error.InvalidShape;
    if (sf.shape[0] != e_i32 or sf.shape[1] != @divExact(i_i32, 256) or sf.shape[2] != h_i32) return error.InvalidShape;
    const inds_ok = (inf.ndim == 1 and inf.shape[0] == total_pairs) or
        (inf.ndim == 2 and inf.shape[0] == m_i32 and inf.shape[1] == topk_i32);
    const scores_ok = (scf.ndim == 1 and scf.shape[0] == total_pairs) or
        (scf.ndim == 2 and scf.shape[0] == m_i32 and scf.shape[1] == topk_i32);
    const sh_ok = (m_i32 == 1 and shf.ndim == 1 and shf.shape[0] == h_i32) or
        (shf.ndim == 2 and shf.shape[0] == m_i32 and shf.shape[1] == h_i32);
    if (!inds_ok or !scores_ok or !sh_ok) return error.InvalidShape;
    if ((af.byte_offset & 15) != 0 or (wf.byte_offset & 15) != 0) return error.InvalidShape;

    const m_u: u64 = @intCast(m_i32);
    const e_u: u64 = @intCast(e_i32);
    const h_u: u64 = @intCast(h_i32);
    const i_u: u64 = @intCast(i_i32);
    const pairs_u: u64 = @intCast(total_pairs);
    return .{
        .dims = .{ .m_dim = @intCast(m_i32), .e_dim = @intCast(e_i32), .h_dim = @intCast(h_i32), .i_dim = @intCast(i_i32), .topk = @intCast(topk_i32) },
        .elems = .init(.{
            .act_rot = try op_contract.checkedMulU64(pairs_u, i_u),
            .w_q = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_u, h_u), i_u),
            .w_s = try op_contract.checkedMulU64(try op_contract.checkedMulU64(e_u, i_u / 256), h_u),
            .inds = pairs_u,
            .scores = pairs_u,
            .sh_down = try op_contract.checkedMulU64(m_u, h_u),
            .sg_logit = m_u,
            .y_out = try op_contract.checkedMulU64(m_u, h_u),
        }),
    };
}

pub const HINT8_MOE_DECODE_S2_CONTRACT: op_contract.OpContract(Hint8MoeS2Arg, MetalRoute, void, Hint8MoeS2Dims) = .{
    .args = .init(.{
        .act_rot = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .w_q = roArg(MetalRoute, Rank.exact(3), DT_I8, .exact),
        .w_s = roArg(MetalRoute, Rank.exact(3), DT_F32, .exact),
        .inds = roArg(MetalRoute, Rank.range(1, 2), DT_U32, .exact),
        .scores = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .exact),
        .sh_down = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .exact),
        .sg_logit = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .exact),
        .y_out = woArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_hint8_moe_decode_s2_wsum_shared_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateHint8MoeS2Dims,
};

// ── 14. PLE Tree Conv Add (1 graph) ──────────────────────────────────────────

pub const PleTreeConvAddArg = enum(u8) { conv_cat, conv_w, tap_idx, gv, stream_in, out };
pub const PleTreeConvAddScalars = struct { src_rows: u32, w_nodes: u32, ch: u32, k_size: u32 };

fn validatePleTreeConvAddDims(
    _: *const op_contract.Facts(PleTreeConvAddArg),
    s: PleTreeConvAddScalars,
) op_contract.Error!op_contract.Need(PleTreeConvAddArg, void) {
    if (s.src_rows == 0 or s.w_nodes == 0 or s.ch == 0 or s.k_size == 0 or s.k_size > 8) return error.InvalidShape;
    const w_ch = try op_contract.checkedMulU64(s.w_nodes, s.ch);
    return .{
        .dims = {},
        .elems = .init(.{
            .conv_cat = try op_contract.checkedMulU64(s.src_rows, s.ch),
            .conv_w = try op_contract.checkedMulU64(s.ch, s.k_size),
            .tap_idx = try op_contract.checkedMulU64(s.w_nodes, s.k_size),
            .gv = w_ch,
            .stream_in = w_ch,
            .out = w_ch,
        }),
    };
}

pub const PLE_TREE_CONV_ADD_CONTRACT: op_contract.OpContract(PleTreeConvAddArg, MetalRoute, PleTreeConvAddScalars, void) = .{
    .args = .init(.{
        .conv_cat = roArg(MetalRoute, Rank.range(1, 3), DT_BF16, .at_least),
        .conv_w = roArg(MetalRoute, Rank.range(1, 3), DT_BF16, .exact),
        .tap_idx = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .exact),
        .gv = roArg(MetalRoute, Rank.range(1, 3), DT_BF16, .exact),
        .stream_in = roArg(MetalRoute, Rank.range(1, 3), DT_BF16, .exact),
        .out = woArg(MetalRoute, Rank.range(1, 3), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_ple_tree_conv_add_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validatePleTreeConvAddDims,
};

// ── 15. Speculative-Tree Commit Gather (2 graphs) & QSA Pool K Prep (1 graph) ──

pub const RowGatherBf16Arg = enum(u8) { src, row_idx, dst };
pub const RowGatherBf16Scalars = struct { src_rows: u32, n_rows: u32, width: u32 };

fn validateRowGatherBf16Dims(
    _: *const op_contract.Facts(RowGatherBf16Arg),
    s: RowGatherBf16Scalars,
) op_contract.Error!op_contract.Need(RowGatherBf16Arg, void) {
    if (s.src_rows == 0 or s.n_rows == 0 or s.width == 0) return error.InvalidShape;
    return .{
        .dims = {},
        .elems = .init(.{
            .src = try op_contract.checkedMulU64(s.src_rows, s.width),
            .row_idx = s.n_rows,
            .dst = try op_contract.checkedMulU64(s.n_rows, s.width),
        }),
    };
}

pub const ROW_GATHER_BF16_CONTRACT: op_contract.OpContract(RowGatherBf16Arg, MetalRoute, RowGatherBf16Scalars, void) = .{
    .args = .init(.{
        .src = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .row_idx = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .dst = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_row_gather_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateRowGatherBf16Dims,
};

pub const ROW_GATHER_F32_CONTRACT: op_contract.OpContract(RowGatherBf16Arg, MetalRoute, RowGatherBf16Scalars, void) = .{
    .args = .init(.{
        .src = roArg(MetalRoute, Rank.range(1, 4), DT_F32, .at_least),
        .row_idx = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .dst = woArg(MetalRoute, Rank.range(1, 4), DT_F32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_row_gather_f32_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateRowGatherBf16Dims,
};

pub const KvPathGatherAppendArg = enum(u8) { cand_k, cand_v, cand_kraw, path, kv_k_dst, kv_v_dst, kraw_dst };
pub const KvPathGatherAppendScalars = struct { k_commit: u32, hkv: u32, hd: u32, qsa_hd: u32, active_len: u32, ctx_win: u32, base_pos: u32 };
pub const KvPathGatherAppendDims = struct { total_elems: u32 };

fn validateKvPathGatherAppendDims(
    _: *const op_contract.Facts(KvPathGatherAppendArg),
    s: KvPathGatherAppendScalars,
) op_contract.Error!op_contract.Need(KvPathGatherAppendArg, KvPathGatherAppendDims) {
    if (s.k_commit == 0 or s.hkv == 0 or s.hd == 0 or s.active_len == 0 or s.ctx_win == 0) return error.InvalidShape;
    const end_pos = std.math.add(u32, s.base_pos, s.k_commit) catch return error.InvalidShape;
    if (end_pos > s.ctx_win) return error.InvalidShape;
    const kv_elems = std.math.mul(u32, s.hkv, s.hd) catch return error.InvalidShape;
    const total_elems = std.math.add(u32, kv_elems, s.qsa_hd) catch return error.InvalidShape;
    if (total_elems == 0) return error.InvalidShape;
    const cand_kv_need = try op_contract.checkedMulU64(kv_elems, s.active_len);
    const dst_kv_need = try op_contract.checkedMulU64(kv_elems, s.ctx_win);
    return .{
        .dims = .{ .total_elems = total_elems },
        .elems = .init(.{
            .cand_k = cand_kv_need,
            .cand_v = cand_kv_need,
            .cand_kraw = try op_contract.checkedMulU64(s.active_len, s.qsa_hd),
            .path = s.k_commit,
            .kv_k_dst = dst_kv_need,
            .kv_v_dst = dst_kv_need,
            .kraw_dst = try op_contract.checkedMulU64(s.k_commit, s.qsa_hd),
        }),
    };
}

pub const KV_PATH_GATHER_APPEND_CONTRACT: op_contract.OpContract(KvPathGatherAppendArg, MetalRoute, KvPathGatherAppendScalars, KvPathGatherAppendDims) = .{
    .args = .init(.{
        .cand_k = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .cand_v = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .cand_kraw = roArg(MetalRoute, Rank.range(1, 3), DT_BF16, .at_least),
        .path = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .kv_k_dst = rwArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .kv_v_dst = rwArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .kraw_dst = woArg(MetalRoute, Rank.range(1, 3), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_kv_path_gather_append_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateKvPathGatherAppendDims,
};

pub const QsaPoolKPrepArg = enum(u8) { k_cat, norm_w, k_pool };
pub const QsaPoolKPrepScalars = struct { n_blocks: u32, ratio: u32, nb_cached: u32, rope_dims: u32, pos_base: u32, eps: f32, rope_theta: f32 };

fn validateQsaPoolKPrepDims(
    _: *const op_contract.Facts(QsaPoolKPrepArg),
    s: QsaPoolKPrepScalars,
) op_contract.Error!op_contract.Need(QsaPoolKPrepArg, void) {
    if (s.n_blocks == 0 or s.ratio == 0) return error.InvalidShape;
    if (s.rope_dims != 0 and s.rope_dims != 64 and s.rope_dims != 128) return error.InvalidShape;
    if (!std.math.isFinite(s.eps) or !std.math.isFinite(s.rope_theta) or s.rope_theta <= 0.0) return error.InvalidShape;
    // Guard u32 RoPE position arithmetic in `qsa_pool_k_prep.qkh.hpp:135`:
    // `pos = pos_base + (nb_cached + b_idx) * ratio` must not wrap u32.
    const end_blk_u32 = std.math.add(u32, s.nb_cached, s.n_blocks) catch return error.InvalidShape;
    const end_pos_rel = std.math.mul(u32, end_blk_u32, s.ratio) catch return error.InvalidShape;
    _ = std.math.add(u32, s.pos_base, end_pos_rel) catch return error.InvalidShape;
    const need_in = try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.n_blocks, s.ratio), 128);
    const need_out = try op_contract.checkedMulU64(end_blk_u32, 128);
    return .{
        .dims = {},
        .elems = .init(.{
            .k_cat = need_in,
            .norm_w = 128,
            .k_pool = need_out,
        }),
    };
}

pub const QSA_POOL_K_PREP_CONTRACT: op_contract.OpContract(QsaPoolKPrepArg, MetalRoute, QsaPoolKPrepScalars, void) = .{
    .args = .init(.{
        .k_cat = roArg(MetalRoute, Rank.range(1, 3), DT_BF16, .at_least),
        .norm_w = roArg(MetalRoute, Rank.range(1, 2), DT_BF16, .exact),
        .k_pool = rwArg(MetalRoute, Rank.range(1, 3), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_qsa_pool_k_prep_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateQsaPoolKPrepDims,
};

// ── 17. Tree-Aware Dense GQA SDPA (`DenseSdpaTreeD256Core`, D=256, 1 graph) ──

pub const DenseSdpaTreeD256Arg = enum(u8) { q, k_hist, v_hist, k_cand, v_cand, anc_masks, out };
pub const DenseSdpaTreeD256Scalars = struct { kv_pos: u32, scale: f32 };
pub const DenseSdpaTreeD256Dims = struct {
    hq: u32,
    hkv: u32,
    sq_len: u32,
    hist_kv_cap: u32,
    cand_kv_cap: u32,
};

pub const DENSE_SDPA_TREE_D256_MAX_ROWS: u32 = 16;

fn validateDenseSdpaTreeD256Dims(
    facts: *const op_contract.Facts(DenseSdpaTreeD256Arg),
    s: DenseSdpaTreeD256Scalars,
) op_contract.Error!op_contract.Need(DenseSdpaTreeD256Arg, DenseSdpaTreeD256Dims) {
    if (!std.math.isFinite(s.scale)) return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const khf = facts.get(.k_hist) orelse return error.InvalidShape;
    const vhf = facts.get(.v_hist) orelse return error.InvalidShape;
    const kcf = facts.get(.k_cand) orelse return error.InvalidShape;
    const vcf = facts.get(.v_cand) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    // Vectorized `vec<bfloat,4>` (8 B) loads/stores in `dense_sdpa_tree.qkh.hpp`.
    if (!isByteOffsetAligned(qf, 8) or !isByteOffsetAligned(khf, 8) or !isByteOffsetAligned(vhf, 8) or
        !isByteOffsetAligned(kcf, 8) or !isByteOffsetAligned(vcf, 8) or !isByteOffsetAligned(of, 8))
    {
        return error.InvalidShape;
    }

    if (qf.shape[0] != 1 or khf.shape[0] != 1 or vhf.shape[0] != 1 or
        kcf.shape[0] != 1 or vcf.shape[0] != 1 or of.shape[0] != 1)
    {
        return error.InvalidShape;
    }
    if (qf.shape[3] != 256 or khf.shape[3] != 256 or vhf.shape[3] != 256 or
        kcf.shape[3] != 256 or vcf.shape[3] != 256 or of.shape[3] != 256)
    {
        return error.InvalidShape;
    }
    const hq = try op_contract.checkedPosDimU32(qf.shape[1]);
    const sq_len = try op_contract.checkedPosDimU32(qf.shape[2]);
    if (sq_len > DENSE_SDPA_TREE_D256_MAX_ROWS) return error.InvalidShape;
    const hkv = try op_contract.checkedPosDimU32(khf.shape[1]);
    if (vhf.shape[1] != khf.shape[1] or kcf.shape[1] != khf.shape[1] or vcf.shape[1] != khf.shape[1]) {
        return error.InvalidShape;
    }
    if (of.shape[1] != qf.shape[1] or of.shape[2] != qf.shape[2]) return error.InvalidShape;
    if ((hq % hkv) != 0) return error.InvalidShape;

    const hist_kv_cap = try op_contract.checkedPosDimU32(khf.shape[2]);
    if (vhf.shape[2] != khf.shape[2]) return error.InvalidShape;
    const cand_kv_cap = try op_contract.checkedPosDimU32(kcf.shape[2]);
    if (vcf.shape[2] != kcf.shape[2]) return error.InvalidShape;
    if (s.kv_pos > hist_kv_cap or sq_len > cand_kv_cap) return error.InvalidShape;

    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hq, sq_len), 256);
    const hist_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, hist_kv_cap), 256);
    const cand_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, cand_kv_cap), 256);
    return .{
        .dims = .{
            .hq = hq,
            .hkv = hkv,
            .sq_len = sq_len,
            .hist_kv_cap = hist_kv_cap,
            .cand_kv_cap = cand_kv_cap,
        },
        .elems = .init(.{
            .q = q_elems,
            .k_hist = hist_elems,
            .v_hist = hist_elems,
            .k_cand = cand_elems,
            .v_cand = cand_elems,
            .anc_masks = sq_len,
            .out = q_elems,
        }),
    };
}

pub const DENSE_SDPA_TREE_D256_CONTRACT: op_contract.OpContract(DenseSdpaTreeD256Arg, MetalRoute, DenseSdpaTreeD256Scalars, DenseSdpaTreeD256Dims) = .{
    .args = .init(.{
        .q = roArg(MetalRoute, Rank.exact(4), DT_BF16, .exact),
        .k_hist = roArg(MetalRoute, Rank.exact(4), DT_BF16, .exact),
        .v_hist = roArg(MetalRoute, Rank.exact(4), DT_BF16, .exact),
        .k_cand = roArg(MetalRoute, Rank.exact(4), DT_BF16, .exact),
        .v_cand = roArg(MetalRoute, Rank.exact(4), DT_BF16, .exact),
        .anc_masks = roArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
        .out = woArg(MetalRoute, Rank.exact(4), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_dense_sdpa_tree_d256_bf16_metal_fn} }),
    .index = indexI64(MetalRoute),
    .dims = validateDenseSdpaTreeD256Dims,
};

// ── 22. Load-Time Affine Q6-G64 -> Q2-G64 LM-Head Quantizer (1 graph) ────────

pub const Q6G64ToQ2G64Arg = enum(u8) { w_q, scales, biases, wq_q2, ws_q2, wb_q2 };
pub const Q6G64ToQ2G64Dims = struct { n_rows: u32, k_dim: u32 };

fn validateQ6G64ToQ2G64Dims(
    facts: *const op_contract.Facts(Q6G64ToQ2G64Arg),
    _: void,
) op_contract.Error!op_contract.Need(Q6G64ToQ2G64Arg, Q6G64ToQ2G64Dims) {
    const wqf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales) orelse return error.InvalidShape;
    const bf = facts.get(.biases) orelse return error.InvalidShape;
    const wq2f = facts.get(.wq_q2) orelse return error.InvalidShape;
    const ws2f = facts.get(.ws_q2) orelse return error.InvalidShape;
    const wb2f = facts.get(.wb_q2) orelse return error.InvalidShape;

    const n_rows = try op_contract.checkedPosDimU32(sf.shape[0]);
    const n_g64 = try op_contract.checkedPosDimU32(sf.shape[1]);
    const k_dim = std.math.mul(u32, n_g64, 64) catch return error.InvalidShape;
    if (k_dim < 256 or (k_dim % 256) != 0) return error.InvalidShape;
    const q6_words: u32 = @divExact(k_dim * 6, 32);
    const q2_cols: u32 = @divExact(k_dim, 4);

    if (wqf.shape[0] != n_rows or wqf.shape[1] != q6_words) return error.InvalidShape;
    if (bf.shape[0] != n_rows or bf.shape[1] != n_g64) return error.InvalidShape;
    if (wq2f.shape[0] != n_rows or wq2f.shape[1] != q2_cols) return error.InvalidShape;
    // `Q6G64ToQ2G64Core` writes `wq_q2` via 16-byte `uint4` stores (`group_idx`).
    if (!op_contract.isByteOffsetAligned(wq2f, 16)) return error.InvalidShape;
    if (ws2f.shape[0] != n_rows or ws2f.shape[1] != n_g64) return error.InvalidShape;
    if (wb2f.shape[0] != n_rows or wb2f.shape[1] != n_g64) return error.InvalidShape;

    const wq_elems = try op_contract.checkedMulU64(n_rows, q6_words);
    const g_elems = try op_contract.checkedMulU64(n_rows, n_g64);
    const q2_elems = try op_contract.checkedMulU64(n_rows, q2_cols);
    return .{
        .dims = .{ .n_rows = n_rows, .k_dim = k_dim },
        .elems = .init(.{
            .w_q = wq_elems,
            .scales = g_elems,
            .biases = g_elems,
            .wq_q2 = q2_elems,
            .ws_q2 = g_elems,
            .wb_q2 = g_elems,
        }),
    };
}

pub const Q6_G64_TO_Q2_G64_CONTRACT: op_contract.OpContract(Q6G64ToQ2G64Arg, MetalRoute, void, Q6G64ToQ2G64Dims) = .{
    .args = .init(.{
        .w_q = roArg(MetalRoute, Rank.exact(2), DT_U32, .exact),
        .scales = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .biases = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .wq_q2 = woArg(MetalRoute, Rank.exact(2), DT_U8, .exact),
        .ws_q2 = woArg(MetalRoute, Rank.exact(2), DT_F16, .exact),
        .wb_q2 = woArg(MetalRoute, Rank.exact(2), DT_F16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_q6_g64_to_q2_g64_metal_fn} }),
    .index = indexI64(MetalRoute),
    .dims = validateQ6G64ToQ2G64Dims,
};

// ── 23. Q2 Pass-2 Top-32 Exact Affine Q6-G64 Rescore + Greedy Argmax (1 graph)

pub const Q2Top32RerankQ6G64Arg = enum(u8) { x_bf16, w_q, scales, biases, out_v, out_i, top_ids, nonfinite_flag };
pub const Q2Top32RerankQ6G64Dims = struct { m_rows: u32, k_dim: u32, vocab: u32, num_tgs: u32 };

pub const Q2_TOP32_RERANK_Q6_G64_MAX_M: u32 = 64;

fn validateQ2Top32RerankQ6G64Dims(
    facts: *const op_contract.Facts(Q2Top32RerankQ6G64Arg),
    _: void,
) op_contract.Error!op_contract.Need(Q2Top32RerankQ6G64Arg, Q2Top32RerankQ6G64Dims) {
    const xf = facts.get(.x_bf16) orelse return error.InvalidShape;
    const wqf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales) orelse return error.InvalidShape;
    const bf = facts.get(.biases) orelse return error.InvalidShape;
    const ovf = facts.get(.out_v) orelse return error.InvalidShape;
    const oif = facts.get(.out_i) orelse return error.InvalidShape;
    const tidf = facts.get(.top_ids) orelse return error.InvalidShape;
    const nff = facts.get(.nonfinite_flag) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k_dim = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m_rows > Q2_TOP32_RERANK_Q6_G64_MAX_M or k_dim < 256 or (k_dim % 256) != 0) return error.InvalidShape;
    const vocab = try op_contract.checkedPosDimU32(sf.shape[0]);
    const n_g64 = @divExact(k_dim, 64);
    const q6_words = @divExact(k_dim * 6, 32);
    if (sf.shape[1] != n_g64 or bf.shape[0] != vocab or bf.shape[1] != n_g64) return error.InvalidShape;
    if (wqf.shape[0] != vocab or wqf.shape[1] != q6_words) return error.InvalidShape;

    const num_tgs = try op_contract.checkedPosDimU32(ovf.shape[1]);
    if (num_tgs < 8) return error.InvalidShape;
    if (ovf.shape[0] != m_rows or ovf.shape[2] != 4) return error.InvalidShape;
    if (oif.shape[0] != m_rows or oif.shape[1] != num_tgs or oif.shape[2] != 4) return error.InvalidShape;
    if (tidf.shape[0] < m_rows) return error.InvalidShape;
    if (nff.shape[0] < 1) return error.InvalidShape;

    const x_elems = try op_contract.checkedMulU64(m_rows, k_dim);
    const wq_elems = try op_contract.checkedMulU64(vocab, q6_words);
    const g_elems = try op_contract.checkedMulU64(vocab, n_g64);
    const cand_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m_rows, num_tgs), 4);
    return .{
        .dims = .{ .m_rows = m_rows, .k_dim = k_dim, .vocab = vocab, .num_tgs = num_tgs },
        .elems = .init(.{
            .x_bf16 = x_elems,
            .w_q = wq_elems,
            .scales = g_elems,
            .biases = g_elems,
            .out_v = cand_elems,
            .out_i = cand_elems,
            .top_ids = m_rows,
            .nonfinite_flag = 1,
        }),
    };
}

pub const Q2_TOP32_RERANK_Q6_G64_CONTRACT: op_contract.OpContract(Q2Top32RerankQ6G64Arg, MetalRoute, void, Q2Top32RerankQ6G64Dims) = .{
    .args = .init(.{
        .x_bf16 = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .w_q = roArg(MetalRoute, Rank.exact(2), DT_U32, .exact),
        .scales = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .biases = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .out_v = roArg(MetalRoute, Rank.exact(3), DT_F32, .exact),
        .out_i = roArg(MetalRoute, Rank.exact(3), DT_I32, .exact),
        .top_ids = woArg(MetalRoute, Rank.exact(1), DT_I32, .at_least),
        .nonfinite_flag = rwArg(MetalRoute, Rank.exact(1), DT_U32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_q2_top32_rerank_q6_g64_metal_fn} }),
    .index = indexI64(MetalRoute),
    .dims = validateQ2Top32RerankQ6G64Dims,
};

// ── 24. Shared scalars/dims for Device-Position oQ4e MTP Q/K Prep ────────────

pub const MtpOq4ePrepQkScalars = struct { rope_pos: u32, kv_write_pos: u32, eps: f32 };
pub const MtpOq4ePrepQkDims = struct { rows: u32, kv_max_seq: u32 };

// ── 25. Vectorized BF16 -> FP16 Cast (1 graph) ───────────────────────────────

pub const CastBf16ToF16Arg = enum(u8) { x_bf16, x_f16 };
pub const CastBf16ToF16Dims = struct { count: u32 };

fn validateCastBf16ToF16Dims(
    facts: *const op_contract.Facts(CastBf16ToF16Arg),
    _: void,
) op_contract.Error!op_contract.Need(CastBf16ToF16Arg, CastBf16ToF16Dims) {
    const sf = facts.get(.x_bf16) orelse return error.InvalidShape;
    const df = facts.get(.x_f16) orelse return error.InvalidShape;
    if (sf.ndim != df.ndim) return error.InvalidShape;
    var count: u64 = 1;
    for (0..sf.ndim) |i| {
        if (sf.shape[i] != df.shape[i]) return error.InvalidShape;
        count = try op_contract.checkedMulU64(count, try op_contract.checkedPosDimU32(sf.shape[i]));
    }
    if (count > std.math.maxInt(u32)) return error.InvalidShape;
    return .{
        .dims = .{ .count = @intCast(count) },
        .elems = .init(.{
            .x_bf16 = count,
            .x_f16 = count,
        }),
    };
}

pub const CAST_BF16_TO_F16_CONTRACT: op_contract.OpContract(CastBf16ToF16Arg, MetalRoute, void, CastBf16ToF16Dims) = .{
    .args = .init(.{
        .x_bf16 = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .exact),
        .x_f16 = woArg(MetalRoute, Rank.range(1, 4), DT_F16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_cast_bf16_to_f16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateCastBf16ToF16Dims,
};

// ── 26. Device-Position oQ4e MTP Q/K Prep + MRoPE + KV Append (1 graph) ──────

pub const MtpOq4ePrepQkDynArg = enum(u8) {
    q_proj,
    k_proj,
    v_proj,
    q_scale,
    k_scale,
    inv_freq,
    pos_dev,
    queries,
    kv_k_cache,
    kv_v_cache,
    gate_sig,
};

pub const MTP_OQ4E_PREP_QK_DYN_MAX_ROWS: u32 = 16;

fn validateMtpOq4ePrepQkDynDims(
    facts: *const op_contract.Facts(MtpOq4ePrepQkDynArg),
    s: MtpOq4ePrepQkScalars,
) op_contract.Error!op_contract.Need(MtpOq4ePrepQkDynArg, MtpOq4ePrepQkDims) {
    if (!std.math.isFinite(s.eps) or s.eps <= 0.0) return error.InvalidShape;
    const qf = facts.get(.q_proj) orelse return error.InvalidShape;
    const kf = facts.get(.k_proj) orelse return error.InvalidShape;
    const vf = facts.get(.v_proj) orelse return error.InvalidShape;
    const qsf = facts.get(.q_scale) orelse return error.InvalidShape;
    const ksf = facts.get(.k_scale) orelse return error.InvalidShape;
    const invf = facts.get(.inv_freq) orelse return error.InvalidShape;
    const pdf = facts.get(.pos_dev) orelse return error.InvalidShape;
    const oqf = facts.get(.queries) orelse return error.InvalidShape;
    const kcf = facts.get(.kv_k_cache) orelse return error.InvalidShape;
    const vcf = facts.get(.kv_v_cache) orelse return error.InvalidShape;
    const gf = facts.get(.gate_sig) orelse return error.InvalidShape;

    const rows = try op_contract.checkedPosDimU32(qf.shape[0]);
    if (rows > MTP_OQ4E_PREP_QK_DYN_MAX_ROWS or qf.shape[1] != 16 * 2 * 256) return error.InvalidShape;
    if (kf.shape[0] != rows or kf.shape[1] != 2 * 256) return error.InvalidShape;
    if (vf.shape[0] != rows or vf.shape[1] != 2 * 256) return error.InvalidShape;
    if (qsf.shape[0] != 256 or ksf.shape[0] != 256 or invf.shape[0] != 32) return error.InvalidShape;
    if (pdf.shape[0] < 1) return error.InvalidShape;
    if (oqf.shape[0] != 1 or oqf.shape[1] != 16 or oqf.shape[2] != rows or oqf.shape[3] != 256) return error.InvalidShape;
    const kv_max_seq = try op_contract.checkedPosDimU32(kcf.shape[2]);
    if (kcf.shape[0] != 1 or kcf.shape[1] != 2 or kcf.shape[3] != 256) return error.InvalidShape;
    if (vcf.shape[0] != 1 or vcf.shape[1] != 2 or vcf.shape[2] != kv_max_seq or vcf.shape[3] != 256) return error.InvalidShape;
    const write_end = std.math.add(u32, s.kv_write_pos, rows) catch return error.InvalidShape;
    if (write_end > kv_max_seq) return error.InvalidShape;
    _ = std.math.add(u32, s.rope_pos, rows) catch return error.InvalidShape;
    if (gf.shape[0] != rows or gf.shape[1] != 16 * 256) return error.InvalidShape;

    const kv_elems = try op_contract.checkedMulU64(2 * 256, kv_max_seq);
    return .{
        .dims = .{ .rows = rows, .kv_max_seq = kv_max_seq },
        .elems = .init(.{
            .q_proj = @as(u64, rows) * 16 * 2 * 256,
            .k_proj = @as(u64, rows) * 2 * 256,
            .v_proj = @as(u64, rows) * 2 * 256,
            .q_scale = 256,
            .k_scale = 256,
            .inv_freq = 32,
            .pos_dev = 1,
            .queries = @as(u64, rows) * 16 * 256,
            .kv_k_cache = kv_elems,
            .kv_v_cache = kv_elems,
            .gate_sig = @as(u64, rows) * 16 * 256,
        }),
    };
}

pub const MTP_OQ4E_PREP_QK_DYN_CONTRACT: op_contract.OpContract(MtpOq4ePrepQkDynArg, MetalRoute, MtpOq4ePrepQkScalars, MtpOq4ePrepQkDims) = .{
    .args = .init(.{
        .q_proj = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .k_proj = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .v_proj = roArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
        .q_scale = roArg(MetalRoute, Rank.exact(1), DT_F32, .exact),
        .k_scale = roArg(MetalRoute, Rank.exact(1), DT_F32, .exact),
        .inv_freq = roArg(MetalRoute, Rank.exact(1), DT_F32, .exact),
        .pos_dev = roArg(MetalRoute, Rank.exact(1), DT_I32, .at_least),
        .queries = woArg(MetalRoute, Rank.exact(4), DT_BF16, .exact),
        .kv_k_cache = woArg(MetalRoute, Rank.exact(4), DT_BF16, .exact),
        .kv_v_cache = woArg(MetalRoute, Rank.exact(4), DT_BF16, .exact),
        .gate_sig = woArg(MetalRoute, Rank.exact(2), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_mtp_oq4e_prep_qk_dyn_bf16_metal_fn} }),
    .index = indexI64(MetalRoute),
    .dims = validateMtpOq4ePrepQkDynDims,
};

// ── 27. Greedy Speculative Verdict + Lazy MTP Metadata (1 graph) ─────────────

pub const MtpLazyVerdictArg = enum(u8) {
    verify_argmax,
    draft_ids_in,
    verify_nonfinite,
    eos_ids,
    out_next_draft_ids,
    out_ctrl,
    out_ancb,
    out_gids,
    out_vflags,
};

pub const MtpLazyVerdictScalars = struct {
    active_len: u32,
    d_next: u32,
    p0: u32,
    pos_base: u32,
    n_htail: u32,
    n_extra_max: u32,
    n_eos: u32,
    vocab_size: u32,
};

fn validateMtpLazyVerdictDims(
    _: *const op_contract.Facts(MtpLazyVerdictArg),
    s: MtpLazyVerdictScalars,
) op_contract.Error!op_contract.Need(MtpLazyVerdictArg, void) {
    if (s.active_len < 2 or s.active_len > 8) return error.InvalidShape;
    if (s.d_next < 1 or s.d_next > 7) return error.InvalidShape;
    if (s.n_htail >= 4) return error.InvalidShape;
    if (s.n_htail + s.active_len + s.d_next > 16) return error.InvalidShape;
    const expected_extra: u32 = (s.n_htail + s.active_len + s.d_next) / 4;
    if (s.n_extra_max != expected_extra or s.n_extra_max > 4) return error.InvalidShape;
    if (s.n_eos > 64 or s.vocab_size == 0) return error.InvalidShape;
    const end_pos = std.math.add(u32, s.pos_base, s.p0) catch return error.InvalidShape;
    _ = std.math.add(u32, end_pos, s.active_len + s.d_next) catch return error.InvalidShape;

    return .{
        .dims = {},
        .elems = .init(.{
            .verify_argmax = s.active_len,
            .draft_ids_in = s.active_len,
            .verify_nonfinite = 1,
            .eos_ids = @max(s.n_eos, 1),
            .out_next_draft_ids = @as(u64, 1) + @as(u64, s.d_next),
            .out_ctrl = 136,
            .out_ancb = s.d_next,
            .out_gids = @as(u64, s.d_next) * 64,
            .out_vflags = @as(u64, s.d_next) * 64,
        }),
    };
}

pub const MTP_LAZY_VERDICT_CONTRACT: op_contract.OpContract(MtpLazyVerdictArg, MetalRoute, MtpLazyVerdictScalars, void) = .{
    .args = .init(.{
        .verify_argmax = roArg(MetalRoute, Rank.exact(1), DT_I32, .at_least),
        .draft_ids_in = roArg(MetalRoute, Rank.exact(1), DT_I32, .at_least),
        .verify_nonfinite = roArg(MetalRoute, Rank.exact(1), DT_U32, .at_least),
        .eos_ids = roArg(MetalRoute, Rank.exact(1), DT_U32, .at_least),
        .out_next_draft_ids = woArg(MetalRoute, Rank.exact(1), DT_I32, .at_least),
        .out_ctrl = woArg(MetalRoute, Rank.exact(1), DT_I32, .at_least),
        .out_ancb = woArg(MetalRoute, Rank.exact(1), DT_U32, .at_least),
        .out_gids = woArg(MetalRoute, Rank.exact(1), DT_I32, .at_least),
        .out_vflags = woArg(MetalRoute, Rank.exact(1), DT_I32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_mtp_lazy_verdict_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateMtpLazyVerdictDims,
};

// ── 28. Fused QSA Indexer Q RMSNorm + Device-Position NeoX RoPE (1 graph) ────

pub const QsaQNormRopeDevArg = enum(u8) { q_in, norm_w, pos_dev, q_out };
pub const QsaQNormRopeDevScalars = struct {
    n_heads: u32,
    pos_delta: u32,
    rope_dims: u32,
    eps: f32,
    rope_theta: f32,
};

fn validateQsaQNormRopeDevDims(
    _: *const op_contract.Facts(QsaQNormRopeDevArg),
    s: QsaQNormRopeDevScalars,
) op_contract.Error!op_contract.Need(QsaQNormRopeDevArg, void) {
    if (s.n_heads == 0 or s.n_heads > 16) return error.InvalidShape;
    if (s.rope_dims != 64) return error.InvalidShape;
    if (!std.math.isFinite(s.eps) or s.eps < 0.0) return error.InvalidShape;
    if (!std.math.isFinite(s.rope_theta) or s.rope_theta <= 0.0) return error.InvalidShape;
    const q_elems = try op_contract.checkedMulU64(s.n_heads, 128);
    return .{
        .dims = {},
        .elems = .init(.{
            .q_in = q_elems,
            .norm_w = 128,
            .pos_dev = 1,
            .q_out = q_elems,
        }),
    };
}

pub const QSA_Q_NORM_ROPE_DEV_CONTRACT: op_contract.OpContract(QsaQNormRopeDevArg, MetalRoute, QsaQNormRopeDevScalars, void) = .{
    .args = .init(.{
        .q_in = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .norm_w = roArg(MetalRoute, Rank.exact(1), DT_BF16, .exact),
        .pos_dev = roArg(MetalRoute, Rank.exact(1), DT_I32, .at_least),
        .q_out = woArg(MetalRoute, Rank.range(1, 4), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_qsa_q_norm_rope_dev_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateQsaQNormRopeDevDims,
};

// ── 29. Device-Driven Speculative KV Path Gather Append (`qwen4_kv_path_gather_append_dyn_bf16`) ──

pub const KvPathGatherAppendDynArg = enum(u8) { cand_k, cand_v, cand_kraw, path, n_path, kv_k_dst, kv_v_dst, kraw_dst };
pub const KvPathGatherAppendDynScalars = KvPathGatherAppendScalars;
pub const KvPathGatherAppendDynDims = KvPathGatherAppendDims;

fn validateKvPathGatherAppendDynDims(
    _: *const op_contract.Facts(KvPathGatherAppendDynArg),
    s: KvPathGatherAppendDynScalars,
) op_contract.Error!op_contract.Need(KvPathGatherAppendDynArg, KvPathGatherAppendDynDims) {
    if (s.k_commit == 0 or s.k_commit > s.active_len or s.hkv == 0 or s.hd == 0 or s.qsa_hd == 0 or s.active_len == 0 or s.ctx_win == 0) {
        return error.InvalidShape;
    }
    if (@as(u64, s.base_pos) + @as(u64, s.k_commit) > @as(u64, s.ctx_win)) return error.InvalidShape;
    const kv_elems = std.math.mul(u32, s.hkv, s.hd) catch return error.InvalidShape;
    const total_elems = std.math.add(u32, kv_elems, s.qsa_hd) catch return error.InvalidShape;
    const cand_kv_elems = try op_contract.checkedMulU64(kv_elems, s.active_len);
    const dst_kv_elems = try op_contract.checkedMulU64(kv_elems, s.ctx_win);
    return .{
        .dims = .{ .total_elems = total_elems },
        .elems = .init(.{
            .cand_k = cand_kv_elems,
            .cand_v = cand_kv_elems,
            .cand_kraw = try op_contract.checkedMulU64(s.active_len, s.qsa_hd),
            .path = s.k_commit,
            .n_path = 1,
            .kv_k_dst = dst_kv_elems,
            .kv_v_dst = dst_kv_elems,
            .kraw_dst = try op_contract.checkedMulU64(s.k_commit, s.qsa_hd),
        }),
    };
}

pub const KV_PATH_GATHER_APPEND_DYN_CONTRACT: op_contract.OpContract(KvPathGatherAppendDynArg, MetalRoute, KvPathGatherAppendDynScalars, KvPathGatherAppendDynDims) = .{
    .args = .init(.{
        .cand_k = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .cand_v = roArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .cand_kraw = roArg(MetalRoute, Rank.range(1, 3), DT_BF16, .at_least),
        .path = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .n_path = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .kv_k_dst = rwArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .kv_v_dst = rwArg(MetalRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .kraw_dst = woArg(MetalRoute, Rank.range(1, 3), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_kv_path_gather_append_dyn_bf16_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateKvPathGatherAppendDynDims,
};

// ── 30. Greedy Speculative-Tree Verifier (`qwen4_spec_verify_greedy`) ──

pub const SpecVerifyGreedyArg = enum(u8) {
    verify_in_i32,
    verify_argmax,
    verify_nonfinite,
    out_path,
    out_n_path,
    out_conv_rows,
    out_ple_rows,
    out_df2_pos,
    out_df2_draft_ids,
    out_df2_q_pos,
    out_df2_attn_meta,
    out_meta,
};

pub const SpecVerifyGreedyScalars = struct {
    active_len: u32,
    vocab_size: u32,
    n_eos: u32,
    rem_budget: u32,
    max_tokens_rem: u32,
    ple_state_len: u32,
    df2_ring_cap: u32,
    df2_sliding_window: u32,
    df2_q_len: u32,
    df2_attn_want: u32,
};

pub const SPEC_VERIFY_GREEDY_MAX_LEN: u32 = 8;

fn validateSpecVerifyGreedyDims(
    _: *const op_contract.Facts(SpecVerifyGreedyArg),
    s: SpecVerifyGreedyScalars,
) op_contract.Error!op_contract.Need(SpecVerifyGreedyArg, void) {
    if (s.active_len == 0 or s.active_len > SPEC_VERIFY_GREEDY_MAX_LEN or s.vocab_size == 0 or s.n_eos > 64 or s.rem_budget == 0) {
        return error.InvalidShape;
    }
    if (s.df2_ring_cap == 0 or s.df2_sliding_window == 0 or s.df2_ring_cap < s.df2_sliding_window or s.df2_q_len < 2 or s.df2_attn_want == 0) {
        return error.InvalidShape;
    }
    return .{
        .dims = {},
        .elems = .init(.{
            .verify_in_i32 = 80,
            .verify_argmax = s.active_len,
            .verify_nonfinite = 1,
            .out_path = s.active_len,
            .out_n_path = 1,
            .out_conv_rows = 3,
            .out_ple_rows = @max(s.ple_state_len, 1),
            .out_df2_pos = 2,
            .out_df2_draft_ids = s.df2_q_len,
            .out_df2_q_pos = 1,
            .out_df2_attn_meta = 5,
            .out_meta = 16,
        }),
    };
}

pub const SPEC_VERIFY_GREEDY_CONTRACT: op_contract.OpContract(SpecVerifyGreedyArg, MetalRoute, SpecVerifyGreedyScalars, void) = .{
    .args = .init(.{
        .verify_in_i32 = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .verify_argmax = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .verify_nonfinite = roArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
        .out_path = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_n_path = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_conv_rows = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_ple_rows = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_df2_pos = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_df2_draft_ids = rwArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_df2_q_pos = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_df2_attn_meta = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_meta = woArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_spec_verify_greedy_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateSpecVerifyGreedyDims,
};

// ── 31. Single-Owner Group Form-Limit Declarations (`design.md` §5.8) ────────

pub const FormId = enum(u8) {
    q2_top32_rerank_q6_g64,
    mtp_oq4e_prep_qk_dyn,
    dflash2_dyn_conv_rmsnorm_ragged,
    dense_sdpa_tree_d256,
    q4_g64_moe_decode,
    spec_verify_greedy,
    gdn_stock,
    ple_gather,
};

pub const FormRegime = enum(u8) {
    any,
    decode_batch,
    tree_verify,
    decode_or_verify,
};

pub const FormWeightFormat = enum(u8) {
    any,
    bf16,
    affine_q4_g64,
    affine_q6_g64,
    ple_table,
};

pub const FormLimit = struct {
    form: FormId,
    regime: FormRegime,
    min_rows: u32,
    max_rows: ?u32,
    weight_format: FormWeightFormat,
};

/// Single-owner declaration of every row/batch-capped `qwen4_model` kernel group form.
/// `step_forms.zig` reads these declarations at `comptime` instead of keeping loose literals.
pub const FORM_LIMITS = [_]FormLimit{
    .{
        .form = .q2_top32_rerank_q6_g64,
        .regime = .decode_or_verify,
        .min_rows = 1,
        .max_rows = Q2_TOP32_RERANK_Q6_G64_MAX_M,
        .weight_format = .affine_q6_g64,
    },
    .{
        .form = .mtp_oq4e_prep_qk_dyn,
        .regime = .decode_or_verify,
        .min_rows = 1,
        .max_rows = MTP_OQ4E_PREP_QK_DYN_MAX_ROWS,
        .weight_format = .bf16,
    },
    .{
        .form = .dflash2_dyn_conv_rmsnorm_ragged,
        .regime = .decode_batch,
        .min_rows = 1,
        .max_rows = DFLASH2_DYN_CONV_RAGGED_MAX_B,
        .weight_format = .bf16,
    },
    .{
        .form = .dense_sdpa_tree_d256,
        .regime = .tree_verify,
        .min_rows = 1,
        .max_rows = DENSE_SDPA_TREE_D256_MAX_ROWS,
        .weight_format = .bf16,
    },
    .{
        .form = .q4_g64_moe_decode,
        .regime = .decode_batch,
        .min_rows = 1,
        .max_rows = Q4_G64_MOE_DECODE_MAX_M,
        .weight_format = .affine_q4_g64,
    },
    .{
        .form = .spec_verify_greedy,
        .regime = .tree_verify,
        .min_rows = 1,
        .max_rows = SPEC_VERIFY_GREEDY_MAX_LEN,
        .weight_format = .any,
    },
    .{
        .form = .gdn_stock,
        .regime = .any,
        .min_rows = 1,
        .max_rows = null,
        .weight_format = .bf16,
    },
    .{
        .form = .ple_gather,
        .regime = .any,
        .min_rows = 1,
        .max_rows = null,
        .weight_format = .ple_table,
    },
};

pub fn formLimit(comptime id: FormId) FormLimit {
    inline for (FORM_LIMITS) |entry| {
        if (entry.form == id) return entry;
    }
    @compileError("missing FormLimit entry in qwen4_model.contracts.FORM_LIMITS");
}

// ── Host Contract Self-Tests (0 GPU calls, positive + negative) ──────────────

fn fakeFacts(comptime dims: []const i32, dt: DType, buf_id: usize) op_contract.ArgFacts {
    var shape: [op_contract.MAX_DIMS]i32 = @splat(0);
    var strides: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = dims.len;
    while (i > 0) {
        i -= 1;
        shape[i] = dims[i];
        strides[i] = stride;
        stride *= dims[i];
    }
    return .{
        .dtype = dt,
        .ndim = @intCast(dims.len),
        .shape = shape,
        .strides = strides,
        .buffer_id = buf_id,
        .byte_offset = 0,
    };
}

test "qwen4_model contracts: valid facts mint exact kernel tickets and refuse wrong kernels, dtypes, and aliasing" {
    const wrong_kid = op_contract.pipelineKernelId("qs_fus__wrong_kernel_name");

    // 1. PleGatherHost (including > 2^32 u64 index rule via .i64, dim/ngram_sz/table extents, and n_heads <= 32)
    {
        const facts: op_contract.Facts(PleGatherHostArg) = .init(.{
            .table = fakeFacts(&.{ 16, 512 }, .uint64, 1),
            .toks = fakeFacts(&.{ 4, 3 }, .uint32, 2),
            .params_i64 = fakeFacts(&.{80}, .int64, 3),
            .out = fakeFacts(&.{ 4, 8, 128 }, .bfloat16, 4),
        });
        const sc: PleGatherHostScalars = .{ .total_tokens = 4, .n_heads = 8, .ngram_sz = 3, .dim = 128, .table_u64_elems = 4096 };
        const v = try op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .hint4xl_g16_m8, &facts, sc);
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_ple_gather_host_hint4xl_metal_fn));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_ple_gather_host_bf16_metal_fn)));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), wrong_kid));

        // Negative: wrong dtype
        var bad_dt = facts;
        bad_dt.set(.out, fakeFacts(&.{ 4, 8, 128 }, .float32, 4));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .hint4xl_g16_m8, &bad_dt, sc));

        // Red-first (#102 item 2): undersized out (< total_tokens * n_heads * dim) MUST fail closed
        var small_out = facts;
        small_out.set(.out, fakeFacts(&.{ 4, 8, 64 }, .bfloat16, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .hint4xl_g16_m8, &small_out, sc));

        // Red-first (#102 item 2): undersized toks (< total_tokens * ngram_sz) MUST fail closed
        var small_toks = facts;
        small_toks.set(.toks, fakeFacts(&.{ 4, 2 }, .uint32, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .hint4xl_g16_m8, &small_toks, sc));

        // Red-first (#109): undersized table (< table_u64_elems) or table_u64_elems == 0 MUST fail closed
        var small_tbl = facts;
        small_tbl.set(.table, fakeFacts(&.{ 4, 512 }, .uint64, 1)); // 2048 < 4096
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .hint4xl_g16_m8, &small_tbl, sc));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .hint4xl_g16_m8, &facts, .{ .total_tokens = 4, .n_heads = 8, .ngram_sz = 3, .dim = 128, .table_u64_elems = 0 }));

        // Red-first (#102 item 2): n_heads > 32 reads past params_i64[48+h] -> MUST fail closed
        var big_out = facts;
        big_out.set(.out, fakeFacts(&.{ 4, 33, 128 }, .bfloat16, 4));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .hint4xl_g16_m8, &big_out, .{ .total_tokens = 4, .n_heads = 33, .ngram_sz = 3, .dim = 128, .table_u64_elems = 4096 }));

        // Red-first (#158): vectorized `uint2` / `vec<bfloat,4>` fast paths require 8 B aligned `table` and `out`
        var bad_tbl_align = facts;
        var tbl_off = fakeFacts(&.{ 16, 512 }, .uint64, 1);
        tbl_off.byte_offset = 4;
        bad_tbl_align.set(.table, tbl_off);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .q4_g32, &bad_tbl_align, sc));
        var bad_out_align = facts;
        var out_off = fakeFacts(&.{ 4, 8, 128 }, .bfloat16, 4);
        out_off.byte_offset = 2;
        bad_out_align.set(.out, out_off);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .q4_g32, &bad_out_align, sc));
    }

    // 1b. PleGatherDevice (red-first #102/#109: prev_hist, out, table, n_heads <= 32, w_len divisibility)
    {
        const facts: op_contract.Facts(PleGatherDeviceArg) = .init(.{
            .table = fakeFacts(&.{ 16, 512 }, .uint64, 1),
            .ids_2d = fakeFacts(&.{ 3, 5 }, .int32, 2),
            .prev_hist = fakeFacts(&.{ 3, 2 }, .uint32, 3),
            .params_i64 = fakeFacts(&.{81}, .int64, 4),
            .out = fakeFacts(&.{ 15, 8, 128 }, .bfloat16, 5),
        });
        const sc: PleGatherDeviceScalars = .{ .total_tokens = 15, .n_heads = 8, .ngram_sz = 3, .dim = 128, .w_len = 5, .table_u64_elems = 4096 };
        const v = try op_contract.validate(&PLE_GATHER_DEVICE_CONTRACT, .bf16, &facts, sc);
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_ple_gather_dev_bf16_metal_fn));

        var small_prev = facts;
        small_prev.set(.prev_hist, fakeFacts(&.{ 1, 2 }, .uint32, 3));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_DEVICE_CONTRACT, .bf16, &small_prev, sc));

        var small_out = facts;
        small_out.set(.out, fakeFacts(&.{ 15, 8, 1 }, .bfloat16, 5));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_DEVICE_CONTRACT, .bf16, &small_out, sc));

        var small_tbl = facts;
        small_tbl.set(.table, fakeFacts(&.{ 1, 512 }, .uint64, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_DEVICE_CONTRACT, .bf16, &small_tbl, sc));

        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_DEVICE_CONTRACT, .bf16, &facts, .{ .total_tokens = 15, .n_heads = 33, .ngram_sz = 3, .dim = 128, .w_len = 5, .table_u64_elems = 4096 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_DEVICE_CONTRACT, .bf16, &facts, .{ .total_tokens = 15, .n_heads = 8, .ngram_sz = 3, .dim = 128, .w_len = 4, .table_u64_elems = 4096 }));

        // Red-first (#158): vectorized `uint2` / `vec<bfloat,4>` fast paths require 8 B aligned `table` and `out`
        var bad_tbl_align = facts;
        var tbl_off = fakeFacts(&.{ 16, 512 }, .uint64, 1);
        tbl_off.byte_offset = 4;
        bad_tbl_align.set(.table, tbl_off);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_DEVICE_CONTRACT, .q4_g32, &bad_tbl_align, sc));
        var bad_out_align = facts;
        var out_off = fakeFacts(&.{ 15, 8, 128 }, .bfloat16, 5);
        out_off.byte_offset = 2;
        bad_out_align.set(.out, out_off);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATHER_DEVICE_CONTRACT, .q4_g32, &bad_out_align, sc));
    }

    // 2. MoeRouterTopkMlx: refuses wrong kernel, wrong dtype, bad topk, and output aliasing input
    {
        const facts: op_contract.Facts(MoeRouterTopkMlxArg) = .init(.{
            .logits = fakeFacts(&.{ 4, 256 }, .bfloat16, 10),
            .inds = fakeFacts(&.{32}, .uint32, 11),
            .scores = fakeFacts(&.{32}, .bfloat16, 12),
        });
        const v = try op_contract.validate(&MOE_ROUTER_TOPK_MLX_CONTRACT, .metal, &facts, .{ .topk = 8 });
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_moe_router_topk_mlx_bf16_metal_fn));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), wrong_kid));

        // Negative: output aliases input buffer
        var aliased = facts;
        aliased.set(.scores, fakeFacts(&.{32}, .bfloat16, 10));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_ROUTER_TOPK_MLX_CONTRACT, .metal, &aliased, .{ .topk = 8 }));

        // Negative: topk > 16
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_ROUTER_TOPK_MLX_CONTRACT, .metal, &facts, .{ .topk = 17 }));
    }

    // 3. ArgmaxFiniteF32Stage1: optional suppress_mask accepted as null or uint8, refused as float32
    {
        const facts_nomask: op_contract.Facts(ArgmaxStage1Arg) = .init(.{
            .logits = fakeFacts(&.{ 2, 1024 }, .float32, 20),
            .mask = null,
            .part_val = fakeFacts(&.{ 2, 64 }, .float32, 21),
            .part_idx = fakeFacts(&.{ 2, 64 }, .int32, 22),
            .nonfinite_flag = fakeFacts(&.{1}, .uint32, 23),
        });
        const v = try op_contract.validate(&ARGMAX_FINITE_F32_STAGE1_CONTRACT, .metal, &facts_nomask, {});
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_argmax_finite_f32_stage1_metal_fn));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), wrong_kid));

        var bad_mask = facts_nomask;
        bad_mask.set(.mask, fakeFacts(&.{1024}, .float32, 24));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&ARGMAX_FINITE_F32_STAGE1_CONTRACT, .metal, &bad_mask, {}));
    }

    // 4. QkviSplit: 16-byte alignment enforced
    {
        const facts: op_contract.Facts(QkviSplitArg) = .init(.{
            .qkvi = fakeFacts(&.{ 1, 9856 }, .bfloat16, 30),
            .q_raw = fakeFacts(&.{ 1, 16, 256 }, .bfloat16, 31),
            .q_gate = fakeFacts(&.{ 1, 16, 256 }, .bfloat16, 32),
            .k_raw = fakeFacts(&.{ 1, 2, 256 }, .bfloat16, 33),
            .v_raw = fakeFacts(&.{ 1, 2, 256 }, .bfloat16, 34),
            .qsa_qk_raw = fakeFacts(&.{ 1, 640 }, .bfloat16, 35),
            .qsa_k_raw = fakeFacts(&.{ 1, 128 }, .bfloat16, 36),
        });
        const v = try op_contract.validate(&QKVI_SPLIT_CONTRACT, .metal, &facts, .{ .m_rows = 1 });
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_qkvi_split_bf16_metal_fn));

        var unaligned = facts;
        var f = fakeFacts(&.{ 1, 9856 }, .bfloat16, 30);
        f.byte_offset = 2;
        unaligned.set(.qkvi, f);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QKVI_SPLIT_CONTRACT, .metal, &unaligned, .{ .m_rows = 1 }));
    }

    // 5. Hint8MoeDecodeS1: exact shape + alignment + non-aliasing
    {
        const facts: op_contract.Facts(Hint8MoeS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ 2, 256 }, .bfloat16, 40),
            .w_q = fakeFacts(&.{ 4, 512, 256 }, .int8, 41),
            .w_s = fakeFacts(&.{ 4, 1, 512 }, .float32, 42),
            .inds = fakeFacts(&.{16}, .uint32, 43),
            .y_out = fakeFacts(&.{ 16, 512 }, .bfloat16, 44),
        });
        const v = try op_contract.validate(&HINT8_MOE_DECODE_S1_CONTRACT, .metal, &facts, {});
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_hint8_moe_decode_s1_metal_fn));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), wrong_kid));
    }

    // 6. GdnDecayBeta: joined a_in == b_in (both RO) is accepted, wrong route kernel rejected
    {
        const facts: op_contract.Facts(GdnDecayBetaArg) = .init(.{
            .a_in = fakeFacts(&.{ 4, 64 }, .bfloat16, 50),
            .b_in = fakeFacts(&.{ 4, 64 }, .bfloat16, 50),
            .a_log = fakeFacts(&.{32}, .float32, 51),
            .dt_bias = fakeFacts(&.{32}, .bfloat16, 52),
            .g_out = fakeFacts(&.{ 4, 32 }, .float32, 53),
            .beta_out = fakeFacts(&.{ 4, 32 }, .float32, 54),
        });
        const v = try op_contract.validate(&GDN_DECAY_BETA_CONTRACT, .linear, &facts, .{
            .m_rows = 4,
            .hv = 32,
            .a_stride = 64,
            .b_stride = 64,
            .b_off = 32,
        });
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_gdn_decay_beta_linear_bf16_metal_fn));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_gdn_decay_beta_bf16_metal_fn)));
        const vf32 = try op_contract.validate(&GDN_DECAY_BETA_CONTRACT, .f32_gate, &facts, .{
            .m_rows = 4,
            .hv = 32,
            .a_stride = 64,
            .b_stride = 64,
            .b_off = 32,
        });
        try op_contract.checkBind(vf32.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_gdn_decay_beta_f32_gate_bf16_metal_fn));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(vf32.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_gdn_decay_beta_bf16_metal_fn)));
        // #109 item 3: b_stride == 0 with b_off > 0 MUST fail closed; b_stride == 0 with b_off == 0 accepted
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_DECAY_BETA_CONTRACT, .linear, &facts, .{
            .m_rows = 4,
            .hv = 32,
            .a_stride = 64,
            .b_stride = 0,
            .b_off = 32,
        }));
        _ = try op_contract.validate(&GDN_DECAY_BETA_CONTRACT, .default, &facts, .{
            .m_rows = 4,
            .hv = 32,
            .a_stride = 0,
            .b_stride = 0,
            .b_off = 0,
        });
    }
}

test "qwen4_model contracts: every graph in graphs.GRAPHS is declared by a contract kernel allowlist" {
    const graphs = @import("graphs.zig");
    const declared = comptime blk: {
        @setEvalBranchQuota(100_000);
        var ids: [64]u64 = undefined;
        var n: usize = 0;
        const addContract = struct {
            fn f(dst: *[64]u64, count: *usize, contract_val: anytype) void {
                for (contract_val.kernels.values) |names| {
                    for (names) |name| {
                        dst[count.*] = op_contract.pipelineKernelId(name);
                        count.* += 1;
                    }
                }
            }
        }.f;
        addContract(&ids, &n, PLE_GATHER_HOST_CONTRACT);
        addContract(&ids, &n, PLE_GATHER_DEVICE_CONTRACT);
        addContract(&ids, &n, DFLASH2_DYN_CONV_CONTRACT);
        addContract(&ids, &n, DFLASH2_DYN_CONV_RMSNORM_CONTRACT);
        addContract(&ids, &n, DFLASH2_DYN_CONV_RMSNORM_RAGGED_CONTRACT);
        addContract(&ids, &n, DFLASH2_TARGET_TAP_CONTRACT);
        addContract(&ids, &n, MOE_ROUTE_SORT_BF16_CONTRACT);
        addContract(&ids, &n, MOE_ROUTE_SORT_F32_CONTRACT);
        addContract(&ids, &n, MOE_ROUTER_TOPK_MLX_CONTRACT);
        addContract(&ids, &n, GDN_CONV_QK_NORM_CONTRACT);
        addContract(&ids, &n, GDN_DECAY_BETA_CONTRACT);
        addContract(&ids, &n, GDN_STOCK_BF16_CONTRACT);
        addContract(&ids, &n, GDN_STOCK_F32_CONTRACT);
        addContract(&ids, &n, PLE_GATE_SIG_CONTRACT);
        addContract(&ids, &n, QKVI_SPLIT_CONTRACT);
        addContract(&ids, &n, HINT4L_UNPACK_G16_U64_CONTRACT);
        addContract(&ids, &n, GPU_PREFAULT_PAGES_CONTRACT);
        addContract(&ids, &n, GPU_WRITE_TOUCH_PAGES_CONTRACT);
        addContract(&ids, &n, ROPE_INV_FREQ_F32_CONTRACT);
        addContract(&ids, &n, QUANT_BF16_TO_Q4_G64_CONTRACT);
        addContract(&ids, &n, Q4_G64_MOE_DECODE_S1_CONTRACT);
        addContract(&ids, &n, Q4_G64_MOE_DECODE_S2_CONTRACT);
        addContract(&ids, &n, ARGMAX_FINITE_F32_STAGE1_CONTRACT);
        addContract(&ids, &n, ARGMAX_FINITE_F32_STAGE2_CONTRACT);
        addContract(&ids, &n, TOPK_FINITE_F32_STAGE1_CONTRACT);
        addContract(&ids, &n, TOPK_FINITE_F32_STAGE2_CONTRACT);
        addContract(&ids, &n, ARGMAX_FINITE_BF16_STAGE1_CONTRACT);
        addContract(&ids, &n, TOPK_FINITE_BF16_STAGE1_CONTRACT);
        addContract(&ids, &n, HINT8_MOE_DECODE_S1_CONTRACT);
        addContract(&ids, &n, HINT8_MOE_DECODE_S2_CONTRACT);
        addContract(&ids, &n, PLE_TREE_CONV_ADD_CONTRACT);
        addContract(&ids, &n, ROW_GATHER_BF16_CONTRACT);
        addContract(&ids, &n, ROW_GATHER_F32_CONTRACT);
        addContract(&ids, &n, KV_PATH_GATHER_APPEND_CONTRACT);
        addContract(&ids, &n, QSA_POOL_K_PREP_CONTRACT);
        addContract(&ids, &n, DENSE_SDPA_TREE_D256_CONTRACT);
        addContract(&ids, &n, Q6_G64_TO_Q2_G64_CONTRACT);
        addContract(&ids, &n, Q2_TOP32_RERANK_Q6_G64_CONTRACT);
        addContract(&ids, &n, MTP_OQ4E_PREP_QK_DYN_CONTRACT);
        addContract(&ids, &n, CAST_BF16_TO_F16_CONTRACT);
        addContract(&ids, &n, MTP_LAZY_VERDICT_CONTRACT);
        addContract(&ids, &n, QSA_Q_NORM_ROPE_DEV_CONTRACT);
        addContract(&ids, &n, KV_PATH_GATHER_APPEND_DYN_CONTRACT);
        addContract(&ids, &n, SPEC_VERIFY_GREEDY_CONTRACT);
        const final_ids = ids;
        break :blk final_ids[0..n].*;
    };

    try std.testing.expectEqual(@as(usize, 60), graphs.GRAPHS.len);
    for (graphs.GRAPHS) |g| {
        const graph_id = g.graph.single.map.id;
        const fn_name = try std.fmt.allocPrintSentinel(std.testing.allocator, "qs_fus__{s}", .{graph_id}, 0);
        defer std.testing.allocator.free(fn_name);
        const want_id = op_contract.pipelineKernelId(fn_name);
        var found = false;
        for (&declared) |id| {
            if (id == want_id) {
                found = true;
                break;
            }
        }
        if (!found) {
            std.debug.print("Missing op_contract kernel entry for graph {s} ({s})\n", .{ graph_id, fn_name });
        }
        try std.testing.expect(found);
    }
}

test "qwen4_model contracts: refusal coverage for all 28 contracts, bounds, alignments, and #102 extent fixes" {
    // 1. DFLASH2_DYN_CONV_CONTRACT: stage=1 requires res; stage > 1 refused
    {
        const facts_s0: op_contract.Facts(DynConvArg) = .init(.{
            .x_in = fakeFacts(&.{ 1, 4, 64 }, .bfloat16, 1),
            .base_w = fakeFacts(&.{ 6, 64 }, .bfloat16, 2),
            .dyn_flat = fakeFacts(&.{ 1, 4, 6, 4 }, .bfloat16, 3),
            .res = null,
            .y_out = fakeFacts(&.{ 1, 4, 64 }, .bfloat16, 4),
        });
        _ = try op_contract.validate(&DFLASH2_DYN_CONV_CONTRACT, .stage0, &facts_s0, .{ .b_dim = 1, .lb_dim = 4, .h_dim = 64, .ks_dim = 3, .gs_dim = 16, .stage = 0 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DFLASH2_DYN_CONV_CONTRACT, .stage1, &facts_s0, .{ .b_dim = 1, .lb_dim = 4, .h_dim = 64, .ks_dim = 3, .gs_dim = 16, .stage = 1 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DFLASH2_DYN_CONV_CONTRACT, .stage1, &facts_s0, .{ .b_dim = 1, .lb_dim = 4, .h_dim = 64, .ks_dim = 3, .gs_dim = 16, .stage = 2 }));
    }

    // 2. DFLASH2_DYN_CONV_RMSNORM_CONTRACT: h_dim > 4096 refused
    {
        const facts_ok: op_contract.Facts(DynConvRmsNormArg) = .init(.{
            .x_in = fakeFacts(&.{ 1, 2, 64 }, .bfloat16, 1),
            .base_w = fakeFacts(&.{ 6, 64 }, .bfloat16, 2),
            .dyn_flat = fakeFacts(&.{ 1, 2, 6, 4 }, .bfloat16, 3),
            .res = fakeFacts(&.{ 1, 2, 64 }, .bfloat16, 4),
            .norm_w = fakeFacts(&.{64}, .bfloat16, 5),
            .res_out = fakeFacts(&.{ 1, 2, 64 }, .bfloat16, 6),
            .norm_out = fakeFacts(&.{ 1, 2, 64 }, .bfloat16, 7),
        });
        _ = try op_contract.validate(&DFLASH2_DYN_CONV_RMSNORM_CONTRACT, .metal, &facts_ok, .{ .b_dim = 1, .lb_dim = 2, .h_dim = 64, .ks_dim = 3, .gs_dim = 16 });
        const facts_big: op_contract.Facts(DynConvRmsNormArg) = .init(.{
            .x_in = fakeFacts(&.{ 1, 1, 4160 }, .bfloat16, 1),
            .base_w = fakeFacts(&.{ 6, 4160 }, .bfloat16, 2),
            .dyn_flat = fakeFacts(&.{ 1, 1, 6, 65 }, .bfloat16, 3),
            .res = fakeFacts(&.{ 1, 1, 4160 }, .bfloat16, 4),
            .norm_w = fakeFacts(&.{4160}, .bfloat16, 5),
            .res_out = fakeFacts(&.{ 1, 1, 4160 }, .bfloat16, 6),
            .norm_out = fakeFacts(&.{ 1, 1, 4160 }, .bfloat16, 7),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DFLASH2_DYN_CONV_RMSNORM_CONTRACT, .metal, &facts_big, .{ .b_dim = 1, .lb_dim = 1, .h_dim = 4160, .ks_dim = 3, .gs_dim = 64 }));

        const facts_rag_ok: op_contract.Facts(DynConvRmsNormRaggedArg) = .init(.{
            .x_in = fakeFacts(&.{ 5, 64 }, .bfloat16, 1),
            .base_w = fakeFacts(&.{ 6, 64 }, .bfloat16, 2),
            .dyn_flat = fakeFacts(&.{ 5, 6, 4 }, .bfloat16, 3),
            .res = fakeFacts(&.{ 5, 64 }, .bfloat16, 4),
            .req_table = fakeFacts(&.{ 2, 4 }, .uint32, 8),
            .norm_w = fakeFacts(&.{64}, .bfloat16, 5),
            .res_out = fakeFacts(&.{ 5, 64 }, .bfloat16, 6),
            .norm_out = fakeFacts(&.{ 5, 64 }, .bfloat16, 7),
        });
        _ = try op_contract.validate(&DFLASH2_DYN_CONV_RMSNORM_RAGGED_CONTRACT, .metal, &facts_rag_ok, .{ .b_dim = 2, .total_rows = 5, .max_rows = 3, .h_dim = 64, .ks_dim = 3, .gs_dim = 16 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DFLASH2_DYN_CONV_RMSNORM_RAGGED_CONTRACT, .metal, &facts_rag_ok, .{ .b_dim = 2, .total_rows = 5, .max_rows = 6, .h_dim = 64, .ks_dim = 3, .gs_dim = 16 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DFLASH2_DYN_CONV_RMSNORM_RAGGED_CONTRACT, .metal, &facts_rag_ok, .{ .b_dim = 257, .total_rows = 5, .max_rows = 3, .h_dim = 64, .ks_dim = 3, .gs_dim = 16 }));
    }

    // 3. DFLASH2_TARGET_TAP_CONTRACT: red-first (#102 item 2) tap_out missing *num_taps + tap_idx >= num_taps
    {
        const facts_ok: op_contract.Facts(TargetTapArg) = .init(.{
            .h_streams = fakeFacts(&.{ 4, 4, 64 }, .bfloat16, 1),
            .tap_out = fakeFacts(&.{ 4, 5, 64 }, .bfloat16, 2),
        });
        _ = try op_contract.validate(&DFLASH2_TARGET_TAP_CONTRACT, .mean, &facts_ok, .{ .m_rows = 4, .hc_count = 4, .h_dim = 64, .num_taps = 5, .tap_idx = 4 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DFLASH2_TARGET_TAP_CONTRACT, .mean, &facts_ok, .{ .m_rows = 4, .hc_count = 4, .h_dim = 64, .num_taps = 5, .tap_idx = 5 }));

        var small_tap = facts_ok;
        small_tap.set(.tap_out, fakeFacts(&.{ 4, 64 }, .bfloat16, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DFLASH2_TARGET_TAP_CONTRACT, .mean, &small_tap, .{ .m_rows = 4, .hc_count = 4, .h_dim = 64, .num_taps = 5, .tap_idx = 4 }));
    }

    // 4. MOE_ROUTE_SORT_{BF16,F32}_CONTRACT: per-route dtype enforcement (#109 item 2) + num_experts > 512 refused
    {
        const facts_bf16: op_contract.Facts(MoeRouteSortArg) = .init(.{
            .r_inds = fakeFacts(&.{16}, .uint32, 1),
            .r_scores = fakeFacts(&.{16}, .bfloat16, 2),
            .expert_offsets = fakeFacts(&.{257}, .uint32, 3),
            .token_indices = fakeFacts(&.{16}, .uint32, 4),
            .sorted_weights = fakeFacts(&.{16}, .float32, 5),
        });
        _ = try op_contract.validate(&MOE_ROUTE_SORT_BF16_CONTRACT, .metal, &facts_bf16, .{ .m_tokens = 2, .topk = 8, .num_experts = 256 });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&MOE_ROUTE_SORT_F32_CONTRACT, .metal, &facts_bf16, .{ .m_tokens = 2, .topk = 8, .num_experts = 256 }));

        var facts_f32 = facts_bf16;
        facts_f32.set(.r_scores, fakeFacts(&.{16}, .float32, 2));
        _ = try op_contract.validate(&MOE_ROUTE_SORT_F32_CONTRACT, .metal, &facts_f32, .{ .m_tokens = 2, .topk = 8, .num_experts = 256 });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&MOE_ROUTE_SORT_BF16_CONTRACT, .metal, &facts_f32, .{ .m_tokens = 2, .topk = 8, .num_experts = 256 }));

        var big_e = facts_bf16;
        big_e.set(.expert_offsets, fakeFacts(&.{514}, .uint32, 3));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MOE_ROUTE_SORT_BF16_CONTRACT, .metal, &big_e, .{ .m_tokens = 2, .topk = 8, .num_experts = 513 }));
    }

    // 5. GDN_CONV_QK_NORM_CONTRACT: dk > 128 and conv_k > 4 refused
    {
        const facts_ok: op_contract.Facts(GdnConvQkNormArg) = .init(.{
            .qkv_in = fakeFacts(&.{ 2, 1024 }, .bfloat16, 1),
            .conv_w = fakeFacts(&.{ 1024, 4 }, .bfloat16, 2),
            .conv_state_io = fakeFacts(&.{ 3, 1024 }, .bfloat16, 3),
            .q_out = fakeFacts(&.{ 2, 2, 128 }, .bfloat16, 4),
            .k_out = fakeFacts(&.{ 2, 2, 128 }, .bfloat16, 5),
            .v_out = fakeFacts(&.{ 2, 4, 128 }, .bfloat16, 6),
        });
        _ = try op_contract.validate(&GDN_CONV_QK_NORM_CONTRACT, .metal, &facts_ok, .{ .m_rows = 2, .hk = 2, .hv = 4, .dk = 128, .conv_k = 4, .qkv_stride = 0 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_CONV_QK_NORM_CONTRACT, .metal, &facts_ok, .{ .m_rows = 2, .hk = 2, .hv = 4, .dk = 129, .conv_k = 4, .qkv_stride = 0 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_CONV_QK_NORM_CONTRACT, .metal, &facts_ok, .{ .m_rows = 2, .hk = 2, .hv = 4, .dk = 128, .conv_k = 5, .qkv_stride = 0 }));
    }

    // 6. GDN_STOCK_{BF16,F32}_CONTRACT: per-route dtype (#109 item 2), vector alignment (#109 item 4), hv % hk != 0
    {
        const facts_bf16: op_contract.Facts(GdnStockArg) = .init(.{
            .q_in = fakeFacts(&.{ 1, 2, 128 }, .bfloat16, 1),
            .k_in = fakeFacts(&.{ 1, 2, 128 }, .bfloat16, 2),
            .v_in = fakeFacts(&.{ 1, 4, 128 }, .bfloat16, 3),
            .g_in = fakeFacts(&.{ 1, 4 }, .float32, 4),
            .beta_in = fakeFacts(&.{ 1, 4 }, .float32, 5),
            .state_io = fakeFacts(&.{ 4, 128, 128 }, .bfloat16, 6),
            .y_out = fakeFacts(&.{ 1, 4, 128 }, .bfloat16, 7),
        });
        _ = try op_contract.validate(&GDN_STOCK_BF16_CONTRACT, .metal, &facts_bf16, .{ .m_rows = 1, .hk = 2, .hv = 4 });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&GDN_STOCK_F32_CONTRACT, .metal, &facts_bf16, .{ .m_rows = 1, .hk = 2, .hv = 4 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_STOCK_BF16_CONTRACT, .metal, &facts_bf16, .{ .m_rows = 1, .hk = 3, .hv = 4 }));

        var bad_q_align = facts_bf16;
        var fq = fakeFacts(&.{ 1, 2, 128 }, .bfloat16, 1);
        fq.byte_offset = 4;
        bad_q_align.set(.q_in, fq);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_STOCK_BF16_CONTRACT, .metal, &bad_q_align, .{ .m_rows = 1, .hk = 2, .hv = 4 }));

        var bad_s_bf16 = facts_bf16;
        var fs_b = fakeFacts(&.{ 4, 128, 128 }, .bfloat16, 6);
        fs_b.byte_offset = 4;
        bad_s_bf16.set(.state_io, fs_b);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_STOCK_BF16_CONTRACT, .metal, &bad_s_bf16, .{ .m_rows = 1, .hk = 2, .hv = 4 }));

        var facts_f32 = facts_bf16;
        facts_f32.set(.state_io, fakeFacts(&.{ 4, 128, 128 }, .float32, 6));
        _ = try op_contract.validate(&GDN_STOCK_F32_CONTRACT, .metal, &facts_f32, .{ .m_rows = 1, .hk = 2, .hv = 4 });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&GDN_STOCK_BF16_CONTRACT, .metal, &facts_f32, .{ .m_rows = 1, .hk = 2, .hv = 4 }));

        var bad_s_f32 = facts_f32;
        var fs_f = fakeFacts(&.{ 4, 128, 128 }, .float32, 6);
        fs_f.byte_offset = 8; // 8-byte aligned is ok for bf16 vec4, MUST fail for f32 float4 (16 B)
        bad_s_f32.set(.state_io, fs_f);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GDN_STOCK_F32_CONTRACT, .metal, &bad_s_f32, .{ .m_rows = 1, .hk = 2, .hv = 4 }));
    }

    // 7. PLE_GATE_SIG_CONTRACT: mismatched output element count refused
    {
        const facts_ok: op_contract.Facts(PleGateSigArg) = .init(.{
            .gate_sum = fakeFacts(&.{ 4, 256 }, .bfloat16, 1),
            .g_sig_out = fakeFacts(&.{ 4, 256 }, .bfloat16, 2),
        });
        _ = try op_contract.validate(&PLE_GATE_SIG_CONTRACT, .metal, &facts_ok, {});
        var bad = facts_ok;
        bad.set(.g_sig_out, fakeFacts(&.{ 4, 128 }, .bfloat16, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_GATE_SIG_CONTRACT, .metal, &bad, {}));
    }

    // 8. HINT4L_UNPACK_G16_U64_CONTRACT: alignment checks (w_pack & 7, m_scales & 7, q_out & 15) and k_dim % 256
    {
        const facts_ok: op_contract.Facts(Hint4lUnpackArg) = .init(.{
            .w_pack = fakeFacts(&.{ 4, 128 }, .uint8, 1),
            .m_scales = fakeFacts(&.{ 4, 1 }, .uint64, 2),
            .q_out = fakeFacts(&.{ 4, 256 }, .int8, 3),
        });
        _ = try op_contract.validate(&HINT4L_UNPACK_G16_U64_CONTRACT, .metal, &facts_ok, .{ .total_rows = 4, .k_dim = 256 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_UNPACK_G16_U64_CONTRACT, .metal, &facts_ok, .{ .total_rows = 4, .k_dim = 128 }));

        var bad_w = facts_ok;
        var fw = fakeFacts(&.{ 4, 128 }, .uint8, 1);
        fw.byte_offset = 4;
        bad_w.set(.w_pack, fw);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_UNPACK_G16_U64_CONTRACT, .metal, &bad_w, .{ .total_rows = 4, .k_dim = 256 }));

        var bad_m = facts_ok;
        var fm = fakeFacts(&.{ 4, 1 }, .uint64, 2);
        fm.byte_offset = 4;
        bad_m.set(.m_scales, fm);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_UNPACK_G16_U64_CONTRACT, .metal, &bad_m, .{ .total_rows = 4, .k_dim = 256 }));

        var bad_q = facts_ok;
        var fq = fakeFacts(&.{ 4, 256 }, .int8, 3);
        fq.byte_offset = 8;
        bad_q.set(.q_out, fq);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_UNPACK_G16_U64_CONTRACT, .metal, &bad_q, .{ .total_rows = 4, .k_dim = 256 }));
    }

    // 9. GPU_PREFAULT_PAGES_CONTRACT: red-first (#102 item 2) src_u32 extent (num_pages-1)*4096+1 + alignment
    {
        const facts_ok: op_contract.Facts(GpuPrefaultArg) = .init(.{
            .src_u32 = fakeFacts(&.{ 4, 4096 }, .uint32, 1),
            .out_sink = fakeFacts(&.{8}, .uint32, 2),
        });
        _ = try op_contract.validate(&GPU_PREFAULT_PAGES_CONTRACT, .metal, &facts_ok, .{ .num_pages = 4 });

        // Red-first: 3*4096 = 12288 < (4-1)*4096 + 1 = 12289 -> MUST fail closed
        var small_src = facts_ok;
        small_src.set(.src_u32, fakeFacts(&.{ 3, 4096 }, .uint32, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GPU_PREFAULT_PAGES_CONTRACT, .metal, &small_src, .{ .num_pages = 4 }));

        var bad_src_align = facts_ok;
        var fs = fakeFacts(&.{ 4, 4096 }, .uint32, 1);
        fs.byte_offset = 2;
        bad_src_align.set(.src_u32, fs);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GPU_PREFAULT_PAGES_CONTRACT, .metal, &bad_src_align, .{ .num_pages = 4 }));

        var bad_sink_align = facts_ok;
        var fo = fakeFacts(&.{8}, .uint32, 2);
        fo.byte_offset = 2;
        bad_sink_align.set(.out_sink, fo);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GPU_PREFAULT_PAGES_CONTRACT, .metal, &bad_sink_align, .{ .num_pages = 4 }));
    }

    // 9b. GPU_WRITE_TOUCH_PAGES_CONTRACT (#101): num_pages==0, extent (num_pages-1)*4096+1, alignment, dtype, wrong kernel
    {
        const wt_ok: op_contract.Facts(GpuWriteTouchArg) = .init(.{
            .dst_u32 = fakeFacts(&.{ 4, 4096 }, .uint32, 1),
        });
        const v = try op_contract.validate(&GPU_WRITE_TOUCH_PAGES_CONTRACT, .metal, &wt_ok, .{ .num_pages = 4 });
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_gpu_write_touch_pages_u32_metal_fn));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_gpu_prefault_pages_u32_metal_fn)));

        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GPU_WRITE_TOUCH_PAGES_CONTRACT, .metal, &wt_ok, .{ .num_pages = 0 }));

        const wt_small: op_contract.Facts(GpuWriteTouchArg) = .init(.{
            .dst_u32 = fakeFacts(&.{ 3, 4096 }, .uint32, 1),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GPU_WRITE_TOUCH_PAGES_CONTRACT, .metal, &wt_small, .{ .num_pages = 4 }));

        var wt_unaligned = wt_ok;
        var fd = fakeFacts(&.{ 4, 4096 }, .uint32, 1);
        fd.byte_offset = 2;
        wt_unaligned.set(.dst_u32, fd);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GPU_WRITE_TOUCH_PAGES_CONTRACT, .metal, &wt_unaligned, .{ .num_pages = 4 }));

        const wt_bad_dt: op_contract.Facts(GpuWriteTouchArg) = .init(.{
            .dst_u32 = fakeFacts(&.{ 4, 4096 }, .float32, 1),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&GPU_WRITE_TOUCH_PAGES_CONTRACT, .metal, &wt_bad_dt, .{ .num_pages = 4 }));
    }

    // 10. ROPE_INV_FREQ_F32_CONTRACT: wrong dtype refused
    {
        const facts_ok: op_contract.Facts(RopeInvFreqArg) = .init(.{ .out_f32 = fakeFacts(&.{64}, .float32, 1) });
        _ = try op_contract.validate(&ROPE_INV_FREQ_F32_CONTRACT, .metal, &facts_ok, {});
        const bad: op_contract.Facts(RopeInvFreqArg) = .init(.{ .out_f32 = fakeFacts(&.{64}, .bfloat16, 1) });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&ROPE_INV_FREQ_F32_CONTRACT, .metal, &bad, {}));
    }

    // 11. QUANT_BF16_TO_Q4_G64_CONTRACT: k % 64 != 0 refused
    {
        const facts_ok: op_contract.Facts(QuantBf16ToQ4G64Arg) = .init(.{
            .x_in = fakeFacts(&.{ 4, 128 }, .bfloat16, 1),
            .w_q = fakeFacts(&.{ 4, 16 }, .uint32, 2),
            .scales = fakeFacts(&.{ 4, 2 }, .bfloat16, 3),
            .biases = fakeFacts(&.{ 4, 2 }, .bfloat16, 4),
        });
        _ = try op_contract.validate(&QUANT_BF16_TO_Q4_G64_CONTRACT, .metal, &facts_ok, {});
        const bad: op_contract.Facts(QuantBf16ToQ4G64Arg) = .init(.{
            .x_in = fakeFacts(&.{ 4, 96 }, .bfloat16, 1),
            .w_q = fakeFacts(&.{ 4, 12 }, .uint32, 2),
            .scales = fakeFacts(&.{ 4, 1 }, .bfloat16, 3),
            .biases = fakeFacts(&.{ 4, 1 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QUANT_BF16_TO_Q4_G64_CONTRACT, .metal, &bad, {}));
    }

    // 12. Q4_G64_MOE_DECODE_S1_CONTRACT & S2_CONTRACT: m != 1 and i % 64 != 0 refused
    {
        const s1_ok: op_contract.Facts(Q4G64MoeS1Arg) = .init(.{
            .x_in = fakeFacts(&.{ 1, 128 }, .bfloat16, 1),
            .w_q = fakeFacts(&.{ 4, 256, 16 }, .uint32, 2),
            .scales = fakeFacts(&.{ 4, 256, 2 }, .bfloat16, 3),
            .biases = fakeFacts(&.{ 4, 256, 2 }, .bfloat16, 4),
            .inds = fakeFacts(&.{8}, .uint32, 5),
            .act_out = fakeFacts(&.{ 8, 128 }, .bfloat16, 6),
        });
        _ = try op_contract.validate(&Q4_G64_MOE_DECODE_S1_CONTRACT, .metal, &s1_ok, {});
        var s1_m2 = s1_ok;
        s1_m2.set(.x_in, fakeFacts(&.{ 2, 128 }, .bfloat16, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q4_G64_MOE_DECODE_S1_CONTRACT, .metal, &s1_m2, {}));

        const s2_ok: op_contract.Facts(Q4G64MoeS2Arg) = .init(.{
            .act_in = fakeFacts(&.{ 8, 128 }, .bfloat16, 1),
            .w_q = fakeFacts(&.{ 4, 128, 16 }, .uint32, 2),
            .scales = fakeFacts(&.{ 4, 128, 2 }, .bfloat16, 3),
            .biases = fakeFacts(&.{ 4, 128, 2 }, .bfloat16, 4),
            .inds = fakeFacts(&.{8}, .uint32, 5),
            .scores = fakeFacts(&.{8}, .bfloat16, 6),
            .sh_down = fakeFacts(&.{ 1, 128 }, .bfloat16, 7),
            .sg_logit = fakeFacts(&.{1}, .bfloat16, 8),
            .y_out = fakeFacts(&.{ 1, 128 }, .bfloat16, 9),
        });
        _ = try op_contract.validate(&Q4_G64_MOE_DECODE_S2_CONTRACT, .metal, &s2_ok, {});
        var s2_bad_i = s2_ok;
        s2_bad_i.set(.act_in, fakeFacts(&.{ 8, 96 }, .bfloat16, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q4_G64_MOE_DECODE_S2_CONTRACT, .metal, &s2_bad_i, {}));
    }

    // 13. ARGMAX_FINITE_F32_STAGE2_CONTRACT & TOPK_FINITE_F32_STAGE1/2: k_req > 64 and dst_offset overflow refused
    {
        const am2_ok: op_contract.Facts(ArgmaxStage2Arg) = .init(.{
            .part_val = fakeFacts(&.{ 2, 64 }, .float32, 1),
            .part_idx = fakeFacts(&.{ 2, 64 }, .int32, 2),
            .out_ids = fakeFacts(&.{4}, .int32, 3),
        });
        _ = try op_contract.validate(&ARGMAX_FINITE_F32_STAGE2_CONTRACT, .metal, &am2_ok, .{ .m_rows = 2, .dst_offset = 2 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ARGMAX_FINITE_F32_STAGE2_CONTRACT, .metal, &am2_ok, .{ .m_rows = 2, .dst_offset = 3 }));

        const tk1_ok: op_contract.Facts(TopKStage1Arg) = .init(.{
            .logits = fakeFacts(&.{ 2, 1024 }, .float32, 1),
            .mask = null,
            .part_val = fakeFacts(&.{ 2, 64 * 64 }, .float32, 2),
            .part_idx = fakeFacts(&.{ 2, 64 * 64 }, .int32, 3),
            .nonfinite_flag = fakeFacts(&.{1}, .uint32, 4),
        });
        _ = try op_contract.validate(&TOPK_FINITE_F32_STAGE1_CONTRACT, .k1, &tk1_ok, .{ .k_req = 1 });
        _ = try op_contract.validate(&TOPK_FINITE_F32_STAGE1_CONTRACT, .general, &tk1_ok, .{ .k_req = 64 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&TOPK_FINITE_F32_STAGE1_CONTRACT, .k1, &tk1_ok, .{ .k_req = 0 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&TOPK_FINITE_F32_STAGE1_CONTRACT, .general, &tk1_ok, .{ .k_req = 65 }));

        const tk2_ok: op_contract.Facts(TopKStage2Arg) = .init(.{
            .part_val = fakeFacts(&.{ 2, 64 * 64 }, .float32, 1),
            .part_idx = fakeFacts(&.{ 2, 64 * 64 }, .int32, 2),
            .out_val = fakeFacts(&.{ 2, 64 }, .float32, 3),
            .out_idx = fakeFacts(&.{ 2, 64 }, .int32, 4),
        });
        _ = try op_contract.validate(&TOPK_FINITE_F32_STAGE2_CONTRACT, .k1, &tk2_ok, .{ .m_rows = 2, .k_req = 1 });
        _ = try op_contract.validate(&TOPK_FINITE_F32_STAGE2_CONTRACT, .general, &tk2_ok, .{ .m_rows = 2, .k_req = 64 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&TOPK_FINITE_F32_STAGE2_CONTRACT, .k1, &tk2_ok, .{ .m_rows = 2, .k_req = 0 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&TOPK_FINITE_F32_STAGE2_CONTRACT, .general, &tk2_ok, .{ .m_rows = 2, .k_req = 65 }));

        // #109 item 6: i64 index rule accepts m*vocab > 2^32 (matches kernel size_t row_base indexing)
        const big_am: op_contract.Facts(ArgmaxStage1Arg) = .init(.{
            .logits = fakeFacts(&.{ 20000, 248320 }, .float32, 1),
            .mask = null,
            .part_val = fakeFacts(&.{ 20000, 64 }, .float32, 2),
            .part_idx = fakeFacts(&.{ 20000, 64 }, .int32, 3),
            .nonfinite_flag = fakeFacts(&.{1}, .uint32, 4),
        });
        _ = try op_contract.validate(&ARGMAX_FINITE_F32_STAGE1_CONTRACT, .metal, &big_am, {});
        const big_tk: op_contract.Facts(TopKStage1Arg) = .init(.{
            .logits = fakeFacts(&.{ 20000, 248320 }, .float32, 1),
            .mask = null,
            .part_val = fakeFacts(&.{ 20000, 64 }, .float32, 2),
            .part_idx = fakeFacts(&.{ 20000, 64 }, .int32, 3),
            .nonfinite_flag = fakeFacts(&.{1}, .uint32, 4),
        });
        _ = try op_contract.validate(&TOPK_FINITE_F32_STAGE1_CONTRACT, .k1, &big_tk, .{ .k_req = 1 });
        _ = try op_contract.validate(&TOPK_FINITE_F32_STAGE1_CONTRACT, .general, &big_tk, .{ .k_req = 1 });
    }

    // 14. HINT8_MOE_DECODE_S1 & S2: 16-byte alignment checks refused
    {
        const s1_ok: op_contract.Facts(Hint8MoeS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ 2, 256 }, .bfloat16, 1),
            .w_q = fakeFacts(&.{ 4, 512, 256 }, .int8, 2),
            .w_s = fakeFacts(&.{ 4, 1, 512 }, .float32, 3),
            .inds = fakeFacts(&.{16}, .uint32, 4),
            .y_out = fakeFacts(&.{ 16, 512 }, .bfloat16, 5),
        });
        var s1_bad_x = s1_ok;
        var fx = fakeFacts(&.{ 2, 256 }, .bfloat16, 1);
        fx.byte_offset = 8;
        s1_bad_x.set(.x_rot, fx);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT8_MOE_DECODE_S1_CONTRACT, .metal, &s1_bad_x, {}));

        var s1_bad_w = s1_ok;
        var fw = fakeFacts(&.{ 4, 512, 256 }, .int8, 2);
        fw.byte_offset = 4;
        s1_bad_w.set(.w_q, fw);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT8_MOE_DECODE_S1_CONTRACT, .metal, &s1_bad_w, {}));

        const s2_ok: op_contract.Facts(Hint8MoeS2Arg) = .init(.{
            .act_rot = fakeFacts(&.{ 16, 256 }, .bfloat16, 1),
            .w_q = fakeFacts(&.{ 4, 512, 256 }, .int8, 2),
            .w_s = fakeFacts(&.{ 4, 1, 512 }, .float32, 3),
            .inds = fakeFacts(&.{16}, .uint32, 4),
            .scores = fakeFacts(&.{16}, .bfloat16, 5),
            .sh_down = fakeFacts(&.{ 2, 512 }, .bfloat16, 6),
            .sg_logit = fakeFacts(&.{2}, .bfloat16, 7),
            .y_out = fakeFacts(&.{ 2, 512 }, .bfloat16, 8),
        });
        _ = try op_contract.validate(&HINT8_MOE_DECODE_S2_CONTRACT, .metal, &s2_ok, {});
        var s2_bad_a = s2_ok;
        var fa = fakeFacts(&.{ 16, 256 }, .bfloat16, 1);
        fa.byte_offset = 2;
        s2_bad_a.set(.act_rot, fa);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT8_MOE_DECODE_S2_CONTRACT, .metal, &s2_bad_a, {}));
        var s2_bad_w = s2_ok;
        var fw2 = fakeFacts(&.{ 4, 512, 256 }, .int8, 2);
        fw2.byte_offset = 8;
        s2_bad_w.set(.w_q, fw2);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT8_MOE_DECODE_S2_CONTRACT, .metal, &s2_bad_w, {}));
    }

    // 15. PLE_TREE_CONV_ADD_CONTRACT: src_rows extent (#109 item 1) and k_size > 8 refused
    {
        const facts_ok: op_contract.Facts(PleTreeConvAddArg) = .init(.{
            .conv_cat = fakeFacts(&.{ 12, 64 }, .bfloat16, 1),
            .conv_w = fakeFacts(&.{ 64, 4 }, .bfloat16, 2),
            .tap_idx = fakeFacts(&.{ 4, 4 }, .int32, 3),
            .gv = fakeFacts(&.{ 4, 64 }, .bfloat16, 4),
            .stream_in = fakeFacts(&.{ 4, 64 }, .bfloat16, 5),
            .out = fakeFacts(&.{ 4, 64 }, .bfloat16, 6),
        });
        _ = try op_contract.validate(&PLE_TREE_CONV_ADD_CONTRACT, .metal, &facts_ok, .{ .src_rows = 12, .w_nodes = 4, .ch = 64, .k_size = 4 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_TREE_CONV_ADD_CONTRACT, .metal, &facts_ok, .{ .src_rows = 12, .w_nodes = 4, .ch = 64, .k_size = 9 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_TREE_CONV_ADD_CONTRACT, .metal, &facts_ok, .{ .src_rows = 0, .w_nodes = 4, .ch = 64, .k_size = 4 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLE_TREE_CONV_ADD_CONTRACT, .metal, &facts_ok, .{ .src_rows = 13, .w_nodes = 4, .ch = 64, .k_size = 4 }));
    }

    // 16. ROW_GATHER_BF16_CONTRACT, ROW_GATHER_F32_CONTRACT & KV_PATH_GATHER_APPEND_CONTRACT: src_rows extent (#109 item 1), dtype / undersized dst / aliasing / ctx overflow refused
    {
        const rg_ok: op_contract.Facts(RowGatherBf16Arg) = .init(.{
            .src = fakeFacts(&.{ 8, 64 }, .bfloat16, 1),
            .row_idx = fakeFacts(&.{4}, .int32, 2),
            .dst = fakeFacts(&.{ 4, 64 }, .bfloat16, 3),
        });
        _ = try op_contract.validate(&ROW_GATHER_BF16_CONTRACT, .metal, &rg_ok, .{ .src_rows = 8, .n_rows = 4, .width = 64 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROW_GATHER_BF16_CONTRACT, .metal, &rg_ok, .{ .src_rows = 9, .n_rows = 4, .width = 64 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROW_GATHER_BF16_CONTRACT, .metal, &rg_ok, .{ .src_rows = 0, .n_rows = 4, .width = 64 }));
        var rg_small = rg_ok;
        rg_small.set(.dst, fakeFacts(&.{ 3, 64 }, .bfloat16, 3));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROW_GATHER_BF16_CONTRACT, .metal, &rg_small, .{ .src_rows = 8, .n_rows = 4, .width = 64 }));

        const rgf_ok: op_contract.Facts(RowGatherBf16Arg) = .init(.{
            .src = fakeFacts(&.{ 8, 64 }, .float32, 1),
            .row_idx = fakeFacts(&.{4}, .int32, 2),
            .dst = fakeFacts(&.{ 4, 64 }, .float32, 3),
        });
        _ = try op_contract.validate(&ROW_GATHER_F32_CONTRACT, .metal, &rgf_ok, .{ .src_rows = 8, .n_rows = 4, .width = 64 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROW_GATHER_F32_CONTRACT, .metal, &rgf_ok, .{ .src_rows = 9, .n_rows = 4, .width = 64 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROW_GATHER_F32_CONTRACT, .metal, &rgf_ok, .{ .src_rows = 0, .n_rows = 4, .width = 64 }));
        var rgf_bad_dt = rgf_ok;
        rgf_bad_dt.set(.src, fakeFacts(&.{ 8, 64 }, .bfloat16, 1));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&ROW_GATHER_F32_CONTRACT, .metal, &rgf_bad_dt, .{ .src_rows = 8, .n_rows = 4, .width = 64 }));
        var rgf_small = rgf_ok;
        rgf_small.set(.dst, fakeFacts(&.{ 3, 64 }, .float32, 3));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROW_GATHER_F32_CONTRACT, .metal, &rgf_small, .{ .src_rows = 8, .n_rows = 4, .width = 64 }));
        var rgf_alias = rgf_ok;
        rgf_alias.set(.dst, fakeFacts(&.{ 4, 64 }, .float32, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROW_GATHER_F32_CONTRACT, .metal, &rgf_alias, .{ .src_rows = 8, .n_rows = 4, .width = 64 }));

        const kv_ok: op_contract.Facts(KvPathGatherAppendArg) = .init(.{
            .cand_k = fakeFacts(&.{ 2, 8, 64 }, .bfloat16, 1),
            .cand_v = fakeFacts(&.{ 2, 8, 64 }, .bfloat16, 2),
            .cand_kraw = fakeFacts(&.{ 8, 128 }, .bfloat16, 3),
            .path = fakeFacts(&.{4}, .int32, 4),
            .kv_k_dst = fakeFacts(&.{ 2, 16, 64 }, .bfloat16, 5),
            .kv_v_dst = fakeFacts(&.{ 2, 16, 64 }, .bfloat16, 6),
            .kraw_dst = fakeFacts(&.{ 4, 128 }, .bfloat16, 7),
        });
        _ = try op_contract.validate(&KV_PATH_GATHER_APPEND_CONTRACT, .metal, &kv_ok, .{ .k_commit = 4, .hkv = 2, .hd = 64, .qsa_hd = 128, .active_len = 8, .ctx_win = 16, .base_pos = 12 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&KV_PATH_GATHER_APPEND_CONTRACT, .metal, &kv_ok, .{ .k_commit = 4, .hkv = 2, .hd = 64, .qsa_hd = 128, .active_len = 8, .ctx_win = 16, .base_pos = 13 }));
    }

    // 17. QSA_POOL_K_PREP_CONTRACT: bad rope_dims, non-finite eps/rope_theta, and u32 pos wrap (#109 item 5) refused
    {
        const facts_ok: op_contract.Facts(QsaPoolKPrepArg) = .init(.{
            .k_cat = fakeFacts(&.{ 8, 128 }, .bfloat16, 1),
            .norm_w = fakeFacts(&.{128}, .bfloat16, 2),
            .k_pool = fakeFacts(&.{ 4, 128 }, .bfloat16, 3),
        });
        const base_s: QsaPoolKPrepScalars = .{ .n_blocks = 2, .ratio = 4, .nb_cached = 2, .rope_dims = 64, .pos_base = 0, .eps = 1e-6, .rope_theta = 10_000_000.0 };
        _ = try op_contract.validate(&QSA_POOL_K_PREP_CONTRACT, .metal, &facts_ok, base_s);

        var bad_rd = base_s;
        bad_rd.rope_dims = 32;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_POOL_K_PREP_CONTRACT, .metal, &facts_ok, bad_rd));

        var bad_eps_nan = base_s;
        bad_eps_nan.eps = std.math.nan(f32);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_POOL_K_PREP_CONTRACT, .metal, &facts_ok, bad_eps_nan));

        var bad_eps_inf = base_s;
        bad_eps_inf.eps = std.math.inf(f32);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_POOL_K_PREP_CONTRACT, .metal, &facts_ok, bad_eps_inf));

        var bad_th_nan = base_s;
        bad_th_nan.rope_theta = std.math.nan(f32);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_POOL_K_PREP_CONTRACT, .metal, &facts_ok, bad_th_nan));

        var bad_th_zero = base_s;
        bad_th_zero.rope_theta = 0.0;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_POOL_K_PREP_CONTRACT, .metal, &facts_ok, bad_th_zero));

        // #109 item 5: (nb_cached + n_blocks) * ratio wrapping u32 or pos_base + end_pos_rel wrapping u32 MUST fail closed
        var wrap_ratio = base_s;
        wrap_ratio.nb_cached = 1_100_000_000;
        wrap_ratio.ratio = 4;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_POOL_K_PREP_CONTRACT, .metal, &facts_ok, wrap_ratio));

        var wrap_pos = base_s;
        wrap_pos.pos_base = std.math.maxInt(u32) - 4;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_POOL_K_PREP_CONTRACT, .metal, &facts_ok, wrap_pos));
    }

    // 18. DENSE_SDPA_TREE_D256_CONTRACT: valid mint + refusal on bad scale, sq>16, hq%hkv!=0, hd!=256, kv_pos>hist, sq>cand, short anc_masks, aliasing
    {
        const wrong_kid = op_contract.pipelineKernelId("qs_fus__wrong_kernel_name");
        const facts_ok: op_contract.Facts(DenseSdpaTreeD256Arg) = .init(.{
            .q = fakeFacts(&.{ 1, 16, 8, 256 }, .bfloat16, 1),
            .k_hist = fakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 2),
            .v_hist = fakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 3),
            .k_cand = fakeFacts(&.{ 1, 2, 8, 256 }, .bfloat16, 4),
            .v_cand = fakeFacts(&.{ 1, 2, 8, 256 }, .bfloat16, 5),
            .anc_masks = fakeFacts(&.{8}, .uint32, 6),
            .out = fakeFacts(&.{ 1, 16, 8, 256 }, .bfloat16, 7),
        });
        const sc_ok: DenseSdpaTreeD256Scalars = .{ .kv_pos = 32, .scale = 0.0625 };
        const v = try op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &facts_ok, sc_ok);
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_dense_sdpa_tree_d256_bf16_metal_fn));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), wrong_kid));

        // Non-finite scale refused
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &facts_ok, .{ .kv_pos = 32, .scale = std.math.nan(f32) }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &facts_ok, .{ .kv_pos = 32, .scale = std.math.inf(f32) }));

        // kv_pos > hist_kv_cap refused
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &facts_ok, .{ .kv_pos = 65, .scale = 0.0625 }));

        // sq_len > 16 refused
        var bad_sq = facts_ok;
        bad_sq.set(.q, fakeFacts(&.{ 1, 16, 17, 256 }, .bfloat16, 1));
        bad_sq.set(.k_cand, fakeFacts(&.{ 1, 2, 17, 256 }, .bfloat16, 4));
        bad_sq.set(.v_cand, fakeFacts(&.{ 1, 2, 17, 256 }, .bfloat16, 5));
        bad_sq.set(.anc_masks, fakeFacts(&.{17}, .uint32, 6));
        bad_sq.set(.out, fakeFacts(&.{ 1, 16, 17, 256 }, .bfloat16, 7));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &bad_sq, sc_ok));

        // sq_len > cand_kv_cap refused
        var bad_cand = facts_ok;
        bad_cand.set(.k_cand, fakeFacts(&.{ 1, 2, 7, 256 }, .bfloat16, 4));
        bad_cand.set(.v_cand, fakeFacts(&.{ 1, 2, 7, 256 }, .bfloat16, 5));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &bad_cand, sc_ok));

        // hq % hkv != 0 refused
        var bad_gqa = facts_ok;
        bad_gqa.set(.k_hist, fakeFacts(&.{ 1, 3, 64, 256 }, .bfloat16, 2));
        bad_gqa.set(.v_hist, fakeFacts(&.{ 1, 3, 64, 256 }, .bfloat16, 3));
        bad_gqa.set(.k_cand, fakeFacts(&.{ 1, 3, 8, 256 }, .bfloat16, 4));
        bad_gqa.set(.v_cand, fakeFacts(&.{ 1, 3, 8, 256 }, .bfloat16, 5));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &bad_gqa, sc_ok));

        // hd != 256 refused
        var bad_hd = facts_ok;
        bad_hd.set(.q, fakeFacts(&.{ 1, 16, 8, 128 }, .bfloat16, 1));
        bad_hd.set(.k_hist, fakeFacts(&.{ 1, 2, 64, 128 }, .bfloat16, 2));
        bad_hd.set(.v_hist, fakeFacts(&.{ 1, 2, 64, 128 }, .bfloat16, 3));
        bad_hd.set(.k_cand, fakeFacts(&.{ 1, 2, 8, 128 }, .bfloat16, 4));
        bad_hd.set(.v_cand, fakeFacts(&.{ 1, 2, 8, 128 }, .bfloat16, 5));
        bad_hd.set(.out, fakeFacts(&.{ 1, 16, 8, 128 }, .bfloat16, 7));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &bad_hd, sc_ok));

        // Undersized anc_masks (< sq_len) refused
        var bad_anc = facts_ok;
        bad_anc.set(.anc_masks, fakeFacts(&.{7}, .uint32, 6));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &bad_anc, sc_ok));

        // Output aliasing input refused
        var bad_alias = facts_ok;
        bad_alias.set(.out, fakeFacts(&.{ 1, 16, 8, 256 }, .bfloat16, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &bad_alias, sc_ok));

        // Red-first (#158): vectorized `vec<bfloat,4>` (8 B) loads/stores require 8 B aligned byte_offset on q/k_hist/v_hist/k_cand/v_cand/out
        inline for ([_]DenseSdpaTreeD256Arg{ .q, .k_hist, .v_hist, .k_cand, .v_cand, .out }) |arg| {
            var bad_align = facts_ok;
            var f = bad_align.get(arg).?;
            f.byte_offset = 2;
            bad_align.set(arg, f);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_SDPA_TREE_D256_CONTRACT, .metal, &bad_align, sc_ok));
        }
    }

    // 19. Q6_G64_TO_Q2_G64_CONTRACT: valid mint + refusal on bad K, mismatched cols, dtype, aliasing
    {
        const facts_ok: op_contract.Facts(Q6G64ToQ2G64Arg) = .init(.{
            .w_q = fakeFacts(&.{ 1024, 384 }, .uint32, 1),
            .scales = fakeFacts(&.{ 1024, 32 }, .bfloat16, 2),
            .biases = fakeFacts(&.{ 1024, 32 }, .bfloat16, 3),
            .wq_q2 = fakeFacts(&.{ 1024, 512 }, .uint8, 4),
            .ws_q2 = fakeFacts(&.{ 1024, 32 }, .float16, 5),
            .wb_q2 = fakeFacts(&.{ 1024, 32 }, .float16, 6),
        });
        const v = try op_contract.validate(&Q6_G64_TO_Q2_G64_CONTRACT, .metal, &facts_ok, {});
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_q6_g64_to_q2_g64_metal_fn));

        // K = 128 (< 256) refused
        var bad_k = facts_ok;
        bad_k.set(.w_q, fakeFacts(&.{ 1024, 24 }, .uint32, 1));
        bad_k.set(.scales, fakeFacts(&.{ 1024, 2 }, .bfloat16, 2));
        bad_k.set(.biases, fakeFacts(&.{ 1024, 2 }, .bfloat16, 3));
        bad_k.set(.wq_q2, fakeFacts(&.{ 1024, 32 }, .uint8, 4));
        bad_k.set(.ws_q2, fakeFacts(&.{ 1024, 2 }, .float16, 5));
        bad_k.set(.wb_q2, fakeFacts(&.{ 1024, 2 }, .float16, 6));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q6_G64_TO_Q2_G64_CONTRACT, .metal, &bad_k, {}));

        // Output aliasing input refused
        var bad_alias = facts_ok;
        bad_alias.set(.wq_q2, fakeFacts(&.{ 1024, 512 }, .uint8, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q6_G64_TO_Q2_G64_CONTRACT, .metal, &bad_alias, {}));

        // Misaligned wq_q2 (8-byte offset < 16-byte uint4 store alignment) refused (B1)
        var bad_align = facts_ok;
        var unaligned_wq2 = fakeFacts(&.{ 1024, 512 }, .uint8, 4);
        unaligned_wq2.byte_offset = 8;
        bad_align.set(.wq_q2, unaligned_wq2);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q6_G64_TO_Q2_G64_CONTRACT, .metal, &bad_align, {}));
    }

    // 20. Q2_TOP32_RERANK_Q6_G64_CONTRACT: valid mint + refusal on num_tgs < 8, m > 16, bad dtype, aliasing
    {
        const facts_ok: op_contract.Facts(Q2Top32RerankQ6G64Arg) = .init(.{
            .x_bf16 = fakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .w_q = fakeFacts(&.{ 1024, 384 }, .uint32, 2),
            .scales = fakeFacts(&.{ 1024, 32 }, .bfloat16, 3),
            .biases = fakeFacts(&.{ 1024, 32 }, .bfloat16, 4),
            .out_v = fakeFacts(&.{ 1, 8, 4 }, .float32, 5),
            .out_i = fakeFacts(&.{ 1, 8, 4 }, .int32, 6),
            .top_ids = fakeFacts(&.{1}, .int32, 7),
            .nonfinite_flag = fakeFacts(&.{1}, .uint32, 8),
        });
        const v = try op_contract.validate(&Q2_TOP32_RERANK_Q6_G64_CONTRACT, .metal, &facts_ok, {});
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_q2_top32_rerank_q6_g64_metal_fn));

        var bad_tgs = facts_ok;
        bad_tgs.set(.out_v, fakeFacts(&.{ 1, 7, 4 }, .float32, 5));
        bad_tgs.set(.out_i, fakeFacts(&.{ 1, 7, 4 }, .int32, 6));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q2_TOP32_RERANK_Q6_G64_CONTRACT, .metal, &bad_tgs, {}));

        var bad_alias = facts_ok;
        bad_alias.set(.top_ids, fakeFacts(&.{1}, .int32, 6));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q2_TOP32_RERANK_Q6_G64_CONTRACT, .metal, &bad_alias, {}));
    }

    // 22. CAST_BF16_TO_F16_CONTRACT: valid mint + shape mismatch + aliasing refusal
    {
        const facts_ok: op_contract.Facts(CastBf16ToF16Arg) = .init(.{
            .x_bf16 = fakeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .x_f16 = fakeFacts(&.{ 1, 2048 }, .float16, 2),
        });
        const v = try op_contract.validate(&CAST_BF16_TO_F16_CONTRACT, .metal, &facts_ok, {});
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_cast_bf16_to_f16_metal_fn));

        var bad_shape = facts_ok;
        bad_shape.set(.x_f16, fakeFacts(&.{ 1, 1024 }, .float16, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&CAST_BF16_TO_F16_CONTRACT, .metal, &bad_shape, {}));

        var bad_alias = facts_ok;
        bad_alias.set(.x_f16, fakeFacts(&.{ 1, 2048 }, .float16, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&CAST_BF16_TO_F16_CONTRACT, .metal, &bad_alias, {}));
    }

    // 23. MTP_OQ4E_PREP_QK_DYN_CONTRACT: valid mint + refusal on OOB write_pos, bad eps, aliasing
    {
        const facts_ok: op_contract.Facts(MtpOq4ePrepQkDynArg) = .init(.{
            .q_proj = fakeFacts(&.{ 1, 8192 }, .bfloat16, 1),
            .k_proj = fakeFacts(&.{ 1, 512 }, .bfloat16, 2),
            .v_proj = fakeFacts(&.{ 1, 512 }, .bfloat16, 3),
            .q_scale = fakeFacts(&.{256}, .float32, 4),
            .k_scale = fakeFacts(&.{256}, .float32, 5),
            .inv_freq = fakeFacts(&.{32}, .float32, 6),
            .pos_dev = fakeFacts(&.{1}, .int32, 7),
            .queries = fakeFacts(&.{ 1, 16, 1, 256 }, .bfloat16, 8),
            .kv_k_cache = fakeFacts(&.{ 1, 2, 16, 256 }, .bfloat16, 9),
            .kv_v_cache = fakeFacts(&.{ 1, 2, 16, 256 }, .bfloat16, 10),
            .gate_sig = fakeFacts(&.{ 1, 4096 }, .bfloat16, 11),
        });
        const v = try op_contract.validate(&MTP_OQ4E_PREP_QK_DYN_CONTRACT, .metal, &facts_ok, .{ .rope_pos = 3, .kv_write_pos = 15, .eps = 1e-6 });
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_mtp_oq4e_prep_qk_dyn_bf16_metal_fn));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MTP_OQ4E_PREP_QK_DYN_CONTRACT, .metal, &facts_ok, .{ .rope_pos = 3, .kv_write_pos = 16, .eps = 1e-6 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MTP_OQ4E_PREP_QK_DYN_CONTRACT, .metal, &facts_ok, .{ .rope_pos = 3, .kv_write_pos = 0, .eps = std.math.nan(f32) }));
    }

    // 24. MTP_LAZY_VERDICT_CONTRACT: valid mint + refusal on tree limit > 16, wrong n_extra_max, bad active_len/d_next, aliasing
    {
        const facts_ok: op_contract.Facts(MtpLazyVerdictArg) = .init(.{
            .verify_argmax = fakeFacts(&.{5}, .int32, 1),
            .draft_ids_in = fakeFacts(&.{5}, .int32, 2),
            .verify_nonfinite = fakeFacts(&.{1}, .uint32, 3),
            .eos_ids = fakeFacts(&.{2}, .uint32, 4),
            .out_next_draft_ids = fakeFacts(&.{5}, .int32, 5),
            .out_ctrl = fakeFacts(&.{136}, .int32, 6),
            .out_ancb = fakeFacts(&.{4}, .uint32, 7),
            .out_gids = fakeFacts(&.{4 * 64}, .int32, 8),
            .out_vflags = fakeFacts(&.{4 * 64}, .int32, 9),
        });
        const sc_ok: MtpLazyVerdictScalars = .{
            .active_len = 5,
            .d_next = 4,
            .p0 = 2055,
            .pos_base = 1,
            .n_htail = 3,
            .n_extra_max = 3, // (3 + 5 + 4) / 4 = 3
            .n_eos = 2,
            .vocab_size = 248320,
        };
        const v = try op_contract.validate(&MTP_LAZY_VERDICT_CONTRACT, .metal, &facts_ok, sc_ok);
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_mtp_lazy_verdict_metal_fn));

        // Tree limit overflow: n_htail(3) + active_len(7) + d_next(7) = 17 > 16 refused fail-closed
        var over_tree = sc_ok;
        over_tree.active_len = 7;
        over_tree.d_next = 7;
        over_tree.n_extra_max = 4;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MTP_LAZY_VERDICT_CONTRACT, .metal, &facts_ok, over_tree));

        // Mismatched n_extra_max refused
        var bad_extra = sc_ok;
        bad_extra.n_extra_max = 2;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MTP_LAZY_VERDICT_CONTRACT, .metal, &facts_ok, bad_extra));

        // Aliasing out_next_draft_ids == draft_ids_in refused
        var bad_alias = facts_ok;
        bad_alias.set(.out_next_draft_ids, fakeFacts(&.{5}, .int32, 2));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&MTP_LAZY_VERDICT_CONTRACT, .metal, &bad_alias, sc_ok));
    }

    // 25. QSA_Q_NORM_ROPE_DEV_CONTRACT: valid mint + refusal on bad rope_dims, bad eps/theta, aliasing
    {
        const facts_ok: op_contract.Facts(QsaQNormRopeDevArg) = .init(.{
            .q_in = fakeFacts(&.{ 4, 128 }, .bfloat16, 1),
            .norm_w = fakeFacts(&.{128}, .bfloat16, 2),
            .pos_dev = fakeFacts(&.{1}, .int32, 3),
            .q_out = fakeFacts(&.{ 1, 4, 1, 128 }, .bfloat16, 4),
        });
        const sc_ok: QsaQNormRopeDevScalars = .{ .n_heads = 4, .pos_delta = 2, .rope_dims = 64, .eps = 1e-6, .rope_theta = 10_000_000.0 };
        const v = try op_contract.validate(&QSA_Q_NORM_ROPE_DEV_CONTRACT, .metal, &facts_ok, sc_ok);
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_qsa_q_norm_rope_dev_bf16_metal_fn));

        var bad_rd = sc_ok;
        bad_rd.rope_dims = 32;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_Q_NORM_ROPE_DEV_CONTRACT, .metal, &facts_ok, bad_rd));
        bad_rd.rope_dims = 0;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_Q_NORM_ROPE_DEV_CONTRACT, .metal, &facts_ok, bad_rd));
        bad_rd.rope_dims = 128;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_Q_NORM_ROPE_DEV_CONTRACT, .metal, &facts_ok, bad_rd));

        var bad_alias = facts_ok;
        bad_alias.set(.q_out, fakeFacts(&.{ 1, 4, 1, 128 }, .bfloat16, 1));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QSA_Q_NORM_ROPE_DEV_CONTRACT, .metal, &bad_alias, sc_ok));
    }

    // 26. KV_PATH_GATHER_APPEND_DYN_CONTRACT, SPEC_VERIFY_GREEDY_CONTRACT (#207 item 2)
    {
        const kv_facts: op_contract.Facts(KvPathGatherAppendDynArg) = .init(.{
            .cand_k = fakeFacts(&.{ 1, 2, 8, 256 }, .bfloat16, 1),
            .cand_v = fakeFacts(&.{ 1, 2, 8, 256 }, .bfloat16, 2),
            .cand_kraw = fakeFacts(&.{ 8, 128 }, .bfloat16, 3),
            .path = fakeFacts(&.{8}, .int32, 4),
            .n_path = fakeFacts(&.{1}, .int32, 5),
            .kv_k_dst = fakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 6),
            .kv_v_dst = fakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 7),
            .kraw_dst = fakeFacts(&.{ 8, 128 }, .bfloat16, 8),
        });
        const kv_sc: KvPathGatherAppendDynScalars = .{ .k_commit = 8, .hkv = 2, .hd = 256, .qsa_hd = 128, .active_len = 8, .ctx_win = 64, .base_pos = 16 };
        _ = try op_contract.validate(&KV_PATH_GATHER_APPEND_DYN_CONTRACT, .metal, &kv_facts, kv_sc);
        var bad_kv = kv_sc;
        bad_kv.base_pos = 57; // 57 + 8 > 64
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&KV_PATH_GATHER_APPEND_DYN_CONTRACT, .metal, &kv_facts, bad_kv));

        const sv_facts: op_contract.Facts(SpecVerifyGreedyArg) = .init(.{
            .verify_in_i32 = fakeFacts(&.{80}, .int32, 1),
            .verify_argmax = fakeFacts(&.{8}, .int32, 2),
            .verify_nonfinite = fakeFacts(&.{1}, .uint32, 3),
            .out_path = fakeFacts(&.{8}, .int32, 4),
            .out_n_path = fakeFacts(&.{1}, .int32, 5),
            .out_conv_rows = fakeFacts(&.{3}, .int32, 6),
            .out_ple_rows = fakeFacts(&.{6}, .int32, 7),
            .out_df2_pos = fakeFacts(&.{2}, .int32, 8),
            .out_df2_draft_ids = fakeFacts(&.{8}, .int32, 9),
            .out_df2_q_pos = fakeFacts(&.{1}, .int32, 10),
            .out_df2_attn_meta = fakeFacts(&.{5}, .int32, 11),
            .out_meta = fakeFacts(&.{16}, .uint32, 12),
        });
        const sv_sc: SpecVerifyGreedyScalars = .{
            .active_len = 8,
            .vocab_size = 1024,
            .n_eos = 2,
            .rem_budget = 16,
            .max_tokens_rem = 16,
            .ple_state_len = 6,
            .df2_ring_cap = 512,
            .df2_sliding_window = 512,
            .df2_q_len = 8,
            .df2_attn_want = 64,
        };
        _ = try op_contract.validate(&SPEC_VERIFY_GREEDY_CONTRACT, .metal, &sv_facts, sv_sc);
        var bad_sv = sv_sc;
        bad_sv.active_len = 9; // > 8
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SPEC_VERIFY_GREEDY_CONTRACT, .metal, &sv_facts, bad_sv));
        var bad_eos = sv_sc;
        bad_eos.n_eos = 65; // > 64
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SPEC_VERIFY_GREEDY_CONTRACT, .metal, &sv_facts, bad_eos));
        var bad_want = sv_sc;
        bad_want.df2_attn_want = 0;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SPEC_VERIFY_GREEDY_CONTRACT, .metal, &sv_facts, bad_want));
    }

    // 27. ARGMAX_FINITE_BF16_STAGE1_CONTRACT & TOPK_FINITE_BF16_STAGE1_CONTRACT:
    //     valid mint + wrong dtype + k_req bounds + fail-closed 16-byte byte_offset alignment refusal
    {
        const am_ok: op_contract.Facts(ArgmaxStage1Arg) = .init(.{
            .logits = fakeFacts(&.{ 2, 248320 }, .bfloat16, 1),
            .mask = null,
            .part_val = fakeFacts(&.{ 2, 64 }, .float32, 2),
            .part_idx = fakeFacts(&.{ 2, 64 }, .int32, 3),
            .nonfinite_flag = fakeFacts(&.{1}, .uint32, 4),
        });
        const v_am = try op_contract.validate(&ARGMAX_FINITE_BF16_STAGE1_CONTRACT, .metal, &am_ok, {});
        try op_contract.checkBind(v_am.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_argmax_finite_bf16_stage1_metal_fn));

        // Wrong dtype (.float32) refused
        var am_bad_dt = am_ok;
        am_bad_dt.set(.logits, fakeFacts(&.{ 2, 248320 }, .float32, 1));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&ARGMAX_FINITE_BF16_STAGE1_CONTRACT, .metal, &am_bad_dt, {}));

        // Unaligned byte_offset (2 B and 8 B < 16 B uint4 alignment) refused fail-closed
        inline for ([_]usize{ 2, 8 }) |off| {
            var am_unaligned = am_ok;
            var lf = am_unaligned.get(.logits).?;
            lf.byte_offset = off;
            am_unaligned.set(.logits, lf);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&ARGMAX_FINITE_BF16_STAGE1_CONTRACT, .metal, &am_unaligned, {}));
        }

        const tk_ok: op_contract.Facts(TopKStage1Arg) = .init(.{
            .logits = fakeFacts(&.{ 2, 1029 }, .bfloat16, 1),
            .mask = fakeFacts(&.{1029}, .uint8, 5),
            .part_val = fakeFacts(&.{ 2, 64 * 32 }, .float32, 2),
            .part_idx = fakeFacts(&.{ 2, 64 * 32 }, .int32, 3),
            .nonfinite_flag = fakeFacts(&.{1}, .uint32, 4),
        });
        const v_tk1 = try op_contract.validate(&TOPK_FINITE_BF16_STAGE1_CONTRACT, .k1, &tk_ok, .{ .k_req = 1 });
        try op_contract.checkBind(v_tk1.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_topk_finite_bf16_stage1_k1_metal_fn));
        const v_tkg = try op_contract.validate(&TOPK_FINITE_BF16_STAGE1_CONTRACT, .general, &tk_ok, .{ .k_req = 32 });
        try op_contract.checkBind(v_tkg.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_topk_finite_bf16_stage1_metal_fn));

        try std.testing.expectError(error.InvalidShape, op_contract.validate(&TOPK_FINITE_BF16_STAGE1_CONTRACT, .k1, &tk_ok, .{ .k_req = 0 }));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&TOPK_FINITE_BF16_STAGE1_CONTRACT, .general, &tk_ok, .{ .k_req = 65 }));

        var tk_bad_dt = tk_ok;
        tk_bad_dt.set(.logits, fakeFacts(&.{ 2, 1029 }, .float32, 1));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&TOPK_FINITE_BF16_STAGE1_CONTRACT, .general, &tk_bad_dt, .{ .k_req = 32 }));

        inline for ([_]usize{ 2, 8 }) |off| {
            var tk_unaligned = tk_ok;
            var lf = tk_unaligned.get(.logits).?;
            lf.byte_offset = off;
            tk_unaligned.set(.logits, lf);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&TOPK_FINITE_BF16_STAGE1_CONTRACT, .k1, &tk_unaligned, .{ .k_req = 1 }));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&TOPK_FINITE_BF16_STAGE1_CONTRACT, .general, &tk_unaligned, .{ .k_req = 32 }));
        }
    }

    // 28. Q2_TOP32_RERANK_Q6_G64_CONTRACT: oQ4e wide-M Pass-2 supports M=1..64 and refuses M=65 fail-closed
    {
        inline for ([_]i32{ 1, 16, 24, 64 }) |m_ok| {
            const q6_ok: op_contract.Facts(Q2Top32RerankQ6G64Arg) = .init(.{
                .x_bf16 = fakeFacts(&.{ m_ok, 2048 }, .bfloat16, 1),
                .w_q = fakeFacts(&.{ 1024, 384 }, .uint32, 2),
                .scales = fakeFacts(&.{ 1024, 32 }, .bfloat16, 3),
                .biases = fakeFacts(&.{ 1024, 32 }, .bfloat16, 4),
                .out_v = fakeFacts(&.{ m_ok, 8, 4 }, .float32, 5),
                .out_i = fakeFacts(&.{ m_ok, 8, 4 }, .int32, 6),
                .top_ids = fakeFacts(&.{m_ok}, .int32, 7),
                .nonfinite_flag = fakeFacts(&.{1}, .uint32, 8),
            });
            const v_q6 = try op_contract.validate(&Q2_TOP32_RERANK_Q6_G64_CONTRACT, .metal, &q6_ok, {});
            try std.testing.expectEqual(@as(u32, @intCast(m_ok)), v_q6.dims.m_rows);
        }
        const q6_too_wide: op_contract.Facts(Q2Top32RerankQ6G64Arg) = .init(.{
            .x_bf16 = fakeFacts(&.{ 65, 2048 }, .bfloat16, 1),
            .w_q = fakeFacts(&.{ 1024, 384 }, .uint32, 2),
            .scales = fakeFacts(&.{ 1024, 32 }, .bfloat16, 3),
            .biases = fakeFacts(&.{ 1024, 32 }, .bfloat16, 4),
            .out_v = fakeFacts(&.{ 65, 8, 4 }, .float32, 5),
            .out_i = fakeFacts(&.{ 65, 8, 4 }, .int32, 6),
            .top_ids = fakeFacts(&.{65}, .int32, 7),
            .nonfinite_flag = fakeFacts(&.{1}, .uint32, 8),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&Q2_TOP32_RERANK_Q6_G64_CONTRACT, .metal, &q6_too_wide, {}));
    }
}
