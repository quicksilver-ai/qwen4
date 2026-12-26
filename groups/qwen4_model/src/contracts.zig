// SPDX-License-Identifier: Apache-2.0
//! Single-owner fail-closed `op_contract` declarations for all 40 `qwen4_model` KGDAG graphs
//! (covering all 31 production dispatches in `dispatch.zig`, zero hand-made tickets; #90).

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
const DT_F32 = DTypeSet.only(.float32);
const DT_BF16_F32 = DTypeSet.fromSlice(&.{ .bfloat16, .float32 });
const DT_U8 = DTypeSet.only(.uint8);
const DT_I8 = DTypeSet.only(.int8);
const DT_U32 = DTypeSet.only(.uint32);
const DT_I32 = DTypeSet.only(.int32);
const DT_U64 = DTypeSet.only(.uint64);
const DT_I64 = DTypeSet.only(.int64);
const DT_MASK = DTypeSet.fromSlice(&.{ .uint8, .bool_ });

// ── 1. PLE Gather (Host & Device, 4 formats each = 8 graphs) ─────────────────

pub const PleRoute = enum(u8) {
    bf16,
    hint4l_g16,
    hint4xl_g16_m8,
    q4_g32,
};

pub const PleGatherHostArg = enum(u8) { table, toks, params_i64, out };
pub const PleGatherScalars = struct { total_tokens: u32, n_heads: u32 };
pub const PleGatherDims = struct { total_rows: u32 };

fn validatePleGatherHostDims(
    _: *const op_contract.Facts(PleGatherHostArg),
    s: PleGatherScalars,
) op_contract.Error!op_contract.Need(PleGatherHostArg, PleGatherDims) {
    if (s.total_tokens == 0 or s.n_heads == 0) return error.InvalidShape;
    const total_rows = std.math.mul(u32, s.total_tokens, s.n_heads) catch return error.InvalidShape;
    return .{
        .dims = .{ .total_rows = total_rows },
        .elems = .init(.{
            .table = 1,
            .toks = s.total_tokens,
            .params_i64 = 80,
            .out = total_rows,
        }),
    };
}

pub const PLE_GATHER_HOST_CONTRACT: op_contract.OpContract(PleGatherHostArg, PleRoute, PleGatherScalars, PleGatherDims) = .{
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
    }),
    .index = indexI64(PleRoute),
    .dims = validatePleGatherHostDims,
};

pub const PleGatherDeviceArg = enum(u8) { table, ids_2d, prev_hist, params_i64, out };

fn validatePleGatherDeviceDims(
    _: *const op_contract.Facts(PleGatherDeviceArg),
    s: PleGatherScalars,
) op_contract.Error!op_contract.Need(PleGatherDeviceArg, PleGatherDims) {
    if (s.total_tokens == 0 or s.n_heads == 0) return error.InvalidShape;
    const total_rows = std.math.mul(u32, s.total_tokens, s.n_heads) catch return error.InvalidShape;
    return .{
        .dims = .{ .total_rows = total_rows },
        .elems = .init(.{
            .table = 1,
            .ids_2d = s.total_tokens,
            .prev_hist = 1,
            .params_i64 = 81,
            .out = total_rows,
        }),
    };
}

pub const PLE_GATHER_DEVICE_CONTRACT: op_contract.OpContract(PleGatherDeviceArg, PleRoute, PleGatherScalars, PleGatherDims) = .{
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
    return .{
        .dims = .{ .total = total },
        .elems = .init(.{
            .h_streams = in_elems,
            .tap_out = total,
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

pub const MoeRouteSortRoute = enum(u8) { bf16, f32 };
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

pub const MOE_ROUTE_SORT_CONTRACT: op_contract.OpContract(MoeRouteSortArg, MoeRouteSortRoute, MoeRouteSortScalars, MoeRouteSortDims) = .{
    .args = .init(.{
        .r_inds = roArg(MoeRouteSortRoute, Rank.range(1, 2), DT_U32, .at_least),
        .r_scores = roArg(MoeRouteSortRoute, Rank.range(1, 2), DT_BF16_F32, .at_least),
        .expert_offsets = woArg(MoeRouteSortRoute, Rank.range(1, 2), DT_U32, .at_least),
        .token_indices = woArg(MoeRouteSortRoute, Rank.range(1, 2), DT_U32, .at_least),
        .sorted_weights = woArg(MoeRouteSortRoute, Rank.range(1, 2), DT_F32, .at_least),
    }),
    .kernels = .init(.{
        .bf16 = &.{fusion_gen.qwen4_moe_route_sort_bf16_metal_fn},
        .f32 = &.{fusion_gen.qwen4_moe_route_sort_f32_metal_fn},
    }),
    .index = indexU32(MoeRouteSortRoute),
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

pub const GdnDecayBetaRoute = enum(u8) { default, linear };
pub const GdnDecayBetaArg = enum(u8) { a_in, b_in, a_log, dt_bias, g_out, beta_out };
pub const GdnDecayBetaScalars = struct { m_rows: u32, hv: u32, a_stride: u32, b_stride: u32, b_off: u32 };
pub const GdnDecayBetaDims = struct { total: u32 };

fn validateGdnDecayBetaDims(
    _: *const op_contract.Facts(GdnDecayBetaArg),
    s: GdnDecayBetaScalars,
) op_contract.Error!op_contract.Need(GdnDecayBetaArg, GdnDecayBetaDims) {
    if (s.m_rows == 0 or s.hv == 0) return error.InvalidShape;
    const total = std.math.mul(u32, s.m_rows, s.hv) catch return error.InvalidShape;
    const a_str: u64 = if (s.a_stride != 0) blk: {
        if (s.a_stride < s.hv) return error.InvalidShape;
        break :blk s.a_stride;
    } else s.hv;
    const b_end = try op_contract.checkedAddU64(s.b_off, s.hv);
    const b_str: u64 = if (s.b_stride != 0) blk: {
        if (s.b_stride < b_end) return error.InvalidShape;
        break :blk s.b_stride;
    } else b_end;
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
    }),
    .index = indexU32(GdnDecayBetaRoute),
    .dims = validateGdnDecayBetaDims,
};

pub const GdnStockRoute = enum(u8) { bf16, f32 };
pub const GdnStockArg = enum(u8) { q_in, k_in, v_in, g_in, beta_in, state_io, y_out };
pub const GdnStockScalars = struct { m_rows: u32, hk: u32, hv: u32 };

fn validateGdnStockDims(
    _: *const op_contract.Facts(GdnStockArg),
    s: GdnStockScalars,
) op_contract.Error!op_contract.Need(GdnStockArg, void) {
    if (s.m_rows == 0 or s.hk == 0 or s.hv == 0 or (s.hv % s.hk) != 0) return error.InvalidShape;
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

pub const GDN_STOCK_CONTRACT: op_contract.OpContract(GdnStockArg, GdnStockRoute, GdnStockScalars, void) = .{
    .args = .init(.{
        .q_in = roArg(GdnStockRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .k_in = roArg(GdnStockRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .v_in = roArg(GdnStockRoute, Rank.range(1, 4), DT_BF16, .at_least),
        .g_in = roArg(GdnStockRoute, Rank.range(1, 4), DT_F32, .at_least),
        .beta_in = roArg(GdnStockRoute, Rank.range(1, 4), DT_F32, .at_least),
        .state_io = rwArg(GdnStockRoute, Rank.range(1, 4), DT_BF16_F32, .at_least),
        .y_out = woArg(GdnStockRoute, Rank.range(1, 4), DT_BF16, .at_least),
    }),
    .kernels = .init(.{
        .bf16 = &.{fusion_gen.qwen4_gdn_stock_bf16_metal_fn},
        .f32 = &.{fusion_gen.qwen4_gdn_stock_f32_metal_fn},
    }),
    .index = indexU32(GdnStockRoute),
    .dims = validateGdnStockDims,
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
    return .{
        .dims = .{ .grid_x = grid_x },
        .elems = .init(.{
            .src_u32 = 1,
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

    if (xf.shape[0] != 1) return error.InvalidShape;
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
    .index = indexU32(MetalRoute),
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
    .index = indexU32(MetalRoute),
    .dims = validateArgmaxStage2Dims,
};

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

pub const TOPK_FINITE_F32_STAGE1_CONTRACT: op_contract.OpContract(TopKStage1Arg, MetalRoute, TopKStage1Scalars, TopKStage1Dims) = .{
    .args = .init(.{
        .logits = roArg(MetalRoute, Rank.exact(2), DT_F32, .exact),
        .mask = optRoArg(MetalRoute, Rank.range(1, 2), DT_MASK, .at_least),
        .part_val = woArg(MetalRoute, Rank.range(1, 2), DT_F32, .at_least),
        .part_idx = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .nonfinite_flag = rwArg(MetalRoute, Rank.range(1, 2), DT_U32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_topk_finite_f32_stage1_metal_fn} }),
    .index = indexU32(MetalRoute),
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

pub const TOPK_FINITE_F32_STAGE2_CONTRACT: op_contract.OpContract(TopKStage2Arg, MetalRoute, TopKStage2Scalars, void) = .{
    .args = .init(.{
        .part_val = roArg(MetalRoute, Rank.range(1, 2), DT_F32, .at_least),
        .part_idx = roArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
        .out_val = woArg(MetalRoute, Rank.range(1, 2), DT_F32, .at_least),
        .out_idx = woArg(MetalRoute, Rank.range(1, 2), DT_I32, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_topk_finite_f32_stage2_metal_fn} }),
    .index = indexU32(MetalRoute),
    .dims = validateTopKStage2Dims,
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
pub const PleTreeConvAddScalars = struct { w_nodes: u32, ch: u32, k_size: u32 };

fn validatePleTreeConvAddDims(
    _: *const op_contract.Facts(PleTreeConvAddArg),
    s: PleTreeConvAddScalars,
) op_contract.Error!op_contract.Need(PleTreeConvAddArg, void) {
    if (s.w_nodes == 0 or s.ch == 0 or s.k_size == 0 or s.k_size > 8) return error.InvalidShape;
    const w_ch = try op_contract.checkedMulU64(s.w_nodes, s.ch);
    return .{
        .dims = {},
        .elems = .init(.{
            .conv_cat = s.ch,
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
pub const RowGatherBf16Scalars = struct { n_rows: u32, width: u32 };

fn validateRowGatherBf16Dims(
    _: *const op_contract.Facts(RowGatherBf16Arg),
    s: RowGatherBf16Scalars,
) op_contract.Error!op_contract.Need(RowGatherBf16Arg, void) {
    if (s.n_rows == 0 or s.width == 0) return error.InvalidShape;
    return .{
        .dims = {},
        .elems = .init(.{
            .src = s.width,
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
pub const QsaPoolKPrepScalars = struct { n_blocks: u32, ratio: u32, nb_cached: u32, rope_dims: u32, eps: f32, rope_theta: f32 };

fn validateQsaPoolKPrepDims(
    _: *const op_contract.Facts(QsaPoolKPrepArg),
    s: QsaPoolKPrepScalars,
) op_contract.Error!op_contract.Need(QsaPoolKPrepArg, void) {
    if (s.n_blocks == 0 or s.ratio == 0) return error.InvalidShape;
    if (s.rope_dims != 0 and s.rope_dims != 64 and s.rope_dims != 128) return error.InvalidShape;
    if (!std.math.isFinite(s.eps) or !std.math.isFinite(s.rope_theta) or s.rope_theta <= 0.0) return error.InvalidShape;
    const need_in = try op_contract.checkedMulU64(try op_contract.checkedMulU64(s.n_blocks, s.ratio), 128);
    const end_blk = try op_contract.checkedAddU64(s.nb_cached, s.n_blocks);
    const need_out = try op_contract.checkedMulU64(end_blk, 128);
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

    // 1. PleGatherHost (including > 2^32 u64 index rule via .i64)
    {
        const facts: op_contract.Facts(PleGatherHostArg) = .init(.{
            .table = fakeFacts(&.{ 16, 512 }, .uint64, 1),
            .toks = fakeFacts(&.{ 4, 3 }, .uint32, 2),
            .params_i64 = fakeFacts(&.{80}, .int64, 3),
            .out = fakeFacts(&.{ 4, 8, 128 }, .bfloat16, 4),
        });
        const v = try op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .hint4xl_g16_m8, &facts, .{ .total_tokens = 4, .n_heads = 8 });
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_ple_gather_host_hint4xl_metal_fn));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.qwen4_ple_gather_host_bf16_metal_fn)));
        try std.testing.expectError(error.UnvalidatedDispatch, op_contract.checkBind(v.ticket(), wrong_kid));

        // Negative: wrong dtype
        var bad_dt = facts;
        bad_dt.set(.out, fakeFacts(&.{ 4, 8, 128 }, .float32, 4));
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&PLE_GATHER_HOST_CONTRACT, .hint4xl_g16_m8, &bad_dt, .{ .total_tokens = 4, .n_heads = 8 }));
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
        addContract(&ids, &n, DFLASH2_TARGET_TAP_CONTRACT);
        addContract(&ids, &n, MOE_ROUTE_SORT_CONTRACT);
        addContract(&ids, &n, MOE_ROUTER_TOPK_MLX_CONTRACT);
        addContract(&ids, &n, GDN_CONV_QK_NORM_CONTRACT);
        addContract(&ids, &n, GDN_DECAY_BETA_CONTRACT);
        addContract(&ids, &n, GDN_STOCK_CONTRACT);
        addContract(&ids, &n, PLE_GATE_SIG_CONTRACT);
        addContract(&ids, &n, QKVI_SPLIT_CONTRACT);
        addContract(&ids, &n, HINT4L_UNPACK_G16_U64_CONTRACT);
        addContract(&ids, &n, GPU_PREFAULT_PAGES_CONTRACT);
        addContract(&ids, &n, ROPE_INV_FREQ_F32_CONTRACT);
        addContract(&ids, &n, QUANT_BF16_TO_Q4_G64_CONTRACT);
        addContract(&ids, &n, Q4_G64_MOE_DECODE_S1_CONTRACT);
        addContract(&ids, &n, Q4_G64_MOE_DECODE_S2_CONTRACT);
        addContract(&ids, &n, ARGMAX_FINITE_F32_STAGE1_CONTRACT);
        addContract(&ids, &n, ARGMAX_FINITE_F32_STAGE2_CONTRACT);
        addContract(&ids, &n, TOPK_FINITE_F32_STAGE1_CONTRACT);
        addContract(&ids, &n, TOPK_FINITE_F32_STAGE2_CONTRACT);
        addContract(&ids, &n, HINT8_MOE_DECODE_S1_CONTRACT);
        addContract(&ids, &n, HINT8_MOE_DECODE_S2_CONTRACT);
        addContract(&ids, &n, PLE_TREE_CONV_ADD_CONTRACT);
        addContract(&ids, &n, ROW_GATHER_BF16_CONTRACT);
        addContract(&ids, &n, KV_PATH_GATHER_APPEND_CONTRACT);
        addContract(&ids, &n, QSA_POOL_K_PREP_CONTRACT);
        const final_ids = ids;
        break :blk final_ids[0..n].*;
    };

    try std.testing.expectEqual(@as(usize, 40), graphs.GRAPHS.len);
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
