// SPDX-License-Identifier: Apache-2.0
//! Composable Qwen4 Model-Specific Kernel-Group DAG Catalog (`qwen4_model`).
//!
//! Owns ONLY Qwen4-specific kernels (all generic TurboNAX v2 cores live in `davidtai/turbonax`):
//! - Zero-copy GPU PLE n-gram table gather (`PleGatherCore`, 6 graphs:
//!   `{host_toks, device_ids} x {bf16, hint4l_g16, hint4xl_g16_m8}`)
//! - DFlash2 grouped dynamic causal convolution (`Dflash2DynConvCore`, 2 graphs: `stage0`, `stage1`)
//! - DFlash2 fused stage-1 dynamic conv + residual + RMSNorm (`Dflash2DynConvRmsNormCore`, 1 graph)
//! - DFlash2 4-stream HC target tap (`Dflash2TargetTapCore`, 3 graphs: `mean`, `sum`, `stream0`)
//!
//! Every graph compiles via Quicksilver's `quickgroup_fusion` DAG compiler to a zero-overhead
//! Apple Metal 4.0 shader (`mlx_safe` math mode matching Qwen4 0.2.1 `MTLMathModeSafe`).

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GraphEntry = struct {
    graph: tree.Graph,
    math_mode: []const u8 = "mlx_safe",
    /// Header that the graph's own headers use, emitted in front of them.
    base_header: ?[]const u8 = null,
};

const TURBONAX_OQ4E_PREP_HDR = "qsa/qsa_oq4e_attn_decode_core.qkh.hpp";
const TURBONAX_ROW_EXACT_QMV_HDR = "nax_bf16/nax_bf16_row_exact_qmv_core.qkh.hpp";

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .int32, .uint32, .int64, .uint64 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16 };

const ALL_VT: c.ValueTypeSet = .{
    .dtypes = &ALL_DTYPES,
    .quants = &ALL_QUANTS,
};

const ALL_ADDR: c.AddrSpaceSet = .{
    .device_global = true,
    .constant = true,
    .threadgroup = false,
};

const ALL_DOMAINS: c.IndexDomainSet = .{
    .element = true,
    .row = true,
    .col = true,
    .block = true,
    .group = true,
    .tile = true,
    .flat_param = true,
    .indexed_list = true,
    .mask = false,
    .stencil_state = false,
};

const CONSTRAINTS_8: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 8,
};

const CONSTRAINTS_10: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 10,
};

const CONSTRAINTS_12: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 12,
};

const CONSTRAINTS_16: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 16,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_I64: c.ValueType = .{ .dtype = .int64 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };

const TILE_1D = [_]c.TileShape{
    .{ .m = 1, .n = 32, .k = 1 },
    .{ .m = 1, .n = 256, .k = 1 },
};

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const CTX_COL_ONLY: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const CTX_ROW_COL_LEN: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = false,
};

const CTX_KV_PATH_GATHER: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = true,
};

const CTX_FULL: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = true,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

fn makeRefFn(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

// ── 1. Zero-Copy GPU PLE N-Gram Table Gather (`PleGatherCore`, 6 graphs) ─────

pub const node_ple_host_toks_loader: tree.KernelNode = tree.KernelNode.init(
    "ple_host_toks_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "toks", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PleHostToksHashLoader",
        .cpp_header = "qwen4_model/ple_gather.qkh.hpp",
    },
    makeRefFn("ple_host_toks_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ple_device_ids_loader: tree.KernelNode = tree.KernelNode.init(
    "ple_device_ids_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ids_2d", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "prev_hist", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PleDeviceIdsHashLoader",
        .cpp_header = "qwen4_model/ple_gather.qkh.hpp",
    },
    makeRefFn("ple_device_ids_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makePleStoreNode(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_1D,
            .type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            },
            .needs_context = CTX_COL_ONLY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = sym,
            .cpp_header = "qwen4_model/ple_gather.qkh.hpp",
        },
        makeRefFn(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_ple_decode_bf16_store = makePleStoreNode("ple_decode_bf16_store", "PleDecodeBf16Store");
pub const node_ple_decode_hint4l_store = makePleStoreNode("ple_decode_hint4l_store", "PleDecodeHint4lG16Store");
pub const node_ple_decode_hint4xl_store = makePleStoreNode("ple_decode_hint4xl_store", "PleDecodeHint4xlG16M8Store");
pub const node_ple_decode_q4_g32_store = makePleStoreNode("ple_decode_q4_g32_store", "PleDecodeQ4G32Store");
pub const node_ple_decode_hint4v2_s16d16_store = makePleStoreNode("ple_decode_hint4v2_s16d16_store", "PleDecodeHint4v2S16D16Store");

const PLE_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "table", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "params_i64", .spec = .{ .buffer_ro = .{ .value_type = VT_I64, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
};

fn makePleGraph(
    comptime id: []const u8,
    comptime in_vt: c.ValueType,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = in_vt, .out = VT_U32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &PLE_ROOT_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "PleGatherCore",
                    .cpp_header = "qwen4_model/ple_gather.qkh.hpp",
                },
                CONSTRAINTS_8,
                0,
                makeRefFn("ple_gather_core"),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                .{
                    .in = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = in_vt, .out = in_vt }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_qwen4_ple_gather_host_bf16 = makePleGraph("qwen4_ple_gather_host_bf16", VT_U32, &node_ple_host_toks_loader, &node_ple_decode_bf16_store);
pub const graph_qwen4_ple_gather_host_hint4l = makePleGraph("qwen4_ple_gather_host_hint4l", VT_U32, &node_ple_host_toks_loader, &node_ple_decode_hint4l_store);
pub const graph_qwen4_ple_gather_host_hint4xl = makePleGraph("qwen4_ple_gather_host_hint4xl", VT_U32, &node_ple_host_toks_loader, &node_ple_decode_hint4xl_store);
pub const graph_qwen4_ple_gather_host_q4_g32 = makePleGraph("qwen4_ple_gather_host_q4_g32", VT_U32, &node_ple_host_toks_loader, &node_ple_decode_q4_g32_store);
pub const graph_qwen4_ple_gather_host_hint4v2_s16d16 = makePleGraph("qwen4_ple_gather_host_hint4v2_s16d16", VT_U32, &node_ple_host_toks_loader, &node_ple_decode_hint4v2_s16d16_store);
pub const graph_qwen4_ple_gather_dev_bf16 = makePleGraph("qwen4_ple_gather_dev_bf16", VT_I32, &node_ple_device_ids_loader, &node_ple_decode_bf16_store);
pub const graph_qwen4_ple_gather_dev_hint4l = makePleGraph("qwen4_ple_gather_dev_hint4l", VT_I32, &node_ple_device_ids_loader, &node_ple_decode_hint4l_store);
pub const graph_qwen4_ple_gather_dev_hint4xl = makePleGraph("qwen4_ple_gather_dev_hint4xl", VT_I32, &node_ple_device_ids_loader, &node_ple_decode_hint4xl_store);
pub const graph_qwen4_ple_gather_dev_q4_g32 = makePleGraph("qwen4_ple_gather_dev_q4_g32", VT_I32, &node_ple_device_ids_loader, &node_ple_decode_q4_g32_store);
pub const graph_qwen4_ple_gather_dev_hint4v2_s16d16 = makePleGraph("qwen4_ple_gather_dev_hint4v2_s16d16", VT_I32, &node_ple_device_ids_loader, &node_ple_decode_hint4v2_s16d16_store);

// ── 2. DFlash2 Grouped Dynamic Conv & Fused RMSNorm (3 graphs) ───────────────

pub const node_dflash2_zero_acc_loader: tree.KernelNode = tree.KernelNode.init(
    "dflash2_zero_acc_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Dflash2ZeroAccLoader",
        .cpp_header = "qwen4_model/dflash2_dyn_conv.qkh.hpp",
    },
    makeRefFn("dflash2_zero_acc_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_dflash2_res_acc_loader: tree.KernelNode = tree.KernelNode.init(
    "dflash2_res_acc_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "res", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Dflash2ResAccLoader",
        .cpp_header = "qwen4_model/dflash2_dyn_conv.qkh.hpp",
    },
    makeRefFn("dflash2_res_acc_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_dflash2_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "dflash2_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Dflash2Bf16Store",
        .cpp_header = "qwen4_model/dflash2_dyn_conv.qkh.hpp",
    },
    makeRefFn("dflash2_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_dflash2_res_rmsnorm_store: tree.KernelNode = tree.KernelNode.init(
    "dflash2_res_rmsnorm_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "res_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "norm_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Dflash2ResRmsNormStore",
        .cpp_header = "qwen4_model/dflash2_dyn_conv.qkh.hpp",
    },
    makeRefFn("dflash2_res_rmsnorm_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const DYN_CONV_OPERANDS = [_]c.OperandDecl{
    .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "base_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "dyn_flat", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "b_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "lb_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "h_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "ks_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "gs_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "stage", .spec = .scalar_u32, .required = true },
};

const DYN_CONV_RMSNORM_OPERANDS = [_]c.OperandDecl{
    .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "base_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "dyn_flat", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "b_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "lb_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "h_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "ks_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "gs_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
};

fn makeDynConvGraph(
    comptime id: []const u8,
    comptime in_vt: c.ValueType,
    comptime in_node: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &DYN_CONV_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "Dflash2DynConvCore",
                    .cpp_header = "qwen4_model/dflash2_dyn_conv.qkh.hpp",
                },
                CONSTRAINTS_8,
                0,
                makeRefFn("dflash2_dyn_conv_core"),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = &node_dflash2_bf16_store },
                .{
                    .in = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_qwen4_dflash2_dyn_conv_stage0 = makeDynConvGraph("qwen4_dflash2_dyn_conv_stage0", VT_F32, &node_dflash2_zero_acc_loader);
pub const graph_qwen4_dflash2_dyn_conv_stage1 = makeDynConvGraph("qwen4_dflash2_dyn_conv_stage1", VT_BF16, &node_dflash2_res_acc_loader);

pub const node_dflash2_res_acc_ragged_loader: tree.KernelNode = tree.KernelNode.init(
    "dflash2_res_acc_ragged_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "res", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "req_table", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Dflash2ResAccRaggedLoader",
        .cpp_header = "qwen4_model/dflash2_dyn_conv.qkh.hpp",
    },
    makeRefFn("dflash2_res_acc_ragged_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_dflash2_dyn_conv_rmsnorm: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_dflash2_dyn_conv_rmsnorm",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &DYN_CONV_RMSNORM_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Dflash2DynConvRmsNormCore",
                .cpp_header = "qwen4_model/dflash2_dyn_conv.qkh.hpp",
            },
            CONSTRAINTS_8,
            160, // 32 * f32 local_sums (128 B) + f32 local_inv_mean (aligned to 160 B)
            makeRefFn("dflash2_dyn_conv_rmsnorm_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_dflash2_res_acc_loader, .store = &node_dflash2_res_rmsnorm_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{
                        .{ .in = VT_BF16, .out = VT_F32 },
                        .{ .in = VT_F32, .out = VT_F32 },
                    },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const graph_qwen4_dflash2_dyn_conv_rmsnorm_ragged: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_dflash2_dyn_conv_rmsnorm_ragged",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &DYN_CONV_RMSNORM_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Dflash2DynConvRmsNormCore",
                .cpp_header = "qwen4_model/dflash2_dyn_conv.qkh.hpp",
            },
            CONSTRAINTS_10,
            160,
            makeRefFn("dflash2_dyn_conv_rmsnorm_ragged_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_dflash2_res_acc_ragged_loader, .store = &node_dflash2_res_rmsnorm_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{
                        .{ .in = VT_BF16, .out = VT_F32 },
                        .{ .in = VT_F32, .out = VT_F32 },
                    },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 3. DFlash2 4-Stream HC Target Tap (`Dflash2TargetTapCore`, 3 graphs) ─────

fn makeTapLoaderNode(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_1D,
            .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "h_streams", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                .{ .name = "hc_count", .spec = .scalar_u32, .required = true },
                .{ .name = "h_dim", .spec = .scalar_u32, .required = true },
            },
            .needs_context = CTX_ROW_COL_LEN,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = sym,
            .cpp_header = "qwen4_model/dflash2_target_tap.qkh.hpp",
        },
        makeRefFn(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_hc_tap_mean_loader = makeTapLoaderNode("hc_tap_mean_loader", "HcTapMeanLoader");
pub const node_hc_tap_sum_loader = makeTapLoaderNode("hc_tap_sum_loader", "HcTapSumLoader");
pub const node_hc_tap_stream0_loader = makeTapLoaderNode("hc_tap_stream0_loader", "HcTapStream0Loader");

pub const node_dflash2_tap_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "dflash2_tap_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "tap_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "num_taps", .spec = .scalar_u32, .required = true },
            .{ .name = "tap_idx", .spec = .scalar_u32, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Dflash2TapStoreBf16",
        .cpp_header = "qwen4_model/dflash2_target_tap.qkh.hpp",
    },
    makeRefFn("dflash2_tap_store_bf16"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const TAP_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
};

fn makeTargetTapGraph(comptime id: []const u8, comptime in_node: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &TAP_ROOT_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "Dflash2TargetTapCore",
                    .cpp_header = "qwen4_model/dflash2_target_tap.qkh.hpp",
                },
                CONSTRAINTS_8,
                0,
                makeRefFn("dflash2_target_tap_core"),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = &node_dflash2_tap_store_bf16 },
                .{
                    .in = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_qwen4_dflash2_target_tap_mean = makeTargetTapGraph("qwen4_dflash2_target_tap_mean", &node_hc_tap_mean_loader);
pub const graph_qwen4_dflash2_target_tap_sum = makeTargetTapGraph("qwen4_dflash2_target_tap_sum", &node_hc_tap_sum_loader);
pub const graph_qwen4_dflash2_target_tap_stream0 = makeTargetTapGraph("qwen4_dflash2_target_tap_stream0", &node_hc_tap_stream0_loader);

// ── 4. Deterministic Single-TG MoE Routing CSR Sort (`MoeRouteSortCore`, 2 graphs) ─

fn makeMoeScoreLoaderNode(comptime id: []const u8, comptime sym: []const u8, comptime vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILE_1D,
            .type_pairs = &.{.{ .in = vt, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "r_scores", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            },
            .needs_context = CTX_COL_ONLY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = sym,
            .cpp_header = "qwen4_model/moe_route_sort.qkh.hpp",
        },
        makeRefFn(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_moe_score_bf16_loader = makeMoeScoreLoaderNode("moe_score_bf16_loader", "MoeScoreBf16Loader", VT_BF16);
pub const node_moe_score_f32_loader = makeMoeScoreLoaderNode("moe_score_f32_loader", "MoeScoreF32Loader", VT_F32);

pub const node_moe_route_csr_u32_store: tree.KernelNode = tree.KernelNode.init(
    "moe_route_csr_u32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "expert_offsets", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "token_indices", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MoeRouteCsrU32Store",
        .cpp_header = "qwen4_model/moe_route_sort.qkh.hpp",
    },
    makeRefFn("moe_route_csr_u32_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_route_csr_store: tree.KernelNode = tree.KernelNode.init(
    "moe_route_csr_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "sorted_weights", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MoeRouteCsrStore",
        .cpp_header = "qwen4_model/moe_route_sort.qkh.hpp",
    },
    makeRefFn("moe_route_csr_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_moe_route_csr_u32_store,
);

const MOE_SORT_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "r_inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "m_tokens", .spec = .scalar_u32, .required = true },
    .{ .name = "topk", .spec = .scalar_u32, .required = true },
    .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
};

fn makeMoeRouteSortGraph(comptime id: []const u8, comptime in_node: *const tree.KernelNode, comptime in_vt: c.ValueType) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &MOE_SORT_ROOT_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "MoeRouteSortCore",
                    .cpp_header = "qwen4_model/moe_route_sort.qkh.hpp",
                },
                CONSTRAINTS_8,
                18448,
                makeRefFn("moe_route_sort_core"),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = &node_moe_route_csr_store },
                .{
                    .in = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_U32 } },
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_qwen4_moe_route_sort_bf16 = makeMoeRouteSortGraph("qwen4_moe_route_sort_bf16", &node_moe_score_bf16_loader, VT_BF16);
pub const graph_qwen4_moe_route_sort_f32 = makeMoeRouteSortGraph("qwen4_moe_route_sort_f32", &node_moe_score_f32_loader, VT_F32);

// ── 4b. MoE routing with stock MLX's softmax, tie order and scores (`MoeRouterTopkMlxCore`) ──

pub const node_moe_router_logits_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "moe_router_logits_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MoeRouterLogitsBf16Loader",
        .cpp_header = "qwen4_model/moe_router_topk_mlx.qkh.hpp",
    },
    makeRefFn("moe_router_logits_bf16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_router_inds_u32_store: tree.KernelNode = tree.KernelNode.init(
    "moe_router_inds_u32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inds", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MoeRouterIndsU32Store",
        .cpp_header = "qwen4_model/moe_router_topk_mlx.qkh.hpp",
    },
    makeRefFn("moe_router_inds_u32_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_router_scores_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "moe_router_scores_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scores", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MoeRouterScoresBf16Store",
        .cpp_header = "qwen4_model/moe_router_topk_mlx.qkh.hpp",
    },
    makeRefFn("moe_router_scores_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_moe_router_inds_u32_store,
);

pub const graph_qwen4_moe_router_topk_mlx_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_moe_router_topk_mlx_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "topk", .spec = .scalar_u32, .required = true },
                    .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "MoeRouterTopkMlxCore",
                .cpp_header = "qwen4_model/moe_router_topk_mlx.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("moe_router_topk_mlx_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_moe_router_logits_bf16_loader, .store = &node_moe_router_scores_bf16_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_BF16 }, .{ .in = VT_BF16, .out = VT_U32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 5. Fused GDN Pre-Recurrence Prep (`GdnConvQkNormCore` & `GdnDecayBetaCore`) ──

pub const node_gdn_qkv_input_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_qkv_input_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "qkv_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnQkvInputLoader",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_qkv_input_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_qkv_split_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_qkv_split_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "conv_state_io", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "q_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "k_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "v_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_FULL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnQkvSplitStore",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_qkv_split_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const GDN_CONV_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "conv_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "hk", .spec = .scalar_u32, .required = true },
    .{ .name = "hv", .spec = .scalar_u32, .required = true },
    .{ .name = "dk", .spec = .scalar_u32, .required = true },
    .{ .name = "conv_k", .spec = .scalar_u32, .required = true },
    .{ .name = "eps", .spec = .scalar_f32, .required = true },
    .{ .name = "qkv_stride", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_gdn_conv_qk_norm_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_gdn_conv_qk_norm_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &GDN_CONV_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "GdnConvQkNormCore",
                .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
            },
            CONSTRAINTS_8,
            16,
            makeRefFn("gdn_conv_qk_norm_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_gdn_qkv_input_loader, .store = &node_gdn_qkv_split_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{
                        .{ .in = VT_BF16, .out = VT_F32 },
                        .{ .in = VT_F32, .out = VT_F32 },
                    },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_gdn_ab_input_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_ab_input_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "a_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "a_log", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "dt_bias", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnAbInputLoader",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_ab_input_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_ab_linear_input_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_ab_linear_input_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "a_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "a_log", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "dt_bias", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnAbLinearInputLoader",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_ab_linear_input_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_ab_f32_gate_input_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_ab_f32_gate_input_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "a_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "a_log", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "dt_bias", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnAbF32GateInputLoader",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_ab_f32_gate_input_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_decay_beta_store: tree.KernelNode = tree.KernelNode.init(
    "gdn_decay_beta_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "b_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "g_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "beta_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_FULL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnDecayBetaStore",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_decay_beta_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const GDN_DECAY_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "hv", .spec = .scalar_u32, .required = true },
    .{ .name = "a_stride", .spec = .scalar_u32, .required = true },
    .{ .name = "b_stride", .spec = .scalar_u32, .required = true },
    .{ .name = "b_off", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_gdn_decay_beta_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_gdn_decay_beta_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &GDN_DECAY_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "GdnDecayBetaCore",
                .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("gdn_decay_beta_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_gdn_ab_input_loader, .store = &node_gdn_decay_beta_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{
                        .{ .in = VT_BF16, .out = VT_F32 },
                        .{ .in = VT_F32, .out = VT_F32 },
                    },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const graph_qwen4_gdn_decay_beta_linear_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_gdn_decay_beta_linear_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &GDN_DECAY_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "GdnDecayBetaCore",
                .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("gdn_decay_beta_linear_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_gdn_ab_linear_input_loader, .store = &node_gdn_decay_beta_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{
                        .{ .in = VT_BF16, .out = VT_F32 },
                        .{ .in = VT_F32, .out = VT_F32 },
                    },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const graph_qwen4_gdn_decay_beta_f32_gate_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_gdn_decay_beta_f32_gate_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &GDN_DECAY_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "GdnDecayBetaCore",
                .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("gdn_decay_beta_f32_gate_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_gdn_ab_f32_gate_input_loader, .store = &node_gdn_decay_beta_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{
                        .{ .in = VT_BF16, .out = VT_F32 },
                        .{ .in = VT_F32, .out = VT_F32 },
                    },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_gdn_stock_g_loader: tree.KernelNode = tree.KernelNode.init(
    "gdn_stock_g_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "g_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "beta_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnStockGLoader",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_stock_g_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_stock_y_store_epilogue: tree.KernelNode = tree.KernelNode.init(
    "gdn_stock_y_store_epilogue",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_FULL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnStockYStore",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_stock_y_store_epilogue"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_stock_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "gdn_stock_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "state_io", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_FULL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnStockYStore",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_stock_store_bf16"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gdn_stock_store_f32: tree.KernelNode = tree.KernelNode.init(
    "gdn_stock_store_f32",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "state_io", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_FULL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GdnStockStateF32Store",
        .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
    },
    makeRefFn("gdn_stock_store_f32"),
    METAL_ONLY_BACKEND,
    null,
    &node_gdn_stock_y_store_epilogue,
);

const GDN_STOCK_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "q_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "k_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "v_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "hk", .spec = .scalar_u32, .required = true },
    .{ .name = "hv", .spec = .scalar_u32, .required = true },
};

fn makeGdnStockGraph(comptime id: []const u8, comptime store_node: *const tree.KernelNode) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &GDN_STOCK_ROOT_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "GdnStockLinearCore",
                    .cpp_header = "qwen4_model/gdn_prep.qkh.hpp",
                },
                CONSTRAINTS_8,
                0,
                makeRefFn(id),
                METAL_ONLY_BACKEND,
                .{ .in = &node_gdn_stock_g_loader, .store = store_node },
                .{
                    .in = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_BF16 }, .{ .in = VT_F32, .out = VT_F32 } },
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_qwen4_gdn_stock_bf16: tree.Graph = makeGdnStockGraph("qwen4_gdn_stock_bf16", &node_gdn_stock_store_bf16);
pub const graph_qwen4_gdn_stock_f32: tree.Graph = makeGdnStockGraph("qwen4_gdn_stock_f32", &node_gdn_stock_store_f32);

// ── 6. Qwen4 PLE Signed-Sqrt-Sigmoid Gate (`PleGateSigCore`, 1 graph) ────────

pub const node_ple_gate_sig_loader: tree.KernelNode = tree.KernelNode.init(
    "ple_gate_sig_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "gate_sum", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PleGateSigInputLoader",
        .cpp_header = "qwen4_model/ple_gate_sig.qkh.hpp",
    },
    makeRefFn("ple_gate_sig_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ple_gate_sig_store: tree.KernelNode = tree.KernelNode.init(
    "ple_gate_sig_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "g_sig_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PleGateSigStore",
        .cpp_header = "qwen4_model/ple_gate_sig.qkh.hpp",
    },
    makeRefFn("ple_gate_sig_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const PLE_GATE_SIG_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "count", .spec = .scalar_u32, .required = true },
    .{ .name = "inv_sqrt_h", .spec = .scalar_f32, .required = true },
};

pub const graph_qwen4_ple_gate_sig_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_ple_gate_sig_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &PLE_GATE_SIG_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "PleGateSigCore",
                .cpp_header = "qwen4_model/ple_gate_sig.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("ple_gate_sig_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_ple_gate_sig_loader, .store = &node_ple_gate_sig_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{
                        .{ .in = VT_BF16, .out = VT_F32 },
                        .{ .in = VT_F32, .out = VT_F32 },
                    },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 6b. Qwen4 Branching-Tree PLE Dilated Conv + SiLU + Residual Add (1 graph) ─

pub const node_ple_bf16_silu: tree.KernelNode = tree.KernelNode.init(
    "ple_bf16_silu",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = CTX_FULL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PleBf16SiluActHook",
        .cpp_header = "qwen4_model/ple_tree_conv_add.qkh.hpp",
    },
    makeRefFn("ple_bf16_silu"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ple_tree_conv_loader: tree.KernelNode = tree.KernelNode.init(
    "ple_tree_conv_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "conv_cat", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "conv_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "tap_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "k_size", .spec = .scalar_u32, .required = true },
        },
        .needs_context = CTX_FULL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PleTreeConvTapDotLoader",
        .cpp_header = "qwen4_model/ple_tree_conv_add.qkh.hpp",
    },
    makeRefFn("ple_tree_conv_loader"),
    METAL_ONLY_BACKEND,
    null,
    &node_ple_bf16_silu,
);

pub const node_ple_tree_conv_store: tree.KernelNode = tree.KernelNode.init(
    "ple_tree_conv_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "gv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "stream_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_FULL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PleTreeConvResidualStore",
        .cpp_header = "qwen4_model/ple_tree_conv_add.qkh.hpp",
    },
    makeRefFn("ple_tree_conv_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const PLE_TREE_CONV_ADD_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "w_nodes", .spec = .scalar_u32, .required = true },
    .{ .name = "ch", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_ple_tree_conv_add_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_ple_tree_conv_add_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &PLE_TREE_CONV_ADD_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "PleTreeConvAddCore",
                .cpp_header = "qwen4_model/ple_tree_conv_add.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("ple_tree_conv_add_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_ple_tree_conv_loader, .store = &node_ple_tree_conv_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{
                        .{ .in = VT_BF16, .out = VT_F32 },
                        .{ .in = VT_F32, .out = VT_F32 },
                    },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 7. Single-Pass Vectorized Joined Q/K/V/IdxQK Split (`QkviSplitCore`) ─────

pub const node_qkvi_split_loader: tree.KernelNode = tree.KernelNode.init(
    "qkvi_split_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "qkvi", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "QkviSplitInputLoader",
        .cpp_header = "qwen4_model/qkvi_split.qkh.hpp",
    },
    makeRefFn("qkvi_split_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qkvi_split_store: tree.KernelNode = tree.KernelNode.init(
    "qkvi_split_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_raw", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "q_gate", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "k_raw", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "v_raw", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "qsa_qk_raw", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "qsa_k_raw", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "QkviSplitStore",
        .cpp_header = "qwen4_model/qkvi_split.qkh.hpp",
    },
    makeRefFn("qkvi_split_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const QKVI_SPLIT_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_qkvi_split_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_qkvi_split_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &QKVI_SPLIT_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "QkviSplitCore",
                .cpp_header = "qwen4_model/qkvi_split.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("qkvi_split_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qkvi_split_loader, .store = &node_qkvi_split_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 8. HINT4L G16-U64 -> INT8 Load-Time Unpack (1) ───────────────────────────

pub const node_hint4l_unpack_g16_u64_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4l_unpack_g16_u64_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_pack", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "m_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Hint4lUnpackG16U64Loader",
        .cpp_header = "qwen4_model/hint4l_unpack_g16_u64.qkh.hpp",
    },
    makeRefFn("hint4l_unpack_g16_u64_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint4l_unpack_g16_u64_store: tree.KernelNode = tree.KernelNode.init(
    "hint4l_unpack_g16_u64_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_out", .spec = .{ .buffer_wo = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Hint4lUnpackG16U64Store",
        .cpp_header = "qwen4_model/hint4l_unpack_g16_u64.qkh.hpp",
    },
    makeRefFn("hint4l_unpack_g16_u64_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const HINT4L_UNPACK_G16_U64_OPERANDS = [_]c.OperandDecl{
    .{ .name = "total_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "grid_blocks", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_hint4l_unpack_g16_u64: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_hint4l_unpack_g16_u64",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_U8, .out = VT_I8 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &HINT4L_UNPACK_G16_U64_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Hint4lUnpackG16U64Core",
                .cpp_header = "qwen4_model/hint4l_unpack_g16_u64.qkh.hpp",
            },
            CONSTRAINTS_8,
            8192,
            makeRefFn("hint4l_unpack_g16_u64_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_hint4l_unpack_g16_u64_loader, .store = &node_hint4l_unpack_g16_u64_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 9. GPU 16 KiB Page-Table Prefault (`GpuPrefaultPagesCore`) ──────────────

pub const node_gpu_prefault_pages_loader: tree.KernelNode = tree.KernelNode.init(
    "gpu_prefault_pages_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "src_u32", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GpuPrefaultPagesLoader",
        .cpp_header = "qwen4_model/gpu_prefault_pages.qkh.hpp",
    },
    makeRefFn("gpu_prefault_pages_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gpu_prefault_pages_store: tree.KernelNode = tree.KernelNode.init(
    "gpu_prefault_pages_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_sink", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GpuPrefaultPagesStore",
        .cpp_header = "qwen4_model/gpu_prefault_pages.qkh.hpp",
    },
    makeRefFn("gpu_prefault_pages_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const GPU_PREFAULT_PAGES_OPERANDS = [_]c.OperandDecl{
    .{ .name = "num_pages", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_gpu_prefault_pages_u32: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_gpu_prefault_pages_u32",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &GPU_PREFAULT_PAGES_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "GpuPrefaultPagesCore",
                .cpp_header = "qwen4_model/gpu_prefault_pages.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("gpu_prefault_pages_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_gpu_prefault_pages_loader, .store = &node_gpu_prefault_pages_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_gpu_write_touch_pages_loader: tree.KernelNode = tree.KernelNode.init(
    "gpu_write_touch_pages_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GpuWriteTouchPagesLoader",
        .cpp_header = "qwen4_model/gpu_prefault_pages.qkh.hpp",
    },
    makeRefFn("gpu_write_touch_pages_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gpu_write_touch_pages_store: tree.KernelNode = tree.KernelNode.init(
    "gpu_write_touch_pages_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "dst_u32", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GpuWriteTouchPagesStore",
        .cpp_header = "qwen4_model/gpu_prefault_pages.qkh.hpp",
    },
    makeRefFn("gpu_write_touch_pages_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_gpu_write_touch_pages_u32: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_gpu_write_touch_pages_u32",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &GPU_PREFAULT_PAGES_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "GpuWriteTouchPagesCore",
                .cpp_header = "qwen4_model/gpu_prefault_pages.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("gpu_write_touch_pages_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_gpu_write_touch_pages_loader, .store = &node_gpu_write_touch_pages_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 10. Load-Time BF16 -> Affine Q4-G64 Quantizer (`QuantBf16ToQ4G64Core`) ──

pub const node_quant_bf16_to_q4_g64_loader: tree.KernelNode = tree.KernelNode.init(
    "quant_bf16_to_q4_g64_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "QuantBf16ToQ4G64Loader",
        .cpp_header = "qwen4_model/quant_bf16_to_q4_g64.qkh.hpp",
    },
    makeRefFn("quant_bf16_to_q4_g64_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_quant_bf16_to_q4_g64_sb_store: tree.KernelNode = tree.KernelNode.init(
    "quant_bf16_to_q4_g64_sb_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scales", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "biases", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "QuantBf16ToQ4G64SbStore",
        .cpp_header = "qwen4_model/quant_bf16_to_q4_g64.qkh.hpp",
    },
    makeRefFn("quant_bf16_to_q4_g64_sb_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_quant_bf16_to_q4_g64_store: tree.KernelNode = tree.KernelNode.init(
    "quant_bf16_to_q4_g64_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_q", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "QuantBf16ToQ4G64Store",
        .cpp_header = "qwen4_model/quant_bf16_to_q4_g64.qkh.hpp",
    },
    makeRefFn("quant_bf16_to_q4_g64_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_quant_bf16_to_q4_g64_sb_store,
);

const QUANT_BF16_TO_Q4_G64_OPERANDS = [_]c.OperandDecl{
    .{ .name = "total_groups", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_quant_bf16_to_q4_g64: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_quant_bf16_to_q4_g64",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &QUANT_BF16_TO_Q4_G64_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "QuantBf16ToQ4G64Core",
                .cpp_header = "qwen4_model/quant_bf16_to_q4_g64.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("quant_bf16_to_q4_g64_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_quant_bf16_to_q4_g64_loader, .store = &node_quant_bf16_to_q4_g64_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{ .{ .in = VT_U32, .out = VT_U32 }, .{ .in = VT_U32, .out = VT_BF16 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 11. Affine Q4-G64 M=1 MoE Decode (Stage 1 SwiGLU & Stage 2 Sum+Shared) ──

pub const node_q4_g64_moe_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "q4_g64_moe_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "scales", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "biases", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q4G64MoeS1Loader",
        .cpp_header = "qwen4_model/q4_g64_moe_decode.qkh.hpp",
    },
    makeRefFn("q4_g64_moe_s1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_q4_g64_moe_s1_store: tree.KernelNode = tree.KernelNode.init(
    "q4_g64_moe_s1_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "act_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q4G64MoeS1SwigluStore",
        .cpp_header = "qwen4_model/q4_g64_moe_decode.qkh.hpp",
    },
    makeRefFn("q4_g64_moe_s1_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const Q4_G64_MOE_S1_OPERANDS = [_]c.OperandDecl{
    .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "e_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "i_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "h_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "topk", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_q4_g64_moe_decode_s1_swiglu: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_q4_g64_moe_decode_s1_swiglu",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &Q4_G64_MOE_S1_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Q4G64MoeDecodeS1SwigluCore",
                .cpp_header = "qwen4_model/q4_g64_moe_decode.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("q4_g64_moe_decode_s1_swiglu_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_q4_g64_moe_s1_loader, .store = &node_q4_g64_moe_s1_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ).withFnConstParams(&.{ "e_dim", "i_dim", "h_dim", "topk" }),
    },
};

pub const node_q4_g64_moe_s2_loader: tree.KernelNode = tree.KernelNode.init(
    "q4_g64_moe_s2_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "act_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "scales", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "biases", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q4G64MoeS2Loader",
        .cpp_header = "qwen4_model/q4_g64_moe_decode.qkh.hpp",
    },
    makeRefFn("q4_g64_moe_s2_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_q4_g64_moe_s2_store: tree.KernelNode = tree.KernelNode.init(
    "q4_g64_moe_s2_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "sh_down", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "sg_logit", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q4G64MoeS2SharedStore",
        .cpp_header = "qwen4_model/q4_g64_moe_decode.qkh.hpp",
    },
    makeRefFn("q4_g64_moe_s2_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const Q4_G64_MOE_S2_OPERANDS = [_]c.OperandDecl{
    .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "e_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "h_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "i_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "topk", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_q4_g64_moe_decode_s2_sum_shared: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_q4_g64_moe_decode_s2_sum_shared",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &Q4_G64_MOE_S2_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Q4G64MoeDecodeS2SumSharedCore",
                .cpp_header = "qwen4_model/q4_g64_moe_decode.qkh.hpp",
            },
            CONSTRAINTS_10,
            0,
            makeRefFn("q4_g64_moe_decode_s2_sum_shared_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_q4_g64_moe_s2_loader, .store = &node_q4_g64_moe_s2_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
            },
        ).withFnConstParams(&.{ "e_dim", "h_dim", "i_dim", "topk" }),
    },
};

// ── 12. Two-Stage Deterministic F32 Argmax + Non-Finite Detector (2 graphs) ─

pub const node_argmax_finite_f32_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "argmax_finite_f32_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mask", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ArgmaxFiniteF32Stage1Loader",
        .cpp_header = "qwen4_model/argmax_finite_f32.qkh.hpp",
    },
    makeRefFn("argmax_finite_f32_s1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_argmax_finite_f32_s1_flag_store: tree.KernelNode = tree.KernelNode.init(
    "argmax_finite_f32_s1_flag_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "nonfinite_flag", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ArgmaxFiniteF32Stage1FlagStore",
        .cpp_header = "qwen4_model/argmax_finite_f32.qkh.hpp",
    },
    makeRefFn("argmax_finite_f32_s1_flag_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_argmax_finite_f32_s1_idx_store: tree.KernelNode = tree.KernelNode.init(
    "argmax_finite_f32_s1_idx_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "part_idx", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ArgmaxFiniteF32Stage1IdxStore",
        .cpp_header = "qwen4_model/argmax_finite_f32.qkh.hpp",
    },
    makeRefFn("argmax_finite_f32_s1_idx_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_argmax_finite_f32_s1_flag_store,
);

const ARGMAX_FINITE_S1_OPERANDS = [_]c.OperandDecl{
    .{ .name = "part_val", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "vocab", .spec = .scalar_u32, .required = true },
    .{ .name = "has_mask", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_argmax_finite_f32_stage1: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_argmax_finite_f32_stage1",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &ARGMAX_FINITE_S1_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "ArgmaxFiniteF32Stage1Core",
                .cpp_header = "qwen4_model/argmax_finite_f32.qkh.hpp",
            },
            CONSTRAINTS_8,
            96, // s_val[8] (32 B) + s_idx[8] (32 B) + s_bad[8] (32 B)
            makeRefFn("argmax_finite_f32_stage1_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_argmax_finite_f32_s1_loader, .store = &node_argmax_finite_f32_s1_idx_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_I32 }, .{ .in = VT_I32, .out = VT_U32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_argmax_finite_f32_s2_loader: tree.KernelNode = tree.KernelNode.init(
    "argmax_finite_f32_s2_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "part_val", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "part_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ArgmaxFiniteF32Stage2Loader",
        .cpp_header = "qwen4_model/argmax_finite_f32.qkh.hpp",
    },
    makeRefFn("argmax_finite_f32_s2_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_argmax_finite_f32_s2_store: tree.KernelNode = tree.KernelNode.init(
    "argmax_finite_f32_s2_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_ids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ArgmaxFiniteF32Stage2Store",
        .cpp_header = "qwen4_model/argmax_finite_f32.qkh.hpp",
    },
    makeRefFn("argmax_finite_f32_s2_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const ARGMAX_FINITE_S2_OPERANDS = [_]c.OperandDecl{
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "dst_offset", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_argmax_finite_f32_stage2: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_argmax_finite_f32_stage2",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &ARGMAX_FINITE_S2_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "ArgmaxFiniteF32Stage2Core",
                .cpp_header = "qwen4_model/argmax_finite_f32.qkh.hpp",
            },
            CONSTRAINTS_8,
            16, // s_val[2] (8 B) + s_idx[2] (8 B)
            makeRefFn("argmax_finite_f32_stage2_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_argmax_finite_f32_s2_loader, .store = &node_argmax_finite_f32_s2_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{ .{ .in = VT_I32, .out = VT_I32 }, .{ .in = VT_I32, .out = VT_U32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 12b. Two-Stage Deterministic F32 Top-K (K <= 64) + Non-Finite Detector (2 graphs) ──

pub const node_topk_finite_f32_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_f32_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mask", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteF32Stage1Loader",
        .cpp_header = "qwen4_model/topk_finite_f32.qkh.hpp",
    },
    makeRefFn("topk_finite_f32_s1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_topk_finite_f32_s1_k1_loader: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_f32_s1_k1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mask", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteF32Stage1K1Loader",
        .cpp_header = "qwen4_model/topk_finite_f32.qkh.hpp",
    },
    makeRefFn("topk_finite_f32_s1_k1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_topk_finite_f32_s1_flag_store: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_f32_s1_flag_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "nonfinite_flag", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteF32Stage1FlagStore",
        .cpp_header = "qwen4_model/topk_finite_f32.qkh.hpp",
    },
    makeRefFn("topk_finite_f32_s1_flag_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_topk_finite_f32_s1_idx_store: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_f32_s1_idx_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "part_idx", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteF32Stage1IdxStore",
        .cpp_header = "qwen4_model/topk_finite_f32.qkh.hpp",
    },
    makeRefFn("topk_finite_f32_s1_idx_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_topk_finite_f32_s1_flag_store,
);

const TOPK_FINITE_S1_OPERANDS = [_]c.OperandDecl{
    .{ .name = "part_val", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "vocab", .spec = .scalar_u32, .required = true },
    .{ .name = "k_req", .spec = .scalar_u32, .required = true },
    .{ .name = "has_mask", .spec = .scalar_u32, .required = true },
};

fn makeTopKFiniteS1Graph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime smem_bytes: u32,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &TOPK_FINITE_S1_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "TopKFiniteF32Stage1Core",
                    .cpp_header = "qwen4_model/topk_finite_f32.qkh.hpp",
                },
                CONSTRAINTS_8,
                smem_bytes,
                makeRefFn("topk_finite_f32_stage1_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_topk_finite_f32_s1_idx_store },
                .{
                    .in = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_I32 }, .{ .in = VT_I32, .out = VT_U32 } },
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_qwen4_topk_finite_f32_stage1: tree.Graph = makeTopKFiniteS1Graph(
    "qwen4_topk_finite_f32_stage1",
    &node_topk_finite_f32_s1_loader,
    4160, // s_val[512] + s_idx[512] + s_sg_bad[8] for k_req in 2..64
);

pub const graph_qwen4_topk_finite_f32_stage1_k1: tree.Graph = makeTopKFiniteS1Graph(
    "qwen4_topk_finite_f32_stage1_k1",
    &node_topk_finite_f32_s1_k1_loader,
    96, // s_val[8] + s_idx[8] + s_sg_bad[8] for minimal-SMEM k_req == 1
);

pub const node_topk_finite_f32_s2_loader: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_f32_s2_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "part_val", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "part_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteF32Stage2Loader",
        .cpp_header = "qwen4_model/topk_finite_f32.qkh.hpp",
    },
    makeRefFn("topk_finite_f32_s2_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_topk_finite_f32_s2_k1_loader: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_f32_s2_k1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "part_val", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "part_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteF32Stage2K1Loader",
        .cpp_header = "qwen4_model/topk_finite_f32.qkh.hpp",
    },
    makeRefFn("topk_finite_f32_s2_k1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_topk_finite_f32_s2_store: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_f32_s2_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_idx", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteF32Stage2Store",
        .cpp_header = "qwen4_model/topk_finite_f32.qkh.hpp",
    },
    makeRefFn("topk_finite_f32_s2_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const TOPK_FINITE_S2_OPERANDS = [_]c.OperandDecl{
    .{ .name = "out_val", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "k_req", .spec = .scalar_u32, .required = true },
};

fn makeTopKFiniteS2Graph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime smem_bytes: u32,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &TOPK_FINITE_S2_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "TopKFiniteF32Stage2Core",
                    .cpp_header = "qwen4_model/topk_finite_f32.qkh.hpp",
                },
                CONSTRAINTS_8,
                smem_bytes,
                makeRefFn("topk_finite_f32_stage2_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_topk_finite_f32_s2_store },
                .{
                    .in = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_qwen4_topk_finite_f32_stage2: tree.Graph = makeTopKFiniteS2Graph(
    "qwen4_topk_finite_f32_stage2",
    &node_topk_finite_f32_s2_loader,
    8192, // s_val[16 * 64] + s_idx[16 * 64] for 16-SG tree merge (k_req in 2..64)
);

pub const graph_qwen4_topk_finite_f32_stage2_k1: tree.Graph = makeTopKFiniteS2Graph(
    "qwen4_topk_finite_f32_stage2_k1",
    &node_topk_finite_f32_s2_k1_loader,
    32, // s_val[2] + s_idx[2] for minimal-SMEM k_req == 1
);

// ── 12c. Stage-1 Deterministic BF16 Argmax & Top-K (K <= 64) + Non-Finite Detector (3 graphs) ──

pub const node_argmax_finite_bf16_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "argmax_finite_bf16_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mask", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ArgmaxFiniteBf16Stage1Loader",
        .cpp_header = "qwen4_model/argmax_finite_bf16.qkh.hpp",
    },
    makeRefFn("argmax_finite_bf16_s1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_argmax_finite_bf16_s1_flag_store: tree.KernelNode = tree.KernelNode.init(
    "argmax_finite_bf16_s1_flag_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "nonfinite_flag", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ArgmaxFiniteBf16Stage1FlagStore",
        .cpp_header = "qwen4_model/argmax_finite_bf16.qkh.hpp",
    },
    makeRefFn("argmax_finite_bf16_s1_flag_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_argmax_finite_bf16_s1_idx_store: tree.KernelNode = tree.KernelNode.init(
    "argmax_finite_bf16_s1_idx_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "part_idx", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ArgmaxFiniteBf16Stage1IdxStore",
        .cpp_header = "qwen4_model/argmax_finite_bf16.qkh.hpp",
    },
    makeRefFn("argmax_finite_bf16_s1_idx_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_argmax_finite_bf16_s1_flag_store,
);

pub const graph_qwen4_argmax_finite_bf16_stage1: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_argmax_finite_bf16_stage1",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &ARGMAX_FINITE_S1_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "ArgmaxFiniteBf16Stage1Core",
                .cpp_header = "qwen4_model/argmax_finite_bf16.qkh.hpp",
            },
            CONSTRAINTS_8,
            96, // s_val[8] (32 B) + s_idx[8] (32 B) + s_bad[8] (32 B)
            makeRefFn("argmax_finite_bf16_stage1_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_argmax_finite_bf16_s1_loader, .store = &node_argmax_finite_bf16_s1_idx_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_I32 }, .{ .in = VT_I32, .out = VT_U32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_topk_finite_bf16_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_bf16_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mask", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteBf16Stage1Loader",
        .cpp_header = "qwen4_model/topk_finite_bf16.qkh.hpp",
    },
    makeRefFn("topk_finite_bf16_s1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_topk_finite_bf16_s1_k1_loader: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_bf16_s1_k1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mask", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteBf16Stage1K1Loader",
        .cpp_header = "qwen4_model/topk_finite_bf16.qkh.hpp",
    },
    makeRefFn("topk_finite_bf16_s1_k1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_topk_finite_bf16_s1_flag_store: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_bf16_s1_flag_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "nonfinite_flag", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteBf16Stage1FlagStore",
        .cpp_header = "qwen4_model/topk_finite_bf16.qkh.hpp",
    },
    makeRefFn("topk_finite_bf16_s1_flag_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_topk_finite_bf16_s1_idx_store: tree.KernelNode = tree.KernelNode.init(
    "topk_finite_bf16_s1_idx_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "part_idx", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TopKFiniteBf16Stage1IdxStore",
        .cpp_header = "qwen4_model/topk_finite_bf16.qkh.hpp",
    },
    makeRefFn("topk_finite_bf16_s1_idx_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_topk_finite_bf16_s1_flag_store,
);

fn makeTopKFiniteBf16S1Graph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime smem_bytes: u32,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &TOPK_FINITE_S1_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = "TopKFiniteBf16Stage1Core",
                    .cpp_header = "qwen4_model/topk_finite_bf16.qkh.hpp",
                },
                CONSTRAINTS_8,
                smem_bytes,
                makeRefFn("topk_finite_bf16_stage1_core"),
                METAL_ONLY_BACKEND,
                .{ .in = loader, .store = &node_topk_finite_bf16_s1_idx_store },
                .{
                    .in = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .row_segment,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_I32 }, .{ .in = VT_I32, .out = VT_U32 } },
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

pub const graph_qwen4_topk_finite_bf16_stage1: tree.Graph = makeTopKFiniteBf16S1Graph(
    "qwen4_topk_finite_bf16_stage1",
    &node_topk_finite_bf16_s1_loader,
    4160, // s_val[512] + s_idx[512] + s_sg_bad[8] for k_req in 2..64
);

pub const graph_qwen4_topk_finite_bf16_stage1_k1: tree.Graph = makeTopKFiniteBf16S1Graph(
    "qwen4_topk_finite_bf16_stage1_k1",
    &node_topk_finite_bf16_s1_k1_loader,
    96, // s_val[8] + s_idx[8] + s_sg_bad[8] for minimal-SMEM k_req == 1
);

// ── 13. M=1 HINT8 MoE Decode Stage 1 + Stage 2 Sum+Shared (2 graphs) ───────

pub const node_hint8_moe_s1_loader: tree.KernelNode = tree.KernelNode.init(
    "hint8_moe_s1_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Hint8MoeS1Loader",
        .cpp_header = "qwen4_model/hint8_moe_decode.qkh.hpp",
    },
    makeRefFn("hint8_moe_s1_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint8_moe_s1_store: tree.KernelNode = tree.KernelNode.init(
    "hint8_moe_s1_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Hint8MoeS1Store",
        .cpp_header = "qwen4_model/hint8_moe_decode.qkh.hpp",
    },
    makeRefFn("hint8_moe_s1_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const HINT8_MOE_S1_OPERANDS = [_]c.OperandDecl{
    .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "e_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "topk", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_hint8_moe_decode_s1: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_hint8_moe_decode_s1",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &HINT8_MOE_S1_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Hint8MoeDecodeS1Core",
                .cpp_header = "qwen4_model/hint8_moe_decode.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("hint8_moe_decode_s1_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_hint8_moe_s1_loader, .store = &node_hint8_moe_s1_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ).withFnConstParams(&.{ "e_dim", "n_dim", "k_dim", "topk" }),
    },
};

pub const node_hint8_moe_s2_loader: tree.KernelNode = tree.KernelNode.init(
    "hint8_moe_s2_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "act_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Hint8MoeS2Loader",
        .cpp_header = "qwen4_model/hint8_moe_decode.qkh.hpp",
    },
    makeRefFn("hint8_moe_s2_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint8_moe_s2_store: tree.KernelNode = tree.KernelNode.init(
    "hint8_moe_s2_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "sh_down", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "sg_logit", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Hint8MoeS2SharedStore",
        .cpp_header = "qwen4_model/hint8_moe_decode.qkh.hpp",
    },
    makeRefFn("hint8_moe_s2_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const HINT8_MOE_S2_OPERANDS = [_]c.OperandDecl{
    .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "e_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "h_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "i_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "topk", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_hint8_moe_decode_s2_wsum_shared: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_hint8_moe_decode_s2_wsum_shared",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &HINT8_MOE_S2_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Hint8MoeDecodeS2WsumSharedCore",
                .cpp_header = "qwen4_model/hint8_moe_decode.qkh.hpp",
            },
            CONSTRAINTS_10,
            0,
            makeRefFn("hint8_moe_decode_s2_wsum_shared_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_hint8_moe_s2_loader, .store = &node_hint8_moe_s2_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
            },
        ).withFnConstParams(&.{ "e_dim", "h_dim", "i_dim", "topk" }),
    },
};

// ── 14. Speculative-Tree Commit Gather KGDAGs (2 graphs) ───────────────────

pub const node_indexed_row_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "indexed_row_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "src", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "row_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "IndexedRowBf16Loader",
        .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
    },
    makeRefFn("indexed_row_bf16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_contig_row_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "contig_row_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "dst", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ContigRowBf16Store",
        .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
    },
    makeRefFn("contig_row_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const ROW_GATHER_BF16_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "n_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "width", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_row_gather_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_row_gather_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &ROW_GATHER_BF16_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "RowGather2dCore",
                .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("row_gather_2d_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_indexed_row_bf16_loader, .store = &node_contig_row_bf16_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_indexed_row_f32_loader: tree.KernelNode = tree.KernelNode.init(
    "indexed_row_f32_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "src", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "row_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "IndexedRowF32Loader",
        .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
    },
    makeRefFn("indexed_row_f32_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_contig_row_f32_store: tree.KernelNode = tree.KernelNode.init(
    "contig_row_f32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "dst", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ContigRowF32Store",
        .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
    },
    makeRefFn("contig_row_f32_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_row_gather_f32: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_row_gather_f32",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &ROW_GATHER_BF16_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "RowGather2dCore",
                .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("row_gather_2d_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_indexed_row_f32_loader, .store = &node_contig_row_f32_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_kv_path_gather_loader: tree.KernelNode = tree.KernelNode.init(
    "kv_path_gather_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "cand_k", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "cand_v", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "cand_kraw", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "path", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "active_len", .spec = .scalar_u32, .required = true },
        },
        .needs_context = CTX_KV_PATH_GATHER,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "KvPathGatherLoader",
        .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
    },
    makeRefFn("kv_path_gather_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_kv_cache_append_store: tree.KernelNode = tree.KernelNode.init(
    "kv_cache_append_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "kv_k_dst", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "kv_v_dst", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "kraw_dst", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ctx_win", .spec = .scalar_u32, .required = true },
            .{ .name = "base_pos", .spec = .scalar_u32, .required = true },
        },
        .needs_context = CTX_KV_PATH_GATHER,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "KvCacheAppendStore",
        .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
    },
    makeRefFn("kv_cache_append_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const KV_PATH_GATHER_APPEND_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "k_commit", .spec = .scalar_u32, .required = true },
    .{ .name = "hkv", .spec = .scalar_u32, .required = true },
    .{ .name = "hd", .spec = .scalar_u32, .required = true },
    .{ .name = "qsa_hd", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_kv_path_gather_append_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_kv_path_gather_append_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &KV_PATH_GATHER_APPEND_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "KvPathGatherAppendCore",
                .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("kv_path_gather_append_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_kv_path_gather_loader, .store = &node_kv_cache_append_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── Fused QSA Pooled-Key Preparation KGDAG (`QsaPoolKPrepCore`) ──────────────

pub const node_qsa_raw_k_block_mean_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_raw_k_block_mean_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "k_cat", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "ratio", .spec = .scalar_u32, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "RawKBlockMeanLoader",
        .cpp_header = "qwen4_model/qsa_pool_k_prep.qkh.hpp",
    },
    makeRefFn("qsa_raw_k_block_mean_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_pool_k_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_pool_k_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "k_pool", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "nb_cached", .spec = .scalar_u32, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PoolKStore",
        .cpp_header = "qwen4_model/qsa_pool_k_prep.qkh.hpp",
    },
    makeRefFn("qsa_pool_k_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const QSA_POOL_K_PREP_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
    .{ .name = "n_blocks", .spec = .scalar_u32, .required = true },
    .{ .name = "rope_dims", .spec = .scalar_u32, .required = true },
    .{ .name = "pos_base", .spec = .scalar_u32, .required = true },
    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
    .{ .name = "log2_base_bits", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_qsa_pool_k_prep_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_qsa_pool_k_prep_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &QSA_POOL_K_PREP_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "PoolKPrepCore",
                .cpp_header = "qwen4_model/qsa_pool_k_prep.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("qsa_pool_k_prep_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_raw_k_block_mean_loader, .store = &node_qsa_pool_k_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 17. Load-Time MLX-Exact FP32 RoPE Inverse Frequencies (`RopeInvFreqF32Core`)

pub const node_rope_inv_freq_f32_loader: tree.KernelNode = tree.KernelNode.init(
    "rope_inv_freq_f32_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "RopeInvFreqF32Loader",
        .cpp_header = "qwen4_model/rope_inv_freq_f32.qkh.hpp",
    },
    makeRefFn("rope_inv_freq_f32_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_rope_inv_freq_f32_store: tree.KernelNode = tree.KernelNode.init(
    "rope_inv_freq_f32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_f32", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "RopeInvFreqF32Store",
        .cpp_header = "qwen4_model/rope_inv_freq_f32.qkh.hpp",
    },
    makeRefFn("rope_inv_freq_f32_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const ROPE_INV_FREQ_F32_OPERANDS = [_]c.OperandDecl{
    .{ .name = "half_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "theta_bits", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_rope_inv_freq_f32: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_rope_inv_freq_f32",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &ROPE_INV_FREQ_F32_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "RopeInvFreqF32Core",
                .cpp_header = "qwen4_model/rope_inv_freq_f32.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("rope_inv_freq_f32_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_rope_inv_freq_f32_loader, .store = &node_rope_inv_freq_f32_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 17. Tree-Aware Dense GQA SDPA (`DenseSdpaTreeD256Core`, D=256, 1 graph) ──

pub const node_dense_sdpa_tree_loader: tree.KernelNode = tree.KernelNode.init(
    "dense_sdpa_tree_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "k_hist", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "v_hist", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "k_cand", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "v_cand", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "anc_masks", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "DenseSdpaTreeLoader",
        .cpp_header = "qwen4_model/dense_sdpa_tree.qkh.hpp",
    },
    makeRefFn("dense_sdpa_tree_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_dense_sdpa_tree_store: tree.KernelNode = tree.KernelNode.init(
    "dense_sdpa_tree_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "DenseSdpaTreeStore",
        .cpp_header = "qwen4_model/dense_sdpa_tree.qkh.hpp",
    },
    makeRefFn("dense_sdpa_tree_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const DENSE_SDPA_TREE_D256_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "hq", .spec = .scalar_u32, .required = true },
    .{ .name = "hkv", .spec = .scalar_u32, .required = true },
    .{ .name = "sq_len", .spec = .scalar_u32, .required = true },
    .{ .name = "kv_pos", .spec = .scalar_u32, .required = true },
    .{ .name = "hist_kv_cap", .spec = .scalar_u32, .required = true },
    .{ .name = "cand_kv_cap", .spec = .scalar_u32, .required = true },
    .{ .name = "scale_bits", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_dense_sdpa_tree_d256_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_dense_sdpa_tree_d256_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &DENSE_SDPA_TREE_D256_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "DenseSdpaTreeD256Core",
                .cpp_header = "qwen4_model/dense_sdpa_tree.qkh.hpp",
            },
            CONSTRAINTS_8,
            16384, // 4 x 32x32 conflict-free XOR-swizzled f32 transpose planes (16384 B; max/sum alias [0..256))
            makeRefFn("dense_sdpa_tree_d256_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_dense_sdpa_tree_loader, .store = &node_dense_sdpa_tree_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 22. Load-Time Affine Q6-G64 -> Q2-G64 LM-Head Quantizer (1 graph) ────────

pub const node_q6_g64_to_q2_g64_loader: tree.KernelNode = tree.KernelNode.init(
    "q6_g64_to_q2_g64_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "scales", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "biases", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q6G64ToQ2G64Loader",
        .cpp_header = "qwen4_model/q6_g64_to_q2_g64.qkh.hpp",
    },
    makeRefFn("q6_g64_to_q2_g64_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_q6_g64_to_q2_g64_sb_store: tree.KernelNode = tree.KernelNode.init(
    "q6_g64_to_q2_g64_sb_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U8, .out = VT_F16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ws_q2", .spec = .{ .buffer_wo = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "wb_q2", .spec = .{ .buffer_wo = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q6G64ToQ2G64SbStore",
        .cpp_header = "qwen4_model/q6_g64_to_q2_g64.qkh.hpp",
    },
    makeRefFn("q6_g64_to_q2_g64_sb_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_q6_g64_to_q2_g64_store: tree.KernelNode = tree.KernelNode.init(
    "q6_g64_to_q2_g64_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_U8, .out = VT_U8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "wq_q2", .spec = .{ .buffer_wo = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q6G64ToQ2G64Store",
        .cpp_header = "qwen4_model/q6_g64_to_q2_g64.qkh.hpp",
    },
    makeRefFn("q6_g64_to_q2_g64_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_q6_g64_to_q2_g64_sb_store,
);

const Q6_G64_TO_Q2_G64_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "n_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_q6_g64_to_q2_g64: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_q6_g64_to_q2_g64",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U8 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &Q6_G64_TO_Q2_G64_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Q6G64ToQ2G64Core",
                .cpp_header = "qwen4_model/q6_g64_to_q2_g64.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("q6_g64_to_q2_g64_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_q6_g64_to_q2_g64_loader, .store = &node_q6_g64_to_q2_g64_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{ .{ .in = VT_U8, .out = VT_U8 }, .{ .in = VT_U8, .out = VT_F16 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 23. Q2 Pass-2 Top-32 Exact Affine Q6-G64 Rescore + Greedy Argmax (1 graph)

pub const node_q2_top32_rerank_q6_g64_loader: tree.KernelNode = tree.KernelNode.init(
    "q2_top32_rerank_q6_g64_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_bf16", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "scales", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "biases", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "out_v", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "out_i", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q2Top32RerankQ6G64Loader",
        .cpp_header = "qwen4_model/q2_top32_rerank_q6_g64.qkh.hpp",
    },
    makeRefFn("q2_top32_rerank_q6_g64_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_q2_top32_rerank_q6_g64_flag_store: tree.KernelNode = tree.KernelNode.init(
    "q2_top32_rerank_q6_g64_flag_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "nonfinite_flag", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q2Top32RerankQ6G64FlagStore",
        .cpp_header = "qwen4_model/q2_top32_rerank_q6_g64.qkh.hpp",
    },
    makeRefFn("q2_top32_rerank_q6_g64_flag_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_q2_top32_rerank_q6_g64_store: tree.KernelNode = tree.KernelNode.init(
    "q2_top32_rerank_q6_g64_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "top_ids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Q2Top32RerankQ6G64Store",
        .cpp_header = "qwen4_model/q2_top32_rerank_q6_g64.qkh.hpp",
    },
    makeRefFn("q2_top32_rerank_q6_g64_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_q2_top32_rerank_q6_g64_flag_store,
);

const Q2_TOP32_RERANK_Q6_G64_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "vocab", .spec = .scalar_u32, .required = true },
    .{ .name = "num_tgs", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_q2_top32_rerank_q6_g64: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_q2_top32_rerank_q6_g64",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_I32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &Q2_TOP32_RERANK_Q6_G64_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Q2Top32RerankQ6G64Core",
                .cpp_header = "qwen4_model/q2_top32_rerank_q6_g64.qkh.hpp",
            },
            CONSTRAINTS_8,
            2304, // sc_v[256] (1024 B) + sc_i[256] (1024 B) + tg_cand_ids[32] (128 B) + tg_exact_v[32] (128 B)
            makeRefFn("q2_top32_rerank_q6_g64_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_q2_top32_rerank_q6_g64_loader, .store = &node_q2_top32_rerank_q6_g64_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{ .{ .in = VT_I32, .out = VT_I32 }, .{ .in = VT_I32, .out = VT_U32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 24. Shared store + operands for Device-Position oQ4e MTP Q/K Prep ────────

pub const node_mtp_oq4e_prep_qk_store: tree.KernelNode = tree.KernelNode.init(
    "mtp_oq4e_prep_qk_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "queries", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "kv_k_cache", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "kv_v_cache", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "gate_sig", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "AttnOq4ePrepQkStore",
        .cpp_header = TURBONAX_OQ4E_PREP_HDR,
    },
    makeRefFn("mtp_oq4e_prep_qk_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MTP_OQ4E_PREP_QK_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "q_len", .spec = .scalar_u32, .required = true },
    .{ .name = "rope_pos", .spec = .scalar_u32, .required = true },
    .{ .name = "kv_write_pos", .spec = .scalar_u32, .required = true },
    .{ .name = "kv_max_seq", .spec = .scalar_u32, .required = true },
    .{ .name = "eps", .spec = .scalar_f32, .required = true },
};

// ── 25. Vectorized BF16 -> FP16 Cast for oQ4e Q2 LM-Head Pass 1 (1 graph) ───

pub const node_cast_bf16_to_f16_loader: tree.KernelNode = tree.KernelNode.init(
    "cast_bf16_to_f16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_bf16", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "CastBf16ToF16Loader",
        .cpp_header = "qwen4_model/q6_g64_to_q2_g64.qkh.hpp",
    },
    makeRefFn("cast_bf16_to_f16_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_cast_bf16_to_f16_store: tree.KernelNode = tree.KernelNode.init(
    "cast_bf16_to_f16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F16, .out = VT_F16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_f16", .spec = .{ .buffer_wo = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "CastBf16ToF16Store",
        .cpp_header = "qwen4_model/q6_g64_to_q2_g64.qkh.hpp",
    },
    makeRefFn("cast_bf16_to_f16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const CAST_BF16_TO_F16_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "count", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_cast_bf16_to_f16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_cast_bf16_to_f16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .element,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &CAST_BF16_TO_F16_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "CastBf16ToF16Core",
                .cpp_header = "qwen4_model/q6_g64_to_q2_g64.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("cast_bf16_to_f16_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_cast_bf16_to_f16_loader, .store = &node_cast_bf16_to_f16_store },
            .{
                .in = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F16, .out = VT_F16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 26. Device-Position oQ4e MTP Q/K Prep + MRoPE + KV Append (1 graph) ──────

pub const node_mtp_oq4e_prep_qk_dyn_loader: tree.KernelNode = tree.KernelNode.init(
    "mtp_oq4e_prep_qk_dyn_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_proj", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "k_proj", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "v_proj", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "q_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "k_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "inv_freq", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "pos_dev", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MtpOq4ePrepQkDynLoader",
        .cpp_header = "qwen4_model/mtp_oq4e_prep_qk.qkh.hpp",
    },
    makeRefFn("mtp_oq4e_prep_qk_dyn_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_mtp_oq4e_prep_qk_dyn_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_mtp_oq4e_prep_qk_dyn_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &MTP_OQ4E_PREP_QK_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "AttnOq4ePrepQkCore",
                .cpp_header = TURBONAX_OQ4E_PREP_HDR,
            },
            CONSTRAINTS_12,
            656,
            makeRefFn("mtp_oq4e_prep_qk_dyn_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_mtp_oq4e_prep_qk_dyn_loader, .store = &node_mtp_oq4e_prep_qk_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_12,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_12,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 27. Greedy Speculative Verdict + Lazy MTP Metadata (`MtpLazyVerdictCore`) ─

pub const node_mtp_lazy_verdict_loader: tree.KernelNode = tree.KernelNode.init(
    "mtp_lazy_verdict_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "verify_argmax", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "draft_ids_in", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "verify_nonfinite", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "eos_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MtpLazyVerdictLoader",
        .cpp_header = "qwen4_model/mtp_lazy_verdict.qkh.hpp",
    },
    makeRefFn("mtp_lazy_verdict_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mtp_lazy_verdict_ancb_store: tree.KernelNode = tree.KernelNode.init(
    "mtp_lazy_verdict_ancb_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_ancb", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MtpLazyVerdictAncbStore",
        .cpp_header = "qwen4_model/mtp_lazy_verdict.qkh.hpp",
    },
    makeRefFn("mtp_lazy_verdict_ancb_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mtp_lazy_verdict_store: tree.KernelNode = tree.KernelNode.init(
    "mtp_lazy_verdict_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_next_draft_ids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "out_ctrl", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "out_gids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "out_vflags", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MtpLazyVerdictStore",
        .cpp_header = "qwen4_model/mtp_lazy_verdict.qkh.hpp",
    },
    makeRefFn("mtp_lazy_verdict_store"),
    METAL_ONLY_BACKEND,
    null,
    &node_mtp_lazy_verdict_ancb_store,
);

const MTP_LAZY_VERDICT_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "active_len", .spec = .scalar_u32, .required = true },
    .{ .name = "d_next", .spec = .scalar_u32, .required = true },
    .{ .name = "p0", .spec = .scalar_u32, .required = true },
    .{ .name = "pos_base", .spec = .scalar_u32, .required = true },
    .{ .name = "n_htail", .spec = .scalar_u32, .required = true },
    .{ .name = "n_extra_max", .spec = .scalar_u32, .required = true },
    .{ .name = "n_eos", .spec = .scalar_u32, .required = true },
    .{ .name = "vocab_size", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_mtp_lazy_verdict: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_mtp_lazy_verdict",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &MTP_LAZY_VERDICT_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "MtpLazyVerdictCore",
                .cpp_header = "qwen4_model/mtp_lazy_verdict.qkh.hpp",
            },
            CONSTRAINTS_10,
            0,
            makeRefFn("mtp_lazy_verdict_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_mtp_lazy_verdict_loader, .store = &node_mtp_lazy_verdict_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{ .{ .in = VT_I32, .out = VT_I32 }, .{ .in = VT_I32, .out = VT_U32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── 28. Fused QSA Indexer Q RMSNorm + Device-Position NeoX RoPE (1 graph) ───

pub const node_qsa_q_norm_rope_dev_loader: tree.KernelNode = tree.KernelNode.init(
    "qsa_q_norm_rope_dev_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "pos_dev", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Qwen4QsaQNormRopeDevLoader",
        .cpp_header = "qwen4_model/qsa_q_norm_rope_dev.qkh.hpp",
    },
    makeRefFn("qsa_q_norm_rope_dev_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_qsa_q_norm_rope_dev_store: tree.KernelNode = tree.KernelNode.init(
    "qsa_q_norm_rope_dev_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Qwen4QsaQNormRopeDevStore",
        .cpp_header = "qwen4_model/qsa_q_norm_rope_dev.qkh.hpp",
    },
    makeRefFn("qsa_q_norm_rope_dev_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const QSA_Q_NORM_ROPE_DEV_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
    .{ .name = "n_heads", .spec = .scalar_u32, .required = true },
    .{ .name = "pos_delta", .spec = .scalar_u32, .required = true },
    .{ .name = "rope_dims", .spec = .scalar_u32, .required = true },
    .{ .name = "eps_bits", .spec = .scalar_u32, .required = true },
    .{ .name = "log2_base_bits", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_qsa_q_norm_rope_dev_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_qsa_q_norm_rope_dev_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &QSA_Q_NORM_ROPE_DEV_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Qwen4QsaQNormRopeDevCore",
                .cpp_header = "qwen4_model/qsa_q_norm_rope_dev.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("qsa_q_norm_rope_dev_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_qsa_q_norm_rope_dev_loader, .store = &node_qsa_q_norm_rope_dev_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── Device-Driven Speculative Commit & Greedy Tree Verify KGDAGs (#207 item 2) ─

pub const node_kv_path_gather_dyn_loader: tree.KernelNode = tree.KernelNode.init(
    "kv_path_gather_dyn_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "cand_k", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "cand_v", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "cand_kraw", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "path", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "n_path", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "active_len", .spec = .scalar_u32, .required = true },
        },
        .needs_context = CTX_KV_PATH_GATHER,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "KvPathGatherDynLoader",
        .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
    },
    makeRefFn("kv_path_gather_dyn_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_qwen4_kv_path_gather_append_dyn_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_kv_path_gather_append_dyn_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &KV_PATH_GATHER_APPEND_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "KvPathGatherAppendCore",
                .cpp_header = "qwen4_model/spec_commit_gather.qkh.hpp",
            },
            CONSTRAINTS_10,
            0,
            makeRefFn("kv_path_gather_append_dyn_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_kv_path_gather_dyn_loader, .store = &node_kv_cache_append_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_U32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_10,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_spec_verify_greedy_loader: tree.KernelNode = tree.KernelNode.init(
    "spec_verify_greedy_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "verify_in_i32", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "verify_argmax", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "verify_nonfinite", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "SpecVerifyGreedyLoader",
        .cpp_header = "qwen4_model/spec_verify_greedy.qkh.hpp",
    },
    makeRefFn("spec_verify_greedy_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_spec_verify_greedy_store: tree.KernelNode = tree.KernelNode.init(
    "spec_verify_greedy_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_meta", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "SpecVerifyGreedyStore",
        .cpp_header = "qwen4_model/spec_verify_greedy.qkh.hpp",
    },
    makeRefFn("spec_verify_greedy_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const SPEC_VERIFY_GREEDY_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "out_path", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    .{ .name = "out_n_path", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "out_conv_rows", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "out_ple_rows", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "out_df2_pos", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "out_df2_draft_ids", .spec = .{ .buffer_rw = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "out_df2_q_pos", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "out_df2_attn_meta", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "active_len", .spec = .scalar_u32, .required = true },
    .{ .name = "vocab_size", .spec = .scalar_u32, .required = true },
    .{ .name = "n_eos", .spec = .scalar_u32, .required = true },
    .{ .name = "rem_budget", .spec = .scalar_u32, .required = true },
    .{ .name = "max_tokens_rem", .spec = .scalar_u32, .required = true },
    .{ .name = "think_end_tok", .spec = .scalar_u32, .required = true },
    .{ .name = "base_pos", .spec = .scalar_u32, .required = true },
    .{ .name = "ple_state_len", .spec = .scalar_u32, .required = true },
    .{ .name = "df2_head", .spec = .scalar_u32, .required = true },
    .{ .name = "df2_ctx_len", .spec = .scalar_u32, .required = true },
    .{ .name = "df2_base_pos", .spec = .scalar_u32, .required = true },
    .{ .name = "df2_ring_cap", .spec = .scalar_u32, .required = true },
    .{ .name = "df2_sliding_window", .spec = .scalar_u32, .required = true },
    .{ .name = "df2_q_len", .spec = .scalar_u32, .required = true },
    .{ .name = "df2_attn_want", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_spec_verify_greedy: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_spec_verify_greedy",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &SPEC_VERIFY_GREEDY_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "SpecVerifyGreedyCore",
                .cpp_header = "qwen4_model/spec_verify_greedy.qkh.hpp",
            },
            CONSTRAINTS_16,
            0,
            makeRefFn("spec_verify_greedy_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_spec_verify_greedy_loader, .store = &node_spec_verify_greedy_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_16,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_16,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── Split and Turn of the Vision Encoder's Q/K/V (`VisionQkvTurnCore`) ───────

pub const node_vision_qkv_turn_loader: tree.KernelNode = tree.KernelNode.init(
    "vision_qkv_turn_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "qkv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "turns", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "VisionQkvTurnLoader",
        .cpp_header = "qwen4_model/vision_qkv_turn.qkh.hpp",
    },
    makeRefFn("vision_qkv_turn_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_vision_qkv_turn_store: tree.KernelNode = tree.KernelNode.init(
    "vision_qkv_turn_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "k", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "v", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "VisionQkvTurnStore",
        .cpp_header = "qwen4_model/vision_qkv_turn.qkh.hpp",
    },
    makeRefFn("vision_qkv_turn_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const VISION_QKV_TURN_ROOT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "patches", .spec = .scalar_u32, .required = true },
};

pub const graph_qwen4_vision_qkv_turn_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "qwen4_vision_qkv_turn_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1D,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &VISION_QKV_TURN_ROOT_OPERANDS,
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "VisionQkvTurnCore",
                .cpp_header = "qwen4_model/vision_qkv_turn.qkh.hpp",
            },
            CONSTRAINTS_8,
            0,
            makeRefFn("vision_qkv_turn_core"),
            METAL_ONLY_BACKEND,
            .{ .in = &node_vision_qkv_turn_loader, .store = &node_vision_qkv_turn_store },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1D,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = CTX_FULL,
                    .operand_constraints = CONSTRAINTS_8,
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── Derived Host ABI Params Structs ──────────────────────────────────────────

pub const Dflash2DynConvParams = params.HostParamsType(graph_qwen4_dflash2_dyn_conv_stage0.single);
pub const Dflash2DynConvRmsNormParams = params.HostParamsType(graph_qwen4_dflash2_dyn_conv_rmsnorm.single);
pub const Dflash2DynConvRmsNormRaggedParams = params.HostParamsType(graph_qwen4_dflash2_dyn_conv_rmsnorm_ragged.single);
pub const Dflash2TargetTapParams = params.HostParamsType(graph_qwen4_dflash2_target_tap_mean.single);
pub const MoeRouteSortParams = params.HostParamsType(graph_qwen4_moe_route_sort_bf16.single);
pub const MoeRouterTopkMlxParams = params.HostParamsType(graph_qwen4_moe_router_topk_mlx_bf16.single);
pub const GdnConvQkNormParams = params.HostParamsType(graph_qwen4_gdn_conv_qk_norm_bf16.single);
pub const GdnDecayBetaParams = params.HostParamsType(graph_qwen4_gdn_decay_beta_bf16.single);
pub const GdnStockParams = params.HostParamsType(graph_qwen4_gdn_stock_bf16.single);
pub const PleGateSigParams = params.HostParamsType(graph_qwen4_ple_gate_sig_bf16.single);
pub const PleTreeConvAddParams = params.HostParamsType(graph_qwen4_ple_tree_conv_add_bf16.single);
pub const QkviSplitParams = params.HostParamsType(graph_qwen4_qkvi_split_bf16.single);
pub const Hint4lUnpackG16U64Params = params.HostParamsType(graph_qwen4_hint4l_unpack_g16_u64.single);
pub const GpuPrefaultPagesParams = params.HostParamsType(graph_qwen4_gpu_prefault_pages_u32.single);
pub const GpuWriteTouchPagesParams = params.HostParamsType(graph_qwen4_gpu_write_touch_pages_u32.single);
pub const QuantBf16ToQ4G64Params = params.HostParamsType(graph_qwen4_quant_bf16_to_q4_g64.single);
pub const Q4G64MoeDecodeS1Params = params.HostParamsType(graph_qwen4_q4_g64_moe_decode_s1_swiglu.single);
pub const Q4G64MoeDecodeS2Params = params.HostParamsType(graph_qwen4_q4_g64_moe_decode_s2_sum_shared.single);
pub const ArgmaxFiniteF32Stage1Params = params.HostParamsType(graph_qwen4_argmax_finite_f32_stage1.single);
pub const ArgmaxFiniteF32Stage2Params = params.HostParamsType(graph_qwen4_argmax_finite_f32_stage2.single);
pub const TopKFiniteF32Stage1Params = params.HostParamsType(graph_qwen4_topk_finite_f32_stage1.single);
pub const TopKFiniteF32Stage2Params = params.HostParamsType(graph_qwen4_topk_finite_f32_stage2.single);
pub const ArgmaxFiniteBf16Stage1Params = params.HostParamsType(graph_qwen4_argmax_finite_bf16_stage1.single);
pub const TopKFiniteBf16Stage1Params = params.HostParamsType(graph_qwen4_topk_finite_bf16_stage1.single);
pub const Hint8MoeDecodeS1Params = params.HostParamsType(graph_qwen4_hint8_moe_decode_s1.single);
pub const Hint8MoeDecodeS2Params = params.HostParamsType(graph_qwen4_hint8_moe_decode_s2_wsum_shared.single);
pub const RowGatherBf16Params = params.HostParamsType(graph_qwen4_row_gather_bf16.single);
pub const RowGatherF32Params = params.HostParamsType(graph_qwen4_row_gather_f32.single);
pub const KvPathGatherAppendParams = params.HostParamsType(graph_qwen4_kv_path_gather_append_bf16.single);
pub const QsaPoolKPrepParams = params.HostParamsType(graph_qwen4_qsa_pool_k_prep_bf16.single);
pub const RopeInvFreqF32Params = params.HostParamsType(graph_qwen4_rope_inv_freq_f32.single);
pub const DenseSdpaTreeD256Params = params.HostParamsType(graph_qwen4_dense_sdpa_tree_d256_bf16.single);
pub const Q6G64ToQ2G64Params = params.HostParamsType(graph_qwen4_q6_g64_to_q2_g64.single);
pub const Q2Top32RerankQ6G64Params = params.HostParamsType(graph_qwen4_q2_top32_rerank_q6_g64.single);
pub const MtpOq4ePrepQkDynParams = params.HostParamsType(graph_qwen4_mtp_oq4e_prep_qk_dyn_bf16.single);
pub const CastBf16ToF16Params = params.HostParamsType(graph_qwen4_cast_bf16_to_f16.single);
pub const MtpLazyVerdictParams = params.HostParamsType(graph_qwen4_mtp_lazy_verdict.single);
pub const QsaQNormRopeDevParams = params.HostParamsType(graph_qwen4_qsa_q_norm_rope_dev_bf16.single);
pub const KvPathGatherAppendDynParams = params.HostParamsType(graph_qwen4_kv_path_gather_append_dyn_bf16.single);
pub const SpecVerifyGreedyParams = params.HostParamsType(graph_qwen4_spec_verify_greedy.single);
pub const VisionQkvTurnParams = params.HostParamsType(graph_qwen4_vision_qkv_turn_bf16.single);

// ── Complete Graph Catalog (58 Composable Qwen4-Model Graphs) ────────────────

pub const GRAPHS = [_]GraphEntry{
    .{ .graph = graph_qwen4_ple_gather_host_bf16 },
    .{ .graph = graph_qwen4_ple_gather_host_hint4l },
    .{ .graph = graph_qwen4_ple_gather_host_hint4xl },
    .{ .graph = graph_qwen4_ple_gather_host_q4_g32 },
    .{ .graph = graph_qwen4_ple_gather_host_hint4v2_s16d16 },
    .{ .graph = graph_qwen4_ple_gather_dev_bf16 },
    .{ .graph = graph_qwen4_ple_gather_dev_hint4l },
    .{ .graph = graph_qwen4_ple_gather_dev_hint4xl },
    .{ .graph = graph_qwen4_ple_gather_dev_q4_g32 },
    .{ .graph = graph_qwen4_ple_gather_dev_hint4v2_s16d16 },
    .{ .graph = graph_qwen4_ple_gate_sig_bf16 },
    .{ .graph = graph_qwen4_ple_tree_conv_add_bf16 },
    .{ .graph = graph_qwen4_dflash2_dyn_conv_stage0 },
    .{ .graph = graph_qwen4_dflash2_dyn_conv_stage1 },
    .{ .graph = graph_qwen4_dflash2_dyn_conv_rmsnorm },
    .{ .graph = graph_qwen4_dflash2_dyn_conv_rmsnorm_ragged },
    .{ .graph = graph_qwen4_dflash2_target_tap_mean },
    .{ .graph = graph_qwen4_dflash2_target_tap_sum },
    .{ .graph = graph_qwen4_dflash2_target_tap_stream0 },
    .{ .graph = graph_qwen4_moe_route_sort_bf16 },
    .{ .graph = graph_qwen4_moe_route_sort_f32 },
    .{ .graph = graph_qwen4_moe_router_topk_mlx_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_gdn_conv_qk_norm_bf16 },
    .{ .graph = graph_qwen4_gdn_decay_beta_bf16 },
    .{ .graph = graph_qwen4_gdn_decay_beta_linear_bf16 },
    .{ .graph = graph_qwen4_gdn_decay_beta_f32_gate_bf16 },
    .{ .graph = graph_qwen4_gdn_stock_bf16 },
    .{ .graph = graph_qwen4_gdn_stock_f32 },
    .{ .graph = graph_qwen4_qkvi_split_bf16 },
    .{ .graph = graph_qwen4_hint4l_unpack_g16_u64 },
    .{ .graph = graph_qwen4_gpu_prefault_pages_u32 },
    .{ .graph = graph_qwen4_gpu_write_touch_pages_u32 },
    .{ .graph = graph_qwen4_quant_bf16_to_q4_g64 },
    .{ .graph = graph_qwen4_q4_g64_moe_decode_s1_swiglu },
    .{ .graph = graph_qwen4_q4_g64_moe_decode_s2_sum_shared },
    .{ .graph = graph_qwen4_argmax_finite_f32_stage1, .math_mode = "precise" },
    .{ .graph = graph_qwen4_argmax_finite_f32_stage2, .math_mode = "precise" },
    .{ .graph = graph_qwen4_topk_finite_f32_stage1, .math_mode = "precise" },
    .{ .graph = graph_qwen4_topk_finite_f32_stage1_k1, .math_mode = "precise" },
    .{ .graph = graph_qwen4_topk_finite_f32_stage2, .math_mode = "precise" },
    .{ .graph = graph_qwen4_topk_finite_f32_stage2_k1, .math_mode = "precise" },
    .{ .graph = graph_qwen4_argmax_finite_bf16_stage1, .math_mode = "precise" },
    .{ .graph = graph_qwen4_topk_finite_bf16_stage1, .math_mode = "precise" },
    .{ .graph = graph_qwen4_topk_finite_bf16_stage1_k1, .math_mode = "precise" },
    .{ .graph = graph_qwen4_hint8_moe_decode_s1 },
    .{ .graph = graph_qwen4_hint8_moe_decode_s2_wsum_shared },
    .{ .graph = graph_qwen4_row_gather_bf16 },
    .{ .graph = graph_qwen4_row_gather_f32 },
    .{ .graph = graph_qwen4_kv_path_gather_append_bf16 },
    .{ .graph = graph_qwen4_qsa_pool_k_prep_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_rope_inv_freq_f32, .math_mode = "precise" },
    .{ .graph = graph_qwen4_dense_sdpa_tree_d256_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_q6_g64_to_q2_g64, .math_mode = "precise" },
    .{ .graph = graph_qwen4_q2_top32_rerank_q6_g64, .math_mode = "mlx_safe", .base_header = TURBONAX_ROW_EXACT_QMV_HDR },
    .{ .graph = graph_qwen4_mtp_oq4e_prep_qk_dyn_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_cast_bf16_to_f16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_mtp_lazy_verdict, .math_mode = "precise" },
    .{ .graph = graph_qwen4_qsa_q_norm_rope_dev_bf16, .math_mode = "mlx_safe" },
    .{ .graph = graph_qwen4_kv_path_gather_append_dyn_bf16 },
    .{ .graph = graph_qwen4_spec_verify_greedy, .math_mode = "precise" },
    .{ .graph = graph_qwen4_vision_qkv_turn_bf16 },
};

comptime {
    @setEvalBranchQuota(200_000);
    for (GRAPHS) |entry| {
        _ = tree.assertValidGraph(entry.graph, .fast_lossless, .metal);
    }
    if (@sizeOf(Dflash2DynConvParams) != 24) @compileError("Dflash2DynConvParams must be 6 u32 words (24 bytes)");
    if (@sizeOf(Dflash2DynConvRmsNormParams) != 24) @compileError("Dflash2DynConvRmsNormParams must be 6 u32 words (24 bytes)");
    if (@sizeOf(Dflash2DynConvRmsNormRaggedParams) != 24) @compileError("Dflash2DynConvRmsNormRaggedParams must be 6 u32 words (24 bytes)");
    if (@sizeOf(Dflash2TargetTapParams) != 20) @compileError("Dflash2TargetTapParams must be 5 u32 words (20 bytes)");
    if (@sizeOf(MoeRouteSortParams) != 12) @compileError("MoeRouteSortParams must be 3 u32 words (12 bytes)");
    if (@sizeOf(MoeRouterTopkMlxParams) != 8) @compileError("MoeRouterTopkMlxParams must be 2 u32 words (8 bytes)");
    if (@sizeOf(GdnConvQkNormParams) != 28) @compileError("GdnConvQkNormParams must be 7 words (28 bytes)");
    if (@sizeOf(GdnDecayBetaParams) != 20) @compileError("GdnDecayBetaParams must be 5 u32 words (20 bytes)");
    if (@sizeOf(GdnStockParams) != 12) @compileError("GdnStockParams must be 3 u32 words (12 bytes)");
    if (@sizeOf(PleGateSigParams) != 8) @compileError("PleGateSigParams must be 2 words (8 bytes)");
    if (@sizeOf(QkviSplitParams) != 4) @compileError("QkviSplitParams must be 1 u32 word (4 bytes)");
    if (@sizeOf(Hint4lUnpackG16U64Params) != 12) @compileError("Hint4lUnpackG16U64Params must be 3 u32 words (12 bytes)");
    if (@sizeOf(GpuPrefaultPagesParams) != 4) @compileError("GpuPrefaultPagesParams must be 1 u32 word (4 bytes)");
    if (@sizeOf(GpuWriteTouchPagesParams) != 4) @compileError("GpuWriteTouchPagesParams must be 1 u32 word (4 bytes)");
    if (@sizeOf(QuantBf16ToQ4G64Params) != 4) @compileError("QuantBf16ToQ4G64Params must be 1 u32 word (4 bytes)");
    if (@sizeOf(Q4G64MoeDecodeS1Params) != 16) @compileError("Q4G64MoeDecodeS1Params must be 4 u32 words (16 bytes)");
    if (@sizeOf(Q4G64MoeDecodeS2Params) != 16) @compileError("Q4G64MoeDecodeS2Params must be 4 u32 words (16 bytes)");
    if (@sizeOf(ArgmaxFiniteF32Stage1Params) != 12) @compileError("ArgmaxFiniteF32Stage1Params must be 3 u32 words (12 bytes)");
    if (@sizeOf(ArgmaxFiniteF32Stage2Params) != 8) @compileError("ArgmaxFiniteF32Stage2Params must be 2 u32 words (8 bytes)");
    if (@sizeOf(TopKFiniteF32Stage1Params) != 16) @compileError("TopKFiniteF32Stage1Params must be 4 u32 words (16 bytes)");
    if (@sizeOf(TopKFiniteF32Stage2Params) != 8) @compileError("TopKFiniteF32Stage2Params must be 2 u32 words (8 bytes)");
    if (@sizeOf(ArgmaxFiniteBf16Stage1Params) != 12) @compileError("ArgmaxFiniteBf16Stage1Params must be 3 u32 words (12 bytes)");
    if (@sizeOf(TopKFiniteBf16Stage1Params) != 16) @compileError("TopKFiniteBf16Stage1Params must be 4 u32 words (16 bytes)");
    if (@sizeOf(Hint8MoeDecodeS1Params) != 16) @compileError("Hint8MoeDecodeS1Params must be 4 u32 words (16 bytes)");
    if (@sizeOf(Hint8MoeDecodeS2Params) != 16) @compileError("Hint8MoeDecodeS2Params must be 4 u32 words (16 bytes)");
    if (@sizeOf(RowGatherBf16Params) != 8) @compileError("RowGatherBf16Params must be 2 u32 words (8 bytes)");
    if (@sizeOf(RowGatherF32Params) != 8) @compileError("RowGatherF32Params must be 2 u32 words (8 bytes)");
    if (@sizeOf(KvPathGatherAppendParams) != 28) @compileError("KvPathGatherAppendParams must be 7 u32 words (28 bytes)");
    if (@sizeOf(QsaPoolKPrepParams) != 28) @compileError("QsaPoolKPrepParams must be 7 u32 words (28 bytes)");
    if (@sizeOf(RopeInvFreqF32Params) != 8) @compileError("RopeInvFreqF32Params must be 2 u32 words (8 bytes)");
    if (@sizeOf(DenseSdpaTreeD256Params) != 28) @compileError("DenseSdpaTreeD256Params must be 7 u32 words (28 bytes)");
    if (@sizeOf(Q6G64ToQ2G64Params) != 8) @compileError("Q6G64ToQ2G64Params must be 2 u32 words (8 bytes)");
    if (@sizeOf(Q2Top32RerankQ6G64Params) != 16) @compileError("Q2Top32RerankQ6G64Params must be 4 u32 words (16 bytes)");
    if (@sizeOf(MtpOq4ePrepQkDynParams) != 20) @compileError("MtpOq4ePrepQkDynParams must be 5 words (20 bytes)");
    if (@sizeOf(CastBf16ToF16Params) != 4) @compileError("CastBf16ToF16Params must be 1 u32 word (4 bytes)");
    if (@sizeOf(MtpLazyVerdictParams) != 32) @compileError("MtpLazyVerdictParams must be 8 u32 words (32 bytes)");
    if (@sizeOf(QsaQNormRopeDevParams) != 20) @compileError("QsaQNormRopeDevParams must be 5 u32 words (20 bytes)");
    if (@sizeOf(KvPathGatherAppendDynParams) != 28) @compileError("KvPathGatherAppendDynParams must be 7 u32 words (28 bytes)");
    if (@sizeOf(SpecVerifyGreedyParams) != 60) @compileError("SpecVerifyGreedyParams must be 15 u32 words (60 bytes)");
    if (@sizeOf(VisionQkvTurnParams) != 4) @compileError("VisionQkvTurnParams must be 1 u32 word (4 bytes)");
}
