// SPDX-License-Identifier: Apache-2.0
//! Composable NVIDIA CUDA (SM120 Blackwell) Kernel-Group DAG Catalog (`qwen4_cuda`, 8 graphs).
//!
//! Every graph compiles via Quicksilver's `quickgroup_fusion` DAG compiler (`backend = .cuda`)
//! to a self-contained `.cu` shader compiled AOT with `nvcc -arch=sm_120a --cubin` (`rt_jit == 0`)
//! and dispatched LIVE through `groups/qwen4_cuda/src/dispatch.zig` (`op_contract` + comptime ABI).
//!
//! Hand-tuned SM120 PTX/TMA/NVFP4/INT8-plane tensor-core kernels remain verbatim in `units.zig`
//! (never rewritten from scratch) and share the same `qwen4_cuda` kernel group and `op_contract` layer.

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

pub const GraphEntry = struct {
    graph: tree.Graph,
    /// `"strict"` (IEEE-754 exact) or `"fast"` (`--use_fast_math`, matching Basalt cubin_fm).
    math_mode: []const u8,
    /// True when the kernel executes SM120 `griddepcontrol.{launch_dependents,wait}` (PDL).
    uses_pdl: bool,
};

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

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

const TILE_1D = [_]c.TileShape{
    .{ .m = 1, .n = 32, .k = 1 },
    .{ .m = 1, .n = 128, .k = 1 },
    .{ .m = 1, .n = 256, .k = 1 },
};

const CUDA_ONLY_BACKEND: c.BackendImpls = .{
    .metal = null,
    .cuda = .{ .entry_symbol = "qs_fusion_cuda", .source_file = "fusion_cuda.qk.hpp" },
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

const CTX_ROW_ONLY: c.ContextMask = .{
    .row_idx = true,
    .col_idx = false,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const CTX_GROUP_ONLY: c.ContextMask = .{
    .row_idx = false,
    .col_idx = false,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const CTX_ROW_COL: c.ContextMask = .{
    .row_idx = true,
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

const CTX_ROW_COL_LEN_GRP: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = false,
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

fn makeCudaMapGraph(
    comptime id: []const u8,
    comptime core_sym: []const u8,
    comptime core_hdr: []const u8,
    comptime core_operands: []const c.OperandDecl,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.init(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .element,
                    .supported_tiles = &TILE_1D,
                    .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_operands,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = core_sym,
                    .cpp_header = core_hdr,
                },
                CONSTRAINTS_8,
                makeRefFn(id),
                CUDA_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                .{
                    .in = .{
                        .accepted_granularity = .element,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = in_vt, .out = in_vt }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = CTX_FULL,
                        .operand_constraints = CONSTRAINTS_8,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .element,
                        .accepted_tiles = &TILE_1D,
                        .accepted_type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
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

// ── 1 & 2. Stream Broadcast & Residual Add (`CudaStreamBroadcastCore`, 2 graphs) ──

pub const node_broadcast_copy_in: tree.KernelNode = tree.KernelNode.init(
    "cuda_broadcast_copy_in",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "src", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "BroadcastCopyInHook",
        .cpp_header = "qwen4_cuda/cuda_stream_broadcast.qkh.hpp",
    },
    makeRefFn("cuda_broadcast_copy_in"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const node_add_streams_broadcast_in: tree.KernelNode = tree.KernelNode.init(
    "cuda_add_streams_broadcast_in",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "h_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "e_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN_GRP,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "AddStreamsBroadcastInHook",
        .cpp_header = "qwen4_cuda/cuda_stream_broadcast.qkh.hpp",
    },
    makeRefFn("cuda_add_streams_broadcast_in"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const node_direct_stream_store: tree.KernelNode = tree.KernelNode.init(
    "cuda_direct_stream_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "r_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN_GRP,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "DirectStreamStoreF32",
        .cpp_header = "qwen4_cuda/cuda_stream_broadcast.qkh.hpp",
    },
    makeRefFn("cuda_direct_stream_store"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

const STREAM_BROADCAST_OPERANDS = [_]c.OperandDecl{
    .{ .name = "n_embd", .spec = .scalar_u32, .required = true },
    .{ .name = "hc", .spec = .scalar_u32, .required = true },
};

pub const graph_cuda_broadcast_streams: tree.Graph = makeCudaMapGraph(
    "qwen4_cuda_broadcast_streams",
    "CudaStreamBroadcastCore",
    "qwen4_cuda/cuda_stream_broadcast.qkh.hpp",
    &STREAM_BROADCAST_OPERANDS,
    VT_F32,
    VT_F32,
    &node_broadcast_copy_in,
    &node_direct_stream_store,
);

pub const graph_cuda_add_streams_broadcast: tree.Graph = makeCudaMapGraph(
    "qwen4_cuda_add_streams_broadcast",
    "CudaStreamBroadcastCore",
    "qwen4_cuda/cuda_stream_broadcast.qkh.hpp",
    &STREAM_BROADCAST_OPERANDS,
    VT_F32,
    VT_F32,
    &node_add_streams_broadcast_in,
    &node_direct_stream_store,
);

// ── 3. Per-Row Sigmoid Gate Scale (`CudaRowScaleCore`, SM120 PDL) ────────────

pub const node_fast_sigmoid_gate_loader: tree.KernelNode = tree.KernelNode.init(
    "cuda_fast_sigmoid_gate_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "gate", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "FastSigmoidGateLoader",
        .cpp_header = "qwen4_cuda/cuda_row_scale.qkh.hpp",
    },
    makeRefFn("cuda_fast_sigmoid_gate_loader"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const node_inplace_row_scale_store: tree.KernelNode = tree.KernelNode.init(
    "cuda_inplace_row_scale_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "InPlaceRowScaleStoreF32",
        .cpp_header = "qwen4_cuda/cuda_row_scale.qkh.hpp",
    },
    makeRefFn("cuda_inplace_row_scale_store"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

const ROW_SCALE_OPERANDS = [_]c.OperandDecl{
    .{ .name = "n_embd", .spec = .scalar_u32, .required = true },
};

pub const graph_cuda_sigmoid_scale_rows: tree.Graph = makeCudaMapGraph(
    "qwen4_cuda_sigmoid_scale_rows",
    "CudaRowScaleCore",
    "qwen4_cuda/cuda_row_scale.qkh.hpp",
    &ROW_SCALE_OPERANDS,
    VT_F32,
    VT_F32,
    &node_fast_sigmoid_gate_loader,
    &node_inplace_row_scale_store,
);

// ── 4. MoE Weighted Combine + Shared Residual (`CudaMoeCombineCore`, SM120 PDL) ──

pub const node_moe_weighted_plus_shared: tree.KernelNode = tree.KernelNode.init(
    "cuda_moe_weighted_plus_shared",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "parts", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "shared", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN_GRP,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MoeWeightedPlusSharedLoader",
        .cpp_header = "qwen4_cuda/cuda_moe_combine.qkh.hpp",
    },
    makeRefFn("cuda_moe_weighted_plus_shared"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const node_moe_direct_store: tree.KernelNode = tree.KernelNode.init(
    "cuda_moe_direct_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL_LEN,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "MoeDirectStoreF32",
        .cpp_header = "qwen4_cuda/cuda_moe_combine.qkh.hpp",
    },
    makeRefFn("cuda_moe_direct_store"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

const MOE_COMBINE_OPERANDS = [_]c.OperandDecl{
    .{ .name = "n_embd", .spec = .scalar_u32, .required = true },
    .{ .name = "k_used", .spec = .scalar_u32, .required = true },
};

pub const graph_cuda_moe_combine: tree.Graph = makeCudaMapGraph(
    "qwen4_cuda_moe_combine",
    "CudaMoeCombineCore",
    "qwen4_cuda/cuda_moe_combine.qkh.hpp",
    &MOE_COMBINE_OPERANDS,
    VT_F32,
    VT_F32,
    &node_moe_weighted_plus_shared,
    &node_moe_direct_store,
);

// ── 5. Hyper-Connection Residual Write (`CudaHcPostCore`) ───────────────────

pub const node_ggml_scale_sigmoid_inject: tree.KernelNode = tree.KernelNode.init(
    "cuda_ggml_scale_sigmoid_inject",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inject", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "inv_hc", .spec = .scalar_f32, .required = true },
        },
        .needs_context = CTX_GROUP_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GgmlScaleSigmoidInjectLoader",
        .cpp_header = "qwen4_cuda/cuda_hc_post.qkh.hpp",
    },
    makeRefFn("cuda_ggml_scale_sigmoid_inject"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const node_hc_fma_residual_store: tree.KernelNode = tree.KernelNode.init(
    "cuda_hc_fma_residual_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "residual", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "block_out", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_ROW_COL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "HcFmaResidualStoreF32",
        .cpp_header = "qwen4_cuda/cuda_hc_post.qkh.hpp",
    },
    makeRefFn("cuda_hc_fma_residual_store"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const graph_cuda_gr_post: tree.Graph = makeCudaMapGraph(
    "qwen4_cuda_gr_post",
    "CudaHcPostCore",
    "qwen4_cuda/cuda_hc_post.qkh.hpp",
    &STREAM_BROADCAST_OPERANDS,
    VT_F32,
    VT_F32,
    &node_ggml_scale_sigmoid_inject,
    &node_hc_fma_residual_store,
);

// ── 6. Draft-Vocabulary Unmapped Slot Mask (`CudaVocabMaskCore`) ────────────

pub const node_negative_map_id_loader: tree.KernelNode = tree.KernelNode.init(
    "cuda_negative_map_id_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "vocab_map", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "NegativeMapIdLoader",
        .cpp_header = "qwen4_cuda/cuda_vocab_mask.qkh.hpp",
    },
    makeRefFn("cuda_negative_map_id_loader"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const node_neginf_mask_store: tree.KernelNode = tree.KernelNode.init(
    "cuda_neginf_mask_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "NegInfMaskStoreF32",
        .cpp_header = "qwen4_cuda/cuda_vocab_mask.qkh.hpp",
    },
    makeRefFn("cuda_neginf_mask_store"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

const COUNT_OPERANDS = [_]c.OperandDecl{
    .{ .name = "count", .spec = .scalar_u32, .required = true },
};

pub const graph_cuda_mask_unmapped: tree.Graph = makeCudaMapGraph(
    "qwen4_cuda_mask_unmapped",
    "CudaVocabMaskCore",
    "qwen4_cuda/cuda_vocab_mask.qkh.hpp",
    &COUNT_OPERANDS,
    VT_I32,
    VT_F32,
    &node_negative_map_id_loader,
    &node_neginf_mask_store,
);

// ── 7 & 8. Typed GPU Copy Cores (`CudaCopyI32Core`, `CudaCopyF4Core`) ───────

pub const node_direct_i32_loader: tree.KernelNode = tree.KernelNode.init(
    "cuda_direct_i32_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "src", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "DirectI32Loader",
        .cpp_header = "qwen4_cuda/cuda_copy.qkh.hpp",
    },
    makeRefFn("cuda_direct_i32_loader"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const node_direct_i32_store: tree.KernelNode = tree.KernelNode.init(
    "cuda_direct_i32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "dst", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        },
        .needs_context = CTX_COL_ONLY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "DirectI32Store",
        .cpp_header = "qwen4_cuda/cuda_copy.qkh.hpp",
    },
    makeRefFn("cuda_direct_i32_store"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const node_direct_f32_loader: tree.KernelNode = tree.KernelNode.init(
    "cuda_direct_f32_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "src", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "DirectF32Loader",
        .cpp_header = "qwen4_cuda/cuda_copy.qkh.hpp",
    },
    makeRefFn("cuda_direct_f32_loader"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

pub const node_direct_f32_store: tree.KernelNode = tree.KernelNode.init(
    "cuda_direct_f32_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1D,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "dst", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = CTX_ROW_COL,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "DirectF32Store",
        .cpp_header = "qwen4_cuda/cuda_copy.qkh.hpp",
    },
    makeRefFn("cuda_direct_f32_store"),
    CUDA_ONLY_BACKEND,
    null,
    null,
);

const N4_OPERANDS = [_]c.OperandDecl{
    .{ .name = "n4", .spec = .scalar_u32, .required = true },
};

pub const graph_cuda_copy_i32: tree.Graph = makeCudaMapGraph(
    "qwen4_cuda_copy_i32",
    "CudaCopyI32Core",
    "qwen4_cuda/cuda_copy.qkh.hpp",
    &COUNT_OPERANDS,
    VT_I32,
    VT_I32,
    &node_direct_i32_loader,
    &node_direct_i32_store,
);

pub const graph_cuda_copy_f4: tree.Graph = makeCudaMapGraph(
    "qwen4_cuda_copy_f4",
    "CudaCopyF4Core",
    "qwen4_cuda/cuda_copy.qkh.hpp",
    &N4_OPERANDS,
    VT_F32,
    VT_F32,
    &node_direct_f32_loader,
    &node_direct_f32_store,
);

pub const ALL_GRAPHS = [_]GraphEntry{
    .{ .graph = graph_cuda_broadcast_streams, .math_mode = "strict", .uses_pdl = false },
    .{ .graph = graph_cuda_add_streams_broadcast, .math_mode = "strict", .uses_pdl = false },
    .{ .graph = graph_cuda_sigmoid_scale_rows, .math_mode = "fast", .uses_pdl = true },
    .{ .graph = graph_cuda_moe_combine, .math_mode = "strict", .uses_pdl = true },
    .{ .graph = graph_cuda_gr_post, .math_mode = "strict", .uses_pdl = false },
    .{ .graph = graph_cuda_mask_unmapped, .math_mode = "strict", .uses_pdl = false },
    .{ .graph = graph_cuda_copy_i32, .math_mode = "strict", .uses_pdl = false },
    .{ .graph = graph_cuda_copy_f4, .math_mode = "strict", .uses_pdl = false },
};

/// Returns the comptime CUDA ABI buffer slot index for a named buffer operand on `root`.
pub fn bufSlot(comptime root: tree.Root, comptime name: []const u8) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk params.deriveRootAbiLayout(root, .cuda);
    };
    inline for (abi.buffers) |b| {
        if (std.mem.eql(u8, b.name, name)) return b.index;
    }
    @compileError("qwen4_cuda: unknown buffer operand '" ++ name ++ "' on graph '" ++ root.id() ++ "'");
}

/// Returns the comptime CUDA ABI parameter struct slot index on `root`.
pub fn paramsSlot(comptime root: tree.Root) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk params.deriveRootAbiLayout(root, .cuda);
    };
    return abi.params_buffer_index;
}

/// Returns the comptime CUDA `Params` byte size on `root`.
pub fn paramsSize(comptime root: tree.Root) usize {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk params.deriveRootAbiLayout(root, .cuda);
    };
    return abi.params_size;
}

test "qwen4_cuda kgdag_graphs: all 8 CUDA KGDAGs validate and derive exact CUDA ABI layouts" {
    @setEvalBranchQuota(500_000);
    inline for (ALL_GRAPHS) |entry| {
        const root = entry.graph.single;
        comptime {
            const ok_be = tree.backendIntersection(root);
            if (!ok_be.cuda) @compileError("CUDA KGDAG missing .cuda backend: " ++ root.id());
        }
        const abi = comptime params.deriveRootAbiLayout(root, .cuda);
        try std.testing.expect(abi.buffers.len >= 2);
        try std.testing.expect(abi.hasParamsBinding());
        try std.testing.expectEqual(@as(u32, @intCast(abi.buffers.len)), abi.params_buffer_index);
    }

    // Pin exact ABI slot indices & Params sizes for served kernels.
    try std.testing.expectEqual(@as(u32, 0), bufSlot(graph_cuda_broadcast_streams.single, "src"));
    try std.testing.expectEqual(@as(u32, 1), bufSlot(graph_cuda_broadcast_streams.single, "r_out"));
    try std.testing.expectEqual(@as(u32, 2), paramsSlot(graph_cuda_broadcast_streams.single));
    try std.testing.expectEqual(@as(usize, 8), paramsSize(graph_cuda_broadcast_streams.single));

    try std.testing.expectEqual(@as(u32, 0), bufSlot(graph_cuda_add_streams_broadcast.single, "h_in"));
    try std.testing.expectEqual(@as(u32, 1), bufSlot(graph_cuda_add_streams_broadcast.single, "e_in"));
    try std.testing.expectEqual(@as(u32, 2), bufSlot(graph_cuda_add_streams_broadcast.single, "r_out"));
    try std.testing.expectEqual(@as(u32, 3), paramsSlot(graph_cuda_add_streams_broadcast.single));
    try std.testing.expectEqual(@as(usize, 8), paramsSize(graph_cuda_add_streams_broadcast.single));

    try std.testing.expectEqual(@as(u32, 0), bufSlot(graph_cuda_sigmoid_scale_rows.single, "gate"));
    try std.testing.expectEqual(@as(u32, 1), bufSlot(graph_cuda_sigmoid_scale_rows.single, "out"));
    try std.testing.expectEqual(@as(u32, 2), paramsSlot(graph_cuda_sigmoid_scale_rows.single));
    try std.testing.expectEqual(@as(usize, 4), paramsSize(graph_cuda_sigmoid_scale_rows.single));

    try std.testing.expectEqual(@as(u32, 0), bufSlot(graph_cuda_moe_combine.single, "parts"));
    try std.testing.expectEqual(@as(u32, 1), bufSlot(graph_cuda_moe_combine.single, "weights"));
    try std.testing.expectEqual(@as(u32, 2), bufSlot(graph_cuda_moe_combine.single, "shared"));
    try std.testing.expectEqual(@as(u32, 3), bufSlot(graph_cuda_moe_combine.single, "out"));
    try std.testing.expectEqual(@as(u32, 4), paramsSlot(graph_cuda_moe_combine.single));
    try std.testing.expectEqual(@as(usize, 8), paramsSize(graph_cuda_moe_combine.single));

    try std.testing.expectEqual(@as(u32, 0), bufSlot(graph_cuda_gr_post.single, "inject"));
    try std.testing.expectEqual(@as(u32, 1), bufSlot(graph_cuda_gr_post.single, "residual"));
    try std.testing.expectEqual(@as(u32, 2), bufSlot(graph_cuda_gr_post.single, "block_out"));
    try std.testing.expectEqual(@as(u32, 3), bufSlot(graph_cuda_gr_post.single, "out"));
    try std.testing.expectEqual(@as(u32, 4), paramsSlot(graph_cuda_gr_post.single));
    try std.testing.expectEqual(@as(usize, 12), paramsSize(graph_cuda_gr_post.single));

    try std.testing.expectEqual(@as(u32, 0), bufSlot(graph_cuda_mask_unmapped.single, "vocab_map"));
    try std.testing.expectEqual(@as(u32, 1), bufSlot(graph_cuda_mask_unmapped.single, "logits"));
    try std.testing.expectEqual(@as(u32, 2), paramsSlot(graph_cuda_mask_unmapped.single));
    try std.testing.expectEqual(@as(usize, 4), paramsSize(graph_cuda_mask_unmapped.single));

    try std.testing.expectEqual(@as(u32, 0), bufSlot(graph_cuda_copy_i32.single, "src"));
    try std.testing.expectEqual(@as(u32, 1), bufSlot(graph_cuda_copy_i32.single, "dst"));
    try std.testing.expectEqual(@as(u32, 2), paramsSlot(graph_cuda_copy_i32.single));
    try std.testing.expectEqual(@as(usize, 4), paramsSize(graph_cuda_copy_i32.single));

    try std.testing.expectEqual(@as(u32, 0), bufSlot(graph_cuda_copy_f4.single, "src"));
    try std.testing.expectEqual(@as(u32, 1), bufSlot(graph_cuda_copy_f4.single, "dst"));
    try std.testing.expectEqual(@as(u32, 2), paramsSlot(graph_cuda_copy_f4.single));
    try std.testing.expectEqual(@as(usize, 4), paramsSize(graph_cuda_copy_f4.single));
}
