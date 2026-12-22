// SPDX-License-Identifier: Apache-2.0
//! Fail-closed weight, scale, bias, router, and PLE table layout validators for
//! both `routes/hint8` and `routes/oq4e`.
//!
//! Enforces three non-negotiable invariants before any GPU kernel dispatch:
//! 1. Native layout awareness: detects row-major NT (`[N, K]`, strides `[K, 1]`) and
//!    column-major transposed views (`[K, N]`, strides `[1, K]`) directly — NEVER
//!    copies weights on the hot path.
//! 2. Complete shape equality on packed weights, scales, and biases (catching any
//!    mismatched pack before GPU execution instead of reading out-of-bounds).
//! 3. Strict F32 router logits/outputs (never truncating router logits to BF16).

const std = @import("std");

pub const MatrixLayout = enum(u8) {
    /// Row-major `[rows, cols]` with strides `[cols, 1]`.
    row_major,
    /// Column-major `[rows, cols]` view with strides `[1, rows]` (e.g. `W^T` of `[cols, rows]`).
    col_major_transposed,
};

pub const DTypeTag = enum(u8) {
    f32,
    bf16,
    f16,
    i8,
    u8,
    u32,
    u64,
};

pub const MatrixViewDesc = struct {
    rows: u64,
    cols: u64,
    stride_row: u64,
    stride_col: u64,
    dtype: DTypeTag,
};

pub const ValidationError = error{
    NonContiguousLayout,
    InvalidDimensions,
    InvalidGroupSize,
    InvalidBlockSize,
    WeightDtypeMismatch,
    ScaleShapeMismatch,
    ScaleDtypeMismatch,
    BiasShapeMismatch,
    BiasDtypeMismatch,
    RouterLogitsMustBeF32,
    PleTableExceedsU32IndexLimit,
    PleTablePageAlignment,
};

/// Classifies a 2D matrix view as native row-major or native column-major transpose
/// without copying. Refuses arbitrary strided views fail-closed.
pub fn classifyMatrixLayout(v: MatrixViewDesc) ValidationError!MatrixLayout {
    if (v.rows == 0 or v.cols == 0) return error.InvalidDimensions;
    if (v.stride_col == 1 and v.stride_row == v.cols) return .row_major;
    if (v.stride_row == 1 and v.stride_col == v.rows) return .col_major_transposed;
    return error.NonContiguousLayout;
}

/// Validates a 2D MLX affine Q4-G64 linear weight triplet (`w`, `scales`, `biases`)
/// against logical `[N, K]` dimensions (`w: [N, K/8] u32`, `scales/biases: [N, K/64] bf16|f16`).
pub fn validateAffineQ4G64(
    n_dim: u64,
    k_dim: u64,
    w_shape: [2]u64,
    w_dtype: DTypeTag,
    scales_shape: [2]u64,
    scales_dtype: DTypeTag,
    biases_shape: [2]u64,
    biases_dtype: DTypeTag,
) ValidationError!void {
    if (n_dim == 0 or k_dim == 0) return error.InvalidDimensions;
    if ((k_dim % 64) != 0) return error.InvalidGroupSize;
    if (w_dtype != .u32) return error.WeightDtypeMismatch;
    if (w_shape[0] != n_dim or w_shape[1] * 8 != k_dim) return error.InvalidDimensions;

    const groups = k_dim / 64;
    if (scales_shape[0] != n_dim or scales_shape[1] != groups) return error.ScaleShapeMismatch;
    if (scales_dtype != .bf16 and scales_dtype != .f16) return error.ScaleDtypeMismatch;

    if (biases_shape[0] != n_dim or biases_shape[1] != groups) return error.BiasShapeMismatch;
    if (biases_dtype != scales_dtype) return error.BiasDtypeMismatch;
}

/// Validates 3D routed Q4-G64 MoE gate-up (`[E, 2*I, K/8]`) and down (`[E, K, I/8]`)
/// weight, scale, and bias tensors completely before dispatch.
pub fn validateAffineQ4G64Moe(
    num_experts: u64,
    k_dim: u64,
    inter_dim: u64,
    gu_w: [3]u64,
    gu_s: [3]u64,
    gu_b: [3]u64,
    dn_w: [3]u64,
    dn_s: [3]u64,
    dn_b: [3]u64,
) ValidationError!void {
    if (num_experts == 0 or k_dim == 0 or inter_dim == 0) return error.InvalidDimensions;
    if ((k_dim % 64) != 0 or (inter_dim % 64) != 0) return error.InvalidGroupSize;

    const gu_n = inter_dim * 2;
    const k_g = k_dim / 64;
    const i_g = inter_dim / 64;

    if (gu_w[0] != num_experts or gu_w[1] != gu_n or gu_w[2] * 8 != k_dim) return error.InvalidDimensions;
    if (gu_s[0] != num_experts or gu_s[1] != gu_n or gu_s[2] != k_g) return error.ScaleShapeMismatch;
    if (gu_b[0] != num_experts or gu_b[1] != gu_n or gu_b[2] != k_g) return error.BiasShapeMismatch;

    if (dn_w[0] != num_experts or dn_w[1] != k_dim or dn_w[2] * 8 != inter_dim) return error.InvalidDimensions;
    if (dn_s[0] != num_experts or dn_s[1] != k_dim or dn_s[2] != i_g) return error.ScaleShapeMismatch;
    if (dn_b[0] != num_experts or dn_b[1] != k_dim or dn_b[2] != i_g) return error.BiasShapeMismatch;
}

/// Validates a HINT8-B256F weight pair (`wq [N, K] i8`, `ws [K/256, N] f32|bf16|f16`).
pub fn validateHint8B256f(
    n_dim: u64,
    k_dim: u64,
    wq_shape: [2]u64,
    wq_dtype: DTypeTag,
    ws_shape: [2]u64,
    ws_dtype: DTypeTag,
) ValidationError!void {
    if (n_dim == 0 or k_dim == 0) return error.InvalidDimensions;
    if ((k_dim % 256) != 0) return error.InvalidBlockSize;
    if (wq_dtype != .i8) return error.WeightDtypeMismatch;
    if (wq_shape[0] != n_dim or wq_shape[1] != k_dim) return error.InvalidDimensions;

    const nb = k_dim / 256;
    if (ws_shape[0] != nb or ws_shape[1] != n_dim) return error.ScaleShapeMismatch;
    if (ws_dtype != .f32 and ws_dtype != .bf16 and ws_dtype != .f16) return error.ScaleDtypeMismatch;
}

/// Validates a 3D HINT4L-G16 MoE expert pack (`wq [E, N, K/2] u8`, `sel [E, N, K/32] u8`,
/// `ws [E, K/256, N]` or real-checkpoint `[E, N, K/256]` `f32|f16|bf16`).
pub fn validateHint4lMoe(
    num_experts: u64,
    n_dim: u64,
    k_dim: u64,
    wq_shape: [3]u64,
    wq_dtype: DTypeTag,
    ws_shape: [3]u64,
    ws_dtype: DTypeTag,
) ValidationError!void {
    if (num_experts == 0 or n_dim == 0 or k_dim == 0) return error.InvalidDimensions;
    if ((k_dim % 256) != 0) return error.InvalidBlockSize;
    if (wq_dtype != .u8) return error.WeightDtypeMismatch;
    if (wq_shape[0] != num_experts or wq_shape[1] != n_dim or wq_shape[2] * 2 != k_dim) {
        return error.InvalidDimensions;
    }
    const nb = k_dim / 256;
    const is_ebn = (ws_shape[0] == num_experts and ws_shape[1] == nb and ws_shape[2] == n_dim);
    const is_enb = (ws_shape[0] == num_experts and ws_shape[1] == n_dim and ws_shape[2] == nb);
    if (!is_ebn and !is_enb) {
        return error.ScaleShapeMismatch;
    }
    if (ws_dtype != .f32 and ws_dtype != .bf16 and ws_dtype != .f16) return error.ScaleDtypeMismatch;
}

/// Enforces strict F32 router logits/outputs and validates router weight layout without copying.
/// Accepts either `[E, K]` row-major NT or `[K, E]` column-major transposed view.
pub fn validateRouterF32(
    num_experts: u64,
    k_dim: u64,
    w_router: MatrixViewDesc,
    logits_dtype: DTypeTag,
) ValidationError!MatrixLayout {
    if (logits_dtype != .f32) return error.RouterLogitsMustBeF32;
    const layout = try classifyMatrixLayout(w_router);
    switch (layout) {
        .row_major => {
            if (w_router.rows != num_experts or w_router.cols != k_dim) return error.InvalidDimensions;
        },
        .col_major_transposed => {
            if (w_router.rows != k_dim or w_router.cols != num_experts) return error.InvalidDimensions;
        },
    }
    return layout;
}

/// Validates zero-copy `uint64 [pages, 512]` PLE table view (each page = 4096 B,
/// total u64 elements <= `maxInt(u32)` = 32 GiB).
pub fn validatePleTableWrap(byte_len: u64) ValidationError!u64 {
    if (byte_len == 0 or (byte_len % 4096) != 0) return error.PleTablePageAlignment;
    const pages = byte_len / 4096;
    const total_u64_elems = pages * 512;
    if (total_u64_elems > std.math.maxInt(u32)) return error.PleTableExceedsU32IndexLimit;
    return pages;
}
