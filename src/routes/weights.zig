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

pub const AffineQuantMode = enum(u8) {
    affine,
};

pub const AffineQuantSpec = struct {
    bits: u32 = 4,
    group_size: u32 = 64,
    mode: AffineQuantMode = .affine,

    pub fn isValidBits(bits: u32) bool {
        return switch (bits) {
            2, 3, 4, 5, 6, 8 => true,
            else => false,
        };
    }

    pub fn isValidGroupSize(group_size: u32) bool {
        return switch (group_size) {
            32, 64, 128 => true,
            else => false,
        };
    }

    pub fn isSupported(self: AffineQuantSpec) bool {
        return isValidBits(self.bits) and isValidGroupSize(self.group_size);
    }

    pub fn isQ4G64(self: AffineQuantSpec) bool {
        return self.mode == .affine and self.bits == 4 and self.group_size == 64;
    }
};

pub const ValidationError = error{
    NonContiguousLayout,
    InvalidDimensions,
    InvalidGroupSize,
    InvalidBlockSize,
    InvalidQuantBits,
    WeightDtypeMismatch,
    WeightShapeMismatch,
    ScaleShapeMismatch,
    ScaleDtypeMismatch,
    BiasShapeMismatch,
    BiasDtypeMismatch,
    RouterLogitsMustBeF32,
    PleTableExceedsPageIndexLimit,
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

fn validateAffineSpec(spec: AffineQuantSpec) ValidationError!void {
    if (!AffineQuantSpec.isValidBits(spec.bits)) return error.InvalidQuantBits;
    if (!AffineQuantSpec.isValidGroupSize(spec.group_size)) return error.InvalidGroupSize;
}

/// Cross-checks packed SafeTensors last dimensions `(w_last, s_last)` against `spec`
/// and returns the inferred logical inner dimension `K`.
/// Fails closed with `error.ScaleShapeMismatch` if `config.json` quant spec disagrees with
/// SafeTensors `(w_last, s_last)` shapes (including when `(w_last * 32) % spec.bits != 0`).
pub fn inferLogicalK(w_last: u64, s_last: u64, spec: AffineQuantSpec) ValidationError!u64 {
    try validateAffineSpec(spec);
    if (w_last == 0 or s_last == 0) return error.InvalidDimensions;
    const k_from_s = std.math.mul(u64, s_last, spec.group_size) catch return error.InvalidDimensions;
    const total_bits = std.math.mul(u64, w_last, 32) catch return error.InvalidDimensions;
    if ((total_bits % spec.bits) != 0) return error.ScaleShapeMismatch;
    const k_from_w = total_bits / spec.bits;
    if (k_from_w != k_from_s) return error.ScaleShapeMismatch;
    return k_from_s;
}

/// Validates a 2D MLX affine quantized linear weight triplet (`w`, `scales`, `biases`)
/// against logical `[rows, k]` dimensions for any supported `(bits ∈ {2,3,4,5,6,8},
/// group_size ∈ {32,64,128})` spec.
pub fn validateAffineQuant(
    rows: u64,
    k: u64,
    w_shape: [2]u64,
    w_dtype: DTypeTag,
    s_shape: [2]u64,
    s_dtype: DTypeTag,
    b_shape: [2]u64,
    b_dtype: DTypeTag,
    spec: AffineQuantSpec,
) ValidationError!void {
    try validateAffineSpec(spec);
    if (rows == 0 or k == 0) return error.InvalidDimensions;
    if ((k % spec.group_size) != 0) return error.InvalidGroupSize;
    const prod_bits = std.math.mul(u64, k, spec.bits) catch return error.InvalidDimensions;
    if ((prod_bits % 32) != 0) return error.InvalidDimensions;
    if (w_dtype != .u32) return error.WeightDtypeMismatch;

    const expected_w_last = prod_bits / 32;
    if (w_shape[0] != rows or w_shape[1] != expected_w_last) return error.WeightShapeMismatch;

    const groups = k / spec.group_size;
    if (s_shape[0] != rows or s_shape[1] != groups) return error.ScaleShapeMismatch;
    if (s_dtype != .bf16 and s_dtype != .f16 and s_dtype != .f32) return error.ScaleDtypeMismatch;

    if (b_shape[0] != s_shape[0] or b_shape[1] != s_shape[1]) return error.BiasShapeMismatch;
    if (b_dtype != s_dtype) return error.BiasDtypeMismatch;
}

/// Validates a 3D MLX affine quantized MoE expert weight triplet (`[E, n_dim, ...]`)
/// against logical `[num_experts, n_dim, k_dim]` dimensions for any supported
/// `(bits ∈ {2,3,4,5,6,8}, group_size ∈ {32,64,128})` spec.
pub fn validateAffineQuantMoe(
    num_experts: u64,
    n_dim: u64,
    k_dim: u64,
    w_shape: [3]u64,
    w_dtype: DTypeTag,
    s_shape: [3]u64,
    s_dtype: DTypeTag,
    b_shape: [3]u64,
    b_dtype: DTypeTag,
    spec: AffineQuantSpec,
) ValidationError!void {
    try validateAffineSpec(spec);
    if (num_experts == 0 or n_dim == 0 or k_dim == 0) return error.InvalidDimensions;
    if ((k_dim % spec.group_size) != 0) return error.InvalidGroupSize;
    const prod_bits = std.math.mul(u64, k_dim, spec.bits) catch return error.InvalidDimensions;
    if ((prod_bits % 32) != 0) return error.InvalidDimensions;
    if (w_dtype != .u32) return error.WeightDtypeMismatch;

    const expected_w_last = prod_bits / 32;
    if (w_shape[0] != num_experts or w_shape[1] != n_dim or w_shape[2] != expected_w_last) {
        return error.WeightShapeMismatch;
    }

    const groups = k_dim / spec.group_size;
    if (s_shape[0] != num_experts or s_shape[1] != n_dim or s_shape[2] != groups) {
        return error.ScaleShapeMismatch;
    }
    if (s_dtype != .bf16 and s_dtype != .f16 and s_dtype != .f32) return error.ScaleDtypeMismatch;

    if (b_shape[0] != s_shape[0] or b_shape[1] != s_shape[1] or b_shape[2] != s_shape[2]) {
        return error.BiasShapeMismatch;
    }
    if (b_dtype != s_dtype) return error.BiasDtypeMismatch;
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
    validateAffineQuant(
        n_dim,
        k_dim,
        w_shape,
        w_dtype,
        scales_shape,
        scales_dtype,
        biases_shape,
        biases_dtype,
        .{ .bits = 4, .group_size = 64, .mode = .affine },
    ) catch |err| switch (err) {
        error.WeightShapeMismatch => return error.InvalidDimensions,
        else => return err,
    };
    if (scales_dtype != .bf16 and scales_dtype != .f16) return error.ScaleDtypeMismatch;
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
    const spec: AffineQuantSpec = .{ .bits = 4, .group_size = 64, .mode = .affine };
    validateAffineQuantMoe(
        num_experts,
        inter_dim * 2,
        k_dim,
        gu_w,
        .u32,
        gu_s,
        .bf16,
        gu_b,
        .bf16,
        spec,
    ) catch |err| switch (err) {
        error.WeightShapeMismatch => return error.InvalidDimensions,
        else => return err,
    };
    validateAffineQuantMoe(
        num_experts,
        k_dim,
        inter_dim,
        dn_w,
        .u32,
        dn_s,
        .bf16,
        dn_b,
        .bf16,
        spec,
    ) catch |err| switch (err) {
        error.WeightShapeMismatch => return error.InvalidDimensions,
        else => return err,
    };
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

/// Single-owner geometry and index limit for wrapped `uint64 [pages, 512]` PLE n-gram tables
/// (`4096 B/page = 512 u64s/page`, `#127`).
pub const PLE_WRAP_PAGE_BYTES: u64 = 4096;
pub const PLE_WRAP_ROW_ELEMS: u64 = PLE_WRAP_PAGE_BYTES / @sizeOf(u64); // 512

/// Maximum wrapped PLE page count, protecting `qs.Tensor.shape[0]: i32` (`2,147,483,647` pages
/// = `8,796,093,018,112` bytes = `8 TiB - 4 KiB`, `1,099,511,627,264` `u64` elements).
/// Every GPU kernel and host consumer of `ple_table` indexes in 64 bits:
///   - `PleGatherCore` (`ple_gather.qkh.hpp`) computes `row_id` and `row_off = row_id * row_bytes` in `ulong`;
///   - `PLE_GATHER_HOST_CONTRACT` / `PLE_GATHER_DEVICE_CONTRACT` use `IndexRule.Width.i64` (`maxInt(i64)`);
///   - `GpuPrefaultPagesCore` (`gpu_prefault_pages.qkh.hpp`) indexes `size_t` pages (`indexI64`, `shape[0]: i32` up to 32 TiB);
///   - `metal_weights`, `model_weights.requirePleHashInTable`, `checkpoint_loader`, `pack_fs`, and `verifyPleParamsMatch` use `u64`/`i64`/`usize`.
pub const MAX_PLE_WRAP_PAGES: u64 = std.math.maxInt(i32);
pub const MAX_PLE_WRAP_BYTES: u64 = MAX_PLE_WRAP_PAGES * PLE_WRAP_PAGE_BYTES;

/// Computes the `uint64 [pages, 512]` (`4096 B/page`) page count for `raw_len` bytes, rounding up
/// to whole pages. Fails closed on `raw_len == 0` or `pages > MAX_PLE_WRAP_PAGES` (`qs.Tensor.shape[0]: i32`).
pub fn pleWrapPagesCeil(raw_len: u64) ValidationError!i32 {
    if (raw_len == 0) return error.InvalidDimensions;
    const pages_u64 = (raw_len - 1) / PLE_WRAP_PAGE_BYTES + 1;
    if (pages_u64 > MAX_PLE_WRAP_PAGES) return error.PleTableExceedsPageIndexLimit;
    return @intCast(pages_u64);
}

/// Validates an exact page-aligned (`4096 B`) zero-copy `uint64 [pages, 512]` PLE table byte length
/// against the single-owner `MAX_PLE_WRAP_PAGES` (`qs.Tensor.shape[0]: i32`) limit.
pub fn validatePleTableWrap(byte_len: u64) ValidationError!u64 {
    if (byte_len == 0 or (byte_len % PLE_WRAP_PAGE_BYTES) != 0) return error.PleTablePageAlignment;
    const pages = try pleWrapPagesCeil(byte_len);
    return @intCast(pages);
}
