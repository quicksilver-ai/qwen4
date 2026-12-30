// SPDX-License-Identifier: Apache-2.0
//! Single-owner fail-closed per-kernel `op_contract` definitions and validators for the
//! NVIDIA CUDA SM120 Qwen4 executor (`cuda_executor.zig`, `cuda_prefill.zig`, `cuda_mtp.zig`).
//!
//! Aligned with Metal `groups/qwen4_model/src/contracts.zig` and AMD `src/rdna_contracts.zig`:
//! - Zero wildcard ticket fallback: every dispatched CUDA fusion op resolves to a narrow
//!   `ContractSpec` naming its exact kernel group, cubin unit stems, regime, and launch policy.
//! - Every bound buffer sub-slice `[off, off + needed_bytes)` is checked fail-closed for:
//!   1. read-only `.weights` / `.mtp_weights` protection (no `.wo` / `.rw` slot in weights),
//!   2. required byte alignment (`256 B` TMA/FP4, `16 B` vector/Q8, `4 B` F32/I32, `2 B` BF16/F16),
//!   3. checked arithmetic (`checkedMulU64` / `checkedAddU64`, zero silent overflow),
//!   4. arena capacity bounds (`off + needed_bytes <= arena_cap`),
//!   5. written-buffer non-aliasing unless explicitly authorized by `in_place_with`,
//!   6. regime & multi-stream CUDA Graph lane policy validation (`lane < MAX_GRAPH_LANES`).

const std = @import("std");
const qs = @import("quicksilver");
const cuda_plan = @import("routes/cuda/plan.zig");
const qwen4_cuda = @import("qwen4_cuda");

pub const op_contract = qs.op_contract;
pub const FusionGraphId = qwen4_cuda.graphs.FusionGraphId;
pub const LaunchPolicy = qwen4_cuda.units.LaunchPolicy;
pub const Regime = qwen4_cuda.graphs.Regime;

pub const BufKind = enum(u8) {
    weights,
    state,
    scratch,
    host_pinned,
    mtp_weights,
    mtp_scratch,

    pub fn isReadOnly(self: BufKind) bool {
        return self == .weights or self == .mtp_weights;
    }
};

pub const AccessRole = enum(u8) {
    ro,
    wo,
    rw,

    pub fn writes(self: AccessRole) bool {
        return self == .wo or self == .rw;
    }
};

pub const SlotBinding = struct {
    name: []const u8,
    kind: BufKind,
    role: AccessRole,
    off: u64,
    bytes: u64,
    arena_cap: u64,
    align_bytes: u64,
    /// Optional index of another slot permitted to alias with this written slot (true in-place ops).
    in_place_with: ?usize = null,
};

pub const LaneSpanCheck = struct {
    lane: u8,
    fork_before_cmd: u32,
    start_cmd: u32,
    end_cmd: u32,
    join_before_cmd: u32,
    total_cmds: u32,
    disable_pdl: bool,
};

pub const DispatchDims = struct {
    m: u32,
    pos: u32,
    max_cells: u32,
    layer_idx: u32,
    smem_bytes: u32,
    /// Optional multi-stream lane span when validating a CUDA Graph fork/join dispatch.
    lane_span: ?LaneSpanCheck = null,
};

pub const ContractError = error{
    ReadOnlyBufferWritten,
    MisalignedBuffer,
    ZeroSizedBinding,
    IntegerOverflow,
    BufferOutOfBounds,
    AliasingViolation,
    RegimeDimensionOutOfBounds,
    PositionOutOfBounds,
    LayerOutOfBounds,
    SharedMemoryExceeded,
    InvalidLaneSpan,
    UnregisteredUnit,
};

/// Maximum dynamic shared memory allowed on SM120 (RTX 5090: 100 KiB opt-in per block).
pub const SM120_MAX_SMEM_BYTES: u32 = 101_376;

pub fn checkedMulU64(a: u64, b: u64) ContractError!u64 {
    return std.math.mul(u64, a, b) catch error.IntegerOverflow;
}

pub fn checkedAddU64(a: u64, b: u64) ContractError!u64 {
    return std.math.add(u64, a, b) catch error.IntegerOverflow;
}

pub fn validateBinding(s: SlotBinding) ContractError!void {
    if (s.bytes == 0) return error.ZeroSizedBinding;
    if (s.role.writes() and s.kind.isReadOnly()) return error.ReadOnlyBufferWritten;
    if (s.align_bytes == 0 or (s.align_bytes & (s.align_bytes - 1)) != 0) return error.MisalignedBuffer;
    if ((s.off & (s.align_bytes - 1)) != 0) return error.MisalignedBuffer;
    const end = try checkedAddU64(s.off, s.bytes);
    if (end > s.arena_cap) return error.BufferOutOfBounds;
}

fn rangesOverlap(a0: u64, a1: u64, b0: u64, b1: u64) bool {
    return a0 < b1 and b0 < a1;
}

pub fn validateLaneSpan(span: LaneSpanCheck) ContractError!void {
    if (span.lane == 0 or span.lane >= qwen4_cuda.graphs.MAX_GRAPH_LANES) return error.InvalidLaneSpan;
    if (span.start_cmd > span.end_cmd) return error.InvalidLaneSpan;
    if (span.fork_before_cmd > span.start_cmd) return error.InvalidLaneSpan;
    if (span.join_before_cmd <= span.end_cmd) return error.InvalidLaneSpan;
    if (span.join_before_cmd > span.total_cmds) return error.InvalidLaneSpan;
}

/// Fail-closed validation of a CUDA fusion-graph dispatch before encoding onto `qs.Encoder`.
pub fn validateFusionDispatch(
    graph_id: FusionGraphId,
    unit_stem: []const u8,
    dims: DispatchDims,
    slots: []const SlotBinding,
) ContractError!void {
    const fg = qwen4_cuda.graphs.findGraph(graph_id);

    // 1. Unit must be registered in `qwen4_cuda` and authorized by this fusion graph.
    if (qwen4_cuda.units.findUnit(unit_stem) == null) return error.UnregisteredUnit;
    var authorized = false;
    for (fg.unit_stems) |s| {
        if (std.mem.eql(u8, s, unit_stem)) {
            authorized = true;
            break;
        }
    }
    if (!authorized) return error.UnregisteredUnit;

    // 2. Regime, layer, position, and SMEM bounds.
    if (dims.m == 0) return error.RegimeDimensionOutOfBounds;
    switch (fg.regime) {
        .decode_m1, .verify_m2_8, .mtp_draft => {
            if (dims.m > cuda_plan.MAX_DECODE_BATCH) return error.RegimeDimensionOutOfBounds;
        },
        .prefill, .mtp_prefill => {
            if (dims.m > cuda_plan.MAX_PREFILL_CHUNK) return error.RegimeDimensionOutOfBounds;
        },
        .commit => {
            if (dims.m > cuda_plan.MAX_DECODE_BATCH) return error.RegimeDimensionOutOfBounds;
        },
    }
    if (dims.max_cells == 0 or dims.pos >= dims.max_cells) return error.PositionOutOfBounds;
    if (dims.layer_idx >= cuda_plan.SUPPORTED_NUM_LAYERS) return error.LayerOutOfBounds;
    if (dims.smem_bytes > SM120_MAX_SMEM_BYTES) return error.SharedMemoryExceeded;

    if (dims.lane_span) |span| {
        try validateLaneSpan(span);
    }

    // 3. Per-slot read-only, alignment, overflow, and arena-capacity validation.
    for (slots) |s| {
        try validateBinding(s);
    }

    // 4. Written-buffer non-aliasing across all pairs in the same `BufKind`.
    for (slots, 0..) |a, i| {
        if (!a.role.writes()) continue;
        const a1 = try checkedAddU64(a.off, a.bytes);
        for (slots, 0..) |b, j| {
            if (i == j) continue;
            if (a.kind != b.kind) continue;
            if (a.in_place_with != null and a.in_place_with.? == j) continue;
            if (b.in_place_with != null and b.in_place_with.? == i) continue;
            const b1 = try checkedAddU64(b.off, b.bytes);
            if (rangesOverlap(a.off, a1, b.off, b1)) return error.AliasingViolation;
        }
    }
}

/// Validates the overlaid `PrefillState.buf` `o.R` widening invariant (Step 6 memory layout):
/// `encodePleBatch` and `MtpDrafter.prefillBatched` scratch MUST start at or past
/// `region_off + CHUNK_MAX * HC_DIM * @sizeOf(u16)` (`+40 MiB` at `CHUNK_MAX = 2560`) so
/// `o.R` widening into `[region_off .. region_off + r_bf16_bytes)` can never alias live scratch.
pub fn validatePrefillRegionOverlay(
    r_off: u64,
    r_bf16_bytes: u64,
    region_off: u64,
    ple_scratch_off: u64,
    buf_cap: u64,
) ContractError!void {
    const expected_r_bytes: u64 = @as(u64, cuda_plan.MAX_PREFILL_CHUNK) * @as(u64, cuda_plan.SUPPORTED_HC_COUNT) * @as(u64, cuda_plan.SUPPORTED_HIDDEN_SIZE) * 2;
    if (r_bf16_bytes != expected_r_bytes) return error.RegimeDimensionOutOfBounds;
    const r_end = try checkedAddU64(r_off, r_bf16_bytes);
    if (r_end > region_off) return error.AliasingViolation;
    const widened_end = try checkedAddU64(region_off, r_bf16_bytes);
    if (ple_scratch_off < widened_end) return error.AliasingViolation;
    if (widened_end > buf_cap) return error.BufferOutOfBounds;
}

// ============================================================================
// Unit & Negative Mutant Tests (Fail-Closed Contract Proof)
// ============================================================================

test "cuda_contracts: valid MoE NVFP4 decode dispatch with Side-Stream Lane 1 passes" {
    const dims = DispatchDims{
        .m = 8,
        .pos = 1024,
        .max_cells = 32768,
        .layer_idx = 12,
        .smem_bytes = 92_544, // down_tma_128 = 90.4 KiB
        .lane_span = .{
            .lane = 1,
            .fork_before_cmd = 10,
            .start_cmd = 10,
            .end_cmd = 12,
            .join_before_cmd = 18,
            .total_cmds = 24,
            .disable_pdl = true,
        },
    };
    const slots = [_]SlotBinding{
        .{ .name = "experts_fp4", .kind = .weights, .role = .ro, .off = 0, .bytes = 1_769_488 * 256, .arena_cap = 1 << 34, .align_bytes = 256 },
        .{ .name = "x_in", .kind = .scratch, .role = .ro, .off = 0, .bytes = 8 * 2048 * 2, .arena_cap = 64 << 20, .align_bytes = 16 },
        .{ .name = "y_out", .kind = .scratch, .role = .wo, .off = 65536, .bytes = 8 * 2048 * 4, .arena_cap = 64 << 20, .align_bytes = 16 },
    };
    try validateFusionDispatch(.moe_nvfp4_shared_overlap_decode, "s2_expert_grouped", dims, &slots);
}

test "cuda_contracts (negative mutants): refuses write-to-weights, misalignment, overflow, bounds, aliasing, bad regime, bad unit, bad lane" {
    const base_dims = DispatchDims{ .m = 4, .pos = 10, .max_cells = 1024, .layer_idx = 3, .smem_bytes = 49_152 };
    const good_slots = [_]SlotBinding{
        .{ .name = "w", .kind = .weights, .role = .ro, .off = 0, .bytes = 4096, .arena_cap = 1 << 20, .align_bytes = 256 },
        .{ .name = "out", .kind = .scratch, .role = .wo, .off = 0, .bytes = 4096, .arena_cap = 1 << 20, .align_bytes = 16 },
    };

    // 1. Write to read-only weights refused
    var bad_ro = good_slots;
    bad_ro[0].role = .rw;
    try std.testing.expectError(error.ReadOnlyBufferWritten, validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", base_dims, &bad_ro));

    // 2. Misaligned TMA/weight offset refused
    var bad_align = good_slots;
    bad_align[0].off = 128;
    try std.testing.expectError(error.MisalignedBuffer, validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", base_dims, &bad_align));

    // 3. Overflow refused (16-byte aligned offset so alignment passes and checkedAddU64 trips)
    var bad_ovf = good_slots;
    bad_ovf[1].off = std.math.maxInt(u64) - 15;
    try std.testing.expectError(error.IntegerOverflow, validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", base_dims, &bad_ovf));

    // 4. Out-of-bounds refused
    var bad_oob = good_slots;
    bad_oob[1].off = (1 << 20) - 2048;
    try std.testing.expectError(error.BufferOutOfBounds, validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", base_dims, &bad_oob));

    // 5. Written-buffer aliasing refused (and allowed only when in_place_with matches)
    const aliased = [_]SlotBinding{
        .{ .name = "a", .kind = .scratch, .role = .ro, .off = 1024, .bytes = 4096, .arena_cap = 1 << 20, .align_bytes = 16 },
        .{ .name = "b", .kind = .scratch, .role = .wo, .off = 2048, .bytes = 4096, .arena_cap = 1 << 20, .align_bytes = 16 },
    };
    try std.testing.expectError(error.AliasingViolation, validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", base_dims, &aliased));

    var in_place_ok = aliased;
    in_place_ok[1].in_place_with = 0;
    try validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", base_dims, &in_place_ok);

    // 6. Decode regime M = MAX_DECODE_BATCH (16) passes; M > MAX_DECODE_BATCH (17) refused.
    var max_m = base_dims;
    max_m.m = cuda_plan.MAX_DECODE_BATCH;
    try validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", max_m, &good_slots);

    var bad_m = base_dims;
    bad_m.m = cuda_plan.MAX_DECODE_BATCH + 1;
    try std.testing.expectError(error.RegimeDimensionOutOfBounds, validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", bad_m, &good_slots));

    // 7. Unauthorized cubin unit for this graph refused
    try std.testing.expectError(error.UnregisteredUnit, validateFusionDispatch(.qsa_3way_overlap_decode, "moe_fp4", base_dims, &good_slots));

    // 8. Invalid CUDA Graph lane (>= MAX_GRAPH_LANES or join <= end) refused
    var bad_lane = base_dims;
    bad_lane.lane_span = .{ .lane = 3, .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 2, .join_before_cmd = 3, .total_cmds = 4, .disable_pdl = false };
    try std.testing.expectError(error.InvalidLaneSpan, validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", bad_lane, &good_slots));

    // 9. SM120 SMEM limit exceeded refused
    var bad_smem = base_dims;
    bad_smem.smem_bytes = SM120_MAX_SMEM_BYTES + 1;
    try std.testing.expectError(error.SharedMemoryExceeded, validateFusionDispatch(.qsa_3way_overlap_decode, "qsa_dec_fused", bad_smem, &good_slots));
}

test "cuda_contracts: PrefillState o.R widening overlay refuses PLE scratch collision at +0" {
    const r_bytes: u64 = @as(u64, cuda_plan.MAX_PREFILL_CHUNK) * @as(u64, cuda_plan.SUPPORTED_HC_COUNT) * @as(u64, cuda_plan.SUPPORTED_HIDDEN_SIZE) * 2;
    const buf_cap: u64 = 2 * r_bytes + (64 << 20);
    // Valid: o.R at 0..r_bytes, region at r_bytes, PLE scratch starts at 2*r_bytes
    try validatePrefillRegionOverlay(0, r_bytes, r_bytes, 2 * r_bytes, buf_cap);
    // Mutant (reproduces Step 6 first_diff=4 bug): PLE scratch at region + 0 must fail closed!
    try std.testing.expectError(error.AliasingViolation, validatePrefillRegionOverlay(0, r_bytes, r_bytes, r_bytes, buf_cap));
}
