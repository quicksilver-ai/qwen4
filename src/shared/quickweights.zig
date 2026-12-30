// SPDX-License-Identifier: Apache-2.0
//! `quickweights` (prototype inside `quicksilver-ai/qwen4` reference `qpk` repo):
//! Zero-overhead comptime-tagged tensor layouts, declarative SafeTensors weight
//! descriptors (disk axes -> in-memory axes, norm conventions, scale factors), and
//! single-owner `BufferPlan` for GPU arena sizing/dry-run/allocation.
//!
//! Designed to prevent the three recurring model-port failure classes:
//!   1. Silent axis-order / transpose mixups (e.g. `[B, HV, DK, DV]` vs `[B, HV, DV, DK]`,
//!      `[N, K]` vs `[K, N]`, `[E, N, nb]` vs `[E, nb, N]`) — caught at compile time via
//!      distinct `TypedTensor(comptime tag)` types with `@sizeOf == @sizeOf(qs.Tensor)`.
//!   2. Imperative load-time math drift (`+1` delta norms vs plain norms, `1/HC` pre-scaling,
//!      f16->bf16 coercion) — declared once per weight entry.
//!   3. Hand-duplicated scratch byte-counting vs dry-run vs runtime allocation — derived
//!      from one single-owner `BufferPlan` table so sizing and allocation cannot drift.

const std = @import("std");
const qs = @import("quicksilver");

pub const MAX_DIMS: usize = @typeInfo(@FieldType(qs.Tensor, "shape")).array.len;

pub const Error = qs.Error || error{
    DTypeMismatch,
    RankMismatch,
    ShapeMismatch,
    InvalidAxisPermutation,
    BufferPlanOverflow,
    SlotDisabled,
};

/// Symbolic axis identifiers used to distinguish semantically different tensor layouts
/// even when their numeric shapes match (e.g. `[1, 32, 128, 128]` as `dv,dk` vs `dk,dv`).
pub const Axis = enum(u8) {
    b,
    m,
    seq,
    kv,
    nb,
    h,
    hc,
    kh,
    lr,
    hq,
    hkv,
    hd,
    hk,
    hv,
    dk,
    dv,
    e,
    topk,
    i_moe,
    i_sh,
    vocab,
    out,
    in,
    k_blocks,
    conv_k,
    conv_hist,
    chunks,
    chunk_bt,
    splits,
    two,
    one,
    raw,
};

pub const NormConvention = enum(u8) {
    none,
    plain,
    delta_plus_one,
};

/// Compile-time layout, dtype, and math-convention descriptor for a `TypedTensor`.
pub const TensorLayout = struct {
    axes: []const Axis,
    dtype: qs.DType,
    norm: NormConvention = .none,

    pub fn eql(comptime a: TensorLayout, comptime b: TensorLayout) bool {
        if (a.dtype != b.dtype or a.norm != b.norm or a.axes.len != b.axes.len) return false;
        for (a.axes, b.axes) |ax, bx| {
            if (ax != bx) return false;
        }
        return true;
    }
};

/// Zero-overhead comptime-typed view over `qs.Tensor`.
/// Distinct `TensorLayout`s produce distinct Zig types so passing a `[B, HV, DK, DV]` state
/// to a kernel expecting `[B, HV, DV, DK]`, or `[N, K]` where `[K, N]` is required, is a
/// compile-time type error with zero runtime penalty.
pub fn TypedTensor(comptime layout_val: TensorLayout) type {
    comptime {
        if (layout_val.axes.len == 0 or layout_val.axes.len > MAX_DIMS) {
            @compileError("TypedTensor requires 1..MAX_DIMS axes");
        }
    }
    return struct {
        pub const layout: TensorLayout = layout_val;
        raw: qs.Tensor,

        comptime {
            if (@sizeOf(@This()) != @sizeOf(qs.Tensor)) {
                @compileError("TypedTensor must be zero-overhead over qs.Tensor");
            }
        }

        /// Wraps an untyped `qs.Tensor` after checking rank, dtype, and optional exact dims.
        pub fn wrap(t: qs.Tensor, expected_dims: ?[layout_val.axes.len]i32) Error!@This() {
            if (t.dtype != layout_val.dtype) return error.DTypeMismatch;
            if (t.ndim != layout_val.axes.len) return error.RankMismatch;
            if (expected_dims) |dims| {
                for (dims, 0..) |d, i| {
                    if (t.shape[i] != d) return error.ShapeMismatch;
                }
            }
            return .{ .raw = t };
        }

        /// Allocates a new tensor directly in `arena` with this exact typed layout.
        pub fn alloc(arena: *qs.Arena, dims: [layout_val.axes.len]i32) Error!@This() {
            const t = try arena.allocTensor(&dims, layout_val.dtype);
            return .{ .raw = t };
        }

        /// Explicit, self-documenting contiguous view reinterpretation to another `TensorLayout`.
        pub fn viewAs(
            self: @This(),
            comptime dst_layout: TensorLayout,
            dims: [dst_layout.axes.len]i32,
        ) Error!TypedTensor(dst_layout) {
            var v = try qs.Tensor.initContiguous(
                self.raw.mtlBuf(),
                self.raw.byteOffset(),
                self.raw.hostPtr(),
                &dims,
                dst_layout.dtype,
            );
            v.owner = self.raw.owner;
            return .{ .raw = v };
        }
    };
}

// ── Reference Qwen4 Typed Tensor Aliases ─────────────────────────────────────

pub const GdnStateDvDk = TypedTensor(.{ .axes = &.{ .b, .hv, .dv, .dk }, .dtype = .float32 });
pub const GdnStateDkDv = TypedTensor(.{ .axes = &.{ .b, .hv, .dk, .dv }, .dtype = .float32 });
pub const GdnConvState = TypedTensor(.{ .axes = &.{ .b, .conv_hist, .in }, .dtype = .bfloat16 });
pub const WeightNK = TypedTensor(.{ .axes = &.{ .out, .in }, .dtype = .bfloat16 });
pub const WeightKN = TypedTensor(.{ .axes = &.{ .in, .out }, .dtype = .bfloat16 });
pub const MoeScalesEbn = TypedTensor(.{ .axes = &.{ .e, .k_blocks, .out }, .dtype = .float32 });
pub const NormVecPlain = TypedTensor(.{ .axes = &.{.hd}, .dtype = .bfloat16, .norm = .plain });
pub const NormVecDelta = TypedTensor(.{ .axes = &.{.hd}, .dtype = .bfloat16, .norm = .delta_plus_one });
pub const KvCache = TypedTensor(.{ .axes = &.{ .b, .hkv, .kv, .hd }, .dtype = .bfloat16 });
pub const QsaPool = TypedTensor(.{ .axes = &.{ .b, .nb, .dk }, .dtype = .bfloat16 });

// ── Declarative SafeTensors Weight Entry Contract ────────────────────────────

pub const TransformKind = enum(u8) {
    identity,
    transpose_2d, // [D0, D1] -> [D1, D0]
    transpose_3d_12, // [D0, D1, D2] -> [D0, D2, D1] (e.g. MoE scales [E, N, nb] -> [E, nb, N])
};

/// Declarative per-weight contract binding on-disk SafeTensors axes and conventions to the
/// target in-memory `TensorLayout` expected by kernels.
pub const WeightSpec = struct {
    key_suffix: []const u8,
    disk_axes: []const Axis,
    target: TensorLayout,
    scale_factor: f32 = 1.0,

    pub fn transformKind(comptime self: WeightSpec) TransformKind {
        comptime {
            if (self.disk_axes.len != self.target.axes.len) {
                @compileError("WeightSpec rank mismatch between disk_axes and target.axes");
            }
            if (sameAxes(self.disk_axes, self.target.axes)) return .identity;
            if (self.disk_axes.len == 2 and
                self.disk_axes[0] == self.target.axes[1] and
                self.disk_axes[1] == self.target.axes[0])
            {
                return .transpose_2d;
            }
            if (self.disk_axes.len == 3 and
                self.disk_axes[0] == self.target.axes[0] and
                self.disk_axes[1] == self.target.axes[2] and
                self.disk_axes[2] == self.target.axes[1])
            {
                return .transpose_3d_12;
            }
            @compileError("WeightSpec unsupported axis permutation");
        }
    }

    fn sameAxes(comptime a: []const Axis, comptime b: []const Axis) bool {
        if (a.len != b.len) return false;
        for (a, b) |x, y| if (x != y) return false;
        return true;
    }
};

/// Host-side materialization helper for a `WeightSpec`: checks disk shape, applies the
/// declared axis transform (identity / 2D transpose / 3D axes-1,2 transpose), `+1.0` delta
/// norm offset, and optional `scale_factor` in one single place.
pub fn materializeHostF32(
    comptime spec: WeightSpec,
    disk_dims: [spec.disk_axes.len]usize,
    src: []const f32,
    dst: []f32,
) Error![spec.target.axes.len]usize {
    var total: usize = 1;
    for (disk_dims) |d| total *= d;
    if (src.len != total or dst.len != total) return error.ShapeMismatch;

    const add_v: f32 = if (spec.target.norm == .delta_plus_one) 1.0 else 0.0;
    const sc: f32 = spec.scale_factor;

    switch (comptime spec.transformKind()) {
        .identity => {
            for (src, dst) |v, *out| out.* = (v + add_v) * sc;
            return disk_dims;
        },
        .transpose_2d => {
            const d0 = disk_dims[0];
            const d1 = disk_dims[1];
            for (0..d0) |r| {
                for (0..d1) |c| {
                    dst[c * d0 + r] = (src[r * d1 + c] + add_v) * sc;
                }
            }
            return .{ d1, d0 };
        },
        .transpose_3d_12 => {
            const d0 = disk_dims[0];
            const d1 = disk_dims[1];
            const d2 = disk_dims[2];
            const plane = d1 * d2;
            for (0..d0) |e| {
                for (0..d1) |r| {
                    for (0..d2) |c| {
                        dst[e * plane + c * d1 + r] = (src[e * plane + r * d2 + c] + add_v) * sc;
                    }
                }
            }
            return .{ d0, d2, d1 };
        },
    }
}

// ── Single-Owner `BufferPlan` (replaces 3x duplicated scratch sizing/alloc) ──

/// Maximum number of logical scratch phases supported by `BufferPlan`:
///   - `phase == 0`: persistent across the entire step (never overlaid)
///   - `phase == 1..MAX_PHASES-1`: mutually exclusive transient workspaces that
///     all start at the same post-persistent arena mark (`exactBytes = persistent + max(phase_1..N)`).
pub const MAX_PHASES: usize = 8;

pub const BufferSpec = struct {
    name: []const u8,
    shape: [MAX_DIMS]i32 = @splat(0),
    ndim: u8 = 0,
    dtype: qs.DType = .bfloat16,
    enabled: bool = true,
    phase: u8 = 0,

    pub fn init(name: []const u8, dims: []const i32, dtype: qs.DType, enabled: bool) BufferSpec {
        return initInPhase(name, dims, dtype, enabled, 0);
    }

    pub fn initInPhase(name: []const u8, dims: []const i32, dtype: qs.DType, enabled: bool, phase: u8) BufferSpec {
        var s: BufferSpec = .{
            .name = name,
            .ndim = @intCast(dims.len),
            .dtype = dtype,
            .enabled = enabled,
            .phase = phase,
        };
        for (dims, 0..) |d, i| s.shape[i] = d;
        return s;
    }

    pub fn dimsSlice(self: *const BufferSpec) []const i32 {
        return self.shape[0..self.ndim];
    }

    pub fn elemBytes(self: BufferSpec) u64 {
        if (!self.enabled or self.ndim == 0) return 0;
        var elems: u64 = 1;
        for (0..self.ndim) |i| elems *= @intCast(self.shape[i]);
        return elems * self.dtype.byteSize();
    }
};

/// Single-owner GPU buffer slab planner built from `BufferSpec` entries.
/// One descriptor list drives byte budgeting (`exactBytes`), startup dry-run checks
/// (`dryRunVerify`), and per-step allocation (`allocAll`) so sizing can never drift.
/// Supports phase-overlaid transient workspaces (`phase >= 1`) that share backing memory
/// after the persistent (`phase == 0`) slab via `qs.Arena.mark()` / `restore()`.
pub fn BufferPlan(comptime max_slots: usize) type {
    return struct {
        slots: [max_slots]BufferSpec = undefined,
        len: usize = 0,

        pub fn add(self: *@This(), name: []const u8, dims: []const i32, dtype: qs.DType, enabled: bool) Error!usize {
            return self.addInPhase(name, dims, dtype, enabled, 0);
        }

        pub fn addInPhase(self: *@This(), name: []const u8, dims: []const i32, dtype: qs.DType, enabled: bool, phase: u8) Error!usize {
            if (self.len >= max_slots or phase >= MAX_PHASES) return error.BufferPlanOverflow;
            const idx = self.len;
            self.slots[idx] = BufferSpec.initInPhase(name, dims, dtype, enabled, phase);
            self.len += 1;
            return idx;
        }

        /// The end of the enabled slots of `phase`, if they are placed from `base`. The offsets are those of `qs.Arena`.
        fn phaseEnd(self: *const @This(), base: qs.quickplan.Layout, phase: usize) qs.quickplan.Layout {
            var layout = base;
            for (self.slots[0..self.len]) |s| {
                if (!s.enabled or s.phase != phase) continue;
                // A plan that does not fit in 64 bits is larger than every arena and every budget.
                _ = layout.place(s.elemBytes()) orelse return .{ .end = std.math.maxInt(u64) };
            }
            return layout;
        }

        /// The end of the persistent slots (phase 0).
        pub fn persistentBytes(self: *const @This()) u64 {
            return self.phaseEnd(.{}, 0).end;
        }

        /// The bytes that `allocAll` takes: the persistent slots, and the largest phase after them.
        pub fn exactBytes(self: *const @This()) u64 {
            const base = self.phaseEnd(.{}, 0);
            var end = base.end;
            for (1..MAX_PHASES) |phase| end = @max(end, self.phaseEnd(base, phase).end);
            return end;
        }

        /// Allocates every enabled slot in `arena` into `out_slots[0..self.len]`.
        /// Phase-0 slots are allocated first; each transient phase `p >= 1` rewinds to the
        /// post-phase-0 mark so mutually exclusive phases share memory with zero intra-phase aliasing.
        pub fn allocAll(self: *const @This(), arena: *qs.Arena, out_slots: []?qs.Tensor) Error!u64 {
            if (out_slots.len < self.len) return error.BufferPlanOverflow;
            for (self.slots[0..self.len], 0..) |s, i| {
                if (!s.enabled) {
                    out_slots[i] = null;
                    continue;
                }
                if (s.phase == 0) {
                    out_slots[i] = try arena.allocTensor(s.dimsSlice(), s.dtype);
                } else {
                    out_slots[i] = null;
                }
            }
            const phase_base = arena.mark();
            var peak_end: usize = arena.offset;
            for (1..MAX_PHASES) |p_usize| {
                const p: u8 = @intCast(p_usize);
                try arena.restore(phase_base);
                for (self.slots[0..self.len], 0..) |s, i| {
                    if (!s.enabled or s.phase != p) continue;
                    out_slots[i] = try arena.allocTensor(s.dimsSlice(), s.dtype);
                }
                if (arena.offset > peak_end) peak_end = arena.offset;
            }
            arena.offset = peak_end;
            if (peak_end > arena.high_water) arena.high_water = peak_end;
            return peak_end;
        }

        /// Resets `arena`, dry-run allocates all enabled slots across persistent + all transient
        /// phases, verifies `peak == exactBytes()`, and resets `arena` cleanly.
        pub fn dryRunVerify(self: *const @This(), arena: *qs.Arena) Error!u64 {
            try arena.reset();
            const budget = self.exactBytes();
            if (budget > arena.capacity()) return error.ArenaOutOfMemory;
            for (self.slots[0..self.len]) |s| {
                if (!s.enabled or s.phase != 0) continue;
                _ = try arena.allocTensor(s.dimsSlice(), s.dtype);
            }
            const phase_base = arena.mark();
            var peak_end: usize = arena.offset;
            for (1..MAX_PHASES) |p_usize| {
                const p: u8 = @intCast(p_usize);
                try arena.restore(phase_base);
                for (self.slots[0..self.len]) |s| {
                    if (!s.enabled or s.phase != p) continue;
                    _ = try arena.allocTensor(s.dimsSlice(), s.dtype);
                }
                if (arena.offset > peak_end) peak_end = arena.offset;
            }
            // The arena was empty, so the plan and the arena must end at the same byte.
            if (peak_end != budget) return error.ArenaOutOfMemory;
            try arena.reset();
            return peak_end;
        }
    };
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "quickweights: distinct axis tags produce distinct zero-overhead Zig types" {
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(GdnStateDvDk));
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(GdnStateDkDv));
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(WeightNK));
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(WeightKN));
    // Compile-time layout distinction: identical numeric shape [1, 32, 128, 128] f32,
    // but distinct Zig types so prefill/decode state layout mixups cannot compile.
    try std.testing.expect(GdnStateDvDk != GdnStateDkDv);
    try std.testing.expect(WeightNK != WeightKN);
    try std.testing.expect(NormVecPlain != NormVecDelta);
}

test "quickweights: WeightSpec materializes 2D transpose, 3D MoE scale transpose, delta norm, and scaling" {
    const ab_t_spec: WeightSpec = .{
        .key_suffix = "linear_attn.in_proj_ab",
        .disk_axes = &.{ .out, .in },
        .target = WeightKN.layout,
    };
    const ab_src = [_]f32{ 1, 2, 3, 4, 5, 6 }; // [2, 3]
    var ab_dst: [6]f32 = undefined;
    const ab_dims = try materializeHostF32(ab_t_spec, .{ 2, 3 }, &ab_src, &ab_dst);
    try std.testing.expectEqual([2]usize{ 3, 2 }, ab_dims);
    try std.testing.expectEqualSlices(f32, &.{ 1, 4, 2, 5, 3, 6 }, &ab_dst);

    const moe_scale_spec: WeightSpec = .{
        .key_suffix = "mlp.experts.gate_up_proj.scales",
        .disk_axes = &.{ .e, .out, .k_blocks },
        .target = MoeScalesEbn.layout,
    };
    const ms_src = [_]f32{ 1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60 }; // [2, 3, 2]
    var ms_dst: [12]f32 = undefined;
    const ms_dims = try materializeHostF32(moe_scale_spec, .{ 2, 3, 2 }, &ms_src, &ms_dst);
    try std.testing.expectEqual([3]usize{ 2, 2, 3 }, ms_dims);
    try std.testing.expectEqualSlices(f32, &.{ 1, 3, 5, 2, 4, 6, 10, 30, 50, 20, 40, 60 }, &ms_dst);

    const delta_norm_spec: WeightSpec = .{
        .key_suffix = "attn_hyper_connection.hc_norm.weight",
        .disk_axes = &.{.hd},
        .target = NormVecDelta.layout,
        .scale_factor = 0.25,
    };
    const dn_src = [_]f32{ 0.0, 1.0, -0.5, 3.0 };
    var dn_dst: [4]f32 = undefined;
    _ = try materializeHostF32(delta_norm_spec, .{4}, &dn_src, &dn_dst);
    try std.testing.expectEqualSlices(f32, &.{ 0.25, 0.5, 0.125, 1.0 }, &dn_dst);
}

test "quickweights: BufferPlan computes exactBytes deterministically with optional and phase-overlaid slots" {
    var plan: BufferPlan(16) = .{};
    const i_ha = try plan.add("h_a", &.{ 64, 4, 2048 }, .bfloat16, true);
    const i_wy = try plan.addInPhase("gdn_wy_w", &.{ 1, 32, 1, 64, 128 }, .bfloat16, true, 1);
    const i_attn = try plan.addInPhase("attn_big", &.{ 1, 64, 1, 64, 128 }, .bfloat16, true, 2);
    const i_moe = try plan.addInPhase("moe_mid", &.{ 1, 16, 1, 64, 128 }, .bfloat16, true, 3);
    const i_off = try plan.addInPhase("disabled_slot", &.{ 1, 16, 64, 256 }, .int8, false, 1);
    try std.testing.expectEqual(@as(usize, 0), i_ha);
    try std.testing.expectEqual(@as(usize, 1), i_wy);
    try std.testing.expectEqual(@as(usize, 2), i_attn);
    try std.testing.expectEqual(@as(usize, 3), i_moe);
    try std.testing.expectEqual(@as(usize, 4), i_off);

    const p0: u64 = 64 * 4 * 2048 * 2;
    const p2: u64 = 64 * 64 * 128 * 2; // the largest phase
    try std.testing.expectEqual(p0, plan.persistentBytes());
    try std.testing.expectEqual(p0 + p2, plan.exactBytes());
    try std.testing.expectEqual(@as(u64, 0), plan.slots[i_off].elemBytes());

    // A slot of 3 bytes takes the smallest slot, and the next one starts at the arena's alignment.
    _ = try plan.addInPhase("odd", &.{3}, .int8, true, 2);
    _ = try plan.addInPhase("last", &.{5}, .int8, true, 2);
    var layout: qs.quickplan.Layout = .{ .end = p0 + p2 };
    _ = layout.place(3).?;
    _ = layout.place(5).?;
    try std.testing.expectEqual(layout.end, plan.exactBytes());
}
