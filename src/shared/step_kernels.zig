//! Chooses the kernels of plain decode and of a check step (2 to 8 rows of drafted tokens), for all blocks (#84).
//!
//! The rule: a row of a check step has the bits that plain decode gives for the same token. Every kernel here says
//! whether it keeps the rule (`equalsDecode`), and `tests/gpu_step_row_invariance_test.zig` runs every choice and
//! compares the bits. A kernel that does not keep it is a known defect of #84.
//!
//! The scratch plan and the forward pass both ask here. Neither compares the row count itself.

const std = @import("std");
const turbonax_nax_int8 = @import("turbonax_nax_int8");
const turbonax_nax_bf16 = @import("turbonax_nax_bf16");
const spec_decode = @import("spec_decode.zig");

pub const Pack = enum { hint8, hint4l, oq4e };

/// `line`: every drafted token follows the one before it. `tree`: the draft branches.
pub const Shape = enum { decode, line, tree };

pub const Experts = enum {
    hint8,
    hint4l_decode,
    hint4l_grouped,
    oq4e,

    pub fn equalsDecode(self: Experts) bool {
        return self != .hint4l_grouped;
    }
};

pub const Ple = enum {
    dilated_conv,
    /// The same sum and rounding, with the rows of a node's own path.
    tree_conv,

    pub fn equalsDecode(_: Ple) bool {
        return true;
    }
};

/// Up to 2051 tokens.
pub const DenseAttention = enum {
    /// History and new tokens in one KV buffer. oQ4e runs its check steps in a line on it too.
    sdpa,
    /// The same sums per row, new tokens in their own KV buffer; a row sees only its own path.
    sdpa_tree,

    pub fn equalsDecode(_: DenseAttention) bool {
        return true;
    }
};

/// From 2052 tokens on.
pub const SparseAttention = enum {
    /// One row, history and new token in one KV buffer.
    decode_parts,
    /// The same splits per row, new tokens in their own KV buffer.
    decode_parts_tree,

    pub fn equalsDecode(_: SparseAttention) bool {
        return true;
    }
};

pub const Kernels = struct {
    experts: Experts,
    ple: Ple,
    dense: DenseAttention,
    /// Null: no kernel keeps the rule, so the step is refused and plain decode runs.
    sparse: ?SparseAttention,
};

/// The experts of a step of up to 16 rows, short prompts included. Null: the prefill kernels run.
pub fn experts(pack: Pack, rows: u32) ?Experts {
    return switch (pack) {
        .hint8 => if (rows <= turbonax_nax_int8.moe_route_gate.ROUTER_MAX_M) .hint8 else null,
        .hint4l => if (rows <= turbonax_nax_int8.hint4l_moe_decode.HINT4L_DECODE_S1_DOMAIN.max_m)
            .hint4l_decode
        else if (rows <= turbonax_nax_int8.hint4l_moe_grouped.GROUPED_MAX_M)
            .hint4l_grouped
        else
            null,
        .oq4e => if (rows <= turbonax_nax_bf16.moe_decode.MAX_ROWS) .oq4e else null,
    };
}

const HINT4L_DECODE_MAX_ROWS = turbonax_nax_int8.hint4l_moe_decode.HINT4L_DECODE_S1_DOMAIN.max_m;

/// The HINT4L experts. Decode's kernels take at most 3 rows, so a longer check step runs them in slices of
/// `hint4lSliceRows`. A short prompt keeps the grouped kernels: they read an expert that rows share only once.
pub fn hint4lExperts(rows: u32, is_check: bool) ?Experts {
    if (is_check and rows <= spec_decode.MAX_VERIFY_TOKENS) return .hint4l_decode;
    return experts(.hint4l, rows);
}

/// Rows per launch of `hint4l_decode`: as few launches as possible, of about the same size.
pub fn hint4lSliceRows(rows: u32) u32 {
    const launches = std.math.divCeil(u32, rows, HINT4L_DECODE_MAX_ROWS) catch unreachable;
    return std.math.divCeil(u32, rows, @max(launches, 1)) catch unreachable;
}

/// Null: no such step exists, and the caller refuses it.
pub fn choose(pack: Pack, shape: Shape, rows: u32) ?Kernels {
    if (rows == 0 or rows > spec_decode.MAX_VERIFY_TOKENS) return null;
    if ((shape == .decode) != (rows == 1)) return null;
    if (pack == .oq4e and shape == .tree) return null;
    return .{
        .experts = (if (pack == .hint4l) hint4lExperts(rows, shape != .decode) else experts(pack, rows)) orelse return null,
        .ple = if (shape == .tree) .tree_conv else .dilated_conv,
        .dense = if (shape == .decode or pack == .oq4e) .sdpa else .sdpa_tree,
        .sparse = if (shape == .decode) .decode_parts else if (pack == .oq4e) null else .decode_parts_tree,
    };
}

/// The drafted tokens that a check step at `kv_pos` may hold. A step has one kind of attention, but plain decode
/// changes from dense to sparse after `dense_tokens` tokens, so a draft ends there. 0: plain decode runs this token.
pub fn maxDraft(dense_tokens: u32, kv_pos: u32) u32 {
    if (kv_pos >= dense_tokens) return std.math.maxInt(u32);
    return dense_tokens - kv_pos - 1;
}

test "step_kernels: a draft ends where plain decode changes to sparse attention" {
    const no_limit = std.math.maxInt(u32);
    try std.testing.expectEqual(@as(u32, 7), maxDraft(2051, 2043));
    try std.testing.expectEqual(@as(u32, 1), maxDraft(2051, 2049));
    try std.testing.expectEqual(@as(u32, 0), maxDraft(2051, 2050));
    try std.testing.expectEqual(@as(u32, no_limit), maxDraft(2051, 2051));
    // Always dense.
    try std.testing.expect(maxDraft(no_limit, 1 << 20) > spec_decode.MAX_DRAFT_TOKENS);
}

test "step_kernels: plain decode keeps the rule, and the open defects of #84 are exactly these" {
    for (std.enums.values(Pack)) |pack| {
        const one = choose(pack, .decode, 1).?;
        try std.testing.expect(one.experts.equalsDecode() and one.ple.equalsDecode() and one.dense.equalsDecode() and one.sparse.?.equalsDecode());
        for (2..spec_decode.MAX_VERIFY_TOKENS + 1) |n| {
            const rows: u32 = @intCast(n);
            const line = choose(pack, .line, rows).?;
            try std.testing.expect(line.ple.equalsDecode() and line.dense.equalsDecode());
            try std.testing.expect(line.experts.equalsDecode());
            try std.testing.expectEqual(pack == .oq4e, line.sparse == null);
            const tree = choose(pack, .tree, rows);
            try std.testing.expectEqual(pack == .oq4e, tree == null);
            if (tree) |t| try std.testing.expect(t.ple.equalsDecode() and t.dense.equalsDecode());
        }
    }
}

test "step_kernels: HINT4L slices fit decode's kernels, and only check steps use them" {
    for ([_]u32{ 1, 2, 3, 2, 3, 3, 3, 3 }, 1..) |want, rows| {
        try std.testing.expectEqual(want, hint4lSliceRows(@intCast(rows)));
        try std.testing.expectEqual(Experts.hint4l_decode, hint4lExperts(@intCast(rows), true).?);
        try std.testing.expectEqual(if (rows <= 3) Experts.hint4l_decode else .hint4l_grouped, hint4lExperts(@intCast(rows), false).?);
    }
}

test "step_kernels: steps that do not exist are refused" {
    try std.testing.expect(choose(.hint8, .decode, 2) == null);
    try std.testing.expect(choose(.hint8, .line, 1) == null);
    try std.testing.expect(choose(.hint8, .line, 0) == null);
    try std.testing.expect(choose(.hint8, .line, spec_decode.MAX_VERIFY_TOKENS + 1) == null);
}
