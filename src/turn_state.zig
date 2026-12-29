// SPDX-License-Identifier: Apache-2.0
//! The one copy of the state of a slot that cannot go back to an earlier token (#80): GDN, its conv
//! history, the QSA keys that are not pooled yet, the PLE history, and the drafter.
//!
//! The KV caches and the pooled QSA keys are only appended to, so they stay in the slot, and the copy
//! holds their lengths. `TurnSnapshot` decides when the copy may be used.
//!
//! The prompt runs in the same steps, with the same bits, as without the copy. The step that contains
//! `copyPoint` writes the state there as well (`forward_dataflow.StateTap`). The DFlash2 rings follow after
//! the first token (`encodeRings`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const metal_executor = @import("metal_executor.zig");
const drafter_dflash2 = @import("shared/drafter_dflash2.zig");
const spec_decode = @import("shared/spec_decode.zig");
const route = @import("route.zig");
const StateTap = @import("routes/forward_dataflow.zig").StateTap;

const ExecutorError = metal_executor.ExecutorError;
const SlotGpuState = metal_executor.SlotGpuState;
const SlotStateSpec = metal_executor.SlotStateSpec;
const StateArenaSink = metal_executor.StateArenaSink;
const DFlash2SlotState = drafter_dflash2.DFlash2SlotState;

/// The fewest tokens that the next turn reads in its first step. With fewer, the step would use the slower
/// kernels for a few rows, which the same prompt without reuse does not.
pub const MIN_NEW_ROWS: u32 = StateTap.BLOCK;

/// The prompt step that contains the copy.
pub const CopyPoint = struct {
    start: u32,
    end: u32,
    /// `start`: the state before the step.
    at: u32,
};

/// Where a prompt that is read from `start` on copies its state: the last place that the next turn can start
/// from, at least `MIN_NEW_ROWS` before the end of the shared `history` and before the end of the step. Null if
/// that is not after `start`. The steps end at multiples of `chunk`, and the last token is a step of its own.
pub fn copyPoint(start: u32, prompt_len: u32, history: u32, chunk: u32) ?CopyPoint {
    const limit = history -| MIN_NEW_ROWS;
    if (limit <= start or history >= prompt_len) return null;
    const step_start = @max(start, limit - limit % chunk);
    const step_end = @min(@as(u64, limit) + route.rowsInChunk(limit, chunk), prompt_len - 1);
    const rows = @min(limit, step_end -| StateTap.BLOCK) -| step_start;
    const at: u32 = @intCast(step_start + rows / StateTap.BLOCK * StateTap.BLOCK);
    if (at <= start) return null;
    return .{ .start = step_start, .end = @intCast(step_end), .at = at };
}

pub const TurnState = struct {
    gdn: []qs.Tensor,
    gdn_conv: []qs.Tensor,
    qsa_tails: []qs.Tensor,
    qsa_tail_lens: []u32,
    qsa_nb: []u32,
    qsa_q_len: []u32,
    ple_conv: ?qs.Tensor,
    df2_k: []qs.Tensor,
    df2_v: []qs.Tensor,
    mtp_last_stream: ?qs.Tensor,
    mtp_tail: ?qs.Tensor,

    /// `TurnSnapshot`'s handle of the copy. 0: nothing copied.
    handle: u64 = 0,
    kv_pos: u32 = 0,
    ple_conv_valid: bool = false,
    ple_prev_toks: [8]u32 = @splat(0),
    ple_prev_valid: bool = false,
    /// Null if the drafter had not seen all tokens before `kv_pos`, for example without drafting.
    df2: ?Df2Cursor = null,
    mtp: ?spec_decode.MtpCursorState = null,

    const Df2Cursor = struct { head: u32, ctx_len: u32, base_pos: u32 };

    /// The arena bytes of `init`, from the same code.
    pub fn planBytes(allocator: Allocator, spec: SlotStateSpec) ExecutorError!u64 {
        var sink: StateArenaSink = .{ .plan = 0 };
        var planned = try init(allocator, &sink, spec);
        planned.deinit(allocator);
        return sink.plan;
    }

    pub fn init(allocator: Allocator, sink: *StateArenaSink, spec: SlotStateSpec) ExecutorError!TurnState {
        const df2_layers: usize = if (spec.has_dflash2) spec.df2_layers else 0;
        const hc_width: i32 = @intCast(@max(spec.hc_count, 1) * spec.hidden_size);

        var self: TurnState = .{
            .gdn = &.{},
            .gdn_conv = &.{},
            .qsa_tails = &.{},
            .qsa_tail_lens = &.{},
            .qsa_nb = &.{},
            .qsa_q_len = &.{},
            .ple_conv = null,
            .df2_k = &.{},
            .df2_v = &.{},
            .mtp_last_stream = null,
            .mtp_tail = null,
        };
        errdefer self.deinit(allocator);
        self.gdn = try allocator.alloc(qs.Tensor, spec.gdn_layers);
        self.gdn_conv = try allocator.alloc(qs.Tensor, spec.gdn_layers);
        self.qsa_tails = try allocator.alloc(qs.Tensor, spec.full_attn_layers);
        self.qsa_tail_lens = try allocator.alloc(u32, spec.full_attn_layers);
        self.qsa_nb = try allocator.alloc(u32, spec.full_attn_layers);
        self.qsa_q_len = try allocator.alloc(u32, spec.full_attn_layers);
        self.df2_k = try allocator.alloc(qs.Tensor, df2_layers);
        self.df2_v = try allocator.alloc(qs.Tensor, df2_layers);

        const gdn_dims = [_]i32{ 1, @intCast(spec.gdn_hv), @intCast(spec.gdn_dk), @intCast(spec.gdn_dk) };
        const tail_dims = [_]i32{ @intCast(spec.qsa_blk_sz), @intCast(spec.qsa_hd) };
        const ring_dims = [_]i32{ @intCast(spec.df2_hkv), @intCast(spec.df2_ring_cap), @intCast(spec.df2_head_dim) };
        for (self.gdn) |*t| t.* = try sink.allocTensor(&gdn_dims, if (spec.gdn_state_f32) .float32 else .bfloat16);
        for (self.gdn_conv) |*t| t.* = try sink.allocTensor(&.{ spec.conv_hist, @intCast(spec.gdn_qkv_dim) }, .bfloat16);
        for (self.qsa_tails) |*t| t.* = try sink.allocTensor(&tail_dims, .bfloat16);
        if (spec.has_ple_layer) {
            self.ple_conv = try sink.allocTensor(&.{ 1, @intCast(spec.ple_state_len), @intCast(spec.ple_c_tot) }, .bfloat16);
        }
        for (self.df2_k) |*t| t.* = try sink.allocTensor(&ring_dims, .bfloat16);
        for (self.df2_v) |*t| t.* = try sink.allocTensor(&ring_dims, .bfloat16);
        if (spec.has_mtp) {
            self.mtp_last_stream = try sink.allocTensor(&.{ 1, hc_width }, .bfloat16);
            self.mtp_tail = try sink.allocTensor(&tail_dims, .bfloat16);
        }
        return self;
    }

    pub fn deinit(self: *TurnState, allocator: Allocator) void {
        allocator.free(self.gdn);
        allocator.free(self.gdn_conv);
        allocator.free(self.qsa_tails);
        allocator.free(self.qsa_tail_lens);
        allocator.free(self.qsa_nb);
        allocator.free(self.qsa_q_len);
        allocator.free(self.df2_k);
        allocator.free(self.df2_v);
        self.* = undefined;
    }

    /// The buffers for a step that writes the state after its first `row` rows.
    pub fn tap(self: *const TurnState, row: u32) StateTap {
        return .{
            .row = row,
            .gdn = self.gdn,
            .gdn_conv = self.gdn_conv,
            .ple_conv = self.ple_conv,
            .mtp_last_stream = self.mtp_last_stream,
            .mtp_tail = self.mtp_tail,
        };
    }

    /// For a tap at row 0, before the step: copies the small parts and all lengths. The step copies the rest.
    pub fn copyBefore(self: *TurnState, sl: *const SlotGpuState) error{InvalidShape}!void {
        for (self.qsa_tails, sl.qsa_k_raw_tails) |dst, src| try copy(dst, src);
        @memcpy(self.qsa_tail_lens, sl.qsa_k_tail_lens);
        @memcpy(self.qsa_nb, sl.qsa_nb_cached);
        @memcpy(self.qsa_q_len, sl.qsa_k_pool_q_len);
        if (self.ple_conv) |dst| try copy(dst, sl.activePleConvState() orelse return error.InvalidShape);
        self.ple_conv_valid = sl.ple_conv_valid;
        self.ple_prev_toks = sl.ple_prev_toks;
        self.ple_prev_valid = sl.ple_prev_valid;
        self.kv_pos = sl.kv_pos;

        self.mtp = null;
        if (sl.mtp) |*ms| if (self.mtp_last_stream != null and ms.has_last_stream and ms.last_pos + 1 == sl.kv_pos) {
            try copy(self.mtp_last_stream.?, ms.last_stream);
            try copy(self.mtp_tail.?, ms.qsa_k_raw_tail);
            self.mtp = ms.cursorState();
            self.mtp.?.draft_k0_valid = false;
        };
    }

    /// For a tap inside a step, after the step: the lengths at token `at`, where no block of QSA keys is open.
    /// `prev_toks`: the last tokens before `at`.
    pub fn setLengthsInside(self: *TurnState, sl: *const SlotGpuState, at: u32, keys_per_block: u32, prev_toks: [8]u32, mtp: ?spec_decode.MtpCursorState) void {
        const blocks = at / keys_per_block;
        @memset(self.qsa_tail_lens, 0);
        @memset(self.qsa_nb, blocks);
        for (self.qsa_q_len, sl.qsa_k_pool_q_len) |*dst, now| dst.* = @min(now, blocks);
        self.ple_conv_valid = sl.ple_conv_valid;
        self.ple_prev_valid = sl.ple_prev_valid;
        self.ple_prev_toks = prev_toks;
        self.mtp = mtp;
        self.kv_pos = at;
    }

    /// Copies the DFlash2 rings. `setRings` says which rows of them are valid.
    pub fn encodeRings(self: *const TurnState, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, df2: *const DFlash2SlotState) qs.Error!void {
        for (self.df2_k, df2.k_rings) |dst, src| try qs_ops.ops.copyStrided(dev, cache, enc, src, dst);
        for (self.df2_v, df2.v_rings) |dst, src| try qs_ops.ops.copyStrided(dev, cache, enc, src, dst);
    }

    pub fn setRings(self: *TurnState, df2: *const DFlash2SlotState) void {
        self.df2 = if (df2.ctx_len > 0) .{ .head = df2.head, .ctx_len = df2.ctx_len, .base_pos = df2.base_pos } else null;
    }

    /// Puts the slot back to the state of the copy. The slot must still have the KV cache of that turn.
    /// On error the slot holds a mix and must be reset.
    pub fn restore(self: *const TurnState, sl: *SlotGpuState, df2: ?*DFlash2SlotState) error{InvalidShape}!void {
        sl.dirty = true;
        for (self.gdn, self.gdn_conv, 0..) |state, conv, gi| {
            try copy(sl.gdn_states[gi].raw, state);
            try copy(sl.gdn_conv_states[gi], conv);
        }
        sl.gdn_buf_idx = @splat(0);
        for (sl.qsa_k_raw_tails, self.qsa_tails) |dst, src| try copy(dst, src);
        sl.applyQsaCursors(.{ .nb_cached = self.qsa_nb, .tail_lens = self.qsa_tail_lens, .pool_q_len = self.qsa_q_len });
        if (self.ple_conv) |src| try copy(sl.ple_conv_state orelse return error.InvalidShape, src);
        sl.ple_conv_buf_idx = 0;
        sl.ple_conv_valid = self.ple_conv_valid;
        sl.ple_prev_toks = self.ple_prev_toks;
        sl.ple_prev_valid = self.ple_prev_valid;
        if (sl.verify_capture) |*vc| vc.clearActive();
        sl.dflash2_tap = null;
        sl.dflash2_tap_captured_rows = 0;
        sl.dflash2_tap_enabled = true;
        sl.mtp_observe_enabled = true;

        // Without a copy the drafter starts empty and learns from the new tokens.
        if (df2) |ds| {
            ds.reset();
            if (self.df2) |c| {
                for (ds.k_rings, self.df2_k) |dst, src| try copy(dst, src);
                for (ds.v_rings, self.df2_v) |dst, src| try copy(dst, src);
                ds.head = c.head;
                ds.ctx_len = c.ctx_len;
                ds.base_pos = c.base_pos;
            }
        }
        if (sl.mtp) |*ms| {
            ms.reset();
            if (self.mtp) |c| {
                try copy(ms.last_stream, self.mtp_last_stream.?);
                try copy(ms.qsa_k_raw_tail, self.mtp_tail.?);
                ms.applyCursorState(c);
            }
        }
        sl.kv_pos = self.kv_pos;
    }

    fn copy(dst: qs.Tensor, src: qs.Tensor) error{InvalidShape}!void {
        const to = dst.hostSlice(u8) orelse return error.InvalidShape;
        const from = src.hostSlice(u8) orelse return error.InvalidShape;
        if (to.len != from.len) return error.InvalidShape;
        @memcpy(to, from);
    }
};

test "turn_state: copyPoint leaves a block before the end of the history and of the step" {
    const expect = std.testing.expectEqualDeep;
    // The 16K cell in one step: 17,721 tokens of history and an opener of 4.
    try expect(@as(?CopyPoint, .{ .start = 0, .end = 17724, .at = 17600 }), copyPoint(0, 17725, 17721, 18432));
    // The same with chunks of 512: inside the step 17408..17724.
    try expect(@as(?CopyPoint, .{ .start = 17408, .end = 17724, .at = 17600 }), copyPoint(0, 17725, 17721, 512));
    // Too close to the start.
    try expect(@as(?CopyPoint, null), copyPoint(0, 200, 127, 512));
    try expect(@as(?CopyPoint, .{ .start = 0, .end = 199, .at = 64 }), copyPoint(0, 200, 128, 512));
    try expect(@as(?CopyPoint, null), copyPoint(576, 700, 690, 512));
    // The history ends just after a border: the step before it has the copy, or the border itself.
    try expect(@as(?CopyPoint, .{ .start = 0, .end = 512, .at = 448 }), copyPoint(0, 600, 570, 512));
    try expect(@as(?CopyPoint, .{ .start = 512, .end = 599, .at = 512 }), copyPoint(0, 600, 590, 512));
    // A resumed turn: its first step ends at the border of a cold one.
    try expect(@as(?CopyPoint, .{ .start = 512, .end = 899, .at = 832 }), copyPoint(448, 900, 896, 512));

    for ([_]u32{ 1, 100, 512, 4096 }) |chunk| for ([_]u32{ 0, 64, 448, 500 }) |start| {
        for (start + 1..1400) |history_usize| for ([_]u32{ 1, 4, 65, 200 }) |opener| {
            const history: u32 = @intCast(history_usize);
            const p = copyPoint(start, history + opener, history, chunk) orelse continue;
            try std.testing.expect(p.at > start and p.at + MIN_NEW_ROWS <= history);
            try std.testing.expect(p.start >= start and p.start <= p.at and p.at < p.end and p.end < history + opener);
            try std.testing.expect(p.start == start or p.start % chunk == 0);
            try std.testing.expect(p.end % chunk == 0 or p.end == history + opener - 1);
            try std.testing.expect(p.end - p.start <= chunk);
            if (p.at > p.start) try std.testing.expect((p.at - p.start) % StateTap.BLOCK == 0 and p.at + StateTap.BLOCK <= p.end);
        };
    };
}
