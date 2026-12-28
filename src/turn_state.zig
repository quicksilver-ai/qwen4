// SPDX-License-Identifier: Apache-2.0
//! The one copy of the state of a slot that cannot go back to an earlier token (#80): GDN, its conv
//! history, the QSA keys that are not pooled yet, the PLE history, and the drafter.
//!
//! The KV caches and the pooled QSA keys are only appended to, so they stay in the slot, and the copy
//! holds their lengths. `TurnSnapshot` decides when the copy may be used.
//!
//! A first turn must not get slower, so the first token does not wait for the copy. The CPU copies less
//! than 1 MB (`begin`). The GPU copies the rest between two steps (`encodeGdn`, `encodeRings`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const metal_executor = @import("metal_executor.zig");
const drafter_dflash2 = @import("shared/drafter_dflash2.zig");

const ExecutorError = metal_executor.ExecutorError;
const SlotGpuState = metal_executor.SlotGpuState;
const SlotStateSpec = metal_executor.SlotStateSpec;
const StateArenaSink = metal_executor.StateArenaSink;
const DFlash2SlotState = drafter_dflash2.DFlash2SlotState;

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
    mtp: ?MtpCursor = null,

    const Df2Cursor = struct { head: u32, ctx_len: u32, base_pos: u32 };
    const MtpCursor = struct {
        qsa_nb_cached: u32,
        qsa_tail_len: u32,
        head_pos_base: i32,
        head_seq_offset: u32,
        last_pos: u32,
    };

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

    /// Copies the small parts and all lengths. `df2` is the DFlash2 state of the same slot. The caller
    /// then has the GPU copy the rest, and sets `handle`: until then the copy is a mix of two turns.
    pub fn begin(self: *TurnState, sl: *const SlotGpuState, df2: ?*const DFlash2SlotState) error{InvalidShape}!void {
        self.handle = 0;
        for (self.qsa_tails, sl.qsa_k_raw_tails) |dst, src| try copy(dst, src);
        @memcpy(self.qsa_tail_lens, sl.qsa_k_tail_lens);
        @memcpy(self.qsa_nb, sl.qsa_nb_cached);
        @memcpy(self.qsa_q_len, sl.qsa_k_pool_q_len);
        if (self.ple_conv) |dst| try copy(dst, sl.activePleConvState() orelse return error.InvalidShape);
        self.ple_conv_valid = sl.ple_conv_valid;
        self.ple_prev_toks = sl.ple_prev_toks;
        self.ple_prev_valid = sl.ple_prev_valid;
        self.kv_pos = sl.kv_pos;

        self.df2 = null;
        if (df2) |ds| if (self.df2_k.len > 0 and ds.pending_append_rows == 0 and ds.absLen() == sl.kv_pos) self.setRings(ds);
        self.mtp = null;
        if (sl.mtp) |ms| if (self.mtp_last_stream != null and ms.has_last_stream and ms.last_pos + 1 == sl.kv_pos) {
            try copy(self.mtp_last_stream.?, ms.last_stream);
            try copy(self.mtp_tail.?, ms.qsa_k_raw_tail);
            self.mtp = .{
                .qsa_nb_cached = ms.qsa_nb_cached,
                .qsa_tail_len = ms.qsa_tail_len,
                .head_pos_base = ms.head_pos_base,
                .head_seq_offset = ms.head_seq_offset,
                .last_pos = ms.last_pos,
            };
        };
    }

    /// Copies the GDN state and its conv history. The next step may write to the slot's buffers, so this
    /// must be submitted before it.
    pub fn encodeGdn(self: *const TurnState, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sl: *const SlotGpuState) qs.Error!void {
        for (self.gdn, self.gdn_conv, 0..) |state, conv, gi| {
            const alt = sl.gdnBufIdx(gi) == 1;
            if (alt and (sl.gdn_states_alt == null or sl.gdn_conv_states_alt == null)) return error.InvalidShape;
            try qs_ops.ops.copyStrided(dev, cache, enc, if (alt) sl.gdn_states_alt.?[gi].raw else sl.gdn_states[gi].raw, state);
            try qs_ops.ops.copyStrided(dev, cache, enc, if (alt) sl.gdn_conv_states_alt.?[gi] else sl.gdn_conv_states[gi], conv);
        }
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
                ms.qsa_nb_cached = c.qsa_nb_cached;
                ms.qsa_tail_len = c.qsa_tail_len;
                ms.head_pos_base = c.head_pos_base;
                ms.head_seq_offset = c.head_seq_offset;
                ms.last_pos = c.last_pos;
                ms.has_last_stream = true;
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
