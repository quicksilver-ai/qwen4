// SPDX-License-Identifier: Apache-2.0
//! Shared unread-state NaN poisoning and bit-exact primary-state comparison helper for GPU tests
//! (reused across reset safety tests and partial-accept speculative state tests).

const std = @import("std");
const qs = @import("quicksilver");
const qwen4 = @import("qwen4");

const fd = qwen4.routes.forward_dataflow;
const drafter_dflash2 = qwen4.drafter_dflash2;

pub const BF16_QNAN: u16 = 0x7FC0;
pub const F32_QNAN: f32 = std.math.nan(f32);

pub fn poisonTensorNan(t: qs.Tensor) void {
    switch (t.dtype) {
        .bfloat16 => @memset(t.hostSlice(u16).?, BF16_QNAN),
        .float32 => @memset(t.hostSlice(f32).?, F32_QNAN),
        else => @panic("poisonTensorNan only supports bfloat16 and float32 tensors"),
    }
}

/// Poisons write-only unread buffers (`gdn_states_alt`, `gdn_conv_states_alt`, `logits_f32`) with
/// NaN, flips `gdn_buf_idx = 1` on alternating layers, and optionally leaves dirty pending DFlash2
/// rows + NaN taps prior to `rewindSlotState(slot, 0)`.
pub fn poisonUnreadBeforeRewind(
    sl: *fd.SlotDataflowState,
    df2_slot: ?*drafter_dflash2.DFlash2SlotState,
) void {
    if (sl.gdn_states_alt) |alts| {
        for (alts) |st| poisonTensorNan(st.raw);
    }
    if (sl.gdn_conv_states_alt) |calts| {
        for (calts) |cs| poisonTensorNan(cs);
    }
    poisonTensorNan(sl.logits_f32);
    const n_gdn = @min(sl.gdn_states.len, sl.gdn_buf_idx.len);
    for (0..n_gdn) |gi| {
        sl.gdn_buf_idx[gi] = @intCast((gi + 1) & 1);
    }
    if (df2_slot) |ds| {
        for (ds.prefill_taps) |tap| poisonTensorNan(tap);
        ds.head = 1;
        ds.ctx_len = 2;
        ds.base_pos = 1;
        ds.pending_append_rows = @min(@as(u32, 3), ds.sliding_window);
        ds.pending_append_first_pos = 3;
    }
}

/// Poisons every currently unread slot buffer at live `sl.kv_pos` (inactive GDN ping-pong side,
/// `logits_f32`, KV rows at `[kv_pos .. cap)`, and QSA pool blocks at `[qsa_nb_cached .. nb_cap)`).
/// Suitable for verifying that a partially accepted verify/commit step never reads stale state.
pub fn poisonInactiveSlotState(sl: *fd.SlotDataflowState) void {
    for (0..sl.gdn_states.len) |gi| {
        if (sl.gdnBufIdx(gi) == 0) {
            if (sl.gdn_states_alt) |alts| poisonTensorNan(alts[gi].raw);
            if (sl.gdn_conv_states_alt) |calts| poisonTensorNan(calts[gi]);
        } else {
            poisonTensorNan(sl.gdn_states[gi].raw);
            poisonTensorNan(sl.gdn_conv_states[gi]);
        }
    }
    poisonTensorNan(sl.logits_f32);

    const kv_pos: usize = sl.kv_pos;
    for (0..sl.kv_k_caches.len) |fi| {
        const k_t = sl.kv_k_caches[fi];
        const v_t = sl.kv_v_caches[fi];
        const hkv: usize = @intCast(k_t.shape[1]);
        const cap: usize = @intCast(k_t.shape[2]);
        const hd: usize = @intCast(k_t.shape[3]);
        if (kv_pos < cap) {
            const ks = k_t.hostSlice(u16).?;
            const vs = v_t.hostSlice(u16).?;
            for (0..hkv) |hi| {
                const start = (hi * cap + kv_pos) * hd;
                const end = (hi * cap + cap) * hd;
                @memset(ks[start..end], BF16_QNAN);
                @memset(vs[start..end], BF16_QNAN);
            }
        }
        if (fi < sl.qsa_k_pools.len and fi < sl.qsa_nb_cached.len) {
            const pool = sl.qsa_k_pools[fi];
            const nb_cap: usize = @intCast(pool.shape[0]);
            const idx_d: usize = @intCast(pool.shape[1]);
            const nb_used: usize = sl.qsa_nb_cached[fi];
            if (nb_used < nb_cap) {
                @memset(pool.hostSlice(u16).?[nb_used * idx_d .. nb_cap * idx_d], BF16_QNAN);
            }
        }
    }
}

pub fn activeGdnTensor(sl: *const fd.SlotDataflowState, gi: usize) qs.Tensor {
    if (sl.gdnBufIdx(gi) == 1) {
        if (sl.gdn_states_alt) |alts| return alts[gi].raw;
    }
    return sl.gdn_states[gi].raw;
}

pub fn activeConvTensor(sl: *const fd.SlotDataflowState, gi: usize) qs.Tensor {
    if (sl.gdnBufIdx(gi) == 1) {
        if (sl.gdn_conv_states_alt) |calts| return calts[gi];
    }
    return sl.gdn_conv_states[gi];
}

pub fn expectLogitsRowBitEqual(expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, a| {
        try std.testing.expect(std.math.isFinite(e));
        try std.testing.expect(std.math.isFinite(a));
        try std.testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(a)));
    }
}

fn expectTensorBytesFinite(dtype: qs.DType, raw: []const u8) !void {
    switch (dtype) {
        .bfloat16 => {
            var i: usize = 0;
            while (i + 2 <= raw.len) : (i += 2) {
                const v = std.mem.readInt(u16, raw[i..][0..2], .little);
                try std.testing.expect(std.math.isFinite(qs.bf16ToF32(v)));
            }
        },
        .float32 => {
            var i: usize = 0;
            while (i + 4 <= raw.len) : (i += 4) {
                const v: f32 = @bitCast(std.mem.readInt(u32, raw[i..][0..4], .little));
                try std.testing.expect(std.math.isFinite(v));
            }
        },
        else => {},
    }
}

fn copyTensorBytes(alloc: std.mem.Allocator, t: qs.Tensor) ![]u8 {
    return switch (t.dtype) {
        .bfloat16 => alloc.dupe(u8, std.mem.sliceAsBytes(t.hostSlice(u16).?)),
        .float32 => alloc.dupe(u8, std.mem.sliceAsBytes(t.hostSlice(f32).?)),
        else => error.UnsupportedDType,
    };
}

/// Deep CPU snapshot of every live primary state buffer and cursor on a slot (plus optional DFlash2
/// slot state), for bit-for-bit comparison against a fresh executor.
pub const PrimaryStateSnapshot = struct {
    alloc: std.mem.Allocator,
    kv_pos: u32,
    gdn_buf_idx: [fd.SlotDataflowState.MAX_GDN_LAYERS]u1,
    gdn_dtypes: []qs.DType,
    active_gdn: [][]u8,
    active_conv: [][]u8,
    kv_k_live: [][]u16,
    kv_v_live: [][]u16,
    qsa_nb_cached: []u32,
    qsa_k_tail_lens: []u32,
    qsa_pool_live: [][]u16,
    qsa_tail_live: [][]u16,
    has_df2: bool,
    df2_head: u32 = 0,
    df2_ctx_len: u32 = 0,
    df2_base_pos: u32 = 0,
    df2_pending_rows: u32 = 0,
    df2_pending_first_pos: u32 = 0,
    df2_k_rings: [][]u16 = &.{},
    df2_v_rings: [][]u16 = &.{},

    pub fn capture(
        alloc: std.mem.Allocator,
        sl: *const fd.SlotDataflowState,
        df2_slot: ?*const drafter_dflash2.DFlash2SlotState,
    ) !PrimaryStateSnapshot {
        const n_gdn = sl.gdn_states.len;
        const n_full = sl.kv_k_caches.len;

        const gdn_dtypes = try alloc.alloc(qs.DType, n_gdn);
        const active_gdn = try alloc.alloc([]u8, n_gdn);
        const active_conv = try alloc.alloc([]u8, n_gdn);
        for (0..n_gdn) |gi| {
            const gt = activeGdnTensor(sl, gi);
            gdn_dtypes[gi] = gt.dtype;
            active_gdn[gi] = try copyTensorBytes(alloc, gt);
            active_conv[gi] = try copyTensorBytes(alloc, activeConvTensor(sl, gi));
        }

        const kv_k_live = try alloc.alloc([]u16, n_full);
        const kv_v_live = try alloc.alloc([]u16, n_full);
        const qsa_pool_live = try alloc.alloc([]u16, n_full);
        const qsa_tail_live = try alloc.alloc([]u16, n_full);
        const kv_pos: usize = sl.kv_pos;
        for (0..n_full) |fi| {
            const k_t = sl.kv_k_caches[fi];
            const v_t = sl.kv_v_caches[fi];
            const hkv: usize = @intCast(k_t.shape[1]);
            const cap: usize = @intCast(k_t.shape[2]);
            const hd: usize = @intCast(k_t.shape[3]);
            kv_k_live[fi] = try alloc.alloc(u16, hkv * kv_pos * hd);
            kv_v_live[fi] = try alloc.alloc(u16, hkv * kv_pos * hd);
            const ks = k_t.hostSlice(u16).?;
            const vs = v_t.hostSlice(u16).?;
            for (0..hkv) |hi| {
                const dst_off = hi * kv_pos * hd;
                const src_off = hi * cap * hd;
                @memcpy(kv_k_live[fi][dst_off .. dst_off + kv_pos * hd], ks[src_off .. src_off + kv_pos * hd]);
                @memcpy(kv_v_live[fi][dst_off .. dst_off + kv_pos * hd], vs[src_off .. src_off + kv_pos * hd]);
            }

            const nb_used: usize = if (fi < sl.qsa_nb_cached.len) sl.qsa_nb_cached[fi] else 0;
            const tl_used: usize = if (fi < sl.qsa_k_tail_lens.len) sl.qsa_k_tail_lens[fi] else 0;
            const idx_d: usize = @intCast(sl.qsa_k_pools[fi].shape[1]);
            qsa_pool_live[fi] = try alloc.dupe(u16, sl.qsa_k_pools[fi].hostSlice(u16).?[0 .. nb_used * idx_d]);
            qsa_tail_live[fi] = try alloc.dupe(u16, sl.qsa_k_raw_tails[fi].hostSlice(u16).?[0 .. tl_used * idx_d]);
        }

        var snap: PrimaryStateSnapshot = .{
            .alloc = alloc,
            .kv_pos = sl.kv_pos,
            .gdn_buf_idx = sl.gdn_buf_idx,
            .gdn_dtypes = gdn_dtypes,
            .active_gdn = active_gdn,
            .active_conv = active_conv,
            .kv_k_live = kv_k_live,
            .kv_v_live = kv_v_live,
            .qsa_nb_cached = try alloc.dupe(u32, sl.qsa_nb_cached),
            .qsa_k_tail_lens = try alloc.dupe(u32, sl.qsa_k_tail_lens),
            .qsa_pool_live = qsa_pool_live,
            .qsa_tail_live = qsa_tail_live,
            .has_df2 = df2_slot != null,
        };
        if (df2_slot) |ds| {
            snap.df2_head = ds.head;
            snap.df2_ctx_len = ds.ctx_len;
            snap.df2_base_pos = ds.base_pos;
            snap.df2_pending_rows = ds.pending_append_rows;
            snap.df2_pending_first_pos = ds.pending_append_first_pos;
            snap.df2_k_rings = try alloc.alloc([]u16, ds.k_rings.len);
            snap.df2_v_rings = try alloc.alloc([]u16, ds.v_rings.len);
            for (0..ds.k_rings.len) |li| {
                const kr = ds.k_rings[li];
                const vr = ds.v_rings[li];
                const hkv: usize = @intCast(kr.shape[0]);
                const cap: usize = @intCast(kr.shape[1]);
                const d: usize = @intCast(kr.shape[2]);
                const len: usize = ds.ctx_len;
                snap.df2_k_rings[li] = try alloc.alloc(u16, hkv * len * d);
                snap.df2_v_rings[li] = try alloc.alloc(u16, hkv * len * d);
                const ksrc = kr.hostSlice(u16).?;
                const vsrc = vr.hostSlice(u16).?;
                for (0..hkv) |hi| {
                    for (0..len) |ri| {
                        const ring_row = (@as(usize, ds.head) + ri) % cap;
                        const s_off = (hi * cap + ring_row) * d;
                        const d_off = (hi * len + ri) * d;
                        @memcpy(snap.df2_k_rings[li][d_off .. d_off + d], ksrc[s_off .. s_off + d]);
                        @memcpy(snap.df2_v_rings[li][d_off .. d_off + d], vsrc[s_off .. s_off + d]);
                    }
                }
            }
        }
        return snap;
    }

    pub fn deinit(self: *PrimaryStateSnapshot) void {
        for (self.active_gdn) |s| self.alloc.free(s);
        for (self.active_conv) |s| self.alloc.free(s);
        for (self.kv_k_live) |s| self.alloc.free(s);
        for (self.kv_v_live) |s| self.alloc.free(s);
        for (self.qsa_pool_live) |s| self.alloc.free(s);
        for (self.qsa_tail_live) |s| self.alloc.free(s);
        for (self.df2_k_rings) |s| self.alloc.free(s);
        for (self.df2_v_rings) |s| self.alloc.free(s);
        self.alloc.free(self.gdn_dtypes);
        self.alloc.free(self.active_gdn);
        self.alloc.free(self.active_conv);
        self.alloc.free(self.kv_k_live);
        self.alloc.free(self.kv_v_live);
        self.alloc.free(self.qsa_nb_cached);
        self.alloc.free(self.qsa_k_tail_lens);
        self.alloc.free(self.qsa_pool_live);
        self.alloc.free(self.qsa_tail_live);
        if (self.df2_k_rings.len > 0) self.alloc.free(self.df2_k_rings);
        if (self.df2_v_rings.len > 0) self.alloc.free(self.df2_v_rings);
    }

    pub fn expectBitEqual(self: *const PrimaryStateSnapshot, other: *const PrimaryStateSnapshot) !void {
        try std.testing.expectEqual(self.kv_pos, other.kv_pos);
        try std.testing.expectEqualSlices(u1, &self.gdn_buf_idx, &other.gdn_buf_idx);
        try std.testing.expectEqual(self.active_gdn.len, other.active_gdn.len);
        for (0..self.active_gdn.len) |gi| {
            try expectTensorBytesFinite(self.gdn_dtypes[gi], self.active_gdn[gi]);
            try expectTensorBytesFinite(other.gdn_dtypes[gi], other.active_gdn[gi]);
            try std.testing.expectEqualSlices(u8, self.active_gdn[gi], other.active_gdn[gi]);
            try expectTensorBytesFinite(.bfloat16, self.active_conv[gi]);
            try expectTensorBytesFinite(.bfloat16, other.active_conv[gi]);
            try std.testing.expectEqualSlices(u8, self.active_conv[gi], other.active_conv[gi]);
        }
        try std.testing.expectEqualSlices(u32, self.qsa_nb_cached, other.qsa_nb_cached);
        try std.testing.expectEqualSlices(u32, self.qsa_k_tail_lens, other.qsa_k_tail_lens);
        for (0..self.kv_k_live.len) |fi| {
            try expectTensorBytesFinite(.bfloat16, std.mem.sliceAsBytes(self.kv_k_live[fi]));
            try expectTensorBytesFinite(.bfloat16, std.mem.sliceAsBytes(self.kv_v_live[fi]));
            try std.testing.expectEqualSlices(u16, self.kv_k_live[fi], other.kv_k_live[fi]);
            try std.testing.expectEqualSlices(u16, self.kv_v_live[fi], other.kv_v_live[fi]);
            try std.testing.expectEqualSlices(u16, self.qsa_pool_live[fi], other.qsa_pool_live[fi]);
            try std.testing.expectEqualSlices(u16, self.qsa_tail_live[fi], other.qsa_tail_live[fi]);
        }
        try std.testing.expectEqual(self.has_df2, other.has_df2);
        if (self.has_df2) {
            try std.testing.expectEqual(self.df2_head, other.df2_head);
            try std.testing.expectEqual(self.df2_ctx_len, other.df2_ctx_len);
            try std.testing.expectEqual(self.df2_base_pos, other.df2_base_pos);
            try std.testing.expectEqual(self.df2_pending_rows, other.df2_pending_rows);
            try std.testing.expectEqual(self.df2_pending_first_pos, other.df2_pending_first_pos);
            for (0..self.df2_k_rings.len) |li| {
                try expectTensorBytesFinite(.bfloat16, std.mem.sliceAsBytes(self.df2_k_rings[li]));
                try expectTensorBytesFinite(.bfloat16, std.mem.sliceAsBytes(self.df2_v_rings[li]));
                try std.testing.expectEqualSlices(u16, self.df2_k_rings[li], other.df2_k_rings[li]);
                try std.testing.expectEqualSlices(u16, self.df2_v_rings[li], other.df2_v_rings[li]);
            }
        }
    }
};
