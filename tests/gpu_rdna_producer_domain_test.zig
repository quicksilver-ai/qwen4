// SPDX-License-Identifier: Apache-2.0
//! Live AMD RDNA HSA producer output-domain GPU tests (closing the 36 data-dependent
//! GPU-produced index rows + 2 producer-precondition rows in `kernel-reach-rdna.tsv`).
//!
//! Runs on real AMD RDNA hardware (gfx1151 / gfx1201) using the precompiled AOT HSACO
//! (`rt_jit == 0`), starting from the first producer in each chain:
//!   1. `qs_fusion_moe_router_f32` -> `qs_fusion_pf_gemm_moe_group_u32` (prefill MoE tile lists,
//!      `einfo`, `slot_tok`, `slot_w`, `tok_slot` at edge inputs `c = 1, 8, 512`, including
//!      all-equal tie-heavy logits, all-to-one skew, and an exact 481-tile adversarial spread
//!      at `c = 512` proving `tc16 == 481` and `tc32 == 241`).
//!   2. `qs_fusion_moe_router_f32` -> `qs_fusion_moe_dedup_u32` (decode MoE `uniq_ids`,
//!      `uniq_mask`, `uniq_slots`, `out_count` at `B = 1, 8`).
//!   3. `k_qsa_topk` at exact sparse boundaries `nv_b = 513` (bitonic path) and
//!      `nv_b = 1025` (radix path) plus `nv_b = 1050` with tie-heavy and tail-spike scores.
//!
//! Closed `kernel-reach-rdna.tsv` rows by kernel / argument:
//!   - Prefill MoE (24 data-dependent rows):
//!     `pf_gemm_moe_gu_{q4k,iq4xs,q5k}` (`x`, `wg`, `wu`, `h_q8`, `slot_tok`),
//!     `pf_gemm_moe_dn_{q5k,q6k}` (`h_q8`, `wd`, `ypair`, `slot_w`),
//!     `pf_gemm_moe_combine` (`ypair`).
//!   - Decode MoE (8 data-dependent rows):
//!     `k_moe_{gu_q4k,gu_iq4xs,gu_q5k,dn_q5k,dn_q6k}` (`wg`, `wu`, `wd`).
//!   - QSA sparse attention (4 data-dependent rows):
//!     `k_qsa_attn` (`k_cache`, `v_cache`), `k_qsa_attn_pf` (`k_cache`, `v_cache`).
//!   - Producer preconditions (2 rows):
//!     `qs_fusion_pf_gemm_moe_group_u32` (`topk_ids`), `qs_fusion_moe_dedup_u32` (`topk_ids`).
//!
//! Build: `zig build gpu-rdna-producer-domain-compile -Dtarget=x86_64-linux-gnu -Dprecompile-metal=false`
//! Run on AMD GPU: `QWEN4_RDNA_HSACO_PATH=/path/to/qwen4_rdna_gfx1151.hsaco ./zig-out/bin/qwen4-gpu-rdna-producer-domain-test`

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const qwen4 = @import("qwen4");

const rdna_contracts = qwen4.rdna_contracts;
const rdna_exec = qwen4.rdna_executor;
const rdna_plan = qwen4.routes.rdna;
const gpu_device = qwen4.gpu_device;

const MOE_EXPERTS: u32 = 256;
const MOE_TOPK: u32 = 8;
const QSA_SEL_STRIDE_U32: usize = 1024;

const MoeRouterParams = fusion.rdna_qwen4_aux_ref.MoeRouterParams;
const MoeGroupParams = fusion.rdna_routing_ref.MoeGroupParams;
const MoeDedupParams = fusion.rdna_routing_ref.MoeDedupParams;

const RdnaHarness = struct {
    allocator: std.mem.Allocator,
    ctx: qs.Context,
    p_router: qs.Pipeline,
    p_group: qs.Pipeline,
    p_dedup: qs.Pipeline,
    p_topk: qs.Pipeline,

    fn init(allocator: std.mem.Allocator) !RdnaHarness {
        var ctx = try gpu_device.openRdnaContext(allocator);
        errdefer ctx.deinit();

        var arch_buf: [64]u8 = @splat(0);
        const arch_str = ctx.dev.archName(&arch_buf);
        const arch = rdna_exec.RdnaArch.fromArchName(arch_str) orelse return error.UnsupportedTargetChip;

        const hsaco_path: []const u8 = if (std.c.getenv("QWEN4_RDNA_HSACO_PATH")) |p|
            std.mem.span(p)
        else
            arch.hsacoBundleFileName();

        var io_impl: std.Io.Threaded = .init(allocator, .{});
        defer io_impl.deinit();
        const io = io_impl.io();
        const hsaco_bytes = try std.Io.Dir.cwd().readFileAlloc(io, hsaco_path, allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(hsaco_bytes);

        var p_router = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "qs_fusion_moe_router_f32", .fast);
        errdefer p_router.deinit();
        var p_group = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "qs_fusion_pf_gemm_moe_group_u32", .fast);
        errdefer p_group.deinit();
        var p_dedup = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "qs_fusion_moe_dedup_u32", .fast);
        errdefer p_dedup.deinit();
        var p_topk = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "k_qsa_topk", .fast);
        errdefer p_topk.deinit();

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .p_router = p_router,
            .p_group = p_group,
            .p_dedup = p_dedup,
            .p_topk = p_topk,
        };
    }

    fn deinit(self: *RdnaHarness) void {
        self.p_topk.deinit();
        self.p_dedup.deinit();
        self.p_group.deinit();
        self.p_router.deinit();
        self.ctx.deinit();
    }
};

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

fn dispatchValidated(
    cb: *qs.CommandBuffer,
    arena: *const qs.Arena,
    name: []const u8,
    pipeline: qs.Pipeline,
    slots: *const [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot,
    grid_x: u32,
    wg_x: u32,
) !void {
    const bounds: rdna_contracts.ArenaBounds = .{
        .weights_id = 0x1,
        .weights_cap = 0,
        .state_id = 0x2,
        .state_cap = 0,
        .scratch_id = @intFromPtr(arena.buf.raw),
        .scratch_cap = arena.capacity(),
    };
    const val = try rdna_contracts.validateDispatch(name, bounds, slots, grid_x, wg_x);
    const ticket = val.ticket();
    var enc = try cb.beginCompute();
    defer enc.end();
    for (slots, 0..) |s, i| {
        if (!s.bound) continue;
        if (s.is_buf) {
            if (arena.ownerHold()) |hold| {
                try enc.setBufferHeld(arena.buf.raw, hold, @intCast(s.off), @intCast(i));
            } else {
                try enc.setBuffer(arena.buf.raw, @intCast(s.off), @intCast(i));
            }
        } else {
            try enc.setBytes(&s.bytes, s.len, @intCast(i));
        }
    }
    try enc.bindPipeline(ticket, pipeline);
    try enc.launchThreadgroups(ticket, .{ grid_x, 1, 1 }, .{ wg_x, 1, 1 });
}

const LogitPattern = enum {
    all_zero_ties,
    top16_ties_and_neg_extremes,
    all_to_one_skew,
    adversarial_tile_spread,
};

fn fillLogits(logits: []f32, c: u32, pat: LogitPattern) void {
    const e_usize: usize = MOE_EXPERTS;
    for (0..c) |tok| {
        const row = logits[tok * e_usize .. (tok + 1) * e_usize];
        switch (pat) {
            .all_zero_ties => @memset(row, 0.0),
            .top16_ties_and_neg_extremes => {
                @memset(row, -100.0);
                // 16 experts tied at exact +4.0f (shifts across tokens to vary tied winners).
                const base = (tok * 7) % (e_usize - 16);
                for (0..16) |k| row[base + k] = 4.0;
            },
            .all_to_one_skew => {
                @memset(row, -10.0);
                for (0..8) |k| row[k] = 10.0 - @as(f32, @floatFromInt(k)) * 0.01;
            },
            .adversarial_tile_spread => {
                // For c >= 17 (including c = 512), k steps by c >= 17 so `(k*c + tok)/17` is
                // strictly distinct per token: at c = 512, experts 0..239 get 17 slots and
                // expert 240 gets 16 -> exact theoretical max `tc16 = 481`, `tc32 = 241`.
                @memset(row, -10.0);
                for (0..8) |k| {
                    const eid: usize = if (c >= 17)
                        @min((k * @as(usize, c) + tok) / 17, 240)
                    else
                        (@min((tok * 8 + k) / 17, 240) + k * 29) % 241;
                    row[eid] = 8.0 + @as(f32, @floatFromInt(8 - k)) * 0.1;
                }
            },
        }
    }
}

fn verifyMoeChain(h: *RdnaHarness, c: u32, pat: LogitPattern) !void {
    const total: usize = @as(usize, c) * MOE_TOPK;
    const logits_bytes: u64 = @as(u64, c) * MOE_EXPERTS * @sizeOf(f32);
    const ids_bytes: u64 = @as(u64, total) * @sizeOf(u32);
    const w_bytes: u64 = @as(u64, total) * @sizeOf(f32);
    const einfo_bytes: u64 = rdna_plan.EINFO_BYTES;
    const meta_bytes: u64 = alignUp(@as(u64, total) * 16 + 4096, 4096);

    var cur: u64 = 0;
    const logits_off = cur;
    cur = alignUp(cur + logits_bytes, 4096);
    const ids_off = cur;
    cur = alignUp(cur + ids_bytes, 4096);
    const w_off = cur;
    cur = alignUp(cur + w_bytes, 4096);
    const einfo_off = cur;
    cur = alignUp(cur + einfo_bytes, 4096);
    const slot_tok_off = cur;
    cur = alignUp(cur + ids_bytes, 4096);
    const slot_w_off = cur;
    cur = alignUp(cur + w_bytes, 4096);
    const tok_slot_off = cur;
    cur = alignUp(cur + ids_bytes, 4096);
    const dedup_off = cur;
    cur = alignUp(cur + meta_bytes, 4096);

    var arena = try h.ctx.createArena(@intCast(cur));
    defer arena.deinit();

    const host_logits = try h.allocator.alloc(f32, @as(usize, c) * MOE_EXPERTS);
    defer h.allocator.free(host_logits);
    fillLogits(host_logits, c, pat);
    try arena.buf.copyFromHost(h.ctx.queue, @intCast(logits_off), std.mem.sliceAsBytes(host_logits));

    var cb = try h.ctx.beginCommandBuffer(false);
    defer cb.release();

    // Step 1: First producer in the chain — router top-8 (`qs_fusion_moe_router_f32`).
    {
        var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
        const p_rt: MoeRouterParams = .{ .B = c };
        slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, ids_off, ids_bytes);
        slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, w_off, w_bytes);
        slots[2] = rdna_contracts.BoundSlot.buffer(.scratch, logits_off, logits_bytes);
        slots[3] = rdna_contracts.BoundSlot.value(MoeRouterParams, &p_rt);
        try dispatchValidated(&cb, &arena, "qs_fusion_moe_router_f32", h.p_router, &slots, c, 256);
    }

    // Step 2: Prefill MoE group + BM=16 & BM=32 tile lists (`qs_fusion_pf_gemm_moe_group_u32`).
    {
        var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
        const p_mg: MoeGroupParams = .{ .C = c, .K = MOE_TOPK, .E = MOE_EXPERTS, ._pad = 0 };
        slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, ids_off, ids_bytes);
        slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, w_off, w_bytes);
        slots[2] = rdna_contracts.BoundSlot.buffer(.scratch, einfo_off, einfo_bytes);
        slots[3] = rdna_contracts.BoundSlot.buffer(.scratch, slot_tok_off, ids_bytes);
        slots[4] = rdna_contracts.BoundSlot.buffer(.scratch, slot_w_off, w_bytes);
        slots[5] = rdna_contracts.BoundSlot.buffer(.scratch, tok_slot_off, ids_bytes);
        slots[6] = rdna_contracts.BoundSlot.buffer(.scratch, einfo_off + rdna_exec.EINFO_TILE_COUNTS_OFF, einfo_bytes - rdna_exec.EINFO_TILE_COUNTS_OFF);
        slots[7] = rdna_contracts.BoundSlot.buffer(.scratch, einfo_off + rdna_exec.EINFO_TILES_16_OFF, einfo_bytes - rdna_exec.EINFO_TILES_16_OFF);
        slots[8] = rdna_contracts.BoundSlot.buffer(.scratch, einfo_off + rdna_exec.EINFO_TILES_32_OFF, einfo_bytes - rdna_exec.EINFO_TILES_32_OFF);
        slots[9] = rdna_contracts.BoundSlot.value(MoeGroupParams, &p_mg);
        try dispatchValidated(&cb, &arena, "qs_fusion_pf_gemm_moe_group_u32", h.p_group, &slots, 1, 256);
    }

    // Step 3 (for B <= 8): Decode MoE dedup (`qs_fusion_moe_dedup_u32`).
    if (c <= 8) {
        var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
        const p_dd: MoeDedupParams = .{ .B = c, .K = MOE_TOPK, .out_cap = 64, ._pad = 0 };
        slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, ids_off, ids_bytes);
        slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, dedup_off, meta_bytes);
        slots[2] = rdna_contracts.BoundSlot.buffer(.scratch, dedup_off + 256, meta_bytes - 256);
        slots[3] = rdna_contracts.BoundSlot.buffer(.scratch, dedup_off + 512, meta_bytes - 512);
        slots[4] = rdna_contracts.BoundSlot.buffer(.scratch, dedup_off + 768, meta_bytes - 768);
        slots[5] = rdna_contracts.BoundSlot.value(MoeDedupParams, &p_dd);
        try dispatchValidated(&cb, &arena, "qs_fusion_moe_dedup_u32", h.p_dedup, &slots, 1, 32);
    }

    _ = try cb.commitAndWait();

    // Read back all producer outputs and prove every domain invariant.
    const out_ids = try h.allocator.alloc(u32, total);
    defer h.allocator.free(out_ids);
    const out_w = try h.allocator.alloc(f32, total);
    defer h.allocator.free(out_w);
    const out_einfo = try h.allocator.alloc(u32, einfo_bytes / 4);
    defer h.allocator.free(out_einfo);
    const out_slot_tok = try h.allocator.alloc(u32, total);
    defer h.allocator.free(out_slot_tok);
    const out_slot_w = try h.allocator.alloc(f32, total);
    defer h.allocator.free(out_slot_w);
    const out_tok_slot = try h.allocator.alloc(u32, total);
    defer h.allocator.free(out_tok_slot);

    try arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_ids), @intCast(ids_off));
    try arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_w), @intCast(w_off));
    try arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_einfo), @intCast(einfo_off));
    try arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_slot_tok), @intCast(slot_tok_off));
    try arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_slot_w), @intCast(slot_w_off));
    try arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_tok_slot), @intCast(tok_slot_off));

    // 1. Router output domain: every id < E and K=8 ids per token strictly distinct.
    var host_exp_cnt: [MOE_EXPERTS]u32 = @splat(0);
    for (0..c) |tok| {
        var seen_exp: [MOE_EXPERTS]bool = @splat(false);
        var w_sum: f64 = 0.0;
        for (0..MOE_TOPK) |k| {
            const eid = out_ids[tok * MOE_TOPK + k];
            const w = out_w[tok * MOE_TOPK + k];
            try std.testing.expect(eid < MOE_EXPERTS);
            try std.testing.expect(!seen_exp[eid]);
            seen_exp[eid] = true;
            host_exp_cnt[eid] += 1;
            try std.testing.expect(std.math.isFinite(w) and w > 0.0);
            w_sum += w;
        }
        try std.testing.expect(@abs(w_sum - 1.0) < 1e-3);
    }

    // 2. Group `einfo` prefix sums, exact host-derived counts/tiles, & slot tables.
    var exp_cursor: u32 = 0;
    var expected_tc16: u32 = 0;
    var expected_tc32: u32 = 0;
    for (0..MOE_EXPERTS) |e| {
        const off_e = out_einfo[2 * e];
        const cnt_e = out_einfo[2 * e + 1];
        try std.testing.expectEqual(exp_cursor, off_e);
        try std.testing.expectEqual(host_exp_cnt[e], cnt_e);
        try std.testing.expect(off_e + cnt_e <= total);
        exp_cursor += cnt_e;
        if (cnt_e > 0) {
            expected_tc16 += (cnt_e + 15) / 16;
            expected_tc32 += (cnt_e + 31) / 32;
        }
    }
    try std.testing.expectEqual(@as(u32, @intCast(total)), exp_cursor);

    const slot_seen = try h.allocator.alloc(bool, total);
    defer h.allocator.free(slot_seen);
    @memset(slot_seen, false);
    for (0..c) |tok| {
        for (0..MOE_TOPK) |k| {
            const idx = tok * MOE_TOPK + k;
            const slot = out_tok_slot[idx];
            try std.testing.expect(slot < total);
            try std.testing.expect(!slot_seen[slot]);
            slot_seen[slot] = true;
            try std.testing.expectEqual(@as(u32, @intCast(tok)), out_slot_tok[slot]);
            try std.testing.expectEqual(@as(u32, @bitCast(out_w[idx])), @as(u32, @bitCast(out_slot_w[slot])));
        }
    }

    // 3. Tile lists (`tiles_16`, `tiles_32`, and exact host-matched counts).
    const tc_u32: usize = @intCast(rdna_exec.EINFO_TILE_COUNTS_OFF / 4);
    const tc16 = out_einfo[tc_u32];
    const tc32 = out_einfo[tc_u32 + 1];
    try std.testing.expectEqual(expected_tc16, tc16);
    try std.testing.expectEqual(expected_tc32, tc32);
    try std.testing.expect(tc16 > 0 and tc16 <= rdna_plan.pfMoeMaxTiles(c, .tiles_16));
    try std.testing.expect(tc32 > 0 and tc32 <= rdna_plan.pfMoeMaxTiles(c, .tiles_32));
    if (c == 512 and pat == .adversarial_tile_spread) {
        try std.testing.expectEqual(@as(u32, 481), tc16);
        try std.testing.expectEqual(@as(u32, 241), tc32);
    }

    const tile_checks = [_]struct { base_u32: usize, count: u32, max_r: u32 }{
        .{ .base_u32 = @intCast(rdna_exec.EINFO_TILES_16_OFF / 4), .count = tc16, .max_r = 16 },
        .{ .base_u32 = @intCast(rdna_exec.EINFO_TILES_32_OFF / 4), .count = tc32, .max_r = 32 },
    };
    for (tile_checks) |chk| {
        @memset(slot_seen, false);
        var covered: usize = 0;
        for (0..chk.count) |t| {
            const base = chk.base_u32 + 4 * t;
            const e = out_einfo[base + 0];
            const row0 = out_einfo[base + 1];
            const r = out_einfo[base + 2];
            try std.testing.expect(e < MOE_EXPERTS);
            try std.testing.expect(r >= 1 and r <= chk.max_r);
            const off_e = out_einfo[2 * e];
            const cnt_e = out_einfo[2 * e + 1];
            try std.testing.expect(row0 >= off_e and @as(usize, row0) + @as(usize, r) <= @as(usize, off_e) + @as(usize, cnt_e));
            try std.testing.expect(@as(usize, row0) + @as(usize, r) <= total);
            for (0..r) |dr| {
                const s = @as(usize, row0) + dr;
                try std.testing.expect(!slot_seen[s]);
                slot_seen[s] = true;
                try std.testing.expect(out_slot_tok[s] < c);
            }
            covered += r;
        }
        try std.testing.expectEqual(total, covered);
    }

    // 4. Decode dedup domain (`uniq_ids`, `uniq_mask`, `uniq_slots`, `out_count`).
    if (c <= 8) {
        var dedup_u32: [256]u32 = undefined;
        try arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(&dedup_u32), @intCast(dedup_off));
        const uniq_ids = dedup_u32[0..64];
        const uniq_mask = dedup_u32[64..128];
        const uniq_slots = dedup_u32[128..192];
        const u_cnt = dedup_u32[192];

        try std.testing.expect(u_cnt >= MOE_TOPK and u_cnt <= total and u_cnt <= 64);
        const valid_tok_mask: u32 = (@as(u32, 1) << @intCast(c)) - 1;
        var mask_pop_total: usize = 0;
        for (0..u_cnt) |i| {
            const eid = uniq_ids[i];
            try std.testing.expect(eid < MOE_EXPERTS);
            if (i > 0) try std.testing.expect(eid > uniq_ids[i - 1]);
            const m = uniq_mask[i];
            try std.testing.expect(m != 0 and (m & ~valid_tok_mask) == 0);
            for (0..c) |tok| {
                if (((m >> @intCast(tok)) & 1) != 0) {
                    const slot_nib = (uniq_slots[i] >> @intCast(tok * 4)) & 0xF;
                    try std.testing.expect(slot_nib < MOE_TOPK);
                    try std.testing.expectEqual(eid, out_ids[tok * MOE_TOPK + slot_nib]);
                    mask_pop_total += 1;
                }
            }
        }
        try std.testing.expectEqual(total, mask_pop_total);
        for (u_cnt..64) |i| {
            try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), uniq_ids[i]);
        }
    }
}

const ScorePattern = enum {
    all_zero_ties,
    ascending,
    descending,
    tail_spike_and_ties,
};

fn verifyQsaTopk(h: *RdnaHarness, pos0: u32, nrows: u32, nv_max: u32, pat: ScorePattern) !void {
    const stride: u32 = @intCast(rdna_contracts.qsaScoresRowStride(nv_max));
    const scores_bytes = try rdna_contracts.qsaTopkScoresReachBytes(nrows, stride, nv_max);
    const scores_alloc = alignUp(scores_bytes, 4096);
    const sel_bytes: u64 = @as(u64, nrows) * QSA_SEL_STRIDE_U32 * @sizeOf(u32);
    const sel_alloc = alignUp(sel_bytes, 4096);

    const scores_off: u64 = 0;
    const sel_off: u64 = scores_alloc;
    var arena = try h.ctx.createArena(@intCast(scores_alloc + sel_alloc));
    defer arena.deinit();

    const scores_elems: usize = @intCast(scores_alloc / @sizeOf(f32));
    const host_scores = try h.allocator.alloc(f32, scores_elems);
    defer h.allocator.free(host_scores);
    @memset(host_scores, 0.0);

    for (0..nrows) |r| {
        const nv_row: usize = @intCast((pos0 + @as(u32, @intCast(r)) + 1) >> 2);
        const row = host_scores[r * @as(usize, stride) .. r * @as(usize, stride) + nv_max];
        for (0..nv_row) |j| {
            row[j] = switch (pat) {
                .all_zero_ties => 0.0,
                .ascending => @as(f32, @floatFromInt(j)) * 1e-3,
                .descending => @as(f32, @floatFromInt(nv_row - j)) * 1e-3,
                .tail_spike_and_ties => if (j + 16 >= nv_row) 1.0e6 else 1.0,
            };
        }
    }
    try arena.buf.copyFromHost(h.ctx.queue, @intCast(scores_off), std.mem.sliceAsBytes(host_scores));

    var cb = try h.ctx.beginCommandBuffer(false);
    defer cb.release();
    {
        var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
        slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, scores_off, scores_alloc);
        slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, sel_off, sel_alloc);
        slots[2] = rdna_contracts.BoundSlot.value(u32, &pos0);
        slots[3] = rdna_contracts.BoundSlot.value(u32, &nrows);
        slots[4] = rdna_contracts.BoundSlot.value(u32, &stride);
        slots[5] = rdna_contracts.BoundSlot.value(u32, &nv_max);
        try dispatchValidated(&cb, &arena, "k_qsa_topk", h.p_topk, &slots, nrows, 1024);
    }
    _ = try cb.commitAndWait();

    const out_sel = try h.allocator.alloc(u32, @as(usize, nrows) * QSA_SEL_STRIDE_U32);
    defer h.allocator.free(out_sel);
    try arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_sel), @intCast(sel_off));

    const block_seen = try h.allocator.alloc(bool, nv_max);
    defer h.allocator.free(block_seen);

    for (0..nrows) |r| {
        const row = out_sel[r * QSA_SEL_STRIDE_U32 .. (r + 1) * QSA_SEL_STRIDE_U32];
        const nv_row: u32 = (pos0 + @as(u32, @intCast(r)) + 1) >> 2;
        const n_live = row[0];
        const hdr_nv = row[1];
        const mode = row[2];
        try std.testing.expectEqual(nv_row, hdr_nv);
        if (nv_row <= 512) {
            try std.testing.expectEqual(@as(u32, 0), mode);
            try std.testing.expectEqual(nv_row, n_live);
            continue;
        }
        const expect_mode: u32 = if (nv_max <= 1024) 1 else 2;
        try std.testing.expectEqual(expect_mode, mode);
        try std.testing.expectEqual(@as(u32, 512), n_live);

        @memset(block_seen[0..nv_row], false);
        for (0..n_live) |j| {
            const bid = row[4 + j];
            try std.testing.expect(bid < nv_row);
            try std.testing.expect(!block_seen[bid]);
            block_seen[bid] = true;
            if (j > 0) try std.testing.expect(bid > row[4 + j - 1]);
        }
        if (pat == .tail_spike_and_ties) {
            for (nv_row - 16..nv_row) |spike_bid| {
                try std.testing.expect(block_seen[spike_bid]);
            }
        }
    }
}

test "gpu rdna producer domain: router -> group/tile-lists -> dedup across edge shapes and tie-heavy logits" {
    const a = std.testing.allocator;
    var h = try RdnaHarness.init(a);
    defer h.deinit();

    const patterns = [_]LogitPattern{
        .all_zero_ties,
        .top16_ties_and_neg_extremes,
        .all_to_one_skew,
        .adversarial_tile_spread,
    };
    const chunk_sizes = [_]u32{ 1, 8, 512 };
    for (chunk_sizes) |c| {
        for (patterns) |pat| {
            try verifyMoeChain(&h, c, pat);
        }
    }
}

test "gpu rdna producer domain: k_qsa_topk sel ids < nv_b at nv_b = 513 (bitonic), 1025 (radix), and 1050" {
    const a = std.testing.allocator;
    var h = try RdnaHarness.init(a);
    defer h.deinit();

    const patterns = [_]ScorePattern{
        .all_zero_ties,
        .ascending,
        .descending,
        .tail_spike_and_ties,
    };
    const cases = [_]struct { pos0: u32, nrows: u32, nv_max: u32 }{
        .{ .pos0 = 2051, .nrows = 1, .nv_max = 513 }, // exact nv_b = 513 (bitonic)
        .{ .pos0 = 2047, .nrows = 5, .nv_max = 513 }, // mixed dense (512) + sparse (513)
        .{ .pos0 = 4099, .nrows = 1, .nv_max = 1025 }, // exact nv_b = 1025 (radix)
        .{ .pos0 = 4095, .nrows = 5, .nv_max = 1025 }, // mixed 1024 + 1025 across radix boundary
        .{ .pos0 = 4196, .nrows = 4, .nv_max = 1050 }, // multi-row radix > 1024
    };
    for (cases) |tc| {
        for (patterns) |pat| {
            try verifyQsaTopk(&h, tc.pos0, tc.nrows, tc.nv_max, pat);
        }
    }
}
