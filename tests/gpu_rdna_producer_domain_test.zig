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
const kg_llm = @import("quickgroup_llm");
const rdna_attn = @import("quickgroup_rdna_attn");
const qwen4 = @import("qwen4");

const rdna_contracts = qwen4.rdna_contracts;
const rdna_exec = qwen4.rdna_executor;
const rdna_hsaco_abi = qwen4.rdna_hsaco_abi;
const rdna_plan = qwen4.routes.rdna;
const gpu_device = qwen4.gpu_device;

const MOE_EXPERTS: u32 = 256;
const MOE_TOPK: u32 = 8;
const QSA_SEL_STRIDE_U32: usize = 1024;

const MoeRouterParams = fusion.rdna_qwen4_aux_ref.MoeRouterParams;
const MoeGroupParams = fusion.rdna_routing_ref.MoeGroupParams;
const MoeDedupParams = fusion.rdna_routing_ref.MoeDedupParams;
const QsaIprepParams = fusion.rdna_qwen4_aux_ref.QsaIprepParams;
const QsaPoolF16Params = fusion.rdna_qwen4_aux_ref.QsaPoolF16Params;
const QsArgmaxParams = kg_llm.llm_abi.ArgmaxParams;

const RdnaHarness = struct {
    allocator: std.mem.Allocator,
    ctx: qs.Context,
    arch: rdna_exec.RdnaArch,
    p_router: qs.Pipeline,
    p_group: qs.Pipeline,
    p_dedup: qs.Pipeline,
    p_topk: qs.Pipeline,
    p_iprep: qs.Pipeline,
    p_pool: qs.Pipeline,
    p_score: qs.Pipeline,
    p_argmax: qs.Pipeline,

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

        // Verify all required kernels for this chip have exact visible kernarg sizes in the HSACO (#186).
        var mismatch: rdna_hsaco_abi.MismatchDetail = .{};
        rdna_hsaco_abi.verifyKernargSizes(
            allocator,
            hsaco_bytes,
            rdna_exec.requiredHsacoAbiForArch(arch),
            &mismatch,
        ) catch |err| {
            std.debug.print("HSACO ABI mismatch: err={s} kernel={s} expected={d} actual={d}\n", .{
                @errorName(err),
                mismatch.name,
                mismatch.expected_bytes,
                mismatch.actual_bytes,
            });
            return err;
        };

        var p_router = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "qs_fusion_moe_router_f32", .fast);
        errdefer p_router.deinit();
        var p_group = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "qs_fusion_pf_gemm_moe_group_u32", .fast);
        errdefer p_group.deinit();
        var p_dedup = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "qs_fusion_moe_dedup_u32", .fast);
        errdefer p_dedup.deinit();
        var p_topk = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "k_qsa_topk", .fast);
        errdefer p_topk.deinit();
        var p_iprep = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "qs_fusion_qsa_iprep_f32", .fast);
        errdefer p_iprep.deinit();
        var p_pool = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "qs_fusion_qsa_pool_f16", .fast);
        errdefer p_pool.deinit();
        var p_score = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "k_qsa_score", .fast);
        errdefer p_score.deinit();
        var p_argmax = try ctx.dev.compileKernel(.hsaco, hsaco_bytes, "qs_fus__llm_greedy_argmax_f32", .fast);
        errdefer p_argmax.deinit();

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .arch = arch,
            .p_router = p_router,
            .p_group = p_group,
            .p_dedup = p_dedup,
            .p_topk = p_topk,
            .p_iprep = p_iprep,
            .p_pool = p_pool,
            .p_score = p_score,
            .p_argmax = p_argmax,
        };
    }

    fn deinit(self: *RdnaHarness) void {
        self.p_argmax.deinit();
        self.p_score.deinit();
        self.p_pool.deinit();
        self.p_iprep.deinit();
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

fn hfQsaPoolBlockF64(raw_keys: []const f32, blk: usize, k_norm: []const f32, rope_theta: f64, eps: f64) [128]f64 {
    var mean: [128]f64 = undefined;
    var sq_sum: f64 = 0.0;
    const t0 = blk * 4;
    for (0..128) |d| {
        const m = (@as(f64, raw_keys[(t0 + 0) * 128 + d]) +
            @as(f64, raw_keys[(t0 + 1) * 128 + d]) +
            @as(f64, raw_keys[(t0 + 2) * 128 + d]) +
            @as(f64, raw_keys[(t0 + 3) * 128 + d])) * 0.25;
        mean[d] = m;
        sq_sum += m * m;
    }
    const inv_rms = 1.0 / @sqrt(sq_sum / 128.0 + eps);
    var normed: [128]f64 = undefined;
    for (0..128) |d| normed[d] = mean[d] * inv_rms * @as(f64, k_norm[d]);
    var out: [128]f64 = normed;
    const log_theta = @log(rope_theta);
    const pos_f: f64 = @floatFromInt(t0);
    for (0..32) |pair| {
        const freq = @exp(-(@as(f64, @floatFromInt(pair)) * (2.0 / 64.0)) * log_theta);
        const angle = pos_f * freq;
        const sv = @sin(angle);
        const cv = @cos(angle);
        const a = normed[pair];
        const b = normed[pair + 32];
        out[pair] = a * cv - b * sv;
        out[pair + 32] = a * sv + b * cv;
    }
    return out;
}

fn hfQsaQueryF64(raw_q_4h: []const f32, pos: usize, q_norm: []const f32, rope_theta: f64, eps: f64) [4][128]f64 {
    var out: [4][128]f64 = undefined;
    const log_theta = @log(rope_theta);
    const pos_f: f64 = @floatFromInt(pos);
    for (0..4) |h_i| {
        var sq_sum: f64 = 0.0;
        for (0..128) |d| {
            const x = @as(f64, raw_q_4h[h_i * 128 + d]);
            sq_sum += x * x;
        }
        const inv_rms = 1.0 / @sqrt(sq_sum / 128.0 + eps);
        var normed: [128]f64 = undefined;
        for (0..128) |d| normed[d] = @as(f64, raw_q_4h[h_i * 128 + d]) * inv_rms * @as(f64, q_norm[d]);
        out[h_i] = normed;
        for (0..32) |pair| {
            const freq = @exp(-(@as(f64, @floatFromInt(pair)) * (2.0 / 64.0)) * log_theta);
            const angle = pos_f * freq;
            const sv = @sin(angle);
            const cv = @cos(angle);
            const a = normed[pair];
            const b = normed[pair + 32];
            out[h_i][pair] = a * cv - b * sv;
            out[h_i][pair + 32] = a * sv + b * cv;
        }
    }
    return out;
}

fn dispatchMultiArena(
    cb: *qs.CommandBuffer,
    weights_arena: *const qs.Arena,
    state_arena: *const qs.Arena,
    scratch_arena: *const qs.Arena,
    name: []const u8,
    pipeline: qs.Pipeline,
    slots: *const [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot,
    grid_x: u32,
    wg_x: u32,
) !void {
    return dispatchMultiArenaForArch(cb, false, weights_arena, state_arena, scratch_arena, name, pipeline, slots, grid_x, wg_x);
}

fn dispatchMultiArenaForArch(
    cb: *qs.CommandBuffer,
    is_gfx1151: bool,
    weights_arena: *const qs.Arena,
    state_arena: *const qs.Arena,
    scratch_arena: *const qs.Arena,
    name: []const u8,
    pipeline: qs.Pipeline,
    slots: *const [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot,
    grid_x: u32,
    wg_x: u32,
) !void {
    const bounds: rdna_contracts.ArenaBounds = .{
        .weights_id = @intFromPtr(weights_arena.buf.raw),
        .weights_cap = weights_arena.capacity(),
        .state_id = @intFromPtr(state_arena.buf.raw),
        .state_cap = state_arena.capacity(),
        .scratch_id = @intFromPtr(scratch_arena.buf.raw),
        .scratch_cap = scratch_arena.capacity(),
    };
    const val = try rdna_contracts.validateDispatchForArch(name, is_gfx1151, bounds, slots, grid_x, wg_x);
    const ticket = val.ticket();
    var enc = try cb.beginCompute();
    defer enc.end();
    for (slots, 0..) |s, i| {
        if (!s.bound) continue;
        if (s.is_buf) {
            const ar: *const qs.Arena = switch (s.kind) {
                .weights, .df_weights => weights_arena,
                .state => state_arena,
                .scratch, .df_scratch, .df_host => scratch_arena,
            };
            if (ar.ownerHold()) |hold| {
                try enc.setBufferHeld(ar.buf.raw, hold, @intCast(s.off), @intCast(i));
            } else {
                try enc.setBuffer(ar.buf.raw, @intCast(s.off), @intCast(i));
            }
        } else {
            try enc.setBytes(&s.bytes, s.len, @intCast(i));
        }
    }
    try enc.bindPipeline(ticket, pipeline);
    try enc.launchThreadgroups(ticket, .{ grid_x, 1, 1 }, .{ wg_x, 1, 1 });
}

test "gpu rdna (#186): QSA iprep -> pool_f16 -> score -> topk matches f64 HF reference at 2049, 2052, 4096, 8190 (prefill, decode, rewind)" {
    const a = std.testing.allocator;
    var h = try RdnaHarness.init(a);
    defer h.deinit();

    const max_len: usize = 8190;
    const max_blocks: usize = max_len / 4; // 2047
    const rope_theta: f32 = 10_000_000.0;
    const eps: f32 = 1.0e-6;
    const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
    const stride: u32 = @intCast(rdna_contracts.qsaScoresRowStride(max_blocks));

    var prng = std.Random.DefaultPrng.init(0x5153_4131_3836_0002);
    const rng = prng.random();

    const iqk_all = try a.alloc(f32, max_len * 640);
    defer a.free(iqk_all);
    const raw_k_all = try a.alloc(f32, max_len * 128);
    defer a.free(raw_k_all);
    var q_norm: [128]f32 = undefined;
    var k_norm: [128]f32 = undefined;
    for (&q_norm) |*v| v.* = 0.6 + rng.float(f32) * 0.8;
    for (&k_norm) |*v| v.* = 0.6 + rng.float(f32) * 0.8;

    for (0..max_len) |t| {
        const blk = t / 4;
        const mag: f32 = 0.25 + @as(f32, @floatFromInt((t % 4) + 1)) * 0.75;
        const blk_bias: f32 = @sin(@as(f32, @floatFromInt(blk)) * 0.13) * 1.5;
        for (0..4) |hi| {
            for (0..128) |d| {
                iqk_all[(t * 5 + hi) * 128 + d] = (rng.float(f32) - 0.5) * 1.2 + (if (d < 64) blk_bias * 0.4 else 0.0);
            }
        }
        for (0..128) |d| {
            const v = ((rng.float(f32) - 0.5) * 1.5 + (if (d < 64) blk_bias else 0.0)) * mag;
            iqk_all[(t * 5 + 4) * 128 + d] = v;
            raw_k_all[t * 128 + d] = v;
        }
    }

    const ref_pooled = try a.alloc([128]f64, max_blocks);
    defer a.free(ref_pooled);
    for (0..max_blocks) |b| ref_pooled[b] = hfQsaPoolBlockF64(raw_k_all, b, &k_norm, rope_theta, eps);

    // Arenas: weights (q_norm, k_norm), state (ik_cache, ip_f16), scratch (iqk, iq, scores, topk).
    const qn_off: u64 = 0;
    const kn_off: u64 = 4096;
    var w_arena = try h.ctx.createArena(8192);
    defer w_arena.deinit();
    try w_arena.buf.copyFromHost(h.ctx.queue, @intCast(qn_off), std.mem.sliceAsBytes(&q_norm));
    try w_arena.buf.copyFromHost(h.ctx.queue, @intCast(kn_off), std.mem.sliceAsBytes(&k_norm));

    const ik_bytes: u64 = alignUp(@as(u64, max_len) * 128 * @sizeOf(f32), 4096);
    const ip_bytes: u64 = alignUp(@as(u64, max_blocks) * 128 * @sizeOf(u16), 4096);
    const ik_off: u64 = 0;
    const ip_off: u64 = ik_bytes;
    var st_arena = try h.ctx.createArena(@intCast(ik_bytes + ip_bytes));
    defer st_arena.deinit();

    const chunk_cap: u64 = 512;
    const iqk_bytes: u64 = alignUp(chunk_cap * 640 * @sizeOf(f32), 4096);
    const iq_bytes: u64 = alignUp(chunk_cap * 512 * @sizeOf(f32), 4096);
    const sc_bytes: u64 = alignUp(chunk_cap * @as(u64, stride) * @sizeOf(f32), 4096);
    const sel_bytes: u64 = alignUp(chunk_cap * QSA_SEL_STRIDE_U32 * @sizeOf(u32), 4096);
    const iqk_off: u64 = 0;
    const iq_off: u64 = iqk_off + iqk_bytes;
    const sc_off: u64 = iq_off + iq_bytes;
    const sel_off: u64 = sc_off + sc_bytes;
    var sc_arena = try h.ctx.createArena(@intCast(sel_off + sel_bytes));
    defer sc_arena.deinit();

    const ip_pf_8190 = try a.alloc(u16, max_blocks * 128);
    defer a.free(ip_pf_8190);
    const lengths = [_]usize{ 2049, 2052, 4096, 8190 };
    const Pair = struct { score: f64, idx: u32 };
    const ref_pairs = try a.alloc(Pair, max_blocks);
    defer a.free(ref_pairs);

    // 1. Chunked prefill (chunk=512) at all 4 lengths vs f64 HF reference.
    for (lengths) |prompt_len| {
        const nv: u32 = @intCast(prompt_len / 4);
        var last_c: u32 = 0;
        var last_pos0: u32 = 0;
        var off: usize = 0;
        while (off < prompt_len) {
            const c: u32 = @intCast(@min(@as(usize, 512), prompt_len - off));
            const pos0: u32 = @intCast(off);
            try sc_arena.buf.copyFromHost(h.ctx.queue, @intCast(iqk_off), std.mem.sliceAsBytes(iqk_all[off * 640 .. (off + c) * 640]));

            var cb = try h.ctx.beginCommandBuffer(false);
            defer cb.release();
            {
                var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                const p_ip: QsaIprepParams = .{ .B = c, .pos0 = pos0, .rope_theta = rope_theta, .eps = eps };
                slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, iqk_off, iqk_bytes);
                slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, iq_off, iq_bytes);
                slots[2] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                slots[3] = rdna_contracts.BoundSlot.buffer(.weights, qn_off, 512);
                slots[4] = rdna_contracts.BoundSlot.value(QsaIprepParams, &p_ip);
                try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_iprep_f32", h.p_iprep, &slots, c * 5, 128);
            }
            const blk_start: u32 = pos0 / 4;
            const blk_end: u32 = (pos0 + c) / 4;
            if (blk_end > blk_start) {
                var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                const p_pl: QsaPoolF16Params = .{ .first_block = blk_start, .n_blocks = blk_end - blk_start, .rope_theta = rope_theta, .eps = eps };
                slots[0] = rdna_contracts.BoundSlot.buffer(.state, ip_off, ip_bytes);
                slots[1] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                slots[2] = rdna_contracts.BoundSlot.buffer(.weights, kn_off, 512);
                slots[3] = rdna_contracts.BoundSlot.value(QsaPoolF16Params, &p_pl);
                try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_pool_f16", h.p_pool, &slots, blk_end - blk_start, 128);
            }
            if (off + c == prompt_len and blk_end > 512) {
                const nv_max: u32 = blk_end;
                {
                    var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                    slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, iq_off, iq_bytes);
                    slots[1] = rdna_contracts.BoundSlot.buffer(.state, ip_off, ip_bytes);
                    slots[2] = rdna_contracts.BoundSlot.buffer(.scratch, sc_off, sc_bytes);
                    slots[3] = rdna_contracts.BoundSlot.value(u32, &pos0);
                    slots[4] = rdna_contracts.BoundSlot.value(u32, &c);
                    slots[5] = rdna_contracts.BoundSlot.value(u32, &stride);
                    slots[6] = rdna_contracts.BoundSlot.value(u32, &nv_max);
                    const is_gfx1151 = h.arch == .gfx1151;
                    const score_grid = try rdna_attn.qsaScoreGridX(is_gfx1151, c, nv_max);
                    try dispatchMultiArenaForArch(&cb, is_gfx1151, &w_arena, &st_arena, &sc_arena, "k_qsa_score", h.p_score, &slots, score_grid, 128);
                }
                {
                    var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                    slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, sc_off, sc_bytes);
                    slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, sel_off, sel_bytes);
                    slots[2] = rdna_contracts.BoundSlot.value(u32, &pos0);
                    slots[3] = rdna_contracts.BoundSlot.value(u32, &c);
                    slots[4] = rdna_contracts.BoundSlot.value(u32, &stride);
                    slots[5] = rdna_contracts.BoundSlot.value(u32, &nv_max);
                    try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "k_qsa_topk", h.p_topk, &slots, c, 1024);
                }
            }
            _ = try cb.commitAndWait();
            last_c = c;
            last_pos0 = pos0;
            off += c;
        }

        const got_ip = try a.alloc(u16, @as(usize, nv) * 128);
        defer a.free(got_ip);
        try st_arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(got_ip), @intCast(ip_off));
        if (prompt_len == 8190) @memcpy(ip_pf_8190, got_ip);

        var max_err: f64 = 0.0;
        for (0..nv) |b| {
            for (0..128) |d| {
                const hf_v: f16 = @bitCast(got_ip[b * 128 + d]);
                const err = @abs(@as(f64, @floatCast(hf_v)) - ref_pooled[b][d]);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err <= 3.0e-3);

        if (nv > 512) {
            const out_scores = try a.alloc(f32, @as(usize, last_c) * @as(usize, stride));
            defer a.free(out_scores);
            try sc_arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_scores), @intCast(sc_off));
            const last_scores = out_scores[@as(usize, last_c - 1) * @as(usize, stride) ..][0..nv];

            const out_sel = try a.alloc(u32, @as(usize, last_c) * QSA_SEL_STRIDE_U32);
            defer a.free(out_sel);
            try sc_arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_sel), @intCast(sel_off));
            const last_row = out_sel[@as(usize, last_c - 1) * QSA_SEL_STRIDE_U32 .. @as(usize, last_c) * QSA_SEL_STRIDE_U32];
            try std.testing.expectEqual(@as(u32, 512), last_row[0]);
            const got_top = last_row[4 .. 4 + 512];

            const pos = prompt_len - 1;
            const ref_q = hfQsaQueryF64(iqk_all[pos * 640 .. pos * 640 + 512], pos, &q_norm, rope_theta, eps);
            var max_score_err: f64 = 0.0;
            for (0..nv) |b| {
                var s_ref: f64 = 0.0;
                for (0..4) |hi| {
                    var dot: f64 = 0.0;
                    for (0..128) |d| dot += ref_q[hi][d] * ref_pooled[b][d];
                    if (dot > 0.0) s_ref += dot * inv_sqrt128;
                }
                const s_err = @abs(@as(f64, last_scores[b]) - s_ref);
                if (s_err > max_score_err) max_score_err = s_err;
                ref_pairs[b] = .{ .score = s_ref, .idx = @intCast(b) };
            }
            try std.testing.expect(max_score_err <= 2.0e-2);
            std.mem.sort(Pair, ref_pairs[0..nv], {}, struct {
                fn lessThan(_: void, x: Pair, y: Pair) bool {
                    if (x.score != y.score) return x.score > y.score;
                    return x.idx < y.idx;
                }
            }.lessThan);
            var ref_top: [512]u32 = undefined;
            for (0..512) |i| ref_top[i] = ref_pairs[i].idx;
            std.mem.sort(u32, &ref_top, {}, std.sort.asc(u32));
            try std.testing.expectEqualSlices(u32, &ref_top, got_top);
        }
    }

    // 1b. Non-tied positive-score chain (distinct strictly positive scores across all blocks)
    //     plus direct mode-1 (nv=513, 600) and mode-2 (nv=1025) tie-breaking verification on live GPU.
    {
        // Construct non-tied positive scores via iprep -> pool_f16 -> score -> topk at 2052 (nv=513, mode 1)
        // and 4096 (nv=1024, mode 1) and 4100 (nv=1025, mode 2): every block b has a unique positive score
        // by placing a distinct positive amplitude in non-RoPE dimensions [64..127] (where RoPE is identity).
        const nt_len: usize = 4100;
        const nt_blocks: usize = nt_len / 4; // 1025
        const nt_iqk = try a.alloc(f32, nt_len * 640);
        defer a.free(nt_iqk);
        const nt_raw_k = try a.alloc(f32, nt_len * 128);
        defer a.free(nt_raw_k);
        var nt_qn: [128]f32 = @splat(1.0);
        var nt_kn: [128]f32 = @splat(1.0);
        try w_arena.buf.copyFromHost(h.ctx.queue, @intCast(qn_off), std.mem.sliceAsBytes(&nt_qn));
        try w_arena.buf.copyFromHost(h.ctx.queue, @intCast(kn_off), std.mem.sliceAsBytes(&nt_kn));

        for (0..nt_len) |t| {
            const blk = t / 4;
            const frac: f32 = @as(f32, @floatFromInt((blk * 37) % nt_blocks)) / @as(f32, @floatFromInt(nt_blocks));
            const c_b: f32 = 0.2 + 0.75 * frac;
            const s_b: f32 = @sqrt(@max(@as(f32, 0.0), 1.0 - c_b * c_b));
            for (0..4) |hi| {
                for (0..128) |d| {
                    nt_iqk[(t * 5 + hi) * 128 + d] = if (d >= 64 and d < 96) 1.0 else 0.0;
                }
            }
            for (0..128) |d| {
                // Unit-circle angle (c_b, s_b) in non-RoPE dims [64..95] vs [96..127] gives exact
                // linear score spacing (~0.033 step across 1025 blocks) with zero ties.
                const v: f32 = if (d >= 64 and d < 96) c_b else if (d >= 96) s_b else 0.0;
                nt_iqk[(t * 5 + 4) * 128 + d] = v;
                nt_raw_k[t * 128 + d] = v;
            }
        }
        const nt_ref_pooled = try a.alloc([128]f64, nt_blocks);
        defer a.free(nt_ref_pooled);
        for (0..nt_blocks) |b| nt_ref_pooled[b] = hfQsaPoolBlockF64(nt_raw_k, b, &nt_kn, rope_theta, eps);

        for ([_]usize{ 2052, 4096, 4100 }) |prompt_len| {
            const nv: u32 = @intCast(prompt_len / 4);
            var last_c: u32 = 0;
            var off: usize = 0;
            while (off < prompt_len) {
                const c: u32 = @intCast(@min(@as(usize, 512), prompt_len - off));
                const pos0: u32 = @intCast(off);
                try sc_arena.buf.copyFromHost(h.ctx.queue, @intCast(iqk_off), std.mem.sliceAsBytes(nt_iqk[off * 640 .. (off + c) * 640]));
                var cb = try h.ctx.beginCommandBuffer(false);
                defer cb.release();
                {
                    var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                    const p_ip: QsaIprepParams = .{ .B = c, .pos0 = pos0, .rope_theta = rope_theta, .eps = eps };
                    slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, iqk_off, iqk_bytes);
                    slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, iq_off, iq_bytes);
                    slots[2] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                    slots[3] = rdna_contracts.BoundSlot.buffer(.weights, qn_off, 512);
                    slots[4] = rdna_contracts.BoundSlot.value(QsaIprepParams, &p_ip);
                    try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_iprep_f32", h.p_iprep, &slots, c * 5, 128);
                }
                const blk_start: u32 = pos0 / 4;
                const blk_end: u32 = (pos0 + c) / 4;
                if (blk_end > blk_start) {
                    var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                    const p_pl: QsaPoolF16Params = .{ .first_block = blk_start, .n_blocks = blk_end - blk_start, .rope_theta = rope_theta, .eps = eps };
                    slots[0] = rdna_contracts.BoundSlot.buffer(.state, ip_off, ip_bytes);
                    slots[1] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                    slots[2] = rdna_contracts.BoundSlot.buffer(.weights, kn_off, 512);
                    slots[3] = rdna_contracts.BoundSlot.value(QsaPoolF16Params, &p_pl);
                    try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_pool_f16", h.p_pool, &slots, blk_end - blk_start, 128);
                }
                if (off + c == prompt_len) {
                    const nv_max: u32 = blk_end;
                    {
                        var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                        slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, iq_off, iq_bytes);
                        slots[1] = rdna_contracts.BoundSlot.buffer(.state, ip_off, ip_bytes);
                        slots[2] = rdna_contracts.BoundSlot.buffer(.scratch, sc_off, sc_bytes);
                        slots[3] = rdna_contracts.BoundSlot.value(u32, &pos0);
                        slots[4] = rdna_contracts.BoundSlot.value(u32, &c);
                        slots[5] = rdna_contracts.BoundSlot.value(u32, &stride);
                        slots[6] = rdna_contracts.BoundSlot.value(u32, &nv_max);
                        const is_gfx1151 = h.arch == .gfx1151;
                        const score_grid = try rdna_attn.qsaScoreGridX(is_gfx1151, c, nv_max);
                        try dispatchMultiArenaForArch(&cb, is_gfx1151, &w_arena, &st_arena, &sc_arena, "k_qsa_score", h.p_score, &slots, score_grid, 128);
                    }
                    {
                        var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                        slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, sc_off, sc_bytes);
                        slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, sel_off, sel_bytes);
                        slots[2] = rdna_contracts.BoundSlot.value(u32, &pos0);
                        slots[3] = rdna_contracts.BoundSlot.value(u32, &c);
                        slots[4] = rdna_contracts.BoundSlot.value(u32, &stride);
                        slots[5] = rdna_contracts.BoundSlot.value(u32, &nv_max);
                        try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "k_qsa_topk", h.p_topk, &slots, c, 1024);
                    }
                }
                _ = try cb.commitAndWait();
                last_c = c;
                off += c;
            }
            const out_scores = try a.alloc(f32, @as(usize, last_c) * @as(usize, stride));
            defer a.free(out_scores);
            try sc_arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_scores), @intCast(sc_off));
            const last_scores = out_scores[@as(usize, last_c - 1) * @as(usize, stride) ..][0..nv];

            const out_sel = try a.alloc(u32, @as(usize, last_c) * QSA_SEL_STRIDE_U32);
            defer a.free(out_sel);
            try sc_arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(out_sel), @intCast(sel_off));
            const last_row = out_sel[@as(usize, last_c - 1) * QSA_SEL_STRIDE_U32 .. @as(usize, last_c) * QSA_SEL_STRIDE_U32];
            try std.testing.expectEqual(@as(u32, 512), last_row[0]);
            const got_top = last_row[4 .. 4 + 512];

            const pos = prompt_len - 1;
            const ref_q = hfQsaQueryF64(nt_iqk[pos * 640 .. pos * 640 + 512], pos, &nt_qn, rope_theta, eps);
            var max_score_err: f64 = 0.0;
            for (0..nv) |b| {
                var s_ref: f64 = 0.0;
                for (0..4) |hi| {
                    var dot: f64 = 0.0;
                    for (0..128) |d| dot += ref_q[hi][d] * nt_ref_pooled[b][d];
                    if (dot > 0.0) s_ref += dot * inv_sqrt128;
                }
                try std.testing.expect(s_ref > 0.0);
                const s_err = @abs(@as(f64, last_scores[b]) - s_ref);
                if (s_err > max_score_err) max_score_err = s_err;
                ref_pairs[b] = .{ .score = s_ref, .idx = @intCast(b) };
            }
            try std.testing.expect(max_score_err <= 2.0e-2);
            std.mem.sort(Pair, ref_pairs[0..nv], {}, struct {
                fn lessThan(_: void, x: Pair, y: Pair) bool {
                    if (x.score != y.score) return x.score > y.score;
                    return x.idx < y.idx;
                }
            }.lessThan);
            // Verify strict separation at the 512 cutoff (zero ties).
            try std.testing.expect(ref_pairs[511].score > ref_pairs[512].score + 1.0e-4);
            var ref_top: [512]u32 = undefined;
            for (0..512) |i| ref_top[i] = ref_pairs[i].idx;
            std.mem.sort(u32, &ref_top, {}, std.sort.asc(u32));
            try std.testing.expectEqualSlices(u32, &ref_top, got_top);
        }

        // Direct live-GPU k_qsa_topk tie-breaking check: mode 1 (nv=513, 600, 1024) and mode 2 (nv=1025)
        // with mixed higher + exact 0.0 / 1.5 ties must match lowest-index tie-breaking bit-for-bit.
        var tie_prng = std.Random.DefaultPrng.init(0x5153_4154_4F50_4B31);
        const tie_rng = tie_prng.random();
        for ([_]struct { nv: u32, ncols: u32, mode: u32 }{
            .{ .nv = 513, .ncols = 513, .mode = 1 },
            .{ .nv = 600, .ncols = 600, .mode = 1 },
            .{ .nv = 1024, .ncols = 1024, .mode = 1 },
            .{ .nv = 1025, .ncols = 1025, .mode = 2 },
        }) |tc| {
            const s_row = try a.alloc(f32, stride);
            defer a.free(s_row);
            @memset(s_row, 0.0);
            for (0..tc.nv) |b| {
                const u = tie_rng.float(f32);
                const s: f32 = if (u < 0.35) 0.0 else if (u < 0.55) 1.5 else tie_rng.float(f32) * 10.0;
                s_row[b] = s;
                ref_pairs[b] = .{ .score = @as(f64, s), .idx = @intCast(b) };
            }
            try sc_arena.buf.copyFromHost(h.ctx.queue, @intCast(sc_off), std.mem.sliceAsBytes(s_row));
            var cb = try h.ctx.beginCommandBuffer(false);
            defer cb.release();
            const pos0_t: u32 = tc.nv * 4 - 1;
            const nrows_t: u32 = 1;
            const ncols_t: u32 = tc.ncols;
            var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
            slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, sc_off, sc_bytes);
            slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, sel_off, sel_bytes);
            slots[2] = rdna_contracts.BoundSlot.value(u32, &pos0_t);
            slots[3] = rdna_contracts.BoundSlot.value(u32, &nrows_t);
            slots[4] = rdna_contracts.BoundSlot.value(u32, &stride);
            slots[5] = rdna_contracts.BoundSlot.value(u32, &ncols_t);
            try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "k_qsa_topk", h.p_topk, &slots, 1, 1024);
            _ = try cb.commitAndWait();

            var got_sel: [QSA_SEL_STRIDE_U32]u32 = undefined;
            try sc_arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(&got_sel), @intCast(sel_off));
            try std.testing.expectEqual(@as(u32, 512), got_sel[0]);
            try std.testing.expectEqual(tc.nv, got_sel[1]);
            try std.testing.expectEqual(tc.mode, got_sel[2]);

            std.mem.sort(Pair, ref_pairs[0..tc.nv], {}, struct {
                fn lessThan(_: void, x: Pair, y: Pair) bool {
                    if (x.score != y.score) return x.score > y.score;
                    return x.idx < y.idx;
                }
            }.lessThan);
            var ref_top: [512]u32 = undefined;
            for (0..512) |i| ref_top[i] = ref_pairs[i].idx;
            std.mem.sort(u32, &ref_top, {}, std.sort.asc(u32));
            try std.testing.expectEqualSlices(u32, &ref_top, got_sel[4 .. 4 + 512]);
        }

        // Restore original q_norm / k_norm weights for rewind test below.
        try w_arena.buf.copyFromHost(h.ctx.queue, @intCast(qn_off), std.mem.sliceAsBytes(&q_norm));
        try w_arena.buf.copyFromHost(h.ctx.queue, @intCast(kn_off), std.mem.sliceAsBytes(&k_norm));
    }

    // 2. Rewind across 4-token block boundary on live GPU:
    //    prefill 0..2050 -> verify 4 tokens 2050..2053 with poisoned speculative keys crossing block 512
    //    -> rewind to 2051 -> decode token-by-token true 2051..2055 -> must be bit-identical to prefill!
    {
        const n_rew: usize = 2056;
        const nv_rew: usize = n_rew / 4; // 514 blocks
        // Prefill 0..2050 in 512-token chunks.
        var off: usize = 0;
        while (off < 2050) {
            const c: u32 = @intCast(@min(@as(usize, 512), 2050 - off));
            const pos0: u32 = @intCast(off);
            try sc_arena.buf.copyFromHost(h.ctx.queue, @intCast(iqk_off), std.mem.sliceAsBytes(iqk_all[off * 640 .. (off + c) * 640]));
            var cb = try h.ctx.beginCommandBuffer(false);
            defer cb.release();
            {
                var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                const p_ip: QsaIprepParams = .{ .B = c, .pos0 = pos0, .rope_theta = rope_theta, .eps = eps };
                slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, iqk_off, iqk_bytes);
                slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, iq_off, iq_bytes);
                slots[2] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                slots[3] = rdna_contracts.BoundSlot.buffer(.weights, qn_off, 512);
                slots[4] = rdna_contracts.BoundSlot.value(QsaIprepParams, &p_ip);
                try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_iprep_f32", h.p_iprep, &slots, c * 5, 128);
            }
            const blk_start: u32 = pos0 / 4;
            const blk_end: u32 = (pos0 + c) / 4;
            if (blk_end > blk_start) {
                var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                const p_pl: QsaPoolF16Params = .{ .first_block = blk_start, .n_blocks = blk_end - blk_start, .rope_theta = rope_theta, .eps = eps };
                slots[0] = rdna_contracts.BoundSlot.buffer(.state, ip_off, ip_bytes);
                slots[1] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                slots[2] = rdna_contracts.BoundSlot.buffer(.weights, kn_off, 512);
                slots[3] = rdna_contracts.BoundSlot.value(QsaPoolF16Params, &p_pl);
                try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_pool_f16", h.p_pool, &slots, blk_end - blk_start, 128);
            }
            _ = try cb.commitAndWait();
            off += c;
        }
        // Speculative verify of 4 tokens (2050..2053) with poisoned keys at 2051..2053 -> pollutes block 512.
        const spec_iqk = try a.alloc(f32, 4 * 640);
        defer a.free(spec_iqk);
        @memcpy(spec_iqk[0..640], iqk_all[2050 * 640 .. 2051 * 640]);
        @memset(spec_iqk[640 .. 4 * 640], 123.456);
        try sc_arena.buf.copyFromHost(h.ctx.queue, @intCast(iqk_off), std.mem.sliceAsBytes(spec_iqk));
        {
            var cb = try h.ctx.beginCommandBuffer(false);
            defer cb.release();
            {
                var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                const p_ip: QsaIprepParams = .{ .B = 4, .pos0 = 2050, .rope_theta = rope_theta, .eps = eps };
                slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, iqk_off, iqk_bytes);
                slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, iq_off, iq_bytes);
                slots[2] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                slots[3] = rdna_contracts.BoundSlot.buffer(.weights, qn_off, 512);
                slots[4] = rdna_contracts.BoundSlot.value(QsaIprepParams, &p_ip);
                try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_iprep_f32", h.p_iprep, &slots, 20, 128);
            }
            {
                var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                const p_pl: QsaPoolF16Params = .{ .first_block = 512, .n_blocks = 1, .rope_theta = rope_theta, .eps = eps };
                slots[0] = rdna_contracts.BoundSlot.buffer(.state, ip_off, ip_bytes);
                slots[1] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                slots[2] = rdna_contracts.BoundSlot.buffer(.weights, kn_off, 512);
                slots[3] = rdna_contracts.BoundSlot.value(QsaPoolF16Params, &p_pl);
                try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_pool_f16", h.p_pool, &slots, 1, 128);
            }
            _ = try cb.commitAndWait();
        }
        // Rewind to 2051 and decode true tokens 2051..2055 one by one.
        for (2051..n_rew) |t| {
            const pos0: u32 = @intCast(t);
            try sc_arena.buf.copyFromHost(h.ctx.queue, @intCast(iqk_off), std.mem.sliceAsBytes(iqk_all[t * 640 .. (t + 1) * 640]));
            var cb = try h.ctx.beginCommandBuffer(false);
            defer cb.release();
            {
                var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                const p_ip: QsaIprepParams = .{ .B = 1, .pos0 = pos0, .rope_theta = rope_theta, .eps = eps };
                slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, iqk_off, iqk_bytes);
                slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, iq_off, iq_bytes);
                slots[2] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                slots[3] = rdna_contracts.BoundSlot.buffer(.weights, qn_off, 512);
                slots[4] = rdna_contracts.BoundSlot.value(QsaIprepParams, &p_ip);
                try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_iprep_f32", h.p_iprep, &slots, 5, 128);
            }
            if ((t + 1) % 4 == 0) {
                const blk: u32 = @intCast(t / 4);
                var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
                const p_pl: QsaPoolF16Params = .{ .first_block = blk, .n_blocks = 1, .rope_theta = rope_theta, .eps = eps };
                slots[0] = rdna_contracts.BoundSlot.buffer(.state, ip_off, ip_bytes);
                slots[1] = rdna_contracts.BoundSlot.buffer(.state, ik_off, ik_bytes);
                slots[2] = rdna_contracts.BoundSlot.buffer(.weights, kn_off, 512);
                slots[3] = rdna_contracts.BoundSlot.value(QsaPoolF16Params, &p_pl);
                try dispatchMultiArena(&cb, &w_arena, &st_arena, &sc_arena, "qs_fusion_qsa_pool_f16", h.p_pool, &slots, 1, 128);
            }
            _ = try cb.commitAndWait();
        }
        const got_rew = try a.alloc(u16, nv_rew * 128);
        defer a.free(got_rew);
        try st_arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(got_rew), @intCast(ip_off));
        try std.testing.expectEqualSlices(u16, ip_pf_8190[0 .. nv_rew * 128], got_rew);
    }
}

test "gpu rdna (#186): qs_fus__llm_greedy_argmax_f32 matches host argmax on ties, negatives, and V=248320" {
    const a = std.testing.allocator;
    var h = try RdnaHarness.init(a);
    defer h.deinit();

    const B: u32 = 7;
    const V: u32 = 248320;
    const logits = try a.alloc(f32, @as(usize, B) * @as(usize, V));
    defer a.free(logits);

    var prng = std.Random.DefaultPrng.init(0x4152_474D_4158_0186);
    const rng = prng.random();

    // Row 0: random [-10, 10] with unique winner near start (idx = 17).
    for (0..V) |v| logits[v] = (rng.float(f32) - 0.5) * 20.0;
    logits[17] = 18.75;

    // Row 1: all-negative logits with unique winner at very last vocab entry (idx = V - 1).
    for (0..V) |v| logits[V + v] = -100.0 + rng.float(f32) * 99.0;
    logits[V + (V - 1)] = -0.25;

    // Row 2: exact multi-lane tie across strides (100, 356, 200000) -> lowest index (100) wins.
    for (0..V) |v| logits[2 * V + v] = -5.0 + rng.float(f32) * 10.0;
    logits[2 * V + 100] = 12.5;
    logits[2 * V + 356] = 12.5;
    logits[2 * V + 200000] = 12.5;

    // Row 3: all-equal constant negative logits -> idx = 0 wins.
    @memset(logits[3 * V .. 4 * V], -3.5);

    // Row 4: 1-ULP difference around 1.0 -> higher value wins.
    @memset(logits[4 * V .. 5 * V], 1.0);
    const one_plus_ulp: f32 = @bitCast(@as(u32, @bitCast(@as(f32, 1.0))) + 1);
    logits[4 * V + 131071] = one_plus_ulp;

    // Row 5: tie across 256-thread stride boundary (255 vs 256) -> 255 wins.
    for (0..V) |v| logits[5 * V + v] = -1.0;
    logits[5 * V + 255] = 7.25;
    logits[5 * V + 256] = 7.25;

    // Row 6: realistic unconstrained random logits over full Qwen4 vocab.
    for (0..V) |v| logits[6 * V + v] = -15.0 + rng.float(f32) * 35.0;

    // Host reference argmax (strict `>` so lowest index wins exact ties, matching Metal/KGDAG).
    var ref_ids: [B]u32 = undefined;
    var ref_vals: [B]f32 = undefined;
    for (0..B) |r| {
        const row = logits[r * V .. (r + 1) * V];
        var best_i: u32 = 0;
        var best_v: f32 = row[0];
        for (1..V) |v| {
            if (row[v] > best_v) {
                best_v = row[v];
                best_i = @intCast(v);
            }
        }
        ref_ids[r] = best_i;
        ref_vals[r] = best_v;
    }

    const logits_bytes: u64 = alignUp(@as(u64, B) * @as(u64, V) * @sizeOf(f32), 4096);
    const out_idx_off: u64 = logits_bytes;
    const out_val_off: u64 = out_idx_off + 4096;
    const total_bytes: u64 = out_val_off + 4096;

    var sc_arena = try h.ctx.createArena(@intCast(total_bytes));
    defer sc_arena.deinit();
    try sc_arena.buf.copyFromHost(h.ctx.queue, 0, std.mem.sliceAsBytes(logits));

    var slots: [rdna_contracts.MAX_SLOTS]rdna_contracts.BoundSlot = @splat(.{});
    const p_am: QsArgmaxParams = .{ .B = B, .V = V };
    slots[0] = rdna_contracts.BoundSlot.buffer(.scratch, 0, @as(u64, B) * @as(u64, V) * @sizeOf(f32));
    slots[1] = rdna_contracts.BoundSlot.buffer(.scratch, out_idx_off, @as(u64, B) * @sizeOf(u32));
    slots[2] = rdna_contracts.BoundSlot.buffer(.scratch, out_val_off, @as(u64, B) * @sizeOf(f32));
    slots[3] = rdna_contracts.BoundSlot.value(QsArgmaxParams, &p_am);

    var cb = try h.ctx.beginCommandBuffer(false);
    defer cb.release();
    try dispatchMultiArena(&cb, &sc_arena, &sc_arena, &sc_arena, "qs_fus__llm_greedy_argmax_f32", h.p_argmax, &slots, B, 256);
    _ = try cb.commitAndWait();

    var got_ids: [B]u32 = undefined;
    var got_vals: [B]f32 = undefined;
    try sc_arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(&got_ids), @intCast(out_idx_off));
    try sc_arena.buf.copyToHost(h.ctx.queue, std.mem.sliceAsBytes(&got_vals), @intCast(out_val_off));

    for (0..B) |r| {
        try std.testing.expectEqual(ref_ids[r], got_ids[r]);
        try std.testing.expectEqual(@as(u32, @bitCast(ref_vals[r])), @as(u32, @bitCast(got_vals[r])));
    }
}
